"""LLM judge tests. All offline: a fake client stands in for the Anthropic SDK.
The one live test is marked `paid` and deselected by default."""

import json
import os
import random
import threading
from types import SimpleNamespace as NS

import pytest

from deep_mermaid.config import JudgeConfig
from deep_mermaid.eval import judge_prompt
from deep_mermaid.eval.judge import (
    ClaudeJudge, base_key, cost_usd, format_summary, is_degenerate, parse_message, summarize,
)
from deep_mermaid.eval.judge_prompt import OUTPUT_SCHEMA, SCORE_FIELDS, SYSTEM_PROMPT

FLOW = "graph TD\n    A[Login] --> B[Dashboard]"
SEQ = "sequenceDiagram\n    User->>API: GET /items"


def rec(i, pred=FLOW, t="flowchart"):
    return {"id": f"ex{i}", "text": f"description {i}", "ref": FLOW, "pred": pred, "diagram_type": t}


def scores_json(overall=4, **kw):
    d = {"reasons": "Fine.", "completeness": 4, "relations": 4, "type_fit": 5, "overall": overall}
    d.update(kw)
    return json.dumps(d)


def message(text, stop="end_turn", in_tok=1000, out_tok=300):
    return NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=text)], stop_reason=stop,
              usage=NS(input_tokens=in_tok, output_tokens=out_tok))


class FakeMessages:
    """Records calls; `reply(params) -> message` decides the response."""

    def __init__(self, reply=None):
        self.reply = reply or (lambda params: message(scores_json()))
        self.created, self.counted = [], []
        self.batches = FakeBatches(self)
        self._lock = threading.Lock()

    def create(self, **params):
        with self._lock:
            self.created.append(params)
        return self.reply(params)

    def count_tokens(self, **params):
        self.counted.append(params)
        return NS(input_tokens=1200)


class FakeBatches:
    def __init__(self, messages, polls_before_end=1, shuffle=True, override=None):
        self.m = messages
        self.polls_before_end = polls_before_end
        self.shuffle = shuffle
        self.override = override or {}  # custom_id -> result NS
        self.submitted = []
        self._polls = 0

    def create(self, requests):
        self.submitted.append(requests)
        return NS(id=f"msgbatch_{len(self.submitted)}", processing_status="in_progress")

    def retrieve(self, batch_id):
        self._polls += 1
        status = "ended" if self._polls > self.polls_before_end else "in_progress"
        return NS(id=batch_id, processing_status=status,
                  request_counts=NS(processing=1, succeeded=0, errored=0))

    def results(self, batch_id):
        reqs = self.submitted[int(batch_id.split("_")[1]) - 1]
        out = []
        for r in reqs:
            res = self.override.get(r["custom_id"]) or NS(type="succeeded", message=self.m.reply(r["params"]))
            out.append(NS(custom_id=r["custom_id"], result=res))
        if self.shuffle:
            random.Random(0).shuffle(out)
        return iter(out)


def make_judge(tmp_path, reply=None, **cfg):
    client = NS(messages=FakeMessages(reply))
    j = ClaudeJudge(JudgeConfig(**cfg), client=client, cache_dir=tmp_path, poll_s=0, sleep=lambda s: None)
    return j, client.messages


# --------------------------------------------------------------------------- requests


def test_request_contents(tmp_path):
    j, _ = make_judge(tmp_path, model="claude-haiku-5-5", effort="medium")
    p = j.request_params(rec(0, pred=SEQ))
    assert p["model"] == "claude-haiku-5-5"
    assert p["system"] == SYSTEM_PROMPT
    assert p["output_config"]["effort"] == "medium"
    assert p["output_config"]["format"] == {"type": "json_schema", "schema": OUTPUT_SCHEMA}
    assert "thinking" not in p  # adaptive by default; effort sets depth
    user = p["messages"][0]["content"]
    assert "description 0" in user and FLOW in user and SEQ in user
    assert user.index("<reference_diagram>") < user.index("<predicted_diagram>")


def test_schema_is_strict_and_matches_scores_model():
    assert OUTPUT_SCHEMA["additionalProperties"] is False
    assert set(OUTPUT_SCHEMA["required"]) == set(SCORE_FIELDS) | {"reasons"}
    assert set(OUTPUT_SCHEMA["properties"]) == set(judge_prompt.JudgeScores.model_fields)


def test_prompt_says_reference_may_be_broken():
    assert "syntax errors" in SYSTEM_PROMPT and "not the only one" in SYSTEM_PROMPT


# --------------------------------------------------------------------------- parsing


def test_parse_message_ok_and_errors():
    s, err, usage = parse_message(message(scores_json(overall=2)))
    assert err is None and s.overall == 2 and usage == {"input_tokens": 1000, "output_tokens": 300}
    assert parse_message(message("not json"))[1] == "parse"
    assert parse_message(message(scores_json(overall=7)))[1] == "parse"  # out of 1..5
    assert parse_message(message(scores_json(), stop="refusal"))[1] == "refusal"
    assert parse_message(message(scores_json(), stop="max_tokens"))[1] == "max_tokens"
    assert parse_message(NS(content=[], stop_reason="end_turn", usage=None))[1] == "no_text"


# --------------------------------------------------------------------------- sync mode


def test_sync_mode_scores_in_order(tmp_path):
    def reply(params):
        n = int(params["messages"][0]["content"].split("description ")[1].split("\n")[0])
        return message(scores_json(overall=1 + n % 5))

    j, m = make_judge(tmp_path, reply, mode="sync", max_concurrency=4)
    records = [rec(i) for i in range(12)]
    out = j.judge(records)
    assert [x.id for x in out] == [r["id"] for r in records]
    assert [x.scores.overall for x in out] == [1 + i % 5 for i in range(12)]
    assert len(m.created) == 12
    assert j.usage_this_run == {"input_tokens": 12000, "output_tokens": 3600}


def test_refusal_recorded_not_parsed(tmp_path):
    j, _ = make_judge(tmp_path, lambda p: message("", stop="refusal"), mode="sync")
    (out,) = j.judge([rec(0)])
    assert out.scores is None and out.error == "refusal"


def test_empty_prediction_never_reaches_client(tmp_path):
    j, m = make_judge(tmp_path, mode="sync")
    out = j.judge([rec(0, pred=""), rec(1, pred="%% just a comment\n"), rec(2)])
    assert len(m.created) == 1
    assert out[0].model == "local" and out[0].scores.overall == 1
    assert out[1].model == "local"
    assert is_degenerate("   ") and not is_degenerate(FLOW)


# --------------------------------------------------------------------------- batch mode


def test_batch_mode_matches_by_custom_id(tmp_path):
    def reply(params):
        n = int(params["messages"][0]["content"].split("description ")[1].split("\n")[0])
        return message(scores_json(overall=1 + n % 5))

    j, m = make_judge(tmp_path, reply, mode="batch")
    records = [rec(i) for i in range(10)]
    out = j.judge(records)  # FakeBatches shuffles the results
    assert [x.scores.overall for x in out] == [1 + i % 5 for i in range(10)]
    assert len(m.batches.submitted) == 1 and len(m.batches.submitted[0]) == 10
    assert m.created == []  # nothing sent synchronously
    assert not (tmp_path / "pending_batch.json").exists()


def test_batch_errored_and_expired_become_errors(tmp_path):
    j, m = make_judge(tmp_path, mode="batch")
    r0, r1, r2 = rec(0), rec(1), rec(2)
    m.batches.override = {base_key(r0): NS(type="errored", error=NS(type="overloaded_error")),
                          base_key(r1): NS(type="expired")}
    out = j.judge([r0, r1, r2])
    assert [x.error for x in out] == ["errored", "expired", None]
    # transient failures are not cached, so a normal re-run retries just those two
    m.batches.override = {}
    out = j.judge([r0, r1, r2])
    assert [x.error for x in out] == [None, None, None]
    assert len(m.batches.submitted[1]) == 2


def test_interrupted_batch_resumes_without_resubmitting(tmp_path):
    j, m = make_judge(tmp_path, mode="batch")
    records = [rec(i) for i in range(3)]

    def boom(seconds):
        raise KeyboardInterrupt

    j.sleep = boom  # dies while waiting for the batch
    with pytest.raises(KeyboardInterrupt):
        j.judge(records)
    assert (tmp_path / "pending_batch.json").exists()

    j2 = ClaudeJudge(JudgeConfig(mode="batch"), client=NS(messages=m), cache_dir=tmp_path,
                     poll_s=0, sleep=lambda s: None)
    out = j2.judge(records)
    assert all(x.scores is not None for x in out)
    assert len(m.batches.submitted) == 1  # results of the first batch were fetched, not re-paid


# --------------------------------------------------------------------------- cache


def test_second_run_makes_no_calls(tmp_path):
    j, m = make_judge(tmp_path, mode="sync")
    records = [rec(i) for i in range(5)]
    j.judge(records)
    j2, m2 = make_judge(tmp_path, mode="sync")
    out = j2.judge(records)
    assert m2.created == [] and all(x.cached for x in out)


def test_changed_prediction_or_prompt_version_triggers_new_call(tmp_path):
    import dataclasses
    j, m = make_judge(tmp_path, mode="sync")
    j.judge([rec(0)])
    j.judge([rec(0, pred=SEQ)])
    assert len(m.created) == 2
    j.task = dataclasses.replace(j.task, version="v-test")  # the prompt version is part of the cache key
    j.judge([rec(0)])
    assert len(m.created) == 3


def test_changed_model_triggers_new_call(tmp_path):
    j, m = make_judge(tmp_path, mode="sync")
    j.judge([rec(0)])
    j2, m2 = make_judge(tmp_path, mode="sync", model="claude-sonnet-5-5")
    j2.judge([rec(0)])
    assert len(m2.created) == 1


def test_rejudge_errors_resends_only_failures(tmp_path):
    def reply(params):
        bad = "description 1\n" in params["messages"][0]["content"]
        return message("garbage" if bad else scores_json())

    j, m = make_judge(tmp_path, reply, mode="sync")
    records = [rec(i) for i in range(3)]
    assert [x.error for x in j.judge(records)] == [None, "parse", None]
    # a final error is cached: a plain re-run doesn't pay for it again
    assert j.judge(records)[1].error == "parse" and len(m.created) == 3
    # --rejudge-errors on another model re-sends only record 1
    j2, m2 = make_judge(tmp_path, mode="sync", model="claude-sonnet-5-5")
    out = j2.judge(records, rejudge_errors=True)
    assert len(m2.created) == 1 and "description 1" in m2.created[0]["messages"][0]["content"]
    assert [x.error for x in out] == [None, None, None]
    assert out[1].model == "claude-sonnet-5-5" and out[0].model == "claude-haiku-5-5"


def test_duplicate_records_sent_once(tmp_path):
    j, m = make_judge(tmp_path, mode="sync")
    out = j.judge([rec(0), rec(0)])  # e.g. two identical samples
    assert len(m.created) == 1 and out[0].scores == out[1].scores


# --------------------------------------------------------------------------- cost


def test_estimate_cost(tmp_path):
    j, m = make_judge(tmp_path, mode="batch", model="claude-haiku-5-5")
    records = [rec(i) for i in range(30)] + [rec(99, pred="")]
    est = j.estimate_cost(records, sample=20)
    assert len(m.counted) == 20 and est.n_to_send == 30 and est.n_local == 1
    assert est.avg_input_tokens == 1200
    # 30 x 1200 input at $0.10/M, 500..2000 output at $0.50/M, batch half price
    assert est.low_usd == pytest.approx((36000 * 0.10 + 15000 * 0.50) / 1e6 / 2)
    assert est.high_usd == pytest.approx((36000 * 0.10 + 60000 * 0.50) / 1e6 / 2)
    assert "projected total" in est.describe()


def test_cost_unknown_model_is_none():
    assert cost_usd("some-local-model", 1000, 1000, batch=False) is None
    assert cost_usd("claude-haiku-5-5", 1e6, 1e6, batch=False) == pytest.approx(0.60)


# --------------------------------------------------------------------------- summary


def test_summarize_per_type_and_valid_only(tmp_path):
    def reply(params):
        is_seq = "User->>API" in params["messages"][0]["content"]
        return message(scores_json(overall=2 if is_seq else 4))

    j, _ = make_judge(tmp_path, reply, mode="sync")
    records = [rec(0), rec(1), rec(2, pred=SEQ, t="sequenceDiagram"), rec(3, pred="garbage(")]
    judgments = j.judge(records)
    judgments[3].scores, judgments[3].error = None, "parse"  # simulate one failure
    s = summarize(judgments, records, pred_valid=[True, False, True, False])
    assert s["overall"]["n"] == 3 and s["overall"]["n_error"] == 1
    assert s["per_type"]["flowchart"]["overall"] == 4.0
    assert s["per_type"]["sequenceDiagram"]["overall"] == 2.0
    assert s["per_type"]["flowchart"]["n_error"] == 1
    assert s["valid_only"]["overall"]["n"] == 2
    assert "overall" in format_summary(s)


def test_summarize_averages_samples_per_id_first(tmp_path):
    from deep_mermaid.eval.judge import Judgment
    from deep_mermaid.eval.judge_prompt import JudgeScores

    def J(i, o):
        return Judgment(i, JudgeScores(reasons="", completeness=o, relations=o, type_fit=o, overall=o), None, "m")

    records = [rec(0), rec(0), rec(0), rec(1)]
    s = summarize([J("ex0", 5), J("ex0", 5), J("ex0", 2), J("ex1", 1)], records)
    assert s["overall"]["n"] == 2
    assert s["overall"]["overall"] == pytest.approx((4.0 + 1.0) / 2)  # ex0 -> 4, not weighted x3


def test_summarize_length_mismatch_raises():
    with pytest.raises(ValueError):
        summarize([], [rec(0)])


# --------------------------------------------------------------------------- live (opt-in, costs < 1 cent)


def _has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


@pytest.mark.paid
@pytest.mark.skipif(not _has_credentials(), reason="needs ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN")
def test_live_reference_scores_high(tmp_path):
    ref = "sequenceDiagram\n    User->>Server: Login request\n    Server-->>User: Session token"
    r = {"id": "live", "text": "A user sends a login request to a server, which replies with a session token.",
         "ref": ref, "pred": ref, "diagram_type": "sequenceDiagram"}
    j = ClaudeJudge(JudgeConfig(mode="sync"), cache_dir=tmp_path)
    (out,) = j.judge([r])
    assert out.error is None, out.error
    assert out.scores.overall >= 4
