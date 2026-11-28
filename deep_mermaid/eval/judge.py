"""LLM judge: scores how well each predicted diagram fulfils its description.

Claude (default ``claude-haiku-5-5``) reads the description, the reference and
the prediction as Mermaid text and returns four 1-5 scores plus short reasons
(see ``judge_prompt.py``). Two run modes:

- ``batch``: one Message Batches job (50% cheaper, usually done within an hour).
  The batch id is saved, so an interrupted run resumes instead of paying again.
- ``sync``: normal requests on a small thread pool, for dry runs and debugging.

Every judgment is cached in ``<cache_dir>/judgments.jsonl`` keyed by
(PROMPT_VERSION, example id, prediction hash) + judge model + effort, so a
re-run only pays for what is new. See docs/plans/04-eval-tools.md, decisions 8-17.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, TypedDict

from pydantic import BaseModel, ValidationError

from deep_mermaid.config import JudgeConfig
from deep_mermaid.data.diagram_types import infer_diagram_type
from deep_mermaid.eval.judge_prompt import (
    OUTPUT_SCHEMA, PROMPT_VERSION, SCORE_FIELDS, SYSTEM_PROMPT, JudgeScores, build_user_prompt,
)

log = logging.getLogger(__name__)

# $ per million tokens (input, output), standard API price. Batch is 50% off.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
BATCH_DISCOUNT = 0.5
# Output tokens per judgment (thinking + JSON) assumed for the projection until
# a dry run measures the real number.
ASSUMED_OUTPUT_TOKENS = (500, 2000)

LOCAL_MODEL = "local"  # Judgment.model for degenerate predictions scored without the API
# Outcomes that are a property of the request, so re-sending it as-is would
# likely repeat them. They are cached; `rejudge_errors=True` re-sends them.
# Anything else (rate limits, 5xx, expired batch items) is transient: not
# cached, so a normal re-run retries it.
FINAL_ERRORS = {"refusal", "parse", "max_tokens", "no_text"}


class JudgeRecord(TypedDict):
    """The fields of a predictions.jsonl line the judge needs (extra keys are ignored)."""

    id: str
    text: str
    ref: str
    pred: str
    diagram_type: str  # reference type


@dataclass
class Judgment:
    id: str
    scores: Optional[Any]  # the task's result model (JudgeScores for the judge); None when error is set
    error: Optional[str]  # "refusal", "parse", "max_tokens", "errored", "expired", "api_529", ...
    model: Optional[str]  # judge model that produced it; "local" for empty predictions
    usage: dict = field(default_factory=dict)  # {"input_tokens", "output_tokens"} when billed
    cached: bool = False  # True when reused from the cache rather than requested this run


def fmt_usd(x: float) -> str:
    return f"${x:.2f}" if x >= 0.1 else f"${x:.4f}"


@dataclass
class CostEstimate:
    model: str
    mode: str
    n_records: int
    n_cached: int
    n_local: int  # empty predictions, scored without the API
    n_to_send: int
    avg_input_tokens: float
    input_usd: Optional[float]  # None when the model has no price in PRICES_PER_MTOK
    low_usd: Optional[float]
    high_usd: Optional[float]

    def describe(self) -> str:
        head = (f"{self.n_records} records: {self.n_cached} cached, {self.n_local} empty (free), "
                f"{self.n_to_send} to send to {self.model} ({self.mode} mode)")
        if self.n_to_send == 0:
            return head + "; nothing to pay for."
        if self.high_usd is None:
            return head + f"; ~{self.avg_input_tokens:.0f} input tokens each; no price known for this model."
        lo, hi = ASSUMED_OUTPUT_TOKENS
        return (head + f"\n  ~{self.avg_input_tokens:.0f} input tokens each (measured) -> {fmt_usd(self.input_usd)} input"
                f"\n  projected total {fmt_usd(self.low_usd)}-{fmt_usd(self.high_usd)} "
                f"(assuming {lo}-{hi} output tokens per judgment)")


@dataclass(frozen=True)
class JudgeTask:
    """What ClaudeJudge asks and how it reads the answer. The default is the diagram judge;
    scripts/review_graphs/ uses another task with the same batching, caching and cost logic.

    ``version`` is part of the cache key: bump it on any change to the prompt or schema.
    ``local`` answers a record without the API (e.g. an empty prediction), or returns None.
    """

    version: str
    system: str
    user_prompt: Callable[[JudgeRecord], str]
    schema: dict
    result_model: type[BaseModel]
    local: Optional[Callable[[JudgeRecord], Optional[BaseModel]]] = None


class Judge(Protocol):
    def judge(self, records: list[JudgeRecord], rejudge_errors: bool = False) -> list[Judgment]:
        """One Judgment per record, in the same order."""
        ...


# --------------------------------------------------------------------------- helpers


def pred_hash(pred: str) -> str:
    return hashlib.sha1(pred.encode("utf-8")).hexdigest()[:16]


def base_key(rec: JudgeRecord, version: str = PROMPT_VERSION) -> str:
    """Cache key without the judge model. Also used as the batch custom_id."""
    raw = f"{version}\x00{rec['id']}\x00{pred_hash(rec['pred'])}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:32]


def is_degenerate(pred: str) -> bool:
    return not pred.strip() or infer_diagram_type(pred) == "other:empty"


def _local_judgment(rec: JudgeRecord) -> Judgment:
    scores = JudgeScores(reasons="empty prediction", **{f: 1 for f in SCORE_FIELDS})
    return Judgment(id=rec["id"], scores=scores, error=None, model=LOCAL_MODEL)


def _judge_local(rec: JudgeRecord) -> Optional[JudgeScores]:
    return _local_judgment(rec).scores if is_degenerate(rec["pred"]) else None


DIAGRAM_JUDGE = JudgeTask(
    version=PROMPT_VERSION, system=SYSTEM_PROMPT,
    user_prompt=lambda rec: build_user_prompt(rec["text"], rec["ref"], rec["pred"]),
    schema=OUTPUT_SCHEMA, result_model=JudgeScores, local=_judge_local,
)


def cost_usd(model: str, input_tokens: float, output_tokens: float, batch: bool) -> Optional[float]:
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    usd = (input_tokens * price[0] + output_tokens * price[1]) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def parse_message(message: Any, result_model: type[BaseModel] = JudgeScores) -> tuple[Optional[Any], Optional[str], dict]:
    """(scores, error, usage) from an SDK Message. Checks stop_reason before content."""
    usage = {}
    if getattr(message, "usage", None) is not None:
        usage = {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}
    stop = getattr(message, "stop_reason", None)
    if stop == "refusal":
        return None, "refusal", usage
    if stop == "max_tokens":
        return None, "max_tokens", usage
    text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
    if not text.strip():
        return None, "no_text", usage
    try:
        return result_model.model_validate_json(text), None, usage
    except ValidationError:
        log.debug("unparseable judge output: %r", text[:500])
        return None, "parse", usage


# --------------------------------------------------------------------------- cache


class JudgeCache:
    """Append-only JSONL of judgments. The latest entry per (key, model, effort) wins."""

    def __init__(self, path: Path, result_model: type[BaseModel] = JudgeScores, version: str = PROMPT_VERSION):
        self.path = path
        self.result_model = result_model
        self.version = version
        self._by_model: dict[tuple[str, str, str], dict] = {}
        self._any_success: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    self._index(json.loads(line))
                except (json.JSONDecodeError, KeyError):
                    log.warning("skipping malformed cache line in %s", path)

    def _index(self, e: dict) -> None:
        self._by_model[(e["key"], e["model"], e["effort"])] = e
        if e.get("scores") is not None:
            self._any_success[e["key"]] = e

    def lookup(self, key: str, model: str, effort: str, rejudge_errors: bool) -> Optional[dict]:
        hit = self._by_model.get((key, model, effort))
        if hit is not None and (hit.get("scores") is not None or not rejudge_errors):
            return hit
        if rejudge_errors:
            # Keep a successful judgment from any model; re-send only the failures.
            return self._any_success.get(key)
        return None

    def put(self, key: str, effort: str, j: Judgment) -> None:
        e = {"key": key, "id": j.id, "model": j.model, "effort": effort,
             "prompt_version": self.version, "error": j.error, "usage": j.usage,
             "scores": j.scores.model_dump() if j.scores is not None else None}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(e) + "\n")
        self._index(e)

    def to_judgment(self, e: dict) -> Judgment:
        scores = self.result_model(**e["scores"]) if e.get("scores") is not None else None
        return Judgment(id=e["id"], scores=scores, error=e.get("error"), model=e.get("model"),
                        usage=e.get("usage") or {}, cached=True)


# --------------------------------------------------------------------------- Claude judge


class ClaudeJudge:
    """Judge backed by the Claude API. ``client`` is injectable for tests."""

    def __init__(self, cfg: JudgeConfig, client: Any = None, cache_dir: Optional[str | Path] = None,
                 poll_s: float = 60.0, sleep: Callable[[float], None] = time.sleep, task: JudgeTask = DIAGRAM_JUDGE):
        self.cfg = cfg
        self.task = task
        if client is None:
            import anthropic  # imported lazily so the module loads without the SDK configured

            client = anthropic.Anthropic()
        self.client = client
        self.cache_dir = Path(cache_dir if cache_dir is not None else cfg.cache_dir)
        self.cache = JudgeCache(self.cache_dir / "judgments.jsonl", task.result_model, task.version)
        self.pending_path = self.cache_dir / "pending_batch.json"
        self.poll_s = poll_s
        self.sleep = sleep
        self.usage_this_run = {"input_tokens": 0, "output_tokens": 0}

    # ---- requests

    def request_params(self, rec: JudgeRecord) -> dict:
        # `thinking` is omitted: on current models that runs adaptive thinking,
        # with depth set by output_config.effort.
        return {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": self.task.system,
            "messages": [{"role": "user", "content": self.task.user_prompt(rec)}],
            "output_config": {"effort": self.cfg.effort,
                              "format": {"type": "json_schema", "schema": self.task.schema}},
        }

    def _key(self, rec: JudgeRecord) -> str:
        return base_key(rec, self.task.version)

    def _plan(self, records: list[JudgeRecord], rejudge_errors: bool
              ) -> tuple[list[Optional[Judgment]], list[int], int, int]:
        """Fill what needs no API call. Returns (results, indices_to_send, n_cached, n_local)."""
        results: list[Optional[Judgment]] = [None] * len(records)
        to_send, n_cached, n_local = [], 0, 0
        seen: dict[str, int] = {}
        for i, rec in enumerate(records):
            local = self.task.local(rec) if self.task.local else None
            if local is not None:
                results[i] = Judgment(id=rec["id"], scores=local, error=None, model=LOCAL_MODEL)
                n_local += 1
                continue
            hit = self.cache.lookup(self._key(rec), self.cfg.model, self.cfg.effort, rejudge_errors)
            if hit is not None:
                results[i] = self.cache.to_judgment(hit)
                n_cached += 1
                continue
            k = self._key(rec)
            if k in seen:  # identical (id, pred) twice, e.g. repeated samples: send once
                continue
            seen[k] = i
            to_send.append(i)
        return results, to_send, n_cached, n_local

    # ---- cost

    def estimate_cost(self, records: list[JudgeRecord], rejudge_errors: bool = False,
                      sample: int = 20) -> CostEstimate:
        """Project the cost of judging ``records``. Uses the free token-counting
        endpoint on up to ``sample`` requests to measure input size."""
        _, to_send, n_cached, n_local = self._plan(records, rejudge_errors)
        avg_in = 0.0
        if to_send:
            counts = []
            for i in to_send[:sample]:
                p = self.request_params(records[i])
                resp = self.client.messages.count_tokens(model=p["model"], system=p["system"],
                                                         messages=p["messages"], output_config=p["output_config"])
                counts.append(resp.input_tokens)
            avg_in = sum(counts) / len(counts)
        batch = self.cfg.mode == "batch"
        n = len(to_send)
        lo, hi = ASSUMED_OUTPUT_TOKENS
        return CostEstimate(
            model=self.cfg.model, mode=self.cfg.mode, n_records=len(records), n_cached=n_cached,
            n_local=n_local, n_to_send=n, avg_input_tokens=avg_in,
            input_usd=cost_usd(self.cfg.model, avg_in * n, 0, batch),
            low_usd=cost_usd(self.cfg.model, avg_in * n, lo * n, batch),
            high_usd=cost_usd(self.cfg.model, avg_in * n, hi * n, batch),
        )

    def actual_cost_usd(self) -> Optional[float]:
        u = self.usage_this_run
        return cost_usd(self.cfg.model, u["input_tokens"], u["output_tokens"], self.cfg.mode == "batch")

    def _add_usage(self, usage: dict) -> None:
        for k in self.usage_this_run:
            self.usage_this_run[k] += usage.get(k, 0)

    # ---- run

    def judge(self, records: list[JudgeRecord], rejudge_errors: bool = False) -> list[Judgment]:
        self._finish_pending_batch()
        results, to_send, _, _ = self._plan(records, rejudge_errors)
        if to_send:
            sent = [records[i] for i in to_send]
            fresh = self._run_batch(sent) if self.cfg.mode == "batch" else self._run_sync(sent)
            for rec, j in zip(sent, fresh):
                if j.scores is not None or j.error in FINAL_ERRORS:
                    self.cache.put(self._key(rec), self.cfg.effort, j)
            by_key = {self._key(rec): j for rec, j in zip(sent, fresh)}
            for i, rec in enumerate(records):
                if results[i] is None:
                    results[i] = by_key[self._key(rec)]
        return results  # type: ignore[return-value]  # every slot is filled

    def _run_sync(self, records: list[JudgeRecord]) -> list[Judgment]:
        import anthropic

        def one(rec: JudgeRecord) -> Judgment:
            try:
                msg = self.client.messages.create(**self.request_params(rec))
            except anthropic.BadRequestError as e:
                log.error("judge request for %s rejected: %s", rec["id"], e.message)
                return Judgment(rec["id"], None, "bad_request", self.cfg.model)
            except anthropic.RateLimitError:
                return Judgment(rec["id"], None, "rate_limited", self.cfg.model)
            except anthropic.APIStatusError as e:
                return Judgment(rec["id"], None, f"api_{e.status_code}", self.cfg.model)
            except anthropic.APIConnectionError:
                return Judgment(rec["id"], None, "connection", self.cfg.model)
            scores, error, usage = parse_message(msg, self.task.result_model)
            return Judgment(rec["id"], scores, error, self.cfg.model, usage)

        with ThreadPoolExecutor(max_workers=max(1, self.cfg.max_concurrency)) as pool:
            out = list(pool.map(one, records))
        for j in out:
            self._add_usage(j.usage)
        return out

    def _run_batch(self, records: list[JudgeRecord]) -> list[Judgment]:
        reqs = [{"custom_id": self._key(r), "params": self.request_params(r)} for r in records]
        batch = self.client.messages.batches.create(requests=reqs)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(json.dumps({
            "batch_id": batch.id, "model": self.cfg.model, "effort": self.cfg.effort,
            "ids": {self._key(r): r["id"] for r in records},
        }), encoding="utf-8")
        log.info("submitted batch %s with %d requests (id saved to %s)", batch.id, len(reqs), self.pending_path)
        by_key = self._collect_batch(batch.id, self.cfg.model)
        self.pending_path.unlink(missing_ok=True)
        return [by_key.get(self._key(r)) or Judgment(r["id"], None, "missing", self.cfg.model) for r in records]

    def _collect_batch(self, batch_id: str, model: str) -> dict[str, Judgment]:
        """Wait for a batch to end and turn its results into Judgments, by custom_id."""
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                break
            c = b.request_counts
            log.info("batch %s: %s (processing=%s succeeded=%s errored=%s)", batch_id,
                     b.processing_status, c.processing, c.succeeded, c.errored)
            self.sleep(self.poll_s)
        ids = {}
        if self.pending_path.exists():
            ids = json.loads(self.pending_path.read_text(encoding="utf-8")).get("ids", {})
        out: dict[str, Judgment] = {}
        for r in self.client.messages.batches.results(batch_id):  # any order: key by custom_id
            ex_id = ids.get(r.custom_id, r.custom_id)
            kind = r.result.type
            if kind == "succeeded":
                scores, error, usage = parse_message(r.result.message, self.task.result_model)
                self._add_usage(usage)
                out[r.custom_id] = Judgment(ex_id, scores, error, model, usage)
            else:  # "errored" | "canceled" | "expired": transient, retried on the next run
                out[r.custom_id] = Judgment(ex_id, None, kind, model)
        return out

    def _finish_pending_batch(self) -> None:
        """If a previous run submitted a batch and stopped before reading it, read it now."""
        if not self.pending_path.exists():
            return
        p = json.loads(self.pending_path.read_text(encoding="utf-8"))
        log.info("resuming batch %s from a previous run", p["batch_id"])
        for key, j in self._collect_batch(p["batch_id"], p["model"]).items():
            if j.scores is not None or j.error in FINAL_ERRORS:
                self.cache.put(key, p["effort"], j)
        self.pending_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- summary


def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _summarize_subset(pairs: list[tuple[Judgment, JudgeRecord]]) -> dict:
    # Average per example id first (over samples), then across ids.
    per_id: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    id_type: dict[str, str] = {}
    n_error = 0
    for j, rec in pairs:
        if j.scores is None:
            n_error += 1
            continue
        id_type[rec["id"]] = rec["diagram_type"]
        for f in SCORE_FIELDS:
            per_id[rec["id"]][f].append(getattr(j.scores, f))
    id_means = {i: {f: sum(v[f]) / len(v[f]) for f in SCORE_FIELDS} for i, v in per_id.items()}

    def block(ids: list[str], errors: int) -> dict:
        out: dict[str, Any] = {"n": len(ids), "n_error": errors}
        for f in SCORE_FIELDS:
            out[f] = _mean([id_means[i][f] for i in ids])
        return out

    err_by_type: dict[str, int] = defaultdict(int)
    for j, rec in pairs:
        if j.scores is None:
            err_by_type[rec["diagram_type"]] += 1
    types = sorted({rec["diagram_type"] for _, rec in pairs})
    return {
        "overall": block(list(id_means), n_error),
        "per_type": {t: block([i for i in id_means if id_type[i] == t], err_by_type[t]) for t in types},
    }


def summarize(judgments: list[Judgment], records: list[JudgeRecord],
              pred_valid: Optional[list[bool]] = None) -> dict:
    """Mean judge scores overall and per reference type. Failed judgments are
    excluded from the means and counted in ``n_error``. With ``pred_valid``,
    adds a ``valid_only`` view over syntactically valid predictions."""
    if len(judgments) != len(records):
        raise ValueError(f"{len(judgments)} judgments for {len(records)} records")
    pairs = list(zip(judgments, records))
    out = _summarize_subset(pairs)
    if pred_valid is not None:
        if len(pred_valid) != len(records):
            raise ValueError(f"pred_valid has {len(pred_valid)} items, records has {len(records)}")
        out["valid_only"] = _summarize_subset([p for p, ok in zip(pairs, pred_valid) if ok])
    return out


def format_summary(summary: dict, title: str = "Judge scores (1-5)") -> str:
    def fmt(x: Optional[float]) -> str:
        return f"{x:10.2f}" if x is not None else f"{'-':>10s}"

    header = f"{'type':18s}{'n':>6s}{'errors':>8s}" + "".join(f"{f:>14s}" for f in SCORE_FIELDS)
    lines = [title, header, "-" * len(header)]
    for t, m in summary["per_type"].items():
        lines.append(f"{t:18s}{m['n']:6d}{m['n_error']:8d}" + "".join(f"{fmt(m[f]):>14s}" for f in SCORE_FIELDS))
    lines.append("-" * len(header))
    m = summary["overall"]
    lines.append(f"{'overall':18s}{m['n']:6d}{m['n_error']:8d}" + "".join(f"{fmt(m[f]):>14s}" for f in SCORE_FIELDS))
    return "\n".join(lines)


def judgment_to_dict(j: Judgment) -> dict:
    d = asdict(j)
    d["scores"] = j.scores.model_dump() if j.scores is not None else None
    return d


# ----------------------------------------------------------------------- one cost-guarded run

@dataclass
class JudgeRun:
    """Result of run_judge(). status: "ok", "no_credentials", "over_budget" or "empty"."""

    status: str
    message: str = ""
    estimate: Optional[CostEstimate] = None
    judgments: list[Judgment] = field(default_factory=list)
    summary: Optional[dict] = None
    usage: dict = field(default_factory=dict)
    cost_usd: Optional[float] = None


def run_judge(records: list[JudgeRecord], cfg: JudgeConfig, *, yes: bool = False,
              rejudge_errors: bool = False, pred_valid: Optional[list[bool]] = None,
              judge: Optional[Judge] = None, out: Callable[[str], None] = print) -> JudgeRun:
    """Estimate cost, stop if it's over budget (unless ``yes``), judge, summarize.

    Shared by scripts/judge.py and scripts/evaluate.py. Never raises for missing
    credentials: returns status "no_credentials" so callers can carry on without
    judge scores. ``judge`` is injectable for tests (a Judge without
    estimate_cost skips the cost guard).
    """
    if not records:
        return JudgeRun("empty", "no records to judge")
    try:
        import anthropic

        auth_errors: tuple = (anthropic.AuthenticationError,)
    except ImportError:  # pragma: no cover - anthropic is in requirements.txt
        auth_errors = ()

    def no_creds(e: Exception) -> JudgeRun:
        msg = ("Anthropic rejected the credentials (401). Check ANTHROPIC_API_KEY or run `ant auth login`."
               if auth_errors and isinstance(e, auth_errors) else
               "No Anthropic credentials found. Set ANTHROPIC_API_KEY (or run `ant auth login`) and retry.")
        return JudgeRun("no_credentials", msg)

    est = None
    try:
        judge = judge if judge is not None else ClaudeJudge(cfg)
        if hasattr(judge, "estimate_cost"):
            est = judge.estimate_cost(records, rejudge_errors=rejudge_errors)
    except auth_errors as e:
        return no_creds(e)
    except TypeError as e:  # the SDK raises TypeError when it finds no credentials at all
        if "authentication" not in str(e).lower() and "api_key" not in str(e).lower():
            raise
        return no_creds(e)

    if est is not None:
        out(est.describe())
        over_limit = est.high_usd is None or est.high_usd > cfg.max_cost_usd
        if est.n_to_send > cfg.confirm_above and over_limit and not yes:
            limit = "unknown" if est.high_usd is None else fmt_usd(est.high_usd)
            return JudgeRun("over_budget", f"Projected cost {limit} is above eval.judge.max_cost_usd="
                            f"${cfg.max_cost_usd:.2f}. Re-run with --yes to go ahead, or use --limit for a dry run.",
                            estimate=est)

    judgments = judge.judge(records, rejudge_errors=rejudge_errors)
    summary = summarize(judgments, records, pred_valid)
    usage = dict(getattr(judge, "usage_this_run", {}) or {})
    cost = judge.actual_cost_usd() if hasattr(judge, "actual_cost_usd") else None
    return JudgeRun("ok", estimate=est, judgments=judgments, summary=summary, usage=usage, cost_usd=cost)
