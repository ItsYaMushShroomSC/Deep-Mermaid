from types import SimpleNamespace

from deep_mermaid.config import JudgeConfig
from deep_mermaid.eval.blind_judge import (
    BlindJudge, build_user_prompt, call_key, calls_for, judgments_for, normalize_diagram, summarize,
)

REC = {"id": "a", "text": "Draw a login flow.", "ref": "flowchart TD\n  A-->B", "diagram_type": "flowchart"}


def test_normalize_removes_surface_differences():
    assert normalize_diagram("```mermaid\r\nflowchart TD  \r\n  A-->B\r\n```\n") == "flowchart TD\n  A-->B"


def test_identical_diagram_gets_same_calls_whichever_run_it_comes_from():
    ref_run = calls_for([{**REC, "pred": REC["ref"]}])
    model_run = calls_for([{**REC, "id": "other-id", "sample": 3, "pred": REC["ref"] + "\n"}])
    assert [c.key for c in ref_run] == [c.key for c in model_run]


def test_diagram_only_call_never_sees_the_request_or_reference():
    calls = calls_for([{**REC, "pred": "flowchart TD\n  X-->Y"}])
    only = next(c for c in calls if c.kind == "diagram_only")
    prompt = build_user_prompt(only.kind, only.text, only.diagram)
    assert REC["text"] not in prompt and "A-->B" not in prompt
    with_req = next(c for c in calls if c.kind == "with_request")
    assert "A-->B" not in build_user_prompt(with_req.kind, with_req.text, with_req.diagram)


def test_judgments_and_distributions(tmp_path):
    judge = BlindJudge(JudgeConfig(), tmp_path, client=SimpleNamespace())
    recs = [{**REC, "id": str(i), "pred": f"flowchart TD\n  A-->N{i}", "valid": i != 2} for i in range(3)]
    recs.append({**REC, "id": "empty", "pred": "  ", "valid": False})
    for r in recs[:3]:
        d = normalize_diagram(r["pred"])
        judge.cache[call_key("with_request", r["text"], d)] = {
            "scores": {"reasons": "ok", "prompt_adherence": 4, "readability": 5}, "error": None}
    # diagram_only missing for every record -> logical_coherence errors
    rows = judgments_for(recs, judge)
    s = summarize(rows)
    pa = s["overall"]["prompt_adherence"]
    assert pa["distribution"] == {"1": 1, "2": 0, "3": 0, "4": 3, "5": 0} and pa["n_error"] == 0
    assert s["overall"]["logical_coherence"]["n_error"] == 3  # empty diagram is scored 1 locally
    assert s["valid_only"]["overall"]["n"] == 2
