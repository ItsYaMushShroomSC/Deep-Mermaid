"""Evaluation: Mermaid syntax validity, text/type metrics, LLM judge (PR 4).

Deterministic metrics (offline, no credentials):
    validate_mermaid(codes) -> list[ValidityResult]
    compute_metrics(preds, refs, ref_types, pred_valid, ref_valid) -> dict

LLM judge (Claude API; see judge.py):
    ClaudeJudge(cfg.eval.judge).judge(records) -> list[Judgment]
    summarize(judgments, records, pred_valid) -> dict
"""

from deep_mermaid.eval.agreement import agreement, spearman
from deep_mermaid.eval.judge import (
    ClaudeJudge, CostEstimate, Judge, JudgeRecord, JudgeRun, Judgment, format_summary, run_judge, summarize,
)
from deep_mermaid.eval.judge_prompt import PROMPT_VERSION, JudgeScores
from deep_mermaid.eval.mermaid_validity import ValidatorError, ValidityResult, validate_mermaid
from deep_mermaid.eval.metrics import compute_metrics, exact_match, format_table

__all__ = [
    "PROMPT_VERSION", "ClaudeJudge", "CostEstimate", "Judge", "JudgeRecord", "JudgeRun", "JudgeScores", "Judgment",
    "ValidatorError", "ValidityResult", "agreement", "compute_metrics", "exact_match", "format_summary",
    "format_table", "run_judge", "spearman", "summarize", "validate_mermaid",
]
