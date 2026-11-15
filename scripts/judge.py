"""Run the LLM judge on a predictions file, or on the references themselves.

    # sanity check before any model exists: references judged as predictions
    python scripts/judge.py --refs-as-preds --split val --limit 10 --mode sync

    # judge a model's predictions (written by PR 6's evaluate.py)
    python scripts/judge.py --predictions outputs/baseline/predictions.jsonl

    # re-send only the judgments that failed (e.g. on a different model)
    python scripts/judge.py --predictions ... --rejudge-errors eval.judge.model=claude-sonnet-5-5

Prints the projected cost first. Runs with more than eval.judge.confirm_above
records and a projected cost above eval.judge.max_cost_usd stop unless --yes is
given. Judgments are cached in eval.judge.cache_dir, so re-runs only pay for
what is new. Needs Anthropic credentials (ANTHROPIC_API_KEY or `ant auth login`).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import load_config  # noqa: E402
from deep_mermaid.eval.judge import (  # noqa: E402
    ClaudeJudge, JudgeRecord, fmt_usd, format_summary, judgment_to_dict, summarize,
)
from deep_mermaid.eval.mermaid_validity import ValidatorError, validate_mermaid  # noqa: E402


def load_records(args, cfg) -> list[JudgeRecord]:
    if args.predictions:
        with open(args.predictions, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    from deep_mermaid.data.registry import load_examples

    splits, _ = load_examples(cfg.data)
    return [{"id": ex["id"], "text": ex["text"], "ref": ex["code"], "pred": ex["code"],
             "diagram_type": ex["diagram_type"]} for ex in splits[args.split]]


def spread_sample(records: list[JudgeRecord], n: int) -> list[JudgeRecord]:
    """Up to n records, round-robin across diagram types in first-seen order, so a
    small dry run covers every type (splits are grouped by type)."""
    by_type: dict[str, list[JudgeRecord]] = {}
    for r in records:
        by_type.setdefault(r["diagram_type"], []).append(r)
    out: list[JudgeRecord] = []
    queues = list(by_type.values())
    i = 0
    while len(out) < n and any(queues):
        q = queues[i % len(queues)]
        if q:
            out.append(q.pop(0))
        i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--predictions", help="predictions JSONL with id/text/ref/pred/diagram_type")
    src.add_argument("--refs-as-preds", action="store_true", help="judge the dataset references themselves")
    ap.add_argument("--split", choices=["train", "val", "test"], default=None,
                    help="split for --refs-as-preds (default: eval.split)")
    ap.add_argument("--limit", type=int, default=None, help="judge only N records, spread across diagram types")
    ap.add_argument("--mode", choices=["batch", "sync"], default=None, help="override eval.judge.mode")
    ap.add_argument("--rejudge-errors", action="store_true", help="re-send judgments that failed before")
    ap.add_argument("--no-validate", action="store_true", help="skip the valid-only view (no Node needed)")
    ap.add_argument("--out", help="write the summary + per-record judgments as JSON here")
    ap.add_argument("--yes", action="store_true", help="run even if the projected cost is above the limit")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. eval.judge.effort=low")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    cfg = load_config(args.config, args.overrides)
    jcfg = cfg.eval.judge
    if args.mode:
        jcfg.mode = args.mode
    if args.limit is not None:
        jcfg.limit = args.limit
    args.split = args.split or cfg.eval.split

    records = load_records(args, cfg)
    if jcfg.limit is not None:
        records = spread_sample(records, jcfg.limit)
    if not records:
        print("no records to judge")
        return 1

    import anthropic

    judge = ClaudeJudge(jcfg)
    try:
        est = judge.estimate_cost(records, rejudge_errors=args.rejudge_errors)
    except anthropic.AuthenticationError:
        print("Anthropic rejected the credentials (401). Check ANTHROPIC_API_KEY or run `ant auth login`.")
        return 3
    except TypeError as e:  # the SDK raises TypeError when it finds no credentials at all
        if "authentication" not in str(e).lower():
            raise
        print("No Anthropic credentials found. Set ANTHROPIC_API_KEY (or run `ant auth login`) and retry.")
        return 3
    print(est.describe())
    over_limit = est.high_usd is None or est.high_usd > jcfg.max_cost_usd
    if est.n_to_send > jcfg.confirm_above and over_limit and not args.yes:
        limit = "unknown" if est.high_usd is None else fmt_usd(est.high_usd)
        print(f"\nProjected cost {limit} is above eval.judge.max_cost_usd=${jcfg.max_cost_usd:.2f}. "
              "Re-run with --yes to go ahead, or use --limit for a dry run.")
        return 2

    judgments = judge.judge(records, rejudge_errors=args.rejudge_errors)

    pred_valid = None
    if not args.no_validate:
        try:
            pred_valid = [r.valid for r in validate_mermaid([r["pred"] for r in records], cfg.eval.validator_dir)]
        except ValidatorError as e:
            print(f"(skipping the valid-only view: {e})")

    summary = summarize(judgments, records, pred_valid)
    print()
    print(format_summary(summary, "Judge scores, all predictions (1-5)"))
    if "valid_only" in summary:
        print()
        print(format_summary(summary["valid_only"], "Judge scores, syntactically valid predictions only (1-5)"))

    errors = {}
    for j in judgments:
        if j.error:
            errors[j.error] = errors.get(j.error, 0) + 1
    if errors:
        print(f"\nFailed judgments (excluded from means): {errors}")
    u = judge.usage_this_run
    cost = judge.actual_cost_usd()
    print(f"\nThis run: {u['input_tokens']} input + {u['output_tokens']} output tokens"
          + (f" = {fmt_usd(cost)}" if cost is not None else ""))
    sent = sum(not j.cached and j.model != "local" for j in judgments)
    if sent:
        print(f"  per judgment sent: {u['input_tokens'] / sent:.0f} input, {u['output_tokens'] / sent:.0f} output tokens")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "judge": {"model": jcfg.model, "effort": jcfg.effort},
                       "judgments": [judgment_to_dict(j) for j in judgments]}, f, indent=1)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
