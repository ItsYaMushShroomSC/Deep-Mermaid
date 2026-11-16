"""Evaluate a trained checkpoint (docs/plans/06-evaluate.md).

    python scripts/evaluate.py                                        # newest outputs/baseline/*/best, test split
    python scripts/evaluate.py --ckpt outputs/baseline/<run>/best
    python scripts/evaluate.py --ckpt <entity>/deep-mermaid/model-<run_id>:best   # W&B artifact
    python scripts/evaluate.py generation.temperature=0               # greedy (separate output folder)
    python scripts/evaluate.py --limit 50 --no-judge --no-wandb       # quick check

Writes <run dir>/eval/<split>-<tag>/{predictions.jsonl, metrics.json, judgments.json} and,
unless --no-wandb, puts the numbers into the training run's W&B summary.
Overrides apply on top of the checkpoint's own config.yaml.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import config_from_dict, config_to_dict  # noqa: E402


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="best/ folder, run folder, or W&B artifact ref (default: newest run)")
    ap.add_argument("--split", choices=["val", "test"], default=None, help="default: eval.split (test)")
    ap.add_argument("--limit", type=int, default=None, help="evaluate N examples, spread across types (quick checks)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    ap.add_argument("--no-wandb", action="store_true", help="don't write to the training run on W&B")
    ap.add_argument("--no-validate", action="store_true", help="skip Mermaid validity (no Node needed)")
    ap.add_argument("--yes", action="store_true", help="run the judge even if its projected cost is above the limit")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. generation.temperature=0")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from deep_mermaid.data import build_datasets, load_tokenizer
    from deep_mermaid.eval.mermaid_validity import ValidatorError
    from deep_mermaid.evaluation import evaluate, eval_dir, load_checkpoint, log_to_wandb, output_tag, wandb_prefix

    device = pick_device()
    model, cfg, meta, ckpt_dir = load_checkpoint(args.ckpt, device=device)
    if args.overrides:
        cfg = config_from_dict(config_to_dict(cfg), args.overrides)
    split = args.split or cfg.eval.split
    logging.info("checkpoint %s (step %s, val loss %s) on %s; split %s",
                 ckpt_dir, meta.get("step"), meta.get("val_loss"), device, split)

    tokenizer = load_tokenizer(cfg.model)
    dataset = build_datasets(cfg, tokenizer)[split]
    out_dir = eval_dir(ckpt_dir, split, output_tag(cfg.generation, args.limit))
    try:
        metrics = evaluate(model, cfg, dataset, tokenizer, out_dir=out_dir, meta={**meta, "path": str(ckpt_dir)},
                           validate=not args.no_validate, judge=not args.no_judge, yes=args.yes,
                           limit=args.limit, batch_size=args.batch_size, device=device)
    except ValidatorError as e:
        print(f"\nMermaid validator unavailable: {e}\n"
              "Install it (see README: Evaluation tools), or pass --no-validate to evaluate without validity.")
        return 2

    if not args.no_wandb:
        records = [json.loads(line) for line in open(out_dir / "predictions.jsonl", encoding="utf-8")]
        jpath = out_dir / "judgments.json"
        judgments = json.loads(jpath.read_text()) if "judge" in metrics and jpath.exists() else None
        if log_to_wandb(metrics, records, cfg, meta, judgments=judgments):
            print(f"logged {wandb_prefix(metrics)}/* to the W&B summary of run {meta.get('run_id')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
