"""Evaluate a trained checkpoint (docs/plans/06-evaluate.md).

    python scripts/evaluate.py                                        # newest outputs/baseline/*/best, test split
    python scripts/evaluate.py --ckpt outputs/baseline/<run>/best
    python scripts/evaluate.py --ckpt <entity>/deep-mermaid/model-<run_id>:best   # W&B artifact
    python scripts/evaluate.py generation.temperature=0               # greedy (separate output folder)
    python scripts/evaluate.py --limit 50 --no-judge --no-wandb       # quick check

    # the full structure-aware model (plan 007): Part 1 -> Part 2, greedy by default (part2.temperature)
    python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 outputs/part2/<run>/best --no-judge
    python scripts/evaluate.py --part1 <entity>/deep-mermaid/model-<run_id>:best --part2 ...   # W&B artifacts

    # ablations (plan 008): rule-based renderer (A2), gold graphs (A2 upper bound), type-only graphs (A1 check)
    python scripts/evaluate.py --part1 outputs/part1/<run>/best --part2 rule --no-judge
    python scripts/evaluate.py --part1 ... --part2 rule --graphs gold --no-judge
    python scripts/evaluate.py --part1 ... --part2 outputs/part2/<a1 run>/best --graphs empty --no-judge

    # re-score saved predictions without generating (e.g. made on SageMaker with --no-validate)
    python scripts/evaluate.py --score <eval dir> --no-judge

Writes <run dir>/eval/<split>-<tag>/{predictions.jsonl, metrics.json, judgments.json} and,
unless --no-wandb, puts the numbers into the training run's W&B summary. The full model
writes to outputs/pipeline/<part1 run>+<part2 run>/eval/<split>-<tag>/ and to a new W&B
run (job type eval-pipeline). Overrides apply on top of the checkpoint's own config.yaml
(for the full model: Part 1's, with the renderer's decoding as generation.*).

BLEU / chrF / exact match are computed on renamed code (IDs -> n0, n1, ...) for every model,
against the dataset's renamed references (--renamed-field); raw-code numbers are in
metrics.json under metrics_raw. The reported comparison judges with the blind v2 judge
(scripts/blind_judge.py) on both models' predictions.jsonl, so pass --no-judge here.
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
    ap.add_argument("--part1", default=None, help="full model: Part 1 best/ or run folder (with --part2)")
    ap.add_argument("--part2", default=None, help="full model: Part 2 best/ or run folder (with --part1); "
                    "'rule' draws graphs with the rule-based renderer instead (ablation A2)")
    ap.add_argument("--graphs", choices=["predicted", "gold", "empty"], default="predicted",
                    help="full model: render Part 1's graphs (default), the gold graphs, or graphs with only "
                         "the diagram type (plan 008)")
    ap.add_argument("--gold-type", action="store_true", help="full model: Part 1 conditions on the gold type "
                    "(debugging only; the reported setting uses the predicted type)")
    ap.add_argument("--out-dir", type=Path, default=None, help="write here instead of the default eval folder")
    ap.add_argument("--score", type=Path, default=None, metavar="EVAL_DIR",
                    help="re-score an eval folder's predictions.jsonl without generating (e.g. predictions made "
                         "on a GPU machine with --no-validate); overrides apply to configs/baseline.yaml's eval.*")
    ap.add_argument("--renamed-field", default="output_renamed",
                    help="dataset column with the renamed reference code (v7+); 'none' renames references here")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. generation.temperature=0")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from deep_mermaid.data import build_datasets, load_tokenizer
    from deep_mermaid.eval.mermaid_validity import ValidatorError
    from deep_mermaid.evaluation import (
        eval_dir, evaluate, evaluate_pipeline, load_checkpoint, log_to_wandb, output_tag, rescore, wandb_prefix,
    )

    if args.score:
        if args.ckpt or args.part1 or args.part2:
            ap.error("--score re-scores saved predictions; it takes no checkpoint")
        from deep_mermaid.config import load_config

        try:
            rescore(args.score, load_config("configs/baseline.yaml", args.overrides), validate=not args.no_validate,
                    judge=not args.no_judge, yes=args.yes)
        except ValidatorError as e:
            print(f"\nMermaid validator unavailable: {e}\nInstall it (see README: Evaluation tools).")
            return 2
        return 0

    if bool(args.part1) != bool(args.part2):
        ap.error("--part1 and --part2 go together")
    if args.part1 and args.ckpt:
        ap.error("--ckpt is the baseline; the full model takes --part1 and --part2")
    if args.gold_type and not args.part1:
        ap.error("--gold-type is for the full model (--part1/--part2)")
    if args.graphs != "predicted" and not args.part1:
        ap.error("--graphs is for the full model (--part1/--part2)")
    device = pick_device()
    pipeline = None
    if args.part1:
        from deep_mermaid.pipeline import PipelineError, StructuredPipeline

        try:
            pipeline = StructuredPipeline.load(args.part1, args.part2, device=device)
        except PipelineError as e:
            ap.error(str(e))
        cfg = pipeline.eval_config(args.overrides)
        meta = pipeline.meta()
        logging.info("full model: Part 1 %s (step %s) + Part 2 %s (step %s) on %s", pipeline.dir1,
                     pipeline.meta1.get("step"), pipeline.dir2, pipeline.meta2.get("step"), device)
    else:
        model, cfg, meta, ckpt_dir = load_checkpoint(args.ckpt, device=device)
        if args.overrides:
            cfg = config_from_dict(config_to_dict(cfg), args.overrides)
        meta = {**meta, "path": str(ckpt_dir)}
        logging.info("checkpoint %s (step %s, val loss %s) on %s",
                     ckpt_dir, meta.get("step"), meta.get("val_loss"), device)
    if args.renamed_field.lower() != "none":
        for spec in cfg.data.datasets:
            spec.renamed_code_field = spec.renamed_code_field or args.renamed_field
    split = args.split or cfg.eval.split
    tag = (output_tag(cfg.generation, args.limit) + ("-goldtype" if args.gold_type else "")
           + ("" if args.graphs == "predicted" else f"-{args.graphs}graphs"))

    tokenizer = load_tokenizer(cfg.model)
    dataset = build_datasets(cfg, tokenizer)[split]
    common = dict(validate=not args.no_validate, judge=not args.no_judge, yes=args.yes, limit=args.limit,
                  batch_size=args.batch_size, device=device)
    try:
        if pipeline is not None:
            out_dir = args.out_dir or pipeline_dir(pipeline.dir1, pipeline.dir2) / "eval" / f"{split}-{tag}"
            metrics = evaluate_pipeline(pipeline, cfg, dataset, tokenizer, out_dir=out_dir, gold_type=args.gold_type,
                                        graphs=args.graphs, **common)
        else:
            out_dir = args.out_dir or eval_dir(ckpt_dir, split, tag)
            metrics = evaluate(model, cfg, dataset, tokenizer, out_dir=out_dir, meta=meta, **common)
    except ValidatorError as e:
        print(f"\nMermaid validator unavailable: {e}\n"
              "Install it (see README: Evaluation tools), or pass --no-validate to evaluate without validity.")
        return 2

    if not args.no_wandb:
        records = [json.loads(line) for line in open(out_dir / "predictions.jsonl", encoding="utf-8")]
        jpath = out_dir / "judgments.json"
        judgments = json.loads(jpath.read_text()) if "judge" in metrics and jpath.exists() else None
        if log_to_wandb(metrics, records, cfg, meta, judgments=judgments):
            where = "a new eval-pipeline run" if pipeline is not None else f"run {meta.get('run_id')}"
            print(f"logged {wandb_prefix(metrics)}/* to the W&B summary of {where}")
    return 0


def pipeline_dir(part1_dir: Path, part2_dir: Path, root: Path = Path("outputs/pipeline")) -> Path:
    """outputs/pipeline/<Part 1 run>+<Part 2 run>: one folder per pair of checkpoints."""
    def run_name(d: Path) -> str:
        d = Path(d)
        return d.parent.name if d.name == "best" else d.name

    return root / f"{run_name(part1_dir)}+{run_name(part2_dir)}"


if __name__ == "__main__":
    sys.exit(main())
