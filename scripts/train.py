"""Train the baseline (docs/plans/05-train.md), Part 1 (docs/plans/structured/005-part1-predictor.md)
or Part 2 (docs/plans/structured/006-renderer.md).

    python scripts/train.py --config configs/baseline.yaml [overrides...]
    python scripts/train.py --config configs/part1.yaml  # model.arch=part1: the structural predictor
    python scripts/train.py --config configs/part2.yaml  # model.arch=part2: the renderer
    python scripts/train.py --overfit 32                 # end-to-end sanity check
    python scripts/train.py --resume outputs/baseline/<run>
    python scripts/train.py --upload-only outputs/baseline/<run>   # upload best/ to its W&B run
    accelerate launch scripts/train.py ...               # multi-GPU (untested)

Writes <output_dir>/<run_name>/{config.yaml, best/, last/}.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import load_config  # noqa: E402

OVERFIT_OVERRIDES = ["model.dropout=0.0", "part1.dropout=0.0", "train.max_steps=1000", "train.warmup_steps=50",
                     "train.eval_every=100", "train.gen_eval_every=500"]


def overfit_subset(dataset, n: int, seed: int):
    """The first ``n`` examples, stratified by type (deterministic), as a dataset of the same class."""
    by_type = defaultdict(list)
    for i, ex in enumerate(dataset.examples):
        by_type[ex["diagram_type"]].append(i)
    order, rng = [], random.Random(seed)
    pools = {t: idx[:] for t, idx in by_type.items()}
    while len(order) < min(n, len(dataset)):  # round-robin over types
        for t in sorted(pools):
            if pools[t] and len(order) < n:
                order.append(pools[t].pop(0))
    rng.shuffle(order)
    return dataset.subset(order)


RUN_ARGS = "run_args.json"


def resolve_run(args) -> tuple:
    """(cfg, run_dir, overfit_n). A new run records its CLI mode in RUN_DIR/run_args.json;
    --resume reads it back, so resuming an --overfit run keeps its subset."""
    if args.resume:  # the run's own resolved config (overfit overrides included), plus any new overrides
        if args.overfit:
            raise SystemExit("--overfit can't be combined with --resume (the run's own mode is reused)")
        cfg = load_config(args.resume / "config.yaml", args.overrides)
        run_args = args.resume / RUN_ARGS
        overfit = json.loads(run_args.read_text()).get("overfit") if run_args.exists() else None
        return cfg, args.resume, overfit
    overrides = (OVERFIT_OVERRIDES if args.overfit else []) + args.overrides
    cfg = load_config(args.config, overrides)
    if args.overfit:
        cfg.wandb.tags = [*cfg.wandb.tags, "overfit"]
    name = cfg.wandb.run_name or datetime.now().strftime("%Y%m%d-%H%M%S") + ("-overfit" if args.overfit else "")
    run_dir = Path(cfg.output_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RUN_ARGS).write_text(json.dumps({"overfit": args.overfit, "config": str(args.config),
                                                "overrides": args.overrides}, indent=2))
    return cfg, run_dir, args.overfit


def upload_only(run_dir: Path) -> None:
    import wandb

    from deep_mermaid.training.checkpoint import upload_artifact

    cfg = load_config(run_dir / "config.yaml")
    meta = json.loads((run_dir / "best" / "meta.json").read_text())
    run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, id=meta.get("run_id"),
                     resume="allow", dir=str(run_dir))
    upload_artifact(run, run_dir / "best", f"model-{run.id}",
                    list(dict.fromkeys([*cfg.wandb.log_model_aliases, f"step-{meta['step']}"]))).wait()
    run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--overfit", type=int, nargs="?", const=32, default=None, metavar="N",
                    help="train and evaluate on N train examples (default 32)")
    ap.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue a run from RUN_DIR/last")
    ap.add_argument("--upload-only", type=Path, metavar="RUN_DIR", help="upload RUN_DIR/best to W&B and exit")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.lr=1e-4")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.upload_only:
        return upload_only(args.upload_only)

    cfg, run_dir, overfit = resolve_run(args)

    from deep_mermaid.data import build_datasets, load_tokenizer
    from deep_mermaid.modeling import build_model, build_part1, build_part2
    from deep_mermaid.training import train
    from deep_mermaid.training.tasks import load_head_vocab, make_task

    tokenizer = load_tokenizer(cfg.model)
    datasets = build_datasets(cfg, tokenizer)
    if overfit:
        sub = overfit_subset(datasets["train"], overfit, cfg.seed)
        datasets = {"train": sub, "val": sub}
    hv = None
    if cfg.model.arch in ("part1", "part2") and args.resume:  # the vocab the run was trained with, not the repo's
        hv = load_head_vocab(run_dir / "last")
        if hv is None:
            raise SystemExit(f"--resume: {run_dir / 'last'} has no graph_vocab.yaml")
    builders = {"part1": build_part1, "part2": build_part2}
    model = (builders[cfg.model.arch](cfg, tokenizer, hv) if cfg.model.arch in builders
             else build_model(cfg, tokenizer))
    task = make_task(cfg, tokenizer, hv)
    n_train = model.num_parameters(trainable_only=True)
    logging.info("run dir %s | trainable params %.1fM | train %d / val %d", run_dir, n_train / 1e6,
                 len(datasets["train"]), len(datasets["val"]))

    result = train(cfg, model, tokenizer, datasets, run_dir=run_dir, resume=bool(args.resume),
                   overfit=bool(overfit), task=task)
    logging.info("done: best val loss %.4f at step %s -> %s", result.best_val_loss, result.best_step, result.best_dir)

    if overfit:  # pass criteria: 05-train.md decision 10 (baseline, Part 2), plan 005 step 10 (Part 1)
        ok, msg = task.overfit_verdict(result)
        print(f"\nOVERFIT {'PASS' if ok else 'FAIL'}: {msg}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
