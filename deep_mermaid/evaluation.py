"""Final evaluation of a trained checkpoint (docs/plans/06-evaluate.md).

load_checkpoint() -> evaluate() writes predictions.jsonl + metrics.json (+ judgments.json),
and log_to_wandb() puts the numbers into the training run's W&B summary.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader

from deep_mermaid.config import Config, GenerationConfig, config_to_dict
from deep_mermaid.data.collate import Collator
from deep_mermaid.data.diagram_types import infer_diagram_type
from deep_mermaid.eval.judge import Judge, format_summary, judgment_to_dict, run_judge
from deep_mermaid.eval.mermaid_validity import validate_mermaid
from deep_mermaid.eval.metrics import METRIC_KEYS, compute_metrics, format_table
from deep_mermaid.training.checkpoint import load_best
from deep_mermaid.training.evaluation import generate_texts, pick_gen_subset, val_loss

log = logging.getLogger(__name__)


# -------------------------------------------------------------- checkpoints

def load_checkpoint(ref: Optional[str | Path] = None, *, device=None, output_dir: str | Path = "outputs/baseline",
                    model=None, api=None):
    """Return (model, cfg, meta, ckpt_dir).

    ref: a best/ folder, a run folder containing best/, a W&B artifact reference
    ("<entity>/<project>/model-<run_id>:best"), or None for the newest
    <output_dir>/*/best. ``model`` / ``api`` are injectable for tests.
    """
    if ref is None:
        found = sorted(Path(output_dir).glob("*/best/meta.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise FileNotFoundError(f"no checkpoint found under {output_dir}/*/best; pass --ckpt")
        ckpt_dir = found[-1].parent
        log.info("no --ckpt given: using the newest checkpoint, %s", ckpt_dir)
    elif Path(ref).exists():
        ckpt_dir = Path(ref)
        if (ckpt_dir / "best").is_dir():
            ckpt_dir = ckpt_dir / "best"
    else:
        if api is None:
            import wandb

            api = wandb.Api()
        artifact = api.artifact(str(ref), type="model")
        root = Path("outputs/artifacts") / re.sub(r"[^\w.-]+", "_", str(ref))
        ckpt_dir = Path(artifact.download(root=str(root)))
        log.info("downloaded %s -> %s", ref, ckpt_dir)
    model, cfg, meta = load_best(ckpt_dir, model=model, device=device)
    return model, cfg, meta, ckpt_dir


# The reported baseline setting (plan decision 1): T=1.0, seed 0, 1 sample, full split. Only this
# setting writes plain "<split>/..." keys to the W&B summary; anything else goes under "<split>@<tag>/...".
REPORTED_TAG = "t1.0-s0"


def eval_dir(ckpt_dir: str | Path, split: str, tag: str) -> Path:
    """<run dir>/eval/<split>-<tag> for a best/ folder, else <ckpt dir>/eval/... (e.g. a downloaded artifact)."""
    ckpt_dir = Path(ckpt_dir)
    base = ckpt_dir.parent if ckpt_dir.name == "best" else ckpt_dir
    return base / "eval" / f"{split}-{tag}"


def output_tag(gen_cfg: GenerationConfig, limit: Optional[int] = None) -> str:
    """Folder tag for a decoding setup, e.g. "t1.0-s0", "t0.0-s0", "t1.0-s0-n3-limit50"."""
    tag = f"t{float(gen_cfg.temperature)}-s{gen_cfg.seed}"
    if gen_cfg.top_p is not None:
        tag += f"-p{gen_cfg.top_p:g}"
    if gen_cfg.n_samples > 1:
        tag += f"-n{gen_cfg.n_samples}"
    if limit is not None:
        tag += f"-limit{limit}"
    return tag


# -------------------------------------------------------------- generation

def generate_predictions(model, dataset, tokenizer, gen_cfg: GenerationConfig, *, batch_size: int = 32,
                         device=None) -> list[dict]:
    """One record per (example, sample) in dataset order: {id, sample, text, ref, pred, diagram_type, source}.

    Sample k uses a CPU generator seeded with gen_cfg.seed + k, so results are
    reproducible and identical on any device.
    """
    device = device or next(model.parameters()).device
    idx = list(range(len(dataset)))
    records = []
    for k in range(gen_cfg.n_samples):
        gen = torch.Generator().manual_seed(gen_cfg.seed + k)
        preds = generate_texts(model, dataset, idx, tokenizer, temperature=gen_cfg.temperature,
                               top_p=gen_cfg.top_p, max_new_tokens=gen_cfg.max_new_tokens,
                               generator=gen, device=device, batch_size=batch_size)
        for ex, pred in zip(dataset.examples, preds):
            records.append({"id": ex["id"], "sample": k, "text": ex["text"], "ref": ex["code"], "pred": pred,
                            "diagram_type": ex["diagram_type"], "source": ex["source"]})
    return records


# -------------------------------------------------------------- metrics

def mean_metrics(per_sample: list[dict]) -> dict:
    """Average compute_metrics() outputs over samples; confusion counts are summed."""
    if len(per_sample) == 1:
        return per_sample[0]

    def avg(blocks: list[dict]) -> dict:
        out = {}
        for k, v in blocks[0].items():
            if k == "n":  # a count, identical across samples
                out[k] = v
                continue
            vals = [b[k] for b in blocks if b.get(k) is not None]
            out[k] = sum(vals) / len(vals) if vals and isinstance(v, (int, float)) else v
        return out

    confusion: dict[str, dict[str, int]] = {}
    for m in per_sample:
        for rt, row in m["confusion"].items():
            for pt, c in row.items():
                confusion.setdefault(rt, {})
                confusion[rt][pt] = confusion[rt].get(pt, 0) + c
    return {"overall": avg([m["overall"] for m in per_sample]),
            "per_type": {t: avg([m["per_type"][t] for m in per_sample]) for t in per_sample[0]["per_type"]},
            "confusion": confusion}


def sample_spread(per_sample: list[dict]) -> dict:
    """{metric: {"min", "max"}} of the overall metrics across samples."""
    out = {}
    for k in METRIC_KEYS:
        vals = [m["overall"][k] for m in per_sample if m["overall"].get(k) is not None]
        if vals:
            out[k] = {"min": min(vals), "max": max(vals)}
    return out


@torch.no_grad()
def split_loss(model, dataset, batch_size: int, device) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=Collator(dataset.specials))

    class _OnDevice:  # val_loss() expects batches on the model's device (accelerate does this in training)
        def __iter__(self):
            for b in loader:
                yield b.to(device)

    return val_loss(model, _OnDevice())


def evaluate(model, cfg: Config, dataset, tokenizer, *, out_dir: str | Path, meta: Optional[dict] = None,
             validate: bool = True, judge: bool = True, yes: bool = False, limit: Optional[int] = None,
             batch_size: int = 32, device=None, judge_impl: Optional[Judge] = None,
             out: Callable[[str], None] = print) -> dict:
    """Generate for ``dataset`` (a MermaidDataset), score, write files, return metrics.json's content.

    validate=True needs the Node validator (missing Node raises ValidatorError).
    judge=True runs the LLM judge behind its cost guard; missing credentials or an
    over-budget run skip it with a note in metrics["judge_status"].
    """
    device = device or next(model.parameters()).device
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if limit is not None and limit < len(dataset):
        dataset = dataset.subset(pick_gen_subset(dataset.examples, limit, cfg.generation.seed))

    loss = split_loss(model, dataset, batch_size, device)
    records = generate_predictions(model, dataset, tokenizer, cfg.generation, batch_size=batch_size, device=device)
    for r in records:
        r["pred_type"] = infer_diagram_type(r["pred"])

    n = len(dataset)
    refs = [ex["code"] for ex in dataset.examples]
    types = [ex["diagram_type"] for ex in dataset.examples]
    ref_valid = pred_valid = None
    if validate:
        results = validate_mermaid([r["pred"] for r in records] + refs, cfg.eval.validator_dir)
        for r, v in zip(records, results):
            r["valid"], r["error"] = v.valid, v.error
        pred_valid = [v.valid for v in results[:len(records)]]
        ref_valid = [v.valid for v in results[len(records):]]

    per_sample = []
    for k in range(cfg.generation.n_samples):
        chunk = slice(k * n, (k + 1) * n)
        per_sample.append(compute_metrics([r["pred"] for r in records[chunk]], refs, types,
                                          pred_valid=pred_valid[chunk] if pred_valid else None,
                                          ref_valid=ref_valid if cfg.eval.report_reference_validity else None))
    metrics = {
        "split": dataset.split, "tag": output_tag(cfg.generation, limit), "n": n, "checkpoint": meta or {},
        "generation": config_to_dict(cfg.generation), "limit": limit,
        "loss": loss["loss"], "ppl": loss["ppl"],
        "metrics": mean_metrics(per_sample),
    }
    if cfg.generation.n_samples > 1:
        metrics["sample_spread"] = sample_spread(per_sample)

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    out(f"\n{dataset.split}: loss {loss['loss']:.4f}  ppl {loss['ppl']:.2f}  ({n} examples)")
    out(format_table(metrics["metrics"]))

    judged = False
    if judge:
        run = run_judge(records, cfg.eval.judge, yes=yes, pred_valid=pred_valid, judge=judge_impl, out=out)
        metrics["judge_status"] = run.status
        if run.status == "ok":
            judged = True
            metrics["judge"] = {**run.summary, "model": cfg.eval.judge.model, "effort": cfg.eval.judge.effort,
                                "cost_usd": run.cost_usd}
            with open(out_dir / "judgments.json", "w", encoding="utf-8") as f:
                json.dump([{**judgment_to_dict(j), "sample": r["sample"]} for j, r in zip(run.judgments, records)],
                          f, indent=1)
            out("\n" + format_summary(run.summary, "Judge scores, all predictions (1-5)"))
            if "valid_only" in run.summary:
                out("\n" + format_summary(run.summary["valid_only"], "Judge scores, valid predictions only (1-5)"))
        else:
            out(f"\nLLM judge skipped ({run.status}): {run.message}\n"
                f"  Add it later: python scripts/judge.py --predictions {out_dir / 'predictions.jsonl'}")

    if not judged and (out_dir / "judgments.json").exists():
        (out_dir / "judgments.json").unlink()  # from an earlier run: would not match these predictions

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    out(f"\nwrote {out_dir / 'predictions.jsonl'} and {out_dir / 'metrics.json'}")
    return metrics


# -------------------------------------------------------------- W&B

def wandb_prefix(metrics: dict) -> str:
    """"test" for the reported setting, else e.g. "test@t0.0-s0" / "test@t1.0-s0-limit50"."""
    tag = metrics.get("tag", REPORTED_TAG)
    return metrics["split"] if tag == REPORTED_TAG else f"{metrics['split']}@{tag}"


def summary_keys(metrics: dict) -> dict:
    """Flat {"<prefix>/...": number} for the W&B run summary (prefix: see wandb_prefix)."""
    p = wandb_prefix(metrics)
    out = {f"{p}/loss": metrics["loss"], f"{p}/ppl": metrics["ppl"], f"{p}/n": metrics["n"]}
    m = metrics["metrics"]
    out.update({f"{p}/{k}": v for k, v in m["overall"].items() if isinstance(v, (int, float))})
    for t, block in m["per_type"].items():
        out.update({f"{p}/{t}/{k}": v for k, v in block.items() if isinstance(v, (int, float))})
    if "judge" in metrics:
        j = metrics["judge"]
        out.update({f"{p}/judge/{k}": v for k, v in j["overall"].items() if isinstance(v, (int, float))})
        for t, block in j["per_type"].items():
            out.update({f"{p}/judge/{t}/{k}": v for k, v in block.items() if isinstance(v, (int, float))})
    return out


def log_to_wandb(metrics: dict, records: list[dict], cfg: Config, meta: dict, *, judgments: Optional[list] = None,
                 run=None, init: Optional[Callable] = None) -> bool:
    """Write the numbers into the training run's summary and log a predictions table.

    Returns False (and does nothing) when the checkpoint has no W&B run id.
    ``run`` / ``init`` are injectable for tests.
    """
    own = False
    if run is None:
        run_id = meta.get("run_id")
        if not run_id:
            log.info("checkpoint has no W&B run id: skipping W&B")
            return False
        if init is None:
            import wandb

            init = wandb.init
        kw = {"project": cfg.wandb.project, "id": run_id, "resume": "allow"}
        if cfg.wandb.entity:
            kw["entity"] = cfg.wandb.entity
        run, own = init(**kw), True
    run.summary.update(summary_keys(metrics))
    try:
        import wandb

        overall = {}
        for j, r in zip(judgments or [], records):
            if j.get("scores"):
                overall[(r["id"], r["sample"])] = j["scores"]["overall"]
        cols = ["type", "sample", "prompt", "reference", "prediction", "valid", "judge_overall"]
        rows = [[r["diagram_type"], r["sample"], r["text"], r["ref"], r["pred"], r.get("valid"),
                 overall.get((r["id"], r["sample"]))] for r in records]
        run.log({f"{wandb_prefix(metrics)}/predictions": wandb.Table(columns=cols, data=rows)})
    finally:
        if own:
            run.finish()
    return True
