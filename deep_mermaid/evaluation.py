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
from deep_mermaid.eval.mermaid_validity import ValidatorError, validate_mermaid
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
    ckpt_dir = resolve_checkpoint(ref, output_dir=output_dir, api=api)
    model, cfg, meta = load_best(ckpt_dir, model=model, device=device)
    return model, cfg, meta, ckpt_dir


def resolve_checkpoint(ref: Optional[str | Path] = None, *, output_dir: str | Path = "outputs/baseline",
                       api=None) -> Path:
    """A local best/ folder for ``ref``: a best/ folder, a run folder containing best/, a W&B artifact
    reference ("<entity>/<project>/model-<run_id>:best", downloaded to outputs/artifacts/), or None for
    the newest <output_dir>/*/best."""
    if ref is None:
        found = sorted(Path(output_dir).glob("*/best/meta.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise FileNotFoundError(f"no checkpoint found under {output_dir}/*/best; pass --ckpt")
        log.info("no --ckpt given: using the newest checkpoint, %s", found[-1].parent)
        return found[-1].parent
    if Path(ref).exists():
        d = Path(ref)
        return d / "best" if (d / "best").is_dir() else d
    if api is None:
        import wandb

        api = wandb.Api()
    artifact = api.artifact(str(ref), type="model")
    root = Path("outputs/artifacts") / re.sub(r"[^\w.-]+", "_", str(ref))
    d = Path(artifact.download(root=str(root)))
    log.info("downloaded %s -> %s", ref, d)
    return d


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
    model.eval()
    dataset = limit_dataset(dataset, cfg, limit)
    loss = split_loss(model, dataset, batch_size, device)
    records = generate_predictions(model, dataset, tokenizer, cfg.generation, batch_size=batch_size, device=device)
    return score_records(records, cfg, dataset, out_dir=out_dir, meta=meta, extra={"loss": loss["loss"],
                         "ppl": loss["ppl"]}, validate=validate, judge=judge, yes=yes, limit=limit,
                         judge_impl=judge_impl, out=out)


def evaluate_pipeline(pipeline, cfg: Config, dataset, tokenizer, *, out_dir: str | Path, validate: bool = True,
                      judge: bool = True, yes: bool = False, limit: Optional[int] = None, gold_type: bool = False,
                      batch_size: int = 32, device=None, judge_impl: Optional[Judge] = None,
                      out: Callable[[str], None] = print, graphs: str = "predicted") -> dict:
    """The full structure-aware model (deep_mermaid/pipeline.py) through the same scoring as the baseline
    (plan 007). No loss or perplexity: Part 1 and Part 2 have separate losses (their best val losses are
    in metrics["checkpoint"]). metrics["pipeline"] holds graph statuses and Part 1's type accuracy.
    ``graphs``: render Part 1's graphs (``predicted``), the gold ones or type-only ones (plan 008)."""
    from deep_mermaid.pipeline import pipeline_health

    dataset = limit_dataset(dataset, cfg, limit)
    records = pipeline.generate(dataset, tokenizer, cfg.generation, threshold=cfg.part1.exist_threshold,
                                gold_type=gold_type, batch_size=batch_size, device=device, graphs=graphs)
    health = pipeline_health(records)
    o = health["overall"]
    out(f"\npipeline: Part 1 type accuracy {100 * o['graph_type_acc']:.1f}%, "
        f"graphs cut {o['cut']}, unserializable {o['unserializable']} (of {o['n']})")
    return score_records(records, cfg, dataset, out_dir=out_dir, meta=pipeline.meta(),
                         extra={"pipeline": health, "gold_type": gold_type, "graphs": graphs}, validate=validate,
                         judge=judge,
                         yes=yes, limit=limit, judge_impl=judge_impl, out=out)


RESCORE_KEEP = ("loss", "ppl", "pipeline", "gold_type", "graphs")
_SCORED_FIELDS = ("valid", "error", "pred_type", "pred_renamed", "renamed")


class RecordsDataset:
    """What score_records needs from a dataset, rebuilt from saved predictions (sample 0 rows)."""

    def __init__(self, records: list[dict], split: str):
        self.split = split
        self.examples = [{"id": r["id"], "text": r["text"], "code": r["ref"], "diagram_type": r["diagram_type"],
                          "source": r.get("source"), **({"code_renamed": r["ref_renamed"]}
                                                        if r.get("ref_renamed") else {})}
                         for r in records if r.get("sample", 0) == 0]

    def __len__(self):
        return len(self.examples)


def rescore(eval_dir: str | Path, cfg: Config, *, validate: bool = True, judge: bool = False, yes: bool = False,
            out: Callable[[str], None] = print) -> dict:
    """Score an eval folder's predictions.jsonl again, without generating: e.g. predictions made on a GPU
    machine without Node (--no-validate), scored where the validator is installed. Generation settings,
    checkpoint info, loss and pipeline health come from the folder's metrics.json; ``cfg`` gives eval.*
    (validator, judge). References are the saved ones (``ref``, ``ref_renamed``)."""
    eval_dir = Path(eval_dir)
    old = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    with open(eval_dir / "predictions.jsonl", encoding="utf-8") as f:
        records = [{k: v for k, v in json.loads(line).items() if k not in _SCORED_FIELDS} for line in f if line.strip()]
    dataset = RecordsDataset(records, old["split"])
    if len(records) != len(dataset) * max(1, old["generation"].get("n_samples", 1)):
        raise ValueError(f"{eval_dir}: {len(records)} predictions for {len(dataset)} examples and "
                         f"n_samples={old['generation'].get('n_samples')}")
    from deep_mermaid.config import config_from_dict

    cfg = config_from_dict({**config_to_dict(cfg), "generation": old["generation"]})
    return score_records(records, cfg, dataset, out_dir=eval_dir, meta=old.get("checkpoint"),
                         extra={k: old[k] for k in RESCORE_KEEP if k in old}, validate=validate, judge=judge,
                         yes=yes, limit=old.get("limit"), out=out)


def limit_dataset(dataset, cfg: Config, limit: Optional[int]):
    """The ``limit`` examples evaluate() scores, spread across types (the whole dataset when None)."""
    if limit is not None and limit < len(dataset):
        return dataset.subset(pick_gen_subset(dataset.examples, limit, cfg.generation.seed))
    return dataset


def rename_codes(codes: list[str], validator_dir) -> Optional[tuple[list[str], list[bool]]]:
    """canonicalize_ids() on each code: (renamed code, renamed ok). Code that can't be renamed
    (it doesn't parse, or the check fails) comes back as written. None when Node isn't available."""
    from deep_mermaid.graph.canonical import canonicalize_ids

    if not codes:
        return [], []
    try:
        res = canonicalize_ids(codes, validator_dir=validator_dir)
    except ValidatorError as e:
        log.warning("can't rename IDs (%s): text metrics fall back to raw code", e)
        return None
    return [r.code for r in res], [r.ok for r in res]


def rename_rates(ok: list[bool], valid: Optional[list[bool]], types: list[str]) -> dict:
    """Share of predictions renamed, and of those scored as written, overall and per reference type."""
    def block(idx: list[int]) -> dict:
        n = max(len(idx), 1)
        b = {"n": len(idx), "renamed": sum(ok[i] for i in idx) / n}
        if valid is not None:
            b["invalid_as_written"] = sum((not ok[i]) and (not valid[i]) for i in idx) / n
            b["valid_not_renamed"] = sum((not ok[i]) and valid[i] for i in idx) / n
        return b

    by_type: dict[str, list[int]] = {}
    for i, t in enumerate(types):
        by_type.setdefault(t, []).append(i)
    return {"overall": block(list(range(len(ok)))), "per_type": {t: block(ix) for t, ix in sorted(by_type.items())}}


def score_records(records: list[dict], cfg: Config, dataset, *, out_dir: str | Path, meta: Optional[dict] = None,
                  extra: Optional[dict] = None, validate: bool = True, judge: bool = True, yes: bool = False,
                  limit: Optional[int] = None, judge_impl: Optional[Judge] = None,
                  out: Callable[[str], None] = print) -> dict:
    """Score predictions from any model (one record per (example, sample), dataset order, sample-major),
    write predictions.jsonl / metrics.json (/ judgments.json), return metrics.json's content.

    Text metrics (plan 007; architecture §6): metrics["metrics"] scores BLEU/chrF/exact match on renamed
    code: every prediction goes through canonicalize_ids() and is compared with the renamed reference
    (``code_renamed`` when the dataset has it, else the reference renamed here). Validity is the raw
    prediction's. metrics["metrics_raw"] is raw prediction vs raw reference (the appendix numbers).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(dataset)
    n_samples = len(records) // max(n, 1)
    for r in records:
        r["pred_type"] = infer_diagram_type(r["pred"])

    refs = [ex["code"] for ex in dataset.examples]
    types = [ex["diagram_type"] for ex in dataset.examples]
    ref_valid = pred_valid = None
    if validate:
        results = validate_mermaid([r["pred"] for r in records] + refs, cfg.eval.validator_dir)
        for r, v in zip(records, results):
            r["valid"], r["error"] = v.valid, v.error
        pred_valid = [v.valid for v in results[:len(records)]]
        ref_valid = [v.valid for v in results[len(records):]]

    stored = [ex.get("code_renamed") for ex in dataset.examples]
    for k, r in enumerate(records):  # kept so the predictions can be re-scored without the dataset (rescore)
        if stored[k % n]:
            r["ref_renamed"] = stored[k % n]
    todo = [i for i, s in enumerate(stored) if not s]  # references without a stored renamed version
    renamed = rename_codes([r["pred"] for r in records] + [refs[i] for i in todo], cfg.eval.validator_dir)
    rename = None
    if renamed is not None:
        codes, ok = renamed
        for r, c, k in zip(records, codes, ok):
            r["pred_renamed"], r["renamed"] = c, k
        refs_renamed = list(stored)
        for j, i in enumerate(todo):
            refs_renamed[i] = codes[len(records) + j]
        for k, r in enumerate(records):
            r["ref_renamed"] = refs_renamed[k % n]
        rename = rename_rates(ok[:len(records)], pred_valid, types * n_samples)
        rename["refs_renamed_here"] = len(todo)

    def per_sample_metrics(preds: list[str], ref_list: list[str]) -> list[dict]:
        ms = []
        for k in range(n_samples):
            chunk = slice(k * n, (k + 1) * n)
            ms.append(compute_metrics(preds[chunk], ref_list, types,
                                      pred_valid=pred_valid[chunk] if pred_valid else None,
                                      ref_valid=ref_valid if cfg.eval.report_reference_validity else None))
        return ms

    raw = per_sample_metrics([r["pred"] for r in records], refs)
    headline = raw if rename is None else per_sample_metrics([r["pred_renamed"] for r in records], refs_renamed)
    metrics = {
        "split": dataset.split, "tag": output_tag(cfg.generation, limit), "n": n, "checkpoint": meta or {},
        "generation": config_to_dict(cfg.generation), "limit": limit,
        **(extra or {}),
        "text_metrics_on": "raw" if rename is None else "renamed",
        "metrics": mean_metrics(headline),
        "metrics_raw": mean_metrics(raw),
        "rename": rename,
    }
    if n_samples > 1:
        metrics["sample_spread"] = sample_spread(headline)

    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    head = f"\n{dataset.split}: {n} examples"
    if metrics.get("loss") is not None:
        head += f"  loss {metrics['loss']:.4f}"
    if metrics.get("ppl") is not None:
        head += f"  ppl {metrics['ppl']:.2f}"
    out(head)
    out(f"text metrics on {metrics['text_metrics_on']} code")
    out(format_table(metrics["metrics"]))
    if rename is not None:
        out(f"renamed: {100 * rename['overall']['renamed']:.1f}% of predictions (the rest are scored as written)")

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
    """Flat {"<prefix>/...": number} for the W&B run summary (prefix: see wandb_prefix).

    Text metrics under <prefix>/ are the headline ones (renamed code when available); the raw-code
    numbers go under <prefix>/raw/, rename rates under <prefix>/rename/, pipeline health under
    <prefix>/pipeline/."""
    p = wandb_prefix(metrics)
    out = {f"{p}/n": metrics["n"]}
    out.update({f"{p}/{k}": metrics[k] for k in ("loss", "ppl") if metrics.get(k) is not None})

    def blocks(prefix: str, m: dict) -> None:
        out.update({f"{prefix}/{k}": v for k, v in m["overall"].items() if isinstance(v, (int, float))})
        for t, block in m["per_type"].items():
            out.update({f"{prefix}/{t}/{k}": v for k, v in block.items() if isinstance(v, (int, float))})

    blocks(p, metrics["metrics"])
    if metrics.get("metrics_raw") is not None and metrics.get("text_metrics_on") == "renamed":
        blocks(f"{p}/raw", metrics["metrics_raw"])
    for key in ("rename", "pipeline"):
        if metrics.get(key):
            blocks(f"{p}/{key}", metrics[key])
    if "judge" in metrics:
        blocks(f"{p}/judge", metrics["judge"])
    return out


def log_to_wandb(metrics: dict, records: list[dict], cfg: Config, meta: dict, *, judgments: Optional[list] = None,
                 run=None, init: Optional[Callable] = None) -> bool:
    """Write the numbers into the training run's summary and log a predictions table.

    The full structure-aware model (meta["pipeline"]) has no single training run: it gets a new
    run (job type eval-pipeline) whose config names both checkpoints. Otherwise returns False
    (and does nothing) when the checkpoint has no W&B run id.
    ``run`` / ``init`` are injectable for tests.
    """
    own = False
    if run is None:
        kw = {"project": cfg.wandb.project}
        if cfg.wandb.entity:
            kw["entity"] = cfg.wandb.entity
        if meta.get("pipeline"):  # no single training run: a new eval run that names both checkpoints
            kw.update(job_type="eval-pipeline", tags=["pipeline"],
                      config={"part1": meta.get("part1"), "part2": meta.get("part2"),
                              "generation": config_to_dict(cfg.generation)})
        elif meta.get("run_id"):
            kw.update(id=meta["run_id"], resume="allow")
        else:
            log.info("checkpoint has no W&B run id: skipping W&B")
            return False
        if init is None:
            import wandb

            init = wandb.init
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
