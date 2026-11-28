"""The training loop (docs/plans/05-train.md), shared by every model (structured plan 005, decision 3).

Everything model-specific (data, loss call, validation, generation check,
extra checkpoint files) comes from a task in tasks.py, picked from model.arch by default.

A "step" is one optimizer update; max_steps, warmup_steps, eval_every,
gen_eval_every, log_every and wandb.upload_every all count updates. Every run
trains for the full max_steps (no early stopping); best/ keeps the lowest val loss.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from deep_mermaid.config import Config, config_to_dict, save_config
from deep_mermaid.training.checkpoint import BestUploader, load_last, read_last_meta, save_best, save_last
from deep_mermaid.training.evaluation import pick_gen_subset
from deep_mermaid.training.schedule import warmup_cosine
from deep_mermaid.training.tasks import make_task
from deep_mermaid.utils import set_seed

log = logging.getLogger(__name__)


@dataclass
class TrainResult:
    best_dir: Path
    best_val_loss: float
    best_step: Optional[int]
    last_step: int
    run_id: Optional[str]
    val_history: list[tuple[int, float]] = field(default_factory=list)
    gen_metrics: Optional[dict] = None  # the last generation check


def param_groups(model, weight_decay: float) -> list[dict]:
    """Weight decay on matrices only: no decay for biases, LayerNorms and embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or name.endswith("_emb.weight") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def wandb_init_kwargs(cfg: Config, run_dir: Path, run_id: Optional[str]) -> dict:
    kw = {"name": cfg.wandb.run_name or run_dir.name, "tags": list(cfg.wandb.tags), "dir": str(run_dir)}
    if cfg.wandb.entity:
        kw["entity"] = cfg.wandb.entity
    if run_id:  # --resume: keep logging to the same run
        kw.update(id=run_id, resume="allow")
    return kw


def _flatten_gen(metrics: dict) -> dict:
    out = {f"gen/{k}": v for k, v in metrics["overall"].items()}
    for t, m in metrics["per_type"].items():
        out.update({f"gen/{t}/{k}": v for k, v in m.items()})
    return out


def train(cfg: Config, model, tokenizer, datasets: dict, *, run_dir: str | Path, resume: bool = False,
          overfit: bool = False, cpu: bool = False, wandb_run=None, stop_at: Optional[int] = None,
          task=None) -> TrainResult:
    """Train ``model`` on datasets["train"], evaluating on datasets["val"].

    task: what's model-specific (tasks.py); None -> make_task(cfg) (by model.arch)

    cpu: force CPU (tests). wandb_run: use this run for model uploads instead of the
    tracker's (tests). stop_at: stop after this many steps without finishing the
    schedule, as if interrupted (tests / time-boxed runs).
    """
    from accelerate import Accelerator

    tc = cfg.train
    task = task or make_task(cfg, tokenizer)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    mixed = tc.mixed_precision if (torch.cuda.is_available() and not cpu) else "no"
    log_with = None if tc.log_with == "none" else tc.log_with
    accelerator = Accelerator(mixed_precision=mixed, gradient_accumulation_steps=tc.grad_accum,
                              log_with=log_with, project_dir=str(run_dir), cpu=cpu)
    main = accelerator.is_main_process
    set_seed(cfg.seed)

    last_meta = read_last_meta(run_dir / "last") if resume else None
    if resume and last_meta is None:
        raise FileNotFoundError(f"--resume: no checkpoint in {run_dir / 'last'}")
    if main:
        save_config(cfg, run_dir / "config.yaml")

    # ---- data (with the frozen-encoder cache)
    val_ds = datasets["val"]
    train_items, val_items, collate = task.prepare(model, datasets, accelerator)
    loader_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_items, batch_size=tc.batch_size, shuffle=True, generator=loader_gen,
                              collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_items, batch_size=tc.batch_size, shuffle=False, collate_fn=collate, num_workers=0)

    # ---- optimizer + schedule (scheduler NOT prepared: stepped once per update by hand)
    optimizer = torch.optim.AdamW(param_groups(model, tc.weight_decay), lr=tc.lr, betas=tuple(tc.betas))
    scheduler = LambdaLR(optimizer, lambda s: warmup_cosine(s, tc.warmup_steps, tc.max_steps))
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
    unwrapped = accelerator.unwrap_model(model)

    step, best_val, best_step, history = 0, float("inf"), None, []
    if last_meta is not None:
        load_last(run_dir / "last", unwrapped, optimizer, scheduler, loader_gen)
        step, best_step = last_meta["step"], last_meta["best_step"]
        best_val = last_meta["best_val_loss"] if last_meta["best_val_loss"] is not None else float("inf")
        history = [tuple(h) for h in last_meta.get("val_history", [])]
        log.info("resumed from step %d (best val loss %.4f at step %s)", step, best_val, best_step)

    # ---- trackers
    run = None
    if log_with:
        init_kwargs = {"wandb": wandb_init_kwargs(cfg, run_dir, last_meta and last_meta.get("run_id"))}
        accelerator.init_trackers(cfg.wandb.project if log_with == "wandb" else run_dir.name,
                                  config=config_to_dict(cfg), init_kwargs=init_kwargs)
        if log_with == "wandb":
            run = accelerator.get_tracker("wandb", unwrap=True)
    run_id = getattr(run, "id", None)
    upload_run = wandb_run if wandb_run is not None else run
    uploader = BestUploader(upload_run, f"model-{getattr(upload_run, 'id', run_id) or run_dir.name}",
                            cfg.wandb.upload_every, cfg.wandb.log_model_aliases,
                            enabled=main and cfg.wandb.log_model)

    gen_idx = (list(range(len(val_ds))) if overfit
               else pick_gen_subset(val_ds.examples, tc.gen_eval_samples, cfg.seed))
    best_dir, gen_metrics = run_dir / "best", None

    def batches():
        while True:
            yield from train_loader

    def evaluate():
        nonlocal best_val, best_step
        v = task.val_metrics(model, val_loader, accelerator)
        history.append((step, v["loss"]))
        improved = v["loss"] < best_val
        if improved:
            best_val, best_step = v["loss"], step
        accelerator.log({**{f"val/{k}": x for k, x in v.items()}, "val/best_loss": best_val}, step=step)
        extra = "".join(f"  {k} {x:.4f}" for k, x in v.items() if k != "loss")
        log.info("step %d  val loss %.4f%s%s", step, v["loss"], extra, "  (best)" if improved else "")
        if main:
            meta = {"step": step, "val_loss": v["loss"], "encoder": cfg.model.encoder_name,
                    "tokenizer": cfg.model.encoder_name, "run_id": run_id}
            if improved:
                save_best(unwrapped, cfg, best_dir, meta, extra_files=task.best_files(unwrapped))
            save_last(unwrapped, optimizer, scheduler,
                      {"step": step, "best_val_loss": None if best_val == float("inf") else best_val,
                       "best_step": best_step, "run_id": run_id, "val_history": history},
                      run_dir / "last", loader_gen, extra_files=task.best_files(unwrapped))
            uploader.maybe_upload(best_dir, best_step, step)
        accelerator.wait_for_everyone()

    def generation_check():
        nonlocal gen_metrics
        if not main:
            return
        t0 = time.time()
        metrics, samples = task.gen_check(unwrapped, gen_idx, overfit, accelerator.device)
        gen_metrics = metrics
        accelerator.log(_flatten_gen(metrics), step=step)
        if run is not None:
            import wandb

            cols = list(samples[0]) if samples else []
            run.log({"gen/samples": wandb.Table(columns=cols, data=[list(s.values()) for s in samples])}, step=step)
        log.info("step %d  generation check (%d examples, %.0fs)\n%s",
                 step, len(gen_idx), time.time() - t0, task.format(metrics))

    # ---- loop
    model.train()
    it = batches()
    # Running loss stays on the device; .item() only at log time (no CPU-GPU sync every batch).
    running, n_running, t_start = torch.zeros((), device=accelerator.device), 0, time.time()
    # model-reported loss parts (Part 1): sum and number of micro-batches that reported each one
    running_parts: dict[str, torch.Tensor] = {}
    part_counts: dict[str, int] = {}
    try:
        while step < tc.max_steps and (stop_at is None or step < stop_at):
            batch = next(it)
            with accelerator.accumulate(model):
                loss, parts = task.loss(model, batch)
                accelerator.backward(loss)
                grad_norm = None
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), tc.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
            running += loss.detach().float()
            for k, v in parts.items():
                running_parts[k] = running_parts.get(k, 0.0) + v.float()
                part_counts[k] = part_counts.get(k, 0) + 1
            n_running += 1
            if not accelerator.sync_gradients:
                continue
            step += 1
            scheduler.step()

            if step % tc.log_every == 0 or step == tc.max_steps:
                lr = scheduler.get_last_lr()[0]
                train_loss = (running / n_running).item()
                accelerator.log({"train/loss": train_loss, "train/lr": lr,
                                 "train/grad_norm": float(grad_norm) if grad_norm is not None else None,
                                 **{f"train/{k}": (v / part_counts[k]).item() for k, v in running_parts.items()}},
                                step=step)
                log.info("step %d/%d  loss %.4f  lr %.2e  (%.2fs/step)", step, tc.max_steps,
                         train_loss, lr, (time.time() - t_start) / tc.log_every)
                running, n_running, t_start = torch.zeros_like(running), 0, time.time()
                running_parts, part_counts = {}, {}
            if step % tc.eval_every == 0 or step == tc.max_steps:
                evaluate()
            if step % tc.gen_eval_every == 0 or step == tc.max_steps:
                generation_check()
                model.train()
    finally:
        if main:
            try:  # final upload (also after Ctrl-C / an exception) if best/ changed since the last one
                uploader.maybe_upload(best_dir, best_step, step, force=True)
                uploader.finish(cfg.wandb.keep_old_versions)
            except Exception:
                log.exception("final W&B model upload failed; best/ is on disk: %s", best_dir)
        accelerator.end_training()

    return TrainResult(best_dir=best_dir, best_val_loss=best_val, best_step=best_step, last_step=step,
                       run_id=run_id, val_history=history, gen_metrics=gen_metrics)
