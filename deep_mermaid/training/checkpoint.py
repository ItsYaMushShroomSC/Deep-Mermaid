"""Checkpoints on disk and in W&B (docs/plans/05-train.md, decisions 7 and 8).

best/  model.safetensors (bridge + decoder) + config.yaml + meta.json -> everything PR 6 needs
last/  trainable weights + optimizer/scheduler/RNG/step, for --resume (no frozen encoder)

Both are written to a temporary folder and then swapped in, so a crash mid-write
never leaves a half-written checkpoint behind.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import load_file, save_file

from deep_mermaid.config import Config, load_config, save_config

log = logging.getLogger(__name__)

WEIGHTS = "model.safetensors"
TRAIN_STATE = "train_state.pt"



def _swap_in(tmp: Path, final: Path) -> None:
    """Replace a checkpoint, retaining the previous one during the swap."""
    old = final.with_name(final.name + ".old")

    # Remove a stale backup left by an earlier interrupted save.
    # The current final/ checkpoint is still intact here.
    if old.exists():
        shutil.rmtree(old)

    # Preserve the previous complete checkpoint until the new one is installed.
    if final.exists():
        final.rename(old)

    try:
        tmp.rename(final)
    except Exception:
        # Restore the previous checkpoint if installing the new one fails.
        if old.exists() and not final.exists():
            old.rename(final)
        raise

    # New checkpoint is now in place.
    if old.exists():
        shutil.rmtree(old)


def _weights(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in model.trainable_state_dict().items()}


# ------------------------------------------------------------------ best/

def save_best(model, cfg: Config, path: str | Path, meta: dict, extra_files: Optional[dict[str, str]] = None) -> None:
    """extra_files: {name: text} written next to the weights (e.g. Part 1's graph_vocab.yaml)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(_weights(model), tmp / WEIGHTS)
    save_config(cfg, tmp / "config.yaml")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    for name, text in (extra_files or {}).items():
        (tmp / name).write_text(text, encoding="utf-8")
    _swap_in(tmp, path)


def load_best(path: str | Path, model=None, tokenizer=None, device=None):
    """Return (model, cfg, meta). Builds the model from config.yaml unless one is passed in."""
    path = Path(path)
    cfg = load_config(path / "config.yaml")
    meta = json.loads((path / "meta.json").read_text())
    if model is None:
        from deep_mermaid.data import load_tokenizer
        from deep_mermaid.modeling import build_model, build_part1, build_part2

        tokenizer = tokenizer or load_tokenizer(cfg.model)
        if cfg.model.arch in ("part1", "part2"):  # sized by the vocab saved with the checkpoint, not the repo's
            from deep_mermaid.graph.head_vocab import HeadVocab

            build = build_part1 if cfg.model.arch == "part1" else build_part2
            model = build(cfg, tokenizer, HeadVocab.load(path / "graph_vocab.yaml"))
        else:
            model = build_model(cfg, tokenizer)
    model.load_trainable_state_dict(load_file(path / WEIGHTS))
    if device is not None:
        model.to(device)
    return model, cfg, meta


# ------------------------------------------------------------------ last/

def _rng_state(loader_gen: Optional[torch.Generator]) -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if loader_gen is not None:
        state["loader"] = loader_gen.get_state()
    return state


def _set_rng_state(state: dict, loader_gen: Optional[torch.Generator]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "numpy" in state:
        import numpy as np

        np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "loader" in state and loader_gen is not None:
        loader_gen.set_state(state["loader"])


def save_last(model, optimizer, scheduler, state: dict, path: str | Path,
              loader_gen: Optional[torch.Generator] = None, extra_files: Optional[dict[str, str]] = None) -> None:
    """state: step, best_val_loss, best_step, run_id, ... (JSON-able). extra_files as in save_best."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_file(_weights(model), tmp / WEIGHTS)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": _rng_state(loader_gen)}, tmp / TRAIN_STATE)
    (tmp / "meta.json").write_text(json.dumps(state, indent=2))
    for name, text in (extra_files or {}).items():
        (tmp / name).write_text(text, encoding="utf-8")
    _swap_in(tmp, path)


def read_last_meta(path: str | Path) -> Optional[dict]:
    p = Path(path) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_last(path: str | Path, model, optimizer, scheduler, loader_gen: Optional[torch.Generator] = None) -> dict:
    path = Path(path)
    model.load_trainable_state_dict(load_file(path / WEIGHTS))
    blob = torch.load(path / TRAIN_STATE, weights_only=False)  # our own file: RNG states aren't plain tensors
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    _set_rng_state(blob["rng"], loader_gen)
    return json.loads((path / "meta.json").read_text())


# ---------------------------------------------------------------- W&B

def upload_artifact(run, path: str | Path, name: str, aliases: list[str]):
    """Log ``path`` (a best/ folder) as a model artifact in ``run``. Uploads in the background."""
    import wandb

    meta = json.loads((Path(path) / "meta.json").read_text())
    artifact = wandb.Artifact(name, type="model", metadata=meta)
    # policy="mutable" copies the files to a staging area first, so best/ can be
    # overwritten by the next improvement while this version is still uploading.
    artifact.add_dir(str(path), policy="mutable")
    return run.log_artifact(artifact, aliases=aliases)


def prune_artifact_versions(run, name: str, keep_alias: str = "best", api=None) -> int:
    """Delete versions of ``name`` in the run's project that don't carry ``keep_alias``."""
    if api is None:
        import wandb

        api = wandb.Api()
    deleted = 0
    for version in api.artifacts("model", f"{run.entity}/{run.project}/{name}"):
        if keep_alias not in version.aliases:
            version.delete(delete_aliases=True)
            deleted += 1
    return deleted


class BestUploader:
    """Uploads best/ when it improved and at least ``every`` steps passed since the last upload."""

    def __init__(self, run, name: str, every: int, aliases: list[str], enabled: bool = True):
        self.run, self.name, self.every, self.aliases = run, name, every, list(aliases)
        self.enabled = enabled and run is not None
        self.uploaded_best_step: Optional[int] = None
        self.last_upload_at: Optional[int] = None
        self.logged: list = []

    def maybe_upload(self, best_dir: Path, best_step: Optional[int], step: int, force: bool = False) -> bool:
        if not self.enabled or best_step is None or best_step == self.uploaded_best_step:
            return False
        if not force and self.last_upload_at is not None and step - self.last_upload_at < self.every:
            return False
        aliases = list(dict.fromkeys([*self.aliases, f"step-{best_step}"]))
        self.logged.append(upload_artifact(self.run, best_dir, self.name, aliases))
        self.uploaded_best_step, self.last_upload_at = best_step, step
        log.info("uploaded best/ (step %d) to W&B as %s %s", best_step, self.name, aliases)
        return True

    def finish(self, keep_old_versions: bool, api=None) -> None:
        if not self.enabled or not self.logged:
            return
        for art in self.logged:
            if hasattr(art, "wait"):
                art.wait()
        if not keep_old_versions:
            n = prune_artifact_versions(self.run, self.name, "best", api=api)
            log.info("deleted %d superseded model version(s) of %s", n, self.name)
