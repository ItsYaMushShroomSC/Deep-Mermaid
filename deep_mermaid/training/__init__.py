"""Training: accelerate loop, val/generation evaluation, checkpoints, encoder cache (PR 5)."""

from deep_mermaid.training.checkpoint import (
    BestUploader, load_best, load_last, prune_artifact_versions, save_best, save_last, upload_artifact,
)
from deep_mermaid.training.encoder_cache import CachedDataset, build_or_load, cache_key
from deep_mermaid.training.evaluation import gen_eval, pick_gen_subset, val_loss
from deep_mermaid.training.loop import TrainResult, train
from deep_mermaid.training.schedule import warmup_cosine

__all__ = [
    "BestUploader", "CachedDataset", "TrainResult", "build_or_load", "cache_key", "gen_eval", "load_best",
    "load_last", "pick_gen_subset", "prune_artifact_versions", "save_best", "save_last", "train",
    "upload_artifact", "val_loss", "warmup_cosine",
]
