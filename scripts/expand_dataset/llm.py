"""Claude Haiku via the Message Batches API, with an on-disk cache keyed by request.

A submitted batch id is saved next to the cache, so an interrupted run resumes polling
instead of paying for the same requests again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

MODEL = "claude-haiku-5-5"


def custom_id(key: str, attempt: int) -> str:
    """Batch custom_ids must match ^[a-zA-Z0-9_-]{1,64}$; our keys contain ':' and '/'."""
    return f"a{attempt}_{hashlib.sha1(key.encode()).hexdigest()[:20]}"


def _read(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["custom_id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r}


def run_batch(requests: dict[str, dict], cache: Path, poll_s: int = 30) -> dict[str, dict]:
    """requests: custom_id -> Messages params. Returns custom_id -> {"text", "error"} for all of them."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    done = _read(cache)
    todo = {k: v for k, v in requests.items() if k not in done}
    if not todo:
        return {k: done[k] for k in requests}

    client = anthropic.Anthropic()
    pending = cache.with_suffix(".batch.json")
    if pending.exists():
        batch_id = json.loads(pending.read_text())["id"]
        print(f"resuming batch {batch_id}")
    else:
        batch = client.messages.batches.create(requests=[
            Request(custom_id=k, params=MessageCreateParamsNonStreaming(**v)) for k, v in todo.items()])
        batch_id = batch.id
        pending.write_text(json.dumps({"id": batch_id, "n": len(todo)}))
        print(f"submitted batch {batch_id} with {len(todo)} requests")

    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"  {b.processing_status}: {c.processing} processing, {c.succeeded} succeeded, {c.errored} errored")
        time.sleep(poll_s)

    with open(cache, "a", encoding="utf-8") as f:
        for res in client.messages.batches.results(batch_id):
            row = {"custom_id": res.custom_id, "text": None, "error": None}
            if res.result.type == "succeeded":
                msg = res.result.message
                if msg.stop_reason == "refusal":
                    row["error"] = "refusal"
                elif msg.stop_reason == "max_tokens":
                    row["error"] = "max_tokens"
                else:
                    row["text"] = next((blk.text for blk in msg.content if blk.type == "text"), "").strip()
            else:
                row["error"] = res.result.type
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.unlink()
    done = _read(cache)
    return {k: done.get(k, {"custom_id": k, "text": None, "error": "missing"}) for k in requests}


def params(system: str, user: str, max_tokens: int, effort: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": max_tokens,  # Haiku 5.5 thinks by default; thinking counts toward max_tokens
        "output_config": {"effort": effort},
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user}],
    }
