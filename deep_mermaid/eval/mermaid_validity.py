"""Python wrapper around tools/mermaid_validator/validate.mjs.

One Node process per call: all inputs go in on stdin, results come back in the
same order on stdout. Setup: ``npm ci`` in the validator directory (Node >= 22.12).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_VALIDATOR_DIR = "tools/mermaid_validator"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ValidityResult:
    valid: bool
    error: str | None  # first line of the parser error; None when valid
    detected_type: str | None = None  # Mermaid's own diagramType (e.g. "flowchart-v2"); None when invalid


class ValidatorError(RuntimeError):
    """The validator itself could not run (not a syntax error in a diagram)."""


def _resolve_dir(validator_dir: str | Path) -> Path:
    p = Path(validator_dir)
    if not p.is_absolute() and not p.exists():
        p = _REPO_ROOT / p  # allow repo-relative paths from any working directory
    return p


def check_validator(validator_dir: str | Path = DEFAULT_VALIDATOR_DIR) -> Path:
    """Return the validator directory, or raise ValidatorError explaining what's missing."""
    d = _resolve_dir(validator_dir)
    if not (d / "validate.mjs").is_file():
        raise ValidatorError(f"validator not found: {d / 'validate.mjs'}")
    if shutil.which("node") is None:
        raise ValidatorError("node not found on PATH; install Node >= 22.12")
    if not (d / "node_modules" / "mermaid").is_dir():
        raise ValidatorError(f"mermaid is not installed; run `npm ci` in {d}")
    return d


def validate_mermaid(codes: list[str], validator_dir: str | Path = DEFAULT_VALIDATOR_DIR,
                     timeout_s: float = 600) -> list[ValidityResult]:
    """Validate each Mermaid string with mermaid.parse(). Results are in input order."""
    if not codes:
        return []
    d = check_validator(validator_dir)
    stdin = "".join(json.dumps({"id": i, "code": c}) + "\n" for i, c in enumerate(codes))
    try:
        proc = subprocess.run(["node", "validate.mjs"], input=stdin, capture_output=True,
                              text=True, encoding="utf-8", cwd=d, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise ValidatorError(f"validator timed out after {timeout_s}s on {len(codes)} diagrams") from e
    if proc.returncode != 0:
        raise ValidatorError(f"validator exited with {proc.returncode}: {proc.stderr.strip()[-2000:]}")

    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(codes):
        raise ValidatorError(f"validator returned {len(lines)} results for {len(codes)} inputs")
    results = []
    for i, ln in enumerate(lines):
        try:
            out = json.loads(ln)
        except json.JSONDecodeError as e:
            raise ValidatorError(f"validator wrote a non-JSON line: {ln[:200]!r}") from e
        if out.get("id") != i:
            raise ValidatorError(f"validator result {i} has id {out.get('id')!r}")
        results.append(ValidityResult(valid=bool(out["valid"]), error=out.get("error"),
                                      detected_type=out.get("type")))
    return results
