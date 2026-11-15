# Mermaid validator

Checks Mermaid syntax with the real `mermaid.parse()` (no rendering), many diagrams per process.

## Setup
Requires Node ≥ 22.12.

```bash
cd tools/mermaid_validator
npm ci            # installs the exact pinned mermaid + jsdom from package-lock.json
```

## Protocol
```bash
echo '{"id": 0, "code": "graph TD\n  A --> B"}' | node validate.mjs
# {"id":0,"valid":true,"error":null}
```
- Input: one JSON object per line, `{"id": ..., "code": "..."}`.
- Output: one line per input, in the same order, `{"id": ..., "valid": bool, "error": str | null}`. `error` is the first line of the parser's message.

From Python, use `deep_mermaid.eval.validate_mermaid(codes)`.

## Pins
`mermaid` 12.3.0 and `jsdom` 29.1.1 are pinned exactly so validity numbers stay comparable across experiments. Changing them can change what counts as valid; re-run `python scripts/inspect_data.py --validate` and note the new reference-validity numbers if you do.
