// Batch Mermaid syntax validation.
//
//   stdin:  one JSON object per line   {"id": 0, "code": "graph TD\n  A --> B"}
//   stdout: one JSON object per input  {"id": 0, "valid": true, "error": null, "type": "flowchart-v2"}
//   ("type" is Mermaid's own detected diagram type; null when invalid)
//
// Output order matches input order. Every exception from mermaid.parse()
// counts as invalid; one bad diagram never stops the batch. Empty code is
// invalid. Called by deep_mermaid/eval/mermaid_validity.py.

import readline from "node:readline";
import { firstLine, loadMermaid } from "./dom.mjs";

const mermaid = await loadMermaid();

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  let id = null;
  let valid = false;
  let error = null;
  let type = null;
  try {
    const item = JSON.parse(line);
    id = item.id ?? null;
    const code = typeof item.code === "string" ? item.code : "";
    if (!code.trim()) {
      error = "empty diagram";
    } else {
      const res = await mermaid.parse(code);
      type = res?.diagramType ?? null;
      valid = true;
    }
  } catch (e) {
    error = firstLine(e);
  }
  process.stdout.write(JSON.stringify({ id, valid, error, type }) + "\n");
}
