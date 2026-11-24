// Batch Mermaid syntax validation.
//
//   stdin:  one JSON object per line   {"id": 0, "code": "graph TD\n  A --> B"}
//   stdout: one JSON object per input  {"id": 0, "valid": true, "error": null, "type": "flowchart-v2"}
//   ("type" is Mermaid's own detected diagram type; null when invalid)
//
// Output order matches input order. Every exception from mermaid.parse()
// counts as invalid; one bad diagram never stops the batch. Empty code is
// invalid. Mermaid's own logging is redirected to stderr so stdout stays
// pure JSONL. Called by deep_mermaid/eval/mermaid_validity.py.

import readline from "node:readline";
import { JSDOM } from "jsdom";

// Keep stdout for results only.
for (const level of ["log", "info", "warn", "debug", "trace"]) {
  console[level] = (...args) => process.stderr.write(args.join(" ") + "\n");
}

// mermaid.parse() needs a DOM in Node: without one, class/state/mindmap/gantt
// throw "DOMPurify.addHook is not a function". Must be set before importing.
const dom = new JSDOM("<!doctype html><html><body></body></html>");
globalThis.window = dom.window;
globalThis.document = dom.window.document;
// Sequence `box` blocks call `new Option()` to parse colors when window.CSS is missing.
globalThis.Option = dom.window.Option;

const mermaid = (await import("mermaid")).default;
mermaid.initialize({ startOnLoad: false, logLevel: "fatal" });

function firstLine(err) {
  const msg = String(err?.message ?? err ?? "unknown error");
  return msg.split("\n", 1)[0].trim() || "unknown error";
}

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
