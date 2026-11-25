// Shared setup for the Node tools in this folder (validate.mjs, extract.mjs).
//
// mermaid needs a DOM in Node: without one, class/state/mindmap/gantt throw
// "DOMPurify.addHook is not a function". The globals must be set before
// mermaid is imported, so mermaid is loaded dynamically from here. Mermaid's own
// logging goes to stderr, so stdout stays pure JSONL.

import { JSDOM } from "jsdom";

export async function loadMermaid() {
  for (const level of ["log", "info", "warn", "debug", "trace"]) {
    console[level] = (...args) => process.stderr.write(args.join(" ") + "\n");
  }
  const dom = new JSDOM("<!doctype html><html><body></body></html>");
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  // Sequence `box` blocks call `new Option()` to parse colors when window.CSS is missing.
  globalThis.Option = dom.window.Option;
  const mermaid = (await import("mermaid")).default;
  mermaid.initialize({ startOnLoad: false, logLevel: "fatal" });
  return mermaid;
}

export function firstLine(err) {
  const msg = String(err?.message ?? err ?? "unknown error");
  return msg.split("\n", 1)[0].trim() || "unknown error";
}
