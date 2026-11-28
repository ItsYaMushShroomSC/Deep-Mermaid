// Batch graph extraction: dumps the parts of Mermaid's parsed diagram that
// deep_mermaid/graph/extract.py maps to our graph schema.
//
//   stdin:  {"id": 0, "code": "...", "tokens": false}
//   stdout: {"id": 0, "type": "flowchart", "raw": {...}, "tokens": null, "error": null}
//
// - type: our canonical diagram type, or "unsupported:<mermaid type>".
// - raw: plain JSON (Maps/Sets converted), only the fields we use. All mapping
//   to our vocabulary happens in Python, so this file stays a thin dump.
// - tokens (only when requested): [[token name, text, char offset], ...] from
//   the diagram's own lexer. canonicalize_ids() uses them to find ID positions.
// Output order matches input order; one bad diagram never stops the batch.
// mermaid.mermaidAPI.getDiagramFromText(...).db is an undocumented API, pinned
// by package-lock.json; tests/test_graph_extract.py snapshots its output.

import readline from "node:readline";
import { firstLine, loadMermaid } from "./dom.mjs";

const mermaid = await loadMermaid();

const plain = (x) =>
  JSON.parse(JSON.stringify(x ?? null, (_k, v) =>
    v instanceof Map ? Object.fromEntries(v) : v instanceof Set ? [...v] : v));

function mindmapNode(n) {
  return {
    nodeId: n.nodeId ?? null,
    descr: n.descr ?? "",
    type: n.type ?? 0,
    icon: n.icon ?? null,
    class: n.class ?? null,
    children: (n.children ?? []).map(mindmapNode),
  };
}

const DUMPERS = {
  flowchart: (db) => ({
    direction: db.getDirection() ?? null,
    vertices: [...db.getVertices().values()].map((v) => ({
      id: v.id, text: v.text ?? "", type: v.type ?? null, labelType: v.labelType ?? null,
    })),
    edges: db.getEdges().map((e) => ({
      start: e.start, end: e.end, type: e.type ?? null, stroke: e.stroke ?? null,
      length: e.length ?? 1, text: e.text ?? "",
    })),
    subgraphs: db.getSubGraphs().map((s) => ({ id: s.id, title: s.title ?? "", nodes: [...s.nodes] })),
  }),
  stateDiagram: (db) => ({ direction: db.getDirection?.() ?? null, root: plain(db.getRootDocV2()) }),
  mindmap: (db) => ({ root: db.getMindmap() ? mindmapNode(db.getMindmap()) : null }),
  sequenceDiagram: (db) => ({
    actors: db.getActorKeys().map((k) => {
      const a = db.getActor(k);
      return { name: a.name, description: a.description ?? a.name, type: a.type ?? "participant" };
    }),
    // One flat list: messages plus block markers, notes, activations, autonumber.
    messages: db.getMessages().map((m) => ({
      from: m.from ?? null, to: m.to ?? null, type: m.type,
      message: typeof m.message === "string" ? m.message : "",
    })),
    boxes: (db.getBoxes?.() ?? []).length,
    created: Object.keys(plain(db.getCreatedActors?.()) ?? {}).length,
    destroyed: Object.keys(plain(db.getDestroyedActors?.()) ?? {}).length,
  }),
  classDiagram: (db) => ({
    direction: db.getDirection?.() ?? null,
    classes: Object.values(plain(db.getClasses())).map((c) => ({
      id: c.id, label: c.label ?? c.id, type: c.type ?? "", annotations: c.annotations ?? [],
      members: (c.members ?? []).map((m) => ({ visibility: m.visibility ?? "", id: m.id ?? "", classifier: m.classifier ?? "" })),
      methods: (c.methods ?? []).map((m) => ({
        visibility: m.visibility ?? "", id: m.id ?? "", parameters: m.parameters ?? "",
        returnType: m.returnType ?? "", classifier: m.classifier ?? "",
      })),
    })),
    relations: db.getRelations().map((r) => ({
      id1: r.id1, id2: r.id2, type1: r.relation.type1, type2: r.relation.type2, lineType: r.relation.lineType,
      title1: r.relationTitle1 ?? "none", title2: r.relationTitle2 ?? "none", title: r.title ?? "",
    })),
    notes: Object.keys(plain(db.getNotes?.()) ?? {}).length,
    namespaces: Object.keys(plain(db.getNamespaces?.()) ?? {}).length,
  }),
  erDiagram: (db) => ({
    direction: db.getDirection?.() ?? null,
    entities: Object.entries(plain(db.getEntities())).map(([name, e]) => ({
      name, id: e.id, label: e.label ?? name, alias: e.alias ?? "",
      attributes: (e.attributes ?? []).map((a) => ({
        type: a.type ?? "", name: a.name ?? "", keys: a.keys ?? [], comment: a.comment ?? "",
      })),
    })),
    relationships: db.getRelationships().map((r) => ({
      a: r.entityA, b: r.entityB, role: r.roleA ?? "",
      cardA: r.relSpec?.cardA ?? null, cardB: r.relSpec?.cardB ?? null, relType: r.relSpec?.relType ?? null,
    })),
  }),
  // getTasks() computes real dates and throws on valid charts without a dateFormat
  // ("Invalid date:30"), so tasks come from the addTask hook below instead.
  gantt: (db) => ({
    title: db.getDiagramTitle?.() ?? "",
    dateFormat: (db.getDateFormat?.() ?? "").trim(),
    excludes: [...(db.getExcludes?.() ?? [])],
    tasks: ganttTasks.slice(),
  }),
};

const TYPES = {
  "flowchart-v2": "flowchart", flowchart: "flowchart", "flowchart-elk": "flowchart",
  stateDiagram: "stateDiagram", mindmap: "mindmap",
  sequence: "sequenceDiagram", classDiagram: "classDiagram", er: "erDiagram", gantt: "gantt",
};

// The gantt db is one shared object: wrap its addTask once so every gantt parse
// records each task's name, raw data (":done, t1, 2024-01-01, 3d") and section, in order.
let ganttTasks = [];
{
  const db = (await mermaid.mermaidAPI.getDiagramFromText("gantt\n  section S\n  a :2024-01-01, 1d")).db;
  const addTask = db.addTask.bind(db);
  db.addTask = (descr, data) => {
    const sections = db.getSections?.() ?? [];
    ganttTasks.push({ descr: descr ?? "", data: data ?? "", section: sections.length ? sections[sections.length - 1] : null });
    return addTask(descr, data);
  };
}

function lex(diagram, code) {
  const p = diagram.parser?.parser ?? diagram.parser;
  const lexer = p?.lexer;
  if (!lexer) return null;
  const names = p.terminals_ ?? {};
  const lineStarts = [0];
  for (let i = 0; i < code.length; i++) if (code[i] === "\n") lineStarts.push(i + 1);
  lexer.setInput(code, p.yy ?? {});
  const tokens = [];
  for (let n = 0; n < 200000; n++) {
    const t = lexer.lex();
    const name = typeof t === "number" ? (names[t] ?? String(t)) : String(t);
    if (name === "EOF" || lexer.done) break;
    const loc = lexer.yylloc;
    tokens.push([name, lexer.yytext, lineStarts[loc.first_line - 1] + loc.first_column]);
  }
  return tokens;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const out = { id: null, type: null, raw: null, tokens: null, error: null };
  try {
    const item = JSON.parse(line);
    out.id = item.id ?? null;
    const code = typeof item.code === "string" ? item.code : "";
    if (!code.trim()) throw new Error("empty diagram");
    ganttTasks = [];
    const diagram = await mermaid.mermaidAPI.getDiagramFromText(code);
    const type = TYPES[diagram.type];
    if (!type) {
      out.type = `unsupported:${diagram.type}`;
      out.error = out.type;
    } else {
      out.type = type;
      out.raw = DUMPERS[type](diagram.db);
      if (item.tokens) {
        try { out.tokens = lex(diagram, code); } catch (e) { out.error = `lexer: ${firstLine(e)}`; }
      }
    }
  } catch (e) {
    out.error = firstLine(e);
  }
  process.stdout.write(JSON.stringify(out) + "\n");
}
