# Description review (structured PR 4c)

7 Claude Haiku 5.5 agents in Claude Code (one per type) compared the description of 150 sampled rows per type of dataset v8 with the diagram Mermaid parsed (`render(graph)`). One Claude Opus 5.5 agent (not a person) checked every `major` flag and 25 `minor` flags. Plan: [004-dataset-graphs.md](../plans/structured/004-dataset-graphs.md), Part B.

| Type | Sampled | Claude: major / minor | Confirmed major | Rate (95% interval) |
|---|---|---|---|---|
| classDiagram | 150 | 1 / 23 | 1 | 0.7% (0.1%–3.7%) |
| erDiagram | 150 | 4 / 39 | 3 | 2.0% (0.7%–5.7%) |
| flowchart | 150 | 1 / 12 | 0 | 0.0% (0.0%–2.5%) |
| gantt | 150 | 0 / 1 | 0 | 0.0% (0.0%–2.5%) |
| mindmap | 150 | 2 / 4 | 2 | 1.3% (0.4%–4.7%) |
| sequenceDiagram | 150 | 2 / 11 | 0 | 0.0% (0.0%–2.5%) |
| stateDiagram | 150 | 0 / 5 | 0 | 0.0% (0.0%–2.5%) |

**Reviewer precision** (share of checked flags the checker confirmed):

- `major`: 6 of 10 (60.0%)
- `minor`: 23 of 25 (92.0%)

**Follow-up rule** (plan step 6): a type whose confirmed `major` rate is above 5% gets a full review in a separate PR. No type is over 5%.

## Findings and actions (v9)

- **3 of the 6 confirmed majors (all ER) were a parse problem, not a bad description.** An unclosed quote in a relation label (`Customer ||--o{ Booking : "makes`, closed a line later) makes Mermaid swallow the next relation into the label. The words survive inside the label, so PR 4b's lost-words check missed it.
  - A full scan found **113 ER rows (8% of ER; 110 train, 3 val, 0 test)** with this problem. A new check, `swallowed_line` (any label with a line break), now catches it in `scripts/check_data/check.py`.
  - **Fixed in v9:** each relation line with an odd number of quotes gets its own quoted label. 111 rows were fixed. 2 were dropped: once fixed, they expose a second relation with invalid cardinality (`STUDENT --o{ ENROLLMENT`), which had been hidden inside the swallowed label.
- **The other 3 confirmed majors are dropped** (all train): 1 class diagram with inheritance drawn the wrong way, and 2 mindmaps that are placeholder text or have blank branches.
- **The 4 majors the checker rated only minor** (1 ER, 1 flowchart, 2 sequence) are kept.
- **Caveat:** the checker was a Claude model, not a person. It is a stronger and different model than the reviewers, but its precision figures are model-on-model agreement.
- **v9:** 18,037 rows (14,543 / 1,744 / 1,750). Test is unchanged. `check.py --strict` reports 0 issues.
