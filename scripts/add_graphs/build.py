"""Dataset v7: add the gold graph and the renamed target code to every row (structured PR 4a).

    python scripts/add_graphs/build.py --out data/mermaid-v7            # build and check locally
    python scripts/add_graphs/build.py --out data/mermaid-v7 --upload   # also publish a new revision, tag v7
    python scripts/add_graphs/build.py --out data/mermaid-v7 --verify   # rebuild and compare with the published v7

Two new columns (docs/plans/structured/004-dataset-graphs.md, Part A):
- `graph`: the gold graph as JSON (`Graph.to_json()`), entities in canonical order, so
  entity `i` is `n{i}` in `output_renamed` and in the renderer's input (architecture §4, §6).
- `output_renamed`: the code with IDs renamed to `n0, n1, ...` and styling, notes and
  comments removed (`canonicalize_ids`). The target for Part 2 and for BLEU/chrF.
Rows and every other column are exactly as in v6.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402
from deep_mermaid.graph import Graph, canonical_order, canonicalize, canonicalize_ids, extract_graphs, graphs_equal  # noqa: E402

REPO = "Deep-Mermaid-SCJ/MermaidDatasetFixed"
BASE_REVISION = "aa3162fbc3745422787f6782331e675f8dd83b20"  # tag v6
NEW_COLUMNS = ("graph", "output_renamed")


def _without_ids(g: Graph) -> dict:
    d = g.to_dict()
    for e in d["entities"]:
        e["id"] = None
    return d


def build_columns(codes: list[str]) -> tuple[list[str], list[str]]:
    """(graph JSON, renamed code) per code. Exits unless every check passes."""
    first = extract_graphs(codes)
    bad = [i for i, r in enumerate(first) if r.graph is None]
    if bad:
        sys.exit(f"{len(bad)} rows have no graph (e.g. row {bad[0]}: {first[bad[0]].error})")
    graphs = [canonicalize(r.graph) for r in first]
    # Entity i must be n{i}: canonicalizing an already canonical graph keeps its order.
    moved = [i for i, g in enumerate(graphs) if canonical_order(g) != list(range(len(g.entities)))]
    if moved:
        sys.exit(f"{len(moved)} canonical graphs are not in canonical order (e.g. row {moved[0]})")
    if any(Graph.from_json(g.to_json()) != g for g in graphs):
        sys.exit("a graph does not survive the JSON round trip")

    renamed = canonicalize_ids(codes, originals=first)
    bad = [i for i, r in enumerate(renamed) if not r.ok]
    if bad:
        sys.exit(f"{len(bad)} rows could not be renamed (e.g. row {bad[0]}: {renamed[bad[0]].error})")
    new_codes = [r.code for r in renamed]
    invalid = [i for i, v in enumerate(validate_mermaid(new_codes)) if not v.valid]
    if invalid:
        sys.exit(f"{len(invalid)} renamed diagrams fail the validator (e.g. row {invalid[0]})")
    again = extract_graphs(new_codes)
    differ = [i for i, (r, g) in enumerate(zip(again, graphs))
              if r.graph is None or not graphs_equal(canonicalize(r.graph), g)[0]]
    if differ:
        sys.exit(f"{len(differ)} renamed diagrams extract to a different graph (e.g. row {differ[0]})")
    # n{i} must be entity i of the stored graph: the renamed code's canonical graph has to match the
    # stored one position by position (graphs_equal ignores order), and canonicalize_ids already
    # checked that each n{k} sits at position k of that graph.
    shifted = [i for i, (r, g) in enumerate(zip(again, graphs)) if _without_ids(canonicalize(r.graph)) != _without_ids(g)]
    if shifted:
        sys.exit(f"{len(shifted)} renamed diagrams put entities in a different order (e.g. row {shifted[0]})")
    return [g.to_json() for g in graphs], new_codes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/mermaid-v7")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true", help="publish to HF as a new revision and tag it v7")
    mode.add_argument("--verify", action="store_true", help="fail unless the rebuild equals the published v7")
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=BASE_REVISION))
    if set(NEW_COLUMNS) & set(table.column_names):
        sys.exit(f"v6 already has {NEW_COLUMNS}")
    graph_json, renamed = build_columns(table.column("output").to_pylist())
    new = table
    for name, values in zip(NEW_COLUMNS, (graph_json, renamed)):
        new = new.append_column(pa.field(name, pa.string()), pa.array(values, pa.string()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(new, out / "train.parquet")
    back = pq.read_table(out / "train.parquet")
    if not back.equals(new) or not back.drop_columns(list(NEW_COLUMNS)).equals(table):
        sys.exit("v7 differs from v6 outside the new columns")
    new.to_pandas().to_csv(out / "train.csv", index=False, encoding="utf-8-sig")
    changed = sum(a != b for a, b in zip(renamed, table.column("output").to_pylist()))
    print(f"{len(renamed)} rows: every row has a graph and renamed code that validates and extracts to "
          f"the same graph; {changed} codes changed by renaming/cleaning")
    print(f"wrote {out / 'train.parquet'}, train.csv")

    if args.verify:
        from huggingface_hub import HfApi
        tags = {t.name: t.target_commit for t in HfApi().list_repo_refs(REPO, repo_type="dataset").tags}
        if "v7" not in tags:
            sys.exit(f"{REPO} has no v7 tag (not published yet, or no access)")
        pub = pq.read_table(hf_hub_download(REPO, "train.parquet", repo_type="dataset", revision=tags["v7"]))
        if not pub.equals(new):
            sys.exit("rebuild differs from the published v7")
        print(f"rebuild matches the published v7 ({tags['v7']})")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        # Commits after v6 may only touch other files (e.g. the card): train.parquet must still be v6's.
        head = api.dataset_info(REPO).sha
        def lfs(rev: str) -> str:
            info = api.get_paths_info(REPO, ["train.parquet"], repo_type="dataset", revision=rev)[0]
            if info.lfs is None:
                sys.exit(f"train.parquet at {rev} is not an LFS file; can't compare it")
            return info.lfs.sha256
        if lfs(head) != lfs(BASE_REVISION):
            sys.exit(f"train.parquet changed after v6 (head {head}); rebuild from the new data instead")
        import hashlib

        from huggingface_hub.errors import HfHubHTTPError
        mine = hashlib.sha256((out / "train.parquet").read_bytes()).hexdigest()
        try:
            sha = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out),
                                    allow_patterns=["train.parquet"], parent_commit=head,
                                    commit_message="v7: add `graph` (gold graph JSON, canonical order) and "
                                                   "`output_renamed` (IDs renamed to n0, n1, ..., styling/notes "
                                                   "removed); rows unchanged").oid
        except HfHubHTTPError as e:
            # A retried upload can get 412 after the first attempt already committed: accept it only if
            # the new head holds exactly our file.
            sha = api.dataset_info(REPO).sha
            if e.response is None or e.response.status_code != 412 or lfs(sha) != mine:
                raise
        api.create_tag(REPO, repo_type="dataset", tag="v7", revision=sha)
        print(f"published {REPO} @ {sha} (tag v7)")


if __name__ == "__main__":
    main()
