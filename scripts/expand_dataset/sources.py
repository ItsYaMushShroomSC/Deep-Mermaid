"""Pinned source datasets, each normalized to {source, source_id, prompt, output}.

Order = fill priority (§3.7 of docs/plans/structured/01-dataset.md): hand-written-style
sources first, the templated Jeronimo set last.
"""

from __future__ import annotations

import csv
import json
import sys

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

OURS = ("Deep-Mermaid-SCJ/MermaidDatasetFixed", "46b029cf6ee9473aaadea9c1b81a206fd7a4041b")

SOURCES = {
    # name: (HF repo, pinned revision, license note)
    "ali-thowfeek": ("ali-thowfeek/text-to-mermaid", "194024c17c6ef98115bc4b378fc87faacad63dbe", "CC0-1.0"),
    "lucas": ("Lucasgitguy-co/mermaid-text-en-nl", "1e92352dcbfd5f37f35a746ac93495e9bb28dc7d",
              "Apache-2.0 (upstream diagrams MIT)"),
    "corefidelity": ("CoreFidelity/Mermaid_500k_1KSample", "5196c072173c81ef21468d9899687a6990bb8337",
                     "Mermaid Expert Corpus Public Sample License (non-commercial research)"),
    "jeronimo": ("JeronimoMendes/text2mermaid", "36430d77eae6cb63fb1131e99d75ac140114258b", "none stated"),
}
PRIORITY = list(SOURCES)


def _get(name: str, filename: str) -> str:
    repo, rev, _ = SOURCES[name]
    try:
        return hf_hub_download(repo, filename, repo_type="dataset", revision=rev)
    except GatedRepoError:
        sys.exit(f"{repo} is gated: request access on its HF page, accept the terms, then `hf auth login`. "
                 "See scripts/expand_dataset/README.md.")
    except HfHubHTTPError as e:
        sys.exit(f"could not download {repo}/{filename}@{rev[:7]}: {e}")


def load_ali() -> list[dict]:
    with open(_get("ali-thowfeek", "text-to-mermaid.csv"), newline="", encoding="utf-8") as f:
        return [{"source": "ali-thowfeek", "source_id": str(i), "prompt": r["prompt"], "output": r["output"]}
                for i, r in enumerate(csv.DictReader(f))]


def load_lucas() -> list[dict]:
    with open(_get("lucas", "data/train.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"source": "lucas", "source_id": str(i), "prompt": r["prompt"], "output": r["code"]}
            for i, r in enumerate(rows)]


def load_corefidelity() -> list[dict]:
    with open(_get("corefidelity", "records.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"source": "corefidelity", "source_id": str(r["id"]), "prompt": r["description"], "output": r["mermaid"]}
            for r in rows]


def load_jeronimo() -> list[dict]:
    import pyarrow.ipc as ipc

    out = []
    for split in ("train", "test"):
        path = _get("jeronimo", f"hf/text2mermaid/{split}/data-00000-of-00001.arrow")
        with open(path, "rb") as f:
            rows = ipc.open_stream(f).read_all().to_pylist()
        out += [{"source": "jeronimo", "source_id": f"{split}/{i}", "prompt": r["prompt"], "output": r["output"]}
                for i, r in enumerate(rows)]
    return out


LOADERS = {"ali-thowfeek": load_ali, "lucas": load_lucas, "corefidelity": load_corefidelity, "jeronimo": load_jeronimo}
