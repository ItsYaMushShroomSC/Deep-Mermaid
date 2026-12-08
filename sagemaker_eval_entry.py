"""SageMaker entry point: generate test predictions for the structured-vs-baseline comparison (plan 007).

Launch with:  python launch_sagemaker.py --entry sagemaker_eval_entry.py --job-name mermaid-eval-v10

For every job in JOBS it runs scripts/evaluate.py on the GPU with --no-validate --no-judge --no-wandb
(the container has no Node, and the judge runs afterwards on all runs together) and writes
/opt/ml/model/eval/<name>/{predictions.jsonl, metrics.json}. SageMaker uploads /opt/ml/model as
s3://<bucket>/outputs/<job>/output/model.tar.gz. Then, on a machine with Node:
    python scripts/evaluate.py --score <eval dir> --no-judge      # validity + renamed-code metrics
See docs/handoff/structured-eval-sagemaker.md.

Checkpoints are W&B model artifacts (team deep-mermer), downloaded inside the job.
Hyperparameters (optional): --only name1,name2   --limit N   --split val|test
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ART = "deep-mermer/deep-mermaid/model-{}:best"
PART2 = ART.format("mermaid-part2-v10-2026-11-29-18-11-42-680-sg5ufl-algo-1")

# name -> evaluate.py arguments. Greedy for every model (plan 007, decision 1): the renderer's
# default is greedy (part2.temperature=0); the baseline needs generation.temperature=0.
JOBS = {
    "baseline-v10": ["--ckpt", ART.format("mermaid-baseline-v10-2026-11-29-18-46-54-694-kjrbol-algo-1"),
                     "generation.temperature=0"],
    "part1-v10-r2": ["--part1", ART.format("mermaid-part1-v10-r2-2026-11-30-00-23-16-045-4aw74q-algo-1"),
                     "--part2", PART2],
    "part1-v10-combined": ["--part1", ART.format("mermaid-part1-v10-combined-2026-11-30-03-19-46-382-4qo7v1-algo-1"),
                           "--part2", PART2],
    "part1-v10-combined2": ["--part1", ART.format("mermaid-part1-v10-combined2-2026-11-30-04-37-36-492-lds822-algo-1"),
                            "--part2", PART2],
    "part1-v10-relnce": ["--part1", ART.format("mermaid-part1-v10-relnce-2026-11-30-17-31-32-895-ogvqem-algo-1"),
                         "--part2", PART2],
}

# Ablations (plan 008). The main model M is part1-v10-relnce + part2-v10 (the job above); A1 and A2 reuse
# M's Part 1. A3's Part 1 was retrained with relnce's entity settings (a3_part1_noedge_nce) to match M.
PART1_M = ART.format("mermaid-part1-v10-relnce-2026-11-30-17-31-32-895-ogvqem-algo-1")
PART2_A1 = ART.format("mermaid-chain3-2026-12-05-22-07-35-507-5xhhki-algo-1")      # a1_desc
PART1_A3 = ART.format("mermaid-a3-part1-noedge-nce-2026-12-08-17-35-59-943-2w37fw-algo-1")  # a3_part1_noedge_nce
PART2_A3 = ART.format("mermaid-chain3-2026-12-05-22-07-35-507-pb42o3-algo-1")      # a3_part2_noedge
JOBS.update({
    "a1-desc": ["--part1", PART1_M, "--part2", PART2_A1],
    "a1-desc-emptygraph": ["--part1", PART1_M, "--part2", PART2_A1, "--graphs", "empty"],
    "a2-rule": ["--part1", PART1_M, "--part2", "rule"],
    "a2-rule-goldgraph": ["--part1", PART1_M, "--part2", "rule", "--graphs", "gold"],
    "a3-noedge": ["--part1", PART1_A3, "--part2", PART2_A3],
})


def load_secrets() -> None:
    """HF and W&B credentials from AWS Secrets Manager (same secrets as sagemaker_entry.py). Never printed."""
    import boto3

    sm = boto3.client("secretsmanager", region_name=os.environ.get("DM_REGION", "us-east-2"))
    os.environ["HF_TOKEN"] = sm.get_secret_value(SecretId="mermaid/huggingface-token")["SecretString"].strip()
    os.environ["WANDB_API_KEY"] = sm.get_secret_value(SecretId="mermaid/wandb-api-key")["SecretString"].strip()
    print("Hugging Face and W&B credentials loaded.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated job names (default: all)")
    ap.add_argument("--limit", default="", help="evaluate N examples per run, spread across types")
    ap.add_argument("--split", default="test")
    args, _ = ap.parse_known_args()

    root = Path(__file__).resolve().parent
    os.chdir(root)
    load_secrets()
    out_root = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")) / "eval"
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(JOBS)
    unknown = set(names) - set(JOBS)
    if unknown:
        raise SystemExit(f"unknown jobs {sorted(unknown)}; known: {list(JOBS)}")

    manifest = {}
    for name in names:
        cmd = [sys.executable, "scripts/evaluate.py", *JOBS[name], "--split", args.split,
               "--no-validate", "--no-judge", "--no-wandb", "--out-dir", str(out_root / name)]
        if args.limit:
            cmd += ["--limit", args.limit]
        print(f"\n=== {name}\n{' '.join(cmd)}", flush=True)
        start = time.time()
        code = subprocess.call(cmd)
        manifest[name] = {"exit_code": code, "minutes": round((time.time() - start) / 60, 1), "args": JOBS[name]}
        print(f"=== {name}: exit {code} after {manifest[name]['minutes']} min", flush=True)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    failed = [n for n, m in manifest.items() if m["exit_code"] != 0]
    print(f"\ndone; failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
