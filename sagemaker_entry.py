"""SageMaker entry point for Deep Mermaid training.

Which run it starts is set by launch_sagemaker.py through environment variables:
  DM_CONFIG    configs/baseline.yaml (default), configs/part1.yaml, configs/part2.yaml or an ablation
               config; several, space-separated, train one after another (each its own W&B run)
  DM_OVERFIT   N for an `--overfit N` sanity check; empty for a full run
  DM_RUN_NAME  W&B run name for a single config (default: the config's name)
  DM_OVERRIDES space-separated KEY=VALUE config overrides (optional)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import boto3

# 1. Retrieve Hugging Face token from AWS Secrets Manager
secrets = boto3.client("secretsmanager", region_name=os.environ.get("DM_REGION", "us-east-2"))

response = secrets.get_secret_value(
    SecretId="mermaid/huggingface-token"
)

token = response["SecretString"].strip()

# 2. Authenticate Hugging Face through an environment variable
# Never print this token!
os.environ["HF_TOKEN"] = token
print("Hugging Face credentials loaded successfully.", flush=True)

wandb_key = secrets.get_secret_value(
    SecretId="mermaid/wandb-api-key"
)["SecretString"].strip()

os.environ["WANDB_API_KEY"] = wandb_key
os.environ["WANDB_MODE"] = "online"

print("W&B credentials loaded successfully.", flush=True)

# 3. Run your teammates' training script
root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root))

configs = (os.environ.get("DM_CONFIG") or "configs/baseline.yaml").split()
overfit = os.environ.get("DM_OVERFIT", "").strip()
extra = os.environ.get("DM_OVERRIDES", "").split()


def train_args(config: str) -> tuple[str, list[str]]:
    """(run name, train.py argv) for one config."""
    from deep_mermaid.config import load_config

    name = Path(config).stem  # baseline | part1 | part2 | a1_desc | ...
    arch = load_config(config).model.arch  # baseline | part1 | part2, whatever the file is called
    run_name = (os.environ.get("DM_RUN_NAME") if len(configs) == 1 else None) or \
        (f"{name}-overfit{overfit}" if overfit else name)
    argv = ["--config", config] + (["--overfit", overfit] if overfit else [])
    # Training length, batch size, precision, encoder cache and the eval schedule come from
    # the config (and from --overfit's own settings), so they aren't repeated here.
    argv += [
        # W&B team workspace
        "train.log_with=wandb",
        "wandb.entity=deep-mermer",
        "wandb.project=deep-mermaid",
        f"wandb.run_name={run_name}",
        f"wandb.log_model={'false' if overfit else 'true'}",  # no artifacts for sanity checks

        # Checkpoints and caches
        f"output_dir=/opt/ml/model/{name}",
        "train.encoder_cache_dir=/opt/ml/cache/encoder_cache",
    ]
    if arch == "part1":
        argv.append("part1.label_cache_dir=/opt/ml/cache/encoder_cache")
    # Experiment overrides from `launch_sagemaker.py --set KEY=VALUE` (last, so they win).
    return run_name, argv + extra


# Each config runs in its own process, one after another. A failed run doesn't stop the
# ones after it, and the job only fails if every run failed: SageMaker uploads
# /opt/ml/model (the runs that finished) only for a job that succeeds.
results = {}
for config in configs:
    run_name, argv = train_args(config)
    print(f"\n===== {run_name}: scripts/train.py " + " ".join(argv), flush=True)
    code = subprocess.run([sys.executable, "scripts/train.py", *argv]).returncode
    results[run_name] = code
    print(f"===== {run_name}: {'OK' if code == 0 else f'FAILED (exit code {code})'}", flush=True)

Path("/opt/ml/model").mkdir(parents=True, exist_ok=True)
Path("/opt/ml/model/runs.json").write_text(json.dumps(results, indent=2))
print("\nSummary: " + ", ".join(f"{k} {'OK' if v == 0 else 'FAILED'}" for k, v in results.items()), flush=True)
if all(code != 0 for code in results.values()):
    sys.exit(1)
