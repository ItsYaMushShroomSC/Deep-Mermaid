"""SageMaker entry point for Deep Mermaid training.

Which run it starts is set by launch_sagemaker.py through environment variables:
  DM_CONFIG    configs/baseline.yaml (default), configs/part1.yaml or configs/part2.yaml
  DM_OVERFIT   N for an `--overfit N` sanity check; empty for a full run
  DM_RUN_NAME  W&B run name (default: the config's name)
  DM_OVERRIDES space-separated KEY=VALUE config overrides (optional)
"""

import os
import runpy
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

config = os.environ.get("DM_CONFIG") or "configs/baseline.yaml"
overfit = os.environ.get("DM_OVERFIT", "").strip()
part = Path(config).stem  # baseline | part1 | part2
run_name = os.environ.get("DM_RUN_NAME") or (f"{part}-overfit{overfit}" if overfit else part)

sys.argv = ["scripts/train.py", "--config", config]
if overfit:
    sys.argv += ["--overfit", overfit]

# Training length, batch size, precision, encoder cache and the eval schedule come from
# the config (and from --overfit's own settings), so they aren't repeated here.
sys.argv += [
    # W&B team workspace
    "train.log_with=wandb",
    "wandb.entity=deep-mermer",
    "wandb.project=deep-mermaid",
    f"wandb.run_name={run_name}",
    f"wandb.log_model={'false' if overfit else 'true'}",  # no artifacts for sanity checks

    # Checkpoints and caches
    f"output_dir=/opt/ml/model/{part}",
    "train.encoder_cache_dir=/opt/ml/cache/encoder_cache",
]
if part == "part1":
    sys.argv.append("part1.label_cache_dir=/opt/ml/cache/encoder_cache")
# Experiment overrides from `launch_sagemaker.py --set KEY=VALUE` (last, so they win).
sys.argv += os.environ.get("DM_OVERRIDES", "").split()

print("Running:", " ".join(sys.argv), flush=True)
runpy.run_path("scripts/train.py", run_name="__main__")
