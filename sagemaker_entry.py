# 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 my own api
"""SageMaker entry point for Deep Mermaid training."""

import os
import runpy
import sys
from pathlib import Path

import boto3

# 1. Retrieve Hugging Face token from AWS Secrets Manager
secrets = boto3.client("secretsmanager", region_name="us-east-2")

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



sys.argv = [
    "scripts/train.py",

    # Full baseline training
    "train.max_steps=10000",
    "train.batch_size=16",
    "train.grad_accum=1",
    "train.mixed_precision=bf16",
    "train.cache_encoder=true",

    # Evaluation
    "train.eval_every=500",
    "train.gen_eval_every=2000",
    "train.gen_eval_samples=200",

    # W&B team workspace
    "train.log_with=wandb",
    "wandb.entity=deep-mermer",
    "wandb.project=deep-mermaid",
    "wandb.run_name=baseline-v1",
    "wandb.log_model=true",

    # Checkpoints
    "output_dir=/opt/ml/model/baseline",
    "train.encoder_cache_dir=/opt/ml/cache/encoder_cache",
]



runpy.run_path("scripts/train.py", run_name="__main__")
