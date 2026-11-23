import os
import boto3
import wandb

secret = boto3.client(
    "secretsmanager",
    region_name="us-east-2"
).get_secret_value(
    SecretId="mermaid/wandb-api-key"
)["SecretString"].strip()

os.environ["WANDB_API_KEY"] = secret
os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
os.environ["WANDB_MODE"] = "online"

print("Testing W&B authentication...", flush=True)

run = wandb.init(
    entity="deep-mermer",
    project="deep-mermaid",
    name="api-key-test",
    settings=wandb.Settings(init_timeout=30),
)

run.log({"test_metric": 123})
run.finish()

print("SUCCESS! W&B authentication and logging work.")