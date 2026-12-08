# Training on SageMaker in your own AWS account

`launch_sagemaker.py` defaults to the team account. To train in another account, do the one-time setup below, then set four environment variables. Nothing else changes: same configs, same `--overfit`, `--set` and `--run-name`.

## One-time setup in the AWS console

Do everything in **one region**, e.g. `us-east-2`.

1. **S3 bucket** (S3 → Create bucket, default settings).
   Put `sagemaker` in the name, e.g. `sagemaker-mermaid-<account id>`. SageMaker's managed policy can only read and write buckets whose name contains `sagemaker`, so this saves you a policy.

2. **Two secrets** (Secrets Manager → Store a new secret → *Other type of secret* → *Plaintext*, paste the value only):
   - `mermaid/huggingface-token`: a Hugging Face **read** token. The HF account must be in the `Deep-Mermaid-SCJ` org, because the dataset is private.
   - `mermaid/wandb-api-key`: from wandb.ai → User settings → API keys.

3. **Training role** (IAM → Roles → Create role → AWS service → **SageMaker** → use case *SageMaker - Execution*).
   - Name it `SageMakerMermaidTrainingRole`. It comes with `AmazonSageMakerFullAccess`.
   - Then open the role → Add permissions → Create inline policy (JSON), so the job can read the two secrets:
     ```json
     {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "secretsmanager:GetSecretValue",
       "Resource": "arn:aws:secretsmanager:<region>:<account id>:secret:mermaid/*"}]}
     ```

4. **Your space's role**: the role your Studio space runs as. Find it under SageMaker AI → Domains → your domain → User profiles → your profile → *Execution role*.
   - It must be able to start training jobs, pass the training role, and write to the bucket.
   - The role the console makes for a new domain usually has `AmazonSageMakerFullAccess`, which covers all three if the bucket name contains `sagemaker`. If the launcher fails with *AccessDenied*, attach that policy to this role.

5. **GPU quota** (Service Quotas → AWS services → Amazon SageMaker → search **"ml.g5.xlarge for training job usage"** → Request increase to **1**).
   - New accounts often start at 0, and the request can take from hours to a couple of days.
   - Until it's approved, every launch fails with *ResourceLimitExceeded*.

## Every run, from the space's terminal

```bash
git clone https://github.com/ItsYaMushShroomSC/Deep-Mermaid && cd Deep-Mermaid
pip install "sagemaker>=2.200,<3" boto3   # the launcher uses the v2 API; v3 removed it

export DM_REGION=us-east-2
export DM_BUCKET=sagemaker-mermaid-<account id>
export DM_ROLE=SageMakerMermaidTrainingRole      # or the role's full ARN
# export DM_INSTANCE_TYPE=ml.g5.xlarge           # the default

python launch_sagemaker.py --config configs/ablations/a1_desc.yaml --overfit 32   # quick sanity check first
python launch_sagemaker.py --config configs/ablations/a1_desc.yaml                # full run

# several runs one after another in ONE job (useful with a GPU quota of 1)
python launch_sagemaker.py --config configs/ablations/a1_desc.yaml \
    configs/ablations/a3_part1_noedge.yaml configs/ablations/a3_part2_noedge.yaml
```

- **Chained runs:** each config gets its own W&B run (named after the config) and its own folder in the job's output (`/opt/ml/model/<config name>/`). The job's time limit is 8 h per config.
- **If one run in a chain fails,** the runs after it still start. The job is marked Failed only if every run failed, because SageMaker uploads the outputs only for a job that succeeds. Check `runs.json` in the output, or the `Summary:` line at the end of the log, to see which runs worked.

- **Logs:** SageMaker AI → Training → Training jobs → your job → *View logs*. W&B gets the same numbers live.
- **Checkpoints:** uploaded to W&B as model artifacts during full runs (`wandb.log_model`), and in `s3://<bucket>/outputs/<job name>/output/model.tar.gz` when the job ends.
- **W&B workspace:** runs go to the team workspace `deep-mermer`, project `deep-mermaid`. Your W&B key's account must be a member. To log to your own account instead, pass `--set wandb.entity=<your username>`.
- **Without `DM_BUCKET`:** the launcher stops with a message when you're outside the team account, so a job never writes to the wrong bucket.
- **Cost:** a training job is billed only while it runs. `ml.g5.xlarge` costs roughly $1–1.5 an hour; check the SageMaker pricing page for your region. The space itself can stay a small CPU instance.
