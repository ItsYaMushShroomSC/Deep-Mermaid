
import os
from pathlib import Path
import boto3
import shutil
import tempfile

from sagemaker.session import Session
from sagemaker.pytorch import PyTorch
from sagemaker import image_uris


# ============================================================
# 1. AWS configuration
# ============================================================

# The team account's values are the defaults. To train in another AWS account, set
#   DM_REGION, DM_BUCKET, DM_ROLE (role name or full ARN) and optionally DM_INSTANCE_TYPE
# (see docs/handoff/sagemaker-own-account.md).
TEAM_ACCOUNT = "445416042968"
REGION = os.environ.get("DM_REGION", "us-east-2")
BUCKET = os.environ.get("DM_BUCKET", "mermaid-training-445416042968-us-east-2-an")
ROLE = os.environ.get("DM_ROLE", "SageMakerMermaidTrainingRole")

INSTANCE_TYPE = os.environ.get("DM_INSTANCE_TYPE", "ml.g5.xlarge")
FRAMEWORK_VERSION = "2.7.1"
PYTHON_VERSION = "py312"

PROJECT_DIR = Path(__file__).resolve().parent

boto_session = boto3.Session(region_name=REGION)
account = boto_session.client("sts").get_caller_identity()["Account"]

if account != TEAM_ACCOUNT and "DM_BUCKET" not in os.environ:
    raise SystemExit(f"AWS account {account} is not the team account: set DM_BUCKET (and DM_ROLE, DM_REGION) "
                     "to your own bucket and role; see docs/handoff/sagemaker-own-account.md")

role = ROLE if ROLE.startswith("arn:") else f"arn:aws:iam::{account}:role/{ROLE}"

sm_session = Session(boto_session=boto_session)


# ============================================================
# 2. Resolve the SageMaker PyTorch container
# ============================================================

image_uri = image_uris.retrieve(
    framework="pytorch",
    region=REGION,
    version=FRAMEWORK_VERSION,
    py_version=PYTHON_VERSION,
    image_scope="training",
    instance_type=INSTANCE_TYPE,
)

print(f"Training image: {image_uri}", flush=True)


# ============================================================
# 3. Stage a clean copy of the project
# ============================================================

def ignore_files(directory, names):
    """Exclude generated files without removing Python modules."""

    ignored = set()

    excluded_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        "wandb",
        "outputs",
        "node_modules",
    }
    # Top-level data/ only (local dataset builds; training downloads from Hugging Face).
    # deep_mermaid/data/ is a code package and must stay.
    if Path(directory).resolve() == PROJECT_DIR and "data" in names:
        ignored.add("data")

    excluded_suffixes = {
        ".pt",
        ".pth",
        ".safetensors",
        ".ckpt",
        ".pyc",
    }

    for name in names:
        path = Path(directory) / name

        if path.is_dir() and name in excluded_dirs:
            ignored.add(name)

        elif path.is_file():
            if path.suffix in excluded_suffixes:
                ignored.add(name)

            elif name == ".env" or name.startswith(".env."):
                ignored.add(name)

    return ignored


def validate_source(source_dir):
    """Check required source files before submitting a GPU job."""

    required_files = [
        "sagemaker_entry.py",
        "sagemaker_eval_entry.py",
        "scripts/train.py",
        "scripts/evaluate.py",
        "configs/baseline.yaml",
        "requirements.txt",
    ]

    required_dirs = [
        "deep_mermaid",
        "deep_mermaid/data",
        "deep_mermaid/modeling",
        "deep_mermaid/training",
    ]

    print("\nValidating SageMaker source files...")

    missing = []

    for file in required_files:
        path = source_dir / file
        if not path.is_file():
            missing.append(file)
        else:
            print(f"  OK: {file}")

    for directory in required_dirs:
        path = source_dir / directory
        if not path.is_dir():
            missing.append(directory)
        else:
            print(f"  OK: {directory}/")

    if missing:
        raise FileNotFoundError(
            "Missing required SageMaker source files:\n"
            + "\n".join(missing)
        )

    print("Source validation passed!\n")


# ============================================================
# 4. Prepare and submit the training job
# ============================================================

def parse_args():
    import argparse

    ap = argparse.ArgumentParser(
        description="Submit a training job: the baseline by default, or Part 1 / Part 2.",
        epilog="examples:\n"
               "  python launch_sagemaker.py                                   # full baseline\n"
               "  python launch_sagemaker.py --config configs/part2.yaml --overfit 32\n"
               "  python launch_sagemaker.py --config configs/part1.yaml       # full Part 1\n"
               "  python launch_sagemaker.py --config configs/ablations/a1_desc.yaml configs/ablations/a3_part1_noedge.yaml\n"
               "                                                               # several runs, one after another, in one job",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", nargs="+", default=["configs/baseline.yaml"],
                    help="configs/baseline.yaml | configs/part1.yaml | configs/part2.yaml | configs/ablations/*.yaml; "
                         "several configs train one after another in the same job (8 h of max run time each)")
    ap.add_argument("--overfit", type=int, default=None, metavar="N",
                    help="run `train.py --overfit N` (sanity check) instead of a full run")
    ap.add_argument("--run-name", default=None, help="W&B run name (default: e.g. part2-overfit32)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="config override passed to train.py, e.g. --set part1.no_object_weight=0.5 (repeatable)")
    ap.add_argument("--entry", default="sagemaker_entry.py",
                    help="entry point: sagemaker_entry.py (training, default) or "
                         "sagemaker_eval_entry.py (test predictions, docs/handoff/structured-eval-sagemaker.md)")
    ap.add_argument("--job-name", default=None, help="SageMaker base job name (default: mermaid-<run name>)")
    ap.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE",
                    help="hyperparameter passed to the entry point as --KEY VALUE, e.g. --hp only=baseline-v10")
    args = ap.parse_args()
    bad = [o for o in args.overrides if "=" not in o or " " in o]
    if bad:
        raise SystemExit(f"--set needs KEY=VALUE without spaces: {bad}")
    for c in args.config:
        if not (PROJECT_DIR / c).is_file():
            raise SystemExit(f"no such config: {c}")
    if len(set(Path(c).stem for c in args.config)) != len(args.config):
        raise SystemExit("configs in one job need different file names (each run writes to /opt/ml/model/<name>)")
    if len(args.config) > 1 and args.run_name:
        raise SystemExit("--run-name is for one config; a chain names each run after its config")
    suffix = f"-overfit{args.overfit}" if args.overfit else ""
    if len(args.config) == 1:
        args.run_name = args.run_name or Path(args.config[0]).stem + suffix
    else:  # only names the job; each run's W&B name is its config's name
        args.run_name = f"chain{len(args.config)}{suffix}"
    return args


def main():
    args = parse_args()
    import re

    # SageMaker job names: letters, digits and hyphens.
    job_base = re.sub(r"[^A-Za-z0-9-]+", "-", args.job_name or f"mermaid-{args.run_name}")[:40].strip("-")

    requirements_file = (
        PROJECT_DIR / "requirements-sagemaker.txt"
    )

    if not requirements_file.is_file():
        raise FileNotFoundError(
            f"Missing {requirements_file}"
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        staged_dir = Path(temp_dir) / "source"

        print("Copying project source...", flush=True)

        shutil.copytree(
            PROJECT_DIR,
            staged_dir,
            ignore=ignore_files,
        )

        # Use SageMaker dependencies in the staged copy only.
        shutil.copyfile(
            requirements_file,
            staged_dir / "requirements.txt",
        )

        # Verify that the complete Python package is present.
        validate_source(staged_dir)

        # Confirm that Python can find the data module.
        dataset_file = (
            staged_dir / "deep_mermaid/data/dataset.py"
        )

        if not dataset_file.is_file():
            raise FileNotFoundError(
                f"Missing dataset module: {dataset_file}"
            )

        print("Dataset module found!", flush=True)

        # Create a unique checkpoint prefix for each run.
        # This avoids mixing checkpoints from separate jobs.
        from datetime import datetime, timezone

        run_id = datetime.now(timezone.utc).strftime(
            "%Y%m%d-%H%M%S"
        )

        checkpoint_uri = (
            f"s3://{BUCKET}/checkpoints/"
            f"{job_base}-{run_id}/"
        )

        # Which run sagemaker_entry.py starts.
        environment = {
            "DM_CONFIG": " ".join(args.config),  # several: trained one after another
            "DM_OVERFIT": str(args.overfit or ""),
            "DM_RUN_NAME": args.run_name,
            "DM_OVERRIDES": " ".join(args.overrides),
            "DM_REGION": REGION,  # where the entry point reads the HF / W&B secrets
        }

        estimator = PyTorch(
            entry_point=args.entry,
            hyperparameters=dict(kv.split("=", 1) for kv in args.hp),
            source_dir=str(staged_dir),
            role=role,

            # GPU
            instance_type=INSTANCE_TYPE,
            instance_count=1,

            # Container
            framework_version=FRAMEWORK_VERSION,
            py_version=PYTHON_VERSION,
            image_uri=image_uri,

            # AWS
            sagemaker_session=sm_session,
            output_path=f"s3://{BUCKET}/outputs/",

            # Training job
            base_job_name=job_base,
            environment=environment,
            max_run=28800 * len(args.config),  # 8 h per run

            disable_profiler=True,
            disable_debugger_hook=True,
        )

        print("\nReady to submit:")
        print(f"  Entry point: {args.entry}  (hyperparameters {args.hp or 'none'})")
        mode = f" --overfit {args.overfit}" if args.overfit else " (full run)"
        if len(args.config) == 1:
            print(f"  Run: {args.config[0]}{mode}, W&B name {args.run_name}")
        else:
            print(f"  Runs, one after another{mode}:")
            for c in args.config:
                print(f"    {c}  (W&B name {Path(c).stem}{f'-overfit{args.overfit}' if args.overfit else ''})")
        print(f"  Max run time: {8 * len(args.config)} h")
        if args.overrides:
            print(f"  Overrides: {' '.join(args.overrides)}")
        print(f"  GPU: {INSTANCE_TYPE}")
        print(f"  PyTorch: {FRAMEWORK_VERSION}")
        print(f"  Python: {PYTHON_VERSION}")
        print(f"  Checkpoints: {checkpoint_uri}")

        # Avoid accidental GPU launches while debugging.
        confirmation = input(
            "\nLaunch billable SageMaker GPU job? [yes/no]: "
        )

        if confirmation.strip().lower() != "yes":
            print("Submission cancelled.")
            return

        print("\nSubmitting SageMaker training job...")

        estimator.fit(wait=False)

        print(
            "\nJob submitted:",
            estimator.latest_training_job.name,
        )


if __name__ == "__main__":
    main()
