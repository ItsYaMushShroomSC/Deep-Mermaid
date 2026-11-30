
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

REGION = "us-east-2"
BUCKET = "mermaid-training-445416042968-us-east-2-an"

INSTANCE_TYPE = "ml.g5.xlarge"
FRAMEWORK_VERSION = "2.7.1"
PYTHON_VERSION = "py312"

PROJECT_DIR = Path(__file__).resolve().parent

boto_session = boto3.Session(region_name=REGION)
account = boto_session.client("sts").get_caller_identity()["Account"]

role = (
    f"arn:aws:iam::{account}:role/"
    "SageMakerMermaidTrainingRole"
)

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

    ap = argparse.ArgumentParser(description="Submit a SageMaker job for this repo.")
    ap.add_argument("--entry", default="sagemaker_entry.py",
                    help="entry point: sagemaker_entry.py (training, default) or "
                         "sagemaker_eval_entry.py (test predictions, docs/handoff/structured-eval-sagemaker.md)")
    ap.add_argument("--job-name", default="mermaid-gpu-smoke", help="SageMaker base job name")
    ap.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE",
                    help="hyperparameter passed to the entry point as --KEY VALUE, e.g. --hp only=baseline-v10")
    return ap.parse_args()


def main():
    args = parse_args()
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
            f"gpu-smoke-{run_id}/"
        )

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
            base_job_name=args.job_name,
            max_run=28800,

            disable_profiler=True,
            disable_debugger_hook=True,
        )

        print("\nReady to submit:")
        print(f"  Entry point: {args.entry}  (job name {args.job_name}, hyperparameters {args.hp or 'none'})")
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
