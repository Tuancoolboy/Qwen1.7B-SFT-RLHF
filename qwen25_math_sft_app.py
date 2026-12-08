"""Qwen2.5-Math Vietnamese MetaMathQA QLoRA on Modal T4."""

import hashlib
import json
from pathlib import Path

import modal

from math_training.qwen25_math_sft import qwen25_config


app = modal.App("vietnamese-math-qwen25-math-sft")
artifacts = modal.Volume.from_name("vi-math-qwen25-artifacts", create_if_missing=True)
source_artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
ROOT = Path("/artifacts")
SOURCE = Path("/source-artifacts/qwen3-math-20261207-full/data")
REPO_NAME = "qwen2.5-math-1.5b-vietnamese-metamath-sft-20261208"
HF_SECRET = modal.Secret.from_name("huggingface-secret-2231new", required_keys=["HF_TOKEN"])

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface-hub==0.35.3", "datasets==3.6.0")
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet"})
    .add_local_python_source("math_training")
)
gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_XET_CACHE": "/tmp/hf-xet",
            "TOKENIZERS_PARALLELISM": "false",
            "UNSLOTH_DISABLE_STATISTICS": "1",
            "WANDB_DISABLED": "true",
        }
    )
    .add_local_python_source("math_training")
)


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts, "/source-artifacts": source_artifacts},
    cpu=2,
    memory=16384,
    timeout=3600,
    max_containers=1,
)
def prepare_on_modal(run_id: str, smoke: bool):
    from huggingface_hub import HfApi

    from math_training.qwen25_math_sft import MODEL
    from math_training.state import initialize_run, write_json

    config = qwen25_config(run_id, smoke)
    artifacts.reload()
    source_artifacts.reload()
    root = ROOT / config.directory
    if (root / "data" / "complete.json").exists():
        from math_training.runtime import validate_run

        validate_run(root, config)
        return json.loads((root / "data" / "complete.json").read_text())
    source_report = json.loads((SOURCE / "complete.json").read_text())
    rows = {}
    for split, limit in (("sft_train", 32), ("sft_val", 8)):
        data = json.loads((SOURCE / f"{split}.json").read_text())
        rows[split] = data[:limit] if smoke else data
    if not smoke and (len(rows["sft_train"]), len(rows["sft_val"])) != (25947, 1476):
        raise ValueError("Expected the existing cleaned 25,947/1,476 MetaMath split")
    provenance = dict(source_report["provenance"])
    provenance["model_revision"] = HfApi().model_info(MODEL).sha
    fingerprint = hashlib.sha256(
        json.dumps({"rows": rows, "provenance": provenance}, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    initialize_run(root, config, fingerprint)
    for split, data in rows.items():
        write_json(root / "data" / f"{split}.json", data)
    report = {
        "counts": {split: len(data) for split, data in rows.items()},
        "provenance": provenance,
        "data_hash": fingerprint,
        "source_split": str(SOURCE),
        "source_cleaning": source_report["cleaning"],
    }
    write_json(root / "data" / "complete.json", report)
    artifacts.commit()
    return report


@app.function(
    image=gpu_image,
    gpu="T4",
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=8,
    memory=32768,
    timeout=86400,
    max_containers=1,
)
def train_on_modal(run_id: str, smoke: bool):
    from math_training.flow import resume_for_stage
    from math_training.state import require_stage
    from math_training.train import train_sft

    config = qwen25_config(run_id, smoke)
    artifacts.reload()
    cache.reload()
    root = ROOT / config.directory
    if (root / "sft" / "complete.json").exists():
        return require_stage(root, "sft")
    resume = resume_for_stage(root, "sft", requested=True, pipeline_mode=True)
    try:
        return train_sft(root, config, commit=lambda: (artifacts.commit(), cache.commit()), resume=resume)
    finally:
        artifacts.commit()
        cache.commit()


@app.function(
    image=gpu_image,
    gpu="T4",
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=4,
    memory=16384,
    timeout=86400,
    max_containers=1,
)
def evaluate_on_modal(run_id: str, smoke: bool):
    from math_training.qwen25_math_sft import evaluate_validation

    config = qwen25_config(run_id, smoke)
    artifacts.reload()
    cache.reload()
    try:
        return evaluate_validation(ROOT / config.directory, config, commit=artifacts.commit)
    finally:
        artifacts.commit()
        cache.commit()


@app.function(image=cpu_image, secrets=[HF_SECRET], cpu=2, memory=4096, timeout=3600)
def ensure_repo(repo_name: str):
    from huggingface_hub import HfApi

    api = HfApi()
    if api.whoami()["name"] != "sanim05":
        raise ValueError("HF_TOKEN must belong to sanim05")
    repo_id = f"sanim05/{repo_name}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="model").private:
        raise ValueError("Destination Hugging Face repository must be private")
    return repo_id


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=[HF_SECRET],
    cpu=2,
    memory=8192,
    timeout=7200,
)
def upload_on_modal(run_id: str, repo_id: str):
    from math_training.hub import publish_qwen25_math_sft

    artifacts.reload()
    result = publish_qwen25_math_sft(ROOT / qwen25_config(run_id).directory, repo_id)
    artifacts.commit()
    return result


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    cpu=1,
    memory=2048,
    timeout=86400,
    max_containers=1,
)
def pipeline(run_id: str, stage: str):
    from math_training.flow import require_smoke
    from math_training.state import write_json

    if stage not in {"smoke", "full", "evaluate", "upload"}:
        raise ValueError("Choose smoke, full, evaluate or upload")
    config = qwen25_config(run_id, smoke=stage == "smoke")
    root = ROOT / config.directory
    result = {"run_id": run_id, "stage": stage, "directory": config.directory}
    if stage == "full":
        artifacts.reload()
        require_smoke(ROOT, config)
    if stage in {"full", "upload"}:
        result["repo_id"] = ensure_repo.remote(REPO_NAME)
    if stage in {"smoke", "full"}:
        result["data"] = prepare_on_modal.remote(run_id, config.smoke)["counts"]
        result["sft_steps"] = train_on_modal.remote(run_id, config.smoke)["global_step"]
    if stage in {"smoke", "full", "evaluate"}:
        result["validation"] = evaluate_on_modal.remote(run_id, config.smoke)
    if stage == "smoke":
        artifacts.reload()
        write_json(root / "smoke-complete.json", {"config": config.to_dict(), "status": "passed"})
        artifacts.commit()
    if stage in {"full", "upload"}:
        result["upload"] = upload_on_modal.remote(run_id, result["repo_id"])
    artifacts.reload()
    write_json(root / "qwen25-pipeline-result.json", result)
    artifacts.commit()
    return result


@app.local_entrypoint()
def main(stage: str = "smoke", run_id: str = "qwen25-math-vi-20261208"):
    qwen25_config(run_id)
    if stage not in {"smoke", "full", "evaluate", "upload"}:
        raise ValueError("Choose smoke, full, evaluate or upload")
    call = modal.Function.from_name("vietnamese-math-qwen25-math-sft", "pipeline").spawn(run_id, stage)
    record = {"app": "vietnamese-math-qwen25-math-sft", "stage": stage, "run_id": run_id, "function_call_id": call.object_id}
    output = Path("outputs") / f"{run_id}-{stage}-submission.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
