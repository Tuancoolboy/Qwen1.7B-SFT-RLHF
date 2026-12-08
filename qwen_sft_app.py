"""Isolated Qwen3 1.7B SFT on Modal with resumable checkpoints and HF upload."""

import json
import os
from pathlib import Path

import modal

from math_training.qwen_sft import qwen_config


app = modal.App("vietnamese-math-qwen3-sft")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts", create_if_missing=True)
cache = modal.Volume.from_name("vi-math-qwen-hf-cache", create_if_missing=True)
ROOT = Path("/artifacts")
HF_SECRETS = (
    []
    if os.environ.get("QWEN_SMOKE_NO_HF_SECRET") == "1"
    else [
        modal.Secret.from_name(
            os.environ.get("QWEN_HF_SECRET", "huggingface-secret-2231new"),
            required_keys=["HF_TOKEN"],
        )
    ]
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets==3.6.0",
        "huggingface-hub==0.35.3",
        "math-verify==0.8.0",
        "latex2sympy2-extended==1.10.2",
        "sympy==1.14.0",
    )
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
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=4,
    memory=16384,
    timeout=7200,
    max_containers=1,
)
def prepare_on_modal(run_id: str, smoke: bool):
    from math_training.prepare import prepare

    config = qwen_config(run_id, smoke)
    artifacts.reload()
    cache.reload()
    try:
        return prepare(ROOT / config.directory, config)
    finally:
        artifacts.commit()
        cache.commit()


@app.function(
    image=gpu_image,
    gpu=os.environ.get("MATH_GPU", "A100"),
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

    config = qwen_config(run_id, smoke)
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
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=HF_SECRETS,
    cpu=2,
    memory=8192,
    timeout=7200,
    max_containers=1,
)
def create_repo_on_modal(repo_name: str):
    from huggingface_hub import HfApi

    api = HfApi()
    username = api.whoami()["name"]
    if username != "sanim05":
        raise ValueError("HF_TOKEN must belong to sanim05 for this Qwen repository")
    repo_id = f"sanim05/{repo_name}"
    info = api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="model").private:
        raise ValueError("Destination Hugging Face repository must be private")
    return {"repo_id": repo_id, "url": str(info)}


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=HF_SECRETS,
    cpu=2,
    memory=8192,
    timeout=7200,
    max_containers=1,
)
def upload_on_modal(run_id: str, repo_id: str):
    from math_training.hub import publish_qwen_sft

    artifacts.reload()
    root = ROOT / qwen_config(run_id).directory
    result = publish_qwen_sft(root, repo_id)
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
def pipeline(run_id: str, stage: str, repo_name: str):
    from math_training.flow import require_smoke
    from math_training.state import write_json

    if stage not in {"smoke", "full", "upload"}:
        raise ValueError("Choose smoke, full or upload")
    config = qwen_config(run_id, smoke=stage == "smoke")
    root = ROOT / config.directory
    result = {"run_id": run_id, "stage": stage, "directory": config.directory}
    if stage == "full":
        artifacts.reload()
        require_smoke(ROOT, config)
    if stage in {"full", "upload"}:
        result["repository"] = create_repo_on_modal.remote(repo_name)
    if stage != "upload":
        result["data"] = prepare_on_modal.remote(run_id, config.smoke)["counts"]
        result["sft"] = train_on_modal.remote(run_id, config.smoke)["global_step"]
    if stage == "smoke":
        artifacts.reload()
        write_json(root / "smoke-complete.json", {"config": config.to_dict(), "status": "passed"})
        artifacts.commit()
    elif stage in {"full", "upload"}:
        result["upload"] = upload_on_modal.remote(run_id, result["repository"]["repo_id"])
    artifacts.reload()
    write_json(root / "qwen-pipeline-result.json", result)
    artifacts.commit()
    return result


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    run_id: str = "qwen3-math-20261207",
    repo_name: str = "qwen3-1.7b-vietnamese-math-sft-20261207",
):
    qwen_config(run_id)
    if stage not in {"smoke", "full", "upload"}:
        raise ValueError("Choose smoke, full or upload")
    call = modal.Function.from_name("vietnamese-math-qwen3-sft", "pipeline").spawn(
        run_id, stage, repo_name
    )
    record = {"app": "vietnamese-math-qwen3-sft", "stage": stage, "run_id": run_id, "repo_name": repo_name, "function_call_id": call.object_id}
    output = Path("outputs") / f"{run_id}-{stage}-qwen-submission.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
