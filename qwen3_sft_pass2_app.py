"""One additional QLoRA SFT epoch starting from the completed Qwen3 adapter."""

import json
from pathlib import Path
import shutil

import modal

from math_training.qwen_sft import qwen_config


app = modal.App("vietnamese-math-qwen3-sft-pass2")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
ROOT = Path("/artifacts")
SOURCE_RUN_ID = "qwen3-math-20261207"
RUN_ID = "qwen3-math-20261208-pass2"

cpu_image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("math_training")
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


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=2, memory=16384, timeout=3600)
def prepare_on_modal():
    from math_training.state import initialize_run, require_stage, write_json

    artifacts.reload()
    source = ROOT / qwen_config(SOURCE_RUN_ID).directory
    target = ROOT / qwen_config(RUN_ID).directory
    source_manifest = json.loads((source / "run.json").read_text())
    if source_manifest["config"] != qwen_config(SOURCE_RUN_ID).to_dict():
        raise ValueError("Source Qwen3 run configuration changed")
    require_stage(source, "sft")
    initialize_run(target, qwen_config(RUN_ID), source_manifest["data_hash"])
    if not (target / "data").exists():
        shutil.copytree(source / "data", target / "data")
    report = json.loads((target / "data" / "complete.json").read_text())
    if report["data_hash"] != source_manifest["data_hash"]:
        raise ValueError("Copied data hash does not match the source split")
    write_json(
        target / "continuation.json",
        {
            "source_run": SOURCE_RUN_ID,
            "source_adapter": str(source / "sft" / "adapter"),
            "additional_epochs": 1,
            "same_data_hash": source_manifest["data_hash"],
        },
    )
    artifacts.commit()
    return {"run_id": RUN_ID, "counts": report["counts"]}


@app.function(
    image=gpu_image,
    gpu="A100",
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=8,
    memory=32768,
    timeout=86400,
    max_containers=1,
)
def train_on_modal():
    from math_training.flow import resume_for_stage
    from math_training.state import require_stage
    from math_training.train import train_sft

    artifacts.reload()
    cache.reload()
    source = ROOT / qwen_config(SOURCE_RUN_ID).directory
    target = ROOT / qwen_config(RUN_ID).directory
    if (target / "sft" / "complete.json").exists():
        return require_stage(target, "sft")
    resume = resume_for_stage(target, "sft", requested=True, pipeline_mode=True)
    try:
        return train_sft(
            target,
            qwen_config(RUN_ID),
            commit=lambda: (artifacts.commit(), cache.commit()),
            resume=resume,
            initial_adapter_root=source,
        )
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main():
    prepared = prepare_on_modal.remote()
    call = train_on_modal.spawn()
    record = {
        "app": "vietnamese-math-qwen3-sft-pass2",
        "run_id": RUN_ID,
        "source_run_id": SOURCE_RUN_ID,
        "function_call_id": call.object_id,
        "counts": prepared["counts"],
    }
    output = Path("outputs") / f"{RUN_ID}-submission.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
