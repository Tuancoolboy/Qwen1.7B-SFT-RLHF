"""Preserve MetaMath 40K SFT → upload → stop; translate Argilla separately."""

import json
import os
from pathlib import Path

import modal

from math_training.sft_only import existing_sft_config, sft_only_steps
from math_training.translation import TranslationSettings, env_values, load_settings

app = modal.App("vietnamese-math-sft-only")
artifacts = modal.Volume.from_name("vi-math-artifacts", create_if_missing=True)
cache = modal.Volume.from_name("vi-math-hf-cache", create_if_missing=True)
ROOT = Path("/artifacts")
TRANSLATION = ROOT / "distilabel-math-vi"


deepseek_secrets = [
    modal.Secret.from_name("vi-math-deepseek", required_keys=["DEEPSEEK_API_KEY"])
]
upload_secrets = [
    modal.Secret.from_name("vi-math-hf-upload", required_keys=["HF_TOKEN"])
]
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets==3.6.0",
        "huggingface-hub==0.35.3",
        "pyarrow==26.0.1",
        "python-dotenv==1.2.1",
        "math-verify==0.8.0",
    )
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet"})
    .add_local_file(
        "data/raw/distilabel-math-preference-dpo/train.parquet", "/source/train.parquet"
    )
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


def _flush():
    artifacts.commit()
    cache.commit()


def _release_gpu():
    import gc
    import torch

    gc.collect()
    torch.cuda.empty_cache()


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=deepseek_secrets,
    cpu=2,
    memory=4096,
    timeout=86400,
    max_containers=1,
    max_inputs=1,
)
def translate_on_modal(settings_dict: dict):
    from math_training.translate import translate_dataset

    settings = TranslationSettings(
        api_key=os.environ.get("DEEPSEEK_API_KEY", ""), **settings_dict
    )
    artifacts.reload()
    try:
        return translate_dataset(
            "/source/train.parquet", TRANSLATION, settings, commit=artifacts.commit
        )
    finally:
        artifacts.commit()


@app.function(
    image=gpu_image,
    gpu=os.environ.get("MATH_GPU", "A100"),
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=8,
    memory=32768,
    timeout=86400,
    max_containers=1,
    max_inputs=1,
)
def train_sft_on_modal(config_dict: dict):
    from math_training.flow import require_smoke, resume_for_stage
    from math_training.runtime import validate_run
    from math_training.state import require_stage
    from math_training.train import train_sft

    config = existing_sft_config({"config": config_dict})
    artifacts.reload()
    cache.reload()
    root = ROOT / config.directory
    validate_run(root, config)
    require_smoke(ROOT, config)
    if (root / "sft" / "complete.json").exists():
        return require_stage(root, "sft")
    try:
        return train_sft(
            root,
            config,
            commit=_flush,
            resume=resume_for_stage(root, "sft", True, pipeline_mode=True),
        )
    finally:
        _flush()
        _release_gpu()


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=upload_secrets,
    cpu=2,
    memory=4096,
    timeout=3600,
    max_containers=1,
)
def upload_sft_on_modal(config_dict: dict, repo_id: str):
    from math_training.hub import publish_sft
    from math_training.runtime import validate_run

    config = existing_sft_config({"config": config_dict})
    artifacts.reload()
    root = ROOT / config.directory
    validate_run(root, config)
    result = publish_sft(root, repo_id)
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
def pipeline(run_id: str, stage: str = "pipeline", repo_id: str = ""):
    from math_training.config import RunConfig
    from math_training.progress import report_progress
    from math_training.state import require_stage, write_json

    artifacts.reload()
    root = ROOT / RunConfig(run_id=run_id).directory
    config = existing_sft_config(json.loads((root / "run.json").read_text()))
    require_stage(root, "data")
    write_json(
        root / "execution-plan.json",
        {
            "dataset": config.sft_dataset,
            "stop_after": "sft",
            "upload_sft": bool(repo_id),
            "grpo_enabled": False,
        },
    )
    artifacts.commit()
    results = {}
    for step in sft_only_steps(stage):
        artifacts.reload()
        report_progress(
            root, step, "starting", dataset=config.sft_dataset, grpo_enabled=False
        )
        artifacts.commit()
        if step == "sft":
            if (root / "sft" / "complete.json").exists():
                results[step] = {"status": "already_complete"}
            else:
                results[step] = train_sft_on_modal.remote(config.to_dict())
        elif step == "upload-sft":
            if repo_id:
                results[step] = upload_sft_on_modal.remote(config.to_dict(), repo_id)
            else:
                results[step] = {"status": "not_requested", "saved_on_modal": True}
        artifacts.reload()
        report_progress(root, step, "complete", grpo_enabled=False)
        artifacts.commit()
    write_json(
        root / "sft-only-result.json",
        {"steps": list(results), "stop_after": "sft", "grpo_enabled": False},
    )
    artifacts.commit()
    return {
        "directory": config.directory,
        "steps": list(results),
        "grpo_enabled": False,
    }


@app.local_entrypoint()
def main(stage: str = "all", run_id: str = "", repo_id: str = ""):
    from math_training.config import RunConfig
    from math_training.state import write_json

    if stage not in ("all", "translate"):
        sft_only_steps(stage)
    values = env_values()
    run_id = run_id or values.get("SFT_RUN_ID", "vi-math-20261206")
    directory = RunConfig(run_id=run_id).directory
    repo_id = repo_id or values.get("HF_REPO_ID", "")
    results = {}
    if stage in ("all", "translate"):
        settings = load_settings().public()
        call = modal.Function.from_name(
            "vietnamese-math-sft-only", "translate_on_modal"
        ).spawn(settings)
        record = {
            "function_call_id": call.object_id,
            "app": "vietnamese-math-sft-only",
            "stage": "translate-only",
            "source": "argilla/distilabel-math-preference-dpo",
            "output": str(TRANSLATION),
            "used_for_stage_one_sft": False,
        }
        write_json(Path("outputs") / "argilla-translation-submission.json", record)
        results["translation"] = record
    if stage != "translate":
        call = modal.Function.from_name("vietnamese-math-sft-only", "pipeline").spawn(
            run_id, stage="pipeline" if stage == "all" else stage, repo_id=repo_id
        )
        record = {
            "function_call_id": call.object_id,
            "app": "vietnamese-math-sft-only",
            "run_directory": directory,
            "repo_id": repo_id,
            "stop_after": "sft",
            "grpo_enabled": False,
        }
        write_json(Path("outputs") / f"{directory}-sft-only-submission.json", record)
        results["sft"] = record
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
