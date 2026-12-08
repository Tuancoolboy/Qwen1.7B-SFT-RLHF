"""Every training/evaluation job runs on Modal.com, never on the local GPU."""

import json
import os
from pathlib import Path

import modal

from math_training.config import RunConfig

app = modal.App("vietnamese-math-sft-grpo")
artifacts = modal.Volume.from_name("vi-math-artifacts", create_if_missing=True)
cache = modal.Volume.from_name("vi-math-hf-cache", create_if_missing=True)
ROOT = Path("/artifacts")
GPU = os.environ.get("MATH_GPU", "A100")
# Public Hugging Face repos can be loaded without a token. For gated/private
# access, set HF_SECRET to the name of a Modal Secret containing HF_TOKEN.
secret_name = os.environ.get("HF_SECRET", "")
secrets = (
    [modal.Secret.from_name(secret_name, required_keys=["HF_TOKEN"])]
    if secret_name
    else []
)


def _hub_secrets():
    if secret_name:
        return secrets
    if not modal.is_local():
        return []
    token = os.environ.get("HF_TOKEN")
    token_file = (
        Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        / "token"
    )
    if not token and token_file.is_file():
        token = token_file.read_text().strip()
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


hub_secrets = _hub_secrets()

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets==3.6.0",
        "huggingface-hub==0.35.3",
        "math-verify==0.8.0",
        "latex2sympy2-extended==1.10.2",
        "sympy==1.14.0",
    )
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_XET_CACHE": "/tmp/hf-xet",
            "TOKENIZERS_PARALLELISM": "false",
        }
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


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    secrets=secrets,
    timeout=7200,
    cpu=4,
    memory=16384,
    max_containers=1,
    max_inputs=1,
)
def prepare_data(config_dict: dict):
    from math_training.prepare import prepare

    config = RunConfig(**config_dict)
    artifacts.reload()
    cache.reload()
    try:
        return prepare(ROOT / config.directory, config)
    finally:
        _flush()


def _release_gpu():
    import gc
    import torch

    gc.collect()
    torch.cuda.empty_cache()


@app.function(
    image=gpu_image,
    gpu=GPU,
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    secrets=secrets,
    timeout=86400,
    cpu=8,
    memory=32768,
    max_containers=1,
    max_inputs=1,
)
def gpu_stage(config_dict: dict, stage: str, resume: bool = False):
    from math_training.flow import require_smoke
    from math_training.state import write_json

    config = RunConfig(**config_dict)
    artifacts.reload()
    cache.reload()
    if not config.smoke:
        require_smoke(ROOT, config)
    root = ROOT / config.directory
    try:
        if stage == "sft":
            from math_training.train import train_sft

            return train_sft(root, config, commit=_flush, resume=resume)
        if stage == "grpo":
            from math_training.train import train_grpo

            return train_grpo(root, config, commit=_flush, resume=resume)
        if stage.startswith("eval-"):
            from math_training.evaluate import evaluate

            return evaluate(root, config, stage.removeprefix("eval-"), commit=_flush)
        raise ValueError(f"Unknown GPU stage {stage}")
    except Exception as exc:
        # Store type and message, never environment variables or token values.
        write_json(
            root / "last_error.json",
            {"stage": stage, "type": type(exc).__name__, "message": str(exc)},
        )
        if "out of memory" in str(exc).lower():
            print(
                "OOM: reduce batch/completion/context length with a new run ID, or request MATH_GPU=A100-80GB."
            )
        raise
    finally:
        _flush()
        _release_gpu()


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    secrets=hub_secrets,
    timeout=3600,
    cpu=2,
    memory=4096,
    max_containers=1,
)
def upload_models(config_dict: dict, repo_id: str):
    from math_training.hub import publish
    from math_training.runtime import validate_run

    config = RunConfig(**config_dict)
    artifacts.reload()
    root = ROOT / config.directory
    validate_run(root, config)
    result = publish(root, repo_id)
    artifacts.commit()
    return result


@app.function(
    image=cpu_image,
    volumes={"/artifacts": artifacts},
    timeout=86400,
    cpu=1,
    memory=2048,
    max_containers=1,
)
def pipeline(
    config_dict: dict, stage: str = "pipeline", resume: bool = False, repo_id: str = ""
):
    from math_training.flow import execution_steps, require_smoke, resume_for_stage
    from math_training.progress import report_progress
    from math_training.state import write_json

    config = RunConfig(**config_dict)
    root = ROOT / config.directory
    artifacts.reload()
    if not config.smoke and stage not in ("prepare", "upload"):
        require_smoke(ROOT, config)
    if stage == "upload":
        if not repo_id:
            raise ValueError("Pass --repo-id for upload")
        return upload_models.remote(config_dict, repo_id)
    results = {}
    for step in execution_steps(stage):
        # Re-check after another function commits to the shared Volume.
        artifacts.reload()
        report_progress(root, step, "starting")
        artifacts.commit()
        if step == "prepare":
            results[step] = prepare_data.remote(config_dict)
        elif step in ("sft", "grpo") and (root / step / "complete.json").exists():
            # A pipeline continuation skips immutable completed stages.
            results[step] = {"status": "already_complete"}
        else:
            results[step] = gpu_stage.remote(
                config_dict,
                step,
                resume=resume_for_stage(root, step, resume, stage == "pipeline")
                if step in ("sft", "grpo")
                else False,
            )
        artifacts.reload()
        report_progress(root, step, "complete")
        artifacts.commit()
    artifacts.reload()
    if config.smoke and stage == "pipeline":
        write_json(
            root / "smoke-complete.json",
            {"config": config.to_dict(), "status": "passed"},
        )
    if repo_id and not config.smoke and stage == "pipeline":
        report_progress(root, "upload", "starting", repo_id=repo_id)
        artifacts.commit()
        results["upload"] = upload_models.remote(config_dict, repo_id)
        artifacts.reload()
        report_progress(root, "upload", "complete", repo_id=repo_id)
    write_json(root / "pipeline-summary.json", results)
    artifacts.commit()
    return {"directory": config.directory, "steps": list(results)}


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    run_id: str = "vi-math-v1",
    resume: bool = False,
    smoke: bool = False,
    sft_epochs: float = 1.0,
    grpo_epochs: float = 1.0,
    repo_id: str = "",
):
    from math_training.flow import execution_steps

    if stage == "smoke":
        smoke, stage = True, "pipeline"
    if stage != "upload":
        execution_steps(stage)
    config = RunConfig(
        run_id=run_id, smoke=smoke, sft_epochs=sft_epochs, grpo_epochs=grpo_epochs
    )
    print(f"Remote Modal GPU: {GPU}; artifacts: vi-math-artifacts/{config.directory}")
    if not config.smoke:
        from math_training.submit import submit_job

        result = submit_job(config, stage=stage, resume=resume, repo_id=repo_id)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return
    result = pipeline.remote(
        config.to_dict(), stage=stage, resume=resume, repo_id=repo_id
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
