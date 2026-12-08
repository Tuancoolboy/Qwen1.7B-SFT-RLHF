"""Bounded 100-question PPO experiment after Qwen3 SFT and reward training."""

import hashlib
import json
from pathlib import Path
import shutil
import time

import modal


app = modal.App("vietnamese-math-qwen3-ppo-100-trial")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
ROOT = Path("/artifacts/qwen3-math-20261208-ppo-100-trial")
SFT = Path("/artifacts/qwen3-math-20261208-pass2-full/sft")
REWARD = Path("/artifacts/qwen3-math-20261208-pass2-reward/reward")
TRAIN_SOURCE = Path("/source/ppo-train.json")
VALIDATION_SOURCE = Path("/source/ppo-validation.json")

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .add_local_python_source("math_training")
    .add_local_file("data/derived/vi-gsm8k-ppo-trial/train-source.json", str(TRAIN_SOURCE))
    .add_local_file("data/derived/vi-gsm8k-ppo-trial/validation-source.json", str(VALIDATION_SOURCE))
)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet", "TOKENIZERS_PARALLELISM": "false", "UNSLOTH_DISABLE_STATISTICS": "1", "WANDB_DISABLED": "true"})
    .add_local_python_source("math_training")
)


def config():
    return json.loads((ROOT / "run.json").read_text())["config"]


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=2, memory=4096, timeout=3600)
def prepare():
    from math_training.data import normalize
    from math_training.state import write_json

    artifacts.reload()
    for source in (SFT / "complete.json", SFT / "adapter" / "adapter_model.safetensors", REWARD / "complete.json", REWARD / "adapter" / "adapter_model.safetensors"):
        if not source.exists():
            raise FileNotFoundError(source)
    train = json.loads(TRAIN_SOURCE.read_text())[:100]
    validation = json.loads(VALIDATION_SOURCE.read_text())[:100]
    if len(train) != 100 or len(validation) != 100:
        raise ValueError("Expected 100 train and 100 validation questions")
    train_questions = {normalize(row["question"]) for row in train}
    validation_questions = {normalize(row["question"]) for row in validation}
    if len(train_questions) != 100 or len(validation_questions) != 100 or train_questions & validation_questions:
        raise ValueError("PPO trial train and validation questions overlap")
    if any("final_answer" in row for row in train) or any("final_answer" not in row for row in validation):
        raise ValueError("PPO gold answer leakage or missing validation gold")
    settings = {
        "seed": 42,
        "base_model": "Qwen/Qwen3-1.7B",
        "sft_adapter": str(SFT / "adapter"),
        "reward_adapter": str(ROOT / "reward" / "adapter"),
        "dataset": "vuongtsc/vi-gsm8k-agentic",
        "dataset_revision": "13190f41e5cdf298640d6001377ad6335fe42570",
        "train_source_sha256": hashlib.sha256(TRAIN_SOURCE.read_bytes()).hexdigest(),
        "validation_source_sha256": hashlib.sha256(VALIDATION_SOURCE.read_bytes()).hexdigest(),
        "ppo_training": {"num_train_samples": 100, "num_train_epochs": 1, "num_ppo_epochs": 2, "max_new_tokens": 384},
    }
    run = {"config": settings}
    if (ROOT / "run.json").exists() and json.loads((ROOT / "run.json").read_text()) != run:
        raise ValueError("Existing PPO trial configuration differs")
    if not (ROOT / "reward" / "adapter").exists():
        shutil.copytree(REWARD / "adapter", ROOT / "reward" / "adapter")
    shutil.copy2(REWARD / "complete.json", ROOT / "reward" / "complete.json")
    write_json(ROOT / "run.json", run)
    write_json(ROOT / "data" / "ppo_train.json", train)
    write_json(ROOT / "data" / "ppo_eval.json", validation)
    write_json(ROOT / "data" / "complete.json", {"train_rows": 100, "validation_rows": 100, "source_train_rows": len(json.loads(TRAIN_SOURCE.read_text())), "source_validation_rows": len(json.loads(VALIDATION_SOURCE.read_text())), "train_source_sha256": settings["train_source_sha256"], "validation_source_sha256": settings["validation_source_sha256"]})
    artifacts.commit()
    return {"run": str(ROOT), "train_rows": 100, "validation_rows": 100}


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=7200)
def preflight():
    from math_training.qwen_ppo_trial import train_trial

    artifacts.reload()
    cache.reload()
    try:
        result = train_trial(ROOT, config(), sample_count=4)
        return {"steps": result["global_step"], "gpu_max_memory_gib": result["gpu_max_memory_gib"], "metrics": result["metrics"]}
    finally:
        cache.commit()


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=86400, max_containers=1)
def train():
    from math_training.qwen_ppo_trial import train_trial

    artifacts.reload()
    cache.reload()
    try:
        return train_trial(ROOT, config(), commit=lambda: (artifacts.commit(), cache.commit()))
    finally:
        artifacts.commit()
        cache.commit()


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=4, memory=16384, timeout=86400, max_containers=1)
def evaluate(stage: str, max_new_tokens: int = 384):
    from math_training.rl_evaluate import evaluate_policy
    from math_training.state import write_json

    artifacts.reload()
    cache.reload()
    start = time.monotonic()
    try:
        result = evaluate_policy(ROOT, stage, config(), artifacts.commit, max_new_tokens=max_new_tokens)
        output = ROOT / "evaluation" / (stage if max_new_tokens == 384 else f"{stage}-tokens-{max_new_tokens}")
        write_json(output / "timing.json", {"wall_time_seconds": round(time.monotonic() - start, 1)})
        artifacts.commit()
        return result
    finally:
        cache.commit()


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=1, memory=2048, timeout=86400, max_containers=1)
def pipeline():
    from math_training.state import write_json

    before = evaluate.remote("sft")
    trained = train.remote()
    after = evaluate.remote("ppo")
    report = {"before": before, "after": after, "ppo": {k: trained[k] for k in ("episodes", "unique_train_samples", "global_step", "wall_time_seconds", "gpu_max_memory_gib", "metrics")}}
    write_json(ROOT / "trial-report.json", report)
    artifacts.commit()
    return report


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=1, memory=2048, timeout=86400, max_containers=1)
def compare_1024():
    from math_training.state import write_json

    before = evaluate.remote("sft", 1024)
    after = evaluate.remote("ppo", 1024)
    report = {"before": before, "after": after, "max_new_tokens": 1024}
    write_json(ROOT / "trial-report-tokens-1024.json", report)
    artifacts.commit()
    return report


@app.local_entrypoint()
def run_compare_1024():
    call = compare_1024.spawn()
    print(json.dumps({"function_call_id": call.object_id, "run": str(ROOT), "max_new_tokens": 1024}), flush=True)


@app.local_entrypoint()
def main():
    prepared = prepare.remote()
    checked = preflight.remote()
    call = pipeline.spawn()
    receipt = {"app": "vietnamese-math-qwen3-ppo-100-trial", "run": str(ROOT), "prepared": prepared, "preflight": checked, "function_call_id": call.object_id}
    output = Path("outputs/qwen3-math-20261208-ppo-100-trial-submission.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
