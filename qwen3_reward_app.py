"""Reward model initialized from the completed second Qwen3 SFT epoch."""

import hashlib
import json
from pathlib import Path

import modal


app = modal.App("vietnamese-math-qwen3-reward")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
SOURCE = Path("/artifacts/qwen3-math-20261208-pass2-full/sft")
ROOT = Path("/artifacts/qwen3-math-20261208-pass2-reward")
DATA = Path("/source/argilla-vi.jsonl")
BASE = "Qwen/Qwen3-1.7B"

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .add_local_python_source("math_training")
    .add_local_file("data/translated/distilabel-math-vi/dataset_vi.jsonl", str(DATA))
)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet", "TOKENIZERS_PARALLELISM": "false", "UNSLOTH_DISABLE_STATISTICS": "1", "WANDB_DISABLED": "true"})
    .add_local_python_source("math_training")
    .add_local_file("data/translated/distilabel-math-vi/dataset_vi.jsonl", str(DATA))
)


def config():
    return json.loads((ROOT / "run.json").read_text())["config"]


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=2, memory=4096, timeout=3600)
def prepare():
    from math_training.reward_stage import reward_dataset
    from math_training.state import write_json

    artifacts.reload()
    if not (SOURCE / "complete.json").exists():
        raise FileNotFoundError("Qwen3 SFT epoch 2 is incomplete")
    adapter = SOURCE / "adapter"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).exists():
            raise FileNotFoundError(adapter / name)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_config["r"] != 16 or adapter_config["lora_alpha"] != 32 or adapter_config["use_rslora"]:
        raise ValueError("Unexpected Qwen3 SFT LoRA configuration")
    train, validation, report = reward_dataset(DATA, 42)
    settings = {
        "seed": 42,
        "base_model": BASE,
        "sft_adapter": str(adapter),
        "sft_revision": "qwen3-math-20261208-pass2-full",
        "argilla_jsonl": str(DATA),
        "reward_training": {"num_train_epochs": 2, "learning_rate": 5e-6, "per_device_train_batch_size": 8, "gradient_accumulation_steps": 2},
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }
    manifest = {"config": settings}
    if (ROOT / "run.json").exists() and json.loads((ROOT / "run.json").read_text()) != manifest:
        raise ValueError("Existing reward run has different configuration")
    write_json(ROOT / "run.json", manifest)
    write_json(ROOT / "data" / "complete.json", {"train_rows": len(train), "validation_rows": len(validation), **report})
    artifacts.commit()
    return {"run": str(ROOT), "train_rows": len(train), "validation_rows": len(validation), "source_adapter": str(adapter)}


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=4, memory=32768, timeout=3600)
def preflight():
    import torch
    from datasets import Dataset
    from trl import RewardConfig, RewardTrainer
    from math_training.reward_stage import initialize_reward_model, restore_reward_trainables, reward_dataset

    artifacts.reload()
    cache.reload()
    settings = config()
    model, tokenizer, count = initialize_reward_model(settings)
    rows, _, _ = reward_dataset(DATA, 42)
    args = RewardConfig(output_dir="/tmp/qwen3-reward-preflight", max_steps=1, bf16=True, max_length=2048, per_device_train_batch_size=2, gradient_accumulation_steps=1, save_strategy="no", eval_strategy="no", report_to="none", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = RewardTrainer(model=model, args=args, processing_class=tokenizer, train_dataset=Dataset.from_list(rows[:8]))
    names = restore_reward_trainables(trainer.model)
    trainer.train()
    cache.commit()
    return {"loaded_lora_tensors": count, "backward_steps": trainer.state.global_step, "trainable_parameter_groups": len(names), "gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=86400, max_containers=1)
def train():
    from math_training.reward_stage import train_reward

    artifacts.reload()
    cache.reload()
    if not (ROOT / "data" / "complete.json").exists():
        raise FileNotFoundError("Reward dataset not prepared")
    try:
        return train_reward(ROOT, config(), lambda: (artifacts.commit(), cache.commit()))
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main():
    prepared = prepare.remote()
    checked = preflight.remote()
    call = train.spawn()
    receipt = {"app": "vietnamese-math-qwen3-reward", "run": str(ROOT), "prepared": prepared, "preflight": checked, "function_call_id": call.object_id}
    output = Path("outputs/qwen3-math-20261208-pass2-reward-submission.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
