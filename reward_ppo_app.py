"""Independent reward-model and PPO pipeline after the completed SFT run."""

import json
from pathlib import Path

import modal

app = modal.App("vietnamese-math-reward-ppo")
artifacts = modal.Volume.from_name("vi-math-artifacts", create_if_missing=True)
cache = modal.Volume.from_name("vi-math-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("vi-math-hf-upload", required_keys=["HF_TOKEN"])
ROOT = Path("/artifacts/vi-math-reward-5epochs-20261206-v4")
SFT_REPO = "sanim05/llama-3.2-1b-vietnamese-math-sft-grpo-20261206"
BASE = "unsloth/Llama-3.2-1B-Instruct"
REWARD_REPO = "sanim05/llama-3.2-1b-vietnamese-math-reward-sft-init-5ep-20261206"
PPO_REPO = "sanim05/llama-3.2-1b-vietnamese-math-ppo-sft-init-5ep-20261206"

cpu_image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets==3.6.0", "huggingface-hub==0.35.3", "pyarrow==26.0.1")
    .add_local_python_source("math_training")
    .add_local_file("data/translated/distilabel-math-vi/dataset_vi.jsonl", "/source/argilla-vi.jsonl"))
gpu_image = (modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "UNSLOTH_DISABLE_STATISTICS": "1"})
    .add_local_python_source("math_training")
    .add_local_file("data/translated/distilabel-math-vi/dataset_vi.jsonl", "/source/argilla-vi.jsonl"))


def _config():
    return json.loads((ROOT / "run.json").read_text())["config"]


@app.function(image=gpu_image, gpu="A100", volumes={"/hf-cache": cache}, cpu=4, memory=16384, timeout=3600)
def quant_preflight():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16, device_map="auto")
    model.config.pad_token_id = tokenizer.pad_token_id
    with torch.inference_mode():
        score = model(**tokenizer("Tìm x: 2x + 4 = 10", return_tensors="pt").to(model.device)).logits
    return {"base": BASE, "score_shape": list(score.shape), "gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=4, memory=16384, timeout=3600)
def reward_init_preflight():
    import torch
    from datasets import Dataset
    from trl import RewardConfig, RewardTrainer
    from math_training.reward_stage import REWARD_TRAINING, initialize_reward_model, restore_reward_trainables, reward_dataset
    artifacts.reload()
    model, tokenizer, count = initialize_reward_model(_config())
    with torch.inference_mode():
        score = model(**tokenizer("Tìm x: 2x + 4 = 10", return_tensors="pt").to(model.device)).logits
    sample, _, _ = reward_dataset(_config()["argilla_jsonl"], 42)
    args = RewardConfig(output_dir="/tmp/reward-backward-preflight", max_steps=1, bf16=True, max_length=2048, logging_steps=1, save_strategy="no", eval_strategy="no", report_to="none", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, **REWARD_TRAINING)
    trainer = RewardTrainer(model=model, args=args, processing_class=tokenizer, train_dataset=Dataset.from_list(sample[:24]))
    names = restore_reward_trainables(trainer.model)
    trainer.train()
    return {"loaded_lora_tensors": count, "score_shape": list(score.shape), "backward_steps": trainer.state.global_step, "trainable_parameter_groups": len(names), "gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, secrets=[hf_secret], cpu=2, memory=4096, timeout=3600)
def prepare_data():
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from math_training.rl_data import prepare_ppo_rows, prepare_reward_rows
    from math_training.state import write_json
    from math_training.answer_tags import PROMPT_VERSION

    artifacts.reload()
    if (ROOT / "data" / "complete.json").exists():
        return json.loads((ROOT / "data" / "complete.json").read_text())
    api = HfApi()
    if not api.repo_info(SFT_REPO).private:
        raise ValueError("Expected private SFT source repo")
    revision = api.dataset_info("vuongtsc/vi-gsm8k-agentic").sha
    sft_revision = api.model_info(SFT_REPO).sha
    model_revision = api.model_info(BASE).sha
    source = ROOT / "sft-source"
    snapshot_download(repo_id=SFT_REPO, revision=sft_revision, allow_patterns=["sft-metamath-vi/*"], local_dir=str(source))
    sft_adapter = source / "sft-metamath-vi"
    if not (sft_adapter / "adapter_config.json").exists():
        raise FileNotFoundError("SFT adapter download incomplete")
    reward_train, reward_val, reward_report = prepare_reward_rows("/source/argilla-vi.jsonl", 42)
    raw = load_dataset("vuongtsc/vi-gsm8k-agentic", split="train", revision=revision)
    ppo_train, ppo_eval, ppo_report = prepare_ppo_rows(raw, 42)
    config = {"seed": 42, "base_model": BASE, "base_revision": model_revision, "sft_repo": SFT_REPO, "sft_revision": sft_revision, "sft_adapter": str(sft_adapter), "argilla_jsonl": "/source/argilla-vi.jsonl", "ppo_dataset": "vuongtsc/vi-gsm8k-agentic", "ppo_revision": revision, "prompt_version": PROMPT_VERSION, "reward_repo": REWARD_REPO, "ppo_repo": PPO_REPO}
    run = ROOT / "run.json"
    if run.exists() and json.loads(run.read_text()) != {"config": config}:
        raise ValueError("Immutable run configuration differs")
    write_json(run, {"config": config})
    for name, rows in (("reward_train", reward_train), ("reward_val", reward_val), ("ppo_train", ppo_train), ("ppo_eval", ppo_eval)):
        write_json(ROOT / "data" / f"{name}.json", rows)
    report = {"reward": reward_report, "ppo": ppo_report, "dataset_revision": revision, "sft_revision": sft_revision, "base_revision": model_revision, "prompt_version": PROMPT_VERSION}
    write_json(ROOT / "data" / "complete.json", report)
    artifacts.commit()
    print(json.dumps({"event": "data_prepared", "reward": reward_report["usable_rows"], "ppo_train": len(ppo_train), "ppo_eval": len(ppo_eval)}), flush=True)
    return report


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=86400, max_containers=1)
def reward_job():
    from math_training.reward_stage import train_reward
    artifacts.reload()
    if not (ROOT / "data" / "complete.json").exists():
        raise ValueError("Data not prepared")
    return train_reward(ROOT, _config(), artifacts.commit)


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=86400, max_containers=1)
def ppo_job():
    from math_training.ppo_stage import train_ppo
    artifacts.reload()
    return train_ppo(ROOT, _config(), artifacts.commit)


@app.function(image=gpu_image, gpu="A100", volumes={"/artifacts": artifacts, "/hf-cache": cache}, cpu=8, memory=32768, timeout=86400, max_containers=1)
def evaluate_job(stage: str):
    from math_training.rl_evaluate import evaluate_policy
    artifacts.reload()
    return evaluate_policy(ROOT, stage, _config(), artifacts.commit)


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, secrets=[hf_secret], cpu=2, memory=4096, timeout=3600)
def publish_job(stage: str):
    import tempfile
    import shutil
    from huggingface_hub import HfApi
    from math_training.state import write_json
    artifacts.reload()
    if stage not in {"reward", "ppo"} or not (ROOT / stage / "complete.json").exists():
        raise ValueError("Stage incomplete or unknown")
    config = _config()
    repo_id = config[f"{stage}_repo"]
    receipt = ROOT / stage / "upload.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise ValueError("Refusing to publish to a public repository")
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        shutil.copytree(ROOT / stage / "adapter", target / "adapter")
        shutil.copy2(ROOT / stage / "complete.json", target / "training-metrics.json")
        shutil.copy2(ROOT / "run.json", target / "run.json")
        if stage == "ppo":
            for name in ("sft", "ppo"):
                shutil.copy2(ROOT / "evaluation" / name / "complete.json", target / f"{name}-accuracy.json")
        (target / "README.md").write_text(f"# Vietnamese Math {stage.upper()}\n\nAdapter trained on Modal A100. Base model: {BASE}. See training-metrics.json and run.json.\n", encoding="utf-8")
        result = api.upload_folder(repo_id=repo_id, folder_path=str(target), commit_message=f"Save completed Vietnamese Math {stage.upper()} stage")
    write_json(receipt, {"repo_id": repo_id, "commit": result.oid})
    artifacts.commit()
    return {"repo_id": repo_id, "commit": result.oid}


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=1, memory=2048, timeout=86400, max_containers=1)
def reward_only_pipeline():
    prepare_data.remote()
    reward_job.remote()
    publish_job.remote("reward")
    return {"run": str(ROOT), "status": "reward_complete", "stop_after": "reward"}


@app.function(image=cpu_image, volumes={"/artifacts": artifacts}, cpu=1, memory=2048, timeout=86400, max_containers=1)
def pipeline():
    prepare_data.remote()
    reward_job.remote()
    publish_job.remote("reward")
    evaluate_job.remote("sft")
    ppo_job.remote()
    evaluate_job.remote("ppo")
    publish_job.remote("ppo")
    return {"run": str(ROOT), "status": "complete"}


@app.local_entrypoint()
def main(resume: bool = False, preflight: bool = False, stage: str = "reward"):
    from math_training.state import write_json
    if preflight:
        prepare_data.remote()
        print(json.dumps(reward_init_preflight.remote()), flush=True)
        return
    if stage not in {"reward", "full"}:
        raise ValueError("Choose reward or full")
    receipt_path = Path(f"outputs/reward-v4-{stage}-submission.json")
    if receipt_path.exists() and not resume:
        raise ValueError("Run already submitted; pass --resume only after checking the previous call")
    function = "reward_only_pipeline" if stage == "reward" else "pipeline"
    call = modal.Function.from_name("vietnamese-math-reward-ppo", function).spawn()
    receipt = {"app": "vietnamese-math-reward-ppo", "call_id": call.object_id, "run": str(ROOT), "status": "submitted", "stop_after": stage}
    write_json(receipt_path, receipt)
    print(json.dumps(receipt), flush=True)
