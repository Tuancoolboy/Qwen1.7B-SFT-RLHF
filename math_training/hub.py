"""Publish only final adapters and aggregate metrics, after explicit user opt-in."""

import json
from pathlib import Path
import shutil
import tempfile

from .state import require_stage, write_json

MODEL_FILES = {
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.model",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "config.json",
}


def build_bundle(root, destination):
    root, destination = Path(root), Path(destination)
    manifest = json.loads((root / "run.json").read_text())
    if manifest["config"]["smoke"]:
        raise ValueError("Cannot publish smoke weights as the final model")
    destination.mkdir(parents=True, exist_ok=True)
    for stage in ("sft", "grpo"):
        require_stage(root, stage)
        source = root / stage / "adapter"
        if not (source / "adapter_config.json").exists() or not any(
            (source / name).exists()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise FileNotFoundError(f"Missing final {stage} adapter")
        target = destination / stage
        target.mkdir()
        for path in source.iterdir():
            if path.name in MODEL_FILES and path.is_file() and not path.is_symlink():
                shutil.copy2(path, target / path.name)
    metrics = []
    for stage in ("base", "sft", "grpo"):
        source = root / "evaluation" / f"{stage}-metrics.json"
        metrics.append(json.loads(source.read_text()))
        target = destination / "evaluation"
        target.mkdir(exist_ok=True)
        shutil.copy2(source, target / source.name)
    write_json(destination / "run.json", manifest)
    base = manifest["config"]["model"]
    card = f'''---
base_model: {base}
library_name: peft
license: llama3.2
language:
- vi
tags:
- math
- lora
- sft
- grpo
---
# Vietnamese Math Llama 3.2 1B: SFT → GRPO

Two final LoRA adapters trained on Modal A100: `sft/` and `grpo/`.
These are adapters; the original base weights are required.
Training uses Vietnamese MetaMathQA and vi_gsm8k, with verifiable final-answer
reward for GRPO (beta=0, original GRPO loss). See run.json for configuration.

Load a checkpoint with PEFT on a CUDA machine:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

repo = "REPLACE_WITH_THIS_REPOSITORY_ID"
checkpoint = "grpo"  # or "sft"
base = AutoModelForCausalLM.from_pretrained("{base}", device_map="auto")
model = PeftModel.from_pretrained(base, repo, subfolder=checkpoint)
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=checkpoint)
```

Evaluation metrics are in `evaluation/`. They report final boxed-answer
accuracy, not proof that every reasoning step is valid. Duplicate filtering is
heuristic across English/Vietnamese and cannot guarantee absence of all
MetaMath/GSM8K problem variants. Review the limitations before citing results.

Raw datasets, test prompts, optimizer state and credentials are not included.
'''
    (destination / "README.md").write_text(card, encoding="utf-8")
    return destination


def publish(root, repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.repo_info(repo_id, repo_type="model")
    if not info.private:
        raise ValueError("Expected a private destination repository")
    with tempfile.TemporaryDirectory(prefix="vi-math-hub-") as directory:
        bundle = build_bundle(root, directory)
        card = bundle / "README.md"
        card.write_text(
            card.read_text().replace("REPLACE_WITH_THIS_REPOSITORY_ID", repo_id)
        )
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(bundle),
            commit_message="Save final Vietnamese Math SFT and GRPO adapters with evaluation",
        )
    result = {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "commit": commit.oid,
    }
    write_json(Path(root) / "huggingface-upload.json", result)
    return result


def build_sft_bundle(root, destination):
    root, destination = Path(root), Path(destination)
    manifest = json.loads((root / "run.json").read_text())
    from .sft_only import existing_sft_config

    existing_sft_config(manifest)
    training = require_stage(root, "sft")
    source = root / "sft" / "adapter"
    if not (source / "adapter_config.json").exists() or not any(
        (source / name).exists()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError("Missing final SFT adapter")
    target = destination / "sft-metamath-vi"
    target.mkdir(parents=True)
    for path in source.iterdir():
        if path.name in MODEL_FILES and path.is_file() and not path.is_symlink():
            shutil.copy2(path, target / path.name)
    write_json(destination / "run-sft-metamath.json", manifest)
    write_json(destination / "sft-training-metrics.json", training)
    base = manifest["config"]["model"]
    card = f"""---
base_model: {base}
library_name: peft
license: llama3.2
language:
- vi
tags:
- math
- lora
- sft
---
# Vietnamese Math — SFT on Vietnamese MetaMathQA 40K

Final adapter and tokenizer: `sft-metamath-vi/`. Base model: `{base}`.
GRPO was not run by this SFT-only pipeline. This checkpoint uses supervised fine-tuning.
Source: 5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated.
Only query_vi and response_vi are used as SFT text; English source questions
are used for duplicate/leakage checks only. The separately translated Argilla
preference dataset is not used to train this checkpoint.

Training/validation loss is in sft-training-metrics.json; these are not accuracy
measurements. No held-out math accuracy is claimed for this SFT-only run.
Raw datasets, API keys and optimizer state are not included.

Load with PEFT using subfolder="sft-metamath-vi" and load the tokenizer from
the same subfolder. The adapter requires the original base model weights.
"""
    (destination / "README.md").write_text(card, encoding="utf-8")
    return destination


def publish_sft(root, repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_info(repo_id).private:
        raise ValueError("Expected a private Hugging Face repository")
    with tempfile.TemporaryDirectory(prefix="vi-math-sft-") as directory:
        build_sft_bundle(root, directory)
        result = api.upload_folder(
            repo_id=repo_id,
            folder_path=directory,
            commit_message="Save Vietnamese MetaMath SFT adapter; stop before GRPO",
        )
    status = {
        "repo_id": repo_id,
        "commit": result.oid,
        "subfolder": "sft-metamath-vi",
    }
    write_json(Path(root) / "huggingface-sft-upload.json", status)
    return status


def build_qwen_sft_bundle(root, destination):
    from .state import latest_checkpoint

    root, destination = Path(root), Path(destination)
    manifest = json.loads((root / "run.json").read_text())
    config = manifest["config"]
    if config["model"] != "Qwen/Qwen3-1.7B" or config["smoke"]:
        raise ValueError("Only the completed full Qwen3 SFT run can be published")
    training = require_stage(root, "sft")
    adapter = root / "sft" / "adapter"
    checkpoint = latest_checkpoint(root / "sft")
    if not checkpoint:
        raise FileNotFoundError("Missing resumable SFT checkpoint")
    if not (adapter / "adapter_config.json").exists() or not any(
        (adapter / name).exists() for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError("Missing final SFT adapter")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "sft"
    target.mkdir()
    for path in adapter.iterdir():
        if path.name in MODEL_FILES and path.is_file() and not path.is_symlink():
            shutil.copy2(path, target / path.name)
    shutil.copytree(checkpoint, destination / Path(checkpoint).name, symlinks=False)
    write_json(destination / "run.json", manifest)
    write_json(destination / "sft-training-metrics.json", training)
    (destination / "README.md").write_text(
        "---\nbase_model: Qwen/Qwen3-1.7B\nlibrary_name: peft\n"
        "license: apache-2.0\nlanguage:\n- vi\ntags:\n- math\n- lora\n- sft\n---\n"
        "# Vietnamese Math Qwen3 1.7B SFT\n\n"
        "Fine-tuned for one epoch on Vietnamese MetaMathQA 40K. "
        "LoRA r=16, alpha=32, use_rslora=False.\n\n"
        "Load the adapter from `sft/` on top of `Qwen/Qwen3-1.7B`. "
        "The `checkpoint-*` folder contains trainer and optimizer state for resuming. "
        "Raw training data and credentials are excluded.\n",
        encoding="utf-8",
    )
    return destination


def publish_qwen_sft(root, repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_info(repo_id, repo_type="model").private:
        raise ValueError("Expected a private Hugging Face repository")
    with tempfile.TemporaryDirectory(prefix="qwen-sft-hub-") as directory:
        build_qwen_sft_bundle(root, directory)
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=directory,
            commit_message="Save Qwen3 Vietnamese Math SFT adapter and resume checkpoint",
        )
    result = {"repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}", "commit": commit.oid}
    write_json(Path(root) / "huggingface-qwen-upload.json", result)
    return result


def build_qwen25_math_bundle(root, destination):
    from .qwen25_math_sft import MODEL
    from .state import latest_checkpoint

    root, destination = Path(root), Path(destination)
    manifest = json.loads((root / "run.json").read_text())
    if manifest["config"]["model"] != MODEL or manifest["config"]["smoke"]:
        raise ValueError("Only a full Qwen2.5-Math SFT run can be published")
    training = require_stage(root, "sft")
    accuracy = json.loads((root / "evaluation" / "validation-accuracy.json").read_text())
    adapter = root / "sft" / "adapter"
    checkpoint = latest_checkpoint(root / "sft")
    if not checkpoint:
        raise FileNotFoundError("Missing resumable SFT checkpoint")
    if not (adapter / "adapter_config.json").exists() or not any(
        (adapter / name).exists() for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError("Missing final SFT adapter")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "sft"
    target.mkdir()
    for path in adapter.iterdir():
        if path.name in MODEL_FILES and path.is_file() and not path.is_symlink():
            shutil.copy2(path, target / path.name)
    shutil.copytree(checkpoint, destination / Path(checkpoint).name, symlinks=False)
    write_json(destination / "run.json", manifest)
    write_json(destination / "sft-training-metrics.json", training)
    write_json(destination / "validation-accuracy.json", accuracy)
    (destination / "README.md").write_text(
        "---\nbase_model: Qwen/Qwen2.5-Math-1.5B-Instruct\nlibrary_name: peft\n"
        "license: apache-2.0\nlanguage:\n- vi\ntags:\n- math\n- lora\n- sft\n---\n"
        "# Vietnamese MetaMathQA Qwen2.5-Math 1.5B SFT\n\n"
        "QLoRA FP16 on T4 for one epoch, using 25,947 cleaned training examples. "
        "The adapter is in `sft/`; the `checkpoint-*` directory contains "
        "optimizer and trainer state for resuming. Full validation accuracy "
        "and training metrics are included. Raw data and credentials are excluded.\n",
        encoding="utf-8",
    )
    return destination


def publish_qwen25_math_sft(root, repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    if not api.repo_info(repo_id, repo_type="model").private:
        raise ValueError("Expected a private Hugging Face repository")
    with tempfile.TemporaryDirectory(prefix="qwen25-math-hub-") as directory:
        build_qwen25_math_bundle(root, directory)
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=directory,
            commit_message="Save Vietnamese MetaMathQA Qwen2.5-Math adapter, checkpoint and validation accuracy",
        )
    result = {"repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}", "commit": commit.oid}
    write_json(Path(root) / "huggingface-qwen25-math-upload.json", result)
    return result
