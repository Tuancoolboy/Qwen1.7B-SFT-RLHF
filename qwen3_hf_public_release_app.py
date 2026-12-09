"""Inspect and publish the completed Qwen3 SFT adapter from Modal Volume."""

import json
import os
from pathlib import Path

import modal


app = modal.App("qwen3-math-sft-public-release")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
secret = modal.Secret.from_name("huggingface-secret-2231new", required_keys=["HF_TOKEN"])
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface-hub==0.35.3")
    .add_local_file("qwen3_sft_model_card.md", "/release/README.md")
    .add_local_file("docs/figures/sft-pass1.png", "/release/sft-epoch1-loss.png")
)
repo_id = "sanim05/qwen3-1.7b-vietnamese-math-sft-20261207"
root = Path("/artifacts/qwen3-math-20261208-pass2-full")
inspected_revision = "2718759539509d0b43776006905a1ac6ac269a9e"


@app.function(image=image, volumes={"/artifacts": artifacts}, secrets=[secret], timeout=600)
def inspect():
    from huggingface_hub import HfApi, hf_hub_download

    artifacts.reload()
    api = HfApi(token=os.environ["HF_TOKEN"])
    owner = api.whoami()["name"]
    if owner != "sanim05":
        raise ValueError(f"Unexpected Hugging Face owner: {owner}")
    info = api.repo_info(repo_id, repo_type="model")
    files = api.list_repo_files(repo_id, repo_type="model")
    card = Path(hf_hub_download(repo_id, "README.md", token=os.environ["HF_TOKEN"])).read_text()
    adapter = root / "sft" / "adapter"
    required = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    missing = [name for name in required if not (adapter / name).exists()]
    if missing or not (root / "sft" / "complete.json").exists():
        raise FileNotFoundError(f"Incomplete SFT pass 2 artifact: {missing}")
    return {
        "repo_id": repo_id,
        "private": info.private,
        "revision": info.sha,
        "files": files,
        "card": card,
        "adapter_config": json.loads((adapter / "adapter_config.json").read_text()),
        "adapter_size_bytes": (adapter / "adapter_model.safetensors").stat().st_size,
    }


@app.function(image=image, volumes={"/artifacts": artifacts}, secrets=[secret], timeout=3600)
def publish():
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    artifacts.reload()
    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.whoami()["name"] != "sanim05":
        raise ValueError("HF_TOKEN does not belong to sanim05")
    info = api.repo_info(repo_id, repo_type="model")
    if info.sha != inspected_revision or not info.private:
        raise ValueError("Repository changed since inspection or is already public")
    source = root / "sft" / "adapter"
    if not (root / "sft" / "complete.json").exists():
        raise FileNotFoundError("SFT pass 2 is incomplete")
    names = [
        "adapter_model.safetensors", "adapter_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
        "merges.txt", "added_tokens.json", "chat_template.jinja",
    ]
    if any(not (source / name).is_file() for name in names):
        raise FileNotFoundError("One or more inference files are missing")
    config = json.loads((source / "adapter_config.json").read_text())
    if config["peft_type"] != "LORA" or config["r"] != 16:
        raise ValueError("Unexpected adapter configuration")
    config["base_model_name_or_path"] = "Qwen/Qwen3-1.7B"
    old = api.list_repo_files(repo_id, repo_type="model")
    removable = [name for name in old if name not in {".gitattributes", "README.md"}]
    if any(not (name.startswith("sft/") or name.startswith("checkpoint-") or name in {"run.json", "sft-training-metrics.json"}) for name in removable):
        raise ValueError("Repository has unexpected files; refusing to delete them")
    operations = [CommitOperationDelete(path_in_repo=name) for name in removable]
    operations += [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=(
            json.dumps(config, indent=2).encode("utf-8") if name == "adapter_config.json"
            else source / name
        ))
        for name in names
    ]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=Path("/release/README.md")))
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=operations,
        commit_message="Publish Qwen3 Vietnamese Math SFT pass 2 inference adapter and model card",
        parent_commit=inspected_revision,
    )
    api.update_repo_visibility(repo_id=repo_id, private=False, repo_type="model")
    final = api.repo_info(repo_id, repo_type="model")
    files = api.list_repo_files(repo_id, repo_type="model")
    if final.private or any(name.startswith(("checkpoint-", "sft/")) for name in files):
        raise RuntimeError("Public repository verification failed")
    return {"url": f"https://huggingface.co/{repo_id}", "commit": commit.oid, "private": final.private, "files": files}


@app.function(image=image, secrets=[secret], timeout=600)
def update_card():
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.whoami()["name"] != "sanim05":
        raise ValueError("HF_TOKEN does not belong to sanim05")
    info = api.repo_info(repo_id, repo_type="model")
    if info.private or "adapter_model.safetensors" not in api.list_repo_files(repo_id, repo_type="model"):
        raise ValueError("Expected the public SFT inference repository")
    card = Path("/release/README.md")
    if "## Evaluation" in card.read_text():
        raise ValueError("Evaluation section is still present locally")
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card),
            CommitOperationAdd(path_in_repo="figures/sft-epoch1-loss.png",
                               path_or_fileobj=Path("/release/sft-epoch1-loss.png")),
        ],
        commit_message="Add SFT epoch 1 training loss figure to model card",
        parent_commit=info.sha,
    )
    final = api.repo_info(repo_id, repo_type="model")
    files = api.list_repo_files(repo_id, repo_type="model")
    if final.private or "figures/sft-epoch1-loss.png" not in files:
        raise RuntimeError("Public SFT figure verification failed")
    return {"url": f"https://huggingface.co/{repo_id}", "commit": commit.oid,
            "private": final.private, "figure": "figures/sft-epoch1-loss.png"}


@app.local_entrypoint()
def main(action: str = "inspect"):
    if action not in {"inspect", "publish", "update-card"}:
        raise ValueError("action must be inspect, publish or update-card")
    result = {"inspect": inspect, "publish": publish, "update-card": update_card}[action].remote()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
