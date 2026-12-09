"""Publish only the completed PPO inference adapter from the Modal Volume."""

import json
import os
from pathlib import Path

import modal


app = modal.App("qwen3-math-ppo-public-release")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
secret = modal.Secret.from_name("huggingface-secret-2231new", required_keys=["HF_TOKEN"])
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface-hub==0.35.3")
    .add_local_file("qwen3_ppo_model_card.md", "/release/README.md")
    .add_local_file("docs/figures/sft-pass1.png", "/release/sft-pass1.png")
)
REPO_ID = "sanim05/qwen3-1.7b-vietnamese-math-ppo-100-trial"
ROOT = Path("/artifacts/qwen3-math-20261208-ppo-100-trial")
ADAPTER = ROOT / "ppo" / "adapter"
FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


def validate_source():
    artifacts.reload()
    if not (ROOT / "ppo" / "complete.json").is_file():
        raise FileNotFoundError("PPO run is not complete")
    missing = [name for name in FILES if not (ADAPTER / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inference files: {missing}")
    config = json.loads((ADAPTER / "adapter_config.json").read_text())
    if (config.get("peft_type"), config.get("r"), config.get("lora_alpha"),
            config.get("use_rslora")) != ("LORA", 16, 32, False):
        raise ValueError("Unexpected PPO adapter configuration")
    config["base_model_name_or_path"] = "Qwen/Qwen3-1.7B"
    return config


def api_for_owner():
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    if api.whoami()["name"] != "sanim05":
        raise ValueError("HF_TOKEN does not belong to sanim05")
    return api


@app.function(image=image, volumes={"/artifacts": artifacts}, secrets=[secret], timeout=600)
def inspect():
    from huggingface_hub.errors import RepositoryNotFoundError

    config = validate_source()
    api = api_for_owner()
    try:
        info = api.repo_info(REPO_ID, repo_type="model")
        existing = {"private": info.private, "sha": info.sha,
                    "files": api.list_repo_files(REPO_ID, repo_type="model")}
    except RepositoryNotFoundError:
        existing = None
    return {
        "repo_id": REPO_ID,
        "source_complete": True,
        "files": list(FILES),
        "adapter_size_bytes": (ADAPTER / "adapter_model.safetensors").stat().st_size,
        "base_model": config["base_model_name_or_path"],
        "existing_repo": existing,
    }


@app.function(image=image, volumes={"/artifacts": artifacts}, secrets=[secret], timeout=3600)
def publish():
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import RepositoryNotFoundError

    config = validate_source()
    api = api_for_owner()
    try:
        existing = api.repo_info(REPO_ID, repo_type="model")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None:
        files = set(api.list_repo_files(REPO_ID, repo_type="model"))
        if files - {".gitattributes"}:
            raise ValueError(f"Refusing to overwrite existing repository files: {sorted(files)}")
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(REPO_ID, repo_type="model")
    operations = [
        CommitOperationAdd(
            path_in_repo=name,
            path_or_fileobj=(json.dumps(config, indent=2).encode("utf-8")
                             if name == "adapter_config.json" else ADAPTER / name),
        )
        for name in FILES
    ]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=Path("/release/README.md")))
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="model",
        operations=operations,
        commit_message="Publish Qwen3 Vietnamese Math PPO trial inference adapter",
        parent_commit=info.sha,
    )
    final = api.repo_info(REPO_ID, repo_type="model")
    files = api.list_repo_files(REPO_ID, repo_type="model")
    if not final.private or any(name not in files for name in FILES) or "README.md" not in files:
        raise RuntimeError("Private PPO repository verification failed")
    return {"url": f"https://huggingface.co/{REPO_ID}", "commit": commit.oid,
            "private": final.private, "files": files}


@app.function(image=image, secrets=[secret], timeout=600)
def make_private():
    api = api_for_owner()
    api.update_repo_visibility(repo_id=REPO_ID, private=True, repo_type="model")
    info = api.repo_info(REPO_ID, repo_type="model")
    if not info.private:
        raise RuntimeError("PPO repository is still public")
    return {"url": f"https://huggingface.co/{REPO_ID}", "private": info.private}


@app.function(image=image, secrets=[secret], timeout=600)
def make_public():
    api = api_for_owner()
    files = set(api.list_repo_files(REPO_ID, repo_type="model"))
    required = set(FILES) | {"README.md", "figures/sft-pass1.png"}
    if not required.issubset(files):
        raise ValueError(f"PPO repository is incomplete: {sorted(required - files)}")
    api.update_repo_visibility(repo_id=REPO_ID, private=False, repo_type="model")
    info = api.repo_info(REPO_ID, repo_type="model")
    if info.private:
        raise RuntimeError("PPO repository is still private")
    return {"url": f"https://huggingface.co/{REPO_ID}", "private": info.private}


@app.function(image=image, secrets=[secret], timeout=600)
def update_card():
    from huggingface_hub import CommitOperationAdd

    api = api_for_owner()
    info = api.repo_info(REPO_ID, repo_type="model")
    files = set(api.list_repo_files(REPO_ID, repo_type="model"))
    if not set(FILES).issubset(files):
        raise ValueError("Expected the completed PPO repository")
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=Path("/release/README.md")),
            CommitOperationAdd(path_in_repo="figures/sft-pass1.png",
                               path_or_fileobj=Path("/release/sft-pass1.png")),
        ],
        commit_message="Update PPO trial model card and demo link",
        parent_commit=info.sha,
    )
    final = api.repo_info(REPO_ID, repo_type="model")
    files = set(api.list_repo_files(REPO_ID, repo_type="model"))
    if "figures/sft-pass1.png" not in files:
        raise RuntimeError("Model card update verification failed")
    return {"url": f"https://huggingface.co/{REPO_ID}", "private": final.private,
            "commit": commit.oid}


@app.local_entrypoint()
def main(action: str = "inspect"):
    if action not in {"inspect", "publish", "make-private", "make-public", "update-card"}:
        raise ValueError("Invalid action")
    result = {"inspect": inspect, "publish": publish,
              "make-private": make_private, "make-public": make_public,
              "update-card": update_card}[action].remote()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
