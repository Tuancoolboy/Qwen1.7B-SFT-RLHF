"""Independent translation and post-SFT upload; never starts/restarts GPU training."""

import json
import os
from pathlib import Path
import time

import modal

from math_training.translation import TranslationSettings, env_values, load_settings

app = modal.App("vietnamese-math-data-and-upload")
artifacts = modal.Volume.from_name("vi-math-artifacts", create_if_missing=True)
deepseek = modal.Secret.from_name(
    "vi-math-deepseek", required_keys=["DEEPSEEK_API_KEY"]
)
hf_upload = modal.Secret.from_name("vi-math-hf-upload", required_keys=["HF_TOKEN"])
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface-hub==0.35.3", "pyarrow==26.0.1", "python-dotenv==1.2.1")
    .add_local_file(
        "data/raw/distilabel-math-preference-dpo/train.parquet", "/source/train.parquet"
    )
    .add_local_python_source("math_training")
)


@app.function(
    image=image,
    volumes={"/artifacts": artifacts},
    secrets=[deepseek],
    cpu=2,
    memory=4096,
    timeout=86400,
    max_containers=1,
    max_inputs=1,
)
def translate_argilla(settings_dict: dict):
    from math_training.translate import translate_dataset

    settings = TranslationSettings(
        api_key=os.environ.get("DEEPSEEK_API_KEY", ""), **settings_dict
    )
    artifacts.reload()
    try:
        return translate_dataset(
            "/source/train.parquet",
            "/artifacts/distilabel-math-vi",
            settings,
            commit=artifacts.commit,
        )
    finally:
        artifacts.commit()


@app.function(
    image=image,
    volumes={"/artifacts": artifacts},
    secrets=[hf_upload],
    cpu=1,
    memory=2048,
    timeout=86400,
    max_containers=1,
)
def upload_when_sft_done(run_id: str, repo_id: str, pipeline_call_id: str = ""):
    from huggingface_hub import HfApi
    from math_training.config import RunConfig
    from math_training.hub import publish_sft
    from math_training.sft_only import existing_sft_config
    from math_training.state import write_json

    root = Path("/artifacts") / RunConfig(run_id=run_id).directory
    if not HfApi().repo_info(repo_id).private:
        raise ValueError("Expected a private Hugging Face upload destination")
    print(
        json.dumps({"event": "upload_destination_verified", "repo_id": repo_id}),
        flush=True,
    )
    deadline = time.monotonic() + 23 * 3600
    print(
        json.dumps(
            {"event": "waiting_for_sft", "run": run_id, "restart_training": False}
        ),
        flush=True,
    )
    while True:
        artifacts.reload()
        existing_sft_config(json.loads((root / "run.json").read_text()))
        if (root / "sft" / "complete.json").exists():
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "SFT not complete yet; checkpoints are preserved, resubmit upload watcher"
            )
        time.sleep(30)
    # This runs ONLY after the final SFT adapter and completion marker are
    # committed. It cancels the obsolete post-training controller, never a
    # running optimizer loop or an unfinished SFT checkpoint.
    if pipeline_call_id:
        try:
            modal.FunctionCall.from_id(pipeline_call_id).cancel(
                terminate_containers=False
            )
            print(
                "Final SFT is saved; obsolete post-training controller cancelled",
                flush=True,
            )
        except Exception as exc:
            print(
                f"Controller cleanup: {type(exc).__name__}; proceeding with SFT upload",
                flush=True,
            )
    receipt = root / "huggingface-sft-upload.json"
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result.get("repo_id") == repo_id:
            return result
    result = publish_sft(root, repo_id)
    write_json(
        root / "sft-only-result.json",
        {"stop_after": "sft", "grpo_enabled": False, "upload": result},
    )
    artifacts.commit()
    print(json.dumps({"event": "sft_uploaded_and_stopped", **result}), flush=True)
    return result


@app.local_entrypoint()
def main(stage: str = "all", run_id: str = "", repo_id: str = ""):
    from math_training.state import write_json

    if stage not in ("all", "translate", "upload-watch"):
        raise ValueError(
            "Choose all, translate or upload-watch; no training is started here"
        )
    values = env_values()
    run_id = run_id or values.get("SFT_RUN_ID", "vi-math-20261206")
    repo_id = repo_id or values.get("HF_REPO_ID", "")
    results = {}
    if stage in ("all", "translate"):
        previous = Path("outputs/argilla-translation-submission.json")
        if previous.exists():
            old = json.loads(previous.read_text())
            if old.get("app") == "vietnamese-math-sft-only":
                modal.FunctionCall.from_id(old["function_call_id"]).cancel(
                    terminate_containers=False
                )
        call = modal.Function.from_name(
            "vietnamese-math-data-and-upload", "translate_argilla"
        ).spawn(load_settings().public())
        results["translation"] = {
            "app": "vietnamese-math-data-and-upload",
            "function_call_id": call.object_id,
            "used_for_stage_one_sft": False,
        }
        write_json(previous, results["translation"])
    if stage in ("all", "upload-watch"):
        if not repo_id:
            raise ValueError("HF_REPO_ID is required")
        original = Path("outputs") / f"{run_id}-full-sft-only-submission.json"
        old_call = (
            json.loads(original.read_text())["function_call_id"]
            if original.exists()
            else ""
        )
        call = modal.Function.from_name(
            "vietnamese-math-data-and-upload", "upload_when_sft_done"
        ).spawn(run_id, repo_id, old_call)
        results["upload_watcher"] = {
            "app": "vietnamese-math-data-and-upload",
            "function_call_id": call.object_id,
            "run_id": run_id,
            "restart_training": False,
            "grpo_enabled": False,
        }
        write_json(
            Path("outputs/sft-upload-watcher-submission.json"),
            results["upload_watcher"],
        )
    print(json.dumps(results, indent=2), flush=True)
