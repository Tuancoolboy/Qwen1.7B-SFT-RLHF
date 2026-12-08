import json
from pathlib import Path

from .state import latest_checkpoint


def resume_for_stage(root, stage, requested, pipeline_mode):
    if not requested:
        return False
    if not pipeline_mode:
        return True
    return latest_checkpoint(Path(root) / stage) is not None


def execution_steps(stage):
    choices = {
        "pipeline": ["prepare", "eval-base", "sft", "eval-sft", "grpo", "eval-grpo"],
        "prepare": ["prepare"],
        "sft": ["sft"],
        "grpo": ["grpo"],
        "evaluate": ["eval-base", "eval-sft", "eval-grpo"],
    }
    if stage not in choices:
        raise ValueError(f"Unknown stage {stage}; choose {', '.join(choices)} or smoke")
    return choices[stage]


def require_smoke(base, config):
    path = Path(base) / f"{config.run_id}-smoke" / "smoke-complete.json"
    if not path.exists():
        raise FileNotFoundError(
            "Run --stage smoke with the same --run-id before full GPU training"
        )
    previous = json.loads(path.read_text())["config"]
    current = config.to_dict()
    previous.pop("smoke", None)
    current.pop("smoke", None)
    if current != previous:
        raise ValueError(
            "Smoke configuration mismatch; run smoke for this configuration"
        )
