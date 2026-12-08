"""Preserve the existing Vietnamese MetaMath SFT run and stop before GRPO."""

from .config import RunConfig

METAMATH = "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated"


def sft_only_steps(stage="pipeline"):
    choices = {
        "pipeline": ["sft", "upload-sft"],
        "sft": ["sft"],
        "upload-sft": ["upload-sft"],
    }
    if stage not in choices:
        raise ValueError("Choose pipeline, sft or upload-sft; GRPO is disabled")
    return choices[stage]


def existing_sft_config(manifest):
    config = RunConfig(**manifest["config"])
    if config.smoke or config.sft_dataset != METAMATH:
        raise ValueError(
            "Continue the original full Vietnamese MetaMath 40K SFT run only"
        )
    return config
