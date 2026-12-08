"""Configuration for the isolated Qwen3 supervised fine-tuning run."""

from .config import RunConfig


def qwen_config(run_id="qwen3-math-20261207", smoke=False):
    return RunConfig(
        run_id=run_id,
        smoke=smoke,
        model="Qwen/Qwen3-1.7B",
        rank=16,
        alpha=32,
        use_rslora=False,
        sft_epochs=1.0,
    )
