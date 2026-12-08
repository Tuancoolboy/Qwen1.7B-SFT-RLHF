import pytest

from math_training.config import RunConfig
from math_training.flow import execution_steps, require_smoke, resume_for_stage
from math_training.state import write_json


def test_pipeline_order_and_smoke_separation():
    steps = execution_steps("pipeline")
    assert steps == ["prepare", "eval-base", "sft", "eval-sft", "grpo", "eval-grpo"]
    assert RunConfig(smoke=True).directory != RunConfig(smoke=False).directory
    with pytest.raises(ValueError):
        execution_steps("typo")


def test_full_requires_matching_successful_smoke(tmp_path):
    config = RunConfig(run_id="a")
    with pytest.raises(FileNotFoundError):
        require_smoke(tmp_path, config)
    write_json(
        tmp_path / "a-smoke" / "smoke-complete.json",
        {"config": RunConfig(run_id="a", smoke=True).to_dict()},
    )
    require_smoke(tmp_path, config)
    with pytest.raises(ValueError):
        require_smoke(tmp_path, RunConfig(run_id="a", sft_lr=2e-4))


def test_pipeline_resumes_sft_and_starts_new_grpo(tmp_path):
    checkpoint = tmp_path / "sft" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}")
    (checkpoint / "optimizer.pt").write_bytes(b"optimizer")
    for name in (
        "scheduler.pt",
        "rng_state.pth",
        "adapter_config.json",
        "adapter_model.safetensors",
        "checkpoint-complete.json",
    ):
        (checkpoint / name).write_bytes(b"state")
    assert resume_for_stage(tmp_path, "sft", requested=True, pipeline_mode=True)
    assert not resume_for_stage(tmp_path, "grpo", requested=True, pipeline_mode=True)
    assert resume_for_stage(tmp_path, "grpo", requested=True, pipeline_mode=False)
