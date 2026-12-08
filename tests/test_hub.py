import pytest

from math_training.hub import build_bundle
from math_training.state import write_json


def test_only_final_models_and_aggregate_metrics_are_uploaded(tmp_path):
    run = tmp_path / "run"
    write_json(run / "run.json", {"config": {"smoke": False, "model": "base"}})
    for stage in ("sft", "grpo"):
        write_json(run / stage / "complete.json", {"global_step": 10})
        write_json(
            run / stage / "adapter" / "adapter_config.json",
            {"base_model_name_or_path": "base"},
        )
        (run / stage / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
        (run / stage / "adapter" / ".env").write_text("secret")
        (run / stage / "adapter" / "optimizer.pt").write_bytes(b"optimizer")
    for stage in ("base", "sft", "grpo"):
        write_json(
            run / "evaluation" / f"{stage}-metrics.json",
            {"stage": stage, "accuracy_pass_at_1": 0.1},
        )
    write_json(run / "data" / "test.json", [{"question": "private prompt"}])
    build_bundle(run, tmp_path / "bundle")
    names = {
        str(path.relative_to(tmp_path / "bundle"))
        for path in (tmp_path / "bundle").rglob("*")
        if path.is_file()
    }
    assert "sft/adapter_model.safetensors" in names
    assert "grpo/adapter_model.safetensors" in names
    assert "README.md" in names
    assert not any(".env" in p or "optimizer" in p or "test.json" in p for p in names)


def test_never_publish_smoke_as_final_model(tmp_path):
    write_json(tmp_path / "run.json", {"config": {"smoke": True}})
    with pytest.raises(ValueError, match="smoke"):
        build_bundle(tmp_path, tmp_path / "bundle")
