import pytest
import subprocess
import sys
from pathlib import Path

from math_training.config import RunConfig
from math_training.hub import build_sft_bundle
from math_training.sft_only import existing_sft_config, sft_only_steps
from math_training.state import write_json


def test_existing_run_settings_are_preserved_exactly():
    original = RunConfig(run_id="existing", sft_batch=8, sft_epochs=2).to_dict()
    assert existing_sft_config({"config": original}).to_dict() == original


def test_argilla_does_not_replace_the_stage_one_sft_dataset():
    config = RunConfig(sft_dataset="argilla/distilabel-math-preference-dpo")
    with pytest.raises(ValueError):
        existing_sft_config({"config": config.to_dict()})


def test_sft_only_pipeline_stops_before_grpo():
    assert sft_only_steps() == ["sft", "upload-sft"]
    with pytest.raises(ValueError):
        sft_only_steps("grpo")


def test_sft_upload_accepts_original_manifest_without_grpo_results(tmp_path):
    root = tmp_path / "run"
    write_json(root / "run.json", {"config": RunConfig().to_dict()})
    write_json(
        root / "sft" / "complete.json",
        {"global_step": 3, "log_history": [{"eval_loss": 1.2}]},
    )
    write_json(
        root / "sft" / "adapter" / "adapter_config.json",
        {"base_model_name_or_path": "base"},
    )
    (root / "sft" / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    build_sft_bundle(root, tmp_path / "bundle")
    assert (
        tmp_path / "bundle" / "sft-metamath-vi" / "adapter_model.safetensors"
    ).exists()
    assert not (tmp_path / "bundle" / "grpo").exists()
    assert "GRPO was not run" in (tmp_path / "bundle" / "README.md").read_text()


def test_modal_app_imports_without_the_legacy_grpo_app_module():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['modal_app'] = None; import sft_only_app",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
