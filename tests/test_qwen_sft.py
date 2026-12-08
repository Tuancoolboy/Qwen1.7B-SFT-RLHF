import json

from math_training.config import RunConfig
from math_training.hub import build_qwen_sft_bundle
from math_training.state import write_json
from math_training.qwen_sft import qwen_config


def test_qwen_bundle_contains_final_adapter_and_resumable_checkpoint(tmp_path):
    root = tmp_path / "qwen-run"
    config = RunConfig(model="Qwen/Qwen3-1.7B", rank=16, alpha=32, use_rslora=False)
    write_json(root / "run.json", {"config": config.to_dict(), "data_hash": "fixture"})
    write_json(root / "sft" / "complete.json", {"global_step": 50})
    adapter = root / "sft" / "adapter"
    write_json(adapter / "adapter_config.json", {"base_model_name_or_path": config.model})
    (adapter / "adapter_model.safetensors").write_bytes(b"final")
    checkpoint = root / "sft" / "checkpoint-50"
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json", "adapter_model.safetensors"):
        (checkpoint / name).parent.mkdir(parents=True, exist_ok=True)
        (checkpoint / name).write_bytes(b"checkpoint")
    write_json(checkpoint / "checkpoint-complete.json", {"global_step": 50})

    destination = build_qwen_sft_bundle(root, tmp_path / "bundle")

    assert (destination / "sft" / "adapter_model.safetensors").read_bytes() == b"final"
    assert (destination / "checkpoint-50" / "optimizer.pt").read_bytes() == b"checkpoint"
    assert json.loads((destination / "run.json").read_text())["config"]["use_rslora"] is False


def test_qwen_run_uses_requested_model_lora_and_epoch():
    config = qwen_config("qwen-test")
    assert (config.model, config.rank, config.alpha, config.use_rslora, config.sft_epochs) == (
        "Qwen/Qwen3-1.7B", 16, 32, False, 1.0
    )
    assert config.directory == "qwen-test-full"
