import json

from math_training.hub import build_qwen25_math_bundle
from math_training.qwen25_math_sft import qwen25_config
from math_training.state import write_json


def test_qwen25_config_uses_t4_training_settings():
    config = qwen25_config("qwen25-test")
    assert (config.model, config.rank, config.alpha, config.use_rslora) == (
        "Qwen/Qwen2.5-Math-1.5B-Instruct", 16, 16, False
    )
    assert (config.sft_epochs, config.sft_lr, config.sft_batch, config.sft_accumulation) == (
        1.0, 2e-5, 2, 16
    )
    assert (config.max_length, config.load_in_4bit, config.fp16, config.bf16) == (
        2048, True, True, False
    )


def test_bundle_includes_accuracy_and_resume_checkpoint(tmp_path):
    root = tmp_path / "run"
    config = qwen25_config()
    write_json(root / "run.json", {"config": config.to_dict(), "data_hash": "fixture"})
    write_json(root / "sft" / "complete.json", {"global_step": 2})
    write_json(root / "evaluation" / "validation-accuracy.json", {"n": 5, "correct": 2})
    adapter = root / "sft" / "adapter"
    write_json(adapter / "adapter_config.json", {"base_model_name_or_path": config.model})
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    checkpoint = root / "sft" / "checkpoint-2"
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json", "adapter_model.safetensors"):
        (checkpoint / name).parent.mkdir(parents=True, exist_ok=True)
        (checkpoint / name).write_bytes(b"checkpoint")
    write_json(checkpoint / "checkpoint-complete.json", {"global_step": 2})

    destination = build_qwen25_math_bundle(root, tmp_path / "bundle")

    assert (destination / "sft" / "adapter_model.safetensors").read_bytes() == b"adapter"
    assert (destination / "checkpoint-2" / "optimizer.pt").read_bytes() == b"checkpoint"
    assert json.loads((destination / "validation-accuracy.json").read_text())["correct"] == 2
