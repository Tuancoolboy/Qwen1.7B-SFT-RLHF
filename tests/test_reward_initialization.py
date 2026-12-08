import pytest

from math_training.reward_stage import map_sft_lora_keys


def test_sft_lora_keys_match_reward_backbone_exactly():
    source = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"}
    target = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", "base_model.model.score.modules_to_save.default.weight"}
    assert map_sft_lora_keys(source, target) == {next(iter(source)): "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"}


def test_incomplete_sft_lora_is_rejected():
    with pytest.raises(ValueError, match="LoRA layout mismatch"):
        map_sft_lora_keys(set(), {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"})
