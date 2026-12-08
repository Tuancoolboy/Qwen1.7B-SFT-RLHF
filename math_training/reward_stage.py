"""Train a pairwise preference reward head on translated Argilla rows."""

import json
from pathlib import Path

from .rl_data import prepare_reward_rows
from .state import write_json

REWARD_TRAINING = {
    "num_train_epochs": 5,
    "learning_rate": 5e-6,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 2,
}


def map_sft_lora_keys(source_keys, target_keys):
    """Require the SFT and reward LoRA tensors to cover the same backbone."""
    target = {
        name.replace(".lora_A.default.weight", ".lora_A.weight").replace(".lora_B.default.weight", ".lora_B.weight"): name
        for name in target_keys
        if ".lora_A.default.weight" in name or ".lora_B.default.weight" in name
    }
    source = set(source_keys)
    if source != set(target) or not source:
        raise ValueError(f"LoRA layout mismatch: source={len(source)} reward={len(target)}")
    return {name: target[name] for name in source}


def reward_dataset(path, seed):
    train, validation, report = prepare_reward_rows(path, seed)
    if not train or not validation:
        raise ValueError("Reward split is empty")
    return train, validation, report


def initialize_reward_model(config):
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors.torch import load_file
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    base = config["base_model"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, quantization_config=quant, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    source_config = json.loads((Path(config["sft_adapter"]) / "adapter_config.json").read_text())
    if source_config["peft_type"] != "LORA":
        raise ValueError("SFT adapter must be LoRA")
    peft = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=source_config["r"],
        lora_alpha=source_config["lora_alpha"],
        lora_dropout=source_config["lora_dropout"],
        target_modules=source_config["target_modules"],
        modules_to_save=["score"],
        use_rslora=source_config["use_rslora"],
    )
    model = get_peft_model(model, peft)
    source = Path(config["sft_adapter"]) / "adapter_model.safetensors"
    sft_weights = load_file(str(source), device="cpu")
    mapped = map_sft_lora_keys(sft_weights.keys(), model.state_dict().keys())
    loaded = model.state_dict()
    with torch.no_grad():
        for old_key, new_key in mapped.items():
            loaded[new_key].copy_(sft_weights[old_key].to(device=loaded[new_key].device, dtype=loaded[new_key].dtype))
    for old_key, new_key in mapped.items():
        if not torch.equal(loaded[new_key].cpu(), sft_weights[old_key]):
            raise ValueError(f"SFT LoRA did not load: {old_key}")
    del loaded, sft_weights
    return model, tokenizer, len(mapped)


def restore_reward_trainables(model):
    """TRL's k-bit preparation freezes an already wrapped PEFT model."""
    names = []
    for name, parameter in model.named_parameters():
        enabled = "lora_" in name or "modules_to_save" in name
        parameter.requires_grad_(enabled)
        if enabled:
            names.append(name)
    if not names or not any("modules_to_save" in name for name in names):
        raise RuntimeError("Reward LoRA or score head is not trainable")
    return names


def train_reward(root, config, commit=lambda: None):
    from datasets import Dataset
    from trl import RewardConfig, RewardTrainer

    root = Path(root)
    stage = root / "reward"
    if (stage / "complete.json").exists():
        return json.loads((stage / "complete.json").read_text())
    stage.mkdir(parents=True, exist_ok=True)
    train, validation, report = reward_dataset(config["argilla_jsonl"], config["seed"])
    write_json(stage / "data-manifest.json", report)
    model, tokenizer, loaded_count = initialize_reward_model(config)
    source = Path(config["sft_adapter"]) / "adapter_model.safetensors"
    write_json(stage / "sft-initialization.json", {"source_adapter": str(source), "loaded_lora_tensors": loaded_count, "sft_revision": config["sft_revision"]})
    training = {**REWARD_TRAINING, **config.get("reward_training", {})}
    args = RewardConfig(output_dir=str(stage), per_device_eval_batch_size=8, bf16=True, optim="paged_adamw_8bit", max_length=2048, logging_steps=20, eval_strategy="steps", eval_steps=50, save_strategy="steps", save_steps=50, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", report_to="none", gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, seed=config["seed"], **training)
    trainer = RewardTrainer(model=model, args=args, processing_class=tokenizer, train_dataset=Dataset.from_list(train), eval_dataset=Dataset.from_list(validation))
    trainable_names = restore_reward_trainables(trainer.model)
    trainer.train()
    trainer.save_model(str(stage / "adapter"))
    tokenizer.save_pretrained(stage / "adapter")
    trainer.save_state()
    summary = {"stage": "reward", "train_rows": len(train), "validation_rows": len(validation), "global_step": trainer.state.global_step, "best_model_checkpoint": trainer.state.best_model_checkpoint, "best_metric": trainer.state.best_metric, "log_history": trainer.state.log_history, "base_model": config["base_model"], "sft_initialized_lora_tensors": loaded_count, "sft_revision": config["sft_revision"], "trainable_parameter_groups": len(trainable_names), "training_config": training}
    write_json(stage / "complete.json", summary)
    commit()
    return summary
