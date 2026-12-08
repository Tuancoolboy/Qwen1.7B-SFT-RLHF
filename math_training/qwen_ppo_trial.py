"""A bounded Qwen3 PPO trial with independent actor, critic, reward and reference."""

import json
import math
import time
from pathlib import Path

from .answer_tags import PROMPT_VERSION, one_shot_messages
from .state import write_json


def trial_prompts(rows, tokenizer):
    records = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(one_shot_messages(row["question"]), tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, truncation=True, max_length=1024, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"Empty PPO prompt for {row['id']}")
        records.append({"input_ids": ids})
    return records


def summarize_ppo_logs(log_history):
    names = ("objective/scores", "objective/kl", "policy/approxkl_avg", "loss/policy_avg", "loss/value_avg")
    result = {}
    for name in names:
        values = [float(row[name]) for row in log_history if name in row]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Missing or nonfinite PPO metric: {name}")
        result[name] = {"first": values[0], "last": values[-1], "min": min(values), "max": max(values)}
    return result


def train_trial(root, config, sample_count=None, commit=lambda: None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig, DataCollatorWithPadding
    from trl import PPOConfig, PPOTrainer

    root = Path(root)
    settings = config["ppo_training"]
    count = sample_count or settings["num_train_samples"]
    if count != settings["num_train_samples"] and sample_count is None:
        raise ValueError("PPO sample count differs from run configuration")
    stage = root / "ppo" if sample_count is None else Path("/tmp/qwen3-ppo-preflight")
    if sample_count is None and (stage / "complete.json").exists():
        return json.loads((stage / "complete.json").read_text())
    if not (root / "reward" / "complete.json").exists():
        raise FileNotFoundError("Reward model is incomplete")
    rows = json.loads((root / "data" / "ppo_train.json").read_text())[:count]
    if len(rows) != count or any("final_answer" in row for row in rows):
        raise ValueError("PPO train data missing or contains gold answers")

    base = config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    records = trial_prompts(rows, tokenizer)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

    def causal():
        return AutoModelForCausalLM.from_pretrained(base, quantization_config=quant, torch_dtype=torch.bfloat16, device_map="auto")

    def classifier():
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, quantization_config=quant, torch_dtype=torch.bfloat16, device_map="auto")
        model.config.pad_token_id = tokenizer.pad_token_id
        return model

    policy = PeftModel.from_pretrained(causal(), config["sft_adapter"], is_trainable=True)
    reference = PeftModel.from_pretrained(causal(), config["sft_adapter"], is_trainable=False)
    reward = PeftModel.from_pretrained(classifier(), config["reward_adapter"], is_trainable=False)
    source_lora = json.loads((Path(config["sft_adapter"]) / "adapter_config.json").read_text())
    value = get_peft_model(classifier(), LoraConfig(task_type=TaskType.SEQ_CLS, r=source_lora["r"], lora_alpha=source_lora["lora_alpha"], lora_dropout=0, target_modules=source_lora["target_modules"], modules_to_save=["score"], use_rslora=source_lora["use_rslora"]))
    for frozen in (reference, reward):
        frozen.eval()
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)
    if not any(parameter.requires_grad for parameter in policy.parameters()) or not any(parameter.requires_grad for parameter in value.parameters()):
        raise RuntimeError("Actor or critic has no trainable parameters")

    stage.mkdir(parents=True, exist_ok=True)
    args = PPOConfig(
        output_dir=str(stage),
        total_episodes=len(records),
        num_train_epochs=settings["num_train_epochs"],
        num_ppo_epochs=settings["num_ppo_epochs"],
        response_length=settings["max_new_tokens"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_mini_batches=1,
        learning_rate=1e-6,
        local_rollout_forward_batch_size=1,
        num_sample_generations=0,
        stop_token="eos",
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="steps" if sample_count is None else "no",
        save_steps=5,
        save_total_limit=2,
        report_to="none",
        seed=config["seed"],
    )
    trainer = PPOTrainer(args=args, processing_class=tokenizer, model=policy, ref_model=reference, reward_model=reward, value_model=value, train_dataset=Dataset.from_list(records), data_collator=DataCollatorWithPadding(tokenizer))
    start = time.monotonic()
    trainer.train()
    duration = time.monotonic() - start
    metrics = summarize_ppo_logs(trainer.state.log_history)
    summary = {"stage": "ppo", "episodes": trainer.state.episode, "unique_train_samples": len(rows), "global_step": trainer.state.global_step, "wall_time_seconds": round(duration, 1), "gpu_max_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2), "prompt_version": PROMPT_VERSION, "training_config": settings, "metrics": metrics, "log_history": trainer.state.log_history}
    if sample_count is None:
        policy.save_pretrained(stage / "adapter")
        tokenizer.save_pretrained(stage / "adapter")
        trainer.save_state()
        write_json(stage / "complete.json", summary)
        commit()
    return summary
