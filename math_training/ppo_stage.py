"""PPO from frozen SFT reference and frozen preference reward model."""

import json
from pathlib import Path

from .answer_tags import one_shot_messages, PROMPT_VERSION
from .state import write_json


def ppo_training_examples(rows):
    return [{"id": x["id"], "question": x["question"], "messages": one_shot_messages(x["question"])} for x in rows]


def train_ppo(root, config, commit=lambda: None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig, DataCollatorWithPadding
    from trl import PPOConfig, PPOTrainer

    root = Path(root)
    stage = root / "ppo"
    if (stage / "complete.json").exists():
        return json.loads((stage / "complete.json").read_text())
    if not (root / "reward" / "complete.json").exists():
        raise ValueError("Reward model incomplete")
    train = json.loads((root / "data" / "ppo_train.json").read_text())
    if any("final_answer" in item for item in train):
        raise ValueError("PPO training split contains gold answers")
    examples = ppo_training_examples(train)
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    records = []
    for item in examples:
        prompt = tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        tokens = tokenizer(prompt, truncation=True, max_length=1024, add_special_tokens=False)["input_ids"]
        if tokens:
            records.append({"input_ids": tokens})
    if not records:
        raise ValueError("No PPO prompts fit context")
    base = config["base_model"]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    def causal():
        return AutoModelForCausalLM.from_pretrained(base, quantization_config=quant, torch_dtype=torch.bfloat16, device_map="auto")
    def classifier():
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, quantization_config=quant, torch_dtype=torch.bfloat16, device_map="auto")
        model.config.pad_token_id = tokenizer.pad_token_id
        return model
    policy = PeftModel.from_pretrained(causal(), config["sft_adapter"], is_trainable=True)
    reference = PeftModel.from_pretrained(causal(), config["sft_adapter"], is_trainable=False)
    reward = PeftModel.from_pretrained(classifier(), str(root / "reward" / "adapter"), is_trainable=False)
    value = get_peft_model(classifier(), LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], modules_to_save=["score"], use_rslora=True))
    for model in (reference, reward):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    stage.mkdir(parents=True, exist_ok=True)
    args = PPOConfig(output_dir=str(stage), total_episodes=len(records), per_device_train_batch_size=1, gradient_accumulation_steps=8, num_ppo_epochs=1, num_mini_batches=1, learning_rate=1e-6, response_length=384, local_rollout_forward_batch_size=1, num_sample_generations=0, bf16=True, optim="paged_adamw_8bit", logging_steps=10, save_steps=25, save_total_limit=2, report_to="none", seed=config["seed"])
    trainer = PPOTrainer(args=args, processing_class=tokenizer, model=policy, ref_model=reference, reward_model=reward, value_model=value, train_dataset=Dataset.from_list(records), data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    trainer.save_model(str(stage / "adapter"))
    tokenizer.save_pretrained(stage / "adapter")
    trainer.save_state()
    summary = {"stage": "ppo", "global_step": trainer.state.global_step, "episodes": len(records), "prompt_version": PROMPT_VERSION, "log_history": trainer.state.log_history}
    write_json(stage / "complete.json", summary)
    commit()
    return summary
