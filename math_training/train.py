import json
from pathlib import Path
import statistics
import time
import math

from .config import messages
from .prepare import read_rows
from .rewards import correctness_reward
from .runtime import hardware, load_model, validate_run
from .state import latest_checkpoint, require_stage, write_json
from .tokenization import AssistantCollator, tokenize_sft


def _callbacks(root, commit):
    from transformers import TrainerCallback

    class PersistentLogs(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            write_json(
                Path(args.output_dir)
                / f"checkpoint-{state.global_step}"
                / "checkpoint-complete.json",
                {"global_step": state.global_step},
            )
            commit()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                record = {"step": state.global_step, **logs}
                with (Path(root) / "events.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    return [PersistentLogs()]


def _resume(stage_dir, resume):
    if (stage_dir / "complete.json").exists():
        raise ValueError("Stage already completed; use a new run_id to retrain")
    checkpoint = latest_checkpoint(stage_dir)
    if resume and not checkpoint:
        raise FileNotFoundError("No complete trainer checkpoint to resume")
    if checkpoint and not resume:
        raise ValueError("Existing checkpoint: pass --resume or use a new run_id")
    return checkpoint if resume else None


def _finish(trainer, tokenizer, stage_dir, commit, extra):
    import torch

    trainer.save_model(str(stage_dir / "adapter"))
    tokenizer.save_pretrained(str(stage_dir / "adapter"))
    trainer.save_state()
    summary = {
        "global_step": trainer.state.global_step,
        "log_history": trainer.state.log_history,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        **extra,
    }
    write_json(stage_dir / "complete.json", summary)
    commit()
    return summary


def train_sft(root, config, commit=lambda: None, resume=False, initial_adapter_root=None):
    validate_run(root, config)
    require_stage(root, "data")
    stage_dir = Path(root) / "sft"
    stage_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _resume(stage_dir, resume)
    hardware(root, config)
    if initial_adapter_root is not None:
        source = Path(initial_adapter_root)
        require_stage(source, "sft")
        model, tokenizer = load_model(source, config, stage="sft", training=True)
    else:
        model, tokenizer = load_model(root, config, training=True)
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(config.seed)
    datasets, lengths = {}, {}
    for split in ("sft_train", "sft_val"):
        raw = read_rows(root, split)
        tokens = [
            tokenize_sft(
                row,
                tokenizer,
                config.max_length,
                system_prompt=getattr(config, "system_prompt", None),
            )
            for row in raw
        ]
        kept = [row for row in tokens if row is not None]
        if not kept:
            raise ValueError(f"No valid tokenized rows: {split}")
        sizes = sorted(len(row["input_ids"]) for row in kept)
        lengths[split] = {
            "kept": len(kept),
            "dropped_overlength": len(raw) - len(kept),
            "min": min(sizes),
            "max": max(sizes),
            "mean": statistics.mean(sizes),
            "p95": sizes[int(0.95 * (len(sizes) - 1))],
        }
        datasets[split] = Dataset.from_list(kept)
    write_json(stage_dir / "tokenization.json", lengths)
    effective_batch = config.sft_batch * (
        1 if config.smoke else config.sft_accumulation
    )
    steps_per_epoch = max(1, math.ceil(len(datasets["sft_train"]) / effective_batch))
    save_eval_steps = (
        1
        if config.smoke
        else min(getattr(config, "save_eval_steps", 50), steps_per_epoch)
    )
    # Explicit token labels avoid chat-template generation-mask assumptions.
    args = TrainingArguments(
        output_dir=str(stage_dir),
        per_device_train_batch_size=config.sft_batch,
        per_device_eval_batch_size=config.sft_batch,
        gradient_accumulation_steps=1 if config.smoke else config.sft_accumulation,
        learning_rate=config.sft_lr,
        num_train_epochs=config.sft_epochs,
        max_steps=config.max_steps,
        bf16=config.bf16,
        fp16=config.fp16,
        optim=config.optim,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=1 if config.smoke else 20,
        eval_strategy="steps",
        eval_steps=save_eval_steps,
        save_strategy="steps",
        save_steps=save_eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        remove_unused_columns=False,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=datasets["sft_train"],
        eval_dataset=datasets["sft_val"],
        processing_class=tokenizer,
        data_collator=AssistantCollator(tokenizer.pad_token_id),
        callbacks=_callbacks(stage_dir, commit),
    )
    write_json(stage_dir / "training_args.json", args.to_dict())
    started = time.monotonic()
    trainer.train(resume_from_checkpoint=checkpoint)
    return _finish(
        trainer,
        tokenizer,
        stage_dir,
        commit,
        {"seconds": time.monotonic() - started, "source": config.model},
    )


def train_grpo(root, config, commit=lambda: None, resume=False):
    validate_run(root, config)
    require_stage(root, "data")
    require_stage(root, "sft")
    stage_dir = Path(root) / "grpo"
    stage_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _resume(stage_dir, resume)
    hardware(root)
    # Load SFT adapter without creating a new one; beta=0 avoids substituting base
    # weights for the SFT reference policy when adapters are disabled by TRL.
    model, tokenizer = load_model(root, config, stage="sft", training=True)
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from transformers import set_seed

    set_seed(config.seed)
    tokenizer.padding_side = "left"
    raw = read_rows(root, "grpo_train")
    accepted = []
    for row in raw:
        prompt = messages(row["question"])
        if (
            len(
                tokenizer.apply_chat_template(
                    prompt, tokenize=True, add_generation_prompt=True
                )
            )
            <= config.max_prompt_length
        ):
            accepted.append({"prompt": prompt, "answer": row["answer"]})
    if len(accepted) < config.grpo_batch:
        raise ValueError("Too few GRPO prompts after token-length filtering")

    args = GRPOConfig(
        output_dir=str(stage_dir),
        per_device_train_batch_size=config.grpo_batch,
        gradient_accumulation_steps=1 if config.smoke else config.grpo_accumulation,
        generation_batch_size=config.grpo_batch,
        num_generations=config.num_generations,
        max_prompt_length=config.max_prompt_length,
        max_completion_length=128 if config.smoke else config.max_completion_length,
        learning_rate=config.grpo_lr,
        num_train_epochs=config.grpo_epochs,
        max_steps=config.max_steps,
        beta=0.0,
        epsilon=0.2,
        loss_type="grpo",
        scale_rewards="group",
        use_vllm=False,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=1 if config.smoke else 10,
        save_steps=1 if config.smoke else 50,
        save_total_limit=3,
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    diagnostics = stage_dir / "rollout_metrics.jsonl"

    def accuracy_reward(completions, answer, **kwargs):
        rewards = correctness_reward(completions, answer)
        groups = [
            rewards[i : i + config.num_generations]
            for i in range(0, len(rewards), config.num_generations)
        ]
        metrics = {
            "reward_mean": statistics.mean(rewards),
            "reward_std": statistics.pstdev(rewards),
            "nonzero_advantage_fraction": statistics.mean(
                float(len(set(g)) > 1) for g in groups
            ),
        }
        with diagnostics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(metrics) + "\n")
        return rewards

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=args,
        reward_funcs=accuracy_reward,
        train_dataset=Dataset.from_list(accepted),
        callbacks=_callbacks(stage_dir, commit),
    )
    write_json(stage_dir / "training_args.json", args.to_dict())
    write_json(
        stage_dir / "prompt_lengths.json",
        {"kept": len(accepted), "dropped": len(raw) - len(accepted)},
    )
    started = time.monotonic()
    trainer.train(resume_from_checkpoint=checkpoint)
    return _finish(
        trainer,
        tokenizer,
        stage_dir,
        commit,
        {
            "seconds": time.monotonic() - started,
            "source": str(Path(root) / "sft" / "adapter"),
        },
    )
