"""T4 FP16 QLoRA configuration and validation accuracy for Qwen2.5-Math."""

import json
from pathlib import Path

from .config import RunConfig, messages
from .prepare import read_rows
from .rewards import boxed_answer, grade
from .runtime import load_model, validate_run
from .state import require_stage, write_json


MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"


def qwen25_config(run_id="qwen25-math-vi-20261208", smoke=False):
    return RunConfig(
        run_id=run_id,
        smoke=smoke,
        model=MODEL,
        max_length=2048,
        sft_batch=2,
        sft_accumulation=16,
        sft_lr=2e-5,
        sft_epochs=1.0,
        rank=16,
        alpha=16,
        use_rslora=False,
        fp16=True,
        bf16=False,
        load_in_4bit=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )


def evaluate_validation(root, config, commit=lambda: None):
    import torch

    root = Path(root)
    validate_run(root, config)
    require_stage(root, "sft")
    rows = read_rows(root, "sft_val")
    output = root / "evaluation"
    complete = output / "validation-accuracy.json"
    if complete.exists():
        return json.loads(complete.read_text())
    output.mkdir(parents=True, exist_ok=True)
    path = output / "validation-predictions.jsonl"
    from .progress import recover_jsonl

    records = recover_jsonl(path) if path.exists() else []
    for index, record in enumerate(records):
        if index >= len(rows) or record["index"] != index or record["question"] != rows[index]["question"]:
            raise ValueError("Validation prediction prefix does not match this run")
    model, tokenizer = load_model(root, config, stage="sft", training=False)
    with path.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for index in range(len(records), len(rows)):
            row = rows[index]
            prompt = tokenizer.apply_chat_template(
                messages(row["question"]), tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            generated = model.generate(
                **inputs,
                max_new_tokens=256 if config.smoke else 1024,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            completion = tokenizer.decode(
                generated[0][inputs.input_ids.shape[-1] :], skip_special_tokens=True
            )
            gold = boxed_answer(row["response"])
            score = grade(completion, gold)
            record = {
                "index": index,
                "question": row["question"],
                "gold_final_answer": gold,
                "completion": completion,
                "model_final_answer": score["final_answer"],
                "correct": bool(score["reward"]),
                "parsed": score["parsed"],
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            records.append(record)
            if (index + 1) % 10 == 0 or index + 1 == len(rows):
                commit()
                print(json.dumps({"validation_done": index + 1, "total": len(rows)}), flush=True)
    summary = {
        "model": config.model,
        "n": len(records),
        "correct": sum(x["correct"] for x in records),
        "accuracy": sum(x["correct"] for x in records) / len(records),
        "parse_rate": sum(x["parsed"] for x in records) / len(records),
        "max_new_tokens": 256 if config.smoke else 1024,
    }
    write_json(complete, summary)
    commit()
    return summary
