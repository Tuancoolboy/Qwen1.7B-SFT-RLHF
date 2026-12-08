"""Held-out final-answer accuracy; this module has no optimizer path."""

import json
from pathlib import Path

from .answer_tags import grade_tagged_answer, one_shot_messages, PROMPT_VERSION
from .state import write_json


def score_predictions(rows, completions):
    if len(rows) != len(completions):
        raise ValueError("Prediction count differs from evaluation count")
    records = []
    for row, completion in zip(rows, completions):
        grade = grade_tagged_answer(completion, row["final_answer"])
        records.append({"id": row["id"], "question": row["question"], "gold": row["final_answer"], "completion": completion, **grade})
    return records, {"n": len(records), "accuracy": sum(x["correct"] for x in records) / len(records), "parse_rate": sum(x["parsed"] for x in records) / len(records), "prompt_version": PROMPT_VERSION}


def evaluate_policy(root, stage, config, commit=lambda: None, max_new_tokens=384):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    root = Path(root)
    if stage not in {"sft", "ppo"}:
        raise ValueError("Evaluate sft or ppo")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    output = root / "evaluation" / stage if max_new_tokens == 384 else root / "evaluation" / f"{stage}-tokens-{max_new_tokens}"
    if (output / "complete.json").exists():
        return json.loads((output / "complete.json").read_text())
    if stage == "ppo" and not (root / "ppo" / "complete.json").exists():
        raise ValueError("PPO incomplete")
    rows = json.loads((root / "data" / "ppo_eval.json").read_text())
    base = config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16), torch_dtype=torch.bfloat16, device_map="auto")
    adapter = config["sft_adapter"] if stage == "sft" else str(root / "ppo" / "adapter")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    completions = []
    with torch.inference_mode():
        for row in rows:
            prompt = tokenizer.apply_chat_template(one_shot_messages(row["question"]), tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            completions.append(tokenizer.decode(generated[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))
            if len(completions) % 25 == 0:
                print(json.dumps({"stage": f"evaluate-{stage}", "completed": len(completions), "total": len(rows)}), flush=True)
    records, summary = score_predictions(rows, completions)
    summary["max_new_tokens"] = max_new_tokens
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(output / "complete.json", summary)
    commit()
    return summary
