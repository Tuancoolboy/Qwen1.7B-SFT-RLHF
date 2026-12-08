import csv
import json
from pathlib import Path
import time

from .config import messages
from .data import data_hash
from .prepare import read_rows
from .progress import recover_jsonl, report_progress
from .rewards import grade
from .runtime import hardware, load_model, validate_run
from .state import require_stage, write_json


def evaluate(root, config, stage, commit=lambda: None):
    if stage not in ("base", "sft", "grpo"):
        raise ValueError("Invalid evaluation stage")
    validate_run(root, config)
    require_stage(root, "data")
    if stage != "base":
        require_stage(root, stage)
    report_progress(root, f"eval-{stage}", "loading_model")
    hardware(root)
    model, tokenizer = load_model(root, config, stage=stage)
    import torch

    test = read_rows(root, "test")
    protocol = {
        "test_hash": data_hash(test),
        "system_prompt": messages("")[0]["content"],
        "max_new_tokens": 128 if config.smoke else config.max_completion_length,
        "do_sample": False,
        "verifier": "math-verify==0.8.0; last boxed answer only",
    }
    predictions = []
    out = Path(root) / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{stage}-predictions.jsonl"
    if target.exists():
        predictions = recover_jsonl(target)
        for i, record in enumerate(predictions):
            if (
                i >= len(test)
                or record["question"] != test[i]["question"]
                or record["protocol"] != protocol
            ):
                raise ValueError("Evaluation resume protocol mismatch")
    report_progress(
        root,
        f"eval-{stage}",
        "running",
        completed=len(predictions),
        total=len(test),
        percent=round(100 * len(predictions) / len(test), 1),
    )
    with target.open("a", encoding="utf-8") as stream:
        for row in test[len(predictions) :]:
            chat = tokenizer.apply_chat_template(
                messages(row["question"]), tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to(
                "cuda"
            )
            if (
                inputs.input_ids.shape[1] + protocol["max_new_tokens"]
                > config.max_length
            ):
                raise ValueError(
                    "Test prompt exceeds context; use a new run with a longer context"
                )
            torch.cuda.synchronize()
            started = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=protocol["max_new_tokens"],
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            completion = generated[0, inputs.input_ids.shape[1] :]
            text = tokenizer.decode(completion, skip_special_tokens=True)
            record = {
                "question": row["question"],
                "answer": row["answer"],
                "completion": text,
                **grade(text, row["answer"]),
                "tokens": len(completion),
                "seconds": seconds,
                "protocol": protocol,
            }
            predictions.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if len(predictions) % 10 == 0 or len(predictions) == len(test):
                report_progress(
                    root,
                    f"eval-{stage}",
                    "running",
                    completed=len(predictions),
                    total=len(test),
                    percent=round(100 * len(predictions) / len(test), 1),
                )
            if len(predictions) % 25 == 0:
                commit()
    n = len(predictions)
    summary = {
        "stage": stage,
        "n": n,
        "accuracy_pass_at_1": sum(p["reward"] for p in predictions) / n,
        "parse_rate": sum(p["parsed"] for p in predictions) / n,
        "mean_output_tokens": sum(p["tokens"] for p in predictions) / n,
        "mean_latency_seconds": sum(p["seconds"] for p in predictions) / n,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "protocol": protocol,
        "reasoning_review": "Review predictions manually; final answer accuracy is not reasoning accuracy.",
    }
    write_json(out / f"{stage}-metrics.json", summary)
    comparisons = []
    for name in ("base", "sft", "grpo"):
        path = out / f"{name}-metrics.json"
        if path.exists():
            item = json.loads(path.read_text())
            if item["protocol"] != protocol:
                raise ValueError("Comparison protocol mismatch")
            comparisons.append(
                {
                    k: v
                    for k, v in item.items()
                    if k not in ("protocol", "reasoning_review")
                }
            )
    write_json(out / "comparison.json", comparisons)
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    commit()
    report_progress(root, f"eval-{stage}", "complete", completed=n, total=n)
    commit()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
