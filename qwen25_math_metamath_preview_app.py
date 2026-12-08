"""Five-question Vietnamese MetaMath validation preview for Qwen2.5-Math."""

import json
from pathlib import Path

import modal

from math_training.config import SYSTEM


app = modal.App("qwen25-math-metamath-preview")
MODEL = "Qwen/Qwen2.5-Math-1.5B-Instruct"
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env({"HF_HOME": "/hf-cache", "HF_XET_CACHE": "/tmp/hf-xet", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("math_training")
)


@app.function(
    image=gpu_image,
    gpu="T4",
    volumes={"/hf-cache": cache},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def infer_five(rows: list[dict]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from math_training.rewards import boxed_answer, grade

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    results = []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": row["question"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            response = tokenizer.decode(
                output[0][inputs.input_ids.shape[-1] :], skip_special_tokens=True
            )
            gold = boxed_answer(row["response"])
            score = grade(response, gold)
            results.append(
                {
                    "validation_index": index - 1,
                    "question": row["question"],
                    "prompt_messages": messages,
                    "rendered_prompt": prompt,
                    "reference_response": row["response"],
                    "reference_final_answer": gold,
                    "model_response": response,
                    "model_final_answer": score["final_answer"],
                    "correct": bool(score["reward"]),
                    "max_new_tokens": 1024,
                }
            )
            print(json.dumps({"completed": index, "total": len(rows)}), flush=True)
    cache.commit()
    return results


@app.local_entrypoint()
def main(input_path: str):
    rows = json.loads(Path(input_path).read_text(encoding="utf-8"))[:5]
    if len(rows) != 5 or any(not {"question", "response"} <= row.keys() for row in rows):
        raise ValueError("Expected five Vietnamese MetaMath validation rows")
    results = infer_five.remote(rows)
    output = Path("output")
    output.mkdir(exist_ok=True)
    json_path = output / "qwen25-math-metamath-val-5.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Qwen2.5-Math-1.5B-Instruct trên 5 câu Vietnamese MetaMathQA",
        "",
        "Nguồn: 5 câu đầu của tập validation SFT đã tách từ Vietnamese MetaMathQA 40K (1.476 câu).",
        "Model gốc không fine-tune trên tập này. Inference trên T4 FP16, greedy, tối đa 1024 token đầu ra.",
        "",
    ]
    for index, row in enumerate(results, 1):
        lines.extend(
            [
                f"## Câu {index} — validation index {row['validation_index']}",
                "",
                "**Câu hỏi:**",
                "",
                "~~~text",
                row["question"],
                "~~~",
                "",
                "**Prompt gửi vào model:**",
                "",
                "~~~text",
                row["rendered_prompt"],
                "~~~",
                "",
                "**Lời giải tham chiếu từ dataset:**",
                "",
                "~~~text",
                row["reference_response"],
                "~~~",
                "",
                f"**Đáp án chuẩn:** `{row['reference_final_answer']}`",
                "",
                "**Câu trả lời model:**",
                "",
                "~~~text",
                row["model_response"],
                "~~~",
                "",
                f"**Đáp án cuối của model:** `{row['model_final_answer']}`",
                "",
                f"**Đối chiếu đáp án cuối:** {'Đúng' if row['correct'] else 'Sai'}",
                "",
            ]
        )
    report = output / "qwen25-math-metamath-val-5.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"markdown": str(report), "json": str(json_path), "correct": sum(x["correct"] for x in results)}))
