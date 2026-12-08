"""Run ten held-out PPO questions against the uploaded Qwen SFT adapter."""

import json
from pathlib import Path

import modal

app = modal.App("vietnamese-math-qwen3-ppo-preview")
REPO = "sanim05/qwen3-1.7b-vietnamese-math-sft-20261207"
BASE = "Qwen/Qwen3-1.7B"
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")
gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "build-essential")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_XET_CACHE": "/tmp/hf-xet",
            "TOKENIZERS_PARALLELISM": "false",
            "UNSLOTH_DISABLE_STATISTICS": "1",
            "WANDB_DISABLED": "true",
        }
    )
    .add_local_python_source("math_training")
)


@app.function(
    image=gpu_image,
    gpu="A100",
    volumes={"/hf-cache": cache},
    secrets=[modal.Secret.from_name("huggingface-secret-2231new", required_keys=["HF_TOKEN"])],
    cpu=4,
    memory=16384,
    timeout=7200,
)
def evaluate_ten(rows: list[dict], model_kind: str = "sft"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from math_training.answer_tags import PROMPT_VERSION, grade_tagged_answer, one_shot_messages

    if model_kind not in {"base", "sft"}:
        raise ValueError("model_kind must be base or sft")
    tokenizer = (
        AutoTokenizer.from_pretrained(BASE)
        if model_kind == "base"
        else AutoTokenizer.from_pretrained(REPO, subfolder="sft")
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = base if model_kind == "base" else PeftModel.from_pretrained(base, REPO, subfolder="sft")
    model.eval()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    results = []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            messages = one_shot_messages(row["question"])
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=1024
            ).to(model.device)
            generated = model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                pad_token_id=tokenizer.pad_token_id,
            )
            completion = tokenizer.decode(
                generated[0][inputs.input_ids.shape[-1] :], skip_special_tokens=True
            )
            grade = grade_tagged_answer(completion, row["final_answer"])
            results.append(
                {
                    "id": row["id"],
                    "model": BASE if model_kind == "base" else REPO,
                    "model_kind": model_kind,
                    "question": row["question"],
                    "prompt_version": PROMPT_VERSION,
                    "thinking_enabled": True,
                    "max_new_tokens": 4096,
                    "do_sample": True,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "seed": 42,
                    "prompt_messages": messages,
                    "rendered_prompt": prompt,
                    "gold_final_answer": row["final_answer"],
                    "model_response": completion,
                    "model_final_answer": grade["final_answer"],
                    "correct": grade["correct"],
                    "parsed": grade["parsed"],
                }
            )
            print(json.dumps({"completed": index, "total": len(rows), "id": row["id"]}), flush=True)
    return results


@app.local_entrypoint()
def main(input_path: str, base_model: bool = False, output_path: str = ""):
    rows = json.loads(Path(input_path).read_text(encoding="utf-8"))[:10]
    if len(rows) != 10 or any(not {"id", "question", "final_answer"} <= row.keys() for row in rows):
        raise ValueError("Expected ten PPO evaluation rows with id, question and final_answer")
    results = evaluate_ten.remote(rows, "base" if base_model else "sft")
    target = Path(
        output_path
        or (
            "output/qwen3-base-ppo-test-10-thinking-sampling-4096.json"
            if base_model
            else "output/qwen3-ppo-test-10-thinking-sampling-4096.json"
        )
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(target), "n": len(results), "correct": sum(x["correct"] for x in results)}))
