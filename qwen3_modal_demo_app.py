"""On-demand Modal demo for the completed Qwen3 Vietnamese math adapters."""

from pathlib import Path

import modal


app = modal.App("qwen3-vietnamese-math-demo")
artifacts = modal.Volume.from_name("vi-math-qwen-artifacts")
cache = modal.Volume.from_name("vi-math-qwen-hf-cache")

SFT_ADAPTER = Path("/artifacts/qwen3-math-20261208-pass2-full/sft/adapter")
PPO_ADAPTER = Path("/artifacts/qwen3-math-20261208-ppo-100-trial/ppo/adapter")

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .pip_install_from_requirements("requirements-gpu.lock")
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true"})
    .add_local_python_source("math_training")
)
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]>=0.115,<1")
    .add_local_dir("modal_demo", "/demo")
)


@app.cls(
    image=gpu_image,
    gpu="T4",
    volumes={"/artifacts": artifacts, "/hf-cache": cache},
    cpu=2,
    memory=16384,
    timeout=600,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
)
class MathModels:
    @modal.enter()
    def load(self):
        import threading

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        artifacts.reload()
        cache.reload()
        for adapter in (SFT_ADAPTER, PPO_ADAPTER):
            if not (adapter / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Missing adapter: {adapter}")
        self.tokenizer = AutoTokenizer.from_pretrained(SFT_ADAPTER)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to("cuda")
        self.model = PeftModel.from_pretrained(base, SFT_ADAPTER, adapter_name="sft")
        self.model.load_adapter(PPO_ADAPTER, adapter_name="ppo")
        self.model.eval()
        self.lock = threading.Lock()

    @modal.method()
    def generate(self, question: str, selection: str, max_new_tokens: int):
        import re
        import time

        import torch

        from math_training.answer_tags import one_shot_messages

        question = question.strip()
        if not question or len(question) > 2000:
            raise ValueError("Câu hỏi phải có từ 1 đến 2000 ký tự")
        if selection not in {"base", "sft", "ppo", "both", "all"}:
            raise ValueError("Model được chọn không hợp lệ")
        if max_new_tokens not in {128, 256, 384, 1024, 2048}:
            raise ValueError("Giới hạn token không hợp lệ")
        prompt = self.tokenizer.apply_chat_template(
            one_shot_messages(question), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
        names = ("base", "sft", "ppo") if selection == "all" else (("sft", "ppo") if selection == "both" else (selection,))
        results = {}
        with self.lock, torch.inference_mode():
            for name in names:
                start = time.monotonic()
                if name == "base":
                    with self.model.disable_adapter():
                        output = self.model.generate(
                            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id,
                        )
                else:
                    self.model.set_adapter(name)
                    output = self.model.generate(
                        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                completion = self.tokenizer.decode(
                    output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True
                )
                completion = re.sub(r"<think>[\s\S]*?</think>\s*", "", completion, flags=re.I)
                completion = re.sub(r"<think>[\s\S]*$", "", completion, flags=re.I).strip()
                answers = re.findall(r"<answer>\s*(.*?)\s*</answer>", completion, flags=re.I | re.S)
                results[name] = {
                    "text": completion,
                    "answer": answers[0].strip() if len(answers) == 1 else None,
                    "seconds": round(time.monotonic() - start, 1),
                    "generated_tokens": int(output.shape[-1] - inputs.input_ids.shape[-1]),
                }
        return {"results": results, "selection": selection, "max_new_tokens": max_new_tokens}


@app.function(image=web_image, cpu=0.25, memory=512, max_containers=1, min_containers=0, scaledown_window=2)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    web_app = FastAPI(title="Qwen3 Vietnamese Math Demo")

    class GenerateRequest(BaseModel):
        question: str
        selection: str = "all"
        max_new_tokens: int = 2048

    @web_app.get("/")
    def home():
        return FileResponse("/demo/index.html")

    @web_app.get("/api/health")
    def health():
        return {"status": "ready", "models": ["base", "sft", "ppo"]}

    @web_app.post("/api/generate")
    def submit(body: GenerateRequest):
        if not body.question.strip() or len(body.question) > 2000:
            raise HTTPException(400, "Câu hỏi phải có từ 1 đến 2000 ký tự")
        if body.selection not in {"base", "sft", "ppo", "both", "all"} or body.max_new_tokens not in {128, 256, 384, 1024, 2048}:
            raise HTTPException(400, "Tùy chọn không hợp lệ")
        call = MathModels().generate.spawn(body.question, body.selection, body.max_new_tokens)
        return {"call_id": call.object_id}

    @web_app.get("/api/result/{call_id}")
    def result(call_id: str):
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=0)
        except TimeoutError:
            return JSONResponse({"status": "running"}, status_code=202)
        except Exception as exc:
            raise HTTPException(500, f"Inference thất bại: {type(exc).__name__}") from exc

    @web_app.post("/api/cancel/{call_id}")
    def cancel(call_id: str):
        try:
            modal.FunctionCall.from_id(call_id).cancel()
            return {"status": "cancelled"}
        except Exception as exc:
            raise HTTPException(500, f"Không hủy được: {type(exc).__name__}") from exc

    web_app.mount("/static", StaticFiles(directory="/demo"), name="static")
    return web_app
