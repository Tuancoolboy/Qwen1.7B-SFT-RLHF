---
language:
- vi
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-1.7B
datasets:
- 5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated
tags:
- qwen3
- vietnamese
- math
- sft
- lora
---

# Qwen3 1.7B Vietnamese Math SFT

This repository contains a **LoRA adapter and tokenizer**, not the full base-model weights. Load it on top of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). The adapter at the repository root is the completed second SFT pass from 8 December 2026. The repository name retains the date of the first pass. No PPO weights are included.

## Training

- Base model: `Qwen/Qwen3-1.7B`, trained with a 4-bit QLoRA base.
- Data: [Vietnamese MetaMathQA 40K](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated). After filtering and splitting, SFT used 25,947 training examples and 1,476 validation examples.
- Two consecutive SFT passes of one epoch each on the same split. The second pass continued from the first adapter; it did not start from the base model again.
- LoRA rank 16, alpha 32, `use_rslora=False`; learning rate `1e-4`; seed 42.
- Training was run on Modal A100. This public repository contains inference files only; raw training data, optimizer state, and PPO artifacts are excluded.

## Evaluation

On a separate held-out set of 100 Vietnamese math questions from `vuongtsc/vi-gsm8k-agentic`, this SFT adapter answered **20/100** correctly. The evaluator required exactly one `<answer>...</answer>` tag and parsed such a tag in **52/100** generations. Generation was greedy, with a one-shot Vietnamese prompt and a limit of 384 new tokens, using the base model in 4-bit NF4. These numbers describe this specific evaluation setup and do not establish general math accuracy. Longer generation limits have not been evaluated to completion.

The separate 100-example PPO trial reduced the strict score to 13/100, so its adapter is not published here.

## Use with Transformers and PEFT

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter_id = "sanim05/qwen3-1.7b-vietnamese-math-sft-20261207"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=dtype
).to(device)
model = PeftModel.from_pretrained(base, adapter_id).eval()

question = "Một hộp có 12 viên bi, thêm 5 viên rồi lấy ra 3 viên. Còn bao nhiêu viên?"
instruction = (
    "Hãy giải bài toán sau bằng tiếng Việt.\n"
    "Trình bày lời giải từng bước.\n"
    "Đặt đáp án cuối cùng trong thẻ <answer>...</answer>."
)
example = (
    "Bài toán mẫu: Tìm x biết 2x + 4 = 10.\n"
    "Lời giải mẫu: Trừ 4 ở hai vế: 2x = 6. "
    "Chia hai vế cho 2: x = 3. <answer>3</answer>"
)
messages = [{"role": "user", "content": f"{instruction}\n\n{example}\n\nBài toán: {question}"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(
        **inputs, max_new_tokens=384, do_sample=False,
        pad_token_id=tokenizer.pad_token_id
    )
print(tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

The code and training procedure are available in [Qwen1.7B-SFT-RLHF](https://github.com/Tuancoolboy/Qwen1.7B-SFT-RLHF). CPU inference is possible but slow for a 1.7B model.

## Limitations

This is an experimental research adapter. It often fails to produce the required answer tag within 384 tokens and can make arithmetic errors. Check its calculations before using the output. The training data is translated math instruction data, and filtering cannot guarantee removal of every near-duplicate problem across sources.
