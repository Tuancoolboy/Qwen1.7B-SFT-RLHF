---
language:
- vi
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
base_model: Qwen/Qwen3-1.7B
datasets:
- vuongtsc/vi-gsm8k-agentic
tags:
- qwen3
- vietnamese
- math
- ppo
- lora
---

# Qwen3 1.7B Vietnamese Math PPO Trial

This repository contains the **PPO trial LoRA adapter and tokenizer**, not the full base-model weights or training checkpoints. Load the adapter on top of [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). The policy was initialized from the [two-pass Vietnamese Math SFT adapter](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207).

## Training

The SFT adapter was trained on [Vietnamese MetaMathQA 40K](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated). A separate preference reward model was initialized from SFT LoRA weights and trained on translated chosen/rejected response pairs (2,070 training and 230 validation pairs). PPO then used **100 distinct training prompts** from [vuongtsc/vi-gsm8k-agentic](https://huggingface.co/datasets/vuongtsc/vi-gsm8k-agentic). Training ran for one pass over the prompts, with two PPO epochs per batch, a 384-token generation limit, and seed 42. The published artifact is the final policy adapter from this bounded trial.

### SFT initialization loss, epoch 1

![Training and validation loss for the first SFT epoch](figures/sft-pass1.png)

This figure shows the **first SFT epoch used to initialize the later PPO policy**. It does not show PPO training loss.

## Observed result and limitations

On a separate 100-question set, the SFT policy answered **20/100** correctly and this PPO policy answered **13/100** correctly under a strict answer-tag check. The comparison used greedy generation, a one-shot Vietnamese prompt, and a 384-new-token limit. This PPO trial did **not** improve the measured result. These numbers apply only to that evaluation setup and do not establish general math accuracy. The model can make arithmetic errors or omit the required `<answer>...</answer>` tag.

## Inference

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter_id = "sanim05/qwen3-1.7b-vietnamese-math-ppo-100-trial"
base_id = "Qwen/Qwen3-1.7B"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, adapter_id).eval()

question = "Một hộp có 12 viên bi, thêm 5 viên rồi lấy ra 3 viên. Còn bao nhiêu viên bi?"
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": f"Giải bài toán bằng tiếng Việt và đặt đáp án cuối trong thẻ <answer>...</answer>.\n\n{question}"}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=384,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
print(tokenizer.decode(output[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

The [training pipeline and loss plots](https://github.com/Tuancoolboy/Qwen1.7B-SFT-RLHF) are available in the project repository. A [live SFT/PPO comparison demo](https://tuancoolboy--qwen3-vietnamese-math-demo-web.us-east.modal.run) is also available.
