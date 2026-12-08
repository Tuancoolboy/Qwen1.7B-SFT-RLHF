# Qwen3 1.7B Vietnamese Math: SFT → Reward Model → PPO

An end-to-end fine-tuning experiment for Vietnamese math reasoning. The project starts with supervised fine-tuning (SFT) of `Qwen/Qwen3-1.7B`, trains a separate preference reward model, and runs a small PPO trial. The [published SFT adapter](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207) contains the completed second SFT pass. The PPO adapter is an experimental checkpoint used in the [interactive SFT/PPO demo](https://tuancoolboy--qwen3-vietnamese-math-demo-web.us-east.modal.run).

## Training pipeline

```mermaid
flowchart LR
    A[Qwen3 1.7B base model] --> B[SFT pass 1]
    D[Vietnamese MetaMathQA 40K] --> E[Clean, deduplicate, split]
    E --> B
    B --> C[SFT pass 2<br/>continue the same adapter]
    F[Translated preference pairs] --> G[Reward model training]
    C --> G
    C --> H[PPO policy initialization]
    G --> H
    I[100 Vietnamese math prompts] --> H
    H --> J[PPO adapter]
    C --> K[Held-out comparison]
    J --> K
```

The second SFT pass resumes the first adapter on the **same training split**. Reward training initializes its LoRA weights from the completed SFT adapter and learns a scalar preference score from chosen/rejected response pairs. PPO then starts from the SFT policy and uses the trained reward model. The reward model and PPO policy are separate artifacts.

## Data and configuration

| Stage | Data | Split used | Key settings |
| --- | --- | --- | --- |
| SFT, passes 1 and 2 | [Vietnamese MetaMathQA 40K](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated) | 25,947 train / 1,476 validation | One epoch per pass; QLoRA 4-bit NF4; LoRA rank 16, alpha 32; learning rate `1e-4`; maximum sequence length 2,048; effective batch size 64; seed 42 |
| Reward model | Translated chosen/rejected preference pairs | 2,070 train / 230 validation | Two epochs; learning rate `5e-6`; batch size 8 × accumulation 2; best checkpoint selected by validation loss |
| PPO trial | [vi-gsm8k-agentic](https://huggingface.co/datasets/vuongtsc/vi-gsm8k-agentic) | 100 distinct training prompts / 100 held-out questions | One training epoch; two PPO epochs per batch; maximum 384 generated tokens; seed 42 |

For SFT, examples without a usable final answer and duplicate examples were removed before splitting. The PPO training prompts do not include gold answers, and the 100 validation questions are disjoint from its training prompts. All three stages used `Qwen/Qwen3-1.7B` as the backbone. See [`math_training/qwen_sft.py`](math_training/qwen_sft.py), [`qwen3_sft_pass2_app.py`](qwen3_sft_pass2_app.py), [`qwen3_reward_app.py`](qwen3_reward_app.py), and [`qwen3_ppo_trial_app.py`](qwen3_ppo_trial_app.py) for the implemented configurations.

## Training and validation loss

These plots use the trainer's recorded loss values. Training loss is logged every 20 optimizer steps; validation loss is measured every 50 steps. Loss values from different stages measure different objectives, so they should be read within each plot.

### SFT pass 1

![SFT pass 1 training and validation loss](docs/figures/sft-pass1.svg)

The recorded training loss moves from **1.2956** at step 20 to **0.3724** at step 400. Validation loss moves from **0.4864** at step 50 to **0.3665** at step 400.

### SFT pass 2

![SFT pass 2 training and validation loss](docs/figures/sft-pass2.svg)

Continuing the first adapter, training loss moves from **0.3739** at step 20 to **0.3466** at step 400. Validation loss moves from **0.3663** at step 50 to **0.3422** at step 400. Each SFT pass completed 406 optimizer steps.

### Preference reward model

![Reward model training and validation loss](docs/figures/reward.svg)

The best recorded validation loss is **0.6803**; the selected reward checkpoint is from step 200. This is pairwise preference loss, not a measure of answer accuracy.

The underlying trainer logs are in [`docs/metrics`](docs/metrics), and the figures can be regenerated with `python scripts/plot_qwen3_losses.py` after installing Matplotlib.

## Held-out PPO trial

On the separate 100-question Vietnamese math set, the SFT policy answered **20/100** correctly and the PPO policy answered **13/100** correctly under a strict exact-answer-tag check. Generation was greedy with a one-shot Vietnamese prompt and a 384-token limit. This small trial did not improve that metric; it does not establish general mathematical ability. Training and validation loss plots above describe SFT and reward optimization, not PPO answer accuracy.

## Use the SFT model

The [Hugging Face repository](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207) provides a LoRA adapter and tokenizer, **not merged base-model weights**. Load it on top of [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) with Transformers and PEFT; the model card includes an inference example. The [demo](https://tuancoolboy--qwen3-vietnamese-math-demo-web.us-east.modal.run) runs both the published SFT adapter and the separate PPO trial adapter for side-by-side inspection.

This is an experimental research project. Responses can contain arithmetic errors or omit the requested `<answer>...</answer>` tag, and the translated data may retain near-duplicate problems despite filtering.
