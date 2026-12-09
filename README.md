# Qwen3 1.7B Vietnamese Math: SFT → Reward Model → PPO

An end-to-end fine-tuning experiment for Vietnamese math reasoning. The project starts with supervised fine-tuning (SFT) of `Qwen/Qwen3-1.7B`, trains a separate preference reward model, and runs a small PPO trial. The [public SFT adapter](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207) contains the completed second SFT pass. The [public PPO trial adapter](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-ppo-100-trial) is also available. Compare the base model and both adapters in the [interactive demo](https://tuancoolboy--qwen3-vietnamese-math-demo-web.us-east.modal.run).

## Training pipeline

![Qwen3 Vietnamese math training pipeline](modal_demo/pipeline.svg)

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
    H --> J[PPO trial adapter]
    C --> K[Interactive comparison demo]
    J --> K
```

The second SFT pass resumes the first adapter on the **same training split**. Reward training initializes its LoRA weights from the completed SFT adapter and learns a scalar preference score from chosen/rejected response pairs. PPO then starts from the SFT policy and uses the trained reward model. The reward model and PPO policy are separate artifacts.

At a high level, SFT teaches the model to imitate worked solutions. The reward model learns to score preferred responses above rejected ones. During PPO, the policy generates solutions, receives scores from the frozen reward model, and updates against a frozen SFT reference policy. A separate value model estimates future reward during those updates. This sequence connects supervised learning to preference-based fine-tuning without changing the original SFT adapter.

## Data and configuration

| Stage | Data | Split used | Key settings |
| --- | --- | --- | --- |
| SFT, passes 1 and 2 | [Vietnamese MetaMathQA 40K](https://huggingface.co/datasets/5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated) | 25,947 train / 1,476 validation | One epoch per pass; QLoRA 4-bit NF4; LoRA rank 16, alpha 32; learning rate `1e-4`; maximum sequence length 2,048; effective batch size 64; seed 42 |
| Reward model | Translated chosen/rejected preference pairs | 2,070 train / 230 validation | Two epochs; learning rate `5e-6`; batch size 8 × accumulation 2; best checkpoint selected by validation loss |
| PPO trial | [vi-gsm8k-agentic](https://huggingface.co/datasets/vuongtsc/vi-gsm8k-agentic) | 100 distinct training prompts | One training epoch; two PPO epochs per batch; maximum 384 generated tokens; seed 42 |

For SFT, examples without a usable final answer and duplicate examples were removed before splitting. The PPO training prompts do not include gold answers. All three stages used `Qwen/Qwen3-1.7B` as the backbone. See [`math_training/qwen_sft.py`](math_training/qwen_sft.py), [`qwen3_sft_pass2_app.py`](qwen3_sft_pass2_app.py), [`qwen3_reward_app.py`](qwen3_reward_app.py), and [`qwen3_ppo_trial_app.py`](qwen3_ppo_trial_app.py) for the implemented configurations.

## SFT epoch 1 training and validation loss

This figure uses the trainer's recorded values for the **first SFT epoch only**. Training loss is logged every 20 optimizer steps; validation loss is measured every 50 steps. It is an SFT loss plot, not a PPO loss plot.

![SFT pass 1 training and validation loss](docs/figures/sft-pass1.svg)

The recorded training loss moves from **1.2956** at step 20 to **0.3724** at step 400. Validation loss moves from **0.4864** at step 50 to **0.3665** at step 400.

The second SFT pass continued the first adapter and completed another 406 optimizer steps. The underlying trainer logs for both SFT passes and reward training are in [`docs/metrics`](docs/metrics). The epoch 1 figure can be regenerated with `python scripts/plot_qwen3_losses.py` after installing Matplotlib.

## Scope of the PPO trial

GPU training funds were limited, so PPO was run only as a small, bounded trial with 100 prompts. The public adapter and live demo show how the stages fit together; this run is not presented as a fully trained or benchmarked PPO model. A longer PPO run and more extensive evaluation would require additional compute budget. The loss plot above describes the first SFT epoch only.

## Use the SFT model

The [public SFT repository](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-sft-20261207) provides a LoRA adapter and tokenizer, **not merged base-model weights**. Load it on top of [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) with Transformers and PEFT. The [PPO trial adapter](https://huggingface.co/sanim05/qwen3-1.7b-vietnamese-math-ppo-100-trial) is also public. The [demo](https://tuancoolboy--qwen3-vietnamese-math-demo-web.us-east.modal.run) runs the base model and both adapters for side-by-side inspection.

This is an experimental research project. Responses can contain arithmetic errors or omit the requested `<answer>...</answer>` tag, and the translated data may retain near-duplicate problems despite filtering.
