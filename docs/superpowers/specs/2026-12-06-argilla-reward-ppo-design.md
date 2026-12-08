# Vietnamese math reward model and PPO after SFT

## Intent

Continue from the completed Vietnamese MetaMathQA SFT adapter. Train a preference reward model on the translated Argilla chosen/rejected pairs, then train the SFT policy with PPO on Vietnamese GSM8K Agentic questions. Report held-out final-answer accuracy separately, without gradient updates during evaluation.

## Current state and constraints

- SFT is complete at 406/406 steps and its LoRA adapter/tokenizer and training metrics are in the private Hugging Face repo. The base is `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`; training used `load_in_4bit=True`, LoRA rank 16, alpha 16, and rsLoRA.
- The local translated Argilla export has 2,414 complete JSONL rows. Four failed translations (source IDs 463, 787, 1008, 1400) are excluded and recorded in `excluded_rows.json`.
- The referenced `[Training]_LLM_SFT.ipynb` demonstrates SFT only. Its training configuration is background context, not a PPO implementation.
- `vuongtsc/vi-gsm8k-agentic` currently has a train split of about 1,470 rows with `question` and `final_answer` among its fields. Pin its revision when preparing data.
- Keep the completed SFT run immutable. New reward/PPO artifacts use a new run directory and never resume or overwrite the SFT run.
- Modal A100 is the target compute. Keep reward and policy checkpoints on the Modal Volume and separate their logs and completion markers.

## Approaches

1. **Chosen: QLoRA reward model and PPO.** Train a sequence-level reward head with LoRA on the 4-bit SFT base using Argilla Vietnamese preference pairs. Initialize a PPO policy from the SFT adapter, keep a frozen SFT reference, and use only the reward model score for PPO updates. This fits the established adapter workflow and is the practical A100 path.
2. Full fine-tuning of the reward model followed by PPO. This uses more memory/storage and provides no clear benefit for the 2,414-pair dataset; it was not selected.

## Data and boundaries

1. **Preference preparation:** take `instruction_vi`, `chosen_response_vi`, and `rejected_response_vi` only. Each reward comparison is the same question paired once with chosen and once with rejected. Deduplicate exact/near-duplicate questions, validate nonempty fields and chat-template lengths, and make a deterministic held-out reward validation split. Preserve source IDs and source hashes. Do not treat `chosen` as guaranteed mathematically correct; the model learns relative preference.
2. **Reward training:** train a scalar reward head with pairwise logistic loss, `-log sigmoid(r_chosen - r_rejected)`. Track training/validation loss and held-out pairwise ranking accuracy. Save adapter plus reward head, tokenizer, config, data manifest, and complete marker. The PPO stage must refuse an incomplete reward checkpoint.
3. **PPO preparation:** pin and download `vi-gsm8k-agentic`. Use the `question` field for policy prompts. Make a deterministic train/evaluation split (proposed 80/20), check duplicate questions across the split, and keep `final_answer` inaccessible to the PPO reward/optimizer path. The answer is retained only by the evaluation loader.
4. **One-shot prompt:** use a fixed worked example and then the actual question. Example: `Hãy giải bài toán sau bằng tiếng Việt. Trình bày lời giải từng bước. Đặt đáp án cuối cùng trong thẻ <answer>...</answer>.\n\nBài toán mẫu: Tìm x biết 2x + 4 = 10.\nLời giải mẫu: Trừ 4 ở hai vế: 2x = 6. Chia hai vế cho 2: x = 3. <answer>3</answer>\n\nBài toán: {question}`. Freeze this exact prompt version in the run manifest. The sample answer is required for it to be one-shot rather than an instruction-only prompt.
5. **PPO training:** initialize the policy from SFT, maintain a frozen SFT reference and value head, generate continuations from training questions, score each full question/response with the frozen reward model, then compute PPO policy/value/KL losses. Update only policy/value trainable parameters. Log reward, KL, policy loss, value loss, response length, and format compliance. Save resumable checkpoints and final adapter under a new run ID.
6. **Accuracy evaluation:** load held-out questions and `final_answer` into a separate inference-only process. Generate with the same one-shot prompt, extract only the final `<answer>...</answer>` tag, normalize numeric answers (including Vietnamese separators) and calculate exact-answer accuracy plus parse rate. Use `eval()`, `torch.inference_mode()`, and no optimizer. Store per-question outputs and aggregate results. Run on SFT before PPO and final PPO after training so the accuracy change is visible. Never use held-out answers or evaluation scores in PPO rewards or gradient updates.

## Completion and publishing

- Stage order: prepare preference data → reward model → prepare PPO data → SFT baseline evaluation → PPO → final PPO evaluation. Each stage has an immutable manifest and complete marker; a failed stage stops the chain.
- Publish reward and PPO artifacts to **new private** Hugging Face locations after each stage finishes; keep the existing SFT repo untouched. Log/upload receipts include exact revisions. Do not label the PPO model as mathematically accurate from reward loss alone.
- A100 memory use is the main implementation risk: policy, frozen reference, reward model, and value model may not fit simultaneously. The implementation plan must choose a memory-safe sequencing/offload strategy and verify it before a full PPO launch.

## Out of scope

- Retraining SFT or using Argilla for SFT.
- GRPO in this new run.
- Precision/recall for generative exact-answer evaluation.
