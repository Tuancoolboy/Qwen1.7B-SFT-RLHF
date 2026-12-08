# Argilla Reward Model and PPO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue the completed Vietnamese SFT adapter with a preference reward model, PPO on Vietnamese math questions, and separate held-out final-answer accuracy.

**Architecture:** A new immutable run stages translated Argilla pairs, trains a QLoRA sequence-classification reward model, prepares `vi-gsm8k-agentic` questions, runs PPO from the SFT adapter with a frozen reference/reward model, then evaluates SFT and PPO in inference mode. Separate Modal functions and completion markers isolate failures and preserve the existing SFT run.

**Tech Stack:** Python 3.11, Modal A100, pinned TRL 0.23.0/Transformers 4.56.2/PEFT 0.17.1/Unsloth stack, Hugging Face Datasets, math-verify.

**Spec:** `docs/superpowers/specs/2026-12-06-argilla-reward-ppo-design.md`

## Global Constraints

- SFT remains immutable; use its saved adapter as PPO starting policy.
- Argilla source has 2,414 translated valid pairs; preserve the four exclusions.
- PPO optimization gets `question` and reward scores, never `final_answer`.
- Accuracy evaluator gets held-out `final_answer`; it performs no gradient update.
- Fixed one-shot Vietnamese example ends in `<answer>3</answer>`.
- Freeze dataset revisions, splits, prompt version, and run configuration before training.
- Save reward and PPO checkpoints/receipts to the Modal Volume and publish to new private Hugging Face locations only after completion.

## Review Focus

- Duplicate/near-duplicate GSM8K questions across train/eval: drop overlap before training.
- Missing or malformed `<answer>`: count parse failure and incorrect; never infer answer from reasoning.
- Locale-formatted numbers: normalize thousands and decimal separators before comparing numeric final answers.
- Chosen/rejected pairs where both answers are correct: reward model measures preference, not correctness.
- A100 out-of-memory from policy, reference, reward, value: check peak memory and fail before destructive restart; resume saved checkpoints.

---

### Task 1: Deterministic data and prompt contracts

**Files:** Create `math_training/rl_data.py`, `math_training/answer_tags.py`; create `tests/test_rl_data.py`, `tests/test_answer_tags.py`.

**Interfaces:** `prepare_reward_rows(path, seed) -> (train, val, manifest)`; `prepare_ppo_rows(dataset, seed) -> (train, eval, manifest)`; `one_shot_messages(question) -> list[dict]`; `grade_tagged_answer(text, gold) -> dict`.

- [ ] Write focused data and answer tests, including duplicate isolation, four exclusions, answer tags, and numeric normalization.
- [ ] Run the focused tests and confirm the new interfaces fail.
- [ ] Implement data preparation and prompt/answer contracts with immutable provenance.
- [ ] Run focused tests and confirm they pass.

### Task 2: Reward model training

**Files:** Create `math_training/reward_stage.py`; create `tests/test_reward_stage.py`.

**Interfaces:** `train_reward(root, config, commit) -> dict`; consumes Task 1 reward rows, SFT adapter, and run manifest; produces `reward/complete.json` and adapter/head.

- [ ] Write meaningful tests for pair formatting, run immutability, and completion gate.
- [ ] Run the focused tests and confirm failure.
- [ ] Implement 4-bit LoRA sequence classifier with TRL RewardTrainer pairwise loss, held-out ranking accuracy, checkpoints, and completion marker.
- [ ] Run focused tests and confirm pass.

### Task 3: PPO stage and evaluation isolation

**Files:** Create `math_training/ppo_stage.py`, `math_training/rl_evaluate.py`; create `tests/test_ppo_stage.py`.

**Interfaces:** `train_ppo(root, config, commit) -> dict`; `evaluate_policy(root, stage, commit) -> dict`. PPO consumes training questions and reward checkpoint; evaluator consumes held-out questions/answers and a completed policy checkpoint.

- [ ] Write tests proving gold answers never enter PPO batches/rewards and evaluator has no optimizer path.
- [ ] Run focused tests and confirm failure.
- [ ] Implement pinned TRL PPOTrainer integration with policy, frozen reference/reward, value model, memory controls, metrics, and resumable checkpoints.
- [ ] Implement inference-only SFT baseline/PPO final evaluator using Task 1 answer parser.
- [ ] Run focused tests and confirm pass.

### Task 4: Modal orchestration and artifact publication

**Files:** Create `reward_ppo_app.py`; modify `math_training/hub.py`, `README.md`; create `tests/test_reward_ppo_app.py`.

**Interfaces:** Modal `prepare`, `train_reward`, `evaluate_sft`, `train_ppo`, `evaluate_ppo`, `publish` functions; one controller with stage completion gates and a detached submit entrypoint.

- [ ] Write tests for stage ordering, no SFT retrain, private new repo destinations, and stop-on-failure.
- [ ] Run focused tests and confirm failure.
- [ ] Implement Modal app and new artifact bundle without touching SFT upload path.
- [ ] Run focused tests and confirm pass.
- [ ] Deploy the new app, submit the full run once, and record app/call IDs; do not submit duplicate jobs.

### Task 5: Verify live start and handoff

- [ ] Check pinned dataset metadata, stage 1 output counts, model imports on A100, and live Modal logs once.
- [ ] Record exact run IDs and artifact locations; distinguish started, finished, and published stages.
