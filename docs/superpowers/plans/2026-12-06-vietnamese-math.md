# Vietnamese Math Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. Steps use checkbox syntax.

**Goal:** Run SFT → GRPO and common evaluation on Modal A100.
**Architecture:** Pure data/reward helpers are CPU-testable. GPU trainers run only
inside Modal functions with persistent volumes; a CPU orchestrator runs stages sequentially.
**Tech Stack:** Python 3.11, Unsloth 2025.10.12, TRL 0.23.0, Modal, Math-Verify.
**Spec:** `docs/superpowers/specs/2026-12-06-vietnamese-math-design.md`.

## Global Constraints

- Model/datasets and LoRA parameters follow the spec; no Hub upload.
- Train and evaluate on Modal A100; local execution requires no CUDA libraries.
- Never log token values. Persist checkpoints, provenance and resumable state.
- Never represent unexecuted GPU checks as passed.

## Review Focus

- SFT final answer normalization must not invent labels.
- Test prompts must not train either stage; bilingual near-duplicates are reported.
- GRPO reloads SFT weights, preserving the intended reference when KL is enabled.
- Resume cannot mix smoke/full, dataset manifests or changed configurations.
- Padding must not mask real EOS tokens in SFT labels.

### Task 1: CPU contracts

Files: `math_training/{config,rewards,data,state}.py`, `tests/test_core.py`.
Interfaces: config dataclass, strict boxed extraction/verification, prompt deduplication,
data manifest and stage validation.

- [x] Write failing tests for reward false positives, equivalent expressions,
  bilingual overlap, deterministic split, stage prerequisites and resume mismatch.
- [x] Run `.venv/bin/python -m pytest -q` and confirm missing implementation failure.
- [x] Implement pure helpers and confirm tests pass.

### Task 2: GPU training/evaluation

Files: `math_training/{runtime,train,evaluate}.py`, `requirements-gpu.txt`.
Consumes: prepared datasets and immutable run manifest from Task 1.
Produces: SFT and GRPO adapters, trainer checkpoints, evaluation JSON/CSV.

- [x] Add failing tests for assistant masking and truncation behavior.
- [x] Implement tokenized assistant-only SFT dataset and dynamic collator.
- [x] Implement Unsloth load, SFT, trainable SFT adapter reload for GRPO,
  reward diagnostics, periodic volume commits and evaluation protocol.
- [x] Pin dependency versions and resolve Linux image requirements.
- [x] Run CPU tests and static checks. GPU tests run remotely only.

### Task 3: Modal application and instructions

Files: `modal_app.py`, `README.md`, `.gitignore`, `requirements-local.txt`.
Consumes: stage functions from Task 2.
Produces: CLI for prepare/smoke/sft/grpo/evaluate/pipeline, persisted run outputs.

- [x] Add stage orchestration tests, ensuring smoke/full separation.
- [x] Implement sequential remote orchestration, checkpoint recovery and CLI validation.
- [x] Document login, secrets, browser logs, smoke/full, resume and downloading artifacts.
- [x] Run full CPU suite, lint and Modal CLI import/help.
- [x] Check Modal authentication and attempt remote smoke when account access allows.
- [x] Request one final independent code review, address substantive findings and verify.

## Execution ledger

- Workspace is a new project directory under a home-directory Git repository.
  Do not branch, stage or commit the home repository. Work in this task workspace.
- Plan follows the supplied project MD and user's confirmation that execution is on Modal.com.
- Dependency metadata shows Unsloth 2025.10.12 requires TRL <=0.23.0;
  use 0.23.0 rather than the initially inspected 0.23.1 docs.

- CPU verification: 25 tests passed; Ruff check passed; Modal CLI help exit 0.
- Independent review: fixed pipeline resume into a fresh GRPO stage and malformed embedded math-delimiter rewards, with RED→GREEN tests.
- Added checkpoint completion markers; partial optimizer-only saves cannot be resumed.
- SFT uses Transformers Trainer with explicit assistant labels instead of SFTTrainer automatic preprocessing, to preserve masking with the Llama chat template.
- Remote smoke launched: ap-tDEhucG94Mli4jfewuV2iH; GPU execution/results still pending image build.

## Subsequent verification and launch

- The first smoke run failed on a persistent Xet log preventing cache-volume reload.
  Xet cache/logs now use `/tmp/hf-xet`; GPU stages use fresh containers.
- Smoke `ap-0Gw6xE3w8iHWmHznrSBGPM` completed successfully: SFT 2 optimizer
  steps, GRPO 2 steps, all three evaluations completed on 8 prompts.
  Accuracy and parse rate were zero; this verifies integration, not model quality.
- User explicitly requested a new Hugging Face repository and automatic saving.
  Created private `sanim05/llama-3.2-1b-vietnamese-math-sft-grpo-20261206`.
  `--repo-id` enables upload of final adapters/tokenizers and aggregate metrics only.
- Full-data cleaning exposed an empty final-answer suffix; fixed it to skip
  invalid samples, with three failing-then-passing regression cases.
- CPU verification after fixes: 30 tests passed, Ruff passed.
- Full pipeline launched as `ap-EkTp9FQt15wPZJoOvBsYiO`, run ID
  `vi-math-20261206-full`, with automatic private Hub upload after completion.
  Training and upload completion are not yet verified.

## Cancellation recovery

- Full ephemeral run stopped. Its log reports a cancellation signal and
  `StreamTerminatedError: Connection lost`; this does not establish who initiated cancellation.
- Recovered 315 complete baseline evaluation predictions; no invalid JSONL lines.
- Deployed app `ap-DD9lzGvFBO93gp6deJFRwz` and submitted background pipeline
  via deployed-function lookup plus `spawn()`. Local submitter exited successfully;
  the deployed app continued with active containers afterward.
- Function call: `fc-01M950AK05NRV9M2WZT7AR1PA4`, same full run ID and private Hub destination.
- Added evaluation progress logs every 10 questions and stage start/end logs;
  progress is persisted in the run's `progress.json`.
- Added recovery of incomplete final JSONL writes without discarding complete records.
  Verification: 33 CPU tests passed, Ruff passed.
