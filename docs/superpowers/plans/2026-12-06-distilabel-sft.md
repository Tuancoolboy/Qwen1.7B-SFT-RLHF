# Distilabel Vietnamese SFT Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline.

**Goal:** Translate Argilla separately and continue original MetaMath 40K SFT, upload, stop.
**Architecture:** A resumable CPU translation module exports Vietnamese JSONL.
A separate Modal app reads the ORIGINAL SFT run manifest/prepared data, resumes
SFT when possible, uploads SFT alone and stops. GPU training cannot call GRPO.
**Tech Stack:** Python 3.11, DeepSeek HTTP API, Parquet, SQLite resume, Modal, existing Unsloth stack.
**Spec:** `docs/superpowers/specs/2026-12-06-distilabel-sft-design.md`.

## Global Constraints

- DeepSeek model `deepseek-flash`, no reasoning or math correction in translation.
- `.env` has a blank key and is ignored; no credentials in logs or dataset artifacts.
- SFT keeps the original Vietnamese MetaMathQA query_vi/response_vi dataset and settings.
- Preserve original run ID, checkpoints and manifest; separate Modal app, no GRPO path.

## Review Focus

- Changed/reordered math or numbers must not enter the exported training set.
- Interrupted API runs must reuse completed rows and reject changed provenance.
- Argilla must not replace the original stage-one SFT dataset.
- SFT-only upload must work without GRPO or held-out accuracy results.
- Missing API key must fail before network requests and GPU jobs.

### Task 1: Download and translation

Files: `.env`, `.env.example`, `math_training/translation.py`, `math_training/translate.py`,
`tests/test_translation.py`, local raw data and metadata.

- [x] Download and inspect all source rows; record revision, count and SHA256.
- [x] Write failing tests for protected math, strict response schema, numeric fidelity,
  missing keys, immutable resume and preserving original fields.
- [x] Implement DeepSeek JSON requests, finite retries, row cache and export.
- [x] Verify CPU contracts and credential-free preview; API translation waits for user key.

### Task 2: SFT-only continuation and upload

Files: `math_training/sft_only.py`, `math_training/hub.py`, `math_training/tokenization.py`,
`math_training/train.py`, `tests/test_sft_only.py`.

- [x] Write tests preserving original config and forbidding Argilla as stage-one SFT input.
- [x] Read and validate original manifest and prepared SFT train/validation files.
- [x] Reuse existing SFT training and resume logic without changing run configuration.
- [x] Implement final SFT-only Hub bundle without requiring GRPO/accuracy files.

### Task 3: Modal orchestration and handoff

Files: `sft_only_app.py`, `README.md`, local dependencies.

- [x] Configure translation on Modal CPU and SFT on A100 with durable submission.
- [x] Launch independent Argilla translation; SFT pipeline order: SFT → upload → stop.
- [x] Verify CLI/import, full CPU suite, lint, download and missing-key behavior.
- [x] Deploy safely; do not launch paid translation or training without the required key.
- [x] Independent review of data fidelity and absence of GRPO path.

## Ledger

- User explicitly replaced the previous dataset and GRPO requirement.
- Workspace is under the home Git repository: do not stage/commit unrelated home files.
- DeepSeek official API docs verified model `deepseek-flash` and non-thinking/JSON parameters.
- User clarified that SFT stage one remains the original Vietnamese MetaMathQA 40K.
- Original full job never entered SFT: it stopped during eval-base on context length.
- Downloaded 2418 source rows, Parquet + JSONL; user supplied key and one-row API preview passed.

## Verification and deployment record

- 49 CPU tests passed and Ruff passed.
- Downloaded raw Parquet and JSONL: 2418 rows, SHA256 a3ddfae255b23b2492c35e451dd31f237fac475d925b710ed9dd24db3c3bcf19.
- Two live DeepSeek preview requests passed; no keys printed.
- Round-trip checked all 7254 source text fields.
- Independent review found inline operator/variable protection missing; fixed with five RED→GREEN cases and versioned protocol.
- Original full run config was verified unchanged. Prior run failed in eval-base, before full SFT.
- Separate SFT-only deployment started original MetaMath run; observed SFT progressing through 45/406 steps. No GRPO path.
- Corrected standalone app packaging and named Secret dependency declarations.
- Do NOT redeploy/restart active SFT worker. Companion artifact_jobs.py handles translation and watches saved final SFT for independent upload.
- Named Modal Secrets vi-math-deepseek and vi-math-hf-upload configured; temporary secret files removed.
- Full translation and final SFT upload remain asynchronous; do not claim completion until receipts exist.
