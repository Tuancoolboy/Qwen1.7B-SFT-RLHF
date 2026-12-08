# DeepSeek Vietnamese translation and SFT only

User direction supersedes the previous SFT→GRPO run: download
`argilla/distilabel-math-preference-dpo`, translate faithfully using DeepSeek
Flash, create .env for the user, and configure SFT followed by a stop.
The user's clarification is binding: stage-1 SFT REMAINS Vietnamese MetaMathQA
40K. Argilla translation is a separate task for later use, not a replacement
SFT dataset.

Use the verified DeepSeek API model `deepseek-flash`, non-thinking mode,
temperature 0 and JSON output. Translate instruction/chosen_response/rejected_response;
keep original fields, ratings and metadata intact. Do not solve, correct math,
append boxed answers, add explanations, or change numerical/math content.
Protect formulas/code spans and numbers with placeholders; reject altered,
missing, duplicated or reordered placeholders and changed number sequences.
These checks do not prove semantic faithfulness; review translations before training.

Argilla originals and instruction_vi/chosen_response_vi/rejected_response_vi
are stored separately. None of these fields is used in stage-1 SFT. Existing
SFT continues to use query_vi/response_vi from Vietnamese MetaMathQA 40K.

Use a separate Modal app for SFT only while preserving the EXISTING run ID,
immutable run.json, prepared datasets and checkpoints. Reuse A100 image and
LoRA training/best-validation logic. Resume the latest complete SFT checkpoint
if one exists; skip training if SFT is already complete. The app has no GRPO
call path, no baseline evaluation requirement and no GRPO upload gate. Store
final SFT adapter/tokenizer on Modal and the authorized private Hub repository.

Raw source is downloaded locally as Parquet and JSONL with revision/hash metadata.
Translation has row-level durable resume, finite API retries, provenance and usage
logging. A missing key fails before a paid API request or GPU allocation.
The .env is ignored by Git and never uploaded as source/data; Modal uses Secret
injection for DeepSeek and HF tokens. No translation is claimed as executed
until an API key is provided and outputs have been validated.

Implementation decisions: translate all three prose fields so the source dataset
remains useful; do not train on Argilla now. Keep source mathematical errors unchanged.
Do not publish the translated dataset automatically. The old deployed pipeline
is stopped and its volumes/checkpoints retained. Its full job had not begun SFT:
it failed during eval-base with a context-length error, so no full SFT checkpoint
exists to resume. Start SFT using the already prepared original run and settings.
