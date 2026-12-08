import json
from pathlib import Path

from .data import clean_sft, data_hash, deduplicate, filter_overlap, split_rows
from .rewards import parse_expression
from .state import initialize_run, write_json


def prepare(root, config):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    root = Path(root)
    if (root / "data" / "complete.json").exists():
        manifest = json.loads((root / "run.json").read_text())
        initialize_run(root, config, manifest["data_hash"])
        return json.loads((root / "data" / "complete.json").read_text())
    api = HfApi()
    provenance = {
        "sft_revision": api.dataset_info(config.sft_dataset).sha,
        "grpo_revision": api.dataset_info(config.grpo_dataset).sha,
        "english_revision": api.dataset_info("openai/gsm8k").sha,
        "model_revision": api.model_info(config.model).sha,
    }
    vi = load_dataset(config.grpo_dataset, revision=provenance["grpo_revision"])
    en = load_dataset("openai/gsm8k", "main", revision=provenance["english_revision"])
    if not {"train", "test"} <= set(vi):
        raise ValueError("vi_gsm8k requires explicit train/test splits")
    for split in ("train", "test"):
        if not {"question", "answer"} <= set(vi[split].column_names):
            raise ValueError(f"Unexpected GRPO schema: {vi[split].column_names}")

    def convert(ds):
        rows = []
        for item in ds:
            question, answer = (
                str(item["question"]).strip(),
                str(item["answer"]).strip(),
            )
            if question and parse_expression(answer):
                rows.append({"question": question, "answer": answer})
        return deduplicate(rows)

    test = convert(vi["test"])
    if not test:
        raise ValueError("No parseable test answers")
    english_test = [
        {"question": "", "question_en": row["question"]} for row in en["test"]
    ]
    grpo_rows = convert(vi["train"])
    grpo_rows, grpo_test_overlap = filter_overlap(grpo_rows, test)
    grpo_train, grpo_val = split_rows(grpo_rows, config.seed)
    grpo_train, grpo_val_overlap = filter_overlap(grpo_train, grpo_val)

    raw_sft = load_dataset(
        config.sft_dataset, split="train", revision=provenance["sft_revision"]
    )
    if not {"query_vi", "response_vi", "query_en"} <= set(raw_sft.column_names):
        raise ValueError(f"Unexpected SFT schema: {raw_sft.column_names}")
    if config.smoke:
        raw_sft = raw_sft.select(range(min(512, len(raw_sft))))
    sft, cleaning = clean_sft(raw_sft)
    # Protect GRPO validation as well as evaluation prompts during SFT.
    sft, sft_overlap = filter_overlap(sft, test + english_test + grpo_val)
    sft_train, sft_val = split_rows(sft, config.seed)
    sft_train, sft_val_overlap = filter_overlap(sft_train, sft_val)
    grpo_train, grpo_sft_val_overlap = filter_overlap(grpo_train, sft_val)
    if config.smoke:
        sft_train, sft_val = sft_train[:32], sft_val[:8]
        grpo_train, grpo_val, test = grpo_train[:16], grpo_val[:8], test[:8]
    rows = {
        "sft_train": sft_train,
        "sft_val": sft_val,
        "grpo_train": grpo_train,
        "grpo_val": grpo_val,
        "test": test,
    }
    if any(not value for value in rows.values()):
        raise ValueError(
            f"Empty split after cleaning: { {k: len(v) for k, v in rows.items()} }"
        )
    fingerprint = data_hash({"rows": rows, "provenance": provenance})
    initialize_run(root, config, fingerprint)
    for name, records in rows.items():
        write_json(root / "data" / f"{name}.json", records)
    report = {
        "counts": {k: len(v) for k, v in rows.items()},
        "cleaning": cleaning,
        "sft_test_and_grpo_validation_overlap": sft_overlap,
        "grpo_test_overlap": grpo_test_overlap,
        "grpo_validation_overlap": grpo_val_overlap,
        "sft_validation_overlap": sft_val_overlap,
        "grpo_sft_validation_overlap": grpo_sft_val_overlap,
        "provenance": provenance,
        "data_hash": fingerprint,
        "limitations": "Heuristic bilingual exact/near matching; no guaranteed original problem IDs. "
        "Translated paraphrases or MetaMath variants can remain. Manual review is needed.",
    }
    write_json(root / "data" / "complete.json", report)
    print(
        json.dumps(
            {"data_counts": report["counts"], "cleaning": cleaning}, ensure_ascii=False
        )
    )
    return report


def read_rows(root, split):
    return json.loads((Path(root) / "data" / f"{split}.json").read_text())
