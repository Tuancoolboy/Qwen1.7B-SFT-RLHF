"""Deterministic reward/PPO splits with disjoint evaluation answers."""

import hashlib
import json
from pathlib import Path

from .data import deduplicate, filter_overlap, normalize, split_rows


def prepare_reward_rows(path, seed):
    raw = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    seen, pairs = set(), []
    for row in raw:
        q = str(row.get("instruction_vi") or "").strip()
        chosen = str(row.get("chosen_response_vi") or "").strip()
        rejected = str(row.get("rejected_response_vi") or "").strip()
        key = normalize(q)
        if not key or not chosen or not rejected or chosen == rejected or key in seen:
            continue
        seen.add(key)
        prompt = {"role": "user", "content": q}
        pairs.append({"chosen": [prompt, {"role": "assistant", "content": chosen}], "rejected": [prompt, {"role": "assistant", "content": rejected}], "source_row_id": row.get("source_row_id")})
    if len(pairs) < 2:
        raise ValueError("Need at least two distinct preference pairs")
    train, val = split_rows(pairs, seed, 0.1)
    report = {"source_rows": len(raw), "usable_rows": len(pairs), "deduplicated": len(raw) - len(pairs), "seed": seed, "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "train_source_ids": [x["source_row_id"] for x in train], "validation_source_ids": [x["source_row_id"] for x in val]}
    return [{k: x[k] for k in ("chosen", "rejected")} for x in train], [{k: x[k] for k in ("chosen", "rejected")} for x in val], report


def prepare_ppo_rows(dataset, seed):
    raw = list(dataset)
    records = []
    for row in raw:
        q, answer = str(row.get("question") or "").strip(), str(row.get("final_answer") or "").strip()
        if q and answer:
            records.append({"id": str(row.get("id") or len(records)), "question": q, "final_answer": answer})
    unique = deduplicate(records)
    if len(unique) < 2:
        raise ValueError("Need at least two distinct PPO questions")
    train, evaluation = split_rows(unique, seed, 0.2)
    train, overlap = filter_overlap(train, evaluation)
    if not train or not evaluation:
        raise ValueError("Empty split after overlap filtering")
    train = [{"id": r["id"], "question": r["question"]} for r in train]
    return train, evaluation, {"source_rows": len(raw), "deduplicated": len(raw) - len(unique), "train_rows": len(train), "eval_rows": len(evaluation), "near_overlap_removed": overlap["removed"], "seed": seed}
