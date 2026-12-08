"""CPU data cleaning and bilingual exact/near duplicate checks."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import random
import re
import unicodedata

from .rewards import boxed_answer, parse_expression


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(re.findall(r"\w+", text))


def shingles(text):
    words = normalize(text).split()
    if len(words) < 3:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}


def filter_overlap(rows, held, threshold=0.8):
    # Inverted index avoids comparing every pair in a 40K × 9K corpus.
    exact = set()
    index = defaultdict(set)
    texts = []
    for row in held:
        for field in ("question", "question_en"):
            value = normalize(row.get(field, ""))
            if not value:
                continue
            exact.add(value)
            idx = len(texts)
            texts.append(value)
            for token in shingles(value):
                index[token].add(idx)
    kept, examples, removed = [], [], 0
    for row in rows:
        match = None
        for field in ("question", "question_en"):
            value = normalize(row.get(field, ""))
            if not value:
                continue
            if value in exact:
                match = ("exact", value)
                break
            candidates = Counter()
            ss = shingles(value)
            for token in ss:
                candidates.update(index.get(token, ()))
            for idx, count in candidates.most_common(20):
                other = texts[idx]
                if count / max(1, min(len(ss), len(shingles(other)))) < 0.3:
                    continue
                similarity = SequenceMatcher(None, value, other, autojunk=False).ratio()
                if similarity >= threshold:
                    match = ("near", other)
                    break
            if match:
                break
        if match:
            removed += 1
            if len(examples) < 100:
                examples.append(
                    {"question": row["question"], "kind": match[0], "matched": match[1]}
                )
        else:
            kept.append(row)
    return kept, {"removed": removed, "examples": examples, "threshold": threshold}


def deduplicate(rows):
    seen, kept = set(), []
    for row in rows:
        keys = {normalize(row.get(k, "")) for k in ("question", "question_en")} - {""}
        if keys and not (keys & seen):
            kept.append(row)
            seen.update(keys)
    return kept


def clean_sft(rows):
    cleaned, counts = [], Counter()
    # MetaMath includes explicit final-answer sentences. Never take an arbitrary
    # last number from the reasoning as the label.
    final_pattern = re.compile(
        r"(?:the\s+(?:final\s+)?answer\s+is|(?:đáp\s*án|kết\s*quả|câu\s*trả\s*lời)"
        r"(?:\s+cuối\s+cùng)?\s*(?:là)?|####)\s*[:=]?\s*",
        re.IGNORECASE,
    )
    for row in rows:
        q = str(row.get("query_vi") or "").strip()
        response = str(row.get("response_vi") or "").strip()
        if not q or not response:
            counts["empty"] += 1
            continue
        final = boxed_answer(response)
        if not final:
            matches = list(final_pattern.finditer(response))
            final = (
                response[matches[-1].end() :].partition("\n")[0].strip().rstrip(".。")
                if matches
                else None
            )
            # Restrict normalization to clean arithmetic/LaTeX expressions.
            if final:
                final = final.strip("$")
                if re.search(r"[A-Za-zÀ-ỹ]", re.sub(r"\\[a-zA-Z]+", "", final)):
                    final = None
            if final and parse_expression(final):
                response += f"\nĐáp án cuối: \\boxed{{{final}}}"
            else:
                counts["missing_final_answer"] += 1
                continue
        if not parse_expression(final):
            counts["unparseable_answer"] += 1
            continue
        cleaned.append(
            {
                "question": q,
                "response": response,
                "question_en": str(row.get("query_en") or "").strip(),
            }
        )
    before = len(cleaned)
    cleaned = deduplicate(cleaned)
    counts["duplicates"] = before - len(cleaned)
    counts["kept"] = len(cleaned)
    return cleaned, dict(counts)


def split_rows(rows, seed=42, validation_fraction=0.05):
    if len(rows) < 2:
        raise ValueError("Need at least two rows to split")
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = max(1, round(len(rows) * validation_fraction))
    return rows[n:], rows[:n]


def data_hash(data):
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
