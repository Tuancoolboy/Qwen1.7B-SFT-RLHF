from .config import messages


def tokenize_sft(row, tokenizer, max_length, system_prompt=None):
    prompt = messages(row["question"])
    if system_prompt is not None:
        prompt[0]["content"] = system_prompt
    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        prompt + [{"role": "assistant", "content": row["response"]}],
        tokenize=True,
        add_generation_prompt=False,
    )
    if full[: len(prefix)] != prefix:
        raise ValueError(
            "Chat template prompt is not a prefix; assistant masking is unsafe"
        )
    if len(full) > max_length or len(full) <= len(prefix):
        return None
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prefix) + full[len(prefix) :],
    }


def collate_rows(rows, pad_token_id):
    width = max(len(row["input_ids"]) for row in rows)
    out = {key: [] for key in ("input_ids", "attention_mask", "labels")}
    for row in rows:
        n = width - len(row["input_ids"])
        out["input_ids"].append(row["input_ids"] + [pad_token_id] * n)
        out["attention_mask"].append(row["attention_mask"] + [0] * n)
        out["labels"].append(row["labels"] + [-100] * n)
    return out


class AssistantCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
        import torch

        return {
            k: torch.tensor(v, dtype=torch.long)
            for k, v in collate_rows(rows, self.pad_token_id).items()
        }
