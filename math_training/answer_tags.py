"""Frozen one-shot format and final-answer-only evaluation."""

from decimal import Decimal, InvalidOperation
import re

PROMPT_VERSION = "vi-math-one-shot-answer-v1"
INSTRUCTION = (
    "Hãy giải bài toán sau bằng tiếng Việt.\n"
    "Trình bày lời giải từng bước.\n"
    "Đặt đáp án cuối cùng trong thẻ <answer>...</answer>."
)
EXAMPLE = (
    "Bài toán mẫu: Tìm x biết 2x + 4 = 10.\n"
    "Lời giải mẫu: Trừ 4 ở hai vế: 2x = 6. "
    "Chia hai vế cho 2: x = 3. <answer>3</answer>"
)
TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def one_shot_messages(question):
    question = str(question).strip()
    if not question:
        raise ValueError("Empty question")
    return [{"role": "user", "content": f"{INSTRUCTION}\n\n{EXAMPLE}\n\nBài toán: {question}"}]


def _number(value):
    value = str(value).strip().replace(" ", "").replace("\u00a0", "")
    value = re.sub(r"(?i)(?:vnđ|đồng)$", "", value)
    if "," in value and "." in value:
        value = value.replace(".", "").replace(",", ".") if value.rfind(",") > value.rfind(".") else value.replace(",", "")
    elif "," in value:
        value = value.replace(",", ".") if len(value.rsplit(",", 1)[-1]) != 3 else value.replace(",", "")
    elif value.count(".") == 1 and len(value.rsplit(".", 1)[-1]) == 3:
        value = value.replace(".", "")
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def grade_tagged_answer(text, gold):
    matches = TAG.findall(str(text))
    if len(matches) != 1:
        return {"correct": False, "parsed": False, "final_answer": None}
    answer = matches[0].strip()
    if not answer:
        return {"correct": False, "parsed": False, "final_answer": None}
    left, right = _number(answer), _number(gold)
    correct = left == right if left is not None and right is not None else answer.casefold() == str(gold).strip().casefold()
    return {"correct": bool(correct), "parsed": True, "final_answer": answer}
