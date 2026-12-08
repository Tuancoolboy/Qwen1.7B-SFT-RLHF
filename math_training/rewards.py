"""Only the final boxed expression is graded; reasoning numbers cannot earn reward."""

from functools import lru_cache
import re


def boxed_answer(text):
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip() or None
    return None


@lru_cache(maxsize=16384)
def parse_expression(expression):
    from math_verify import LatexExtractionConfig, parse

    if not expression or len(expression) > 512:
        return []
    # A box contains one expression, not additional math environments. Otherwise
    # Math-Verify may pick a later `$...$` substring from a malformed answer.
    if any(
        delimiter in expression
        for delimiter in ("$", r"\(", r"\)", r"\[", r"\]", "%", "\n")
    ):
        return []
    return parse(
        f"${expression}$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        parsing_timeout=2,
    )


def grade(text, answer):
    from math_verify import verify

    predicted = boxed_answer(text)
    try:
        gold = parse_expression(str(answer).strip())
        parsed = parse_expression(predicted) if predicted else []
        reward = float(
            bool(gold and parsed and verify(gold, parsed, timeout_seconds=2))
        )
        return {"reward": reward, "parsed": bool(parsed), "final_answer": predicted}
    except Exception:
        return {"reward": 0.0, "parsed": False, "final_answer": predicted}


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    return "".join(
        m.get("content", "") for m in completion if m.get("role") == "assistant"
    )


def correctness_reward(completions, answer, **kwargs):
    if len(completions) != len(answer):
        raise ValueError("Completion and answer counts differ")
    return [
        grade(completion_text(c), str(a))["reward"] for c, a in zip(completions, answer)
    ]
