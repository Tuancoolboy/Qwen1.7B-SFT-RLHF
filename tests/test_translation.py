import json

import pytest

from math_training.translation import (
    TranslationSettings,
    protect_text,
    restore_text,
    validate_translation,
    translation_key,
    export_translations,
    TranslationCache,
)


def test_math_numbers_and_equation_lines_survive_translation():
    text = "Substitute `x = 5` and $y=-2$.\n2(25) + 6 + 7 = 63\nThe answer is 63."
    protected, spans = protect_text(text)
    assert "x = 5" not in protected
    assert "2(25) + 6 + 7 = 63" not in protected
    translated = (
        protected.replace("Substitute", "Thay")
        .replace("and", "và")
        .replace("The answer is", "Đáp án là")
    )
    assert (
        restore_text(translated, spans, text)
        == "Thay `x = 5` và $y=-2$.\n2(25) + 6 + 7 = 63\nĐáp án là 63."
    )


def test_added_missing_or_reordered_math_is_rejected():
    source = "Use 5 and 2."
    protected, spans = protect_text(source)
    tokens = list(spans)
    with pytest.raises(ValueError):
        restore_text(protected.replace(tokens[0], ""), spans, source)
    with pytest.raises(ValueError):
        restore_text(protected + " 999", spans, source)
    with pytest.raises(ValueError):
        restore_text(
            protected.replace(tokens[0], "TEMP")
            .replace(tokens[1], tokens[0])
            .replace("TEMP", tokens[1]),
            spans,
            source,
        )


def test_translation_does_not_accept_extra_comments_or_keys():
    raw = {
        "instruction": "Solve 2+2.",
        "chosen_response": "It is 4.",
        "rejected_response": "It is 5.",
    }
    protected, mappings = {}, {}
    for field, text in raw.items():
        protected[field], mappings[field] = protect_text(text)
    valid = validate_translation(json.dumps(protected), raw, mappings)
    assert valid["chosen_response_vi"] == raw["chosen_response"]
    with pytest.raises(ValueError):
        validate_translation(
            json.dumps({**protected, "note": "corrected"}), raw, mappings
        )


def test_missing_key_fails_without_showing_key_in_repr():
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        TranslationSettings(api_key="")
    settings = TranslationSettings(api_key="fake-secret")
    assert "fake-secret" not in repr(settings)
    assert settings.model == "deepseek-flash"


def test_cache_key_binds_source_model_and_protocol(tmp_path):
    row = {"instruction": "q", "chosen_response": "a", "rejected_response": "b"}
    key = translation_key(row, "deepseek-flash")
    assert key != translation_key({**row, "instruction": "changed"}, "deepseek-flash")
    assert key != translation_key(row, "other-model")
    with TranslationCache(tmp_path / "cache.sqlite") as cache:
        cache.put(key, {"instruction_vi": "câu hỏi"})
    with TranslationCache(tmp_path / "cache.sqlite") as cache:
        assert cache.get(key) == {"instruction_vi": "câu hỏi"}


def test_export_keeps_originals_and_refuses_incomplete_dataset(tmp_path):
    raw = [
        {
            "instruction": "Q 2",
            "chosen_response": "A 3",
            "rejected_response": "A 4",
            "chosen_rating": 9.0,
            "metadata": "original",
        }
    ]
    with TranslationCache(tmp_path / "cache.sqlite") as cache:
        with pytest.raises(ValueError, match="incomplete"):
            export_translations(raw, cache, tmp_path / "vi.jsonl", "deepseek-flash")
        cache.put(
            translation_key(raw[0], "deepseek-flash"),
            {
                "instruction_vi": "Hỏi 2",
                "chosen_response_vi": "Đáp 3",
                "rejected_response_vi": "Đáp 4",
            },
        )
        export_translations(raw, cache, tmp_path / "vi.jsonl", "deepseek-flash")
    result = json.loads((tmp_path / "vi.jsonl").read_text())
    assert result["instruction"] == "Q 2"
    assert result["metadata"] == "original"
    assert result["chosen_response_vi"] == "Đáp 3"


@pytest.mark.parametrize(
    "expression", ["x - 5 = 3", "3x + 2y = 10", "x = (8 - 4y)/2", "-2", "x^2 + y^2 = 1"]
)
def test_inline_formula_signs_operators_and_variables_are_protected(expression):
    source = f"Use the expression {expression} to solve the problem."
    protected, spans = protect_text(source)
    assert expression not in protected
    assert expression in spans.values()
    assert restore_text(
        protected.replace("Use the expression", "Dùng biểu thức"), spans, source
    ).startswith(f"Dùng biểu thức {expression}")
