import pytest

from math_training.config import RunConfig
from math_training.data import clean_sft, filter_overlap, split_rows
from math_training.rewards import boxed_answer, correctness_reward, grade
from math_training.state import initialize_run, require_stage, latest_checkpoint


@pytest.mark.parametrize(
    "text,gold,expected",
    [
        (r"Lời giải: \boxed{3}", "3", 1),
        (r"\boxed{\frac{1}{2}}", "0.5", 1),
        (r"\boxed{-2}", "-2", 1),
        (r"\boxed{2+2}", "4", 1),
        (r"Có số 3 nhưng đáp án \boxed{7}", "3", 0),
        ("Đáp án 3", "3", 0),
        (r"\boxed{}", "3", 0),
        (r"\boxed{3} rồi sửa lại \boxed{7}", "3", 0),
        (r"\boxed{\frac{1}{2}", "0.5", 0),
        (r"\boxed{7$xyz$3}", "3", 0),
        (r"\boxed{7$ wrong answer $3}", "3", 0),
        (r"\boxed{7\(3\)}", "3", 0),
    ],
)
def test_verifiable_reward(text, gold, expected):
    assert grade(text, gold)["reward"] == expected


def test_boxed_balanced_nested_braces():
    assert boxed_answer(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_reward_handles_trl_conversation_format():
    completions = [
        [{"role": "assistant", "content": r"\boxed{4}"}],
        [{"role": "assistant", "content": "nothing"}],
    ]
    assert correctness_reward(completions, answer=["4", "4"]) == [1.0, 0.0]


def test_cleaning_does_not_invent_sft_answers():
    good = {
        "query_vi": "Một cộng một?",
        "response_vi": "Kết quả là 2. The answer is: 2",
    }
    bad = {"query_vi": "Một cộng một?", "response_vi": "Cộng hai số với nhau."}
    result, report = clean_sft([good, bad])
    assert len(result) == 1
    assert result[0]["response"].endswith(r"\boxed{2}")
    assert report["missing_final_answer"] == 1


@pytest.mark.parametrize(
    "response", ["Lời giải. Đáp án là:", "The answer is: ", "Lời giải\n####\n"]
)
def test_cleaning_skips_empty_final_answer(response):
    rows, report = clean_sft([{"query_vi": "Một cộng một?", "response_vi": response}])
    assert rows == []
    assert report["missing_final_answer"] == 1


def test_bilingual_and_near_overlap():
    held = [
        {
            "question": "An có 12 quả táo và mua 3 quả nữa. Có bao nhiêu?",
            "question_en": "Ann has twelve apples and buys three more how many apples",
        }
    ]
    rows = [
        {"question": held[0]["question"], "question_en": ""},
        {"question": "dịch khác", "question_en": held[0]["question_en"]},
        {
            "question": "Bình có 12 quả táo và mua 3 quả nữa. Có bao nhiêu?",
            "question_en": "",
        },
        {
            "question": "Giải phương trình bậc hai x bình phương trừ 7 bằng 0",
            "question_en": "",
        },
    ]
    kept, report = filter_overlap(rows, held)
    assert [r["question"] for r in kept] == [rows[3]["question"]]
    assert report["removed"] == 3


def test_split_is_deterministic_and_disjoint():
    rows = [{"question": f"q{i}"} for i in range(100)]
    a, b = split_rows(rows, seed=42)
    assert (a, b) == split_rows(rows, seed=42)
    assert len(a) + len(b) == 100
    assert not ({x["question"] for x in a} & {x["question"] for x in b})


def test_config_and_run_id_validation():
    with pytest.raises(ValueError):
        RunConfig(run_id="../escape")
    with pytest.raises(ValueError):
        RunConfig(grpo_batch=3)
    assert RunConfig(smoke=True).max_steps == 2


def test_training_precision_requires_exactly_one_float_format():
    with pytest.raises(ValueError):
        RunConfig(fp16=True, bf16=True)
    with pytest.raises(ValueError):
        RunConfig(fp16=False, bf16=False)
    config = RunConfig(fp16=True, bf16=False)
    assert config.to_dict()["fp16"] is True
    assert config.to_dict()["bf16"] is False


def test_resume_guard_and_stage_dependencies(tmp_path):
    cfg = RunConfig(run_id="unit")
    initialize_run(tmp_path, cfg, "datahash")
    initialize_run(tmp_path, cfg, "datahash")
    with pytest.raises(ValueError, match="manifest"):
        initialize_run(tmp_path, cfg, "different-data")
    with pytest.raises(ValueError, match="manifest"):
        initialize_run(tmp_path, RunConfig(run_id="unit", smoke=True), "datahash")
    with pytest.raises(FileNotFoundError):
        require_stage(tmp_path, "sft")


def test_partial_checkpoint_is_not_resumable(tmp_path):
    partial = tmp_path / "checkpoint-2"
    partial.mkdir()
    (partial / "trainer_state.json").write_text("{}")
    (partial / "optimizer.pt").write_bytes(b"x")
    assert latest_checkpoint(tmp_path) is None
