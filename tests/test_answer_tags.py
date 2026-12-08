from math_training.answer_tags import grade_tagged_answer, one_shot_messages


def test_one_shot_has_worked_example_and_answer_tag():
    prompt = one_shot_messages("Lan có 2 quả táo?")[-1]["content"]
    assert "<answer>3</answer>" in prompt
    assert prompt.endswith("Bài toán: Lan có 2 quả táo?")


def test_only_final_tag_is_scored_and_vietnamese_numbers_normalize():
    assert grade_tagged_answer("1.000 rồi <answer>1.234,5</answer>", "1234.5")["correct"]
    assert not grade_tagged_answer("Đáp án là 3", "3")["correct"]
    assert not grade_tagged_answer("<answer>3</answer> <answer>4</answer>", "3")["correct"]
