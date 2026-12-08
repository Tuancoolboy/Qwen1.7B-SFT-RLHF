from math_training.ppo_stage import ppo_training_examples
from math_training.rl_evaluate import score_predictions


def test_ppo_prompt_inputs_do_not_include_gold_answer():
    rows = [{"id": "a", "question": "Bài toán của Lan", "final_answer": "secret-gold"}]
    examples = ppo_training_examples(rows)
    assert "secret-gold" not in str(examples)
    assert examples[0]["messages"][-1]["content"].endswith("Bài toán: Bài toán của Lan")


def test_accuracy_uses_only_answer_tag():
    rows = [{"id": "a", "question": "Q", "final_answer": "3"}]
    predictions, summary = score_predictions(rows, ["Tính được 4, vậy <answer>3</answer>"])
    assert summary["accuracy"] == 1.0
    assert predictions[0]["final_answer"] == "3"
