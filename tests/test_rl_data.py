import json

from math_training.rl_data import prepare_ppo_rows, prepare_reward_rows


def test_reward_rows_preserve_preference_and_split(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"source_row_id": i, "instruction_vi": f"Câu {i}?", "chosen_response_vi": "Đúng", "rejected_response_vi": "Sai"}
        for i in range(10)
    ]
    rows.append({**rows[0], "source_row_id": 99})
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    train, val, manifest = prepare_reward_rows(path, 42)
    assert len(train) + len(val) == 10
    assert all(x["chosen"][-1]["content"] == "Đúng" for x in train + val)
    assert manifest["deduplicated"] == 1


def test_ppo_rows_keep_answers_out_of_training():
    rows = [{"id": str(i), "question": f"Bài toán {i}?", "final_answer": str(i)} for i in range(10)]
    rows.append({**rows[0], "id": "duplicate"})
    train, evaluation, manifest = prepare_ppo_rows(rows, 42)
    assert len(train) + len(evaluation) == 10
    assert all(set(x) == {"id", "question"} for x in train)
    assert all("final_answer" in x for x in evaluation)
    assert manifest["deduplicated"] == 1
