import json

import pytest

from math_training.progress import recover_jsonl


def test_preserves_complete_predictions_and_recovers_torn_tail(tmp_path):
    path = tmp_path / "predictions.jsonl"
    original = b'{"question":"saved"}\n{"question":'
    path.write_bytes(original)
    assert recover_jsonl(path) == [{"question": "saved"}]
    assert path.read_bytes() == b'{"question":"saved"}\n'
    assert path.with_suffix(".jsonl.interrupted-tail").read_bytes() == b'{"question":'
    with path.open("a") as stream:
        stream.write(json.dumps({"question": "new"}) + "\n")
    assert len(recover_jsonl(path)) == 2


def test_recovery_refuses_corruption_in_a_completed_line(tmp_path):
    path = tmp_path / "predictions.jsonl"
    original = b'{"question":"saved"}\nBAD\n'
    path.write_bytes(original)
    with pytest.raises(ValueError):
        recover_jsonl(path)
    assert path.read_bytes() == original


def test_complete_last_record_without_newline_is_preserved(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"question":"saved"}')
    assert recover_jsonl(path) == [{"question": "saved"}]
    assert path.read_bytes().endswith(b"\n")
