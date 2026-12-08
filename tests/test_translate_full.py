import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import math_training.translate as module
from math_training.translation import (
    TranslationCache,
    TranslationSettings,
    translation_key,
)


def test_full_run_keeps_processing_after_one_bad_row_and_resumes_only_missing(
    tmp_path, monkeypatch
):
    rows = [
        {
            "instruction": f"q{i}",
            "chosen_response": f"a{i}",
            "rejected_response": f"b{i}",
        }
        for i in range(3)
    ]
    source, out = tmp_path / "source.parquet", tmp_path / "translated"
    pq.write_table(pa.Table.from_pylist(rows), source)
    settings = TranslationSettings(api_key="test-only", retries=1, workers=1)
    calls = []

    def request(row, settings, callback):
        calls.append(row["instruction"])
        if row["instruction"] == "q1":
            raise ValueError("Translation changed numbers")
        return {f"{name}_vi": row[name] for name in module.FIELDS}

    monkeypatch.setattr(module, "request_translation", request)
    with pytest.raises(RuntimeError, match="incomplete"):
        module.translate_dataset(source, out, settings)
    assert set(calls) == {"q0", "q1", "q2"}
    assert not (out / "complete.json").exists()
    with TranslationCache(out / "translations.sqlite") as cache:
        assert cache.get(translation_key(rows[0], settings.model)) is not None
        assert cache.get(translation_key(rows[2], settings.model)) is not None
    report = json.loads((out / "failed_rows.json").read_text())
    assert report["rows"][0]["source_row_ids"] == [1]
    assert "changed numbers" in report["rows"][0]["error"]

    calls.clear()

    def valid_request(row, settings, callback):
        calls.append(row["instruction"])
        return {f"{name}_vi": row[name] for name in module.FIELDS}

    monkeypatch.setattr(module, "request_translation", valid_request)
    module.translate_dataset(source, out, settings)
    assert calls == ["q1"]
    assert len((out / "dataset_vi.jsonl").read_text().splitlines()) == 3
    assert json.loads((out / "complete.json").read_text())["status"] == "complete"
