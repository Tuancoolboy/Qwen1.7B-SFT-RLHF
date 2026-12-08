"""Download/export and resumably translate the Argilla dataset using DeepSeek."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time

from .state import write_json
from .translation import (
    FIELDS,
    PROTOCOL,
    SOURCE_DATASET,
    TranslationCache,
    export_translations,
    load_settings,
    request_translation,
    translation_key,
)


def read_source(parquet):
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    for i, row in enumerate(rows):
        if any(
            not isinstance(row.get(name), str) or not row[name].strip()
            for name in FIELDS
        ):
            raise ValueError(f"Invalid source text at row {i}")
    return rows


def translate_dataset(parquet, output, settings, limit=None, commit=lambda: None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_rows = read_source(parquet)
    rows = all_rows[:limit] if limit else all_rows
    provenance = {
        "dataset": SOURCE_DATASET,
        "source_sha256": hashlib.sha256(Path(parquet).read_bytes()).hexdigest(),
        "source_rows": len(all_rows),
        "export_rows": len(rows),
        "settings": settings.public(),
        "protocol": PROTOCOL,
        "faithfulness": "Translation only, no mathematical correction; automated checks do not guarantee semantics.",
    }
    manifest = output / "translation-manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError("Translation manifest changed; choose a new output directory")
    write_json(manifest, provenance)
    lock = threading.Lock()

    def usage_callback(value):
        with lock, (output / "api-usage.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value) + "\n")

    def worker(row):
        for attempt in range(settings.retries):
            try:
                return request_translation(row, settings, usage_callback)
            except PermissionError:
                raise
            except (ValueError, RuntimeError, OSError, KeyError, IndexError) as exc:
                if attempt + 1 == settings.retries:
                    raise RuntimeError(
                        f"{type(exc).__name__}: {exc} (after {settings.retries} attempts)"
                    ) from None
                time.sleep(min(30, 2**attempt))

    with TranslationCache(output / "translations.sqlite") as cache:
        pending = {
            translation_key(row, settings.model): row
            for row in rows
            if cache.get(translation_key(row, settings.model)) is None
        }
        completed = len(rows) - sum(
            cache.get(translation_key(row, settings.model)) is None for row in rows
        )
        row_ids = {}
        for index, row in enumerate(rows):
            row_ids.setdefault(translation_key(row, settings.model), []).append(index)
        failures = []
        print(
            json.dumps(
                {
                    "translation": "starting",
                    "rows": len(rows),
                    "cached_rows": completed,
                    "unique_requests_remaining": len(pending),
                    "model": settings.model,
                }
            ),
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=settings.workers) as executor:
            futures = {
                executor.submit(worker, row): key for key, row in pending.items()
            }
            try:
                for number, future in enumerate(as_completed(futures), 1):
                    key = futures[future]
                    try:
                        cache.put(key, future.result())
                    except PermissionError:
                        raise
                    except (
                        ValueError,
                        RuntimeError,
                        OSError,
                        KeyError,
                        IndexError,
                    ) as exc:
                        failure = {
                            "source_row_ids": row_ids[key],
                            "key": key,
                            "error": str(exc),
                        }
                        failures.append(failure)
                        write_json(
                            output / "failed_rows.json",
                            {"status": "incomplete", "rows": failures},
                        )
                        print(
                            json.dumps({"translation_row_failed": failure}), flush=True
                        )
                    if number % 10 == 0 or number == len(futures):
                        write_json(
                            output / "progress.json",
                            {
                                "completed_requests": number - len(failures),
                                "failed_requests": len(failures),
                                "pending_at_start": len(futures),
                            },
                        )
                        print(
                            json.dumps(
                                {
                                    "translated_requests": number - len(failures),
                                    "failed_requests": len(failures),
                                    "pending_at_start": len(futures),
                                }
                            ),
                            flush=True,
                        )
                        commit()
            except BaseException:
                for future in futures:
                    future.cancel()
                commit()
                raise
        if failures:
            commit()
            raise RuntimeError(
                f"Translation incomplete: {len(failures)} requests failed; see failed_rows.json. Valid rows are cached."
            )
        export_translations(rows, cache, output / "dataset_vi.jsonl", settings.model)
    write_json(output / "failed_rows.json", {"status": "complete", "rows": []})
    write_json(output / "complete.json", {**provenance, "status": "complete"})
    commit()
    return str(output / "dataset_vi.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--source", default="data/raw/distilabel-math-preference-dpo/train.parquet"
    )
    parser.add_argument("--output", default="data/translated/distilabel-math-vi")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    import fcntl

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".translation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A translation process already owns this output directory")
        translate_dataset(
            args.source, args.output, load_settings(args.env_file), args.limit
        )


if __name__ == "__main__":
    main()
