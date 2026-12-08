from datetime import datetime, timezone
import json
from pathlib import Path

from .state import write_json


def report_progress(root, stage, status, **details):
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        **details,
    }
    write_json(Path(root) / "progress.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def recover_jsonl(path):
    """Keep completed records; preserve and remove only an incomplete final write."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records, valid_length = [], 0
    for i, line in enumerate(lines):
        if not line.strip():
            valid_length += len(line)
            continue
        try:
            records.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(
                    f"Corrupted completed JSONL record {i + 1}: {path}"
                ) from None
            path.with_suffix(path.suffix + ".interrupted-tail").write_bytes(line)
            with path.open("r+b") as stream:
                stream.truncate(valid_length)
            return records
        valid_length += len(line)
    if data and not data.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records
