import json
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def initialize_run(root, config, fingerprint):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"config": config.to_dict(), "data_hash": fingerprint}
    path = root / "run.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Run manifest mismatch; use a new run_id")
    write_json(path, manifest)


def require_stage(root, stage):
    path = Path(root) / stage / "complete.json"
    if not path.exists():
        raise FileNotFoundError(f"Stage {stage} is incomplete: {path}")
    return json.loads(path.read_text())


def latest_checkpoint(stage_dir):
    paths = []
    for path in Path(stage_dir).glob("checkpoint-*"):
        required = (
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "adapter_config.json",
            "checkpoint-complete.json",
        )
        has_adapter = (path / "adapter_model.safetensors").exists() or (
            path / "adapter_model.bin"
        ).exists()
        if (
            path.name.removeprefix("checkpoint-").isdigit()
            and has_adapter
            and all((path / name).exists() for name in required)
        ):
            paths.append(path)
    return str(max(paths, key=lambda x: int(x.name.split("-")[-1]))) if paths else None
