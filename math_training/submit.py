"""Submit a deployed Modal job and exit without awaiting its result."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .config import RunConfig
from .flow import execution_steps
from .state import write_json


def submit_job(config, stage="pipeline", resume=True, repo_id=""):
    import modal

    function = modal.Function.from_name("vietnamese-math-sft-grpo", "pipeline")
    call = function.spawn(config.to_dict(), stage=stage, resume=resume, repo_id=repo_id)
    record = {
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "app": "vietnamese-math-sft-grpo",
        "function": "pipeline",
        "function_call_id": call.object_id,
        "run_directory": config.directory,
        "repo_id": repo_id,
        "stage": stage,
        "status": "submitted",
    }
    write_json(Path("outputs") / f"{config.directory}-submission.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="vi-math-20261206")
    parser.add_argument("--repo-id", default="")
    parser.add_argument("--stage", default="pipeline")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sft-epochs", type=float, default=1.0)
    parser.add_argument("--grpo-epochs", type=float, default=1.0)
    args = parser.parse_args()
    if args.stage != "upload":
        execution_steps(args.stage)
    config = RunConfig(
        run_id=args.run_id,
        smoke=args.smoke,
        sft_epochs=args.sft_epochs,
        grpo_epochs=args.grpo_epochs,
    )
    record = submit_job(
        config, stage=args.stage, resume=args.resume, repo_id=args.repo_id
    )
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
