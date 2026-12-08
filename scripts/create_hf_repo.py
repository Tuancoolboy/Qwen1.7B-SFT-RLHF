"""Use an existing cached token without printing it or putting it in shell args."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.request

root = Path(__file__).resolve().parents[1]
metadata = root / "hub-repo.json"
if metadata.exists():
    print(metadata.read_text())
    raise SystemExit(0)
token = os.environ.get("HF_TOKEN")
if not token:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token = (hf_home / "token").read_text().strip()


def request(path, body=None):
    req = urllib.request.Request(
        "https://huggingface.co" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Do not emit headers, request objects or credential values.
        raise SystemExit(
            f"Hugging Face API HTTP {exc.code}; check token write permissions"
        ) from None


identity = request("/api/whoami-v2")
name = "llama-3.2-1b-vietnamese-math-sft-grpo-20261206"
result = request("/api/repos/create", {"name": name, "type": "model", "private": True})
repo = {"repo_id": f"{identity['name']}/{name}", "url": result["url"], "private": True}
metadata.write_text(json.dumps(repo, indent=2) + "\n")
print(json.dumps(repo))
