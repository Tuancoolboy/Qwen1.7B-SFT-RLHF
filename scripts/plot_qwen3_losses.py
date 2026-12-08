"""Regenerate the README loss charts from committed trainer logs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "docs" / "metrics"
FIGURES = ROOT / "docs" / "figures"


def plot_run(name: str, title: str) -> None:
    history = json.loads((METRICS / f"{name}.json").read_text())["log_history"]
    train = [(row["step"], row["loss"]) for row in history if "loss" in row]
    validation = [(row["step"], row["eval_loss"]) for row in history if "eval_loss" in row]
    if not train or not validation:
        raise ValueError(f"Missing training or validation loss in {name}")

    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#ffffff")
    ax.plot(*zip(*train), color="#2563eb", marker="o", markersize=3.5, linewidth=2,
            label="Training loss")
    ax.plot(*zip(*validation), color="#ea580c", marker="s", markersize=4.5,
            linewidth=2, label="Validation loss")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=15, pad=18)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Loss")
    ax.grid(color="#e2e8f0", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / f"{name}.svg"
    fig.savefig(output, facecolor=fig.get_facecolor())
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    plot_run("sft-pass1", "SFT pass 1 · Qwen3 1.7B")
    plot_run("sft-pass2", "SFT pass 2 · continued adapter")
    plot_run("reward", "Reward model · pairwise preferences")
