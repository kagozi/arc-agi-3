"""Generates the paper's results figures/tables from real pulled results
JSON (results/baseline-eval-qwen25, results/ttt-sweep-qwen25-4bit,
results/ttt-sweep-qwen25-bf16). Run from repo root:
    python3 paper/figures/make_result_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent


def load(path):
    return json.loads((REPO_ROOT / path).read_text())


def elapsed_time_figure():
    """Per-task wall-clock time on the eval-set 4-bit TTT sweep, split into
    too-large-skip (fast) vs completed (slow) -- shows the real token-length
    gate's effect on compute cost."""
    ttt = load("results/ttt-sweep-qwen25-4bit/results.json")
    ttt_sorted = sorted(ttt, key=lambda r: r["elapsed_s"])

    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = ["#AAAAAA" if r["too_large_for_budget"] else "#0074D9" for r in ttt_sorted]
    ax.bar(range(len(ttt_sorted)), [r["elapsed_s"] for r in ttt_sorted], color=colors)
    ax.set_xticks(range(len(ttt_sorted)))
    ax.set_xticklabels([r["task_id"] for r in ttt_sorted], rotation=90, fontsize=6)
    ax.set_ylabel("wall-clock time (s)")
    ax.set_title("Per-task time, eval-set TTT sweep (4-bit)", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color="#AAAAAA", label="skipped (too large for budget)"),
            Patch(color="#0074D9", label="completed baseline+TTT"),
        ],
        fontsize=7, loc="upper left",
    )
    plt.tight_layout()
    out = OUT_DIR / "eval_set_elapsed_time.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def loss_curve_figure():
    """Real per-step training loss from the small dedicated loss-curve job,
    if it has finished and been pulled locally yet."""
    path = REPO_ROOT / "results/loss-curve-sample/results.json"
    if not path.is_file():
        print(f"SKIPPED loss_curve_figure: {path} not pulled yet.")
        return
    rows = json.loads(path.read_text())

    fig, ax = plt.subplots(figsize=(4.5, 3))
    for row in rows:
        history = row.get("loss_history")
        if not history:
            continue
        ax.plot(range(1, len(history) + 1), history, marker="o", markersize=2, label=row["task_id"])
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_title("Per-task LoRA TTT training loss", fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    out = OUT_DIR / "training_loss_curves.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    elapsed_time_figure()
    loss_curve_figure()
