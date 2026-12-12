"""Generates the paper's results figures/tables from real pulled results
JSON (results/baseline-eval-qwen25, results/ttt-sweep-qwen25-4bit,
results/ttt-sweep-qwen25-bf16). Run from repo root:
    python3 paper/figures/make_result_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "figures"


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
    out = Path(__file__).resolve().with_name("eval_set_elapsed_time.pdf")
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
    out = Path(__file__).resolve().with_name("training_loss_curves.pdf")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def controlled_layer_loss_curve_figure():
    """Per-step LoRA TTT training loss on the controlled RE-ARC layer, for
    three (task, depth) combinations where TTT flipped the answer from
    incorrect to correct -- shows the training signal is real (not a
    degenerate near-zero loss) for combos where we know TTT demonstrably
    helped."""
    path = REPO_ROOT / "results/controlled-layer-qwen25-4bit/results.json"
    if not path.is_file():
        print(f"SKIPPED controlled_layer_loss_curve_figure: {path} not pulled yet.")
        return
    rows = json.loads(path.read_text())
    wanted = {("0d3d703e", 4), ("67e8384a", 1), ("8d5021e8", 6)}

    fig, ax = plt.subplots(figsize=(4.5, 3))
    for row in rows:
        key = (row["task_id"], row["depth"])
        history = row.get("loss_history")
        if key not in wanted or not history:
            continue
        label = f"{row['task_id']} (depth={row['depth']})"
        ax.plot(range(1, len(history) + 1), history, marker="o", markersize=2, label=label)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss")
    ax.set_title("Per-task LoRA TTT training loss\n(controlled RE-ARC layer, incorrect→correct flips)", fontsize=9)
    ax.legend(fontsize=7)
    plt.tight_layout()
    out = OUT_DIR / "controlled_layer_loss_curves.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"Wrote {out}")


def controlled_layer_depth_figure():
    """Shallow-vs-deep TTT benefit on the controlled RE-ARC layer (92
    (task, depth) combos, 36 task-pairs with both a shallow and deep
    usable-depth variant). The paper's central result: baseline accuracy
    collapses with depth as expected, and per-task TTT (Product-of-Experts
    selection) recovers some but not all of that gap -- the absolute gain
    is larger at shallow depth than deep depth, i.e. TTT's benefit itself
    shrinks with composition depth."""
    path = REPO_ROOT / "results/controlled-layer-qwen25-4bit/results.json"
    if not path.is_file():
        print(f"SKIPPED controlled_layer_depth_figure: {path} not pulled yet.")
        return
    rows = json.loads(path.read_text())
    genuine = [r for r in rows if not r.get("too_large_for_budget") and not r.get("error")]

    by_task = {}
    for r in genuine:
        by_task.setdefault(r["task_id"], []).append(r)

    shallow, deep = [], []
    for task_rows in by_task.values():
        if len(task_rows) != 2:
            continue
        s, d = sorted(task_rows, key=lambda r: r["depth"])
        shallow.append(s)
        deep.append(d)

    def acc(group, key):
        c = sum(r[key] for r in group)
        t = sum(r["after_ttt_n_test"] for r in group)
        return 100.0 * c / t

    groups = ["shallow", "deep"]
    baseline_vals = [acc(shallow, "baseline_n_correct"), acc(deep, "baseline_n_correct")]
    ttt_vals = [acc(shallow, "after_ttt_n_correct"), acc(deep, "after_ttt_n_correct")]

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    x = range(len(groups))
    width = 0.35
    ax.bar([i - width / 2 for i in x], baseline_vals, width, label="baseline", color="#AAAAAA")
    ax.bar([i + width / 2 for i in x], ttt_vals, width, label="after TTT (PoE)", color="#0074D9")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{g}\n(n={len(shallow) if g=='shallow' else len(deep)} tasks)" for g in groups])
    ax.set_ylabel("accuracy (%)")
    ax.set_title("TTT benefit shrinks with depth\n(controlled RE-ARC layer)", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out = OUT_DIR / "controlled_layer_depth.pdf"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    elapsed_time_figure()
    loss_curve_figure()
    controlled_layer_depth_figure()
    controlled_layer_loss_curve_figure()
