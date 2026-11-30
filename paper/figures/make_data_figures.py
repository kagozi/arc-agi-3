"""Generates the paper's data-sample figures from real vendored task JSON
(not synthetic/illustrative examples) -- one ARC-AGI-1/RE-ARC task, one
ARC-AGI-2 eval task. Run from repo root: python3 paper/figures/make_data_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

ARC_COLORS = [
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00", "#AAAAAA",
    "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
]
ARC_CMAP = ListedColormap(ARC_COLORS)


def plot_grid(ax, grid, title=""):
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#888888")
        spine.set_linewidth(0.5)
    ax.set_title(title, fontsize=8)


def plot_task(task, out_path, n_train_show=2):
    train = task["train"][:n_train_show]
    test = task["test"][:1]
    n = len(train) + len(test)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    for i, pair in enumerate(train):
        plot_grid(axes[0, i], pair["input"], f"train {i+1} in")
        plot_grid(axes[1, i], pair["output"], f"train {i+1} out")
    for j, pair in enumerate(test):
        i = len(train) + j
        plot_grid(axes[0, i], pair["input"], "test in")
        plot_grid(axes[1, i], pair["output"], "test out\n(ground truth)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    arc1_task = json.loads(
        (REPO_ROOT / "data/arc_agi_2/_upstream/data/training/007bbfb7.json").read_text()
    )
    plot_task(arc1_task, OUT_DIR / "sample_arc_agi_1_007bbfb7.pdf", n_train_show=2)

    arc2_task = json.loads(
        (REPO_ROOT / "data/arc_agi_2/_upstream/data/evaluation/eee78d87.json").read_text()
    )
    plot_task(arc2_task, OUT_DIR / "sample_arc_agi_2_eee78d87.pdf", n_train_show=2)

    # A harder, context-dependent ARC-AGI-2 eval example (0934a4d8:
    # symmetry/occlusion repair) to illustrate the family of tasks driving
    # this project's "context-dependent rule-binding" framing.
    arc2_hard_task = json.loads(
        (REPO_ROOT / "data/arc_agi_2/_upstream/data/evaluation/0934a4d8.json").read_text()
    )
    plot_task(arc2_hard_task, OUT_DIR / "sample_arc_agi_2_0934a4d8.pdf", n_train_show=2)


if __name__ == "__main__":
    main()
