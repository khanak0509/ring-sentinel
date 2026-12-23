from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


SURFACE = "#ffffff"
INK = "#191919"
MUTED_INK = "#666666"
GRID = "#e1e0d9"
BLUE = "#257de0"
ORANGE = "#f47230"
NEUTRAL = "#b5b3ab"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED_INK, length=0)
    ax.set_axisbelow(True)


def plot_net_value(results: pd.DataFrame, output_path: Path):
    """Mean held-out net value per detector, with one dot per seed."""
    means = results.groupby("detector")["net_value"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    _style(ax)

    colors = [BLUE if name == "combined" else NEUTRAL for name in means.index]
    ax.barh(range(len(means)), means / 1000, height=0.5, color=colors)
    for row, (name, mean) in enumerate(means.items()):
        seeds = results.loc[results["detector"] == name, "net_value"] / 1000
        ax.scatter(seeds, [row] * len(seeds), s=16, color=INK, alpha=0.45, linewidths=0, zorder=3)
        ax.text(max(seeds.max(), mean / 1000) + 4, row, f"{mean / 1000:.0f}k", va="center", color=INK)

    ax.set_yticks(range(len(means)), [name.replace("_", " ") for name in means.index], color=INK)
    ax.set_xlim(left=min(0, results["net_value"].min() / 1000 - 5))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Net value, thousand rupees (bar = mean, dot = one seed)", color=MUTED_INK)
    ax.set_title(
        f"Held-out net value across {results['seed'].nunique()} seeds", loc="left", color=INK, fontsize=13
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_precision_recall(is_ring: np.ndarray, scores_by_model: dict, output_path: Path):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=SURFACE)
    _style(ax)
    for (name, scores), color in zip(scores_by_model.items(), (BLUE, ORANGE)):
        precision, recall, _ = precision_recall_curve(is_ring, scores)
        ax.plot(recall, precision, linewidth=2, color=color, label=name.replace("_", " "))

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_xlabel("Recall", color=MUTED_INK)
    ax.set_ylabel("Precision", color=MUTED_INK)
    ax.set_title("Precision and recall on the held-out set (seed 42)", loc="left", color=INK, fontsize=13)
    ax.legend(loc="lower left", frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
