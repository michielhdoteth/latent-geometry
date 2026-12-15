"""Shared visual style: restrained dark scientific aesthetic."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#0a0c10"
PANEL = "#11151c"
TEXT = "#d8dee9"
MUTED = "#8a93a6"
GRID = "#232a36"

DOMAIN_COLORS = {
    "poetry": "#e8a0bf",
    "mathematics": "#7cc4ff",
    "code": "#7ee0a3",
    "narrative": "#f2c66d",
    "technical": "#a99bf5",
    "scientific": "#6fd8d0",
    "conversation": "#ff9f6e",
    "logic": "#c7d46b",
    "random": "#8a93a6",
    "shuffled": "#b98a8a",
}

MODEL_COLORS = ["#7cc4ff", "#7ee0a3", "#e8a0bf", "#f2c66d", "#a99bf5", "#6fd8d0", "#ff9f6e"]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "medium",
            "legend.frameon": False,
            "lines.linewidth": 1.4,
        }
    )


def save(fig, path, also_png: bool = True) -> None:
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    if also_png and path.suffix != ".png":
        fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def domain_color(name: str) -> str:
    return DOMAIN_COLORS.get(name, "#cccccc")
