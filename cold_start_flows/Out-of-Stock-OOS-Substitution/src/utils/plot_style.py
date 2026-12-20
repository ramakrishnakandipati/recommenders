"""Shared matplotlib style (reference data-viz palette: fixed categorical order, recessive chrome)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# categorical slots 1..8 (light surface), assigned in this fixed order
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = CAT
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#1b64be", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_STEPS)
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#257de0", "#9dc8f7", "#efefef", "#f4a3a3", "#ec4647"])
POLICY_COLORS = {"Graph-only": BLUE, "Content-only": ORANGE, "Hybrid": AQUA, "Hybrid+XGBoost": VIOLET}
POLICY_MARKERS = {"Graph-only": "o", "Content-only": "s", "Hybrid": "^", "Hybrid+XGBoost": "D"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 7,
    })


def style_ax(ax: Any, grid_axis: str = "y") -> None:
    ax.grid(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def save_fig(fig: Any, path: Path, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


apply_style()
