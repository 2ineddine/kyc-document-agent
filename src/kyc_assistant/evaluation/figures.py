"""Shared figure style: one palette, thin marks, recessive axes, PNG for the README and PDF for the report.

Categorical slots in fixed order (palette validated for colour-vision deficiencies: worst adjacent
CVD Delta E 12.6). Orange and aqua are below 3:1 contrast on white, so every bar carries its value
as a direct label.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

# Capture conditions keep their colour in every figure
CONDITION_COLORS = {"clean": BLUE, "scan": ORANGE, "photo": AQUA}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": NEUTRAL,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def save(fig, folder: Path, name: str) -> None:
    """PDF for the report, PNG for the README."""
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=170)
    plt.close(fig)
