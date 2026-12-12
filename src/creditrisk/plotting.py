"""Shared chart style so every figure in the README looks like one set."""

import matplotlib.pyplot as plt

BLUE = "#257de0"     # main series / model
ORANGE = "#f47230"   # second series / comparison
AQUA = "#00b894"     # third series
GREY = "#8a8a8a"     # reference lines (perfect calibration, random)
TEXT = "#191919"
TEXT_2 = "#666666"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "patch.edgecolor": "white",
        "patch.linewidth": 1.5,
        "grid.color": "#ececec",
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
        "font.size": 10,
    })
