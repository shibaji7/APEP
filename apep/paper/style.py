"""Colours and page style of the figures: those of the SCurve paper, so that both papers look alike."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from skymamba import plots, plots3d

FIGURES = Path(__file__).resolve().parents[2] / "manuscript_figures" / "jgr_v2"
PRINTED = {**{f"figure{k}": f"Figure{k:02d}" for k in range(1, 14)}, "figure2_2024": "FigureS01", "figure6_kirtland": "FigureS02", "figure3_2024": "FigureS03", "figure_foe_all": "FigureS04", "figure_rays_map": "FigureS05"}
"""Names in the manuscript and its supplement. These figures are also written as PDF if the variable APEP_PDF names a folder (``make pdf``)."""
WIDTH_IN = 6.3
"""Width of the text on an A4 page with margins of 25 mm. Figures are drawn at this size and must go in at 100 %, so that 8 points stay 8."""
SMALLEST = 7.0  # points; nothing in a figure is smaller
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00a583"  # one of a kind, always in this order
WALL = LinearSegmentedColormap.from_list("wall", ["#ffffff", "#e9e4f7", "#c3b6ea", "#9887ef", "#6a4ce2", "#3b2596"])


def page():
    return plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT,
                           "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                           "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 9,
                           "axes.titlelocation": "left", "figure.dpi": 110, "savefig.dpi": 300, "savefig.facecolor": "white"})  # fmt: skip


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    small = {(t.get_text(), t.get_fontsize()) for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip() and t.get_fontsize() < SMALLEST - 0.01}
    if small:
        print("smaller than", SMALLEST, "points:", sorted(small))
    fig.savefig(FIGURES / f"{name}.png", dpi=600)  # the whole page of the figure: its size is the printed size
    if (folder := os.environ.get("APEP_PDF")) and name in PRINTED:
        fig.savefig(Path(folder, f"{PRINTED[name]}.pdf"), dpi=400)
    plt.close(fig)
    print(FIGURES / f"{name}.png", "%.2f x %.2f in" % tuple(fig.get_size_inches()))


__all__ = ["plots", "plots3d"]
