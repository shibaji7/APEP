"""Figures 4, 5, 8 and 9 of the manuscript: TEC during both eclipses, after S. Mrak, in the style of the other figures.

The numbers are read from the images of S. Mrak (tec.py), in the steps of their colours; the steps are kept here. Lines: obscuration in steps of 0.1, in the
keograms as in the images, on the maps from our masks.

python -m apep.paper.figure_tec        (after apep.paper.tec, apep.paper.obscuration and apep.paper.track)
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize

from . import obscuration, track
from . import style as f
from .outlines import outlines
from .tec import FILE, MAPS, place

LOSS = LinearSegmentedColormap.from_list("loss", ["#123a78", "#257de0", "#8fbcf0", "#f7f7f7", "#fab58f", "#f47230", "#8a2f05"])
NONE = "#c4c4ca"
TIME = {2023: 17 + 2.25 / 60, 2024: 19 + 2.25 / 60}
NAME = {2023: "14 October 2023", 2024: "8 April 2024"}
KINDS = {  # title; label of the bar; steps of the colours in both years; ticks
    "change": ("Change along the path", r"$\Delta$TEC (TECu)", {2023: np.linspace(-20, 20, 20), 2024: np.linspace(-15, 15, 22)}, {2023: (-20, -10, 0, 10, 20), 2024: (-15, -10, -5, 0, 5, 10, 15)}),
    "relative": ("Relative change", r"$\Delta$TEC (%)", {y: np.linspace(-45, 45, 21) for y in TIME}, {y: (-40, -20, 0, 20, 40) for y in TIME}),
    "spread": ("Standard deviation of the baseline", "TEC (TECu)", {y: np.linspace(0, 10, 22) for y in TIME}, {y: (0, 2, 4, 6, 8, 10) for y in TIME}),
    "short": ("dTEC", "dTEC (TECu)", None, {y: (-0.2, -0.1, 0, 0.1, 0.2) for y in TIME}),
    "mask": (r"Filtered obscuration $\mathcal{O}_{193}$", r"Change of $\mathcal{O}_{193}$", None, {y: (-0.04, -0.02, 0, 0.02, 0.04) for y in TIME}),
}
ENDS = {"short": 0.25, "mask": 0.05}


def keogram(ax, z: dict, year: int, kind: str, letter: str) -> None:
    title, label, steps, ticks = KINDS[kind]
    key = f"{year}_{kind}"
    cmap = (f.WALL if kind == "spread" else LOSS).copy()
    cmap.set_bad(NONE)
    norm = BoundaryNorm(steps[year], cmap.N) if steps else Normalize(-ENDS[kind], ENDS[kind])
    mesh = ax.pcolormesh(z[f"{key}_hour"], z[f"{key}_km"], np.ma.masked_invalid(z[f"{key}_value"]), cmap=cmap, norm=norm, rasterized=True, zorder=1)
    for i in np.unique(z[f"{key}_lines"][:, 0]):
        _, h, km = z[f"{key}_lines"][z[f"{key}_lines"][:, 0] == i].T
        ax.plot(h, km, color=f.INK, lw=0.6, zorder=3)
    first = {2023: 14, 2024: 16}[year]
    ax.set(xlim=(first, first + 6), ylim=(0, z[f"{key}_km"][-1]), xticks=range(first, first + 7), xlabel="Universal Time (hours)", ylabel="Distance along the path (km)")
    ax.grid(False)
    ax.set_title(f"{letter}  {title}")
    bar(ax, mesh, label, ticks[year])


def bar(ax, mesh, label: str, ticks) -> None:
    b = ax.figure.colorbar(mesh, ax=ax, ticks=ticks, pad=0.02, aspect=22, spacing="proportional")
    b.set_label(label)
    b.ax.minorticks_off()
    b.ax.tick_params(length=2)
    b.outline.set_visible(False)


def map_of(ax, z: dict, year: int, letter: str) -> None:
    view, key = MAPS[f"{year}_map"][4], f"{year}_map"
    to = lambda lon, lat: (lambda x, y: (x, -y))(*place(lon, lat, view))  # noqa: E731
    lon, lat = z[f"{key}_lon"], z[f"{key}_lat"]
    edge = np.meshgrid(np.r_[lon - 0.5, lon[-1] + 0.5], np.r_[lat - 0.5, lat[-1] + 0.5])
    cmap = LOSS.copy()
    cmap.set_bad((0, 0, 0, 0))
    most = {2023: 20, 2024: 15}[year]
    ax.set_facecolor("#dcdce0")
    mesh = ax.pcolormesh(*to(*edge), np.ma.masked_invalid(z[f"{key}_value"]), cmap=cmap, norm=Normalize(-most, most), rasterized=True, zorder=1)
    for what, color, width in (("states", "#6f6f78", 0.25), ("land", "#3c3c42", 0.5)):
        keep = [k for k in outlines(what) if ((k[:, 0] > -179) & (k[:, 0] < -5)).all() or what == "land"]
        ax.add_collection(LineCollection([np.column_stack(to(k[:, 0], np.clip(k[:, 1], -60, 85))) for k in keep if k[:, 0].max() < 0], colors=color, linewidths=width, zorder=2))
    d = obscuration.load(year)
    i = np.interp(TIME[year], d["hour"], np.arange(len(d["hour"])))
    now = (1 - i % 1) * d["covered"][int(i)] + (i % 1) * d["covered"][int(i) + 1]
    ax.contour(*to(*np.meshgrid(d["lon"], d["lat"])), np.nan_to_num(now), np.arange(0.1, 0.95, 0.1), colors=f.INK, linewidths=0.6, zorder=3)
    k = pd.read_csv(track.FILE).query("year == @year")
    px, py = to(k.lon, k.lat)
    ax.plot(px, py, color=f.INK, lw=0.9, ls=(0, (4, 2)), zorder=4)
    use = z[f"{key}_path"]  # read from the image point by point, hence smoothed
    use = np.column_stack([use[:, 0], np.polyval(np.polyfit(use[:, 0] + 90, use[:, 1], 4), use[:, 0] + 90)])[::12]
    ax.plot(*to(use[:, 0], use[:, 1]), color="white", lw=2.6, zorder=4.1)
    ax.plot(*to(use[:, 0], use[:, 1]), color="#c2347f", lw=1.5, zorder=4.2)
    (x0, _), (x1, _) = (to(k, 28) for k in {2023: (-129, -57), 2024: (-132, -49)}[year])
    (_, y0), (_, y1) = to(-85, 5), to(-85, 59.5)
    ax.set_xlim(x0, x1, auto=True)
    ax.set_ylim(y0, y1, auto=True)
    ax.set(xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="datalim")  # as large as the other panels: the map shows more, not less
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.set_title(f"{letter}  Change at {int(TIME[year])}:02 UT")
    bar(ax, mesh, r"$\Delta$TEC (TECu)", KINDS["change"][3][year])


def main() -> None:
    warnings.simplefilter("ignore")
    z = dict(np.load(FILE))
    with f.page():
        for year, one, two in ((2023, "figure4", "figure5"), (2024, "figure8", "figure9")):
            fig, axes = plt.subplots(2, 2, figsize=(f.WIDTH_IN, 4.3), layout="constrained")
            fig.get_layout_engine().set(w_pad=0.04, h_pad=0.05)
            map_of(axes[0, 0], z, year, "a")
            for ax, kind, letter in zip(axes.flat[1:], ("change", "relative", "spread"), "bcd"):
                keogram(ax, z, year, kind, letter)
            f.save(fig, one)
            size = [ax.get_position().bounds[2:] for ax in axes.flat]
            assert np.ptp(size, axis=0).max() < 0.002, "the panels differ in size"
            fig, axes = plt.subplots(1, 2, figsize=(f.WIDTH_IN, 2.15), layout="constrained")
            for ax, kind, letter in zip(axes, ("short", "mask"), "ab"):
                keogram(ax, z, year, kind, letter)
            f.save(fig, two)


if __name__ == "__main__":
    main()
