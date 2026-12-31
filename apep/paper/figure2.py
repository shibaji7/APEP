"""Figure 2 of the manuscript: what the five Digisondes measured on 14 October 2023.

foF2, hmF2 and hmE as scaled by the Digisondes, foE from the raw ionograms. All of them in steps of 15 minutes, each from the soundings
within 12 minutes; bars show how far these differ (foE: how closely the echoes fix it), hollow points are uncertain.

python -m apep.paper.figure2        (after apep.paper.scaled, apep.paper.obscuration and, for every station, apep.paper.rsf and apep.paper.foe)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .figure_foe import TIGHT
from .foe import HALF, WINDOW
from .rsf import RESULTS
from .scaled import FILE, STATIONS

DAY = pd.Timestamp("2023-10-14")
FROM, TO = 14, 21
TOWN = {"AU930": "Austin", "BC840": "Boulder", "AL945": "Alpena", "KR835": "Kirtland", "WS833": "White Sands"}
COLUMNS = (("$f_oF_2$ (MHz)", (7.8, 12.8), (8, 9, 10, 11, 12), ("foF2",)), ("$f_oE$ (MHz)", (2.2, 4.2), (2.5, 3, 3.5, 4), ("foE",)),
           ("$h_mF_2$, $h_mE$ (km)", (75, 385), (100, 200, 300), ("hmF2", "hmE")))  # fmt: skip
SPREAD = {"foF2": 0.5, "foE": 0.3, "hmF2": 15, "hmE": 15}  # MHz and km; soundings that differ by more give an uncertain value
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", "#c3c3cc"])
FULL = 0.65  # covered part drawn darkest


def backdrop(ax, when: np.ndarray, covered: np.ndarray, limits: tuple[float, float]) -> None:
    """Obscuration as shading, its first and last contact as dashed lines and its peak as a solid one."""
    on = when[covered >= 0.01]
    ax.grid(axis="x", visible=False)
    ax.imshow(np.interp(np.linspace(on[0], on[-1], 400), when, covered)[None], extent=(on[0], on[-1], *limits), aspect="auto", cmap=SHADE, vmin=0, vmax=FULL, zorder=0, interpolation="bilinear")
    ax.vlines((on[0], on[-1]), *limits, color=f.SOFT, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.vlines(when[np.nanargmax(covered)], *limits, color=f.SOFT, lw=0.9, zorder=1)


def quarters(d: pd.DataFrame, value: str, first: float = FROM, last: float = TO) -> pd.DataFrame:
    """Median of the soundings around every quarter of an hour of each day, half the width of their middle 68 %, and whether to trust it."""
    hour, day = ((d.time - d.time.dt.normalize()) / pd.Timedelta("1h")).to_numpy(), d.time.dt.day.to_numpy()
    out = []
    for k in np.unique(day):
        for t in np.arange(first, last + 0.01, WINDOW):
            x = d[value].to_numpy()[(day == k) & (abs(hour - t) <= HALF)]
            x = x[np.isfinite(x)]
            if len(x):
                off = np.diff(np.percentile(x, (16, 84)))[0] / 2
                out.append((k, t, np.median(x), off, len(x) > 1 and off <= SPREAD[value]))
    return pd.DataFrame(out, columns=["day", "hour", "value", "off", "sure"])


def e_layer(name: str, first: float = FROM, last: float = TO) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / f"foe_{name}.csv")
    return d[d.hour.between(first, last)].assign(value=d.foE, sure=d.room < TIGHT)


def usual(ax, days: pd.DataFrame, least: float | None = None) -> None:
    """Median of the ordinary days and the middle 68 % of them, where at least half of the days (or `least` of them) have a value."""
    days = days.where(days.notna().sum(axis=1) >= (least or days.shape[1] / 2))
    ax.fill_between(days.index, days.quantile(0.16, axis=1), days.quantile(0.84, axis=1), color="#8f8f98", alpha=0.35, lw=0, zorder=1.5)
    ax.plot(days.index, days.median(axis=1), color=f.INK, lw=1.1, zorder=3)


def draw(ax, d: pd.DataFrame, color: str, limits: tuple[float, float], day: int = DAY.day) -> None:
    usual(ax, d[d.day != day].pivot(index="hour", columns="day", values="value"))
    one = d[d.day == day]
    for rows, face in ((one[one.sure], color), (one[~one.sure], "white")):
        ax.errorbar(rows.hour, rows.value, rows.off, fmt="o", ms=2.8, color=color, mfc=face, mew=0.7, elinewidth=0.7, zorder=4)
    assert one.value.between(*limits).all(), "a point lies outside the panel"


def main() -> None:
    table = pd.read_csv(FILE, parse_dates=["time"])
    drawn = []
    with f.page():
        fig, axes = plt.subplots(5, 3, figsize=(f.WIDTH_IN, 7.6), sharex=True, sharey="col", layout="constrained")
        fig.get_layout_engine().set(h_pad=0.02, w_pad=0.03, hspace=0.02, wspace=0.03, rect=(0, 0, 1, 0.965))
        for i, name in enumerate(STATIONS):
            d = table[table.station == name]
            when, covered = obscuration.nearest(2023, *obscuration.STATIONS[name])
            for ax, (label, limits, ticks, values) in zip(axes[i], COLUMNS, strict=True):
                ax.set(xlim=(FROM - 0.2, TO + 0.2), ylim=limits, yticks=ticks, xticks=range(14, 22))
                backdrop(ax, when, covered, limits)
                for value in values:
                    v = e_layer(name) if value == "foE" else quarters(d, value)
                    drawn.append(v.assign(station=name, parameter=value)[["station", "parameter", "day", "hour", "value", "off", "sure"]])
                    draw(ax, v, f.BLUE if value.endswith("F2") else f.ORANGE, limits)
                    one = v[v.day == DAY.day]
                    print(name, value, v.day.nunique() - 1, "other days; uncertain", (~one.sure).sum(), "of", len(one), "usual bar", round(one.off.median(), 2))
                if i == 0:
                    ax.annotate(label, (0.5, 1), xytext=(0, 17), xycoords="axes fraction", textcoords="offset points", ha="center", va="bottom", fontsize=9, annotation_clip=False)
            axes[i, 0].set_title(f"{'abcde'[i]}  {TOWN[name]}, {name}", pad=4)
            axes[i, 2].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5, color=f.INK, pad=4)
        for ax in axes[-1]:
            ax.set_xlabel("Universal Time (hours)")
        dot = dict(ls="none", marker="o", ms=4)
        marks = [Line2D([], [], color=f.BLUE, **dot), Line2D([], [], color=f.ORANGE, **dot),
                 (Line2D([], [], color=f.BLUE, mfc="white", **dot), Line2D([], [], color=f.ORANGE, mfc="white", **dot)),
                 (Patch(color="#8f8f98", alpha=0.35, lw=0), Line2D([], [], color=f.INK, lw=1.0)), Patch(color="#c3c3cc")]  # fmt: skip
        names = ["F2 layer", "E layer", "uncertain", "other days: median, middle 68 %", r"obscuration $\mathcal{O}_{193}$"]
        fig.legend(marks, names, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=1.3, handletextpad=0.5, handler_map={marks[2]: HandlerTuple(None, pad=0.4)})  # fmt: skip
        f.save(fig, "figure2")
    pd.concat(drawn).to_csv(RESULTS / "figure2.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
