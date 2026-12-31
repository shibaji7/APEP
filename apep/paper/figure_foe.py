"""foE of one station from its raw ionograms, next to that of the autoscaler.

python -m apep.paper.figure_foe <station>        (after apep.paper.rsf and apep.paper.foe)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import obscuration
from . import style as f
from .foe import HALF, layers, vertical
from .rsf import RESULTS
from .scaled import FILE

DAY = 14
TIGHT = 0.75  # MHz left open between both layers; more and the value only follows its neighbours


def main(station: str) -> None:
    hour, day, mhz, km, db, code = vertical(station).values()
    hour, db, code = hour[day == DAY], db[day == DAY], code[day == DAY]
    blocked = mhz[(code == 15).mean(0) > 0.5]
    d = pd.read_csv(RESULTS / f"foe_{station}.csv")
    one = d[d.day == DAY].set_index("hour")
    rest = d[d.day != DAY].pivot(index="hour", columns="day", values="foE")
    when, covered = obscuration.nearest(2023, *obscuration.STATIONS[station])
    on = when[covered >= 0.01]
    sao = pd.read_csv(FILE, parse_dates=["time"])
    sao = sao[(sao.station == station) & (sao.time.dt.day == DAY)]
    with f.page():
        fig, axes = plt.subplots(1, 2, figsize=(f.WIDTH_IN, 3.3), sharex=True, sharey=True, layout="constrained")
        for ax in axes:
            ax.set(xlim=(14, 20), ylim=(2, 4.6), xlabel="Universal Time, 14 October 2023 (hours)")
            fine = np.linspace(on[0], on[-1], 300)
            ax.imshow(np.interp(fine, when, covered)[None], extent=(on[0], on[-1], 2, 4.6), aspect="auto", cmap=f.LinearSegmentedColormap.from_list("s", ["#ffffff", "#c3c3cc"]), vmin=0, vmax=0.65, zorder=0)
            ax.vlines(when[np.nanargmax(covered)], 2, 4.6, color=f.SOFT, lw=0.9, zorder=1)
        ax = axes[0]
        for t in one.index:
            w = abs(hour - t) <= HALF
            for x, color in zip(layers(db[w], mhz, km), (f.ORANGE, f.BLUE), strict=True):
                ax.plot(np.full(len(x), t), x, "_", ms=5.2, mew=1.5, color=color, zorder=3)
        for b in np.split(blocked, np.flatnonzero(np.diff(blocked) > 0.05) + 1):
            if len(b) > 1 and b[0] < 4.6:
                ax.axhspan(b[0] - 0.015, b[-1] + 0.015, color="#f3ead2", lw=0, zorder=2)
                ax.text(19.95, b.mean(), "never transmitted", ha="right", va="center", fontsize=7, color=f.SOFT, zorder=4)
        ax.set(ylabel="Frequency (MHz)")
        ax.set_title("a  Echoes in the raw ionograms")
        ax.text(19.9, 4.42, "F layer", ha="right", va="center", color=f.INK, bbox=dict(fc="white", ec="none", pad=1), zorder=5)
        ax.text(14.1, 2.12, "E layer", ha="left", va="center", color=f.INK, bbox=dict(fc="white", ec="none", pad=1), zorder=5)
        ax = axes[1]
        middle = rest.median(axis=1)
        ax.fill_between(rest.index, rest.quantile(0.16, axis=1), rest.quantile(0.84, axis=1), color="#8f8f98", alpha=0.35, lw=0, zorder=1.5)
        ax.plot(middle.index, middle, color=f.INK, lw=1.1, zorder=3, label=f"{rest.shape[1]} other days, median and 68 %")
        ax.plot((sao.time - pd.Timestamp(2023, 10, DAY)) / pd.Timedelta("1h"), sao.foE, "x", ms=3, mew=0.8, color=f.SOFT, zorder=2.5, label="autoscaler (SAO), eclipse day")
        tight = one.room < TIGHT
        for rows, face, label in ((one[tight], f.ORANGE, "this work, eclipse day"), (one[~tight], "white", "the same, layers far apart")):
            ax.errorbar(rows.index, rows.foE, rows.off, fmt="o", ms=4, color=f.ORANGE, mfc=face, mew=0.9, elinewidth=0.9, zorder=4, label=label)
        ax.set_title("b  $f_oE$")
        ax.legend(loc="lower right", fontsize=7, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3, frameon=True, framealpha=0.9, edgecolor="none")
        f.save(fig, f"check_foE_{station}")
    print(one.assign(quiet=middle, tight=tight).loc[15:18, ["top_E", "low_F", "foE", "off", "room", "quiet", "tight"]].round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
