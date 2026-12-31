"""Figure S3 of the supplement: drift of the plasma above Kirtland and White Sands on 8 April 2024, drawn like Figure 3.

python -m apep.paper.figure3_2024        (after apep.paper.drift and apep.paper.obscuration)

Files are at hand for 7 to 9 April only, hence the black line is the mean of 7 and 9 April, smoothed over an hour, and there is no gray band.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .figure2 import TOWN, backdrop
from .figure3 import ROWS, WIDE, rate
from .rsf import RESULTS

FROM, TO = 15, 22
LIMITS = {"north": ((-155, 125), (-100, 0, 100)), "east": ((-130, 145), (-100, 0, 100)), "up": ((-27, 27), (-20, -10, 0, 10, 20)), "km": ((190, 480), (200, 300, 400))}


def main() -> None:
    table = pd.read_csv(RESULTS / "drift_2024.csv", parse_dates=["time"])
    table["hour"] = (table.time - table.time.dt.normalize()) / pd.Timedelta("1h")
    table["step"] = (table.hour * 5).round()
    table["wide"] = table.high - table.low > WIDE
    table["km"], table["km_err"] = ((table.low + table.high) / 2).where(~table.wide), (table.high - table.low) / 2
    values = [value for value, *_ in ROWS] + ["km"]
    eclipse = table.time.dt.day == 8
    usual = table[~eclipse].groupby(["station", "step"])[values].mean()
    usual = usual.groupby(level=0, group_keys=False).apply(lambda one: one.rolling(5, center=True, min_periods=2).mean())
    table = table[eclipse].join(usual.add_suffix("_usual"), on=["station", "step"])
    table = table[table.hour.between(FROM, TO)]
    rows = [(value, label, most) for value, label, *_, most in ROWS] + [("km", "Virtual height\nof the echoes (km)", None)]
    with f.page():
        fig, axes = plt.subplots(4, 2, figsize=(f.WIDTH_IN, 6.4), sharex=True, sharey="row", layout="constrained")
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.02, wspace=0.03, rect=(0, 0, 1, 0.955))
        for j, name in enumerate(("KR835", "WS833")):
            d = table[table.station == name]
            when, covered = obscuration.nearest(2024, *obscuration.STATIONS[name])
            on = when[covered >= 0.01]
            during = d.hour.between(on[0], on[-1])
            for ax, (value, label, most) in zip(axes[:, j], rows):
                limits, ticks = LIMITS[value]
                ax.set(xlim=(FROM - 0.2, TO + 0.2), xticks=range(FROM, TO + 1), ylim=limits, yticks=ticks)
                backdrop(ax, when, covered, limits)
                ax.plot(d.hour, d[f"{value}_usual"], color=f.INK, lw=1.1, zorder=3)
                off = d.get(f"{value}_err", pd.Series(np.nan, d.index))
                sure = ~(off > most) & ~d.wide if most else ~d.wide
                for part, face in ((d[sure], f.BLUE), (d[~sure], "white")):
                    ax.errorbar(part.hour, part[value], off[part.index], fmt="o", ms=2.8, color=f.BLUE, mfc=face, mew=0.7, elinewidth=0.7, zorder=4)
                assert d[value].dropna().between(*limits).all(), f"{name} {value}: a point lies outside the panel"
                if value == "up":
                    change, more = rate(when, covered, d.hour.to_numpy())[during], (d.up - d.up_usual)[during]
                    slope, fine = (more * change).sum() / (change**2).sum(), np.linspace(on[0], on[-1], 200)
                    ax.plot(fine, d.up_usual[during].mean() + slope * rate(when, covered, fine), color=f.ORANGE, lw=1.3, zorder=3.6)
                    print(f"{name}: with dO/dt: correlation {np.corrcoef(more, change)[0, 1]:+.2f}, {slope:+.1f} m/s for 1 per hour; up to {d.up[during].max():.0f} and down to {d.up[during].min():.0f} m/s")
                if j == 0:
                    ax.set_ylabel(label)
            axes[3, j].set_xlabel("Universal Time (hours)")
            axes[0, j].set_title(f"{'ab'[j]}  {TOWN[name]}, {name}", pad=4)
            axes[0, j].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5, color=f.INK, pad=4)
        fig.align_ylabels(axes[:, 0])
        dot = dict(ls="none", marker="o", ms=4, color=f.BLUE)
        marks = [Line2D([], [], **dot), Line2D([], [], mfc="white", **dot), Line2D([], [], color=f.INK, lw=1.0), Line2D([], [], color=f.ORANGE, lw=1.3), Patch(color="#c3c3cc")]
        names = ["eclipse day", "uncertain", "7 and 9 April: smoothed mean", r"$\propto \mathrm{d}\mathcal{O}_{193}/\mathrm{d}t$", r"$\mathcal{O}_{193}$"]
        fig.legend(marks, names, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=1.3, handletextpad=0.5)
        f.save(fig, "figure3_2024")


if __name__ == "__main__":
    main()
