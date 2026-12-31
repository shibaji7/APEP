"""Figure S4 of the supplement: foE of 14 October 2023 from the raw ionograms beside that of the autoscaler, all five stations.

python -m apep.paper.figure_foe_all        (after apep.paper.scaled, apep.paper.rsf and apep.paper.foe)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .figure2 import DAY, FROM, TO, TOWN, backdrop, e_layer, quarters
from .foe import vertical
from .scaled import FILE, STATIONS

LIMITS = (2.1, 4.2)
BLOCKED, OLD = "#f3ead2", "#7b52c4"


def main() -> None:
    table = pd.read_csv(FILE, parse_dates=["time"])
    with f.page():
        fig, axes = plt.subplots(3, 2, figsize=(f.WIDTH_IN, 6.4), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04)
        for ax, letter, name in zip(axes.flat, "abcde", STATIONS):
            when, covered = obscuration.nearest(2023, *obscuration.STATIONS[name])
            backdrop(ax, when, covered, LIMITS)
            raw = vertical(name)
            code = raw["code"][raw["day"] == DAY.day]
            blocked = raw["mhz"][(code == 15).mean(0) > 0.5]
            for b in np.split(blocked, np.flatnonzero(np.diff(blocked) > 0.05) + 1):
                if len(b) > 1:
                    ax.axhspan(b[0] - 0.015, b[-1] + 0.015, color=BLOCKED, alpha=0.8, lw=0, zorder=0.5)
            d = table[(table.station == name) & (table.time.dt.hour.between(FROM - 1, TO))]
            new, old = e_layer(name), quarters(d, "foE")
            for v, color in ((old, OLD), (new, f.ORANGE)):
                rest = v[v.day != DAY.day].pivot(index="hour", columns="day", values="value")
                rest = rest.where(rest.notna().sum(axis=1) >= rest.shape[1] / 2)
                ax.plot(rest.index, rest.median(axis=1), color=color, lw=1.1, zorder=3)
            one = d[(d.time >= DAY + pd.Timedelta(hours=FROM)) & (d.time <= DAY + pd.Timedelta(hours=TO))]
            ax.plot((one.time - DAY) / pd.Timedelta("1h"), one.foE, "x", ms=3, mew=0.8, color=OLD, zorder=2.5)
            v = new[new.day == DAY.day]
            for rows, face in ((v[v.sure], f.ORANGE), (v[~v.sure], "white")):
                ax.errorbar(rows.hour, rows.value, rows.off, fmt="o", ms=3.2, color=f.ORANGE, mfc=face, mew=0.8, elinewidth=0.8, zorder=4)
            ax.set(xlim=(FROM - 0.2, TO + 0.2), ylim=LIMITS, xticks=range(FROM, TO + 1), yticks=(2.5, 3, 3.5, 4))
            ax.set_title(f"{letter}  {TOWN[name]}, {name}")
            ax.set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5)
            peak, w = when[np.nanargmax(covered)], 0.51
            a, b = v[abs(v.hour - peak) < w].value, one.foE[abs((one.time - DAY) / pd.Timedelta("1h") - peak) < w]
            print(name, "within half an hour of the peak: new", round(a.median(), 2), "autoscaler", round(b.median(), 2), "from", b.notna().sum(), "of", len(b), "| outside panel", int((~one.foE.dropna().between(*LIMITS)).sum()))
        for ax in axes[:, 0]:
            ax.set_ylabel("$f_oE$ (MHz)")
        axes[2, 0].set_xlabel("Universal Time (hours)")
        axes[1, 1].tick_params(labelbottom=True)
        axes[2, 1].axis("off")
        marks = [Line2D([], [], color=f.ORANGE, ls="none", marker="o", ms=4), Line2D([], [], color=f.ORANGE, mfc="white", ls="none", marker="o", ms=4), Line2D([], [], color=OLD, ls="none", marker="x", ms=4),
                 Line2D([], [], color=f.ORANGE, lw=1.2), Line2D([], [], color=OLD, lw=1.2), Patch(color=BLOCKED), Patch(color="#c3c3cc")]  # fmt: skip
        axes[2, 1].legend(marks, ["this work, eclipse day", "the same, uncertain", "autoscaler, eclipse day", "this work, median of other days", "autoscaler, median of other days", "never transmitted", r"obscuration $\mathcal{O}_{193}$"], loc="center", fontsize=8, labelspacing=0.7)
        f.save(fig, "figure_foe_all")


if __name__ == "__main__":
    main()
