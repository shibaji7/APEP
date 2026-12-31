"""For the supplement: Figure 2 for 8 April 2024. foE of Austin, Boulder and Alpena comes from the raw ionograms, that of Kirtland is as the Digisonde
scaled it: in its raw ionograms 7 and 9 April differ too much. White Sands, known for 7 to 9 April only, is left out. An echo of the F layer has passed the E layer, so its frequency is an upper limit of
foE: a triangle marks the lowest one where it lies below the point by more than the uncertainty.

python -m apep.paper.figure2_2024        (after apep.paper.scaled, apep.paper.obscuration and, for the three stations, apep.paper.rsf and apep.paper.foe)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .figure2 import TOWN, backdrop, draw, e_layer, quarters
from .rsf import RESULTS
from .scaled import FILE_2024, STATIONS

DAY, LAST = 8, 13  # April; the days up to LAST count
FROM, TO = 16, 22
COLUMNS = (("$f_oF_2$ (MHz)", (6.3, 13.2), (7, 8, 9, 10, 11, 12, 13), ("foF2",)), ("$f_oE$ (MHz)", (2.0, 4.2), (2.5, 3, 3.5, 4), ("foE",)),
           ("$h_mF_2$, $h_mE$ (km)", (75, 385), (100, 200, 300), ("hmF2", "hmE")))  # fmt: skip


def main() -> None:
    table = pd.read_csv(FILE_2024, parse_dates=["time"])
    table = table[table.time.dt.day <= LAST]
    here = [s for s in STATIONS if s != "WS833"]
    with f.page():
        fig, axes = plt.subplots(len(here), 3, figsize=(f.WIDTH_IN, 0.35 + 1.45 * len(here)), sharex=True, sharey="col", layout="constrained")
        fig.get_layout_engine().set(h_pad=0.02, w_pad=0.03, hspace=0.02, wspace=0.03, rect=(0, 0, 1, 0.957))
        for i, name in enumerate(here):
            when, covered = obscuration.nearest(2024, *obscuration.STATIONS[name])
            for ax, (label, limits, ticks, values) in zip(axes[i], COLUMNS, strict=True):
                ax.set(xlim=(FROM - 0.2, TO + 0.2), ylim=limits, yticks=ticks, xticks=range(FROM, TO + 1))
                backdrop(ax, when, covered, limits)
                for value in values:
                    new = value == "foE" and (RESULTS / f"foe_{name}_2024.csv").exists()
                    v = e_layer(f"{name}_2024", FROM, TO) if new else quarters(table[table.station == name], value, FROM, TO)
                    draw(ax, v, f.BLUE if value.endswith("F2") else f.ORANGE, limits, DAY)
                    one = v[v.day == DAY]
                    if new:
                        over = one[one.low_F < one.foE - one.off]
                        ax.plot(over.hour, over.low_F, "v", ms=4, color=f.ORANGE, mew=0, zorder=5)
                        print("   upper limits", dict(zip(over.hour, over.low_F)))
                    print(name, value, "new" if new else "autoscaled", v.day.nunique() - 1, "other days; uncertain", (~one.sure).sum(), "of", len(one), "range", one.value.min().round(2), one.value.max().round(2))
                if i == 0:
                    ax.annotate(label, (0.5, 1), xytext=(0, 17), xycoords="axes fraction", textcoords="offset points", ha="center", va="bottom", fontsize=9, annotation_clip=False)
            axes[i, 0].set_title(f"{'abcde'[i]}  {TOWN[name]}, {name}", pad=4)
            axes[i, 2].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5, color=f.INK, pad=4)
        for ax in axes[-1]:
            ax.set_xlabel("Universal Time (hours)")
        dot = dict(ls="none", marker="o", ms=4)
        marks = [Line2D([], [], color=f.BLUE, **dot), Line2D([], [], color=f.ORANGE, **dot),
                 (Line2D([], [], color=f.BLUE, mfc="white", **dot), Line2D([], [], color=f.ORANGE, mfc="white", **dot)), Line2D([], [], ls="none", marker="v", ms=4.5, mew=0, color=f.ORANGE),
                 (Patch(color="#8f8f98", alpha=0.35, lw=0), Line2D([], [], color=f.INK, lw=1.0)), Patch(color="#c3c3cc")]  # fmt: skip
        names = ["F2 layer", "E layer", "uncertain", "$f_oE$ below this", "other days", r"obscuration $\mathcal{O}_{193}$"]
        fig.legend(marks, names, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=1.3, handletextpad=0.5, handler_map={marks[2]: HandlerTuple(None, pad=0.4)})  # fmt: skip
        f.save(fig, "figure2_2024")


if __name__ == "__main__":
    main()
