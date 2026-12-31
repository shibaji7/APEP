"""For the supplement: where the O-mode echoes of the Wallops VIPIR came from on 8 April 2024, by region and time.

East position against virtual height. The north position is left out: the files of these soundings contain a faulty antenna, which spoils
it but not the east position (see `directions`).

python -m apep.paper.figure_heights        (after apep.paper.directions)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import obscuration
from . import style as f
from .directions import PLACES, TIMES

REGIONS = (("E region", (1.5, 3.0)), ("F1 region", (3.0, 6.0)), ("F2 region", (6.0, 14.0)))
FAR, HEIGHTS = 50, (80, 420)  # km


def main() -> None:
    d = pd.read_csv(PLACES)
    hour, covered = obscuration.nearest(2024, *obscuration.STATIONS["WI937"])
    with f.page():
        fig, axes = plt.subplots(3, 3, figsize=(f.WIDTH_IN, 6.6), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.04)
        for i, (name, (low, high)) in enumerate(REGIONS):
            for j, t in enumerate(TIMES):
                ax, one = axes[i, j], d[(d.ut == t) & (d.mhz >= low) & (d.mhz < high)]
                ax.axvline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.scatter(one.x, one.km, s=5, color="black", alpha=0.3, lw=0, zorder=3, rasterized=True)
                ax.text(0.97, 0.03, f"N = {len(one)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
                ax.text(0.03, 0.97, "abcdefghi"[3 * i + j], transform=ax.transAxes, va="top", fontsize=9)
                ax.set(xlim=(-FAR, FAR), ylim=HEIGHTS, xticks=(-50, -25, 0, 25, 50), yticks=(100, 200, 300, 400))
                out = ((one.x.abs() > FAR) | ~one.km.between(*HEIGHTS)).sum()
                print(name, t, len(one), "echoes, median east", round(one.x.median(), 1), "km;", out, "outside the panel")
                if i == 0:
                    now = np.interp(int(t[:2]) + int(t[3:]) / 60, hour, covered)
                    ax.set_title(f"{t} UT, " + r"$\mathcal{O}_{193}$ = " + f"{now:.2f}", loc="center")
                if i == 2:
                    ax.set_xlabel("$X_L$, east (km)")
            axes[i, 0].set_ylabel(f"{name}, {low:g}–{high:g} MHz\nVirtual height (km)")
        f.save(fig, "figure_heights")


if __name__ == "__main__":
    main()
