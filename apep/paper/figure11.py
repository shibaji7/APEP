"""Figure 11 of the manuscript: where the O-mode echoes of the Wallops VIPIR came from on 8 April 2024, by region and time, as XL and YL.

YL is that of the echo files. One of the eight antennas was faulty that day, which makes YL wrong (see `directions`); XL is right. With the raw
soundings of these times YL can be found again without that antenna, as was done for 20:00 UT (`figure_places`).

python -m apep.paper.figure11        (after apep.paper.directions)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import obscuration
from . import style as f
from .directions import PLACES, TIMES
from .figure_heights import FAR, REGIONS


def main() -> None:
    d = pd.read_csv(PLACES)
    hour, covered = obscuration.nearest(2024, *obscuration.STATIONS["WI937"])
    with f.page():
        fig, axes = plt.subplots(3, 3, figsize=(f.WIDTH_IN, 5.95), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.04)
        for i, (name, (low, high)) in enumerate(REGIONS):
            for j, t in enumerate(TIMES):
                ax, one = axes[i, j], d[(d.ut == t) & (d.mhz >= low) & (d.mhz < high)]
                one = one[(one.x.abs() <= FAR) & (one.y.abs() <= FAR)]
                ax.axhline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.axvline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.scatter(one.x, one.y, s=5, color="black", alpha=0.35, lw=0, zorder=3, rasterized=True)
                ax.text(0.97, 0.03, f"N = {len(one)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))
                ax.text(0.03, 0.97, "abcdefghi"[3 * i + j], transform=ax.transAxes, va="top", fontsize=9, zorder=5)
                ax.set(xlim=(-FAR, FAR), ylim=(-FAR, FAR), xticks=(-50, -25, 0, 25, 50), yticks=(-40, -20, 0, 20, 40), aspect="equal")
                print(name, t, len(one), "echoes, median east, north", round(one.x.median(), 1), round(one.y.median(), 1))
                if i == 0:
                    ax.set_title(f"{t} UT, " + r"$\mathcal{O}_{193}$ = " + f"{np.interp(int(t[:2]) + int(t[3:]) / 60, hour, covered):.2f}", loc="center")
                if i == 2:
                    ax.set_xlabel("$X_L$, east (km)")
            axes[i, 0].set_ylabel(f"{name}, {low:g}–{high:g} MHz\n$Y_L$, north (km)")
        f.save(fig, "figure11")


if __name__ == "__main__":
    main()
