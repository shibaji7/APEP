"""For the supplement: where the O-mode echoes of the Wallops VIPIR came from at 20:00 UT on 8 April 2024, by region.

East and north position, as XL and YL. One antenna was faulty that day and spoils YL in the echo files; it can only be left out where the raw
sounding is at hand, which is so for 20:00 UT alone (see `directions`).

python -m apep.paper.figure_places        (after apep.paper.directions)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import obscuration
from . import style as f
from .directions import ANGLES
from .figure_heights import FAR, REGIONS


def main() -> None:
    d = pd.read_csv(ANGLES).query("mode == 'O'")
    d = d.assign(x=d.km * np.sin(np.radians(d.east)), y=d.km * np.sin(np.radians(d.north)))
    now = np.interp(20.0, *obscuration.nearest(2024, *obscuration.STATIONS["WI937"]))
    print("obscuration at 20:00 UT", round(float(now), 3))
    with f.page():
        fig, axes = plt.subplots(1, 3, figsize=(f.WIDTH_IN, 2.75), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, rect=(0, 0, 1, 0.92))
        for ax, letter, (name, (low, high)) in zip(axes, "abc", REGIONS):
            one = d[(d.mhz >= low) & (d.mhz < high)]
            ax.axhline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.axvline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.scatter(one.x, one.y, s=8, color="black", alpha=0.4, lw=0, zorder=3)
            ax.text(0.97, 0.03, f"N = {len(one)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
            ax.set(xlim=(-FAR, FAR), ylim=(-FAR, FAR), xticks=(-50, -25, 0, 25, 50), yticks=(-50, -25, 0, 25, 50), aspect="equal", xlabel="$X_L$, east (km)")
            ax.set_title(f"{letter}  {name}, {low:g}–{high:g} MHz")
            print(name, len(one), "echoes, median east, north", round(one.x.median(), 1), round(one.y.median(), 1), "km;", ((one.x.abs() > FAR) | (one.y.abs() > FAR)).sum(), "outside")
        axes[0].set_ylabel("$Y_L$, north (km)")
        fig.text(0.5, 0.985, r"20:00 UT, $\mathcal{O}_{193}$ = " + f"{now:.2f}", ha="center", va="top", fontsize=9)
        f.save(fig, "figure_places")


if __name__ == "__main__":
    main()
