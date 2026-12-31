"""For the supplement: east angle of the F echoes of the Wallops VIPIR on 8 April 2024, in all soundings from 16 to 22 UT.

The faulty antenna (`directions`) does not touch the east angle. The triangle marks the sounding of figure_places.py.

python -m apep.paper.figure_directions        (after apep.paper.directions)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import obscuration
from . import style as f
from .directions import EAST
from .figure2 import backdrop

COURSE = ((5.2, f.ORANGE), (7.0, f.AQUA))
FAR = 50  # km


def places(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(x=d.km * np.sin(np.radians(d.east)), y=d.km * np.sin(np.radians(d.north)))


def cross(ax) -> None:
    ax.axhline(0, color=f.SOFT, lw=0.6, zorder=1)
    ax.axvline(0, color=f.SOFT, lw=0.6, zorder=1)
    ax.set(xlim=(-FAR, FAR), ylim=(-FAR, FAR), xticks=(-40, -20, 0, 20, 40), yticks=(-40, -20, 0, 20, 40), aspect="equal", xlabel="$X_L$, east (km)")


def main() -> None:
    e = pd.read_csv(EAST)
    when, covered = obscuration.nearest(2024, *obscuration.STATIONS["WI937"])
    with f.page():
        fig, axes = plt.subplots(2, 1, figsize=(f.WIDTH_IN, 3.4), sharex=True, layout="constrained")
        for ax, letter, (mhz, color) in zip(axes, "ab", COURSE, strict=True):
            one = e[e.mhz == mhz].set_index("minute")
            backdrop(ax, when, covered, (-8, 8))
            ax.axhline(0, color=f.SOFT, lw=0.6, zorder=1)
            t = np.arange(960, 1320)
            y = one.east.reindex(t).interpolate(limit=2)
            ax.plot(t / 60, y, color=color, lw=0.9, zorder=3)
            ax.scatter(one.index / 60, one.east, s=5, color=color, lw=0, zorder=4)
            ax.set(xlim=(16, 22), ylim=(-6, 6), yticks=(-4, -2, 0, 2, 4), ylabel="East angle (°)")
            ax.set_title(f"{letter}  {mhz:g} MHz")
            ax.plot(20, -6, "^", ms=5, color=f.INK, clip_on=False, zorder=6)
        axes[0].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5)
        axes[1].set_xlabel("Universal Time (hours)")
        f.save(fig, "figure_directions")


if __name__ == "__main__":
    main()
