"""Figure 13 of the manuscript: places of the echoes at Wallops at 20:00 UT by region, measured and from the rays through the fitted wave.

Measured: O echoes of the raw sounding without the faulty antenna. Rays: every one that comes back to the sounder itself, in steps of 0.05 MHz.

python -m apep.paper.figure13        (after apep.paper.directions and apep.paper.wavefit; needs a graphics card)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from . import style as f
from . import wavefit as v
from .directions import ANGLES

SPLIT, FAR = 180.0, 50  # km: height between the regions, end of the axes
COLORS = ListedColormap(plt.get_cmap("plasma")(np.linspace(0.8, 0, 256)))  # orange to dark blue, without white


def places(mhz, km, east, north) -> pd.DataFrame:
    return pd.DataFrame({"mhz": mhz, "km": km, "x": km * np.sin(np.radians(east)), "y": km * np.sin(np.radians(north))})


def main() -> None:
    d = pd.read_csv(ANGLES).query("mode == 'O'")
    mhz = np.arange(1.7, 7.6, 0.05)
    case, east, north, km = v.Net(0.2, 41).echoes(v.pack(v.fitted(), v.layers()), mhz, 0 * mhz)
    rows = (("VIPIR", places(d.mhz, d.km, d.east, d.north)), ("Rays", places(mhz[case], km, east, north)))
    with f.page():
        fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.0), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04)
        for i, (what, one) in enumerate(rows):
            for j, (name, part) in enumerate((("E region", one[one.km < SPLIT]), ("F region", one[one.km >= SPLIT]))):
                ax = axes[i, j]
                ax.axhline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.axvline(0, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                dots = ax.scatter(part.x, part.y, s=13, c=part.mhz, cmap=COLORS, vmin=2, vmax=7, edgecolor="#4a4a4a", lw=0.25, zorder=3)
                ax.set(xlim=(-FAR, FAR), ylim=(-FAR, FAR), xticks=(-50, -25, 0, 25, 50), yticks=(-50, -25, 0, 25, 50), aspect="equal")
                ax.set_title(f"{'abcd'[2 * i + j]}  {what}, {name}")
                print(what, name, len(part), "echoes, median east, north", round(part.x.median(), 1), round(part.y.median(), 1), "outside", ((part.x.abs() > FAR) | (part.y.abs() > FAR)).sum())
            axes[i, 0].set_ylabel("$Y_L$, north (km)")
        for ax in axes[1]:
            ax.set_xlabel("$X_L$, east (km)")
        fig.colorbar(dots, ax=axes, pad=0.02, aspect=28, extend="both", ticks=range(2, 8)).set_label("Frequency (MHz)")
        f.save(fig, "figure13")


if __name__ == "__main__":
    main()
