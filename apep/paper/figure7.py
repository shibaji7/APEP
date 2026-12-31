"""Figure 7 of the manuscript: echoes of the Wallops VIPIR on 8 April 2024 by time and height, in six bands of frequencies.

python -m apep.paper.figure7        (after apep.paper.fti and apep.paper.obscuration)

Colour is the strength of the O-mode echoes over the noise. The grey behind is the obscuration, as in Figure 2. White minutes have no sounding.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .figure2 import backdrop
from .fti import BANDS, FILE

HEIGHTS, STRENGTH = (60, 500), (0, 40)  # km, dB
COLOURS = ListedColormap(plt.get_cmap("plasma_r")(np.linspace(0.08, 1, 256)))


def main() -> None:
    d = np.load(FILE)
    hour, height = d["hour"], d["height"]
    when, covered = obscuration.nearest(2024, *obscuration.STATIONS["WI937"])
    with np.errstate(divide="ignore"):
        strength = np.where(d["power"] > 0, 10 * np.log10(d["power"]), np.nan)
    with f.page():
        fig, axes = plt.subplots(3, 2, figsize=(f.WIDTH_IN, 6.2), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.03, wspace=0.03, rect=(0, 0, 1, 0.965))
        for k, (ax, (low, high)) in enumerate(zip(axes.flat, BANDS)):
            ax.set(xlim=(16, 22), ylim=HEIGHTS, xticks=range(16, 23), yticks=range(100, 501, 100))
            backdrop(ax, when, covered, HEIGHTS)
            half = (hour[1] - hour[0]) / 2, (height[1] - height[0]) / 2
            image = ax.imshow(strength[k].T, origin="lower", aspect="auto", interpolation="nearest", cmap=COLOURS, vmin=STRENGTH[0], vmax=STRENGTH[1], zorder=2,
                              extent=(hour[0] - half[0], hour[-1] + half[0], height[0] - half[1], height[-1] + half[1]))  # fmt: skip
            ax.set(xlim=(16, 22), ylim=HEIGHTS)
            ax.set_title(f"{'abcdef'[k]}  {low:g}–{high:g} MHz", pad=4)
        axes[0, 1].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5, color=f.INK, pad=4)
        axes[1, 0].set_ylabel("Virtual height (km)")
        for ax in axes[-1]:
            ax.set_xlabel("Universal Time (hours)")
        bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.45, aspect=38, pad=0.015, ticks=range(0, 41, 10), extend="both")
        bar.set_label("O-mode echoes over the noise (dB)")
        bar.outline.set(lw=0.4, ec=f.SOFT)
        bar.ax.grid(False)
        fig.text(0.005, 0.993, "Wallops Island, WI937", fontsize=9, va="top")
        fig.legend([Patch(color="#c3c3cc")], [r"obscuration $\mathcal{O}_{193}$"], loc="upper right", bbox_to_anchor=(1.0, 1.005), handlelength=1.3, handletextpad=0.5)
        f.save(fig, "figure7")


if __name__ == "__main__":
    main()
