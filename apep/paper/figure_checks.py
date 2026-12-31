"""For the supplement: the faulty antenna of the Wallops VIPIR on 8 April 2024, and the delay that its heights contain.

python -m apep.paper.figure_checks        (after apep.paper.checks and apep.paper.directions)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import style as f
from .checks import NAMES, WHERE
from .directions import ANGLES
from .fti import OFFSET

COLOR = (f.AQUA, f.BLUE, f.ORANGE)
F_KM = (190, 400)  # km


def main() -> None:
    antennas, double, north = (pd.read_csv(WHERE[k]) for k in ("antennas", "double", "north"))
    times = sorted(antennas.ut.unique())
    label = [pd.Timestamp(t).strftime("%-d %b %Y, %H:%M UT") for t in times]
    with f.page():
        fig, axes = plt.subplots(2, 2, figsize=(f.WIDTH_IN, 5.0), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.95), h_pad=0.05, w_pad=0.05)
        for ax, value, title in ((axes[0, 0], "noise_db", "a  Noise of each antenna"), (axes[0, 1], "echo_db", "b  Echo strength at each antenna")):
            ax.axvspan(1.5, 2.5, color="#ececf0", lw=0, zorder=0)
            ax.axhline(0, color=f.SOFT, lw=0.8, zorder=1)
            for k, t in enumerate(times):
                one = antennas[antennas.ut == t].set_index("antenna")[value].reindex(NAMES)
                ax.plot(np.arange(8) + 0.2 * (k - 1), one, "o", ms=4.5, color=COLOR[k], zorder=3, label=label[k])
            ax.set(xticks=range(8), xticklabels=[n.replace(" ", "\n") for n in NAMES], xlim=(-0.6, 7.6), xlabel="Antenna, distance from the middle (m)", ylabel="Difference (dB)")
            ax.grid(axis="x", visible=False)
            ax.set_title(title)
        axes[0, 0].set(ylim=(-5, 14), yticks=(-5, 0, 5, 10))
        axes[0, 1].set(ylim=(-12, 3), yticks=(-12, -9, -6, -3, 0, 3))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        ax, bins = axes[1, 0], np.arange(-15, 15.1, 1.5)
        good = pd.read_csv(ANGLES).query("mode == 'O'")
        for d, color, name in ((north, "#8f8f98", "all eight antennas"), (good, f.BLUE, "without the faulty one")):
            x = d.north[d.km.between(*F_KM)]
            print(name, len(x), "F echoes, north angle: median", round(x.median(), 1), "middle 68 %", np.percentile(x, (16, 84)).round(1))
            ax.hist(x, bins, weights=np.full(len(x), 100 / len(x)), color=color, alpha=0.65, lw=0, label=name, zorder=2)
        ax.axvline(0, color=f.SOFT, lw=0.8, zorder=1)
        ax.set(xlabel="North angle of the F echoes, 20:00 UT (°)", ylabel="Part of the echoes (%)", xlim=(-15, 15), ylim=(0, 60))
        ax.set_title("c  Effect on the north angle")
        ax.legend(loc="upper right", handlelength=1.2)
        ax, bins = axes[1, 1], np.arange(-21, 54.1, 3)
        x = [2 * d.first_km - d.second_km for _, d in double.groupby("ut")]
        ax.hist(x, bins, stacked=True, color=COLOR, lw=0, zorder=2)
        ax.axvline(OFFSET, color=f.INK, lw=1.0, ls=(0, (4, 2)), zorder=3)
        ax.text(OFFSET + 3, 0.94, f"{OFFSET} km", transform=ax.get_xaxis_transform(), va="top")
        ax.set(xlabel="2 × first height − second height (km)", ylabel="Pairs of echoes", xlim=(-20, 53))
        ax.set_title("d  Heights of double echoes")
        for t, v in zip((*label, "all"), (*x, pd.concat(x))):
            near = v[abs(v - OFFSET) < 7]
            print(t, len(v), "pairs,", len(near), "within 7 km; their median", round(near.median(), 1))
        f.save(fig, "figure_checks")


if __name__ == "__main__":
    main()
