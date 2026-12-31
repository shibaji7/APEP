"""For the supplement: directions of the echoes at Wallops, measured and from the rays through the fitted wave.

a, b: east and north angle against frequency at 20:00 UT. c: places of the same echoes. d, e: east angle against time; the wave was fitted to the
shaded 48 minutes. The second echo of 3.1 to 3.6 MHz (hollow) is not in the model.

python -m apep.paper.figure_wave_fit        (after apep.paper.directions and apep.paper.wavefit; needs a graphics card)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from . import style as f
from . import wavefit as v
from .directions import ANGLES, EAST
from .figure_directions import COURSE, cross, places

GREY = "#8f8f98"


def main() -> None:
    d, e = places(pd.read_csv(ANGLES).query("mode == 'O' and mhz > 1.7 and mhz < 7.7 and km < 420")), pd.read_csv(EAST)
    net, medium = v.Net(0.2, 41), v.pack(v.fitted(), v.layers())
    mhz = np.arange(1.7, 7.6, 0.02)
    case, east, north, km = net.echoes(medium, mhz, 0 * mhz)
    two = v.second(d)
    with f.page():
        fig = plt.figure(figsize=(f.WIDTH_IN, 5.8), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955))
        upper, lower = fig.subfigures(2, 1, height_ratios=(1.0, 1.05), hspace=0.03)
        axes = upper.subplots(1, 3, width_ratios=(1, 1, 1))
        for ax, letter, name, model in zip(axes, "ab", ("east", "north"), (east, north)):
            ax.scatter(d.mhz[~two], d[name][~two], s=7, color=GREY, lw=0, zorder=2)
            ax.scatter(d.mhz[two], d[name][two], s=9, facecolor="white", edgecolor=GREY, lw=0.7, zorder=2)
            ax.scatter(mhz[case], model, s=2.5, color=f.BLUE, lw=0, zorder=4)
            ax.set(xlim=(1.5, 7.8), ylim=(-13, 13), xticks=range(2, 8), yticks=(-10, -5, 0, 5, 10), xlabel="Frequency (MHz)", ylabel="Angle from the vertical (°)" if letter == "a" else None)
            ax.set_title(f"{letter}  {name.capitalize()} angle, 20:00 UT")
            ax.set_box_aspect(1)
        ax = axes[2]
        cross(ax)
        ax.scatter(d.x[~two], d.y[~two], s=7, color=GREY, lw=0, zorder=2)
        ax.scatter(d.x[two], d.y[two], s=9, facecolor="white", edgecolor=GREY, lw=0.7, zorder=2)
        ax.scatter(km * np.sin(np.radians(east)), km * np.sin(np.radians(north)), s=2.5, color=f.BLUE, lw=0, zorder=4)
        ax.set_ylabel("$Y_L$, north (km)", labelpad=0)
        ax.set_title("c  Places, 20:00 UT")
        t = np.arange(-50, 50.1, 0.25)
        axes = lower.subplots(2, 1, sharex=True)
        for ax, letter, (at, _) in zip(axes, "de", COURSE):
            one = e[(e.mhz == at) & (abs(e.minute - v.NOON) <= 50)]
            ax.axvspan(-v.SPAN, v.SPAN, color="#ececf1", lw=0, zorder=0)
            ax.axhline(0, color=f.SOFT, lw=0.6, zorder=1)
            ax.scatter(one.minute - v.NOON, one.east, s=11, color=GREY, lw=0, zorder=3)
            case, x, _, _ = net.echoes(medium, np.full(len(t), at), t)
            ax.plot(t[case], x, color=f.BLUE, lw=1.4, zorder=4)
            inside = one[abs(one.minute - v.NOON) <= v.SPAN]
            off = inside.east.to_numpy() - np.interp(inside.minute - v.NOON, t[case], x)
            print(f"{at} MHz: rms miss {np.sqrt(np.mean(off**2)):.2f} deg, spread of the measured angle {inside.east.std():.2f} deg, correlation {np.corrcoef(inside.east, inside.east - off)[0, 1]:.2f}")
            ax.set(xlim=(-50, 50), ylim=(-6, 6), yticks=(-4, -2, 0, 2, 4), ylabel="East angle (°)", xticks=range(-40, 41, 10))
            ax.set_xticklabels([f"{19 + (60 + m) // 60}:{(60 + m) % 60:02d}" for m in range(-40, 41, 10)])
            ax.set_title(f"{letter}  {at:g} MHz")
        axes[1].set_xlabel("Universal Time")
        dot = dict(ls="none", marker="o")
        marks = [Line2D([], [], color=GREY, ms=4, **dot), Line2D([], [], color=GREY, mfc="white", ms=4, **dot), Line2D([], [], color=f.BLUE, lw=1.6)]
        fig.legend(marks, ["VIPIR", "VIPIR, second echo", "rays through the fitted wave"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=2.0)
        f.save(fig, "figure_wave_fit")


if __name__ == "__main__":
    main()
