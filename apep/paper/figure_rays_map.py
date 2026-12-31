"""Figure S5 of the supplement: the rays of Figure 12 in three dimensions, over a map.

a: the trough of the wave is over the sounder; b: four minutes later. The walls show the plasma frequency in the two vertical planes through the sounder, moved to the back.

python -m apep.paper.figure_rays_map        (after apep.paper.figure12)
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from skymamba.tools import land

from . import style as f
from . import wallops as w
from . import wavefit as v
from .figure12 import COLORS, FAN, KEPT, RETURNS, light, paths, plasma, runs

HALF, TOP = 110.0, 320.0  # km


def floor(ax) -> None:
    """Land, sea and coast under the box."""
    x, y = np.meshgrid(*2 * [np.linspace(-HALF, HALF, 161)])
    east = w.KM_PER_DEG * np.cos(np.radians(w.SITE[0]))
    dry = np.asarray(land.is_land(w.SITE[0] + y / w.KM_PER_DEG, w.SITE[1] + x / east))
    ax.plot_surface(x, y, 0 * x, facecolors=np.where(dry[..., None], to_rgb("#c9c9c9"), to_rgb("#e8f0f6")), rstride=1, cstride=1, shade=False, antialiased=False, linewidth=0, rasterized=True, zorder=1.1)
    for lat, lon in land.coastlines():
        a, b = (np.asarray(lon) - w.SITE[1]) * east, (np.asarray(lat) - w.SITE[0]) * w.KM_PER_DEG
        near = (abs(a) <= HALF) & (abs(b) <= HALF)
        if near.any():
            ax.plot(np.where(near, a, np.nan), b, 0 * a, color="#777777", lw=0.5, zorder=1.3)


def scene(ax, medium, fan, home) -> None:
    ax.computed_zorder = False
    ax.set_proj_type("persp", focal_length=0.6)
    ax.view_init(elev=16, azim=-62)
    paint = lambda x, y, h: light()(plt.Normalize(1, 8.5)(plasma(medium, x, y, h)))  # noqa: E731
    D, H = np.meshgrid(np.linspace(-HALF, HALF, 91), np.arange(0.0, TOP + 1, 2.5))
    look = dict(rstride=1, cstride=1, shade=False, antialiased=False, linewidth=0, rasterized=True, zorder=1)
    ax.plot_surface(D, np.full_like(D, HALF), H, facecolors=paint(D, 0 * D, H), **look)
    ax.plot_surface(np.full_like(D, -HALF), D, H, facecolors=paint(0 * D, D, H), **look)
    floor(ax)
    for r in fan[::4]:
        inside = (abs(r[1]) <= HALF) & (abs(r[2]) <= HALF) & (r[0] <= TOP)
        ax.plot(np.where(inside, r[1], np.nan), r[2], r[0], color="#5a5a5a", lw=0.3, alpha=0.5, zorder=3)
    for color, width, order in (("white", 2.5, 4), (None, 1.4, 4.1)):
        for mhz in sorted(home, reverse=True):
            for r in home[mhz]:
                ax.plot(r[1], r[2], r[0], color=color or COLORS[mhz], lw=width, zorder=order)
    ax.plot([0], [0], [0], "^", ms=7, color=f.INK, mec="white", mew=0.8, zorder=6)
    ax.text(8, -28, 0, "Wallops VIPIR", fontsize=8, weight="bold", ha="center", va="top", zorder=7, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
    ax.set(xlim=(-HALF, HALF), ylim=(-HALF, HALF), zlim=(0, TOP), xticks=(-50, 0, 50), yticks=(-50, 0, 50), zticks=(100, 200, 300))
    ax.set_box_aspect((1, 1, 1.35), zoom=1.05)
    ax.grid(visible=False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_color("#777777")
        axis.set_tick_params(pad=-3)
    ax.set_xlabel("$X_L$, east (km)", labelpad=-4)
    ax.set_ylabel("$Y_L$, north (km)", labelpad=-3)


def main() -> None:
    cases = runs()
    fans, back = pickle.loads(KEPT.read_bytes()), pickle.loads(RETURNS.read_bytes())  # our own files
    with f.page():
        fig = plt.figure(figsize=(f.WIDTH_IN, 4.45))
        for k, (name, p) in enumerate(cases):
            ax = fig.add_axes((0.0 + 0.49 * k, 0.135, 0.485, 0.86), projection="3d")
            scene(ax, v.medium(p, v.layers()), fans[name, 0] + fans[name, 1], {m: paths(back[name, m]) for m in COLORS})
            fig.text(0.02 + 0.49 * k, 0.895, f"{'ab'[k]}  {name}", fontsize=9)
        fig.text(0.985, 0.62, "Height (km)", fontsize=8, rotation=90, ha="right", va="center")
        marks = [*(Line2D([], [], color=c, lw=1.8) for c in COLORS.values()), Line2D([], [], color="#5a5a5a", lw=0.6)]
        fig.legend(marks, [*(f"{m:g} MHz" for m in COLORS), f"other rays of {FAN} MHz"], loc="upper center", ncol=len(marks), bbox_to_anchor=(0.5, 1.0), columnspacing=1.6)
        bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(1, 8.5), light()), cax=fig.add_axes((0.30, 0.095, 0.40, 0.020)), orientation="horizontal", extend="min", ticks=(2, 4, 6, 8))
        bar.set_label("Plasma frequency $f_p$ (MHz)", labelpad=2)
        f.save(fig, "figure_rays_map")


if __name__ == "__main__":
    main()
