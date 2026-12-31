"""For the supplement: O-mode rays from the Wallops VIPIR and back, through the wave and slope that fit its echoes at 20:00 UT.

a: the rays in three dimensions, over the plasma frequency in the vertical plane to the east. b, c: the same rays from the south and from the east,
drawn wider than high; dashed lines are where the plasma frequency equals that of the ray. All rays are those of skymamba with the magnetic field, and each comes back to the sounder itself.

python -m apep.paper.figure_rays_3d        (after apep.paper.wavefit; needs a graphics card for the first guess of the directions)
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from skymamba import plots3d
from skymamba.parameters import load_parameters

from . import style as f
from . import wallops as w
from . import wavefit as v

MHZ = (2.5, 3.5, 4.5, 5.5, 6.5, 7.3)
COLORS = ("#f6c445", "#f47230", "#d6336c", "#8a2f9c", "#257de0", "#00a583")
HALF, TOP, WIDTH = 110.0, 300.0, 170.0  # km
SKY = LinearSegmentedColormap.from_list("sky", ["#ffffff", "#ececf1", "#d3d3dc", "#b3b3c0", "#94949f"])


def rays() -> tuple[w.PerturbedMedium, list[w.Echo]]:
    p, base, f0 = v.fitted(), v.layers(), np.array(MHZ)
    case, east, north, _ = v.Net(0.2, 33).echoes(v.pack(p, base), f0, 0 * f0)
    medium = v.medium(p, base)
    return medium, [e for e in w.home(medium, f0[case], east, north) if e is not None]


def scene(ax, medium, found: list[w.Echo]) -> None:
    start = w.SITE[0], w.SITE[1] - HALF / (w.KM_PER_DEG * np.cos(np.radians(w.SITE[0])))
    view = plots3d.GlobeView(*start, 90.0, range_km=2 * HALF, top_km=TOP, width_km=WIDTH, height_scale=1.0, look_down_deg=22.0, turn_deg=-24.0)
    solid = load_parameters(overrides={"globe_plot.behind_part": 1.0})
    plots3d.plot_globe(view, medium, wall="back", limits=(0, 8), cmap=SKY, ax=ax)
    for text in list(ax.texts):  # distances from the west end say nothing here
        if text.get_text().isdigit():
            text.remove()
    for line in [k for k in ax.lines if k.get_marker() == "|"]:
        line.remove()
    for e, color in zip(found, COLORS):
        r = e.ray
        with plt.rc_context({"lines.linewidth": 1.5, "lines.markersize": 4.0}):
            plots3d.plot_rays(view, r, color=color, ax=ax, params=solid, legend=False)
        i = int(np.argmax(r.alt_km))
        top, foot = view.xy(r.lat_deg[i], r.lon_deg[i], r.alt_km[i]), view.xy(r.lat_deg[i], r.lon_deg[i], 0.0)
        ax.plot(*top, "o", ms=4.8, color=color, mec="white", mew=0.7, zorder=6)
        ax.plot(*foot, "o", ms=2.8, color=color, mec="white", mew=0.5, zorder=3)
    for d in (-100, -50, 50, 100):
        x, y = view.xy(*view.places(HALF + d), 0.0)
        ax.plot(x, y, "|", color=f.INK, ms=4, zorder=2.8)
        if abs(d) < 100:
            continue
        ax.annotate(f"{abs(d)} km {'E' if d > 0 else 'W'}", (float(x), float(y)), xytext=(0, -5), textcoords="offset points", ha="center", va="top", fontsize=7, zorder=3.4)
    ax.annotate("Wallops VIPIR", view.xy(*w.SITE, 0.0), xytext=(0, -7), textcoords="offset points", ha="center", va="top", fontsize=8, weight="bold", zorder=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))  # fmt: skip
    ax.set_xlabel("")
    for text in ax.texts:
        text.set_fontsize(max(text.get_fontsize(), f.SMALLEST))


def side(ax, medium, found: list[w.Echo], axis: int):
    d, h = np.linspace(-30, 30, 241), np.arange(0.0, TOP + 1, 1.0)
    zero, km = np.zeros_like(d), w.KM_PER_DEG
    lat = w.SITE[0] + (d if axis else zero) / km
    lon = w.SITE[1] + (zero if axis else d) / (km * np.cos(np.radians(w.SITE[0])))
    ne = np.asarray(medium.state(lat[None], lon[None], h[:, None]).ne_m3)
    ax.imshow(np.sqrt(np.maximum(ne, 0) / 1.24e10), extent=(-30, 30, 0, TOP), origin="lower", aspect="auto", cmap=SKY, vmin=0, vmax=8, interpolation="bilinear", zorder=0)
    ax.contour(d, h, np.sqrt(np.maximum(ne, 0) / 1.24e10), levels=sorted(e.freq_mhz for e in found), colors=COLORS[: len(found)], linewidths=0.8, linestyles="--", zorder=2)
    for e, color in zip(found, COLORS):
        x = w.local(e.ray.lat_deg, e.ray.lon_deg)[axis]
        ax.plot(x, e.ray.alt_km, color=color, lw=1.5, zorder=4)
        i = int(np.argmax(e.ray.alt_km))
        ax.plot(x[i], e.ray.alt_km[i], "o", ms=4.8, color=color, mec="white", mew=0.7, zorder=5)
    ax.plot(0, 0, "^", ms=6, color=f.INK, clip_on=False, zorder=6)
    ax.grid(visible=False)
    ax.set(xlim=(-30, 30), ylim=(0, TOP), yticks=(0, 100, 200, 300), xticks=(-20, 0, 20))


def main() -> None:
    warnings.simplefilter("ignore")
    medium, found = rays()
    for e in found:
        x, y, z = e.turn
        print(f"{e.freq_mhz} MHz: top at {x:+.1f} km east, {y:+.1f} km north, {z:.0f} km high; virtual height {e.virtual_range_km:.0f} km; lands {1e3 * e.miss_km:.0f} m from the sounder")
    with f.page():
        fig = plt.figure(figsize=(f.WIDTH_IN, 7.4), layout="constrained")
        upper, lower = fig.subfigures(2, 1, height_ratios=(1.45, 1.0), hspace=0.02)
        ax = upper.subplots()
        scene(ax, medium, found)
        ax.set_title("a  Rays that return to the sounder, 20:00 UT", loc="left", x=-0.02, pad=16)
        axes = lower.subplots(1, 2, sharey=True)
        for one, axis, title, label in zip(axes, (0, 1), ("b  From the south", "c  From the east"), ("West–east (km)", "South–north (km)")):
            side(one, medium, found, axis)
            one.set_title(title)
            one.set_xlabel(label)
        axes[0].set_ylabel("Height (km)")
        n = len(found)
        keys = lower.colorbar(ScalarMappable(plt.Normalize(0, n), ListedColormap(COLORS[:n])), ax=axes, pad=0.02, aspect=22, ticks=np.arange(n) + 0.5)
        keys.ax.set_yticklabels([f"{e.freq_mhz:g}" for e in found])
        keys.ax.tick_params(length=0)
        keys.set_label("Frequency of the ray (MHz)")
        f.save(fig, "figure_rays_3d")


if __name__ == "__main__":
    main()
