"""Echoes of the Wallops VIPIR from a travelling disturbance, in three dimensions: python -m apep.paper.figure_tid_3d [phase]

a: rays that leave the sounder and come back to it, through the layers of the VIPIR with a wave in them. b: the layers against the
measured virtual heights. c to e: where the echoes come from, modelled over one passage of the wave, and measured.
"""

import pickle
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skymamba import plots3d
from skymamba.contracts import Mode
from skymamba.parameters import load_parameters
from skymamba.raytrace.vertical import virtual_height_km

from . import style as f
from . import tid_echoes as t
from . import wallops as w

BANDS = {"E region": ((1.5, 3.0), f.BLUE, 2.2), "F1 region": ((3.0, 6.0), f.ORANGE, 4.5), "F2 region": ((6.0, 14.0), f.AQUA, 7.0)}
"""Frequencies of Figure 11 of the manuscript, colour, and the frequency drawn in three dimensions."""
SOUTH, NORTH, WIDTH, TOP = 190.0, 190.0, 260.0, 330.0


def scene(ax, medium, echoes) -> plots3d.GlobeView:
    start = w.SITE[0] - SOUTH / w.KM_PER_DEG, w.SITE[1]
    view = plots3d.GlobeView(*start, 0.0, range_km=SOUTH + NORTH, top_km=TOP, width_km=WIDTH, height_scale=1.0, look_down_deg=24.0, turn_deg=-20.0)
    solid = load_parameters(overrides={"globe_plot.behind_part": 1.0})
    plots3d.plot_globe(view, medium, wall="back", limits=(0, 10), cmap=f.WALL, ax=ax)
    for text in list(ax.texts):  # ranges from the south end say nothing here: distances from the sounder replace them
        if text.get_text().isdigit():
            text.remove()
    for line in [k for k in ax.lines if k.get_marker() == "|"]:
        line.remove()
    back = -0.5 * view._side * view.width_km
    along, height = np.linspace(0, view.range_km, 400), np.arange(80.0, TOP, 1.0)
    lat, lon = view.places(along)
    ne = np.asarray(medium.state(lat[None, :], lon[None, :], height[:, None]).ne_m3)
    for (_, color, mhz) in BANDS.values():
        level = float(w.density(mhz))
        i = np.maximum((ne >= level).argmax(0), 1)
        low, high = (np.take_along_axis(ne, k[None], 0)[0] for k in (i - 1, i))
        h = np.where((ne >= level).any(0), height[i - 1] + (height[i] - height[i - 1]) * (level - low) / (high - low), np.nan)
        x, y = view.xy(*view.places(along, back), h)
        ax.plot(x, y, color="white", lw=2.0, zorder=2.5)
        ax.plot(x, y, color=color, lw=1.1, zorder=2.6)
        ax.annotate(f"{mhz:g} MHz", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, annotation_clip=False)
    for _, color, mhz in BANDS.values():
        for e in [e for e in echoes if e.freq_mhz == mhz]:
            r = e.ray
            north = (np.asarray(r.lat_deg) - start[0]) * w.KM_PER_DEG
            ax.plot(*view.xy(*view.places(north, back), r.alt_km), color=color, lw=0.9, ls=(0, (1, 1.4)), zorder=2.7)
            with plt.rc_context({"lines.linewidth": 1.4, "lines.markersize": 4.5}):
                plots3d.plot_rays(view, r, color=color, ax=ax, params=solid, legend=False)
            i = int(np.argmax(r.alt_km))
            foot, top = view.xy(r.lat_deg[i], r.lon_deg[i], 0.0), view.xy(r.lat_deg[i], r.lon_deg[i], r.alt_km[i])
            ax.plot(*zip(foot, top), color=f.SOFT, lw=0.6, ls=(0, (2, 2)), zorder=2.9)
            ax.plot(*top, "o", ms=4.6, color=color, mec="white", mew=0.7, zorder=5)
            ax.plot(*foot, "o", ms=2.6, color=color, mec="white", mew=0.6, zorder=3.0)
    for d in (-100, 100):
        x, y = view.xy(*view.places(SOUTH + d), 0.0)
        ax.plot(x, y, "|", color=f.INK, ms=5, zorder=2.8)
        ax.annotate(f"{abs(d)} km {'N' if d > 0 else 'S'}", (float(x), float(y)), xytext=(0, -6), textcoords="offset points", ha="center", va="top", fontsize=7, zorder=3.4,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.6))  # fmt: skip
    ax.annotate("Wallops VIPIR", view.xy(*w.SITE, 0.0), xytext=(0, -7), textcoords="offset points", ha="center", va="top", fontsize=8, weight="bold", zorder=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))  # fmt: skip
    ax.set_xlabel("")
    for text in ax.texts:
        text.set_fontsize(max(text.get_fontsize(), f.SMALLEST))
    for row, (name, (_, color, mhz)) in enumerate(BANDS.items()):
        many = sum(e.freq_mhz == mhz for e in echoes)
        ax.plot([0.815, 0.845], [0.47 - 0.036 * row] * 2, color=color, lw=2.6, transform=ax.transAxes, clip_on=False)
        ax.text(0.855, 0.47 - 0.036 * row, f"{mhz:g} MHz, {name[:2].strip()}: {many} echo{'es' if many > 1 else ''}", transform=ax.transAxes, va="center", fontsize=7.5)
    ax.text(0.855, 0.362, "dotted: rays seen from the side", transform=ax.transAxes, va="center", fontsize=7.5, color=f.SOFT)
    return view


def heights(ax) -> None:
    d = pd.read_csv(t.VIPIR).query("ut == '19:20'")
    ax.scatter(d.frequency_khz / 1000, d.height_km, s=2.5, color="#a9a9a9", lw=0, rasterized=True, label="VIPIR")
    mhz = np.r_[np.arange(1.5, 8.9, 0.02)]
    with np.errstate(all="ignore"):
        h = virtual_height_km(t.layers(), mhz * 1e6, mode=Mode.O, lat_deg=w.SITE[0], lon_deg=w.SITE[1])
    h = np.where(h < 420, h, np.nan)
    ax.plot(mhz, h, color=f.INK, lw=1.4, label="model")
    for (_, color, at) in BANDS.values():
        ax.plot(at, np.interp(at, mhz, h), "o", ms=4.6, color=color, mec="white", mew=0.7, zorder=5)
    ax.set(xlim=(1.4, 9.2), ylim=(90, 400), xlabel="Frequency (MHz)", ylabel="Virtual height (km)")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.2, borderaxespad=0.1)
    ax.set_box_aspect(1.2 / 1.25)


def places(ax, name, echoes) -> tuple[int, int]:
    (low, high), color, _ = BANDS[name]
    d = pd.read_csv(t.VIPIR)
    d = d[(d.frequency_khz >= 1e3 * low) & (d.frequency_khz < 1e3 * high)]
    own = np.array([e.location for e in echoes if low <= e.freq_mhz < high])
    ax.scatter(d.xl_km, d.yl_km, s=2.5, color="#a9a9a9", lw=0, rasterized=True, label="VIPIR")
    ax.scatter(*own.T, s=13, color=color, edgecolor="white", lw=0.5, zorder=4, label="model")
    ax.set(xlim=(-50, 50), ylim=(-60, 60), xticks=(-40, 0, 40), yticks=(-40, 0, 40), xlabel="East (km)")
    ax.set_box_aspect(1.2)
    if name == "E region":
        ax.legend(loc="lower right", fontsize=7, handletextpad=0.1, borderaxespad=0.2, frameon=True, framealpha=0.9, edgecolor="none", borderpad=0.2)
    return len(d), len(own)


def main(phase: str = "90") -> None:
    warnings.simplefilter("ignore")
    kept = pickle.loads(t.ECHOES.read_bytes())  # our own file
    wave, echoes = kept["wave"], kept["echoes"]
    with f.page():
        fig = plt.figure(figsize=(f.WIDTH_IN, 7.0), layout="constrained")
        upper, lower = fig.subfigures(2, 1, height_ratios=(2.2, 1.0), hspace=0.02)
        ax = upper.subplots()
        medium = wave.at(float(phase)).on(t.layers())
        view = scene(ax, medium, [e for e in echoes if e.phase_deg == float(phase)])
        ax.set_title("a  Rays that return to the sounder through a travelling disturbance", loc="left", x=-0.12, pad=30)
        axes = lower.subplots(1, 4, width_ratios=(1.25, 1, 1, 1))
        heights(axes[0])
        axes[0].set_title("b  19:20 UT")
        for one, letter, name in zip(axes[1:], "cde", BANDS):
            n = places(one, name, echoes)
            (low, high) = BANDS[name][0]
            one.set_title(f"{letter}  {name[:2].strip()}, {low:g}–{high:g} MHz" if high < 14 else f"{letter}  {name[:2]}, > {low:g} MHz")
            one.tick_params(labelleft=letter == "c")
            print(name, "measured, modelled:", n)
        axes[1].set_ylabel("North (km)")
        f.save(fig, "figure_tid_3d")
        page = plots3d.interactive_globe(view, medium, rays=[e.ray for e in echoes if e.phase_deg == float(phase) and e.freq_mhz in (2.2, 4.5, 7.0)], wall="back")
        page.write_html(f.FIGURES / "figure_tid_3d.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    main(*sys.argv[1:])
