"""Figure 1, the two eclipses and the sounders: python -m apep.paper.figure1

a, b: the largest part of the 19.3 nm Sun that was covered at 150 km, the shadow axis there with times, and the sounders.
``python -m apep.paper.figure1 shadows`` draws the same shadow in three dimensions and the part covered above each sounder, as a figure of its own.
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import RegularGridInterpolator
from skymamba import plots3d

from . import obscuration as o
from . import style as f
from . import track
from .outlines import Conic, outlines

COLORS = {"AL945": f.BLUE, "AU930": f.ORANGE, "BC840": "#00a583", "KR835": "#c2347f", "WS833": "#6a4ce2", "WI937": "#a86f00"}
SHADE = LinearSegmentedColormap.from_list("shade", ["#ffffff", "#e4e4e7", "#c3c3c9", "#9a9aa3", "#6f6f7b", "#3f3f4b"])
SHADOW = LinearSegmentedColormap.from_list("shadow", [(0.10, 0.10, 0.16, a) for a in (0.0, 0.10, 0.28, 0.55, 0.86)])
YEARS = {2023: ("14 October 2023, annular", 16.5, (16.0, 16.5, 17.0)), 2024: ("8 April 2024, total", 18 + 40 / 60, (18 + 1 / 6, 18 + 40 / 60, 19 + 1 / 6))}
USED = {2023: ("AL945", "AU930", "BC840", "KR835", "WS833"), 2024: tuple(COLORS)}
AXIS = "#d6470a"
NAMES = {"AL945": ((0, 9), "center"), "AU930": ((6, -5), "left"), "BC840": ((6, 5), "left"), "KR835": ((6, 3), "left"), "WS833": ((-6, -6), "right"), "WI937": ((3, -10), "center")}
"""Where the name of a sounder stands."""


def clock(h: float) -> str:
    m = round(60 * h)
    return f"{m // 60:02d}:{m % 60:02d}"


def shadow_axis(year: int) -> pd.DataFrame:
    return pd.read_csv(track.FILE).query("year == @year")


def finer(year: int, values, lat, lon):
    """Values of the mask at other places, linear between its points."""
    d = o.load(year)
    return RegularGridInterpolator((d["lat"], d["lon"]), values, bounds_error=False)((lat, lon))


def map_of(ax, year: int):
    to, d = Conic(-96.0, 38.0, 30.0, 46.0), o.load(year)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        most = 100 * np.nanmax(d["covered"], 0)
    ax.set_facecolor("#eaf1f6")
    x, y = to(d["lon"], d["lat"][:, None])
    shade = ax.contourf(x, y, most, np.arange(0, 91, 10), cmap=SHADE, zorder=1, antialiased=False)
    for ring in outlines("lakes"):
        ax.fill(*to(ring[:, 0], ring[:, 1]), color="#eaf1f6", alpha=0.6, lw=0, zorder=1.1)
    for what, color, width in (("states", "white", 0.35), ("land", "#5f5f66", 0.5)):
        ax.add_collection(LineCollection([np.column_stack(to(k[:, 0], k[:, 1])) for k in outlines(what)], colors=color, linewidths=width, zorder=1.3, alpha=0.8 if what == "states" else 1))
    k = shadow_axis(year)
    px, py = to(k.lon, k.lat)
    ax.plot(px, py, color="white", lw=2.2, zorder=2)
    ax.plot(px, py, color=AXIS, lw=1.2, zorder=2.1)
    for h in YEARS[year][2]:
        cx, cy = to(np.interp(h, k.hour, k.lon), np.interp(h, k.hour, k.lat))
        ax.plot(cx, cy, "o", ms=4.2, color=AXIS, mec="white", mew=1.0, zorder=2.6)
        ax.annotate(clock(h), (cx, cy), xytext=(5, 4) if year == 2023 else (-5, 4), ha="left" if year == 2023 else "right", textcoords="offset points", fontsize=7, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))  # fmt: skip
    for name in USED[year]:
        lat, lon = o.STATIONS[name]
        p, (shift, ha) = to(lon, lat), NAMES[name]
        ax.plot(*p, "v" if name == "WI937" else "^", ms=6.2, color=COLORS[name], mec="white", mew=0.7, zorder=4)
        ax.annotate(name, p, xytext=shift, textcoords="offset points", ha=ha, va="center", fontsize=7.5, weight="bold", zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))
    (x0, _), (x1, _), (_, y0), (_, y1) = to(-124.5, 38), to(-68.5, 38), to(-96, 20.5), to(-96, 53.0)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[], aspect="equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
    return shade


def scene_of(ax, year: int):
    h = YEARS[year][1]
    d = o.load(year)
    now = d["covered"][int(np.argmin(np.abs(d["hour"] - h)))]
    view = plots3d.GlobeView(34.2, -115.0, 75.0, range_km=3800.0, top_km=track.ALT_KM, width_km=2150.0, height_scale=8.0, look_down_deg=34.0, turn_deg=-14.0)
    plots3d.plot_globe(view, None, wall="back", ax=ax)
    for text in [t for t in ax.texts if t.get_text().isdigit() or t.get_text().endswith(" km")]:
        text.remove()
    for line in [k for k in ax.lines if k.get_marker() == "|" or k.get_zorder() in (1.5, 2.2)]:  # the path and the wall
        line.remove()
    along, right = np.linspace(-0.05, 1.05, 260) * view.range_km, np.linspace(-0.5, 0.5, 170) * view.width_km
    lat, lon = view.places(along, right[:, None])
    c = finer(year, now, lat, lon)
    x, y = view.xy(lat, lon, track.ALT_KM)
    shade = ax.contourf(x, y, 100 * c, np.linspace(20, 90, 29), cmap=SHADOW, zorder=3.0, antialiased=True)
    ax.contour(x, y, 100 * c, (40, 60, 80), colors="white", linewidths=(0.8, 0.9, 1.0), zorder=3.1)
    edge = np.r_[[(0, i) for i in range(along.size)], [(j, along.size - 1) for j in range(right.size)], [(right.size - 1, i) for i in range(along.size)][::-1], [(j, 0) for j in range(right.size)][::-1]]
    ax.plot(x[tuple(edge.T)], y[tuple(edge.T)], color="#8f8f98", lw=0.7, zorder=3.05)
    for j, i in ((0, 0), (0, -1), (-1, 0), (-1, -1)):  # posts that carry the sheet
        ax.plot(*zip(view.xy(lat[j, i], lon[j, i], 0.0), (x[j, i], y[j, i])), color="#8f8f98", lw=0.6, ls=(0, (2, 2)), zorder=1.6 if j == 0 else 3.0)
    ax.annotate("150 km\n(heights ×8)", (x[-1, 0], y[-1, 0]), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=8, annotation_clip=False)
    gx, gy = view.xy(lat, lon, 0.0)
    wide = 0.02 * np.ptp(np.r_[x.ravel(), gx.ravel()])
    ax.set(xlim=(min(x.min(), gx.min()) - wide, max(x.max(), gx.max()) + wide), ylim=(gy.min() - wide, max(y.max(), gy.max()) + wide))
    k = shadow_axis(year)
    s, across = view.plane.project(k.lat, k.lon)
    k = k[(s > -0.05 * view.range_km) & (s < 1.05 * view.range_km) & (np.abs(across) < 0.5 * view.width_km)]
    ax.plot(*view.xy(k.lat, k.lon, track.ALT_KM), color=AXIS, lw=1.6, zorder=3.4)
    top = np.interp(h, k.hour, k.lat), np.interp(h, k.hour, k.lon)
    ax.plot(*view.xy(*top, track.ALT_KM), "o", ms=7, color=AXIS, mec="white", mew=1.0, zorder=6)
    for name in USED[year]:
        place = o.STATIONS[name]
        foot, head = view.xy(*place, 0.0), view.xy(*place, track.ALT_KM)
        ax.plot(*zip(foot, head), color="white", lw=2.6, zorder=4.0)
        ax.plot(*zip(foot, head), color=COLORS[name], lw=1.3, zorder=4.1)
        ax.plot(*foot, "v" if name == "WI937" else "^", ms=7.5, color=COLORS[name], mec="white", mew=0.9, zorder=4.2)
        ax.plot(*head, "o", ms=5, color=COLORS[name], mec="white", mew=0.9, zorder=4.3)
        low = {"KR835": ((-7, 3), "right"), "WS833": ((-7, -7), "right")}.get(name, ((8, -2), "left"))
        ax.annotate(name, foot, xytext=low[0], textcoords="offset points", ha=low[1], va="center", fontsize=7.5, weight="bold", zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))
    ax.set_xlabel("")
    return shade


def series(ax, year: int) -> None:
    rows = []
    for name in USED[year]:
        h, c = o.at(year, *o.STATIONS[name])
        rows.append((np.nanmax(c), h[int(np.nanargmax(c))], name, h, 100 * c))
    for most, at, name, h, c in sorted(rows, reverse=True):
        ax.plot(h, c, color=COLORS[name], lw=1.7, label=f"{name}  {100 * most:.0f} % at {clock(at)}", ls=(0, (4, 1.3)) if name == "KR835" else "-")
        ax.plot(at, 100 * most, "v" if name == "WI937" else "^", ms=6, color=COLORS[name], mec="white", mew=0.8, zorder=4)
        print(year, name, f"{most:.3f}", clock(at))
    first = 14.5 if year == 2023 else 17.0
    ax.set(xlim=(first, first + 5.0), ylim=(0, 90), yticks=(0, 20, 40, 60, 80), xlabel=f"Universal time, {YEARS[year][0].split(',')[0]} (h)")
    ax.legend(loc="upper right", fontsize=7.5, handlelength=1.6, borderaxespad=0.0, labelspacing=0.35)


def maps() -> None:
    """Figure 1: the two maps."""
    fig, axes = plt.subplots(1, 2, figsize=(f.WIDTH_IN, 3.15), layout="constrained")
    for ax, letter, year in zip(axes, "ab", YEARS):
        shade = map_of(ax, year)
        ax.set_title(f"{letter}  {YEARS[year][0]}")
    fig.colorbar(shade, ax=axes, orientation="horizontal", label=r"Peak obscuration $\mathcal{O}^{\,p}_{193}$", format=lambda v, _: f"{v / 100:.1f}", shrink=0.62, pad=0.02, aspect=34).ax.tick_params(length=2)
    f.save(fig, "figure1")


def shadows() -> None:
    """Not in Figure 1: the shadow in three dimensions, and the part covered above each sounder."""
    fig = plt.figure(figsize=(10.4, 6.6), layout="constrained")
    scenes, below = fig.subfigures(2, 1, height_ratios=(3.6, 2.9))
    c, e = scenes.subplots(1, 2), below.subplots(1, 2, sharey=True)
    for i, year in enumerate(YEARS):
        shadow = scene_of(c[i], year)
        series(e[i], year)
        c[i].set_title(f"{'ab'[i]}  {YEARS[year][0].split(',')[0]}, {clock(YEARS[year][1])} UT", fontsize=10)
        e[i].set_title(f"{'cd'[i]}  Above each sounder at 150 km", fontsize=10)
    e[0].set_ylabel(r"Obscuration $\mathcal{O}_{193}$ (%)")
    scenes.colorbar(shadow, ax=c, label=r"Obscuration $\mathcal{O}_{193}$ now (%)", shrink=0.75, pad=0.01, aspect=24, ticks=(20, 40, 60, 80))
    f.save(fig, "shadow_3d")


def main(what: str = "maps") -> None:
    warnings.simplefilter("ignore")
    with f.page():
        {"maps": maps, "shadows": shadows}[what]()


if __name__ == "__main__":
    main(*sys.argv[1:])
