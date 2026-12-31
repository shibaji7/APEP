"""Skymaps of a Digisonde through an eclipse: from where the echoes come and their Doppler shift. Figure 6 (White Sands) and S2 (Kirtland).

python -m apep.paper.figure6 <station> <year> <name of the figure>        (after apep.paper.skymap and apep.paper.obscuration)

One circle for each skymap, every 12 minutes. The distance from its centre is the zenith angle, north is up and east is right. The grey
of the circle is the obscuration, as in Figure 2.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import obscuration
from . import style as f
from .figure2 import FULL, SHADE, TOWN
from .rsf import RESULTS

SHIFT = LinearSegmentedColormap.from_list("shift", ["#a63603", "#f47230", "#f7b48f", "#fffdf7", "#9cc6f5", "#257de0", "#0b3c86"])
MOST = 1.0  # Hz, end of the colours
EDGE, RINGS = 15, (5, 10)  # degrees of zenith angle


def zenith(time: pd.Timestamp, lat: float, lon: float) -> float:
    """Zenith angle of the Sun in degrees, good to 0.1 (Astronomical Almanac, low precision)."""
    n = (time - pd.Timestamp("2000-01-01 12:00")) / pd.Timedelta("1D")
    mean, around = np.radians((280.460 + 0.9856474 * n) % 360), np.radians((357.528 + 0.9856003 * n) % 360)
    along, tilt = mean + np.radians(1.915 * np.sin(around) + 0.020 * np.sin(2 * around)), np.radians(23.439 - 4e-7 * n)
    up, across = np.arcsin(np.sin(tilt) * np.sin(along)), np.arctan2(np.cos(tilt) * np.sin(along), np.cos(along))
    hour = np.radians(((18.697374558 + 24.06570982441908 * n) % 24) * 15 + lon) - across
    return float(np.degrees(np.arccos(np.sin(np.radians(lat)) * np.sin(up) + np.cos(np.radians(lat)) * np.cos(up) * np.cos(hour))))


def main(station: str, year: str, name: str) -> None:
    d = pd.read_csv(RESULTS / f"skymap_{station}_{year}.csv", parse_dates=["time"])
    times = sorted(d.time.unique())[:16]
    off = np.degrees(np.arcsin(np.hypot(d.east, d.north)))
    scale = off / np.degrees(np.hypot(d.east, d.north)).clip(lower=1e-9)
    d = d.assign(off=off, x=np.degrees(d.east) * scale, y=np.degrees(d.north) * scale)
    place = obscuration.STATIONS[station]
    hour, covered = obscuration.nearest(int(year), *place)
    turn = np.linspace(0, 2 * np.pi, 200)
    with f.page():
        fig, axes = plt.subplots(4, 4, figsize=(f.WIDTH_IN, 7.35))
        fig.subplots_adjust(0.005, 0.075, 0.995, 0.935, 0.06, 0.24)
        for k, (ax, t) in enumerate(zip(axes.flat, times)):
            e = d[d.time == t].sample(frac=1, random_state=1)  # in no order of height or frequency
            now = float(np.interp(t.hour + t.minute / 60 + t.second / 3600, hour, covered))
            ax.set(xlim=(-EDGE * 1.02, EDGE * 1.02), ylim=(-EDGE * 1.02, EDGE * 1.02), aspect="equal")
            ax.axis("off")
            rim = ax.fill(EDGE * np.cos(turn), EDGE * np.sin(turn), fc=SHADE(now / FULL), ec=f.SOFT, lw=0.7, zorder=0)[0]
            for r in RINGS:
                ax.plot(r * np.cos(turn), r * np.sin(turn), color=f.SOFT, lw=0.45, ls=(0, (3, 2)), zorder=1)
            ax.plot((-EDGE, EDGE), (0, 0), (0, 0), (-EDGE, EDGE), color=f.SOFT, lw=0.35, zorder=1)
            dots = ax.scatter(e.x, e.y, s=2.6, c=e.doppler_hz, cmap=SHIFT, vmin=-MOST, vmax=MOST, lw=0.12, ec="#4a4a4a", zorder=2, rasterized=True)
            dots.set_clip_path(rim)
            ax.set_title(f"{'abcdefghijklmnop'[k]}  {t:%H:%M}", fontsize=9, pad=12, x=0.0)
            ax.text(0.0, 1.01, r"$\mathcal{O}_{193}$ = " + f"{now:.2f}", transform=ax.transAxes, fontsize=7.5, color=f.INK, va="bottom")
            ax.text(1.0, 1.01, rf"$\chi$ = {zenith(t, *place):.0f}°", transform=ax.transAxes, fontsize=7.5, color=f.INK, va="bottom", ha="right")
            lost = (e.off > EDGE).mean()
            print(f"{t:%H:%M:%S} {len(e):5d} echoes, {100 * lost:.1f} % outside the circle; median {np.median(e.x):+.1f} east {np.median(e.y):+.1f} north, {np.median(e.doppler_hz):+.2f} Hz")
            if k == 0:
                box = dict(fc="white", ec="none", pad=0.6, alpha=0.85)
                side = min(np.radians((-45, -135, 135, 45)), key=lambda a: sum((np.hypot(e.x - r * np.cos(a), e.y - r * np.sin(a)) < 1.6).sum() for r in RINGS))  # where the words hide the fewest echoes
                for x, y, word in (*((r * np.cos(side), r * np.sin(side), f"{r}°") for r in RINGS), (0, EDGE * 0.9, "N"), (EDGE * 0.9, 0, "E")):
                    ax.text(x, y, word, fontsize=7.2, ha="center", va="center", bbox=box, zorder=3)
        for ax in axes.flat[len(times):]:
            ax.axis("off")
        fig.text(0.005, 0.992, f"{TOWN[station]}, {station}", fontsize=9, va="top")
        fig.text(0.995, 0.992, f"{times[0]:%-d %B %Y}, Universal Time", fontsize=8, va="top", ha="right")
        for x, colours, limits, ticks, label in ((0.10, SHIFT, (-MOST, MOST), (-1, -0.5, 0, 0.5, 1), "Doppler shift (Hz)"), (0.60, SHADE, (0, FULL), (0, 0.2, 0.4, 0.6), r"obscuration $\mathcal{O}_{193}$")):
            bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(*limits), colours), cax=fig.add_axes((x, 0.045, 0.30, 0.011)), orientation="horizontal", ticks=ticks, extend="both" if limits[0] < 0 else "neither")
            bar.outline.set(lw=0.4, ec=f.SOFT)
            bar.ax.grid(False)
            bar.ax.tick_params(length=2, pad=1.5)
            bar.ax.set_title(label, fontsize=8, loc="center", pad=3)
        f.save(fig, name)


if __name__ == "__main__":
    main(*sys.argv[1:4])
