"""Skymaps and drifts of 8 April 2024 read back from the first pictures of them, while the files of the Digisondes are out of reach.

Skymaps (Figures 6 and S2): every echo is a diamond on a grid of 0.1 steps of the file, and its middle is never hidden by a neighbour. So the places are exact;
echoes at the same place count once, and those more than 6 steps (11 degrees) off the vertical are not in the pictures. The colour gives the Doppler line up to 10
lines (0.5 Hz); larger ones are cut there. The first pictures took a line for half of its frequency (see ``skymap.py``).
Drifts (Figure S3): the points of one picture give velocities and heights, the bands of another their errors.

python -m apep.paper.pictures <folder figures/ of the repository> <FigureS04.png of the first supplement>
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as nd

from .rsf import RESULTS
from .skymap import LINE, STEP

RIM = 5.0  # steps of the file, radius of the outermost dashed ring
PANELS = [(x, y) for y in (482.0, 1471.0, 2459.0, 3447.0) for x in (509.0, 1528.0, 2547.0, 3566.0)]  # about the middle of the 16 circles
PITCH = 6.87  # pixels in 0.1 steps, about
LINES = np.arange(-11, 12)


def colours() -> np.ndarray:
    return 255 * matplotlib.colormaps["Spectral"](np.clip((LINES * 50 / 2048 + 0.25) / 0.5, 0, 1))[:, :3]


def lattice(ink: np.ndarray, x: float, y: float) -> tuple[float, float, float]:
    """Middle of a circle and size of a step (pixels) from the middles of the diamonds that stand alone."""
    lab, n = nd.label(ink)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    alone = 1 + np.flatnonzero((size > 70) & (size < 1.25 * np.median(size[(size > 60) & (size < 130)])))
    r, c = np.array(nd.center_of_mass(ink, lab, alone)).T
    best = (-1.0,)
    for pitch in np.arange(PITCH - 0.06, PITCH + 0.061, 0.005):
        mean = [np.exp(2j * np.pi * v / pitch).mean() for v in (c - x, r - y)]
        if abs(mean[0]) + abs(mean[1]) > best[0]:
            best = abs(mean[0]) + abs(mean[1]), *(v + np.angle(m) * pitch / (2 * np.pi) for v, m in zip((x, y), mean)), pitch
    return *best[1:], best[0] / 2, len(alone)


def skymap(file: Path) -> tuple[pd.DataFrame, list]:
    a = np.asarray(Image.open(file).convert("RGB")).astype(float)
    key, out, grids = colours(), [], []
    for n, (x, y) in enumerate(PANELS):
        box = np.s_[int(y) - 430 : int(y) + 431, int(x) - 430 : int(x) + 431]
        part = a[box]
        x0, y0, pitch, clear, alone = lattice(np.ptp(part, axis=2) > 40, x - box[1].start, y - box[0].start)
        grids.append((x0 + box[1].start, y0 + box[0].start, pitch, clear, alone))
        i, j = (k.ravel() for k in np.meshgrid(np.arange(-60, 61), np.arange(-60, 61)))
        near = np.hypot(i, j) <= 60
        i, j = i[near], j[near]
        px, py = np.round(x0 + i * pitch).astype(int), np.round(y0 - j * pitch).astype(int)
        spots = np.stack([part[np.clip(py + dy, 0, 860), np.clip(px + dx, 0, 860)] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
        off = np.minimum.reduce([np.sqrt(((spots[:, :, None] - shade * key) ** 2).sum(3)) for shade in (1, 0.85, 0.7, 0.55, 0.4)])  # darker below a line of the grid
        line, fits = off.argmin(2), off.min(2) < 12
        label = (px - x0 > -385) & (px - x0 < 196) & (py - y0 > -402) & (py - y0 < -255)  # a white box over the dots leaves 28 % of their colour
        pale = np.sqrt(((spots[label][:, :, None] - (0.28 * key + 0.72 * 255)) ** 2).sum(3))
        line[label] = np.where(fits[label], line[label], pale.argmin(2))
        fits[label] |= (pale.min(2) < 5) & (np.ptp(spots[label], axis=2) > 14)
        for q in range(len(i)):
            if fits[q].sum() >= 5 or (fits[q, 4] and fits[q].sum() >= 3):
                out.append((n, i[q] / 10, j[q] / 10, LINES[np.bincount(line[q][fits[q]]).argmax()]))
    return pd.DataFrame(out, columns=["panel", "east", "north", "line"]), grids


POINTS = {  # of the first Figure S4: left end of the hours at 14 and pixels in an hour; rows of zero (for the height: of 200 km) and pixels in a unit
    "KR835": (308.0, 75.33, {"north": (244.0, 1.28), "east": (644.0, 0.94), "up": (1044.0, 5.95), "km": (1568.0, 0.994)}),
    "WS833": (1244.0, 75.25, {"north": (244.0, 1.105), "east": (644.0, 1.28), "up": (1044.0, 6.25), "km": (1568.0, 0.994)}),
}
BANDS = {  # of dvl_summary.png: column of midnight, rows of zero and pixels in a unit
    "KR835": (252.5, {"north": (558.2, 1.760), "east": (1124.8, 1.292), "up": (1691.5, 8.17)}),
    "WS833": (1859.5, {"north": (558.2, 1.515), "east": (1124.8, 1.757), "up": (1691.5, 8.57)}),
}
INK = {"north": "#d62728", "east": "#1f77b4", "up": "#2f4f4f", "km": "#17becf"}
HOUR = 1300.8 / 24  # pixels of BANDS
DISC = 9.0  # pixels, radius of a point
EDGE = 7.0  # pixels by which a band is wider than the errors, from the 49 errors of Kirtland in 20240408_dvl.png


def strength(a: np.ndarray, ink: str) -> np.ndarray:
    """How much of the ink lies on white at each point of the picture (1: all of it); 0 where the colour is another one."""
    away = 255 - 255 * np.array(matplotlib.colors.to_rgb(ink))
    s = ((255 - a) @ away) / (away @ away)
    rest = np.abs(255 - a - s[..., None] * away).max(2)
    return np.where((s > 0.05) & (rest < 22), s, 0)


def usual(a: np.ndarray, zero: float, unit: float, centre: int, at: np.ndarray) -> np.ndarray:
    """The dotted grey line: mean of 7 and 9 April, each smoothed with a running median of nine points."""
    part = a[centre - 170 : centre + 171]
    grey = (np.ptp(part, axis=2) < 6) & (part.max(2) > 150) & (part.max(2) < 225)
    grey[:, grey.sum(0) > 40] = False  # beside a vertical line
    first, last = int(at[0]) - 8, int(at[-1]) - 5  # the frame follows
    lab, n = nd.label(grey[:, first:last], np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    keep = [k for k in range(1, n + 1) if 6 <= size[k] <= 40]
    r, c = np.array(nd.center_of_mass(lab > 0, lab, keep)).T
    order = np.argsort(c)
    r, c = r[order], c[order] + first
    smooth = nd.median_filter(r, 5)
    ok = abs(r - smooth) < 25  # no letters or ticks
    return (zero - (centre - 170 + np.interp(at, c[ok], r[ok]))) / unit


def drifts(points: Path, bands: Path) -> pd.DataFrame:
    a, b = (np.asarray(Image.open(p).convert("RGB")).astype(float) for p in (points, bands))
    hours = np.arange(12.15 + 15 / 3600, 22.0, 0.2)
    y, x = np.mgrid[-12:13, -12:13]
    disc = np.where(np.hypot(x, y) <= DISC - 1, 1.0, np.where(np.hypot(x, y) <= DISC + 2.5, -0.9, 0))
    disc /= disc[disc > 0].sum()
    out = []
    for station, (x0, wide, rows) in POINTS.items():
        d = pd.DataFrame({"station": station, "time": pd.Timestamp("2024-04-08") + pd.to_timedelta(hours, "h").round("s")})
        left, zeros = BANDS[station]
        for name, (zero, unit) in rows.items():
            centre = {"north": 244, "east": 644, "up": 1044, "km": 1444}[name]
            s = np.clip(strength(a, INK[name]), 0, 0.6) / 0.6
            fit = nd.correlate(s, disc, mode="constant")
            values, sure = [], []
            for h in hours:
                c = x0 + wide * (h - 14)
                part = fit[centre - 172 : centre + 173, int(round(c)) - 2 : int(round(c)) + 3]
                r, q = np.unravel_index(part.argmax(), part.shape)
                near = np.clip(part, 0, None)[max(0, r - 2) : r + 3, q]
                r = (near * (np.arange(len(near)) + max(0, r - 2))).sum() / near.sum()
                values.append((zero - (centre - 172 + r)) / unit + 200 * (name == "km"))
                sure.append(part.max())
            d[name], d[f"{name}_fit"] = values, sure
            d[f"{name}_usual"] = usual(a, zero, unit, centre, x0 + wide * (hours - 14)) + 200 * (name == "km")
            if name in ("km", "up"):  # the band of the upward drift is as thin as its line: errors of about 1 m/s
                continue
            zero, unit = zeros[name]
            s, dark = strength(b, INK[name]), b.max(2) < 150
            off = []
            for h, v in zip(hours, values):
                c, r = int(round(left + HOUR * h)), int(round(zero - unit * v))
                ends = []
                for way in (-1, 1):
                    last, k = r, r
                    while k - last < 6 and last - k < 6 and 320 < k < 2496:
                        if s[k, c] > 0:
                            last = k
                        elif dark[k, c]:
                            last += way  # below a line
                        k += way
                    ends.append(last)
                off.append(max(0.0, (ends[1] - ends[0]) / 2 - EDGE) / unit)
            d[f"{name}_err"] = off
        out.append(d)
    return pd.concat(out, ignore_index=True)


def main(folder: str, points: str) -> None:
    for station in POINTS:
        d, grids = skymap(Path(folder, "2024_jgr", f"sky_stack_{station}.png"))
        print("  below the labels:", int(((d.north > 3.72) & (d.north < 5.86) & (d.east < 1.8)).sum()))
        d["time"] = pd.Timestamp("2024-04-08 17:09:13") + d.panel * pd.Timedelta("12min")
        d["doppler_hz"] = d.line * LINE
        d[["east", "north"]] *= STEP
        d[["time", "east", "north", "doppler_hz"]].to_csv(RESULTS / f"skymap_{station}_2024.csv", index=False, float_format="%.4f")
        print(station, len(d), "places with an echo; the grid fits the lone diamonds to", f"{min(g[3] for g in grids):.2f} of 1")
    d = drifts(Path(points), Path(folder, "2024", "dvl_summary.png"))
    print("poorest match of a point:", d.filter(like="_fit").min().min().round(2))
    d.drop(columns=[c for c in d if c.endswith("_fit")]).to_csv(RESULTS / "drift_2024.csv", index=False, float_format="%.2f")


if __name__ == "__main__":
    main(*sys.argv[1:3])
