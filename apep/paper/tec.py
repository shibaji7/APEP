"""The TEC maps and keograms of S. Mrak read back from their images, to one small file: the numbers behind Figures 4, 5, 8 and 9 of the manuscript.

Every colour is looked up in the colour bar beside its panel. Values are therefore only as fine as the colours: steps of about 2 TECu, 5 % and 0.5 TECu in
the maps and keograms of Delta TEC. Values beyond the ends of a bar are cut there. With the data themselves this step is not needed.

A keogram has one value for each cell (5 minutes, 74 or 40 km): the median of its points that belong to no line. The lines (obscuration) are traced.
A map is a stereographic projection around the equator and 85 degrees west; its place in the image was fitted to coasts and borders. It goes back to cells of 1 degree.

python -m apep.paper.tec <folder with the images>
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

FILE = Path(__file__).parent / "results" / "tec.npz"
KEOGRAMS = {  # image; frame: left, right, top, bottom; pixels of the first and last hour and of the lowest and highest tick; colour bar: column, top, bottom; its ends; colour of the lines
    "2023_change": ("2023_Delta_TEC_2by2", (193.5, 1668, 1188, 2106), (193.5, 1668.5), (2099.5, 1259.0), (1712, 1188, 2106), (-20, 20), "white"),
    "2023_relative": ("2023_Delta_TEC_2by2", (2094.5, 3569, 126, 1043), (2094.5, 3569.5), (1036.5, 197.0), (3613, 126, 1043), (-45, 45), "white"),
    "2023_spread": ("2023_Delta_TEC_2by2", (2098, 3597, 1193, 2125), (2097.5, 3597.5), (2118.5, 1265.5), (3642, 1193, 2125), (0, 10), "white"),
    "2023_short": ("2023_dTEC_keogram", (203.5, 1717, 99, 1040.5), (215.5, 1707), (1034, 172), (1763, 99, 1040), (-0.25, 0.25), "black"),
    "2023_mask": ("2023_dTEC_keogram", (195.5, 1709, 1247, 2187.5), (207.5, 1699), (2181, 1319.5), (1755, 1247, 2188), (-0.05, 0.05), "black"),
    "2024_change": ("2024_Delta_TEC", (190.5, 1666, 1533, 2450), (190.5, 1666.5), (2443.5, 1580.5), (1710, 1533, 2450), (-15, 15), "white"),
    "2024_relative": ("2024_Delta_TEC", (192.5, 1667, 2667, 3585), (192.5, 1667.5), (3578.5, 2715.0), (1711, 2667, 3585), (-45, 45), "white"),
    "2024_spread": ("2024_Delta_TEC", (194, 1693, 3803.5, 4735), (193.5, 1693.5), (4728.5, 3851.5), (1738, 3804, 4735), (0, 10), "white"),
    "2024_short": ("2024_dTEC_keogram", (209, 1817.5, 118, 1119.5), (221.5, 1807), (1112.5, 170.5), (1865, 118, 1120), (-0.25, 0.25), "black"),
    "2024_mask": ("2024_dTEC_keogram", (209, 1820, 1356, 2357), (221.5, 1809), (2349.5, 1408.5), (1868, 1356, 2357), (-0.05, 0.05), "black"),
}  # fmt: skip
START, HIGHEST, ROWS = {"2023": 14.0, "2024": 16.0}, {"2023": 3500.0, "2024": 6000.0}, {"2023": 17.84, "2024": 5.73}
MAPS = {  # image; frame; colour bar; its ends; projection: central longitude, its column and the row of the equator (inside the frame, 5 pixels in), pixels in 6.371 km across and up
    "2023_map": ("2023_Delta_TEC_2by2", (235, 1579, 144, 1088), (1618, 146, 1086), (-20, 20), (-85.0, 667.98, 793.42, 0.6506, 0.6455)),
    "2024_map": ("2024_Delta_TEC", (175, 1673, 137, 1428), (1725, 139, 1426), (-15, 15), (-85.09, 745.56, 1046.19, 0.7217, 0.7183)),
}
BLANK = np.array([128.0, 128.0, 128.0])


def look_up(rgb: np.ndarray, bar: np.ndarray, ends: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Value of every point, and how far its colour is from the nearest one of the bar (`BLANK` counts as a colour without value)."""
    keys, first = np.unique(np.round(bar), axis=0, return_index=True)
    height = np.array([np.flatnonzero((np.round(bar) == k).all(1)).mean() for k in keys])  # middle of each step of the bar
    value = np.r_[ends[1] + (height + 0.5) / len(bar) * (ends[0] - ends[1]), np.nan]
    keys = np.vstack([keys, BLANK])
    seen, back = np.unique(rgb.reshape(-1, 3), axis=0, return_inverse=True)
    near, off = np.empty(len(seen), int), np.empty(len(seen))
    for i in range(0, len(seen), 4000):
        d = np.sqrt(((seen[i : i + 4000, None] - keys[None]) ** 2).sum(2))
        near[i : i + 4000], off[i : i + 4000] = d.argmin(1), d.min(1)
    return value[near][back].reshape(rgb.shape[:2]), off[back].reshape(rgb.shape[:2])


def cells(value: np.ndarray, good: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int, float]:
    """One value for each cell between the edges x and y, how many were hidden below a line, and the usual part of a cell that agrees with its value."""
    out, hidden, agree = np.full((len(y) - 1, len(x) - 1), np.nan), 0, []
    known, fine = np.zeros(out.shape, bool), 0.02 * np.nanmax(np.abs(value))
    for j in range(len(y) - 1):
        for i in range(len(x) - 1):
            box = np.s_[max(0, int(np.ceil(y[j] + 0.7))) : int(y[j + 1] - 0.7) + 1, max(0, int(np.ceil(x[i] + 0.7))) : int(x[i + 1] - 0.7) + 1]
            v = value[box][good[box]]
            if v.size >= 4:
                known[j, i] = True
                if np.isnan(v).mean() < 0.5:
                    v = v[np.isfinite(v)]
                    out[j, i] = np.median(v)
                    agree.append((np.abs(v - out[j, i]) < fine).mean())
    if not known.all():  # from the nearest cell in time and distance
        hidden = int((~known).sum())
        out = out[tuple(nd.distance_transform_edt(~known, return_distances=False, return_indices=True))]
    return out, hidden, float(np.mean(agree))


def trace(line: np.ndarray, hours, km) -> list[np.ndarray]:
    """Middle of every line, as (hour, distance); a closed one goes up on its left side and down on its right."""
    lab, n = nd.label(line, np.ones((3, 3)))
    out = []
    for k, box in enumerate(nd.find_objects(lab), 1):
        if box[0].stop - box[0].start < 60:
            continue
        part, runs = lab[box] == k, []
        for r, row in enumerate(part):
            edge = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
            runs.append([(a + b - 1) / 2 for a, b in zip(edge[::2], edge[1::2])])
        two = [r for r, v in enumerate(runs) if len(v) == 2]
        if len(two) > 0.5 * len(runs):  # closed
            pts = [(runs[r][0], r) for r in two[::-1]] + [(runs[r][1], r) for r in two] + [(runs[two[-1]][0], two[-1])]
        else:
            pts = [(np.mean(v), r) for r, v in enumerate(runs) if v][::-1]
        p = np.array(pts, float) + (box[1].start, box[0].start)
        out.append(np.column_stack([hours(p[:, 0]), km(p[:, 1])])[:: max(1, len(p) // 150)])
    return out


def keogram(folder: Path, name: str) -> dict:
    image, (left, right, top, low), (h0, h6), (k0, k1), (column, b0, b1), ends, ink = KEOGRAMS[name]
    a = np.asarray(Image.open(folder / f"{image}.png").convert("RGB")).astype(float)
    x0, y0 = int(left) + 2, int(top) + 2
    inside = a[y0 : int(low) - 1, x0 : int(right) - 1]
    value, off = look_up(inside, a[int(b0) + 3 : int(b1) - 3, column], ends)
    line = inside.min(2) > 200 if ink == "white" else inside.max(2) < 70
    good = (off < 25) & ~nd.binary_dilation(line, iterations=2 if ink == "white" else 3)
    year = name[:4]
    hours = lambda x: START[year] + 6 * (x + x0 - h0) / (h6 - h0)  # noqa: E731
    km = lambda y: HIGHEST[year] * (y + y0 - k0) / (k1 - k0)  # noqa: E731
    wide = (h6 - h0) / 72
    x = (left if ink == "white" else h0 - wide / 2) + wide * np.arange(73 if ink == "white" else 74)
    n = round((low - top) / (ROWS[year] * (k0 - k1) / (2099.5 - 1259.0 if year == "2023" else 2443.5 - 1580.5)))
    y = np.linspace(low, top, n + 1)
    grid, hidden, agree = cells(value[::-1], good[::-1], x - x0, (y0 + inside.shape[0] - 1) - y)
    lines = trace(line, hours, km)
    print(f"{name}: {grid.shape[1]} times, {grid.shape[0]} distances of {np.ptp(km(y - y0)) / n:.1f} km; {hidden} cells below lines, {np.isnan(grid).sum()} without data; {100 * agree:.0f} % of a cell alike; {len(lines)} lines; {np.nanmin(grid):.3g} to {np.nanmax(grid):.3g}")
    return {f"{name}_value": grid, f"{name}_hour": hours(x - x0), f"{name}_km": km(y - y0), f"{name}_lines": np.vstack([np.column_stack([np.full(len(p), i), p]) for i, p in enumerate(lines)])}


def place(lon, lat, view):
    """Column and row in the image of a place."""
    lon0, x0, y0, sx, sy = view
    lam, phi = np.radians(np.asarray(lon, float) - lon0), np.radians(np.asarray(lat, float))
    k = 2 / (1 + np.cos(phi) * np.cos(lam))
    return x0 + 1000 * sx * k * np.cos(phi) * np.sin(lam), y0 - 1000 * sy * k * np.sin(phi)


def back(x, y, view):
    lon0, x0, y0, sx, sy = view
    u, v = (np.asarray(x) - x0) / (1000 * sx), (y0 - np.asarray(y)) / (1000 * sy)
    r = np.hypot(u, v)
    c = 2 * np.arctan(r / 2)
    return lon0 + np.degrees(np.arctan2(u * np.sin(c), r * np.cos(c))), np.degrees(np.arcsin(v * np.sin(c) / r))


def map_of(folder: Path, name: str) -> dict:
    image, (x0, x1, y0, y1), (column, b0, b1), ends, view = MAPS[name]
    a = np.asarray(Image.open(folder / f"{image}.png").convert("RGB")).astype(float)
    inside = a[y0 + 5 : y1 - 5, x0 + 5 : x1 - 5]
    value, off = look_up(inside, a[b0 + 4 : b1 - 4, column], ends)
    good = off < 12
    h, w = value.shape
    best = None
    spots = np.linspace(-0.3, 0.3, 5)
    for shift in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):  # middle of the cells
        lon, lat = np.arange(-175, 5) + shift[0], np.arange(-20, 80) + shift[1]
        px, py = place((lon[:, None] + spots)[None, :, None, :], (lat[:, None] + spots)[:, None, :, None], view)
        i, j = np.round(py).astype(int), np.round(px).astype(int)
        inn = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        i, j = np.clip(i, 0, h - 1), np.clip(j, 0, w - 1)
        v = np.where(inn & good[i, j], value[i, j], np.inf).reshape(len(lat), len(lon), -1)  # inf: no colour of the bar, as on a line
        seen = np.isfinite(v).sum(2)
        empty = np.isnan(v).sum(2)
        mid = np.nanmedian(np.where(np.isinf(v), np.nan, v), axis=2)
        mid[(seen < 3) | (empty > seen)] = np.nan
        alike = (np.abs(np.where(np.isfinite(v), v, np.nan) - mid[..., None]) < 0.02 * np.ptp(ends)).sum() / seen[np.isfinite(mid)].sum()
        if best is None or alike > best[0]:
            best = alike, shift, lon, lat, mid
    alike, shift, lon, lat, mid = best
    r, g, b = inside.transpose(2, 0, 1)
    used = (r > 150) & (g < 40) & (b > 150)  # the magenta part of the path
    i, j = np.nonzero(used)
    along = np.array([[c, np.mean(i[j == c])] for c in np.unique(j)])
    plon, plat = back(along[:, 0], along[:, 1], view)
    print(f"{name}: cells centred at {shift}, {100 * alike:.0f} % of a cell alike, {np.isfinite(mid).sum()} cells; path used from {plat[0]:.1f}, {plon[0]:.1f} to {plat[-1]:.1f}, {plon[-1]:.1f}")
    return {f"{name}_lon": lon, f"{name}_lat": lat, f"{name}_value": mid, f"{name}_path": np.column_stack([plon, plat])}


def main(folder: str) -> None:
    out = {}
    for name in KEOGRAMS:
        out |= keogram(Path(folder), name)
    for name in MAPS:
        out |= map_of(Path(folder), name)
    np.savez_compressed(FILE, **out)


if __name__ == "__main__":
    np.seterr(all="ignore")
    import warnings

    warnings.simplefilter("ignore")
    main(sys.argv[1])
