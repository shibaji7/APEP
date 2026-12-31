"""Part of the Sun covered at 150 km and 19.3 nm in both eclipses, from the pyEclipse masks, to one small file.

python -m apep.paper.obscuration <folder data of the main checkout>
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FILE = Path(__file__).parent / "results" / "obscuration.npz"
BOX = {"glat": slice(0, 75), "glon": slice(-170, -40)}
CASES = {2023: (dt.datetime(2023, 10, 14, 14), 72, "of", "_150km_193_1.nc"), 2024: (dt.datetime(2024, 4, 8, 15), 82, "193", "_150km_alleof.nc")}
STATIONS = {"AL945": (45.07, -83.56), "AU930": (30.40, -97.70), "BC840": (40.00, -105.30), "KR835": (35.00, -106.53), "WS833": (33.72, -106.74), "WI937": (37.8815, -75.4374)}
"""Table 1 of the manuscript, and the Wallops VIPIR as in its text."""


def load(year: int) -> dict:
    kept = np.load(FILE)
    return {k: kept[f"{k}_{year}"] for k in ("lat", "lon", "hour", "covered")}


def at(year: int, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Hours of Universal Time and the covered part at a place, linear between the points of the mask (1 degree)."""
    d = load(year)
    i, j = np.searchsorted(d["lat"], lat) - 1, np.searchsorted(d["lon"], lon) - 1
    u, v = lat - d["lat"][i], lon - d["lon"][j]
    c = d["covered"]
    return d["hour"], (1 - u) * ((1 - v) * c[:, i, j] + v * c[:, i, j + 1]) + u * ((1 - v) * c[:, i + 1, j] + v * c[:, i + 1, j + 1])


def nearest(year: int, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """The same at the nearest point of the mask, as in Tables 2 and 3 of the manuscript."""
    d = load(year)
    return d["hour"], d["covered"][:, np.argmin(abs(d["lat"] - lat)), np.argmin(abs(d["lon"] - lon))]


def main(folder: str) -> None:
    out = {}
    for year, (first, count, name, end) in CASES.items():
        stack = []
        for k in range(count):
            when = first + dt.timedelta(minutes=5 * k)
            with xr.open_dataset(Path(folder) / str(year) / "mask" / f"{when:%Y%m%d%H%M%S}{end}") as d:
                d = d.sel(BOX)
                stack.append(np.where(d["sza"].values > 90, np.nan, 1.0 - d[name].values).astype(np.float32))
                lat, lon = d.glat.values.astype(float), d.glon.values.astype(float)
        hour = first.hour + np.arange(count) / 12
        out |= {f"lat_{year}": lat, f"lon_{year}": lon, f"hour_{year}": hour, f"covered_{year}": np.array(stack)}
    np.savez_compressed(FILE, **out)
    for year in CASES:
        for n, place in STATIONS.items():
            h, c = at(year, *place)
            k = int(np.nanargmax(c))
            print(year, n, f"largest {c[k]:.3f} at {int(h[k]):02d}:{round(60 * (h[k] % 1)):02d}")


if __name__ == "__main__":
    main(sys.argv[1])
