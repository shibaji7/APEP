"""Echoes of the Digisondes' skymaps (SKY files) of one day, to one table: from where they come and their Doppler shift.

python -m apep.paper.skymap <station> <folder with the SKY files of the day> <first hour> <last hour>

The files give positions in steps of which 20 are the largest zenith angle (40 degrees, in the header), first to the west, then to the
north, and the Doppler shift in lines of one over the 20.48 s of a measurement. No description of the format says so: it follows from the
drifts that the Digisondes compute from the same echoes (DVL files); see ``check``.

python -m apep.paper.skymap check <folder with KAFB_Extracted and WSMR_Extracted>
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .rsf import RESULTS

LINE = 1 / 20.48  # Hz
STEP = np.sin(np.radians(40)) / 20  # sine of the zenith angle
LIGHT = 299.792458  # m/s times MHz over Hz


def numbers(line: str, count: int) -> list[float]:
    return [float(line[3 + 5 * k : 8 + 5 * k]) for k in range(count)]


def read(file: Path) -> pd.DataFrame:
    """One row for each echo. An echo list is written in groups of at most 26, five lines each: west, north, amplitude, Doppler, misfit."""
    lines, rows, i = file.read_text().splitlines(), [], 0
    while i < len(lines):
        head = lines[i].split()
        i += 1
        if len(head) != 11:  # the header of a block; those of the frequencies and heights have 11 numbers
            continue
        mhz, km, left, mode = float(head[2]), float(head[3]), int(head[7]), int(head[10])
        while left > 0:
            n = min(left, 26)
            rows += [(mhz, km, mode, *x) for x in zip(*(numbers(lines[i + k], n) for k in range(5)))]
            i, left = i + 5, left - n
    d = pd.DataFrame(rows, columns=["mhz", "km", "mode", "west", "north", "db", "line", "misfit"])
    return pd.DataFrame({"mhz": d.mhz, "km": d.km, "mode": d["mode"], "east": -d.west * STEP, "north": d.north * STEP, "db": d.db, "doppler_hz": d.line * LINE})


def when(file: Path) -> pd.Timestamp:
    return pd.to_datetime(re.search(r"_(\d{13})", file.name)[1], format="%Y%j%H%M%S")


def one_day(station: str, folder: str, first: float, last: float) -> None:
    files = {when(p): p for p in Path(folder).glob(f"{station}_*.SKY")}
    files = {t: files[t] for t in sorted(files) if first <= t.hour + t.minute / 60 <= last}
    d = pd.concat([read(p).assign(time=t) for t, p in files.items()])
    year = d.time.iloc[0].year
    d.to_csv(RESULTS / f"skymap_{station}_{year}.csv", index=False, float_format="%.4f")
    print(station, len(files), "skymaps", len(d), "echoes;", len(files) - d.time.nunique(), "without echoes")


def slopes(job: tuple) -> tuple[float, float, float] | None:
    """Drift north, east and up (m/s) that fits the Doppler shifts of one file best, from the frequencies and heights the DVL file names."""
    file, low, high, bottom, top = job
    d = read(file)
    d = d[d.km.between(low - 3, high + 3) & d.mhz.between(bottom - 0.01, top + 0.01)]
    if len(d) < 200:
        return None
    speed = -d.doppler_hz.to_numpy() * LIGHT / (2 * d.mhz.to_numpy())
    sides, weight = np.c_[d.north, d.east, np.sqrt(1 - d.north**2 - d.east**2)], np.ones(len(d))
    for _ in range(15):
        fit = np.linalg.lstsq(sides * weight[:, None], speed * weight, rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(abs(speed - sides @ fit), 1.0))
    return tuple(fit)


def check(folder: str) -> None:
    """Drift from the echoes, with the units above, against that of the DVL files on the days of October 2023 (below 5 MHz)."""
    from concurrent.futures import ProcessPoolExecutor

    from .drift import FILE, FOLDER

    v = pd.read_csv(FILE, parse_dates=["time"])
    v = v[(v.north_err < 12) & (v.east_err < 12) & (v.up_err < 1) & (v.to_mhz < 5) & (np.hypot(v.north, v.east) > 25)]
    jobs = [(Path(folder, FOLDER[r.station], f"{r.time:%Y-%m-%d}", f"{r.station}_{r.time:%Y%j%H%M%S}.SKY"), r.low, r.high, r.from_mhz, r.to_mhz) for r in v.itertuples()]
    with ProcessPoolExecutor(8) as pool:
        fits = list(pool.map(slopes, jobs, chunksize=8))
    ok = np.array([x is not None for x in fits])
    ours = np.array([x for x in fits if x is not None])
    for k, name in enumerate(("north", "east", "up")):
        theirs = v[name].to_numpy()[ok]
        ratio = np.sqrt((ours[:, k] ** 2).sum() / (theirs**2).sum())
        print(f"{name}: {ok.sum()} files, correlation {np.corrcoef(ours[:, k], theirs)[0, 1]:+.2f}, size {ratio:.2f} of the DVL drift, half of them within {np.median(abs(ours[:, k] - theirs)):.1f} m/s")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        one_day(*sys.argv[1:3], *map(float, sys.argv[3:5]))
