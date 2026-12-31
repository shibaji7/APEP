"""Two checks of the Wallops VIPIR with raw soundings: python -m apep.paper.checks <folder per_file> <raw sounding *.RIQ> ...

Antennas: noise (median above 650 km, median of all frequencies) and strength of the echoes over 25 dB at each antenna, against the mean of the
seven without the one 50 m to the south. Height: an echo that went up and down twice must come from twice the height. If the instrument
adds a delay D to every height, 2 x first - second = D. Every pair at one frequency counts whose second echo is 6 dB weaker.

``results/checks_antennas.csv``, ``checks_double.csv``; ``checks_north.csv``: north angles at 20:00 UT from the file of pynasonde, with all antennas.
(needs pynasonde and pyarrow: environment apep)
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .directions import HERE, S50, sounding
from .fti import OFFSET

NAMES = ("N 50", "E 50", "S 50", "W 50", "N 8", "E 8", "S 8", "W 8")
WHERE = {"antennas": HERE / "checks_antennas.csv", "double": HERE / "checks_double.csv", "north": HERE / "checks_north.csv"}


def when(file: str) -> str:
    return str(pd.to_datetime(Path(file).stem.split("_")[1][:11], format="%Y%j%H%M"))[:16]


def both(file: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    signal, mhz, height = sounding(file)
    size, raw = np.abs(signal), height + OFFSET  # heights as in the files
    level = 20 * np.log10(np.median(size[:, height > 650], axis=1))
    rest = np.delete(size, S50, 2).mean(-1)
    db = 20 * np.log10(rest / np.median(rest[:, height > 650], axis=1)[:, None])
    peak = db > 18
    peak[:, 1:-1] &= (rest[:, 1:-1] >= rest[:, :-2]) & (rest[:, 1:-1] >= rest[:, 2:])
    peak[:, [0, -1]] = False
    echo = 20 * np.log10(size[peak & (db > 25) & (height > 85) & (height < 500)])
    against = lambda x: np.median(x - np.delete(x, S50, 1).mean(1)[:, None], axis=0)  # noqa: E731
    antennas = pd.DataFrame({"ut": when(file), "antenna": NAMES, "noise_db": against(level), "echo_db": against(echo)})
    pairs = []
    for i, f in enumerate(mhz):
        at = np.flatnonzero(peak[i])
        for a in at[(raw[at] > 95) & (raw[at] < 450)]:
            b = at[(abs(2 * raw[a] - raw[at] - 15) < 45) & (db[i, at] < db[i, a] - 6)]
            pairs += [(when(file), f, raw[a], raw[k]) for k in b]
    return antennas, pd.DataFrame(pairs, columns=["ut", "mhz", "first_km", "second_km"])


def main(folder: str, *files: str) -> None:
    with ProcessPoolExecutor(len(files)) as pool:
        antennas, double = zip(*pool.map(both, files))
    d = pd.read_parquet(next(Path(folder).glob("*_2024099_2000*_echoes.parquet")), columns=["frequency_khz", "height_km", "yl_km", "snr_db", "filter_mask", "mode"])
    d = d[d.filter_mask.astype(bool) & (d["mode"] == "O") & (d.snr_db >= 15)]
    north = pd.DataFrame({"mhz": d.frequency_khz / 1e3, "km": d.height_km - OFFSET, "north": np.degrees(np.arcsin(np.clip(d.yl_km / d.height_km, -1, 1)))})
    for name, table in (("antennas", pd.concat(antennas)), ("double", pd.concat(double)), ("north", north)):
        table.to_csv(WHERE[name], index=False, float_format="%.3f")
    print(pd.concat(antennas).pivot(index="antenna", columns="ut").round(1).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
