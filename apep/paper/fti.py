"""O-mode echoes of the Wallops VIPIR on 8 April 2024 by time and height, for each band of frequencies of Figure 7, to one small file.

python -m apep.paper.fti <folder with *_echoes.parquet>      (needs pyarrow: environment apep)

One sounding every minute from 16 to 22 UT. The strength of a cell is the power over the noise, averaged over all frequencies of the band;
a frequency without an echo there counts as nothing. Soundings with less than a quarter of the usual number of echoes are broken and left out.

The heights in the files are 88 microseconds (the first gate) times c/2 and count the delay of the instrument as height. An echo that went
up and down twice must come from twice the height. It does if OFFSET is taken off: 16.6 km, from 732 double echoes of three soundings that
are at hand as raw files (19.4, 16.6 and 16.3 km one by one).
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path(__file__).parent / "results" / "fti_2024.npz"
BANDS = ((1.5, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12))  # MHz; the sounder starts at 1.5
OFFSET = 16.6  # km
CELL = 3.0  # km, two gates
WANTED = ["time", "frequency_khz", "height_km", "snr_db", "mode"]


def main(folder: str) -> None:
    files = sorted(Path(folder).glob("*_echoes.parquet"))
    with ThreadPoolExecutor(8) as pool:
        d = pd.concat(pool.map(lambda p: pd.read_parquet(p, columns=WANTED), files))
    minute = ((d.time - pd.Timestamp("2024-04-08 16:00")) / pd.Timedelta("1min")).round().astype(int).to_numpy()
    count = np.bincount(minute)
    whole = np.where(count >= np.median(count) / 4)[0]
    mhz, cell = d.frequency_khz.to_numpy() / 1000, ((d.height_km.to_numpy() - 60.45) // CELL).astype(int)  # gates at 61.2, 62.7, ...
    power, is_o = 10 ** (d.snr_db.to_numpy() / 10), (d["mode"] == "O").to_numpy()
    out = np.full((len(BANDS), minute.max() + 1, cell.max() + 1), np.nan, np.float32)
    for k, (low, high) in enumerate(BANDS):
        band = (mhz >= low) & (mhz < high)
        out[k, whole] = 0  # the others stay without a value
        np.add.at(out[k], (minute[band & is_o], cell[band & is_o]), power[band & is_o] / len(np.unique(mhz[band])))
    top = pd.Series(mhz[is_o]).groupby(minute[is_o]).quantile(0.995)  # highest frequency that still comes back, without stray echoes
    np.savez_compressed(FILE, power=out, hour=16 + np.arange(out.shape[1]) / 60, height=60.45 + CELL * (np.arange(out.shape[2]) + 0.5) - OFFSET, top=top.reindex(range(out.shape[1])).to_numpy())
    print(FILE, len(files), "soundings", len(files) - len(whole), "of them broken,", is_o.sum(), "O-mode echoes of", len(d))


if __name__ == "__main__":
    main(sys.argv[1])
