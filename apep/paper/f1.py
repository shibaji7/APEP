"""How close foF1 came to foF2 during both eclipses (Section 4.2, G-condition), as scaled by the Digisondes: from 15 minutes before to 2 hours after the peak.

python -m apep.paper.f1 <main checkout> <folder with KAFB_Extracted and WSMR_Extracted> <folder with WSMR_DPS4D_2024_04_07 and so on>      (needs pynasonde)
"""

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import obscuration, scaled

DAY = {2023: pd.Timestamp("2023-10-14"), 2024: pd.Timestamp("2024-04-08")}


def read(file: str) -> pd.DataFrame:
    scaled.WANTED = ["foF1", "foF2"]
    return scaled.values(file)


def main(checkout: str, october: str, april: str) -> None:
    for year, day in DAY.items():
        for name in scaled.STATIONS:
            if year == 2023:
                files = scaled.files(name, checkout, october)
            elif name == "WS833":
                files = [str(f) for f in Path(april).glob("WSMR_DPS4D_2024_04_08/WS833_*.SAO")]
            else:
                files = glob.glob(f"{checkout}/data/2024/{name}_*_SAO.XML")
            with ProcessPoolExecutor(8) as pool:
                d = pd.concat([x for x in pool.map(read, files, chunksize=4) if len(x)]).dropna(subset="time").drop_duplicates("time")
            hour, covered = obscuration.nearest(year, *obscuration.STATIONS[name])
            after = (d.time - day) / pd.Timedelta("1h") - hour[np.nanargmax(covered)]
            d = d[after.between(-0.25, 2)]
            ratio = (d.foF1 / d.foF2).dropna()
            print(year, name, f"largest foF1/foF2 {ratio.max():.2f}, median {ratio.median():.2f};", len(d), "soundings, foF2 in", d.foF2.notna().sum(), "foF1 in", d.foF1.notna().sum(), "; smallest foF2", d.foF2.min())


if __name__ == "__main__":
    main(*sys.argv[1:4])
