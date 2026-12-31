"""Plasma drift above Kirtland and White Sands, from the DVL files of the Digisondes, to one small table for each year.

python -m apep.paper.drift <folder with KAFB_Extracted and WSMR_Extracted>
python -m apep.paper.drift <folder with SKYWAVE_DPS4D_2024_04_07 and so on> 2024

One line for each file: velocity to magnetic north, to magnetic east and upward with their errors (m/s), the heights between which the
sounder took the echoes (km), and their frequencies (MHz).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .rsf import RESULTS

FILE = RESULTS / "drift_2023.csv"
FOLDER = {"KR835": "KAFB_Extracted", "WS833": "WSMR_Extracted"}
DAYS = {2023: [f"2023-10-{day:02d}" for day in range(7, 22)], 2024: [f"2024_04_{day:02d}" for day in (7, 8, 9)]}
WHERE = {2023: lambda station, day: Path(FOLDER[station], day), 2024: lambda station, day: Path({"KR835": "SKYWAVE", "WS833": "WSMR"}[station] + f"_DPS4D_{day}")}
PLACES = {"north": 9, "north_err": 10, "east": 11, "east_err": 12, "up": 17, "up_err": 18, "low": 20, "high": 21, "from_mhz": 22, "to_mhz": 23}


def main(folder: str, year: int = 2023) -> None:
    rows = []
    for station in FOLDER:
        for day in DAYS[year]:
            for file in sorted(Path(folder, WHERE[year](station, day)).glob(f"{station}_*.DVL")):
                x = file.read_text().split()
                if len(x) != 24 or x[3] != station or x[19] != "Com":
                    print("left out:", file.name, x)
                    continue
                rows.append({"station": station, "time": pd.Timestamp(f"{x[6]} {x[8]}")} | {k: float(x[i]) for k, i in PLACES.items()})
    d = pd.DataFrame(rows)
    turned = np.degrees(np.arctan2(d.east, d.north)) % 360  # the file's own azimuth, clockwise from north, says which component is which
    d.to_csv(RESULTS / f"drift_{year}.csv", index=False, float_format="%.2f")
    print(len(d), "lines;", d.groupby("station").size().to_dict(), "; azimuth from the components", turned.round(1).head(3).tolist())


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:3]))
