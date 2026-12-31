"""Plasma drift above Kirtland and White Sands in October 2023, from the DVL files of the Digisondes, to one small table.

python -m apep.paper.drift <folder with KAFB_Extracted and WSMR_Extracted>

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
DAYS = range(7, 22)
PLACES = {"north": 9, "north_err": 10, "east": 11, "east_err": 12, "up": 17, "up_err": 18, "low": 20, "high": 21, "from_mhz": 22, "to_mhz": 23}


def main(folder: str) -> None:
    rows = []
    for station, name in FOLDER.items():
        for day in DAYS:
            for file in sorted(Path(folder, name, f"2023-10-{day:02d}").glob("*.DVL")):
                x = file.read_text().split()
                if len(x) != 24 or x[3] != station or x[19] != "Com":
                    print("left out:", file.name, x)
                    continue
                rows.append({"station": station, "time": pd.Timestamp(f"{x[6]} {x[8]}")} | {k: float(x[i]) for k, i in PLACES.items()})
    d = pd.DataFrame(rows)
    turned = np.degrees(np.arctan2(d.east, d.north)) % 360  # the file's own azimuth, clockwise from north, says which component is which
    d.to_csv(FILE, index=False, float_format="%.2f")
    print(len(d), "lines;", d.groupby("station").size().to_dict(), "; azimuth from the components", turned.round(1).head(3).tolist())


if __name__ == "__main__":
    main(sys.argv[1])
