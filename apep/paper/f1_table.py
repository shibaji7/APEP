"""foF1 and hmF1 (with foF2 and hmF2) of every sounding around both eclipses, for use in other projects: one table for each event.

python -m apep.paper.f1_table <main checkout> <output folder>      (needs pynasonde)

Austin, Boulder and Alpena only, from the SAO files of DIDBase. Kirtland and White Sands are left out on purpose: their data are not ours to share.
The values are those of the autoscaler (ARTIST), not checked by hand; an empty cell means that the layer was not scaled.
"""

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import scaled

STATIONS = ("AU930", "BC840", "AL945")
WANTED = ["foF1", "hmF1", "foF2", "hmF2"]


def read(job: tuple[int, str, str]) -> pd.DataFrame:
    year, name, file = job
    scaled.WANTED = WANTED
    return scaled.values(file).assign(station=name, year=year)


def main(checkout: str, to: str) -> None:
    jobs = [(y, s, f) for y in (2023, 2024) for s in STATIONS for f in glob.glob(f"{checkout}/data/{y}/{s}_*_SAO.XML")]
    with ProcessPoolExecutor(len(jobs)) as pool:
        d = pd.concat(pool.map(read, jobs)).dropna(subset="time").drop_duplicates(["station", "time"]).sort_values(["station", "time"])
    for layer in ("F1", "F2"):
        d.loc[d[f"fo{layer}"].isna(), f"hm{layer}"] = float("nan")  # a height without its layer is the default of the profile
    Path(to).mkdir(parents=True, exist_ok=True)
    for year, part in d.groupby("year"):
        part = part.rename(columns={"time": "time_utc", "foF1": "foF1_MHz", "hmF1": "hmF1_km", "foF2": "foF2_MHz", "hmF2": "hmF2_km"})
        part[["station", "time_utc", "foF1_MHz", "hmF1_km", "foF2_MHz", "hmF2_km"]].to_csv(Path(to) / f"foF1_{year}.csv", index=False, float_format="%.3f")
        print(year, part.groupby("station").agg(soundings=("time_utc", "size"), foF1=("foF1_MHz", "count"), hmF1=("hmF1_km", "count")).to_string(), sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
