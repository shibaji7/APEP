"""Scaled values (foF2, foE, hmF2, hmE) of the five Digisondes around the eclipse of 2023, from their SAO files, to one small table.

python -m apep.paper.scaled <main checkout> <folder with KAFB_Extracted and WSMR_Extracted> [<folder with WSMR_DPS4D_2024_04_07 and so on>]      (needs pynasonde)

The files of 1 to 13 April 2024 (Kirtland and White Sands: 7 to 9 April) go to a second table. Those of White Sands are on the external drive.
In 2023 Kirtland and White Sands have one file per sounding: 7 to 21 October, 12 to 23 UT, the days that foE is scaled from.
"""

import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

FILE = Path(__file__).parent / "results" / "scaled_2023.csv"
FILE_2024 = FILE.with_name("scaled_2024.csv")
STATIONS = ("AU930", "BC840", "AL945", "KR835", "WS833")
WANTED = ["foF2", "foE", "hmF2", "hmE"]
FOLDER = {"KR835": "KAFB_Extracted", "WS833": "WSMR_Extracted"}
DAYS, HOURS = range(7, 22), (12, 23)


def values(file: str) -> pd.DataFrame:
    from loguru import logger
    from pynasonde.digisonde.parsers.sao import SaoExtractor

    logger.remove()
    if file.endswith(".XML"):  # all days of a station in one file
        d = SaoExtractor.extract_SAO(file, func_name="scaled", extract_time_from_name=False, extract_stn_from_name=False)
        d["time"] = pd.to_datetime(d["datetime"].astype(str).str.replace(r"\s+-\d+\s+", " ", regex=True), errors="coerce")
    else:
        d = SaoExtractor.extract_SAO(file, func_name="scaled", extract_time_from_name=False, extract_stn_from_name=False)
        d["time"] = when(file)
    return d.reindex(columns=["time", *WANTED])


def when(file: str) -> pd.Timestamp:
    return pd.to_datetime(Path(file).stem.split("_")[1], format="%Y%j%H%M%S")


def files(name: str, main: str, data: str) -> list[str]:
    if name not in FOLDER:
        return glob.glob(f"{main}/data/2023/{name}_*_SAO.XML")[:1]
    found = [f for k in DAYS for f in glob.glob(f"{data}/{FOLDER[name]}/2023-10-{k:02d}/*.SAO")]
    return sorted(f for f in found if HOURS[0] <= when(f).hour < HOURS[1])


def table(todo: list[tuple[str, str]], to: Path) -> None:
    with ProcessPoolExecutor(8) as pool:
        parts = pool.map(values, [f for _, f in todo], chunksize=4 if len(todo) > 40 else 1)
        d = pd.concat([part.assign(station=s) for (s, _), part in zip(todo, parts, strict=True) if len(part)])
    d = d.dropna(subset="time").drop_duplicates(["station", "time"])
    d.loc[d.foE.isna(), "hmE"] = float("nan")  # a height without its layer is the default of the profile
    d["order"] = d.station.map(STATIONS.index)
    d.sort_values(["order", "time"])[["time", *WANTED, "station"]].to_csv(to, index=False, float_format="%.3f")
    print(d.groupby(["station", d.time.dt.date])[WANTED].count().unstack(0)["foF2"])


if __name__ == "__main__":
    table([(s, f) for s in STATIONS for f in files(s, *sys.argv[1:3])], FILE)
    april = [(s, f) for s in STATIONS for f in glob.glob(f"{sys.argv[1]}/data/2024/{s}_*_SAO.XML")]
    if len(sys.argv) > 3:
        april += [("WS833", str(f)) for f in sorted(Path(sys.argv[3]).glob("WSMR_DPS4D_2024_04_*/WS833_*.SAO"))]
    table(april, FILE_2024)
