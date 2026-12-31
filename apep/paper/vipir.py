"""O-mode echoes of the Wallops VIPIR at three times of the eclipse, as Figure 11 of the manuscript selects them, to one small table.

python -m apep.paper.vipir <folder with *_echoes.parquet>      (needs pyarrow: environment apep)

The north values (yl_km) are wrong: one antenna was faulty (see directions.py). Only the superseded figure_tid_3d.py uses them.

The heights lose the delay of the instrument (see fti.py). East and north are the range times the direction cosines, so they shrink with it.
"""

import sys
from pathlib import Path

import pandas as pd

from .fti import OFFSET

FILE = Path(__file__).parent / "results" / "vipir_echoes.csv"
PICK = {"19:01": "_1901", "19:20": "_1920", "19:39": "_1939"}


def main(folder: str) -> None:
    out = []
    for name, stamp in PICK.items():
        d = pd.read_parquet(next(p for p in sorted(Path(folder).glob("*_echoes.parquet")) if stamp in p.name))
        true = d.height_km - OFFSET
        d = d.assign(height_km=true, xl_km=d.xl_km * true / d.height_km, yl_km=d.yl_km * true / d.height_km)
        good = d.filter_mask.astype(bool) & (d["mode"] == "O") & d.height_km.between(90, 400) & (d.snr_db >= 15)
        d = d[good & d.xl_km.notna() & d.yl_km.notna() & d.velocity_mps.notna()]
        out.append(d[["frequency_khz", "height_km", "velocity_mps", "xl_km", "yl_km", "snr_db"]].assign(ut=name))
    pd.concat(out).to_csv(FILE, index=False)
    print(FILE, {k: len(v) for k, v in zip(PICK, out)})


if __name__ == "__main__":
    main(sys.argv[1])
