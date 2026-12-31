"""Scaled values around the eclipse of 2023 from DIDBase, one file per station.

python -m apep.paper.didbase <folder with didbase_eclipse_pipeline.py> [stations]

The login is the one that script holds (or DIDBASE_USER and DIDBASE_PASSWORD); it is not kept here.
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).parent / "results" / "didbase"
STATIONS = ("KR835", "WS833", "BC840", "AU930", "AL945")
WANTED = ["foF2", "hmF2", "foE", "foEp", "foEs", "hE", "hmE"]


def places(db) -> pd.DataFrame:
    """Numbers of our stations. The view that pynasonde asks for lists every station with its first and last time, and takes minutes."""
    cur = db._cur()
    cur.execute(f"SELECT IDENT, URSICODE, NAME FROM LOCATION WHERE URSICODE IN ({','.join('?' * len(STATIONS))})", STATIONS)
    return pd.DataFrame([(i, u.strip(), n.strip()) for i, u, n in cur.fetchall()], columns=["IDENT", "URSI", "NAME"])


def main(folder: str, stations: tuple[str, ...]) -> None:
    sys.path.insert(0, folder)
    import didbase_eclipse_pipeline as own

    FOLDER.mkdir(parents=True, exist_ok=True)
    with own.DidBaseConnector(own.DIDBASE_URL, own.DIDBASE_USER, own.DIDBASE_PASSWORD, own.DIDBASE_ROLE) as db:
        db._stations_cache = places(db)
        print(db._stations_cache.to_string(), flush=True)
        for name in stations:
            for start, end in (("2023-10-14", "2023-10-14"), ("2023-10-07", "2023-10-13"), ("2023-10-15", "2023-10-19")):
                begun = time.time()
                file = FOLDER / f"{name}_{start}_{end}.csv"
                if file.exists():
                    continue
                d = db.fetch_scaled_params(name, start, end, WANTED, prefer_human=True) if (db._stations_cache.URSI == name).any() else pd.DataFrame()
                if len(d):
                    d["human"] = d.scaler_id.map({k: v[0] for k, v in db._scaler_info(sorted(set(map(int, d.scaler_id)))).items()})
                    d.to_csv(file, index=False)
                print(name, start, end, len(d), d.scaler_id.value_counts().to_dict() if len(d) else "", f"{time.time() - begun:.0f} s", flush=True)
    os._exit(0)  # the driver can hang on leaving


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]) or STATIONS)
