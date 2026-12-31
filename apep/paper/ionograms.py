"""Raw ionograms of a station from DIDBase for the days around the eclipse of 2023, one folder per day.

python -m apep.paper.ionograms <folder with didbase_eclipse_pipeline.py> <folder to write to> <station> <RSF or MMM> <first hour> <last hour> <days ...>
"""

import datetime as dt
import os
import sys
import time
from pathlib import Path

from .didbase import places


def main(folder: str, out: str, station: str, kind: str, first: int, last: int, days: list[str]) -> None:
    sys.path.insert(0, folder)
    import didbase_eclipse_pipeline as own

    with own.DidBaseConnector(own.DIDBASE_URL, own.DIDBASE_USER, own.DIDBASE_PASSWORD, own.DIDBASE_ROLE) as db:
        db._stations_cache = places(db)
        for day in days:
            to = Path(out, station, day)
            if (to / "complete").exists():
                continue
            begun, start = time.time(), dt.datetime.fromisoformat(day)
            files = db.fetch_files(station, start + dt.timedelta(hours=first), start + dt.timedelta(hours=last), fmt=kind, out_dir=to)
            (to / "complete").touch()
            print(station, day, len(files), f"{sum(f.stat().st_size for f in files) / 1e6:.1f} MB, {time.time() - begun:.0f} s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main(*sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7:])
