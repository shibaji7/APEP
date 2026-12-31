"""Directions of the echoes of the Wallops VIPIR on 8 April 2024: python -m apep.paper.directions <raw sounding *.RIQ> <folder per_file>

The eight antennas stand on a cross: N-S dipoles at 50 and 8.2 m north and south, E-W dipoles at 50 and 8.2 m east and west. The one 50 m
to the south was faulty that day (up to 35 dB more noise, up to 25 dB less signal, a phase that jumps). pynasonde uses all eight, which
smears its north angles over 20 degrees and more. Here every angle comes from its own arm, whose dipoles are all alike: the pair 16.4 m apart
says which turn of the phase is meant, a longer pair (100 m east-west; 58.2 m north-south, without the faulty one) gives the value.

A positive angle is an echo from the east or north. The phase of the echoes falls with frequency as their delay demands, so the antenna that
is nearer to the echo leads. Only this one raw sounding of the eclipse (20:00 UT) is at hand; the east angles of all others come from the
files of pynasonde, which agree with this method to about a degree.

``results/directions.csv``: echoes of the raw sounding. ``results/east.csv``: east angle of the O-mode F echoes, by minute and frequency.
``results/places.csv``: position and height of the echoes in Figure 11 (north position wrong, as in the files).
(needs pynasonde and pyarrow: environment apep)
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .fti import OFFSET

HERE = Path(__file__).parent / "results"
ANGLES, EAST, PLACES = HERE / "directions.csv", HERE / "east.csv", HERE / "places.csv"
TIMES = ("19:01", "19:20", "19:39")  # UT, of Figure 11
N50, E50, S50, W50, N8, E8, S8, W8 = range(8)
LIGHT = 299792458.0
FREQS = (4.5, 5.2, 6.0, 7.0)  # MHz, for the course of the east angle


def sounding(file: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean signal of the four pulses (frequency, gate, antenna), frequencies in MHz, heights in km."""
    from loguru import logger
    from pynasonde.vipir.riq.echo import EchoExtractor
    from pynasonde.vipir.riq.parsers.read_riq import VIPIR_VERSION_MAP, RiqDataset

    logger.remove()
    r = RiqDataset.create_from_file(file, unicode="latin-1", vipir_config=VIPIR_VERSION_MAP.configs[1])
    x = EchoExtractor(r.sct, r.pulsets)
    signal = np.array([x._build_iq_cube(p).mean(0) for p in r.pulsets])
    return signal, np.array([np.atleast_1d(p.pcts[0].frequency)[0] for p in r.pulsets], float) / 1e3, x._heights - OFFSET


def arm(c: np.ndarray, k: np.ndarray, near: tuple[int, int], far: tuple[int, int], metres: float) -> np.ndarray:
    """Angle from the vertical along one arm, degrees."""
    turn = lambda p: np.angle(c[:, p[0]] * np.conj(c[:, p[1]]))  # noqa: E731
    rough, fine = turn(near) / (k * 16.4), turn(far)
    whole = np.round((rough * k * metres - fine) / (2 * np.pi))
    return np.degrees(np.arcsin(np.clip((fine + 2 * np.pi * whole) / (k * metres), -1, 1)))


def echoes(signal: np.ndarray, mhz: np.ndarray, height: np.ndarray, least_db: float = 20.0) -> pd.DataFrame:
    """Peaks with height that stand out by `least_db`."""
    size = np.abs(np.delete(signal, S50, axis=2)).mean(-1)
    db = 20 * np.log10(size / np.median(size[:, height > 650], axis=1)[:, None])
    peak = (db > least_db) & (height > 85) & (height < 500)
    peak[:, 1:-1] &= (size[:, 1:-1] >= size[:, :-2]) & (size[:, 1:-1] >= size[:, 2:])
    i, g = np.nonzero(peak)
    c, k = signal[i, g], 2 * np.pi * mhz[i] * 1e6 / LIGHT
    lead = np.degrees(np.angle((c[:, N8] + c[:, S8]) * np.conj(c[:, E8] + c[:, W8])))  # -90: O mode, +90: X mode
    return pd.DataFrame({"mhz": mhz[i], "km": height[g], "db": db[i, g], "east": arm(c, k, (E8, W8), (E50, W50), 100.0), "north": arm(c, k, (N8, S8), (N50, S8), 58.2),
                         "mode": np.select([abs(lead + 90) < 40, abs(lead - 90) < 40], ["O", "X"], "?")})  # fmt: skip


def course(file: Path) -> list[tuple]:
    """Median east angle of the F echoes near each frequency, half the width of their middle 68 %, and their number."""
    d = pd.read_parquet(file, columns=["time", "frequency_khz", "height_km", "xl_km", "snr_db", "filter_mask", "mode"])
    d = d[d.filter_mask.astype(bool) & (d["mode"] == "O") & (d.snr_db >= 15) & (d.height_km - OFFSET).between(190, 400)]
    if len(d) < 200:  # broken sounding
        return []
    angle, mhz, t = np.degrees(np.arcsin(np.clip(d.xl_km / d.height_km, -1, 1))).to_numpy(), d.frequency_khz.to_numpy() / 1e3, d.time.iloc[0]
    near = [(f, angle[(abs(mhz - f) < 0.12) & (abs(angle) < 15)]) for f in FREQS]
    return [(60 * t.hour + t.minute, f, np.median(a), np.diff(np.percentile(a, (16, 84)))[0] / 2, len(a)) for f, a in near if len(a) >= 6]


def places(folder: str) -> None:
    """East and north position and height of the O echoes over 15 dB at the times of Figure 11, without the delay of the instrument. The north
    position is that of the files, with the faulty antenna: it is wrong."""
    out = []
    for t in TIMES:
        d = pd.read_parquet(next(Path(folder).glob(f"*_{t.replace(':', '')}*_echoes.parquet")), columns=["frequency_khz", "height_km", "xl_km", "yl_km", "snr_db", "filter_mask", "mode"])
        d = d[d.filter_mask.astype(bool) & (d["mode"] == "O") & (d.snr_db >= 15)]
        km = d.height_km - OFFSET
        out.append(pd.DataFrame({"ut": t, "mhz": d.frequency_khz / 1e3, "km": km, "x": d.xl_km / d.height_km * km, "y": d.yl_km / d.height_km * km}))
    pd.concat(out).to_csv(PLACES, index=False, float_format="%.3f")


def main(raw: str, folder: str) -> None:
    places(folder)
    with ProcessPoolExecutor(6) as pool:
        rows = pool.map(course, sorted(Path(folder).glob("*_echoes.parquet")), chunksize=10)
        d = echoes(*sounding(raw))
        d.to_csv(ANGLES, index=False, float_format="%.3f")
        e = pd.DataFrame([r for part in rows for r in part], columns=["minute", "mhz", "east", "off", "echoes"])
    e.to_csv(EAST, index=False, float_format="%.3f")
    print(d["mode"].value_counts().to_dict(), "echoes at 20:00 UT;", e.minute.nunique(), "soundings with an east angle")


if __name__ == "__main__":
    main(*sys.argv[1:])
