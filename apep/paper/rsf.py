"""Fast reader of Digisonde RSF ionograms: the same amplitudes as pynasonde, in milliseconds.

python -m apep.paper.rsf <folder with one folder per day> <station> <first hour> <last hour> <days ...>

The station is only the name of the result: <station>_2024 for April 2024.
"""

import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"
SHAPES = {128: (15, 128), 256: (8, 249), 512: (4, 501)}  # heights: groups in a block, heights kept
STEP = {2: 2.5, 5: 5.0, 10: 10.0}
SHIFT = np.array([-0.02, -0.01, 0.0, 0.01, 0.02] + [0.0] * 11)  # MHz, by the code of the frequency search


def bcd(b):
    return (b >> 4).astype(int) * 10 + (b & 15)


def read(file) -> dict:
    """Whether the sounder heard its own transmitter (else the path is oblique), frequencies (MHz), whether O mode, code of the frequency search, heights (km) and amplitudes (dB, 0 below the noise level)."""
    raw = np.fromfile(file, np.uint8)
    raw = raw[: len(raw) // 4096 * 4096].reshape(-1, 4096)
    head = bcd(raw[0, :60])
    groups, bins = SHAPES[head[38] * 100 + head[39]]
    g = raw[:, 60 : 60 + groups * (6 + 2 * bins)].reshape(-1, 6 + 2 * bins)
    g = g[bcd(g[:, 1]) * 100 + bcd(g[:, 2]) > 0]
    db = 3 * (g[:, 6::2] >> 3).astype(np.int16)
    db[db < bcd(g[:, 5])[:, None]] = 0
    return {"own": bool((raw[0, 11:14] == raw[0, 14:17]).all()), "mhz": (bcd(g[:, 1]) * 100 + bcd(g[:, 2])) / 100, "shift": SHIFT[g[:, 3] >> 4], "o": g[:, 0] >> 4 == 3, "code": g[:, 3] >> 4, "noise": bcd(g[:, 5]),
            "km": head[35] * 100 + head[36] + STEP[int(head[37])] * np.arange(bins), "db": db}  # fmt: skip


def read_mmm(file) -> dict:
    """The same from an MMM file, which holds in every height the stronger of both modes in steps of 6 dB; 0 below twice the usual level of its frequency."""
    raw = np.fromfile(file, np.uint8)
    raw = raw[: len(raw) // 4096 * 4096].reshape(-1, 4096)
    step, start = raw[0, 56] & 15, raw[0, 57] & 15
    groups, bins = (30, 128) if step < 8 else (15, 256)
    g = raw[:, 60 : 60 + groups * (6 + bins)].reshape(-1, 6 + bins)
    mhz = bcd(g[:, 1]) + bcd(g[:, 2]) / 100
    g, mhz = g[mhz > 0], mhz[mhz > 0]
    data = g[:, 12 : 6 + bins - 12]
    db = 6 * (data >> 4).astype(np.int16)
    usual = np.median(db, axis=1)[:, None]
    db[(db < usual + 12) | (data & 1 == 0)] = 0
    km = {1: 10.0, 2: 60.0, 3: 160.0}[int(start)] + {0: 2.5, 1: 5.0, 2: 10.0, 8: 2.5, 9: 5.0}[int(step)] * np.arange(bins)
    return {"own": True, "mhz": mhz, "shift": 0 * mhz, "o": np.ones(len(mhz), bool), "code": g[:, 3] >> 4, "noise": usual[:, 0], "km": km[6 : bins - 12], "db": db}


def main(folder: str, station: str, first: float, last: float, days: list[str]) -> None:
    hours, day_of, maps, codes, own, grid = [], [], [], [], [], None
    for day in days:
        for file in sorted([*Path(folder, day).glob("*.RSF"), *Path(folder, day).glob("*.MMM")]):
            c = file.stem.split("_")[1]
            hour = int(c[7:9]) + int(c[9:11]) / 60 + int(c[11:13]) / 3600
            if not first <= hour < last:
                continue
            d = read(file) if file.suffix == ".RSF" else read_mmm(file)
            if file.suffix == ".RSF":  # some stations keep the noise: an echo stands 12 dB above the usual level of its frequency
                usual = np.median(d["db"], axis=1)[:, None]
                d["db"][(usual > 0) & (d["db"] < usual + 12)] = 0
            low = d["o"] & (d["mhz"] < 8)
            f, at = np.unique(d["mhz"][low].round(2), return_inverse=True)
            m = np.zeros((len(f), int((d["km"] < 400).sum())), np.int16)
            np.maximum.at(m, at, d["db"][low][:, d["km"] < 400])
            if maps and len(f) != len(grid):
                print("other frequencies:", file.name, len(f))
                continue
            grid, km = f, d["km"][d["km"] < 400]
            c = np.zeros(len(f), np.int8)
            c[at] = d["code"][low]
            hours.append(hour), day_of.append(int(day[-2:])), maps.append(m), codes.append(c), own.append(d["own"])
    out = RESULTS / f"echoes_{station}.npz"
    np.savez_compressed(out, hour=hours, day=day_of, mhz=grid, km=km, db=np.array(maps, np.int8), code=np.array(codes), own=own)
    print(out.name, np.array(maps).shape, "steps (MHz)", np.unique(np.diff(grid).round(3)), f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5:])
