"""foE from RSF ionograms where the autoscaler fails: above every echo of the E layer and below every echo of the F layer.

Each quarter of an hour gives a cost to every foE: the number of frequencies with an E echo above it or an F echo below it. Between both
traces, and in the blocked bands of the sounder, the cost says nothing; there the foE of the day is the one that changes most slowly.

python -m apep.paper.foe <station>        (<station>_2024 for April 2024; after apep.paper.rsf)
"""

import sys

import numpy as np
import pandas as pd

from .rsf import RESULTS

WINDOW = 0.25  # hours between two values
HALF = 0.2  # hours to both sides that are joined
TRY = np.arange(1.8, 4.8, 0.02)
CHANGE = 0.10  # MHz, usual change of foE from one value to the next
WRONG = 1.5  # cost of a frequency on the wrong side
MOST = 12.0  # an odd echo may not outweigh all others
E_KM, F_KM = (90, 150), (160, 330)


def vertical(station: str) -> dict:
    """Vertical soundings of a station, without what it heard on frequencies it did not send."""
    z = np.load(RESULTS / f"echoes_{station}.npz")
    q = z["own"]
    db = z["db"][q]
    db[z["code"][q] == 15] = 0
    return {"hour": z["hour"][q], "day": z["day"][q], "mhz": z["mhz"], "km": z["km"], "db": db, "code": z["code"][q]}


def trace(db: np.ndarray, mhz: np.ndarray, km: np.ndarray, between: tuple[float, float]) -> np.ndarray:
    """Frequencies with an echo that continues, within 10 km, over three of the frequencies up to 0.12 MHz away (steps of 0.1 MHz: two up to 0.2 MHz away)."""
    use = (km >= between[0]) & (km <= between[1])
    on = (db[:, :, use] > 0).any(0)
    d = int(round(10 / (km[1] - km[0])))
    wide = np.array([on[:, max(0, i - d) : i + d + 1].any(1) for i in range(on.shape[1])]).T
    near = np.zeros(on.shape, int)
    wide_step = np.median(np.diff(mhz)) > 0.05
    far = 0.21 if wide_step else 0.13
    for k in (1, 2, 3, 4):
        near[k:] += (wide[:-k]) & (mhz[k:] - mhz[:-k] < far)[:, None]
        near[:-k] += (wide[k:]) & (mhz[k:] - mhz[:-k] < far)[:, None]
    return mhz[(on & (near >= (2 if wide_step else 3))).any(1)]


def layers(db: np.ndarray, mhz: np.ndarray, km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies with an echo of the E layer and of the F layer in some soundings. The E echo that went up twice, at twice its height and at least 6 dB weaker in the same sounding, is no F echo."""
    if not len(db):
        return np.empty(0), np.empty(0)
    low, high = (km >= E_KM[0]) & (km <= E_KM[1]), (km >= F_KM[0]) & (km <= F_KM[1])
    first = np.where(low, db, 0)
    height, strong = km[first.argmax(2)][:, :, None], first.max(2)[:, :, None]
    twice = (strong > 0) & (abs(km - 2 * height) <= 12) & high & (db <= strong - 6)
    return trace(db, mhz, km, E_KM), trace(np.where(twice, 0, db), mhz, km, F_KM)


def path(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """foE through a day and its standard deviation, from the chances of all paths (forward and backward)."""
    step = -0.5 * ((TRY[:, None] - TRY) / CHANGE) ** 2
    like = -np.minimum(cost - cost.min(1, keepdims=True), MOST)
    go, back = np.zeros_like(like), np.zeros_like(like)
    go[0] = like[0]
    for i in range(1, len(like)):
        go[i] = like[i] + np.logaddexp.reduce(go[i - 1][:, None] + step, axis=0)
    for i in range(len(like) - 2, -1, -1):
        back[i] = np.logaddexp.reduce((back[i + 1] + like[i + 1])[:, None] + step, axis=0)
    p = go + back
    p = np.exp(p - p.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    mean = p @ TRY
    return mean, np.sqrt(np.maximum(p @ TRY**2 - mean**2, 0))


def main(station: str) -> None:
    hour, day, mhz, km, db, _ = vertical(station).values()
    out = []
    for d in np.unique(day):
        rows, costs = [], []
        for t in np.arange(np.ceil(hour.min() / WINDOW) * WINDOW, hour.max(), WINDOW):
            w = (day == d) & (abs(hour - t) <= HALF)
            e, f = layers(db[w], mhz, km)
            e, f = e[e < 4.8], f[f < 4.8]  # above lie interference and second echoes
            costs.append(WRONG * ((e[:, None] > TRY).sum(0) + (f[:, None] < TRY).sum(0)))
            rows.append({"day": int(d), "hour": t, "soundings": int(w.sum()), "top_E": e.max() if len(e) else np.nan, "low_F": f.min() if len(f) else np.nan})
        costs = np.array(costs, float)
        foe, off = path(costs)
        room = (costs <= costs.min(1, keepdims=True) + 2 * WRONG).sum(1) * (TRY[1] - TRY[0])  # MHz that the echoes of this time alone leave open
        out.append(pd.DataFrame(rows).assign(foE=foe, off=off, room=room))
    pd.concat(out).to_csv(RESULTS / f"foe_{station}.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main(sys.argv[1])
