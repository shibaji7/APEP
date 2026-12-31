"""All rays that come back to the sounder through the idealized wave of Figure 12, from a net of launch directions traced in full (O mode, magnetic field).

The net lies along the direction of the wave, where all returns are: 0.42 to both sides (25 degrees), 0.06 across. Each triangle of it whose landing points
enclose the sounder starts a search; searches that end in the same ray count once.

python -m apep.paper.returns [MHz ...]        (20 processes, about two minutes)
"""

import pickle
import signal
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from . import figure12 as g
from . import wallops as w
from . import wavefit as v
from .rsf import RESULTS

KEPT = RESULTS / "returns_figure12.pkl"
MHZ = (4.5, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0)
ALONG, ACROSS = np.arange(-0.42, 0.4201, 0.006), np.arange(-0.06, 0.0601, 0.012)


def limited(seconds: int, do, *args):
    signal.signal(signal.SIGALRM, g.late)
    signal.alarm(seconds)
    try:
        return do(*args)
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def land(job: tuple) -> np.ndarray:
    """Landing points; a ray that takes forever (singular point of the O mode) counts as lost."""
    p, mhz, ways = job
    warnings.simplefilter("ignore")
    medium = v.medium(p, v.layers())
    out = limited(15, lambda: w.shoot(medium, mhz, ways)[0])
    if out is None:
        out = np.concatenate([np.full((1, 2), np.nan) if (o := limited(6, lambda one=one: w.shoot(medium, mhz, one[None])[0])) is None else o for one in ways])
    return out


def search(job: tuple) -> tuple | None:
    p, mhz, way = job
    warnings.simplefilter("ignore")
    e = limited(40, lambda: w.home(v.medium(p, v.layers()), [mhz], *np.degrees(np.arcsin(way))[:, None])[0])
    return (np.asarray(e.ray.direction[0][:2]), -np.asarray(e.ray.direction[-1][:2]), g.course(e.ray), e.virtual_range_km, e.miss_km) if e else None


def guesses(at: np.ndarray, net: np.ndarray) -> np.ndarray:
    n, m = len(ALONG), len(ACROSS)
    i = np.arange(n * m).reshape(n, m)
    a, b, c, d = (k.ravel() for k in (i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]))
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    o, e, h = at[tri[:, 0]], at[tri[:, 1]] - at[tri[:, 0]], at[tri[:, 2]] - at[tri[:, 0]]
    with np.errstate(all="ignore"):
        size = e[:, 0] * h[:, 1] - h[:, 0] * e[:, 1]
        s, t = (h[:, 0] * o[:, 1] - o[:, 0] * h[:, 1]) / size, (o[:, 0] * e[:, 1] - e[:, 0] * o[:, 1]) / size
        k = (s >= -0.05) & (t >= -0.05) & (s + t <= 1.05)
    s, t, tri = s[k, None], t[k, None], tri[k]
    return net[tri[:, 0]] * (1 - s - t) + net[tri[:, 1]] * s + net[tri[:, 2]] * t


def main(*mhz: str) -> None:
    begun, freqs = time.time(), [float(m) for m in mhz] or MHZ
    a = np.radians(g.runs()[0][1][2])
    along, across = np.meshgrid(ALONG, ACROSS, indexing="ij")
    net = np.stack([along * np.sin(a) + across * np.cos(a), along * np.cos(a) - across * np.sin(a)], -1).reshape(-1, 2)
    parts = np.array_split(np.arange(len(net)), len(net) // 32)
    kept = pickle.loads(KEPT.read_bytes()) if KEPT.exists() else {}  # our own file
    with ProcessPoolExecutor(20, mp_context=get_context("spawn")) as pool:
        nets = {(name, m): [pool.submit(land, (p, m, net[k])) for k in parts] for name, p in g.runs() for m in freqs}
        found = {(name, m): [pool.submit(search, (dict(g.runs())[name], m, x)) for x in guesses(np.concatenate([j.result() for j in jobs]), net)] for (name, m), jobs in nets.items()}
        for key, jobs in found.items():
            rays = []
            for r in filter(None, (j.result() for j in jobs)):
                if r[4] < 0.5 and all(np.hypot(*(r[0] - o[0])) > 3e-3 for o in rays):
                    rays.append(r)
            kept[key] = sorted(rays, key=lambda r: r[0][0])
            print(f"{time.time() - begun:4.0f} s {key[0]}, {key[1]} MHz: {len(jobs)} searches, {len(rays)} rays:", " ".join("(%.1f,%.1f)>(%.1f,%.1f):%.0f" % (*np.degrees(np.arcsin(r[0])), *np.degrees(np.arcsin(r[1])), r[3]) for r in kept[key]), flush=True)
    KEPT.write_bytes(pickle.dumps(kept))


if __name__ == "__main__":
    main(*sys.argv[1:])
