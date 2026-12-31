"""Figure 12 of the manuscript: rays from the Wallops VIPIR through an idealized wave, seen from the south and from the east.

The wave is not fitted to anything: 80 km long, 20 % of the density at all heights, travelling to 60 degrees (east-northeast) with a period of 14 minutes,
over level layers from the sounding of 20:00 UT. a, b: its trough is over the sounder. c, d: four minutes later. It is strong enough to focus the rays, so
that some go up on one side and come back on the other.
All rays are traced in three dimensions by skymamba (O mode, with the magnetic field). Colored ones land at the sounder itself.

python -m apep.paper.figure12 [draw]        (after apep.paper.wavefit; needs a graphics card for the first guess of the colored rays; ``draw`` takes
the rays of the last run)
"""

import pickle
import signal
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import style as f
from . import wallops as w
from . import wavefit as v
from .rsf import RESULTS

FAN = 5.15  # MHz
COLORS = {3.5: "#e0187c", 4.5: "#1787e0", 5.15: "#0b7a28"}  # MHz
ELEVATION, AZIMUTH = np.arange(75, 89.1, 1.0), np.arange(15, 360, 30.0)  # degrees
HALF, TOP, DEEP = 150.0, 400.0, 30.0  # km
SLOW = 15  # seconds; close to the magnetic field direction the O mode has a singular point, where a ray can take forever

KEPT = RESULTS / "rays_figure12.pkl"


def runs() -> tuple:
    """The wave at both times: size, wavelength, azimuth, vertical wavelength (none), period, phase, no change with height, no slope of the layers."""
    return tuple((name, [0.20, 80.0, 60.0, 1e5, 14.0, 180.0 - 360 * late / 14.0, 400.0, 0, 0, 0, 0]) for name, late in (("Trough overhead", 0), ("4 minutes later", 4)))


def late(*_):
    raise TimeoutError


def course(r) -> np.ndarray:
    return np.stack([r.alt_km, *w.local(r.lat_deg, r.lon_deg)])


def trace(job: tuple) -> list[np.ndarray]:
    """Height, east and north along these rays; a ray that takes too long is left out."""
    p, ways = job
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, late)
    signal.alarm(SLOW)
    try:
        return [course(r) for r in w.shoot(v.medium(p, v.layers()), FAN, ways)[1]]
    except TimeoutError:
        return [r for one in ways for r in trace((p, one[None]))] if len(ways) > 1 else []
    finally:
        signal.alarm(0)


def echo(job: tuple) -> tuple | None:
    p, mhz, east, north = job
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, late)
    signal.alarm(3 * SLOW)
    try:
        e = w.home(v.medium(p, v.layers()), [mhz], [east], [north])[0]
        ends = [np.degrees(np.arcsin(d[:2])).round(1).tolist() for d in (e.ray.direction[0], -e.ray.direction[-1])] if e else None
        return (course(e.ray), *ends, round(e.virtual_range_km, 1), round(e.miss_km, 3), mhz) if e else None
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def everything(cases) -> dict:
    """All rays of all cases, kept in a file: tracing takes more than a minute."""
    up, az = (np.radians(a.ravel()) for a in np.meshgrid(ELEVATION, AZIMUTH))
    ways = np.stack([np.cos(up) * np.sin(az), np.cos(up) * np.cos(az)], 1)
    net, parts, out = v.Net(0.42, 85), np.array_split(ways, 30), {}
    mhz = np.array(list(COLORS))
    guess = [net.echoes(v.pack(p, v.layers()), mhz, 0 * mhz)[:3] for _, p in cases]
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        homes = [[pool.submit(echo, (p, mhz[k], e, n)) for k, e, n in zip(*g)] for (_, p), g in zip(cases, guess)]
        fans = [[pool.submit(trace, (p, part)) for part in parts] for _, p in cases]
        for (name, _), home, fan in zip(cases, homes, fans):
            out[name] = [r for k in fan for r in k.result()], [k.result() for k in home]
            print(f"{name}: {len(out[name][0])} of {len(ways)} rays traced; {len(home)} echoes expected")
            for e in out[name][1]:
                print("   ", "not found" if e is None else f"{e[5]} MHz leaves {e[1]}, arrives from {e[2]} degrees (east, north), virtual height {e[3]} km, lands {e[4]} km off")
    KEPT.write_bytes(pickle.dumps(out))
    return out


def plasma(medium, x, y, h) -> np.ndarray:
    lat, lon = w.SITE[0] + y / w.KM_PER_DEG, w.SITE[1] + x / (w.KM_PER_DEG * np.cos(np.radians(w.SITE[0])))
    return np.sqrt(np.maximum(np.asarray(medium.state(lat, lon, h).ne_m3), 0) / 1.24e10)


def draw(ax, medium, fan, home, axis: int):
    """One view: axis 0 looks from the south (east to the right), axis 1 from the east (north to the right)."""
    d, h = np.meshgrid(np.linspace(-HALF, HALF, 401), np.arange(0.0, TOP + 1, 1.0))
    shown = ax.imshow(plasma(medium, *((0 * d, d) if axis else (d, 0 * d)), h), extent=(-HALF, HALF, 0, TOP), origin="lower", aspect="auto", cmap="PuOr", vmin=1, vmax=8, interpolation="bilinear", zorder=0)
    for r in fan:
        ax.plot(r[1 + axis], r[0], color="black", lw=0.35, alpha=0.65, zorder=3)
    for r, *_, mhz in sorted(home, key=lambda e: -e[-1]):
        if mhz in COLORS:
            ax.plot(r[1 + axis], r[0], color="white", lw=2.3, zorder=4)
            ax.plot(r[1 + axis], r[0], color=COLORS[mhz], lw=1.4, zorder=4.1)
    ax.axhspan(-DEEP, 0, color="#b5b5b5", lw=0, zorder=5)
    ax.plot(0, 0, "o", ms=4, color="black", zorder=6)
    ax.grid(visible=False)
    ax.set(xlim=(-HALF, HALF), ylim=(-DEEP, TOP), xticks=(-100, 0, 100), yticks=(0, 100, 200, 300, 400))
    return shown


def main(what: str = "all") -> None:
    cases = runs()
    kept = pickle.loads(KEPT.read_bytes()) if what == "draw" else everything(cases)  # our own file
    with f.page():
        fig, axes = plt.subplots(2, 2, figsize=(f.WIDTH_IN, 5.4), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955), h_pad=0.04)
        for row, letters, (name, p) in zip(axes, ("ab", "cd"), cases):
            fan, home = kept[name]
            for axis, ax in enumerate(row):
                shown = draw(ax, v.medium(p, v.layers()), fan, [e for e in home if e], axis)
                ax.set_title(f"{letters[axis]}  {name}, from the {('south', 'east')[axis]}")
            row[0].set_ylabel("Height (km)")
        axes[1, 0].set_xlabel("$X_L$, east (km)")
        axes[1, 1].set_xlabel("$Y_L$, north (km)")
        fig.colorbar(shown, ax=axes, pad=0.02, aspect=32, extend="both", ticks=(2, 4, 6, 8)).set_label("Plasma frequency $f_p$ (MHz)")
        marks = [Line2D([], [], color="black", lw=0.8), *(Line2D([], [], color=c, lw=1.8) for c in COLORS.values())]
        names = [f"all rays of {FAN} MHz", *(f"{'returns at ' if k == 0 else ''}{m:g} MHz" for k, m in enumerate(COLORS))]
        fig.legend(marks, names, loc="upper center", ncol=len(marks), bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
        f.save(fig, "figure12")


if __name__ == "__main__":
    main(*sys.argv[1:])
