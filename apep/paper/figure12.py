"""Figure 12 of the manuscript: rays from the Wallops VIPIR through an idealized wave, seen from the south and from the east.

The wave is not fitted to anything: 80 km long, 20 % of the density at all heights, travelling to 60 degrees (east-northeast) with a period of 14 minutes,
over level layers from the sounding of 20:00 UT. a, b: its trough is over the sounder. c, d: four minutes later. It is strong enough to focus the rays, so
that some go up on one side and come back on the other. The peak plasma frequency is 7.0 MHz in the trough and 8.5 MHz in the crests: 2.5 MHz turns back in
the E layer, 3.5 and 4.5 MHz below and in the F1 layer, and at 7.5 MHz some of the rays that meet the trough escape.

All rays are traced in three dimensions by skymamba (O mode, with the magnetic field). Colored: every path that returns to the sounder (returns.py), a loop
that is flown both ways once. Black: rays that leave in the plane that the panel shows; of 33 traced, ten are drawn, those farthest from the colored paths
and from each other, with as large a share that escapes as among all 33.

python -m apep.paper.figure12 [draw]        (after apep.paper.returns; ``draw`` takes the black rays of the last run)
"""

import pickle
import signal
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from . import style as f
from . import wallops as w
from . import wavefit as v
from .rsf import RESULTS

FAN = 7.5  # MHz, black rays
COLORS = {2.5: "#9eb87f", 3.5: "#4e7e16", 4.5: "#830871", 7.5: "#0237e5"}  # MHz, returns; apart for color-blind readers too
OFF = np.arange(-32.0, 32.1, 2.0)  # degrees from the vertical, toward the east or the north if positive
BLACK = 10  # rays in a panel
HALF, TOP, DEEP = 150.0, 400.0, 30.0  # km
SLOW = 15  # seconds; close to the magnetic field direction the O mode has a singular point, where a ray can take forever
CUT, WHITE = 0.2, 0.3  # the background: PuOr without both dark ends, mixed with white, so that thin lines stand out everywhere

KEPT, RETURNS = RESULTS / "rays_figure12.pkl", RESULTS / "returns_figure12.pkl"


def runs() -> tuple:
    """The wave at both times: size, wavelength, azimuth, vertical wavelength (none), period, phase, no change with height, no slope of the layers."""
    return tuple((name, [0.20, 80.0, 60.0, 1e5, 14.0, 180.0 - 360 * late / 14.0, 400.0, 0, 0, 0, 0]) for name, late in (("Trough overhead", 0), ("4 minutes later", 4)))


def late(*_):
    raise TimeoutError


def course(r) -> np.ndarray:
    return np.stack([r.alt_km, *w.local(r.lat_deg, r.lon_deg)])


def ray(job: tuple) -> np.ndarray | None:
    """Height, east and north along one ray; none if it takes too long."""
    p, way = job
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, late)
    signal.alarm(SLOW)
    try:
        return course(w.shoot(v.medium(p, v.layers()), FAN, np.array([way]))[1][0])
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def trace() -> None:
    """The black rays of both times: toward east and west (0), and toward north and south (1)."""
    with ProcessPoolExecutor(12, mp_context=get_context("spawn")) as pool:
        jobs = {(name, axis): [pool.submit(ray, (p, (0, s) if axis else (s, 0))) for s in np.sin(np.radians(OFF))] for name, p in runs() for axis in (0, 1)}
        out = {key: [r for j in js if (r := j.result()) is not None] for key, js in jobs.items()}
    print({key: f"{len(r)} rays, {sum(c[0].max() > TOP for c in r)} escape" for key, r in out.items()})
    KEPT.write_bytes(pickle.dumps(out))


def paths(rays: list) -> list[np.ndarray]:
    """One course for every path: a loop that is flown both ways counts once."""
    out = []
    for up, down, way, *_ in rays:
        if not any(np.hypot(*(up - b)) < 0.02 and np.hypot(*(down - a)) < 0.02 for a, b, _ in out):
            out.append((up, down, way))
    return [c for *_, c in out]


def inside(way: np.ndarray, axis: int) -> np.ndarray:
    """Points every 4 km along the part of a ray that a panel shows."""
    x, h = way[1 + axis], way[0]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(h)))]
    at = np.arange(0, s[-1], 4.0)
    q = np.stack([np.interp(at, s, x), np.interp(at, s, h)], 1)
    return q[(abs(q[:, 0]) < HALF) & (q[:, 1] > 60) & (q[:, 1] < TOP)]  # near the sounder all rays meet


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance (km) from the points of a ray to the nearest point of another, the smaller of both ways."""
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return float(min(d.min(0).mean(), d.min(1).mean()))


def choose(fan: list, colored: list, axis: int) -> list[np.ndarray]:
    """The black rays that lie farthest from the colored ones and from each other. As many of them escape through the top as of all rays traced."""
    left = [(q, c, c[0].max() > TOP) for c in fan if len(q := inside(c, axis)) > 5]
    taken, out = [q for c in colored if len(q := inside(c, axis)) > 5], []
    escape = round(BLACK * sum(up for *_, up in left) / len(left))
    room = {True: escape, False: BLACK - escape}
    while any(room[up] for *_, up in left):
        far = [min(apart(q, o) for o in taken) if room[up] else -1 for q, _, up in left]
        q, c, up = left.pop(int(np.argmax(far)))
        room[up] -= 1
        taken.append(q)
        out.append(c)
    return out


def plasma(medium, x, y, h) -> np.ndarray:
    lat, lon = w.SITE[0] + y / w.KM_PER_DEG, w.SITE[1] + x / (w.KM_PER_DEG * np.cos(np.radians(w.SITE[0])))
    return np.sqrt(np.maximum(np.asarray(medium.state(lat, lon, h).ne_m3), 0) / 1.24e10)


def light() -> ListedColormap:
    colors = matplotlib.colormaps["PuOr"](np.linspace(CUT, 1 - CUT, 256))[:, :3]
    return ListedColormap(colors * (1 - WHITE) + WHITE)


def draw(ax, medium, fan: list, home: dict, axis: int):
    """One view: axis 0 looks from the south (east to the right), axis 1 from the east (north to the right)."""
    d, h = np.meshgrid(np.linspace(-HALF, HALF, 401), np.arange(0.0, TOP + 1, 1.0))
    shown = ax.imshow(plasma(medium, *((0 * d, d) if axis else (d, 0 * d)), h), extent=(-HALF, HALF, 0, TOP), origin="lower", aspect="auto", cmap=light(), vmin=1, vmax=8.5, interpolation="bilinear", zorder=0)
    for c in fan:
        ax.plot(c[1 + axis], c[0], color="black", lw=0.8, zorder=3)
    for mhz in sorted(home, reverse=True):
        for c in home[mhz]:
            ax.plot(c[1 + axis], c[0], color="white", lw=2.2, zorder=4)
            ax.plot(c[1 + axis], c[0], color=COLORS[mhz], lw=1.3, zorder=4.1, solid_capstyle="round")
    ax.axhspan(-DEEP, 0, color="#b5b5b5", lw=0, zorder=5)
    ax.plot(0, 0, "o", ms=4, color="black", zorder=6)
    ax.grid(visible=False)
    ax.set(xlim=(-HALF, HALF), ylim=(-DEEP, TOP), xticks=(-100, 0, 100), yticks=(0, 100, 200, 300, 400))
    return shown


def main(what: str = "all") -> None:
    if what != "draw":
        trace()
    fans, back = pickle.loads(KEPT.read_bytes()), pickle.loads(RETURNS.read_bytes())  # our own files
    with f.page():
        fig, axes = plt.subplots(2, 2, figsize=(f.WIDTH_IN, 5.4), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955), h_pad=0.04)
        for row, letters, (name, p) in zip(axes, ("ab", "cd"), runs()):
            home = {m: paths(back[name, m]) for m in COLORS}
            for axis, ax in enumerate(row):
                shown = draw(ax, v.medium(p, v.layers()), choose(fans[name, axis], sum(home.values(), []), axis), home, axis)
                ax.set_title(f"{letters[axis]}  {name}, {('east–west', 'north–south')[axis]}")
            row[0].set_ylabel("Height (km)")
        axes[1, 0].set_xlabel("$X_L$, east (km)")
        axes[1, 1].set_xlabel("$Y_L$, north (km)")
        fig.colorbar(shown, ax=axes, pad=0.02, aspect=32, extend="min", ticks=(2, 4, 6, 8)).set_label("Plasma frequency $f_p$ (MHz)")
        marks = [Line2D([], [], color="black", lw=0.9), *(Line2D([], [], color=c, lw=1.8) for c in COLORS.values())]
        names = [f"rays of {FAN} MHz", *(f"{'returns at ' if k == 0 else ''}{m:g} MHz" for k, m in enumerate(COLORS))]
        fig.legend(marks, names, loc="upper center", ncol=len(marks), bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
        f.save(fig, "figure12")


if __name__ == "__main__":
    main(*sys.argv[1:])
