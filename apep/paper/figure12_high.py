"""A test beside Figure 12: the same idealized wave with higher frequencies and fewer black rays. Figure 12 itself is not touched.

The peak plasma frequency is 7.0 MHz in the trough of the wave and 8.5 MHz in its crests: up to 7 MHz every ray comes back down, above it some of those
that meet the trough escape. Black rays leave in the plane that a panel shows (toward east and west, or north and south); of 33 traced, ten are drawn: those
farthest from the colored paths and from each other, with as many that escape as among all 33. Colored: every path that returns to the sounder (returns.py).

python -m apep.paper.figure12_high trace | draw [MHz of the black rays] [MHz of the returns ...]        (draw: after apep.paper.returns)
"""

import pickle
import signal
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D

from . import figure12 as g
from . import returns
from . import style as f
from . import wallops as w
from . import wavefit as v
from .rsf import RESULTS

RETURNS = (5.5, 6.0, 6.5, 7.0, 7.5, 8.0)  # MHz
FANS = (6.0, 6.5, 7.0, 7.5, 8.0)  # MHz
OFF = np.arange(-32.0, 32.1, 2.0)  # degrees from the vertical, toward the east or the north if positive
CUT, WHITE = 0.2, 0.3  # the background: colors of Figure 12 without both dark ends, mixed with white
GROUPS = {(2.0, 3.5): "#4e7e16", (4.0, 5.0): "#830871", (5.5, 8.0): "#0237e5"}  # MHz; one color for each group, apart for color-blind readers too
KEPT = RESULTS / "rays_figure12_high.pkl"


def ray(job: tuple) -> tuple | None:
    """Height, east and north along one ray, and whether it comes down again."""
    p, mhz, way = job
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, g.late)
    signal.alarm(g.SLOW)
    try:
        land, rays = w.shoot(v.medium(p, v.layers()), mhz, np.array([way]))
        return g.course(rays[0]), rays[0].status.name
    except TimeoutError:
        return None
    finally:
        signal.alarm(0)


def trace() -> None:
    begun, net, mhz, out = time.time(), v.Net(0.42, 85), np.array(RETURNS), {}
    with ProcessPoolExecutor(20, mp_context=get_context("spawn")) as pool:
        jobs = {}
        for name, p in g.runs():
            k, east, north, _ = net.echoes(v.pack(p, v.layers()), mhz, 0 * mhz)
            homes = [pool.submit(g.echo, (p, mhz[i], e, n)) for i, e, n in zip(k, east, north)]
            fans = {(m, axis): [pool.submit(ray, (p, m, (0, s) if axis else (s, 0))) for s in np.sin(np.radians(OFF))] for m in FANS for axis in (0, 1)}
            jobs[name] = mhz[k], homes, fans
        for name, (of, homes, fans) in jobs.items():
            home = [h.result() for h in homes]
            fan = {key: [r.result() for r in rs] for key, rs in fans.items()}
            out[name] = fan, home
            print(f"{name}, {time.time() - begun:.0f} s")
            for m in RETURNS:
                found = [e for e, o in zip(home, of) if o == m and e]
                print(f"  {m} MHz: {len(found)} of {(of == m).sum()} returns found, farthest landing {max((e[4] for e in found), default=0):.2f} km;", " ".join(f"{e[1]}>{e[2]}:{e[3]:.0f}" for e in found))
            for (m, axis), rs in fan.items():
                kinds = [r[1] if r else "too slow" for r in rs]
                print(f"  black rays {m} MHz {'north' if axis else 'east'}:", {k: kinds.count(k) for k in sorted(set(kinds))})
    KEPT.write_bytes(pickle.dumps(out))


def paths(rays: list) -> list[np.ndarray]:
    """One course for every path: a loop that is flown both ways counts once."""
    out = []
    for up, down, course, *_ in rays:
        if not any(np.hypot(*(up - b)) < 0.02 and np.hypot(*(down - a)) < 0.02 for a, b, _ in out):
            out.append((up, down, course))
    return [c for *_, c in out]


def inside(course: np.ndarray, axis: int) -> np.ndarray:
    """Points every 4 km along the part of a ray that a panel shows."""
    x, h = course[1 + axis], course[0]
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(h)))]
    at = np.arange(0, s[-1], 4.0)
    q = np.stack([np.interp(at, s, x), np.interp(at, s, h)], 1)
    return q[(abs(q[:, 0]) < g.HALF) & (q[:, 1] > 60) & (q[:, 1] < g.TOP)]  # near the sounder all rays meet


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance (km) from the points of a ray to the nearest point of another, the smaller of both ways."""
    d = np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1))
    return float(min(d.min(0).mean(), d.min(1).mean()))


def choose(fan: list, colored: list, axis: int, most: int = 10) -> list[np.ndarray]:
    """The black rays that lie farthest from the colored ones and from each other. As many of them escape through the top as of all rays traced."""
    left = [(q, r[0], r[0][0].max() > g.TOP) for r in fan if r and len(q := inside(r[0], axis)) > 5]
    taken, out = [q for c in colored if len(q := inside(c, axis)) > 5], []
    escape = round(most * sum(up for *_, up in left) / len(left))
    room = {True: escape, False: most - escape}
    while any(room[up] for *_, up in left):
        far = [min(apart(q, o) for o in taken) if room[up] else -1 for q, _, up in left]
        q, c, up = left.pop(int(np.argmax(far)))
        room[up] -= 1
        taken.append(q)
        out.append(c)
    return out


def inks(mhz: list[float]) -> dict[float, tuple]:
    """The color of the group; a second, lower frequency of a group is lighter."""
    out = {}
    for (low, high), color in GROUPS.items():
        for k, m in enumerate(sorted((m for m in mhz if low <= m <= high), reverse=True)):
            out[m] = tuple(1 - (1 - c) * (1 - 0.45 * k) for c in to_rgb(color))
    return dict(sorted(out.items()))


def draw(fan_mhz: str = "7.5", *returning: str) -> None:
    """Black rays and paths that return, over the colors of Figure 12 mixed with white, so that thin lines stand out everywhere."""
    mhz, fan_mhz = [float(r) for r in returning] or [2.5, 4.5, 7.5], float(fan_mhz)
    colors, fans, back = inks(mhz), pickle.loads(KEPT.read_bytes()), pickle.loads(returns.KEPT.read_bytes())  # our own files
    light = matplotlib.colormaps["PuOr"](np.linspace(CUT, 1 - CUT, 256))
    light[:, :3] = light[:, :3] * (1 - WHITE) + WHITE
    with f.page():
        fig, axes = plt.subplots(2, 2, figsize=(f.WIDTH_IN, 5.4), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955), h_pad=0.04)
        for row, letters, (name, p) in zip(axes, ("ab", "cd"), g.runs()):
            home = {m: paths(back[name, m]) for m in mhz}
            for axis, ax in enumerate(row):
                shown = g.draw(ax, v.medium(p, v.layers()), [], [], axis)
                shown.set_cmap(ListedColormap(light))
                black = choose(fans[name][0][fan_mhz, axis], [c for m in mhz for c in home[m]], axis)
                for c in black:
                    ax.plot(c[1 + axis], c[0], color="black", lw=0.8, zorder=3)
                for m in sorted(mhz, reverse=True):
                    for c in home[m]:
                        ax.plot(c[1 + axis], c[0], color="white", lw=2.2, zorder=4)
                        ax.plot(c[1 + axis], c[0], color=colors[m], lw=1.3, zorder=4.1, solid_capstyle="round")
                print(f"{letters[axis]}: {len(black)} black rays, {sum(c[0].max() > g.TOP for c in black)} escape,", ", ".join(f"{len(c)} paths of {m:g} MHz" for m, c in home.items()))
                ax.set_title(f"{letters[axis]}  {name}, from the {('south', 'east')[axis]}")
            row[0].set_ylabel("Height (km)")
        axes[1, 0].set_xlabel("$X_L$, east (km)")
        axes[1, 1].set_xlabel("$Y_L$, north (km)")
        fig.colorbar(shown, ax=axes, pad=0.02, aspect=32, extend="both", ticks=(2, 4, 6, 8)).set_label("Plasma frequency $f_p$ (MHz)")
        marks = [Line2D([], [], color="black", lw=0.9), *(Line2D([], [], color=c, lw=1.8) for c in colors.values())]
        names = [f"rays of {fan_mhz:g} MHz", *(f"{'returns at ' if k == 0 else ''}{m:g} MHz" for k, m in enumerate(colors))]
        fig.legend(marks, names, loc="upper center", ncol=len(marks), bbox_to_anchor=(0.5, 1.0), columnspacing=1.4 if len(marks) < 6 else 0.9, handlelength=2.0 if len(marks) < 6 else 1.4)
        f.save(fig, "figure12_high_" + "_".join(f"{m:g}" for m in (fan_mhz, *mhz)))


if __name__ == "__main__":
    {"trace": trace, "draw": draw}[sys.argv[1]](*sys.argv[2:])
