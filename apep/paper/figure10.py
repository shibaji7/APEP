"""Figure 10 of the manuscript: how much the layers lost in both eclipses, against the obscuration and the local time.

The loss (Delta foE, Delta foF2) is the largest difference from the median of the other days, from 15 minutes before to 2 hours after the largest obscuration,
in medians of 24 minutes. The same is done with each of the other days, which shows how large such a difference gets without an eclipse.
foE comes from the raw ionograms (Figure 2); only that of Kirtland 2024 is as the Digisonde scaled it. Local time is that of the Sun.

python -m apep.paper.figure10        (after apep.paper.scaled, apep.paper.obscuration and apep.paper.foe)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .rsf import RESULTS
from .scaled import FILE, FILE_2024, STATIONS

EVENT = {2023: 14, 2024: 8}
SHORT = {"AU930": "AU", "BC840": "BC", "AL945": "AL", "KR835": "KR", "WS833": "WS"}
FLAT = {(2024, "WS833"): 35.0}
"""The loss of foF2 stays within 0.1 MHz from 5 minutes before the peak to this many after it: the lag is an upper limit."""
HALF, STEP, BEFORE, AFTER = 0.2, 1 / 12, 0.25, 2.0  # hours
ENOUGH = 0.7  # part of the window that a day must cover


def days(d: pd.DataFrame, value: str, when: np.ndarray) -> pd.DataFrame:
    """Median within 12 minutes of every time, one column for each day."""
    hour, day, x = ((d.time - d.time.dt.normalize()) / pd.Timedelta("1h")).to_numpy(), d.time.dt.day.to_numpy(), d[value].to_numpy()
    out = {}
    for k in np.unique(day):
        near = [x[(day == k) & (abs(hour - t) <= HALF) & np.isfinite(x)] for t in when]
        out[k] = [np.median(v) if len(v) else np.nan for v in near]
    return pd.DataFrame(out, index=when)


def loss(table: pd.DataFrame, day: int) -> tuple[float, float]:
    """Largest difference of a day below the median of all others, and its time."""
    off = table[day] - table.drop(columns=day).median(axis=1)
    return (-off.min(), off.idxmin()) if off.notna().mean() >= ENOUGH else (np.nan, np.nan)


def main() -> None:
    rows = []
    for year, file in ((2023, FILE), (2024, FILE_2024)):
        d = pd.read_csv(file, parse_dates=["time"])
        for name in STATIONS:
            hour, covered = obscuration.nearest(year, *obscuration.STATIONS[name])
            peak = hour[np.nanargmax(covered)]
            row = {"year": year, "station": name, "obscuration": np.nanmax(covered), "solar_time": peak + obscuration.STATIONS[name][1] / 15}
            one = d[d.station == name]
            when = np.arange(peak - BEFORE, peak + AFTER + 0.01, STEP)
            for value in ("foF2", "foE"):
                raw = RESULTS / f"foe_{name}{'_2024' if year == 2024 else ''}.csv"
                if value == "foE" and raw.exists():
                    e = pd.read_csv(raw)
                    t = e[e.hour.between(peak - BEFORE - 0.13, peak + AFTER)].pivot(index="hour", columns="day", values="foE")
                else:
                    t = days(one, value, when)
                least, at = loss(t, EVENT[year])
                others = [loss(t, k)[0] for k in t.columns if k != EVENT[year]]
                row |= {value: least, f"{value}_other_days": np.nanmedian(others), f"{value}_largest_other_day": np.nanmax(others), f"{value}_days": len(others)}
                row |= {"lag": 60 * (at - peak)} if value == "foF2" else {}
            if (year, name) in FLAT:
                row["lag"] = FLAT[year, name]
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(RESULTS / "figure10.csv", index=False, float_format="%.3f")
    print(r.round(2).to_string(index=False))
    for year in (*EVENT, None):
        s = r if year is None else r[r.year == year]
        print(year or "both", "correlation with obscuration, solar time:", {v: (round(s.obscuration.corr(s[v]), 2), round(s.solar_time.corr(s[v]), 2)) for v in ("foE", "foF2", "lag")})
    draw(r)


def draw(r: pd.DataFrame) -> None:
    ways = (("obscuration", r"Peak obscuration $\mathcal{O}^{\,p}_{193}$", (0.25, 0.9)), ("solar_time", "Local solar time (hours)", (8.4, 14.6)))
    what = (("foE", r"$\Delta f_oE$ (MHz)", (0, 1.05)), ("foF2", r"$\Delta f_oF_2$ (MHz)", (0, 3.0)), ("lag", r"Lag $\tau_{F_2}$ (min)", (0, 115)))
    color = {2023: f.BLUE, 2024: f.ORANGE}
    with f.page():
        fig, axes = plt.subplots(3, 2, figsize=(f.WIDTH_IN, 6.6), sharex="col", sharey="row", layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.955), h_pad=0.05, w_pad=0.05)
        for i, (value, label, limits) in enumerate(what):
            for j, (x, name, span) in enumerate(ways):
                ax = axes[i, j]
                ax.set(xlim=span, ylim=limits)
                if value != "lag":
                    ax.axhspan(0, r[f"{value}_other_days"].median(), color="#8f8f98", alpha=0.35, lw=0, zorder=1)
                if x == "solar_time":
                    ax.axvline(12, color=f.SOFT, lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.scatter(r[x], r[value], s=30, c=[color[y] for y in r.year], linewidths=0, zorder=4)
                names(ax, r, x, value, span, limits)
                ax.text(0.02, 0.97, "abcdef"[2 * i + j], transform=ax.transAxes, va="top", fontsize=9)
                if j == 0:
                    ax.set_ylabel(label)
                if i == 2:
                    ax.set_xlabel(name)
        dot = dict(ls="none", marker="o", ms=5)
        marks = [Line2D([], [], color=color[2023], **dot), Line2D([], [], color=color[2024], **dot), Patch(color="#8f8f98", alpha=0.35, lw=0)]
        fig.legend(marks, ["14 October 2023", "8 April 2024", "usual on other days"], loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0), columnspacing=1.8, handletextpad=0.4)
        f.save(fig, "figure10")


def names(ax, r: pd.DataFrame, x: str, value: str, span, limits) -> None:
    """Station beside each point, on the side with most room."""
    wide, high = 180.0 / (span[1] - span[0]), 125.0 / (limits[1] - limits[0])  # points on the page
    at = np.c_[r[x] * wide, r[value] * high]
    taken = [(p[0], p[1]) for p in at if np.isfinite(p).all()]
    noon = 12 * wide if x == "solar_time" else -99.0
    for p, name, px, py in zip(at, r.station, r[x], r[value]):
        if not np.isfinite(p).all():
            continue
        places = [(6, 0, "left"), (-6, 0, "right"), (0, 9, "center"), (0, -9, "center"), (5, 6, "left"), (-5, 6, "right"), (5, -6, "left"), (-5, -6, "right")]
        middle = [(p[0] + dx + {"left": 5, "right": -5, "center": 0}[ha], p[1] + dy) for dx, dy, ha in places]
        room = [min(np.hypot((q[0] - m[0]) * 0.8, q[1] - m[1]) for q in taken if q != tuple(p)) - (99 if m[1] < 4 or m[1] > 121 or abs(m[0] - noon) < 7 else 0) for m in middle]
        k = int(np.argmax([min(v, 16) - 0.5 * i for i, v in enumerate(room)]))
        taken.append(middle[k])
        ax.annotate(SHORT[name], (px, py), xytext=places[k][:2], textcoords="offset points", ha=places[k][2], va="center", fontsize=7.5, zorder=5)


if __name__ == "__main__":
    main()
