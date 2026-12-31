"""Figure 3 of the manuscript: drift of the plasma above Kirtland and White Sands on 14 October 2023, drawn like Figure 2.

python -m apep.paper.figure3        (after apep.paper.drift and apep.paper.obscuration)

One point for each drift measurement (every 12 minutes) with the error the Digisonde gives. It is uncertain (hollow) if that error is
large or if the echoes were taken from a wide range of heights; then it also has no height in the lowest panel. The line in the panel of
the upward drift is the mean of the other days during the eclipse plus a constant times dO/dt, with the constant fitted at each station.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import obscuration
from . import style as f
from .drift import FILE
from .figure2 import DAY, FROM, TO, TOWN, backdrop, usual

ROWS = (("north", "Northward\n$V_x$ (m/s)", (-125, 75), (-100, -50, 0, 50), 25), ("east", "Eastward\n$V_y$ (m/s)", (-150, 50), (-150, -100, -50, 0, 50), 25),
        ("up", "Upward\n$V_z$ (m/s)", (-16, 16), (-10, 0, 10), 2.5))  # fmt: skip
HEIGHTS, WIDE = (150, 400), 200  # km; the sounder's range of heights is no height any more if it is wider


def rate(when: np.ndarray, covered: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Change of the obscuration in an hour, over 24 minutes (the masks are 5 minutes apart, in steps of 0.01)."""
    return (np.interp(hour + 0.2, when, covered) - np.interp(hour - 0.2, when, covered)) / 0.4


def follows(days: pd.DataFrame, change: pd.Series, on: pd.Series) -> dict[int, tuple[float, float]]:
    """For each day, minus the median of the others: correlation with the rate of the obscuration, and drift for each unit of it."""
    out = {}
    for d in days:
        x = (days[d] - days.drop(columns=d).median(axis=1))[on].dropna()
        out[d] = np.corrcoef(x, change[x.index])[0, 1], (x * change[x.index]).sum() / (change[x.index] ** 2).sum()
    return out


def main() -> None:
    table = pd.read_csv(FILE, parse_dates=["time"])
    table["day"] = table.time.dt.day
    table["hour"] = ((table.time - table.time.dt.normalize()) / pd.Timedelta("1h") * 5 - 0.75).round() / 5 + 0.15 + 15 / 3600
    table = table[table.hour.between(FROM, TO + 0.1)]
    with f.page():
        fig, axes = plt.subplots(4, 2, figsize=(f.WIDTH_IN, 6.4), sharex=True, sharey="row", layout="constrained")
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.02, wspace=0.03, rect=(0, 0, 1, 0.955))
        for j, name in enumerate(("KR835", "WS833")):
            d = table[table.station == name]
            wide = d.high - d.low > WIDE
            when, covered = obscuration.nearest(2023, *obscuration.STATIONS[name])
            on = when[covered >= 0.01]
            for ax, (value, label, limits, ticks, most) in zip(axes[:, j], ROWS):
                ax.set(xlim=(FROM - 0.2, TO + 0.2), xticks=range(FROM, TO + 1), ylim=limits, yticks=ticks)
                backdrop(ax, when, covered, limits)
                days = d.pivot_table(index="hour", columns="day", values=value)
                usual(ax, days.drop(columns=DAY.day))
                one = d[d.day == DAY.day]
                sure = ~wide[one.index] & (one[f"{value}_err"] <= most)
                for rows, face in ((one[sure], f.BLUE), (one[~sure], "white")):
                    ax.errorbar(rows.hour, rows[value], rows[f"{value}_err"], fmt="o", ms=2.8, color=f.BLUE, mfc=face, mew=0.7, elinewidth=0.7, zorder=4)
                assert one[value].between(*limits).all(), f"{name} {value}: a point lies outside the panel"
                hours = days.index.to_series()
                change, during = pd.Series(rate(when, covered, days.index.to_numpy()), days.index), hours.between(on[0], on[-1])
                fits = follows(days, change, during)
                others = max(abs(fits[k][0]) for k in fits if k != DAY.day), max(abs(fits[k][1]) for k in fits if k != DAY.day)
                print(f"{name} {value}: uncertain {(~sure).sum()} of {len(one)}; with dO/dt: correlation {fits[DAY.day][0]:+.2f} (other days up to {others[0]:.2f}), "
                      f"{fits[DAY.day][1]:+.1f} m/s for 1 per hour (other days up to {others[1]:.1f})")  # fmt: skip
                if value == "up":
                    fine = np.linspace(on[0], on[-1], 200)
                    ax.plot(fine, days.drop(columns=DAY.day).median(axis=1)[during].mean() + fits[DAY.day][1] * rate(when, covered, fine), color=f.ORANGE, lw=1.3, zorder=3.6)
                if j == 0:
                    ax.set_ylabel(label)
            ax = axes[3, j]
            ax.set(ylim=HEIGHTS, yticks=(200, 300, 400), xlabel="Universal Time (hours)")
            backdrop(ax, when, covered, HEIGHTS)
            d = d.assign(middle=((d.low + d.high) / 2).where(~wide))
            usual(ax, d.pivot_table(index="hour", columns="day", values="middle", dropna=False).drop(columns=DAY.day), least=5)
            ok = d[(d.day == DAY.day) & ~wide]
            ax.errorbar(ok.hour, ok.middle, (ok.high - ok.low) / 2, fmt="o", ms=2.8, color=f.BLUE, mew=0.7, elinewidth=0.7, zorder=4)
            if j == 0:
                ax.set_ylabel("Virtual height\nof the echoes (km)")
            axes[0, j].set_title(f"{'ab'[j]}  {TOWN[name]}, {name}", pad=4)
            axes[0, j].set_title(r"$\mathcal{O}^{\,p}_{193}$ = " + f"{np.nanmax(covered):.2f}", loc="right", fontsize=8.5, color=f.INK, pad=4)
        fig.align_ylabels(axes[:, 0])
        dot = dict(ls="none", marker="o", ms=4, color=f.BLUE)
        marks = [Line2D([], [], **dot), Line2D([], [], mfc="white", **dot), (Patch(color="#8f8f98", alpha=0.35, lw=0), Line2D([], [], color=f.INK, lw=1.0)),
                 Line2D([], [], color=f.ORANGE, lw=1.3), Patch(color="#c3c3cc")]  # fmt: skip
        names = ["eclipse day", "uncertain", "other days: median, middle 68 %", r"$\propto \mathrm{d}\mathcal{O}_{193}/\mathrm{d}t$", r"$\mathcal{O}_{193}$"]
        fig.legend(marks, names, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=1.3, handletextpad=0.5)
        f.save(fig, "figure3")


if __name__ == "__main__":
    main()
