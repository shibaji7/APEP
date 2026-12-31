"""How far the drop of foE during the eclipse of 2023 depends on the settings of ``foe.py``, and how large it is on ordinary days.

python -m apep.paper.foe_test <station>        (after apep.paper.rsf and apep.paper.obscuration)

The drop is the median of the other days minus the eclipse day, within half an hour of the largest obscuration.
"""

import sys

import numpy as np
import pandas as pd

from . import foe, obscuration

DAY = 14
TIMES = np.arange(14, 20.01, foe.WINDOW)
OTHERS = (dict(half=0.13), dict(half=0.35), dict(change=0.06), dict(change=0.2), dict(wrong=0.7), dict(wrong=3))


def drops(v: dict, peak: float, half: float = foe.HALF, change: float = foe.CHANGE, wrong: float = foe.WRONG) -> tuple[float, float, float, float]:
    """foE of the eclipse day and of the others, the drop, and the largest drop of another day (MHz)."""
    hour, day, mhz, km, db = (v[k] for k in ("hour", "day", "mhz", "km", "db"))
    usual, foe.CHANGE = foe.CHANGE, change
    days = {}
    for d in np.unique(day):
        costs = []
        for t in TIMES:
            e, f = (x[x < 4.8] for x in foe.layers(db[(day == d) & (abs(hour - t) <= half)], mhz, km))
            costs.append(wrong * ((e[:, None] > foe.TRY).sum(0) + (f[:, None] < foe.TRY).sum(0)))
        days[d] = foe.path(np.array(costs, float))[0]
    foe.CHANGE = usual
    r = pd.DataFrame(days, index=TIMES)
    near = abs(r.index - (peak + 0.125)) <= 0.5

    def drop(d: int) -> float:
        return (r.drop(columns=d).median(axis=1) - r[d])[near].mean()

    return r[DAY][near].mean(), r.drop(columns=DAY).median(axis=1)[near].mean(), drop(DAY), max(drop(d) for d in r if d != DAY)


def main(station: str) -> None:
    v = foe.vertical(station)
    when, covered = obscuration.nearest(2023, *obscuration.STATIONS[station])
    peak = when[np.nanargmax(covered)]
    one, rest, drop, other = drops(v, peak)
    changed = [drops(v, peak, **k)[2] for k in OTHERS]
    sun = 1 - np.interp(np.linspace(peak - 0.4, peak + 0.6, 20), when, covered)
    print(f"{station}: eclipse {one:.2f}, {len(np.unique(v['day'])) - 1} other days {rest:.2f}, drop {drop:.2f} MHz ({100 * drop / rest:.0f} %), "
          f"other settings {min(changed):.2f} to {max(changed):.2f}, largest on another day {other:.2f}, fourth root of the sunlight {100 * (1 - (sun**0.25).mean()):.0f} %")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1])
