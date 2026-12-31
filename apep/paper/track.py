"""Where the axis of the Moon's shadow crosses 150 km, with times: python -m apep.paper.track <folder data of the main checkout>

2023: from the central line on the ground (``central_line_centers.csv``), followed towards the Sun up to 150 km.
2024: from the Besselian elements of the eclipse (F. Espenak, NASA/GSFC). `main` compares it with ``trajectory_150km.csv``.
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import fsolve

FILE = Path(__file__).parent / "results" / "track_150km.csv"
ALT_KM, RE = 150.0, 6371.0
_T0, _DELTA_T_S = dt.datetime(2024, 4, 8, 18), 69.2
_X = (-0.3182440, 0.5117116, 0.0000326, -0.0000084)
_Y = (0.2197640, 0.2709589, -0.0000595, -0.0000047)
_D = (7.5862002, 0.0148440, -0.0000020)
_MU = (89.591217, 15.0040800)


def sun(when: dt.datetime) -> tuple[float, float]:
    """Declination and longitude of the point under the Sun, degrees (Astronomical Almanac, low precision: 0.01 degrees)."""
    n = (when - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    mean, g = 280.460 + 0.9856474 * n, np.radians(357.528 + 0.9856003 * n)
    lam, tilt = np.radians(mean + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)), np.radians(23.439 - 4e-7 * n)
    ra = np.degrees(np.arctan2(np.cos(tilt) * np.sin(lam), np.cos(lam)))
    sidereal = 280.46062 + 360.98564737 * n
    return float(np.degrees(np.arcsin(np.sin(tilt) * np.sin(lam)))), float((ra - sidereal + 180) % 360 - 180)


def unit(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def raised(lat, lon, when) -> tuple[float, float]:
    """The point at 150 km on the line from a place on the ground to the Sun."""
    r, s = RE * unit(lat, lon), unit(*sun(when))
    b = r @ s
    p = r + (-b + np.sqrt(b**2 + (RE + ALT_KM) ** 2 - RE**2)) * s
    return float(np.degrees(np.arcsin(p[2] / np.linalg.norm(p)))), float(np.degrees(np.arctan2(p[1], p[0])))


def axis_2024(when, guess) -> tuple[float, float]:
    t = ((when - _T0).total_seconds() + _DELTA_T_S) / 3600
    x, y, d, mu = (np.polynomial.polynomial.polyval(t, c) for c in (_X, _Y, _D, _MU))
    d = np.radians(d)

    def off(p):
        lat, hour = np.radians(p[0]), np.radians(mu + p[1] - 1.002738 * _DELTA_T_S * 15 / 3600)
        u, k, h = np.arctan((1 - 1 / 298.257) * np.tan(lat)), 1 - 1 / 298.257, ALT_KM / 6378.137
        up, out = k * np.sin(u) + h * np.sin(lat), np.cos(u) + h * np.cos(lat)
        return out * np.sin(hour) - x, up * np.cos(d) - out * np.cos(hour) * np.sin(d) - y

    p, _, ok, _ = fsolve(off, guess, full_output=True)
    return tuple(float(v) for v in p) if ok == 1 else (np.nan, np.nan)


def main(folder: str) -> None:
    rows = []
    g = pd.read_csv(Path(folder) / "2023" / "central_line_centers.csv")
    for r in g[g.Label.str.match(r"^\d\d:\d\d$")].itertuples():
        when = dt.datetime(2023, 10, 14, int(r.Label[:2]), int(r.Label[3:]))
        rows.append((2023, when.hour + when.minute / 60, *raised(r.CenterLatitudeDeg, r.CenterLongitudeDeg, when)))
    p = (25.0, -104.0)
    late = [dt.datetime(2024, 4, 8, 18, 20) + dt.timedelta(minutes=2 * k) for k in range(52)]
    early = [dt.datetime(2024, 4, 8, 18, 20) - dt.timedelta(minutes=2 * k) for k in range(1, 40)]
    for times in (late, early):
        p = (25.0, -104.0)
        for when in times:
            q = axis_2024(when, p)
            if np.isfinite(q[0]):
                p = q
                rows.append((2024, when.hour + when.minute / 60, *q))
    d = pd.DataFrame(rows, columns=["year", "hour", "lat", "lon"]).sort_values(["year", "hour"])
    d.to_csv(FILE, index=False)
    old, new = pd.read_csv(Path(folder) / "2024" / "trajectory_150km.csv").sort_values("lon"), d[d.year == 2024]
    new = new[new.lon.between(-115, -62)]
    print("2024, against trajectory_150km.csv: latitude differs by", np.round(np.abs(new.lat - np.interp(new.lon, old.lon, old.lat)).max(), 2), "degrees at most")
    print(d[d.year == 2023][d.hour.between(16.2, 17.2)].iloc[::4].round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
