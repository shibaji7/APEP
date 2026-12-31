"""Outlines for flat maps: coasts, lakes and states of Natural Earth (public domain) from shapefiles that are on this computer, and a conic projection.

Only what the paper's map needs, so that no map package has to be installed.
"""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path("~/.local/share/cartopy/shapefiles/natural_earth").expanduser()
FILES = {"land": "physical/ne_50m_land.shp", "lakes": "physical/ne_50m_lakes.shp", "states": "cultural/ne_50m_admin_1_states_provinces_lakes.shp"}


@lru_cache(None)
def outlines(what: str) -> list[np.ndarray]:
    """Every ring of a shapefile of polygons or lines, as (longitude, latitude)."""
    raw, at, out = (FOLDER / FILES[what]).read_bytes(), 100, []
    while at < len(raw):
        size = 2 * struct.unpack(">i", raw[at + 4 : at + 8])[0]
        body = raw[at + 8 : at + 8 + size]
        at += 8 + size
        if struct.unpack("<i", body[:4])[0] not in (3, 5):
            continue
        parts, points = struct.unpack("<2i", body[36:44])
        first = [*struct.unpack(f"<{parts}i", body[44 : 44 + 4 * parts]), points]
        xy = np.frombuffer(body, "<f8", 2 * points, 44 + 4 * parts).reshape(-1, 2)
        out += [xy[a:b] for a, b in zip(first, first[1:])]
    return out


class Conic:
    """Lambert's conformal conic projection of a sphere; kilometres from the centre."""

    def __init__(self, lon0: float, lat0: float, lat1: float, lat2: float) -> None:
        a, b, c = np.radians([lat1, lat2, lat0])
        t = lambda v: np.tan(np.pi / 4 + v / 2)  # noqa: E731
        self.n = np.log(np.cos(a) / np.cos(b)) / np.log(t(b) / t(a))
        self.f, self.lon0 = 6371.0 * np.cos(a) * t(a) ** self.n / self.n, lon0
        self.r0 = self.f / t(c) ** self.n

    def __call__(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        lat = np.clip(np.asarray(lat, float), -80, 89.9)
        r = self.f / np.tan(np.pi / 4 + np.radians(lat) / 2) ** self.n
        turn = self.n * np.radians((np.asarray(lon, float) - self.lon0 + 180) % 360 - 180)
        return r * np.sin(turn), self.r0 - r * np.cos(turn)
