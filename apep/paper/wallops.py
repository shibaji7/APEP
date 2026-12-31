"""Ionosphere above the Wallops VIPIR at the eclipse, a travelling wave in it, and the echoes that come back to the sounder.

The layers are Chapman layers fitted to the O-mode virtual heights that the VIPIR measured (`fit`). The wave is a shape with free size.
An echo is a ray whose landing point is the sounder itself: `echoes` finds all of them for a frequency, so nothing is kept only
because it lands near.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from skymamba.contracts import MediumState, Mode, RayPath, RayStatus
from skymamba.ionosphere.analytic import ChapmanLayer, LayeredMedium, PerturbedMedium
from skymamba.ionosphere.magnetic_field import IgrfField
from skymamba.ionosphere.structures.wave import TravellingWave
from skymamba.raytrace.magnetoionic import trace_many
from skymamba.raytrace.vertical import virtual_height_km

SITE = (37.94, -75.58)
"""Latitude and longitude of WI937, as in the configuration of the earlier ray tracing."""
WHEN = dt.datetime(2024, 4, 8, 19, 20)
KM_PER_DEG = 111.195


def density(mhz):
    return 1.24e10 * np.asarray(mhz, dtype=float) ** 2


@dataclass(frozen=True, kw_only=True)
class Layers(LayeredMedium):
    """Sum of Chapman layers, each (critical frequency in MHz, height of the peak, scale height)."""

    layers: tuple[tuple[float, float, float], ...] = ()

    def _parts(self):
        return [ChapmanLayer(peak_ne_m3=float(density(f)), peak_km=h, scale_km=s) for f, h, s in self.layers]

    def profile(self, alt_km):
        parts = [p.profile(alt_km) for p in self._parts()]
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def thin_layers(self):
        return tuple(t for p in self._parts() for t in p.thin_layers())


@dataclass(frozen=True, kw_only=True)
class Sloping:
    """Layers whose surfaces of equal density rise toward the east and north, in km per km: nothing below 120 km, `low` at 180 km and `high`
    from 250 km on, smooth between (the medium of wavefit.py)."""

    layers: Layers
    low: tuple[float, float]
    high: tuple[float, float]

    def thin_layers(self):
        return self.layers.thin_layers()

    def state(self, lat_deg, lon_deg, alt_km, time_s: float = 0.0) -> MediumState:
        lat, lon, z = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (lat_deg, lon_deg, alt_km)))
        x, y = local(lat, lon)
        q, p = np.clip((z - 120) / 60, 0, 1), np.clip((z - 180) / 70, 0, 1)
        v, u, dv, du = q * q * (3 - 2 * q), p * p * (3 - 2 * p), 6 * q * (1 - q) / 60, 6 * p * (1 - p) / 70
        sx, sy = (a * v + (b - a) * u for a, b in zip(self.low, self.high))
        dx, dy = (a * dv + (b - a) * du for a, b in zip(self.low, self.high))
        m = self.layers.state(lat, lon, z - sx * x - sy * y, time_s)
        d = m.grad_ne_m3_km[..., 2]
        return replace(m, grad_ne_m3_km=np.stack([-sx * d, -sy * d, (1 - dx * x - dy * y) * d], axis=-1))


def field() -> tuple[float, float, float]:
    """Magnetic field (east, north, up) in tesla at 250 km above the site; taken as uniform."""
    b = np.asarray(IgrfField(WHEN).vector_t(np.array([SITE[0]]), np.array([SITE[1]]), np.array([250.0]))).ravel()
    return tuple(float(v) for v in b)


def background(p, b) -> Layers:
    return Layers(layers=tuple(tuple(float(v) for v in p[i : i + 3]) for i in (0, 3, 6)), b_enu_t=b, top_km=600.0)


FIRST = np.array([2.3, 121.0, 10.0, 3.4, 190.0, 36.0, 9.0, 290.0, 43.0])
LOW = np.array([1.8, 100.0, 4.0, 3.0, 150.0, 12.0, 8.6, 220.0, 20.0])
HIGH = np.array([3.4, 135.0, 14.0, 5.5, 220.0, 45.0, 11.0, 330.0, 70.0])


def fit(mhz, height_km, b, first=FIRST, low=LOW, high=HIGH):
    """Layers whose O-mode virtual heights are nearest to the measured ones (robust least squares)."""

    def apart(p):
        with np.errstate(all="ignore"):
            h = virtual_height_km(background(p, b), mhz * 1e6, mode=Mode.O, lat_deg=SITE[0], lon_deg=SITE[1])
        return np.where(np.isfinite(h), np.clip(h - height_km, -80, 80), 80.0)

    best = least_squares(apart, first, bounds=(low, high), loss="soft_l1", f_scale=8.0, x_scale=high - low, diff_step=1e-3)
    return best.x, apart(best.x)


@dataclass(frozen=True)
class Wave:
    """The travelling disturbance: what is free in the model."""

    amplitude: float = 0.10
    wavelength_km: float = 90.0
    azimuth_deg: float = 0.0
    phase_deg: float = 0.0
    tilt_deg: float = 0.0

    def on(self, layers: Layers) -> PerturbedMedium:
        wave = TravellingWave(self.amplitude, self.wavelength_km, 1200.0, *SITE, tilt_deg=self.tilt_deg, reference_km=200.0,
                              phase_deg=self.phase_deg, azimuth_deg=self.azimuth_deg)  # fmt: skip
        return PerturbedMedium(layers, [wave])

    def at(self, phase_deg: float) -> Wave:
        return replace(self, phase_deg=phase_deg)


@dataclass(frozen=True)
class Echo:
    freq_mhz: float
    phase_deg: float
    miss_km: float
    ray: RayPath

    @property
    def turn(self) -> tuple[float, float, float]:
        """East, north and height of the highest point, km."""
        i = int(np.argmax(self.ray.alt_km))
        x, y = local(self.ray.lat_deg[i], self.ray.lon_deg[i])
        return float(x), float(y), float(self.ray.alt_km[i])

    @property
    def virtual_range_km(self) -> float:
        return float(self.ray.group_path_km[-1]) / 2

    @property
    def location(self) -> tuple[float, float]:
        """XL and YL as the VIPIR analysis defines them: virtual range times the direction cosines of the wave that arrives."""
        d = -np.asarray(self.ray.direction[-1])
        return float(d[0] * self.virtual_range_km), float(d[1] * self.virtual_range_km)


def local(lat, lon):
    return (np.asarray(lon) - SITE[1]) * KM_PER_DEG * np.cos(np.radians(SITE[0])), (np.asarray(lat) - SITE[0]) * KM_PER_DEG


def shoot(medium, mhz, lm, mode=Mode.O) -> tuple[np.ndarray, list[RayPath]]:
    """Trace rays with these direction cosines (east, north); landing points in km from the sounder, NaN if they do not land."""
    lm = np.asarray(lm, dtype=float).reshape(-1, 2)
    el = np.degrees(np.arccos(np.minimum(np.hypot(*lm.T), 1.0)))
    az = np.degrees(np.arctan2(lm[:, 0], lm[:, 1]))
    rays = trace_many(medium, np.broadcast_to(np.asarray(mhz, float) * 1e6, el.shape), np.clip(el, 1.0, 90.0), az, mode=mode,
                      tx_lat_deg=SITE[0], tx_lon_deg=SITE[1], max_ground_km=300.0)  # fmt: skip
    land = np.array([local(r.lat_deg[-1], r.lon_deg[-1]) if r.status is RayStatus.GROUND else (np.nan, np.nan) for r in rays])
    return land, rays


def echoes(medium, freqs_mhz, phase_deg=0.0, reach=0.30, step=0.02, mode=Mode.O, tol_km=0.05) -> list[Echo]:
    """All rays that come back to the sounder, for each frequency.

    A square net of launch directions maps to a net of landing points. Every triangle of it that contains the sounder gives a first
    guess, which Newton's method then improves until the ray lands within ``tol_km``.
    """
    u = np.arange(-reach, reach + 1e-9, step)
    ll, mm = np.meshgrid(u, u, indexing="ij")
    net, n = np.stack([ll.ravel(), mm.ravel()], 1), u.size
    freqs = np.asarray(freqs_mhz, dtype=float)
    land, _ = shoot(medium, np.repeat(freqs, len(net)), np.tile(net, (freqs.size, 1)), mode)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    guess, of = [], []
    for k, f in enumerate(freqs):
        p = land[k * len(net) : (k + 1) * len(net)][tri]
        with np.errstate(all="ignore"):
            det = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
            w1 = (-p[:, 0, 0] * (p[:, 2, 1] - p[:, 0, 1]) + (p[:, 2, 0] - p[:, 0, 0]) * p[:, 0, 1]) / det
            w2 = (-(p[:, 1, 0] - p[:, 0, 0]) * p[:, 0, 1] + p[:, 0, 0] * (p[:, 1, 1] - p[:, 0, 1])) / det
            inside = (w1 >= -0.05) & (w2 >= -0.05) & (w1 + w2 <= 1.05)
        for t, x, y in zip(tri[inside], w1[inside], w2[inside]):
            guess.append(net[t[0]] + x * (net[t[1]] - net[t[0]]) + y * (net[t[2]] - net[t[0]]))
            of.append(f)
    if not guess:
        return []
    lm, of, h = np.array(guess), np.array(of), 1e-4
    best, miss = lm.copy(), np.full(len(lm), np.inf)
    for _ in range(9):
        three = np.concatenate([lm, lm + [h, 0], lm + [0, h]])
        at, _ = shoot(medium, np.tile(of, 3), three, mode)
        p0, px, py = np.split(at, 3)
        size = np.hypot(*p0.T)
        better = size < miss
        best[better], miss[better] = lm[better], size[better]
        jac = np.stack([(px - p0) / h, (py - p0) / h], axis=-1)
        with np.errstate(all="ignore"):
            det = np.linalg.det(np.nan_to_num(jac))
        ok = np.isfinite(p0).all(1) & np.isfinite(jac).all((1, 2)) & (np.abs(det) > 1e-6)
        move = np.zeros_like(lm)
        move[ok] = -np.linalg.solve(jac[ok], p0[ok][..., None])[..., 0]
        size = np.hypot(*move.T)
        move *= np.minimum(1.0, step / np.maximum(size, 1e-12))[:, None]
        lm = np.where(ok[:, None], lm + move, best + 0.3 * step * np.random.default_rng(1).normal(size=lm.shape))
        if (miss < tol_km).all():
            break
    good = miss < tol_km
    keep: list[int] = []
    for i in np.flatnonzero(good):
        if all(of[i] != of[j] or np.hypot(*(best[i] - best[j])) > 1e-3 for j in keep):
            keep.append(i)
    if not keep:
        return []
    _, rays = shoot(medium, of[keep], best[keep], mode)
    return [Echo(float(of[i]), phase_deg, float(miss[i]), r) for i, r in zip(keep, rays)]


def home(medium, freqs_mhz, east_deg, north_deg, phase_deg=0.0, mode=Mode.O, tol_km=0.05) -> list[Echo | None]:
    """The rays that come back to the sounder, by Newton's method from a first guess of their directions; None where that fails."""
    f, h = np.asarray(freqs_mhz, dtype=float), 1e-3
    lm = np.stack([np.sin(np.radians(east_deg)), np.sin(np.radians(north_deg))], 1)
    best, miss = lm.copy(), np.full(len(f), np.inf)
    for _ in range(8):
        land, _ = shoot(medium, np.tile(f, 3), np.concatenate([lm, lm + [h, 0], lm + [0, h]]), mode)
        o, a, b = np.split(land, 3)
        size = np.hypot(*o.T)
        better = size < miss
        best[better], miss[better] = lm[better], size[better]
        if (miss < tol_km).all():
            break
        jac = np.stack([(a - o) / h, (b - o) / h], axis=-1)
        ok = np.isfinite(o).all(1) & np.isfinite(jac).all((1, 2))
        move = np.zeros_like(lm)
        move[ok] = -np.einsum("nij,nj->ni", np.linalg.pinv(jac[ok]), o[ok])
        far = np.hypot(*move.T)
        lm = lm + move * np.minimum(1.0, 0.03 / np.maximum(far, 1e-12))[:, None]
    _, rays = shoot(medium, f, best, mode)
    return [Echo(float(f[i]), phase_deg, float(miss[i]), r) if miss[i] < 1.0 else None for i, r in enumerate(rays)]
