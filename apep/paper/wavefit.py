"""A gravity wave and a slope of the layers that give the echo directions of the Wallops VIPIR: python -m apep.paper.wavefit layers | <seed> [seconds] | best

Fitted: the east angle of the F echoes every two minutes within 24 minutes of 20:00 UT at four frequencies (``east.csv``), and the east and
north angles of the strongest echo at 20:00 UT from 2.4 to 7.3 MHz (``directions.csv``, `directions`). The layers come from the virtual heights of
that sounding (`layers`). Free: size, wavelengths along the ground and with height, direction, period and phase of one wave, how fast it fades above and below 190 km, and the slope of the
layers at 180 and 250 km; there is no slope below 120 km.

Thousands of trials need a fast ray tracer: the rays here know no magnetic field and run on the graphics card (cupy). `wallops.home` repeats the
result with the full O-mode rays of skymamba. Size and wavelength are not fixed one by one: a longer wave of more size fits as well (tried to
500 km). The wavelength is therefore held to 250 km at most, a speed of 300 m/s, as usual for medium-scale waves: an assumption, not a result.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from . import wallops as w
from .directions import ANGLES, EAST

HERE = Path(__file__).parent / "results"
LAYERS, WAVE = HERE / "layers_2000.json", HERE / "wave.json"
NOON = 1200  # minute of 20:00 UT
SPAN = 24
NAMES = ("size", "wavelength_km", "azimuth_deg", "vertical_km", "period_min", "phase_deg", "width_km", "east_180", "north_180", "east_250", "north_250")
LIMITS = ((0.004, 0.15), (60, 250), (0, 180), (60, 400), (11, 19), (0, 360), (20, 400), (-0.15, 0.15), (-0.05, 0.25), (-0.15, 0.15), (-0.05, 0.25))
HEART = 190.0  # km, height at which the wave is strongest (the kernel has the same number)
MOST = 4.0  # degrees; a larger miss counts no more
AT = np.array([2.4, 2.7, 3.3, 3.5, 3.8, 4.1, 4.5, 5.0, 5.5, 6.3, 6.8, 7.3])

_KERNEL = r"""
const float f2 = f * f, up = sqrtf(1 - l * l - m * m), H = 1.5f;
float x = 80.f * l / up, y = 80.f * m / up, z = 80.f, px = l, py = m, pz = up, g = 80.f / up; int lost = 1; float k[4][6], s[6];
for (int n = 0; n < 900; n++) {
  for (int j = 0; j < 4; j++) {
    const float c = (j == 0) ? 0.f : ((j == 3) ? H : 0.5f * H);
    s[0] = x; s[1] = y; s[2] = z; s[3] = px; s[4] = py; s[5] = pz;
    if (j) for (int i = 0; i < 6; i++) s[i] += c * k[j - 1][i];
    float sx = P[9], sy = P[10], dx = 0, dy = 0;
    if (s[2] < 180.f) { const float q = fmaxf((s[2] - 120.f) / 60.f, 0.f), v = q * q * (3 - 2 * q), dv = 6 * q * (1 - q) / 60.f; dx = sx * dv; dy = sy * dv; sx *= v; sy *= v; }
    else { const float q = fminf((s[2] - 180.f) / 70.f, 1.f), v = q * q * (3 - 2 * q), dv = 6 * q * (1 - q) / 70.f; dx = (P[11] - sx) * dv; dy = (P[12] - sy) * dv; sx += (P[11] - sx) * v; sy += (P[12] - sy) * v; }
    const float zz = s[2] - sx * s[0] - sy * s[1], turn = 1 - dx * s[0] - dy * s[1]; float F = 0, D = 0;
    for (int i = 0; i < 3; i++) { const float u = (zz - P[3 * i + 1]) / P[3 * i + 2]; if (u > -6.f) { const float e = expf(-u), v = P[3 * i] * P[3 * i] * expf(0.5f * (1 - u - e)); F += v; D += v * 0.5f * (e - 1) / P[3 * i + 2]; } }
    const float a = P[14] * s[0] + P[15] * s[1] - P[16] * (s[2] - 250.f) - P[17] * t + P[18], e = (s[2] - 190.f) / P[19], big = P[13] * expf(-0.5f * e * e), W = 1 + big * cosf(a), A = -big * sinf(a), G = -big * e / P[19] * cosf(a);
    k[j][0] = s[3]; k[j][1] = s[4]; k[j][2] = s[5];
    k[j][3] = -0.5f / f2 * (-D * sx * W + F * A * P[14]); k[j][4] = -0.5f / f2 * (-D * sy * W + F * A * P[15]); k[j][5] = -0.5f / f2 * (D * turn * W - F * A * P[16] + F * G);
  }
  const float o = H / 6.f; float *v[6] = {&x, &y, &z, &px, &py, &pz};
  for (int i = 0; i < 6; i++) *v[i] += o * (k[0][i] + 2 * k[1][i] + 2 * k[2][i] + k[3][i]);
  g += H;
  if (z < 80.f && pz < 0) { lost = 0; break; }
  if (z > 600.f) break;
}
if (lost) { X = nanf(""); Y = nanf(""); R = nanf(""); } else { const float b = -z / pz; X = x + b * px; Y = y + b * py; R = 0.5f * (g + b); }
"""


def layers() -> w.Layers:
    kept = json.loads(LAYERS.read_text())
    return w.background(np.ravel(kept["layers"]), tuple(kept["field_t"]))


def fit_layers() -> None:
    """Layers from the strongest O echoes of 20:00 UT."""
    d = pd.read_csv(ANGLES)
    d = strongest(d[(d.km < 460) & d.mhz.between(1.7, 7.7)])
    g = d.groupby((d.mhz * 6).round())[["mhz", "km"]].median()
    b, low, high = w.field(), w.LOW.copy(), w.HIGH.copy()
    low[3], low[6], high[7] = 2.9, 7.5, 350.0
    p, off = w.fit(g.mhz.to_numpy(), g.km.to_numpy(), b, np.array([2.9, 112, 9, 3.6, 190, 30, 7.9, 280, 40.0]), low, high)
    LAYERS.write_text(json.dumps({"layers": np.round(p, 3).reshape(3, 3).tolist(), "field_t": b, "rms_km": float(np.sqrt(np.mean(off**2)))}, indent=1))
    print(LAYERS.read_text())


def strongest(d: pd.DataFrame) -> pd.DataFrame:
    """The main trace: strongest O echo of each frequency, without the second echo of 3.1 to 3.6 MHz (`second`)."""
    d = d[(d["mode"] == "O") & ~second(d)]
    return d.sort_values("db").groupby("mhz").tail(1).sort_values("mhz")


def second(d: pd.DataFrame) -> pd.Series:
    return d.mhz.between(3.0, 3.6) & d.km.between(180, 300) & ((d.km > 228) | (d.east > -2))


class Net:
    """A square net of launch directions; triangles of it whose landing points enclose the sounder give the echoes."""

    def __init__(self, reach: float = 0.2, n: int = 17) -> None:
        import cupy as cp

        self.cp, self.kernel = cp, cp.ElementwiseKernel("float32 f, float32 l, float32 m, float32 t, raw float32 P", "float32 X, float32 Y, float32 R", _KERNEL, "shoot")
        u = np.linspace(-reach, reach, n)
        self.lm = np.stack([v.ravel() for v in np.meshgrid(u, u, indexing="ij")])
        i = np.arange(n * n).reshape(n, n)
        a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, 1:]))
        self.corners = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])

    def echoes(self, medium: np.ndarray, mhz, minute) -> tuple[np.ndarray, ...]:
        """Index of the case, east and north angle (degrees) and virtual height of every echo."""
        cp = self.cp
        jobs = np.broadcast_arrays(np.asarray(mhz, float)[:, None], self.lm[0], self.lm[1], np.asarray(minute, float)[:, None])
        X, Y, R = (cp.asnumpy(v) for v in self.kernel(*(cp.asarray(np.ascontiguousarray(v, np.float32)) for v in jobs), cp.asarray(medium)))
        p = np.stack([X, Y], -1)[:, self.corners]
        o, e, h = p[:, :, 0], p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0]
        with np.errstate(all="ignore"):
            size = e[..., 0] * h[..., 1] - h[..., 0] * e[..., 1]
            u, v = (h[..., 0] * o[..., 1] - o[..., 0] * h[..., 1]) / size, (o[..., 0] * e[..., 1] - e[..., 0] * o[..., 1]) / size
            case, j = np.nonzero((u >= 0) & (v >= 0) & (u + v <= 1))
        q, u, v = self.corners[j], u[case, j], v[case, j]
        mix = lambda a: a[0] * (1 - u - v) + a[1] * u + a[2] * v  # noqa: E731
        east, north = (np.degrees(np.arcsin(mix(one[q].T))) for one in self.lm)
        return case, east, north, mix(R[case[:, None], q].T)


def pack(p, base: w.Layers) -> np.ndarray:
    size, along, azimuth, up, period, phase, width, *slope = p
    k, a = 2 * np.pi / along, np.radians(azimuth)
    return np.array([*np.ravel(base.layers), *slope, size, k * np.sin(a), k * np.cos(a), 2 * np.pi / up, 2 * np.pi / period, np.radians(phase), width], np.float32)


def medium(p, base: w.Layers, minute: float = 0.0) -> w.PerturbedMedium:
    """The same wave and slope for the ray tracer of skymamba, `minute` after 20:00 UT."""
    size, along, azimuth, up, period, phase, width, *slope = p
    wave = w.TravellingWave(size, along, 60 * period, *w.SITE, tilt_deg=float(np.degrees(np.arctan(along / up))), reference_km=250.0, phase_deg=phase - 360 * minute / period, azimuth_deg=azimuth, envelope_km=(HEART, width))
    return w.PerturbedMedium(w.Sloping(layers=base, low=tuple(slope[:2]), high=tuple(slope[2:])), [wave])


def fitted() -> list[float]:
    kept = json.loads(WAVE.read_text())
    return [kept[k] for k in NAMES]


def targets() -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd.read_csv(EAST).assign(t=lambda d: d.minute - NOON)
    d = strongest(pd.read_csv(ANGLES))
    one = pd.DataFrame([(f, *d.loc[abs(d.mhz - f) < 0.12, ["east", "north"]].median()) for f in AT], columns=["mhz", "east", "north"]).dropna()
    return e[(e.t.abs() <= SPAN) & (e.t % 2 == 0)], one


def apart(p, net: Net, base: w.Layers, e: pd.DataFrame, one: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Miss of each target in degrees, and how many echoes there are too many."""
    case, east, north, _ = net.echoes(pack(p, base), np.r_[e.mhz, one.mhz], np.r_[e.t, 0 * one.mhz])
    n = len(e)
    a, b, late = np.full(n, MOST), np.full(len(one), MOST), case >= n
    np.minimum.at(a, case[~late], abs(east[~late] - e.east.to_numpy()[case[~late]]))
    i = case[late] - n
    np.minimum.at(b, i, np.hypot(east[late] - one.east.to_numpy()[i], north[late] - one.north.to_numpy()[i]))
    return a, b, len(case) - len(np.unique(case))


def main(seed: str = "4", seconds: str = "60") -> None:
    warnings.simplefilter("ignore")
    net, base, (e, one) = Net(), layers(), targets()
    start = time.time()

    def cost(p):
        a, b, more = apart(p, net, base, e, one)
        return a.mean() + b.mean() + more / (len(a) + len(b))

    r = differential_evolution(cost, LIMITS, popsize=10, maxiter=100000, seed=int(seed), tol=1e-7, mutation=(0.4, 0.9), recombination=0.8, polish=False,
                               callback=lambda x, convergence=0: time.time() - start > float(seconds))  # fmt: skip
    a, b, more = apart(r.x, net, base, e, one)
    still = apart(np.r_[0.0, r.x[1:]], net, base, e, one)
    out = dict(zip(NAMES, np.round(r.x, 4).tolist())) | {"cost": round(r.fun, 4), "speed_m_s": round(r.x[1] / r.x[4] / 0.06), "median_miss_deg": [round(float(np.median(v)), 2) for v in (a, b)],
                                                         "without_wave_deg": [round(float(np.median(v)), 2) for v in still[:2]], "extra_echoes": more, "seed": int(seed)}  # fmt: skip
    print(out)
    WAVE.with_name(f"wave_{seed}.json").write_text(json.dumps(out, indent=1))


def best() -> None:
    """Keep the best of all seeds, with the range of those nearly as good."""
    runs = sorted((json.loads(f.read_text()) for f in HERE.glob("wave_[0-9]*.json")), key=lambda o: o["cost"])
    near = [o for o in runs if o["cost"] < 1.1 * runs[0]["cost"]]
    out = runs[0] | {"runs": len(runs), "near": len(near), "range": {k: [min(o[k] for o in near), max(o[k] for o in near)] for k in (*NAMES, "speed_m_s")}}
    WAVE.write_text(json.dumps(out, indent=1))
    print(WAVE.read_text())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"layers": fit_layers, "best": best}[sys.argv[1]]() if sys.argv[1] in ("layers", "best") else main(*sys.argv[1:])
