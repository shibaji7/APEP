"""Write jgr_idealized_tid_raytrace_config_meridional.toml from the original config.

Wave vectors are rotated to ~north-south (unit vectors, config lambda = effective
lambda of the original run), amplitudes are set from per-layer slopes (dz/dy), the
duct/depletion are widened/weakened and elongated along y, and a sounder-like
"dense_sweep" block is added.  Edit SLOPES / BLOBS below (or pass --slopes as TOML)
and re-run to retune; nothing else is touched.
"""
import argparse
import tomllib
from pathlib import Path

import numpy as np
import settings  # beside this script

HERE = Path(__file__).resolve().parent
BASE = HERE / "jgr_idealized_tid_raytrace_config.toml"
OUT = HERE / "jgr_idealized_tid_raytrace_config_meridional.toml"

# layer height slope dz/dy of each wave component (amp = slope * lambda / 2 pi)
SLOPES = {"e": 0.25, "f1": 0.08, "f2a": 0.08, "f2b": 0.08}
# direction of each wave vector, degrees from east (x); 90 = due north
DIRECTIONS = {"e": 92, "f1": 100, "f2a": 80, "f2b": 95, "fp": 110}
LAMBDAS = {"e": 150.0, "f1": 153.0, "f2a": 252.0, "f2b": 121.0, "fp": 275.0}
BLOBS = {
    "duct": dict(amp=0.10, x0_km=4.0, y0_km=-14.0, x_width_km=30.0, y_width_km=60.0),
    "depletion": dict(amp=0.08, x0_km=-4.0, y0_km=18.0, x_width_km=30.0, y_width_km=55.0),
}
DENSE = dict(
    frequencies_mhz=[1.6, 1.9, 2.2, 2.5, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2],
    azimuth_step_deg=10.0,
    elevation_ranges_deg=[dict(start=76.0, stop=88.0, step=0.25), dict(start=88.2, stop=89.9, step=0.2)],
    home_km=20.0,
)


def unit(theta):
    t = np.deg2rad(theta)
    return round(float(np.cos(t)), 3), round(float(np.sin(t)), 3)


def build(slopes, fp_amp_mhz=0.35):
    amp = lambda key: round(slopes[key] * LAMBDAS[key] / (2 * np.pi), 2)
    c = settings.load(BASE)
    ion = c["ionosphere"]
    ion["e"].update(tid_amp_km=amp("e"), tid_wavelength_km=LAMBDAS["e"])
    ion["e"]["kx"], ion["e"]["ky"] = unit(DIRECTIONS["e"])
    ion["f1"].update(tid_amp_km=amp("f1"), tid_wavelength_km=LAMBDAS["f1"])
    ion["f1"]["kx"], ion["f1"]["ky"] = unit(DIRECTIONS["f1"])
    f2 = ion["f2"]
    f2.update(tid1_amp_km=amp("f2a"), tid1_wavelength_km=LAMBDAS["f2a"],
              tid2_amp_km=amp("f2b"), tid2_wavelength_km=LAMBDAS["f2b"],
              fp_tid_amp_mhz=fp_amp_mhz, fp_tid_wavelength_km=LAMBDAS["fp"])
    f2["tid1_kx"], f2["tid1_ky"] = unit(DIRECTIONS["f2a"])
    f2["tid2_kx"], f2["tid2_ky"] = unit(DIRECTIONS["f2b"])
    f2["fp_tid_kx"], f2["fp_tid_ky"] = unit(DIRECTIONS["fp"])
    for name, cfg in BLOBS.items():
        ion[name].update(cfg)
    c["raytrace"]["focused_homing"]["enabled"] = False
    c["raytrace"]["sideview_frequency_mhz"] = 4.2
    c["dense_sweep"] = DENSE
    c["plots"].update(
        sideview_path="FigureRT_Idealized_TID_sideview_meridional.png",
        locations_path="FigureRT_Idealized_TID_locations_meridional.png",
        ef_reflection_path="FigureRT_Idealized_TID_EF_reflection_locations_meridional.png",
    )
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slopes", default=None, help='TOML, e.g. \'{e = 0.15}\' (merged into SLOPES)')
    ap.add_argument("--fp-amp", type=float, default=0.35)
    a = ap.parse_args()
    sl = {**SLOPES, **(tomllib.loads(f"x = {a.slopes}")["x"] if a.slopes else {})}
    settings.save(build(sl, a.fp_amp), OUT)
    print("wrote", OUT.name, "slopes", sl, "fp_amp", a.fp_amp)
