"""
Meridional-TID variant of the idealized NVIS ray-trace figures.

Same model and plotting code as jgr_idealized_tid_raytrace.py and
FigureRT_Idealized_TID_EF_reflection_locations.py, but driven by
jgr_idealized_tid_raytrace_config_meridional.json (TID wave vectors rotated to
~north-south, narrower duct/depletion, optional E-layer corrugation, smaller
amplitudes) so that reflection points are confined in XL and extended in YL,
as in the WI937 VIPIR echo-location distributions.

Everything is written next to, never over, the original outputs:

    manuscript_figures/jgr/idealized_tid_raytrace_runs_meridional/
    manuscript_figures/jgr/idealized_tid_ef_reflection_dense_runs_meridional/
    manuscript_figures/jgr/FigureRT_Idealized_TID_sideview_meridional.png
    manuscript_figures/jgr/FigureRT_Idealized_TID_EF_reflection_locations_meridional.png

The dense mode is a *sounder-like* sweep: near-vertical rays only (config
"dense_sweep"), frequencies traced in parallel, and only rays that return within
"home_km" of the station are kept as echoes.

Modes
-----
trial     trace the side-view frequency only and report the XL/YL spread
sideview  trace the side-view frequency and make the side-view figure
dense     dense E/F reflection sweep and the reflection-location figure
all       sideview + dense
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import apep.jgr.FigureRT_Idealized_TID_EF_reflection_locations as ef
import apep.jgr.jgr_idealized_tid_raytrace as rt

CONFIG_PATH = rt.SCRIPT_DIR / "jgr_idealized_tid_raytrace_config_meridional.json"
RUN_DIR = rt.OUTPUT_DIR / "idealized_tid_raytrace_runs_meridional"
EF_RUN_DIR = rt.OUTPUT_DIR / "idealized_tid_ef_reflection_dense_runs_meridional"


def redirect_outputs(config):
    """Point both modules' output locations at the *_meridional paths."""
    rt.RUN_DIR = RUN_DIR
    rt.RUN_CONFIG_COPY = RUN_DIR / "jgr_idealized_tid_raytrace_config_used.json"
    ef.RUN_DIR = EF_RUN_DIR
    ef.SUMMARY_PATH = EF_RUN_DIR / "FigureRT_Idealized_TID_EF_reflection_locations_dense.csv"
    ef.CONFIG_COPY_PATH = EF_RUN_DIR / "FigureRT_Idealized_TID_EF_reflection_locations_config.json"
    ef.FIGURE_PATH = rt.OUTPUT_DIR / config["plots"]["ef_reflection_path"]


def robust_sigma(values):
    q = np.nanpercentile(values, [16, 84])
    return 0.5 * (q[1] - q[0])


def spread_report(summary, label, xcol="x_turn_km", ycol="y_turn_km", lim=150.0):
    """sigma_x, sigma_y and their ratio (16-84 percentile) of reflection points."""
    for region in ("E", "F"):
        d = summary[(summary["region"] == region) & (summary[xcol].abs() <= lim) & (summary[ycol].abs() <= lim)]
        if len(d) < 5:
            print(f"  {label} {region}: n={len(d)} (too few)")
            continue
        sx, sy = robust_sigma(d[xcol]), robust_sigma(d[ycol])
        print(f"  {label} {region}: n={len(d):4d}  sigma_x={sx:5.1f} km  sigma_y={sy:5.1f} km  ratio={sx / sy:.2f}")


_MODEL = {}


def _dense_frequency(task):
    """Trace one frequency of the dense sweep (runs in a worker process)."""
    config, freq_mhz, ray_specs, id0 = task
    if "rt" not in _MODEL:
        _MODEL["rt"] = rt.build_idealized_rt(config)
    model, rt_cfg, rows = _MODEL["rt"], config["raytrace"], []
    for ray_id, (elev, az) in enumerate(ray_specs):
        ray = model.oblique_trace(
            freq_hz=float(freq_mhz) * 1e6, elevation_deg=float(elev), azimuth_deg=float(az),
            coordinate_system="cartesian", solver="hamiltonian", x0_km=0.0, y0_km=0.0, z0_km=0.0,
            s_max_km=float(rt_cfg["s_max_km"]), max_step_km=float(rt_cfg["max_step_km"]), mode="O",
        )
        if str(ray.status) != "ground":
            continue
        x, y, z = (np.asarray(a, dtype=float) for a in (ray.x_km, ray.y_km, ray.z_km))
        if x.size == 0:
            continue
        k = int(np.nanargmax(z))
        region = rt.region_from_height(float(z[k]), config)
        if region not in {"E", "F"}:
            continue
        _, fp = ef.nearest_plasma_values(model, float(x[k]), float(y[k]), float(z[k]))
        rows.append(dict(
            freq_mhz=float(freq_mhz), ray_id=id0 + ray_id, elevation_deg=float(elev), azimuth_deg=float(az),
            region=region, x_turn_km=float(x[k]), y_turn_km=float(y[k]), z_turn_km=float(z[k]),
            x_ground_km=float(x[-1]), y_ground_km=float(y[-1]),
            ground_dist_km=float(np.hypot(x[-1], y[-1])), fp_turn_mhz=float(fp),
        ))
    return rows


def dense_ray_specs(sweep):
    az = np.arange(0.0, 360.0, float(sweep["azimuth_step_deg"]))
    el = []
    for spec in sweep["elevation_ranges_deg"]:
        el.extend(np.arange(spec["start"], spec["stop"] + 1e-6, spec["step"]))
    return [(round(float(e), 3), round(float(a), 3)) for e in el for a in az]


def run_dense(config, processes=20):
    sweep = config["dense_sweep"]
    EF_RUN_DIR.mkdir(parents=True, exist_ok=True)
    ray_specs = dense_ray_specs(sweep)
    freqs = [float(f) for f in sweep["frequencies_mhz"]]
    print(f"Dense sweep: {len(freqs)} frequencies x {len(ray_specs)} rays on {processes} processes", flush=True)
    # split every frequency's rays into chunks so all processes stay busy
    n_chunks = max(1, processes // len(freqs))
    size = -(-len(ray_specs) // n_chunks)
    tasks = [(config, f, ray_specs[i:i + size], i) for f in freqs for i in range(0, len(ray_specs), size)]
    with Pool(min(processes, len(tasks))) as pool:
        results = pool.map(_dense_frequency, tasks, chunksize=1)
    summary = pd.DataFrame([row for rows in results for row in rows])
    summary.to_csv(ef.SUMMARY_PATH, index=False)
    print(f"Saved: {ef.SUMMARY_PATH} ({len(summary)} ground returns)", flush=True)
    return summary


def echo_subset(summary, config):
    """Rays returning within home_km of the station = what a sounder would see."""
    return summary[summary["ground_dist_km"] <= float(config["dense_sweep"]["home_km"])].copy()


def trace_sideview_frequency(config):
    model = rt.build_idealized_rt(config)
    freq = float(config["raytrace"]["sideview_frequency_mhz"])
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    rt.save_config_copy(config)
    summary = rt.trace_frequency(model, config, freq)
    near = summary[summary["near_station"]]
    print(f"{freq:.2f} MHz: {len(summary)} rays, {len(near)} near-station ground returns")
    if len(near):
        print(f"  near-station azimuth range {near.azimuth_deg.min():.0f}-{near.azimuth_deg.max():.0f} deg, "
              f"elevation {near.elevation_deg.min():.1f}-{near.elevation_deg.max():.1f} deg")
    spread_report(summary[summary["status"] == "ground"], f"{freq:.2f} MHz ground returns")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="all", choices=["trial", "sideview", "dense", "all"])
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--processes", type=int, default=20)
    parser.add_argument("--replot", action="store_true", help="dense: reuse the saved sweep, only re-filter/plot")
    args = parser.parse_args()

    config = rt.load_or_create_config(Path(args.config))
    redirect_outputs(config)
    print(f"Config: {args.config}")

    if args.mode == "trial":
        trace_sideview_frequency(config)
        return
    if args.mode in {"sideview", "all"}:
        trace_sideview_frequency(config)
        rt.plot_sideview(config)
    if args.mode in {"dense", "all"}:
        if args.replot and ef.SUMMARY_PATH.exists():
            summary = pd.read_csv(ef.SUMMARY_PATH)
        else:
            summary = run_dense(config, args.processes)
        echoes = echo_subset(summary, config)
        print(f"{len(echoes)} of {len(summary)} ground returns land within {config['dense_sweep']['home_km']} km")
        if len(echoes):
            ef.plot_dense_summary(config, echoes)
        print("Reflection-point spread (compare VIPIR: sigma_x/sigma_y ~0.15-0.45):")
        spread_report(echoes, "echoes", lim=50.0)


if __name__ == "__main__":
    main()
