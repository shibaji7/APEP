"""
Dense E/F-region reflection-location sweep for idealized TID raytracing.

This script is intentionally separate from jgr_idealized_tid_raytrace.py. It
uses the same idealized ionosphere/config, but runs a denser frequency and
azimuth sweep for a compact one-row figure:

    (A) E-region reflection points for ground-return rays
    (B) F-region reflection points for ground-return rays

Points are color coded by local plasma frequency at the reflection point.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

from apep.jgr.jgr_idealized_tid_raytrace import (
    CONFIG_PATH,
    OUTPUT_DIR,
    build_idealized_rt,
    load_or_create_config,
    plasma_freq_mhz,
    region_from_height,
)
from apep.jgr.style import apply_jgr_style


RUN_DIR = OUTPUT_DIR / "idealized_tid_ef_reflection_dense_runs"
SUMMARY_PATH = RUN_DIR / "FigureRT_Idealized_TID_EF_reflection_locations_dense.csv"
CONFIG_COPY_PATH = RUN_DIR / "FigureRT_Idealized_TID_EF_reflection_locations_config.json"
FIGURE_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_EF_reflection_locations.png"

DENSE_SWEEP = {
    "frequency_start_mhz": 2.0,
    "frequency_stop_mhz": 10.0,
    "frequency_step_mhz": 0.3,
    "azimuth_start_deg": 0.0,
    "azimuth_stop_deg": 345.0,
    "azimuth_step_deg": 15.0,
    "elevation_ranges_deg": [
        {"start": 75.0, "stop": 87.0, "step": 4.0},
        {"start": 88.0, "stop": 89.0, "step": 1.0},
    ],
}


def dense_frequencies():
    values = np.arange(
        DENSE_SWEEP["frequency_start_mhz"],
        DENSE_SWEEP["frequency_stop_mhz"] + 0.001,
        DENSE_SWEEP["frequency_step_mhz"],
    )
    values = np.round(values, 2)
    if not np.isclose(values[-1], DENSE_SWEEP["frequency_stop_mhz"]):
        values = np.r_[values, DENSE_SWEEP["frequency_stop_mhz"]]
    return values


def dense_ray_specs():
    azimuths = np.arange(
        DENSE_SWEEP["azimuth_start_deg"],
        DENSE_SWEEP["azimuth_stop_deg"] + 0.001,
        DENSE_SWEEP["azimuth_step_deg"],
    )
    elevations = []
    for spec in DENSE_SWEEP["elevation_ranges_deg"]:
        elevations.extend(np.arange(spec["start"], spec["stop"] + 0.001, spec["step"]))
    return [(float(elev), float(az % 360.0)) for elev in elevations for az in azimuths]


def nearest_plasma_values(rt, x_km, y_km, z_km):
    profile = rt.profile
    station_lat = rt.profile.lats[len(rt.profile.lats) // 2]
    station_lon = rt.profile.lons[len(rt.profile.lons) // 2]

    km_per_deg_lat = 111.32
    km_per_deg_lon = km_per_deg_lat * np.cos(np.deg2rad(station_lat))
    x_axis = (np.asarray(profile.lons, dtype=float) - station_lon) * km_per_deg_lon
    y_axis = (np.asarray(profile.lats, dtype=float) - station_lat) * km_per_deg_lat
    z_axis = np.asarray(profile.alts_km, dtype=float)

    ix = int(np.nanargmin(np.abs(x_axis - x_km)))
    iy = int(np.nanargmin(np.abs(y_axis - y_km)))
    iz = int(np.nanargmin(np.abs(z_axis - z_km)))
    ne_m3 = float(profile.ne_m3[iy, ix, iz])
    return ne_m3, float(plasma_freq_mhz(ne_m3))


def run_dense_sweep(config):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_COPY_PATH.write_text(
        json.dumps({"base_config": config, "dense_sweep": DENSE_SWEEP}, indent=2) + "\n"
    )

    rt = build_idealized_rt(config)
    rt_cfg = config["raytrace"]
    rows = []
    ray_specs = dense_ray_specs()
    frequencies = dense_frequencies()

    for freq_mhz in frequencies:
        print(f"Tracing {freq_mhz:.2f} MHz: {len(ray_specs)} rays", flush=True)
        n_before = len(rows)
        for ray_id, (elev, az) in enumerate(ray_specs):
            ray = rt.oblique_trace(
                freq_hz=float(freq_mhz) * 1e6,
                elevation_deg=float(elev),
                azimuth_deg=float(az),
                coordinate_system="cartesian",
                solver="hamiltonian",
                x0_km=0.0,
                y0_km=0.0,
                z0_km=0.0,
                s_max_km=float(rt_cfg["s_max_km"]),
                max_step_km=float(rt_cfg["max_step_km"]),
                mode="O",
            )
            if str(ray.status) != "ground":
                continue

            x = np.asarray(ray.x_km, dtype=float)
            y = np.asarray(ray.y_km, dtype=float)
            z = np.asarray(ray.z_km, dtype=float)
            if x.size == 0:
                continue

            k_apex = int(np.nanargmax(z))
            x_turn = float(x[k_apex])
            y_turn = float(y[k_apex])
            z_turn = float(z[k_apex])
            region = region_from_height(z_turn, config)
            if region not in {"E", "F"}:
                continue

            ne_m3, fp_mhz = nearest_plasma_values(rt, x_turn, y_turn, z_turn)
            rows.append(
                {
                    "freq_mhz": float(freq_mhz),
                    "ray_id": ray_id,
                    "elevation_deg": float(elev),
                    "azimuth_deg": float(az),
                    "region": region,
                    "x_turn_km": x_turn,
                    "y_turn_km": y_turn,
                    "z_turn_km": z_turn,
                    "x_ground_km": float(x[-1]),
                    "y_ground_km": float(y[-1]),
                    "ground_dist_km": float(np.hypot(x[-1], y[-1])),
                    "ne_turn_m3": ne_m3,
                    "fp_turn_mhz": fp_mhz,
                }
            )
        pd.DataFrame(rows).to_csv(SUMMARY_PATH, index=False)
        print(f"  kept {len(rows) - n_before} ground-return reflections; saved {len(rows)} total", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"Saved: {SUMMARY_PATH}", flush=True)
    print(summary.groupby(["region", "freq_mhz"]).size().to_string() if not summary.empty else "No ground-return rows.", flush=True)
    return summary


def load_dense_summary():
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing {SUMMARY_PATH}. Run with mode='run' or 'all' first.")
    return pd.read_csv(SUMMARY_PATH)


def plot_dense_summary(config, summary):
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)
    plot_cfg = config["plots"]
    regions = [("E", "E-region reflection points"), ("F", "F-region reflection points")]
    data = summary.loc[summary["region"].isin(["E", "F"])].copy()
    if data.empty:
        raise ValueError("No E/F ground-return reflection points to plot.")

    norm = Normalize(vmin=2.0, vmax=5.0)
    cmap = plt.get_cmap(plot_cfg.get("cmap", "PuOr"))

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.95), sharex=True, sharey=True)
    mesh = None
    for i, (ax, (region, title)) in enumerate(zip(axes, regions)):
        subset = data.loc[data["region"] == region]
        mesh = ax.scatter(
            subset["x_turn_km"],
            subset["y_turn_km"],
            c=subset["fp_turn_mhz"],
            s=7,
            cmap=cmap,
            norm=norm,
            alpha=0.82,
            linewidths=0,
        )
        ax.axhline(0, color="0.35", lw=0.6, ls="--")
        ax.axvline(0, color="0.35", lw=0.6, ls="--")
        ax.set_title(title, fontsize=10)
        ax.text(0.04, 0.90, f"({chr(65 + i)})", transform=ax.transAxes, fontsize=12)
        ax.set_xlim(plot_cfg["xlim_km"])
        ax.set_ylim(plot_cfg["ylim_km"])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("XL (east, km)")
        ax.tick_params(direction="in", which="both", top=True, right=True)
        ax.minorticks_on()
    axes[0].set_ylabel("YL (north, km)")

    cax = fig.add_axes([0.905, 0.31, 0.018, 0.43])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(r"Reflection $f_p$ [MHz]")
    cb.set_ticks(np.arange(2.0, 5.1, 1.0))
    fig.suptitle("Ground-return reflection points by ionospheric region", y=0.965)
    fig.subplots_adjust(left=0.085, right=0.875, bottom=0.16, top=0.80, wspace=0.01, hspace=0.08)
    fig.savefig(FIGURE_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved: {FIGURE_PATH}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["all", "run", "plot"],
        help="run traces, plot saved dense traces, or do both.",
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Base JSON config from jgr_idealized_tid_raytrace.py.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_or_create_config(Path(args.config))
    summary = None
    if args.mode in {"all", "run"}:
        summary = run_dense_sweep(config)
    if args.mode in {"all", "plot"}:
        if summary is None:
            summary = load_dense_summary()
        plot_dense_summary(config, summary)


if __name__ == "__main__":
    main()
