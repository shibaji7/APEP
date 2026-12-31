"""
Idealized 3-D NVIS raytrace through TID-structured ionosphere.

The workflow is parameter driven:

1. A JSON file stores the run/model/plot parameters.
2. Raytraces are saved per frequency.
3. Figures are generated from the saved raytrace files.

Examples
--------
Run the sweep and make figures:
    python apep/jgr/jgr_idealized_tid_raytrace.py all

Only run raytraces:
    python apep/jgr/jgr_idealized_tid_raytrace.py run

Only regenerate figures from saved runs:
    python apep/jgr/jgr_idealized_tid_raytrace.py plot
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.colors import Normalize

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

TRACE_ROOT = Path("/home/chakras4/Research/CodeBase/skymamba/compat")
if str(TRACE_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACE_ROOT))

from hfpytrace.model.rt3d import RT3D, RT3DProfile

from apep.jgr.style import apply_jgr_style


logger.remove()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "manuscript_figures" / "jgr"
RUN_DIR = OUTPUT_DIR / "idealized_tid_raytrace_runs"
CONFIG_PATH = SCRIPT_DIR / "jgr_idealized_tid_raytrace_config.json"
RUN_CONFIG_COPY = RUN_DIR / "jgr_idealized_tid_raytrace_config_used.json"


DEFAULT_CONFIG = {
    "station": {
        "lat": 37.94,
        "lon": -75.58,
        "event_time_utc": "2024-04-08T19:20:00",
    },
    "grid": {
        "x_min_km": -220.0,
        "x_max_km": 220.0,
        "x_count": 177,
        "y_min_km": -220.0,
        "y_max_km": 220.0,
        "y_count": 177,
        "z_min_km": 0.0,
        "z_max_km": 600.0,
        "z_count": 181,
    },
    "ionosphere": {
        "floor_fp_mhz": 1.05,
        "min_fp_mhz": 0.75,
        "e": {"fp_mhz": 2.60, "height_km": 108.0, "width_km": 18.0},
        "f1": {
            "fp_mhz": 2.45,
            "height_km": 205.0,
            "width_km": 34.0,
            "tid_amp_km": 18.0,
            "tid_wavelength_km": 120.0,
            "kx": 0.70,
            "ky": -0.35,
        },
        "f2": {
            "base_fp_mhz": 5.35,
            "fp_tid_amp_mhz": 0.35,
            "height_km": 310.0,
            "width_km": 62.0,
            "tid1_amp_km": 42.0,
            "tid1_wavelength_km": 190.0,
            "tid1_kx": 0.70,
            "tid1_ky": 0.28,
            "tid2_amp_km": 18.0,
            "tid2_wavelength_km": 115.0,
            "tid2_kx": -0.25,
            "tid2_ky": 0.92,
            "fp_tid_wavelength_km": 240.0,
            "fp_tid_kx": 0.35,
            "fp_tid_ky": -0.80,
        },
        "duct": {
            "amp": 0.18,
            "x0_km": 22.0,
            "y0_km": -14.0,
            "z0_km": 250.0,
            "x_width_km": 34.0,
            "y_width_km": 42.0,
            "z_width_km": 75.0,
        },
        "depletion": {
            "amp": 0.13,
            "x0_km": -36.0,
            "y0_km": 18.0,
            "z0_km": 305.0,
            "x_width_km": 40.0,
            "y_width_km": 36.0,
            "z_width_km": 85.0,
        },
    },
    "raytrace": {
        "frequencies_mhz": [
            2.30,
            3.60,
            4.20,
            5.15,
            6.15,
            7.15,
            8.15,
            9.15,
            10.15,
            11.15,
            12.15,
            13.15,
            14.15,
            15.15,
        ],
        "sideview_frequency_mhz": 5.15,
        "home_limit_km": 10.0,
        "s_max_km": 900.0,
        "max_step_km": 2.5,
        "azimuth_centers_deg": [0.0, 90.0, 180.0, 270.0],
        "azimuth_width_deg": 10.0,
        "azimuth_step_deg": 5.0,
        "elevation_ranges_deg": [
            {"start": 75.0, "stop": 87.0, "step": 2.0},
            {"start": 88.0, "stop": 89.5, "step": 0.5},
        ],
        "sweep_sampling": {
            "azimuth_width_deg": 10.0,
            "azimuth_step_deg": 10.0,
            "elevation_ranges_deg": [
                {"start": 75.0, "stop": 87.0, "step": 4.0},
                {"start": 88.0, "stop": 89.0, "step": 1.0},
            ],
        },
        "focused_homing": {
            "enabled": True,
            "azimuth_start_deg": 274.0,
            "azimuth_stop_deg": 284.0,
            "azimuth_step_deg": 1.0,
            "elevation_start_deg": 88.1,
            "elevation_stop_deg": 88.9,
            "elevation_step_deg": 0.1,
        },
    },
    "classification": {
        "e_region_min_km": 80.0,
        "e_region_max_km": 200.0,
        "f_region_min_km": 200.0,
        "f_region_max_km": 600.0,
        "remove_downward_incomplete_from_plots": True,
    },
    "plots": {
        "sideview_path": "FigureRT_Idealized_TID_sideview.png",
        "locations_path": "FigureRT_Idealized_TID_locations.png",
        "ef_reflection_path": "FigureRT_Idealized_TID_EF_reflection_locations.png",
        "xlim_km": [-150.0, 150.0],
        "ylim_km": [-150.0, 150.0],
        "height_ylim_km": [-80.0, 600.0],
        "fp_vmin_mhz": 1.0,
        "fp_vmax_mhz": 5.0,
        "cmap": "PuOr",
    },
}


def plasma_freq_mhz(ne_m3):
    return 8.98e-6 * np.sqrt(np.asarray(ne_m3, dtype=float))


def ne_from_fp_mhz(fp_mhz):
    return (np.asarray(fp_mhz, dtype=float) / 8.98e-6) ** 2


def local_axes_to_latlon(x_km, y_km, lat0, lon0):
    km_per_deg_lat = 111.32
    km_per_deg_lon = km_per_deg_lat * np.cos(np.deg2rad(lat0))
    lats = lat0 + np.asarray(y_km) / km_per_deg_lat
    lons = lon0 + np.asarray(x_km) / km_per_deg_lon
    return lats, lons


def latlon_to_local_axes(lats, lons, lat0, lon0):
    km_per_deg_lat = 111.32
    km_per_deg_lon = km_per_deg_lat * np.cos(np.deg2rad(lat0))
    y_km = (np.asarray(lats, dtype=float) - lat0) * km_per_deg_lat
    x_km = (np.asarray(lons, dtype=float) - lon0) * km_per_deg_lon
    return x_km, y_km


def merge_defaults(default, user):
    merged = default.copy()
    for key, value in user.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_defaults(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_or_create_config(path=CONFIG_PATH):
    if not path.exists():
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n")
        return DEFAULT_CONFIG.copy()
    with path.open("r") as fh:
        user_config = json.load(fh)
    config = merge_defaults(DEFAULT_CONFIG, user_config)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def save_config_copy(config):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    RUN_CONFIG_COPY.write_text(json.dumps(config, indent=2) + "\n")


def float_tag(value):
    return f"{float(value):05.2f}".replace(".", "p")


def summary_path(freq_mhz):
    return RUN_DIR / f"ray_summary_{float_tag(freq_mhz)}MHz.csv"


def paths_path(freq_mhz):
    return RUN_DIR / f"ray_paths_{float_tag(freq_mhz)}MHz.npz"


def output_path(config, key):
    return OUTPUT_DIR / config["plots"][key]


def build_idealized_rt(config):
    station = config["station"]
    grid = config["grid"]
    ion = config["ionosphere"]
    lat0 = float(station["lat"])
    lon0 = float(station["lon"])

    x_km = np.linspace(grid["x_min_km"], grid["x_max_km"], int(grid["x_count"]))
    y_km = np.linspace(grid["y_min_km"], grid["y_max_km"], int(grid["y_count"]))
    z_km = np.linspace(grid["z_min_km"], grid["z_max_km"], int(grid["z_count"]))
    lats, lons = local_axes_to_latlon(x_km, y_km, lat0, lon0)
    yy, xx, zz = np.meshgrid(y_km, x_km, z_km, indexing="ij")

    floor = ne_from_fp_mhz(ion["floor_fp_mhz"])
    e = ion["e"]
    # Optional E-layer corrugation (absent from the original config -> flat layer).
    e_h = e["height_km"] + e.get("tid_amp_km", 0.0) * np.sin(
        2.0 * np.pi * (e.get("kx", 0.0) * xx + e.get("ky", 1.0) * yy) / e.get("tid_wavelength_km", 150.0)
    )
    e_layer = ne_from_fp_mhz(e["fp_mhz"]) * np.exp(-((zz - e_h) / e["width_km"]) ** 2)

    f1_cfg = ion["f1"]
    f1_h = f1_cfg["height_km"] + f1_cfg["tid_amp_km"] * np.sin(
        2.0 * np.pi * (f1_cfg["kx"] * xx + f1_cfg["ky"] * yy) / f1_cfg["tid_wavelength_km"]
    )
    f1 = ne_from_fp_mhz(f1_cfg["fp_mhz"]) * np.exp(-((zz - f1_h) / f1_cfg["width_km"]) ** 2)

    f2_cfg = ion["f2"]
    f2_h = (
        f2_cfg["height_km"]
        + f2_cfg["tid1_amp_km"]
        * np.sin(2.0 * np.pi * (f2_cfg["tid1_kx"] * xx + f2_cfg["tid1_ky"] * yy) / f2_cfg["tid1_wavelength_km"])
        + f2_cfg["tid2_amp_km"]
        * np.sin(2.0 * np.pi * (f2_cfg["tid2_kx"] * xx + f2_cfg["tid2_ky"] * yy) / f2_cfg["tid2_wavelength_km"])
    )
    f2_peak = f2_cfg["base_fp_mhz"] + f2_cfg["fp_tid_amp_mhz"] * np.sin(
        2.0 * np.pi * (f2_cfg["fp_tid_kx"] * xx + f2_cfg["fp_tid_ky"] * yy) / f2_cfg["fp_tid_wavelength_km"]
    )
    f2 = ne_from_fp_mhz(f2_peak) * np.exp(-((zz - f2_h) / f2_cfg["width_km"]) ** 2)

    duct_cfg = ion["duct"]
    duct = np.exp(
        -((xx - duct_cfg["x0_km"]) / duct_cfg["x_width_km"]) ** 2
        - ((yy - duct_cfg["y0_km"]) / duct_cfg["y_width_km"]) ** 2
    )
    dep_cfg = ion["depletion"]
    depletion = np.exp(
        -((xx - dep_cfg["x0_km"]) / dep_cfg["x_width_km"]) ** 2
        - ((yy - dep_cfg["y0_km"]) / dep_cfg["y_width_km"]) ** 2
    )

    ne = floor + e_layer + f1 + f2
    ne *= 1.0 + duct_cfg["amp"] * duct * np.exp(-((zz - duct_cfg["z0_km"]) / duct_cfg["z_width_km"]) ** 2)
    ne *= 1.0 - dep_cfg["amp"] * depletion * np.exp(-((zz - dep_cfg["z0_km"]) / dep_cfg["z_width_km"]) ** 2)
    ne = np.clip(ne, ne_from_fp_mhz(ion["min_fp_mhz"]), None)

    profile = RT3DProfile(
        lats=np.asarray(lats, dtype=float),
        lons=np.asarray(lons, dtype=float),
        alts_km=z_km,
        time=dt.datetime.fromisoformat(station["event_time_utc"]),
        ne_m3=ne,
        source="idealized_tid_layers",
    )
    return RT3D(profile=profile)


def azimuth_fan(centers, width_deg, step_deg):
    offsets = np.arange(-width_deg, width_deg + 0.001, step_deg)
    az = []
    for center in centers:
        az.extend(center + offsets)
    return np.mod(np.asarray(az, dtype=float), 360.0)


def ray_specs_from_config(config, use_sideview_sampling=False):
    rt_cfg = config["raytrace"]
    sampling = rt_cfg if use_sideview_sampling else rt_cfg.get("sweep_sampling", rt_cfg)
    azimuth_width = sampling.get("azimuth_width_deg", rt_cfg["azimuth_width_deg"])
    azimuth_step = sampling.get("azimuth_step_deg", rt_cfg["azimuth_step_deg"])
    elevation_ranges = sampling.get("elevation_ranges_deg", rt_cfg["elevation_ranges_deg"])
    azimuths = azimuth_fan(
        rt_cfg["azimuth_centers_deg"],
        azimuth_width,
        azimuth_step,
    )
    elevations = []
    for spec in elevation_ranges:
        elevations.extend(np.arange(spec["start"], spec["stop"] + 0.001, spec["step"]))
    ray_specs = {(round(float(elev), 3), round(float(az), 3)) for elev in elevations for az in azimuths}

    focus = rt_cfg.get("focused_homing", {})
    if use_sideview_sampling and focus.get("enabled", False):
        for elev in np.arange(focus["elevation_start_deg"], focus["elevation_stop_deg"] + 0.001, focus["elevation_step_deg"]):
            for az in np.arange(focus["azimuth_start_deg"], focus["azimuth_stop_deg"] + 0.001, focus["azimuth_step_deg"]):
                ray_specs.add((round(float(elev), 3), round(float(az), 3)))
    return sorted(ray_specs)


def region_from_height(z_turn_km, config):
    c = config["classification"]
    if c["e_region_min_km"] <= z_turn_km < c["e_region_max_km"]:
        return "E"
    if c["f_region_min_km"] <= z_turn_km <= c["f_region_max_km"]:
        return "F"
    return "other"


def trace_frequency(rt, config, freq_mhz):
    rt_cfg = config["raytrace"]
    home_limit_km = float(rt_cfg["home_limit_km"])
    use_sideview_sampling = np.isclose(float(freq_mhz), float(rt_cfg["sideview_frequency_mhz"]), atol=0.001)
    ray_specs = ray_specs_from_config(config, use_sideview_sampling=use_sideview_sampling)
    summaries = []
    paths = {}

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
        x = np.asarray(ray.x_km, dtype=float)
        y = np.asarray(ray.y_km, dtype=float)
        z = np.asarray(ray.z_km, dtype=float)
        if x.size == 0:
            continue

        k_apex = int(np.nanargmax(z))
        status = str(ray.status)
        final_z_km = float(z[-1])
        ground_dist = np.hypot(float(x[-1]), float(y[-1])) if status == "ground" else np.nan
        downward_incomplete = bool(status != "ground" and x.size > 2 and z[-1] < z[k_apex] - 5.0 and final_z_km < 150.0)
        region = region_from_height(float(z[k_apex]), config)
        path_key = f"ray_{ray_id:04d}"

        paths[f"{path_key}_x"] = x.astype(np.float32)
        paths[f"{path_key}_y"] = y.astype(np.float32)
        paths[f"{path_key}_z"] = z.astype(np.float32)
        summaries.append(
            {
                "ray_id": ray_id,
                "path_key": path_key,
                "freq_mhz": float(freq_mhz),
                "elevation_deg": float(elev),
                "azimuth_deg": float(az),
                "status": status,
                "region": region,
                "near_station": bool(status == "ground" and ground_dist <= home_limit_km),
                "downward_incomplete": downward_incomplete,
                "x_turn_km": float(x[k_apex]),
                "y_turn_km": float(y[k_apex]),
                "z_turn_km": float(z[k_apex]),
                "x_ground_km": float(x[-1]),
                "y_ground_km": float(y[-1]),
                "z_final_km": final_z_km,
                "ground_dist_km": ground_dist,
            }
        )

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(summary_path(freq_mhz), index=False)
    np.savez_compressed(paths_path(freq_mhz), **paths)
    return summary


def run_raytraces(config):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    save_config_copy(config)
    rt = build_idealized_rt(config)
    summaries = []
    for freq_mhz in config["raytrace"]["frequencies_mhz"]:
        print(f"Tracing {freq_mhz:.2f} MHz")
        summary = trace_frequency(rt, config, freq_mhz)
        summaries.append(summary)
        counts = summary["status"].value_counts().to_dict() if not summary.empty else {}
        near_station = int(summary["near_station"].sum()) if not summary.empty else 0
        print(f"  saved {len(summary)} rays; status={counts}; near_station={near_station}")

    all_summary = pd.concat(summaries, ignore_index=True)
    all_path = RUN_DIR / "ray_summary_all_frequencies.csv"
    all_summary.to_csv(all_path, index=False)
    print(f"Saved: {all_path}")
    return all_summary


def load_summary(freq_mhz):
    return pd.read_csv(summary_path(freq_mhz))


def load_paths(freq_mhz):
    return np.load(paths_path(freq_mhz))


def load_all_summaries(config):
    summaries = []
    for freq_mhz in config["raytrace"]["frequencies_mhz"]:
        path = summary_path(freq_mhz)
        if path.exists():
            summaries.append(pd.read_csv(path))
    if not summaries:
        raise FileNotFoundError(f"No per-frequency summaries found in {RUN_DIR}")
    return pd.concat(summaries, ignore_index=True)


def plot_mask(summary, config):
    if not config["classification"].get("remove_downward_incomplete_from_plots", True):
        return np.ones(len(summary), dtype=bool)
    return ~summary["downward_incomplete"].fillna(False).astype(bool).to_numpy()


def plot_sideview(config):
    freq_mhz = float(config["raytrace"]["sideview_frequency_mhz"])
    rt = build_idealized_rt(config)
    summary = load_summary(freq_mhz)
    paths = load_paths(freq_mhz)
    summary = summary.loc[plot_mask(summary, config)].copy()

    apply_jgr_style(fontsize=12, tick_size=11, line_width=1.0)
    station = config["station"]
    x_km, y_km = latlon_to_local_axes(rt.profile.lats, rt.profile.lons, station["lat"], station["lon"])
    z_km = np.asarray(rt.profile.alts_km, dtype=float)
    fp = plasma_freq_mhz(rt.profile.ne_m3)
    ix0 = int(np.nanargmin(np.abs(x_km)))
    iy0 = int(np.nanargmin(np.abs(y_km)))
    slices = [
        (x_km, fp[iy0, :, :].T, "XL side view", "Ground range, km", "x"),
        (y_km, fp[:, ix0, :].T, "YL side view", "Ground range, km", "y"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.25), sharey=True)
    mesh = None
    plot_cfg = config["plots"]
    norm = Normalize(vmin=plot_cfg["fp_vmin_mhz"], vmax=plot_cfg["fp_vmax_mhz"])
    for i, (ax, (axis, fp_slice, title, xlabel, side_key)) in enumerate(zip(axes, slices)):
        mesh = ax.pcolormesh(axis, z_km, fp_slice, cmap=plot_cfg["cmap"], norm=norm, shading="auto")
        for _, row in summary.loc[~summary["near_station"]].iterrows():
            key = row["path_key"]
            ax.plot(paths[f"{key}_{side_key}"], paths[f"{key}_z"], color="black", lw=0.45, ls="-", alpha=0.58, zorder=3)
        for _, row in summary.loc[summary["near_station"]].iterrows():
            key = row["path_key"]
            ax.plot(paths[f"{key}_{side_key}"], paths[f"{key}_z"], color="#008000", lw=0.75, ls="-", alpha=0.95, zorder=5)
        ax.axhspan(plot_cfg["height_ylim_km"][0], 0, color="0.72", zorder=6)
        ax.axhline(0, color="black", lw=0.9, zorder=7)
        ax.plot(0.0, 0.0, marker="o", ms=3.8, color="black", zorder=8)
        ax.text(0.05, 0.90, f"({chr(65 + i)})", transform=ax.transAxes, fontsize=13)
        ax.set_title(title, fontsize=11, pad=5)
        ax.set_xlim(plot_cfg["xlim_km"])
        ax.set_ylim(plot_cfg["height_ylim_km"])
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.tick_params(direction="in", which="both", top=True, right=True)
        ax.minorticks_on()
    axes[0].set_ylabel("Height, km", fontweight="bold")

    cax = fig.add_axes([0.90, 0.23, 0.022, 0.56])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(r"$f_0$ [MHz]", fontweight="bold")
    fig.suptitle(rf"$f$={freq_mhz:.2f} MHz, elevation $\theta=[75^\circ, 89^\circ]$", y=0.98)
    fig.subplots_adjust(left=0.10, right=0.87, bottom=0.18, top=0.83, wspace=0.12)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = output_path(config, "sideview_path")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_locations(config):
    freq_mhz = float(config["raytrace"]["sideview_frequency_mhz"])
    summary = load_summary(freq_mhz)
    summary = summary.loc[plot_mask(summary, config)].copy()
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.95), sharex=True, sharey=True)
    panels = [
        ("Turning locations", "x_turn_km", "y_turn_km"),
        ("Ground/exit endpoints", "x_ground_km", "y_ground_km"),
    ]
    for ax, (title, xkey, ykey) in zip(axes, panels):
        other = summary.loc[~summary["near_station"]]
        ground = other.loc[other["status"] == "ground"]
        nonground = other.loc[other["status"] != "ground"]
        ax.scatter(nonground[xkey], nonground[ykey], s=12, color="0.45", alpha=0.62, linewidths=0)
        ax.scatter(ground[xkey], ground[ykey], s=14, color="black", alpha=0.70, linewidths=0)
        home = summary.loc[summary["near_station"]]
        ax.scatter(home[xkey], home[ykey], s=22, color="#008000", alpha=0.95, linewidths=0, zorder=4)
        ax.axhline(0, color="0.35", lw=0.6, ls="--")
        ax.axvline(0, color="0.35", lw=0.6, ls="--")
        ax.set_title(title)
        ax.set_xlim(config["plots"]["xlim_km"])
        ax.set_ylim(config["plots"]["ylim_km"])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("XL (east, km)")
        ax.tick_params(direction="in", top=True, right=True)
        ax.minorticks_on()
    axes[0].set_ylabel("YL (north, km)")
    fig.suptitle(f"Idealized TID ray locations, {freq_mhz:.2f} MHz", y=0.98)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.18, top=0.82, wspace=0.12)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = output_path(config, "locations_path")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_ef_reflection_locations(config):
    summary = load_all_summaries(config)
    summary = summary.loc[plot_mask(summary, config)].copy()
    summary["region"] = summary["z_turn_km"].apply(lambda z: region_from_height(float(z), config))
    summary = summary.loc[summary["region"].isin(["E", "F"])].copy()

    apply_jgr_style(fontsize=9, tick_size=8, line_width=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.4), sharex=True, sharey=True)
    norm = Normalize(
        vmin=min(config["raytrace"]["frequencies_mhz"]),
        vmax=max(config["raytrace"]["frequencies_mhz"]),
    )
    cmap = plt.get_cmap("viridis")
    panel_defs = [
        ("E-region reflection", "E", "x_turn_km", "y_turn_km"),
        ("F-region reflection", "F", "x_turn_km", "y_turn_km"),
        ("E-region ground/exit", "E", "x_ground_km", "y_ground_km"),
        ("F-region ground/exit", "F", "x_ground_km", "y_ground_km"),
    ]
    mesh = None
    for ax, (title, region, xkey, ykey) in zip(axes.ravel(), panel_defs):
        data = summary.loc[summary["region"] == region]
        mesh = ax.scatter(
            data[xkey],
            data[ykey],
            c=data["freq_mhz"],
            s=np.where(data["near_station"], 24, 12),
            cmap=cmap,
            norm=norm,
            alpha=0.78,
            linewidths=0,
        )
        home = data.loc[data["near_station"]]
        if not home.empty:
            ax.scatter(home[xkey], home[ykey], s=30, facecolors="none", edgecolors="#008000", linewidths=0.8, zorder=4)
        ax.axhline(0, color="0.35", lw=0.6, ls="--")
        ax.axvline(0, color="0.35", lw=0.6, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(config["plots"]["xlim_km"])
        ax.set_ylim(config["plots"]["ylim_km"])
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="in", top=True, right=True)
        ax.minorticks_on()

    axes[1, 0].set_xlabel("XL (east, km)")
    axes[1, 1].set_xlabel("XL (east, km)")
    axes[0, 0].set_ylabel("YL (north, km)")
    axes[1, 0].set_ylabel("YL (north, km)")
    cax = fig.add_axes([0.91, 0.20, 0.02, 0.60])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("Frequency [MHz]")
    fig.suptitle("Idealized TID reflection/return locations by region", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.10, top=0.90, wspace=0.12, hspace=0.20)
    out = output_path(config, "ef_reflection_path")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_figures(config):
    plot_sideview(config)
    plot_locations(config)
    plot_ef_reflection_locations(config)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["all", "run", "plot", "config"],
        help="config writes/prints the config path; run traces; plot reads saved traces; all does both.",
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to JSON config.")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)
    config = load_or_create_config(config_path)
    print(f"Config: {config_path}")
    if args.mode == "config":
        print(f"Edit parameters in: {config_path}")
        return
    if args.mode in {"all", "run"}:
        run_raytraces(config)
    if args.mode in {"all", "plot"}:
        plot_figures(config)


if __name__ == "__main__":
    main()
