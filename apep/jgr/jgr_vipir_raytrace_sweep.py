"""Near-vertical HF raytrace sweep from 2024 VIPIR EDP profiles.

This is a staging script, not a final manuscript figure. It stores the full
2-20 MHz sweep so the useful frequency/time subset can be selected later.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = Path("/home/chakras4/Research/CodeBase/skymamba/compat")
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(PROJECT_ROOT),
    str(TRACE_ROOT),
])

import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger
from scipy.interpolate import PchipInterpolator

from apep.jgr.style import apply_jgr_style
from hfpytrace.model.rt2d import RT2D, RT2DProfile


logger.remove()


PROFILE_DIR = PROJECT_ROOT / "figures" / "2024" / "vipir" / "per_file"
OUT_DIR = PROJECT_ROOT / "manuscript_figures" / "jgr"
SWEEP_FILE = OUT_DIR / "raytrace_2024_wsmr833_sweep.npz"
DIAGNOSTIC_FILE = OUT_DIR / "raytrace_2024_wsmr833_sweep_diagnostic.png"

# WSMR/WS833 coordinates from the local WSMR833 CSV products.
STATION_LABEL = "WSMR833"
STATION_LAT = 33.72
STATION_LON = -106.74

TIME_WINDOW = (
    pd.Timestamp("2024-04-08 16:00:00"),
    pd.Timestamp("2024-04-08 22:00:00"),
)
FREQUENCIES_MHZ = np.arange(2.0, 20.0 + 0.001, 0.5)
ELEVATION_DEG = 88.0
MODE = "N"
PROFILE_CADENCE_MIN = 15

ALT_KM = np.arange(0.0, 801.0, 2.0)
X_KM = np.linspace(-300.0, 300.0, 241)
X0_KM = 0.0
Z0_KM = 0.0


def _plasma_freq_mhz_to_ne_m3(fp_mhz: np.ndarray) -> np.ndarray:
    fp_hz = np.asarray(fp_mhz, dtype=float) * 1e6
    return (fp_hz / 8.98) ** 2


def _load_profiles() -> pd.DataFrame:
    rows = []
    for path in sorted(PROFILE_DIR.glob("apep2_2024099_*.nc")):
        with xr.open_dataset(path) as ds:
            time = pd.Timestamp(ds.time.values[0])
            if not (TIME_WINDOW[0] <= time <= TIME_WINDOW[1]):
                continue
            heights = np.asarray(ds["edp_true_height_km"].values[0], dtype=float)
            fp = np.asarray(ds["edp_plasma_freq_mhz"].values[0], dtype=float)
            valid = np.isfinite(heights) & np.isfinite(fp) & (heights > 70.0) & (heights <= 700.0) & (fp > 0.0)
            if valid.sum() < 6:
                continue
            rows.append(
                {
                    "time": time,
                    "path": path,
                    "station_source": ds.attrs.get("station", ""),
                    "foF2_mhz": float(ds["foF2_mhz"].values[0]),
                    "hmF2_km": float(ds["hmF2_km"].values[0]),
                    "n_edp": int(ds["n_edp_layers"].values[0]),
                    "height_km": heights[valid],
                    "fp_mhz": fp[valid],
                }
            )
    profiles = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    if profiles.empty or PROFILE_CADENCE_MIN <= 1:
        return profiles

    minute = profiles["time"].dt.minute
    cadence_mask = (minute % PROFILE_CADENCE_MIN) == 0
    return profiles.loc[cadence_mask].reset_index(drop=True)


def _profile_to_grid(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    heights = np.asarray(row["height_km"], dtype=float)
    fp = np.asarray(row["fp_mhz"], dtype=float)
    order = np.argsort(heights)
    heights = heights[order]
    fp = fp[order]

    heights_unique, idx = np.unique(np.round(heights, 3), return_index=True)
    fp_unique = fp[idx]
    heights = heights_unique
    fp = fp_unique

    lower_fp = min(0.15, float(np.nanmin(fp)) * 0.25)
    upper_fp = max(0.2, float(fp[-1]) * 0.75)
    h_nodes = np.r_[0.0, 80.0, heights, 800.0]
    fp_nodes = np.r_[0.0, lower_fp, fp, upper_fp]

    node_order = np.argsort(h_nodes)
    h_nodes = h_nodes[node_order]
    fp_nodes = fp_nodes[node_order]
    h_nodes, unique_idx = np.unique(h_nodes, return_index=True)
    fp_nodes = fp_nodes[unique_idx]

    interp = PchipInterpolator(h_nodes, fp_nodes, extrapolate=False)
    fp_alt = interp(ALT_KM)
    fp_alt = np.nan_to_num(fp_alt, nan=0.0, posinf=0.0, neginf=0.0)
    fp_alt = np.clip(fp_alt, 0.0, None)
    ne_alt = _plasma_freq_mhz_to_ne_m3(fp_alt)

    # Local vertical profile repeated horizontally for this first staging sweep.
    ne_m3 = np.repeat(ne_alt[:, None], X_KM.size, axis=1)
    fp_mhz = np.repeat(fp_alt[:, None], X_KM.size, axis=1)
    return ne_m3, fp_mhz


def _build_rt(row: pd.Series) -> tuple[RT2D, np.ndarray]:
    ne_m3, fp_mhz = _profile_to_grid(row)
    lats = np.full(X_KM.size, STATION_LAT)
    lon_step_km = 111.32 * np.cos(np.deg2rad(STATION_LAT))
    lons = STATION_LON + X_KM / lon_step_km
    profile = RT2DProfile(
        alt_km=ALT_KM,
        lats=lats,
        lons=lons,
        x_km=X_KM,
        time=row["time"].to_pydatetime(),
        ne_m3=ne_m3,
        source="vipir_edp_repeated",
    )
    return RT2D(profile=profile), fp_mhz


def run_sweep():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profiles = _load_profiles()
    if profiles.empty:
        raise RuntimeError(f"No usable 2024 VIPIR profiles found in {PROFILE_DIR}")

    n_time = len(profiles)
    n_freq = len(FREQUENCIES_MHZ)
    max_points = 1200

    x_paths = np.full((n_time, n_freq, max_points), np.nan, dtype=np.float32)
    z_paths = np.full((n_time, n_freq, max_points), np.nan, dtype=np.float32)
    n_points = np.zeros((n_time, n_freq), dtype=np.int16)
    status = np.empty((n_time, n_freq), dtype="<U16")
    x_end = np.full((n_time, n_freq), np.nan, dtype=np.float32)
    z_apex = np.full((n_time, n_freq), np.nan, dtype=np.float32)
    ground_range = np.full((n_time, n_freq), np.nan, dtype=np.float32)
    group_path = np.full((n_time, n_freq), np.nan, dtype=np.float32)
    fp_profiles = np.full((n_time, ALT_KM.size), np.nan, dtype=np.float32)

    for it, row in profiles.iterrows():
        rt, fp_grid = _build_rt(row)
        fp_profiles[it, :] = fp_grid[:, X_KM.size // 2].astype(np.float32)
        for jf, freq_mhz in enumerate(FREQUENCIES_MHZ):
            ray = rt.oblique_trace(
                freq_hz=float(freq_mhz) * 1e6,
                elevation_deg=ELEVATION_DEG,
                coordinate_system="cartesian",
                x0_km=X0_KM,
                z0_km=Z0_KM,
                s_max_km=900.0,
                mode=MODE,
                max_step_km=5.0,
            )
            n = min(ray.x_km.size, max_points)
            x_paths[it, jf, :n] = ray.x_km[:n]
            z_paths[it, jf, :n] = ray.z_km[:n]
            n_points[it, jf] = n
            status[it, jf] = ray.status
            x_end[it, jf] = ray.x_km[-1]
            z_apex[it, jf] = ray.z_apex_km
            ground_range[it, jf] = ray.ground_range_km
            group_path[it, jf] = ray.group_path_km

        if (it + 1) % 5 == 0 or it == n_time - 1:
            print(f"Processed {it + 1}/{n_time} profiles", flush=True)

    times = profiles["time"].to_numpy(dtype="datetime64[ns]")
    np.savez_compressed(
        SWEEP_FILE,
        times=times,
        frequencies_mhz=FREQUENCIES_MHZ,
        profile_cadence_min=np.array(PROFILE_CADENCE_MIN),
        elevation_deg=np.array(ELEVATION_DEG),
        mode=np.array(MODE),
        station_label=np.array(STATION_LABEL),
        station_lat=np.array(STATION_LAT),
        station_lon=np.array(STATION_LON),
        density_source_station=profiles["station_source"].fillna("").astype(str).to_numpy(),
        profile_files=profiles["path"].astype(str).to_numpy(),
        alt_km=ALT_KM,
        x_km=X_KM,
        fp_profiles_mhz=fp_profiles,
        x_paths_km=x_paths,
        z_paths_km=z_paths,
        n_points=n_points,
        status=status,
        x_end_km=x_end,
        z_apex_km=z_apex,
        ground_range_km=ground_range,
        group_path_km=group_path,
        foF2_mhz=profiles["foF2_mhz"].to_numpy(dtype=np.float32),
        hmF2_km=profiles["hmF2_km"].to_numpy(dtype=np.float32),
        n_edp=profiles["n_edp"].to_numpy(dtype=np.int16),
    )
    print(f"Saved sweep: {SWEEP_FILE}")
    _plot_diagnostic(times, fp_profiles, x_end, z_apex, status)


def _plot_diagnostic(times, fp_profiles, x_end, z_apex, status):
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)
    t_hours = (times.astype("datetime64[s]") - np.datetime64("2024-04-08T00:00:00")).astype(float) / 3600.0
    returned = np.asarray(status) == "ground"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.08, 6.4),
        sharex=True,
        constrained_layout=True,
    )

    im0 = axes[0].pcolormesh(
        t_hours,
        ALT_KM,
        fp_profiles.T,
        shading="auto",
        cmap="PuOr",
        vmin=0,
        vmax=np.nanpercentile(fp_profiles, 98),
    )
    axes[0].set_ylabel("Height (km)")
    axes[0].set_ylim(80, 700)
    axes[0].set_title("2024 VIPIR EDP plasma-frequency profiles")
    cb0 = fig.colorbar(im0, ax=axes[0], pad=0.01)
    cb0.set_label(r"$f_p$ (MHz)")

    z_plot = np.where(returned, z_apex, np.nan)
    im1 = axes[1].pcolormesh(
        t_hours,
        FREQUENCIES_MHZ,
        z_plot.T,
        shading="auto",
        cmap="viridis",
        vmin=80,
        vmax=700,
    )
    axes[1].set_ylabel("Frequency (MHz)")
    axes[1].set_title(f"Returned-ray apex height, elevation={ELEVATION_DEG:g} deg")
    cb1 = fig.colorbar(im1, ax=axes[1], pad=0.01)
    cb1.set_label("Apex height (km)")

    im2 = axes[2].pcolormesh(
        t_hours,
        FREQUENCIES_MHZ,
        np.abs(x_end).T,
        shading="auto",
        cmap="magma",
        vmin=0,
        vmax=300,
    )
    axes[2].set_ylabel("Frequency (MHz)")
    axes[2].set_xlabel("UT hour on 2024-04-08")
    axes[2].set_title("Near-vertical return offset from launch point")
    cb2 = fig.colorbar(im2, ax=axes[2], pad=0.01)
    cb2.set_label(r"$|x_{return}|$ (km)")

    for ax in axes:
        ax.set_xlim(TIME_WINDOW[0].hour, TIME_WINDOW[1].hour)
        ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.savefig(DIAGNOSTIC_FILE, dpi=300)
    plt.close(fig)
    print(f"Saved diagnostic: {DIAGNOSTIC_FILE}")


if __name__ == "__main__":
    run_sweep()
