"""Plot selected near-vertical raytrace fans from the 2024 VIPIR sweep."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = Path("/home/chakras4/Research/CodeBase/skymamba/compat")
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(PROJECT_ROOT),
    str(TRACE_ROOT),
])

import matplotlib.pyplot as plt
import numpy as np

from apep.jgr.style import apply_jgr_style
from hfpytrace.model.rt2d import RT2D, RT2DProfile
from loguru import logger


logger.remove()


SWEEP_FILE = PROJECT_ROOT / "manuscript_figures" / "jgr" / "raytrace_2024_wsmr833_sweep.npz"
OUT_FILE = PROJECT_ROOT / "manuscript_figures" / "jgr" / "Figure11.png"

TARGET_TIME = np.datetime64("2024-04-08T18:30:00")
FREQ_MIN_MHZ = 2.0
FREQ_MAX_MHZ = 10.0
HIGHLIGHT_MIN_MHZ = 7.5
HIGHLIGHT_MAX_MHZ = 9.5
HIGHLIGHT_MIN_ELEV_DEG = 80.0
ELEVATIONS_DEG = np.arange(64.0, 89.1, 2.0)
X_PLOT_KM = np.linspace(-300.0, 300.0, 241)


def _plasma_freq_mhz_to_ne_m3(fp_mhz: np.ndarray) -> np.ndarray:
    fp_hz = np.asarray(fp_mhz, dtype=float) * 1e6
    return (fp_hz / 8.98) ** 2


def _nearest_time_index(times: np.ndarray, target: np.datetime64) -> int:
    return int(np.argmin(np.abs(times - target)))


def _plot_ray(ax, x: np.ndarray, z: np.ndarray, mirror: bool = True, **kwargs) -> None:
    valid = np.isfinite(x) & np.isfinite(z)
    if valid.sum() < 3:
        return
    x = x[valid]
    z = z[valid]
    ax.plot(x, z, **kwargs)
    if mirror:
        ax.plot(-x, z, **kwargs)


def _build_rt(data, i_time: int) -> tuple[RT2D, np.ndarray]:
    alt = np.asarray(data["alt_km"], dtype=float)
    fp_profile = np.asarray(data["fp_profiles_mhz"][i_time], dtype=float)
    ne_profile = _plasma_freq_mhz_to_ne_m3(fp_profile)
    ne_m3 = np.repeat(ne_profile[:, None], X_PLOT_KM.size, axis=1)

    station_lat = float(data["station_lat"])
    station_lon = float(data["station_lon"])
    lon_step_km = 111.32 * np.cos(np.deg2rad(station_lat))
    lons = station_lon + X_PLOT_KM / lon_step_km
    lats = np.full_like(lons, station_lat)

    profile = RT2DProfile(
        alt_km=alt,
        lats=lats,
        lons=lons,
        x_km=X_PLOT_KM,
        time=np.datetime_as_string(data["times"][i_time], unit="s"),
        ne_m3=ne_m3,
        source="vipir_edp_repeated",
    )
    return RT2D(profile=profile), fp_profile


def create_figure():
    data = np.load(SWEEP_FILE, allow_pickle=True)
    times = data["times"]
    freqs = data["frequencies_mhz"]
    alt = data["alt_km"]

    i_time = _nearest_time_index(times, TARGET_TIME)
    model_time = times[i_time]
    rt, fp_profile = _build_rt(data, i_time)
    fp_slice = np.repeat(fp_profile[:, None], X_PLOT_KM.size, axis=1)

    apply_jgr_style(fontsize=12, tick_size=11, line_width=1.0)
    fig, ax = plt.subplots(figsize=(7.08, 5.2), constrained_layout=False)

    x_mesh, z_mesh = np.meshgrid(X_PLOT_KM, alt)
    im = ax.pcolormesh(
        x_mesh,
        z_mesh,
        fp_slice,
        shading="auto",
        cmap="PuOr",
        vmin=0.0,
        vmax=10.0,
    )

    freq_mask = (freqs >= FREQ_MIN_MHZ) & (freqs <= FREQ_MAX_MHZ)
    for j in np.where(freq_mask)[0]:
        freq = float(freqs[j])
        for elev in ELEVATIONS_DEG:
            ray = rt.oblique_trace(
                freq_hz=freq * 1e6,
                elevation_deg=float(elev),
                coordinate_system="cartesian",
                x0_km=0.0,
                z0_km=0.0,
                s_max_km=1200.0,
                mode="N",
                max_step_km=4.0,
            )
            if ray.status != "ground":
                continue
            _plot_ray(
                ax,
                ray.x_km,
                ray.z_km,
                color="black",
                lw=0.45,
                alpha=0.28,
                zorder=2,
            )

    ax.axhspan(-80, 0, color="0.72", zorder=4)
    ax.axhline(0, color="black", lw=1.0, zorder=5)
    ax.plot(0, 0, marker="o", ms=4.5, color="black", zorder=6)

    ax.set_xlim(-300, 300)
    ax.set_ylim(-80, 800)
    ax.set_xlabel("Ground range from WSMR (km)", fontweight="bold")
    ax.set_ylabel("Height (km)", fontweight="bold")
    ax.set_title(
        f"Near-vertical VIPIR ray fan, {np.datetime_as_string(model_time, unit='m').replace('T', ' ')} UT",
        pad=8,
    )
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.minorticks_on()

    cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.045)
    cbar.set_label(r"$f_p$ (MHz)", fontweight="bold")

    fig.subplots_adjust(left=0.11, right=0.88, bottom=0.13, top=0.90)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    create_figure()
