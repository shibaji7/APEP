"""JGR-style GITM-driven HF raytrace example for the 2023 eclipse."""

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
from scipy.interpolate import RegularGridInterpolator
from scipy.io import readsav

from apep.jgr.style import apply_jgr_style
from hfpytrace.model.rt2d import RT2D, RT2DProfile
from pynasonde.digisonde.digi_utils import get_digisonde_info


GITM_FOLDER = Path("/home/chakras4/Modeled-Electron-Densities/GITM/20231014")
OUT_FILE = PROJECT_ROOT / "manuscript_figures" / "jgr" / "Figure11.png"
STATION = "BC840"
TARGET_TIMES = [
    dt.datetime(2023, 10, 14, 15, 0),
    dt.datetime(2023, 10, 14, 16, 30),
]
FREQUENCIES_MHZ = [3.0, 5.0, 7.0]
ELEVATION_DEG = 35.0
ALT_LIMITS_KM = (90.0, 500.0)
RANGE_MAX_KM = 650.0
N_RANGE = 141
MODE = "N"


def _parse_gitm_time(path: Path) -> dt.datetime:
    return dt.datetime.strptime(path.stem[:13], "%y%m%d_%H%M%S")


def _nearest_gitm_file(target_time: dt.datetime) -> tuple[Path, dt.datetime]:
    files = sorted(GITM_FOLDER.glob("*.sav"))
    if not files:
        raise FileNotFoundError(f"No GITM .sav files found in {GITM_FOLDER}")
    path = min(files, key=lambda p: abs((_parse_gitm_time(p) - target_time).total_seconds()))
    return path, _parse_gitm_time(path)


def _as_degrees_lon(lon: np.ndarray) -> np.ndarray:
    lon = np.asarray(lon, dtype=float)
    if np.nanmax(lon) <= 2.0 * np.pi + 0.1:
        lon = np.rad2deg(lon)
    return ((lon + 180.0) % 360.0) - 180.0


def _station_location(station: str) -> tuple[float, float]:
    info = get_digisonde_info(station)
    return float(info["LAT"]), float(info["LONG"])


def _build_eastward_slice(
    data: dict,
    lat0: float,
    lon0: float,
    model_time: dt.datetime,
) -> RT2DProfile:
    alt_km = np.asarray(data["alt"], dtype=float) / 1e3
    lat = np.asarray(data["lat"], dtype=float)
    lon = _as_degrees_lon(np.asarray(data["lon"], dtype=float))
    eden = np.asarray(data["eden"], dtype=float)

    alt_mask = (alt_km >= ALT_LIMITS_KM[0]) & (alt_km <= ALT_LIMITS_KM[1])
    alt_slice = alt_km[alt_mask]
    eden_slice = eden[alt_mask, :, :]

    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    interp = RegularGridInterpolator(
        (alt_slice, lat[lat_order], lon[lon_order]),
        eden_slice[:, lat_order, :][:, :, lon_order],
        bounds_error=False,
        fill_value=np.nan,
    )

    x_km = np.linspace(0.0, RANGE_MAX_KM, N_RANGE)
    lon_step_km = 111.32 * np.cos(np.deg2rad(lat0))
    lons = lon0 + x_km / lon_step_km
    lats = np.full_like(lons, lat0)

    points = np.array(
        [[alt, lat_i, lon_i] for alt in alt_slice for lat_i, lon_i in zip(lats, lons)],
        dtype=float,
    )
    ne_m3 = interp(points).reshape(alt_slice.size, x_km.size)
    ne_m3 = np.nan_to_num(ne_m3, nan=0.0, posinf=0.0, neginf=0.0)

    return RT2DProfile(
        alt_km=alt_slice,
        lats=lats,
        lons=lons,
        x_km=x_km,
        time=model_time,
        ne_m3=ne_m3,
        source="gitm_sav",
    )


def _trace_rays(profile: RT2DProfile) -> dict[float, object]:
    rt = RT2D(profile=profile)
    rays = {}
    for freq_mhz in FREQUENCIES_MHZ:
        rays[freq_mhz] = rt.oblique_trace(
            freq_hz=freq_mhz * 1e6,
            elevation_deg=ELEVATION_DEG,
            coordinate_system="cartesian",
            x0_km=0.0,
            z0_km=float(profile.alt_km[0]),
            s_max_km=1400.0,
            mode=MODE,
            max_step_km=2.0,
        )
    return rays


def _panel(ax, target_time: dt.datetime, lat0: float, lon0: float, label: str):
    gitm_file, model_time = _nearest_gitm_file(target_time)
    data = readsav(str(gitm_file), python_dict=True, verbose=False)
    profile = _build_eastward_slice(data, lat0, lon0, model_time)
    rays = _trace_rays(profile)

    x_grid, z_grid = np.meshgrid(profile.x_km, profile.alt_km)
    log_ne = np.log10(np.maximum(profile.ne_m3, 1.0))
    im = ax.pcolormesh(
        x_grid,
        z_grid,
        log_ne,
        cmap="viridis",
        shading="auto",
        vmin=10.4,
        vmax=12.0,
    )

    colors = {3.0: "#ffffff", 5.0: "#ffcc33", 7.0: "#e31a1c"}
    for freq_mhz, ray in rays.items():
        ax.plot(
            ray.x_km,
            ray.z_km,
            color=colors[freq_mhz],
            lw=2.0,
            label=f"{freq_mhz:g} MHz",
        )

    ax.set_xlim(0, RANGE_MAX_KM)
    ax.set_ylim(*ALT_LIMITS_KM)
    ax.set_title(model_time.strftime("%H:%M UT"), fontsize=11, pad=6)
    ax.text(
        -0.08,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        clip_on=False,
    )

    return im, gitm_file, rays


def create_figure():
    apply_jgr_style(fontsize=9, tick_size=8, line_width=1.0)
    lat0, lon0 = _station_location(STATION)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.08, 3.45),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    outputs = []
    im = None
    for ax, target_time, label in zip(axes, TARGET_TIMES, ["(A)", "(B)"]):
        im, gitm_file, rays = _panel(ax, target_time, lat0, lon0, label)
        outputs.append((gitm_file, rays))

    for ax in axes:
        ax.set_xlabel("Eastward range from Boulder (km)")
        ax.tick_params(direction="in", which="both", top=True, right=True)
    axes[0].set_ylabel("Altitude (km)")
    axes[0].set_title("Pre-eclipse: " + axes[0].get_title(), fontsize=11, pad=6)
    axes[1].set_title("Near maximum: " + axes[1].get_title(), fontsize=11, pad=6)
    axes[0].legend(
        loc="upper right",
        frameon=True,
        fontsize=8,
        title=f"Elevation {ELEVATION_DEG:g} deg",
        title_fontsize=8,
    )

    cbar = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.045)
    cbar.set_label(r"$\log_{10}(N_e\ \mathrm{m}^{-3})$")

    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.16, top=0.88, wspace=0.08)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=300)
    plt.close(fig)

    for gitm_file, rays in outputs:
        print(f"GITM: {gitm_file.name}")
        for freq_mhz, ray in rays.items():
            print(
                f"  {freq_mhz:g} MHz: status={ray.status}, "
                f"x_end={ray.x_km[-1]:.1f} km, z_apex={ray.z_apex_km:.1f} km"
            )
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    create_figure()
