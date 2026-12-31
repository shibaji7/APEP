import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from xarray import open_dataset
from scipy.interpolate import RegularGridInterpolator

from apep.jgr.style import apply_jgr_style


CONUS = [-125, -65, 25, 50]

PERCENT_DTEC_FILES = {
    2023: "data/2023/20231014_image_300_0.15_10_bwr_gaussian_-5_5_130_50out_dtec_images_percent.nc4",
    2024: "data/2024/20240408_image_300_0.15_10_bwr_gaussian_-5_5_130_50out_dtec_images_percent.nc4",
}
PERCENT_DTEC_CLIM = 2.5


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def _load_percent_dtec_series(year, start_hour, end_hour):
    """Load the event-wide percent-dTEC cube and select the plotting window."""
    path = PERCENT_DTEC_FILES[year]
    date = "20231014" if year == 2023 else "20240408"
    iso_date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    start = np.datetime64(f"{iso_date}T{start_hour:02d}:00:00")
    end = np.datetime64(f"{iso_date}T{end_hour:02d}:00:00")

    with open_dataset(path) as ds:
        selected = ds.sel(time=slice(start, end)).load()
        times = selected.time.values
        lats = selected.glat.values
        lons = selected.glon.values
        # Sampling helpers expect (latitude, longitude, time).
        dtec = selected["tid"].transpose("glat", "glon", "time").values

    return lats, lons, times, dtec


def _load_track(year):
    if year == 2023:
        df = pd.read_csv("data/2023/central_line_centers.csv", skiprows=1)
        df.columns = ["label", "lat", "lon"]
        lats, lons = df["lat"].values, df["lon"].values
    else:
        data = np.loadtxt("data/2024/trajectory_150km.csv", delimiter=",", skiprows=1)
        lats, lons = data[:, 0], data[:, 1]
    m = (lons >= CONUS[0]) & (lons <= CONUS[1]) & (lats >= CONUS[2]) & (lats <= CONUS[3])
    lats, lons = lats[m], lons[m]
    dist = np.zeros(len(lats))
    for i in range(1, len(lats)):
        dist[i] = dist[i-1] + _haversine_km(lats[i-1], lons[i-1], lats[i], lons[i])
    return lats, lons, dist


def _load_mask_data(year, times):
    mask_list = []
    for t in times:
        t_dt = pd.Timestamp(t).to_pydatetime()
        if year == 2023:
            f = f"data/2023/mask/{t_dt.strftime('%Y%m%d%H%M%S')}_150km_193_1.nc"
            var = "of"
        else:
            f = f"data/2024/mask/{t_dt.strftime('%Y%m%d%H%M%S')}_150km_alleof.nc"
            var = "193"
        try:
            ds = open_dataset(f)
            mask_list.append(ds[var].values)
            ds.close()
        except FileNotFoundError:
            mask_list.append(np.full((180, 360), np.nan))
    return np.array(mask_list)


def _sample_along_track(lats_grid, lons_grid, data_3d, track_lats, track_lons):
    track_pts = np.column_stack([track_lats, track_lons])
    n_time = data_3d.shape[-1]
    sampled = np.full((len(track_lats), n_time), np.nan)
    for t in range(n_time):
        interp = RegularGridInterpolator(
            (lats_grid, lons_grid), data_3d[:, :, t],
            method="linear", bounds_error=False, fill_value=np.nan,
        )
        sampled[:, t] = interp(track_pts)
    return sampled


def _sample_mask_along_track(mask_lats, mask_lons, mask_4d, track_lats, track_lons):
    track_pts = np.column_stack([track_lats, track_lons])
    n_time = mask_4d.shape[0]
    sampled = np.full((len(track_lats), n_time), np.nan)
    for t in range(n_time):
        interp = RegularGridInterpolator(
            (mask_lats, mask_lons), mask_4d[t],
            method="linear", bounds_error=False, fill_value=np.nan,
        )
        sampled[:, t] = interp(track_pts)
    return sampled


def _robust_symmetric_clim(*tracks, percentile=98, floor=0.5):
    vals = np.concatenate([np.ravel(track) for track in tracks])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return floor
    clim = np.nanpercentile(np.abs(vals), percentile)
    return max(floor, np.ceil(clim * 10) / 10)


def _make_keogram_panel(ax, times, dist_km, dtec_track, obsc_track, clim):
    T, D = np.meshgrid(times, dist_km)
    im = ax.pcolormesh(
        T, D, dtec_track,
        cmap="RdBu_r", vmax=clim, vmin=-clim, shading="auto",
        rasterized=True,
    )

    o = 1.0 - obsc_track.copy()
    o[o <= 0] = np.nan
    o[o >= 1] = np.nan
    if np.any(np.isfinite(o)):
        cs = ax.contour(
            T, D, o,
            levels=[0.2, 0.4, 0.6, 0.8],
            colors="0.3",
            linewidths=[0.8, 1.1, 1.4, 1.8],
            alpha=0.82,
        )
        ax.clabel(cs, fmt="%.1f", fontsize=9, inline=True)
        ax.contour(T, D, o, levels=[0.9], colors="0.05", linewidths=2.2)

    ax.set_ylabel("Distance along track (km)", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(labelsize=9)
    return im


def create_figure_track_tec(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.9)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(7.08, 4.8), sharex=False)

    mask_glats = np.arange(-90, 90)
    mask_glons = np.arange(-180, 180)

    im = None
    panels = []
    for year in [2023, 2024]:
        start_hour, end_hour = (14, 18) if year == 2023 else (17, 21)
        lats_grid, lons_grid, times, dtec_4d = _load_percent_dtec_series(
            year, start_hour, end_hour
        )
        track_lats, track_lons, dist_km = _load_track(year)
        dtec_track = _sample_along_track(lats_grid, lons_grid, dtec_4d, track_lats, track_lons)
        mask_4d = _load_mask_data(year, times)
        obsc_track = _sample_mask_along_track(mask_glats, mask_glons, mask_4d, track_lats, track_lons)
        panels.append((year, times, dist_km, dtec_track, obsc_track))

    clim = PERCENT_DTEC_CLIM
    print(f"Keogram percent dTEC color limit: +/-{clim:.1f}%")

    for idx, (year, times, dist_km, dtec_track, obsc_track) in enumerate(panels):
        ax = axes[idx]
        im = _make_keogram_panel(ax, times, dist_km, dtec_track, obsc_track, clim)

        label = "(A) 2023 Annular Eclipse" if year == 2023 else "(B) 2024 Total Eclipse"
        if year == 2023:
            ax.set_xlim(dt.datetime(2023, 10, 14, 14), dt.datetime(2023, 10, 14, 18))
        else:
            ax.set_xlim(dt.datetime(2024, 4, 8, 17), dt.datetime(2024, 4, 8, 21))
        ax.text(
            0.0, 1.035, label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

    for ax in axes:
        ax.set_xlabel("Time (UT)", fontsize=10)

    cax = fig.add_axes([0.925, 0.16, 0.018, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(np.linspace(-clim, clim, 5))
    cb.set_label(r"dTEC (\%)", fontsize=10)
    cb.ax.tick_params(labelsize=9)

    fig.subplots_adjust(left=0.12, right=0.90, bottom=0.11, top=0.94, hspace=0.42)

    out_png = Path(output_dir) / "Figure07.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_track_tec()
