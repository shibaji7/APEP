import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
from xarray import open_dataset
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER

import utils
from apep.jgr.style import apply_jgr_style
from apep.geometry import CartoBase, register_projection
register_projection(CartoBase)

PERCENT_DTEC_FILES = {
    2023: "data/2023/20231014_image_300_0.15_10_bwr_gaussian_-5_5_130_50out_dtec_images_percent.nc4",
    2024: "data/2024/20240408_image_300_0.15_10_bwr_gaussian_-5_5_130_50out_dtec_images_percent.nc4",
}
PERCENT_DTEC_CLIM = 2.5


def read_datasets(dates):
    dtec = []
    for year in sorted({d.year for d in dates}):
        year_dates = [d for d in dates if d.year == year]
        with open_dataset(PERCENT_DTEC_FILES[year]) as ds:
            for d in year_dates:
                selected = ds["tid"].sel(time=np.datetime64(d))
                dtec.append(dict(
                    time=d,
                    data=selected.values,
                    lat=ds.glat.values,
                    lon=ds.glon.values,
                ))
    return sorted(dtec, key=lambda item: item["time"])


TEC_EXTENT = [-125, -65, 25, 50]


def _robust_symmetric_clim(datas, extent=TEC_EXTENT, percentile=98, floor=0.5):
    vals = []
    lon_min, lon_max, lat_min, lat_max = extent
    for data in datas:
        latmask = (data["lat"] >= lat_min) & (data["lat"] <= lat_max)
        lonmask = (data["lon"] >= lon_min) & (data["lon"] <= lon_max)
        panel_vals = data["data"][np.ix_(latmask, lonmask)]
        vals.append(panel_vals.ravel())
    vals = np.concatenate(vals)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return floor
    clim = np.nanpercentile(np.abs(vals), percentile)
    return max(floor, np.ceil(clim * 10) / 10)


def _track_peak_dtec(
    datas,
    dates,
    of_all,
    traj_lons,
    traj_lats,
    extent=TEC_EXTENT,
    corridor_km=250.0,
    near_peak_fraction=0.8,
):
    lon_min, lon_max, lat_min, lat_max = extent
    track_mask = (
        (traj_lons >= lon_min) & (traj_lons <= lon_max)
        & (traj_lats >= lat_min) & (traj_lats <= lat_max)
    )
    track_lons = np.asarray(traj_lons[track_mask], dtype=float)
    track_lats = np.asarray(traj_lats[track_mask], dtype=float)
    if track_lons.size == 0:
        return None

    peak_obsc = np.array([np.nanmax(of_slice) for of_slice in of_all], dtype=float)
    if not np.any(np.isfinite(peak_obsc)):
        near_peak = np.arange(len(datas))
    else:
        max_obsc = np.nanmax(peak_obsc)
        near_peak = np.where(peak_obsc >= near_peak_fraction * max_obsc)[0]

    best = None
    cos_lat = np.cos(np.deg2rad(np.nanmean(track_lats)))
    track_xy = np.column_stack((track_lons * cos_lat, track_lats))

    for idx in near_peak:
        data = datas[idx]
        latmask = (data["lat"] >= lat_min) & (data["lat"] <= lat_max)
        lonmask = (data["lon"] >= lon_min) & (data["lon"] <= lon_max)
        if not np.any(latmask) or not np.any(lonmask):
            continue

        lats = data["lat"][latmask]
        lons = data["lon"][lonmask]
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        grid_xy = np.column_stack((lon_grid.ravel() * cos_lat, lat_grid.ravel()))
        dist_deg = np.min(
            np.hypot(
                grid_xy[:, None, 0] - track_xy[None, :, 0],
                grid_xy[:, None, 1] - track_xy[None, :, 1],
            ),
            axis=1,
        )
        in_corridor = dist_deg * 111.0 <= corridor_km
        values = data["data"][np.ix_(latmask, lonmask)].ravel()
        valid = in_corridor & np.isfinite(values)
        if not np.any(valid):
            continue

        local_values = values[valid]
        local_idx = np.nanargmax(np.abs(local_values))
        signed_value = float(local_values[local_idx])
        if best is None or abs(signed_value) > abs(best["dtec"]):
            best = {
                "dtec": signed_value,
                "time": dates[int(idx)],
                "corridor_km": corridor_km,
            }

    return best


def _make_tec_panel(fig, pos, proj, d, data, mask_lats, mask_lons, of_slice,
                    traj_lons=None, traj_lats=None, clim=0.5):
    extent = TEC_EXTENT
    ax = fig.add_subplot(
        3, 3, pos,
        projection="CartoBase",
        map_projection=proj,
        coords="geo",
        plot_date=d,
    )
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.overaly_coast_lakes(lw=0.35, alpha=0.35)
    gl = ax.gridlines(crs=ccrs.PlateCarree(), linewidth=0.2, alpha=0.25)
    gl.xlocator = mticker.FixedLocator(np.arange(extent[0], extent[1] + 1, 10))
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.n_steps = 90

    Lon, Lat = np.meshgrid(data["lon"], data["lat"])
    xyz = ax.projection.transform_points(ccrs.PlateCarree(), Lon, Lat)
    im = ax.pcolormesh(
        xyz[:, :, 0], xyz[:, :, 1], data["data"],
        cmap="RdBu_r", vmax=clim, vmin=-clim,
        transform=proj, shading="auto", zorder=3, alpha=0.78,
        rasterized=True,
    )

    p = np.where(of_slice <= 0, np.nan, of_slice)
    p[p >= 1] = np.nan
    if np.any(np.isfinite(p)):
        mask_Lon, mask_Lat = np.meshgrid(mask_lons, mask_lats)
        xyz_mask = ax.projection.transform_points(ccrs.PlateCarree(), mask_Lon, mask_Lat)
        cs = ax.contour(
            xyz_mask[:, :, 0], xyz_mask[:, :, 1], p,
            levels=[0.2, 0.4, 0.6, 0.8],
            colors="0.2", linewidths=0.45, alpha=0.7, zorder=4,
        )
        ax.clabel(cs, fmt="%.1f", fontsize=4.5, inline=True)
        ax.contour(
            xyz_mask[:, :, 0], xyz_mask[:, :, 1], p,
            levels=[0.9], colors="0.05", linewidths=0.85, zorder=5,
        )

    if traj_lons is not None and len(traj_lons) > 2:
        xyz_traj = ax.projection.transform_points(ccrs.PlateCarree(), traj_lons, traj_lats)
        ax.plot(
            xyz_traj[:, 0], xyz_traj[:, 1],
            color="#7b3294", linewidth=0.85, alpha=0.68, zorder=5,
        )

    ax.text(0.05, 0.05, f"({chr(65 + pos - 1)}) {d.strftime('%H%M UT')}",
            transform=ax.transAxes, fontsize=6.5, ha="left", va="center",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                edgecolor="0.75",
                linewidth=0.2,
                alpha=0.9,
            ))
    return im


def create_figure_dtec_2023(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=8, tick_size=7, line_width=1.0)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.08, 4), dpi=300)
    proj = ccrs.Stereographic(central_longitude=-100, central_latitude=40)

    dates = [dt.datetime(2023, 10, 14, 15) + dt.timedelta(minutes=20 * i) for i in range(9)]
    datas = read_datasets(dates)

    mask_lats, mask_lons, Of_all = utils.get_eclipse_of_pyEclipse(
        dates,
        wl="of",
        file_ext="_150km_193_1.nc",
        data_folder="data/2023/mask/",
    )
    Of_all = 1-Of_all
    
    traj = np.loadtxt("data/2023/central_line_centers.csv",
                      delimiter=",", skiprows=2, usecols=(1, 2))
    in_conus = (traj[:, 1] >= -125) & (traj[:, 1] <= -65) \
             & (traj[:, 0] >= 25) & (traj[:, 0] <= 50)
    traj_lons, traj_lats = traj[in_conus, 1], traj[in_conus, 0]

    im = None
    clim = PERCENT_DTEC_CLIM
    peak_metric = _track_peak_dtec(datas, dates, Of_all, traj_lons, traj_lats)
    print(f"2023 percent dTEC color limit: +/-{clim:.1f}%")
    if peak_metric:
        print(
            "2023 track-centered peak dTEC: "
            f"{peak_metric['dtec']:.2f}% at {peak_metric['time']:%H:%M} UT"
        )
    for i, (d, data) in enumerate(zip(dates, datas)):
        im = _make_tec_panel(fig, i + 1, proj, d, data, mask_lats, mask_lons, Of_all[i],
                             traj_lons, traj_lats, clim=clim)

    cax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(np.linspace(-clim, clim, 5))
    cb.set_label(r"dTEC (\%)", fontsize=8)
    cb.ax.tick_params(labelsize=6)

    fig.suptitle("dTEC during 14 October 2023 Annular Eclipse",
                 fontsize=10, fontweight="bold")
    if peak_metric:
        fig.text(
            0.895,
            0.965,
            f"Track max dTEC: {peak_metric['dtec']:.1f}%",
            ha="right",
            va="top",
            fontsize=7,
            bbox=dict(facecolor="white", edgecolor="0.75", linewidth=0.2, alpha=0.9, pad=1.4),
        )
    plt.subplots_adjust(left=0.04, right=0.90, bottom=0.04, top=0.94, wspace=0.04, hspace=0.06)

    out_png = Path(output_dir) / "FigureS05.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


def create_figure_dtec_2024(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=8, tick_size=7, line_width=1.0)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.08, 4), dpi=300)
    proj = ccrs.Stereographic(central_longitude=-100, central_latitude=40)

    dates = [dt.datetime(2024, 4, 8, 17, 30) + dt.timedelta(minutes=20 * i) for i in range(9)]
    datas = read_datasets(dates)

    mask_lats, mask_lons, Of_all = utils.get_eclipse_of_pyEclipse(
        dates,
        wl="193",
        file_ext="_150km_alleof.nc",
        data_folder="data/2024/mask/",
    )
    Of_all = 1-Of_all
    traj = np.loadtxt("data/2024/trajectory_150km.csv",
                      delimiter=",", skiprows=1)
    in_conus = (traj[:, 1] >= -125) & (traj[:, 1] <= -65) \
             & (traj[:, 0] >= 25) & (traj[:, 0] <= 50)
    traj_lons, traj_lats = traj[in_conus, 1], traj[in_conus, 0]

    im = None
    clim = PERCENT_DTEC_CLIM
    peak_metric = _track_peak_dtec(datas, dates, Of_all, traj_lons, traj_lats)
    print(f"2024 percent dTEC color limit: +/-{clim:.1f}%")
    if peak_metric:
        print(
            "2024 track-centered peak dTEC: "
            f"{peak_metric['dtec']:.2f}% at {peak_metric['time']:%H:%M} UT"
        )
    for i, (d, data) in enumerate(zip(dates, datas)):
        im = _make_tec_panel(fig, i + 1, proj, d, data, mask_lats, mask_lons, Of_all[i],
                             traj_lons, traj_lats, clim=clim)

    cax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(np.linspace(-clim, clim, 5))
    cb.set_label(r"dTEC (%)", fontsize=8)
    cb.ax.tick_params(labelsize=6)

    fig.suptitle("dTEC during 08 April 2024 Total Eclipse",
                 fontsize=10, fontweight="bold")
    if peak_metric:
        fig.text(
            0.895,
            0.965,
            f"Track max dTEC: {peak_metric['dtec']:.1f}%",
            ha="right",
            va="top",
            fontsize=7,
            bbox=dict(facecolor="white", edgecolor="0.75", linewidth=0.2, alpha=0.9, pad=1.4),
        )
    plt.subplots_adjust(left=0.04, right=0.90, bottom=0.04, top=0.94, wspace=0.04, hspace=0.06)

    out_png = Path(output_dir) / "FigureS06.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_dtec_2023()
    create_figure_dtec_2024()
