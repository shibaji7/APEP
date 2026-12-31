"""
JGR-Style Figure 01: Geographic Map of Eclipse Observations

Wrapper around apep.geometry.create_map with JGR-compliant styling.

FIXED: (1) 2023 left, 2024 right, (2) single colorbar, (3) station labels
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import cartopy
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import datetime as dt
import numpy as np
import pandas as pd
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER

import utils
from apep.jgr.style import apply_jgr_style, JGR_FIG_SIZES, apply_jgr_panel_label

from apep.geometry import CartoBase, register_projection
register_projection(CartoBase)


def _label_station(ax, lon, lat, name, offset, fontsize=6.5):
    transform = cartopy.crs.PlateCarree()._as_mpl_transform(ax)
    ax.annotate(
        name,
        xy=(lon, lat),
        xycoords=transform,
        xytext=offset,
        textcoords="offset points",
        fontsize=fontsize,
        fontweight="bold",
        color="k",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.12",
            facecolor="white",
            edgecolor="none",
            alpha=0.78,
        ),
        arrowprops=dict(
            arrowstyle="-",
            color="0.25",
            linewidth=0.35,
            shrinkA=1,
            shrinkB=2,
        ),
        zorder=11,
    )


def jgr_create_map(
    central_longitude=-120,
    central_latitude=30,
    date=dt.datetime.now(),
    extent=[-150, -70, 10, 70],
    fname="figures/map.png",
    output_dir="manuscript_figures/jgr",
):
    apply_jgr_style(fontsize=8, tick_size=7, line_width=1.0)
    station_color = "#ff6b6b"
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    fig = plt.figure(figsize=(7.08, 4.5), dpi=300)
    proj = cartopy.crs.Stereographic(
        central_longitude=central_longitude,
        central_latitude=central_latitude,
    )
    
    mark_lons = np.arange(extent[0], extent[1]+1, 20)
    plt_lats = np.arange(extent[2], extent[3]+1, 15)
    
    stations_2024 = {
        "AL945": (45.07, 276.44),
        "AU930": (30.40, 262.30),
        "BC840": (40.00, 254.70),
        "KR835": (35.00, 253.47),
        "WS833": (33.72, 253.26),
        "WP937": (37.90, 284.50),
        "WI937": (37.90, 284.50),
    }
    
    stations_2023 = {
        "AL945": (45.07, 276.44),
        "AU930": (30.40, 262.30),
        "BC840": (40.00, 254.70),
        "KR835": (35.00, 253.47),
        "WS833": (33.72, 253.26),
    }
    
    ax1 = fig.add_subplot(
        121,
        projection="CartoBase",
        map_projection=proj,
        coords="geo",
        plot_date=date,
    )
    ax1.set_extent(extent, crs=cartopy.crs.PlateCarree())
    ax1.overaly_coast_lakes(lw=0.5, alpha=0.5)
    ax1.set_extent(extent, crs=cartopy.crs.PlateCarree())
    gl = ax1.gridlines(crs=cartopy.crs.PlateCarree(), linewidth=0.3)
    gl.xlocator = mticker.FixedLocator(mark_lons)
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.n_steps = 90
    ax1.mark_latitudes(plt_lats, fontsize=6, color="k")
    ax1.mark_longitudes(mark_lons, fontsize=6, color="k")
    
    times = [dt.datetime(2023, 10, 14, 14) + dt.timedelta(minutes=5*d) for d in range(72)]
    lat, lon, Of = utils.get_eclipse_of_pyEclipse(
        times,
        wl="of", 
        file_ext="_150km_193_1.nc",
        data_folder="data/2023/mask/"
    )
    Of[Of <= 0] = np.nan
    Of[Of >= 1] = np.nan
    p = np.nanmin(Of, axis=0)
    p = 1-p
    Lon, Lat = np.meshgrid(lon, lat)

    track = pd.read_csv("data/2023/central_line_centers.csv")
    xyz = ax1.projection.transform_points(
        cartopy.crs.PlateCarree(),
        track.CenterLongitudeDeg, track.CenterLatitudeDeg
    )
    ax1.plot(xyz[:, 0], xyz[:, 1], color="#d62728", lw=1.2, ls="--")
    
    xyz = ax1.projection.transform_points(cartopy.crs.PlateCarree(), Lon, Lat)
    CS = ax1.contour(xyz[:, :, 0], xyz[:, :, 1], p, levels=np.arange(0., 1.1, 0.1),
                     colors="k", linewidths=0.5)
    CS.clabel(fmt="%1.1f", fontsize=6)
    cf = ax1.contourf(xyz[:, :, 0], xyz[:, :, 1], p, levels=np.arange(0., 1.1, 0.1),
                      cmap="Blues", transform=proj, extend="max")
    
    for name, (slat, slon) in stations_2023.items():
        xyz = ax1.projection.transform_points(cartopy.crs.PlateCarree(), np.array([slon]), np.array([slat]))
        ax1.scatter(xyz[0, 0], xyz[0, 1], marker="^", color=station_color, s=35, edgecolor="k", linewidths=0.4, zorder=10)
    
    label_positions = {
        "AL945": (22, 0),
        "AU930": (24, -2),
        "BC840": (24, 0),
        "KR835": (-30, -12),
        "WS833": (24, -14),
    }
    for name, (slat, slon) in stations_2023.items():
        _label_station(ax1, slon, slat, name, label_positions[name])
    
    ax1.text(-0.06, 0.98, "Coords: Geo", ha="left", va="top", rotation=90, 
             transform=ax1.transAxes, fontsize=6)
    ax1.text(0.02, 1.03, "(A) 14 October, 2023 GAE", ha="left", va="center", 
             transform=ax1.transAxes, fontsize=9, fontweight="bold")
    
    ax2 = fig.add_subplot(
        122,
        projection="CartoBase",
        map_projection=proj,
        coords="geo",
        plot_date=date,
    )
    ax2.set_extent(extent, crs=cartopy.crs.PlateCarree())
    ax2.overaly_coast_lakes(lw=0.5, alpha=0.5)
    ax2.set_extent(extent, crs=cartopy.crs.PlateCarree())
    gl2 = ax2.gridlines(crs=cartopy.crs.PlateCarree(), linewidth=0.3)
    gl2.xlocator = mticker.FixedLocator(mark_lons)
    gl2.xformatter = LONGITUDE_FORMATTER
    gl2.yformatter = LATITUDE_FORMATTER
    gl2.n_steps = 90
    ax2.mark_latitudes(plt_lats, fontsize=6, color="k")
    ax2.mark_longitudes(mark_lons, fontsize=6, color="k")

    track = pd.read_csv("data/2024/trajectory_150km.csv")
    xyz = ax2.projection.transform_points(
        cartopy.crs.PlateCarree(),
        track["lon"].values,
        track["lat"].values,
    )
    ax2.plot(xyz[:, 0], xyz[:, 1], color="#d62728", lw=1.2, ls="--", label="Eclipse trajectory")
    
    lat, lon, Of = utils.get_eclipse_of_pyEclipse(
        [dt.datetime(2024, 4, 8, 15) + dt.timedelta(minutes=5*d) for d in range(82)],
        wl="193", 
        data_folder="data/2024/mask/",
    )
    Of[Of <= 0] = np.nan
    Of[Of >= 1] = np.nan
    p = np.nanmin(Of, axis=0)
    p = 1-p
    Lon, Lat = np.meshgrid(lon, lat)
    xyz = ax2.projection.transform_points(cartopy.crs.PlateCarree(), Lon, Lat)
    CS2 = ax2.contour(xyz[:, :, 0], xyz[:, :, 1], p, levels=np.arange(0., 1.1, 0.1),
                      colors="k", linewidths=0.5)
    CS2.clabel(fmt="%1.1f", fontsize=6)
    cf2 = ax2.contourf(xyz[:, :, 0], xyz[:, :, 1], p, levels=np.arange(0., 1.1, 0.1),
                       cmap="Blues", transform=proj, extend="max")
    
    for name, (slat, slon) in stations_2024.items():
        xyz = ax2.projection.transform_points(cartopy.crs.PlateCarree(), np.array([slon]), np.array([slat]))
        ax2.scatter(xyz[0, 0], xyz[0, 1], marker="^", color=station_color, s=35, edgecolor="k", linewidths=0.4, zorder=10)

    label_positions_2024 = {
        "AL945": (4, -28),
        "AU930": (18, -18),
        "BC840": (-16, 20),
        "KR835": (-38, 4),
        "WS833": (-38, -14),
        "WP937": (30, 10),
        "WI937": (28, -12),
    }
    for name, (slat, slon) in stations_2024.items():
        _label_station(ax2, slon, slat, name, label_positions_2024[name])
    
    ax2.text(-0.06, 0.98, "Coords: Geo", ha="left", va="top", rotation=90, 
             transform=ax2.transAxes, fontsize=6)
    ax2.text(0.02, 1.03, "(B) 8 April, 2024 GAE", ha="left", va="center", 
             transform=ax2.transAxes, fontsize=9, fontweight="bold")
    
    cax = fig.add_axes([0.92, 0.25, 0.015, 0.35])
    cbar = fig.colorbar(cf2, cax=cax)
    cbar.set_label(r"Obscuration ($\mathcal{O}_{193}$)", fontsize=8)
    cbar.ax.tick_params(labelsize=6)
    
    fig.subplots_adjust(wspace=0.12, hspace=0.1)
    
    out_png = Path(output_dir) / "Figure01.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    jgr_create_map()
