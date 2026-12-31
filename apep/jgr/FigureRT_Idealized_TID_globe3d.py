"""
Plot idealized TID ray paths on a local 3D Earth/globe view.

This script is intentionally separate from the raytrace runner. It reads the
saved ray path npz/csv files produced by ``jgr_idealized_tid_raytrace.py`` and
creates both an interactive Plotly HTML file and a static PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from shapely import contains_xy
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

from apep.jgr.jgr_idealized_tid_raytrace import (  # noqa: E402
    OUTPUT_DIR,
    build_idealized_rt,
    local_axes_to_latlon,
    latlon_to_local_axes,
    load_or_create_config,
    paths_path,
    plasma_freq_mhz,
    summary_path,
)


EARTH_RADIUS_KM = 6371.0
FREQUENCY_MHZ = 5.15
VERTICAL_EXAGGERATION = 8.0
RETURN_LIMIT_KM = 10.0
STATION_NAME = "White Sands Missile Range"
STATION_LAT = 32.382
STATION_LON = -106.477
MAX_BACKGROUND_RAYS = None
MAX_ESCAPE_RAYS = None
HTML_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_globe3d.html"
PNG_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_globe3d.png"
ZOOM_HTML_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_zoom3d_plasma.html"
ZOOM_PNG_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_zoom3d_plasma.png"
TRY_PLOTLY_PNG = False
EARTH_LAT_SPAN_DEG = 24.0
EARTH_LON_SPAN_DEG = 32.0


def visual_station():
    """Geographic anchor for placing the local ray paths on the map/terrain."""
    return STATION_LAT, STATION_LON, STATION_NAME


def unit_vectors(lat_deg: float, lon_deg: float):
    """Return local east, north, up unit vectors in an ECEF-like frame."""
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return east, north, up


def latlon_to_xyz(lat_deg, lon_deg, radius_km=EARTH_RADIUS_KM):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    x = radius_km * np.cos(lat) * np.cos(lon)
    y = radius_km * np.cos(lat) * np.sin(lon)
    z = radius_km * np.sin(lat)
    return x, y, z


def local_ray_to_xyz(x_km, y_km, z_km, lat0, lon0):
    """Convert local east/north/up ray coordinates to ECEF-like xyz."""
    east, north, up = unit_vectors(lat0, lon0)
    station = EARTH_RADIUS_KM * up
    x_km = np.asarray(x_km, dtype=float)
    y_km = np.asarray(y_km, dtype=float)
    z_km = np.asarray(z_km, dtype=float) * VERTICAL_EXAGGERATION
    xyz = (
        station[:, None]
        + east[:, None] * x_km[None, :]
        + north[:, None] * y_km[None, :]
        + up[:, None] * z_km[None, :]
    )
    return xyz[0], xyz[1], xyz[2]


def earth_patch(lat0, lon0, lat_span_deg=12.0, lon_span_deg=16.0, n_lat=42, n_lon=52):
    """Build a curved local Earth patch centered on the station."""
    lat = np.linspace(lat0 - lat_span_deg / 2, lat0 + lat_span_deg / 2, n_lat)
    lon = np.linspace(lon0 - lon_span_deg / 2, lon0 + lon_span_deg / 2, n_lon)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    x, y, z = latlon_to_xyz(lat_grid, lon_grid)
    return x, y, z, lat, lon, earth_texture(lat_grid, lon_grid)


def earth_patch_local(lat0, lon0, lat_span_deg=EARTH_LAT_SPAN_DEG, lon_span_deg=EARTH_LON_SPAN_DEG, n_lat=82, n_lon=104):
    """Return a local ENU curved Earth patch for the static PNG fallback."""
    lat = np.linspace(lat0 - lat_span_deg / 2, lat0 + lat_span_deg / 2, n_lat)
    lon = np.linspace(lon0 - lon_span_deg / 2, lon0 + lon_span_deg / 2, n_lon)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    gx, gy, gz = latlon_to_xyz(lat_grid, lon_grid)
    east, north, up = unit_vectors(lat0, lon0)
    station = EARTH_RADIUS_KM * up
    delta = np.stack([gx - station[0], gy - station[1], gz - station[2]], axis=0)
    local_x = east @ delta.reshape(3, -1)
    local_y = north @ delta.reshape(3, -1)
    local_z = up @ delta.reshape(3, -1)
    return (
        local_x.reshape(gx.shape),
        local_y.reshape(gx.shape),
        local_z.reshape(gx.shape),
        lat,
        lon,
        earth_texture(lat_grid, lon_grid),
    )


def geodetic_to_local_surface(lat, lon, lat0, lon0, z_offset_km=0.0):
    """Convert latitude/longitude points to local ENU curved Earth coordinates."""
    gx, gy, gz = latlon_to_xyz(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
    east, north, up = unit_vectors(lat0, lon0)
    station = EARTH_RADIUS_KM * up
    delta = np.vstack([gx - station[0], gy - station[1], gz - station[2]])
    return east @ delta, north @ delta, up @ delta + z_offset_km


def iter_polygons(geom):
    if geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        for part in geom.geoms:
            yield part


def iter_lines(geom):
    if geom.is_empty:
        return
    if isinstance(geom, LineString):
        yield geom
    elif isinstance(geom, MultiLineString):
        for part in geom.geoms:
            yield part


def natural_earth_extent(lat0, lon0):
    return box(
        lon0 - EARTH_LON_SPAN_DEG / 2,
        lat0 - EARTH_LAT_SPAN_DEG / 2,
        lon0 + EARTH_LON_SPAN_DEG / 2,
        lat0 + EARTH_LAT_SPAN_DEG / 2,
    )


def add_natural_earth_to_axis(ax, lat0, lon0):
    """Draw cached Natural Earth land and coastline on the local curved surface."""
    extent = natural_earth_extent(lat0, lon0)
    land_path = shpreader.natural_earth(resolution="50m", category="physical", name="land")
    coast_path = shpreader.natural_earth(resolution="50m", category="physical", name="coastline")

    land_verts = []
    for record in shpreader.Reader(land_path).geometries():
        clipped = record.intersection(extent)
        for poly in iter_polygons(clipped):
            lon_lat = np.asarray(poly.exterior.coords)
            if len(lon_lat) < 3:
                continue
            x, y, z = geodetic_to_local_surface(lon_lat[:, 1], lon_lat[:, 0], lat0, lon0, z_offset_km=2.0)
            land_verts.append(np.column_stack([x, y, z]))
    if land_verts:
        ax.add_collection3d(
            Poly3DCollection(
                land_verts,
                facecolor="#6f9655",
                edgecolor="0.25",
                linewidths=0.12,
                alpha=0.72,
                zorder=1,
            )
        )

    for record in shpreader.Reader(coast_path).geometries():
        clipped = record.intersection(extent)
        for line in iter_lines(clipped):
            lon_lat = np.asarray(line.coords)
            if len(lon_lat) < 2:
                continue
            x, y, z = geodetic_to_local_surface(lon_lat[:, 1], lon_lat[:, 0], lat0, lon0, z_offset_km=3.0)
            ax.plot(x, y, z, color="0.10", lw=0.75, alpha=0.95, zorder=2)


def add_natural_earth_to_plotly(fig, lat0, lon0):
    """Add real coastline traces to the interactive globe view."""
    extent = natural_earth_extent(lat0, lon0)
    coast_path = shpreader.natural_earth(resolution="50m", category="physical", name="coastline")
    for record in shpreader.Reader(coast_path).geometries():
        clipped = record.intersection(extent)
        for line in iter_lines(clipped):
            lon_lat = np.asarray(line.coords)
            if len(lon_lat) < 2:
                continue
            gx, gy, gz = latlon_to_xyz(lon_lat[:, 1], lon_lat[:, 0], EARTH_RADIUS_KM + 1.5)
            fig.add_trace(
                go.Scatter3d(
                    x=gx,
                    y=gy,
                    z=gz,
                    mode="lines",
                    line=dict(color="rgba(20,20,20,0.88)", width=3),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )


def cartopy_map_texture(lat0, lon0, half_width_km=460.0, n=220):
    """Render a 2D Cartopy map and return it as an RGBA texture."""
    lats, lons = local_axes_to_latlon(
        np.array([-half_width_km, half_width_km]),
        np.array([-half_width_km, half_width_km]),
        lat0,
        lon0,
    )
    extent = [float(np.min(lons)), float(np.max(lons)), float(np.min(lats)), float(np.max(lats))]

    fig = plt.figure(figsize=(n / 100, n / 100), dpi=100)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_position([0, 0, 1, 1])
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_axis_off()

    ocean = cfeature.NaturalEarthFeature("physical", "ocean", "50m", facecolor="#c9dce8", edgecolor="none")
    land = cfeature.NaturalEarthFeature("physical", "land", "50m", facecolor="#e4dcc4", edgecolor="none")
    lakes = cfeature.NaturalEarthFeature("physical", "lakes", "10m", facecolor="#9fc4d8", edgecolor="#6c91a4", linewidth=0.15)
    states = cfeature.NaturalEarthFeature(
        "cultural",
        "admin_1_states_provinces_lakes",
        "110m",
        facecolor="none",
        edgecolor="#555555",
        linewidth=0.35,
    )
    borders = cfeature.NaturalEarthFeature(
        "cultural",
        "admin_0_boundary_lines_land",
        "110m",
        facecolor="none",
        edgecolor="#222222",
        linewidth=0.50,
    )
    coastline = cfeature.NaturalEarthFeature(
        "physical",
        "coastline",
        "50m",
        facecolor="none",
        edgecolor="#466b75",
        linewidth=0.3,
    )

    ax.add_feature(ocean, zorder=0)
    ax.add_feature(land, zorder=1)
    ax.add_feature(lakes, zorder=2)
    ax.add_feature(coastline, zorder=3)
    ax.add_feature(states, zorder=4)
    ax.add_feature(borders, zorder=5)

    fig.canvas.draw()
    texture = np.asarray(fig.canvas.buffer_rgba(), dtype=float) / 255.0
    plt.close(fig)
    return np.flipud(texture)


def local_terrain_surface(lat0, lon0, half_width_km=460.0, n=320):
    """
    Build a close, neutral local map base.

    The ground is intentionally uniform so it is not confused with electron
    density, plasma frequency, or terrain elevation.
    """
    x = np.linspace(-half_width_km, half_width_km, n)
    y = np.linspace(-half_width_km, half_width_km, n)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)
    texture = cartopy_map_texture(lat0, lon0, half_width_km=half_width_km, n=n)
    return xx, yy, zz, texture


def local_terrain_height(x_km, y_km, lat0, lon0, land_weight=None):
    x_km = np.asarray(x_km, dtype=float)
    return np.zeros_like(x_km)


def local_extent_box(lat0, lon0, half_width_km=470.0):
    lats, lons = local_axes_to_latlon(
        np.array([-half_width_km, half_width_km]),
        np.array([-half_width_km, half_width_km]),
        lat0,
        lon0,
    )
    return box(float(np.min(lons)), float(np.min(lats)), float(np.max(lons)), float(np.max(lats)))


def add_local_boundary_lines(ax, lat0, lon0):
    """Draw state and national borders over the close local map surface."""
    extent = local_extent_box(lat0, lon0)
    layers = [
        ("110m", "cultural", "admin_1_states_provinces_lakes", "0.20", 0.85, 0.90),
        ("110m", "cultural", "admin_0_boundary_lines_land", "0.08", 1.15, 0.95),
    ]
    for resolution, category, name, color, lw, alpha in layers:
        path = shpreader.natural_earth(resolution=resolution, category=category, name=name)
        for geom in shpreader.Reader(path).geometries():
            if not geom.intersects(extent):
                continue
            clipped = geom.intersection(extent)
            for line in iter_lines(clipped):
                lon_lat = np.asarray(line.coords)
                if len(lon_lat) < 2:
                    continue
                x, y = latlon_to_local_axes(lon_lat[:, 1], lon_lat[:, 0], lat0, lon0)
                z = local_terrain_height(x, y, lat0, lon0) + 7.0
                ax.plot(x, y, z, color=color, lw=lw, alpha=alpha, zorder=2)
            for poly in iter_polygons(clipped):
                lon_lat = np.asarray(poly.exterior.coords)
                if len(lon_lat) < 2:
                    continue
                x, y = latlon_to_local_axes(lon_lat[:, 1], lon_lat[:, 0], lat0, lon0)
                z = local_terrain_height(x, y, lat0, lon0) + 7.0
                ax.plot(x, y, z, color=color, lw=lw, alpha=alpha, zorder=2)


def add_local_water_bodies(ax, lat0, lon0):
    """Draw cached Natural Earth lakes/water bodies on the local map base."""
    extent = local_extent_box(lat0, lon0)
    lake_path = shpreader.natural_earth(resolution="10m", category="physical", name="lakes")
    water_verts = []
    for geom in shpreader.Reader(lake_path).geometries():
        if not geom.intersects(extent):
            continue
        clipped = geom.intersection(extent)
        for poly in iter_polygons(clipped):
            lon_lat = np.asarray(poly.exterior.coords)
            if len(lon_lat) < 3:
                continue
            x, y = latlon_to_local_axes(lon_lat[:, 1], lon_lat[:, 0], lat0, lon0)
            z = local_terrain_height(x, y, lat0, lon0) + 4.5
            water_verts.append(np.column_stack([x, y, z]))
    if water_verts:
        ax.add_collection3d(
            Poly3DCollection(
                water_verts,
                facecolor="#8db7cf",
                edgecolor="#3d6d89",
                linewidths=0.28,
                alpha=0.72,
                zorder=1,
            )
        )


def add_local_county_boundaries(ax, lat0, lon0):
    """
    Placeholder for county boundaries.

    No local county shapefile was found in the workspace or Cartopy cache. If a
    TIGER/Line or cartographic county shapefile is added later, this is the
    place to render it in local XL/YL coordinates.
    """
    return 0


def earth_texture(lat_grid, lon_grid):
    """
    Natural Earth land/ocean texture for the local globe view.

    This is real coastline/land-mask context from cached Natural Earth data. It
    is not a DEM, so it does not include terrain elevation.
    """
    extent = box(float(np.nanmin(lon_grid)), float(np.nanmin(lat_grid)), float(np.nanmax(lon_grid)), float(np.nanmax(lat_grid)))
    land_path = shpreader.natural_earth(resolution="50m", category="physical", name="land")
    clipped = []
    for geom in shpreader.Reader(land_path).geometries():
        if not geom.intersects(extent):
            continue
        part = geom.intersection(extent)
        if not part.is_empty:
            clipped.append(part)
    if not clipped:
        return np.full_like(lat_grid, 0.12, dtype=float)
    land = unary_union(clipped)
    land_mask = contains_xy(land, lon_grid, lat_grid)
    texture = np.where(land_mask, 0.76, 0.16)
    texture += np.where(
        land_mask,
        0.10 * np.sin(np.deg2rad(lat_grid * 11.0)) * np.cos(np.deg2rad(lon_grid * 8.0)),
        0.04 * np.sin(np.deg2rad(lat_grid * 7.0)),
    )
    return np.clip(texture, 0.0, 1.0)


def add_graticule(fig, lat0, lon0, lat_values, lon_values):
    for lat in lat_values[::2]:
        lon = np.linspace(lon_values.min(), lon_values.max(), 220)
        x, y, z = latlon_to_xyz(np.full_like(lon, lat), lon)
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line=dict(color="rgba(255,255,255,0.24)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for lon in lon_values[::2]:
        lat = np.linspace(lat_values.min(), lat_values.max(), 180)
        x, y, z = latlon_to_xyz(lat, np.full_like(lat, lon))
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line=dict(color="rgba(255,255,255,0.24)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )


def sampled_rows(rows: pd.DataFrame, max_rows: int):
    if max_rows is None:
        return rows
    if len(rows) <= max_rows:
        return rows
    idx = np.linspace(0, len(rows) - 1, max_rows).round().astype(int)
    return rows.iloc[idx]


def select_ray_groups(summary: pd.DataFrame):
    ground = summary.loc[summary["status"] == "ground"].copy()
    selected = ground.loc[
        (ground["x_ground_km"].abs() <= RETURN_LIMIT_KM)
        & (ground["y_ground_km"].abs() <= RETURN_LIMIT_KM)
    ].copy()
    background = ground.loc[~ground["path_key"].isin(selected["path_key"])].copy()
    background = sampled_rows(background.sort_values(["azimuth_deg", "elevation_deg"]), MAX_BACKGROUND_RAYS)
    escape = summary.loc[summary["status"].isin(["domain", "length"])].copy()
    escape = sampled_rows(escape.sort_values(["azimuth_deg", "elevation_deg"]), MAX_ESCAPE_RAYS)
    return selected, background, escape


def add_ray_traces(fig, paths, rows, lat0, lon0, color, width, name, opacity=1.0, showlegend_once=True):
    shown = False
    for _, row in rows.iterrows():
        key = row["path_key"]
        x, y, z = local_ray_to_xyz(paths[f"{key}_x"], paths[f"{key}_y"], paths[f"{key}_z"], lat0, lon0)
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line=dict(color=color, width=width),
                opacity=opacity,
                name=name,
                showlegend=(showlegend_once and not shown),
                hovertemplate=(
                    f"{name}<br>"
                    + "az=%{customdata[0]:.1f} deg<br>"
                    + "el=%{customdata[1]:.1f} deg<br>"
                    + "height=%{customdata[2]:.1f} km<extra></extra>"
                ),
                customdata=np.column_stack(
                    [
                        np.full_like(paths[f"{key}_z"], row["azimuth_deg"], dtype=float),
                        np.full_like(paths[f"{key}_z"], row["elevation_deg"], dtype=float),
                        paths[f"{key}_z"],
                    ]
                ),
            )
        )
        shown = True


def make_figure():
    config = load_or_create_config()
    lat0, lon0, station_name = visual_station()

    summary = pd.read_csv(summary_path(FREQUENCY_MHZ))
    paths = np.load(paths_path(FREQUENCY_MHZ))
    selected, background, escape = select_ray_groups(summary)
    print(
        f"{FREQUENCY_MHZ:.2f} MHz rays: selected={len(selected)}, "
        f"background={len(background)}, escaping/domain={len(escape)}"
    )

    fig = go.Figure()
    xs, ys, zs, lat_values, lon_values, texture = earth_patch(lat0, lon0)
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            surfacecolor=np.zeros_like(xs),
            colorscale=[[0.0, "rgb(37,105,157)"], [1.0, "rgb(37,105,157)"]],
            showscale=False,
            opacity=0.90,
            hoverinfo="skip",
            name="Earth",
        )
    )
    add_graticule(fig, lat0, lon0, lat_values, lon_values)
    add_natural_earth_to_plotly(fig, lat0, lon0)

    sx, sy, sz = latlon_to_xyz(lat0, lon0)
    fig.add_trace(
        go.Scatter3d(
            x=[sx],
            y=[sy],
            z=[sz],
            mode="markers+text",
            marker=dict(size=6, color="black"),
            text=[station_name],
            textposition="top center",
            name="Transmitter",
            showlegend=True,
        )
    )

    add_ray_traces(
        fig,
        paths,
        background,
        lat0,
        lon0,
        color="rgba(25,25,25,0.30)",
        width=1.1,
        name="Other ground returns",
        opacity=0.34,
    )
    add_ray_traces(
        fig,
        paths,
        escape,
        lat0,
        lon0,
        color="rgba(170,0,170,0.38)",
        width=1.1,
        name="Domain/length rays",
        opacity=0.42,
    )
    add_ray_traces(
        fig,
        paths,
        selected,
        lat0,
        lon0,
        color="rgb(0,130,45)",
        width=4.0,
        name=f"Returns within +/-{RETURN_LIMIT_KM:.0f} km",
        opacity=1.0,
    )

    east, north, up = unit_vectors(lat0, lon0)
    station_xyz = EARTH_RADIUS_KM * up
    camera_vector = 1.9 * up - 0.45 * east + 0.55 * north
    camera_eye = dict(x=float(camera_vector[0]), y=float(camera_vector[1]), z=float(camera_vector[2]))

    pad_km = 900
    axis_min = station_xyz - pad_km
    axis_max = station_xyz + pad_km
    fig.update_layout(
        title=(
            f"Idealized TID ray paths over local Earth view, "
            f"{station_name}, f={FREQUENCY_MHZ:.2f} MHz, vertical x{VERTICAL_EXAGGERATION:g}"
        ),
        width=1200,
        height=900,
        margin=dict(l=0, r=0, b=0, t=70),
        scene=dict(
            xaxis=dict(visible=False, range=[axis_min[0], axis_max[0]]),
            yaxis=dict(visible=False, range=[axis_min[1], axis_max[1]]),
            zaxis=dict(visible=False, range=[axis_min[2], axis_max[2]]),
            aspectmode="data",
            camera=dict(eye=camera_eye),
            bgcolor="white",
        ),
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor="rgba(255,255,255,0.72)",
            bordercolor="rgba(0,0,0,0.20)",
            borderwidth=1,
            font=dict(size=16),
        ),
        font=dict(family="Arial", size=18, color="black"),
    )
    return fig


def make_static_png():
    """Create a static PNG with Matplotlib when Plotly/Kaleido export is slow."""
    config = load_or_create_config()
    lat0, lon0, station_name = visual_station()

    summary = pd.read_csv(summary_path(FREQUENCY_MHZ))
    paths = np.load(paths_path(FREQUENCY_MHZ))
    selected, background, escape = select_ray_groups(summary)

    fig = plt.figure(figsize=(9.4, 7.2))
    ax = fig.add_subplot(111, projection="3d")

    tx, ty, tz, terrain_colors = local_terrain_surface(lat0, lon0)
    ax.plot_surface(
        tx,
        ty,
        tz,
        facecolors=terrain_colors,
        alpha=0.96,
        linewidth=0,
        antialiased=True,
        shade=False,
        zorder=0,
    )
    add_local_water_bodies(ax, lat0, lon0)
    add_local_county_boundaries(ax, lat0, lon0)
    add_local_boundary_lines(ax, lat0, lon0)

    def plot_rows(rows, color, lw, alpha, zorder):
        for _, row in rows.iterrows():
            key = row["path_key"]
            ax.plot(
                paths[f"{key}_x"],
                paths[f"{key}_y"],
                np.asarray(paths[f"{key}_z"], dtype=float) * VERTICAL_EXAGGERATION,
                color=color,
                lw=lw,
                alpha=alpha,
                zorder=zorder,
            )

    plot_rows(background, "0.12", 0.38, 0.24, 3)
    if not escape.empty:
        plot_rows(escape, "#aa00aa", 0.42, 0.34, 4)
    plot_rows(selected, "#00822d", 1.55, 0.98, 6)
    ax.scatter([0], [0], [0], s=32, c="black", depthshade=False, zorder=8)

    ax.set_xlim(-420, 420)
    ax.set_ylim(-420, 420)
    ax.set_zlim(-30, 2600)
    ax.set_box_aspect((1, 1, 1.18))
    ax.view_init(elev=20, azim=-34)
    ax.set_axis_off()
    ax.set_title(
        f"Idealized TID ray paths over local terrain view\n"
        f"{station_name}, f={FREQUENCY_MHZ:.2f} MHz, vertical x{VERTICAL_EXAGGERATION:g}",
        fontsize=13,
        pad=7,
    )
    legend_handles = [
        plt.Line2D([0], [0], color="#00822d", lw=2.0, label=f"Returns within +/-{RETURN_LIMIT_KM:.0f} km"),
        plt.Line2D([0], [0], color="0.12", lw=1.0, alpha=0.55, label="Other ground returns"),
        plt.Line2D([0], [0], color="#aa00aa", lw=1.0, alpha=0.65, label="Domain/length rays"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=True)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.90)
    fig.savefig(PNG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved: {PNG_PATH}", flush=True)


def plasma_slices(config):
    rt = build_idealized_rt(config)
    station = config["station"]
    x_km, y_km = latlon_to_local_axes(rt.profile.lats, rt.profile.lons, station["lat"], station["lon"])
    z_km = np.asarray(rt.profile.alts_km, dtype=float)
    fp = plasma_freq_mhz(rt.profile.ne_m3)
    ix0 = int(np.nanargmin(np.abs(x_km)))
    iy0 = int(np.nanargmin(np.abs(y_km)))
    return {
        "x": x_km,
        "y": y_km,
        "z": z_km,
        "xz": fp[iy0, :, :].T,
        "yz": fp[:, ix0, :].T,
    }


def make_zoomed_plotly(config):
    slices = plasma_slices(config)
    summary = pd.read_csv(summary_path(FREQUENCY_MHZ))
    paths = np.load(paths_path(FREQUENCY_MHZ))
    selected, background, escape = select_ray_groups(summary)

    x = slices["x"]
    y = slices["y"]
    z = slices["z"]
    x_grid, z_grid_x = np.meshgrid(x, z)
    y_grid_x = np.zeros_like(x_grid)
    y_grid, z_grid_y = np.meshgrid(y, z)
    x_grid_y = np.zeros_like(y_grid)

    colorscale = "PuOr"
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=x_grid,
            y=y_grid_x,
            z=z_grid_x,
            surfacecolor=slices["xz"],
            colorscale=colorscale,
            cmin=1.0,
            cmax=5.2,
            opacity=0.66,
            showscale=True,
            colorbar=dict(title="f<sub>p</sub> [MHz]", len=0.58, x=0.92),
            name="XL plasma slice",
            hovertemplate="x=%{x:.1f} km<br>z=%{z:.1f} km<br>fp=%{surfacecolor:.2f} MHz<extra></extra>",
        )
    )
    fig.add_trace(
        go.Surface(
            x=x_grid_y,
            y=y_grid,
            z=z_grid_y,
            surfacecolor=slices["yz"],
            colorscale=colorscale,
            cmin=1.0,
            cmax=5.2,
            opacity=0.48,
            showscale=False,
            name="YL plasma slice",
            hovertemplate="y=%{y:.1f} km<br>z=%{z:.1f} km<br>fp=%{surfacecolor:.2f} MHz<extra></extra>",
        )
    )
    fig.add_trace(
        go.Surface(
            x=np.array([[-220, 220], [-220, 220]], dtype=float),
            y=np.array([[-220, -220], [220, 220]], dtype=float),
            z=np.zeros((2, 2), dtype=float),
            surfacecolor=np.zeros((2, 2), dtype=float),
            colorscale=[[0.0, "rgb(180,180,180)"], [1.0, "rgb(180,180,180)"]],
            showscale=False,
            opacity=1.0,
            hoverinfo="skip",
            name="Ground",
        )
    )

    def add_local_rows(rows, color, width, name, opacity):
        shown = False
        for _, row in rows.iterrows():
            key = row["path_key"]
            fig.add_trace(
                go.Scatter3d(
                    x=paths[f"{key}_x"],
                    y=paths[f"{key}_y"],
                    z=paths[f"{key}_z"],
                    mode="lines",
                    line=dict(color=color, width=width),
                    opacity=opacity,
                    name=name,
                    showlegend=not shown,
                    hovertemplate=(
                        f"{name}<br>az={row['azimuth_deg']:.1f} deg<br>"
                        f"el={row['elevation_deg']:.1f} deg<extra></extra>"
                    ),
                )
            )
            shown = True

    add_local_rows(background, "rgba(20,20,20,0.45)", 2.0, "Other ground returns", 0.55)
    add_local_rows(escape, "rgba(170,0,170,0.55)", 2.0, "Domain/length rays", 0.62)
    add_local_rows(selected, "rgb(0,130,45)", 5.0, f"Returns within +/-{RETURN_LIMIT_KM:.0f} km", 1.0)
    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers",
            marker=dict(size=5, color="black"),
            name="Transmitter",
        )
    )
    fig.update_layout(
        title=f"Zoomed idealized TID ray paths and plasma structure, f={FREQUENCY_MHZ:.2f} MHz",
        width=1200,
        height=900,
        margin=dict(l=0, r=0, b=0, t=55),
        scene=dict(
            xaxis=dict(title="XL, km", range=[-220, 220], backgroundcolor="white"),
            yaxis=dict(title="YL, km", range=[-220, 220], backgroundcolor="white"),
            zaxis=dict(title="Height, km", range=[0, 600], backgroundcolor="white"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.78),
            camera=dict(eye=dict(x=1.55, y=-1.75, z=1.05)),
        ),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.72)"),
        font=dict(family="Arial", size=16, color="black"),
    )
    return fig


def make_zoomed_static_png(config):
    slices = plasma_slices(config)
    summary = pd.read_csv(summary_path(FREQUENCY_MHZ))
    paths = np.load(paths_path(FREQUENCY_MHZ))
    selected, background, escape = select_ray_groups(summary)

    fig = plt.figure(figsize=(9.2, 7.4))
    ax = fig.add_subplot(111, projection="3d")
    norm = plt.Normalize(1.0, 5.2)
    cmap = plt.get_cmap("PuOr")

    x = slices["x"]
    y = slices["y"]
    z = slices["z"]
    x_grid, z_grid_x = np.meshgrid(x, z)
    y_grid_x = np.zeros_like(x_grid)
    y_grid, z_grid_y = np.meshgrid(y, z)
    x_grid_y = np.zeros_like(y_grid)

    ax.plot_surface(
        x_grid,
        y_grid_x,
        z_grid_x,
        facecolors=cmap(norm(slices["xz"])),
        rstride=2,
        cstride=2,
        linewidth=0,
        antialiased=False,
        shade=False,
        alpha=0.64,
    )
    ax.plot_surface(
        x_grid_y,
        y_grid,
        z_grid_y,
        facecolors=cmap(norm(slices["yz"])),
        rstride=2,
        cstride=2,
        linewidth=0,
        antialiased=False,
        shade=False,
        alpha=0.42,
    )
    gx, gy = np.meshgrid(np.linspace(-220, 220, 2), np.linspace(-220, 220, 2))
    ax.plot_surface(gx, gy, np.zeros_like(gx), color="0.72", alpha=1.0, linewidth=0)

    def plot_rows(rows, color, lw, alpha, zorder):
        for _, row in rows.iterrows():
            key = row["path_key"]
            ax.plot(
                paths[f"{key}_x"],
                paths[f"{key}_y"],
                paths[f"{key}_z"],
                color=color,
                lw=lw,
                alpha=alpha,
                zorder=zorder,
            )

    plot_rows(background, "0.08", 0.55, 0.34, 5)
    plot_rows(escape, "#aa00aa", 0.55, 0.50, 6)
    plot_rows(selected, "#00822d", 1.9, 0.98, 8)
    ax.scatter([0], [0], [0], s=28, c="black", depthshade=False, zorder=9)

    ax.set_xlim(-220, 220)
    ax.set_ylim(-220, 220)
    ax.set_zlim(0, 600)
    ax.set_xlabel("XL, km", labelpad=8)
    ax.set_ylabel("YL, km", labelpad=8)
    ax.set_zlabel("Height, km", labelpad=8)
    ax.set_box_aspect((1, 1, 0.78))
    ax.view_init(elev=24, azim=-48)
    ax.set_title(f"Zoomed idealized TID ray paths and plasma structure\nf={FREQUENCY_MHZ:.2f} MHz", pad=12)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cb = fig.colorbar(mappable, ax=ax, shrink=0.62, pad=0.08)
    cb.set_label(r"$f_p$ [MHz]")
    ax.legend(
        handles=[
            plt.Line2D([0], [0], color="#00822d", lw=2.0, label=f"Returns within +/-{RETURN_LIMIT_KM:.0f} km"),
            plt.Line2D([0], [0], color="0.08", lw=1.0, alpha=0.55, label="Other ground returns"),
            plt.Line2D([0], [0], color="#aa00aa", lw=1.0, alpha=0.65, label="Domain/length rays"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
    )
    fig.subplots_adjust(left=0.0, right=0.92, bottom=0.02, top=0.93)
    fig.savefig(ZOOM_PNG_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved: {ZOOM_PNG_PATH}", flush=True)


def main():
    config = load_or_create_config()
    fig = make_figure()
    fig.write_html(HTML_PATH, include_plotlyjs="cdn")
    print(f"Saved: {HTML_PATH}", flush=True)
    if TRY_PLOTLY_PNG:
        try:
            fig.write_image(PNG_PATH, width=1200, height=900, scale=1)
            print(f"Saved: {PNG_PATH}", flush=True)
            return
        except Exception as exc:
            print(f"PNG export failed: {exc}", flush=True)
            print("Falling back to Matplotlib static PNG.", flush=True)
    make_static_png()
    zoom_fig = make_zoomed_plotly(config)
    zoom_fig.write_html(ZOOM_HTML_PATH, include_plotlyjs="cdn")
    print(f"Saved: {ZOOM_HTML_PATH}", flush=True)
    make_zoomed_static_png(config)


if __name__ == "__main__":
    main()
