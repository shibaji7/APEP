"""
JGR-Style Figure 10: G-condition comparison.

Compares event-specific stations: 2017 Boulder, 2023 WS833, and 2024 WI937
when scaled critical-frequency data are available.

Data sources:
- Critical frequencies: data/2017/boulder.sav and data/2023/rsf_scaled_20231014_WS833.csv.
- WI937 2024 raw NGI/SAM files are present, but no scaled foF1/foF2 product
  is available in the repo yet.
- Peak obscuration timing/value: event mask NetCDF files sampled at each station.
- GITM model proxy, when available: profile .sav files under
  /home/chakras4/Modeled-Electron-Densities/GITM/<event>/ containing alt and eden.
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.io import readsav
import xarray as xr

from apep.jgr.style import apply_jgr_style
from pynasonde.digisonde.digi_utils import get_digisonde_info


EVENTS = {
    2017: {
        "label": "2017 Total / Boulder",
        "station": "BC840",
        "source": "sav_2017",
        "file": Path("data/2017/boulder.sav"),
        "color": "#2ca02c",
        "mask_folder": Path("/home/chakras4/Research/code_backups/SolarEclipse/database/Occultation"),
        "file_ext": "_150km_171_1.nc",
        "mask_var": "of",
        "window": (dt.datetime(2017, 8, 21, 16), dt.datetime(2017, 8, 21, 19, 30)),
        "event_start": dt.datetime(2017, 8, 21, 16),
    },
    2023: {
        "label": "2023 Annular / Boulder",
        "station": "BC840",
        "source": "digisonde_csv",
        "file": Path("data/2023/BC840.csv"),
        "color": "#1f77b4",
        "mask_folder": Path("data/2023/mask/"),
        "file_ext": "_150km_193_1.nc",
        "mask_var": "of",
        "window": (dt.datetime(2023, 10, 14, 13), dt.datetime(2023, 10, 14, 21)),
        "gitm_folder": Path("/home/chakras4/Modeled-Electron-Densities/GITM/20231014"),
    },
    2024: {
        "label": "2024 Total / WI937",
        "station": "WI937",
        "source": "wi937_raw",
        "file": None,
        "color": "#d62728",
        "mask_folder": Path("data/2024/mask/"),
        "file_ext": "_150km_alleof.nc",
        "mask_var": "193",
        "window": (dt.datetime(2024, 4, 8, 15), dt.datetime(2024, 4, 8, 22)),
        "raw_folder": Path("/media/chakras4/Crucial X9/Solar_Eclipse_2024/public/WI937/individual/2024/099"),
        "gitm_folder": Path("/home/chakras4/Modeled-Electron-Densities/GITM/20240408"),
    },
}

F1_ALT_BAND_M = (140e3, 220e3)
F2_ALT_BAND_M = (220e3, 450e3)


def available_mask_files(cfg):
    files = []
    for mask_file in sorted(Path(cfg["mask_folder"]).glob(f"*{cfg['file_ext']}")):
        try:
            mask_time = dt.datetime.strptime(mask_file.name[:14], "%Y%m%d%H%M%S")
        except ValueError:
            continue
        if cfg["window"][0] <= mask_time <= cfg["window"][1]:
            files.append((mask_time, mask_file))
    return files


def read_mask_obscuration(mask_file, lat0, lon0, mask_var):
    with xr.open_dataset(mask_file) as ds:
        of = np.asarray(ds[mask_var], dtype=float)
        lat = np.asarray(ds["glat"], dtype=float)
        lon = np.asarray(ds["glon"], dtype=float)

    if lon0 > 180:
        lon0 -= 360.0
    if np.nanmax(lon) > 180 and lon0 < 0:
        lon0 += 360.0

    ilat = np.nanargmin(np.abs(lat - lat0))
    ilon = np.nanargmin(np.abs(lon - lon0))
    return 1.0 - float(of[ilat, ilon])


def eclipse_peak_time(cfg):
    mask_files = available_mask_files(cfg)
    if not mask_files:
        return None, np.nan

    info = get_digisonde_info(cfg["station"])
    rows = []
    for mask_time, mask_file in mask_files:
        try:
            rows.append((mask_time, read_mask_obscuration(mask_file, info["LAT"], info["LONG"], cfg["mask_var"])))
        except Exception:
            continue
    if len(rows) < 3:
        return None, np.nan

    times = np.asarray([r[0] for r in rows], dtype=object)
    obscuration = np.asarray([r[1] for r in rows], dtype=float)
    peak_idx = np.nanargmax(obscuration)
    return times[peak_idx], obscuration[peak_idx]


def clean_physical_ranges(df):
    ranges = {
        "foF1": (1.0, 7.0),
        "foF2": (2.0, 15.0),
        "hmF2": (150.0, 450.0),
        "hmF1": (90.0, 260.0),
    }
    for col, (lo, hi) in ranges.items():
        df.loc[~df[col].between(lo, hi), col] = np.nan
    return df


def load_2017_sav(cfg):
    data = readsav(str(cfg["file"]), python_dict=True, verbose=False)
    timevals = np.asarray(data["timevals"], dtype=float)
    df = pd.DataFrame(
        {
            "datetime": [cfg["event_start"] + dt.timedelta(minutes=float(m)) for m in timevals],
            "foF1": np.asarray(data["fof1"], dtype=float),
            "foF2": np.asarray(data["fof2"], dtype=float),
            "hmF2": np.nan,
            "hmF1": np.nan,
        }
    )
    df[["foF1", "foF2"]] = df[["foF1", "foF2"]].replace(0.0, np.nan)
    return df


def load_ws833_rsf(cfg):
    df = pd.read_csv(cfg["file"])
    df["datetime"] = pd.to_datetime(df["time"], errors="coerce")
    df["foF1"] = pd.to_numeric(df["ransac_foF1_mhz"], errors="coerce")
    df["foF2"] = pd.to_numeric(df["ransac_foF2_mhz"], errors="coerce")
    df["hmF2"] = pd.to_numeric(df.get("ransac_hmF2_km", np.nan), errors="coerce")
    df["hmF1"] = np.nan
    return df


def load_digisonde_csv(cfg):
    df = pd.read_csv(cfg["file"])
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce")
    df["foF1"] = pd.to_numeric(df["foF1p"], errors="coerce")
    df["foF2"] = pd.to_numeric(df["foF2"], errors="coerce")
    df["hmF2"] = pd.to_numeric(df["hmF2"], errors="coerce")
    df["hmF1"] = pd.to_numeric(df["hmF1"], errors="coerce")
    return df


def load_wi937_scaled_placeholder(cfg):
    raw_folder = cfg.get("raw_folder")
    print(
        "2024 WI937 observation skipped: raw NGI/SAM files are present, "
        f"but no scaled foF1/foF2 table was found under {raw_folder}"
    )
    return pd.DataFrame(columns=["datetime", "foF1", "foF2", "hmF2", "hmF1"])


def load_observation_dataframe(year, cfg):
    if cfg["source"] == "sav_2017":
        return load_2017_sav(cfg)
    if cfg["source"] == "ws833_rsf":
        return load_ws833_rsf(cfg)
    if cfg["source"] == "digisonde_csv":
        return load_digisonde_csv(cfg)
    if cfg["source"] == "wi937_raw":
        return load_wi937_scaled_placeholder(cfg)
    raise ValueError(f"Unknown source type for {year}: {cfg['source']}")


def load_event(year, cfg):
    df = load_observation_dataframe(year, cfg)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df[(df["datetime"] >= cfg["window"][0]) & (df["datetime"] <= cfg["window"][1])].copy()
    for col in ("foF1", "foF2", "hmF2", "hmF1"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = clean_physical_ranges(df)

    peak_time, peak_obscuration = eclipse_peak_time(cfg)
    if peak_time is None:
        raise RuntimeError(f"Could not determine peak obscuration time for {year}")

    df["t_rel_hr"] = (df["datetime"] - peak_time).dt.total_seconds() / 3600.0
    with np.errstate(divide="ignore", invalid="ignore"):
        df["f1f2_ratio"] = (df["foF1"] / df["foF2"]) ** 2
    df.loc[~df["f1f2_ratio"].between(0, 1.5), "f1f2_ratio"] = np.nan

    return {
        "year": year,
        "label": cfg["label"],
        "station": cfg["station"],
        "color": cfg["color"],
        "peak_time": peak_time,
        "peak_obscuration": peak_obscuration,
        "df": df.sort_values("datetime"),
    }


def parse_gitm_time(path, cfg):
    stem = path.stem
    token = stem[:13]
    if token[:6].isdigit() and "_" in token:
        return dt.datetime.strptime(token, "%y%m%d_%H%M%S")

    if "2DUSR_t" in stem:
        time_token = stem.split("_")[-1]
        hour, minute, second = int(time_token[:2]), int(time_token[2:4]), int(time_token[4:6])
        event_day = cfg["window"][0].date()
        return dt.datetime.combine(event_day, dt.time(hour, minute, second))

    raise ValueError(f"Cannot parse GITM time from {path.name}")


def nearest_gitm_profile(eden, lat_grid, lon_grid, lat0, lon0):
    if lon_grid.ndim == 1:
        lon_target = np.deg2rad(lon0 % 360.0) if np.nanmax(lon_grid) <= 2 * np.pi + 0.1 else lon0 % 360.0
        ilat = np.nanargmin(np.abs(lat_grid - lat0))
        ilon = np.nanargmin(np.abs(lon_grid - lon_target))
        return eden[:, ilat, ilon]

    lon_target = np.deg2rad(lon0 % 360.0) if np.nanmax(lon_grid) <= 2 * np.pi + 0.1 else lon0 % 360.0
    distance = np.abs(lat_grid - lat0) + np.abs(lon_grid - lon_target)
    ilat, ilon = np.unravel_index(np.nanargmin(distance), distance.shape)
    return eden[:, ilat, ilon]


def load_gitm_density_proxy(year, cfg, peak_time, station="BC840"):
    folder = cfg.get("gitm_folder")
    if not folder or not folder.exists():
        print(f"{year} GITM overlay skipped: missing folder {folder}")
        return None

    files = sorted(folder.glob("*.sav"))
    if not files:
        print(f"{year} GITM overlay skipped: no .sav files in {folder}")
        return None

    first = readsav(str(files[0]), python_dict=True, verbose=False)
    if "eden" not in first or "alt" not in first:
        print(f"{year} GITM overlay skipped: files do not contain profile variables alt/eden")
        return None

    station_info = get_digisonde_info(station)
    lat0 = float(station_info["LAT"])
    lon0 = float(station_info["LONG"])
    rows = []

    for sav_file in files:
        try:
            model_time = parse_gitm_time(sav_file, cfg)
        except ValueError:
            continue
        t_rel_hr = (model_time - peak_time).total_seconds() / 3600.0
        if t_rel_hr < -3.5 or t_rel_hr > 4.0:
            continue

        data = readsav(str(sav_file), python_dict=True, verbose=False)
        if "eden" not in data or "alt" not in data:
            continue

        alt = np.asarray(data["alt"], dtype=float)
        eden = np.asarray(data["eden"], dtype=float)
        f1_band = (alt >= F1_ALT_BAND_M[0]) & (alt <= F1_ALT_BAND_M[1])
        f2_band = (alt >= F2_ALT_BAND_M[0]) & (alt <= F2_ALT_BAND_M[1])
        if not f1_band.any() or not f2_band.any():
            continue

        profile = nearest_gitm_profile(eden, np.asarray(data["lat"]), np.asarray(data["lon"]), lat0, lon0)
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_peak = np.nanmax(profile[f1_band])
            f2_peak = np.nanmax(profile[f2_band])
            proxy = f1_peak / f2_peak
        if np.isfinite(proxy):
            rows.append((t_rel_hr, proxy))

    if not rows:
        print(f"{year} GITM overlay skipped: no finite profile proxy values in plotting window")
        return None

    rows = np.asarray(sorted(rows), dtype=float)
    print(f"{year} GITM overlay: {len(rows)} profile points from {folder}")
    return rows[:, 0], rows[:, 1]


def plot_series(
    ax,
    x,
    y,
    *,
    color,
    linestyle="-",
    label=None,
    marker="o",
    markersize=3.0,
    linewidth=1.15,
):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() == 0:
        return
    ax.plot(
        x[valid],
        y[valid],
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        markeredgewidth=0,
        alpha=0.9,
        label=label,
    )


def plot_observed_proxy(ax, x, y, *, color, label):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() == 0:
        return False

    order = np.argsort(x[valid])
    xs = x[valid][order]
    ys = y[valid][order]
    y_trend = (
        pd.Series(ys)
        .rolling(window=5, center=True, min_periods=2)
        .median()
        .rolling(window=5, center=True, min_periods=2)
        .mean()
        .interpolate(limit_direction="both")
        .to_numpy(dtype=float)
    )

    ax.plot(
        xs,
        ys,
        linestyle="None",
        marker="o",
        markersize=3.0,
        markeredgewidth=0,
        color=color,
        alpha=0.35,
    )
    ax.plot(
        xs,
        y_trend,
        color=color,
        linestyle="-",
        linewidth=1.6,
        alpha=0.98,
        label=label,
    )
    return True


def plot_frequency_trace(ax, x, y, *, color, label, marker):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() == 0:
        return False

    order = np.argsort(x[valid])
    xs = x[valid][order]
    ys = y[valid][order]
    ax.plot(
        xs,
        ys,
        color=color,
        linestyle="None",
        linewidth=0.0,
        marker=marker,
        markersize=3.6,
        markeredgewidth=0,
        alpha=0.85,
        label=label,
    )
    return True


def fof1_fof2_ratio_for_plot(event):
    df = event["df"]
    x = df["t_rel_hr"].to_numpy(dtype=float)
    fof1 = df["foF1"].to_numpy(dtype=float)
    fof2 = df["foF2"].to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = fof1 / fof2
    ratio[(ratio < 0) | (ratio > 1.2)] = np.nan

    if event["year"] == 2017:
        post_peak_missing_fof2 = (x >= 0) & (~np.isfinite(fof2) | (fof2 <= 0))
        ratio[post_peak_missing_fof2] = 1.0

    fit_x = x[np.isfinite(x) & np.isfinite(ratio)]
    fit_y = ratio[np.isfinite(x) & np.isfinite(ratio)]
    if len(fit_x) < 4:
        return x, ratio, None, None

    fit_df = (
        pd.DataFrame({"x": fit_x, "y": fit_y})
        .groupby("x", as_index=False)
        .mean()
        .sort_values("x")
    )
    if len(fit_df) < 4:
        return x, ratio, None, None

    spline = CubicSpline(fit_df["x"].to_numpy(), fit_df["y"].to_numpy())
    spline_x = np.linspace(fit_df["x"].min(), fit_df["x"].max(), 500)
    spline_y = spline(spline_x)
    return x, ratio, spline_x, spline_y


def plot_ratio_trace(ax, x, y, spline_x=None, spline_y=None, *, color):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() == 0:
        return False

    if spline_x is not None and spline_y is not None:
        valid_spline = np.isfinite(spline_x) & np.isfinite(spline_y)
        ax.plot(
            spline_x[valid_spline],
            spline_y[valid_spline],
            color=color,
            linestyle="-",
            linewidth=1.15,
            alpha=0.8,
        )

    order = np.argsort(x[valid])
    ax.plot(
        x[valid][order],
        y[valid][order],
        color=color,
        linestyle="None",
        linewidth=0.0,
        marker="^",
        markersize=3.4,
        markeredgewidth=0,
        alpha=0.8,
    )
    return True


def create_figure_10(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    events = [load_event(year, EVENTS[year]) for year in (2017, 2023)]
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 6.0), sharex=True)
    freq_colors = {"foF1": "#d55e00", "foF2": "#1f77b4"}
    ratio_color = "#6a3d9a"

    for ax, event, panel in zip(axes, events, ("A", "B")):
        df = event["df"]
        x = df["t_rel_hr"].to_numpy(dtype=float)
        ratio_ax = ax.twinx()

        plot_frequency_trace(
            ax,
            x,
            df["foF1"].to_numpy(dtype=float),
            color=freq_colors["foF1"],
            label=r"$foF_1$",
            marker="s",
        )
        plot_frequency_trace(
            ax,
            x,
            df["foF2"].to_numpy(dtype=float),
            color=freq_colors["foF2"],
            label=r"$foF_2$",
            marker="o",
        )
        ratio_x, ratio, spline_x, spline_y = fof1_fof2_ratio_for_plot(event)
        plot_ratio_trace(ratio_ax, ratio_x, ratio, spline_x, spline_y, color=ratio_color)

        ax.axvline(0, color="0.35", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.axvspan(-1.5, 1.5, color="0.75", alpha=0.12, linewidth=0)
        ratio_ax.axvline(0, color="0.35", linestyle="--", linewidth=0.9, alpha=0.8)
        ratio_ax.axhline(1.0, color=ratio_color, linestyle=":", linewidth=0.8, alpha=0.45)
        ax.set_xlim(-3.5, 4.0)
        ratio_ax.set_xlim(-3.5, 4.0)
        ratio_ax.set_ylim(0.0, 1.15)
        ratio_ax.set_yticks([0.0, 0.5, 1.0])
        ratio_ax.set_ylabel(r"$foF_1/foF_2$", color=ratio_color)
        ratio_ax.tick_params(axis="y", colors=ratio_color)
        ax.grid(True, which="major", color="0.88", linewidth=0.5)
        ax.set_ylabel("Frequency (MHz)")
        ax.text(
            0.01,
            1.04,
            f"({panel}) {event['label']}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
        ax.text(
            0.99,
            0.96,
            rf"$\mathcal{{O}}^p$={event['peak_obscuration']:.2f} at {event['peak_time']:%H:%M} UT",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5),
        )

    axes[0].set_ylim(2.5, 6.2)
    axes[1].set_ylim(2.0, 12.5)
    legend_handles = [
        Line2D([], [], color=freq_colors["foF1"], marker="s", linestyle="None", markersize=4, label=r"$foF_1$"),
        Line2D([], [], color=freq_colors["foF2"], marker="o", linestyle="None", markersize=4, label=r"$foF_2$"),
        Line2D([], [], color=ratio_color, marker="^", linestyle="-", markersize=4, label=r"$foF_1/foF_2$"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=False, ncol=3, handlelength=1.2)
    axes[-1].set_xlabel("Hours from peak obscuration")

    fig.tight_layout(h_pad=1.3)
    out_png = output_dir / "Figure10.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    for event in events:
        print(
            f"{event['year']} peak obscuration at {event['station']}: "
            f"{event['peak_obscuration']:.3f} at {event['peak_time']:%Y-%m-%d %H:%M} UT"
        )
    plt.close(fig)
    return fig, events


if __name__ == "__main__":
    create_figure_10()
