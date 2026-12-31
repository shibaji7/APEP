"""
JGR-style GITM TEC comparison.

Compares observed gridded dTEC sampled at a representative station with the
GITM TEC anomaly sampled at the nearest model grid point. The model anomaly is
computed relative to a pre-peak-obscuration baseline because a separate
eclipse-off/control run is not available in the current GITM folders.
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import readsav
from scipy.interpolate import RegularGridInterpolator
import xarray as xr

from apep.jgr.style import apply_jgr_style
from pynasonde.digisonde.digi_utils import get_digisonde_info


EVENTS = {
    2023: {
        "label": "2023 Annular / Boulder",
        "station": "BC840",
        "date": "20231014",
        "dtec_hours": range(14, 18),
        "gitm_folder": Path("/home/chakras4/Modeled-Electron-Densities/GITM/20231014"),
        "mask_folder": Path("data/2023/mask"),
        "mask_suffix": "_150km_193_1.nc",
        "mask_var": "of",
        "window": (dt.datetime(2023, 10, 14, 14), dt.datetime(2023, 10, 14, 18)),
        "gitm_window": (dt.datetime(2023, 10, 14, 13, 30), dt.datetime(2023, 10, 14, 19, 30)),
    },
    2024: {
        "label": "2024 Total / Wallops",
        "station": "WI937",
        "date": "20240408",
        "dtec_hours": range(16, 22),
        "gitm_folder": Path("/home/chakras4/Modeled-Electron-Densities/GITM/20240408"),
        "mask_folder": Path("data/2024/mask"),
        "mask_suffix": "_150km_alleof.nc",
        "mask_var": "193",
        "window": (dt.datetime(2024, 4, 8, 16), dt.datetime(2024, 4, 8, 22)),
        "gitm_window": (dt.datetime(2024, 4, 8, 16), dt.datetime(2024, 4, 8, 22)),
    },
}


def _as_degrees_lat(lat):
    lat = np.asarray(lat, dtype=float)
    if np.nanmax(np.abs(lat)) <= np.pi / 2 + 0.1:
        lat = np.rad2deg(lat)
    return lat


def _as_degrees_lon(lon):
    lon = np.asarray(lon, dtype=float)
    if np.nanmax(lon) <= 2 * np.pi + 0.1:
        lon = np.rad2deg(lon)
    return ((lon + 180.0) % 360.0) - 180.0


def _parse_gitm_time(path, event):
    stem = path.stem
    if stem.startswith("2DUSR_t"):
        time_token = stem.split("_")[-1]
        hour, minute, second = int(time_token[:2]), int(time_token[2:4]), int(time_token[4:6])
        return dt.datetime.combine(event["window"][0].date(), dt.time(hour, minute, second))
    return dt.datetime.strptime(stem[:13], "%y%m%d_%H%M%S")


def _sample_regular_grid(lat, lon, values, lat0, lon0):
    lat = _as_degrees_lat(lat)
    lon = _as_degrees_lon(lon)
    values = np.asarray(values, dtype=float)

    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    lat_sorted = lat[lat_order]
    lon_sorted = lon[lon_order]
    values_sorted = values[np.ix_(lat_order, lon_order)]
    lat_unique, lat_unique_idx = np.unique(lat_sorted, return_index=True)
    lon_unique, lon_unique_idx = np.unique(lon_sorted, return_index=True)
    interp = RegularGridInterpolator(
        (lat_unique, lon_unique),
        values_sorted[np.ix_(lat_unique_idx, lon_unique_idx)],
        bounds_error=False,
        fill_value=np.nan,
    )
    return float(interp([[lat0, lon0]])[0])


def _sample_curvilinear_grid(lat, lon, values, lat0, lon0):
    lat = _as_degrees_lat(lat)
    lon = _as_degrees_lon(lon)
    values = np.asarray(values, dtype=float)
    distance = np.abs(lat - lat0) + np.abs(lon - lon0)
    iy, ix = np.unravel_index(np.nanargmin(distance), distance.shape)
    return float(values[iy, ix])


def _sample_grid(lat, lon, values, lat0, lon0):
    if np.ndim(lat) == 1 and np.ndim(lon) == 1:
        return _sample_regular_grid(lat, lon, values, lat0, lon0)
    return _sample_curvilinear_grid(lat, lon, values, lat0, lon0)


def _load_observed_dtec(event, lat0, lon0):
    rows = []
    for hour in event["dtec_hours"]:
        path = Path(f"data/{event['date'][:4]}/{event['date']}{hour:02d}_dtec.nc")
        with xr.open_dataset(path) as ds:
            lat = np.asarray(ds["lat"], dtype=float)
            lon = np.asarray(ds["lon"], dtype=float)
            for i, time_value in enumerate(ds["time"].values):
                value = _sample_regular_grid(lat, lon, ds["dtec"].values[:, :, i], lat0, lon0)
                rows.append((pd.Timestamp(time_value).to_pydatetime(), value))
    return pd.DataFrame(rows, columns=["time", "dtec"]).sort_values("time")


def _read_mask_obscuration(mask_file, lat0, lon0, var):
    with xr.open_dataset(mask_file) as ds:
        of = np.asarray(ds[var], dtype=float)
        lat = np.asarray(ds["glat"], dtype=float)
        lon = np.asarray(ds["glon"], dtype=float)
    value = _sample_regular_grid(lat, lon, of, lat0, lon0)
    return 1.0 - value


def _load_obscuration(event, lat0, lon0):
    rows = []
    for mask_file in sorted(event["mask_folder"].glob(f"*{event['mask_suffix']}")):
        try:
            mask_time = dt.datetime.strptime(mask_file.name[:14], "%Y%m%d%H%M%S")
        except ValueError:
            continue
        if event["window"][0] <= mask_time <= event["window"][1]:
            rows.append((mask_time, _read_mask_obscuration(mask_file, lat0, lon0, event["mask_var"])))
    return pd.DataFrame(rows, columns=["time", "obscuration"]).sort_values("time")


def _load_gitm_station_tec(event, lat0, lon0):
    rows = []
    for sav_file in sorted(event["gitm_folder"].glob("*.sav")):
        try:
            model_time = _parse_gitm_time(sav_file, event)
        except ValueError:
            continue
        gitm_window = event.get("gitm_window", event["window"])
        if not (gitm_window[0] <= model_time <= gitm_window[1]):
            continue

        data = readsav(str(sav_file), python_dict=True, verbose=False)
        tec = np.asarray(data["tec"], dtype=float)
        if tec.ndim == 3:
            tec = tec[0, :, :]
        value = _sample_grid(data["lat"], data["lon"], tec, lat0, lon0)
        rows.append((model_time, value))

    return pd.DataFrame(rows, columns=["time", "tec"]).sort_values("time")


def _background_removed_anomaly(df, obsc, value_col, t_peak):
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"])
    t_peak = pd.Timestamp(t_peak)
    out["t_rel_hr"] = (out["time"] - t_peak).dt.total_seconds() / 3600.0

    obsc_sorted = obsc.copy()
    obsc_sorted["time"] = pd.to_datetime(obsc_sorted["time"])
    obsc_seconds = (obsc_sorted["time"] - t_peak).dt.total_seconds().to_numpy(dtype=float)
    model_seconds = (out["time"] - t_peak).dt.total_seconds().to_numpy(dtype=float)
    obsc_at_model = np.interp(
        model_seconds,
        obsc_seconds,
        obsc_sorted["obscuration"].to_numpy(dtype=float),
        left=0.0,
        right=0.0,
    )

    values = out[value_col].to_numpy(dtype=float)
    baseline_mask = np.isfinite(values) & ((obsc_at_model < 0.05) | (np.abs(out["t_rel_hr"]) > 1.75))
    if baseline_mask.sum() < 4:
        baseline_mask = np.isfinite(values) & (out["t_rel_hr"] <= -1.5)
    if baseline_mask.sum() < 3:
        baseline = np.full_like(values, np.nanmedian(values), dtype=float)
    else:
        degree = min(2, int(baseline_mask.sum()) - 1)
        coeff = np.polyfit(out.loc[baseline_mask, "t_rel_hr"], values[baseline_mask], degree)
        baseline = np.polyval(coeff, out["t_rel_hr"])

    out[f"{value_col}_background"] = baseline
    out[f"{value_col}_anom"] = values - baseline
    return out, float(np.nanmedian(baseline))


def _event_series(year, event):
    info = get_digisonde_info(event["station"])
    lat0 = float(info["LAT"])
    lon0 = float(info["LONG"])

    obsc = _load_obscuration(event, lat0, lon0)
    if obsc.empty:
        raise RuntimeError(f"No obscuration samples found for {year}")
    peak_idx = obsc["obscuration"].idxmax()
    peak_time = obsc.loc[peak_idx, "time"]
    peak_obscuration = float(obsc.loc[peak_idx, "obscuration"])

    obs = _load_observed_dtec(event, lat0, lon0)
    gitm = _load_gitm_station_tec(event, lat0, lon0)
    obs["time"] = pd.to_datetime(obs["time"])
    obsc["time"] = pd.to_datetime(obsc["time"])
    obs["t_rel_hr"] = (obs["time"] - peak_time).dt.total_seconds() / 3600.0
    gitm, gitm_baseline = _background_removed_anomaly(gitm, obsc, "tec", peak_time)
    obsc["t_rel_hr"] = (obsc["time"] - peak_time).dt.total_seconds() / 3600.0

    return {
        "year": year,
        "label": event["label"],
        "station": event["station"],
        "lat": lat0,
        "lon": lon0,
        "peak_time": peak_time,
        "peak_obscuration": peak_obscuration,
        "gitm_baseline": gitm_baseline,
        "obs": obs,
        "gitm": gitm,
        "obsc": obsc,
    }


def create_figure_gitm_tec(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series = [_event_series(year, EVENTS[year]) for year in (2023, 2024)]
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 5.4), sharex=False)

    obs_color = "0.15"
    gitm_color = "#d62728"
    obsc_color = "0.55"

    for ax, event, panel in zip(axes, series, ("A", "B")):
        obs = event["obs"]
        gitm = event["gitm"]
        obsc = event["obsc"]
        rax = ax.twinx()

        ax.plot(
            obs["t_rel_hr"],
            obs["dtec"],
            linestyle="None",
            marker="o",
            markersize=3.0,
            markeredgewidth=0,
            color=obs_color,
            alpha=0.62,
            label="Observed dTEC",
        )
        ax.plot(
            gitm["t_rel_hr"],
            gitm["tec_anom"],
            color=gitm_color,
            linewidth=1.5,
            marker="s",
            markersize=2.6,
            markeredgewidth=0,
            alpha=0.95,
            label="GITM TEC residual",
        )
        rax.plot(
            obsc["t_rel_hr"],
            obsc["obscuration"],
            color=obsc_color,
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="Obscuration",
        )

        ax.axhline(0, color="0.45", linewidth=0.8, linestyle=":")
        ax.axvline(0, color="0.25", linewidth=0.9, linestyle="--")
        ax.grid(True, which="major", color="0.88", linewidth=0.5)
        ax.set_xlim(-2.8, 2.0)
        ax.set_ylabel(r"$\Delta$TEC (TECu)")
        rax.set_ylim(0, 1.0)
        rax.set_ylabel("Obscuration", color=obsc_color)
        rax.tick_params(axis="y", colors=obsc_color)
        ax.text(
            0.0,
            1.035,
            f"({panel}) {event['label']} ({event['station']})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            clip_on=False,
        )
        ax.text(
            0.99,
            0.96,
            rf"$\mathcal{{O}}^p$={event['peak_obscuration']:.2f} at {event['peak_time']:%H:%M} UT",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.5),
        )

    handles = [
        plt.Line2D([], [], color=obs_color, marker="o", linestyle="None", markersize=4, label="Observed dTEC"),
        plt.Line2D([], [], color=gitm_color, marker="s", linestyle="-", markersize=4, label="GITM TEC residual"),
        plt.Line2D([], [], color=obsc_color, linestyle="--", label="Obscuration"),
    ]
    axes[0].legend(handles=handles, loc="lower left", fontsize=8, frameon=False, ncol=3, handlelength=1.8)
    axes[-1].set_xlabel("Hours from station peak obscuration")

    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.11, top=0.93, hspace=0.42)
    out_png = output_dir / "Figure10.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    for event in series:
        print(
            f"{event['year']} {event['station']}: peak obscuration={event['peak_obscuration']:.3f} "
            f"at {event['peak_time']:%Y-%m-%d %H:%M} UT, "
            f"GITM background median={event['gitm_baseline']:.2f} TECu"
        )
    plt.close(fig)
    return fig, series


if __name__ == "__main__":
    create_figure_gitm_tec()
