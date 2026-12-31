"""
JGR-Style Figure 08: Eclipse response metrics.

Combines response-amplitude and foF2 lag-time summaries as joint functions
of local time from noon and peak obscuration.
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
from scipy import stats
from scipy.signal import savgol_filter

import utils
from apep.fetch import get_bgc_iono_data
from apep.jgr.style import apply_jgr_style
from pynasonde.digisonde.digi_utils import get_digisonde_info
from pynasonde.digisonde.parsers.sao import SaoExtractor


SUMMARY_DATA = pd.DataFrame([
    {"station": "AL945", "year": 2023, "O_peak": 0.30, "delta_foF2": 0.83, "delta_foE": 0.27, "LT": 12.75, "lat": 45.07},
    {"station": "AU930", "year": 2023, "O_peak": 0.62, "delta_foF2": 2.81, "delta_foE": 1.07, "LT": 11.92, "lat": 30.40},
    {"station": "BC840", "year": 2023, "O_peak": 0.61, "delta_foF2": 3.94, "delta_foE": 0.89, "LT": 10.50, "lat": 40.00},
    {"station": "KR835", "year": 2023, "O_peak": 0.62, "delta_foF2": 2.96, "delta_foE": 0.69, "LT": 10.40, "lat": 35.00},
    {"station": "WS833", "year": 2023, "O_peak": 0.63, "delta_foF2": 2.80, "delta_foE": 0.66, "LT": 10.47, "lat": 33.72},
    {"station": "AL945", "year": 2024, "O_peak": 0.73, "delta_foF2": 2.55, "delta_foE": 1.24, "LT": 15.37, "lat": 45.07},
    {"station": "AU930", "year": 2024, "O_peak": 0.82, "delta_foF2": 2.73, "delta_foE": 0.50, "LT": 13.67, "lat": 30.40},
    {"station": "BC840", "year": 2024, "O_peak": 0.55, "delta_foF2": 2.00, "delta_foE": 0.44, "LT": 12.83, "lat": 40.00},
    {"station": "KR835", "year": 2024, "O_peak": 0.59, "delta_foF2": 1.60, "delta_foE": 0.75, "LT": 12.68, "lat": 35.00},
    {"station": "WS833", "year": 2024, "O_peak": 0.60, "delta_foF2": 1.64, "delta_foE": 0.52, "LT": 12.67, "lat": 33.72},
])

YEAR_STYLE = {
    2023: {"marker": "o", "color": "#1f77b4", "label": "2023 Annular"},
    2024: {"marker": "s", "color": "#d62728", "label": "2024 Total"},
}

PLOT_JITTER = {
    ("AL945", 2023): (0.00, 0.000),
    ("AU930", 2023): (0.00, 0.000),
    ("BC840", 2023): (-0.055, 0.010),
    ("KR835", 2023): (0.045, -0.008),
    ("WS833", 2023): (0.010, 0.018),
    ("AL945", 2024): (0.00, 0.000),
    ("AU930", 2024): (0.00, 0.000),
    ("BC840", 2024): (0.040, -0.012),
    ("KR835", 2024): (-0.040, 0.012),
    ("WS833", 2024): (0.010, 0.000),
}

ECLIPSE_CONFIG = {
    2023: {
        "date": dt.date(2023, 10, 14),
        "limits": (dt.datetime(2023, 10, 14, 12), dt.datetime(2023, 10, 15, 0)),
        "mask_folder": "data/2023/mask/",
        "wl": "of",
        "file_ext": "_150km_193_1.nc",
    },
    2024: {
        "date": dt.date(2024, 4, 8),
        "limits": (dt.datetime(2024, 4, 8, 12), dt.datetime(2024, 4, 9, 0)),
        "mask_folder": "data/2024/mask/",
        "wl": "193",
        "file_ext": "_150km_alleof.nc",
    },
}

ANNOTATION_OFFSETS = {
    ("AL945", 2023): (5, -12),
    ("AU930", 2023): (5, 6),
    ("BC840", 2023): (5, 7),
    ("KR835", 2023): (-25, -12),
    ("WS833", 2023): (5, -12),
    ("AL945", 2024): (5, 6),
    ("AU930", 2024): (5, 6),
    ("BC840", 2024): (5, -12),
    ("KR835", 2024): (-28, 6),
    ("WS833", 2024): (5, -12),
}

LAG_ANNOTATION_OFFSETS = {
    ("AL945", 2023, "LT"): (8, -12),
    ("AU930", 2023, "LT"): (8, 5),
    ("BC840", 2023, "LT"): (8, 5),
    ("KR835", 2023, "LT"): (8, -10),
    ("WS833", 2023, "LT"): (8, 5),
    ("AL945", 2024, "LT"): (-48, 5),
    ("AU930", 2024, "LT"): (8, 5),
    ("BC840", 2024, "LT"): (8, -17),
    ("KR835", 2024, "LT"): (-44, 12),
    ("WS833", 2024, "LT"): (10, 9),
    ("AL945", 2023, "lat"): (8, -14),
    ("AU930", 2023, "lat"): (8, 5),
    ("BC840", 2023, "lat"): (8, 5),
    ("KR835", 2023, "lat"): (-38, -12),
    ("WS833", 2023, "lat"): (8, 5),
    ("AL945", 2024, "lat"): (-52, -12),
    ("AU930", 2024, "lat"): (8, 5),
    ("BC840", 2024, "lat"): (8, -17),
    ("KR835", 2024, "lat"): (-42, 12),
    ("WS833", 2024, "lat"): (8, 10),
    ("AL945", 2023, "LT_from_noon"): (8, 5),
    ("AU930", 2023, "LT_from_noon"): (10, -13),
    ("BC840", 2023, "LT_from_noon"): (8, -18),
    ("KR835", 2023, "LT_from_noon"): (8, 12),
    ("WS833", 2023, "LT_from_noon"): (22, 5),
    ("AL945", 2024, "LT_from_noon"): (-48, 5),
    ("AU930", 2024, "LT_from_noon"): (8, 5),
    ("BC840", 2024, "LT_from_noon"): (8, -17),
    ("KR835", 2024, "LT_from_noon"): (-44, 12),
    ("WS833", 2024, "LT_from_noon"): (10, 12),
}

RESPONSE_LT_OFFSETS = {
    ("AL945", 2023, "LT_from_noon"): (8, -12),
    ("AU930", 2023, "LT_from_noon"): (8, 5),
    ("BC840", 2023, "LT_from_noon"): (8, 5),
    ("KR835", 2023, "LT_from_noon"): (8, -13),
    ("WS833", 2023, "LT_from_noon"): (8, 8),
    ("AL945", 2024, "LT_from_noon"): (8, 5),
    ("AU930", 2024, "LT_from_noon"): (8, -12),
    ("BC840", 2024, "LT_from_noon"): (8, -13),
    ("KR835", 2024, "LT_from_noon"): (-48, 5),
    ("WS833", 2024, "LT_from_noon"): (8, -13),
}


def linear_fit(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return None
    res = stats.linregress(np.asarray(x)[mask], np.asarray(y)[mask])
    return {
        "slope": res.slope,
        "intercept": res.intercept,
        "r2": res.rvalue**2,
        "p": res.pvalue,
    }


def decimal_ut(times):
    times = pd.to_datetime(times)
    return times.dt.hour.to_numpy() + times.dt.minute.to_numpy() / 60.0 + times.dt.second.to_numpy() / 3600.0


def clean_series(values):
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    if valid.sum() >= 7:
        window = min(9, valid.sum() // 2 * 2 + 1)
        arr[valid] = savgol_filter(arr[valid], window, 2, mode="interp")
    return arr


def find_fof2_lag(times, fof2, peak_time, search_after_hr=3.0):
    time_hours = decimal_ut(pd.Series(times))
    fof2 = clean_series(fof2)

    valid_fof2 = np.isfinite(fof2)
    if peak_time is None or valid_fof2.sum() < 3:
        return np.nan

    t_peak = peak_time.hour + peak_time.minute / 60.0 + peak_time.second / 3600.0

    search = valid_fof2 & (time_hours >= t_peak) & (time_hours <= t_peak + search_after_hr)
    if search.sum() < 3:
        return np.nan

    search_idx = np.where(search)[0]
    min_idx = search_idx[np.nanargmin(fof2[search])]
    return (time_hours[min_idx] - t_peak) * 60.0


def available_mask_times(year):
    cfg = ECLIPSE_CONFIG[year]
    times = []
    for mask_file in sorted(Path(cfg["mask_folder"]).glob(f"*{cfg['file_ext']}")):
        try:
            times.append(dt.datetime.strptime(mask_file.name[:14], "%Y%m%d%H%M%S"))
        except ValueError:
            continue
    return times


def eclipse_peak_time(station, year):
    cfg = ECLIPSE_CONFIG[year]
    times = available_mask_times(year)
    if not times:
        return None, np.nan
    info = get_digisonde_info(station)
    of = utils.get_eclipse_contours_pyEclipse(
        times,
        info["LAT"],
        info["LONG"],
        wl=cfg["wl"],
        file_ext=cfg["file_ext"],
        data_folder=cfg["mask_folder"],
    )
    obscuration = 1.0 - np.asarray(of, dtype=float)
    valid = np.isfinite(obscuration)
    if valid.sum() < 3:
        return None, np.nan
    valid_times = np.asarray(times, dtype=object)[valid]
    valid_obscuration = obscuration[valid]
    peak_idx = np.nanargmax(valid_obscuration)
    return valid_times[peak_idx], valid_obscuration[peak_idx]


def load_bgc_station(station, year):
    cfg = ECLIPSE_CONFIG[year]
    result = get_bgc_iono_data(cfg["date"], cfg["limits"], station)
    if result is None:
        return None
    df, _ = result
    if df is None or df.empty:
        return None
    return df[["datetime", "foF2"]].dropna(subset=["datetime"]).copy()


def load_ws833_2023():
    files = [
        Path("data/2023/rsf_scaled_20231013_WS833_despiked.csv"),
        Path("data/2023/rsf_scaled_20231014_WS833_despiked.csv"),
        Path("data/2023/rsf_scaled_20231015_WS833_despiked.csv"),
    ]
    frames = []
    for file_path in files:
        if file_path.exists():
            frames.append(pd.read_csv(file_path))
    if not frames:
        return None

    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["time"], errors="coerce")
    fof2 = pd.Series(np.nan, index=df.index, dtype=float)
    for column in ("foF2", "ransac_foF2_mhz", "viterbi_foF2_mhz"):
        if column in df:
            fof2 = fof2.combine_first(pd.to_numeric(df[column], errors="coerce"))
    df["foF2"] = fof2
    start, end = ECLIPSE_CONFIG[2023]["limits"]
    df = df[(df["datetime"] >= start) & (df["datetime"] < end)]
    return df[["datetime", "foF2"]].dropna(subset=["datetime"]).copy()


def load_ws833_2024():
    folders = [
        "/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/WSMR_DPS4D_2024_04_07/",
        "/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/WSMR_DPS4D_2024_04_08/",
        "/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/WSMR_DPS4D_2024_04_09/",
    ]
    if not any(Path(folder).exists() for folder in folders):
        return None
    df = SaoExtractor.load_SAO_files(folders=folders, func_name="scaled", n_procs=4)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    start, end = ECLIPSE_CONFIG[2024]["limits"]
    df = df[(df["datetime"] >= start) & (df["datetime"] < end)]
    return df[["datetime", "foF2"]].dropna(subset=["datetime"]).copy()


def load_station_timeseries(station, year):
    if station == "WS833" and year == 2023:
        return load_ws833_2023()
    if station == "WS833" and year == 2024:
        return load_ws833_2024()
    return load_bgc_station(station, year)


def compute_lag_table(summary=SUMMARY_DATA):
    rows = []
    for _, row in summary.iterrows():
        station = row["station"]
        year = int(row["year"])
        try:
            df = load_station_timeseries(station, year)
            if df is None or df.empty:
                print(f"Warning: no lag input for {station} {year}")
                tau = np.nan
            else:
                peak_time, _ = eclipse_peak_time(station, year)
                tau = find_fof2_lag(df["datetime"], df["foF2"], peak_time)
        except Exception as exc:
            print(f"Warning: could not compute lag for {station} {year}: {exc}")
            tau = np.nan

        rows.append({
            "station": station,
            "year": year,
            "lat": row["lat"],
            "LT": row["LT"],
            "LT_from_noon": row["LT"] - 12.0,
            "O_peak": row["O_peak"],
            "tau_F2_min": tau,
        })
    return pd.DataFrame(rows)


def annotate_station(ax, row, x_col, y_col, fontsize=7, offsets=None):
    if offsets is None:
        offsets = ANNOTATION_OFFSETS
    key3 = (row["station"], int(row["year"]), x_col)
    key2 = (row["station"], int(row["year"]))
    offset = offsets.get(key3, offsets.get(key2, (5, 5)))
    ax.annotate(
        row["station"],
        (row[x_col], row[y_col]),
        textcoords="offset points",
        xytext=offset,
        fontsize=fontsize,
        color="0.25",
    )


def plot_summary_panel(
    ax, df, x_col, y_col, xlabel, ylabel, panel_label,
    show_fit=True, offsets=RESPONSE_LT_OFFSETS, annotate=True,
):
    for year, style in YEAR_STYLE.items():
        sub = df[df["year"] == year]
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=46,
            marker=style["marker"],
            color=style["color"],
            edgecolors="k",
            linewidths=0.5,
            label=style["label"],
            zorder=5,
        )
        if annotate:
            for _, row in sub.iterrows():
                annotate_station(ax, row, x_col, y_col, fontsize=6.5, offsets=offsets)

    fit = linear_fit(df[x_col].values, df[y_col].values)
    if show_fit and fit is not None:
        x_fit = np.linspace(df[x_col].min() - 0.2, df[x_col].max() + 0.2, 80)
        y_fit = fit["slope"] * x_fit + fit["intercept"]
        ax.plot(x_fit, y_fit, "k--", lw=1.1)
        ax.text(
            0.04,
            0.94,
            rf"$R^2={fit['r2']:.2f}$, $p={fit['p']:.2f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )

    if x_col == "LT_from_noon":
        ax.axvline(0, color="0.55", lw=0.8, ls=":")
        ax.text(0, 0.04, "noon", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color="0.35")
        ax.set_xlim(-1.85, 3.65)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(0.0, 1.04, panel_label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")


def plot_lag_panel(ax, lag_df, x_col, xlabel, panel_label):
    valid = lag_df[np.isfinite(lag_df["tau_F2_min"])]
    for year, style in YEAR_STYLE.items():
        sub = valid[valid["year"] == year]
        ax.scatter(
            sub[x_col],
            sub["tau_F2_min"],
            s=46,
            marker=style["marker"],
            color=style["color"],
            edgecolors="k",
            linewidths=0.5,
            label=style["label"],
            zorder=5,
        )
        for _, row in sub.iterrows():
            annotate_station(ax, row, x_col, "tau_F2_min", fontsize=7, offsets=LAG_ANNOTATION_OFFSETS)

    ax.axhline(46, ls="--", color="0.45", lw=0.8)
    ax.axhspan(20, 30, alpha=0.14, color="#f0a202", linewidth=0)
    ax.text(0.98, 0.92, "46 min", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="0.35")
    ax.text(0.98, 0.29, "20-30 min", transform=ax.transAxes, ha="right", va="center", fontsize=7, color="0.35")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$\tau_{F_2}$ (min)")
    ax.set_ylim(0, max(70, np.nanmax(valid["tau_F2_min"].values) + 8 if not valid.empty else 70))
    if x_col == "LT_from_noon":
        ax.axvline(0, color="0.55", lw=0.8, ls=":")
        ax.text(0, 0.04, "noon", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color="0.35")
        ax.set_xlim(-1.85, 3.65)
    ax.text(0.0, 1.04, panel_label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")


def metric_marker_sizes(values, min_size=34, max_size=150):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    sizes = np.full(values.shape, min_size, dtype=float)
    if valid.sum() == 0:
        return sizes
    vmin = np.nanmin(values[valid])
    vmax = np.nanmax(values[valid])
    if np.isclose(vmin, vmax):
        sizes[valid] = 0.5 * (min_size + max_size)
    else:
        sizes[valid] = min_size + (values[valid] - vmin) / (vmax - vmin) * (max_size - min_size)
    return sizes


def plot_joint_metric_panel(ax, df, metric_col, metric_label, panel_label, size_ticks):
    plot_df = df[np.isfinite(df[metric_col])].copy()
    sizes = metric_marker_sizes(plot_df[metric_col].values)
    plot_df["_size"] = sizes
    # Visual-only offsets separate nearly co-located station-event points.
    plot_df["_x_plot"] = plot_df.apply(
        lambda row: row["LT_from_noon"] + PLOT_JITTER.get((row["station"], int(row["year"])), (0.0, 0.0))[0],
        axis=1,
    )
    plot_df["_y_plot"] = plot_df.apply(
        lambda row: row["O_peak"] + PLOT_JITTER.get((row["station"], int(row["year"])), (0.0, 0.0))[1],
        axis=1,
    )

    for year, style in YEAR_STYLE.items():
        sub = plot_df[plot_df["year"] == year]
        ax.scatter(
            sub["_x_plot"],
            sub["_y_plot"],
            s=sub["_size"],
            marker=style["marker"],
            color=style["color"],
            edgecolors="k",
            linewidths=0.55,
            alpha=0.9,
            label=style["label"],
            zorder=5,
        )

    ax.axvline(0, color="0.55", lw=0.8, ls=":")
    ax.text(0, 0.04, "noon", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color="0.35")
    ax.set_xlim(-1.85, 3.65)
    ax.set_ylim(0.22, 0.86)
    ax.set_ylabel(r"$\mathcal{O}_{193}^{p}$")
    ax.text(0.0, 1.04, panel_label, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10, fontweight="bold")

    handles = []
    values = plot_df[metric_col].values
    valid = np.isfinite(values)
    if valid.any():
        vmin = np.nanmin(values[valid])
        vmax = np.nanmax(values[valid])
        for tick in size_ticks:
            if np.isclose(vmin, vmax):
                size = 0.5 * (34 + 150)
            else:
                size = 34 + (tick - vmin) / (vmax - vmin) * (150 - 34)
            size = float(np.clip(size, 34, 150))
            handles.append(ax.scatter([], [], s=size, facecolor="white", edgecolor="0.25", linewidths=0.55))
        ax.legend(
            handles,
            [f"{tick:g}" for tick in size_ticks],
            title=metric_label,
            loc="center right",
            frameon=False,
            fontsize=6.5,
            title_fontsize=7,
            borderpad=0.2,
            labelspacing=0.55,
            handletextpad=0.65,
            bbox_to_anchor=(0.985, 0.57),
        )


def create_figure_08(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.9)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lag_df = compute_lag_table()
    summary_df = SUMMARY_DATA.copy()
    summary_df["LT_from_noon"] = summary_df["LT"] - 12.0
    plot_df = summary_df.merge(
        lag_df[["station", "year", "tau_F2_min"]],
        on=["station", "year"],
        how="left",
    )

    fig, axes = plt.subplots(3, 1, figsize=(3.8, 7.2), sharex=True)
    plot_joint_metric_panel(
        axes[0],
        plot_df,
        "delta_foE",
        r"$\Delta foE$ (MHz)",
        r"(A) $\Delta foE$",
        [0.4, 0.8, 1.2],
    )
    plot_joint_metric_panel(
        axes[1],
        plot_df,
        "delta_foF2",
        r"$\Delta foF_2$ (MHz)",
        r"(B) $\Delta foF_2$",
        [1, 2, 4],
    )
    plot_joint_metric_panel(
        axes[2],
        plot_df,
        "tau_F2_min",
        r"$\tau_{F_2}$ (min)",
        r"(C) $\tau_{F_2}$",
        [20, 45, 90],
    )
    axes[-1].set_xlabel("Local time from noon, LT - 12 (hr)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=9)
    fig.tight_layout(rect=[0.06, 0.02, 0.98, 0.95], h_pad=1.8)

    out_png = output_dir / "Figure08.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    print(lag_df.to_string(index=False, formatters={"tau_F2_min": lambda v: f"{v:.1f}" if np.isfinite(v) else "nan"}))
    plt.close(fig)
    return fig, lag_df


if __name__ == "__main__":
    create_figure_08()
