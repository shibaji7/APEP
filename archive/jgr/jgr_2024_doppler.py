"""
JGR-Style Figure 06: Doppler Response during 08 Apr 2024 Eclipse

Wrapper around archive/eclipse_2024/doppler_ion.py with JGR-compliant styling.
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
from typing import Dict, List, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from scipy.signal import savgol_filter

import utils
from pynasonde.digisonde.digi_utils import get_digisonde_info
from pynasonde.digisonde.parsers.dvl import DvlExtractor

from apep.jgr.style import apply_jgr_style, apply_jgr_panel_label


VELOCITY_SPECS = [
    ("Vx", r"$V_x$", "#d62728"),
    ("Vy", r"$V_y$", "#1f77b4"),
    ("Vz", r"$V_z$", "#2f4f4f"),
]

HEIGHT_COLORS = {
    "Hb": "#9467bd",
    "Ht": "#8c564b",
    "Hmid": "#17becf",
}

DOT_SIZE = 5
DOT_ALPHA = 0.45
SMOOTH_WINDOW = 9
SMOOTH_LINEWIDTH = 1.0
SMOOTH_ALPHA = 0.75


def smooth_bgc_data(df):
    """Apply rolling median smoothing to BGC data"""
    df_smooth = df.copy()
    for col in ["Vx", "Vy", "Vz", "Hb", "Ht"]:
        if col in df_smooth.columns:
            df_smooth[col] = smooth_series(df_smooth[col])
    return df_smooth


def smooth_series(series, window=SMOOTH_WINDOW):
    """Suppress point-scale variability without changing the timestamps."""
    values = pd.to_numeric(series, errors="coerce")
    median = values.rolling(window=window, center=True, min_periods=1).median()
    return median.rolling(window=3, center=True, min_periods=1).mean()


def copy_dvl(date, mode):
    base = f"/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/{mode}_DPS4D_{date.strftime('%Y_%m_%d')}/"
    return base


def load_dvl_dataframe(date, stn_code, mode):
    base = f"/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/{mode}_DPS4D_{date.strftime('%Y_%m_%d')}/"
    local_path = Path(base)
    
    if not local_path.exists():
        return pd.DataFrame()
    
    try:
        df = DvlExtractor.load_DVL_files(
            folders=[str(local_path)],
            ext="*.DVL",
            n_procs=4,
            extract_time_from_name=True,
            extract_stn_from_name=True,
        )
        
        if "ursi_tag" in df.columns:
            df = df[df["ursi_tag"].str.upper() == stn_code.upper()]
        df = df.sort_values("datetime").reset_index(drop=True)
        
        for col in ["Vx", "Vx_err", "Vy", "Vy_err", "Vz", "Vz_err", "Hb", "Ht", "lat", "lon"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df
    except Exception as e:
        return pd.DataFrame()


def load_dvl_dataframe_background(date, stn_code, mode):
    """Load background data from day before and after"""
    bgc = pd.concat([
        load_dvl_dataframe(date - dt.timedelta(days=1), stn_code, mode),
        load_dvl_dataframe(date + dt.timedelta(days=1), stn_code, mode),
    ])
    if bgc.empty:
        return bgc
    bgc = smooth_bgc_data(bgc)
    bgc["dtime"] = bgc.datetime.dt.time
    bgc = bgc.groupby(bgc.datetime.dt.time).agg(
        {
            "Ht": np.nanmean,
            "Hb": np.nanmean,
            "Vx": np.nanmean,
            "Vy": np.nanmean,
            "Vz": np.nanmean,
        }
    ).reset_index()
    bgc.datetime = pd.to_datetime(bgc["datetime"], format="%H:%M:%S")
    fixed_date = dt.date(2024, 4, 8)
    days_offset = fixed_date - dt.date(1900, 1, 1)
    bgc.datetime += pd.to_timedelta(days_offset.days, unit="d")
    return bgc


def set_velocity_axis(ax, comp, label, color, df, bgc=None):
    ax.set_ylabel(label, color=color, fontsize=9)
    ax.tick_params(axis="y", labelsize=8, labelcolor=color)
    col = comp  # Use exact case (Vx, Vy, Vz)
    if col in df.columns:
        valid = df[col].notna()
        if valid.any():
            vmax = np.nanmax(np.abs(df.loc[valid, col].values))
            ax.set_ylim(-vmax * 1.1, vmax * 1.1)
            ax.scatter(df["datetime"], df[col], s=DOT_SIZE, color=color, alpha=DOT_ALPHA)
            ax.plot(
                df["datetime"],
                smooth_series(df[col]),
                color=color,
                alpha=SMOOTH_ALPHA,
                linewidth=SMOOTH_LINEWIDTH,
            )
            # BGC dotted line
            if bgc is not None and not bgc.empty and col in bgc.columns:
                ax.plot(bgc["datetime"], bgc[col], color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
        else:
            vmax = 0
    else:
        vmax = 0
    return vmax


def plot_station_column(
    p,
    axes,
    df,
    stn_code,
    metadata,
    Of,
    marks,
    bgc=None,
    eclipse_times=None,
    peak_of_override=None,
):
    stn_info = get_digisonde_info(stn_code)
    peak_of = (
        peak_of_override
        if peak_of_override is not None
        else np.nanmax(1 - Of) if Of is not None and len(Of) > 0 else 0
    )
    
    title = metadata.get("label") or stn_code
    if stn_info:
        title = f"({chr(64+p)}) {stn_code} / {stn_info['STATIONNAME']}"
    
    for (comp, label, color), ax in zip(VELOCITY_SPECS, axes[:3]):
        vmax = set_velocity_axis(ax, comp, label, color, df, bgc)
        
        if comp == "Vz" and Of is not None and len(Of) >= 7:
            Ofx = savgol_filter(Of, window_length=7, polyorder=3, mode="interp")
            amplitude = -1 * vmax * (0.5 - (1 - Ofx)) * 2
            segment_times = df["datetime"].values[1:]
            ax.plot(segment_times, amplitude, color="#ff7f50", lw=1.5, ls="-", alpha=0.85)
        
        # Plot eclipse vertical lines if provided
        if eclipse_times:
            for key, etime in eclipse_times.items():
                ls = "--" if key in ["start", "end"] else "-"
                alpha = 0.6 if key in ["start", "end"] else 0.85
                ax.axvline(etime, color="k", linestyle=ls, linewidth=0.8, alpha=alpha)
        
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(DateFormatter("%H"))
        
        if Of is not None and len(Of) > 0:
            tax = ax.twinx()
            tax.yaxis.set_visible(False)
            tax.plot(df["datetime"], Of, color="k", linestyle="-", linewidth=0.8, alpha=0.7)
    
    axes[0].set_title(title, fontweight="bold", fontsize=10)
    axes[0].text(
        0.02,
        0.93,
        r"$\mathcal{O}_{193}^p$: %.2f" % peak_of,
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
    )
    

def eclipse_window(times, Of, threshold=0.05):
    times = np.asarray(list(times), dtype=object)
    flipped = 1.0 - np.asarray(Of, dtype=float)
    valid = np.isfinite(flipped)
    if not np.any(valid):
        return {}
    flipped = flipped[valid]
    times = times[valid]
    above = flipped >= threshold
    if not np.any(above):
        return {}
    start_idx = np.argmax(above)
    end_idx = len(above) - np.argmax(above[::-1]) - 1
    peak_idx = np.nanargmax(flipped)
    return {"start": times[start_idx], "peak": times[peak_idx], "end": times[end_idx]}


def get_eclipse_info(times, stn_info):
    try:
        mask_folder = "data/2024/mask/"
        segment_times = []
        for mf in sorted(Path(mask_folder).glob("*_150km_alleof.nc")):
            try:
                mt = dt.datetime.strptime(mf.name[:14], "%Y%m%d%H%M%S")
            except ValueError:
                continue
            if dt.datetime(2024, 4, 8, 15) <= mt <= dt.datetime(2024, 4, 8, 21):
                segment_times.append(mt)
        if not segment_times:
            return ({}, 0.0)
        Of = utils.get_eclipse_contours_pyEclipse(
            segment_times, stn_info["LAT"], stn_info["LONG"],
            wl="193",
            file_ext="_150km_alleof.nc",
            data_folder=mask_folder,
        )
        peak_of = np.nanmax(1 - Of) if Of is not None else 0
        ecl_data = eclipse_window(segment_times, Of, threshold=0.01) if Of is not None else {}
        return (ecl_data, peak_of)
    except Exception as e:
        print(f"Warning: Eclipse info error for {stn_info['URSI']}: {e}")
        return ({}, 0.0)


def create_figure_06(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.8)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    date = dt.date(2024, 4, 8)
    time_limits = (
        dt.datetime(2024, 4, 8, 16, 0),
        dt.datetime(2024, 4, 8, 21, 0),
    )
    
    eclipse_start = dt.datetime(2024, 4, 8, 17, 17)
    eclipse_peak = dt.datetime(2024, 4, 8, 18, 30)
    eclipse_end = dt.datetime(2024, 4, 8, 19, 45)
    
    eclipse_times = {"start": eclipse_start, "peak": eclipse_peak, "end": eclipse_end}
    
    stations = [
        ("KR835", {"mode": "SKYWAVE", "label": "KR835 / Kirtland"}),
        ("WS833", {"mode": "WSMR", "label": "WS833 / WSMR"}),
    ]
    
    fig, axes = plt.subplots(3, 2, figsize=(7.08, 5.05), sharex=True)
    
    sys.path.append(str(Path(__file__).resolve().parents[1] / "apep"))
    
    for col, (stn_code, meta) in enumerate(stations):
        df = load_dvl_dataframe(date, stn_code, meta["mode"])
        bgc = load_dvl_dataframe_background(date, stn_code, meta["mode"])
        if df.empty:
            print(f"Warning: No DVL data for {stn_code}")
            continue
        
        stn_info = get_digisonde_info(stn_code)
        ecl_data, peak_of = get_eclipse_info(df["datetime"].to_list(), stn_info)
        
        # Use empty array and marks from eclipse info if it failed
        Of = np.array([]) if peak_of == 0 else None
        marks = ecl_data
        
        col_axes = axes[:, col]
        plot_station_column(
            col + 1,
            col_axes,
            df,
            stn_code,
            meta,
            Of,
            marks,
            bgc,
            eclipse_times,
            peak_of_override=peak_of,
        )
        
        for row_ax in col_axes[:-1]:
            row_ax.tick_params(labelbottom=False)
            row_ax.set_xlim(time_limits)
        col_axes[-1].set_xlabel("Time (UT)", fontsize=10)
    
    fig.tight_layout(rect=[0.06, 0.04, 0.96, 0.97])
    
    out_png = Path(output_dir) / "FigureS04.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_06()
