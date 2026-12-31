"""
JGR-Style Figure 03: Doppler Response during 14 Oct 2023 Eclipse
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter

import utils
from pynasonde.digisonde.digi_utils import get_digisonde_info
from pynasonde.digisonde.parsers.dvl import DvlExtractor

from apep.jgr.style import apply_jgr_style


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


def eclipse_window(times, Of, threshold=0.05):
    """Return start/peak/end for 1-Of"""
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


def get_eclipse_data(times, stn_info):
    """Get segment times, Of, and marks for eclipse period"""
    try:
        # Use 14:10 to 21:00 like original code
        iind = np.argmin(np.abs([t - dt.datetime(2023, 10, 14, 14, 10) for t in times]))
        eind = np.argmin(np.abs([t - dt.datetime(2023, 10, 14, 21, 0) for t in times]))
        
        if iind >= len(times) or eind > len(times) or eind <= iind:
            return None, {}, 0.0
            
        segment_times = times[iind:eind]
        if len(segment_times) == 0:
            return None, {}, 0.0
            
        Of = utils.get_eclipse_contours_pyEclipse(
            segment_times, stn_info["LAT"], stn_info["LONG"],
            wl="of",
            file_ext="_150km_193_1.nc",
            data_folder="data/2023/mask/",
        )
        
        if Of is None or len(Of) == 0 or np.all(np.isnan(Of)):
            return None, {}, 0.0
            
        valid_Of = Of[np.isfinite(Of)]
        peak_of = np.nanmax(1 - valid_Of) if len(valid_Of) > 0 else 0
        marks = eclipse_window(segment_times, Of, threshold=0.01)
        
        return segment_times, marks, peak_of
    except Exception as e:
        return None, {}, 0.0


def remove_outliers(data, column, multiplier=3):
    """Remove extreme outliers using IQR method"""
    if column not in data.columns:
        return data
    col_data = data[column].dropna()
    if len(col_data) < 4:
        return data
    q1 = col_data.quantile(0.25)
    q3 = col_data.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return data
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return data[(data[column] >= lower) & (data[column] <= upper)]


def remove_spikes(data, column, window=5, threshold=3):
    """Remove spikes using rolling median difference"""
    if column not in data.columns or len(data) < window:
        return data
    col = data[column].copy()
    rolling = col.rolling(window=window, center=True, min_periods=1).median()
    diff = np.abs(col - rolling)
    mad = diff.median()
    if mad == 0:
        return data
    modified_z_score = diff / mad
    return data[modified_z_score < threshold]


def smooth_bgc_data(df):
    """Apply rolling median smoothing to BGC data (do not remove data)"""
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


def load_dvl_dataframe_background(dates, station, mode):
    bgc = pd.concat([load_dvl_dataframe(date, station, mode) for date in dates])
    if bgc.empty:
        return bgc
    bgc = smooth_bgc_data(bgc)
    bgc["dtime"] = bgc.datetime.dt.time
    bgc = bgc.groupby(bgc.datetime.dt.time).agg(
        {
            "Ht": np.nanmean, 
            "Hb": np.nanmean, 
            "Fl": np.nanmean,
            "Fu": np.nanmean,
            "Vx": np.nanmean,
            "Vy": np.nanmean,
            "Vz": np.nanmean,
        }
    ).reset_index()
    bgc.datetime = pd.to_datetime(bgc["datetime"], format="%H:%M:%S")
    fixed_date = dt.date(2023, 10, 14)
    days_offset = fixed_date - dt.date(1900, 1, 1)
    bgc.datetime += pd.to_timedelta(days_offset.days, unit="d")
    return bgc

def load_dvl_dataframe(date, station, mode):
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
            df = df[df["ursi_tag"].str.upper() == station.upper()]
        df = df.sort_values("datetime").reset_index(drop=True)
        
        for col in ["Vx", "Vx_err", "Vy", "Vy_err", "Vz", "Vz_err", "Hb", "Ht", "lat", "lon"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                
        return df
    except Exception as e:
        return pd.DataFrame()


def plot_station_column(p, axes, df, stn_code, metadata, col_index, bgc=None):
    stn_info = get_digisonde_info(stn_code)
    times = df["datetime"].tolist()
    
    # Get eclipse data
    segment_times, marks, peak_of = get_eclipse_data(times, stn_info)
    
    title = f"({chr(64+p)}) {stn_code} / {stn_info['STATIONNAME']}"
    ylims = {"Vx": (-100, 100), "Vy": (-100, 100), "Vz": (-25, 25)}
    
    # Plot velocity panels
    for i, (comp, label, color) in enumerate(VELOCITY_SPECS):
        ax = axes[i]
        
        # Only left column gets y-label and tick labels
        if col_index == 0:
            ax.set_ylabel(label + r" (m/s)", fontsize=9, color=color)
            ax.tick_params(axis="y", labelsize=8, labelcolor=color)
        else:
            ax.tick_params(axis="y", labelleft=False, labelsize=8)
        
        ax.set_ylim(ylims[comp])
        
        if comp in df.columns:
            valid = df[comp].notna()
            if valid.any():
                ax.scatter(df["datetime"], df[comp], s=DOT_SIZE, color=color, alpha=DOT_ALPHA)
                ax.plot(
                    df["datetime"],
                    smooth_series(df[comp]),
                    color=color,
                    alpha=SMOOTH_ALPHA,
                    linewidth=SMOOTH_LINEWIDTH,
                )
        
        # Vertical lines for eclipse start/end and peak.
        if marks:
            for key, etime in marks.items():
                linestyle = "-" if key == "peak" else "--"
                alpha = 0.85 if key == "peak" else 0.6
                ax.axvline(etime, color="k", linestyle=linestyle, linewidth=0.9, alpha=alpha)
        
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(DateFormatter("%H"))
        
        # Overlay obscuration curve on THIS axis (like original)
        if segment_times is not None:
            try:
                Of = utils.get_eclipse_contours_pyEclipse(
                    segment_times, stn_info["LAT"], stn_info["LONG"],
                    wl="of",
                    file_ext="_150km_193_1.nc",
                    data_folder="data/2023/mask/",
                )
                tax = ax.twinx()
                tax.yaxis.set_visible(False)
                tax.plot(segment_times, Of, color="k", linestyle="-", linewidth=1.5)
            except:
                pass
        
        if i < 2:
            ax.tick_params(labelbottom=False)
        
        if bgc is not None and not bgc.empty and comp in bgc.columns:
            ax.plot(bgc["datetime"], bgc[comp], color="gray", linestyle=":", linewidth=1.2)
    
    axes[0].set_title(title, fontweight="bold", fontsize=10, loc="right", pad=8)
    if peak_of > 0:
        axes[0].text(0.02, 1.05, r"$\mathcal{O}^p$: %.2f" % (peak_of + 0.02),
                    transform=axes[0].transAxes, ha="left", va="bottom", fontsize=9)
    
    return


def create_figure_03(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.8)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    date = dt.date(2023, 10, 14)
    time_limits = (
        dt.datetime(2023, 10, 14, 14, 0),
        dt.datetime(2023, 10, 14, 19, 0),
    )
    
    stations = [
        ("KR835", {"mode": "SKYWAVE", "label": "KR835 / Kirtland"}),
        ("WS833", {"mode": "WSMR", "label": "WS833 / WSMR"}),
    ]
    
    fig, axes = plt.subplots(3, 2, figsize=(7.08, 5.05), sharex=True)
    
    for col, (stn_code, meta) in enumerate(stations):
        df = load_dvl_dataframe(date, stn_code, meta["mode"])
        bgc = load_dvl_dataframe_background(
            [date - dt.timedelta(days=1), date + dt.timedelta(days=1)], stn_code, meta["mode"]
        )
        
        if df.empty:
            print(f"Warning: No DVL data for {stn_code}")
            for ax in axes[:, col]:
                ax.text(0.5, 0.5, f"No DVL data", transform=ax.transAxes, ha="center", fontsize=8)
            continue
        
        col_axes = axes[:, col]
        plot_station_column(col + 1, col_axes, df, stn_code, meta, col, bgc)
        
        # Set x limits
        for ax in col_axes:
            ax.set_xlim(time_limits)
        
        col_axes[-1].set_xlabel("Time (UT)", fontsize=10)
    
    fig.tight_layout(rect=[0.06, 0.04, 0.94, 0.97])
    
    out_png = Path(output_dir) / "Figure03.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_03()
