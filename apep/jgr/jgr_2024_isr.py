import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import os

import h5py
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from scipy.ndimage import gaussian_filter

import utils

from apep.jgr.style import apply_jgr_style


def fetch_isr_data(file_path="data/2024/mlh240408g.003.hdf5"):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    DS = dict(header=dict(), data=None)
    with h5py.File(file_path, 'r') as f:
        head = []
        for h in range(len(f["Metadata"]["Data Parameters"][()])):
            key = f["Metadata"]["Data Parameters"][()][h]
            DS["header"][key[0].decode('utf-8')] = dict(
                name=key[1].decode('utf-8'),
                units=key[3].decode('utf-8'),
                description=key[-1].decode('utf-8'),
            )
            head.append(key[0].decode('utf-8'))
        table_layout = f["Data"]["Table Layout"][()]
        records = []
        for row in table_layout:
            record = []
            for value in row:
                if isinstance(value, bytes):
                    record.append(value.decode("utf-8").strip())
                else:
                    record.append(value)
            records.append(record)
        DS["data"] = pd.DataFrame(records, columns=head)
        for col in ("UT1_UNIX", "UT2_UNIX"):
            if col in DS["data"].columns:
                DS["data"][col] = pd.to_datetime(DS["data"][col], unit="s", errors="coerce", utc=True)
    return DS


def plot_isr_data_jgr(ds, output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=11, tick_size=10, line_width=0.9)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not ds or ds.get("data") is None:
        print("Dataset is empty")
        return None, None

    df = ds["data"]
    required_cols = {"UT1_UNIX", "GDALT", "NE", "GDLAT", "GLON"}
    if not required_cols.issubset(df.columns):
        print(f"Missing required columns: {required_cols - set(df.columns)}")
        return None, None

    data = df.dropna(subset=list(required_cols)).copy()
    if data.empty:
        print("No valid rows")
        return None, None

    data = data[data["GDALT"].between(100, 500)].copy()

    alt_bin_size = 10
    time_bin = "15min"
    data["GDALT_BIN"] = (data["GDALT"] / alt_bin_size).round(0) * alt_bin_size
    data["UT1_BIN"] = data["UT1_UNIX"].dt.floor(time_bin)

    pivot = data.groupby(["GDALT_BIN", "UT1_BIN"])["NE"].median().unstack().sort_index()

    time_index = pivot.columns
    if getattr(time_index, "tz", None) is not None:
        time_index = time_index.tz_convert("UTC").tz_localize(None)

    pivot_interp = pivot.interpolate(method="linear", axis=1, limit=None)
    pivot_interp = pivot_interp.ffill(axis=1).bfill(axis=1).fillna(0)

    Z_raw = pivot_interp.to_numpy()
    Z_smooth = gaussian_filter(Z_raw, sigma=(0.7, 0.8))
    Z_smooth = np.clip(Z_smooth, 0, None)
    Z_display = Z_smooth / 1e11

    time_vals = mdates.date2num(time_index.to_pydatetime())
    alt_vals = pivot_interp.index.to_numpy()
    X, Y = np.meshgrid(time_vals, alt_vals)

    peak_series = pivot.idxmax(axis=0).astype(float)
    peak_altitudes = peak_series.rolling(window=3, center=True, min_periods=1).median().to_numpy()

    xlim_start = dt.datetime(2024, 4, 8, 15, 0)
    xlim_end = dt.datetime(2024, 4, 8, 23, 0)

    fig, ax = plt.subplots(figsize=(6.2, 3.3))

    levels = np.linspace(0, 7, 29)
    cf = ax.contourf(
        X, Y, Z_display,
        levels=levels,
        cmap="turbo",
        extend="max",
    )

    ax.set_ylabel("Altitude (km)", fontsize=12)
    ax.set_xlabel("Time (UT)", fontsize=12)
    ax.set_ylim(100, 500)
    ax.set_xlim(mdates.date2num(xlim_start), mdates.date2num(xlim_end))

    xtick_times = pd.date_range(start=xlim_start, end=xlim_end, freq="2h")
    ax.set_xticks(mdates.date2num(xtick_times.to_pydatetime()))
    ax.xaxis.set_major_formatter(DateFormatter("%H"))
    ax.tick_params(axis="both", labelsize=10)

    mask_valid = peak_altitudes > 0
    ax.plot(
        time_vals[mask_valid],
        peak_altitudes[mask_valid],
        "k+",
        markersize=4,
        markeredgewidth=0.9,
        alpha=0.72,
    )

    cbar = fig.colorbar(cf, ax=ax, pad=0.018, shrink=0.78, aspect=14, ticks=[0, 3, 6])
    cbar.set_label(r"Ne $\times$ 10$^{11}$ (m$^{-3}$)", fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    mask_folder = "data/2024/mask/"
    mask_files = sorted(os.listdir(mask_folder))
    mask_times = []
    for mf in mask_files:
        try:
            mt = dt.datetime.strptime(mf[:14], "%Y%m%d%H%M%S")
            mask_times.append(mt)
        except ValueError:
            continue
    if mask_times:
        segment_times = [t for t in mask_times if xlim_start <= t <= xlim_end]
    else:
        segment_times = []
    Of = utils.get_eclipse_contours_pyEclipse(
        segment_times, data["GDLAT"].iloc[0],
        data["GLON"].iloc[0],
        wl="193",
        file_ext="_150km_alleof.nc",
        data_folder=mask_folder,
    )
    Of = np.asarray(Of, dtype=float)
    peak_of = np.nanmax(1.0 - Of) if len(Of) else np.nan

    from scipy.interpolate import interp1d
    valid = np.isfinite(Of)
    if valid.sum() > 2:
        f_interp = interp1d(mdates.date2num(np.array(segment_times)[valid]), Of[valid],
                            bounds_error=False, fill_value=np.nan)
        dense_times = np.arange(mdates.date2num(xlim_start), mdates.date2num(xlim_end), 1.0/1440.0)
        Of_dense = f_interp(dense_times)
        tax = ax.twinx()
        tax.plot(dense_times, Of_dense, color="0.45", linestyle=":", linewidth=1.2, alpha=0.78)
        tax.yaxis.set_visible(False)
        tax.set_ylim(0, 1.05)

    ax.text(0.02, 1.02, rf"$\mathcal{{O}}_{{193}}^{{p}}$: {peak_of:.2f}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    ecl_times = {}
    if valid.sum() > 2:
        dense_dates = [mdates.num2date(t) for t in dense_times]
        valid_idx = np.where(np.isfinite(Of_dense))[0]
        if len(valid_idx) > 0:
            i_start = valid_idx[0]
            i_end = valid_idx[-1]
            Of_valid = Of_dense[valid_idx]
            t_valid = dense_times[valid_idx]

            threshold = 0.95
            below = Of_valid <= threshold
            if below.any():
                c1_idx = np.argmax(below)
                ecl_times["C1"] = mdates.num2date(t_valid[c1_idx]).replace(tzinfo=None)

            min_idx = np.argmin(Of_valid)
            ecl_times["MAX"] = mdates.num2date(t_valid[min_idx]).replace(tzinfo=None)

            above = Of_valid >= threshold
            if above.any() and below.any():
                c4_candidates = np.where(above)[0]
                c4_idx = c4_candidates[c4_candidates > min_idx]
                if len(c4_idx) > 0:
                    ecl_times["C4"] = mdates.num2date(t_valid[c4_idx[0]]).replace(tzinfo=None)

    for k, t in ecl_times.items():
        ax.axvline(t, color="k", linestyle="--", linewidth=0.75, alpha=0.5)
        ax.text(
            mdates.date2num(t),
            498,
            k,
            ha="center",
            va="top",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.4),
        )

    fig.tight_layout()

    out_png = Path(output_dir) / "Figure09.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)
    return fig, ax


def create_figure_09(output_dir="manuscript_figures/jgr"):
    DS = fetch_isr_data()
    if DS is not None:
        plot_isr_data_jgr(DS, output_dir)


if __name__ == "__main__":
    create_figure_09()
