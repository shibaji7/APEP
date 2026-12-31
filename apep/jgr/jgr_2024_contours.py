import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter

import utils
from pynasonde.digisonde.parsers.sao import SaoExtractor
from pynasonde.digisonde.digi_utils import get_digisonde_info
from apep.jgr.style import apply_jgr_style, apply_jgr_panel_label
from apep.jgr.jgr_contours import (
    FBINS,
    H_GRID,
    build_isodensity_grid,
    eclipse_window,
)


def parse_binary_sao_files(sao_dir, stn_code):
    """Load legacy fixed-width .SAO files and return profile + hmF2 records.

    Returns
    -------
    profile_records : list of {datetime, frequency (MHz), height (km)}
    hmf2_records    : list of {datetime, hmF2 (km)}
    """
    files = sorted(f for f in os.listdir(sao_dir)
                   if f.endswith(".SAO") and f.startswith(stn_code))
    profile_records = []
    hmf2_records    = []
    for fname in files:
        fpath = os.path.join(sao_dir, fname)
        try:
            ext = SaoExtractor(fpath, extract_time_from_name=True,
                               extract_stn_from_name=False)
            ext.extract()
            t = ext.date.replace(tzinfo=None)
            pf = np.array(ext.sao.PF, dtype=float)
            th = np.array(ext.sao.TH, dtype=float)
        except Exception:
            continue
        valid = (pf > 0) & np.isfinite(pf) & np.isfinite(th)
        if np.any(valid):
            profile_records.append({
                "datetime":  t,
                "frequency": pf[valid],
                "height":    th[valid],
            })
        # hmF2 from scaled parameters
        try:
            hmf2_val = float(ext.sao.Scaled.hmF2) if ext.sao.Scaled.hmF2 is not None else np.nan
        except (TypeError, ValueError):
            hmf2_val = np.nan
        hmf2_records.append({"datetime": t, "hmF2": hmf2_val})

    return profile_records, hmf2_records


def _mask_above_hmf2(Z, times_grid, h_grid, hmf2_records):
    """Set Z[t, h > hmF2(t)] = NaN to suppress topside contours."""
    if not hmf2_records:
        return Z
    hmf2_times = np.array([r["datetime"] for r in hmf2_records])
    hmf2_vals  = np.array([r["hmF2"]     for r in hmf2_records], dtype=float)
    Z = Z.copy()
    for i, t in enumerate(times_grid):
        diffs = np.array([abs((t - ht).total_seconds()) for ht in hmf2_times])
        nearest = np.argmin(diffs)
        hmf2 = hmf2_vals[nearest]
        if np.isfinite(hmf2):
            Z[i, h_grid > hmf2] = np.nan
    return Z


def plot_station_panel(p, ax, stn_code, stn_info, profile_records, hmf2_records,
                       hr_start=15, hr_end=23):
    xlim_start = dt.datetime(2024, 4, 8, hr_start, 0)
    xlim_end   = dt.datetime(2024, 4, 8, hr_end,   0)

    # ── Isodensity contour fill ───────────────────────────────────────────────
    # Filter records to time window
    profile_in_range = [r for r in profile_records
                        if xlim_start <= r["datetime"] <= xlim_end]

    times_grid, h_grid, Z = build_isodensity_grid(profile_in_range, H_GRID)

    if len(times_grid) > 1:
        Z = _mask_above_hmf2(Z, times_grid, h_grid, hmf2_records)

        t_num = mdates.date2num(times_grid)
        T, H  = np.meshgrid(t_num, h_grid)

        cmap = plt.get_cmap("rainbow", len(FBINS) - 1)
        cf = ax.contourf(T, H, Z.T, levels=FBINS, cmap=cmap, extend="neither")
        ax.contour(T, H, Z.T, levels=FBINS, colors="k", linewidths=0.2, alpha=0.5)

        cbar = plt.colorbar(cf, ax=ax, pad=0.01, ticks=FBINS)
        cbar.set_label("Plasma Freq. (MHz)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    # ── hmF2 black envelope ───────────────────────────────────────────────────
    hmf2_in_range = [r for r in hmf2_records
                     if xlim_start <= r["datetime"] <= xlim_end]
    if hmf2_in_range:
        hm_times = mdates.date2num(np.array([r["datetime"] for r in hmf2_in_range]))
        hm_vals  = np.array([r["hmF2"] for r in hmf2_in_range], dtype=float)
        valid = np.isfinite(hm_vals)
        if valid.any():
            ax.plot(hm_times[valid], hm_vals[valid], "k-", lw=1.0, label="hmF2")

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_xlim(mdates.date2num(np.array([xlim_start, xlim_end])))
    ax.set_ylim(100, 500)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(DateFormatter("%H"))
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylabel("Height (km)", fontsize=9)
    apply_jgr_panel_label(ax, f"({chr(65 + p)})", offset=(0.012, 0.025))

    # ── Eclipse overlay ───────────────────────────────────────────────────────
    mask_folder = "data/2024/mask/"
    try:
        mask_files = sorted(os.listdir(mask_folder))
    except FileNotFoundError:
        return
    segment_times = []
    for mf in mask_files:
        try:
            mt = dt.datetime.strptime(mf[:14], "%Y%m%d%H%M%S")
            if xlim_start <= mt <= xlim_end:
                segment_times.append(mt)
        except ValueError:
            continue

    if not segment_times:
        return

    Of = utils.get_eclipse_contours_pyEclipse(
        segment_times, stn_info["LAT"], stn_info["LONG"],
        wl="193",
        file_ext="_150km_alleof.nc",
        data_folder=mask_folder,
    )
    Of = np.asarray(Of, dtype=float)
    peak_of = np.nanmax(1.0 - Of) if len(Of) else np.nan
    ecl_data = eclipse_window(segment_times, Of, threshold=0.01)

    tax = ax.twinx()
    valid = np.isfinite(Of)
    if valid.sum() > 0:
        tax.plot(
            [t for t, v in zip(segment_times, valid) if v],
            Of[valid],
            color="0.35",
            linestyle="-",
            linewidth=0.75,
            alpha=0.72,
        )
    tax.yaxis.set_visible(False)

    ax.text(
        0.085,
        0.95,
        r"$\mathcal{O}_{193}^p$: %.2f" % peak_of,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
    )
    for k in ecl_data:
        t = ecl_data[k]
        if hasattr(t, "item"):
            t = pd.Timestamp(t).to_pydatetime()
        ax.axvline(t, color="k", linestyle="--", linewidth=0.8, alpha=0.6)


def create_figure_contours_2024(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.9)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    stations = [
        ("KR835", "Kirtland AFB, NM",  "SKYWAVE_DPS4D_2024_04_08"),
        ("WS833", "White Sands, NM",   "WSMR_DPS4D_2024_04_08"),
    ]
    data_root = "/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files"

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.85))

    for p, (ax, (stn_code, stn_name, folder)) in enumerate(zip(axes, stations)):
        sao_dir  = os.path.join(data_root, folder)
        stn_info = get_digisonde_info(stn_code.upper())
        print(f"Processing {stn_code}…")
        profile_records, hmf2_records = parse_binary_sao_files(sao_dir, stn_code)
        print(f"  {len(profile_records)} profile records loaded")

        plot_station_panel(p, ax, stn_code, stn_info, profile_records, hmf2_records)

        ax.set_xlabel("Time (UT)", fontsize=9)
        if p != 0:
            ax.set_ylabel("")
        ax.set_title(f"{stn_code}/{stn_name}", fontsize=9, loc="right",
                     fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.99], w_pad=1.0)

    out_png = Path(output_dir) / "FigureS02.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_contours_2024()
