"""
JGR-Style Figures S01-S05: Contour plots

Wrapper around archive/eclipse_2023/contours.py and archive/eclipse_2024/contours.py with JGR-compliant styling.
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
from matplotlib.dates import DateFormatter

import utils
from pynasonde.digisonde.digi_utils import get_digisonde_info
from pynasonde.digisonde.parsers.sao import SaoExtractor
import pandas as pd

from apep.jgr.style import apply_jgr_style, apply_jgr_panel_label


# Isodensity contour levels (MHz) and height interpolation grid
FBINS  = np.concatenate((np.arange(0, 3.1, 0.5), np.arange(5, 13.1, 2)))          # 1 MHz steps
H_GRID = np.arange(100.0, 500.0, 2.0)        # 2 km height grid for interpolation


def _to_utc_datetime(value):
    """Convert StartTimeUTC strings to naive UTC datetimes."""
    if isinstance(value, dt.datetime):
        return value
    try:
        date_part, offset_minutes, time_part = value.split()
    except ValueError:
        return value
    try:
        base_time = dt.datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M:%S.%f")
        tzinfo = dt.timezone(dt.timedelta(minutes=int(offset_minutes)))
        local = base_time.replace(tzinfo=tzinfo).astimezone(dt.timezone.utc).replace(tzinfo=None)
        return local
    except Exception:
        return value


def _extract_peak(freqs, heights, mask):
    if freqs.size == 0 or not np.any(mask):
        return np.nan, np.nan
    idx = np.where(mask)[0]
    sub_freqs = freqs[idx]
    valid = ~np.isnan(sub_freqs)
    if not np.any(valid):
        return np.nan, np.nan
    valid_idx = idx[valid]
    best_local_idx = np.argmax(sub_freqs[valid])
    peak_idx = valid_idx[best_local_idx]
    return freqs[peak_idx], heights[peak_idx]


def compute_iri_series(times, lat, lon, alt_profile=(90, 450, 5), version=20):
    import iricore

    heights = np.arange(alt_profile[0], alt_profile[1] + alt_profile[2], alt_profile[2], dtype=float)
    times = list(times)
    foF2, foE, hmF2, hEs = [], [], [], []
    for event in times:
        iri_output = iricore.iri(event, list(alt_profile), lat, lon, version)
        edens = np.asarray(iri_output.edens, dtype=float)
        freqs = utils.plasma_freq_mhz(edens)
        f2_freq, f2_height = _extract_peak(freqs, heights, heights >= 160)
        es_freq, es_height = _extract_peak(freqs, heights, (heights >= 90) & (heights <= 140))
        foF2.append(f2_freq)
        hmF2.append(f2_height)
        foE.append(es_freq)
        hEs.append(es_height)
    return {"foF2": np.array(foF2), "hmF2": np.array(hmF2), "foE": np.array(foE), "hEs": np.array(hEs)}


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


def prepare_scaled_dataframe(extractor):
    scaled = extractor.get_scaled_datasets_xml()
    if scaled is None or scaled.empty:
        return pd.DataFrame()
    datetimes = [_to_utc_datetime(rec.StartTimeUTC) for rec in extractor.sao.SAORecord]
    scaled["datetime"] = datetimes
    scaled.sort_values("datetime", inplace=True)
    return scaled


def prepare_profile_df(extractor):
    records = []
    for rec in extractor.sao.SAORecord:
        try:
            time = _to_utc_datetime(rec.StartTimeUTC)
            if rec.ProfileList and rec.ProfileList.Profile:
                for profile in rec.ProfileList.Profile:
                    if hasattr(profile, 'Tabulated') and profile.Tabulated:
                        t = profile.Tabulated
                        alt_list = t.AltitudeList if hasattr(t, 'AltitudeList') else []
                        val_list = t.ProfileValueList if hasattr(t, 'ProfileValueList') else []

                        if alt_list and val_list:
                            freqs = []
                            for pvl in val_list:
                                if hasattr(pvl, 'values'):
                                    freqs = np.asarray(pvl.values, dtype=float)
                                    break

                            if len(freqs) > 0 and alt_list:
                                heights = np.asarray(alt_list, dtype=float)
                                valid = ~np.isnan(freqs) & ~np.isnan(heights)
                                if np.any(valid):
                                    records.append({
                                        "datetime": time,
                                        "frequency": freqs[valid],
                                        "height": heights[valid],
                                    })
        except Exception as e:
            print(f"Warning: profile error: {e}")
            continue
    return records


def build_isodensity_grid(
    profile_records: list,
    h_grid: np.ndarray = H_GRID,
) -> tuple:
    """Interpolate f_p(z, t) onto a regular height grid for contourf.

    At each time step the SAO electron density profile gives plasma frequency
    as a function of true height.  This function resamples each profile onto
    h_grid via linear interpolation and stacks the results into a 2-D array.

    Returns
    -------
    times  : (n_times,) array of datetimes
    h_grid : (n_heights,) float array — km
    Z      : (n_times, n_heights) float array — MHz; NaN outside profile range
    """
    times, rows = [], []
    for rec in profile_records:
        heights = np.asarray(rec["height"], dtype=float)
        freqs   = np.asarray(rec["frequency"], dtype=float)
        valid   = np.isfinite(heights) & np.isfinite(freqs)
        if valid.sum() < 2:
            continue
        order = np.argsort(heights[valid])
        hs = heights[valid][order]
        fs = freqs[valid][order]
        f_interp = np.where(
            (h_grid >= hs[0]) & (h_grid <= hs[-1]),
            np.interp(h_grid, hs, fs),
            np.nan,
        )
        times.append(rec["datetime"])
        rows.append(f_interp)
    if not times:
        return np.array([]), h_grid, np.full((0, len(h_grid)), np.nan)
    return np.array(times), h_grid, np.array(rows)


def _mask_above_hmf2(Z, times_grid, h_grid, scaled):
    """Set Z[t, h > hmF2(t)] = NaN to suppress topside contours."""
    if scaled.empty or "hmF2" not in scaled.columns:
        return Z
    hmf2_vals  = scaled["hmF2"].to_numpy(dtype=float)
    hmf2_times = np.array(scaled["datetime"].tolist())
    Z = Z.copy()
    for i, t in enumerate(times_grid):
        # nearest hmF2 value for this time step
        diffs = np.abs([(t - ht).total_seconds() if hasattr((t - ht), "total_seconds")
                        else abs((t - ht).item() / 1e9)
                        for ht in hmf2_times])
        nearest = np.argmin(diffs)
        hmf2 = hmf2_vals[nearest]
        if np.isfinite(hmf2):
            Z[i, h_grid > hmf2] = np.nan
    return Z


def plot_station_panel(p, ax, scaled, profile, stn_info, time_limits):
    # ── Isodensity contour fill ───────────────────────────────────────────────
    times_grid, h_grid, Z = build_isodensity_grid(profile, H_GRID)

    if len(times_grid) > 1:
        Z = _mask_above_hmf2(Z, times_grid, h_grid, scaled)

        t_num = mdates.date2num(times_grid)
        T, H = np.meshgrid(t_num, h_grid)

        cmap = plt.get_cmap("rainbow", len(FBINS) - 1)
        cf = ax.contourf(T, H, Z.T, levels=FBINS, cmap=cmap, extend="neither")
        ax.contour(T, H, Z.T, levels=FBINS, colors="k", linewidths=0.2, alpha=0.5)

        cbar = plt.colorbar(cf, ax=ax, pad=0.01, ticks=FBINS)
        cbar.set_label("Plasma Freq. (MHz)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    # ── hmF2 black envelope ───────────────────────────────────────────────────
    if not scaled.empty and "hmF2" in scaled.columns:
        hmf2_times = mdates.date2num(np.array(scaled["datetime"].tolist()))
        hmf2_vals  = scaled["hmF2"].to_numpy(dtype=float)
        valid = np.isfinite(hmf2_vals)
        if valid.any():
            ax.plot(hmf2_times[valid], hmf2_vals[valid], "k-", lw=1.0, label="hmF2")

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_xlim(mdates.date2num(np.array(list(time_limits))))
    ax.set_ylim(100, 500)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(DateFormatter("%H"))
    ax.set_ylabel("Height (km)", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    apply_jgr_panel_label(ax, f"({chr(65 + p)})", offset=(0.012, 0.025))

    # ── Eclipse overlay ───────────────────────────────────────────────────────
    if scaled.empty:
        return
    times = scaled["datetime"]
    iind = np.argmin(np.abs([t - dt.datetime(2023, 10, 14, 14, 0) for t in times]))
    eind = np.argmin(np.abs([t - dt.datetime(2023, 10, 14, 21, 0) for t in times]))
    segment_times = times.iloc[iind:eind]

    Of = utils.get_eclipse_contours_pyEclipse(
        segment_times, stn_info["LAT"], stn_info["LONG"],
        wl="of",
        file_ext="_150km_193_1.nc",
        data_folder="data/2023/mask/",
    )
    peak_of = np.nanmax(1 - Of)
    ecl_data = eclipse_window(segment_times, Of, threshold=0.01)

    tax = ax.twinx()
    tax.plot(segment_times, Of, color="0.35", linestyle="-", linewidth=0.75, alpha=0.72)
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
        ax.axvline(ecl_data[k], color="k", linestyle="--", linewidth=0.8, alpha=0.6)


def create_figure_s01(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.9)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    target_date = dt.date(2023, 10, 14)
    time_limits = (
        dt.datetime(2023, 10, 14, 12, 0),
        dt.datetime(2023, 10, 15, 0, 0),
    )

    station_files = sorted(Path("data/2023").glob("*_SAO.XML"))[:4]

    fig = plt.figure(figsize=(7.08, 4.35))
    gs = fig.add_gridspec(2, 4)
    axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:]),
        fig.add_subplot(gs[1, 0:2]),
        fig.add_subplot(gs[1, 2:]),
    ]

    for p, (ax, sao_path) in enumerate(zip(axes, station_files)):
        code = sao_path.name.split("_")[0]
        extractor = SaoExtractor(
            str(sao_path),
            extract_time_from_name=False,
            extract_stn_from_name=False,
        )
        extractor.extract_xml()
        extractor.date = target_date
        extractor.local_time = target_date
        extractor.stn_info = get_digisonde_info(code.upper())

        for rec in extractor.sao.SAORecord:
            rec.StartTimeUTC = _to_utc_datetime(rec.StartTimeUTC)

        scaled  = prepare_scaled_dataframe(extractor)
        profile = prepare_profile_df(extractor)

        plot_station_panel(p, ax, scaled, profile, extractor.stn_info, time_limits)

        if p >= 2:
            ax.set_xlabel("Time (UT)", fontsize=9)
        else:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)

        if p not in (0, 2):
            ax.set_ylabel("")

        ax.set_title(
            f"{extractor.stn_info['URSI']}/{extractor.stn_info['STATIONNAME']}",
            fontsize=9, loc="right", fontweight="bold",
        )

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.99], h_pad=1.8, w_pad=1.0)

    out_png = Path(output_dir) / "FigureS01.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    create_figure_s01()
