"""RSF ionogram auto-scaler pipeline for APEP eclipse analysis.

Reads a Digisonde RSF binary file, extracts O-mode echoes, cleans noise
with DBSCAN, fits ionospheric traces with RANSAC, and returns scaled
parameters: foE, foEs, foF1, foF2, h'E, h'Es, h'F1, h'F2,
M(3000)F2, MUF(3000), hmF2, NmF2.

Typical usage
-------------
Update RSF_FILE below with the path to your RSF file, then run:

    conda run -n pynasonde python apep/scalling/rsf_scaler.py

Or import and call scale_rsf_file() directly from other scripts.
"""

import sys
from pathlib import Path
import os

# Allow running from apep_eclipse root
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "CodeBase" / "pynasonde"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import datetime as dt
from loguru import logger
from joblib import Parallel, delayed

from pynasonde.digisonde.digi_plots import RsfIonogram
from pynasonde.digisonde.parsers.rsf import RsfExtractor

# scaler.py lives alongside this file in apep/scalling/ during development.
# Once finalised it will be ported back to pynasonde.digisonde.scaler.
from apep.scalling.scaler import (
    IonogramAutoScaler,
    IonoscaleResult,
    ViterbiTracer,
    _ES_H_LO, _ES_H_HI,
    _E_H_LO,  _E_H_HI,
    _F2_H_LO, _F2_H_HI,
    ScaleHmF2,
)
from apep.jgr.style import apply_jgr_style
from apep.scalling.rfi_filter import NeighborPredictedFilter, ColumnDensityFilter, VerticalRfiFilter


# ---------------------------------------------------------------------------
# Solar zenith angle + SZA-based parameter sets
# ---------------------------------------------------------------------------

# Default station: WSMR DPS4D WS833
_WSMR_LAT =  32.4    # °N
_WSMR_LON = -106.4   # °E (negative = West)

# SZA thresholds [degrees] for regime boundaries
_SZA_DAY_MAX      = 80.0   # < 80°   → "day"
_SZA_TWILIGHT_MAX = 100.0  # 80–100° → "twilight"  |  ≥100° → "night"

# Parameter sets for each solar regime.
# Keys: dbscan_eps, dbscan_min_samples, min_amp_dB,
#       E  (Viterbi layer kwargs),
#       F2 (Viterbi layer kwargs).
_SZA_PARAM_SETS: dict[str, dict] = {
    # ── Daytime — dense echoes, well-defined traces ───────────────────────────
    "day": dict(
        dbscan_eps=0.010, dbscan_min_samples=4, min_amp_dB=27.0,
        E  = dict(h_lo=100, h_hi=150, sigma_trans_km=8.0,  max_jump_km=20.0, f_lo=2.0, f_hi=5.0),
        F2 = dict(h_lo=180, h_hi=420, sigma_trans_km=25.0, max_jump_km=40.0, f_lo=2.0, f_hi=12.0),
    ),
    # ── Twilight — sparse echoes, layer rising/setting ────────────────────────
    "twilight": dict(
        dbscan_eps=0.010, dbscan_min_samples=4, min_amp_dB=27.0,
        E  = dict(h_lo=100, h_hi=150, sigma_trans_km=10.0, max_jump_km=25.0, f_lo=2.0, f_hi=5.0),
        F2 = dict(h_lo=220, h_hi=470, sigma_trans_km=35.0, max_jump_km=55.0, f_lo=2.0, f_hi=12.0),
    ),
    # ── Night — very sparse echoes, F2 layer at higher altitude ──────────────
    "night": dict(
        dbscan_eps=0.010, dbscan_min_samples=4, min_amp_dB=27.0,
        E  = dict(h_lo=100, h_hi=150, sigma_trans_km=12.0, max_jump_km=30.0, f_lo=2.0, f_hi=4.5),
        F2 = dict(h_lo=250, h_hi=550, sigma_trans_km=50.0, max_jump_km=70.0, f_lo=2.0, f_hi=12.0),
    ),
}


def _solar_zenith_angle(
    datetime_utc: dt.datetime,
    lat_deg: float,
    lon_deg: float,
) -> float:
    """Return approximate solar zenith angle [degrees].

    Uses the standard declination/hour-angle formula (Spencer 1971), accurate
    to ±1° — sufficient for day/twilight/night classification.

    Parameters
    ----------
    datetime_utc : UTC datetime of the sounding.
    lat_deg      : Station geodetic latitude  [°N].
    lon_deg      : Station longitude [°E]; negative for West.

    Returns
    -------
    float : SZA in degrees (0° = overhead, 90° = horizon, >90° = below horizon).
    """
    import math
    doy     = datetime_utc.timetuple().tm_yday
    ut_h    = datetime_utc.hour + datetime_utc.minute / 60.0 + datetime_utc.second / 3600.0
    decl    = math.radians(23.45 * math.sin(math.radians(360.0 / 365.0 * (doy - 81))))
    ha      = math.radians(15.0 * (ut_h - 12.0) + lon_deg)
    lat_r   = math.radians(lat_deg)
    cos_sza = (math.sin(lat_r) * math.sin(decl) +
               math.cos(lat_r) * math.cos(decl) * math.cos(ha))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sza))))


def _regime_for_sza(sza: float) -> str:
    """Map SZA [degrees] → 'day' | 'twilight' | 'night'."""
    if sza < _SZA_DAY_MAX:
        return "day"
    elif sza < _SZA_TWILIGHT_MAX:
        return "twilight"
    return "night"


# ---------------------------------------------------------------------------
# Main scaling function
# ---------------------------------------------------------------------------

def scale_rsf_file(
    ext: RsfExtractor,
    lat_deg: float = _WSMR_LAT,
    lon_deg: float = _WSMR_LON,
    ransac_residual_km: float = 10.0,
    out_csv: str | None = None,
    out_trace_csv: str | None = None,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, dict]:
    """Load an RSF file and return scaled ionospheric parameters.

    DBSCAN, amplitude-gate, and Viterbi layer parameters are automatically
    chosen based on the solar zenith angle (SZA) at the sounding time:

        SZA < 80°   → "day"      (tight DBSCAN, high amplitude gate)
        80–100°     → "twilight" (relaxed DBSCAN, moderate amplitude gate)
        ≥ 100°      → "night"    (loose DBSCAN, low amplitude gate)

    Parameters
    ----------
    ext              : Pre-instantiated RsfExtractor (must have .date set).
    lat_deg          : Station latitude  [°N].  Default = WSMR (32.4°N).
    lon_deg          : Station longitude [°E].  Default = WSMR (−106.4°E).
    ransac_residual_km : RANSAC inlier threshold [km].
    out_csv          : Append a single-row CSV of scaled params here (optional).
    out_trace_csv    : Append Viterbi traces here (optional).

    Returns
    -------
    result  : pd.Series — scaled parameters including ``time``, ``sza``, ``regime``.
    raw_df  : pd.DataFrame — full O-mode echo table (never modified).
    cleaned : pd.DataFrame — DBSCAN-cleaned echoes.
    traces  : dict[str, pd.DataFrame] — Viterbi trace per layer ("E", "F2").
    """
    ext.extract()
    raw_df = ext.to_pandas()          # ← NEVER overwritten; used for Panel A plot

    if raw_df.empty:
        logger.error("No data extracted from RSF file.")
        s = IonoscaleResult(quality_flags={"parse_failed": True}).to_series()
        s["time"] = ext.date; s["sza"] = float("nan"); s["regime"] = "unknown"
        return s, raw_df, pd.DataFrame(), {}

    logger.info(
        f"RSF echoes: {len(raw_df)}  "
        f"freq={raw_df.frequency_reading.min()/1e6:.2f}–{raw_df.frequency_reading.max()/1e6:.2f} MHz  "
        f"height={raw_df.height.min():.0f}–{raw_df.height.max():.0f} km"
    )

    # ── Select parameter set from SZA ─────────────────────────────────────────
    sza    = _solar_zenith_angle(ext.date, lat_deg, lon_deg)
    regime = _regime_for_sza(sza)
    p      = _SZA_PARAM_SETS[regime]
    logger.info(
        f"SZA = {sza:.1f}°  →  regime = '{regime}'  "
        f"(eps={p['dbscan_eps']}, min_samples={p['dbscan_min_samples']}, "
        f"min_amp={p['min_amp_dB']} dB)"
    )

    scaler = IonogramAutoScaler(
        dbscan_eps=p["dbscan_eps"],
        dbscan_min_samples=p["dbscan_min_samples"],
        ransac_residual_km=ransac_residual_km,
        min_amp_dB=p["min_amp_dB"],
    )

    # ── Stage 2: DBSCAN + RANSAC ─────────────────────────────────────────────
    # scaler.fit() internally calls _normalise() which maps RSF raw column names
    # (frequency_reading, height, amplitude) → canonical (frequency_mhz, height_km,
    # amplitude_dB) before running O-mode filter + DBSCAN.
    ransac_result = scaler.fit(raw_df)     # populates scaler.cleaned_
    cleaned       = scaler.cleaned_
    logger.info(f"RANSAC — {ransac_result.summary()}")

    if cleaned.empty:
        logger.warning("Cleaned DataFrame is empty — skipping Viterbi")
        s = ransac_result.to_series("ransac")
        s["time"] = ext.date; s["sza"] = round(sza, 2); s["regime"] = regime
        return s, raw_df, pd.DataFrame(), {}


    figure_path = f"tmp_new/{ext.date.strftime('%Y%m%d')}/"
    # ── Stage 1: RFI filter (on raw RSF columns, before DBSCAN) ─────────────
    # VerticalRfiFilter detects RFI stripes by echo-count anomaly (RFI has
    # 50–128 echoes/bin; real traces have 3–15) then recovers the real trace
    # by keeping only echoes within ±height_tol_km of the neighbour-predicted
    # trace height.  Column names match RSF raw values — no normalisation needed.
    vrf = VerticalRfiFilter(
        max_echoes_per_bin=40,
    )
    rfi_filtered = vrf.clean(cleaned, pol_col="pol")
    logger.info(f"RFI filter: {len(cleaned)} → {len(rfi_filtered)} echoes")
    vrf.plot_diagnostic(out_path=f"{figure_path}rfi_counts_{ext.date.strftime('%H%M')}.png", time_label=ext.date.strftime('%H%M UT'))

    # ── Stage 3: Viterbi tracing ──────────────────────────────────────────────
    # Amplitude gate already applied inside scaler.clean() via IonoscaleBase.
    tracer = ViterbiTracer(min_amp_dB=p["min_amp_dB"])
    result, traces = tracer.fit(
        rfi_filtered,
        already_cleaned=True,
        layers=[
            dict(name="E",  **p["E"]),
            dict(name="F2", **p["F2"]),
        ],
    )
    # Abel inversion: assemble E+F trace profile and numerically integrate.
    # Falls back through QP-model → day-predicted foE → night extrapolation
    # depending on E-layer availability (see ScaleHmF2._build_hp_profile).
    e_trace  = traces.get("F2") if traces.get("E", pd.DataFrame()).empty else traces["E"]
    has_E    = not traces.get("E", pd.DataFrame()).empty
    f_F_s, hp_F_s, _ = ScaleHmF2._smooth_f_trace(
        traces["F2"]["frequency_mhz"].values,
        traces["F2"]["height_km"].values,
        result.foF2_mhz,
    )
    # abel_hmF2 = ScaleHmF2.abel_inversion(
    #     f_F    = f_F_s,
    #     hp_F   = hp_F_s,
    #     foF2   = result.foF2_mhz,
    #     f_E    = traces["E"]["frequency_mhz"].values if has_E else None,
    #     hp_E   = traces["E"]["height_km"].values    if has_E else None,
    #     foE    = result.foE_mhz   if np.isfinite(result.foE_mhz)   else None,
    #     hpE    = result.h_prime_E_km if np.isfinite(result.h_prime_E_km) else None,
    #     sza_deg = sza,
    #     r12    = 100.0,
    # )
    # # Keep Shimazaki as a diagnostic alongside Abel
    # m3000f2        = ScaleHmF2.calculate_m3000f2(
    #     traces["F2"]["frequency_mhz"].values,
    #     traces["F2"]["height_km"].values,
    #     result.foF2_mhz,
    # )
    # shimazaki_hmF2 = ScaleHmF2.shimazaki(m3000f2)
    # setattr(result, "m3000f2",        m3000f2)
    # setattr(result, "hmF2_km",        abel_hmF2)
    # setattr(result, "hmF2_shimazaki", shimazaki_hmF2)
    # logger.info(
    #     f"hmF2 — Abel: {abel_hmF2:.1f} km  Shimazaki: {shimazaki_hmF2:.1f} km  "
    #     f"(E trace: {'yes' if has_E else 'no'}, regime: {regime})"
    # )


    plot_ionogram_with_traces(
        rsf_df=raw_df,
        traces=traces,
        time_label=ext.date.strftime("%H:%M"),
        output_dir=Path(figure_path),
        cleaned_df=rfi_filtered,
        result=result,
        ylim=[80, 550],
        xlim=[2, 16],
        xticks=[2, 3, 5, 7, 10, 12, 16],
        lower_plimit=3,
        ms=2.0,
    )

    result = pd.concat([ransac_result.to_series("ransac"), result.to_series("viterbi")])
    result["time"]   = ext.date
    result["sza"]    = round(sza, 2)
    result["regime"] = regime
    return result, raw_df, cleaned, traces


def plot_hitograms(
    rsf_df: pd.DataFrame,
    output_dir: Path,
    time_label: str,
):
    # apply_jgr_style(fontsize=8, tick_size=6, line_width=0.8)
    fig, ax = plt.subplots(1, 1, figsize=(4,4), sharey=True, constrained_layout=True)
    ax.hist(rsf_df["amplitude_dB"], bins=10, histtype="step", color="r")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"rsf_hsit_{time_label.replace(':', '').replace(' ', '_')}.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_file}")
    return

# ---------------------------------------------------------------------------
# Ionogram + Viterbi overlay plot
# ---------------------------------------------------------------------------

# Layer colours for Viterbi overlay
_TRACE_COLORS = {"Es": "cyan", "E": "lime", "F2": "yellow"}


def plot_ionogram_with_traces(
    rsf_df: pd.DataFrame,
    traces: dict,
    time_label: str,
    output_dir: Path,
    cleaned_df: pd.DataFrame | None = None,
    result: IonoscaleResult | None = None,
    ylim: list = [80, 450],
    xlim: list = [2, 16],
    xticks: list = [2, 3, 5, 7, 10, 12, 16],
    lower_plimit: float = 3,
    ms: float = 2.0,
) -> Path:
    """Plot direction-coded ionogram with Viterbi traces overlaid.

    Always produces a 2-panel figure:
      Left  (A) — raw direction-coded echoes (rsf_df) + Viterbi traces
      Right (B) — DBSCAN cluster scatter with Viterbi overlay

    Parameters
    ----------
    rsf_df     : Raw DataFrame from RsfExtractor.to_pandas() — NEVER modified.
    traces     : Dict of Viterbi traces from ViterbiTracer.trace_all_layers().
    time_label : String for plot title and output filename.
    output_dir : Directory where the PNG is saved.
    cleaned_df : scaler.cleaned_ DataFrame — used for Panel B scatter.
    result     : IonoscaleResult — foF2/hmF2 annotated when provided.
    ylim, xlim, xticks, lower_plimit, ms : plot geometry/style.

    Returns
    -------
    Path to saved PNG.
    """
    # apply_jgr_style(fontsize=8, tick_size=6, line_width=0.8)

    two_panel = cleaned_df is not None and not cleaned_df.empty
    figsize   = (10, 4) #if two_panel else (5, 4)
    ncols     = 2       #if two_panel else 1

    fig, axes = plt.subplots(1, ncols, figsize=figsize,
                             sharey=True, constrained_layout=True)
    if ncols == 1:
        axes = [axes]

    # ── Helper: shared axis formatting ───────────────────────────────────────
    def _format_ax(ax, title):
        ax.set_xlim(np.log10(xlim))
        ax.set_ylim(ylim)
        ax.set_xticks(np.log10(xticks))
        ax.set_xticklabels(xticks)
        ax.set_xlabel("Frequency, MHz", fontsize=8)
        ax.set_title(title, fontsize=8, loc="left")

    # ── Helper: Viterbi overlay (shared by both panels) ──────────────────────
    def _overlay_traces(ax):
        handles = []
        for layer, tr in traces.items():
            if tr.empty:
                continue
            color = _TRACE_COLORS.get(layer, "white")
            x = np.log10(tr["frequency_mhz"].values)
            y = tr["height_km"].values
            order = np.argsort(x)
            ax.plot(x[order], y[order], color=color, lw=1.2, ls="-",
                    zorder=10, label=f"Viterbi {layer}")
            handles.append(mpatches.Patch(facecolor=color, label=f"Viterbi {layer}"))
        return handles

    # ── Helper: scaled parameter annotation ──────────────────────────────────
    def _annotate(ax):
        if result is None:
            return
        lines = []
        if not np.isnan(result.foF2_mhz):
            lines.append(f"foF2 = {result.foF2_mhz:.2f} MHz")
            ax.axvline(np.log10(result.foF2_mhz), color="white",
                       ls="--", lw=0.8, alpha=0.7, zorder=9)
        if not np.isnan(result.h_prime_F2_km):
            lines.append(f"h'F2 = {result.h_prime_F2_km:.0f} km")
        if not np.isnan(result.foE_mhz):
            lines.append(f"foE  = {result.foE_mhz:.2f} MHz")
        if lines:
            ax.text(0.97, 0.97, "\n".join(lines),
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color="white",
                    bbox=dict(boxstyle="round,pad=0.3", fc="black",
                              ec="white", alpha=0.6), zorder=11)

    # ── Panel left: raw direction-coded scatter ───────────────────────────────
    ax_raw = axes[0]
    _format_ax(ax_raw, f"(A) Raw  — WSMR {time_label} UT")
    ax_raw.set_ylabel("Virtual Height, km", fontsize=8)

    # Apply RFI mask and reproduce direction colour logic
    _AZM_TO_CAT = {"NE": "NNE", "SE": "E", "SW": "W", "S": "SSW", "NW": "NNW"}
    freq_mhz  = rsf_df["frequency_reading"].values / 1e6
    rfi_mask  = ((freq_mhz >= 6.5) & (freq_mhz <= 7.5) &
                 (rsf_df["amplitude"].values < 3) &
                 (rsf_df["height"].values > 200))
    raw_filt  = rsf_df[~rfi_mask].copy()
    raw_filt["_f_mhz"] = raw_filt["frequency_reading"] / 1e6
    raw_filt  = raw_filt[raw_filt["_f_mhz"] > 0]
    raw_filt  = raw_filt[raw_filt["amplitude"] >= lower_plimit]

    def _classify(row):
        if row["amplitude"] <= 0:
            return "NoVal"
        azm = row.get("azm_directions", "N")
        if azm == "N":
            return ("Vo-" if row["dop_num"] < 4 else "Vo+") if row["pol"] == "O" \
                   else ("X-"  if row["dop_num"] < 4 else "X+")
        return _AZM_TO_CAT.get(azm, "NoVal")

    raw_filt["_cat"] = raw_filt.apply(_classify, axis=1)
    dir_handles = []
    for label, color in RsfIonogram.DIRECTION_COLORS.items():
        sub = raw_filt[raw_filt["_cat"] == label]
        if sub.empty:
            continue
        ax_raw.scatter(np.log10(sub["_f_mhz"]), sub["height"],
                       c=color, s=ms, marker="s", zorder=2)
        dir_handles.append(mpatches.Patch(facecolor=color, label=label))

    viterbi_handles = _overlay_traces(ax_raw)
    _annotate(ax_raw)
    ax_raw.legend(handles=dir_handles + viterbi_handles,
                  loc="upper left", fontsize=5, framealpha=0.5,
                  facecolor="black", labelcolor="white", ncol=2)

    # ── Panel right: DBSCAN cluster scatter ──────────────────────────────────
    ax_cln = axes[1]

    if cleaned_df is not None and not cleaned_df.empty:
        _format_ax(ax_cln, "(B) DBSCAN clusters + Viterbi traces")

        cluster_ids = cleaned_df["labels"].values.astype(int)
        n_clusters  = int(cluster_ids.max()) + 1
        cmap_q      = plt.get_cmap("tab20", max(n_clusters, 2))
        colours     = cmap_q(cluster_ids % cmap_q.N)

        ax_cln.scatter(
            np.log10(cleaned_df["frequency_mhz"].values),
            cleaned_df["height_km"].values,
            c=colours, s=ms, marker="s", zorder=2, rasterized=True,
        )
        shown = min(n_clusters, 10)
        cluster_handles = [
            mpatches.Patch(facecolor=cmap_q(i), label=f"Cluster {i}")
            for i in range(shown)
        ]
        if n_clusters > 10:
            cluster_handles.append(
                mpatches.Patch(facecolor="none", label=f"… +{n_clusters-10} more",
                               edgecolor="white")
            )
        viterbi_handles = _overlay_traces(ax_cln)
        _annotate(ax_cln)
        all_handles = cluster_handles + viterbi_handles
        if all_handles:
            ax_cln.legend(handles=all_handles, loc="upper left", fontsize=5,
                          framealpha=0.5, facecolor="black",
                          labelcolor="white", ncol=2)
    else:
        ax_cln.set_visible(False)

    # ── Save ──────────────────────────────────────────────────────────────────
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag      = "viterbi_2panel" if two_panel else "viterbi"
    out_file = output_dir / f"rsf_{tag}_{time_label.replace(':', '').replace(' ', '_')}.png"
    fig.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_file}")
    return out_file


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _process_one_file(
    file: str,
    lat_deg: float = _WSMR_LAT,
    lon_deg: float = _WSMR_LON,
    hour_lo: int = 10,
    hour_hi: int = 24,
) -> pd.Series | None:
    """Worker function: load one RSF file, scale it, return result row or None.

    DBSCAN / amplitude-gate / Viterbi parameters are automatically selected
    from the solar zenith angle — no manual ``min_amp_dB`` needed.

    Parameters
    ----------
    file    : Path to the RSF binary file.
    lat_deg : Station latitude  [°N].  Default = WSMR.
    lon_deg : Station longitude [°E].  Default = WSMR.
    hour_lo : Skip files whose UT hour is strictly below this value.
    hour_hi : Skip files whose UT hour is strictly above this value.

    Returns
    -------
    pd.Series with scaled parameters (including ``time``, ``sza``, ``regime``),
    or None if the file is filtered out or scaling fails.
    """
    try:
        _ext = RsfExtractor(file, extract_time_from_name=True)
        hour = _ext.date.hour + _ext.date.minute/60.0 + _ext.date.second/3600.0
        if hour < hour_lo or hour > hour_hi:
            return None
        result, _raw, _cleaned, _traces = scale_rsf_file(
            _ext,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        )
        return result
    except Exception as exc:
        logger.warning(f"Failed to process {Path(file).name}: {exc}")
        return None


if __name__ == "__main__":

    # ---------------------------------------------------------------------------
    # Update this path before running
    # ---------------------------------------------------------------------------
    N_JOBS = 16   # parallel workers (set to 1 for debugging)

    dates = [
        # dt.datetime(2023, 10, 13),
        # dt.datetime(2023, 10, 14),
        # dt.datetime(2023, 10, 15)
        dt.datetime(2023, 9, 1) + dt.timedelta(x)
        for x in range(90)
    ]
    # STN, KEY = "WS833", "WSMR"
    STN, KEY = "KR835", "SKYWAVE"
    import glob
    for date in dates:
        sub_folder = f"{KEY}_DPS4D_{date.strftime('%Y_%m_%d')}"
        files = sorted(glob.glob(
            # f"/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files/{sub_folder}/*.RSF"
            f"../Datasets/KAFB_Extracted/{date.strftime('%Y-%m-%d')}/*.RSF"
        ))
        # files = files[200:220]
        # fname = f"data/2023/rsf_scaled_{date.strftime('%Y%m%d')}_{STN}.csv"
        fname = f"../Datasets/process/rsf_scaled_{date.strftime('%Y%m%d')}_{STN}.csv"
        if not os.path.exists(fname):
            logger.info(f"Processing {len(files)} RSF files for {date.date()} → {fname}")
            rows = Parallel(n_jobs=N_JOBS, backend="loky", verbose=5)(
                delayed(_process_one_file)(f, lat_deg=_WSMR_LAT, lon_deg=_WSMR_LON,
                                        hour_lo=0, hour_hi=24)
                for f in files
            )

            scaled = pd.DataFrame([r for r in rows if r is not None])
            # print(scaled.viterbi_hmF2_km)
            if not scaled.empty:
                scaled = scaled.sort_values("time").reset_index(drop=True)
            Path(fname).parent.mkdir(parents=True, exist_ok=True)
            scaled.to_csv(fname, index=False, float_format="%g", header=True)
            logger.info(f"Saved {len(scaled)} rows → {fname}")
        else:
            logger.warning(f"Saved file → {fname}")