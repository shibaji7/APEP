"""Time-series foF2 / foE summary plot for WS833 RSF files.

Produces a 2-panel figure mirroring manuscript panels (c)/(d):
  Left  — foF2 [MHz] vs UT  (coloured by date, median overlay)
  Right — foE [MHz] vs UT  (same colour scheme)

Data source
-----------
Pre-computed CSV files under ``data/2023/rsf_scaled_YYYYMMDD_<STN>.csv``
written by the RSF scaling pipeline.  Each CSV row is one sounding with
columns ``viterbi_foF2_mhz``, ``viterbi_h_prime_F2_km``, ``time``, etc.

Usage
-----
Run from the apep_eclipse root:

    conda run -n pynasonde python apep/scalling/rsf_foF2_tsplot.py

Or import and call ``load_csv()`` / ``plot_ts()`` directly.

Data are plotted at their native sounding cadence — no resampling applied.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "CodeBase" / "pynasonde"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime as dt

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STN_NAME, STN = "WSMR", "WS833"
STN_NAME, STN = "KAFB", "KR835"
CSV_DIR    = Path("data/2023")          # relative to apep_eclipse root
OUTPUT_DIR = Path("tmp")
DESPIKED_SUFFIX = "_despiked"

# Each entry: (label, YYYYMMDD date string, line-color, line-style, zorder)
DATES_CFG = [
    ("14-Oct · Eclipse", "20231014", "#1f77b4", "-", 3),
    ("15-Oct",           "20231015", "#ff7f0e", "-", 2),
    ("13-Oct",           "20231013", "#2ca02c", "-", 2),
]

# Date strings whose CSVs feed the median reference line
QUIET_DATES = ["20231013", "20231015"]

# UT window shown on x-axis
UT_START = dt.time(14, 0)
UT_END   = dt.time(0, 0)

# Spike rejection: rolling-median outlier filter applied per column before plotting.
# Points where |value − rolling_median| > threshold are replaced with NaN.
# Window is in number of soundings (~2-min cadence → 7 pts ≈ 14 min).
DESPIKE_WINDOW       = 15     # soundings
DESPIKE_THR_FOF2_MHZ = 0.4  # MHz  — foF2 max allowed deviation from local median
DESPIKE_THR_HPF2_KM  = 20.0 # km   — h'F2 max allowed deviation from local median
FOE_SMOOTH_WINDOW    = 7      # soundings (~14 min at native cadence)

# Eclipse contact times (UT) for WSMR 14-Oct-2023 annular solar eclipse
_ECL_C1   = dt.datetime(2023, 10, 14, 15, 13)   # first external contact
_ECL_PEAK = dt.datetime(2023, 10, 14, 16, 40)   # maximum obscuration
_ECL_C4   = dt.datetime(2023, 10, 14, 18, 11)   # last external contact

# Columns to read from the CSV (viterbi preferred; RANSAC fallback naming kept
# here for reference so callers can override SOURCE if needed)
SOURCE = "viterbi"   # "viterbi" | "ransac"


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _csv_path(date_str: str) -> Path:
    """Return expected CSV path for a given YYYYMMDD date string."""
    return CSV_DIR / f"rsf_scaled_{date_str}_{STN}.csv"


def load_csv(date_str: str) -> pd.DataFrame:
    """Load one pre-computed scaled-parameter CSV.

    Reads the CSV produced by the RSF scaling pipeline, selects the
    ``viterbi_*`` (or ``ransac_*``) columns, and renames them to the
    canonical internal names used by ``plot_ts``:

        time, foF2, h_prime_F2, foE, h_prime_E

    Parameters
    ----------
    date_str : str
        Eight-digit date string, e.g. ``"20231014"``.

    Returns
    -------
    DataFrame sorted by ``time``, empty if the file is missing.
    """
    fpath = _csv_path(date_str)
    if not fpath.exists():
        logger.warning(f"CSV not found: {fpath}")
        return pd.DataFrame()

    df = pd.read_csv(fpath, index_col=0, parse_dates=["time"])

    # Select the chosen source prefix
    p = SOURCE + "_"
    rename = {
        f"{p}foF2_mhz":       "foF2",
        f"{p}h_prime_F2_km":  "h_prime_F2",
        f"{p}hmF2_km":        "hmF2",
        f"{p}foE_mhz":        "foE",
        f"{p}h_prime_E_km":   "h_prime_E",
        f"{p}foEs_mhz":       "foEs",
        f"{p}h_prime_Es_km":  "h_prime_Es",
    }
    # Keep only columns that exist in this CSV
    rename = {k: v for k, v in rename.items() if k in df.columns}
    df = df.rename(columns=rename)[["time"] + list(rename.values())]
    df = df.sort_values("time").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} rows from {fpath.name}")
    return df


# ---------------------------------------------------------------------------
# Spike rejection
# ---------------------------------------------------------------------------

def _despike(
    df: pd.DataFrame,
    col_thresholds: dict[str, float] | None = None,
    window: int = DESPIKE_WINDOW,
) -> pd.DataFrame:
    """Mask outlier points using a rolling-median deviation test.

    For each column in *col_thresholds*, compute a rolling median over
    *window* soundings (min_periods=3).  Any point whose absolute deviation
    from that local median exceeds the threshold is replaced with NaN so it
    does not appear on the plot.

    Parameters
    ----------
    df             : DataFrame sorted by time with a ``time`` column.
    col_thresholds : {column_name: max_allowed_abs_deviation}.
                     Defaults to foF2 / h_prime_F2 with module-level thresholds.
    window         : Rolling window in number of rows.

    Returns
    -------
    Copy of *df* with outlier cells set to NaN.
    """
    if col_thresholds is None:
        col_thresholds = {
            "foF2":        DESPIKE_THR_FOF2_MHZ,
            "foE":        DESPIKE_THR_FOF2_MHZ,
            "hmF2":  DESPIKE_THR_HPF2_KM,
        }

    out = df.copy()
    for col, thr in col_thresholds.items():
        if col not in out.columns:
            continue
        roll_med = out[col].rolling(window, center=True, min_periods=3).median()
        outlier  = np.abs(out[col] - roll_med) > thr
        n_masked = int(outlier.sum())
        if n_masked:
            logger.debug(f"_despike: masked {n_masked} outliers in '{col}' (thr={thr})")
        out.loc[outlier, col] = np.nan
    return out


def save_despiked_csv(date_str: str, df: pd.DataFrame) -> Path | None:
    """Save a despiked copy of one loaded WSMR scaled-parameter table."""
    if df.empty:
        logger.warning(f"{date_str}: no data to despike/save")
        return None

    out_path = CSV_DIR / f"rsf_scaled_{date_str}_{STN}{DESPIKED_SUFFIX}.csv"
    despiked = _despike(df)
    despiked.to_csv(out_path, index=False)
    logger.info(f"Saved despiked CSV: {out_path}")
    return out_path


def _smooth_foe(
    df: pd.DataFrame,
    window: int = FOE_SMOOTH_WINDOW,
) -> pd.DataFrame:
    """Add a plotting-only smoothed foE column."""
    if "foE" not in df.columns:
        return df

    out = df.copy()
    out["foE_smooth"] = out["foE"].rolling(
        window, center=True, min_periods=3
    ).median()
    return out


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_ts(
    date_series: dict[str, pd.DataFrame],
    quiet_series: list[pd.DataFrame],
    out_path: Path | None = None,
    ut_start: dt.time = UT_START,
    ut_end: dt.time = UT_END,
    font_size: int = 9,
    figsize: tuple = (8, 3.5),
) -> plt.Figure:
    """Plot foF2 and foE time series with median reference.

    Parameters
    ----------
    date_series  : {label: DataFrame} — one entry per coloured date line.
    quiet_series : list of DataFrames used to build the median reference.
    out_path     : save PNG here when given.
    """

    # ── Reference date for x-axis alignment ──────────────────────────────────
    REF_DATE = dt.date(2023, 10, 14)
    x_lo = dt.datetime.combine(REF_DATE, ut_start)
    x_hi = dt.datetime.combine(REF_DATE, ut_end) + dt.timedelta(1)

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        """Shift timestamps to the reference date (preserve UT)."""
        if df.empty:
            return df
        out = df.copy()
        out["time"] = out["time"].apply(
            lambda t: t.replace(
                year=REF_DATE.year, month=REF_DATE.month, day=REF_DATE.day
            )
        )
        return out

    # ── Median from quiet days ────────────────────────────────────────────────
    # Align each quiet day to REF_DATE first, then group by floored minute and
    # compute the per-minute median across all quiet days.
    if quiet_series:
        combined = pd.concat([_align(df) for df in quiet_series], ignore_index=True)
        combined["time"] = combined["time"].dt.floor("1min")
        num_cols  = combined.select_dtypes(include="number").columns.tolist()
        median_ts = combined.groupby("time")[num_cols].median().reset_index()
    else:
        median_ts = pd.DataFrame()

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, (ax_fo, ax_fe) = plt.subplots(
        1, 2, figsize=figsize, sharey=False, constrained_layout=True
    )

    lw, alpha = 1.0, 0.85

    # Individual date lines drawn first (lower zorder) so median sits on top
    for label, _date, color, ls, zo in DATES_CFG:
        if label not in date_series:
            continue
        df = _align(date_series[label])
        df = df[(df["time"] >= x_lo) & (df["time"] <= x_hi)]
        df = _despike(df)      # ← rolling-median spike rejection
        df = _smooth_foe(df)
        sub = df.dropna(subset=["foF2"])
        ax_fo.plot(sub["time"], sub["foF2"],
                   color=color, lw=lw, ls=ls, alpha=alpha,
                   label=label, zorder=zo)
        if "foE_smooth" in df.columns:
            sub = df.dropna(subset=["foE_smooth"])
            ax_fe.plot(
                sub["time"], sub["foE_smooth"],
                color=color, lw=lw, ls="-", alpha=alpha,
                label=label,
                zorder=zo,
            )

    # Median drawn last on top (despike applied to combined quiet-day median too)
    if not median_ts.empty:
        mdf = median_ts[(median_ts["time"] >= x_lo) & (median_ts["time"] <= x_hi)]
        mdf = _despike(mdf)    # ← same filter on the reference median
        mdf = _smooth_foe(mdf)
        sub = mdf.dropna(subset=["foF2"])
        ax_fo.plot(sub["time"], sub["foF2"],
                   color="k", lw=lw + 0.4, ls="-", alpha=0.9,
                   label="Median", zorder=5)
        if "foE_smooth" in mdf.columns:
            sub = mdf.dropna(subset=["foE_smooth"])
            ax_fe.plot(
                sub["time"], sub["foE_smooth"],
                color="k", lw=lw + 0.4, ls="-", alpha=0.9,
                label="Median",
                zorder=5,
            )

    # ── Eclipse vertical lines ────────────────────────────────────────────────
    for ax in (ax_fo, ax_fe):
        ax.axvline(_ECL_C1,   color="grey", ls="--", lw=0.8, alpha=0.7)
        ax.axvline(_ECL_PEAK, color="red",  ls="--", lw=0.8, alpha=0.7)
        ax.axvline(_ECL_C4,   color="grey", ls="--", lw=0.8, alpha=0.7)

    # ── Axis formatting ───────────────────────────────────────────────────────
    for ax in (ax_fo, ax_fe):
        ax.set_xlim(x_lo, x_hi)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        # ax.xaxis.set_minor_locator(mdates.HourLocator(interval=1))
        ax.set_xlabel("UT", fontsize=font_size)
        ax.tick_params(axis="both", labelsize=font_size - 1)
        ax.grid(axis="x", which="major", ls=":", lw=0.4, alpha=0.5)
        ax.grid(axis="y", which="major", ls=":", lw=0.4, alpha=0.5)

    ax_fo.set_ylabel("foF2 [MHz]",  fontsize=font_size)
    ax_fe.set_ylabel("foE [MHz]",   fontsize=font_size)
    ax_fo.set_title(f"{STN_NAME} · foF2",  fontsize=font_size, loc="left")
    ax_fe.set_title(f"{STN_NAME} · foE",  fontsize=font_size, loc="left")

    # ── Legend on left panel (deduplicated) ───────────────────────────────────
    handles, labels = ax_fo.get_legend_handles_labels()
    seen: dict = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    ax_fo.legend(
        seen.values(), seen.keys(),
        fontsize=font_size - 2, loc="lower right",
        framealpha=0.7, edgecolor="none",
    )
    ax_fo.set_ylim(5.5, 12.5)

    # ── Save ──────────────────────────────────────────────────────────────────
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {out_path}")

    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ── Load each configured date from CSV ───────────────────────────────────
    date_series: dict[str, pd.DataFrame] = {}
    lat, lon = 35.0489, -106.5506
    from pysolar.solar import get_altitude
    for label, date_str, *_ in DATES_CFG:
        df = load_csv(date_str)
        df["sza"] = df["time"].apply(
            lambda t: get_altitude(
                lat, lon, t.replace(tzinfo=dt.timezone.utc)
            )
        )
        if not df.empty:
            save_despiked_csv(date_str, df)
            date_series[label] = df
        else:
            logger.warning(f"{label} ({date_str}): CSV missing or empty — skipped")
        print(df.head())
    # ── Load quiet-day CSVs for the median reference ──────────────────────────
    quiet_dfs: list[pd.DataFrame] = []
    for date_str in QUIET_DATES:
        df = load_csv(date_str)
        if not df.empty:
            quiet_dfs.append(df)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig = plot_ts(
        date_series  = date_series,
        quiet_series = quiet_dfs,
        out_path     = OUTPUT_DIR / f"rsf_foF2_ts_{STN}.png",
    )
    # plt.show()
