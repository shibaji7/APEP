#!/usr/bin/env python
"""Estimate Es height from multi-frequency MMM/GRM amplitudes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from loguru import logger


DEFAULT_GRM = Path("/media/chakras4/Ionosonde/July-05-1999/WP937_19990705(186).GRM")
DEFAULT_OUTDIR = Path(__file__).with_name("grm_multifrequency_es_height_output")


def read_grm_dataframe(grm_file: Path, fmt: str = "MMM", n_workers: int = 1) -> pd.DataFrame:
    """Read a GIRO GRM archive into one concatenated pynasonde dataframe."""
    from pynasonde.digisonde.parsers.grm import GrmSplitter

    splitter = GrmSplitter(grm_file, fmt=fmt)
    return splitter.load_dataframes(n_workers=n_workers)


def select_o_mode_or_fallback(df: pd.DataFrame, strict_o_mode: bool):
    """Select O-mode rows when present, otherwise use D256-compatible rows."""
    if "polarization" not in df.columns:
        if strict_o_mode:
            raise ValueError("GRM dataframe has no polarization column.")
        return df, "all polarizations"

    polarizations = set(df["polarization"].dropna().astype(str).unique())
    if "O" in polarizations:
        return df[df["polarization"].astype(str) == "O"], "O-mode"

    fallback = {"D256", "D128"}
    if fallback & polarizations:
        if strict_o_mode:
            raise ValueError(
                "No explicit O-mode rows were found. Available polarizations: "
                f"{sorted(polarizations)}"
            )
        return df[df["polarization"].astype(str).isin(fallback)], "D256-compatible"

    if strict_o_mode:
        raise ValueError(
            "No explicit O-mode rows were found. Available polarizations: "
            f"{sorted(polarizations)}"
        )
    return df, "all polarizations"


def parse_day_time(day: pd.Timestamp, hhmm: str) -> pd.Timestamp:
    """Build a timestamp from the data day and an HH:MM string."""
    hour, minute = [int(part) for part in hhmm.split(":")]
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def parabolic_subbin_peak(heights: np.ndarray, profile_db: np.ndarray):
    """Estimate sub-bin peak height from a 3-point parabolic fit around max."""
    finite = np.isfinite(profile_db)
    if finite.sum() < 3:
        return np.nan, np.nan, np.nan, "too_few_points"

    peak_idx = int(np.nanargmax(profile_db))
    native_height = float(heights[peak_idx])
    native_amp = float(profile_db[peak_idx])
    if peak_idx == 0 or peak_idx == len(profile_db) - 1:
        return native_height, native_height, native_amp, "edge_peak"

    y0, y1, y2 = profile_db[peak_idx - 1 : peak_idx + 2]
    if not np.all(np.isfinite([y0, y1, y2])):
        return native_height, native_height, native_amp, "neighbor_nan"

    step = float(heights[peak_idx] - heights[peak_idx - 1])
    denom = y0 - 2.0 * y1 + y2
    if np.isclose(denom, 0.0):
        return native_height, native_height, native_amp, "flat_peak"

    offset_bins = 0.5 * (y0 - y2) / denom
    if abs(offset_bins) > 1.0:
        return native_height, native_height, native_amp, "unstable_fit"

    subbin_height = native_height + offset_bins * step
    subbin_amp = y1 - 0.25 * (y0 - y2) * offset_bins
    return float(subbin_height), native_height, float(subbin_amp), "fit"


def build_frequency_stacked_profiles(
    grm_df: pd.DataFrame,
    freq_min_mhz: float,
    freq_max_mhz: float,
    start_hhmm: str | None,
    end_hhmm: str | None,
    min_height_km: float,
    max_height_km: float,
    time_bin: str,
    height_bin_km: float,
    min_amplitude_db: float,
    max_abs_doppler_hz: float | None,
    strict_o_mode: bool,
):
    """Stack linear power across frequencies to make one height profile per time."""
    df = grm_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    for column in ["frequency_mhz", "range_km", "amplitude_dB"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if "doppler_hz" in df.columns:
        df["doppler_hz"] = pd.to_numeric(df["doppler_hz"], errors="coerce")

    df, pol_label = select_o_mode_or_fallback(df, strict_o_mode)
    day_start = df["datetime"].min().normalize()
    if start_hhmm is not None:
        start_time = parse_day_time(day_start, start_hhmm)
    else:
        start_time = day_start
    if end_hhmm is not None:
        end_time = parse_day_time(day_start, end_hhmm)
    else:
        end_time = day_start + pd.Timedelta(days=1)
    if end_time <= start_time:
        end_time += pd.Timedelta(days=1)

    df = df[
        (df["datetime"] >= start_time)
        & (df["datetime"] <= end_time)
        & (df["frequency_mhz"] >= freq_min_mhz)
        & (df["frequency_mhz"] < freq_max_mhz)
        & (df["range_km"] >= min_height_km)
        & (df["range_km"] <= max_height_km)
        & (df["amplitude_dB"] >= min_amplitude_db)
    ].copy()
    if max_abs_doppler_hz is not None and "doppler_hz" in df.columns:
        df = df[df["doppler_hz"].abs() <= max_abs_doppler_hz]
    if df.empty:
        raise ValueError("No rows remain after time/frequency/height/amplitude filtering.")

    df["time_bin"] = df["datetime"].dt.floor(time_bin)
    df["range_bin_km"] = (
        (df["range_km"] / height_bin_km).round() * height_bin_km
    ).astype(float)
    df["linear_power"] = 10.0 ** (df["amplitude_dB"] / 10.0)

    stacked_linear = (
        df.groupby(["time_bin", "range_bin_km"], observed=True)["linear_power"]
        .median()
        .unstack("range_bin_km")
        .sort_index()
        .sort_index(axis=1)
    )
    stacked_db = 10.0 * np.log10(stacked_linear)

    support = (
        df.groupby(["time_bin", "range_bin_km"], observed=True)["frequency_mhz"]
        .nunique()
        .unstack("range_bin_km")
        .reindex(index=stacked_db.index, columns=stacked_db.columns)
    )
    return stacked_db, support, pol_label, start_time, end_time


def estimate_subbin_heights(profile_grid: pd.DataFrame, support_grid: pd.DataFrame):
    """Estimate native and sub-bin Es peak height for each time profile."""
    heights = profile_grid.columns.to_numpy(dtype=float)
    rows = []
    for time, profile in profile_grid.iterrows():
        profile_values = profile.to_numpy(dtype=float)
        subbin_height, native_height, peak_amp, method = parabolic_subbin_peak(
            heights, profile_values
        )
        support_values = support_grid.loc[time].to_numpy(dtype=float)
        rows.append(
            {
                "datetime": time,
                "native_peak_height_km": native_height,
                "subbin_peak_height_km": subbin_height,
                "peak_amplitude_dB": peak_amp,
                "fit_method": method,
                "n_height_bins": int(np.isfinite(profile_values).sum()),
                "max_frequency_support": int(np.nanmax(support_values))
                if np.isfinite(support_values).any()
                else 0,
            }
        )
    return pd.DataFrame.from_records(rows)


def plot_height_estimates(
    profile_grid: pd.DataFrame,
    estimates: pd.DataFrame,
    outfile: Path,
    title: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
):
    """Save a profile-grid and peak-height diagnostic figure."""
    import matplotlib.pyplot as plt

    image = profile_grid.T
    values = image.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    vmin, vmax = np.nanpercentile(finite, [5, 98])

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.subplots_adjust(hspace=0.18, top=0.88)

    mesh = axes[0].pcolormesh(
        mdates.date2num(image.columns.to_pydatetime()),
        image.index.to_numpy(dtype=float),
        values,
        shading="nearest",
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].plot(
        estimates["datetime"],
        estimates["native_peak_height_km"],
        "ko",
        ms=3,
        label="native-bin peak",
    )
    axes[0].plot(
        estimates["datetime"],
        estimates["subbin_peak_height_km"],
        "w.",
        ms=5,
        label="parabolic sub-bin estimate",
    )
    axes[0].set_ylabel("Virtual height, km")
    axes[0].legend(loc="upper right")

    axes[1].plot(
        estimates["datetime"],
        estimates["native_peak_height_km"],
        "o-",
        ms=3,
        lw=1,
        label="native-bin peak",
    )
    axes[1].plot(
        estimates["datetime"],
        estimates["subbin_peak_height_km"],
        ".-",
        ms=4,
        lw=1,
        label="parabolic sub-bin estimate",
    )
    axes[1].set_ylabel("Height, km")
    axes[1].set_xlabel("Universal Time (HH:MM)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    for ax in axes:
        ax.set_xlim(start_time, end_time)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    cbar = fig.colorbar(mesh, ax=axes[0], pad=0.01)
    cbar.set_label("Frequency-stacked amplitude, dB")
    fig.suptitle(title)
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate Es height using multi-frequency MMM amplitude stacking."
    )
    parser.add_argument("--grm", type=Path, default=DEFAULT_GRM)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--grm-format", default="MMM", choices=["RSF", "SBF", "MMM"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--freq-min-mhz", type=float, default=1.5)
    parser.add_argument("--freq-max-mhz", type=float, default=5.0)
    parser.add_argument("--start-hhmm", default="02:43")
    parser.add_argument("--end-hhmm", default="07:41")
    parser.add_argument("--min-height-km", type=float, default=85.0)
    parser.add_argument("--max-height-km", type=float, default=130.0)
    parser.add_argument("--time-bin", default="5min")
    parser.add_argument("--height-bin-km", type=float, default=2.5)
    parser.add_argument("--min-amplitude-db", type=float, default=40.0)
    parser.add_argument("--max-abs-doppler-hz", type=float, default=None)
    parser.add_argument("--strict-o-mode", action="store_true")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())
    args.outdir.mkdir(parents=True, exist_ok=True)

    grm_df = read_grm_dataframe(args.grm, fmt=args.grm_format, n_workers=args.workers)
    print(f"GRM dataframe shape: {grm_df.shape}")
    print(f"GRM dataframe columns: {list(grm_df.columns)}")

    profile_grid, support_grid, pol_label, start_time, end_time = build_frequency_stacked_profiles(
        grm_df,
        freq_min_mhz=args.freq_min_mhz,
        freq_max_mhz=args.freq_max_mhz,
        start_hhmm=args.start_hhmm,
        end_hhmm=args.end_hhmm,
        min_height_km=args.min_height_km,
        max_height_km=args.max_height_km,
        time_bin=args.time_bin,
        height_bin_km=args.height_bin_km,
        min_amplitude_db=args.min_amplitude_db,
        max_abs_doppler_hz=args.max_abs_doppler_hz,
        strict_o_mode=args.strict_o_mode,
    )
    estimates = estimate_subbin_heights(profile_grid, support_grid)

    csv_path = args.outdir / "WP937_19990705_multifrequency_es_height.csv"
    fig_path = args.outdir / "WP937_19990705_multifrequency_es_height.png"
    estimates.to_csv(csv_path, index=False)

    title = (
        f"WP937 {pol_label} multi-frequency Es height estimate -- {start_time:%Y-%m-%d}\n"
        f"{args.freq_min_mhz:g}-{args.freq_max_mhz:g} MHz, "
        f"{args.min_height_km:g}-{args.max_height_km:g} km, "
        f"{args.start_hhmm}-{args.end_hhmm} UT"
    )
    plot_height_estimates(profile_grid, estimates, fig_path, title, start_time, end_time)

    valid = estimates.dropna(subset=["subbin_peak_height_km"])
    print(f"Profile grid shape (time x height): {profile_grid.shape}")
    print(f"Saved height CSV: {csv_path}")
    print(f"Saved diagnostic figure: {fig_path}")
    print(
        "Sub-bin hEs summary km: "
        f"min={valid['subbin_peak_height_km'].min():.2f}, "
        f"median={valid['subbin_peak_height_km'].median():.2f}, "
        f"max={valid['subbin_peak_height_km'].max():.2f}"
    )
    print("Fit methods:")
    print(estimates["fit_method"].value_counts().to_string())
    print(estimates.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
