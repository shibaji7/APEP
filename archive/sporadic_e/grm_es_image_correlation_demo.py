#!/usr/bin/env python
"""Demonstrate amplitude/Doppler image correlation on a GIRO GRM file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from loguru import logger


DEFAULT_GRM = Path("/media/chakras4/Ionosonde/June-29-2001/WP937_20010629(180).GRM")
DEFAULT_OUTDIR = Path(__file__).with_name("grm_es_correlation_output")


def read_grm_dataframe(grm_file: Path, fmt: str = "MMM", n_workers: int = 1) -> pd.DataFrame:
    """Read a GIRO GRM archive into one concatenated pynasonde dataframe."""
    from pynasonde.digisonde.parsers.grm import GrmSplitter

    splitter = GrmSplitter(grm_file, fmt=fmt)
    return splitter.load_dataframes(n_workers=n_workers)


def select_o_mode_or_fallback(df: pd.DataFrame, strict_o_mode: bool = False):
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


def build_height_time_image(
    grm_df: pd.DataFrame,
    freq_min_mhz: float,
    freq_max_mhz: float,
    time_bin: str,
    height_bin_km: float,
    min_height_km: float,
    max_height_km: float,
    min_amplitude_db: float,
    max_abs_doppler_hz: float | None,
    strict_o_mode: bool,
):
    """Create a binned height-time amplitude image for one frequency band."""
    df = grm_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["frequency_mhz"] = pd.to_numeric(df["frequency_mhz"], errors="coerce")
    df["range_km"] = pd.to_numeric(df["range_km"], errors="coerce")
    df["amplitude_dB"] = pd.to_numeric(df["amplitude_dB"], errors="coerce")
    if "doppler_hz" in df.columns:
        df["doppler_hz"] = pd.to_numeric(df["doppler_hz"], errors="coerce")

    df, pol_label = select_o_mode_or_fallback(df, strict_o_mode=strict_o_mode)
    df = df[
        (df["frequency_mhz"] >= freq_min_mhz)
        & (df["frequency_mhz"] < freq_max_mhz)
        & (df["range_km"] >= min_height_km)
        & (df["range_km"] <= max_height_km)
        & (df["amplitude_dB"] > min_amplitude_db)
    ]
    if max_abs_doppler_hz is not None and "doppler_hz" in df.columns:
        df = df[df["doppler_hz"].abs() <= max_abs_doppler_hz]
    if df.empty:
        raise ValueError("No rows remain after frequency/amplitude/Doppler filtering.")

    df["time_bin"] = df["datetime"].dt.floor(time_bin)
    df["range_bin_km"] = (
        (df["range_km"] / height_bin_km).round() * height_bin_km
    ).astype(float)

    image = (
        df.groupby(["time_bin", "range_bin_km"], observed=True)["amplitude_dB"]
        .median()
        .unstack("time_bin")
        .sort_index()
        .sort_index(axis=1)
    )
    return image, pol_label


def normalized_xcorr_shift(
    reference: np.ndarray,
    target: np.ndarray,
    height_step_km: float,
    max_shift_km: float,
):
    """Return vertical shift from target to reference using normalized cross-correlation."""
    valid = np.isfinite(reference) & np.isfinite(target)
    if valid.sum() < 5:
        return np.nan, np.nan

    ref = np.where(np.isfinite(reference), reference, np.nanmedian(reference))
    tgt = np.where(np.isfinite(target), target, np.nanmedian(target))
    ref = ref - np.nanmean(ref)
    tgt = tgt - np.nanmean(tgt)

    ref_norm = np.linalg.norm(ref)
    tgt_norm = np.linalg.norm(tgt)
    if ref_norm == 0 or tgt_norm == 0:
        return np.nan, np.nan

    corr = np.correlate(tgt / tgt_norm, ref / ref_norm, mode="full")
    lags = np.arange(-(len(reference) - 1), len(reference))
    allowed = np.abs(lags * height_step_km) <= max_shift_km
    if not np.any(allowed):
        return np.nan, np.nan

    lag_index = int(np.nanargmax(np.where(allowed, corr, np.nan)))
    lag = lag_index - (len(reference) - 1)
    return lag * height_step_km, float(corr[lag_index])


def shift_profile(profile: np.ndarray, shift_km: float, height_step_km: float) -> np.ndarray:
    """Shift a height profile by an integer number of height bins."""
    if not np.isfinite(shift_km):
        return profile

    bins = int(round(shift_km / height_step_km))
    out = np.full_like(profile, np.nan, dtype=float)
    if bins == 0:
        return profile.copy()
    if abs(bins) >= len(profile):
        return out
    if bins > 0:
        out[:-bins] = profile[bins:]
    else:
        out[-bins:] = profile[:bins]
    return out


def correlate_height_time_image(
    image: pd.DataFrame,
    height_step_km: float,
    max_shift_km: float,
):
    """Estimate vertical shifts of each time profile relative to the first valid profile."""
    values = image.to_numpy(dtype=float)
    times = image.columns
    heights = image.index.to_numpy(dtype=float)

    valid_cols = np.where(np.isfinite(values).sum(axis=0) >= 5)[0]
    if len(valid_cols) == 0:
        raise ValueError("No time profiles have enough finite height bins for correlation.")

    reference_index = valid_cols[0]
    reference = values[:, reference_index]

    rows = []
    aligned = np.full_like(values, np.nan, dtype=float)
    for i, time in enumerate(times):
        shift_km, corr = normalized_xcorr_shift(
            reference,
            values[:, i],
            height_step_km,
            max_shift_km=max_shift_km,
        )
        aligned[:, i] = shift_profile(values[:, i], shift_km, height_step_km)
        rows.append(
            {
                "datetime": time,
                "shift_to_reference_km": shift_km,
                "correlation": corr,
                "reference_datetime": times[reference_index],
            }
        )

    shifts = pd.DataFrame.from_records(rows)
    aligned_image = pd.DataFrame(aligned, index=heights, columns=times)
    return shifts, aligned_image


def plot_correlation_demo(
    raw_image: pd.DataFrame,
    aligned_image: pd.DataFrame,
    shifts: pd.DataFrame,
    outfile: Path,
    title: str,
):
    """Save a diagnostic raw/aligned/shift figure."""
    import matplotlib.pyplot as plt

    raw_values = raw_image.to_numpy(dtype=float)
    finite = raw_values[np.isfinite(raw_values)]
    vmin, vmax = np.nanpercentile(finite, [2, 98])

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.subplots_adjust(hspace=0.18, top=0.90)

    for ax, image, label in [
        (axes[0], raw_image, "Raw binned amplitude"),
        (axes[1], aligned_image, "Height-aligned amplitude"),
    ]:
        mesh = ax.pcolormesh(
            mdates.date2num(image.columns.to_pydatetime()),
            image.index.to_numpy(dtype=float),
            image.to_numpy(dtype=float),
            shading="nearest",
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylabel("Virtual height, km")
        ax.set_title(label)

    axes[2].plot(
        shifts["datetime"],
        shifts["shift_to_reference_km"],
        marker="o",
        ms=3,
        lw=1,
        label="Vertical shift",
    )
    axes[2].set_ylabel("Shift, km")
    axes[2].set_xlabel("Time, UT")
    axes[2].grid(True, alpha=0.3)

    day_start = pd.to_datetime(shifts["datetime"]).min().normalize()
    day_end = day_start + pd.Timedelta(days=1)
    for ax in axes:
        ax.set_xlim(day_start, day_end)
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    cbar = fig.colorbar(mesh, ax=axes[:2], pad=0.02)
    cbar.set_label("Amplitude, dB")
    fig.suptitle(title)
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amplitude/Doppler image-correlation demo for a GRM file."
    )
    parser.add_argument("--grm", type=Path, default=DEFAULT_GRM)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--grm-format", default="MMM", choices=["RSF", "SBF", "MMM"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--freq-min-mhz", type=float, default=1.5)
    parser.add_argument("--freq-max-mhz", type=float, default=3.0)
    parser.add_argument("--time-bin", default="15min")
    parser.add_argument("--height-bin-km", type=float, default=5.0)
    parser.add_argument("--min-height-km", type=float, default=80.0)
    parser.add_argument("--max-height-km", type=float, default=180.0)
    parser.add_argument("--max-shift-km", type=float, default=40.0)
    parser.add_argument("--min-amplitude-db", type=float, default=60.0)
    parser.add_argument("--max-abs-doppler-hz", type=float, default=0.5)
    parser.add_argument("--strict-o-mode", action="store_true")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())
    args.outdir.mkdir(parents=True, exist_ok=True)

    grm_df = read_grm_dataframe(args.grm, fmt=args.grm_format, n_workers=args.workers)
    print(f"GRM dataframe shape: {grm_df.shape}")
    print(f"GRM dataframe columns: {list(grm_df.columns)}")

    raw_image, pol_label = build_height_time_image(
        grm_df,
        freq_min_mhz=args.freq_min_mhz,
        freq_max_mhz=args.freq_max_mhz,
        time_bin=args.time_bin,
        height_bin_km=args.height_bin_km,
        min_height_km=args.min_height_km,
        max_height_km=args.max_height_km,
        min_amplitude_db=args.min_amplitude_db,
        max_abs_doppler_hz=args.max_abs_doppler_hz,
        strict_o_mode=args.strict_o_mode,
    )
    shifts, aligned_image = correlate_height_time_image(
        raw_image,
        height_step_km=args.height_bin_km,
        max_shift_km=args.max_shift_km,
    )

    csv_path = args.outdir / "WP937_20010629_es_vertical_shifts.csv"
    fig_path = args.outdir / "WP937_20010629_es_image_correlation_demo.png"
    shifts.to_csv(csv_path, index=False)

    title = (
        f"WP937 {pol_label} Es image correlation, "
        f"{args.freq_min_mhz:g}-{args.freq_max_mhz:g} MHz\n"
        f"amplitude > {args.min_amplitude_db:g} dB, "
        f"|Doppler| <= {args.max_abs_doppler_hz:g} Hz, "
        f"{args.min_height_km:g}-{args.max_height_km:g} km, "
        f"max shift {args.max_shift_km:g} km"
    )
    plot_correlation_demo(raw_image, aligned_image, shifts, fig_path, title)

    valid = shifts.dropna(subset=["shift_to_reference_km", "correlation"])
    print(f"Raw image shape (height x time): {raw_image.shape}")
    print(f"Saved shifts CSV: {csv_path}")
    print(f"Saved diagnostic figure: {fig_path}")
    if not valid.empty:
        print(
            "Shift summary km: "
            f"min={valid['shift_to_reference_km'].min():.1f}, "
            f"median={valid['shift_to_reference_km'].median():.1f}, "
            f"max={valid['shift_to_reference_km'].max():.1f}"
        )
        print(
            "Correlation summary: "
            f"min={valid['correlation'].min():.2f}, "
            f"median={valid['correlation'].median():.2f}, "
            f"max={valid['correlation'].max():.2f}"
        )
        print(valid.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
