#!/usr/bin/env python
"""Make radar-style Es panels from a digisonde GRM file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from loguru import logger


DEFAULT_GRM = Path("/media/chakras4/Ionosonde/July-05-1999/WP937_19990705(186).GRM")
DEFAULT_OUTFIG = Path(__file__).with_name("WP937_19990705_qp_echo_style_digisonde.png")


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


def build_es_grids(
    grm_df: pd.DataFrame,
    freq_min_mhz: float,
    freq_max_mhz: float,
    start_hhmm: str,
    end_hhmm: str,
    min_height_km: float,
    max_height_km: float,
    time_bin: str,
    height_bin_km: float,
    min_amplitude_db: float,
    max_abs_doppler_hz: float,
    strict_o_mode: bool,
):
    """Create amplitude and masked Doppler grids for a QP-style Es panel."""
    df = grm_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    for column in ["frequency_mhz", "range_km", "amplitude_dB"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if "doppler_hz" in df.columns:
        df["doppler_hz"] = pd.to_numeric(df["doppler_hz"], errors="coerce")
    else:
        raise KeyError("GRM dataframe is missing required column: doppler_hz")

    df, pol_label = select_o_mode_or_fallback(df, strict_o_mode)
    day_start = df["datetime"].min().normalize()
    start_time = parse_day_time(day_start, start_hhmm)
    end_time = parse_day_time(day_start, end_hhmm)
    if end_time <= start_time:
        end_time += pd.Timedelta(days=1)

    df = df[
        (df["datetime"] >= start_time)
        & (df["datetime"] <= end_time)
        & (df["frequency_mhz"] >= freq_min_mhz)
        & (df["frequency_mhz"] < freq_max_mhz)
        & (df["range_km"] >= min_height_km)
        & (df["range_km"] <= max_height_km)
    ].copy()
    if df.empty:
        raise ValueError("No rows remain after time/frequency/height filtering.")

    df["time_bin"] = df["datetime"].dt.floor(time_bin)
    df["range_bin_km"] = (
        (df["range_km"] / height_bin_km).round() * height_bin_km
    ).astype(float)

    amp = (
        df.groupby(["range_bin_km", "time_bin"], observed=True)["amplitude_dB"]
        .median()
        .unstack("time_bin")
        .sort_index()
        .sort_index(axis=1)
    )

    strong = df[
        (df["amplitude_dB"] > min_amplitude_db)
        & (df["doppler_hz"].abs() <= max_abs_doppler_hz)
    ]
    dop = (
        strong.groupby(["range_bin_km", "time_bin"], observed=True)["doppler_hz"]
        .median()
        .unstack("time_bin")
        .reindex(index=amp.index, columns=amp.columns)
    )

    return amp, dop, pol_label, start_time, end_time


def interpolate_grid_for_display(grid: pd.DataFrame, height_step_km: float) -> pd.DataFrame:
    """Interpolate height axis for display only; time cadence is unchanged."""
    if grid.empty:
        return grid
    new_heights = np.arange(grid.index.min(), grid.index.max() + height_step_km, height_step_km)
    return grid.reindex(grid.index.union(new_heights)).sort_index().interpolate(
        method="index", limit_direction="both"
    ).reindex(new_heights)


def plot_qp_style_panels(
    amp: pd.DataFrame,
    dop: pd.DataFrame,
    outfile: Path,
    title: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    display_height_step_km: float | None,
):
    """Save amplitude, masked Doppler, and high-amplitude mask panels."""
    import matplotlib.pyplot as plt

    amp_plot = amp
    dop_plot = dop
    if display_height_step_km is not None:
        amp_plot = interpolate_grid_for_display(amp_plot, display_height_step_km)
        dop_plot = interpolate_grid_for_display(dop_plot, display_height_step_km)

    mask_plot = amp_plot.where(np.isfinite(dop_plot))
    amp_values = amp_plot.to_numpy(dtype=float)
    amp_finite = amp_values[np.isfinite(amp_values)]
    amp_vmin, amp_vmax = np.nanpercentile(amp_finite, [5, 98])
    amp_vmin, amp_vmax = 20, 90

    dop_values = dop_plot.to_numpy(dtype=float)
    dop_finite = dop_values[np.isfinite(dop_values)]
    dop_abs = max(0.1, np.nanpercentile(np.abs(dop_finite), 98)) if len(dop_finite) else 0.5

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.14, top=0.88, right=0.86)

    time_nums = mdates.date2num(amp_plot.columns.to_pydatetime())
    heights = amp_plot.index.to_numpy(dtype=float)

    panels = [
        (amp_plot, "Median amplitude", "jet", amp_vmin, amp_vmax, "Amplitude, dB"),
        (dop_plot, "Doppler where amplitude is strong", "RdBu_r", -dop_abs, dop_abs, "Doppler, Hz"),
        (mask_plot, "Strong-return amplitude mask", "jet", amp_vmin, amp_vmax, "Amplitude, dB"),
    ]
    meshes = []
    for ax, (grid, panel_title, cmap, vmin, vmax, cbar_label) in zip(axes, panels):
        mesh = ax.pcolormesh(
            time_nums,
            heights,
            grid.to_numpy(dtype=float),
            shading="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_ylabel("Virtual height, km")
        ax.set_title(panel_title, fontsize=11)
        ax.set_xlim(start_time, end_time)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        meshes.append((mesh, cbar_label))

    axes[-1].set_xlabel("Universal Time (HH:MM)")
    for ax, (mesh, label) in zip(axes, meshes):
        cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
        cbar.set_label(label)

    fig.suptitle(title)
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate VHF-radar-style Es panels from a digisonde GRM file."
    )
    parser.add_argument("--grm", type=Path, default=DEFAULT_GRM)
    parser.add_argument("--outfig", type=Path, default=DEFAULT_OUTFIG)
    parser.add_argument("--grm-format", default="MMM", choices=["RSF", "SBF", "MMM"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--freq-min-mhz", type=float, default=1.5)
    parser.add_argument("--freq-max-mhz", type=float, default=3.0)
    parser.add_argument("--start-hhmm", default="02:43")
    parser.add_argument("--end-hhmm", default="07:41")
    parser.add_argument("--min-height-km", type=float, default=85.0)
    parser.add_argument("--max-height-km", type=float, default=130.0)
    parser.add_argument("--time-bin", default="5min")
    parser.add_argument("--height-bin-km", type=float, default=2.5)
    parser.add_argument("--display-height-step-km", type=float, default=1.0)
    parser.add_argument("--min-amplitude-db", type=float, default=60.0)
    parser.add_argument("--max-abs-doppler-hz", type=float, default=0.5)
    parser.add_argument("--strict-o-mode", action="store_true")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    grm_df = read_grm_dataframe(args.grm, fmt=args.grm_format, n_workers=args.workers)
    print(f"GRM dataframe shape: {grm_df.shape}")
    print(f"GRM dataframe columns: {list(grm_df.columns)}")

    amp, dop, pol_label, start_time, end_time = build_es_grids(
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

    title = (
        f"WP937 Digisonde {pol_label} Es structure -- {start_time:%Y-%m-%d}\n"
        f"{args.freq_min_mhz:g}-{args.freq_max_mhz:g} MHz, "
        f"{args.min_height_km:g}-{args.max_height_km:g} km, "
        f"{args.start_hhmm}-{args.end_hhmm} UT, "
        f"{args.time_bin} bins"
    )
    plot_qp_style_panels(
        amp,
        dop,
        args.outfig,
        title,
        start_time,
        end_time,
        display_height_step_km=args.display_height_step_km,
    )

    print(f"Amplitude grid shape (height x time): {amp.shape}")
    print(f"Masked Doppler finite cells: {int(np.isfinite(dop.to_numpy()).sum())}")
    print(f"Saved figure: {args.outfig}")


if __name__ == "__main__":
    main()
