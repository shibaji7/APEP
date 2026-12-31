#!/usr/bin/env python
"""Read WP937 SAO XML and GRM files for the July 1999 events."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from loguru import logger


EVENTS = (
    {
        "date": "19990705",
        "base_dir": Path("/media/chakras4/Ionosonde/July-05-1999"),
        "sao_xml": None, #Path("WP937_19990705(186)_SAO.XML"),
        "grm": Path("WP937_19990705(186).GRM"),
        "grm_xlim": (dt.datetime(1999, 7, 5, 2, 43), dt.datetime(1999, 7, 5, 7, 41)),
    },
    {
        "date": "19990717",
        "base_dir": Path("/media/chakras4/Ionosonde/July-17-1999"),
        "sao_xml": None,
        "grm": Path("WP937_19990717(198).GRM"),
        "grm_xlim": (dt.datetime(1999, 7, 17, 3, 4), dt.datetime(1999, 7, 17, 5, 1)),
    },
    {
        "date": "20010629",
        "base_dir": Path("/media/chakras4/Ionosonde/June-29-2001"),
        "sao_xml": None,
        "grm": Path("WP937_20010629(180).GRM"),
        "grm_xlim": (dt.datetime(2001, 6, 29, 0, 0), dt.datetime(2001, 6, 30, 0, 0)),
    },
)


def _event_paths(event: dict[str, object]) -> dict[str, Path | None]:
    """Build date-specific input and output paths for one event."""
    date = str(event["date"])
    base_dir = Path(event["base_dir"])
    output_dir = Path(__file__).parent
    sao_xml = event["sao_xml"]
    return {
        "sao_xml": base_dir / sao_xml if sao_xml is not None else None,
        "grm": base_dir / Path(event["grm"]),
        "grm_xlim": event["grm_xlim"],
        "plot": output_dir / f"WP937_{date}_foEs_hEs.png",
        "grm_csv": output_dir / f"WP937_{date}_grm.csv",
        "grm_power_plot": output_dir / f"WP937_{date}_grm_d256_compatible_power_bins.png",
        "grm_doppler_plot": output_dir / f"WP937_{date}_grm_o_mode_doppler_bins.png",
    }


def parse_sao_datetime(value):
    """Convert SAO XML datetime values to pandas timestamps."""
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return pd.Timestamp(value)

    text = str(value).strip()
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.notna(parsed):
        return parsed

    # XML examples can look like "2001-06-29 -180 00:00:05.000".
    match = re.match(
        r"(?P<date>\d{4}-\d{2}-\d{2})\s+-?\d{3}\s+"
        r"(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
        text,
    )
    if match:
        return pd.to_datetime(
            f"{match.group('date')} {match.group('time')}", errors="coerce"
        )

    return pd.NaT


def read_sao_scaled(sao_xml: Path) -> pd.DataFrame:
    """Read SAO XML scaled parameters and normalize Es column names."""
    from pynasonde.digisonde.parsers.sao import SaoExtractor

    df = SaoExtractor.extract_SAO(
        str(sao_xml),
        extract_time_from_name=True,
        extract_stn_from_name=True,
        func_name="scaled",
    )

    df = df.rename(columns={"h`Es": "hEs"})
    for column in ["datetime", "foEs", "hEs"]:
        if column not in df.columns:
            raise KeyError(f"SAO scaled dataframe is missing required column: {column}")

    df["datetime"] = df["datetime"].map(parse_sao_datetime)
    df["foEs"] = pd.to_numeric(df["foEs"], errors="coerce")
    df["hEs"] = pd.to_numeric(df["hEs"], errors="coerce")
    return df.sort_values("datetime").reset_index(drop=True)


def plot_es_parameters(df: pd.DataFrame, outfile: Path) -> Path:
    """Plot foEs and h'Es from the SAO scaled dataframe."""
    from pynasonde.digisonde.digi_plots import SaoSummaryPlots
    from pynasonde.digisonde.digi_utils import setsize

    day_start = df["datetime"].min().normalize()
    day_end = day_start + pd.Timedelta(days=1)

    setsize(14)
    plot = SaoSummaryPlots(
        figsize=(8, 4),
        fig_title=f"WP937 / Es scaled parameters on {day_start.strftime('%Y-%m-%d')}",
        draw_local_time=False,
        font_size=14,
    )
    plot.plot_TS(
        df,
        left_yparams=["foEs"],
        right_yparams=["hEs"],
        ylabels=["foEs, MHz", "h'Es, km"],
        left_ylim=[0, max(8, df["foEs"].max() + 1)],
        right_ylim=[80, max(160, df["hEs"].max() + 10)],
        major_locator=mdates.HourLocator(interval=12),
        minor_locator=mdates.HourLocator(interval=3),
        xlim=[day_start, day_end],
        ms=4,
        title="SAO XML",
    )
    plot.save(str(outfile))
    plot.close()
    return outfile


def read_grm_dataframe(grm_file: Path, fmt: str = "MMM", n_workers: int = 1) -> pd.DataFrame:
    """Read a GIRO GRM archive into one concatenated pynasonde dataframe."""
    from pynasonde.digisonde.parsers.grm import GrmSplitter

    splitter = GrmSplitter(grm_file, fmt=fmt)
    return splitter.load_dataframes(n_workers=n_workers)


def write_grm_csv(df: pd.DataFrame, outfile: Path, event_date: str) -> Path:
    """Write GRM rows with human-readable metadata comments before the header."""
    metadata = [
        "# WP937 GRM parsed data",
        f"# event_date: {event_date}",
        "# datetime: Sounding timestamp in UTC",
        "# frequency_mhz: Sounding frequency in MHz",
        "# range_km: Virtual range/height bin in km",
        "# amplitude_dB: Echo amplitude in dB",
        "# channel: GRM receiver channel identifier",
        "# polarization: Echo polarization label (O, X, D256, or D128)",
        "# doppler_channel: Doppler-bin/channel identifier",
        "# doppler_hz: Doppler shift in Hz",
        "# mpa_dB: GRM MPA measurement value in dB",
        "# block: Original GRM data block index",
    ]
    with outfile.open("w", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(metadata) + "\n")
        df.to_csv(handle, index=False)
    return outfile


def _grid_edges(centers):
    """Return pcolormesh cell edges from sorted cell centers."""
    import numpy as np

    centers = np.asarray(centers, dtype=float)
    if len(centers) == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])

    midpoints = (centers[1:] + centers[:-1]) / 2
    first = centers[0] - (midpoints[0] - centers[0])
    last = centers[-1] + (centers[-1] - midpoints[-1])
    return np.concatenate([[first], midpoints, [last]])


def _select_o_mode_or_fallback(df: pd.DataFrame, strict_o_mode: bool):
    """Select O-mode rows when present, otherwise fall back to D256-compatible rows."""
    if "polarization" not in df.columns:
        if strict_o_mode:
            raise ValueError("GRM dataframe has no polarization column.")
        return df, "all polarizations"

    polarizations = set(df["polarization"].dropna().astype(str).unique())
    if "O" in polarizations:
        return df[df["polarization"].astype(str) == "O"], "O-mode"

    d256_labels = {"D256", "D128"}
    if d256_labels & polarizations:
        if strict_o_mode:
            raise ValueError(
                "No explicit O-mode rows were found. Available polarizations: "
                f"{sorted(polarizations)}"
            )
        return df[df["polarization"].astype(str).isin(d256_labels)], "D256-compatible"

    if strict_o_mode:
        raise ValueError(
            "No explicit O-mode rows were found. Available polarizations: "
            f"{sorted(polarizations)}"
        )
    return df, "all polarizations"


def plot_grm_o_mode_power_bins(
    grm_df: pd.DataFrame,
    outfile: Path,
    datetime_limits: tuple[dt.datetime, dt.datetime] | None = None,
    time_bin: str = "15min",
    height_bin_km: float = 10.0,
    strict_o_mode: bool = False,
    frequency_bins: tuple[tuple[float, float], ...] = (
        (1.5, 3.5),
        (3.0, 5.0),
    ),
) -> Path:
    """Plot GRM amplitude in frequency bands on a 2x2 pcolormesh."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import colormaps
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from pynasonde.digisonde.digi_utils import setsize

    setsize(14)

    required = {"datetime", "frequency_mhz", "range_km", "amplitude_dB"}
    missing = required.difference(grm_df.columns)
    if missing:
        raise KeyError(f"GRM dataframe is missing required columns: {sorted(missing)}")

    df = grm_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])

    df, pol_label = _select_o_mode_or_fallback(df, strict_o_mode)

    df["time_bin"] = df["datetime"].dt.floor(time_bin)
    df["range_bin_km"] = (
        (df["range_km"] / height_bin_km).round() * height_bin_km
    ).astype(float)
    if datetime_limits is None:
        day_start = df["datetime"].min().normalize()
        day_end = day_start + pd.Timedelta(days=1)
    else:
        day_start, day_end = map(pd.Timestamp, datetime_limits)

    grids = []
    values_for_scale = []
    for fmin, fmax in frequency_bins:
        band = df[(df["frequency_mhz"] >= fmin) & (df["frequency_mhz"] < fmax)]
        if band.empty:
            grids.append(None)
            continue

        grid = (
            band.groupby(["time_bin", "range_bin_km"], observed=True)["amplitude_dB"]
            .median()
            .unstack("range_bin_km")
            .sort_index()
            .sort_index(axis=1)
        )
        grids.append(grid)
        values_for_scale.append(grid.to_numpy().ravel())

    if not values_for_scale:
        raise ValueError("No GRM rows found inside the requested frequency bins.")

    all_values = np.concatenate(values_for_scale)
    all_values = all_values[np.isfinite(all_values)]
    # vmin, vmax = np.nanpercentile(all_values, [2, 98])
    vmin, vmax = 20, 90

    cmap = colormaps["jet"].copy()
    cmap.set_bad("0.88")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.97, hspace=0.22)
    axes = np.atleast_1d(axes)
    time_ticks = np.linspace(
        mdates.date2num(day_start), mdates.date2num(day_end), 12
    )
    mesh = None
    for ax, (fmin, fmax), grid in zip(axes.flat, frequency_bins, grids):
        ax.set_title(f"{fmin:g}-{fmax:g} MHz")
        if grid is None or grid.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        time_edges = _grid_edges(mdates.date2num(grid.index.to_pydatetime()))
        range_edges = _grid_edges(grid.columns.to_numpy(dtype=float))
        mesh = ax.pcolormesh(
            time_edges,
            range_edges,
            grid.to_numpy().T,
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="none",
            linewidth=0,
            antialiased=False,
        )
        ax.xaxis_date()
        ax.set_xlim(day_start, day_end)
        ax.set_xticks(time_ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for index, ax in enumerate(axes.flat):
        ax.set_ylim(90, 150)
        if index == len(axes.flat) - 1:
            ax.set_xlabel("Time, UT")
    axes.flat[0].set_ylabel("Virtual height, km")
    fig.text(
        0.9, 1.05, day_start.strftime("%Y-%m-%d"),
        ha="right", va="top", fontsize=18,
    )

    if mesh is not None:
        cax = inset_axes(
            axes[1], width="3%", height="90%", loc="center left",
            bbox_to_anchor=(1.02, 0, 1, 1),
            bbox_transform=axes[1].transAxes, borderpad=0,
        )
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label("Amplitude, dB")

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return outfile


def plot_grm_o_mode_doppler_bins(
    grm_df: pd.DataFrame,
    outfile: Path,
    datetime_limits: tuple[dt.datetime, dt.datetime] | None = None,
    time_bin: str = "15min",
    height_bin_km: float = 10.0,
    min_amplitude_db: float = 60.0,
    max_abs_doppler_hz: float = 0.5,
    strict_o_mode: bool = False,
    frequency_bins: tuple[tuple[float, float], ...] = (
        (1.5, 3.0),
        (3.0, 5.0),
    ),
) -> Path:
    """Plot GRM Doppler shift in frequency bands on a 2x2 pcolormesh."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import colormaps
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    required = {"datetime", "frequency_mhz", "range_km", "amplitude_dB", "doppler_hz"}
    missing = required.difference(grm_df.columns)
    if missing:
        raise KeyError(f"GRM dataframe is missing required columns: {sorted(missing)}")

    df = grm_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["amplitude_dB"] = pd.to_numeric(df["amplitude_dB"], errors="coerce")
    df["doppler_hz"] = pd.to_numeric(df["doppler_hz"], errors="coerce")
    df, pol_label = _select_o_mode_or_fallback(df, strict_o_mode)
    df = df[df["amplitude_dB"] > min_amplitude_db]
    df = df[df["doppler_hz"].abs() <= max_abs_doppler_hz]
    if df.empty:
        raise ValueError(
            f"No {pol_label} GRM rows found with amplitude_dB > {min_amplitude_db:g} "
            f"and |doppler_hz| <= {max_abs_doppler_hz:g}."
        )

    df["time_bin"] = df["datetime"].dt.floor(time_bin)
    df["range_bin_km"] = (
        (df["range_km"] / height_bin_km).round() * height_bin_km
    ).astype(float)
    if datetime_limits is None:
        day_start = df["datetime"].min().normalize()
        day_end = day_start + pd.Timedelta(days=1)
    else:
        day_start, day_end = map(pd.Timestamp, datetime_limits)

    grids = []
    values_for_scale = []
    for fmin, fmax in frequency_bins:
        band = df[(df["frequency_mhz"] >= fmin) & (df["frequency_mhz"] < fmax)]
        if band.empty:
            grids.append(None)
            continue

        grid = (
            band.groupby(["time_bin", "range_bin_km"], observed=True)["doppler_hz"]
            .median()
            .unstack("range_bin_km")
            .sort_index()
            .sort_index(axis=1)
        )
        grids.append(grid)
        values_for_scale.append(grid.to_numpy().ravel())

    if not values_for_scale:
        raise ValueError("No GRM rows found inside the requested frequency bins.")

    all_values = np.concatenate(values_for_scale)
    all_values = all_values[np.isfinite(all_values)]
    vmax = min(max_abs_doppler_hz, np.nanpercentile(np.abs(all_values), 98))
    vmax = max(vmax, 0.1)
    vmin = -vmax

    cmap = colormaps["RdBu_r"].copy()
    cmap.set_bad("0.88")

    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.97, hspace=0.22)
    axes = np.atleast_1d(axes)
    time_ticks = np.linspace(
        mdates.date2num(day_start), mdates.date2num(day_end), 12
    )
    mesh = None
    for ax, (fmin, fmax), grid in zip(axes.flat, frequency_bins, grids):
        ax.set_title(f"{fmin:g}-{fmax:g} MHz")
        if grid is None or grid.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        time_edges = _grid_edges(mdates.date2num(grid.index.to_pydatetime()))
        range_edges = _grid_edges(grid.columns.to_numpy(dtype=float))
        mesh = ax.pcolormesh(
            time_edges,
            range_edges,
            grid.to_numpy().T,
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="none",
            linewidth=0,
            antialiased=False,
        )
        ax.xaxis_date()
        ax.set_xlim(day_start, day_end)
        ax.set_xticks(time_ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    for index, ax in enumerate(axes.flat):
        ax.set_ylim(90, 130)
        if index == len(axes.flat) - 1:
            ax.set_xlabel("Time, UT")
    axes.flat[0].set_ylabel("Virtual height, km")
    fig.text(
        0.98, 0.98, day_start.strftime("%Y-%m-%d"),
        ha="right", va="top", fontsize=12,
    )

    if mesh is not None:
        cax = inset_axes(
            axes[1], width="3%", height="90%", loc="center left",
            bbox_to_anchor=(1.02, 0, 1, 1),
            bbox_transform=axes[1].transAxes, borderpad=0,
        )
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label("Doppler shift, Hz")

    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return outfile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read and plot both July 1999 WP937 SAO/GRM events."
    )
    parser.add_argument("--grm-time-bin", default="5min")
    parser.add_argument("--grm-height-bin-km", type=float, default=5.0)
    parser.add_argument("--doppler-min-amplitude-db", type=float, default=70.0)
    parser.add_argument("--doppler-max-abs-hz", type=float, default=0.5)
    parser.add_argument("--strict-o-mode", action="store_true")
    parser.add_argument("--grm-format", default="MMM", choices=["RSF", "SBF", "MMM"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stderr, level=args.log_level.upper())

    events = [(event["date"], _event_paths(event)) for event in EVENTS]

    for event_name, paths in events:
        print(f"\nProcessing WP937 event {event_name}")
        sao_xml = paths["sao_xml"]
        if sao_xml is not None and sao_xml.exists():
            sao_df = read_sao_scaled(sao_xml)
            print("SAO scaled dataframe:")
            print(sao_df[["datetime", "ursi_code", "foEs", "hEs"]].head())
            plot_path = plot_es_parameters(sao_df, paths["plot"])
            print(f"Saved Es parameter plot: {plot_path}")
        else:
            print("No SAO XML file; skipping Es parameter plot.")

        grm_file = paths["grm"]
        if not grm_file.exists():
            logger.warning(f"GRM file not found: {grm_file}")
            continue

        grm_df = read_grm_dataframe(grm_file, fmt=args.grm_format, n_workers=args.workers)
        print(f"GRM dataframe shape: {grm_df.shape}")
        print(f"GRM dataframe columns: {list(grm_df.columns)}")
        if not grm_df.empty:
            print(grm_df.head())
            write_grm_csv(grm_df, paths["grm_csv"], event_name)
            print(f"Saved GRM dataframe CSV: {paths['grm_csv']}")
            grm_power_path = plot_grm_o_mode_power_bins(
                grm_df,
                paths["grm_power_plot"],
                datetime_limits=paths["grm_xlim"],
                time_bin=args.grm_time_bin,
                height_bin_km=args.grm_height_bin_km,
                strict_o_mode=args.strict_o_mode,
            )
            print(f"Saved GRM power plot: {grm_power_path}")
            grm_doppler_path = plot_grm_o_mode_doppler_bins(
                grm_df,
                paths["grm_doppler_plot"],
                datetime_limits=paths["grm_xlim"],
                time_bin=args.grm_time_bin,
                height_bin_km=args.grm_height_bin_km,
                min_amplitude_db=args.doppler_min_amplitude_db,
                max_abs_doppler_hz=args.doppler_max_abs_hz,
                strict_o_mode=args.strict_o_mode,
            )
            print(f"Saved GRM Doppler plot: {grm_doppler_path}")



if __name__ == "__main__":
    main()
