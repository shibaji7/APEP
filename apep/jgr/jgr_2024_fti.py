"""JGR-style VIPIR multi-band FTI during the 08 Apr 2024 eclipse."""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import datetime as dt
import math
import os
from typing import Dict, Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pynasonde.vipir.ngi.source import DataSource

from apep.jgr.style import apply_jgr_style, apply_jgr_panel_label


MODE = "O"
RANGE_LIMITS = (50.0, 500.0)
DATE_LIM = (dt.datetime(2024, 4, 8, 16), dt.datetime(2024, 4, 8, 22))
CHUNK_FILES = 30  # ionograms held in memory at once
EOF_FILE = Path(__file__).resolve().parents[2] / "data/2024/ts_75.5W_37.8N.csv"

BANDS = [
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 4.0),
    (4.0, 6.0),
    (6.0, 8.0),
    (8.0, 12.0),
]


def eclipse_window(times: Iterable[dt.datetime], obscuration: np.ndarray, threshold: float = 0.05) -> Dict[str, dt.datetime]:
    times = np.asarray(list(times), dtype=object)
    flipped = 1.0 - np.asarray(obscuration, dtype=float)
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


def load_eof_obscuration(path: Path = EOF_FILE) -> pd.DataFrame:
    """Load the headerless EOF time series as remaining solar fraction."""
    if not path.exists():
        raise FileNotFoundError(f"EOF time series not found: {path}")

    eof = pd.read_csv(path, header=None, names=["datetime", "eof"])
    eof["datetime"] = pd.to_datetime(
        eof["datetime"].astype(str), format="%Y%m%dT%H%M%S", errors="coerce"
    )
    eof["eof"] = pd.to_numeric(eof["eof"], errors="coerce")
    eof = eof.dropna(subset=["datetime", "eof"])
    return eof.sort_values("datetime").drop_duplicates("datetime")


def compute_eclipse_obscuration(times, lat=None, lon=None, eof: pd.DataFrame | None = None):
    """Interpolate EOF remaining-solar-fraction values onto plot times."""
    eof = load_eof_obscuration() if eof is None else eof
    source_time = eof["datetime"].astype("int64").to_numpy()
    source_value = eof["eof"].to_numpy(dtype=float)
    target_time = pd.to_datetime(times).astype("int64").to_numpy()
    values = np.full(target_time.shape, np.nan, dtype=float)
    inside = (target_time >= source_time[0]) & (target_time <= source_time[-1])
    values[inside] = np.interp(
        target_time[inside], source_time, source_value
    )
    return values


def load_band_cubes(folder: str, bands: list[tuple[float, float]]):
    """Band-mean O-mode power vs range for every ionogram in DATE_LIM.

    Files are read straight from ``folder`` (no local copy) and loaded in
    chunks of CHUNK_FILES so only a small number of ionograms are in RAM.
    """
    file_names = []
    for path in sorted(Path(folder).glob("*.ngi.bz2")):
        try:
            timestamp = dt.datetime.strptime(
                path.name.split("_")[1].split(".")[0], "%Y%j%H%M%S"
            )
        except (IndexError, ValueError):
            continue
        if DATE_LIM[0] <= timestamp <= DATE_LIM[1]:
            file_names.append(path.name)
    print(f"{len(file_names)} ionograms between {DATE_LIM[0]:%H:%M} and {DATE_LIM[1]:%H:%M} UT")

    band_data = {band: {"times": [], "values": []} for band in bands}
    range_axis = None
    rng_min, rng_max = RANGE_LIMITS
    n_loaded = 0

    for i0 in range(0, len(file_names), CHUNK_FILES):
        chunk = file_names[i0:i0 + CHUNK_FILES]
        source = DataSource(source_folder=folder, file_names=chunk)
        source.load_data_sets(0, -1, n_jobs=8)

        for dataset in source.datasets:
            time = dt.datetime(
                dataset.year,
                dataset.month,
                dataset.day,
                dataset.hour,
                dataset.minute,
                dataset.second,
            )
            if not (DATE_LIM[0] <= time <= DATE_LIM[1]):
                continue

            freq_axis = np.asarray(dataset.Frequency, dtype=float) / 1e3
            rng_axis = np.asarray(dataset.Range, dtype=float)
            rng_mask = (rng_axis >= rng_min) & (rng_axis <= rng_max)
            if not np.any(rng_mask):
                continue

            if range_axis is None:
                range_axis = rng_axis[rng_mask]
            elif range_axis.shape[0] != np.sum(rng_mask):
                continue

            power_cube = getattr(dataset, f"{MODE}_mode_power", None)
            if power_cube is None or power_cube.shape[1] != rng_axis.size:
                continue

            n_loaded += 1
            for band in bands:
                f_min, f_max = band
                freq_mask = (freq_axis >= f_min) & (freq_axis < f_max)
                if not np.any(freq_mask):
                    continue
                band_power = power_cube[freq_mask][:, rng_mask]
                band_data[band]["times"].append(time)
                band_data[band]["values"].append(np.nanmean(band_power, axis=0))
        del source  # release this chunk's ionograms before loading the next
    print(f"Loaded {n_loaded}/{len(file_names)} ionograms")

    band_grids = {}
    for band, payload in band_data.items():
        if not payload["times"]:
            band_grids[band] = None
            continue
        order = np.argsort(payload["times"])
        band_grids[band] = {
            "times": np.array(payload["times"], dtype="datetime64[ns]")[order],
            "matrix": np.array(payload["values"], dtype=float)[order],
        }
    return range_axis, band_grids


def mask_time_gaps(times, matrix, max_gap=pd.Timedelta(seconds=90), step=pd.Timedelta(minutes=1)):
    """Insert NaN columns next to missing ionograms so gaps are drawn blank."""
    times = pd.DatetimeIndex(times)
    out_t, out_m = [times[0]], [matrix[0]]
    for k in range(1, len(times)):
        if times[k] - times[k - 1] > max_gap:
            nan_row = np.full(matrix.shape[1], np.nan)
            out_t += [times[k - 1] + step, times[k] - step]
            out_m += [nan_row, nan_row]
        out_t.append(times[k])
        out_m.append(matrix[k])
    return pd.DatetimeIndex(out_t), np.array(out_m)


def plot_multi_band_fti_jgr(folder, bands, date, station, fig_file):
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)

    range_axis, band_grids = load_band_cubes(folder, bands)
    if range_axis is None or not any(grid is not None for grid in band_grids.values()):
        print(f"No usable FTI data found in {folder}")
        return

    all_times = sorted({
        pd.Timestamp(t).to_pydatetime()
        for grid in band_grids.values() if grid is not None
        for t in grid["times"]
    })
    eof = load_eof_obscuration()
    Of = compute_eclipse_obscuration(all_times, eof=eof)
    obscuration = 1.0 - np.asarray(Of, dtype=float)
    one_minus_obscuration = np.asarray(Of, dtype=float)
    marks = eclipse_window(all_times, Of, threshold=0.05)

    finite_values = []
    for grid in band_grids.values():
        if grid is not None:
            finite_values.append(grid["matrix"][np.isfinite(grid["matrix"])])
    finite_values = np.concatenate([v for v in finite_values if v.size])
    vmin, vmax = np.nanpercentile(finite_values, [2, 98])

    ncols = 2
    nrows = math.ceil(len(bands) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.08, 6.0),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    im = None
    for i, (fmin, fmax) in enumerate(bands):
        ax = axes_flat[i]
        grid = band_grids.get((fmin, fmax))
        if grid is None:
            ax.set_visible(False)
            continue

        times, matrix = mask_time_gaps(pd.to_datetime(grid["times"]), grid["matrix"].astype(float))
        t_mesh, r_mesh = np.meshgrid(mdates.date2num(times), range_axis, indexing="ij")

        im = ax.pcolormesh(
            t_mesh,
            r_mesh,
            matrix,
            shading="auto",
            cmap="Spectral_r",
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )

        for key, style in {"start": "--", "peak": "-", "end": "--"}.items():
            if marks.get(key):
                ax.axvline(marks[key], color="k", linestyle=style, lw=0.8, alpha=0.68)

        if i == 0:
            peak_obsc = np.nanmax(obscuration)
            ax.text(
                0.98,
                0.92,
                rf"$\mathcal{{O}}^p$={peak_obsc:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.4),
            )

        tax = ax.twinx()
        tax.plot(
            all_times,
            one_minus_obscuration,
            color="0.18",
            linestyle="-",
            linewidth=1.0,
            alpha=0.82,
        )
        tax.set_ylim(0.0, 1.0)
        tax.tick_params(right=False, labelright=False, length=0)
        tax.spines["right"].set_visible(False)

        ax.set_xlim(DATE_LIM)
        ax.set_ylim(RANGE_LIMITS)
        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.text(
            0.02,
            0.94,
            f"({chr(65+i)}) {fmin:.0f}-{fmax:.0f} MHz",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.62, pad=1.0),
        )

    for j in range(len(bands), len(axes_flat)):
        axes_flat[j].set_visible(False)

    for ax in axes_flat:
        if not ax.get_visible():
            continue
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Virtual height (km)")
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Time (UT)")
        else:
            ax.tick_params(labelbottom=False)

    fig.suptitle(f"VIPIR O-mode FTI, {station} ({date:%d %b %Y})", fontsize=11, fontweight="bold", y=0.98)
    cax = fig.add_axes([0.92, 0.16, 0.018, 0.70])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("O-mode power (dB)")
    cb.ax.tick_params(labelsize=9)
    fig.subplots_adjust(left=0.09, right=0.90, bottom=0.09, top=0.93, hspace=0.20, wspace=0.12)

    fig_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_file, dpi=300, bbox_inches="tight")
    print(f"Saved: {fig_file}")
    plt.close(fig)


def create_figure_fti_2024(output_dir="manuscript_figures/jgr"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    data_root = Path(os.environ.get("VIPIR_SPEED_DEMON_ROOT", 
                      "/media/chakras4/Crucial X9/Solar_Eclipse_2024/public/WI937/individual/"))
    station = "WI937"

    date, doy = dt.datetime(2024, 4, 8), "099"
    src = data_root / "2024" / doy / "ionogram"
    if not src.exists():
        print(f"Source not found: {src}")
        return

    plot_multi_band_fti_jgr(
        folder=str(src),
        bands=BANDS,
        date=date,
        station=station,
        fig_file=Path(output_dir) / "Figure06.png",
    )


if __name__ == "__main__":
    create_figure_fti_2024()
