"""
JGR-style WI937 VIPIR echo-location evolution during the 2024 eclipse.

Each panel is one VIPIR sounding between local eclipse start and end. Echoes
are plotted as XL versus YL and color coded by phase-path velocity V*.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pynasonde.digisonde.digi_utils import get_digisonde_info

import utils
from apep.jgr.style import apply_jgr_panel_label, apply_jgr_style


INPUT_DIR = Path("figures/2024/vipir/per_file")
OUTPUT_DIR = Path("manuscript_figures/jgr")

STATION = "WI937"
DATE = pd.Timestamp("2024-04-08")
MASK_DIR = "data/2024/mask/"
MAX_POINTS_PER_PANEL = 8_000
LAYERS_BY_TIME_OUTPUT = "FigureVIPIR_XL_YL_Vstar_3x3_EF1F2_time.png"

REGION_FILTERS = {
    "all": {
        "label": "All",
        "title": "1.5-14 MHz",
        "freq_mhz": (1.5, 14.0),
        "output": "FigureVIPIR_XL_YL_Vstar_9panel_All.png",
    },
    "e": {
        "label": "E-region",
        "title": "E-region, 1.5-3 MHz",
        "freq_mhz": (1.5, 3.0),
        "output": "FigureVIPIR_XL_YL_Vstar_9panel_ERegion.png",
    },
    "f1": {
        "label": "F1-region",
        "title": "F1-region, 3-6 MHz",
        "freq_mhz": (3.0, 6.0),
        "output": "FigureVIPIR_XL_YL_Vstar_9panel_F1Region.png",
    },
    "f2": {
        "label": "F2-region",
        "title": "F2-region, 6-14 MHz",
        "freq_mhz": (6.0, 14.0),
        "output": "FigureVIPIR_XL_YL_Vstar_9panel_F2Region.png",
    },
}


def eclipse_window(times, of, threshold=0.01):
    times = pd.to_datetime(times)
    obscuration = 1.0 - np.asarray(of, dtype=float)
    valid = np.isfinite(obscuration)
    if not np.any(valid):
        return None

    times = times[valid]
    obscuration = obscuration[valid]
    above = obscuration >= threshold
    if not np.any(above):
        return None

    start = times[np.argmax(above)]
    end = times[len(above) - np.argmax(above[::-1]) - 1]
    return pd.Timestamp(start), pd.Timestamp(end), times, obscuration


def parse_echo_time(path):
    match = re.search(r"apep2_(\d{4})(\d{3})_(\d{6})_echoes\.parquet$", path.name)
    if not match:
        return None
    year, doy, hhmmss = match.groups()
    day0 = pd.Timestamp(year=int(year), month=1, day=1)
    date = day0 + pd.Timedelta(days=int(doy) - 1)
    return pd.Timestamp(
        year=date.year,
        month=date.month,
        day=date.day,
        hour=int(hhmmss[0:2]),
        minute=int(hhmmss[2:4]),
        second=int(hhmmss[4:6]),
    )


def discover_echo_files(input_dir=INPUT_DIR):
    records = []
    for path in sorted(input_dir.glob("*_echoes.parquet")):
        time = parse_echo_time(path)
        if time is not None and time.date() == DATE.date():
            records.append((time, path))
    if not records:
        raise FileNotFoundError(f"No {DATE.date()} echo parquet files found in {input_dir}")
    return pd.DataFrame(records, columns=["time", "path"]).sort_values("time").reset_index(drop=True)


def mask_time_range(mask_dir=Path(MASK_DIR)):
    times = []
    for path in mask_dir.glob("*_150km_alleof.nc"):
        match = re.match(r"(\d{14})_", path.name)
        if match:
            times.append(pd.to_datetime(match.group(1), format="%Y%m%d%H%M%S"))
    if not times:
        return None
    return min(times), max(times)


def get_wi937_eclipse_interval(times):
    stn = get_digisonde_info(STATION)
    mask_times = pd.DatetimeIndex(pd.to_datetime(times))
    available = mask_time_range()
    if available is not None:
        mask_times = mask_times[(mask_times >= available[0]) & (mask_times <= available[1])]
    try:
        of = utils.get_eclipse_contours_pyEclipse(
            mask_times.to_pydatetime(),
            stn["LAT"],
            stn["LONG"],
            wl="193",
            file_ext="_150km_alleof.nc",
            data_folder=MASK_DIR,
        )
        window = eclipse_window(mask_times, of, threshold=0.01)
        if window is not None:
            return window
    except Exception as exc:
        print(f"Warning: eclipse-mask lookup failed for {STATION}: {exc}")

    fallback_start = pd.Timestamp("2024-04-08 17:00:00")
    fallback_end = pd.Timestamp("2024-04-08 21:00:00")
    obscuration = np.full(len(mask_times), np.nan)
    return fallback_start, fallback_end, mask_times, obscuration


def nearest_files(file_table, start, end, n=9):
    target_times = pd.to_datetime(np.linspace(start.value, end.value, n))
    selected = []
    used = set()
    for target in target_times:
        deltas = (file_table["time"] - target).abs()
        order = np.argsort(deltas.to_numpy())
        for idx in order:
            if idx not in used:
                used.add(idx)
                selected.append(file_table.iloc[idx])
                break
    return pd.DataFrame(selected).sort_values("time").reset_index(drop=True)


def load_panel_echoes(path, region_config):
    freq_min_khz = region_config["freq_mhz"][0] * 1000.0
    freq_max_khz = region_config["freq_mhz"][1] * 1000.0
    columns = [
        "time",
        "frequency_khz",
        "height_km",
        "velocity_mps",
        "xl_km",
        "yl_km",
        "snr_db",
        "mode",
        "filter_mask",
    ]
    df = pd.read_parquet(path, columns=columns)
    df["time"] = pd.to_datetime(df["time"])
    df = df[
        df["filter_mask"].astype(bool)
        & (df["mode"] == "O")
        & df["xl_km"].notna()
        & df["yl_km"].notna()
        & df["velocity_mps"].notna()
        & df["height_km"].between(90, 400)
        & df["frequency_khz"].between(freq_min_khz, freq_max_khz, inclusive="left")
        & df["snr_db"].ge(15)
    ].copy()
    if len(df) > MAX_POINTS_PER_PANEL:
        df = df.sample(MAX_POINTS_PER_PANEL, random_state=7).sort_values("time")
    return df


def interp_obscuration(times, obsc_times, obscuration):
    if np.all(~np.isfinite(obscuration)):
        return np.full(len(times), np.nan)
    x = pd.to_datetime(obsc_times).astype("int64").to_numpy(dtype=float)
    y = np.asarray(obscuration, dtype=float)
    valid = np.isfinite(y)
    return np.interp(pd.to_datetime(times).astype("int64").to_numpy(dtype=float), x[valid], y[valid])


def create_figure(region="all", output_dir=OUTPUT_DIR):
    region = region.lower()
    if region not in REGION_FILTERS:
        choices = ", ".join(REGION_FILTERS)
        raise ValueError(f"Unknown region {region!r}; choose one of: {choices}")
    region_config = REGION_FILTERS[region]

    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.8)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_table = discover_echo_files()
    start, end, obsc_times, obscuration = get_wi937_eclipse_interval(file_table["time"])
    selected = nearest_files(file_table, start, end, n=9)
    selected["obscuration"] = interp_obscuration(selected["time"], obsc_times, obscuration)

    panels = [load_panel_echoes(path, region_config) for path in selected["path"]]
    all_echoes = pd.concat(panels, ignore_index=True)
    if all_echoes.empty:
        raise RuntimeError("No echoes remain after filtering selected files")

    xy_lim = 50.0
    vlim = np.nanpercentile(np.abs(all_echoes["velocity_mps"]), 98)
    vlim = max(25.0, min(float(vlim), 180.0))

    fig, axes = plt.subplots(3, 3, figsize=(7.08, 6.45), sharex=True, sharey=True)
    axes = axes.ravel()
    sc = None
    labels = list("ABCDEFGHI")

    for i, (ax, (_, row), df) in enumerate(zip(axes, selected.iterrows(), panels)):
        if not df.empty:
            sc = ax.scatter(
                df["xl_km"],
                df["yl_km"],
                c=df["velocity_mps"],
                cmap="coolwarm_r",
                vmin=-vlim,
                vmax=vlim,
                s=4,
                alpha=0.65,
                linewidths=0,
                rasterized=True,
            )
        ax.axhline(0, color="0.35", lw=0.55, ls="--")
        ax.axvline(0, color="0.35", lw=0.55, ls="--")
        ax.set_xlim(-xy_lim, xy_lim)
        ax.set_ylim(-xy_lim, xy_lim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        ax.minorticks_on()
        apply_jgr_panel_label(ax, f"({labels[i]})", offset=(0.02, -0.08))

        title = row["time"].strftime("%H:%M UT")
        if np.isfinite(row["obscuration"]):
            title += rf", $\mathcal{{O}}_{{193}}$={row['obscuration']:.2f}"
        ax.set_title(title, fontsize=8, pad=2)

    for ax in axes[6:]:
        ax.set_xlabel("XL (east, km)")
    for ax in axes[::3]:
        ax.set_ylabel("YL (north, km)")

    if sc is not None:
        cax = fig.add_axes([0.915, 0.39, 0.018, 0.22])
        cbar = fig.colorbar(sc, cax=cax, orientation="vertical")
        cbar.set_label(r"$V^*$ (m s$^{-1}$)", fontsize=9, labelpad=6)
        cbar.ax.tick_params(labelsize=8, pad=2)

    fig.text(
        0.5,
        0.985,
        f"{STATION} VIPIR O-mode echo locations during eclipse, 8 Apr 2024 ({region_config['title']})",
        ha="center",
        va="top",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.075, right=0.89, bottom=0.075, top=0.925, hspace=0.28, wspace=0.12)

    out = output_dir / region_config["output"]
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out}")
    print(f"Region filter: {region_config['label']} ({region_config['freq_mhz'][0]}-{region_config['freq_mhz'][1]} MHz)")
    print(f"Eclipse window: {start} to {end}")
    print("Selected times:", ", ".join(t.strftime("%H:%M:%S") for t in selected["time"]))
    return out


LAYER_ROWS = ("e", "f1", "f2")
LAYER_ROW_LABELS = {"e": "E region", "f1": "F1 region", "f2": "F2 region"}
SNAPSHOT_TIMES = ("19:01", "19:20", "19:39")


def nearest_to_times(file_table, targets):
    """Pick the echo file closest to each target timestamp (one per target)."""
    rows = []
    for target in targets:
        idx = (file_table["time"] - target).abs().to_numpy().argmin()
        rows.append(file_table.iloc[idx])
    return pd.DataFrame(rows).reset_index(drop=True)


def create_figure_layers_by_time(times=SNAPSHOT_TIMES, output_dir=OUTPUT_DIR, color_by_velocity=False):
    """3x3 grid: rows = E / F1 / F2 region, columns = snapshot times.

    Echo-location distributions are drawn as black points; set
    ``color_by_velocity`` to colour them by V* with a per-layer scale instead.
    """
    apply_jgr_style(fontsize=9, tick_size=8, line_width=0.8)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_table = discover_echo_files()
    _, _, obsc_times, obscuration = get_wi937_eclipse_interval(file_table["time"])
    targets = [pd.Timestamp(f"{DATE.date()} {t}") for t in times]
    selected = nearest_to_times(file_table, targets)
    selected["obscuration"] = interp_obscuration(selected["time"], obsc_times, obscuration)

    grid = [
        [load_panel_echoes(path, REGION_FILTERS[layer]) for path in selected["path"]]
        for layer in LAYER_ROWS
    ]
    xy_lim = 50.0
    vlims = []
    for row in grid:
        rows_df = pd.concat(row, ignore_index=True)
        if rows_df.empty:
            raise RuntimeError("No echoes remain after filtering selected files")
        v = np.nanpercentile(np.abs(rows_df["velocity_mps"]), 98)
        vlims.append(max(10.0, float(np.ceil(min(v, 180.0) / 5.0) * 5.0)))  # per-layer V* range

    fig, axes = plt.subplots(3, 3, figsize=(7.08, 6.45), sharex=True, sharey=True)
    labels = list("ABCDEFGHI")
    for r, layer in enumerate(LAYER_ROWS):
        sc = None
        for c in range(3):
            ax, df = axes[r, c], grid[r][c]
            if not df.empty:
                if color_by_velocity:
                    sc = ax.scatter(
                        df["xl_km"], df["yl_km"], c=df["velocity_mps"],
                        cmap="coolwarm_r", vmin=-vlims[r], vmax=vlims[r],
                        s=4, alpha=0.7, linewidths=0, rasterized=True,
                    )
                else:
                    ax.scatter(df["xl_km"], df["yl_km"], c="k", s=3, alpha=0.35,
                               linewidths=0, rasterized=True)
            ax.axhline(0, color="0.35", lw=0.55, ls="--")
            ax.axvline(0, color="0.35", lw=0.55, ls="--")
            ax.set_xlim(-xy_lim, xy_lim)
            ax.set_ylim(-xy_lim, xy_lim)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(direction="in", top=True, right=True, labelsize=8)
            ax.minorticks_on()
            apply_jgr_panel_label(ax, f"({labels[3 * r + c]})", offset=(0.02, -0.08))
            ax.text(0.97, 0.04, f"N={len(df)}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color="0.2",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
            if r == 0:
                row = selected.iloc[c]
                title = row["time"].strftime("%H:%M UT")
                if np.isfinite(row["obscuration"]):
                    title += rf", $\mathcal{{O}}_{{193}}$={row['obscuration']:.2f}"
                ax.set_title(title, fontsize=8, pad=2)
        lo, hi = REGION_FILTERS[layer]["freq_mhz"]
        axes[r, 0].set_ylabel("YL (north, km)")
        axes[r, 0].annotate(
            f"{LAYER_ROW_LABELS[layer]}\n{lo:g}-{hi:g} MHz", xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-52, 0), textcoords="offset points", rotation=90, ha="center", va="center",
            fontsize=9, fontweight="bold",
        )
        if color_by_velocity and sc is not None:
            pos = axes[r, 2].get_position()
            cax = fig.add_axes([0.915, pos.y0 + 0.2 * pos.height, 0.016, 0.6 * pos.height])
            cbar = fig.colorbar(sc, cax=cax, orientation="vertical")
            cbar.set_label(r"$V^*$ (m s$^{-1}$)", fontsize=8, labelpad=4)
            cbar.ax.tick_params(labelsize=7, pad=2)
    for ax in axes[2]:
        ax.set_xlabel("XL (east, km)")

    fig.text(0.5, 0.985, f"{STATION} VIPIR O-mode echo locations by layer, 8 Apr 2024",
             ha="center", va="top", fontsize=10)
    fig.subplots_adjust(left=0.115, right=0.89, bottom=0.075, top=0.925, hspace=0.18, wspace=0.12)

    out = output_dir / LAYERS_BY_TIME_OUTPUT
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    print("Selected times:", ", ".join(t.strftime("%H:%M:%S") for t in selected["time"]))
    print("Obscuration:", ", ".join(f"{o:.2f}" for o in selected["obscuration"]))
    if color_by_velocity:
        print("V* range per layer (m/s):", dict(zip(LAYER_ROWS, vlims)))
    print("Echo counts (rows E/F1/F2):", [[len(d) for d in row] for row in grid])
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create WI937 VIPIR XL/YL/V* 9-panel echo-location plots."
    )
    parser.add_argument(
        "--layers-by-time",
        action="store_true",
        help="Make the 3x3 figure: rows = E/F1/F2 region, columns = 19:01, 19:20, 19:39 UT.",
    )
    parser.add_argument(
        "--color-by-velocity",
        action="store_true",
        help="With --layers-by-time, colour echoes by V* (per-layer scale) instead of black points.",
    )
    parser.add_argument(
        "--region",
        choices=sorted(REGION_FILTERS),
        default="all",
        help="Frequency-region filter to apply before plotting.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.layers_by_time:
        create_figure_layers_by_time(color_by_velocity=args.color_by_velocity)
    else:
        create_figure(region=args.region)
