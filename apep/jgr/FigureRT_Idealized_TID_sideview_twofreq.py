"""
Two-frequency 2x2 side-view test for idealized TID raytracing.

Rows are frequencies and columns are XL/YL side views. Confined ground-return
rays are highlighted in green while the remaining rays are kept thin and muted.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

from apep.jgr.jgr_idealized_tid_raytrace import (
    OUTPUT_DIR,
    build_idealized_rt,
    latlon_to_local_axes,
    load_or_create_config,
    paths_path,
    plasma_freq_mhz,
    summary_path,
)
from apep.jgr.style import apply_jgr_style


FIGURE_PATH = OUTPUT_DIR / "FigureRT_Idealized_TID_sideview_twofreq_2x2.png"
MAX_SELECTED_PER_SIDE = 16
RETURN_LIMIT_KM = 10.0

FREQUENCY_STYLES = {
    3.50: {
        "label": "3.50 MHz",
        "selected_color": "#2ca25f",
        "background_color": "0.25",
        "alpha": 0.30,
    },
    5.15: {
        "label": "5.15 MHz",
        "selected_color": "#006d2c",
        "background_color": "0.05",
        "alpha": 0.38,
    },
}


def load_frequency_rays(freq_mhz):
    summary = pd.read_csv(summary_path(freq_mhz))
    paths = np.load(paths_path(freq_mhz))
    return summary, paths


def select_offcenter_ground_returns(summary):
    """Select near-station returned rays on both sides of the transmitter."""
    ground = summary.loc[summary["status"] == "ground"].copy()
    if ground.empty:
        return ground
    selected = ground.loc[
        (ground["x_ground_km"].abs() <= RETURN_LIMIT_KM)
        & (ground["y_ground_km"].abs() <= RETURN_LIMIT_KM)
    ].copy()
    sampled = []
    for sign in [-1, 1]:
        side = selected.loc[np.sign(selected["x_ground_km"]) == sign].copy()
        if side.empty:
            continue
        side = side.sort_values(["azimuth_deg", "elevation_deg", "ground_dist_km"])
        if len(side) > MAX_SELECTED_PER_SIDE:
            idx = np.linspace(0, len(side) - 1, MAX_SELECTED_PER_SIDE).round().astype(int)
            side = side.iloc[idx]
        sampled.append(side)
    if not sampled:
        return selected
    return pd.concat(sampled, ignore_index=True)


def plot_sideview_twofreq(config):
    rt = build_idealized_rt(config)
    station = config["station"]
    x_km, y_km = latlon_to_local_axes(rt.profile.lats, rt.profile.lons, station["lat"], station["lon"])
    z_km = np.asarray(rt.profile.alts_km, dtype=float)
    fp = plasma_freq_mhz(rt.profile.ne_m3)
    ix0 = int(np.nanargmin(np.abs(x_km)))
    iy0 = int(np.nanargmin(np.abs(y_km)))

    plot_cfg = config["plots"]
    slices = [
        (x_km, fp[iy0, :, :].T, "XL side view", "Ground range, km", "x"),
        (y_km, fp[:, ix0, :].T, "YL side view", "Ground range, km", "y"),
    ]

    freq_data = {}
    for freq_mhz in FREQUENCY_STYLES:
        summary, paths = load_frequency_rays(freq_mhz)
        selected = select_offcenter_ground_returns(summary)
        freq_data[freq_mhz] = {"summary": summary, "paths": paths, "selected": selected}
        print(
            f"{freq_mhz:.2f} MHz: total={len(summary)}, ground={(summary.status == 'ground').sum()}, "
            f"selected={len(selected)}"
        )

    apply_jgr_style(fontsize=11, tick_size=10, line_width=1.0)
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 5.45), sharex=True, sharey=True)
    norm = Normalize(vmin=plot_cfg["fp_vmin_mhz"], vmax=plot_cfg["fp_vmax_mhz"])
    mesh = None

    panel_id = 0
    for row_id, (freq_mhz, style) in enumerate(FREQUENCY_STYLES.items()):
        selected_ids = set(freq_data[freq_mhz]["selected"]["path_key"])
        paths = freq_data[freq_mhz]["paths"]
        rows = freq_data[freq_mhz]["summary"]
        for col_id, (axis, fp_slice, title, xlabel, side_key) in enumerate(slices):
            ax = axes[row_id, col_id]
            mesh = ax.pcolormesh(axis, z_km, fp_slice, cmap=plot_cfg["cmap"], norm=norm, shading="auto")

            for _, row in rows.iterrows():
                if row["path_key"] in selected_ids:
                    continue
                key = row["path_key"]
                ax.plot(
                    paths[f"{key}_{side_key}"],
                    paths[f"{key}_z"],
                    color=style["background_color"],
                    lw=0.35,
                    ls="-",
                    alpha=style["alpha"],
                    zorder=3,
                )

            for _, row in freq_data[freq_mhz]["selected"].iterrows():
                key = row["path_key"]
                ax.plot(
                    paths[f"{key}_{side_key}"],
                    paths[f"{key}_z"],
                    color=style["selected_color"],
                    lw=0.95,
                    ls="-",
                    alpha=0.98,
                    zorder=6,
                )

            ax.axhspan(plot_cfg["height_ylim_km"][0], 0, color="0.72", zorder=7)
            ax.axhline(0, color="black", lw=0.9, zorder=8)
            ax.plot(0.0, 0.0, marker="o", ms=3.8, color="black", zorder=9)
            ax.text(0.04, 0.88, f"({chr(65 + panel_id)})", transform=ax.transAxes, fontsize=12)
            if row_id == 0:
                ax.set_title(title, fontsize=11, pad=5)
            if row_id == 1:
                ax.set_xlabel(xlabel, fontweight="bold")
            if col_id == 0:
                ax.set_ylabel(f"{style['label']}\nHeight, km", fontweight="bold")
            ax.set_xlim(plot_cfg["xlim_km"])
            ax.set_ylim(plot_cfg["height_ylim_km"])
            ax.tick_params(direction="in", which="both", top=True, right=True)
            ax.minorticks_on()
            panel_id += 1

    cax = fig.add_axes([0.90, 0.22, 0.020, 0.58])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(r"$f_p$ [MHz]", fontweight="bold")
    fig.suptitle("Two-frequency confined ground-return rays", y=0.985)
    fig.subplots_adjust(left=0.12, right=0.875, bottom=0.10, top=0.91, wspace=0.10, hspace=0.12)
    fig.savefig(FIGURE_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved: {FIGURE_PATH}")


def main():
    config = load_or_create_config()
    plot_sideview_twofreq(config)


if __name__ == "__main__":
    main()
