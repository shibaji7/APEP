"""Vertical 2-D raytrace examples through TID and bump ionospheres."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(PROJECT_ROOT),
    str(PROJECT_ROOT / "py"),
])

import matplotlib.pyplot as plt
import numpy as np

from apep.jgr.style import apply_jgr_style
from hf_rt_2d import RayConfig, RayTracer2D, plasma_freq_hz


OUT_FILE = PROJECT_ROOT / "manuscript_figures" / "jgr" / "Figure11.png"

X_KM = np.linspace(-1500.0, 1500.0, 1501)
Z_KM = np.linspace(0.0, 1000.0, 1001)
BASE_FREQUENCIES_MHZ = np.asarray([8.0])
BASE_ELEVATIONS_DEG = np.arange(60.0, 120.0 + 0.001, 1.0)
GREEN_FREQUENCIES_MHZ = np.asarray([7.0, 8.0, 9.0])
GREEN_ELEVATIONS_DEG = np.arange(80.0, 100.0 + 0.001, 0.5)
HOMING_LIMIT_KM = 20.0


def chapman_ne(z_km, nmf2=1.0e12, hmf2=300.0, scale=50.0, floor=2.0e10):
    z = (np.asarray(z_km, dtype=float) - hmf2) / scale
    return nmf2 * np.exp(0.5 * (1.0 - z - np.exp(-z))) + floor


def make_density(kind):
    x2d, z2d = np.meshgrid(X_KM, Z_KM)
    base = chapman_ne(z2d)

    if kind == "background":
        ne = base
    elif kind == "tid":
        wave = np.sin(2.0 * np.pi * (x2d / 180.0 + z2d / 360.0))
        envelope = np.exp(-((z2d - 260.0) / 115.0) ** 2)
        ne = base * (1.0 + 0.18 * envelope * wave)
    elif kind == "bump":
        nm_factor = 1.0 + 0.28 * np.exp(-((x2d - 25.0) / 85.0) ** 2)
        hm_shift = 35.0 * np.exp(-((x2d - 25.0) / 90.0) ** 2)
        ne = chapman_ne(z2d, nmf2=1.0e12 * nm_factor, hmf2=300.0 + hm_shift)
    else:
        raise ValueError(kind)

    return x2d, z2d, np.clip(ne, 1.0e8, None)


def trace_rays(ne, frequencies_mhz, elevations_deg):
    rt = RayTracer2D(X_KM, Z_KM, ne)
    outputs = []
    for freq_mhz in frequencies_mhz:
        for elev_deg in elevations_deg:
            cfg = RayConfig(
                f_MHz=float(freq_mhz),
                el0_deg=float(elev_deg),
                x0_km=0.0,
                y0_km=0.0,
                s_max_km=3500.0,
                ds_km=0.2,
                y_max_km=1000.0,
                x_max_km=1500.0,
                keep_every=4,
            )
            outputs.append(rt.trace(cfg))
    return outputs


def ground_crossing_x(out):
    x = np.asarray(out["x_km"], dtype=float)
    z = np.asarray(out["y_km"], dtype=float)
    if x.size == 0:
        return None

    crossings = np.where((z[:-1] > 0.0) & (z[1:] <= 0.0))[0]
    if crossings.size:
        i = int(crossings[-1])
        dz = z[i + 1] - z[i]
        if dz == 0:
            return float(x[i + 1])
        frac = (0.0 - z[i]) / dz
        return float(x[i] + frac * (x[i + 1] - x[i]))

    finite_end = np.isfinite(x[-1]) and np.isfinite(z[-1])
    if out["reason"] == "ground_hit" or (
        out["reason"] == "out_of_bounds"
        and finite_end
        and z[-1] <= 1.0
        and abs(x[-1]) <= float(np.nanmax(np.abs(X_KM)))
    ):
        return float(x[-1])
    return None


def classify_ray(out):
    x_ground = ground_crossing_x(out)
    if x_ground is not None:
        return "home" if abs(x_ground) <= HOMING_LIMIT_KM else "ground"
    return "escape"


def plot_case(ax, kind, label):
    x2d, z2d, ne = make_density(kind)
    fp_mhz = plasma_freq_hz(ne) / 1e6
    im = ax.pcolormesh(
        x2d,
        z2d,
        fp_mhz,
        shading="auto",
        cmap="PuOr",
        vmin=0.0,
        vmax=10.0,
    )

    for out in trace_rays(ne, BASE_FREQUENCIES_MHZ, BASE_ELEVATIONS_DEG):
        x = np.asarray(out["x_km"], dtype=float)
        z = np.asarray(out["y_km"], dtype=float)
        if x.size < 3:
            continue
        ray_class = classify_ray(out)
        if ray_class == "home":
            color, lw, alpha, zorder = "#008000", 1.0, 0.88, 4
        elif ray_class == "ground":
            color, lw, alpha, zorder = "black", 0.4, 0.34, 3
        else:
            color, lw, alpha, zorder = "#c000c0", 0.35, 0.42, 2
        ax.plot(x, z, color=color, lw=lw, ls="-", alpha=alpha, zorder=zorder)

    for out in trace_rays(ne, GREEN_FREQUENCIES_MHZ, GREEN_ELEVATIONS_DEG):
        if classify_ray(out) != "home":
            continue
        x = np.asarray(out["x_km"], dtype=float)
        z = np.asarray(out["y_km"], dtype=float)
        if x.size < 3:
            continue
        ax.plot(x, z, color="#008000", lw=0.65, ls="-", alpha=0.45, zorder=4)

    ax.axhspan(-70, 0, color="0.72", zorder=4)
    ax.axhline(0, color="black", lw=0.9, zorder=5)
    ax.plot(0, 0, marker="o", ms=3.8, color="black", zorder=6)
    ax.set_xlim(-300, 300)
    ax.set_ylim(-70, 800)
    ax.set_title(label, pad=6)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.minorticks_on()
    return im


def create_figure():
    apply_jgr_style(fontsize=10, tick_size=9, line_width=1.0)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.08, 3.65),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    cases = [
        ("background", "(A) Background"),
        ("tid", "(B) TID wave"),
        ("bump", "(C) Localized bump"),
    ]
    im = None
    for ax, (kind, label) in zip(axes, cases):
        im = plot_case(ax, kind, label)
        ax.set_xlabel("Ground range (km)")
    axes[0].set_ylabel("Height (km)")

    cbar = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.04)
    cbar.set_label(r"$f_p$ (MHz)")
    legend_handles = [
        plt.Line2D([], [], color="#008000", lw=1.2, ls="-", label=r"Ground return $|x| \leq 20$ km"),
        plt.Line2D([], [], color="black", lw=0.8, ls="-", label="Other ground return"),
        plt.Line2D([], [], color="#c000c0", lw=0.8, ls="-", label="Escaping/domain rays"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        fontsize=7,
        frameon=False,
    )

    fig.suptitle(
        r"Raytrace examples, base $f=8$ MHz; green search $f=7,8,9$ MHz",
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.24, top=0.82, wspace=0.08)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_FILE}")


if __name__ == "__main__":
    create_figure()
