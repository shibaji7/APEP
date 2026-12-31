"""
JGR-Style Figures 10 & 11: Ray Tracing Simulations

Wrapper around archive/ray_tracing/rt2d.py with JGR-compliant styling.
"""

import sys
from pathlib import Path
sys.path.extend([
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
])

import numpy as np
from pynasonde.model.trace.ionosphere import IonosphereModels
from pynasonde.model.trace.rt2d import RayTracer2D, plasma_freq_hz
from pynasonde.model.trace.plottrace import PlotRays

from apep.jgr.style import apply_jgr_style


def ray_trace_2d_ionosphereic_obs(
    x=np.linspace(-1500, 1500, 601),
    hs=np.linspace(0, 1000, 501),
    NmF2=1e12,
    hmF2=300.0,
    nmf2_funct=lambda dx: 1.0,
    hmf2_funct=lambda dx: 0.0,
    H_scale=50.0,
    Ne_floor=2e10,
    frequencies=np.asarray([8]),
    el_angles=np.arange(50, 130, 5),
    x0_km=0.0,
    y0_km=0.0,
    s_max_km=3000.0,
    ds_km=0.05,
    y_max_km=1100.0,
    x_max_km=4000.0,
    keep_every=1,
    figure_file_name=None,
    obscuration_peak_km=None,
):
    nmf2_func = lambda dx: nmf2_funct(dx) * (1.0 - 0.5 * (1 - np.tanh((dx - 50) / 100))) if obscuration_peak_km else nmf2_funct(dx)
    hmf2_func = lambda dx: hmf2_funct(dx) + (20 * (1 - np.tanh((dx - 50) / 100)) if obscuration_peak_km else 0)
    
    X, Z, Ne = IonosphereModels.create_chapman_ionosphere_bump(
        x, hs, NmF2, hmF2, nmf2_func, hmf2_func, H_scale, Ne_floor
    )
    rt = RayTracer2D(x, hs, Ne)
    outputs = rt.run_all_rays(
        frequencies, el_angles, x0_km, y0_km, s_max_km, ds_km, y_max_km, x_max_km, keep_every
    )
    rp = rt.plot_fan(X, Z, Ne, figure_file_name=figure_file_name)
    return X, Z, Ne, outputs


def ray_trace_2d_ionosphereic_wave_front(
    x=np.linspace(-1500, 1500, 601),
    hs=np.linspace(0, 1000, 501),
    NmF2=1e12,
    hmF2=300.0,
    H_scale=50.0,
    Ne_floor=2e10,
    x_params=np.asarray([-40, 0, 40]),
    d_params=np.asarray([0.2, 0.2]),
    frequencies=np.asarray([8]),
    el_angles=np.arange(50, 130, 5),
    x0_km=0.0,
    y0_km=0.0,
    s_max_km=3000.0,
    ds_km=0.05,
    y_max_km=1100.0,
    x_max_km=4000.0,
    keep_every=1,
    figure_file_name=None,
    eclipse_mask=0.0,
):
    def nmf2_funct(dx):
        base = 1.0
        if eclipse_mask > 0:
            mask = 1.0 - eclipse_mask * np.exp(-((dx) / 80) ** 2)
            base *= mask
        return base
    
    def hmf2_funct(dx):
        base = 0.0
        return base
    
    X, Z, Ne = IonosphereModels.create_chapman_ionosphere_bump(
        x, hs, NmF2, hmF2, nmf2_funct, hmf2_funct, H_scale, Ne_floor
    )
    rt = RayTracer2D(x, hs, Ne)
    outputs = rt.run_all_rays(
        frequencies, el_angles, x0_km, y0_km, s_max_km, ds_km, y_max_km, x_max_km, keep_every
    )
    rp = rt.plot_fan(X, Z, Ne, figure_file_name=figure_file_name)
    return X, Z, Ne, outputs


def simulate_bifurcation_jgr(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=8, tick_size=7, line_width=1.0)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    f0 = 8.3
    dphi = 0.05
    response = []
    
    response.append(
        ray_trace_2d_ionosphereic_obs(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
        )
    )
    response.append(
        ray_trace_2d_ionosphereic_obs(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
            obscuration_peak_km=200,
        )
    )
    response.append(
        ray_trace_2d_ionosphereic_obs(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
            obscuration_peak_km=300,
        )
    )
    response.append(
        ray_trace_2d_ionosphereic_wave_front(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
            eclipse_mask=0.2
        )
    )
    response.append(
        ray_trace_2d_ionosphereic_wave_front(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
            eclipse_mask=0.2,
            x_params=np.asarray([-40, 0, 40]),
            d_params=np.asarray([0.4, 0.05]),
        )
    )
    
    rp = PlotRays(nrows=3, ncols=2, ylim=[-100, 600], xlim=[-150, 150])
    texts = ["Pre-eclipse", r"$\mathcal{O}=20\%$", r"$\mathcal{O}=90\%$", r"$\mathcal{O}=90\%$", r"$\mathcal{O}=30\%$", r"$\mathcal{O}=30\%$"]
    
    for j, resp in enumerate(response):
        rp.set_density(resp[0], resp[1], resp[2], plasma_freq_hz(resp[2]) / 1e6)
        rp.lay_rays(
            resp[5],
            kind="pf",
            ped_angles=resp[4],
            text=f"({chr(65+j)}) " + texts[j],
            xlabel=r"Ground range, km" if j in [2, 3] else "",
            ylabel=r"Height, km" if j in [0, 2] else "",
            add_cbar=j == 3
        )
    
    rp.fig.get_axes()[0].text(
        0.02, 1.02,
        r"$f_0$=8.3 MHz, $\theta=[75^{\circ}, 105^{\circ}]$",
        ha="left", va="center",
        transform=rp.fig.get_axes()[0].transAxes,
        fontsize=8
    )
    
    out_png = Path(output_dir) / "Figure10.png"
    rp.save(str(out_png.with_suffix("")))
    print(f"Saved: {out_png}")
    rp.close()


def simulate_tid_cusp_jgr(output_dir="manuscript_figures/jgr"):
    apply_jgr_style(fontsize=8, tick_size=7, line_width=1.0)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    response, dphi, f0 = [], 0.05, 5.15
    
    def ray_trace_2d_ionosphereic_tid(
        x=np.linspace(-1500, 1500, 601),
        hs=np.linspace(0, 1000, 501),
        NmF2=1e12,
        hmF2=300.0,
        H_scale=50.0,
        Ne_floor=2e10,
        kx=2 * np.pi / 200,
        kz=2 * np.pi / 500,
        A=0.0,
        frequencies=np.asarray([5.15]),
        el_angles=np.arange(75, 105.2, 0.5),
        x0_km=0.0,
        y0_km=0.0,
        s_max_km=3000.0,
        ds_km=0.05,
        y_max_km=1100.0,
        x_max_km=4000.0,
        keep_every=1,
        figure_file_name=None,
        ground_height_precision=1,
        homing_error_km=3,
    ):
        nmf2_funct = lambda dx: 1.0 + A * np.sin(kx * dx * 1e3) * np.sin(kz * hs[:, None] / 1e3)
        hmf2_funct = lambda dx: (A * 30 * np.sin(kx * dx * 1e3))
        
        X, Z, Ne = IonosphereModels.create_chapman_ionosphere_bump(
            x, hs, NmF2, hmF2, nmf2_funct, hmf2_funct, H_scale, Ne_floor
        )
        rt = RayTracer2D(x, hs, Ne)
        outputs = rt.run_all_rays(
            frequencies, el_angles, x0_km, y0_km, s_max_km, ds_km, y_max_km, x_max_km, keep_every
        )
        rp = rt.plot_fan(X, Z, Ne, figure_file_name=figure_file_name)
        return X, Z, Ne, outputs
    
    response.append(
        ray_trace_2d_ionosphereic_tid(
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi * 10), 1),
                np.round(np.arange(90, 105.2, dphi * 10), 1),
            ]),
            homing_error_km=3,
        )
    )
    response.append(
        ray_trace_2d_ionosphereic_tid(
            kx=2 * np.pi / 200,
            kz=2 * np.pi / 500,
            A=0.4,
            frequencies=np.asarray([f0]),
            el_angles=np.concatenate([
                np.round(np.arange(75, 90, dphi), 1),
                np.round(np.arange(90, 105.2, dphi), 1),
            ]),
            homing_error_km=3,
        )
    )
    
    rp = PlotRays(nrows=1, ncols=2, ylim=[-100, 600], xlim=[-150, 150])
    texts = ["Background", "TID (A=0.4)"]
    
    for j, resp in enumerate(response):
        rp.set_density(resp[0], resp[1], resp[2], plasma_freq_hz(resp[2]) / 1e6)
        rp.set_param_lims(pf_lim=[1, 5])
        rp.lay_rays(
            resp[5],
            kind="pf",
            ped_angles=resp[4],
            text=f"({chr(65+j)}) " + texts[j],
            xlabel=r"Ground range, km",
            ylabel=r"Height, km" if j in [0] else "",
            add_cbar=j == 1
        )
    
    out_png = Path(output_dir) / "Figure11.png"
    rp.save(str(out_png.with_suffix("")))
    print(f"Saved: {out_png}")
    rp.close()


if __name__ == "__main__":
    simulate_bifurcation_jgr()
    simulate_tid_cusp_jgr()