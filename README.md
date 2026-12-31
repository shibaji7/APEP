# APEP

Code for the study of the ionosphere during the solar eclipses of 14 October 2023 (annular) and 8 April 2024 (total), with
Digisondes, the Wallops Island VIPIR, the Millstone Hill radar and GNSS TEC.

Git keeps code and setup files only. Data and figures stay on disk, in folders that git ignores: `data/`, `figures/`,
`manuscript_figures/`, `apep/paper/results/`.

## Folders

| Folder | What it holds |
|---|---|
| `apep/` | Shared modules: `utils`, `fetch`, `geometry`, `skymap`, `tec`, `matlab_engine`, `image`, `hf_rt_2d` |
| `apep/paper/` | New figures of the JGR manuscript and foE scaled from raw ionograms |
| `apep/jgr/` | Earlier figures of the JGR manuscript |
| `apep/2023/`, `apep/2024/` | Analysis of each eclipse |
| `apep/scalling/` | Scaling of ionograms, VIPIR echoes |
| `apep/traces/` | Two-dimensional ray tracing |
| `archive/` | First version of the code, not maintained; parts of it no longer run |

## Setup

```bash
conda env create -f env.yml
```

Four packages are installed separately: a development version of `pynasonde` (the scripts are run with 1.3.1.dev49, not with the one in `env.yml`), MATLAB's
`matlabengine` for `matlab_engine.py`, `iricore` (compiled on installation) for the IRI curves, and `skymamba` for the 3-D ray tracing.

## Running

Run everything from the top folder. Scripts are started by their path, `apep/paper` as a module:

```bash
python apep/2023/scaled_ion_params.py
python -m apep.paper.figure2
```

Figure 2 of the manuscript needs, in this order: `apep.paper.scaled`, `apep.paper.obscuration`, then for each station
`apep.paper.rsf` and `apep.paper.foe`. Each file says at its top what it needs and how to start it.
