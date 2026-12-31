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
conda env create -f env.yml            # most of apep/
conda env create -f env_figures.yml    # apep/paper
```

Four packages are installed separately: a development version of `pynasonde` (the scripts are run with 1.3.1.dev49, not with the one in `env.yml`), MATLAB's
`matlabengine` for `matlab_engine.py`, `iricore` (compiled on installation) for the IRI curves, and `skymamba` (0.1.0, commit
3683495) for `apep/paper`.

## Running

Run everything from the top folder. All results and figures of `apep/paper` are made again, with the days and settings that were
used, by

```bash
python -m apep.paper.make all        # or only: raw, inputs, foe, waves, figures
```

`make.py` holds the folders of the data at its top. Other scripts are started by their path, such as
`python apep/2023/scaled_ion_params.py`. Each file says at its top what it needs.

## Figure 2: foF2, foE, hmF2 and hmE of 14 October 2023

**foF2, hmF2 and hmE** are the values of the Digisondes' own scaling (SAO files), not scaled again. `scaled.py` reads them;
`figure2.py` takes the median of the soundings within 12 minutes of every quarter of an hour. The bar is half the width of their
middle 68 %. A point is uncertain if that is more than 0.5 MHz or 15 km, or if there is one sounding only.

**foE** is scaled again from the raw ionograms, because the scaled values stick to the edges of the bands in which the sounders
may not transmit. `rsf.py` reads the O-mode echoes of the RSF and MMM files; `foe.py` looks for the foE that lies above every echo
of the E layer (90 to 150 km) and below every echo of the F layer (160 to 330 km):

- Only vertical soundings are used. Kirtland and White Sands also record each other's transmitter; those are left out.
- An echo stands 12 dB above the usual level of its frequency. An F echo at twice the height of an E echo and 6 dB weaker is the
  E echo that went up twice, and does not count.
- Every frequency on the wrong side costs 1.5, at most 12 in all; a change of foE from one quarter of an hour to the next is
  measured against 0.10 MHz. Each course of foE through the day gets a weight from these costs. The foE drawn is the weighted mean
  of all courses, and its bar their standard deviation.
- A point is uncertain if the echoes of its time leave 0.75 MHz or more open.

Days in October 2023: Austin and Boulder 7 to 19 (MMM), Alpena 9, 11 to 16, 18 and 19 (RSF), Kirtland and White Sands 7 to 21 (RSF).
The raw ionograms of the first three are not kept. `make raw` loads them again from DIDBase into `apep/paper/results/raw/`, or into
the folder named by the environment variable `APEP_RAW`; 14 October itself is in `Datasets/Data/didbase_raw/`.

To compare after a new run, `foe_test` gave on 30 December 2026 (within half an hour of the largest obscuration):

| Station | Eclipse (MHz) | Other days (MHz) | Drop (MHz) | Drop with other settings (MHz) |
|---|---|---|---|---|
| AU930 | 2.96 | 3.71 | 0.75 | 0.66 to 0.83 |
| BC840 | 2.79 | 3.44 | 0.65 | 0.56 to 0.75 |
| AL945 | 3.41 | 3.49 | 0.08 | 0.07 to 0.08 |
| KR835 | 2.96 | 3.47 | 0.51 | 0.45 to 0.52 |
| WS833 | 2.95 | 3.58 | 0.63 | 0.57 to 0.70 |

## Figure 3: drift of the plasma on 14 October 2023

`drift.py` reads the drifts from the DVL files of Kirtland and White Sands, 7 to 21 October, one every 12 minutes: toward magnetic
north, magnetic east and up. `figure3.py` draws them with the error of the file. A point is uncertain if that error is more than
25 m/s (2.5 m/s for the upward drift), or if the sounder took echoes from more than 200 km of height at once.

The drift of the eclipse day minus the median of the other days is compared with dO/dt between first and last contact. For the upward
drift the correlation is +0.73 at Kirtland and +0.88 at White Sands; no other day has more than 0.50. It is upward while the
obscuration grows and downward while it shrinks.

## Results of `apep/paper` (in `apep/paper/results/`, not in git)

| File | What it holds |
|---|---|
| `scaled_2023.csv` | foF2, foE, hmF2, hmE of every sounding, as scaled by the Digisondes |
| `echoes_<station>.npz` | O-mode echoes of every sounding (hour, day, frequency, height, dB) |
| `foe_<station>.csv` | new foE for every day and quarter of an hour, with its uncertainty |
| `drift_2023.csv` | drifts of Kirtland and White Sands |
| `figure2.csv` | every value of Figure 2, eclipse and ordinary days |
| `obscuration.npz`, `track_150km.csv` | obscuration and shadow axis at 150 km |
| `vipir_echoes.csv`, `layers.json`, `tid_echoes.pkl` | VIPIR echoes, layers fitted to them, modelled echoes |
