# APEP

Code for the study of the ionosphere during the solar eclipses of 14 October 2023 (annular) and 8 April 2024 (total), with
Digisondes, the Wallops Island VIPIR, the Millstone Hill radar and GNSS TEC.

Git keeps code and setup files only. Data and figures stay on disk, in folders that git ignores: `data/`, `figures/`,
`manuscript_figures/`, `apep/paper/results/`, `archive/data/`.

## Folders

| Folder | What it holds |
|---|---|
| `apep/paper/` | New figures of the JGR manuscript and foE scaled from raw ionograms |
| `apep/jgr/` | Earlier figures without a new version yet: TEC, contours, radar, GITM, skymaps of 2024; idealized ray tracing (settings in TOML) |
| `apep/scalling/` | Scaling of ionograms, filter for interference, scaling of the VIPIR echoes |
| `apep/` | Shared modules: `utils`, `geometry`, `skymap`, `tec` |
| `archive/` | Old code, not maintained; parts of it no longer run (see the end) |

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
python -m apep.paper.make all        # or only: raw, inputs, foe, waves, figures; pdf also writes the figures of the manuscript as PDF into paper/figures_pdf
```

`make.py` holds the folders of the data at its top. Other scripts are started by their path, such as
`python apep/jgr/jgr_tec.py`. Each file says at its top what it needs.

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

foE of April 2024 is made in the same way for Austin, Boulder and Alpena (`foe_<station>_2024.csv`; raw ionograms in `raw_2024/`, 16 to 22 UT, 1 to 13
April; Alpena without 11 and 12 April, when half of them are missing). Within half an hour of the largest obscuration `foe_test` gave on 31 December 2026:

| Station | Eclipse | Other days | Drop | Drop with other settings | Largest on another day | Fourth root of the sunlight |
|---|---|---|---|---|---|---|
| AU930_2024 | 3.36 | 3.67 | 0.32 MHz (9 %) | 0.01 to 0.69 | 0.24 | 24 % |
| BC840_2024 | 3.16 | 3.71 | 0.55 MHz (15 %) | 0.49 to 0.62 | 0.16 | 15 % |
| AL945_2024 | 2.78 | 3.53 | 0.75 MHz (21 %) | 0.61 to 0.80 | 0.11 | 21 % |
| WS833_2024 (7 to 9 April, from the external drive) | 3.29 | 3.75 | 0.46 MHz (12 %) | 0.35 to 0.53 | -0.14 | 17 % |

Austin has few E echoes in 2024, so its value is not reliable. Its F echoes down to 2.9 MHz give an upper limit of foE (triangles in `figure2_2024.py`).

For 2023, to compare after a new run, `foe_test` gave on 30 December 2026 (within half an hour of the largest obscuration):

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

## Figure 7: echoes of the Wallops VIPIR on 8 April 2024

`fti.py` sorts the O-mode echoes of the 356 soundings between 16 and 22 UT by minute, height and band of frequencies; `figure7.py` draws
their power over the noise. The heights in the echo files are 16.6 km too large, because they count the delay of the instrument: echoes
that went up and down twice come from 16.6 km less than twice the height (732 double echoes of three soundings). `fti.py` takes this off.
The phase of the echoes against frequency gives the same delay to within 0.5 km.

## Figure 10: losses in both eclipses

`figure10.py` treats both years alike: largest difference from the median of the other days, from 15 minutes before to 2 hours after the
largest obscuration. Local time is that of the Sun, not of the clock. foE is from the raw ionograms, only that of Kirtland 2024 is as scaled by the
Digisonde. White Sands 2024 is compared with 7 and 9 April only; its loss of foF2 stays flat until 35 minutes after the peak, so its lag is an upper limit.

`f1.py` compares foF1 with foF2 during both eclipses (Table S1 of the supplement; no G-condition).
`f1_table.py` writes foF1 and hmF1 of every sounding at Austin, Boulder and Alpena to one table for each eclipse, for use in other projects; the tables are not in git.

## Figures 11 to 13: directions of the VIPIR echoes and the wave

- **Faulty antenna.** On 8 April 2024 the antenna 50 m south of the middle was faulty. pynasonde uses all eight, so every north value (`yl_km`)
  in the echo files is wrong; the east values are right. `directions.py` works without it, but needs the raw sounding (RIQ). Only the one of
  20:00 UT is at hand.
- **Wave.** `wavefit.py` fits one gravity wave and a steady slope of the layers to the echo directions. Fixed by the data: period 14 minutes,
  vertical wavelength 120 to 150 km, travel toward the east. Not fixed: the horizontal wavelength, held to 250 km at most.
- **Not reproduced:** the second echo at 3.1 to 3.6 MHz, and the swing that is missing at 7 MHz around 20:12 UT.
- **Check.** The fit uses fast rays without a magnetic field; `figure_rays_3d.py` finds the same echoes with the O-mode rays of skymamba.
- **Loops.** In the fitted wave every echo goes up and down the same path. Figure 12 shows an idealized wave (80 km, 20 %) that is not fitted
  to anything, at two times four minutes apart: it focuses the rays, and some go up on one side and come back on the other. `returns.py` finds every ray that comes back to the sounder; `figure12.py draw` redraws the figure from the kept rays. Figure 13 c, d uses the fitted wave.
- **Other views:** `figure_rays_3d.py` shows the fitted wave in 3-D, `figure_rays_map.py` shows Figure 12 in 3-D.

`figure_tid_3d.py` and `tid_echoes.py` are superseded: their wave runs north, chosen from the wrong north values.

## Supplement

| Figure | Script | What it shows |
|---|---|---|
| S1 | `figure2_2024.py` | Figure 2 for 8 April 2024, foE of Austin, Boulder and Alpena from the raw ionograms; White Sands is left out |
| S2 | `skymap.py`, `figure6.py` | skymaps of Kirtland on 8 April 2024; the same script draws Figure 6 (White Sands) |
| S3 | `drift.py`, `figure3_2024.py` | drifts of Kirtland and White Sands on 8 April 2024 |
| S4 | `figure_foe_all.py` | new foE of 2023 against that of the autoscaler |
| S5 | `figure_rays_map.py` | the rays of Figure 12 in 3-D |

The raw skymaps and drifts of 2024 are on an external drive; `make.py inputs` reads them if it is mounted (or set `APEP_DRIVE`) and keeps the tables
otherwise. `pictures.py` read them from the first pictures before; it is no longer used. Against the raw files all its places are right, but the pictures
cut Doppler shifts at 0.5 Hz and leave out echoes farther than 11 degrees from the vertical.

Not in the paper: `figure_heights.py`, `figure_places.py`, `figure_directions.py` (views of the VIPIR echoes), `figure_wave_fit.py` (fitted wave
against the measured angles), `checks.py` and `figure_checks.py` (faulty antenna and height correction).

## Results of `apep/paper` (in `apep/paper/results/`, not in git)

| File | What it holds |
|---|---|
| `scaled_2023.csv` | foF2, foE, hmF2, hmE of every sounding, as scaled by the Digisondes |
| `echoes_<station>.npz` | O-mode echoes of every sounding (hour, day, frequency, height, dB) |
| `foe_<station>.csv` | new foE for every day and quarter of an hour, with its uncertainty |
| `drift_2023.csv`, `drift_2024.csv` | drifts of Kirtland and White Sands; 7 to 9 April in 2024 |
| `skymap_<station>_2024.csv` | echoes of the skymaps, from the SKY files |
| `fti_2024.npz` | strength of the VIPIR echoes by band, minute and height |
| `figure2.csv` | every value of Figure 2, eclipse and ordinary days |
| `obscuration.npz`, `track_150km.csv` | obscuration and shadow axis at 150 km |
| `scaled_2024.csv`, `figure10.csv` | the same for April 2024; every value of Figure 10 |
| `directions.csv`, `east.csv`, `places.csv` | directions of the VIPIR echoes at 20:00 UT; east angle from 16 to 22 UT; echoes at 19:01, 19:20 and 19:39 UT |
| `checks_antennas.csv`, `checks_double.csv`, `checks_north.csv` | noise and echo strength of each VIPIR antenna; heights of double echoes; north angles with all antennas |
| `layers_2000.json`, `wave.json` | layers at 20:00 UT, fitted wave and slope |
| `vipir_echoes.csv`, `layers.json`, `tid_echoes.pkl` | superseded: input and result of `tid_echoes.py` |

## Archive

| Folder | What it holds |
|---|---|
| `eclipse_2023/`, `eclipse_2024/` | First analysis of each eclipse |
| `jgr/` | Scripts of manuscript figures that `apep/paper` replaced |
| `scaling/` | Comparison of the WI937 and RADIO soundings, oblique ionograms, splitting of files, test of a filter |
| `sporadic_e/` | Studies of sporadic E at WP937 |
| `ray_tracing/`, `shared/` | Two-dimensional ray tracing; `fetch`, `image`, `matlab_engine` |
| `first_version/` | Oldest version |
| `data/` | Their data and outputs, not in git; `make.py` still reads one sounding in `compare_wi_eerie/` |

Archived scripts need the shared folders in their path, for example

```bash
PYTHONPATH=.:apep:archive/shared:archive/ray_tracing python archive/jgr/jgr_2024_scaled.py
```
