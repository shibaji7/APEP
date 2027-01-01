# APEP: code for the JGR manuscript (`paper-jgr-v1.1`)

Code behind the figures and tables of the manuscript on the ionospheric response to the solar eclipses of 14 October 2023
(annular) and 8 April 2024 (total).

This release replaces `paper-jgr-v1.0`. The summary of results and the figures of that release are out of date.

## What it holds

- `apep/paper/`: the scripts of Figures 1 to 13 and of the supplement. They read the ionosondes, the Wallops Island VIPIR, the
  skymaps, the drifts, the obscuration and the TEC maps, and trace rays in three dimensions with skymamba.
- `apep/jgr/`, `apep/scalling/` and the shared modules in `apep/`: earlier scripts that are still used, and the scaling of ionograms.
- `archive/`: old code, not maintained.
- `env.yml` and `env_figures.yml`: the two environments.

## What is new since v1.0

- foE is scaled again from the raw ionograms (`foe.py`, `rsf.py`, `foe_test.py`).
- Both eclipses are treated alike in the comparison of the losses (`figure10.py`). Local time is solar time.
- foF1 is compared with foF2 during both eclipses (`f1.py`).
- The directions of the VIPIR echoes leave out an antenna that was faulty on 8 April 2024 (`directions.py`, `checks.py`).
- One wave and a steady tilt of the layers are fitted to these directions (`wavefit.py`), and the rays are traced in 3-D
  (`figure12.py`, `figure13.py`, `returns.py`).
- The older scripts are sorted into `archive/`.

## Data

This release holds code and setup files only, no data and no figures. `README.md` says which data each step reads and what it writes.

## Run

```bash
conda env create -f env_figures.yml
python -m apep.paper.make all
```

The folders of the data are set at the top of `apep/paper/make.py`.
