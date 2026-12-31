"""Echoes of the Wallops sounder from a travelling wave: python -m apep.paper.tid_echoes fit | run [processes]

``fit`` finds the layers from the VIPIR sounding of 19:20 UT. ``run`` finds all rays that come back to the sounder, for each frequency and
for steps of the wave as it passes, and keeps them in ``results/tid_echoes.pkl``.
"""

import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import wallops as w

HERE = Path(__file__).parent / "results"
LAYERS, ECHOES, VIPIR = HERE / "layers.json", HERE / "tid_echoes.pkl", HERE / "vipir_echoes.csv"
WAVE = w.Wave(amplitude=0.10, wavelength_km=80.0, azimuth_deg=0.0)
FREQS = (2.0, 2.2, 4.0, 4.5, 5.5, 7.0, 8.0)
PHASES = tuple(range(0, 360, 45))


def measured() -> pd.DataFrame:
    """Median virtual height at 19:20 UT in steps of 0.25 MHz."""
    d = pd.read_csv(VIPIR).query("ut == '19:20'")
    g = d.groupby((d.frequency_khz / 250).round() / 4).height_km.agg(["median", "size"])
    return g[(g["size"] >= 4) & (g.index >= 1.5)]


def layers() -> w.Layers:
    kept = json.loads(LAYERS.read_text())
    return w.background(np.array(kept["layers"]).ravel(), tuple(kept["field_t"]))


def one(job):
    mhz, phase = job
    warnings.simplefilter("ignore")
    return w.echoes(WAVE.at(phase).on(layers()), [mhz], phase, reach=0.26, step=0.02)


def main(what: str, processes: int = 10) -> None:
    warnings.simplefilter("ignore")
    if what == "fit":
        g, b = measured(), w.field()
        p, apart = w.fit(g.index.to_numpy(float), g["median"].to_numpy(), b)
        LAYERS.write_text(json.dumps({"layers": np.round(p, 3).reshape(3, 3).tolist(), "field_t": b, "rms_km": float(np.sqrt(np.mean(apart**2)))}, indent=1))
        print(LAYERS.read_text(), np.abs(apart).max())
        return
    with ProcessPoolExecutor(processes) as pool:
        found = [e for part in pool.map(one, [(f, p) for f in FREQS for p in PHASES]) for e in part]
    with open(ECHOES, "wb") as f:
        pickle.dump({"wave": WAVE, "echoes": found}, f)
    d = pd.DataFrame([(e.freq_mhz, e.phase_deg, *e.location, *e.turn, e.virtual_range_km, e.miss_km) for e in found],
                     columns=["mhz", "phase", "xl", "yl", "x_turn", "y_turn", "z_turn", "virtual_km", "miss_km"])  # fmt: skip
    d.to_csv(HERE / "tid_echoes.csv", index=False)
    print(d.groupby(["mhz", "phase"]).size().unstack().to_string())
    print(d.groupby("mhz")[["xl", "yl", "virtual_km", "miss_km"]].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
