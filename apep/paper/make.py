"""Makes all results and figures of this folder again, with the days, hours and settings that were used.

python -m apep.paper.make raw | inputs | foe | waves | figures | pdf | all

raw      raw ionograms of Austin, Boulder and Alpena from DIDBase, both years (1.2 GB, about 45 minutes; days already there are left alone)
inputs   shadow axis, obscuration, scaled values and drifts of the Digisondes, VIPIR echoes, their strength and directions, TEC from the images of S. Mrak, skymaps and drifts of 2024 (from the external drive; without it the tables stay as they are)
foe      echoes of the raw ionograms, foE of the five stations in 2023 and of four in 2024, and how far it depends on the settings
waves    layers above Wallops, and the wave and slope that fit the directions of the echoes (needs a graphics card), and the rays that return through the wave of Figure 12 (about 5 minutes)
figures  Figures 1 to 13, S1 to S5, other views of the VIPIR echoes and foE beside the echoes
pdf      the same, and the figures of the manuscript and its supplement as PDF in paper/figures_pdf, and all of them on A4 pages

Start it in the environment of ``env_figures.yml``. Two steps need pynasonde or pyarrow and run with the Python of the environment of
``env.yml``. The folders below can be changed with the environment variables of the same name.
"""

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .rsf import RESULTS
from .style import FIGURES

HERE = Path("/home/chakras4/Research/ERAUCodeBase")
MAIN = os.environ.get("APEP_MAIN", str(HERE / "apep_eclipse"))  # holds data/ and figures/
DATASETS = os.environ.get("APEP_DATASETS", str(HERE / "Datasets" / "Data"))
RAW = os.environ.get("APEP_RAW", str(RESULTS / "raw"))  # where the ionograms from DIDBase are
# raw VIPIR data of two other times, for the checks of the instrument
OTHERS = (HERE / "es_jepa_pipeline" / "WI937_2022234011000.RIQ", HERE / "apep_eclipse" / "archive" / "data" / "compare_wi_eerie" / "WI937_2024099000003.RIQ")
SOUNDING = os.environ.get("APEP_SOUNDING", str(HERE / "es_jepa_pipeline" / "WI937_2024099200003.RIQ"))  # raw VIPIR data of 20:00 UT
PYTHON = os.environ.get("APEP_PYTHON", "/home/chakras4/anaconda3/envs/apep/bin/python")  # environment of env.yml


DRIVE = os.environ.get("APEP_DRIVE") or next(iter(Path("/media").glob("*/*/APEP/AFRL_Digisondes/Digisonde Files")), None)  # raw files of Kirtland and White Sands, 7 to 9 April 2024


def october(*days: int) -> list[str]:
    return [f"2023-10-{d:02d}" for d in days]


# folder with one folder per day, first and last hour (UT), days
STATIONS = {
    "AU930": (Path(RAW, "AU930"), 14, 21.02, october(*range(7, 20))),
    "BC840": (Path(RAW, "BC840"), 14, 21.02, october(*range(7, 20))),
    "AL945": (Path(RAW, "AL945"), 14, 21.02, october(9, *range(11, 17), 18, 19)),
    "KR835": (Path(DATASETS, "KAFB_Extracted"), 13.4, 22, october(*range(7, 22))),
    "WS833": (Path(DATASETS, "WSMR_Extracted"), 13.4, 22, october(*range(7, 22))),
}

APRIL = [f"2024-04-{d:02d}" for d in range(1, 14)]  # Austin, Boulder and Alpena, 16 to 22 UT
RAW_2024 = Path(RAW + "_2024")


def run(step: str, *args, python: str = sys.executable) -> None:
    begun = time.time()
    done = subprocess.run([python, "-m", f"apep.paper.{step}", *map(str, args)], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if done.returncode:
        raise SystemExit(f"{step} {args[:2]} failed:\n{done.stderr[-2000:]}")
    said = [line for line in done.stdout.splitlines() if step in ("rsf", "foe_test", "figure3") and not line.startswith("/")]
    print(f"{step} {args[0] if args and step != 'rsf' else ''} {time.time() - begun:.0f} s", *said, sep="\n  " if said else " ", flush=True)


def together(*jobs) -> None:
    with ThreadPoolExecutor(5) as pool:
        for job in [pool.submit(run, *j) for j in jobs]:
            job.result()


def raw() -> None:
    """The eclipse day is already in the data folder; the other days are loaded with the login of didbase_eclipse_pipeline.py."""
    jobs = []
    for s, kind in (("AU930", "MMM"), ("BC840", "MMM"), ("AL945", "RSF")):
        (RAW_2024 / s).mkdir(parents=True, exist_ok=True)
        if not (RAW_2024 / s / "2024-04-08").exists():
            (RAW_2024 / s / "2024-04-08").symlink_to(Path(DATASETS, "didbase_raw", s, "2024-04-08"))
        jobs.append((RAW_2024, s, kind, 16, 22, [d for d in APRIL if d != "2024-04-08"]))
        folder, _, _, days = STATIONS[s]
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "2023-10-14").exists():
            (folder / "2023-10-14").symlink_to(Path(DATASETS, "didbase_raw", s, "2023-10-14"))
        jobs.append((RAW, s, kind, 14, 21, [d for d in days if d != "2023-10-14"]))
    with ThreadPoolExecutor(3) as pool:
        for job in [pool.submit(run, "ionograms", Path(DATASETS).parent, to, s, kind, first, last, *days, python=PYTHON) for to, s, kind, first, last, days in jobs]:
            job.result()


def inputs() -> None:
    with ThreadPoolExecutor(8) as pool:
        for job in [pool.submit(run, "drift", DATASETS), pool.submit(run, "track", f"{MAIN}/data"), pool.submit(run, "obscuration", f"{MAIN}/data"), pool.submit(run, "tec", f"{MAIN}/paper/manuscript_figures"),
                    *([pool.submit(run, "drift", DRIVE, 2024), *(pool.submit(run, "skymap", s, Path(DRIVE, f"{folder}_DPS4D_2024_04_08"), 17.1, 20.2) for s, folder in (("KR835", "SKYWAVE"), ("WS833", "WSMR")))] if DRIVE else []),
                    pool.submit(run, "scaled", MAIN, DATASETS, *([DRIVE] if DRIVE else []), python=PYTHON),
                    pool.submit(run, "checks", f"{MAIN}/figures/2024/vipir/per_file", *OTHERS, SOUNDING, python=PYTHON),
                    pool.submit(run, "directions", SOUNDING, f"{MAIN}/figures/2024/vipir/per_file", python=PYTHON), *(pool.submit(run, step, f"{MAIN}/figures/2024/vipir/per_file", python=PYTHON) for step in ("vipir", "fti"))]:  # fmt: skip
            job.result()


def foe() -> None:
    together(*(("rsf", folder, s, first, last, *days) for s, (folder, first, last, days) in STATIONS.items()))
    april = ("AU930", "BC840", "AL945")
    together(*(("rsf", RAW_2024 / s, f"{s}_2024", 16, 22.02, *APRIL) for s in april[:2]), ("rsf", RAW_2024 / "AL945", "AL945_2024", 16, 22.02, *(d for d in APRIL if d[-2:] not in ("11", "12"))))  # half of those days is missing
    if DRIVE:
        run("rsf", DRIVE, "WS833_2024", 16, 22.02, *(f"WSMR_DPS4D_2024_04_{d:02d}" for d in (7, 8, 9)))
    names = (*STATIONS, *(f"{s}_2024" for s in (*april, *(["WS833"] if DRIVE else []))))
    together(*(("foe", s) for s in names))
    together(*(("foe_test", s) for s in names))


def waves() -> None:
    run("wavefit", "layers")
    together(*(("wavefit", seed, 55) for seed in range(1, 5)))
    run("wavefit", "best")
    run("returns")  # through the idealized wave of Figure 12


def figures() -> None:
    together(("figure1",), ("figure2",), ("figure3",), ("figure3_2024",), ("figure6", "WS833", 2024, "figure6"), ("figure6", "KR835", 2024, "figure6_kirtland"), ("figure7",), ("figure_tec",), *((f"figure{k}",) for k in (10, 11, 13)), ("figure_directions",), ("figure_heights",), ("figure_places",), ("figure_wave_fit",), ("figure2_2024",), ("figure_checks",), ("figure_foe_all",), ("figure_rays_3d",), *(("figure_foe", s) for s in STATIONS))
    run("figure12")  # uses twelve processes of its own
    run("figure_rays_map")


def pdf() -> None:
    folder = Path(MAIN, "paper", "figures_pdf")
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["APEP_PDF"] = str(folder)
    figures()
    proof(["figure1", "figure2", "figure3", "figure4", "figure5", "figure6", "figure7", "figure8", "figure9", "figure10", "figure11", "figure12", "figure13"])
    proof(["figure2_2024", "figure6_kirtland", "figure3_2024", "figure_foe_all", "figure_rays_map"], "supplement_a4_proof")


def proof(names: list[str], to: str = "figures_a4_proof") -> None:
    """The figures at their own size on A4 pages, without captions."""
    pages = r"\newpage\vspace*{\fill}".join(rf"\includegraphics{{{n}.png}}\vspace*{{\fill}}" for n in names)
    text = (r"\documentclass[a4paper]{article}\usepackage[a4paper,margin=25mm]{geometry}\usepackage{graphicx}\pagestyle{empty}\parindent0pt"
            rf"\begin{{document}}\vspace*{{\fill}}\centering {pages}\end{{document}}")  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "a4.tex").write_text(text)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "a4.tex"], cwd=folder, env={**os.environ, "TEXINPUTS": f"{FIGURES}:"}, check=True, capture_output=True)
        (FIGURES / f"{to}.pdf").write_bytes(Path(folder, "a4.pdf").read_bytes())


if __name__ == "__main__":
    steps = {"raw": raw, "inputs": inputs, "foe": foe, "waves": waves, "figures": figures, "pdf": pdf}
    for name in ("raw", "inputs", "foe", "waves", "figures") if sys.argv[1] == "all" else sys.argv[1:]:
        steps[name]()
