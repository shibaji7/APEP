"""Test / demo script for AdaptiveAmpGate.

Runs all three threshold methods (otsu, gmm, kernel) on the first ~2 hours
of WS833 RSF files from 14-Oct-2023, prints results, and saves diagnostic
plots.

Usage (from apep_eclipse root):

    conda run -n pynasonde python archive/scaling/test_adaptive_amp_gate.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "CodeBase" / "pynasonde"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime as dt

from loguru import logger

from apep.scalling.rfi_filter import AdaptiveAmpGate
from apep.scalling.rsf_scaler import scale_rsf_file

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RSF_DIR = Path(
    "/tmp/chakras4/Crucial X9/APEP/AFRL_Digisondes/Digisonde Files"
    "/WSMR_DPS4D_2023_10_14"
)
OUT_DIR = Path("tmp/amp_gate_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_JOBS    = 8      # parallel workers for file loading
N_WINDOW  = 60     # ~2 hrs at 2-min cadence
FALLBACK  = 27.0   # dB — used when adaptive detection fails


# ---------------------------------------------------------------------------
# 1. Collect RSF files
# ---------------------------------------------------------------------------

all_rsf = sorted(glob.glob(str(RSF_DIR / "WS833_*.RSF")))
logger.info(f"Total RSF files found: {len(all_rsf)}")

# Use first N_WINDOW files as the threshold-estimation window
window_files = all_rsf[:N_WINDOW]
logger.info(
    f"Window: {N_WINDOW} files  "
    f"[{Path(window_files[0]).stem} → {Path(window_files[-1]).stem}]"
)


# ---------------------------------------------------------------------------
# 2. Run all three methods and compare
# ---------------------------------------------------------------------------

results: dict[str, AdaptiveAmpGate] = {}

for method in ["otsu", "gmm", "kernel"]:
    logger.info(f"\n{'='*50}\nMethod: {method}\n{'='*50}")
    gate = AdaptiveAmpGate(
        method=method,
        amp_col="amplitude",
        n_jobs=N_JOBS,
        fallback=FALLBACK,
        validity_tol_dB=5.0,
    )
    gate.fit(window_files)
    results[method] = gate

    print(
        f"[{method:6s}]  threshold = {gate.threshold:.2f} dB  |  "
        f"valid window: "
        f"{gate.time_window[0].strftime('%H:%M')} – "
        f"{gate.time_window[1].strftime('%H:%M')} UT"
        if gate.time_window else f"[{method:6s}]  threshold = {gate.threshold:.2f} dB  |  no valid window"
    )

    gate.plot_diagnostic(
        out_path=OUT_DIR / f"amp_gate_diag_{method}.png",
    )
    logger.info(f"Saved diagnostic: {OUT_DIR}/amp_gate_diag_{method}.png")


# ---------------------------------------------------------------------------
# 3. Summary comparison table
# ---------------------------------------------------------------------------

print("\n" + "─" * 60)
print(f"{'Method':<10}  {'Threshold (dB)':>15}  {'Valid window (UT)':<30}")
print("─" * 60)
for method, gate in results.items():
    if gate.time_window:
        win = (
            f"{gate.time_window[0].strftime('%H:%M')} – "
            f"{gate.time_window[1].strftime('%H:%M')}"
        )
    else:
        win = "—"
    flag = " ← fallback" if abs(gate.threshold - FALLBACK) < 0.01 else ""
    print(f"{method:<10}  {gate.threshold:>15.2f}  {win:<30}{flag}")
print("─" * 60)


# ---------------------------------------------------------------------------
# 4. Apply the Otsu threshold to a single RSF file and compare with fixed 27
# ---------------------------------------------------------------------------

otsu_gate  = results["otsu"]
adaptive_t = otsu_gate.threshold
test_file  = all_rsf[30]   # pick a file inside the window

logger.info(f"\nApplying thresholds to: {Path(test_file).name}")

# for label, thresh in [("adaptive (Otsu)", adaptive_t), ("fixed 27 dB", FALLBACK)]:
#     ransac, vit, _raw, _cln, _traces = scale_rsf_file(
#         test_file,
#         min_amp_dB=thresh,
#         out_csv=None,
#     )
#     print(
#         f"  [{label:20s}]  min_amp={thresh:.1f} dB  →  "
#         f"foF2={vit.foF2_mhz:.2f} MHz  h'F2={vit.h_prime_F2_km:.0f} km  "
#         f"foE={vit.foE_mhz:.2f} MHz"
#     )

# logger.info("Done.")
