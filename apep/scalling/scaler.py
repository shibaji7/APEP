"""Generic ionogram auto-scaler for Digisonde binary formats (RSF, SBF, MMM).

Derives standard URSI/CCIR ionospheric parameters from any O-mode echo
DataFrame produced by the Digisonde parsers:

    foE,  h'E   — E-layer critical frequency and minimum virtual height
    foEs, h'Es  — sporadic-E critical frequency and virtual height
    foF1, h'F1  — F1-layer (optional; NaN when absent)
    foF2, h'F2  — F2-layer critical frequency and minimum virtual height

Class hierarchy
---------------
IonoscaleBase               — shared cleaning + layer utilities
├── IonogramAutoScaler      — DBSCAN + RANSAC fitting → IonoscaleResult
└── ViterbiTracer           — Viterbi trace fitting   → IonoscaleResult

Both subclasses call ``self.clean(raw_df)`` from the base to produce
``self.cleaned_`` before running their respective fitting algorithms.

Column mapping accepted from RSF/SBF/MMM to_pandas()
------------------------------------------------------
RSF / SBF : frequency_reading [Hz], height [km], amplitude [dB], pol, mpa
MMM       : frequency_mhz [MHz],   range_km [km], amplitude_dB [dB]

Pass ``col_map`` to ``IonogramAutoScaler`` to override any column name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.cluster import DBSCAN
from sklearn.linear_model import RANSACRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# ---------------------------------------------------------------------------
# Layer height windows (km)
# ---------------------------------------------------------------------------
_ES_H_LO, _ES_H_HI = 90.0,  130.0
_E_H_LO,  _E_H_HI  = 90.0,  160.0
_F1_H_LO, _F1_H_HI = 160.0, 250.0
_F2_H_LO, _F2_H_HI = 160.0, 800.0


# ===========================================================================
# Output dataclass
# ===========================================================================

@dataclass
class IonoscaleResult:
    """Scaled ionospheric parameters for one ionogram sounding.

    All frequency parameters are in MHz; all height parameters in km.
    NaN signals the parameter was not detected or could not be computed.
    """

    foE_mhz:       float = np.nan
    h_prime_E_km:  float = np.nan
    foEs_mhz:      float = np.nan
    h_prime_Es_km: float = np.nan
    foF1_mhz:      float = np.nan
    h_prime_F1_km: float = np.nan
    foF2_mhz:      float = np.nan
    h_prime_F2_km: float = np.nan
    quality_flags: Dict[str, bool] = field(default_factory=dict)

    def to_series(self, prefix: str | None = None) -> pd.Series:
        d = {
            "foE_mhz":       self.foE_mhz,
            "h_prime_E_km":  self.h_prime_E_km,
            "foEs_mhz":      self.foEs_mhz,
            "h_prime_Es_km": self.h_prime_Es_km,
            "foF1_mhz":      self.foF1_mhz,
            "h_prime_F1_km": self.h_prime_F1_km,
            "foF2_mhz":      self.foF2_mhz,
            "h_prime_F2_km": self.h_prime_F2_km,
            "hmF2_km":        self.hmF2_km        if hasattr(self, "hmF2_km")        else np.nan,
            "hmF2_shimazaki": self.hmF2_shimazaki if hasattr(self, "hmF2_shimazaki") else np.nan,
        }
        d.update({f"flag_{k}": v for k, v in self.quality_flags.items()})
        if prefix is not None:
            d = {f"{prefix}_{k}": v for k, v in d.items()}
        return pd.Series(d)

    def summary(self) -> str:
        return (
            f"foE={self.foE_mhz:.2f}  foEs={self.foEs_mhz:.2f}  "
            f"foF1={self.foF1_mhz:.2f}  foF2={self.foF2_mhz:.2f} MHz  "
            f"h'E={self.h_prime_E_km:.0f}  h'F2={self.h_prime_F2_km:.0f} km"
        )


# ===========================================================================
# Base class — shared cleaning + layer utilities
# ===========================================================================

class IonoscaleBase:
    """Shared data-preparation and parameter-extraction utilities.

    Both ``IonogramAutoScaler`` and ``ViterbiTracer`` inherit from this
    class.  It provides:

    * Column normalisation  (``_normalise``)
    * O-mode / amplitude filtering  (``_select_o_mode``)
    * DBSCAN noise removal  (``_dbscan_clean``)
    * Amplitude gate        (``_amplitude_gate``)
    * Layer band selection  (``_band`` — static)
    * fo / h' extraction    (``_fo``, ``_h_prime`` — static)
    * IonoscaleResult builder (``_build_result`` — static)
    * ``clean(raw_df)``     — runs the full pipeline (normalise → O-mode →
                              DBSCAN → amplitude gate) and stores the result
                              in ``self.cleaned_``
    """

    # Default column names produced by RSF/SBF to_pandas()
    _DEFAULT_COLS = {
        "frequency_mhz": None,           # derived from Hz if absent
        "frequency_hz":  "frequency_reading",
        "height_km":     "height",
        "amplitude_dB":  "amplitude",
        "pol":           "pol",
        "mpa_dB":        "mpa",
    }

    def __init__(
        self,
        dbscan_eps: float = 0.04,
        dbscan_min_samples: int = 4,
        min_echoes: int = 5,
        min_amp_dB: float = 0.0,
        col_map: Optional[dict] = None,
    ) -> None:
        self.dbscan_eps         = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.min_echoes         = min_echoes
        self.min_amp_dB         = min_amp_dB
        self._cols = dict(self._DEFAULT_COLS)
        if col_map:
            self._cols.update(col_map)
        self.cleaned_: pd.DataFrame = pd.DataFrame()

    # ------------------------------------------------------------------
    # Column normalisation
    # ------------------------------------------------------------------

    def _normalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with canonical column names."""
        out = df.copy()
        if "frequency_mhz" not in out.columns:
            hz_col = self._cols["frequency_hz"]
            if hz_col in out.columns:
                out["frequency_mhz"] = out[hz_col] / 1e6
            else:
                raise KeyError(
                    "DataFrame must contain 'frequency_mhz' or "
                    f"'{hz_col}' (Hz)."
                )
        for canon, src in [
            ("height_km",    self._cols["height_km"]),
            ("amplitude_dB", self._cols["amplitude_dB"]),
            ("pol",          self._cols["pol"]),
        ]:
            if src != canon and src in out.columns:
                out[canon] = out[src]
        m_col = self._cols["mpa_dB"]
        if m_col != "mpa_dB":
            if m_col in out.columns:
                out["mpa_dB"] = out[m_col]
            elif "mpa_dB" not in out.columns:
                out["mpa_dB"] = 0.0
        return out

    # ------------------------------------------------------------------
    # O-mode filter + amplitude threshold
    # ------------------------------------------------------------------

    def _select_o_mode(self, df: pd.DataFrame) -> pd.DataFrame:
        o = df[df["pol"] == "O"].copy() if "pol" in df.columns else df.copy()
        if "amplitude_dB" in o.columns and "mpa_dB" in o.columns:
            o = o[o["amplitude_dB"] >= o["mpa_dB"]]
        return o.reset_index(drop=True)

    # ------------------------------------------------------------------
    # DBSCAN noise removal
    # ------------------------------------------------------------------

    def _dbscan_clean(self, o: pd.DataFrame) -> pd.DataFrame:
        if len(o) < self.dbscan_min_samples:
            return o
        f_norm = (o["frequency_mhz"] - o["frequency_mhz"].min()) / (
            o["frequency_mhz"].max() - o["frequency_mhz"].min() + 1e-9
        )
        h_norm = (o["height_km"] - o["height_km"].min()) / (
            o["height_km"].max() - o["height_km"].min() + 1e-9
        )
        X      = np.column_stack([f_norm, h_norm])
        labels = DBSCAN(
            eps=self.dbscan_eps, min_samples=self.dbscan_min_samples
        ).fit_predict(X)
        cleaned           = o.copy()
        cleaned["labels"] = labels
        cleaned           = cleaned[labels != -1].copy()
        n_removed         = (labels == -1).sum()
        if n_removed:
            logger.debug(f"DBSCAN removed {n_removed} noise echoes")
        return cleaned.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Amplitude gate
    # ------------------------------------------------------------------

    def _amplitude_gate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop echoes below ``self.min_amp_dB``; no-op when threshold is 0.

        Updates and returns the filtered DataFrame.  Logs a warning when
        the result is empty so callers can decide how to handle it.
        """
        if self.min_amp_dB <= 0 or "amplitude_dB" not in df.columns:
            return df
        n_before = len(df)
        out = df[df["amplitude_dB"] >= self.min_amp_dB].copy()
        n_removed = n_before - len(out)
        if n_removed:
            logger.info(
                f"Amplitude gate {self.min_amp_dB:.1f} dB: "
                f"{n_before} → {len(out)} echoes (removed {n_removed})"
            )
        if out.empty:
            logger.warning(
                f"All echoes below amplitude threshold "
                f"({self.min_amp_dB:.1f} dB) — cleaned_ will be empty"
            )
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Shared cleaning pipeline
    # ------------------------------------------------------------------

    def clean(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normalise → O-mode filter → DBSCAN → amplitude gate.

        Stores result in ``self.cleaned_`` and returns it.
        Raises nothing — returns empty DataFrame on failure.
        """
        df = self._normalise(raw_df)
        o  = self._select_o_mode(df)
        if len(o) < self.min_echoes:
            logger.warning(
                f"Only {len(o)} O-mode echoes above noise floor — "
                "cleaned_ will be empty"
            )
            self.cleaned_ = pd.DataFrame()
            return self.cleaned_
        dbscaned = self._dbscan_clean(o)
        self.cleaned_ = self._amplitude_gate(dbscaned)
        logger.info(
            f"clean(): {len(raw_df)} raw → {len(o)} O-mode → "
            f"{len(dbscaned)} DBSCAN → {len(self.cleaned_)} after amp gate"
        )
        return self.cleaned_

    # ------------------------------------------------------------------
    # Layer band selection
    # ------------------------------------------------------------------

    @staticmethod
    def _band(
        df: pd.DataFrame,
        h_lo: float, h_hi: float,
        f_lo: float = 0.0, f_hi: float = 99.0,
    ) -> pd.DataFrame:
        return df[
            df["height_km"].between(h_lo, h_hi) &
            df["frequency_mhz"].between(f_lo, f_hi)
        ].copy()

    # ------------------------------------------------------------------
    # Parameter extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _fo(echoes: pd.DataFrame, h_rise_km: float = 80.0) -> float:
        """Critical frequency — last f before the trace rises > h_rise_km."""
        if echoes.empty:
            return np.nan
        grp = (
            echoes.groupby("frequency_mhz")["height_km"]
            .min().reset_index().sort_values("frequency_mhz")
        )
        if len(grp) < 3:
            return float(grp["frequency_mhz"].max())
        dh    = np.diff(grp["height_km"].values)
        steep = np.where(dh > h_rise_km)[0]
        if steep.size:
            return float(grp["frequency_mhz"].values[int(steep[-1])])
        return float(grp["frequency_mhz"].values[-1])

    @staticmethod
    def _h_prime(echoes: pd.DataFrame) -> float:
        """Minimum virtual height of the layer (classical ionosonde definition)."""
        return float(echoes["height_km"].min()) if not echoes.empty else np.nan

    # ------------------------------------------------------------------
    # IonoscaleResult builder
    # ------------------------------------------------------------------

    @staticmethod
    def _build_result(
        layers: dict[str, pd.DataFrame],
        quality_flags: dict | None = None,
    ) -> IonoscaleResult:
        """Build IonoscaleResult from a dict of per-layer DataFrames.

        Each DataFrame must have columns ``frequency_mhz`` and ``height_km``.
        fo  = max frequency on the layer trace / inlier set.
        h'  = minimum virtual height of the layer (classical ionosonde definition).

        Parameters
        ----------
        layers : dict with keys ``"E"``, ``"Es"``, ``"F1"``, ``"F2"``
            (missing keys → NaN for that layer).
        quality_flags : optional override; auto-generated from emptiness
            when None.
        """
        def fo(df):
            return float(df["frequency_mhz"].max()) if not df.empty else np.nan

        def hp(df):
            return IonoscaleBase._h_prime(df)

        e  = layers.get("E",  pd.DataFrame())
        es = layers.get("Es", pd.DataFrame())
        f1 = layers.get("F1", pd.DataFrame())
        f2 = layers.get("F2", pd.DataFrame())

        flags = quality_flags or {
            "E_detected":  not e.empty,
            "Es_detected": not es.empty,
            "F1_detected": not f1.empty,
            "F2_detected": not f2.empty,
        }
        return IonoscaleResult(
            foE_mhz=fo(e),   h_prime_E_km=hp(e),
            foEs_mhz=fo(es), h_prime_Es_km=hp(es),
            foF1_mhz=fo(f1), h_prime_F1_km=hp(f1),
            foF2_mhz=fo(f2), h_prime_F2_km=hp(f2),
            quality_flags=flags,
        )


# ===========================================================================
# RANSAC-based auto-scaler
# ===========================================================================

class IonogramAutoScaler(IonoscaleBase):
    """Robust ionogram auto-scaler using DBSCAN + RANSAC.

    Inherits cleaning pipeline from ``IonoscaleBase``.  Adds RANSAC
    polynomial fitting per layer band to isolate the ionospheric trace
    from residual interference.

    Parameters
    ----------
    dbscan_eps, dbscan_min_samples, min_echoes, col_map
        Passed to ``IonoscaleBase``.
    ransac_residual_km : float
        RANSAC inlier threshold [km].  Default 20.
    ransac_poly_degree : int
        Polynomial degree for RANSAC trace fit.  Default 2.
    f1_threshold_mhz : float
        foF1 must exceed foE by at least this margin [MHz].  Default 0.3.
    """

    def __init__(
        self,
        dbscan_eps: float = 0.04,
        dbscan_min_samples: int = 4,
        min_echoes: int = 5,
        min_amp_dB: float = 0.0,
        ransac_residual_km: float = 20.0,
        ransac_poly_degree: int = 2,
        f1_threshold_mhz: float = 0.3,
        col_map: Optional[dict] = None,
    ) -> None:
        super().__init__(
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            min_echoes=min_echoes,
            min_amp_dB=min_amp_dB,
            col_map=col_map,
        )
        self.ransac_residual = ransac_residual_km
        self.ransac_degree   = ransac_poly_degree
        self.f1_threshold    = f1_threshold_mhz

    # ------------------------------------------------------------------
    # RANSAC inlier fitting
    # ------------------------------------------------------------------

    def _ransac_inliers(self, echoes: pd.DataFrame) -> pd.DataFrame:
        if len(echoes) < self.min_echoes:
            return echoes
        X = echoes["frequency_mhz"].to_numpy().reshape(-1, 1)
        y = echoes["height_km"].to_numpy()
        try:
            model = make_pipeline(
                PolynomialFeatures(self.ransac_degree),
                RANSACRegressor(
                    min_samples=max(0.3, self.min_echoes / len(echoes)),
                    residual_threshold=self.ransac_residual,
                    random_state=42,
                    max_trials=200,
                ),
            )
            model.fit(X, y)
            mask  = model[-1].inlier_mask_
            n_out = (~mask).sum()
            if n_out:
                logger.debug(f"RANSAC removed {n_out} outliers")
            return echoes[mask].reset_index(drop=True)
        except Exception as exc:
            logger.warning(f"RANSAC failed ({exc}); using all echoes")
            return echoes

    # ------------------------------------------------------------------
    # F1 detection
    # ------------------------------------------------------------------

    def _detect_f1(
        self, cleaned: pd.DataFrame, fo_e: float, fo_f2: float
    ) -> Tuple[float, float]:
        if np.isnan(fo_e) or np.isnan(fo_f2):
            return np.nan, np.nan
        f_lo, f_hi = fo_e + self.f1_threshold, fo_f2 - self.f1_threshold
        if f_lo >= f_hi:
            return np.nan, np.nan
        window = self._band(cleaned, _F1_H_LO, _F1_H_HI, f_lo, f_hi)
        if len(window) < self.min_echoes:
            return np.nan, np.nan
        grp = (
            window.groupby("frequency_mhz")["height_km"]
            .min().reset_index().sort_values("frequency_mhz")
        )
        if len(grp) < 3:
            return np.nan, np.nan
        cusp = int(np.argmin(np.gradient(grp["height_km"].values)))
        return float(grp["frequency_mhz"].iloc[cusp]), float(grp["height_km"].iloc[cusp])

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        already_cleaned: bool = False,
        layers: list[dict] = [
            dict(name="E",  h_lo=_E_H_LO,  h_hi=_E_H_HI,  f_lo=1.0,  f_hi=5.0),
            dict(name="F2", h_lo=_F2_H_LO, h_hi=_F2_H_HI, f_lo=0.0,  f_hi=99.0),
        ],
    ) -> IonoscaleResult:
        """Clean (optional) + RANSAC-fit per layer → IonoscaleResult.

        Parameters
        ----------
        df : pd.DataFrame
            Raw data (``already_cleaned=False``) or pre-cleaned
            ``IonogramAutoScaler.cleaned_`` / ``IonoscaleBase.cleaned_``
            (``already_cleaned=True``).
        already_cleaned : bool
            Skip the cleaning pipeline when True.
        layers : list of dicts
            Per-layer band definitions with keys:
            ``name``, ``h_lo``, ``h_hi``, ``f_lo``, ``f_hi``.
            F1 is always detected automatically between foE and foF2.

        Returns
        -------
        IonoscaleResult — cleaned data available via ``self.cleaned_``.
        """
        cleaned = df if already_cleaned else self.clean(df)
        if cleaned.empty:
            return IonoscaleResult(quality_flags={"insufficient_data": True})

        # RANSAC per declared layer band
        inliers: dict[str, pd.DataFrame] = {}
        for layer in layers:
            band = self._band(
                cleaned,
                layer["h_lo"], layer["h_hi"],
                f_lo=layer.get("f_lo", 0.0),
                f_hi=layer.get("f_hi", 99.0),
            )
            inliers[layer["name"]] = self._ransac_inliers(band)

        # F1 always derived from foE / foF2 — not a free band
        fo_e  = self._fo(inliers.get("E",  pd.DataFrame()))
        fo_f2 = self._fo(inliers.get("F2", pd.DataFrame()))
        fo_f1, hp_f1 = self._detect_f1(cleaned, fo_e, fo_f2)
        inliers["F1"] = _make_f1_df(fo_f1, hp_f1)

        result = self._build_result(inliers)
        logger.info(f"RANSAC result — {result.summary()}")
        return result


def _make_f1_df(fo_f1: float, hp_f1: float) -> pd.DataFrame:
    """Wrap scalar F1 values into a minimal DataFrame for _build_result."""
    if np.isnan(fo_f1) or np.isnan(hp_f1):
        return pd.DataFrame()
    return pd.DataFrame({"frequency_mhz": [fo_f1], "height_km": [hp_f1]})


# ===========================================================================
# Viterbi tracer
# ===========================================================================

class ViterbiTracer(IonoscaleBase):
    """Extract the most-probable continuous ionospheric trace using Viterbi.

    Inherits cleaning pipeline from ``IonoscaleBase``.  Accepts either
    raw data (calls ``clean()`` internally) or a pre-cleaned DataFrame
    from ``IonogramAutoScaler.cleaned_``.

    Parameters
    ----------
    dbscan_eps, dbscan_min_samples, min_echoes, col_map
        Passed to ``IonoscaleBase`` (used only when ``fit()`` receives raw data).
    sigma_trans_km : float
        Gaussian transition width [km].  Default 30.
    min_amp_dB : float
        Amplitude gate — grid cells below this are -inf.  Default 0.
    consecutive_gap : int
        Consecutive below-threshold steps before trace termination.  Default 3.
    max_jump_km : float
        Max |Δh| allowed between adjacent trace steps.  Default 80.
    """

    def __init__(
        self,
        dbscan_eps: float = 0.04,
        dbscan_min_samples: int = 4,
        min_echoes: int = 5,
        min_amp_dB: float = 0.0,
        col_map: Optional[dict] = None,
        sigma_trans_km: float = 30.0,
        consecutive_gap: int = 3,
        max_jump_km: float = 80.0,
    ) -> None:
        super().__init__(
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            min_echoes=min_echoes,
            min_amp_dB=min_amp_dB,
            col_map=col_map,
        )
        self.sigma_trans = sigma_trans_km
        self.gap_limit   = consecutive_gap
        self.max_jump_km = max_jump_km

    # ------------------------------------------------------------------
    # Grid builder
    # ------------------------------------------------------------------

    @staticmethod
    def build_grid(
        df: pd.DataFrame,
        h_lo: float, h_hi: float,
        freq_col: str = "frequency_mhz",
        height_col: str = "height_km",
        amp_col: str = "amplitude_dB",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pivot echoes into a (n_freq × n_height) amplitude grid."""
        band = df[df[height_col].between(h_lo, h_hi)].copy()
        if band.empty:
            return np.empty((0, 0)), np.array([]), np.array([])
        piv         = band.pivot_table(index=freq_col, columns=height_col,
                                       values=amp_col, aggfunc="max")
        freq_axis   = piv.index.to_numpy(float)
        height_axis = piv.columns.to_numpy(float)
        return piv.values.astype(float), freq_axis, height_axis

    # ------------------------------------------------------------------
    # Core Viterbi (forward)
    # ------------------------------------------------------------------

    def _viterbi(self, grid: np.ndarray, height_axis: np.ndarray) -> np.ndarray:
        n_freq, n_height = grid.shape
        log_emit  = np.where(
            np.isfinite(grid) & (grid >= self.min_amp_dB),
            grid / 10.0, -np.inf,
        )
        dh        = height_axis[:, None] - height_axis[None, :]
        log_trans = -0.5 * (dh / self.sigma_trans) ** 2

        V   = np.full((n_freq, n_height), -np.inf)
        ptr = np.zeros((n_freq, n_height), dtype=np.int32)

        h_init_sigma = max((height_axis[-1] - height_axis[0]) / 4.0, 1.0)
        log_prior    = -0.5 * ((height_axis - height_axis[0]) / h_init_sigma) ** 2
        V[0]         = log_emit[0] + log_prior

        for t in range(1, n_freq):
            scores = V[t - 1, :, None] + log_trans
            ptr[t] = scores.argmax(axis=0)
            V[t]   = scores.max(axis=0) + log_emit[t]

        path     = np.empty(n_freq, dtype=np.int32)
        path[-1] = int(V[-1].argmax())
        for t in range(n_freq - 2, -1, -1):
            path[t] = ptr[t + 1, path[t + 1]]
        return path

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------

    def _terminate(
        self,
        path: np.ndarray,
        grid: np.ndarray,
        freq_axis: np.ndarray,
        height_axis: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        path_amps  = grid[np.arange(len(path)), path]
        valid      = np.isfinite(path_amps) & (path_amps >= self.min_amp_dB)
        last_valid = len(valid) - 1
        gap        = 0
        for i, v in enumerate(valid):
            if not v:
                gap += 1
                if gap >= self.gap_limit:
                    last_valid = i - self.gap_limit
                    break
            else:
                gap = 0
        mask              = np.zeros(len(path), dtype=bool)
        mask[:last_valid + 1] = True
        mask             &= valid
        return freq_axis[mask], height_axis[path[mask]]

    # ------------------------------------------------------------------
    # Post-Viterbi filters
    # ------------------------------------------------------------------

    @staticmethod
    def _jump_filter(
        valid_freq: np.ndarray,
        valid_h: np.ndarray,
        max_jump_km: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Remove spike kinks where |Δh| exceeds threshold."""
        if len(valid_h) < 3:
            return valid_freq, valid_h
        dh  = np.diff(valid_h)
        bad = np.zeros(len(valid_h), dtype=bool)
        for k in range(len(dh) - 1):
            if abs(dh[k]) > max_jump_km or abs(dh[k + 1]) > max_jump_km:
                bad[k] = bad[k + 1] = bad[k + 2] = True
        keep = ~bad
        if bad.sum():
            logger.debug(f"jump-filter: removed {bad.sum()} spike points")
        valid_freq, valid_h = valid_freq[keep], valid_h[keep]

        # Trailing-descent trim (last 6 heights)
        N_TAIL = 6
        if len(valid_h) > N_TAIL and (np.diff(valid_h)[-N_TAIL:] < 0).any():
            valid_freq, valid_h = valid_freq[:-N_TAIL], valid_h[:-N_TAIL]
            logger.debug(f"descent-trim: removed last {N_TAIL} points")
        return valid_freq, valid_h

    # ------------------------------------------------------------------
    # Single-layer trace
    # ------------------------------------------------------------------

    def trace(
        self,
        df: pd.DataFrame,
        h_lo: float,
        h_hi: float,
        sigma_trans_km: float | None = None,
        f_lo: float = 0.0,
        f_hi: float = 99.0,
        max_jump_km: float | None = None,
        freq_col: str = "frequency_mhz",
        height_col: str = "height_km",
        amp_col: str = "amplitude_dB",
    ) -> pd.DataFrame:
        """Extract Viterbi trace for one layer band.

        Returns DataFrame with columns [frequency_mhz, height_km, amplitude_dB].
        """
        sigma    = sigma_trans_km if sigma_trans_km is not None else self.sigma_trans
        max_jump = max_jump_km    if max_jump_km    is not None else self.max_jump_km

        df_band = df[df[freq_col].between(f_lo, f_hi)] if (f_hi < 99.0 or f_lo > 0.0) else df
        grid, freq_axis, height_axis = self.build_grid(
            df_band, h_lo, h_hi, freq_col, height_col, amp_col
        )
        if grid.size == 0:
            return pd.DataFrame(columns=["frequency_mhz", "height_km", "amplitude_dB"])

        orig, self.sigma_trans = self.sigma_trans, sigma
        path = self._viterbi(grid, height_axis)
        self.sigma_trans = orig

        valid_freq, valid_h = self._terminate(path, grid, freq_axis, height_axis)
        valid_freq, valid_h = self._jump_filter(valid_freq, valid_h, max_jump)

        fo      = float(valid_freq.max()) if valid_freq.size else np.nan
        h_prime = float(valid_h.min())    if valid_h.size    else np.nan
        logger.debug(
            f"trace [{h_lo}–{h_hi} km]: fo={fo:.2f} MHz  "
            f"h'={h_prime:.0f} km  pts={len(valid_freq)}"
        )

        path_amps  = grid[np.arange(len(path)), path]
        valid_mask = np.isin(freq_axis, valid_freq)
        return pd.DataFrame({
            "frequency_mhz": freq_axis[valid_mask],
            "height_km":     height_axis[path[valid_mask]],
            "amplitude_dB":  path_amps[valid_mask],
        })

    # ------------------------------------------------------------------
    # All-layers entry point
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        already_cleaned: bool = False,
        layers: list[dict] = [
            dict(name="E",  h_lo=_E_H_LO,  h_hi=_E_H_HI,
                 sigma_trans_km=8.0,  max_jump_km=20.0, f_lo=1.0, f_hi=5.0),
            dict(name="F2", h_lo=_F2_H_LO, h_hi=_F2_H_HI,
                 sigma_trans_km=30.0, max_jump_km=80.0, f_lo=2.0, f_hi=16.0),
        ],
    ) -> tuple[IonoscaleResult, dict[str, pd.DataFrame]]:
        """Trace all layers and return (IonoscaleResult, traces dict).

        Parameters
        ----------
        df : pd.DataFrame
            Either raw data (``already_cleaned=False``) or the pre-cleaned
            ``IonogramAutoScaler.cleaned_`` DataFrame (``already_cleaned=True``).
        already_cleaned : bool
            Skip the cleaning pipeline when True — use df directly as-is.
        layers : list of dicts
            Per-layer tracing parameters (name, h_lo, h_hi, sigma_trans_km,
            max_jump_km, f_lo, f_hi).

        Returns
        -------
        result : IonoscaleResult
        traces : dict[str, pd.DataFrame]  — raw trace points per layer
        """
        cleaned = df if already_cleaned else self.clean(df)
        if cleaned.empty:
            return IonoscaleResult(quality_flags={"insufficient_data": True}), {}

        traces: dict[str, pd.DataFrame] = {}
        for layer in layers:
            logger.debug(f"Tracing layer: {layer['name']}")
            traces[layer["name"]] = self.trace(
                cleaned,
                layer["h_lo"], layer["h_hi"],
                sigma_trans_km=layer.get("sigma_trans_km"),
                max_jump_km=layer.get("max_jump_km"),
                f_lo=layer.get("f_lo", 0.0),
                f_hi=layer.get("f_hi", 99.0),
            )

        result = self._build_result(traces)
        logger.info(f"Viterbi result — {result.summary()}")
        return result, traces


import numpy as np

class ScaleHmF2:
    """
    A unified suite to process raw ionogram data points. 
    It can calculate M(3000)F2 from trace arrays and estimate 
    the true peak height (hmF2) using various E-layer strategies.
    """
    
    @staticmethod
    def calculate_m3000f2(frequencies, virtual_heights, fof2):
        """
        Calculates M(3000)F2 using Paul's analytical method based on 
        the geometry of a single-hop 3000 km radio transmission path.
        
        Parameters:
          - frequencies: list/array of trace frequency probe points (MHz)
          - virtual_heights: list/array of trace virtual heights h' (km)
          - fof2: F2 layer critical frequency (MHz)
        """
        if len(frequencies) != len(virtual_heights) or len(frequencies) == 0:
            raise ValueError("Frequencies and virtual heights arrays must match in size and not be empty.")
        if fof2 <= 0:
            raise ValueError("foF2 must be a positive value.")
            
        d_half = 1500.0  # Half of 3000 km path [km]
        m_factors = []

        for f, hp in zip(frequencies, virtual_heights):
            if hp <= 0:
                continue
            # Flat-Earth secant law: sec(I) = sqrt(1 + (d/2 / h')^2)
            # This is the standard formula used by URSI/CCIR ionosonde software.
            # Spherical-Earth corrections are <1% for h' > 200 km and d = 3000 km
            # and do not improve accuracy given the uncertainty in virtual heights.
            k_factor = np.sqrt(1.0 + (d_half / hp) ** 2)

            # MUF at this trace point for a 3000 km path = f × k_factor
            # M(3000)F2 at this point = MUF / foF2
            m_factors.append(k_factor * (f / fof2))

        if not m_factors:
            raise ValueError("No valid height points found to compute M(3000)F2.")

        # M(3000)F2 = max over all trace points (tangent-point approximation)
        return max(m_factors)

    @staticmethod
    def shimazaki(m3000f2):
        """Classic Shimazaki (1955) formula for hmF2."""
        if m3000f2 <= 0:
            raise ValueError("M(3000)F2 must be greater than 0.")
        return (1490.0 / m3000f2) - 176.0

    @staticmethod
    def bilitza(m3000f2, fof2, foe):
        """Standard Bilitza (1979) formula with E-layer underlying ionization."""
        if m3000f2 <= 0 or fof2 <= 0 or foe <= 0:
            raise ValueError("Frequencies and propagation factors must be positive.")
            
        # Singularity in delta_m is at r = 1.4; clamp just above it.
        # Using 1.7 as the lower bound (original code) was too conservative
        # and biased hmF2 low when 1.4 < foF2/foE < 1.7.
        r = max(1.41, fof2 / foe)
        delta_m = 0.18 / (r - 1.4) + 0.096 * (r - 1.4)
        delta_m = max(-0.1, min(delta_m, 0.4))
        
        return (1490.0 / (m3000f2 + delta_m)) - 176.0

    @classmethod
    def constant_ratio_fallback(cls, m3000f2, fof2):
        """Bilitza calculation using the standard daytime fallback ratio (3.3)."""
        effective_foe = fof2 / 3.3
        return cls.bilitza(m3000f2, fof2, effective_foe)

    @classmethod
    def zenith_estimate_fallback(cls, m3000f2, fof2, sza_degrees, r12):
        """Bilitza calculation predicting foE via provided Solar Zenith Angle and R12."""
        sza_rad = np.radians(sza_degrees)
        cos_sza = np.cos(sza_rad)

        if cos_sza <= 0:  # Night context
            return cls.shimazaki(m3000f2)

        # Chapman foE formula (Bilitza 2001):
        #   foE = 3.31 × (1 + 0.008×R12)^0.25 × cos(χ)^0.25
        # Original code used 2.25 / 0.015 which underestimated foE by ~15-30%.
        predicted_foe = 3.31 * ((1.0 + 0.008 * r12) ** 0.25) * (cos_sza ** 0.25)
        return cls.bilitza(m3000f2, fof2, predicted_foe)

    # ------------------------------------------------------------------
    # Abel inversion
    # ------------------------------------------------------------------

    @staticmethod
    def _smooth_f_trace(
        f_F: np.ndarray,
        hp_F: np.ndarray,
        foF2: float,
        poly_deg: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, object]:
        """Fit a robust polynomial to the F2 trace to suppress noisy points.

        Uses iteratively re-weighted least squares (Theil-Sen is unavailable in
        numpy, so we do one pass of median-residual outlier rejection before the
        final polyfit).  Degree-3 captures the typical accelerating rise of h'(f)
        toward foF2 without over-fitting sparse night traces.

        Returns (f_clean, hp_clean, poly_coeffs) where ``poly_coeffs`` can be
        evaluated with ``np.polyval`` for extrapolation below f_min_F.
        """
        if len(f_F) < poly_deg + 1:
            # Too few points — fall back to constant at minimum height
            c = np.polyfit(f_F, hp_F, min(1, len(f_F) - 1)) if len(f_F) >= 2 else [0, hp_F[0] if len(hp_F) else 200.0]
            return f_F, hp_F, c

        c = np.polyfit(f_F, hp_F, poly_deg)
        residuals = hp_F - np.polyval(c, f_F)
        mad = np.median(np.abs(residuals - np.median(residuals)))
        thr = max(3.0 * mad, 20.0)   # at least ±20 km tolerance
        keep = np.abs(residuals) <= thr

        if keep.sum() >= poly_deg + 1:
            c = np.polyfit(f_F[keep], hp_F[keep], poly_deg)
            return f_F[keep], hp_F[keep], c
        return f_F, hp_F, c

    @staticmethod
    def _build_hp_profile(
        f_F: np.ndarray,
        hp_F: np.ndarray,
        foF2: float,
        f_E: np.ndarray | None,
        hp_E: np.ndarray | None,
        foE: float | None,
        hpE: float | None,
        sza_deg: float = 90.0,
        r12: float = 100.0,
        n_e_min: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble a continuous h'(f) profile from f=0 to just below foF2.

        The F2 trace is **polynomial-smoothed** before use so that individual
        noisy Viterbi points do not produce large swings in the Abel integral.
        The same polynomial is used to extrapolate below f_min_F (night, no E),
        replacing the unstable "bottom-20%-slope" method.

        Regions filled in priority order:

        1. **F trace** (f_min_F … foF2): smooth polynomial evaluated on grid.
        2. **E-F valley** (E-layer top … f_min_F): linear bridge.
        3. **E layer** (0 … E-layer top):
           - ≥ n_e_min E-trace points  →  smoothed E trace interpolation.
           - foE + hpE known, sparse   →  QP model h'(f) = hpE/√(1−(f/foE)²).
           - Day, no E detected        →  Chapman-predicted foE + QP model.
           - Night, no E              →  polynomial extrapolated from F trace,
                                         floored at 90 km.

        Returns (f_grid, hp_grid) on a 512-point uniform grid 0 … 0.999·foF2.
        """
        N_GRID = 512
        f_grid = np.linspace(0.0, 0.999 * foF2, N_GRID)

        # Sort F trace, keep only valid points below foF2
        idx    = np.argsort(f_F)
        f_F    = f_F[idx];  hp_F = hp_F[idx]
        mask_F = (f_F > 0) & (f_F < foF2) & np.isfinite(hp_F)
        f_F, hp_F = f_F[mask_F], hp_F[mask_F]

        hp_grid = np.full(N_GRID, np.nan)
        if len(f_F) < 2:
            hp_grid[:] = 200.0
            return f_grid, hp_grid

        f_min_F = float(f_F[0])

        # ── Polynomial smooth of the F trace ──────────────────────────────────
        poly_deg = min(3, len(f_F) - 1)
        _, _, f_poly = ScaleHmF2._smooth_f_trace(f_F, hp_F, foF2, poly_deg)

        # Evaluate the smooth polynomial over the entire F-region on the grid
        in_F = f_grid >= f_min_F
        hp_smooth_F = np.polyval(f_poly, f_grid[in_F])
        # Enforce monotonically non-decreasing h'(f) (physical constraint)
        hp_smooth_F = np.maximum.accumulate(hp_smooth_F)
        hp_smooth_F = np.clip(hp_smooth_F, float(hp_F.min()), None)
        hp_grid[in_F] = hp_smooth_F

        # ── E-layer strategy selection ────────────────────────────────────────
        cos_sza = np.cos(np.radians(sza_deg))

        has_good_E = (
            f_E is not None and hp_E is not None and len(f_E) >= n_e_min
            and foE is not None and foE > 0
        )
        has_sparse_E = (
            not has_good_E
            and foE is not None and foE > 0
            and hpE is not None and hpE > 0
        )
        is_day = cos_sza > 0

        # ── Case 1: good E trace ──────────────────────────────────────────────
        if has_good_E:
            from scipy.interpolate import interp1d
            idx_e  = np.argsort(f_E)
            f_E_s  = f_E[idx_e];  hp_E_s = hp_E[idx_e]
            m_e    = (f_E_s > 0) & (f_E_s < foE) & np.isfinite(hp_E_s)
            f_E_s, hp_E_s = f_E_s[m_e], hp_E_s[m_e]

            if len(f_E_s) >= 2:
                # Polynomial-smooth the E trace too
                _, _, e_poly = ScaleHmF2._smooth_f_trace(f_E_s, hp_E_s, foE, min(2, len(f_E_s)-1))
                f_top_E = float(f_E_s[-1])
                in_E    = f_grid <= f_top_E
                hp_e    = np.polyval(e_poly, f_grid[in_E])
                hp_e    = np.clip(hp_e, 90.0, None)
                hp_grid[in_E] = hp_e

                # Valley: linear bridge
                in_valley = (f_grid > f_top_E) & (f_grid < f_min_F)
                if in_valley.any():
                    hp_grid[in_valley] = np.interp(
                        f_grid[in_valley],
                        [f_top_E, f_min_F],
                        [float(np.polyval(e_poly, f_top_E)), float(hp_smooth_F[0])],
                    )
            else:
                has_good_E = False

        # ── Case 2: sparse E or daytime-predicted E (QP model) ───────────────
        if not has_good_E and (has_sparse_E or is_day):
            if has_sparse_E:
                foe_use, hpe_use = float(foE), float(hpE)
            else:
                foe_use = 3.31 * ((1.0 + 0.008 * r12) ** 0.25) * (cos_sza ** 0.25)
                hpe_use = 110.0

            f_qp = f_grid[f_grid < foe_use * 0.98]
            if len(f_qp):
                denom  = np.sqrt(np.maximum(1.0 - (f_qp / foe_use) ** 2, 1e-6))
                hp_qp  = np.clip(hpe_use / denom, hpe_use, hpe_use * 5.0)
                hp_grid[f_grid < foe_use * 0.98] = hp_qp

            f_top_qp     = foe_use * 0.98
            hp_qp_top    = float(hpe_use / np.sqrt(max(1.0 - 0.98 ** 2, 1e-6)))
            in_valley     = (f_grid >= f_top_qp) & (f_grid < f_min_F)
            if in_valley.any():
                hp_grid[in_valley] = np.interp(
                    f_grid[in_valley],
                    [f_top_qp, f_min_F],
                    [hp_qp_top, float(hp_smooth_F[0])],
                )

        # ── Case 3: night, no E — polynomial extrapolation from F trace ───────
        # Use the same polynomial fitted to the F trace evaluated below f_min_F.
        # This is stable because it uses ALL trace points (not just bottom 20%).
        if not has_good_E and not has_sparse_E and not is_day:
            below = f_grid < f_min_F
            hp_extrap = np.polyval(f_poly, f_grid[below])
            # Clamp: extrapolation cannot exceed f_min_F height and must be ≥90 km
            hp_extrap = np.clip(hp_extrap, 90.0, float(hp_smooth_F[0]))
            hp_grid[below] = hp_extrap

        # ── Fill any residual NaN with nearest-neighbour ──────────────────────
        nan_mask = ~np.isfinite(hp_grid)
        if nan_mask.any() and (~nan_mask).any():
            hp_grid[:np.argmax(~nan_mask)] = hp_grid[np.argmax(~nan_mask)]
            nans      = np.where(nan_mask)[0]
            valid_idx = np.where(~nan_mask)[0]
            hp_grid[nans] = np.interp(nans, valid_idx, hp_grid[valid_idx])

        hp_grid = np.clip(hp_grid, 90.0, None)
        return f_grid, hp_grid

    @classmethod
    def abel_inversion(
        cls,
        f_F: np.ndarray,
        hp_F: np.ndarray,
        foF2: float,
        f_E: np.ndarray | None = None,
        hp_E: np.ndarray | None = None,
        foE: float | None = None,
        hpE: float | None = None,
        sza_deg: float = 90.0,
        r12: float = 100.0,
        n_e_min: int = 5,
        n_quad: int = 64,
    ) -> float:
        """True height of F2 peak via numerical Abel inversion.

        Evaluates

            hmF2 = (2/π) ∫₀^{foF2}  h'(f) / √(foF2²−f²)  df

        after assembling a continuous h'(f) profile via ``_build_hp_profile``
        (E+F trace filling with tiered fallbacks — see that method's docstring).

        The singularity at f → foF2 is removed with the substitution
        f = foF2 · sin θ, giving

            hmF2 = (2/π) ∫₀^{π/2}  h'(foF2 · sin θ)  dθ

        which is integrated by Gauss-Legendre quadrature.

        Parameters
        ----------
        f_F, hp_F   : F2 Viterbi trace arrays (MHz, km).
        foF2        : F2 critical frequency (MHz).
        f_E, hp_E   : E-layer Viterbi trace arrays (MHz, km); None if absent.
        foE, hpE    : E-layer scaled parameters from IonoscaleResult; None if absent.
        sza_deg     : Solar zenith angle [°] — controls night/day fallback branch.
        r12         : 12-month smoothed sunspot number — used in Chapman foE model.
        n_e_min     : Minimum E-trace points required for "good E trace" branch.
        n_quad      : Gauss-Legendre quadrature order (64 is sufficient).

        Returns
        -------
        hmF2 in km, or np.nan if insufficient data.
        """
        if foF2 <= 0 or len(f_F) < 3:
            return np.nan

        f_E_arr  = np.asarray(f_E,  dtype=float) if f_E  is not None else None
        hp_E_arr = np.asarray(hp_E, dtype=float) if hp_E is not None else None

        try:
            f_grid, hp_grid = cls._build_hp_profile(
                np.asarray(f_F,  dtype=float),
                np.asarray(hp_F, dtype=float),
                foF2, f_E_arr, hp_E_arr, foE, hpE, sza_deg, r12, n_e_min,
            )
        except Exception as exc:
            logger.warning(f"abel_inversion: _build_hp_profile failed — {exc}")
            return np.nan

        from scipy.interpolate import interp1d
        hp_interp = interp1d(
            f_grid, hp_grid, kind="linear",
            bounds_error=False, fill_value=(hp_grid[0], hp_grid[-1]),
        )

        # Gauss-Legendre quadrature on θ ∈ [0, π/2]
        # f = foF2·sin θ  →  singularity-free integrand = h'(foF2·sinθ)
        from numpy.polynomial.legendre import leggauss
        xi, wi = leggauss(n_quad)
        theta  = (xi + 1.0) * (np.pi / 4.0)   # map [-1,1] → [0, π/2]
        w      = wi * (np.pi / 4.0)
        f_samp = foF2 * np.sin(theta)

        hmF2 = float((2.0 / np.pi) * np.dot(w, hp_interp(f_samp)))
        return max(hmF2, 90.0)
