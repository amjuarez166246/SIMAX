"""Preprocessing for SIMAV-Fit: pretrigger baseline/sigma, noise autocorrelation, artifact masks,
blank-shot subtraction, and decade/phase weighting (Audit A03 E2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple
import warnings
import numpy as np

from simav_fit.io import TraceData


@dataclass
class PreprocessedTrace:
    """Preprocessed trace ready for objective evaluation."""

    name: str
    time_s: np.ndarray
    current_a: np.ndarray
    raw_current_a: np.ndarray
    baseline_a: float
    sigma_a: float
    rho1_pretrigger: float
    autocorr_inflation: float
    tau_corr_s: float
    mask_keep: np.ndarray
    weights: np.ndarray
    blank_subtracted: bool
    phase_weight: float
    sha256: str
    n_saturated_points: int = 0
    pretrigger_slope_as: float = 0.0
    pretrigger_slope_se_as: float = 0.0
    baseline_drift_warning: bool = False
    baseline_model: str = "auto"
    saturation_level_declared: bool = False
    saturation_level_a: Optional[float] = None
    saturation_margin: float = 0.02


def detect_saturated_samples(
    current_a: np.ndarray,
    *,
    min_run: int = 3,
    saturation_bounds_a: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Detect clipped/saturated oscilloscope samples (Audit A04 G2):
      - >= `min_run` consecutive samples equal to the trace max or min (within 1e-12 rel tol), OR
      - samples reaching/exceeding explicit user-supplied `saturation_bounds_a = (lo, hi)`.
    """
    y = np.asarray(current_a, dtype=np.float64)
    sat = np.zeros(y.size, dtype=bool)
    if y.size < min_run:
        return sat

    if saturation_bounds_a is not None:
        lo, hi = float(saturation_bounds_a[0]), float(saturation_bounds_a[1])
        tol_hi = 1.0e-12 * max(abs(hi), 1.0e-30)
        tol_lo = 1.0e-12 * max(abs(lo), 1.0e-30)
        sat |= (y >= hi - tol_hi) | (y <= lo + tol_lo)
        return sat

    y_max = float(np.max(y))
    y_min = float(np.min(y))
    if y_max - y_min <= 1.0e-30:
        return sat

    for extreme in (y_max, y_min):
        tol = 1.0e-12 * max(abs(extreme), 1.0e-30)
        at_ext = np.abs(y - extreme) <= tol
        # Identify contiguous runs of length >= min_run
        i = 0
        n = y.size
        while i < n:
            if at_ext[i]:
                j = i + 1
                while j < n and at_ext[j]:
                    j += 1
                if (j - i) >= min_run:
                    sat[i:j] = True
                i = j
            else:
                i += 1
    return sat


def estimate_lag1_autocorrelation(x: np.ndarray) -> float:
    """Sample lag-1 autocorrelation coefficient clipped to (-0.98, 0.98)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr - np.mean(arr)
    if arr.size < 4:
        return 0.0
    denom = float(np.dot(arr, arr))
    if denom <= 1.0e-30:
        return 0.0
    rho1 = float(np.dot(arr[:-1], arr[1:]) / denom)
    return float(np.clip(rho1, -0.98, 0.98))


def estimate_baseline_and_noise(
    time_s: np.ndarray,
    current_a: np.ndarray,
    pretrigger_window_s: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float, float, float]:
    """
    Estimate (baseline_a, sigma_a, rho1, autocorr_inflation, tau_corr_s) from pretrigger samples.

    If `pretrigger_window_s` is None and no `t < 0` samples exist, falls back to robust high-frequency
    first-difference MAD noise estimation (with baseline=0.0 so variable projection fits any offset).
    """
    t = np.asarray(time_s, dtype=np.float64)
    y = np.asarray(current_a, dtype=np.float64)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0e-9

    if pretrigger_window_s is not None:
        t0, t1 = pretrigger_window_s
        sel = (t >= t0) & (t <= t1)
    else:
        sel = t < 0.0

    if int(np.sum(sel)) >= 8:
        seg = y[sel]
        baseline = float(np.median(seg))
        resid = seg - baseline
        sigma = float(np.std(resid, ddof=1))
        rho1 = estimate_lag1_autocorrelation(resid)
    else:
        # Robust difference estimator when trace starts at t >= 0 without pretrigger
        baseline = 0.0
        dy = np.diff(y)
        mad = float(np.median(np.abs(dy - np.median(dy))))
        sigma = max(mad / (0.67448975 * np.sqrt(2.0)), float(np.std(dy)) / np.sqrt(2.0), 1.0e-15)
        rho1 = 0.0

    sigma = max(sigma, 1.0e-15)
    rho_pos = max(0.0, rho1) if rho1 > 0.05 else 0.0
    inflation = float((1.0 + rho_pos) / max(1.0 - rho_pos, 0.05))
    tau_corr_s = float(-dt / np.log(rho_pos)) if rho_pos > 0.05 else 0.0
    return baseline, sigma, rho1, inflation, tau_corr_s


def build_artifact_mask(
    time_s: np.ndarray,
    mask_windows_s: List[Tuple[float, float]],
    *,
    exclude_pretrigger: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Return boolean mask `True` for samples included in fit and `False` inside masked artifact windows."""
    t = np.asarray(time_s, dtype=np.float64)
    keep = np.ones(t.size, dtype=bool)
    for a, b in mask_windows_s:
        keep &= ~((t >= a) & (t <= b))
    if exclude_pretrigger is not None:
        t0, t1 = exclude_pretrigger
        keep &= ~((t >= t0) & (t <= t1))
    return keep


def subtract_blank_shot(
    time_s: np.ndarray,
    current_a: np.ndarray,
    blank: TraceData,
    *,
    align_shift_s: float = 0.0,
) -> np.ndarray:
    """Subtract an aligned HV-off blank laser shot (for trigger/RFI artifact cancellation)."""
    b_interp = np.interp(time_s - align_shift_s, blank.time_s, blank.current_a, left=0.0, right=0.0)
    return current_a - b_interp


def compute_weights(
    time_s: np.ndarray,
    mask_keep: np.ndarray,
    *,
    mode: Literal["uniform", "decade_balanced"] = "uniform",
    phase_weight: float = 1.0,
) -> np.ndarray:
    """Compute per-sample residual weights (normalized RMS=1 over kept points, scaled by phase_weight)."""
    t = np.asarray(time_s, dtype=np.float64)
    w = np.zeros(t.size, dtype=np.float64)
    idx = np.where(mask_keep)[0]
    if idx.size == 0:
        raise ValueError("All trace samples were masked out; cannot fit empty trace.")

    if mode == "uniform":
        w[idx] = 1.0
    elif mode == "decade_balanced":
        # Equal total weight per log10(time) decade so long microsecond ionic tails don't drown out ns electrons
        t_pos = np.maximum(t[idx], 1.0e-11)
        log_t = np.log10(t_pos)
        dec_min = float(np.floor(np.min(log_t)))
        dec_max = float(np.ceil(np.max(log_t)))
        n_dec = max(1, int(round(dec_max - dec_min)))
        edges = np.linspace(dec_min, dec_min + n_dec, n_dec + 1)
        w_sub = np.ones(idx.size, dtype=np.float64)
        for k in range(n_dec):
            in_bin = (log_t >= edges[k]) & (log_t < edges[k + 1] + (1e-9 if k == n_dec - 1 else 0.0))
            cnt = int(np.sum(in_bin))
            if cnt > 0:
                w_sub[in_bin] = 1.0 / np.sqrt(float(cnt))
        # Normalize so mean(w_sub^2) == 1
        w_sub /= max(float(np.sqrt(np.mean(w_sub ** 2))), 1.0e-30)
        w[idx] = w_sub
    else:
        raise ValueError(f"Unknown weighting mode: {mode!r}")

    w[idx] *= float(phase_weight)
    return w


def estimate_pretrigger_slope(
    time_s: np.ndarray,
    current_a: np.ndarray,
    pretrigger_window_s: Optional[Tuple[float, float]] = None,
    post_transit_window_s: Optional[Tuple[float, float]] = None,
    autocorr_inflation: float = 1.0,
) -> Tuple[float, float]:
    """Estimate linear baseline slope [A/s] and its autocorrelation-adjusted standard error [A/s]."""
    t = np.asarray(time_s, dtype=np.float64)
    y = np.asarray(current_a, dtype=np.float64)
    if pretrigger_window_s is not None:
        sel = (t >= pretrigger_window_s[0]) & (t <= pretrigger_window_s[1])
    else:
        sel = t < 0.0
    if post_transit_window_s is not None:
        sel = sel | ((t >= post_transit_window_s[0]) & (t <= post_transit_window_s[1]))
    n_s = int(np.sum(sel))
    if n_s < 8:
        return 0.0, 0.0
    ts = t[sel]
    ys = y[sel]
    tc = ts - float(np.mean(ts))
    sxx = float(np.dot(tc, tc))
    if sxx <= 1.0e-30:
        return 0.0, 0.0
    slope = float(np.dot(tc, ys - float(np.mean(ys))) / sxx)
    resid = ys - (float(np.mean(ys)) + slope * tc)
    s2 = float(np.dot(resid, resid) / max(n_s - 2, 1))
    se = float(np.sqrt(max(s2 / sxx, 0.0) * max(1.0, autocorr_inflation)))
    return slope, se


def preprocess_trace(
    trace: TraceData,
    *,
    weight_mode: Literal["uniform", "decade_balanced"] = "uniform",
    subtract_pretrigger_baseline: bool = True,
    exclude_negative_times: bool = True,
    baseline_model: Literal["auto", "constant", "linear"] = "auto",
    post_transit_window_s: Optional[Tuple[float, float]] = None,
    auto_mask_saturation: bool = True,
    saturation_bounds_a: Optional[Tuple[float, float]] = None,
    saturation_level_a: Optional[float] = None,
    saturation_margin: float = 0.02,
) -> PreprocessedTrace:
    """Run full preprocessing pipeline on a single TraceData (with G2 saturation & drift checks)."""
    raw = trace.current_a.copy()
    y = raw.copy()
    blank_sub = False
    if trace.blank_trace is not None:
        y = subtract_blank_shot(trace.time_s, y, trace.blank_trace)
        blank_sub = True

    baseline, sigma, rho1, inflation, tau_corr = estimate_baseline_and_noise(
        trace.time_s, y, pretrigger_window_s=trace.pretrigger_window_s
    )
    if trace.sigma_override_a is not None:
        sigma = float(trace.sigma_override_a)

    slope_as, slope_se_as = estimate_pretrigger_slope(
        trace.time_s,
        y,
        pretrigger_window_s=trace.pretrigger_window_s,
        post_transit_window_s=post_transit_window_s,
        autocorr_inflation=inflation,
    )
    drift_warn = bool(
        baseline_model == "constant"
        and slope_se_as > 0.0
        and abs(slope_as) > 3.0 * slope_se_as
    )
    if drift_warn:
        warnings.warn(
            f"Trace '{trace.name}': statistically significant linear baseline drift detected in pretrigger "
            f"(slope={slope_as:.3e} +/- {slope_se_as:.3e} A/s, > 3 sigma) while baseline_model='constant'. "
            "Consider passing baseline_model='linear' (--baseline linear).",
            UserWarning,
            stacklevel=2,
        )

    if subtract_pretrigger_baseline and baseline != 0.0:
        y = y - baseline

    keep = build_artifact_mask(
        trace.time_s,
        trace.mask_windows_s,
        exclude_pretrigger=trace.pretrigger_window_s,
    )
    if exclude_negative_times:
        keep &= (trace.time_s >= -1.0e-15)

    eff_sat_bounds = saturation_bounds_a
    sat_declared = saturation_bounds_a is not None
    if saturation_level_a is not None:
        sat_lvl = float(saturation_level_a)
        sat_m = float(saturation_margin)
        if sat_lvl <= 0.0:
            raise ValueError(f"saturation_level_a must be positive, got {sat_lvl}.")
        if not (0.0 <= sat_m < 1.0):
            raise ValueError(f"saturation_margin must be in [0, 1), got {sat_m}.")
        thresh = sat_lvl * (1.0 - sat_m)
        eff_sat_bounds = (-thresh, thresh)
        sat_declared = True

    n_sat = 0
    if auto_mask_saturation:
        sat_mask = detect_saturated_samples(raw, saturation_bounds_a=eff_sat_bounds)
        n_sat = int(np.sum(sat_mask))
        if n_sat > 0:
            keep &= ~sat_mask
            warnings.warn(
                f"Trace '{trace.name}': detected and automatically masked {n_sat} saturated/clipped samples.",
                UserWarning,
                stacklevel=2,
            )

    weights = compute_weights(trace.time_s, keep, mode=weight_mode, phase_weight=trace.phase_weight)
    return PreprocessedTrace(
        name=trace.name,
        time_s=trace.time_s.copy(),
        current_a=y,
        raw_current_a=raw,
        baseline_a=baseline,
        sigma_a=sigma,
        rho1_pretrigger=rho1,
        autocorr_inflation=inflation,
        tau_corr_s=tau_corr,
        mask_keep=keep,
        weights=weights,
        blank_subtracted=blank_sub,
        phase_weight=trace.phase_weight,
        sha256=trace.sha256,
        n_saturated_points=n_sat,
        pretrigger_slope_as=slope_as,
        pretrigger_slope_se_as=slope_se_as,
        baseline_drift_warning=drift_warn,
        baseline_model=baseline_model,
        saturation_level_declared=sat_declared,
        saturation_level_a=float(saturation_level_a) if saturation_level_a is not None else None,
        saturation_margin=float(saturation_margin),
    )
