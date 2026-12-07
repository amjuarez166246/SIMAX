"""Weighted residual objective with per-trace linear variable projection (A_k, b_k),
1D Brent t0 alignment on interpolated model, Gaussian tau_RC prior, and Durbin-Watson diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize_scalar

from simav_fit.preprocess import PreprocessedTrace


@dataclass
class TraceFitSummary:
    """Per-trace nuisance parameters and residual diagnostics at a given physical vector x."""

    name: str
    amplitude: float
    baseline: float
    t0_s: float
    durbin_watson: float
    systematic_residual_warning: bool
    chi2: float
    n_fit_points: int
    model_on_trace: np.ndarray
    residuals_all: np.ndarray       # (I - A*m - b) / s_i on ALL points (including masked!)
    residuals_fit: np.ndarray       # weighted residuals on kept points only


def durbin_watson_statistic(residuals: np.ndarray) -> float:
    """Compute Durbin-Watson statistic DW = sum((r[i+1]-r[i])^2) / sum(r^2). DW < 1 flags systematic bias."""
    r = np.asarray(residuals, dtype=np.float64)
    if r.size < 3:
        return 2.0
    denom = float(np.dot(r, r))
    if denom <= 1.0e-30:
        return 2.0
    diff = np.diff(r)
    return float(np.dot(diff, diff) / denom)


def _solve_linear_vp(
    m: np.ndarray,
    y: np.ndarray,
    w_inv_s2: np.ndarray,
    fit_baseline: bool,
) -> Tuple[float, float]:
    """Analytical weighted linear least squares for amplitude A (and optional baseline b)."""
    if not fit_baseline:
        denom = float(np.dot(w_inv_s2 * m, m))
        if denom <= 1.0e-30:
            return 1.0, 0.0
        return float(np.dot(w_inv_s2 * m, y) / denom), 0.0
    s00 = float(np.dot(w_inv_s2 * m, m))
    s01 = float(np.dot(w_inv_s2, m))
    s11 = float(np.sum(w_inv_s2))
    r0 = float(np.dot(w_inv_s2 * m, y))
    r1 = float(np.dot(w_inv_s2, y))
    det = s00 * s11 - s01 * s01
    if abs(det) <= 1.0e-30 * max(s00 * s11, 1.0):
        A = r0 / max(s00, 1.0e-30)
        return float(A), 0.0
    A = (s11 * r0 - s01 * r1) / det
    b = (s00 * r1 - s01 * r0) / det
    return float(A), float(b)


def evaluate_trace_projection(
    trace: PreprocessedTrace,
    t_sim: np.ndarray,
    I_sim: np.ndarray,
    *,
    defect_on_trace: Optional[np.ndarray] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
) -> TraceFitSummary:
    """
    Evaluate model on a single trace with exact linear variable projection (A, b) and optional
    1D Brent search for time shift t0 on interpolated model (zero extra PDE simulations).
    """
    keep = trace.mask_keep
    y_all = trace.current_a
    t_all = trace.time_s
    w_keep = trace.weights[keep]
    y_keep = y_all[keep]
    sig2 = float(trace.sigma_a) ** 2

    def _model_shifted(t0_val: float) -> np.ndarray:
        m = np.interp(t_all - t0_val, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))
        if defect_on_trace is not None:
            m = m + defect_on_trace
        return m

    def _project_and_score(t0_val: float) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        m_all = _model_shifted(t0_val)
        m_keep = m_all[keep]
        # Initial scale using data envelope, then 1 IRLS refinement using projected model A*m
        s2_init = sig2 + (f_rel * np.abs(y_keep)) ** 2
        w_inv_s2 = (w_keep ** 2) / np.maximum(s2_init, 1.0e-30)
        A, b = _solve_linear_vp(m_keep, y_keep, w_inv_s2, fit_baseline=fit_baseline)
        if f_rel > 0.0:
            s2_ref = sig2 + (f_rel * np.abs(A * m_keep)) ** 2
            w_inv_s2 = (w_keep ** 2) / np.maximum(s2_ref, 1.0e-30)
            A, b = _solve_linear_vp(m_keep, y_keep, w_inv_s2, fit_baseline=fit_baseline)
        pred_all = A * m_all + b
        s_all = np.sqrt(sig2 + (f_rel * np.abs(A * m_all)) ** 2)
        res_all = (y_all - pred_all) / np.maximum(s_all, 1.0e-30)
        res_fit = w_keep * res_all[keep]
        chi2 = float(np.dot(res_fit, res_fit))
        return chi2, A, b, pred_all, res_all, res_fit

    t0_best = 0.0
    if fit_t0:
        opt = minimize_scalar(
            lambda t0_v: _project_and_score(float(t0_v))[0],
            bounds=t0_bounds_s,
            method="bounded",
            options={"xatol": 1.0e-12, "maxiter": 40},
        )
        t0_best = float(opt.x)

    chi2, A, b, pred_all, res_all, res_fit = _project_and_score(t0_best)
    dw = durbin_watson_statistic(res_fit)
    return TraceFitSummary(
        name=trace.name,
        amplitude=A,
        baseline=b,
        t0_s=t0_best,
        durbin_watson=dw,
        systematic_residual_warning=(dw < 1.0),
        chi2=chi2,
        n_fit_points=int(np.sum(keep)),
        model_on_trace=pred_all,
        residuals_all=res_all,
        residuals_fit=res_fit,
    )


def evaluate_multi_trace_residuals(
    traces: Sequence[PreprocessedTrace],
    t_sim: np.ndarray,
    I_sim: np.ndarray,
    *,
    defects: Optional[Sequence[Optional[np.ndarray]]] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_value_s: Optional[float] = None,
    tau_rc_prior: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, List[TraceFitSummary]]:
    """Evaluate stacked weighted residuals across 1 or more traces + optional Gaussian tau_RC prior."""
    summaries: List[TraceFitSummary] = []
    res_blocks: List[np.ndarray] = []
    for k, tr in enumerate(traces):
        dk = defects[k] if defects is not None else None
        s = evaluate_trace_projection(
            tr,
            t_sim,
            I_sim,
            defect_on_trace=dk,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
        )
        summaries.append(s)
        res_blocks.append(s.residuals_fit)

    if tau_rc_prior is not None and tau_rc_value_s is not None:
        mu_tau, sig_tau = tau_rc_prior
        if sig_tau > 0.0:
            res_blocks.append(np.array([(float(tau_rc_value_s) - float(mu_tau)) / float(sig_tau)], dtype=np.float64))

    return np.concatenate(res_blocks), summaries
