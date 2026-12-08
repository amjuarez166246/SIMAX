"""Weighted residual objective with per-trace linear variable projection (A_k, b_k),
1D Brent t0 alignment on interpolated model, Gaussian tau_RC prior, and Durbin-Watson diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple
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
    residuals_all: np.ndarray       # (I - A*m - b(t)) / s_i on ALL points (including masked!)
    residuals_fit: np.ndarray       # weighted residuals on kept points only
    baseline_slope_as: float = 0.0
    durbin_watson_raw: float = 2.0
    dw_threshold: float = 1.0
    t0_at_bound_warning: bool = False
    possible_partial_saturation: bool = False


def durbin_watson_threshold(
    n_fit_points: int,
    *,
    dw_k: float = 3.0,
    autocorr_inflation: float = 1.0,
) -> float:
    """Statistical lower threshold for Durbin-Watson residual warning (Audit A05 H3):
        DW_thresh = max(0.5, 2.0 - k * 2 / sqrt(N_eff)),
    where N_eff = max(4, N_fit / autocorr_inflation) accounts for effective independent sample size."""
    n_eff = max(4.0, float(max(n_fit_points, 1)) / max(1.0, float(autocorr_inflation)))
    return float(max(0.5, 2.0 - float(dw_k) * 2.0 / np.sqrt(n_eff)))


def _detect_possible_partial_saturation(
    trace: PreprocessedTrace,
    pred_all: np.ndarray,
    res_all: np.ndarray,
    f_rel: float,
) -> bool:
    """
    Detect possible partial saturation in averaged waveforms when no explicit digitizer
    saturation level was declared (Audit A05 H2):
      1. Anomalously flat top plateau in the data (longest contiguous run >= 6 samples
         within 1 sigma of max(y[t >= 0])); AND
      2. Incompatible model curvature / systematic top compression on kept samples:
         autocorrelation-adjusted mean top residual z_top <= -3.5 AND peak model overshoot
         above kept top samples >= 2.5 sigma.
    """
    if trace.saturation_level_declared:
        return False
    keep = trace.mask_keep
    n_keep = int(np.sum(keep))
    if n_keep < 20:
        return False
    sig = max(float(trace.sigma_a), 1.0e-30)

    pos = trace.time_s >= 0.0
    y_pos = trace.current_a[pos]
    if y_pos.size < 10:
        return False
    y_max_pos = float(np.max(y_pos))
    near_top = y_pos >= (y_max_pos - sig)
    max_run = cur = 0
    for flag in near_top:
        if flag:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    if max_run < 6:
        return False

    y_k = trace.current_a[keep]
    p_k = pred_all[keep]
    r_k = res_all[keep]
    k_top = min(40, max(6, n_keep // 10))
    idx_top = np.argsort(p_k)[-k_top:]
    mean_r_top = float(np.mean(r_k[idx_top]))
    infl = max(1.0, float(trace.autocorr_inflation))
    se_top = float(np.sqrt(infl / float(k_top)))
    z_top = mean_r_top / max(se_top, 1.0e-30)

    y_k_max = float(np.max(y_k))
    top_band = y_k >= (y_k_max - 2.0 * sig)
    if not np.any(top_band):
        return False
    s_band = np.sqrt(sig * sig + (float(f_rel) * np.abs(p_k[top_band])) ** 2)
    max_dep_top = float(np.max((p_k[top_band] - y_k[top_band]) / np.maximum(s_band, 1.0e-30)))
    return bool(z_top <= -3.5 and max_dep_top >= 2.5)


def durbin_watson_statistic(residuals: np.ndarray, *, rho_prewhiten: float = 0.0) -> float:
    """Compute Durbin-Watson statistic DW = sum((r[i+1]-r[i])^2) / sum(r^2).
    When `rho_prewhiten > 0`, prewhitens via r_tilde[i] = (r[i] - rho*r[i-1]) / sqrt(1 - rho^2) (A04 G2)."""
    r = np.asarray(residuals, dtype=np.float64)
    if r.size < 4:
        return 2.0
    if rho_prewhiten > 0.10:
        rho = float(min(rho_prewhiten, 0.98))
        r = (r[1:] - rho * r[:-1]) / np.sqrt(1.0 - rho * rho)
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
    baseline_model: Literal["constant", "linear"] = "constant",
    t_norm: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Analytical weighted linear least squares for amplitude A and constant/linear baseline (b0, b1)."""
    if not fit_baseline:
        denom = float(np.dot(w_inv_s2 * m, m))
        if denom <= 1.0e-30:
            return 1.0, 0.0, 0.0
        return float(np.dot(w_inv_s2 * m, y) / denom), 0.0, 0.0

    if baseline_model == "linear" and t_norm is not None:
        sw = np.sqrt(np.maximum(w_inv_s2, 0.0))
        X = np.column_stack([m * sw, sw, t_norm * sw])
        yw = y * sw
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        return float(coef[0]), float(coef[1]), float(coef[2])

    s00 = float(np.dot(w_inv_s2 * m, m))
    s01 = float(np.dot(w_inv_s2, m))
    s11 = float(np.sum(w_inv_s2))
    r0 = float(np.dot(w_inv_s2 * m, y))
    r1 = float(np.dot(w_inv_s2, y))
    det = s00 * s11 - s01 * s01
    if abs(det) <= 1.0e-30 * max(s00 * s11, 1.0):
        A = r0 / max(s00, 1.0e-30)
        return float(A), 0.0, 0.0
    A = (s11 * r0 - s01 * r1) / det
    b = (s00 * r1 - s01 * r0) / det
    return float(A), float(b), 0.0


def evaluate_trace_projection(
    trace: PreprocessedTrace,
    t_sim: np.ndarray,
    I_sim: np.ndarray,
    *,
    defect_on_trace: Optional[np.ndarray] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    baseline_model: Literal["constant", "linear"] = "constant",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    dw_k: float = 3.0,
) -> TraceFitSummary:
    """
    Evaluate model on a single trace with exact linear variable projection (A, b0, [b1]) and optional
    coarse cross-correlation + 1D Brent search for time shift t0 (zero extra PDE simulations).
    """
    keep = trace.mask_keep
    y_all = trace.current_a
    t_all = trace.time_s
    t_span = max(float(t_all[-1] - t_all[0]), 1.0e-30)
    t_norm_all = (t_all - float(t_all[0])) / t_span
    t_norm_keep = t_norm_all[keep]
    w_keep = trace.weights[keep]
    y_keep = y_all[keep]
    sig2 = float(trace.sigma_a) ** 2

    def _model_shifted(t0_val: float) -> np.ndarray:
        m = np.interp(t_all - t0_val, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))
        if defect_on_trace is not None:
            m = m + defect_on_trace
        return m

    def _project_and_score(t0_val: float) -> Tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray]:
        m_all = _model_shifted(t0_val)
        m_keep = m_all[keep]
        s2_init = sig2 + (f_rel * np.abs(y_keep)) ** 2
        w_inv_s2 = (w_keep ** 2) / np.maximum(s2_init, 1.0e-30)
        A, b0, b1 = _solve_linear_vp(
            m_keep, y_keep, w_inv_s2, fit_baseline=fit_baseline, baseline_model=baseline_model, t_norm=t_norm_keep
        )
        if f_rel > 0.0:
            s2_ref = sig2 + (f_rel * np.abs(A * m_keep)) ** 2
            w_inv_s2 = (w_keep ** 2) / np.maximum(s2_ref, 1.0e-30)
            A, b0, b1 = _solve_linear_vp(
                m_keep, y_keep, w_inv_s2, fit_baseline=fit_baseline, baseline_model=baseline_model, t_norm=t_norm_keep
            )
        pred_all = A * m_all + b0 + b1 * t_norm_all
        s_all = np.sqrt(sig2 + (f_rel * np.abs(A * m_all)) ** 2)
        res_all = (y_all - pred_all) / np.maximum(s_all, 1.0e-30)
        res_fit = w_keep * res_all[keep]
        chi2 = float(np.dot(res_fit, res_fit))
        return chi2, A, b0, b1, pred_all, res_all, res_fit

    t0_best = 0.0
    t0_at_bound = False
    if fit_t0:
        lo_t0, hi_t0 = float(t0_bounds_s[0]), float(t0_bounds_s[1])
        # Coarse grid / cross-correlation bracket across full [lo_t0, hi_t0] before Brent (A04 G2)
        n_grid = 41
        t0_grid = np.linspace(lo_t0, hi_t0, n_grid)
        scores = np.array([_project_and_score(float(tv))[0] for tv in t0_grid], dtype=np.float64)
        idx_min = int(np.argmin(scores))
        b_lo = float(t0_grid[max(0, idx_min - 2)])
        b_hi = float(t0_grid[min(n_grid - 1, idx_min + 2)])
        opt = minimize_scalar(
            lambda t0_v: _project_and_score(float(t0_v))[0],
            bounds=(b_lo, b_hi),
            method="bounded",
            options={"xatol": 1.0e-12, "maxiter": 40},
        )
        t0_best = float(opt.x)
        span_t0 = hi_t0 - lo_t0
        if span_t0 > 0.0 and min(t0_best - lo_t0, hi_t0 - t0_best) <= 0.02 * span_t0:
            t0_at_bound = True

    chi2, A, b0, b1, pred_all, res_all, res_fit = _project_and_score(t0_best)
    n_fit_pts = int(np.sum(keep))
    dw_raw = durbin_watson_statistic(res_fit, rho_prewhiten=0.0)
    dw_eff = durbin_watson_statistic(res_fit, rho_prewhiten=trace.rho1_pretrigger)
    eff_infl = float(trace.autocorr_inflation) if trace.rho1_pretrigger > 0.10 else 1.0
    dw_thresh = durbin_watson_threshold(n_fit_pts, dw_k=dw_k, autocorr_inflation=eff_infl)
    part_sat = _detect_possible_partial_saturation(trace, pred_all, res_all, f_rel)
    return TraceFitSummary(
        name=trace.name,
        amplitude=A,
        baseline=b0,
        t0_s=t0_best,
        durbin_watson=dw_eff,
        systematic_residual_warning=(dw_eff < dw_thresh),
        chi2=chi2,
        n_fit_points=n_fit_pts,
        model_on_trace=pred_all,
        residuals_all=res_all,
        residuals_fit=res_fit,
        baseline_slope_as=b1 / t_span,
        durbin_watson_raw=dw_raw,
        dw_threshold=dw_thresh,
        t0_at_bound_warning=t0_at_bound,
        possible_partial_saturation=part_sat,
    )


def evaluate_multi_trace_residuals(
    traces: Sequence[PreprocessedTrace],
    t_sim: np.ndarray,
    I_sim: np.ndarray,
    *,
    defects: Optional[Sequence[Optional[np.ndarray]]] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    baseline_model: Literal["constant", "linear"] = "constant",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_value_s: Optional[float] = None,
    tau_rc_prior: Optional[Tuple[float, float]] = None,
    dw_k: float = 3.0,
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
            baseline_model=baseline_model,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            dw_k=dw_k,
        )
        summaries.append(s)
        res_blocks.append(s.residuals_fit)

    if tau_rc_prior is not None and tau_rc_value_s is not None:
        mu_tau, sig_tau = tau_rc_prior
        if sig_tau > 0.0:
            res_blocks.append(np.array([(float(tau_rc_value_s) - float(mu_tau)) / float(sig_tau)], dtype=np.float64))

    return np.concatenate(res_blocks), summaries
