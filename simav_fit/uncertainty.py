"""Covariance, autocorrelation-adjusted uncertainties, correlation matrix, and calibration
uncertainty propagation (tau_RC, d, p, T) for SIMAV-Fit (Audit A03 E2, A3 & A6)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from shared.circuit import apply_rc_circuit_filter, rc_time_constant_s
from shared.grid import CylindricalGrid
from simav_fit.model import (
    FidelitySpec,
    ForwardModel,
    PARAM_REGISTRY,
    apply_params_to_config,
    unpack_params,
)
from simav_fit.objective import evaluate_multi_trace_residuals
from simav_fit.preprocess import PreprocessedTrace, estimate_lag1_autocorrelation


@dataclass
class UncertaintySummary:
    """Parameter covariance, statistical uncertainties, correlation matrix, and calibration bias."""

    param_names: Tuple[str, ...]
    cov_x: np.ndarray                    # Covariance in optimization space x
    sigma_x: np.ndarray                  # 1-sigma in optimization space x
    sigma_phys: Dict[str, float]         # 1-sigma in physical units
    corr_matrix: np.ndarray              # p x p correlation matrix
    chi2: float
    dof: int
    chi2_red: float
    rho1_effective: float
    autocorr_inflation_scalar: float
    calibration_shifts: Dict[str, Dict[str, float]]  # calib_name -> {param_name: induced_shift_phys}
    sigma_total_phys: Dict[str, float]   # quadrature of statistical + calibration uncertainties


def _ar1_quadratic_form(J_block: np.ndarray, rho: float) -> np.ndarray:
    """
    Compute exact O(p^2 * N) matrix product J^T * Sigma(rho) * J where Sigma_{ij} = rho^{|i-j|},
    avoiding any O(N^2) matrix allocation.
    """
    if abs(rho) < 1.0e-12 or J_block.shape[0] <= 1:
        return J_block.T @ J_block
    n, p = J_block.shape
    # Forward pass: f[i] = sum_{j < i} rho^{i-j} J[j] => f[i] = rho * (f[i-1] + J[i-1])
    # Exact identity: (Sigma @ J)[i] = J[i] + f[i] + b[i], where b is the reverse pass.
    fwd = np.zeros_like(J_block)
    bwd = np.zeros_like(J_block)
    for i in range(1, n):
        fwd[i] = rho * (fwd[i - 1] + J_block[i - 1])
    for i in range(n - 2, -1, -1):
        bwd[i] = rho * (bwd[i + 1] + J_block[i + 1])
    SJ = J_block + fwd + bwd
    return J_block.T @ SJ


def compute_uncertainties(
    x_opt: np.ndarray,
    jac: np.ndarray,
    residuals: np.ndarray,
    param_names: Sequence[str],
    trace_lengths: Sequence[int],
    *,
    pretrigger_rho1s: Optional[Sequence[float]] = None,
) -> UncertaintySummary:
    """
    Compute (J^T J)^-1 covariance scaled by chi2/dof and adjusted via exact AR(1) sandwich
    for correlated noise (Audit A03 E2-2 & A3).
    """
    n_res, n_p = jac.shape
    dof = max(1, n_res - n_p)
    chi2 = float(np.dot(residuals, residuals))
    chi2_red = chi2 / float(dof)

    jtj = jac.T @ jac
    try:
        jtj_inv = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        jtj_inv = np.linalg.pinv(jtj)

    # Estimate effective lag-1 autocorrelation per trace from pretrigger & post-fit residuals
    rho_list: List[float] = []
    offset = 0
    meat = np.zeros((n_p, n_p), dtype=np.float64)
    for k, n_k in enumerate(trace_lengths):
        r_blk = residuals[offset : offset + n_k]
        J_blk = jac[offset : offset + n_k, :]
        offset += n_k
        rho_res = estimate_lag1_autocorrelation(r_blk)
        rho_pre = float(pretrigger_rho1s[k]) if (pretrigger_rho1s is not None and k < len(pretrigger_rho1s)) else 0.0
        # Use residual autocorrelation when significant (>0.15) or pretrigger autocorrelation (>0.15)
        rho_eff = max(rho_res, rho_pre)
        if rho_eff < 0.15:
            rho_eff = 0.0
        rho_list.append(rho_eff)
        meat += _ar1_quadratic_form(J_blk, rho_eff)

    # Include any trailing prior rows (uncorrelated)
    if offset < n_res:
        J_tail = jac[offset:, :]
        meat += J_tail.T @ J_tail

    rho_summary = float(max(rho_list)) if rho_list else 0.0
    infl_scalar = float((1.0 + rho_summary) / max(1.0 - rho_summary, 0.05))

    if rho_summary > 0.0:
        cov_x = chi2_red * (jtj_inv @ meat @ jtj_inv)
    else:
        cov_x = chi2_red * jtj_inv

    # Symmetrize and guard numerical diagonal positivity
    cov_x = 0.5 * (cov_x + cov_x.T)
    sigma_x = np.sqrt(np.maximum(np.diag(cov_x), 1.0e-30))
    corr = cov_x / np.outer(sigma_x, sigma_x)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    phys = unpack_params(x_opt, param_names)
    sigma_phys: Dict[str, float] = {}
    for i, pname in enumerate(param_names):
        spec = PARAM_REGISTRY[pname]
        if spec.transform == "log":
            sigma_phys[pname] = float(phys[pname] * sigma_x[i])
        else:
            sigma_phys[pname] = float(sigma_x[i])

    return UncertaintySummary(
        param_names=tuple(param_names),
        cov_x=cov_x,
        sigma_x=sigma_x,
        sigma_phys=sigma_phys,
        corr_matrix=corr,
        chi2=chi2,
        dof=dof,
        chi2_red=chi2_red,
        rho1_effective=rho_summary,
        autocorr_inflation_scalar=infl_scalar,
        calibration_shifts={},
        sigma_total_phys=dict(sigma_phys),
    )


def propagate_calibration_uncertainties(
    uncertainty: UncertaintySummary,
    x_opt: np.ndarray,
    jac: np.ndarray,
    model: ForwardModel,
    traces: Sequence[PreprocessedTrace],
    fidelity: FidelitySpec,
    calibrations: Dict[str, float],
    *,
    defects: Optional[Sequence[Optional[np.ndarray]]] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    fit_t0: bool = False,
) -> UncertaintySummary:
    """
    Propagate experimental calibration uncertainties (e.g. `tau_rc`, `d`, `p`, `T`) into
    first-order induced parameter biases delta_theta = -(J^T J)^-1 J^T (r(c + dc) - r(c)) (Audit A03 A6).

    `calibrations` maps calibration key -> absolute perturbation delta_c:
      - `"tau_rc"`: delta tau_RC [s] (e.g., +0.20 * tau_rc)
      - `"d"`:      delta gap_d_cm [cm]
      - `"p"`:      delta pressure_torr [Torr]
      - `"T"`:      delta temperature_k [K]
    """
    if not calibrations:
        return uncertainty

    pnames = uncertainty.param_names
    phys = unpack_params(x_opt, pnames)
    t_base, I_base = model.evaluate(x_opt, fidelity)
    r_base, _ = evaluate_multi_trace_residuals(
        traces, t_base, I_base, defects=defects, f_rel=f_rel, fit_baseline=fit_baseline, fit_t0=fit_t0
    )

    jtj = jac.T @ jac
    try:
        jtj_inv = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        jtj_inv = np.linalg.pinv(jtj)
    pinv_j = jtj_inv @ jac.T

    shifts: Dict[str, Dict[str, float]] = {}
    for c_key, dc in calibrations.items():
        if dc == 0.0:
            continue
        pert_cfg = copy.deepcopy(model.base_cfg)
        tau_fixed_pert = model.tau_rc_fixed_s
        if c_key == "tau_rc":
            if tau_fixed_pert is None:
                grid = CylindricalGrid(pert_cfg.mesh, pert_cfg.laser.diameter_m)
                tau0, _ = rc_time_constant_s(pert_cfg.circuit, grid.r_elec, grid.d)
                tau_fixed_pert = tau0 + float(dc)
            else:
                tau_fixed_pert = float(tau_fixed_pert) + float(dc)
        elif c_key == "d":
            pert_cfg.mesh.gap_d_cm += float(dc)
        elif c_key == "p":
            pert_cfg.swarm.pressure_torr += float(dc)
        elif c_key == "T":
            pert_cfg.swarm.temperature_k += float(dc)
        else:
            raise ValueError(f"Unsupported calibration uncertainty key: {c_key!r}")

        pert_model = ForwardModel(
            pert_cfg,
            pnames,
            tau_rc_fixed_s=tau_fixed_pert,
            tau_amp_s=model.tau_amp_s,
            couple_dt_to_dl=model.couple_dt_to_dl,
            t_end_ns_override=model.t_end_ns_override,
        )
        t_p, I_p = pert_model.evaluate(x_opt, fidelity, use_cache=False)
        r_p, _ = evaluate_multi_trace_residuals(
            traces, t_p, I_p, defects=defects, f_rel=f_rel, fit_baseline=fit_baseline, fit_t0=fit_t0
        )
        # First-order Gauss-Newton induced parameter shift:
        # r_fit(x + dx; c + dc) = r(x; c) + dr_c + J dx = 0  =>  dx = -(J^T J)^-1 J^T (r_p - r_base)
        dx = -(pinv_j @ (r_p - r_base))
        p_shifts: Dict[str, float] = {}
        for i, pname in enumerate(pnames):
            spec = PARAM_REGISTRY[pname]
            if spec.transform == "log":
                p_shifts[pname] = float(phys[pname] * (np.exp(dx[i]) - 1.0))
            else:
                p_shifts[pname] = float(dx[i])
        shifts[c_key] = p_shifts

    uncertainty.calibration_shifts = shifts
    tot: Dict[str, float] = {}
    for pname in pnames:
        var = uncertainty.sigma_phys[pname] ** 2
        for c_shifts in shifts.values():
            var += c_shifts.get(pname, 0.0) ** 2
        tot[pname] = float(np.sqrt(var))
    uncertainty.sigma_total_phys = tot
    return uncertainty
