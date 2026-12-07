"""Covariance, autocorrelation-adjusted uncertainties, correlation matrix, and calibration
uncertainty propagation (tau_RC, d, p, T) for SIMAV-Fit (Audit A03 E2, A3 & A6)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from shared.circuit import apply_rc_circuit_filter, rc_time_constant_s
from shared.config import SimulationConfig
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
    calibration_methods: Dict[str, str] = field(default_factory=dict)  # calib_name -> linear / nonlinear_refit / ...
    calibrations_applied: Dict[str, float] = field(default_factory=dict)
    reduced_quantities: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def compute_reduced_quantities_uncertainties(
    base_cfg: SimulationConfig,
    params_phys: Dict[str, float],
    uncertainty: UncertaintySummary,
    calibrations: Optional[Dict[str, float]] = None,
    *,
    couple_dt_to_dl: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Propagate statistical uncertainties plus experimental calibration uncertainties
    (analytical delta_p/p, delta_T/T, delta_d/d and fitted shifts from d, tau_RC)
    into reduced swarm quantities: E/N [Td], alpha/N, eta/N, (alpha-eta)/N [1e-21 m^2],
    and N*D_L [1e24 m^-1 s^-1] (Audit A04 G4).
    """
    cal = dict(calibrations or {})
    cfg_f, _ = apply_params_to_config(base_cfg, params_phys, couple_dt_to_dl=couple_dt_to_dl)
    sw = cfg_f.swarm
    N_m3 = float(sw.gas_density_m3)
    p_torr = max(float(sw.pressure_torr), 1.0e-30)
    T_k = max(float(sw.temperature_k), 1.0e-30)
    d_cm = max(float(cfg_f.mesh.gap_d_cm), 1.0e-30)

    dp_rel = float(cal.get("p", 0.0)) / p_torr
    dT_rel = float(cal.get("T", 0.0)) / T_k
    dd_rel = float(cal.get("d", 0.0)) / d_cm

    pnames = uncertainty.param_names
    cov_x = uncertainty.cov_x

    # Exact statistical uncertainties for alpha_cm1 and eta_cm1 from cov_x
    g_alpha = np.zeros(len(pnames), dtype=np.float64)
    g_eta = np.zeros(len(pnames), dtype=np.float64)
    has_net = "net" in pnames
    has_sum = "sum" in pnames
    if has_net and has_sum:
        i_net = pnames.index("net")
        i_sum = pnames.index("sum")
        sum_val = float(params_phys["sum"])
        g_alpha[i_net] = 0.5
        g_alpha[i_sum] = 0.5 * sum_val  # sum is log-transformed
        g_eta[i_net] = -0.5
        g_eta[i_sum] = 0.5 * sum_val
    elif has_net:
        i_net = pnames.index("net")
        if sw.eta_cm1 <= 1.0e-12 and sw.alpha_cm1 > 0.0:
            g_alpha[i_net] = 1.0
        elif sw.alpha_cm1 <= 1.0e-12 and sw.eta_cm1 > 0.0:
            g_eta[i_net] = -1.0
        else:
            g_alpha[i_net] = 0.5
            g_eta[i_net] = -0.5
    elif has_sum:
        i_sum = pnames.index("sum")
        sum_val = float(params_phys["sum"])
        g_alpha[i_sum] = 0.5 * sum_val
        g_eta[i_sum] = 0.5 * sum_val

    sig_alpha_cm1 = float(np.sqrt(max(float(g_alpha @ cov_x @ g_alpha), 0.0))) if len(pnames) else 0.0
    sig_eta_cm1 = float(np.sqrt(max(float(g_eta @ cov_x @ g_eta), 0.0))) if len(pnames) else 0.0
    sig_net_cm1 = float(uncertainty.sigma_phys.get("net", 0.0))
    sig_dl_cm2s = float(uncertainty.sigma_phys.get("DL", 0.0))

    scale_inv_N = 100.0 / (1.0e-21 * max(N_m3, 1.0))  # cm^-1 -> 1e-21 m^2
    scale_N = 1.0e-4 * N_m3 * 1.0e-24                 # cm^2/s -> 1e24 m^-1 s^-1

    # Induced absolute alpha/eta/net/DL shifts from non-(p,T) calibrations (d, tau_rc, ...)
    non_pt_alpha_shifts: Dict[str, float] = {}
    non_pt_eta_shifts: Dict[str, float] = {}
    non_pt_net_shifts: Dict[str, float] = {}
    non_pt_dl_shifts: Dict[str, float] = {}
    for ck, c_sh in uncertainty.calibration_shifts.items():
        if ck in ("p", "T"):
            continue
        pert_phys = {p: float(params_phys[p]) + float(c_sh.get(p, 0.0)) for p in params_phys}
        cfg_p, _ = apply_params_to_config(base_cfg, pert_phys, couple_dt_to_dl=couple_dt_to_dl)
        non_pt_alpha_shifts[ck] = float(cfg_p.swarm.alpha_cm1 - sw.alpha_cm1)
        non_pt_eta_shifts[ck] = float(cfg_p.swarm.eta_cm1 - sw.eta_cm1)
        non_pt_net_shifts[ck] = float((cfg_p.swarm.alpha_cm1 - cfg_p.swarm.eta_cm1) - (sw.alpha_cm1 - sw.eta_cm1))
        non_pt_dl_shifts[ck] = float(cfg_p.swarm.DL_e_cm2s - sw.DL_e_cm2s)

    def _entry(val: float, unit: str, sig_stat: float, c_shifts: Dict[str, float]) -> Dict[str, Any]:
        tot_var = sig_stat ** 2 + sum(v ** 2 for v in c_shifts.values())
        return {
            "value": float(val),
            "unit": unit,
            "sigma_stat": float(sig_stat),
            "sigma_total": float(np.sqrt(max(tot_var, 0.0))),
            "calibration_shifts": {k: float(v) for k, v in c_shifts.items()},
        }

    # 1. E/N [Td]: E/N = V / (d * N) -> d(E/N)/(E/N) = -dp/p + dT/T - dd/d
    en_val = float(sw.en_td)
    en_sh: Dict[str, float] = {}
    if "p" in cal and cal["p"] != 0.0:
        en_sh["p"] = -dp_rel * en_val
    if "T" in cal and cal["T"] != 0.0:
        en_sh["T"] = +dT_rel * en_val
    if "d" in cal and cal["d"] != 0.0:
        en_sh["d"] = -dd_rel * en_val

    # 2. alpha/N [1e-21 m^2]: d(alpha/N)/(alpha/N) = d_alpha/alpha - dp/p + dT/T
    a_val = float(sw.alpha_cm1 * scale_inv_N)
    a_sh: Dict[str, float] = {ck: v * scale_inv_N for ck, v in non_pt_alpha_shifts.items()}
    if "p" in cal and cal["p"] != 0.0:
        a_sh["p"] = -dp_rel * a_val
    if "T" in cal and cal["T"] != 0.0:
        a_sh["T"] = +dT_rel * a_val

    # 3. eta/N [1e-21 m^2]: d(eta/N)/(eta/N) = d_eta/eta - dp/p + dT/T
    e_val = float(sw.eta_cm1 * scale_inv_N)
    e_sh: Dict[str, float] = {ck: v * scale_inv_N for ck, v in non_pt_eta_shifts.items()}
    if "p" in cal and cal["p"] != 0.0:
        e_sh["p"] = -dp_rel * e_val
    if "T" in cal and cal["T"] != 0.0:
        e_sh["T"] = +dT_rel * e_val

    # 4. (alpha - eta)/N [1e-21 m^2]
    n_val = float((sw.alpha_cm1 - sw.eta_cm1) * scale_inv_N)
    n_sh: Dict[str, float] = {ck: v * scale_inv_N for ck, v in non_pt_net_shifts.items()}
    if "p" in cal and cal["p"] != 0.0:
        n_sh["p"] = -dp_rel * n_val
    if "T" in cal and cal["T"] != 0.0:
        n_sh["T"] = +dT_rel * n_val

    # 5. N*D_L [1e24 m^-1 s^-1]: d(N*DL)/(N*DL) = d_DL/DL + dp/p - dT/T
    ndl_val = float(sw.DL_e_cm2s * scale_N)
    ndl_sh: Dict[str, float] = {ck: v * scale_N for ck, v in non_pt_dl_shifts.items()}
    if "p" in cal and cal["p"] != 0.0:
        ndl_sh["p"] = +dp_rel * ndl_val
    if "T" in cal and cal["T"] != 0.0:
        ndl_sh["T"] = -dT_rel * ndl_val

    return {
        "E_over_N_td": _entry(en_val, "Td", 0.0, en_sh),
        "alpha_over_N_e21": _entry(a_val, "1e-21 m^2", sig_alpha_cm1 * scale_inv_N, a_sh),
        "eta_over_N_e21": _entry(e_val, "1e-21 m^2", sig_eta_cm1 * scale_inv_N, e_sh),
        "net_over_N_e21": _entry(n_val, "1e-21 m^2", sig_net_cm1 * scale_inv_N, n_sh),
        "DL_N_e24": _entry(ndl_val, "1e24 m^-1 s^-1", sig_dl_cm2s * scale_N, ndl_sh),
    }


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
    baseline_model: str = "constant",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_prior: Optional[Tuple[float, float]] = None,
    custom_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    nonlinear_refit_sigma_threshold: float = 1.0,
) -> UncertaintySummary:
    """
    Propagate experimental calibration uncertainties (e.g. `tau_rc`, `d`, `p`, `T`) into
    parameter biases and reduced-quantity uncertainties (Audit A03 A6 & A04 G4):
      - For `d` and `tau_rc`: compute first-order Gauss-Newton shift; whenever any parameter's
        linear shift exceeds `nonlinear_refit_sigma_threshold` sigma (default 1.0), perform an
        actual nonlinear refit on the perturbed model and report the nonlinear shift.
      - For `p` and `T`: in addition to any direct forward-model shift, propagate delta_p/p and
        delta_T/T analytically into reduced swarm quantities (E/N, alpha/N, eta/N, N*D_L).

    `calibrations` maps calibration key -> absolute perturbation delta_c:
      - `"tau_rc"`: delta tau_RC [s] (e.g., +0.20 * tau_rc)
      - `"d"`:      delta gap_d_cm [cm]
      - `"p"`:      delta pressure_torr [Torr]
      - `"T"`:      delta temperature_k [K]
    """
    pnames = uncertainty.param_names
    phys = unpack_params(x_opt, pnames)
    if not calibrations:
        uncertainty.reduced_quantities = compute_reduced_quantities_uncertainties(
            model.base_cfg, phys, uncertainty, {}, couple_dt_to_dl=model.couple_dt_to_dl
        )
        return uncertainty

    tau_val_base = phys.get("tau_rc", model.tau_rc_fixed_s)
    t_base, I_base = model.evaluate(x_opt, fidelity)
    r_base, _ = evaluate_multi_trace_residuals(
        traces,
        t_base,
        I_base,
        defects=defects,
        f_rel=f_rel,
        fit_baseline=fit_baseline,
        baseline_model=baseline_model,
        fit_t0=fit_t0,
        t0_bounds_s=t0_bounds_s,
        tau_rc_value_s=tau_val_base,
        tau_rc_prior=tau_rc_prior,
    )

    jtj = jac.T @ jac
    try:
        jtj_inv = np.linalg.inv(jtj)
    except np.linalg.LinAlgError:
        jtj_inv = np.linalg.pinv(jtj)
    pinv_j = jtj_inv @ jac.T

    shifts: Dict[str, Dict[str, float]] = {}
    methods: Dict[str, str] = {}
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
        tau_val_pert = phys.get("tau_rc", tau_fixed_pert)
        r_p, _ = evaluate_multi_trace_residuals(
            traces,
            t_p,
            I_p,
            defects=defects,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            baseline_model=baseline_model,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_value_s=tau_val_pert,
            tau_rc_prior=tau_rc_prior,
        )
        # First-order Gauss-Newton induced parameter shift:
        # r_fit(x + dx; c + dc) = r(x; c) + dr_c + J dx = 0  =>  dx = -(J^T J)^-1 J^T (r_p - r_base)
        dx = -(pinv_j @ (r_p - r_base))
        max_lin_sigma = float(np.max(np.abs(dx) / np.maximum(uncertainty.sigma_x, 1.0e-30)))

        if c_key in ("d", "tau_rc") and max_lin_sigma > nonlinear_refit_sigma_threshold:
            # Audit A04 G4: linear approximation breaks down when shift > 1 sigma (e.g. d +1%
            # shifts transit time > 30 sigma); run nonlinear refit on perturbed model instead.
            from simav_fit.optimize import run_single_fidelity_fit

            sol_pert = run_single_fidelity_fit(
                pert_model,
                traces,
                fidelity,
                x_opt,
                defects=defects,
                f_rel=f_rel,
                fit_baseline=fit_baseline,
                baseline_model=baseline_model,
                fit_t0=fit_t0,
                t0_bounds_s=t0_bounds_s,
                tau_rc_prior=tau_rc_prior,
                custom_bounds=custom_bounds,
                max_nfev=40,
                xtol=1.0e-6,
                ftol=1.0e-8,
                n_multistart=1,
                n_workers=1,
            )
            phys_pert = unpack_params(sol_pert.x, pnames)
            p_shifts = {pname: float(phys_pert[pname] - phys[pname]) for pname in pnames}
            methods[c_key] = "nonlinear_refit"
        else:
            p_shifts = {}
            for i, pname in enumerate(pnames):
                spec = PARAM_REGISTRY[pname]
                if spec.transform == "log":
                    p_shifts[pname] = float(phys[pname] * (np.exp(dx[i]) - 1.0))
                else:
                    p_shifts[pname] = float(dx[i])
            methods[c_key] = "analytical_reduced" if c_key in ("p", "T") else "linear"
        shifts[c_key] = p_shifts

    uncertainty.calibration_shifts = shifts
    uncertainty.calibration_methods = methods
    uncertainty.calibrations_applied = dict(calibrations)
    tot: Dict[str, float] = {}
    for pname in pnames:
        var = uncertainty.sigma_phys[pname] ** 2
        for c_shifts in shifts.values():
            var += c_shifts.get(pname, 0.0) ** 2
        tot[pname] = float(np.sqrt(var))
    uncertainty.sigma_total_phys = tot
    uncertainty.reduced_quantities = compute_reduced_quantities_uncertainties(
        model.base_cfg, phys, uncertainty, calibrations, couple_dt_to_dl=model.couple_dt_to_dl
    )
    return uncertainty
