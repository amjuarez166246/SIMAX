"""Two-fidelity damped defect correction and doubled-mesh convergence verification (Audit A03 E2, A1 & A2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np

from simav_fit.model import FidelitySpec, ForwardModel, PARAM_REGISTRY, unpack_params
from simav_fit.objective import TraceFitSummary
from simav_fit.optimize import OptimizationOutcome, resolve_numba_threads_per_worker, run_single_fidelity_fit
from simav_fit.preprocess import PreprocessedTrace
from simav_fit.uncertainty import (
    UncertaintySummary,
    compute_reduced_quantities_uncertainties,
    compute_uncertainties,
    propagate_calibration_uncertainties,
)


class MeshInsufficientError(RuntimeError):
    """Raised when doubling the mesh shifts D_L (or key parameters) by more than 1 sigma (A03 E2-2.7 & A2)."""


@dataclass
class MeshVerificationResult:
    """Result of the final doubled-mesh verification check."""

    checked: bool
    passed: bool
    base_mesh: Tuple[int, int]
    doubled_mesh: Tuple[int, int]
    param_shifts_sigma: Dict[str, float]
    dl_shift_sigma: float
    dl_shift_rel: float
    message: str


@dataclass
class MultiFidelityFitResult:
    """Complete output of a two-fidelity (or single-fidelity) SIMAV-Fit run."""

    param_names: Tuple[str, ...]
    x_opt: np.ndarray
    params_phys: Dict[str, float]
    uncertainty: UncertaintySummary
    trace_summaries: List[TraceFitSummary]
    mesh_verification: MeshVerificationResult
    coarse_fidelity: FidelitySpec
    fine_fidelity: Optional[FidelitySpec]
    n_coarse_evals: int
    n_fine_evals: int
    n_corrections: int
    damping: float
    wall_time_s: float
    multistart_chi2s: List[float]
    correction_history: List[Dict[str, Any]]
    seed: int
    f_rel: float
    defects: Optional[List[np.ndarray]] = None
    solver_warnings: List[str] = field(default_factory=list)
    solver_flags: Dict[str, Any] = field(default_factory=dict)
    baseline_model_requested: str = "auto"
    baseline_model_selected: str = "constant"
    baseline_selection: Dict[str, Any] = field(default_factory=dict)
    n_workers: int = 1
    numba_threads_per_worker: int = 1
    available_cores: int = 1


def verify_doubled_mesh(
    model: ForwardModel,
    traces: Sequence[PreprocessedTrace],
    x_opt: np.ndarray,
    outcome: OptimizationOutcome,
    uncertainty: UncertaintySummary,
    reference_fidelity: FidelitySpec,
    *,
    defects_base: Optional[Sequence[Optional[np.ndarray]]] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    baseline_model: str = "constant",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_prior: Optional[Tuple[float, float]] = None,
    abort_on_fail: bool = True,
    dl_sigma_threshold: float = 1.0,
) -> MeshVerificationResult:
    """
    Evaluate the converged parameters on a mesh with doubled axial resolution (2 * nz)
    and compute the induced shift in all fitted parameters (especially D_L).
    If D_L shifts by > 1 sigma, raises `MeshInsufficientError('malla insuficiente: ...')`.
    """
    # For axial uniform-field problems, nr=1 gives identical axial dispersion/diffusion to 2D
    is_axial_linear = (
        model.base_cfg.laser.excitation_mode == "axial_cathode"
        and not model.base_cfg.space_charge.enabled
    )
    check_nr = 1 if is_axial_linear else reference_fidelity.nr
    ref_check_fid = FidelitySpec(
        name="mesh_check_base",
        nr=check_nr,
        nz=reference_fidelity.nz,
        output_samples=reference_fidelity.output_samples,
        cfl=reference_fidelity.cfl,
        use_multirate=reference_fidelity.use_multirate,
    )
    doubled_fid = FidelitySpec(
        name="mesh_check_doubled",
        nr=check_nr,
        nz=int(reference_fidelity.nz * 2),
        output_samples=reference_fidelity.output_samples,
        cfl=reference_fidelity.cfl,
        use_multirate=reference_fidelity.use_multirate,
    )

    t_ref, I_ref = model.evaluate(x_opt, ref_check_fid)
    t_dbl, I_dbl = model.evaluate(x_opt, doubled_fid)

    # Defect between doubled mesh and current reference mesh
    extra_defects: List[np.ndarray] = []
    for k, tr in enumerate(traces):
        m_ref = np.interp(tr.time_s, t_ref, I_ref, left=0.0, right=float(I_ref[-1]))
        m_dbl = np.interp(tr.time_s, t_dbl, I_dbl, left=0.0, right=float(I_dbl[-1]))
        d_k = m_dbl - m_ref
        if defects_base is not None and defects_base[k] is not None:
            d_k = defects_base[k] + d_k
        extra_defects.append(d_k)

    # Compute exact parameter shift induced by the mesh defect via 1 fast re-optimization on coarse/ref
    reopt_fid = FidelitySpec(
        name="mesh_check_reopt",
        nr=1 if is_axial_linear else min(reference_fidelity.nr, 8),
        nz=min(reference_fidelity.nz, 200),
        output_samples=reference_fidelity.output_samples,
        cfl=reference_fidelity.cfl,
        use_multirate=reference_fidelity.use_multirate,
    )
    # Build defect relative to reopt_fid so re-opt represents doubled_fid locally around x_opt
    t_ro, I_ro = model.evaluate(x_opt, reopt_fid)
    reopt_defects: List[np.ndarray] = []
    for k, tr in enumerate(traces):
        m_ro = np.interp(tr.time_s, t_ro, I_ro, left=0.0, right=float(I_ro[-1]))
        m_dbl = np.interp(tr.time_s, t_dbl, I_dbl, left=0.0, right=float(I_dbl[-1]))
        reopt_defects.append(m_dbl - m_ro)

    sol_dbl = run_single_fidelity_fit(
        model,
        traces,
        reopt_fid,
        x_opt,
        defects=reopt_defects,
        f_rel=f_rel,
        fit_baseline=fit_baseline,
        baseline_model=baseline_model,
        fit_t0=fit_t0,
        t0_bounds_s=t0_bounds_s,
        tau_rc_prior=tau_rc_prior,
        max_nfev=30,
        xtol=1.0e-5,
        ftol=1.0e-7,
        n_multistart=1,
        n_workers=1,
    )

    pnames = model.param_names
    phys_old = unpack_params(x_opt, pnames)
    phys_new = unpack_params(sol_dbl.x, pnames)

    shifts_sigma: Dict[str, float] = {}
    for i, pname in enumerate(pnames):
        sig_p = max(uncertainty.sigma_phys[pname], 1.0e-30)
        shifts_sigma[pname] = float(abs(phys_new[pname] - phys_old[pname]) / sig_p)

    dl_shift_sigma = shifts_sigma.get("DL", 0.0)
    dl_shift_rel = (
        float((phys_new["DL"] - phys_old["DL"]) / max(phys_old["DL"], 1.0e-30))
        if "DL" in phys_old
        else 0.0
    )

    passed = dl_shift_sigma <= dl_sigma_threshold
    msg = (
        f"Mesh verification ({reference_fidelity.nr}x{reference_fidelity.nz} -> "
        f"{doubled_fid.nr}x{doubled_fid.nz}): |Delta D_L| = {dl_shift_sigma:.2f} sigma "
        f"({dl_shift_rel * 100:+.2f}%)"
    )
    if not passed:
        msg = f"malla insuficiente: {msg} > {dl_sigma_threshold:.1f} sigma"
    res = MeshVerificationResult(
        checked=True,
        passed=passed,
        base_mesh=(reference_fidelity.nr, reference_fidelity.nz),
        doubled_mesh=(doubled_fid.nr, doubled_fid.nz),
        param_shifts_sigma=shifts_sigma,
        dl_shift_sigma=dl_shift_sigma,
        dl_shift_rel=dl_shift_rel,
        message=msg,
    )
    if abort_on_fail and not passed:
        raise MeshInsufficientError(msg)
    return res


def run_multifidelity_fit(
    model: ForwardModel,
    traces: Sequence[PreprocessedTrace],
    x0: np.ndarray,
    *,
    coarse_fidelity: FidelitySpec,
    fine_fidelity: Optional[FidelitySpec] = None,
    max_corrections: int = 4,
    damping: float = 0.85,
    stop_sigma_tol: float = 0.30,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    baseline_model: str = "auto",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_prior: Optional[Tuple[float, float]] = None,
    custom_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    diff_step: float = 1.0e-3,
    max_nfev: int = 80,
    n_multistart: int = 1,
    seed: int = 42,
    n_workers: int = 1,
    numba_threads_per_worker: Optional[int] = None,
    verify_mesh: bool = True,
    abort_on_insufficient_mesh: bool = True,
    calibrations: Optional[Dict[str, float]] = None,
    dw_k: float = 3.0,
    progress_callback: Optional[Callable[[str, int, float], None]] = None,
) -> MultiFidelityFitResult:
    """
    Two-fidelity damped defect-correction solver (Audit A03 E2-2.7):
      1. Fit cheap coarse model (with optional deterministic multi-starts).
      2. If `fine_fidelity` is provided, iterate up to `max_corrections` fine defect corrections
         with damping in [0.5, 1.0] until max(|Delta x| / sigma_x) < 0.30.
      3. Run final doubled-mesh verification (raising MeshInsufficientError if D_L shifts > 1 sigma).
    """
    if not (0.5 <= damping <= 1.0):
        raise ValueError(f"damping must be in [0.5, 1.0], got {damping}.")
    if baseline_model not in ("auto", "constant", "linear"):
        raise ValueError(f"baseline_model must be 'auto', 'constant', or 'linear', got {baseline_model!r}.")
    eff_workers = max(1, int(n_workers))
    eff_threads, avail_cores = resolve_numba_threads_per_worker(eff_workers, numba_threads_per_worker)
    t_wall0 = time.perf_counter()

    def _cb(stage: str):
        if progress_callback is None:
            return None
        return lambda n, c2: progress_callback(stage, n, c2)

    trace_lengths = [int(np.sum(tr.mask_keep)) for tr in traces]
    pre_rhos = [tr.rho1_pretrigger for tr in traces]

    # Step 1: Initial coarse fit (with automatic constant vs linear baseline selection via F/BIC when 'auto', A05 H1)
    baseline_selection: Dict[str, Any]
    if (not fit_baseline) or baseline_model in ("constant", "linear"):
        eff_baseline = "constant" if (not fit_baseline) else baseline_model
        outcome = run_single_fidelity_fit(
            model,
            traces,
            coarse_fidelity,
            x0,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            baseline_model=eff_baseline,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            custom_bounds=custom_bounds,
            diff_step=diff_step,
            max_nfev=max_nfev,
            n_multistart=n_multistart,
            seed=seed,
            n_workers=eff_workers,
            numba_threads_per_worker=eff_threads,
            _warn_oversubscription=False,
            dw_k=dw_k,
            progress_callback=_cb("coarse"),
        )
        unc = compute_uncertainties(
            outcome.x, outcome.jac, outcome.residuals, model.param_names, trace_lengths, pretrigger_rho1s=pre_rhos
        )
        baseline_selection = {
            "requested": baseline_model,
            "selected": "none" if not fit_baseline else eff_baseline,
            "criterion": "fit_baseline=False" if not fit_baseline else "explicit",
        }
    else:
        # Fit constant baseline first, then warm-start linear baseline and select via autocorrelation-adjusted BIC / F-test
        outcome_c = run_single_fidelity_fit(
            model,
            traces,
            coarse_fidelity,
            x0,
            f_rel=f_rel,
            fit_baseline=True,
            baseline_model="constant",
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            custom_bounds=custom_bounds,
            diff_step=diff_step,
            max_nfev=max_nfev,
            n_multistart=n_multistart,
            seed=seed,
            n_workers=eff_workers,
            numba_threads_per_worker=eff_threads,
            _warn_oversubscription=False,
            dw_k=dw_k,
            progress_callback=_cb("coarse_const"),
        )
        unc_c = compute_uncertainties(
            outcome_c.x, outcome_c.jac, outcome_c.residuals, model.param_names, trace_lengths, pretrigger_rho1s=pre_rhos
        )

        outcome_l = run_single_fidelity_fit(
            model,
            traces,
            coarse_fidelity,
            outcome_c.x,
            f_rel=f_rel,
            fit_baseline=True,
            baseline_model="linear",
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            custom_bounds=custom_bounds,
            diff_step=diff_step,
            max_nfev=max_nfev,
            n_multistart=1,
            seed=seed,
            n_workers=eff_workers,
            numba_threads_per_worker=eff_threads,
            _warn_oversubscription=False,
            dw_k=dw_k,
            progress_callback=_cb("coarse_linear"),
        )
        unc_l = compute_uncertainties(
            outcome_l.x, outcome_l.jac, outcome_l.residuals, model.param_names, trace_lengths, pretrigger_rho1s=pre_rhos
        )

        chi2_c = float(unc_c.chi2)
        chi2_l = float(unc_l.chi2)
        n_fit_total = int(sum(trace_lengths))
        q_extra = max(1, len(traces))
        dof_l = max(1, n_fit_total - len(model.param_names) - 2 * len(traces) - (len(traces) if fit_t0 else 0))
        delta_chi2 = max(0.0, chi2_c - chi2_l)
        s2_l = max(chi2_l / float(dof_l), 1.0e-30)
        f_stat = float((delta_chi2 / float(q_extra)) / s2_l)
        infl = max(1.0, float(unc_l.autocorr_inflation_scalar))
        f_eff = float(f_stat / infl)
        n_eff = max(10.0, float(n_fit_total) / infl)
        bic_thresh = float(np.log(n_eff))
        delta_bic = float(q_extra * (f_eff - bic_thresh))

        if delta_bic > 0.0:
            eff_baseline = "linear"
            outcome, unc = outcome_l, unc_l
        else:
            eff_baseline = "constant"
            outcome, unc = outcome_c, unc_c

        baseline_selection = {
            "requested": "auto",
            "selected": eff_baseline,
            "criterion": "BIC_F_autocorr",
            "chi2_constant": chi2_c,
            "chi2_linear": chi2_l,
            "delta_chi2": delta_chi2,
            "q_extra": q_extra,
            "n_fit_points": n_fit_total,
            "n_eff": n_eff,
            "autocorr_inflation": infl,
            "f_statistic": f_stat,
            "f_effective": f_eff,
            "delta_bic": delta_bic,
            "bic_threshold_per_param": bic_thresh,
        }

    x_cur = outcome.x.copy()
    ms_chi2s = list(outcome.multistart_chi2s)

    corr_list: Optional[List[np.ndarray]] = None
    corr_history: List[Dict[str, Any]] = []
    n_corr_done = 0

    # Step 2: Damped defect-correction iterations with fine model
    if fine_fidelity is not None and max_corrections > 0:
        corr_list = [np.zeros_like(tr.time_s, dtype=np.float64) for tr in traces]
        for k in range(max_corrections):
            t_hi, I_hi = model.evaluate(x_cur, fine_fidelity)
            t_lo, I_lo = model.evaluate(x_cur, coarse_fidelity)
            n_corr_done += 1

            for idx, tr in enumerate(traces):
                m_hi = np.interp(tr.time_s, t_hi, I_hi, left=0.0, right=float(I_hi[-1]))
                m_lo = np.interp(tr.time_s, t_lo, I_lo, left=0.0, right=float(I_lo[-1]))
                delta_new = m_hi - m_lo
                if k == 0:
                    corr_list[idx] = delta_new
                else:
                    corr_list[idx] = (1.0 - damping) * corr_list[idx] + damping * delta_new

            outcome = run_single_fidelity_fit(
                model,
                traces,
                coarse_fidelity,
                x_cur,
                defects=corr_list,
                f_rel=f_rel,
                fit_baseline=fit_baseline,
                baseline_model=eff_baseline,
                fit_t0=fit_t0,
                t0_bounds_s=t0_bounds_s,
                tau_rc_prior=tau_rc_prior,
                custom_bounds=custom_bounds,
                diff_step=diff_step,
                max_nfev=max(40, max_nfev // 2),
                n_multistart=1,
                seed=seed,
                n_workers=eff_workers,
                numba_threads_per_worker=eff_threads,
                _warn_oversubscription=False,
                dw_k=dw_k,
                progress_callback=_cb(f"fine_corr_{k+1}"),
            )
            unc_new = compute_uncertainties(
                outcome.x, outcome.jac, outcome.residuals, model.param_names, trace_lengths, pretrigger_rho1s=pre_rhos
            )
            max_delta_sig = float(np.max(np.abs(outcome.x - x_cur) / np.maximum(unc_new.sigma_x, 1.0e-30)))
            x_cur = outcome.x.copy()
            unc = unc_new
            corr_history.append({
                "iteration": k + 1,
                "max_delta_sigma": max_delta_sig,
                "chi2": outcome.chi2,
                "params": unpack_params(x_cur, model.param_names),
            })
            if max_delta_sig < stop_sigma_tol:
                break

    # Optional calibration uncertainty propagation (tau_RC, d, p, T) + reduced quantities (A04 G4)
    if calibrations:
        propagate_calibration_uncertainties(
            unc,
            x_cur,
            outcome.jac,
            model,
            traces,
            coarse_fidelity,
            calibrations,
            defects=corr_list,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            baseline_model=eff_baseline,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            custom_bounds=custom_bounds,
        )
    else:
        unc.reduced_quantities = compute_reduced_quantities_uncertainties(
            model.base_cfg,
            unpack_params(x_cur, model.param_names),
            unc,
            {},
            couple_dt_to_dl=model.couple_dt_to_dl,
        )

    # Step 3: Final doubled-mesh verification
    ref_fid = fine_fidelity if (fine_fidelity is not None and n_corr_done > 0) else coarse_fidelity
    if verify_mesh:
        mesh_ver = verify_doubled_mesh(
            model,
            traces,
            x_cur,
            outcome,
            unc,
            ref_fid,
            defects_base=corr_list,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            baseline_model=eff_baseline,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            abort_on_fail=abort_on_insufficient_mesh,
        )
    else:
        mesh_ver = MeshVerificationResult(
            checked=False,
            passed=True,
            base_mesh=(ref_fid.nr, ref_fid.nz),
            doubled_mesh=(ref_fid.nr, ref_fid.nz),
            param_shifts_sigma={},
            dl_shift_sigma=0.0,
            dl_shift_rel=0.0,
            message="Mesh verification skipped by caller.",
        )

    # Audit A04 G2 & A05 H2: emit explicit warnings for t0 bound hit and possible partial saturation
    for summ in outcome.summaries:
        if summ.t0_at_bound_warning:
            warnings.warn(
                f"Trace '{summ.name}': optimal t0={summ.t0_s * 1e9:+.3f} ns lies within 2% of search bound "
                f"[{t0_bounds_s[0] * 1e9:+.2f}, {t0_bounds_s[1] * 1e9:+.2f}] ns; widen --t0-bounds.",
                UserWarning,
                stacklevel=2,
            )
        if summ.possible_partial_saturation:
            warnings.warn(
                f"Trace '{summ.name}': possible partial saturation (posible recorte parcial) detected "
                "on an anomalously flat top plateau with incompatible model curvature. "
                "Specify the digitizer ceiling via --saturation-level (or saturation_level_a).",
                UserWarning,
                stacklevel=2,
            )

    return MultiFidelityFitResult(
        param_names=model.param_names,
        x_opt=x_cur,
        params_phys=unpack_params(x_cur, model.param_names),
        uncertainty=unc,
        trace_summaries=outcome.summaries,
        mesh_verification=mesh_ver,
        coarse_fidelity=coarse_fidelity,
        fine_fidelity=fine_fidelity,
        n_coarse_evals=int(model.eval_counts.get(coarse_fidelity.name, 0)),
        n_fine_evals=int(model.eval_counts.get(fine_fidelity.name, 0)) if fine_fidelity is not None else 0,
        n_corrections=n_corr_done,
        damping=float(damping),
        wall_time_s=float(time.perf_counter() - t_wall0),
        multistart_chi2s=ms_chi2s,
        correction_history=corr_history,
        seed=int(seed),
        f_rel=float(f_rel),
        defects=corr_list,
        solver_warnings=list(model.captured_warnings),
        solver_flags=dict(model.solver_flags),
        baseline_model_requested=baseline_model,
        baseline_model_selected="none" if not fit_baseline else eff_baseline,
        baseline_selection=baseline_selection,
        n_workers=eff_workers,
        numba_threads_per_worker=eff_threads,
        available_cores=avail_cores,
    )
