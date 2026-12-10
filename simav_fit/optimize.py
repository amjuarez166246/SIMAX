"""Trust-region reflective optimization, analytical seeding, cheap multi-start, and parallel
finite-difference Jacobian via ProcessPoolExecutor with bounded NUMBA_NUM_THREADS (Audit A03 E2, A9)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np
from scipy.optimize import least_squares

from shared.config import SimulationConfig
from simav_fit.model import (
    FidelitySpec,
    ForwardModel,
    PARAM_REGISTRY,
    extract_physical_params,
    get_transformed_bounds,
    pack_params,
    unpack_params,
)
from simav_fit.objective import TraceFitSummary, evaluate_multi_trace_residuals
from simav_fit.preprocess import PreprocessedTrace


def available_cpu_cores() -> int:
    """Return CPU cores available to this process, respecting sched_getaffinity (taskset/docker)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = os.sched_getaffinity(0)
            if aff:
                return max(1, int(len(aff)))
        except OSError:
            pass
    return max(1, int(os.cpu_count() or 1))


def default_worker_count(n_params: int) -> int:
    """E2-2.8 rule: workers = min(p + 1, available_cores // 2)."""
    cores = available_cpu_cores()
    return max(1, min(int(n_params) + 1, max(1, cores // 2)))


def resolve_numba_threads_per_worker(
    n_workers: int,
    numba_threads_per_worker: Optional[int] = None,
    *,
    available_cores: Optional[int] = None,
    warn_oversubscription: bool = True,
) -> Tuple[int, int]:
    """Resolve Numba threads per worker process (Audit A06 I1).

    When `numba_threads_per_worker` is None (default), returns `max(1, available_cores // n_workers)`.
    Emits an explicit `UserWarning` when `n_workers * threads > available_cores`.
    Returns `(threads_per_worker, available_cores)`.
    """
    cores = max(1, int(available_cores)) if available_cores is not None else available_cpu_cores()
    workers = max(1, int(n_workers))
    if numba_threads_per_worker is None:
        threads = max(1, cores // workers)
    else:
        threads = max(1, int(numba_threads_per_worker))
    if warn_oversubscription and (workers * threads > cores):
        warnings.warn(
            f"SIMAV-Fit thread oversubscription: workers={workers} x numba_threads_per_worker={threads} "
            f"= {workers * threads} > available_cores={cores}. This can cause severe OpenMP/Numba "
            "contention; reduce --workers or leave --numba-threads-per-worker automatic.",
            UserWarning,
            stacklevel=2,
        )
    return threads, cores


def _worker_init(numba_threads: int) -> None:
    """Limit Numba threads per worker process to prevent thread oversubscription."""
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, int(numba_threads)))
    os.environ["OMP_NUM_THREADS"] = str(max(1, int(numba_threads)))
    try:
        import numba
        numba.set_num_threads(max(1, int(numba_threads)))
    except Exception:
        pass


def _eval_sim_worker(task: Tuple[Any, ...]) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """Top-level picklable worker evaluating ForwardModel on a single parameter vector x."""
    (
        base_cfg_dict,
        param_names,
        tau_rc_fixed_s,
        tau_amp_s,
        couple_dt_to_dl,
        t_end_ns_override,
        fidelity,
        x_vec,
        numba_threads,
    ) = task
    cfg = SimulationConfig.from_dict(base_cfg_dict)
    cfg.numerics.num_threads = max(1, int(numba_threads))
    model = ForwardModel(
        cfg,
        param_names,
        tau_rc_fixed_s=tau_rc_fixed_s,
        tau_amp_s=tau_amp_s,
        couple_dt_to_dl=couple_dt_to_dl,
        t_end_ns_override=t_end_ns_override,
    )
    t_sim, I_sim = model.evaluate(np.asarray(x_vec, dtype=np.float64), fidelity, use_cache=False)
    return t_sim, I_sim, list(model.captured_warnings), dict(model.solver_flags)


class ParallelJacobianEvaluator:
    """Persistent ProcessPoolExecutor computing finite-difference Jacobians in parallel (A03 E2-2.8 & A9)."""

    def __init__(
        self,
        model: ForwardModel,
        traces: Sequence[PreprocessedTrace],
        fidelity: FidelitySpec,
        *,
        defects: Optional[Sequence[Optional[np.ndarray]]] = None,
        f_rel: float = 0.005,
        fit_baseline: bool = True,
        baseline_model: str = "constant",
        fit_t0: bool = False,
        t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
        tau_rc_prior: Optional[Tuple[float, float]] = None,
        diff_step: float = 1.0e-3,
        n_workers: Optional[int] = None,
        numba_threads_per_worker: Optional[int] = None,
        _warn_oversubscription: bool = True,
    ) -> None:
        self.model = model
        self.traces = list(traces)
        self.fidelity = fidelity
        self.defects = defects
        self.f_rel = f_rel
        self.fit_baseline = fit_baseline
        self.baseline_model = baseline_model
        self.fit_t0 = fit_t0
        self.t0_bounds_s = t0_bounds_s
        self.tau_rc_prior = tau_rc_prior
        self.diff_step = float(diff_step)
        self.n_params = len(model.param_names)
        self.n_workers = max(1, int(n_workers)) if n_workers is not None else default_worker_count(self.n_params)
        self.numba_threads, self.available_cores = resolve_numba_threads_per_worker(
            self.n_workers,
            numba_threads_per_worker,
            warn_oversubscription=_warn_oversubscription,
        )
        self._base_cfg_dict = model.base_cfg.to_dict()
        self.mp_context = multiprocessing.get_context("spawn")
        self._pool: Optional[ProcessPoolExecutor] = None

    def __enter__(self) -> "ParallelJacobianEvaluator":
        if self.n_workers > 1:
            self._pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=self.mp_context,
                initializer=_worker_init,
                initargs=(self.numba_threads,),
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _residual_from_sim(self, x: np.ndarray, t_sim: np.ndarray, I_sim: np.ndarray) -> np.ndarray:
        phys = unpack_params(x, self.model.param_names)
        tau_val = phys.get("tau_rc", self.model.tau_rc_fixed_s)
        r, _ = evaluate_multi_trace_residuals(
            self.traces,
            t_sim,
            I_sim,
            defects=self.defects,
            f_rel=self.f_rel,
            fit_baseline=self.fit_baseline,
            baseline_model=self.baseline_model,
            fit_t0=self.fit_t0,
            t0_bounds_s=self.t0_bounds_s,
            tau_rc_value_s=tau_val,
            tau_rc_prior=self.tau_rc_prior,
        )
        return r

    def _make_task(self, x_vec: np.ndarray) -> Tuple[Any, ...]:
        return (
            self._base_cfg_dict,
            self.model.param_names,
            self.model.tau_rc_fixed_s,
            self.model.tau_amp_s,
            self.model.couple_dt_to_dl,
            self.model.t_end_ns_override,
            self.fidelity,
            x_vec,
            self.numba_threads,
        )

    def evaluate_jacobian(
        self,
        x: np.ndarray,
        *,
        include_base_in_pool: bool = False,
        lb: Optional[np.ndarray] = None,
        ub: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute finite-difference Jacobian J(x) of shape (n_res, n_params)."""
        x0 = np.asarray(x, dtype=np.float64)
        p = self.n_params
        steps = np.empty(p, dtype=np.float64)
        x_pert_list: List[np.ndarray] = []
        for j in range(p):
            sign_j = 1.0 if x0[j] >= 0.0 else -1.0
            h = self.diff_step * sign_j * abs(x0[j])
            if (x0[j] + h) - x0[j] == 0.0:
                h = self.diff_step * sign_j * max(1.0, abs(x0[j]))
            if ub is not None and x0[j] + h > ub[j]:
                h = -abs(h)
            if lb is not None and x0[j] + h < lb[j]:
                h = abs(h)
            xp = x0.copy()
            xp[j] = x0[j] + h
            steps[j] = xp[j] - x0[j]
            x_pert_list.append(xp)

        if self._pool is not None and self.n_workers > 1:
            if include_base_in_pool:
                tasks = [self._make_task(x0)] + [self._make_task(xp) for xp in x_pert_list]
                raw_sims = list(self._pool.map(_eval_sim_worker, tasks))
                self.model.eval_counts[self.fidelity.name] = self.model.eval_counts.get(self.fidelity.name, 0) + len(tasks)
                for _t, _I, _w, _fl in raw_sims:
                    self.model.merge_diagnostics(_w, _fl)
                r0 = self._residual_from_sim(x0, raw_sims[0][0], raw_sims[0][1])
                pert_sims = [(s[0], s[1]) for s in raw_sims[1:]]
            else:
                t0_sim, I0_sim = self.model.evaluate(x0, self.fidelity)
                r0 = self._residual_from_sim(x0, t0_sim, I0_sim)
                tasks = [self._make_task(xp) for xp in x_pert_list]
                raw_sims = list(self._pool.map(_eval_sim_worker, tasks))
                self.model.eval_counts[self.fidelity.name] = self.model.eval_counts.get(self.fidelity.name, 0) + len(tasks)
                for _t, _I, _w, _fl in raw_sims:
                    self.model.merge_diagnostics(_w, _fl)
                pert_sims = [(s[0], s[1]) for s in raw_sims]
        else:
            t0_sim, I0_sim = self.model.evaluate(x0, self.fidelity, use_cache=not include_base_in_pool)
            r0 = self._residual_from_sim(x0, t0_sim, I0_sim)
            pert_sims = [self.model.evaluate(xp, self.fidelity, use_cache=not include_base_in_pool) for xp in x_pert_list]

        J = np.empty((r0.size, p), dtype=np.float64)
        for j in range(p):
            rj = self._residual_from_sim(x_pert_list[j], *pert_sims[j])
            J[:, j] = (rj - r0) / steps[j]
        return J


def estimate_analytical_seed(
    trace: PreprocessedTrace,
    base_cfg: SimulationConfig,
    param_names: Sequence[str],
) -> Dict[str, float]:
    """
    Estimate initial physical parameters directly from a pulsed-Townsend electron waveform (A03 E2-2.6):
      - v_e ≈ d / T_e  (transit time from rising/falling 50% midpoints)
      - alpha - eta ≈ (1 / v_e) * d(ln I)/dt  on the avalanche plateau
      - D_L ≈ v_e^2 * sigma_t^2 / (2 * T_e)   from the falling-edge transition width
    """
    seed = extract_physical_params(base_cfg, param_names)
    keep = trace.mask_keep
    t = trace.time_s[keep]
    y = trace.current_a[keep]
    if t.size < 15:
        return seed

    d_cm = float(base_cfg.mesh.gap_d_cm)
    peak_idx = int(np.argmax(y))
    peak_val = float(y[peak_idx])
    if peak_val <= 0.0:
        return seed

    # Rising edge t_rise: account for exponential avalanche growth (alpha > eta) so we locate
    # the laser-emission onset rather than the midpoint of exponential growth!
    if y[0] > 0.25 * peak_val:
        t_rise = float(t[0])
    else:
        # De-exponentialize using plateau slope [0.35*peak_idx, 0.75*peak_idx] (de Urquijo 2007 Sec. III.A)
        i_a = max(1, int(0.35 * peak_idx))
        i_b = max(i_a + 3, int(0.75 * peak_idx))
        if i_b < peak_idx and np.all(y[i_a:i_b] > 0.0):
            lam = float(np.polyfit(t[i_a:i_b], np.log(y[i_a:i_b]), 1)[0])
            y_flat = y[: peak_idx + 1] * np.exp(-lam * (t[: peak_idx + 1] - t[0]))
            plat_lvl = float(np.median(y_flat[i_a:i_b]))
            cross = np.where(y_flat[: i_a + 1] >= 0.5 * plat_lvl)[0]
            t_rise = float(t[cross[0]]) if cross.size > 0 else float(t[0])
        else:
            pre = np.where(y[: peak_idx + 1] >= 0.10 * peak_val)[0]
            t_rise = float(t[pre[0]]) if pre.size > 0 else float(t[0])

    # Falling 50% crossing after peak
    post_y = y[peak_idx:]
    post_t = t[peak_idx:]
    below_50 = np.where(post_y <= 0.5 * peak_val)[0]
    if below_50.size == 0:
        return seed
    t_fall = float(post_t[below_50[0]])
    te_s = max(t_fall - t_rise, 1.0e-9)
    ve_est = float(np.clip(d_cm / te_s, PARAM_REGISTRY["ve"].lower, PARAM_REGISTRY["ve"].upper))
    if "ve" in seed:
        seed["ve"] = ve_est

    # Estimate (alpha - eta) from log-slope on [0.25*Te, 0.70*Te] after t_rise
    t_a = t_rise + 0.25 * te_s
    t_b = t_rise + 0.70 * te_s
    plat = (t >= t_a) & (t <= t_b) & (y > 0.05 * peak_val)
    if int(np.sum(plat)) >= 5 and "net" in seed:
        slope_s1 = float(np.polyfit(t[plat], np.log(y[plat]), 1)[0])
        net_est = float(np.clip(slope_s1 / max(ve_est, 1.0), -200.0, 200.0))
        seed["net"] = net_est

    # Estimate D_L from 80% -> 20% falling-edge transition width (for erfc: Delta t_80_20 ≈ 1.683 * sigma_t)
    if "DL" in seed:
        i80 = np.where(post_y <= 0.80 * peak_val)[0]
        i20 = np.where(post_y <= 0.20 * peak_val)[0]
        if i80.size > 0 and i20.size > 0 and i20[0] > i80[0]:
            dt_edge = float(post_t[i20[0]] - post_t[i80[0]])
            sig_tot = dt_edge / 1.6832
            sig_laser = (base_cfg.laser.fwhm_ns * 1.0e-9 / 2.355) if base_cfg.laser.pulse_type == "uv_laser_eq7" else 0.0
            sig_diff = float(np.sqrt(max(sig_tot ** 2 - sig_laser ** 2, (0.15 * sig_tot) ** 2)))
            dl_est = (ve_est ** 2) * (sig_diff ** 2) / (2.0 * te_s)
            seed["DL"] = float(np.clip(dl_est, 1.0e2, 5.0e5))

    return seed


@dataclass
class OptimizationOutcome:
    """Result of a single-fidelity TRF least-squares fit."""

    x: np.ndarray
    jac: np.ndarray
    residuals: np.ndarray
    chi2: float
    summaries: List[TraceFitSummary]
    nfev: int
    njev: int
    success: bool
    message: str
    multistart_chi2s: List[float]


def run_single_fidelity_fit(
    model: ForwardModel,
    traces: Sequence[PreprocessedTrace],
    fidelity: FidelitySpec,
    x0: np.ndarray,
    *,
    defects: Optional[Sequence[Optional[np.ndarray]]] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    baseline_model: str = "constant",
    fit_t0: bool = False,
    t0_bounds_s: Tuple[float, float] = (-5.0e-9, 5.0e-9),
    tau_rc_prior: Optional[Tuple[float, float]] = None,
    custom_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    diff_step: float = 1.0e-3,
    max_nfev: int = 80,
    xtol: float = 1.0e-6,
    ftol: float = 1.0e-8,
    n_multistart: int = 1,
    seed: int = 42,
    n_workers: int = 1,
    numba_threads_per_worker: Optional[int] = None,
    _warn_oversubscription: bool = True,
    dw_k: float = 3.0,
    progress_callback: Optional[Callable[[int, float], None]] = None,
) -> OptimizationOutcome:
    """
    Run trust-region reflective (`scipy.optimize.least_squares(method='trf', x_scale='jac')`)
    with optional parallel Jacobian evaluation and deterministic multi-start exploration.
    """
    eff_threads, _avail_cores = resolve_numba_threads_per_worker(
        n_workers,
        numba_threads_per_worker,
        warn_oversubscription=_warn_oversubscription,
    )
    lb, ub = get_transformed_bounds(model.param_names, custom_bounds=custom_bounds)
    x0_clamped = np.clip(np.asarray(x0, dtype=np.float64), lb + 1e-9, ub - 1e-9)

    starts: List[np.ndarray] = [x0_clamped]
    if n_multistart > 1:
        rng = np.random.default_rng(int(seed))
        for _ in range(n_multistart - 1):
            pert = x0_clamped.copy()
            for j, pname in enumerate(model.param_names):
                spec = PARAM_REGISTRY[pname]
                if spec.transform == "log":
                    pert[j] += float(rng.uniform(-0.18, 0.18))
                else:
                    scale = max(abs(pert[j]) * 0.25, 0.5)
                    pert[j] += float(rng.uniform(-scale, scale))
            starts.append(np.clip(pert, lb + 1e-9, ub - 1e-9))

    eval_counter = [0]

    def _run_one(x_init: np.ndarray, jac_eval: Optional[ParallelJacobianEvaluator]) -> Any:
        def _fun(xv: np.ndarray) -> np.ndarray:
            t_s, I_s = model.evaluate(xv, fidelity)
            phys = unpack_params(xv, model.param_names)
            tau_v = phys.get("tau_rc", model.tau_rc_fixed_s)
            r, _ = evaluate_multi_trace_residuals(
                traces,
                t_s,
                I_s,
                defects=defects,
                f_rel=f_rel,
                fit_baseline=fit_baseline,
                baseline_model=baseline_model,
                fit_t0=fit_t0,
                t0_bounds_s=t0_bounds_s,
                tau_rc_value_s=tau_v,
                tau_rc_prior=tau_rc_prior,
            )
            eval_counter[0] += 1
            if progress_callback is not None:
                progress_callback(eval_counter[0], float(np.dot(r, r)))
            return r

        if jac_eval is not None and jac_eval.n_workers > 1:
            jac_arg: Any = lambda xv: jac_eval.evaluate_jacobian(xv, lb=lb, ub=ub)
        else:
            jac_arg = "2-point"

        return least_squares(
            _fun,
            x_init,
            jac=jac_arg,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            diff_step=diff_step,
            max_nfev=max_nfev,
            xtol=xtol,
            ftol=ftol,
            gtol=1.0e-8,
        )

    best_sol = None
    ms_chi2s: List[float] = []
    if n_workers > 1:
        with ParallelJacobianEvaluator(
            model,
            traces,
            fidelity,
            defects=defects,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            baseline_model=baseline_model,
            fit_t0=fit_t0,
            t0_bounds_s=t0_bounds_s,
            tau_rc_prior=tau_rc_prior,
            diff_step=diff_step,
            n_workers=n_workers,
            numba_threads_per_worker=eff_threads,
            _warn_oversubscription=False,
        ) as jev:
            for xs in starts:
                sol = _run_one(xs, jev)
                c2 = float(np.dot(sol.fun, sol.fun))
                ms_chi2s.append(c2)
                if best_sol is None or c2 < float(np.dot(best_sol.fun, best_sol.fun)):
                    best_sol = sol
    else:
        for xs in starts:
            sol = _run_one(xs, None)
            c2 = float(np.dot(sol.fun, sol.fun))
            ms_chi2s.append(c2)
            if best_sol is None or c2 < float(np.dot(best_sol.fun, best_sol.fun)):
                best_sol = sol

    assert best_sol is not None
    t_b, I_b = model.evaluate(best_sol.x, fidelity)
    phys_b = unpack_params(best_sol.x, model.param_names)
    r_b, summaries = evaluate_multi_trace_residuals(
        traces,
        t_b,
        I_b,
        defects=defects,
        f_rel=f_rel,
        fit_baseline=fit_baseline,
        baseline_model=baseline_model,
        fit_t0=fit_t0,
        t0_bounds_s=t0_bounds_s,
        tau_rc_value_s=phys_b.get("tau_rc", model.tau_rc_fixed_s),
        tau_rc_prior=tau_rc_prior,
        dw_k=dw_k,
    )
    return OptimizationOutcome(
        x=best_sol.x.copy(),
        jac=best_sol.jac.copy(),
        residuals=r_b,
        chi2=float(np.dot(r_b, r_b)),
        summaries=summaries,
        nfev=int(best_sol.nfev),
        njev=int(best_sol.njev),
        success=bool(best_sol.success),
        message=str(best_sol.message),
        multistart_chi2s=ms_chi2s,
    )
