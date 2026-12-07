"""Staged fitting workflow: electronic stage (ns) -> ionic stage (us) -> optional joint refinement (A03 E2)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import numpy as np

from shared.config import SimulationConfig
from simav_fit.model import (
    FidelitySpec,
    ForwardModel,
    apply_params_to_config,
    default_fidelities,
    extract_physical_params,
    pack_params,
)
from simav_fit.multifidelity import MultiFidelityFitResult, run_multifidelity_fit
from simav_fit.optimize import estimate_analytical_seed
from simav_fit.preprocess import PreprocessedTrace


@dataclass
class StagedFitResult:
    """Combined output of electronic -> ionic -> optional joint staged SIMAV-Fit."""

    electron_result: Optional[MultiFidelityFitResult]
    ionic_result: Optional[MultiFidelityFitResult]
    joint_result: Optional[MultiFidelityFitResult]
    final_config: SimulationConfig


def run_staged_fit(
    base_cfg: SimulationConfig,
    *,
    electron_traces: Optional[Sequence[PreprocessedTrace]] = None,
    ionic_traces: Optional[Sequence[PreprocessedTrace]] = None,
    electron_params: Sequence[str] = ("ve", "net", "sum", "DL"),
    ionic_params: Sequence[str] = ("K0_p", "K0_n", "delta", "sigma"),
    joint_refine: bool = False,
    use_analytical_seed: bool = True,
    coarse_fidelity: Optional[FidelitySpec] = None,
    fine_fidelity: Optional[FidelitySpec] = None,
    tau_rc_fixed_s: Optional[float] = None,
    f_rel: float = 0.005,
    fit_baseline: bool = True,
    fit_t0: bool = False,
    n_multistart: int = 1,
    seed: int = 42,
    n_workers: int = 1,
    verify_mesh: bool = True,
) -> StagedFitResult:
    """Execute staged electron (ns) -> ionic (us) -> optional joint SIMAV-Fit workflow."""
    cfg_cur = copy.deepcopy(base_cfg)
    e_res: Optional[MultiFidelityFitResult] = None
    i_res: Optional[MultiFidelityFitResult] = None
    j_res: Optional[MultiFidelityFitResult] = None

    def_coarse, def_fine = default_fidelities(cfg_cur)
    c_fid = coarse_fidelity or def_coarse
    f_fid = fine_fidelity if fine_fidelity is not None else def_fine

    if electron_traces:
        e_tmax_ns = max(float(np.max(tr.time_s)) * 1.0e9 for tr in electron_traces)
        e_model = ForwardModel(
            cfg_cur,
            electron_params,
            tau_rc_fixed_s=tau_rc_fixed_s,
            t_end_ns_override=max(e_tmax_ns * 1.02, 10.0),
        )
        init_e = (
            estimate_analytical_seed(electron_traces[0], cfg_cur, electron_params)
            if use_analytical_seed
            else extract_physical_params(cfg_cur, electron_params)
        )
        e_res = run_multifidelity_fit(
            e_model,
            electron_traces,
            pack_params(init_e, electron_params),
            coarse_fidelity=c_fid,
            fine_fidelity=f_fid,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            fit_t0=fit_t0,
            n_multistart=n_multistart,
            seed=seed,
            n_workers=n_workers,
            verify_mesh=verify_mesh,
        )
        cfg_cur, _ = apply_params_to_config(cfg_cur, e_res.params_phys)

    if ionic_traces:
        i_tmax_ns = max(float(np.max(tr.time_s)) * 1.0e9 for tr in ionic_traces)
        i_model = ForwardModel(
            cfg_cur,
            ionic_params,
            tau_rc_fixed_s=tau_rc_fixed_s,
            t_end_ns_override=max(i_tmax_ns * 1.02, cfg_cur.numerics.t_end_ns),
        )
        i_coarse = FidelitySpec(
            name="ionic_coarse",
            nr=c_fid.nr,
            nz=c_fid.nz,
            output_samples=max(400, c_fid.output_samples),
            cfl=c_fid.cfl,
            use_multirate=True,
        )
        init_i = extract_physical_params(cfg_cur, ionic_params)
        i_res = run_multifidelity_fit(
            i_model,
            ionic_traces,
            pack_params(init_i, ionic_params),
            coarse_fidelity=i_coarse,
            fine_fidelity=None,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            fit_t0=fit_t0,
            n_multistart=1,
            seed=seed,
            n_workers=n_workers,
            verify_mesh=False,
        )
        cfg_cur, _ = apply_params_to_config(cfg_cur, i_res.params_phys)

    if joint_refine and electron_traces and ionic_traces:
        all_traces = list(electron_traces) + list(ionic_traces)
        all_params = tuple(dict.fromkeys(list(electron_params) + list(ionic_params)))
        j_tmax_ns = max(float(np.max(tr.time_s)) * 1.0e9 for tr in all_traces)
        j_model = ForwardModel(
            cfg_cur,
            all_params,
            tau_rc_fixed_s=tau_rc_fixed_s,
            t_end_ns_override=max(j_tmax_ns * 1.02, cfg_cur.numerics.t_end_ns),
        )
        init_j = extract_physical_params(cfg_cur, all_params)
        j_res = run_multifidelity_fit(
            j_model,
            all_traces,
            pack_params(init_j, all_params),
            coarse_fidelity=c_fid,
            fine_fidelity=f_fid,
            max_corrections=2,
            f_rel=f_rel,
            fit_baseline=fit_baseline,
            fit_t0=fit_t0,
            n_multistart=1,
            seed=seed,
            n_workers=n_workers,
            verify_mesh=False,
        )
        cfg_cur, _ = apply_params_to_config(cfg_cur, j_res.params_phys)

    return StagedFitResult(
        electron_result=e_res,
        ionic_result=i_res,
        joint_result=j_res,
        final_config=cfg_cur,
    )
