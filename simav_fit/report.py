"""Report generation (JSON + Matplotlib figures + traceability manifest + bulk/flux definitions)
for SIMAV-Fit (Audit A03 E2, A4, A8, A10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from shared.config import SimulationConfig
from shared.constants import CM_TO_M, CM2_TO_M2
from shared.lxcat_convert import convert_pt_bulk_to_sst_flux, convert_sst_flux_to_pt_bulk
from shared.manifest import build_run_manifest
from simav_fit.model import PARAM_REGISTRY, apply_params_to_config
from simav_fit.multifidelity import MultiFidelityFitResult
from simav_fit.preprocess import PreprocessedTrace
from simav_fit.uncertainty import compute_reduced_quantities_uncertainties


def compute_physical_definition_report(
    base_cfg: SimulationConfig,
    fit_result: MultiFidelityFitResult,
) -> Dict[str, Any]:
    """
    Declare the native physical definition implied by `reaction_mode` AND provide converted
    counterpart values via `shared.lxcat_convert` (Audit A03 E2-2.9 & A10):
      - `standard_drift`     -> native (W_bulk, alpha_PT_eff), converted -> (w_flux, alpha_SST)
      - `flux_coupled_2007`  -> native (w_flux, alpha_SST_eff), converted -> (W_bulk, alpha_PT)
    """
    cfg_fit, _ = apply_params_to_config(base_cfg, fit_result.params_phys)
    sw = cfg_fit.swarm
    ve_ms = float(sw.ve_ms)
    net_m1 = float(sw.alpha_m1 - sw.eta_m1)
    dl_m2s = float(sw.DL_e_m2s)
    rxn_mode = sw.reaction_mode

    if rxn_mode == "standard_drift":
        conv = convert_pt_bulk_to_sst_flux(ve_ms, net_m1, dl_m2s)
        return {
            "reaction_mode": rxn_mode,
            "native_transport_definition": "bulk",
            "native_townsend_definition": "pulsed_townsend",
            "native": {
                "W_bulk_ms": conv["W_bulk_ms"],
                "alpha_pt_net_m1": conv["alpha_pt_net_m1"],
                "nu_s1": conv["nu_s1"],
                "DL_m2s": dl_m2s,
            },
            "converted_counterpart": {
                "transport_definition": "flux",
                "townsend_definition": "steady_state_townsend",
                "w_flux_ms": conv["w_flux_ms"],
                "alpha_sst_net_m1": conv["alpha_sst_net_m1"],
            },
        }

    conv = convert_sst_flux_to_pt_bulk(ve_ms, net_m1, dl_m2s)
    return {
        "reaction_mode": rxn_mode,
        "native_transport_definition": "flux",
        "native_townsend_definition": "steady_state_townsend",
        "native": {
            "w_flux_ms": conv["w_flux_ms"],
            "alpha_sst_net_m1": conv["alpha_sst_net_m1"],
            "DL_m2s": dl_m2s,
        },
        "converted_counterpart": {
            "transport_definition": "bulk",
            "townsend_definition": "pulsed_townsend",
            "W_bulk_ms": conv["W_bulk_ms"],
            "alpha_pt_net_m1": conv["alpha_pt_net_m1"],
            "nu_s1": conv["nu_s1"],
        },
    }


def build_fit_report_dict(
    base_cfg: SimulationConfig,
    traces: Sequence[PreprocessedTrace],
    fit_result: MultiFidelityFitResult,
) -> Dict[str, Any]:
    """Assemble full JSON-serializable SIMAV-Fit report including traceability manifest (A8 & A10)."""
    cfg_fit, _ = apply_params_to_config(base_cfg, fit_result.params_phys)
    unc = fit_result.uncertainty
    pnames = list(fit_result.param_names)

    params_out: Dict[str, Dict[str, Any]] = {}
    for pname in pnames:
        spec = PARAM_REGISTRY[pname]
        params_out[pname] = {
            "value": float(fit_result.params_phys[pname]),
            "sigma_stat": float(unc.sigma_phys[pname]),
            "sigma_total": float(unc.sigma_total_phys[pname]),
            "unit": spec.unit,
            "transform": spec.transform,
            "description": spec.description,
        }

    traces_out: List[Dict[str, Any]] = []
    any_sys_warn = False
    any_part_sat = False
    for tr, summ in zip(traces, fit_result.trace_summaries):
        any_sys_warn = any_sys_warn or summ.systematic_residual_warning
        any_part_sat = any_part_sat or summ.possible_partial_saturation
        traces_out.append({
            "name": tr.name,
            "sha256": tr.sha256,
            "n_total_points": int(tr.time_s.size),
            "n_fit_points": int(summ.n_fit_points),
            "n_masked_points": int(tr.time_s.size - summ.n_fit_points),
            "n_saturated_points": int(tr.n_saturated_points),
            "saturation_level_a": tr.saturation_level_a,
            "saturation_margin": float(tr.saturation_margin),
            "possible_partial_saturation": bool(summ.possible_partial_saturation),
            "sigma_a": float(tr.sigma_a),
            "baseline_pretrigger_a": float(tr.baseline_a),
            "baseline_model": fit_result.baseline_model_selected,
            "baseline_model_requested": fit_result.baseline_model_requested,
            "baseline_drift_warning": bool(tr.baseline_drift_warning),
            "amplitude": float(summ.amplitude),
            "baseline_fit_a": float(summ.baseline),
            "baseline_slope_as": float(summ.baseline_slope_as),
            "t0_s": float(summ.t0_s),
            "t0_at_bound_warning": bool(summ.t0_at_bound_warning),
            "chi2": float(summ.chi2),
            "durbin_watson": float(summ.durbin_watson),
            "durbin_watson_raw": float(summ.durbin_watson_raw),
            "dw_threshold": float(summ.dw_threshold),
            "dw_threshold_basis": (
                "prewhitened_residuals_with_n_eff_conservative_under_correlated_noise"
                if tr.rho1_pretrigger > 0.10
                else "n_fit_uncorrelated_noise"
            ),
            "dw_threshold_note": (
                "Correlated pretrigger noise detected (rho1 > 0.10): DW is computed on AR(1)-prewhitened "
                "residuals and its threshold also scales with N_eff = N_fit / autocorr_inflation, making "
                "the DW warning intentionally conservative against false positives (use default --baseline auto "
                "to detect linear drift via BIC/F)."
                if tr.rho1_pretrigger > 0.10
                else "Uncorrelated noise (rho1 <= 0.10): DW threshold uses N_fit."
            ),
            "systematic_residual_warning": bool(summ.systematic_residual_warning),
            "phase_weight": float(tr.phase_weight),
            "blank_subtracted": bool(tr.blank_subtracted),
            "rho1_pretrigger": float(tr.rho1_pretrigger),
            "tau_corr_s": float(tr.tau_corr_s),
        })

    mv = fit_result.mesh_verification
    manifest = build_run_manifest(cfg_fit, "simav_fit_numba_cpu")
    manifest["simav_fit"] = {
        "data_sha256": {tr.name: tr.sha256 for tr in traces},
        "masks_kept_counts": {tr.name: int(np.sum(tr.mask_keep)) for tr in traces},
        "weights_summary": {
            tr.name: {
                "phase_weight": float(tr.phase_weight),
                "min_w": float(np.min(tr.weights[tr.mask_keep])),
                "max_w": float(np.max(tr.weights[tr.mask_keep])),
            }
            for tr in traces
        },
        "fidelities": {
            "coarse": {
                "nr": fit_result.coarse_fidelity.nr,
                "nz": fit_result.coarse_fidelity.nz,
                "evals": fit_result.n_coarse_evals,
            },
            "fine": (
                {
                    "nr": fit_result.fine_fidelity.nr,
                    "nz": fit_result.fine_fidelity.nz,
                    "evals": fit_result.n_fine_evals,
                }
                if fit_result.fine_fidelity is not None
                else None
            ),
            "n_corrections": fit_result.n_corrections,
            "damping": fit_result.damping,
        },
        "mesh_verification": {
            "checked": mv.checked,
            "passed": mv.passed,
            "base_mesh": list(mv.base_mesh),
            "doubled_mesh": list(mv.doubled_mesh),
            "dl_shift_sigma": float(mv.dl_shift_sigma),
            "dl_shift_rel": float(mv.dl_shift_rel),
            "message": mv.message,
        },
        "seed": fit_result.seed,
        "f_rel": fit_result.f_rel,
        "solver_warnings": list(fit_result.solver_warnings),
        "solver_flags": dict(fit_result.solver_flags),
        "baseline_selection": dict(fit_result.baseline_selection),
        "parallelism": {
            "workers": int(fit_result.n_workers),
            "numba_threads_per_worker": int(fit_result.numba_threads_per_worker),
            "available_cores": int(fit_result.available_cores),
        },
    }

    rq = (
        unc.reduced_quantities
        if unc.reduced_quantities
        else compute_reduced_quantities_uncertainties(base_cfg, fit_result.params_phys, unc)
    )
    rq_notes: List[str] = []
    if ("sum" not in pnames) and ("net" in pnames):
        note_sum = (
            "sum (alpha + eta) is not a free parameter; calibration shifts from d/tau_rc "
            "into alpha/N and eta/N propagate only through net = (alpha - eta)."
        )
        rq_notes.append(note_sum)
        rq = {k: dict(v) for k, v in rq.items()}
        for k_sub in ("alpha_over_N_e21", "eta_over_N_e21"):
            if k_sub in rq:
                rq[k_sub]["note"] = note_sum

    return {
        "parameters": params_out,
        "param_order": pnames,
        "correlation_matrix": [[float(v) for v in row] for row in unc.corr_matrix],
        "goodness_of_fit": {
            "chi2": float(unc.chi2),
            "dof": int(unc.dof),
            "chi2_red": float(unc.chi2_red),
            "rho1_effective": float(unc.rho1_effective),
            "autocorr_inflation_scalar": float(unc.autocorr_inflation_scalar),
            "systematic_residual_warning": bool(any_sys_warn),
            "possible_partial_saturation": bool(any_part_sat),
        },
        "baseline_selection": dict(fit_result.baseline_selection),
        "parallelism": dict(manifest["simav_fit"]["parallelism"]),
        "calibration_propagation": unc.calibration_shifts,
        "calibration_methods": unc.calibration_methods,
        "reduced_quantities": rq,
        "reduced_quantities_notes": rq_notes,
        "solver_warnings": list(fit_result.solver_warnings),
        "solver_flags": dict(fit_result.solver_flags),
        "traces": traces_out,
        "mesh_verification": manifest["simav_fit"]["mesh_verification"],
        "physical_definitions": compute_physical_definition_report(base_cfg, fit_result),
        "multistart_chi2s": [float(c) for c in fit_result.multistart_chi2s],
        "correction_history": fit_result.correction_history,
        "wall_time_s": float(fit_result.wall_time_s),
        "manifest": manifest,
    }


def save_fit_report(
    out_dir: Path | str,
    base_cfg: SimulationConfig,
    traces: Sequence[PreprocessedTrace],
    fit_result: MultiFidelityFitResult,
    *,
    make_figures: bool = True,
) -> Dict[str, Path]:
    """Write `fit_report.json` and publication Matplotlib figures (data/model/residuals + correlations)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    report = build_fit_report_dict(base_cfg, traces, fit_result)

    json_path = out_p / "fit_report.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    written: Dict[str, Path] = {"json": json_path}

    if not make_figures:
        return written

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Waveforms + Residuals (explicitly displaying masked artifact regions!)
    n_tr = len(traces)
    fig, axes = plt.subplots(2 * n_tr, 1, figsize=(9.0, 4.2 * n_tr), sharex=False)
    if 2 * n_tr == 2:
        axes = [axes[0], axes[1]]
    for k, (tr, summ) in enumerate(zip(traces, fit_result.trace_summaries)):
        ax_w = axes[2 * k]
        ax_r = axes[2 * k + 1]
        t_ns = tr.time_s * 1.0e9
        keep = tr.mask_keep
        masked = ~keep

        ax_w.plot(t_ns, tr.current_a * 1e6, "k.", ms=2.5, alpha=0.6, label="Data")
        ax_w.plot(t_ns, summ.model_on_trace * 1e6, "r-", lw=1.6, label="SIMAV-Fit model")
        if np.any(masked):
            ax_w.plot(t_ns[masked], tr.current_a[masked] * 1e6, "x", color="#E67E22", ms=3.5, label="Masked")
        ax_w.set_ylabel("I [µA]")
        ax_w.set_title(
            f"Trace '{tr.name}' | A={summ.amplitude:.4g}, t0={summ.t0_s*1e9:+.2f} ns, "
            f"DW={summ.durbin_watson:.2f}{' [SYSTEMATIC!]' if summ.systematic_residual_warning else ''}"
        )
        ax_w.legend(loc="best", fontsize=8)
        ax_w.grid(alpha=0.25)

        ax_r.axhline(0.0, color="k", lw=0.8)
        ax_r.plot(t_ns[keep], summ.residuals_all[keep], "b.", ms=2.5, label="Fit residuals")
        if np.any(masked):
            ax_r.plot(t_ns[masked], summ.residuals_all[masked], "x", color="#E67E22", ms=3.5, label="Masked region residuals")
        ax_r.set_xlabel("Time [ns]")
        ax_r.set_ylabel("Norm. residual [σ]")
        ax_r.legend(loc="best", fontsize=8)
        ax_r.grid(alpha=0.25)

    fig.tight_layout()
    fig_wf = out_p / "fit_waveforms_residuals.png"
    fig_wf_pdf = out_p / "fit_waveforms_residuals.pdf"
    fig.savefig(fig_wf, dpi=150)
    fig.savefig(fig_wf_pdf)
    plt.close(fig)
    written["waveforms_png"] = fig_wf
    written["waveforms_pdf"] = fig_wf_pdf

    # Figure 2: Parameter correlation heatmap
    pnames = list(fit_result.param_names)
    corr = fit_result.uncertainty.corr_matrix
    fig2, ax2 = plt.subplots(figsize=(5.5, 4.8))
    im = ax2.imshow(corr, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    ax2.set_xticks(range(len(pnames)))
    ax2.set_yticks(range(len(pnames)))
    ax2.set_xticklabels(pnames, rotation=35, ha="right")
    ax2.set_yticklabels(pnames)
    for i in range(len(pnames)):
        for j in range(len(pnames)):
            ax2.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig2.colorbar(im, ax=ax2, label="Correlation")
    ax2.set_title("SIMAV-Fit Parameter Correlation Matrix")
    fig2.tight_layout()
    fig_corr = out_p / "fit_correlation_matrix.png"
    fig2.savefig(fig_corr, dpi=150)
    plt.close(fig2)
    written["correlation_png"] = fig_corr
    return written
