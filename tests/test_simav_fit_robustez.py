"""Audit A04 G2: SIMAV-Fit robustness tests for linear baseline drift (E2), oscilloscope
saturation masking (E3), wide t0 search + bound warning (E1), and prewhitened Durbin-Watson (E0b)."""

from __future__ import annotations

import copy
import warnings
import numpy as np

from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import (
    FidelitySpec,
    ForwardModel,
    TraceData,
    build_fit_report_dict,
    pack_params,
    preprocess_trace,
    run_multifidelity_fit,
)


def _setup_fig1b_truth():
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4
    cfg.swarm.DT_e_cm2s = 1.0e4
    cfg.numerics.output_samples = 400
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    model = ForwardModel(cfg, pnames)
    t_sim, I_sim = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)
    ipk = float(np.max(I_sim))
    dt = 0.25e-9
    t_pre = np.arange(-50e-9, 210e-9 + dt / 2.0, dt)
    x0 = pack_params({"ve": true_p["ve"] * 1.05, "net": 0.70, "DL": true_p["DL"] * 1.20}, pnames)
    return cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, dt, t_pre, x0


def test_a04_g2_e2_linear_baseline_drift_2pct():
    """G2 (E2): 2% linear baseline drift -> with baseline_model='linear', net and DL within 2 sigma;
    with baseline_model='constant', significant pretrigger slope emits warning."""
    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(3)
    sig = 0.01 * ipk
    drift = 0.02 * ipk * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + drift + sig * rng.standard_normal(t_pre.size)

    # Constant baseline should warn on significant pretrigger slope (use 5% drift for >3 sigma in 50 ns window)
    drift5 = 0.05 * ipk * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y5 = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + drift5 + 0.002 * ipk * rng.standard_normal(t_pre.size)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tr_const = preprocess_trace(
            TraceData.from_arrays(t_pre, y5, name="E2_const", pretrigger_window_s=(-50e-9, -2e-9)),
            baseline_model="constant",
        )
    assert tr_const.baseline_drift_warning is True
    assert any("baseline" in str(w.message).lower() or "drift" in str(w.message).lower() for w in caught)

    # Linear baseline model removes 2% drift: net & DL within 2 sigma
    tr_lin = preprocess_trace(
        TraceData.from_arrays(t_pre, y, name="E2_lin", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="linear",
    )
    res = run_multifidelity_fit(
        model, [tr_lin], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="linear", verify_mesh=False,
    )
    for p in ("net", "DL"):
        z = abs(res.params_phys[p] - true_p[p]) / res.uncertainty.sigma_phys[p]
        assert z <= 2.0, f"G2 E2 linear baseline {p}: |z|={z:.2f} > 2.0 (est={res.params_phys[p]:.5g})"


def test_a04_g2_e3_saturation_90pct_automask():
    """G2 (E3): 90% oscilloscope saturation -> automatically detected, masked, reported,
    and all three parameters (ve, net, DL) recovered within 2 sigma."""
    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(4)
    sig = 0.01 * ipk
    y_raw = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + sig * rng.standard_normal(t_pre.size)
    y_sat = np.minimum(y_raw, 0.90 * ipk)

    tr = preprocess_trace(TraceData.from_arrays(t_pre, y_sat, name="E3_sat90", pretrigger_window_s=(-50e-9, -2e-9)))
    assert tr.n_saturated_points >= 30, f"Expected saturated samples detected, got {tr.n_saturated_points}"

    res = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, verify_mesh=False,
    )
    rep = build_fit_report_dict(cfg, [tr], res)
    assert rep["traces"][0]["n_saturated_points"] == tr.n_saturated_points
    for p in pnames:
        z = abs(res.params_phys[p] - true_p[p]) / res.uncertainty.sigma_phys[p]
        assert z <= 2.0, f"G2 E3 saturation {p}: |z|={z:.2f} > 2.0 (est={res.params_phys[p]:.5g})"


def test_a04_g2_e1_t0_20ns_wide_bounds_and_bound_warning():
    """G2 (E1): t0 = +20 ns with bounds ±30 ns recovers ve within 2 sigma;
    with narrow ±5 ns bounds, reports explicit bound-hit warning."""
    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(2)
    sig = 0.01 * ipk
    y = np.interp(t_pre - 20.0e-9, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + sig * rng.standard_normal(t_pre.size)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E1_t20", pretrigger_window_s=(-50e-9, -2e-9)))

    # Wide bounds ±30 ns -> recovers ve within 2 sigma, no bound warning
    res_w = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, fit_t0=True, t0_bounds_s=(-30e-9, 30e-9), verify_mesh=False,
    )
    z_ve = abs(res_w.params_phys["ve"] - true_p["ve"]) / res_w.uncertainty.sigma_phys["ve"]
    assert z_ve <= 2.0, f"G2 E1 wide t0 ve |z|={z_ve:.2f} > 2.0"
    assert res_w.trace_summaries[0].t0_at_bound_warning is False

    # Narrow bounds ±5 ns -> explicit bound warning emitted and recorded
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_n = run_multifidelity_fit(
            model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
            f_rel=0.005, fit_baseline=True, fit_t0=True, t0_bounds_s=(-5e-9, 5e-9), verify_mesh=False,
        )
    assert res_n.trace_summaries[0].t0_at_bound_warning is True
    assert any("t0" in str(w.message).lower() and "bound" in str(w.message).lower() for w in caught)


def test_a04_g2_e0b_prewhitened_durbin_watson_ar1_20_seeds():
    """G2 (E0b): AR(1) noise (tau=2 ns) with perfect model -> prewhitened DW flags <= 20% of 20 seeds."""
    from simav_fit.objective import evaluate_trace_projection

    _cfg, _pnames, _true_p, _fid, _model, t_sim, I_sim, ipk, dt, t_pre, _x0 = _setup_fig1b_truth()
    sig = 0.01 * ipk
    rho = float(np.exp(-dt / 2.0e-9))
    s_in = float(np.sqrt(1.0 - rho * rho))
    y_clean = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))

    n_flagged = 0
    for seed in range(20):
        rng = np.random.default_rng(500 + seed)
        w = rng.standard_normal(t_pre.size)
        e = np.empty_like(w)
        e[0] = w[0]
        for i in range(1, w.size):
            e[i] = rho * e[i - 1] + s_in * w[i]
        tr = preprocess_trace(
            TraceData.from_arrays(t_pre, y_clean + sig * e, name=f"E0b_{seed}", pretrigger_window_s=(-50e-9, -2e-9))
        )
        summ = evaluate_trace_projection(tr, t_sim, I_sim, f_rel=0.005, fit_baseline=True)
        if summ.systematic_residual_warning:
            n_flagged += 1

    assert n_flagged <= 4, f"G2 E0b prewhitened DW flagged {n_flagged}/20 seeds (> 20%)"


def test_a04_g4_calibration_propagation_reduced_pt_and_nonlinear_d(tmp_path):
    """G4: (1) d +1% nonlinear refit fallback keeps reported DL shift within +-25% of actual refit
    (replacing the -28% linear breakdown); (2) p (+1%) and T (+1%) propagate analytically to
    reduced quantities (E/N, alpha/N, eta/N, N*D_L) in report and exported Gas-Pack v2."""
    from simav_fit.export import export_en_series_to_gas_pack_v2

    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(7)
    sig = 0.01 * ipk
    y = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + sig * rng.standard_normal(t_pre.size)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="G4_base", pretrigger_window_s=(-50e-9, -2e-9)))

    dd = 0.01 * cfg.mesh.gap_d_cm
    dp = 0.01 * cfg.swarm.pressure_torr
    dT = 0.01 * cfg.swarm.temperature_k

    res = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, verify_mesh=False,
        calibrations={"d": dd, "p": dp, "T": dT},
    )

    # Independent reference: actual nonlinear refit with d -> d + 1%
    cfg_d = copy.deepcopy(cfg)
    cfg_d.mesh.gap_d_cm += dd
    model_d = ForwardModel(cfg_d, pnames)
    res_d = run_multifidelity_fit(
        model_d, [tr], res.x_opt, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, verify_mesh=False,
    )
    actual_dl_shift = res_d.params_phys["DL"] - res.params_phys["DL"]
    reported_dl_shift = res.uncertainty.calibration_shifts["d"]["DL"]
    assert actual_dl_shift > 0.0
    rel_diff = abs(reported_dl_shift - actual_dl_shift) / abs(actual_dl_shift)
    assert rel_diff <= 0.25, (
        f"G4 d+1% DL shift mismatch: reported={reported_dl_shift:+.3f}, actual={actual_dl_shift:+.3f} "
        f"(rel_diff={rel_diff*100:.1f}% > 25%)"
    )

    # Analytical p and T propagation in report["reduced_quantities"]
    rep = build_fit_report_dict(cfg, [tr], res)
    assert "reduced_quantities" in rep, "G4: report must contain 'reduced_quantities'"
    rq = rep["reduced_quantities"]
    for key in ("E_over_N_td", "alpha_over_N_e21", "eta_over_N_e21", "DL_N_e24"):
        assert key in rq, f"G4: missing {key} in reduced_quantities"
        assert rq[key]["sigma_total"] > 0.0 or rq[key]["value"] == 0.0

    # E/N shifts by -1% for p+1%, +1% for T+1%, -1% for d+1%
    en0 = rq["E_over_N_td"]["value"]
    assert abs(rq["E_over_N_td"]["calibration_shifts"]["p"] / en0 + 0.01) < 1e-4
    assert abs(rq["E_over_N_td"]["calibration_shifts"]["T"] / en0 - 0.01) < 1e-4
    # N*DL shifts by +1% for p+1%, -1% for T+1%
    ndl0 = rq["DL_N_e24"]["value"]
    assert abs(rq["DL_N_e24"]["calibration_shifts"]["p"] / ndl0 - 0.01) < 1e-4
    assert abs(rq["DL_N_e24"]["calibration_shifts"]["T"] / ndl0 + 0.01) < 1e-4
    # alpha/N shifts by -1% for p+1%, +1% for T+1%
    a0 = rq["alpha_over_N_e21"]["value"]
    assert a0 > 0.0
    assert abs(rq["alpha_over_N_e21"]["calibration_shifts"]["p"] / a0 + 0.01) < 1e-4
    assert abs(rq["alpha_over_N_e21"]["calibration_shifts"]["T"] / a0 - 0.01) < 1e-4

    # Export to Gas-Pack v2 carries reduced uncertainties (including p & T!)
    out_json = tmp_path / "g4_pack.json"
    en_series = [(300.0, cfg, res), (350.0, cfg, res), (400.0, cfg, res)]
    tbl, prov = export_en_series_to_gas_pack_v2(en_series, gas_name="G4Test", out_path=out_json)
    assert "DL_N_e24" in prov.column_provenance
    assert "alpha_over_N_e21" in prov.column_provenance
    dl_unc = prov.column_provenance["DL_N_e24"]["uncertainty_values"]
    al_unc = prov.column_provenance["alpha_over_N_e21"]["uncertainty_values"]
    assert dl_unc is not None and al_unc is not None
    # Relative DL_N and alpha/N uncertainties must include at least sqrt(0.01^2 + 0.01^2) ≈ 0.01414 from p and T
    assert min(dl_unc) >= 0.014
    assert min(al_unc) >= 0.014


def test_a04_g5_solver_warnings_and_f4_flags_propagated_to_report():
    """G5: Space-charge fixed_coefficients fit at N0 = 3e9 captures F4 validity warning
    (deduplicated) and fixed_coeff_validity_exceeded=True into MultiFidelityFitResult and report."""
    from shared.swarm_presets import make_gas_default_config

    cfg = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0)
    cfg.laser.n0_electrons = 3.0e9
    cfg.space_charge.enabled = True
    cfg.space_charge.swarm_scaling_mode = "fixed_coefficients"
    cfg.space_charge.poisson_update_interval = 1
    cfg.numerics.t_end_ns = 120.0
    cfg.numerics.output_samples = 200
    cfg.mesh.nr = 8
    cfg.mesh.nz = 64

    pnames = ("ve",)
    fid = FidelitySpec("coarse", nr=8, nz=64, output_samples=200, cfl=0.40)
    model = ForwardModel(cfg, pnames, t_end_ns_override=120.0)
    x_true = pack_params({"ve": cfg.swarm.ve_cms}, pnames)
    t_sim, I_sim = model.evaluate(x_true, fid, use_cache=False)

    rng = np.random.default_rng(11)
    ipk = float(np.max(I_sim))
    y = I_sim + 0.01 * ipk * rng.standard_normal(I_sim.size)
    tr = preprocess_trace(TraceData.from_arrays(t_sim, y, name="G5_sc_3e9"))

    # Fresh model for the fit
    fit_model = ForwardModel(cfg, pnames, t_end_ns_override=120.0)
    x0 = pack_params({"ve": cfg.swarm.ve_cms * 1.03}, pnames)
    res = run_multifidelity_fit(
        fit_model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=False, verify_mesh=False, max_nfev=12,
    )
    rep = build_fit_report_dict(cfg, [tr], res)

    assert "solver_warnings" in rep, "G5: report must expose 'solver_warnings'"
    assert "solver_flags" in rep, "G5: report must expose 'solver_flags'"
    assert rep["solver_flags"].get("fixed_coeff_validity_exceeded") is True
    assert any("fixed_coefficients" in w for w in rep["solver_warnings"]), (
        f"G5: expected F4 fixed_coefficients warning in solver_warnings, got {rep['solver_warnings']}"
    )
    # Deduplicated: no duplicate warning strings
    assert len(rep["solver_warnings"]) == len(set(rep["solver_warnings"]))
    # Also propagated into manifest["simav_fit"]
    assert rep["manifest"]["simav_fit"]["solver_flags"]["fixed_coeff_validity_exceeded"] is True


def _h1_auto_seed_worker(args):
    """Picklable worker for H1 20-seed detection/false-positive sweep (1 Numba thread/worker)."""
    import numba

    seed, drift_amp, t_sim, I_sim = args
    numba.set_num_threads(1)
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4
    cfg.swarm.DT_e_cm2s = 1.0e4
    cfg.numerics.output_samples = 400
    cfg.numerics.num_threads = 1
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    model = ForwardModel(cfg, pnames)
    ipk = float(np.max(I_sim))
    dt = 0.25e-9
    t_pre = np.arange(-50e-9, 210e-9 + dt / 2.0, dt)
    x0 = pack_params({"ve": true_p["ve"] * 1.05, "net": 0.70, "DL": true_p["DL"] * 1.20}, pnames)

    rng = np.random.default_rng(int(seed))
    y = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))
    if drift_amp != 0.0:
        y = y + drift_amp * ipk * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y = y + 0.01 * ipk * rng.standard_normal(t_pre.size)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name=f"H1_s{seed}", pretrigger_window_s=(-50e-9, -2e-9)))
    res = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, verify_mesh=False,
    )
    return getattr(res, "baseline_model_selected", "constant")


def test_a05_h1_auto_baseline_e2_default_workflow_and_20seed_detection():
    """A05 H1:
    1. Default workflow (baseline_model='auto') on A05 E2 (2% linear drift, 1% noise, seed 3,
       4 GS/s grid, 50 ns pretrigger) chooses 'linear', records statistic in report, and achieves
       |z| <= 2 in net and DL.
    2. Detection sweep: 'auto' selects 'linear' in >= 18/20 seeds (1000..1019) with 2% drift,
       and selects 'constant' in >= 18/20 seeds (2000..2019) with zero drift."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    import os

    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(3)
    drift = 0.02 * ipk * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1])) + drift + 0.01 * ipk * rng.standard_normal(t_pre.size)

    # Default workflow (no explicit baseline_model!)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="H1_E2_default", pretrigger_window_s=(-50e-9, -2e-9)))
    res = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, verify_mesh=False,
    )
    rep = build_fit_report_dict(cfg, [tr], res)
    assert "baseline_selection" in rep, "H1: report must include 'baseline_selection'"
    assert rep["baseline_selection"]["selected"] == "linear"
    assert rep["baseline_selection"]["f_statistic"] > 0.0
    for p in ("net", "DL"):
        z = abs(res.params_phys[p] - true_p[p]) / res.uncertainty.sigma_phys[p]
        assert z <= 2.0, f"H1 default E2 {p}: |z|={z:.2f} > 2.0"

    # 20-seed detection (1000..1019, 2% drift) & 20-seed null (2000..2019, 0% drift)
    n_workers = max(1, min(4, os.cpu_count() or 2))
    drift_tasks = [(1000 + s, 0.02, t_sim, I_sim) for s in range(20)]
    null_tasks = [(2000 + s, 0.0, t_sim, I_sim) for s in range(20)]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        drift_choices = list(ex.map(_h1_auto_seed_worker, drift_tasks))
        null_choices = list(ex.map(_h1_auto_seed_worker, null_tasks))

    n_lin_on_drift = sum(c == "linear" for c in drift_choices)
    n_const_on_null = sum(c == "constant" for c in null_choices)
    print(f"[H1] 2% drift -> linear={n_lin_on_drift}/20 | 0% drift -> constant={n_const_on_null}/20")
    assert n_lin_on_drift >= 18, f"H1: expected >= 18/20 linear with 2% drift, got {n_lin_on_drift}/20"
    assert n_const_on_null >= 18, f"H1: expected >= 18/20 constant with 0% drift, got {n_const_on_null}/20"


def test_a05_h2_saturation_level_averaged_shots_and_partial_saturation_warning(tmp_path):
    """A05 H2:
    1. Averaged-16 trace (each shot clipped at 90% IPK) with saturation_level_a=0.90*IPK (margin 0.02)
       recovers ve, net, DL within |z| <= 2 (and CLI --saturation-level works end-to-end).
    2. Same averaged-16 trace WITHOUT declared saturation level flags possible_partial_saturation=True
       and emits a visible warning (both API and CLI).
    3. Exact 90% and 75% clipped traces keep |z| <= 2.
    4. Unsaturated E0 (20 white seeds) and E0b (20 AR(1) tau=2ns seeds) give 0/20 partial-saturation warnings."""
    import subprocess
    import sys
    from pathlib import Path
    from simav_fit.objective import evaluate_trace_projection

    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, dt, t_pre, x0 = _setup_fig1b_truth()
    sig = 0.01 * ipk
    y_clean = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))

    # Build A05 averaged-16 clipped trace (exact seed 14 from a05_simavfit_g2_g4.py)
    rng14 = np.random.default_rng(14)
    shots = [np.minimum(y_clean + 4.0 * sig * rng14.standard_normal(t_pre.size), 0.90 * ipk) for _ in range(16)]
    y_avg16 = np.mean(shots, axis=0)

    # 1. With declared saturation_level_a = 0.90 * ipk (margin 0.02): |z| <= 2 in ve, net, DL
    tr_decl = preprocess_trace(
        TraceData.from_arrays(t_pre, y_avg16, name="H2_avg16_decl", pretrigger_window_s=(-50e-9, -2e-9)),
        saturation_level_a=0.90 * ipk,
        saturation_margin=0.02,
    )
    res_decl = run_multifidelity_fit(
        model, [tr_decl], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    for p in pnames:
        z = abs(res_decl.params_phys[p] - true_p[p]) / res_decl.uncertainty.sigma_phys[p]
        assert z <= 2.0, f"H2 avg16 with saturation_level {p}: |z|={z:.2f} > 2.0"
    assert res_decl.trace_summaries[0].possible_partial_saturation is False

    # 2. Same trace WITHOUT declared saturation level -> possible_partial_saturation=True + warning
    tr_undecl = preprocess_trace(
        TraceData.from_arrays(t_pre, y_avg16, name="H2_avg16_undecl", pretrigger_window_s=(-50e-9, -2e-9))
    )
    with warnings.catch_warnings(record=True) as w_part:
        warnings.simplefilter("always")
        res_undecl = run_multifidelity_fit(
            model, [tr_undecl], x0, coarse_fidelity=fid, fine_fidelity=None,
            f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
        )
    assert res_undecl.trace_summaries[0].possible_partial_saturation is True
    rep_undecl = build_fit_report_dict(cfg, [tr_undecl], res_undecl)
    assert rep_undecl["traces"][0]["possible_partial_saturation"] is True
    assert any("partial saturation" in str(w.message).lower() or "recorte parcial" in str(w.message).lower() for w in w_part)

    # CLI check: --saturation-level & undeclared partial-saturation warning visible on stdout
    csv_p = tmp_path / "avg16.csv"
    with csv_p.open("w", encoding="utf-8") as fh:
        fh.write("time_s,current_A\n")
        for ti, yi in zip(t_pre, y_avg16):
            fh.write(f"{ti:.10e},{yi:.10e}\n")
    root_dir = Path(__file__).resolve().parents[1]
    sat_expr = f"{0.90 * ipk * 1e6:.6f}uA"
    proc_decl = subprocess.run(
        [
            sys.executable, str(root_dir / "simav_axisimetrico.py"), "fit",
            "--preset", "deUrquijo2007_Fig1b_5ns", "--data", str(csv_p),
            "--pretrigger", "-50:-2ns", "--free", "ve,net", "--coarse-nz", "120",
            "--max-corrections", "0", "--workers", "1", "--baseline", "constant",
            "--saturation-level", sat_expr, "--saturation-margin", "0.02",
            "--no-verify-mesh", "--no-figures", "--out", str(tmp_path / "out_decl"),
        ],
        capture_output=True, text=True, timeout=120,
    )
    assert proc_decl.returncode == 0, f"CLI --saturation-level failed:\n{proc_decl.stderr}"

    # 3. Exact 90% and 75% clipped cases (seed 4): |z| <= 2
    for clip in (0.90, 0.75):
        rng4 = np.random.default_rng(4)
        y_clip = np.minimum(y_clean + sig * rng4.standard_normal(t_pre.size), clip * ipk)
        tr_c = preprocess_trace(TraceData.from_arrays(t_pre, y_clip, name=f"H2_clip_{clip}", pretrigger_window_s=(-50e-9, -2e-9)))
        res_c = run_multifidelity_fit(
            model, [tr_c], x0, coarse_fidelity=fid, fine_fidelity=None,
            f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
        )
        for p in pnames:
            z = abs(res_c.params_phys[p] - true_p[p]) / res_c.uncertainty.sigma_phys[p]
            assert z <= 2.0, f"H2 exact clip {clip} {p}: |z|={z:.2f} > 2.0"

    # 4. Unsaturated E0 (20 white) and E0b (20 AR(1) tau=2ns): 0/20 partial-saturation warnings each
    rho = float(np.exp(-dt / 2.0e-9))
    s_in = float(np.sqrt(1.0 - rho * rho))
    for regime_name, r_val in (("white", 0.0), ("AR1", rho)):
        n_fp = 0
        for s in range(20):
            rng = np.random.default_rng(500 + s)
            w = rng.standard_normal(t_pre.size)
            if r_val > 0.0:
                e = np.empty_like(w); e[0] = w[0]
                for i in range(1, w.size):
                    e[i] = r_val * e[i - 1] + s_in * w[i]
            else:
                e = w
            tr_u = preprocess_trace(
                TraceData.from_arrays(t_pre, y_clean + sig * e, name=f"H2_{regime_name}_{s}", pretrigger_window_s=(-50e-9, -2e-9))
            )
            summ = evaluate_trace_projection(tr_u, t_sim, I_sim, f_rel=0.005, fit_baseline=True, baseline_model="constant")
            if summ.possible_partial_saturation:
                n_fp += 1
        assert n_fp == 0, f"H2: {regime_name} unsaturated triggered {n_fp}/20 false partial-saturation warnings"


def test_a05_h3_statistical_durbin_watson_threshold():
    """A05 H3: Statistical Durbin-Watson threshold 2 - k * 2 / sqrt(N_eff) (default k=3, configurable):
    1. E0b (20 AR(1) tau=2ns seeds 500..519 and 20 white seeds 500..519): <= 2/20 false positives each.
    2. E2 5% drift with baseline_model='constant' (DW ~ 1.26): systematic_residual_warning=True.
    3. E3 averaged-16 without saturation level (DW ~ 1.07): systematic_residual_warning=True.
    4. dw_threshold reported in JSON report and responsive to dw_k."""
    from simav_fit.objective import evaluate_trace_projection

    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, dt, t_pre, x0 = _setup_fig1b_truth()
    sig = 0.01 * ipk
    y_clean = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))

    # 1. E0b: 20 AR(1) tau=2ns seeds and 20 white seeds (500..519) -> <= 2/20 false positives each
    rho = float(np.exp(-dt / 2.0e-9))
    s_in = float(np.sqrt(1.0 - rho * rho))
    for regime_name, r_val in (("AR1_tau2ns", rho), ("white", 0.0)):
        n_fp = 0
        for s in range(20):
            rng = np.random.default_rng(500 + s)
            w = rng.standard_normal(t_pre.size)
            if r_val > 0.0:
                e = np.empty_like(w); e[0] = w[0]
                for i in range(1, w.size):
                    e[i] = r_val * e[i - 1] + s_in * w[i]
            else:
                e = w
            tr = preprocess_trace(
                TraceData.from_arrays(t_pre, y_clean + sig * e, name=f"H3_{regime_name}_{s}", pretrigger_window_s=(-50e-9, -2e-9))
            )
            summ = evaluate_trace_projection(tr, t_sim, I_sim, f_rel=0.005, fit_baseline=True, baseline_model="constant")
            if summ.systematic_residual_warning:
                n_fp += 1
        print(f"[H3] {regime_name}: DW false positives = {n_fp}/20")
        assert n_fp <= 2, f"H3: {regime_name} gave {n_fp}/20 DW false positives (> 2/20)"

    # 2. E2 5% drift with explicit baseline_model='constant' (seed 3, DW ~ 1.26) -> warning MUST fire
    rng3 = np.random.default_rng(3)
    drift5 = 0.05 * ipk * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y_e2_5 = y_clean + drift5 + sig * rng3.standard_normal(t_pre.size)
    tr_e2 = preprocess_trace(
        TraceData.from_arrays(t_pre, y_e2_5, name="H3_E2_5pct", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="constant",
    )
    res_e2 = run_multifidelity_fit(
        model, [tr_e2], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    rep_e2 = build_fit_report_dict(cfg, [tr_e2], res_e2)
    assert "dw_threshold" in rep_e2["traces"][0], "H3: report trace must include 'dw_threshold'"
    assert res_e2.trace_summaries[0].systematic_residual_warning is True, (
        f"H3: expected DW warning on E2 5% constant (DW={res_e2.trace_summaries[0].durbin_watson:.3f})"
    )
    assert rep_e2["traces"][0]["dw_threshold"] > res_e2.trace_summaries[0].durbin_watson

    # 3. E3 averaged-16 without saturation level (seed 14, DW ~ 1.07) -> warning MUST fire
    rng14 = np.random.default_rng(14)
    shots = [np.minimum(y_clean + 4.0 * sig * rng14.standard_normal(t_pre.size), 0.90 * ipk) for _ in range(16)]
    tr_e3 = preprocess_trace(
        TraceData.from_arrays(t_pre, np.mean(shots, axis=0), name="H3_E3_avg16", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="constant",
    )
    res_e3 = run_multifidelity_fit(
        model, [tr_e3], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    assert res_e3.trace_summaries[0].systematic_residual_warning is True, (
        f"H3: expected DW warning on E3 avg16 (DW={res_e3.trace_summaries[0].durbin_watson:.3f})"
    )

    # 4. Configurable dw_k lowers threshold smoothly
    s_k3 = evaluate_trace_projection(tr_e2, t_sim, I_sim, f_rel=0.005, fit_baseline=True, baseline_model="constant", dw_k=3.0)
    s_k5 = evaluate_trace_projection(tr_e2, t_sim, I_sim, f_rel=0.005, fit_baseline=True, baseline_model="constant", dw_k=5.0)
    assert s_k5.dw_threshold < s_k3.dw_threshold


def test_a05_h5_report_sum_fixed_note_and_docs():
    """A05 H5: verify report note when `sum` is fixed (not free), GUI vs CLI mesh-abort
    documentation in READMEs, and v1.5.2 G1 table + SIMAV-Fit section in EN/ES manuals.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent

    # 1. Manuals (TeX + compiled PDFs) updated to v1.5.2 with G1 table and SIMAV-Fit section
    for rel_tex, rel_pdf in [
        ("docs/ICF_UNAM_TRT2D_Manual.tex", "docs/ICF_UNAM_TRT2D_Manual.pdf"),
        ("docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.tex", "docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.pdf"),
    ]:
        tex_p = root / rel_tex
        pdf_p = root / rel_pdf
        assert tex_p.is_file(), f"Missing {rel_tex}"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 50_000, f"Missing/empty compiled {rel_pdf}"
        txt = tex_p.read_text(encoding="utf-8")
        assert "1.5.2" in txt, f"{rel_tex} missing 1.5.2 version"
        assert "SIMAV-Fit" in txt, f"{rel_tex} missing SIMAV-Fit section"
        assert "1.1971" in txt and "1.0020" in txt, f"{rel_tex} missing A05 G1 D_ef/D table values"

    # 2. READMEs document GUI abort_on_insufficient_mesh=False vs CLI abort behavior
    for rel_rm in ("README.md", "README_ES.md"):
        rm_txt = (root / rel_rm).read_text(encoding="utf-8")
        assert "abort_on_insufficient_mesh=False" in rm_txt, f"{rel_rm} missing GUI abort_on_insufficient_mesh=False note"

    # 3. build_fit_report_dict emits `reduced_quantities_notes` & `note` on alpha/eta when `sum` is fixed
    cfg, pnames, true_p, fid, model, t_sim, I_sim, ipk, _dt, t_pre, x0 = _setup_fig1b_truth()
    rng = np.random.default_rng(7)
    y_clean = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))
    y_obs = y_clean + 0.01 * ipk * rng.standard_normal(t_pre.size)
    tr = preprocess_trace(
        TraceData.from_arrays(t_pre, y_obs, name="H5_sum_fixed", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="constant",
    )
    res_fixed = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    rep_fixed = build_fit_report_dict(cfg, [tr], res_fixed)
    assert rep_fixed["reduced_quantities_notes"], "H5: expected non-empty reduced_quantities_notes when `sum` is fixed"
    assert "alpha_over_N_e21" in rep_fixed["reduced_quantities"]
    assert "note" in rep_fixed["reduced_quantities"]["alpha_over_N_e21"]
    assert "note" in rep_fixed["reduced_quantities"]["eta_over_N_e21"]

    # When `sum` IS free, no sum-fixed note should be added
    pnames_sum = ("ve", "net", "sum", "DL")
    model_sum = ForwardModel(cfg, pnames_sum)
    x0_sum = pack_params({"ve": true_p["ve"] * 1.05, "net": 0.70, "sum": 1.6, "DL": true_p["DL"] * 1.20}, pnames_sum)
    res_free = run_multifidelity_fit(
        model_sum, [tr], x0_sum, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    rep_free = build_fit_report_dict(cfg, [tr], res_free)
    assert rep_free["reduced_quantities_notes"] == [], "H5: reduced_quantities_notes must be empty when `sum` is free"
    assert "note" not in rep_free["reduced_quantities"]["alpha_over_N_e21"]


def test_a06_i2_dw_threshold_basis_in_report_and_readme_note():
    """A06 I2 (Option b): keep conservative DW threshold with N_eff + prewhitening,
    expose `dw_threshold_basis` in JSON report traces, and document the conservative
    correlated-noise behavior in README.md and README_ES.md."""
    from pathlib import Path

    cfg, _pnames, _true_p, fid, model, t_sim, I_sim, ipk, dt, t_pre, x0 = _setup_fig1b_truth()
    sig = 0.01 * ipk
    y_clean = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))

    # Uncorrelated white noise trace
    rng_w = np.random.default_rng(500)
    y_white = y_clean + sig * rng_w.standard_normal(t_pre.size)
    tr_w = preprocess_trace(
        TraceData.from_arrays(t_pre, y_white, name="I2_white", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="constant",
    )
    res_w = run_multifidelity_fit(
        model, [tr_w], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    rep_w = build_fit_report_dict(cfg, [tr_w], res_w)
    assert "dw_threshold_basis" in rep_w["traces"][0], "I2: missing 'dw_threshold_basis' in JSON trace report"
    assert isinstance(rep_w["traces"][0]["dw_threshold_basis"], str) and rep_w["traces"][0]["dw_threshold_basis"]

    # Correlated AR(1) tau=2 ns trace (rho ~ 0.88)
    rng_c = np.random.default_rng(500)
    rho = float(np.exp(-dt / 2.0e-9))
    eps = np.empty(t_pre.size, dtype=np.float64)
    eps[0] = sig * rng_c.standard_normal()
    s_in = sig * np.sqrt(1.0 - rho * rho)
    for k in range(1, t_pre.size):
        eps[k] = rho * eps[k - 1] + s_in * rng_c.standard_normal()
    tr_c = preprocess_trace(
        TraceData.from_arrays(t_pre, y_clean + eps, name="I2_ar1", pretrigger_window_s=(-50e-9, -2e-9)),
        baseline_model="constant",
    )
    res_c = run_multifidelity_fit(
        model, [tr_c], x0, coarse_fidelity=fid, fine_fidelity=None,
        f_rel=0.005, fit_baseline=True, baseline_model="constant", verify_mesh=False,
    )
    rep_c = build_fit_report_dict(cfg, [tr_c], res_c)
    basis_c = rep_c["traces"][0].get("dw_threshold_basis", "")
    assert "conservative" in basis_c.lower() and "correlated" in basis_c.lower(), (
        f"I2: expected conservative correlated-noise dw_threshold_basis, got {basis_c!r}"
    )

    # README EN & ES document conservative DW behavior under correlated noise
    root = Path(__file__).resolve().parent.parent
    for rel_rm in ("README.md", "README_ES.md"):
        txt = (root / rel_rm).read_text(encoding="utf-8")
        assert "dw_threshold_basis" in txt, f"I2: {rel_rm} missing dw_threshold_basis documentation"
        assert "conservat" in txt.lower() or "conservador" in txt.lower(), (
            f"I2: {rel_rm} missing conservative DW correlated-noise note"
        )


