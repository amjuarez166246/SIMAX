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
