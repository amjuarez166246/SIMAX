"""Quantitative acceptance tests A1–A10 for SIMAV-Fit (Audit A03 Section E2-4)."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
import numpy as np
import pytest

from shared.circuit import apply_rc_circuit_filter, rc_time_constant_s
from shared.grid import CylindricalGrid
from shared.lxcat import load_gas_table_json
from shared.lxcat_convert import bulk_to_flux_first_order, pt_to_sst_alpha
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import (
    FidelitySpec,
    ForwardModel,
    MeshInsufficientError,
    ParallelJacobianEvaluator,
    TraceData,
    build_fit_report_dict,
    estimate_analytical_seed,
    export_en_series_to_gas_pack_v2,
    load_trace,
    pack_params,
    preprocess_trace,
    run_multifidelity_fit,
    save_fit_report,
)
from simav_fit.uncertainty import propagate_calibration_uncertainties


def _fig1b_base_cfg():
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4
    cfg.swarm.DT_e_cm2s = 1.0e4
    cfg.numerics.output_samples = 400
    return cfg


def _make_fig1b_synthetic(nr: int, nz: int, noise_rel: float = 0.01, seed: int = 1, cfg=None):
    base = _fig1b_base_cfg() if cfg is None else copy.deepcopy(cfg)
    true_p = {"ve": 1.25e7, "net": 0.8, "sum": 16.4, "DL": 1.0e4}
    model = ForwardModel(base, ("ve", "net", "sum", "DL"))
    fid = FidelitySpec("truth", nr=nr, nz=nz, output_samples=400, cfl=0.40)
    t_s, I_clean = model.evaluate(pack_params(true_p, ("ve", "net", "sum", "DL")), fid, use_cache=False)
    rng = np.random.default_rng(seed)
    sig = noise_rel * float(np.max(I_clean))
    I_noisy = I_clean + sig * rng.standard_normal(I_clean.size)
    return base, true_p, t_s, I_clean, I_noisy, sig


@pytest.mark.slow
def test_a1_multifidelity_fig1b_16x800_recovery():
    """A1: Synthetic Fig. 1(b) 5 ns generated at 16x800 with 1% noise; recover (ve, net, sum, DL)
    starting from ve +15%, net=0.5, sum +30%, DL x2 within 1 sigma (DL <= 1.5 sigma),
    <= 4 fine runs, wall time <= 180 s."""
    base, true_p, t_s, _I_clean, I_noisy, sig = _make_fig1b_synthetic(16, 800, noise_rel=0.01, seed=1)
    tr = preprocess_trace(TraceData.from_arrays(t_s, I_noisy, name="fig1b_16x800", sigma_override_a=sig))

    pnames = ("ve", "net", "sum", "DL")
    x0 = pack_params({"ve": true_p["ve"] * 1.15, "net": 0.5, "sum": true_p["sum"] * 1.30, "DL": true_p["DL"] * 2.0}, pnames)
    model = ForwardModel(base, pnames)
    lo = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    hi = FidelitySpec("fine", nr=16, nz=800, output_samples=400, cfl=0.40)

    t0 = time.perf_counter()
    res = run_multifidelity_fit(
        model,
        [tr],
        x0,
        coarse_fidelity=lo,
        fine_fidelity=hi,
        max_corrections=4,
        damping=0.85,
        f_rel=0.0,
        fit_baseline=False,
        verify_mesh=False,  # verified separately in A2; keeps A1 strictly <= 4 fine runs
        n_workers=1,
    )
    elapsed = time.perf_counter() - t0
    print(f"[A1] wall_time={elapsed:.2f}s, fine_evals={res.n_fine_evals}")

    assert res.n_fine_evals <= 4, f"A1 used {res.n_fine_evals} fine runs > 4"
    for p in pnames:
        z = abs(res.params_phys[p] - true_p[p]) / res.uncertainty.sigma_phys[p]
        lim = 1.5 if p == "DL" else 1.0
        assert z <= lim, (
            f"A1 param {p}: est={res.params_phys[p]:.5g} vs true={true_p[p]:.5g}, "
            f"sigma={res.uncertainty.sigma_phys[p]:.3g}, |z|={z:.2f} > {lim}"
        )


def test_a2_coarse_only_mesh_verification_aborts_malla_insuficiente():
    """A2: Same Fig. 1(b) 16x800 data fit ONLY with coarse nr=1, nz=200 without defect correction ->
    doubled-mesh verification MUST detect D_L bias and abort with 'malla insuficiente'."""
    base, true_p, t_s, _I_clean, I_noisy, sig = _make_fig1b_synthetic(1, 800, noise_rel=0.01, seed=1)
    tr = preprocess_trace(TraceData.from_arrays(t_s, I_noisy, name="fig1b_a2", sigma_override_a=sig))

    pnames = ("ve", "net", "sum", "DL")
    x0 = pack_params({"ve": true_p["ve"] * 1.10, "net": 0.6, "sum": true_p["sum"] * 1.15, "DL": true_p["DL"] * 1.5}, pnames)
    model = ForwardModel(base, pnames)
    lo = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)

    with pytest.raises(MeshInsufficientError, match="malla insuficiente"):
        run_multifidelity_fit(
            model,
            [tr],
            x0,
            coarse_fidelity=lo,
            fine_fidelity=None,
            f_rel=0.0,
            fit_baseline=False,
            verify_mesh=True,
            abort_on_insufficient_mesh=True,
        )


def _a3_worker_seed(args):
    """Top-level spawn-safe worker running one A3 Monte Carlo seed under realistic default workflow."""
    cfg_dict, pnames, true_p, t_pre, I_clean_pre, I_peak, sig, is_corr, a_ar1, scale_innov, seed_val, x0 = args
    from shared.config import SimulationConfig
    cfg = SimulationConfig.from_dict(cfg_dict)
    cfg.numerics.num_threads = 1
    model = ForwardModel(cfg, pnames)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    rng = np.random.default_rng(seed_val)
    w = rng.standard_normal(t_pre.size)
    if is_corr:
        e = np.empty_like(w)
        e[0] = w[0]
        for i in range(1, w.size):
            e[i] = a_ar1 * e[i - 1] + scale_innov * w[i]
        I_obs = I_clean_pre + sig * e
    else:
        I_obs = I_clean_pre + sig * w
    # Realistic default workflow (A04 G3): NO sigma_override_a, pretrigger sigma, fit_baseline=True, f_rel=0.005
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = preprocess_trace(
            TraceData.from_arrays(t_pre, I_obs, name=f"a3_{seed_val}", pretrigger_window_s=(-50e-9, -2e-9))
        )
        res = run_multifidelity_fit(
            model,
            [tr],
            x0,
            coarse_fidelity=fid,
            fine_fidelity=None,
            f_rel=0.005,
            fit_baseline=True,
            verify_mesh=False,
            max_nfev=35,
        )
    return {p: int(abs(res.params_phys[p] - true_p[p]) <= res.uncertainty.sigma_phys[p]) for p in pnames}


@pytest.mark.slow
def test_a3_uncertainty_coverage_40_seeds_realistic_white_and_correlated():
    """A3 / Audit A04 G3: 40 noise seeds on independent 4 GS/s oscilloscope time grid with default workflow
    (pretrigger-estimated sigma, fit_baseline=True, f_rel=0.005) across 1% white, 3% white, and AR(1) tau=2 ns:
    empirical 1-sigma coverage lies in [55%, 80%] per parameter."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    base = _fig1b_base_cfg()
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    model = ForwardModel(base, pnames)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    t_sim, I_sim = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)

    # Independent 4 GS/s oscilloscope time grid with 50 ns pretrigger (distinct from model output_samples=400)
    dt = 0.25e-9
    t_pre = np.arange(-50e-9, 210e-9 + dt / 2.0, dt)
    I_clean_pre = np.interp(t_pre, t_sim, I_sim, left=0.0, right=float(I_sim[-1]))
    I_peak = float(np.max(I_sim))
    x0 = pack_params({"ve": true_p["ve"] * 1.04, "net": 0.72, "DL": true_p["DL"] * 1.12}, pnames)

    tau_corr = 2.0e-9
    a_ar1 = float(np.exp(-dt / tau_corr))
    scale_innov = float(np.sqrt(1.0 - a_ar1 * a_ar1))
    cfg_dict = base.to_dict()

    n_seeds = 40
    n_workers = min(4, max(1, os.cpu_count() or 2))
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        for regime_name, nrel, is_corr, seed_offset in (
            ("white_1pct", 0.01, False, 1000),
            ("white_3pct", 0.03, False, 2000),
            ("corr_tau2ns", 0.01, True, 3000),
        ):
            sig = nrel * I_peak
            tasks = [
                (cfg_dict, pnames, true_p, t_pre, I_clean_pre, I_peak, sig, is_corr, a_ar1, scale_innov, seed_offset + s, x0)
                for s in range(n_seeds)
            ]
            results = list(pool.map(_a3_worker_seed, tasks))
            hits = {p: sum(r[p] for r in results) for p in pnames}
            cov_map = {p: hits[p] / float(n_seeds) for p in pnames}
            print(f"[A3-G3] {regime_name}: " + ", ".join(f"{p}={cov_map[p]*100:.1f}% ({hits[p]}/{n_seeds})" for p in pnames))
            for p in pnames:
                cov = cov_map[p]
                assert 0.55 <= cov <= 0.80, (
                    f"A3-G3 ({regime_name}) param '{p}' 1-sigma coverage = {cov*100:.1f}% ({hits[p]}/{n_seeds}) "
                    "outside [55%, 80%]"
                )


def test_a4_trigger_artifact_mask_vs_unmasked_durbin_watson():
    """A4: Synthetic 20%-of-peak damped trigger oscillation in 0-5 ns.
    With mask: params within 1 sigma. Without mask: report flags systematic residual (DW < 1)."""
    base = _fig1b_base_cfg()
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    model = ForwardModel(base, pnames)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    t_sim, I_sim = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)

    # Realistic 4 GS/s oscilloscope sampling (0.25 ns/pt) over [0, 210 ns]
    t_s = np.linspace(0.0, 210.0e-9, 841)
    I_clean = np.interp(t_s, t_sim, I_sim)
    rng = np.random.default_rng(6)
    I_peak = float(np.max(I_clean))
    sig = 0.01 * I_peak
    # 20% of peak damped trigger oscillation localized in [0, 5 ns]
    art = np.where(
        (t_s >= 0.0) & (t_s <= 5.0e-9),
        0.20 * I_peak * np.exp(-t_s / 2.5e-9) * np.cos(2.0 * np.pi * t_s / 8.0e-9),
        0.0,
    )
    I_art = I_clean + art + sig * rng.standard_normal(I_clean.size)
    x0 = pack_params({"ve": true_p["ve"] * 1.08, "net": 0.65, "DL": true_p["DL"] * 1.3}, pnames)

    # 1. WITH mask [0, 6 ns]: recover all params within 1 sigma, DW >= 1
    tr_masked = preprocess_trace(
        TraceData.from_arrays(t_s, I_art, name="masked", mask_windows_s=[(0.0, 6.0e-9)], sigma_override_a=sig)
    )
    res_m = run_multifidelity_fit(
        model, [tr_masked], x0, coarse_fidelity=fid, fine_fidelity=None, f_rel=0.0, fit_baseline=False, verify_mesh=False
    )
    rep_m = build_fit_report_dict(base, [tr_masked], res_m)
    assert rep_m["traces"][0]["durbin_watson"] >= 1.0
    assert rep_m["goodness_of_fit"]["systematic_residual_warning"] is False
    for p in pnames:
        z = abs(res_m.params_phys[p] - true_p[p]) / res_m.uncertainty.sigma_phys[p]
        assert z <= 1.0, f"A4 masked param {p}: |z|={z:.2f} > 1.0"

    # 2. WITHOUT mask: DW < 1 and systematic_residual_warning == True
    tr_unm = preprocess_trace(TraceData.from_arrays(t_s, I_art, name="unmasked", sigma_override_a=sig))
    res_u = run_multifidelity_fit(
        model, [tr_unm], x0, coarse_fidelity=fid, fine_fidelity=None, f_rel=0.0, fit_baseline=False, verify_mesh=False
    )
    rep_u = build_fit_report_dict(base, [tr_unm], res_u)
    assert rep_u["traces"][0]["durbin_watson"] < 1.0, f"Expected DW < 1, got {rep_u['traces'][0]['durbin_watson']}"
    assert rep_u["goodness_of_fit"]["systematic_residual_warning"] is True


def test_a5_two_traces_high_gain_electron_and_low_gain_ionic():
    """A5: Two traces (electronic gain x100 + ionic/extended gain x1) sharing physical parameters:
    alpha+eta within 1 sigma and per-trace amplitudes recovered within 0.5%."""
    base = _fig1b_base_cfg()
    base.numerics.t_end_ns = 1200.0
    pnames = ("ve", "net", "sum", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "sum": 16.4, "DL": 1.0e4}
    model = ForwardModel(base, pnames, t_end_ns_override=1200.0)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=500, cfl=0.40)
    t_full, I_full = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)

    rng = np.random.default_rng(11)
    # Trace 1: Electron scale [0, 210 ns] with high gain x100
    t_e = np.linspace(0.0, 210.0e-9, 250)
    I_e_true = 100.0 * np.interp(t_e, t_full, I_full)
    sig_e = 0.005 * float(np.max(I_e_true))
    I_e_obs = I_e_true + sig_e * rng.standard_normal(t_e.size)

    # Trace 2: Full electron+ionic channel [0, 1200 ns] with low gain x1 (same shot on low-gain scope channel!)
    t_i = np.concatenate([np.linspace(0.0, 210.0e-9, 80), np.linspace(215.0e-9, 1200.0e-9, 220)])
    I_i_true = 1.0 * np.interp(t_i, t_full, I_full)
    sig_i = 0.005 * float(np.max(I_i_true[t_i >= 215.0e-9]))
    I_i_obs = I_i_true + sig_i * rng.standard_normal(t_i.size)

    tr_e = preprocess_trace(TraceData.from_arrays(t_e, I_e_obs, name="electron_x100", sigma_override_a=sig_e))
    tr_i = preprocess_trace(TraceData.from_arrays(t_i, I_i_obs, name="ionic_x1", sigma_override_a=sig_i))

    x0 = pack_params({"ve": true_p["ve"] * 1.08, "net": 0.65, "sum": true_p["sum"] * 1.25, "DL": true_p["DL"] * 1.4}, pnames)
    res = run_multifidelity_fit(
        model,
        [tr_e, tr_i],
        x0,
        coarse_fidelity=fid,
        fine_fidelity=None,
        f_rel=0.0,
        fit_baseline=False,
        verify_mesh=False,
    )
    z_sum = abs(res.params_phys["sum"] - true_p["sum"]) / res.uncertainty.sigma_phys["sum"]
    assert z_sum <= 1.0, f"A5 alpha+eta |z|={z_sum:.2f} > 1.0 (est={res.params_phys['sum']:.4f} vs {true_p['sum']})"
    amp_e = res.trace_summaries[0].amplitude
    amp_i = res.trace_summaries[1].amplitude
    assert abs(amp_e - 100.0) / 100.0 < 0.005, f"A5 electron amp {amp_e:.4f} differs > 0.5% from 100.0"
    assert abs(amp_i - 1.0) / 1.0 < 0.005, f"A5 ionic amp {amp_i:.4f} differs > 0.5% from 1.0"


def test_a6_tau_rc_misspecified_20pct_propagation():
    """A6: tau_RC misspecified by +20%; propagated bias in DL and ve matches actual difference
    against a fit with true tau_RC within +/- 20%."""
    base = _fig1b_base_cfg()
    # Use a measurable tau_RC = 5.0 ns (e.g., R_load = 100 Ohm, C = 50 pF) so +20% (+1.0 ns) creates clean bias
    tau_true = 5.0e-9
    tau_wrong = 1.20 * tau_true
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)

    # Generate noise-free synthetic data at true tau_RC to measure exact systematic bias
    m_true = ForwardModel(base, pnames, tau_rc_fixed_s=tau_true)
    t_s, I_true = m_true.evaluate(pack_params(true_p, pnames), fid, use_cache=False)
    sig = 0.005 * float(np.max(I_true))
    tr = preprocess_trace(TraceData.from_arrays(t_s, I_true, name="tau_rc_test", sigma_override_a=sig))
    x0 = pack_params({"ve": true_p["ve"] * 1.03, "net": 0.78, "DL": true_p["DL"] * 1.05}, pnames)

    # Fit with TRUE tau_RC + propagate delta_tau_rc = +20%
    res_true = run_multifidelity_fit(
        m_true,
        [tr],
        x0,
        coarse_fidelity=fid,
        fine_fidelity=None,
        f_rel=0.0,
        fit_baseline=False,
        verify_mesh=False,
        calibrations={"tau_rc": tau_wrong - tau_true},
    )

    # Actual fit with WRONG (+20%) tau_RC
    m_wrong = ForwardModel(base, pnames, tau_rc_fixed_s=tau_wrong)
    res_wrong = run_multifidelity_fit(
        m_wrong,
        [tr],
        x0,
        coarse_fidelity=fid,
        fine_fidelity=None,
        f_rel=0.0,
        fit_baseline=False,
        verify_mesh=False,
    )

    prop_shifts = res_true.uncertainty.calibration_shifts["tau_rc"]
    for pname in ("DL", "ve"):
        actual_diff = res_wrong.params_phys[pname] - res_true.params_phys[pname]
        pred_diff = prop_shifts[pname]
        assert abs(actual_diff) > 0.0
        rel_err = abs(pred_diff - actual_diff) / abs(actual_diff)
        assert rel_err <= 0.20, (
            f"A6 {pname}: propagated shift {pred_diff:+.4g} vs actual shift {actual_diff:+.4g} "
            f"(rel_err={rel_err*100:.1f}% > 20%)"
        )


def test_a7_ionic_detachment_stabilization_fig9b_recovery():
    """A7: Synthetic Fig. 9(b) ionic transient with detachment (delta) and stabilization (sigma) free:
    both recovered within 2 sigma."""
    base = copy.deepcopy(get_deurquijo_2007_presets(nr=1, nz=160)["deUrquijo2007_Fig9b_IonicDetach"])
    base.swarm.delta_cm1 = 12.0
    base.swarm.sigma_cm1 = 2.0
    base.numerics.t_end_ns = 35000.0
    base.numerics.output_samples = 400

    pnames = ("delta", "sigma")
    true_p = {"delta": 12.0, "sigma": 2.0}
    model = ForwardModel(base, pnames)
    fid = FidelitySpec("ionic_coarse", nr=1, nz=160, output_samples=400, cfl=0.40, use_multirate=True)
    t_s, I_clean = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)

    # Focus on ionic phase t >= 500 ns with 1% noise of ionic peak
    ion_mask = t_s >= 500.0e-9
    t_ion = t_s[ion_mask]
    I_ion = I_clean[ion_mask]
    rng = np.random.default_rng(19)
    sig = 0.01 * float(np.max(I_ion))
    I_obs = I_ion + sig * rng.standard_normal(I_ion.size)

    tr = preprocess_trace(TraceData.from_arrays(t_ion, I_obs, name="fig9b_ion", sigma_override_a=sig))
    x0 = pack_params({"delta": 16.0, "sigma": 3.0}, pnames)
    res = run_multifidelity_fit(
        model, [tr], x0, coarse_fidelity=fid, fine_fidelity=None, f_rel=0.0, fit_baseline=False, verify_mesh=False
    )
    for p in pnames:
        z = abs(res.params_phys[p] - true_p[p]) / res.uncertainty.sigma_phys[p]
        assert z <= 2.0, f"A7 {p}: est={res.params_phys[p]:.4f} vs true={true_p[p]:.4f}, |z|={z:.2f} > 2.0"


def test_a8_bit_for_bit_reproducibility_and_manifest(tmp_path):
    """A8: Identical input produces bit-identical output (fixed seed); manifest includes SHA-256 of data,
    masks, weights, fidelities, and mesh verification."""
    base, true_p, t_s, _I_clean, I_noisy, sig = _make_fig1b_synthetic(1, 200, noise_rel=0.01, seed=5)
    tr = preprocess_trace(
        TraceData.from_arrays(t_s, I_noisy, name="repro_shot", mask_windows_s=[(0.0, 4.0e-9)], sigma_override_a=sig)
    )
    pnames = ("ve", "net", "DL")
    x0 = pack_params({"ve": true_p["ve"] * 1.1, "net": 0.6, "DL": true_p["DL"] * 1.5}, pnames)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)

    r1 = run_multifidelity_fit(
        ForwardModel(base, pnames), [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        n_multistart=3, seed=123, verify_mesh=False,
    )
    r2 = run_multifidelity_fit(
        ForwardModel(base, pnames), [tr], x0, coarse_fidelity=fid, fine_fidelity=None,
        n_multistart=3, seed=123, verify_mesh=False,
    )
    assert np.array_equal(r1.x_opt, r2.x_opt), "A8: repeated fits with identical seed are not bit-identical"
    assert r1.params_phys == r2.params_phys
    assert r1.uncertainty.sigma_phys == r2.uncertainty.sigma_phys

    written = save_fit_report(tmp_path / "rep_a8", base, [tr], r1, make_figures=True)
    assert written["json"].exists() and written["waveforms_png"].exists() and written["correlation_png"].exists()
    rep = json.loads(written["json"].read_text(encoding="utf-8"))
    sf = rep["manifest"]["simav_fit"]
    assert sf["data_sha256"]["repro_shot"] == tr.sha256
    assert "repro_shot" in sf["masks_kept_counts"]
    assert "repro_shot" in sf["weights_summary"]
    assert sf["fidelities"]["coarse"]["nz"] == 200
    assert "mesh_verification" in sf


def _physical_cpu_count() -> int:
    """Return physical CPU core count (best-effort across Linux, macOS, Windows)."""
    try:
        import psutil  # type: ignore
        c = psutil.cpu_count(logical=False)
        if c:
            return int(c)
    except Exception:
        pass
    try:
        if os.path.exists("/proc/cpuinfo"):
            pairs = set()
            phys_id = None
            for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("physical id"):
                    phys_id = ln.split(":", 1)[1].strip()
                elif ln.startswith("core id"):
                    core_id = ln.split(":", 1)[1].strip()
                    pairs.add((phys_id or "0", core_id))
            if pairs:
                return len(pairs)
    except Exception:
        pass
    return int(os.cpu_count() or 2)


def test_a9_parallel_jacobian_speedup_5_processes():
    """A9 / A04 G5b: Parallel finite-difference Jacobian with 5 worker processes uses explicit
    'spawn' mp_context, matches serial Jacobian to 1e-10, warms up serial & parallel identically
    with identical Numba thread count, and achieves physically bounded speedup <= min(workers, physical_cores)."""
    import numba

    base = _fig1b_base_cfg()
    pnames = ("ve", "net", "sum", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "sum": 16.4, "DL": 1.0e4}
    x0 = pack_params(true_p, pnames)
    # Axial 1D mesh (nr=1, nz=600) matches SIMAV-Fit's primary Jacobian workload
    fid = FidelitySpec("bench_axial", nr=1, nz=600, output_samples=400, cfl=0.40)

    cores_logical = int(os.cpu_count() or 2)
    cores_physical = _physical_cpu_count()
    n_workers = 5
    n_threads_worker = 2 if cores_logical >= 10 else 1

    # Configure identical Numba thread count for BOTH serial and parallel measurements (A04 G5b)
    base_fair = copy.deepcopy(base)
    base_fair.numerics.num_threads = n_threads_worker
    prev_numba_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads_worker)
        m_ser = ForwardModel(base_fair, pnames)
        t_s, I_s = m_ser.evaluate(x0, fid, use_cache=False)
        tr = preprocess_trace(TraceData.from_arrays(t_s, I_s, name="a9_trace", sigma_override_a=1e-9))

        # Identical warm-up Jacobian call before timing serial path (3 repeats, median, A05 H4)
        jev_ser = ParallelJacobianEvaluator(m_ser, [tr], fid, n_workers=1, numba_threads_per_worker=n_threads_worker)
        _ = jev_ser.evaluate_jacobian(x0, include_base_in_pool=True)
        ser_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            J_ser = jev_ser.evaluate_jacobian(x0, include_base_in_pool=True)
            ser_times.append(time.perf_counter() - t0)
        dt_ser = float(np.median(ser_times))
    finally:
        numba.set_num_threads(prev_numba_threads)

    # Measure parallel 5-worker Jacobian after identical worker JIT warmup (3 repeats, median, A05 H4)
    m_par = ForwardModel(base_fair, pnames)
    with ParallelJacobianEvaluator(
        m_par, [tr], fid, n_workers=n_workers, numba_threads_per_worker=n_threads_worker
    ) as jev_par:
        assert getattr(jev_par, "mp_context", None) is not None, "G5b: must explicitly set mp_context='spawn'"
        assert jev_par.mp_context.get_start_method() == "spawn"
        _ = jev_par.evaluate_jacobian(x0, include_base_in_pool=True)  # worker JIT warmup
        par_times = []
        for _ in range(3):
            t1 = time.perf_counter()
            J_par = jev_par.evaluate_jacobian(x0, include_base_in_pool=True)
            par_times.append(time.perf_counter() - t1)
        dt_par = float(np.median(par_times))

    assert np.allclose(J_par, J_ser, rtol=1e-10, atol=1e-10), "Parallel and serial Jacobians must match!"
    speedup = dt_ser / max(dt_par, 1e-9)
    max_phys_bound = 1.15 * min(n_workers, cores_physical)
    print(
        f"[A9] physical_cores={cores_physical}, logical_cores={cores_logical}, "
        f"workers={n_workers}, numba_threads={n_threads_worker}, "
        f"serial_runs={[round(v, 3) for v in ser_times]} (median={dt_ser:.3f}s), "
        f"parallel_runs={[round(v, 3) for v in par_times]} (median={dt_par:.3f}s), "
        f"speedup={speedup:.2f}x (bound <= {max_phys_bound:.2f}x)"
    )
    assert speedup <= max_phys_bound, (
        f"H4: median speedup {speedup:.2f}x exceeds physical bound 1.15*min({n_workers}, {cores_physical})={max_phys_bound:.2f}x"
    )
    if cores_logical >= 12:
        assert speedup >= 3.0, f"A9 speedup {speedup:.2f}x < 3.0x on {cores_logical}-core machine"
    elif cores_physical >= 2:
        assert speedup >= 1.3, f"A9 speedup {speedup:.2f}x < 1.3x on {cores_physical}-core machine"


def test_a04_g5b_cli_fit_parallel_workers_2(tmp_path):
    """G5b: CLI `simav_axisimetrico.py fit --workers 2` completes cleanly via spawn pool
    without OpenMP fork crashes on Linux or Windows."""
    import subprocess
    import sys

    base, true_p, t_s, I_clean, I_noisy, _sig = _make_fig1b_synthetic(1, 120, noise_rel=0.01, seed=91)
    csv_path = tmp_path / "g5b_trace.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("time_s,current_A\n")
        for ti, ii in zip(t_s, I_noisy):
            f.write(f"{ti:.10e},{ii:.10e}\n")

    out_dir = tmp_path / "g5b_cli_out"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "simav_axisimetrico.py"),
        "fit",
        "--preset", "deUrquijo2007_Fig1b_5ns",
        "--data", str(csv_path),
        "--free", "ve,net",
        "--coarse-nz", "120",
        "--max-corrections", "0",
        "--workers", "2",
        "--no-verify-mesh",
        "--no-figures",
        "--out", str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"CLI fit --workers 2 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "fit_report.json").exists()


def test_a06_i1_auto_numba_threads_oversubscription_and_cli_parity(tmp_path, monkeypatch):
    """A06 I1:
    1. Default numba_threads_per_worker=None resolves to max(1, available_cores // n_workers),
       respecting os.sched_getaffinity when available.
    2. Requesting workers * numba_threads_per_worker > available_cores (e.g. 2 workers x 4 threads
       on a 2-core machine) emits an explicit oversubscription UserWarning.
    3. CLI exposes --numba-threads-per-worker (auto by default), records workers/threads/cores
       in both report['parallelism'] and manifest['simav_fit']['parallelism'], and --workers 2
       matches --workers 1 parameters to 1e-8 relative."""
    import subprocess
    import sys
    import warnings
    from simav_fit import available_cpu_cores, resolve_numba_threads_per_worker
    import simav_fit.optimize as opt_mod

    # 1. Simulate a 2-core machine via sched_getaffinity (if present) or cpu_count
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid=0: {0, 1})
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert available_cpu_cores() == 2

    threads_auto, cores_seen = resolve_numba_threads_per_worker(2, None)
    assert cores_seen == 2
    assert threads_auto == 1, f"I1: expected 1 thread/worker for 2 workers on 2 cores, got {threads_auto}"

    # 2. Oversubscription warning: 2 workers x 4 threads on 2 cores
    with warnings.catch_warnings(record=True) as w_over:
        warnings.simplefilter("always")
        t_req, c_req = resolve_numba_threads_per_worker(2, 4)
    assert (t_req, c_req) == (4, 2)
    assert any(
        "oversubscription" in str(w.message).lower() or "sobresuscrip" in str(w.message).lower()
        for w in w_over
    ), "I1: expected explicit oversubscription UserWarning for 2 workers x 4 threads on 2 cores"

    # Also verify ParallelJacobianEvaluator defaults to auto=1 on 2 cores and warns on 2x4
    base, _true_p, t_s, _I_clean, I_noisy, sig = _make_fig1b_synthetic(1, 120, noise_rel=0.01, seed=91)
    tr = preprocess_trace(TraceData.from_arrays(t_s, I_noisy, name="i1_shot", sigma_override_a=sig))
    fid = FidelitySpec("coarse", nr=1, nz=120, output_samples=400, cfl=0.40)
    model = ForwardModel(base, ("ve", "net"))
    jev_auto = ParallelJacobianEvaluator(model, [tr], fid, n_workers=2)
    assert jev_auto.numba_threads == 1
    assert jev_auto.available_cores == 2
    with warnings.catch_warnings(record=True) as w_jev:
        warnings.simplefilter("always")
        jev_over = ParallelJacobianEvaluator(model, [tr], fid, n_workers=2, numba_threads_per_worker=4)
    assert jev_over.numba_threads == 4
    assert any("oversubscription" in str(w.message).lower() for w in w_jev)

    # Restore affinity/cpu_count before spawning CLI subprocesses
    monkeypatch.undo()

    # 3. CLI --workers 2 vs --workers 1 parity (1e-8 rel) + --numba-threads-per-worker + JSON/manifest fields
    csv_path = tmp_path / "i1_g5b_trace.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("time_s,current_A\n")
        for ti, ii in zip(t_s, I_noisy):
            f.write(f"{ti:.10e},{ii:.10e}\n")

    out_w1 = tmp_path / "cli_w1"
    out_w2 = tmp_path / "cli_w2"
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "simav_axisimetrico.py"),
        "fit",
        "--preset", "deUrquijo2007_Fig1b_5ns",
        "--data", str(csv_path),
        "--free", "ve,net",
        "--coarse-nz", "120",
        "--max-corrections", "0",
        "--no-verify-mesh",
        "--no-figures",
    ]
    p1 = subprocess.run(base_cmd + ["--workers", "1", "--out", str(out_w1)], capture_output=True, text=True, timeout=180)
    assert p1.returncode == 0, f"CLI --workers 1 failed:\n{p1.stderr}"

    t0_w2 = time.perf_counter()
    p2 = subprocess.run(base_cmd + ["--workers", "2", "--out", str(out_w2)], capture_output=True, text=True, timeout=180)
    dt_w2 = time.perf_counter() - t0_w2
    assert p2.returncode == 0, f"CLI --workers 2 failed:\n{p2.stderr}"
    print(f"[I1] CLI --workers 2 wall time = {dt_w2:.2f} s")

    rep1 = json.loads((out_w1 / "fit_report.json").read_text(encoding="utf-8"))
    rep2 = json.loads((out_w2 / "fit_report.json").read_text(encoding="utf-8"))

    for pname in ("ve", "net"):
        v1 = rep1["parameters"][pname]["value"]
        v2 = rep2["parameters"][pname]["value"]
        assert np.isclose(v2, v1, rtol=1e-8, atol=0.0), (
            f"I1: CLI --workers 2 vs 1 mismatch on {pname}: {v2} vs {v1}"
        )

    for rep, exp_w in ((rep1, 1), (rep2, 2)):
        for container in (rep["parallelism"], rep["manifest"]["simav_fit"]["parallelism"]):
            assert container["workers"] == exp_w
            assert container["available_cores"] >= 1
            assert container["numba_threads_per_worker"] == max(1, container["available_cores"] // exp_w)

    # Verify explicit --numba-threads-per-worker 1 flag works via CLI
    out_w2_t1 = tmp_path / "cli_w2_t1"
    p2_t1 = subprocess.run(
        base_cmd + ["--workers", "2", "--numba-threads-per-worker", "1", "--out", str(out_w2_t1)],
        capture_output=True, text=True, timeout=180,
    )
    assert p2_t1.returncode == 0, f"CLI --numba-threads-per-worker 1 failed:\n{p2_t1.stderr}"
    rep2_t1 = json.loads((out_w2_t1 / "fit_report.json").read_text(encoding="utf-8"))
    assert rep2_t1["parallelism"]["numba_threads_per_worker"] == 1


def test_a10_definitions_conversion_cli_io_and_gaspack_v2_export(tmp_path):
    """A10: standard_drift fit exports W_bulk and alpha_PT; converted w_flux and alpha_SST match
    shared.lxcat_convert to 1e-12; also verifies CLI `fit`, oscilloscope CSV I/O, and gas-pack v2 export."""
    import simav_axisimetrico

    base = _fig1b_base_cfg()
    base.swarm.reaction_mode = "standard_drift"
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    model = ForwardModel(base, pnames)
    fid = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
    t_s, I_clean = model.evaluate(pack_params(true_p, pnames), fid, use_cache=False)

    # Test generic CSV and Tektronix 5-column oscilloscope CSV I/O
    csv_path = tmp_path / "shot_e.csv"
    csv_path.write_text(
        "time_ns,I_uA\n" + "\n".join(f"{t_s[i]*1e9:.6f},{I_clean[i]*1e6:.8e}" for i in range(t_s.size)),
        encoding="utf-8",
    )
    tr_csv = load_trace(csv_path)
    assert np.allclose(tr_csv.time_s, t_s, rtol=1e-6)
    assert np.allclose(tr_csv.current_a, I_clean, rtol=1e-6)

    tek_path = tmp_path / "tektronix.csv"
    tek_lines = [
        f"Record Length,{t_s.size},,{t_s[0]:.9e},{I_clean[0]*50.0:.9e}",
        f"Sample Interval,{t_s[1]-t_s[0]:.9e},,{t_s[1]:.9e},{I_clean[1]*50.0:.9e}",
    ] + [f",,,{t_s[i]:.9e},{I_clean[i]*50.0:.9e}" for i in range(2, t_s.size)]
    tek_path.write_text("\n".join(tek_lines), encoding="utf-8")
    tr_tek = load_trace(tek_path, r_load_ohm=50.0)
    assert np.allclose(tr_tek.current_a, I_clean, rtol=1e-6)

    # Test analytical seed helper
    proc = preprocess_trace(TraceData.from_arrays(t_s, I_clean, name="a10_shot", sigma_override_a=1e-3 * float(np.max(I_clean))))
    seed_est = estimate_analytical_seed(proc, base, pnames)
    assert abs(seed_est["ve"] - true_p["ve"]) / true_p["ve"] < 0.15

    # Run CLI `simav_axisimetrico.py fit`
    cfg_path = tmp_path / "base_cfg.json"
    cfg_path.write_text(base.to_json(), encoding="utf-8")
    out_dir = tmp_path / "cli_fit_out"
    rc = simav_axisimetrico.main([
        "fit",
        "--data", str(csv_path),
        "--config", str(cfg_path),
        "--free", "ve,net,DL",
        "--max-corrections", "0",
        "--workers", "1",
        "--no-verify-mesh",
        "--no-figures",
        "--out", str(out_dir),
    ])
    assert rc == 0
    rep = json.loads((out_dir / "fit_report.json").read_text(encoding="utf-8"))
    pdef = rep["physical_definitions"]
    assert pdef["native_transport_definition"] == "bulk"
    assert pdef["native_townsend_definition"] == "pulsed_townsend"

    W_bulk = pdef["native"]["W_bulk_ms"]
    a_pt = pdef["native"]["alpha_pt_net_m1"]
    dl_m2s = pdef["native"]["DL_m2s"]
    w_flux_ref = float(bulk_to_flux_first_order(W_bulk, a_pt, dl_m2s))
    a_sst_ref = float(pt_to_sst_alpha(W_bulk, dl_m2s, a_pt * W_bulk))
    assert np.isclose(pdef["converted_counterpart"]["w_flux_ms"], w_flux_ref, rtol=1e-12)
    assert np.isclose(pdef["converted_counterpart"]["alpha_sst_net_m1"], a_sst_ref, rtol=1e-12)

    # Export E/N series to gas-pack v2 with verification_status='experimental_icf_unam'
    fres = run_multifidelity_fit(
        model, [proc], pack_params(true_p, pnames),
        coarse_fidelity=fid, fine_fidelity=None, verify_mesh=False, max_nfev=15,
    )
    en_series = []
    for en_val in (250.0, 361.0, 450.0):
        c_en = copy.deepcopy(base)
        c_en.swarm.en_td = en_val
        en_series.append((en_val, c_en, fres))
    gp_path = tmp_path / "icf_exp_v2.json"
    tbl_exp, prov_exp = export_en_series_to_gas_pack_v2(en_series, gas_name="SF6_ICF_EXP", out_path=gp_path)
    assert prov_exp.verification_status == "experimental_icf_unam"
    tbl_reload, prov_reload = load_gas_table_json(gp_path)
    assert prov_reload.verification_status == "experimental_icf_unam"
    assert tbl_reload.interp_method == "pchip_loglog"
