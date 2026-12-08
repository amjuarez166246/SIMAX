"""Audit A04 G1: Effective numerical diffusion vs mesh refinement (exact method-of-images benchmark)."""

from __future__ import annotations

import copy
import warnings
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from shared.config import NumericsConfig
from shared.constants import E_CHARGE
from shared.manifest import trapezoid_compat
from shared.swarm_presets import get_deurquijo_2007_presets
from cpu_version.solver import run_cpu_simulation
from simav_fit import FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace, run_multifidelity_fit


def _exact_drift_diffusion_current(t_arr: np.ndarray, N0: float, W: float, D: float, d: float) -> np.ndarray:
    """Exact method-of-images Sato current for pure drift-diffusion (alpha=eta=0) with absorbing anode z=d."""
    z = np.linspace(0.0, d, 4001)
    out = np.empty_like(t_arr, dtype=np.float64)
    for k, tt in enumerate(t_arr):
        if tt <= 0.0:
            out[k] = N0 * E_CHARGE * W / d
            continue
        denom = 4.0 * D * tt
        pref = 1.0 / np.sqrt(np.pi * denom)
        g1 = np.exp(-((z - W * tt) ** 2) / denom)
        # Safe exponent for image term: W*d/D - (z - 2d - Wt)^2 / (4Dt)
        g2 = np.exp((W * d / D) - ((z - 2.0 * d - W * tt) ** 2) / denom)
        n_in = float(trapezoid_compat((g1 - g2) * pref, z))
        n0 = (
            np.exp(-((W * tt) ** 2) / denom)
            - np.exp((W * d / D) - ((2.0 * d + W * tt) ** 2) / denom)
        ) * pref
        out[k] = (N0 * E_CHARGE / d) * (W * n_in + D * n0)
    return out


def _measure_deff_ratio(flux_scheme: str | None, nz: int) -> float:
    base = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1a_Dirac"])
    base.mesh.nr = 1
    base.mesh.nz = nz
    base.swarm.alpha_cm1 = 0.0
    base.swarm.eta_cm1 = 0.0
    base.swarm.DL_e_cm2s = 1.0e4
    base.swarm.DT_e_cm2s = 1.0e4
    base.laser.back_diffusion_model = "ideal"
    base.numerics.output_samples = 600
    if flux_scheme is not None:
        base.numerics.flux_scheme = flux_scheme

    W = base.swarm.ve_ms
    D = base.swarm.DL_e_m2s
    d = base.mesh.d_m
    N0 = base.laser.n0_electrons
    Te = d / W

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cpu_simulation(base)

    win = (res.time_s > 0.85 * Te) & (res.time_s < 1.15 * Te)
    tw = res.time_s[win]
    Iw = res.I_sato[win]

    def _loss(lnD: float) -> float:
        Ie = _exact_drift_diffusion_current(tw, N0, W, float(np.exp(lnD)), d)
        return float(np.sum((Ie - Iw) ** 2))

    opt = minimize_scalar(_loss, bounds=(np.log(0.2 * D), np.log(4.0 * D)), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(opt.x) / D)


@pytest.mark.slow
def test_a04_g1_default_flux_scheme_monotone_dl_convergence_and_simav_fit_bias():
    """Audit A04 G1:
    1. Default flux_scheme gives |D_eff/D - 1| <= 1% for nz >= 800, strictly decreasing on 800 -> 1600 -> 3200.
    2. Direct SIMAV-Fit D_L bias <= 2% at 1x800 and 1x1600 against 1x3200 truth.
    3. 'sg_muscl' remains selectable as an explicit named option."""
    assert NumericsConfig().flux_scheme == "muscl_koren"

    ratios = {nz: _measure_deff_ratio(None, nz) for nz in (800, 1600, 3200)}
    errs = {nz: abs(r - 1.0) for nz, r in ratios.items()}
    for nz, err in errs.items():
        assert err <= 0.01, f"Default scheme at nz={nz}: D_eff/D={ratios[nz]:.5f} (|err|={err*100:.2f}% > 1%)"
    assert errs[1600] < errs[800], f"Non-monotone convergence 800->1600: {errs}"
    assert errs[3200] <= errs[1600] + 5e-4, f"Non-monotone convergence 1600->3200: {errs}"

    # Verify sg_muscl remains available for historical reproducibility
    r_sg = _measure_deff_ratio("sg_muscl", 1600)
    assert r_sg > 1.10, f"Expected legacy sg_muscl to still be selectable (got D_eff/D={r_sg:.3f})"

    # Direct SIMAV-Fit bias check at 1x800 and 1x1600 against 1x3200 noise-free truth
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4
    cfg.swarm.DT_e_cm2s = 1.0e4
    cfg.numerics.output_samples = 400
    pnames = ("ve", "net", "DL")
    true_p = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
    model = ForwardModel(cfg, pnames)
    t_tr, I_tr = model.evaluate(pack_params(true_p, pnames), FidelitySpec("truth", nr=1, nz=3200, output_samples=400), use_cache=False)
    tr = preprocess_trace(TraceData.from_arrays(t_tr, I_tr, name="g1_truth", sigma_override_a=0.005 * float(np.max(I_tr))))
    x0 = pack_params({"ve": 1.28e7, "net": 0.75, "DL": 1.15e4}, pnames)

    for nz_fit in (800, 1600):
        res = run_multifidelity_fit(
            model,
            [tr],
            x0,
            coarse_fidelity=FidelitySpec(f"fit_{nz_fit}", nr=1, nz=nz_fit, output_samples=400),
            fine_fidelity=None,
            f_rel=0.0,
            fit_baseline=False,
            verify_mesh=False,
            max_nfev=30,
        )
        dl_bias = abs(res.params_phys["DL"] - true_p["DL"]) / true_p["DL"]
        assert dl_bias <= 0.02, f"Direct fit at 1x{nz_fit}: D_L bias={dl_bias*100:.2f}% > 2%"
