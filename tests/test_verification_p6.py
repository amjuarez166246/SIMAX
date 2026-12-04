"""Acceptance tests for Audit P6 (M6, M8, E3): independent 1D oracle, Fig. 3 presets, flux-coupled vs Brambring."""

from __future__ import annotations

import numpy as np

from shared.swarm_presets import get_deurquijo_2007_presets
from shared.analytical import brambring_electron_current
from cpu_version.solver import run_cpu_simulation


def test_p6_fig3_presets_and_flux_coupled_vs_standard_drift_references():
    """Audit P6 (M6, E3): Fig. 3 has all 3 DL presets; flux_coupled & standard_drift each match their own reference."""
    from shared.reference_1d import run_1d_flux_coupled_electron_reference

    presets = get_deurquijo_2007_presets(nr=2, nz=600)
    for key in (
        "deUrquijo2007_Fig3_LaserDiff_DL0",
        "deUrquijo2007_Fig3_LaserDiff_DL2e3",
        "deUrquijo2007_Fig3_LaserDiff",
    ):
        assert key in presets, f"Missing Fig. 3 preset: {key}"

    # Verify Fig. 3 DL=5e4 in flux_coupled_2007 against converged 1D flux-coupled reference (< 1% RMS)
    c3 = presets["deUrquijo2007_Fig3_LaserDiff"]
    r3 = run_cpu_simulation(c3)
    ref_fc = run_1d_flux_coupled_electron_reference(
        r3.time_s, c3.laser.n0_electrons, c3.mesh.d_m, c3.swarm.ve_ms,
        c3.swarm.alpha_m1, c3.swarm.eta_m1, c3.swarm.DL_e_m2s,
        pulse_type="uv_laser_eq7", t0_s=c3.laser.t0_s,
    )
    rms_fc = float(np.sqrt(np.mean((r3.I_e - ref_fc) ** 2)) / np.sqrt(np.mean(ref_fc ** 2)))
    assert rms_fc < 0.01, f"Fig. 3 (DL=5e4, flux_coupled) RMS vs 1D flux-coupled ref = {rms_fc:.4e}"

    # Verify Fig. 2 in standard_drift against Brambring (< 1% RMS)
    c2_sd = get_deurquijo_2007_presets(nr=4, nz=600)["deUrquijo2007_Fig2_Diff"]
    c2_sd.swarm.reaction_mode = "standard_drift"
    r2_sd = run_cpu_simulation(c2_sd)
    ref_br = brambring_electron_current(
        r2_sd.time_s, c2_sd.laser.n0_electrons, c2_sd.mesh.d_m, c2_sd.swarm.ve_ms,
        c2_sd.swarm.alpha_m1, c2_sd.swarm.eta_m1, c2_sd.swarm.DL_e_m2s, absorbing_anode=True,
    )
    mask = r2_sd.time_ns > 5.0
    rms_br = float(np.sqrt(np.mean((r2_sd.I_e[mask] - ref_br[mask]) ** 2)) / np.sqrt(np.mean(ref_br[mask] ** 2)))
    assert rms_br < 0.01, f"Fig. 2 (standard_drift) RMS vs Brambring = {rms_br:.4e}"


def test_p6_e3_fig8_and_fig9b_against_independent_1d_oracle():
    """Audit P6 (M8, E3): Figs. 8 and 9(b) match the independent 1D drift-reaction oracle (< 2% RMS)."""
    from shared.reference_1d import run_1d_drift_reference

    for preset_name in ("deUrquijo2007_Fig8_StrongDetach", "deUrquijo2007_Fig9b_IonicDetach"):
        cfg = get_deurquijo_2007_presets(nr=2, nz=200)[preset_name]
        res = run_cpu_simulation(cfg)
        t_ref, I_ref = run_1d_drift_reference(
            N=400,
            d=cfg.mesh.d_m,
            ve=cfg.swarm.ve_ms,
            vn=cfg.swarm.vnu_ms,
            vp=cfg.swarm.vp_ms,
            al=cfg.swarm.alpha_m1,
            et=cfg.swarm.eta_m1,
            de=cfg.swarm.delta_m1,
            sg=cfg.swarm.sigma_m1,
            t_end=cfg.numerics.t_end_s,
            n_out=601,
            cfl=0.5,
        )
        i_tot_ref = np.interp(res.time_s, t_ref, I_ref.sum(axis=1) * cfg.laser.n0_electrons)
        mask = res.time_ns > 500.0
        rel_rms = float(
            np.sqrt(np.mean((res.I_sato[mask] - i_tot_ref[mask]) ** 2))
            / np.sqrt(np.mean(i_tot_ref[mask] ** 2))
        )
        assert rel_rms < 0.02, f"{preset_name} vs independent 1D oracle RMS = {rel_rms:.4e} >= 0.02"
