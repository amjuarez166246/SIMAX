"""Acceptance tests for Audit P8 (M5, m1-m13, E1, E2, E4)."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
import numpy as np
import pytest

from shared.config import (
    SimulationConfig,
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    SpaceChargeConfig,
    NumericsConfig,
)
from shared.grid import CylindricalGrid
from shared.cathode import uv_laser_pulse_eq7, transverse_chord_source_2d
from gpu_version.batch_sweep import run_gpu_parameter_sweep
from cpu_version.solver import run_cpu_simulation


def test_p8_m5_batch_sweep_validation():
    """Audit M5: batch sweep must reject unsupported options and mismatched geometries/schemes."""
    base = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=8, nz=32, beta_stretch=2.0),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", back_diffusion_model="ideal"),
        numerics=NumericsConfig(t_end_ns=10.0, output_samples=20),
    )

    # Space charge enabled -> ValueError
    c_sc = copy.deepcopy(base)
    c_sc.space_charge.enabled = True
    with pytest.raises(ValueError, match="space_charge"):
        run_gpu_parameter_sweep([base, c_sc])

    # Robin sink -> ValueError
    c_rob = copy.deepcopy(base)
    c_rob.laser.back_diffusion_model = "robin"
    with pytest.raises(ValueError, match="robin"):
        run_gpu_parameter_sweep([base, c_rob])

    # Mismatched r_elec_cm -> ValueError
    c_re = copy.deepcopy(base)
    c_re.mesh.r_elec_cm = 3.0
    with pytest.raises(ValueError, match="r_elec_cm"):
        run_gpu_parameter_sweep([base, c_re])

    # Mismatched r_max_cm -> ValueError
    c_rm = copy.deepcopy(base)
    c_rm.mesh.r_max_cm = 5.0
    with pytest.raises(ValueError, match="r_max_cm"):
        run_gpu_parameter_sweep([base, c_rm])

    # Mismatched flux_scheme -> ValueError (default is now muscl_koren per A04 G1)
    c_fs = copy.deepcopy(base)
    c_fs.numerics.flux_scheme = "sg_muscl"
    with pytest.raises(ValueError, match="flux_scheme"):
        run_gpu_parameter_sweep([base, c_fs])

    # Mismatched reaction_mode -> ValueError
    c_rmode = copy.deepcopy(base)
    c_rmode.swarm.reaction_mode = "standard_drift"
    with pytest.raises(ValueError, match="reaction_mode"):
        run_gpu_parameter_sweep([base, c_rmode])

    # Unsupported ssprk3 -> ValueError
    c_rk3 = copy.deepcopy(base)
    c_rk3.numerics.time_integrator = "ssprk3"
    with pytest.raises(ValueError, match="ssprk3|time_integrator"):
        run_gpu_parameter_sweep([base, c_rk3])


def test_p8_m1_exact_fwhm_m7_no_imex_flag_m9_swarm_validation():
    """Audit m1 (exact Eq. 7 FWHM), m7 (dead use_imex_reactions removed), m9 (SwarmConfig.validate)."""
    # m1: actual FWHM of Eq. (7) must match requested fwhm_ns to < 0.05%
    laser = LaserCathodeConfig(pulse_type="uv_laser_eq7", fwhm_ns=5.0)
    t0 = laser.t0_s
    t = np.linspace(0.0, 10.0 * t0, 50000)
    st = uv_laser_pulse_eq7(t, t0)
    half = 0.5 * float(np.max(st))
    above = t[st >= half]
    measured_fwhm_ns = float((above[-1] - above[0]) * 1e9)
    assert abs(measured_fwhm_ns - 5.0) / 5.0 < 5.0e-4, f"Measured FWHM = {measured_fwhm_ns:.5f} ns"

    # m7: dead use_imex_reactions removed from NumericsConfig, legacy JSON still loads
    assert not hasattr(NumericsConfig(), "use_imex_reactions")
    legacy = SimulationConfig().to_dict()
    legacy["numerics"]["use_imex_reactions"] = True
    loaded = SimulationConfig.from_dict(legacy)
    loaded.validate()

    # m9: SwarmConfig.validate rejects non-positive velocities and negative coefficients
    bad_ve = SimulationConfig(swarm=SwarmConfig(ve_cms=0.0))
    with pytest.raises(ValueError):
        bad_ve.validate()
    bad_alpha = SimulationConfig(swarm=SwarmConfig(alpha_cm1=-1.0))
    with pytest.raises(ValueError):
        bad_alpha.validate()
    bad_dl = SimulationConfig(swarm=SwarmConfig(DL_e_cm2s=-5.0))
    with pytest.raises(ValueError):
        bad_dl.validate()


def test_p8_m3_chord_source_quadrature_and_m2_width():
    """Audit m3: cell-averaged chord source eliminates -0.32% bias and respects ionization_order_m=2."""
    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=96, nz=64, beta_stretch=2.0)
    grid = CylindricalGrid(mesh, beam_diameter_m=0.004, z0_m=0.015, refine_z=True)

    # m3a: fraction inside R_elec = 4 cm for R_max = 5 cm (exact 3D chord fraction = 0.79998)
    s_rz_m1 = transverse_chord_source_2d(grid, beam_diameter_m=0.004, z0_m=0.015, ionization_order_m=1)
    assert abs(float(np.sum(s_rz_m1 * grid.cell_volumes)) - 1.0) < 1e-13
    frac_elec = float(np.sum(s_rz_m1 * (grid.collector_areas[:, None] * grid.dz_arr[None, :])))
    assert abs(frac_elec - 0.79998) < 5.0e-4, f"Chord collector fraction = {frac_elec:.6f}, expected ~0.79998"

    # m3b: m = 2 narrows Gaussian variance in z by factor 2 (width by sqrt(2))
    mesh_fine_z = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=32, nz=256, beta_stretch=2.0)
    grid_fz = CylindricalGrid(mesh_fine_z, beam_diameter_m=0.004, z0_m=0.015, refine_z=True)
    s_fz_m1 = transverse_chord_source_2d(grid_fz, beam_diameter_m=0.004, z0_m=0.015, ionization_order_m=1)
    s_fz_m2 = transverse_chord_source_2d(grid_fz, beam_diameter_m=0.004, z0_m=0.015, ionization_order_m=2)
    z_var_m1 = float(np.sum(s_fz_m1 * ((grid_fz.z_centers[None, :] - 0.015) ** 2) * grid_fz.cell_volumes))
    z_var_m2 = float(np.sum(s_fz_m2 * ((grid_fz.z_centers[None, :] - 0.015) ** 2) * grid_fz.cell_volumes))
    ratio = z_var_m1 / max(z_var_m2, 1e-30)
    assert abs(ratio - 2.0) < 0.02, f"Expected z-variance ratio m1/m2 ~ 2.0, got {ratio:.4f}"


def test_p8_m4_smooth_radial_grid_and_m5_1d_collector_weight():
    """Audit m4 (radial stretch_ratio_max < 1.3) and m5 (nr=1 uses 1D collector weight = 1.0)."""
    for nr in (48, 64, 128):
        mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=nr, nz=64, beta_stretch=2.5)
        grid = CylindricalGrid(mesh, beam_diameter_m=0.004)
        assert grid.stretch_ratio_max < 1.3, f"nr={nr}: stretch_ratio_max={grid.stretch_ratio_max:.3f} >= 1.3"

    # m5: nr = 1 must give collector_weights == [1.0] even when r_elec_cm < r_max_cm
    mesh_1d = MeshConfig(gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.0, nr=1, nz=64)
    grid_1d = CylindricalGrid(mesh_1d, beam_diameter_m=0.004)
    assert abs(float(grid_1d.collector_weights[0]) - 1.0) < 1e-14
    assert abs(float(grid_1d.collector_areas[0]) - float(grid_1d.cell_areas[0])) < 1e-14


def test_p8_m12_quadrature_parity_and_e1_e2_telemetry():
    """Audit m12 (CDF laser parity), E1 (clipped_carrier_count), and E2 (space-charge-off distortion warning)."""
    cfg = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=4.0, nr=8, nz=120, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="uv_laser_eq7", fwhm_ns=5.0, n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(pressure_torr=778.0, alpha_cm1=8.6, eta_cm1=7.0, ve_cms=1.25e7, DL_e_cm2s=1e4, DT_e_cm2s=1e4),
        numerics=NumericsConfig(t_end_ns=180.0, cfl=0.35, output_samples=200, backend="numba_cpu"),
    )
    res_nb = run_cpu_simulation(cfg)
    assert "clipped_carrier_count" in res_nb.metadata
    assert res_nb.metadata["clipped_carrier_count"] == 0.0
    assert "estimated_sc_field_distortion" in res_nb.metadata
    assert res_nb.metadata["estimated_sc_field_distortion"] < 0.02

    cfg_tf = copy.deepcopy(cfg)
    cfg_tf.numerics.backend = "tf_xla_cpu"
    res_tf = run_cpu_simulation(cfg_tf)
    assert "clipped_carrier_count" in res_tf.metadata
    assert res_tf.metadata["clipped_carrier_count"] == 0.0
    assert "estimated_sc_field_distortion" in res_tf.metadata

    # m12: Numba and TF-XLA must match tightly (< 1e-3 RMS) on 5 ns UV laser pulse
    ie_tf = np.interp(res_nb.time_s, res_tf.time_s, res_tf.I_e)
    rel_rms = float(np.sqrt(np.mean((res_nb.I_e - ie_tf) ** 2)) / np.sqrt(np.mean(res_nb.I_e ** 2)))
    assert rel_rms < 1.0e-3, f"m12 Numba vs TF-XLA 5 ns laser rel RMS = {rel_rms:.4e} >= 1e-3"

    # E2: high N0 with space_charge OFF must emit UserWarning and flag estimated_sc_field_distortion > 0.02
    cfg_hi = copy.deepcopy(cfg)
    cfg_hi.laser.n0_electrons = 5.0e10
    cfg_hi.numerics.t_end_ns = 30.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_hi = run_cpu_simulation(cfg_hi)
    assert res_hi.metadata["estimated_sc_field_distortion"] > 0.02
    assert any("space-charge" in str(w.message).lower() or "delta e" in str(w.message).lower() for w in caught)


def test_p8_m11_installer_hardening(tmp_path):
    """Audit m11: installer refuses non-empty non-Simav dirs and uses safe desktop resolution."""
    import importlib.util

    inst_path = Path("packaging/installer_gui.py").resolve()
    spec = importlib.util.spec_from_file_location("simav_installer_gui", inst_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    perform_install = mod.perform_install

    non_empty = tmp_path / "user_important_folder"
    non_empty.mkdir()
    (non_empty / "important.txt").write_text("do not delete", encoding="utf-8")

    logs = []
    ok = perform_install(
        non_empty,
        meta={"variant": "cpu", "app_name": "SIMAV_AXISIMETRICO (CPU)", "version": "1.2.0", "requirements_file": "requirements-cpu.txt"},
        install_deps=False,
        create_shortcuts=False,
        run_selftest=False,
        log_cb=logs.append,
    )
    assert not ok, "Installer must refuse non-empty directory not created by installer"
    assert (non_empty / "important.txt").exists()

    src = inst_path.read_text(encoding="utf-8")
    assert "GetFolderPath('Desktop')" in src or 'GetFolderPath("Desktop")' in src


def test_p8_m13_fig1_all_three_pulses_drift_velocity():
    """Audit m13: midpoint v_e extractor must give < 1% error on Dirac, 5 ns, and 15 ns pulses."""
    from shared.swarm_presets import get_deurquijo_2007_presets
    from shared.analytical import raether_electron_current, laser_convolved_electron_current
    from shared.verification import _extract_drift_velocity_midpoints

    presets = get_deurquijo_2007_presets(nr=2, nz=400)
    for name in ("deUrquijo2007_Fig1a_Dirac", "deUrquijo2007_Fig1b_5ns", "deUrquijo2007_Fig1c_15ns"):
        c = presets[name]
        t = np.linspace(0.0, c.numerics.t_end_s, 600)
        if c.laser.pulse_type == "dirac_delta":
            I = raether_electron_current(t, c.laser.n0_electrons, c.mesh.d_m, c.swarm.ve_ms, c.swarm.alpha_m1, c.swarm.eta_m1)
        else:
            I = laser_convolved_electron_current(t, c.laser.n0_electrons, c.mesh.d_m, c.swarm.ve_ms, c.swarm.alpha_m1, c.swarm.eta_m1, 0.0, c.laser.t0_s)
        ve_cms = _extract_drift_velocity_midpoints(
            t, I, c.mesh.d_m, net_ionization_m1=c.swarm.alpha_m1 - c.swarm.eta_m1
        ) * 100.0
        rel_err = abs(ve_cms - 1.25e7) / 1.25e7
        assert rel_err < 0.01, f"{name}: extracted v_e={ve_cms:.4e} (err={rel_err*100:.2f}% >= 1%)"
        if name == "deUrquijo2007_Fig1c_15ns":
            # Paper reports 1.242e7 cm/s (-0.64%, negative bias) for 15 ns pulse
            assert ve_cms < 1.25e7, f"Fig1c 15ns should have slight negative bias like paper (1.242e7), got {ve_cms:.4e}"


def test_r2_peak_distortion_estimator_across_full_run():
    """Re-audit R2: estimated_sc_field_distortion must track the peak carrier count
    across the run (not just t_end), agreeing within 5% between 110 ns and 24000 ns
    in both Numba and TF-XLA, and triggering the >2% warning at n0=2e6 for both durations."""
    import copy
    from shared.swarm_presets import get_deurquijo_2007_presets
    from cpu_version.solver import run_cpu_simulation

    base = get_deurquijo_2007_presets(nr=4, nz=120)["deUrquijo2007_Fig4_IonDrift"]
    base.space_charge.enabled = False
    base.numerics.output_samples = 200

    for backend in ("numba_cpu", "tf_xla_cpu"):
        ests = {}
        for t_end in (110.0, 24000.0):
            c = copy.deepcopy(base)
            c.numerics.backend = backend
            c.numerics.t_end_ns = t_end
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = run_cpu_simulation(c)
            ests[t_end] = r.metadata["estimated_sc_field_distortion"]
        rel_diff = abs(ests[24000.0] - ests[110.0]) / max(ests[110.0], 1e-30)
        assert rel_diff < 0.05, (
            f"{backend}: 110 ns ({ests[110.0]:.4e}) vs 24000 ns ({ests[24000.0]:.4e}) "
            f"differ by {rel_diff*100:.2f}% >= 5%"
        )

        # With n0_electrons = 2e6, the >2% warning must fire for BOTH 110 ns and 24000 ns
        for t_end in (110.0, 24000.0):
            c = copy.deepcopy(base)
            c.numerics.backend = backend
            c.numerics.t_end_ns = t_end
            c.laser.n0_electrons = 2.0e6
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = run_cpu_simulation(c)
            sc_warns = [w for w in caught if "space-charge field distortion" in str(w.message)]
            assert len(sc_warns) >= 1, (
                f"{backend} t_end={t_end} ns with n0=2e6 did not emit distortion warning "
                f"(est={r.metadata['estimated_sc_field_distortion']:.4e})"
            )
            assert r.metadata["estimated_sc_field_distortion"] > 0.02


def test_r8_ve_extractor_domain_guard_and_bias():
    """Re-audit R8: _extract_drift_velocity_midpoints accepts optional net_ionization_m1,
    raises ValueError when net_ionization_m1 * d <= 0 (alpha <= eta), documents its bias
    and warns against experimental fitting, and has < 1% bias for 0 < (alpha-eta) <= 0.8 cm^-1
    with FWHM <= 15 ns on exact analytical waveforms."""
    from shared.analytical import raether_electron_current, laser_convolved_electron_current
    from shared.constants import EQ7_FWHM_OVER_T0
    from shared.verification import _extract_drift_velocity_midpoints

    d_m = 0.02
    ve_true = 1.25e5  # 1.25e7 cm/s
    t = np.linspace(0.0, 220.0e-9, 2000)

    # 0. Audit A03 F5: calling without mandatory net_ionization_m1 MUST raise TypeError
    I_sample = raether_electron_current(t, 1.0e6, d_m, ve_true, 860.0, 780.0)
    with pytest.raises(TypeError):
        _extract_drift_velocity_midpoints(t, I_sample, d_m)  # type: ignore[call-arg]

    # 1. alpha < eta and alpha == eta must raise ValueError when net_ionization_m1 is passed
    for net_cm1 in (-2.0, -0.5, 0.0):
        alpha_m1 = max(net_cm1, 0.0) * 100.0 + 500.0
        eta_m1 = alpha_m1 - net_cm1 * 100.0
        I_att = raether_electron_current(t, 1.0e6, d_m, ve_true, alpha_m1, eta_m1)
        with pytest.raises(ValueError):
            _extract_drift_velocity_midpoints(t, I_att, d_m, net_ionization_m1=alpha_m1 - eta_m1)

    # 2. Valid domain 0 < (alpha - eta) <= 0.8 cm^-1 with FWHM in {0, 5, 15} ns: bias < 1%
    for net_cm1 in (0.2, 0.8):
        alpha_m1 = 860.0
        eta_m1 = alpha_m1 - net_cm1 * 100.0
        for fwhm_ns in (0.0, 5.0, 15.0):
            if fwhm_ns == 0.0:
                I = raether_electron_current(t, 1.0e6, d_m, ve_true, alpha_m1, eta_m1)
            else:
                t0_s = (fwhm_ns / EQ7_FWHM_OVER_T0) * 1.0e-9
                I = laser_convolved_electron_current(t, 1.0e6, d_m, ve_true, alpha_m1, eta_m1, 0.0, t0_s)
            ve_est = _extract_drift_velocity_midpoints(t, I, d_m, net_ionization_m1=alpha_m1 - eta_m1)
            rel_err = abs(ve_est - ve_true) / ve_true
            assert rel_err < 0.01, (
                f"net={net_cm1} cm^-1, fwhm={fwhm_ns} ns: bias={rel_err*100:.3f}% >= 1%"
            )

    # 3. Docstring must document domain, measured bias, and warn against experimental fitting
    doc = (_extract_drift_velocity_midpoints.__doc__ or "").lower()
    assert "net_ionization_m1" in doc
    assert "experimental" in doc
    assert "bias" in doc or "sesgo" in doc
