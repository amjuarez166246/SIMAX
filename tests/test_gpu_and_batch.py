"""Cross-backend parity tests: Numba CPU vs TF-XLA CPU vs GPU Batch Sweep."""

from __future__ import annotations

import copy
import numpy as np

from shared.config import SimulationConfig, MeshConfig, LaserCathodeConfig, SwarmConfig, NumericsConfig
from cpu_version.solver import run_cpu_simulation
from gpu_version.solver import run_gpu_simulation
from gpu_version.batch_sweep import run_gpu_parameter_sweep


def test_numba_vs_tf_xla_cpu_parity():
    cfg_nb = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=12, nz=80, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="uv_laser_eq7", fwhm_ns=5.0, n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=6.0, eta_cm1=4.5, ve_cms=1.25e7, DL_e_cm2s=1e4, DT_e_cm2s=1.5e4),
        numerics=NumericsConfig(t_end_ns=180.0, cfl=0.35, output_samples=150, backend="numba_cpu"),
    )
    cfg_tf = copy.deepcopy(cfg_nb)
    cfg_tf.numerics.backend = "tf_xla_cpu"

    res_nb = run_cpu_simulation(cfg_nb)
    res_tf = run_cpu_simulation(cfg_tf)

    # Interpolate TF waveform onto Numba time grid and verify tight agreement
    ie_tf_interp = np.interp(res_nb.time_s, res_tf.time_s, res_tf.I_e)
    rel_err = float(np.sqrt(np.mean((res_nb.I_e - ie_tf_interp) ** 2)) / np.sqrt(np.mean(res_nb.I_e ** 2)))
    assert rel_err < 0.015, f"Numba vs TF-XLA mismatch: {rel_err:.4f}"


def test_gpu_batch_sweep_vectorized():
    base = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=8, nz=64, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="dirac_delta", n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=5.0, eta_cm1=4.0, ve_cms=1.25e7, DL_e_cm2s=5e3, DT_e_cm2s=5e3),
        numerics=NumericsConfig(t_end_ns=170.0, cfl=0.35, output_samples=120, backend="tf_xla_gpu"),
    )
    cfgs = []
    for alpha_val in (4.5, 5.5, 6.5):
        c = copy.deepcopy(base)
        c.swarm.alpha_cm1 = alpha_val
        c.label = f"alpha={alpha_val}"
        cfgs.append(c)

    batch_res = run_gpu_parameter_sweep(cfgs)
    assert len(batch_res) == 3
    peaks = [float(np.max(r.I_e)) for r in batch_res]
    # Strictly increasing peak current with alpha
    assert peaks[0] < peaks[1] < peaks[2]

    # Compare middle batch item against standalone GPU run
    single_res = run_gpu_simulation(cfgs[1])
    ie_single = np.interp(batch_res[1].time_s, single_res.time_s, single_res.I_e)
    rel_err = float(np.sqrt(np.mean((batch_res[1].I_e - ie_single) ** 2)) / np.sqrt(np.mean(ie_single ** 2)))
    assert rel_err < 0.015


def test_p1_tf_xla_ionic_phase_with_electron_diffusion():
    """Audit P1 (C1): Fig. 4 preset + DL_e = 1e4 cm^2/s on tf_xla_cpu must stay finite and match Numba < 1e-3 RMS."""
    from shared.swarm_presets import get_deurquijo_2007_presets

    cfg_nb = get_deurquijo_2007_presets(nr=4, nz=200)["deUrquijo2007_Fig4_IonDrift"]
    cfg_nb.swarm.DL_e_cm2s = 1.0e4
    cfg_nb.swarm.DT_e_cm2s = 1.0e4
    cfg_nb.numerics.backend = "numba_cpu"

    cfg_tf = copy.deepcopy(cfg_nb)
    cfg_tf.numerics.backend = "tf_xla_cpu"

    res_nb = run_cpu_simulation(cfg_nb)
    res_tf = run_cpu_simulation(cfg_tf)

    assert np.all(np.isfinite(res_tf.I_e)), "TF-XLA I_e became non-finite in ionic phase"
    assert np.all(np.isfinite(res_tf.I_p)), "TF-XLA I_p became non-finite in ionic phase"
    assert np.all(np.isfinite(res_tf.I_nu)), "TF-XLA I_nu became non-finite in ionic phase"
    assert np.all(np.isfinite(res_tf.I_ns)), "TF-XLA I_ns became non-finite in ionic phase"
    assert np.all(np.isfinite(res_tf.I_sato)), "TF-XLA I_sato became non-finite in ionic phase"

    ion_nb = res_nb.I_p + res_nb.I_nu + res_nb.I_ns
    ion_tf = res_tf.I_p + res_tf.I_nu + res_tf.I_ns
    ion_tf_interp = np.interp(res_nb.time_s, res_tf.time_s, ion_tf)
    rel_rms = float(
        np.sqrt(np.mean((ion_nb - ion_tf_interp) ** 2)) / np.sqrt(np.mean(ion_nb ** 2))
    )
    assert rel_rms < 1.0e-3, f"TF-XLA vs Numba ion current rel RMS {rel_rms:.3e} >= 1e-3"


def test_p5_tf_xla_vs_numba_space_charge_parity():
    """Audit P5 (M2): strong space charge (SF6 50 Torr, 361 Td, N0=3e8, 24x128) TF-XLA vs Numba < 1e-3 RMS."""
    from shared.swarm_presets import make_gas_default_config

    for sc_mode in ("fixed_coefficients", "field_dependent_table"):
        cfg_nb = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
        cfg_nb.mesh.nr = 24
        cfg_nb.mesh.nz = 128
        cfg_nb.laser.pulse_type = "dirac_delta"
        cfg_nb.laser.n0_electrons = 3.0e8
        cfg_nb.laser.back_diffusion_model = "ideal"
        cfg_nb.space_charge.enabled = True
        cfg_nb.space_charge.swarm_scaling_mode = sc_mode
        cfg_nb.space_charge.poisson_update_interval = 1
        cfg_nb.numerics.t_end_ns = 140.0
        cfg_nb.numerics.cfl = 0.35
        cfg_nb.numerics.output_samples = 200
        cfg_nb.numerics.backend = "numba_cpu"

        cfg_tf = copy.deepcopy(cfg_nb)
        cfg_tf.numerics.backend = "tf_xla_cpu"

        res_nb = run_cpu_simulation(cfg_nb)
        res_tf = run_cpu_simulation(cfg_tf)

        assert res_nb.peak_field_distortion > 0.05, f"Expected strong space charge, got {res_nb.peak_field_distortion}"
        i_tf_interp = np.interp(res_nb.time_s, res_tf.time_s, res_tf.I_sato)
        rel_rms = float(
            np.sqrt(np.mean((res_nb.I_sato - i_tf_interp) ** 2)) / np.sqrt(np.mean(res_nb.I_sato ** 2))
        )
        assert rel_rms < 1.0e-3, f"Space-charge parity ({sc_mode}) rel RMS {rel_rms:.4e} >= 1e-3"


def test_r3_field_dependent_table_pui_gt_1_rejected_both_backends():
    """Re-audit R3: field_dependent_table with poisson_update_interval > 1 diverges in both
    Numba (peak_dist ~ 1e60 / NaN at step 309) and TF-XLA (FloatingPointError at step 308),
    so validate() must reject it cleanly for both backends while fixed_coefficients + pui=4
    preserves < 1e-3 TF/Numba parity."""
    import pytest
    from shared.swarm_presets import make_gas_default_config

    base = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
    base.mesh.nr = 24
    base.mesh.nz = 128
    base.laser.pulse_type = "dirac_delta"
    base.laser.n0_electrons = 3.0e8
    base.laser.back_diffusion_model = "ideal"
    base.space_charge.enabled = True
    base.space_charge.swarm_scaling_mode = "field_dependent_table"
    base.space_charge.poisson_update_interval = 4
    base.numerics.t_end_ns = 140.0
    base.numerics.output_samples = 200

    for be in ("numba_cpu", "tf_xla_cpu"):
        c = copy.deepcopy(base)
        c.numerics.backend = be
        with pytest.raises(ValueError, match="poisson_update_interval"):
            run_cpu_simulation(c)

    # poisson_update_interval == 1 remains valid for field_dependent_table
    c_ok = copy.deepcopy(base)
    c_ok.space_charge.poisson_update_interval = 1
    c_ok.validate()

    # fixed_coefficients with poisson_update_interval == 4 remains valid with < 1e-3 parity
    c_fix_nb = copy.deepcopy(base)
    c_fix_nb.space_charge.swarm_scaling_mode = "fixed_coefficients"
    c_fix_nb.numerics.backend = "numba_cpu"
    c_fix_tf = copy.deepcopy(c_fix_nb)
    c_fix_tf.numerics.backend = "tf_xla_cpu"
    r_nb = run_cpu_simulation(c_fix_nb)
    r_tf = run_cpu_simulation(c_fix_tf)
    i_tf = np.interp(r_nb.time_s, r_tf.time_s, r_tf.I_sato)
    rel_rms = float(np.sqrt(np.mean((r_nb.I_sato - i_tf) ** 2)) / np.sqrt(np.mean(r_nb.I_sato ** 2)))
    assert rel_rms < 1.0e-3, f"fixed_coefficients pui=4 parity rel RMS {rel_rms:.4e} >= 1e-3"


def test_a03_f4_fixed_coefficients_validity_warning_both_backends():
    """Audit A03 F4: fixed_coefficients with space charge distortion > 10% emits exactly 1 validity warning
    and sets metadata['fixed_coeff_validity_exceeded']=True in both Numba and TF-XLA; N0=3e7 does not."""
    import copy
    import warnings
    from shared.swarm_presets import make_gas_default_config
    from cpu_version.solver import run_cpu_simulation

    base = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
    base.mesh.nr, base.mesh.nz = 24, 128
    base.laser.pulse_type = "dirac_delta"
    base.laser.back_diffusion_model = "ideal"
    base.space_charge.enabled = True
    base.space_charge.swarm_scaling_mode = "fixed_coefficients"
    base.space_charge.poisson_update_interval = 1
    base.numerics.t_end_ns = 80.0
    base.numerics.output_samples = 120

    for be in ("numba_cpu", "tf_xla_cpu"):
        # High N0 = 3e9 -> peak distortion > 10% -> must warn once and flag metadata
        c_hi = copy.deepcopy(base)
        c_hi.laser.n0_electrons = 3.0e9
        c_hi.numerics.backend = be
        with warnings.catch_warnings(record=True) as caught_hi:
            warnings.simplefilter("always")
            r_hi = run_cpu_simulation(c_hi)
        val_warns_hi = [
            w for w in caught_hi
            if "fixed_coefficients" in str(w.message) and "10%" in str(w.message)
        ]
        assert r_hi.peak_field_distortion > 0.10, f"{be}: expected distortion > 0.10, got {r_hi.peak_field_distortion}"
        assert len(val_warns_hi) == 1, f"{be}: expected 1 fixed_coefficients validity warning, got {len(val_warns_hi)}"
        assert r_hi.metadata.get("fixed_coeff_validity_exceeded") is True

        # Low N0 = 3e7 -> peak distortion <= 10% -> no warning, metadata False
        c_lo = copy.deepcopy(base)
        c_lo.laser.n0_electrons = 3.0e7
        c_lo.numerics.backend = be
        with warnings.catch_warnings(record=True) as caught_lo:
            warnings.simplefilter("always")
            r_lo = run_cpu_simulation(c_lo)
        val_warns_lo = [
            w for w in caught_lo
            if "fixed_coefficients" in str(w.message) and "10%" in str(w.message)
        ]
        assert r_lo.peak_field_distortion <= 0.10, f"{be}: expected distortion <= 0.10, got {r_lo.peak_field_distortion}"
        assert len(val_warns_lo) == 0, f"{be}: unexpected validity warning at N0=3e7"
        assert r_lo.metadata.get("fixed_coeff_validity_exceeded") is False



