"""
Automated verification tests for the Energy-Parameterized Transverse Gaussian Laser,
Hybrid Volume+Cathode Mode, z_0-refined axial grid, stretched-z 2D Poisson solvers,
and Space-Charge Azimuthal Symmetry Warning criterion.
"""

from __future__ import annotations

import copy
import numpy as np
import pytest

from shared.constants import E_CHARGE, EPSILON_0, pulse_energy_to_photons, PHOTONS_PER_MJ_355NM
from shared.config import (
    SimulationConfig,
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    SpaceChargeConfig,
    NumericsConfig,
)
from shared.grid import CylindricalGrid
from shared.cathode import transverse_chord_source_2d
from cpu_version.poisson_cpu import CylindricalPoissonCPU
from cpu_version.solver import run_cpu_simulation


def test_photon_count_and_multiphoton_scaling():
    n_ph = pulse_energy_to_photons(1.0, 355.0)
    assert abs(n_ph - 1.7871e15) / 1.7871e15 < 1e-3
    assert abs(n_ph - PHOTONS_PER_MJ_355NM) < 1.0

    # Linear m = 1
    l1 = LaserCathodeConfig(excitation_mode="transverse_volume", pulse_energy_mj=2.0, volume_yield_eta=1e-9, ionization_order_m=1)
    assert abs(l1.n0_volume_pairs - 2.0 * 1e-9 * PHOTONS_PER_MJ_355NM) / l1.n0_volume_pairs < 1e-12

    # Quadratic m = 2 (1+1 REMPI): doubling energy quadruples N_0
    l2_a = LaserCathodeConfig(excitation_mode="transverse_volume", pulse_energy_mj=1.0, energy_ref_mj=1.0, volume_yield_eta=1e-9, ionization_order_m=2)
    l2_b = LaserCathodeConfig(excitation_mode="transverse_volume", pulse_energy_mj=2.0, energy_ref_mj=1.0, volume_yield_eta=1e-9, ionization_order_m=2)
    assert abs(l2_b.n0_volume_pairs / l2_a.n0_volume_pairs - 4.0) < 1e-12


def test_transverse_chord_source_i0e_overflow_free_and_normalized():
    # Extreme r/D ratio (R_max = 50 mm, D = 1 mm => 4 r^2/D^2 = 10,000!) must stay finite & normalized
    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.5, nr=48, nz=128, beta_stretch=2.5, refine_z_around_z0=True)
    grid = CylindricalGrid(mesh, beam_diameter_m=1.0e-3, z0_m=0.015, refine_z=True)
    assert not grid.is_z_uniform
    # Verify local z refinement around z_0 = 1.5 cm is strictly finer than boundary cells
    j_mid = int(np.argmin(np.abs(grid.z_centers - 0.015)))
    assert grid.dz_arr[j_mid] < grid.dz_arr[0]
    assert grid.dz_arr[j_mid] < grid.dz_arr[-1]

    s_rz = transverse_chord_source_2d(grid, beam_diameter_m=1.0e-3, z0_m=0.015)
    assert np.all(np.isfinite(s_rz)) and np.all(s_rz >= 0.0)
    # Exact discrete normalization: sum(S_rz * A_i * dz_j) == 1.0
    total_int = float(np.sum(s_rz * grid.cell_volumes))
    assert abs(total_int - 1.0) < 1e-14


def test_transverse_shockley_ramo_partition_and_charge_neutrality():
    """
    Exact physics check for Transverse Volume Laser at z_0 = 1.0 cm in d = 3.0 cm gap
    (pure drift alpha = eta = 0, D = 0):
      - Electrons drift (d - z_0) = 2.0 cm => Q_e = N_0 * e * (2/3)
      - Positive ions drift z_0 = 1.0 cm   => Q_p = N_0 * e * (1/3)
      - Total induced charge Q_e + Q_p     == N_0 * e identically!
    """
    cfg = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=5.0, nr=24, nz=180, beta_stretch=2.0, refine_z_around_z0=True),
        laser=LaserCathodeConfig(
            excitation_mode="transverse_volume",
            beam_diameter_1e2_mm=2.0,
            pulse_type="uv_laser_eq7",
            fwhm_ns=5.0,
            pulse_energy_mj=1.0,
            volume_yield_eta=1.0e-9,
            ionization_order_m=1,
            beam_height_z0_cm=1.0,
            back_diffusion_model="ideal",
        ),
        swarm=SwarmConfig(alpha_cm1=0.0, eta_cm1=0.0, ve_cms=2.0e7, vp_cms=2.0e6, DL_e_cm2s=0.0, DT_e_cm2s=0.0),
        numerics=NumericsConfig(t_end_ns=700.0, cfl=0.40, output_samples=400, backend="numba_cpu"),
    )
    res = run_cpu_simulation(cfg)
    n0 = cfg.laser.n0_volume_pairs
    qe = float(np.trapezoid(res.I_e, res.time_s))
    qp = float(np.trapezoid(res.I_p, res.time_s))
    q_tot = qe + qp
    q_exp = n0 * E_CHARGE

    assert abs(qe - (2.0 / 3.0) * q_exp) / q_exp < 0.015
    assert abs(qp - (1.0 / 3.0) * q_exp) / q_exp < 0.015
    assert abs(q_tot - q_exp) / q_exp < 0.01
    assert not res.azimuthal_symmetry_warning


def test_stretched_z_poisson_cpu_and_gpu_parity():
    import tensorflow as tf
    from gpu_version.poisson_gpu import CylindricalPoissonTF

    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=24, nz=64, beta_stretch=2.0, refine_z_around_z0=True)
    grid = CylindricalGrid(mesh, beam_diameter_m=0.004, z0_m=0.015, refine_z=True)
    assert not grid.is_z_uniform

    p_cpu = CylindricalPoissonCPU(grid, v_app_v=12000.0)
    p_gpu = CylindricalPoissonTF(grid, v_app_v=12000.0, tf_module=tf)

    rr, zz = np.meshgrid(grid.r_centers, grid.z_centers, indexing="ij")
    rho = 2.0e-5 * np.exp(-((rr / 0.005) ** 2)) * np.sin(np.pi * zz / grid.d)

    phi_cpu = p_cpu.solve_potential_sc(rho)
    lap = p_cpu.discrete_laplacian(phi_cpu)
    rhs = -rho / EPSILON_0
    assert float(np.max(np.abs(lap - rhs)) / np.max(np.abs(rhs))) < 1.0e-11

    phi_gpu = p_gpu.solve_potential_sc(tf.constant(rho, dtype=tf.float64)).numpy()
    rel_diff = float(np.max(np.abs(phi_cpu - phi_gpu)) / np.max(np.abs(phi_cpu)))
    assert rel_diff < 1.0e-11


def test_transverse_space_charge_symmetry_warning_and_hybrid_tf_parity():
    # High pulse energy with Poisson ON should trigger >2% distortion symmetry warning
    cfg_hi = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=16, nz=64, beta_stretch=2.0, refine_z_around_z0=True),
        laser=LaserCathodeConfig(
            excitation_mode="transverse_volume",
            beam_diameter_1e2_mm=4.0,
            pulse_type="dirac_delta",
            pulse_energy_mj=500.0,
            volume_yield_eta=2.0e-8,
            ionization_order_m=1,
            beam_height_z0_cm=1.5,
            back_diffusion_model="ideal",
        ),
        swarm=SwarmConfig(gas_name="SF6", pressure_torr=20.0, en_td=361.0, alpha_cm1=2.0, eta_cm1=2.0, ve_cms=1.25e7, vp_cms=6.3e4, DL_e_cm2s=2e3, DT_e_cm2s=2e3),
        space_charge=SpaceChargeConfig(enabled=True, swarm_scaling_mode="fixed_coefficients"),
        numerics=NumericsConfig(t_end_ns=60.0, cfl=0.35, output_samples=80, backend="numba_cpu"),
    )
    res_hi = run_cpu_simulation(cfg_hi)
    assert res_hi.peak_field_distortion > 0.02
    assert res_hi.azimuthal_symmetry_warning is True

    # Hybrid mode Numba vs TF-XLA parity
    cfg_hyb_nb = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.5, nr=12, nz=64, beta_stretch=2.0, refine_z_around_z0=True),
        laser=LaserCathodeConfig(
            excitation_mode="hybrid_volume_cathode",
            beam_diameter_1e2_mm=4.0,
            pulse_type="uv_laser_eq7",
            fwhm_ns=5.0,
            pulse_energy_mj=1.0,
            volume_yield_eta=1.0e-9,
            beam_height_z0_cm=1.5,
            hybrid_cathode_fraction=0.25,
            back_diffusion_model="ideal",
        ),
        swarm=SwarmConfig(alpha_cm1=2.0, eta_cm1=1.0, ve_cms=1.5e7, vp_cms=1.0e5, DL_e_cm2s=2e3, DT_e_cm2s=2e3),
        numerics=NumericsConfig(t_end_ns=120.0, cfl=0.35, output_samples=100, backend="numba_cpu"),
    )
    cfg_hyb_tf = copy.deepcopy(cfg_hyb_nb)
    cfg_hyb_tf.numerics.backend = "tf_xla_cpu"

    r_nb = run_cpu_simulation(cfg_hyb_nb)
    r_tf = run_cpu_simulation(cfg_hyb_tf)
    ie_tf = np.interp(r_nb.time_s, r_tf.time_s, r_tf.I_e)
    rel_err = float(np.sqrt(np.mean((r_nb.I_e - ie_tf) ** 2)) / np.sqrt(np.mean(r_nb.I_e ** 2)))
    assert rel_err < 0.02
