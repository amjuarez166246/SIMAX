"""Tests for 2D axisymmetric cylindrical Poisson solvers (CPU DST+Thomas & GPU TF-XLA parity)."""

from __future__ import annotations

import numpy as np
import pytest

from shared.config import MeshConfig, SimulationConfig, LaserCathodeConfig, SwarmConfig, SpaceChargeConfig, NumericsConfig
from shared.constants import EPSILON_0
from shared.grid import CylindricalGrid
from cpu_version.poisson_cpu import CylindricalPoissonCPU
from cpu_version.solver import run_cpu_simulation


def test_poisson_cpu_machine_precision_residual():
    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=48, nz=128, beta_stretch=2.5)
    grid = CylindricalGrid(mesh, beam_diameter_m=0.004)
    solver = CylindricalPoissonCPU(grid, v_app_v=12000.0, dst_mode="dst2_cell")

    rr, zz = np.meshgrid(grid.r_centers, grid.z_centers, indexing="ij")
    rho = 2.5e-5 * np.exp(-((rr / 0.006) ** 2)) * (np.sin(np.pi * zz / grid.d) + 0.4 * np.sin(3.0 * np.pi * zz / grid.d))
    phi_sc = solver.solve_potential_sc(rho)
    lap = solver.discrete_laplacian(phi_sc)
    rhs = -rho / EPSILON_0

    rel_res = float(np.max(np.abs(lap - rhs)) / np.max(np.abs(rhs)))
    assert rel_res < 1.0e-12


def test_poisson_cpu_dst1_mode():
    mesh = MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=32, nz=64, beta_stretch=1.5)
    grid = CylindricalGrid(mesh, beam_diameter_m=0.004)
    solver = CylindricalPoissonCPU(grid, v_app_v=8000.0, dst_mode="dst1_node")

    rr, zz = np.meshgrid(grid.r_centers, grid.z_centers, indexing="ij")
    rho = 1.0e-5 * np.exp(-((rr / 0.005) ** 2)) * np.sin(np.pi * zz / grid.d)
    phi_sc = solver.solve_potential_sc(rho)
    lap = solver.discrete_laplacian(phi_sc)
    rhs = -rho / EPSILON_0
    rel_res = float(np.max(np.abs(lap - rhs)) / np.max(np.abs(rhs)))
    assert rel_res < 1.0e-12


def test_poisson_cpu_vs_gpu_tf_parity():
    import tensorflow as tf
    from gpu_version.poisson_gpu import CylindricalPoissonTF

    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=32, nz=96, beta_stretch=2.2)
    grid = CylindricalGrid(mesh, beam_diameter_m=0.004)
    cpu_p = CylindricalPoissonCPU(grid, v_app_v=10000.0, dst_mode="dst2_cell")
    gpu_p = CylindricalPoissonTF(grid, v_app_v=10000.0, tf_module=tf)

    rr, zz = np.meshgrid(grid.r_centers, grid.z_centers, indexing="ij")
    rho = 5.0e-5 * np.exp(-((rr / 0.004) ** 2)) * np.sin(2.0 * np.pi * zz / grid.d)
    phi_cpu = cpu_p.solve_potential_sc(rho)
    phi_gpu = gpu_p.solve_potential_sc(tf.constant(rho, dtype=tf.float64)).numpy()

    rel_diff = float(np.max(np.abs(phi_cpu - phi_gpu)) / np.max(np.abs(phi_cpu)))
    assert rel_diff < 1.0e-12


def test_space_charge_coupling_fixed_and_table_modes():
    for sc_mode in ("fixed_coefficients", "field_dependent_table"):
        cfg = SimulationConfig(
            mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=16, nz=64, beta_stretch=2.0),
            laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="uv_laser_eq7", fwhm_ns=5.0, n0_electrons=5.0e8, back_diffusion_model="ideal"),
            swarm=SwarmConfig(gas_name="SF6", pressure_torr=50.0, en_td=380.0, alpha_cm1=6.5, eta_cm1=4.5, ve_cms=1.3e7, DL_e_cm2s=5e3, DT_e_cm2s=8e3),
            space_charge=SpaceChargeConfig(enabled=True, swarm_scaling_mode=sc_mode),
            numerics=NumericsConfig(t_end_ns=80.0, cfl=0.35, output_samples=100),
        )
        res = run_cpu_simulation(cfg)
        assert np.all(np.isfinite(res.I_sato))
        assert res.peak_field_distortion > 1.0e-4
        assert res.phi_final is not None and res.E_r_final is not None and res.E_z_final is not None
