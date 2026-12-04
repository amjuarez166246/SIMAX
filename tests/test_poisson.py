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


def test_p6_poisson_manufactured_solution_order():
    """Audit P6 (M8): Manufactured solution phi = J0(j_{1,1} r/R) sin(pi z/d) must converge at order >= 1.8."""
    from scipy.special import j0, j1, jn_zeros

    j11 = float(jn_zeros(1, 1)[0])
    d_cm = 3.0
    r_max_cm = 5.0
    d_m = d_cm * 1e-2
    r_max_m = r_max_cm * 1e-2
    kr = j11 / r_max_m
    kz = np.pi / d_m
    lam = kr * kr + kz * kz

    for refine_z in (False, True):
        err_phi, err_ez, err_er = [], [], []
        for nr, nz in ((32, 64), (64, 128), (128, 256)):
            mesh = MeshConfig(
                gap_d_cm=d_cm, r_max_cm=r_max_cm, r_elec_cm=4.0,
                nr=nr, nz=nz, beta_stretch=2.0, refine_z_around_z0=refine_z,
            )
            grid = CylindricalGrid(mesh, beam_diameter_m=0.004, z0_m=0.015 if refine_z else None, refine_z=refine_z)
            solver = CylindricalPoissonCPU(grid, v_app_v=0.0, dst_mode="dst2_cell")

            rr, zz = np.meshgrid(grid.r_centers, grid.z_centers, indexing="ij")
            phi_ex = j0(kr * rr) * np.sin(kz * zz)
            rho = EPSILON_0 * lam * phi_ex
            phi_num = solver.solve_potential_sc(rho)

            er_ex = kr * j1(kr * rr) * np.sin(kz * zz)
            ez_ex = -kz * j0(kr * rr) * np.cos(kz * zz)

            E_r_face = np.zeros((nr + 1, nz), dtype=np.float64)
            E_r_face[1:-1, :] = -(phi_num[1:, :] - phi_num[:-1, :]) / grid.dr_centers[:, None]
            E_z_face = np.empty((nr, nz + 1), dtype=np.float64)
            E_z_face[:, 1:-1] = -(phi_num[:, 1:] - phi_num[:, :-1]) / grid.dz_centers[None, :]
            E_z_face[:, 0] = -2.0 * phi_num[:, 0] / grid.dz_arr[0]
            E_z_face[:, -1] = 2.0 * phi_num[:, -1] / grid.dz_arr[-1]
            er_num = 0.5 * (E_r_face[:-1, :] + E_r_face[1:, :])
            ez_num = 0.5 * (E_z_face[:, :-1] + E_z_face[:, 1:])

            err_phi.append(float(np.max(np.abs(phi_num - phi_ex))))
            err_ez.append(float(np.max(np.abs(ez_num - ez_ex))))
            err_er.append(float(np.max(np.abs(er_num - er_ex))))

        ord_phi = float(np.log2(err_phi[-2] / err_phi[-1]))
        ord_ez = float(np.log2(err_ez[-2] / err_ez[-1]))
        ord_er = float(np.log2(err_er[-2] / err_er[-1]))
        assert ord_phi >= 1.8, f"refine_z={refine_z}: phi order {ord_phi:.2f} < 1.8"
        assert ord_ez >= 1.8, f"refine_z={refine_z}: Ez order {ord_ez:.2f} < 1.8"
        assert ord_er >= 1.8, f"refine_z={refine_z}: Er order {ord_er:.2f} < 1.8"
