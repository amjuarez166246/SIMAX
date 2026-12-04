"""Unit tests for shared physics core: constants, stretched grid, laser/cathode BC, circuit."""

from __future__ import annotations

import numpy as np
import pytest

from shared.constants import gas_number_density, reduced_field_to_E, E_to_reduced_field, E_CHARGE
from shared.config import MeshConfig, LaserCathodeConfig, SwarmConfig, CircuitConfig, NumericsConfig
from shared.grid import CylindricalGrid, assess_hardware_mesh
from shared.cathode import (
    radial_profile_fv_cells,
    uv_laser_pulse_eq7,
    uv_laser_pulse_cdf,
    compute_escape_probability,
)
from shared.circuit import rc_time_constant_s, apply_rc_circuit_filter
from shared.swarm_presets import GAS_SWARM_TABLES, get_deurquijo_2007_presets


def test_gas_density_and_reduced_field():
    N = gas_number_density(760.0, 273.15)
    # Loschmidt number ~ 2.68678e25 m^-3
    assert abs(N - 2.68678e25) / 2.68678e25 < 1e-4
    E = reduced_field_to_E(361.0, N)
    assert abs(E_to_reduced_field(E, N) - 361.0) < 1e-12


def test_stretched_grid_and_radial_laser_invariance():
    mesh = MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0, nr=64, nz=128, beta_stretch=2.5)
    for D_mm in (1.5, 4.0, 8.0, 14.0):
        grid = CylindricalGrid(mesh, beam_diameter_m=D_mm * 1e-3)
        assert grid.r_faces[0] == 0.0
        assert abs(grid.r_faces[-1] - 0.05) < 1e-15
        assert np.all(grid.dr > 0.0)
        sr = radial_profile_fv_cells(grid, D_mm * 1e-3)
        # Strict N_0 invariance: sum(S_r_bar * A_i) == 1.0 to machine precision
        total_prob = float(np.sum(sr * grid.cell_areas))
        assert abs(total_prob - 1.0) < 1e-14


def test_uv_laser_eq7_normalization_and_fwhm():
    fwhm = 5.0e-9
    t0 = fwhm / 1.15
    t = np.linspace(0.0, 12.0 * t0, 20000)
    st = uv_laser_pulse_eq7(t, t0)
    integral = float(np.trapezoid(st, t))
    assert abs(integral - 1.0) < 1e-5
    assert abs(uv_laser_pulse_cdf(10.0 * t0, t0) - 1.0) < 1e-12
    # Check FWHM ~ 1.15 * T_0
    half_max = 0.5 * float(np.max(st))
    above = t[st >= half_max]
    measured_fwhm = float(above[-1] - above[0])
    assert abs(measured_fwhm - fwhm) / fwhm < 0.01


def test_thomson_loeb_back_diffusion():
    swarm_hi = SwarmConfig(ve_cms=2.0e7)
    swarm_lo = SwarmConfig(ve_cms=1.0e6)
    laser_phys = LaserCathodeConfig(epsilon_0_ev=0.30, back_diffusion_model="thomson_loeb", surface_reflection_rc=0.15)
    laser_ideal = LaserCathodeConfig(epsilon_0_ev=0.30, back_diffusion_model="ideal")

    p_ideal, _, _ = compute_escape_probability(laser_ideal, swarm_lo)
    p_hi, v_inj, _ = compute_escape_probability(laser_phys, swarm_hi)
    p_lo, _, _ = compute_escape_probability(laser_phys, swarm_lo)
    assert p_ideal == 1.0
    assert 0.0 < p_lo < p_hi < 1.0
    assert abs(v_inj - 3.2485e5) / 3.2485e5 < 1e-3


def test_rc_circuit_step_response():
    circuit = CircuitConfig(r_load_ohm=50.0, c_stray_pf=15.0)
    tau, c_ch = rc_time_constant_s(circuit, r_elec_m=0.04, d_m=0.03)
    assert c_ch > 0.0 and tau > 0.0
    t = np.linspace(0.0, 10.0 * tau, 500)
    i_step = np.ones_like(t) * 1.0e-3
    i_meas, v_meas = apply_rc_circuit_filter(t, i_step, tau, 50.0)
    exact = 1.0e-3 * (1.0 - np.exp(-t / tau))
    assert np.max(np.abs(i_meas - exact)) < 1e-12
    assert np.allclose(v_meas, 50.0 * i_meas)


def test_hardware_guardrails_zenbook_ux8407():
    sw = SwarmConfig()
    nu = NumericsConfig()
    a_green = assess_hardware_mesh(MeshConfig(nr=256, nz=512), sw, nu, target="cpu")
    a_amber = assess_hardware_mesh(MeshConfig(nr=768, nz=1536), sw, nu, target="cpu")
    a_red = assess_hardware_mesh(MeshConfig(nr=2048, nz=4096), sw, nu, target="cpu")
    assert a_green.level == "green" and not a_green.requires_confirmation
    assert a_amber.level == "amber" and not a_amber.requires_confirmation
    assert a_red.level == "red" and a_red.requires_confirmation


def test_gas_tables_and_presets():
    for gname, tbl in GAS_SWARM_TABLES.items():
        vals = tbl.evaluate_si(np.array([tbl.default_en_td]), 1.0e24)
        assert vals["ve"][0] > 0.0
        assert vals["DL_e"][0] >= 0.0
    presets = get_deurquijo_2007_presets()
    assert len(presets) >= 10
