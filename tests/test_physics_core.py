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


def test_p2_robin_vs_thomson_loeb_no_double_counting():
    """Audit P2 (M1, m6-robin): mutually exclusive back_diffusion_model and Robin sink dt stability."""
    from shared.config import SimulationConfig
    from cpu_version.solver import run_cpu_simulation

    # 1. Combining thomson_loeb with enable_robin_sink=True must be rejected by validate()
    bad_cfg = SimulationConfig(
        laser=LaserCathodeConfig(back_diffusion_model="thomson_loeb", enable_robin_sink=True)
    )
    with pytest.raises(ValueError):
        bad_cfg.validate()

    # 2. Pure drift-diffusion (alpha=eta=0), collected/N0 equals P_esc for thomson_loeb,
    #    and Robin-only uses P_esc=1 with sink active (no double counting).
    def _run_case(bd_model: str, ve_cms: float, dl_cm2s: float, cfl: float, t_end_ns: float, nz: int = 128):
        cfg = SimulationConfig(
            mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=4.0, nr=4, nz=nz, beta_stretch=1.5),
            laser=LaserCathodeConfig(
                beam_diameter_1e2_mm=4.0,
                pulse_type="uv_laser_eq7",
                fwhm_ns=5.0,
                n0_electrons=1.0e6,
                epsilon_0_ev=0.30,
                back_diffusion_model=bd_model,
                surface_reflection_rc=0.15,
            ),
            swarm=SwarmConfig(
                alpha_cm1=0.0, eta_cm1=0.0, ve_cms=ve_cms,
                DL_e_cm2s=dl_cm2s, DT_e_cm2s=0.0,
            ),
            numerics=NumericsConfig(t_end_ns=t_end_ns, cfl=cfl, output_samples=2000, backend="numba_cpu"),
        )
        res = run_cpu_simulation(cfg)
        q_coll = float(np.trapezoid(res.I_e, res.time_s)) / (cfg.laser.n0_electrons * E_CHARGE)
        return res, q_coll

    res_tl, q_tl = _run_case("thomson_loeb", ve_cms=1.25e7, dl_cm2s=1.0e4, cfl=0.40, t_end_ns=260.0)
    assert abs(q_tl - res_tl.p_esc_effective) < 5.0e-3

    res_rob, q_rob = _run_case("robin", ve_cms=1.25e7, dl_cm2s=1.0e4, cfl=0.40, t_end_ns=260.0)
    assert res_rob.p_esc_effective == 1.0
    # Robin-only removes a physical fraction (~0.616 for SF6-like), never double-counted (~0.397)
    assert 0.50 < q_rob < 0.80

    # 3. Ar-like slow drift v_e = 1.8e6 cm/s with low D_L so Robin sink rate governs dt:
    #    Robin-only collected fraction must change < 0.1% between CFL 0.4 and 0.05
    _, q_ar_hi = _run_case("robin", ve_cms=1.8e6, dl_cm2s=1.0e3, cfl=0.40, t_end_ns=1500.0, nz=64)
    _, q_ar_lo = _run_case("robin", ve_cms=1.8e6, dl_cm2s=1.0e3, cfl=0.05, t_end_ns=1500.0, nz=64)
    rel_diff = abs(q_ar_hi - q_ar_lo) / max(q_ar_lo, 1.0e-30)
    assert rel_diff < 1.0e-3, f"Robin-only CFL sensitivity {rel_diff:.4e} >= 1e-3"


def test_p4_positive_ion_anode_bc_and_fig5_reference():
    """Audit P4 (M4): selectable positive_ion_anode_bc (default 'absorbing') & Fig. 5 RMS < 0.5% from t=0."""
    from pathlib import Path
    from shared.analytical import positive_ion_diffusion_analytical
    from cpu_version.solver import run_cpu_simulation

    # 1. Default must be "absorbing", and "zero_flux" must be selectable
    m_def = MeshConfig()
    assert m_def.positive_ion_anode_bc == "absorbing"
    m_zf = MeshConfig(positive_ion_anode_bc="zero_flux")
    m_zf.validate()

    # 2. 1D reference must match audit independent FV CSV from t=0 (including I(0+)) for BOTH BCs
    csv_path = Path("verification_results/audit_2026-12-04/fig5_anode_bc_comparison.csv")
    if csv_path.exists():
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        t_s = data[:, 0] * 1.0e-9
        ref_zf_csv = data[:, 2]
        ref_abs_csv = data[:, 3]

        ana_abs = positive_ion_diffusion_analytical(
            t_s, n0=1.0, d_m=0.02, alpha_m1=327.0, vp_ms=1970.0, DL_p_m2s=0.38, anode_bc="absorbing"
        )
        ana_zf = positive_ion_diffusion_analytical(
            t_s, n0=1.0, d_m=0.02, alpha_m1=327.0, vp_ms=1970.0, DL_p_m2s=0.38, anode_bc="zero_flux"
        )
        # Check I(0+) and full curve from t=0
        assert abs(ana_abs[0] - ref_abs_csv[0]) / ref_abs_csv[0] < 5.0e-3
        assert abs(ana_zf[0] - ref_zf_csv[0]) / ref_zf_csv[0] < 5.0e-3
        rms_abs_csv = float(np.sqrt(np.mean((ana_abs - ref_abs_csv) ** 2)) / np.sqrt(np.mean(ref_abs_csv ** 2)))
        rms_zf_csv = float(np.sqrt(np.mean((ana_zf - ref_zf_csv) ** 2)) / np.sqrt(np.mean(ref_zf_csv ** 2)))
        assert rms_abs_csv < 5.0e-3, f"Absorbing ref vs CSV RMS={rms_abs_csv:.4e}"
        assert rms_zf_csv < 5.0e-3, f"Zero-flux ref vs CSV RMS={rms_zf_csv:.4e}"

    # 3. Full Fig. 5 simulation must match its matching BC reference to < 0.5% RMS from t = 0
    for bc in ("absorbing", "zero_flux"):
        cfg = get_deurquijo_2007_presets(nr=2)["deUrquijo2007_Fig5_IonDiff"]
        cfg.mesh.nz = 750
        cfg.mesh.positive_ion_anode_bc = bc
        res = run_cpu_simulation(cfg)
        ref = positive_ion_diffusion_analytical(
            res.time_s,
            cfg.laser.n0_electrons,
            cfg.mesh.d_m,
            cfg.swarm.alpha_m1,
            cfg.swarm.vp_ms,
            cfg.swarm.DL_p_m2s,
            anode_bc=bc,
            ve_ms=cfg.swarm.ve_ms,
        )
        rel_rms = float(np.sqrt(np.mean((res.I_p - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        assert rel_rms < 5.0e-3, f"Fig. 5 ({bc}) rel RMS from t=0 = {rel_rms:.4e} >= 5e-3"


def test_m9_gas_tables_unverified_source_and_out_of_range_warning():
    """Audit M9: gas tables keep values unchanged, carry source='unverified', and warn when E/N leaves range."""
    import warnings

    for gname, tbl in GAS_SWARM_TABLES.items():
        assert getattr(tbl, "source", None) == "unverified", f"{gname} table missing source='unverified'"
        # In-range query must not warn
        with warnings.catch_warnings(record=True) as caught_ok:
            warnings.simplefilter("always")
            vals_in = tbl.evaluate_si(np.array([tbl.default_en_td], dtype=np.float64), 1.0e24)
        assert not any("out of" in str(w.message).lower() or "range" in str(w.message).lower() for w in caught_ok)
        assert vals_in["ve"][0] > 0.0

        # Out-of-range queries (below min and above max) must emit UserWarning
        for en_bad in (tbl.en_min - 5.0, tbl.en_max + 10.0):
            with warnings.catch_warnings(record=True) as caught_bad:
                warnings.simplefilter("always")
                tbl.evaluate_si(np.array([en_bad], dtype=np.float64), 1.0e24)
            assert any(
                "range" in str(w.message).lower() or "clamp" in str(w.message).lower()
                for w in caught_bad
            ), f"{gname} did not warn for out-of-range E/N={en_bad}"

    # Verify numerical table values were not altered (SF6 @ 361 Td spot check)
    sf6 = GAS_SWARM_TABLES["SF6"]
    idx_361 = int(np.argmin(np.abs(sf6.en_td - 361.0)))
    assert sf6.en_td[idx_361] == 361.0
    assert sf6.ve_ms[idx_361] == 1.25e5
    assert sf6.alpha_over_N_e21[idx_361] == 0.920
    assert sf6.eta_over_N_e21[idx_361] == 0.920


def test_r4_en_out_of_range_telemetry_and_single_warning():
    """Re-audit R4: solvers record en_out_of_range_fraction_max and en_out_of_range_time_s
    in metadata and emit exactly ONE out-of-range warning per run (0 when space charge is off)."""
    import copy
    import warnings
    from shared.swarm_presets import make_gas_default_config
    from cpu_version.solver import run_cpu_simulation

    base = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
    base.mesh.nr = 24
    base.mesh.nz = 128
    base.laser.pulse_type = "dirac_delta"
    base.laser.n0_electrons = 3.0e8
    base.laser.back_diffusion_model = "ideal"
    base.space_charge.enabled = True
    base.space_charge.swarm_scaling_mode = "field_dependent_table"
    base.space_charge.poisson_update_interval = 1
    base.numerics.t_end_ns = 140.0
    base.numerics.output_samples = 200

    # 1. Strong space charge (pui=1) in BOTH backends: metric > 0, time > 0, exactly 1 warning
    for be in ("numba_cpu", "tf_xla_cpu"):
        c = copy.deepcopy(base)
        c.numerics.backend = be
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_cpu_simulation(c)
        oob_warns = [
            w for w in caught
            if "leaves tabulated range" in str(w.message) or "tabulated range" in str(w.message)
        ]
        assert len(oob_warns) == 1, f"{be}: expected exactly 1 out-of-range warning, got {len(oob_warns)}"
        assert "en_out_of_range_fraction_max" in res.metadata
        assert "en_out_of_range_time_s" in res.metadata
        assert res.metadata["en_out_of_range_fraction_max"] > 0.0
        assert res.metadata["en_out_of_range_time_s"] > 0.0

    # 2. Space-charge OFF case: metrics == 0.0 and 0 out-of-range warnings
    c_off = copy.deepcopy(base)
    c_off.space_charge.enabled = False
    c_off.laser.n0_electrons = 1.0e4
    c_off.numerics.t_end_ns = 40.0
    for be in ("numba_cpu", "tf_xla_cpu"):
        c = copy.deepcopy(c_off)
        c.numerics.backend = be
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_cpu_simulation(c)
        oob_warns = [w for w in caught if "tabulated range" in str(w.message)]
        assert len(oob_warns) == 0, f"{be} SC-off emitted {len(oob_warns)} out-of-range warnings"
        assert res.metadata["en_out_of_range_fraction_max"] == 0.0
        assert res.metadata["en_out_of_range_time_s"] == 0.0


def test_r5_separate_robin_thermal_energy_and_manifest():
    """Re-audit R5: LaserCathodeConfig.robin_thermal_energy_ev separates Robin k_B T_e from
    Thomson-Loeb epsilon_0_ev, preserves exact behavior when None, updates v_th when set,
    and records back-diffusion convention and effective speed in run manifest."""
    from shared.config import SimulationConfig
    from shared.constants import kinetic_energy_to_speed, thermal_speed_from_energy
    from cpu_version.solver import run_cpu_simulation

    swarm = SwarmConfig(alpha_cm1=0.0, eta_cm1=0.0, ve_cms=1.25e7, DL_e_cm2s=1.0e4, DT_e_cm2s=0.0)

    # 1. Default None preserves exact v_th = thermal_speed_from_energy(max(epsilon_0_ev, 0.025))
    l_default = LaserCathodeConfig(epsilon_0_ev=0.30, back_diffusion_model="robin")
    assert l_default.robin_thermal_energy_ev is None
    p_def, v_inj_def, v_th_def = compute_escape_probability(l_default, swarm)
    assert p_def == 1.0
    assert abs(v_inj_def - kinetic_energy_to_speed(0.30)) < 1e-9
    assert abs(v_th_def - thermal_speed_from_energy(0.30)) < 1e-9

    # 2. Explicit robin_thermal_energy_ev changes v_th as expected without altering v_inj
    # Setting k_B T_e = (pi / 4) * epsilon_0 matches v_th == v_inj!
    kbt_match = (np.pi / 4.0) * 0.30
    l_match = LaserCathodeConfig(
        epsilon_0_ev=0.30, robin_thermal_energy_ev=kbt_match, back_diffusion_model="robin"
    )
    p_m, v_inj_m, v_th_m = compute_escape_probability(l_match, swarm)
    assert p_m == 1.0
    assert abs(v_inj_m - v_inj_def) < 1e-9
    assert abs(v_th_m - v_inj_def) / v_inj_def < 1e-12

    # 3. Negative robin_thermal_energy_ev rejected by validate()
    with pytest.raises(ValueError):
        LaserCathodeConfig(robin_thermal_energy_ev=-0.1).validate()

    # 4. Simulation regression (None) vs explicit robin_thermal_energy_ev + manifest provenance
    def _make_cfg(bd_model: str, robin_e: float | None):
        return SimulationConfig(
            mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=4.0, nr=4, nz=96, beta_stretch=1.5),
            laser=LaserCathodeConfig(
                beam_diameter_1e2_mm=4.0,
                pulse_type="uv_laser_eq7",
                fwhm_ns=5.0,
                n0_electrons=1.0e6,
                epsilon_0_ev=0.30,
                robin_thermal_energy_ev=robin_e,
                back_diffusion_model=bd_model,
                surface_reflection_rc=0.15,
            ),
            swarm=swarm,
            numerics=NumericsConfig(t_end_ns=240.0, cfl=0.40, output_samples=400, backend="numba_cpu"),
        )

    res_rob_none = run_cpu_simulation(_make_cfg("robin", None))
    res_rob_030 = run_cpu_simulation(_make_cfg("robin", 0.30))
    res_rob_low = run_cpu_simulation(_make_cfg("robin", 0.05))
    res_tl = run_cpu_simulation(_make_cfg("thomson_loeb", None))

    # Exact identity when robin_thermal_energy_ev is None vs explicitly 0.30 (== epsilon_0_ev)
    assert np.allclose(res_rob_none.I_e, res_rob_030.I_e, rtol=0.0, atol=0.0)
    # Lower k_B T_e => smaller v_th => less back-diffusion absorption => higher collected charge
    q_def = float(np.trapezoid(res_rob_none.I_e, res_rob_none.time_s))
    q_low = float(np.trapezoid(res_rob_low.I_e, res_rob_low.time_s))
    assert q_low > q_def * 1.08

    # Check manifest fields for both Robin and Thomson-Loeb runs
    for res, expected_model, expected_speed in (
        (res_rob_low, "robin", thermal_speed_from_energy(0.05)),
        (res_tl, "thomson_loeb", kinetic_energy_to_speed(0.30)),
    ):
        man = res.metadata["manifest"]
        assert "cathode_back_diffusion" in man
        cbd = man["cathode_back_diffusion"]
        assert cbd["back_diffusion_model"] == expected_model
        assert cbd["epsilon_0_ev"] == 0.30
        assert "robin_thermal_energy_ev" in cbd
        assert abs(cbd["effective_speed_ms"] - expected_speed) / expected_speed < 1e-12


def test_r6_fig5_native_preset_converged_both_bcs():
    """Re-audit R6: deUrquijo2007_Fig5_IonDiff with its NATIVE preset mesh (no nz override)
    must achieve < 0.5% RMS from t=0 for BOTH absorbing and zero_flux anode BCs, and
    shared/verification.py must not override c5.mesh.nz."""
    import copy
    from pathlib import Path
    from shared.analytical import positive_ion_diffusion_analytical
    from cpu_version.solver import run_cpu_simulation

    native = get_deurquijo_2007_presets()["deUrquijo2007_Fig5_IonDiff"]
    for bc in ("absorbing", "zero_flux"):
        c = copy.deepcopy(native)
        c.mesh.positive_ion_anode_bc = bc
        res = run_cpu_simulation(c)
        ref = positive_ion_diffusion_analytical(
            res.time_s,
            c.laser.n0_electrons,
            c.mesh.d_m,
            c.swarm.alpha_m1,
            c.swarm.vp_ms,
            c.swarm.DL_p_m2s,
            anode_bc=bc,
            ve_ms=c.swarm.ve_ms,
        )
        rel_rms = float(np.sqrt(np.mean((res.I_p - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        assert rel_rms < 5.0e-3, (
            f"Fig. 5 native preset (nr={c.mesh.nr}, nz={c.mesh.nz}, bc={bc}) "
            f"RMS={rel_rms*100:.3f}% >= 0.5%"
        )

    ver_src = Path("shared/verification.py").read_text(encoding="utf-8")
    assert "c5.mesh.nz =" not in ver_src, "shared/verification.py must use Fig. 5 native nz without overriding"


