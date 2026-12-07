"""Unit and integration tests for LXCat / BOLSIG+ gas swarm table loader and provenance (v1)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from shared.lxcat import (
    GAS_TABLE_PROVENANCE,
    GasProvenance,
    check_table_model_consistency,
    load_gas_table_json,
    parse_bolsig_swarm_table,
    register_gas_table,
    save_gas_table_json,
    validate_gas_table,
)
from shared.swarm_presets import GAS_SWARM_TABLES, make_gas_default_config

ROOT = Path(__file__).resolve().parent.parent

SAMPLE_BOLSIG_SI = """
# BOLSIG+ v12/2019 export — LXCat Biagi-v7.1 (synthetic test sample)
E/N (Td)\talpha/N (m^2)\teta/N (m^2)\tDrift velocity (m/s)\tN*DL (1/(m*s))\tN*DT (1/(m*s))
100.0\t1.0e-23\t2.2e-21\t5.0e4\t1.0e24\t1.5e24
200.0\t4.0e-23\t1.8e-21\t7.8e4\t1.6e24\t2.3e24
361.0\t9.2e-22\t9.2e-22\t1.25e5\t2.55e24\t3.7e24
500.0\t3.6e-21\t5.6e-22\t1.72e5\t3.4e24\t5.1e24
"""


def test_lxcat_parse_bolsig_and_json_roundtrip(tmp_path):
    """Parse SI BOLSIG+ swarm output, verify SHA-256 & unit scaling, and round-trip JSON."""
    prov = GasProvenance(
        verification_status="verified_lxcat",
        source_database="LXCat / Biagi-v7.1",
        cross_section_set="Biagi-v7.1 (SF6)",
        boltzmann_solver="BOLSIG+ v12/2019",
        transport_definition="flux",
        townsend_definition="pulsed_townsend",
        citation_doi="10.1063/1.1288407",
        lxcat_download_date="2026-12-05",
        ion_mobility_source="Viehland & Mason (1995)",
        gas_mixture=[{"species": "SF6", "fraction": 1.0}],
    )
    tbl, prov_out = parse_bolsig_swarm_table(
        SAMPLE_BOLSIG_SI,
        gas_name="SF6_TEST_LXCAT",
        K0_p_cm2Vs=0.55,
        K0_nu_cm2Vs=0.55,
        K0_ns_cm2Vs=0.55,
        default_en_td=361.0,
        provenance=prov,
    )
    assert len(prov_out.raw_file_sha256) == 64
    assert tbl.en_min == 100.0 and tbl.en_max == 500.0
    assert np.isclose(tbl.alpha_over_N_e21[2], 0.92, rtol=1e-12)
    assert np.isclose(tbl.DL_N_e24[2], 2.55, rtol=1e-12)
    assert np.isclose(tbl.ve_ms[2], 1.25e5, rtol=1e-12)
    assert "verified_lxcat" in tbl.source

    out_json = tmp_path / "sf6_test.json"
    save_gas_table_json(out_json, tbl, prov_out)
    tbl2, prov2 = load_gas_table_json(out_json)
    assert tbl2.name == "SF6_TEST_LXCAT"
    assert np.allclose(tbl2.en_td, tbl.en_td)
    assert np.allclose(tbl2.alpha_over_N_e21, tbl.alpha_over_N_e21)
    assert prov2.raw_file_sha256 == prov_out.raw_file_sha256
    assert prov2.transport_definition == "flux"
    assert prov2.townsend_definition == "pulsed_townsend"


def test_lxcat_validation_guards_and_template():
    """Template JSON validates cleanly; bad E/N order, missing verified_lxcat metadata, or bad mixture fail."""
    tpl_path = ROOT / "shared" / "gas_data" / "TEMPLATE_lxcat_gas.json"
    assert tpl_path.exists()
    tpl_tbl, tpl_prov = load_gas_table_json(tpl_path)
    advisories = validate_gas_table(tpl_tbl, tpl_prov)
    assert any("unverified" in a for a in advisories)

    # Missing required provenance on verified_lxcat must fail
    bad_prov = GasProvenance(verification_status="verified_lxcat")
    with pytest.raises(ValueError, match="missing required provenance"):
        validate_gas_table(tpl_tbl, bad_prov)

    # Mixture fractions not summing to 1 must fail
    bad_mix = GasProvenance(
        verification_status="unverified",
        gas_mixture=[{"species": "SF6", "fraction": 0.3}, {"species": "N2", "fraction": 0.3}],
    )
    with pytest.raises(ValueError, match="sum"):
        validate_gas_table(tpl_tbl, bad_mix)

    # Non-monotonic E/N and negative alpha must fail
    bad_tbl = GAS_SWARM_TABLES["SF6"]
    from shared.swarm_presets import GasSwarmTable
    with pytest.raises(ValueError, match="strictly increasing"):
        GasSwarmTable(
            name="BAD", description="", en_td=np.array([100.0, 200.0, 150.0]),
            alpha_over_N_e21=np.array([0.1, 0.2, 0.3]),
            eta_over_N_e21=np.array([0.1, 0.1, 0.1]),
            ve_ms=np.array([1e5, 2e5, 3e5]),
            DL_N_e24=np.array([1.0, 2.0, 3.0]),
            DT_N_e24=np.array([1.0, 2.0, 3.0]),
            K0_p_cm2Vs=1.0, K0_nu_cm2Vs=1.0, K0_ns_cm2Vs=1.0, default_en_td=150.0,
        )
    neg_alpha = GasSwarmTable(
        name="BAD_NEG", description="", en_td=np.array([100.0, 150.0, 200.0]),
        alpha_over_N_e21=np.array([-0.1, 0.2, 0.3]),
        eta_over_N_e21=np.array([0.1, 0.1, 0.1]),
        ve_ms=np.array([1e5, 2e5, 3e5]),
        DL_N_e24=np.array([1.0, 2.0, 3.0]),
        DT_N_e24=np.array([1.0, 2.0, 3.0]),
        K0_p_cm2Vs=1.0, K0_nu_cm2Vs=1.0, K0_ns_cm2Vs=1.0, default_en_td=150.0,
    )
    with pytest.raises(ValueError, match="non-negative"):
        validate_gas_table(neg_alpha)
    assert bad_tbl.source == "unverified"


def test_lxcat_registry_simulation_manifest_and_cli(tmp_path):
    """Registering a custom LXCat table enables full simulation + manifest provenance + CLI commands."""
    import simav_axisimetrico
    from cpu_version.solver import run_cpu_simulation

    prov = GasProvenance(
        verification_status="verified_lxcat",
        source_database="LXCat / TestSet",
        cross_section_set="Biagi-v7.1",
        boltzmann_solver="BOLSIG+ v12/2019",
        transport_definition="bulk",
        townsend_definition="pulsed_townsend",
        lxcat_download_date="2026-12-05",
        ion_mobility_source="ICF-UNAM",
    )
    bolsig_file = tmp_path / "bolsig_sf6.txt"
    bolsig_file.write_text(SAMPLE_BOLSIG_SI, encoding="utf-8")
    out_json = tmp_path / "sf6_custom.json"

    rc_imp = simav_axisimetrico.main([
        "import-gas", str(bolsig_file),
        "--name", "SF6_CUSTOM_V1",
        "--out", str(out_json),
        "--K0-p", "0.55", "--K0-nu", "0.55", "--K0-ns", "0.55",
        "--default-en-td", "361.0",
        "--status", "verified_lxcat",
        "--cross-section-set", "Biagi-v7.1",
        "--solver", "BOLSIG+ v12/2019",
        "--transport-def", "bulk",
        "--download-date", "2026-12-05",
        "--ion-source", "ICF-UNAM",
    ])
    assert rc_imp == 0
    assert simav_axisimetrico.main(["validate-gas", str(out_json)]) == 0
    assert simav_axisimetrico.main(["gas-tables"]) == 0

    tbl, prov_loaded = load_gas_table_json(out_json)
    try:
        register_gas_table(tbl, prov_loaded, overwrite=True)
        # Bulk vs flux_coupled_2007 consistency check emits advisory
        adv = check_table_model_consistency("SF6_CUSTOM_V1", "flux_coupled_2007")
        assert adv is not None and "bulk" in adv.lower()

        cfg = make_gas_default_config("SF6_CUSTOM_V1", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
        cfg.mesh.nr, cfg.mesh.nz = 6, 48
        cfg.laser.pulse_type = "dirac_delta"
        cfg.laser.n0_electrons = 1.0e5
        cfg.space_charge.enabled = False
        cfg.numerics.t_end_ns = 40.0
        cfg.numerics.output_samples = 40
        res = run_cpu_simulation(cfg)
        man = res.metadata["manifest"]
        assert "gas_table_provenance" in man
        gtp = man["gas_table_provenance"]
        assert gtp["table_name"] == "SF6_CUSTOM_V1"
        assert gtp["verification_status"] == "verified_lxcat"
        assert gtp["transport_definition"] == "bulk"
    finally:
        GAS_SWARM_TABLES.pop("SF6_CUSTOM_V1", None)
        GAS_TABLE_PROVENANCE.pop("SF6_CUSTOM_V1", None)


def test_a03_f2_lxcat_parser_8_cases_sanity_ranges_and_default_status(tmp_path):
    """Audit A03 F2: exact quantity+unit matching across all 8 A03 cases (zero silent mis-imports),
    mandatory E/N, alpha/N, ve (or mu*N), N*DL, explicit dt_policy, physical sanity ranges,
    and import-gas --status defaulting to 'unverified'."""
    import simav_axisimetrico

    EN = np.array([200.0, 250.0, 300.0, 361.0, 400.0, 500.0])
    ve = np.array([0.78, 0.93, 1.08, 1.25, 1.35, 1.72]) * 1e5
    mu_N = ve / (EN * 1e-21)
    alphaN = np.array([0.035, 0.13, 0.34, 0.92, 1.4, 3.6]) * 1e-21
    etaN = np.array([1.85, 1.48, 1.18, 0.92, 0.80, 0.56]) * 1e-21
    DLN = np.array([1.6, 2.0, 2.3, 2.55, 2.8, 3.4]) * 1e24
    DTN = np.array([2.3, 2.8, 3.2, 3.7, 4.0, 5.1]) * 1e24
    nu_i = alphaN * ve
    nu_a = etaN * ve

    def _assert_exact(tbl, check_dt=True):
        assert np.allclose(tbl.en_td, EN, rtol=1e-12)
        assert np.allclose(tbl.alpha_over_N_e21, alphaN * 1e21, rtol=1e-12)
        assert np.allclose(tbl.eta_over_N_e21, etaN * 1e21, rtol=1e-12)
        assert np.allclose(tbl.ve_ms, ve, rtol=1e-12)
        assert np.allclose(tbl.DL_N_e24, DLN / 1e24, rtol=1e-12)
        if check_dt:
            assert np.allclose(tbl.DT_N_e24, DTN / 1e24, rtol=1e-12)

    # Case 1: Simple CSV with ve (m/s) -> must import exact
    c1 = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n" + "\n".join(
        f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e},{DLN[i]:.6e},{DTN[i]:.6e}" for i in range(6)
    )
    t1, _ = parse_bolsig_swarm_table(c1, gas_name="C1", K0_p_cm2Vs=0.55, default_en_td=361.0)
    _assert_exact(t1)

    # Case 2: BOLSIG+-style (Mobility *N, frequencies before alpha, isotropic Diffusion *N)
    c2 = "\t".join([
        "E/N (Td)", "Mean energy (eV)", "Mobility *N (1/m/V/s)", "Diffusion coefficient *N (1/m/s)",
        "Total ionization freq. /N (m3/s)", "Total attachment freq. /N (m3/s)",
        "Townsend ioniz. coef. alpha/N (m2)", "Townsend attach. coef. eta/N (m2)",
    ]) + "\n" + "\n".join(
        "\t".join(f"{x:.14e}" for x in (EN[i], 5.0, mu_N[i], DTN[i], nu_i[i], nu_a[i], alphaN[i], etaN[i]))
        for i in range(6)
    )
    # Without isotropic dt_policy, ambiguous isotropic diffusion must raise ValueError
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c2, gas_name="C2_strict", K0_p_cm2Vs=0.55, default_en_td=361.0)
    # With explicit dt_policy='isotropic_D', must convert mu*N -> ve AND ignore freq columns -> exact alpha/N!
    t2, p2 = parse_bolsig_swarm_table(
        c2, gas_name="C2_iso", K0_p_cm2Vs=0.55, default_en_td=361.0, dt_policy="isotropic_D"
    )
    assert np.allclose(t2.alpha_over_N_e21, alphaN * 1e21, rtol=1e-12)
    assert np.allclose(t2.eta_over_N_e21, etaN * 1e21, rtol=1e-12)
    assert np.allclose(t2.ve_ms, ve, rtol=1e-12)
    assert np.allclose(t2.DL_N_e24, DTN / 1e24, rtol=1e-12)
    assert p2.dt_policy == "isotropic_D"

    # Case 3: BOLSIG+ with Drift velocity + freq BEFORE alpha, NO diffusion -> MUST REJECT (missing N*DL)
    c3 = "\t".join([
        "E/N (Td)", "Total ionization freq. /N (m3/s)", "Drift velocity (m/s)",
        "Townsend ioniz. coef. alpha/N (m2)", "Townsend attach. coef. eta/N (m2)",
    ]) + "\n" + "\n".join(
        "\t".join(f"{x:.6e}" for x in (EN[i], nu_i[i], ve[i], alphaN[i], etaN[i])) for i in range(6)
    )
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c3, gas_name="C3_nodiff", K0_p_cm2Vs=0.55, default_en_td=361.0)
    # Same Case 3 WITH N*DL added + dt_policy='copy_DL' -> exact alpha/N (NOT nu_i!)
    c3_dl = "\t".join([
        "E/N (Td)", "Total ionization freq. /N (m3/s)", "Drift velocity (m/s)",
        "Townsend ioniz. coef. alpha/N (m2)", "Townsend attach. coef. eta/N (m2)", "N*DL (1/(m*s))",
    ]) + "\n" + "\n".join(
        "\t".join(f"{x:.6e}" for x in (EN[i], nu_i[i], ve[i], alphaN[i], etaN[i], DLN[i])) for i in range(6)
    )
    t3, _ = parse_bolsig_swarm_table(
        c3_dl, gas_name="C3_ok", K0_p_cm2Vs=0.55, default_en_td=361.0, dt_policy="copy_DL"
    )
    _assert_exact(t3, check_dt=False)
    assert np.allclose(t3.DT_N_e24, DLN / 1e24, rtol=1e-12)

    # Case 4: Legacy LXCat block format -> rejected explicitly by tabular parser (no silent corruption)
    blk = lambda proc, col, vals: (
        f"SPECIES: e / SF6\nPROCESS: E + SF6, {proc}\nCOLUMNS: E/N (Td) | {col}\n-----------------------------\n"
        + "\n".join(f" {EN[i]:.6e}\t{vals[i]:.6e}" for i in range(6)) + "\n-----------------------------\n"
    )
    c4 = "DATABASE: UNAM\n" + blk("Drift velocity", "W (m/s)", ve) + blk("Ionization coefficient", "alpha/N (m2)", alphaN)
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c4, gas_name="C4", K0_p_cm2Vs=0.55, default_en_td=361.0)

    # Case 5: LoKI-B Red* format -> rejected explicitly by tabular parser
    c5 = "RedField(Td)  RedDiff((ms)^-1)  RedMob((msV)^-1)  RedTow(m2)  RedAtt(m2)\n" + "\n".join(
        f"{EN[i]:.6e}  {DTN[i]:.6e}  {mu_N[i]:.6e}  {alphaN[i]:.6e}  {etaN[i]:.6e}" for i in range(6)
    )
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c5, gas_name="C5", K0_p_cm2Vs=0.55, default_en_td=361.0)

    # Case 6: Single-space separated header -> imports exact with explicit dt_policy='copy_DL', rejects without it
    c6 = "E/N(Td) alpha/N(m2) eta/N(m2) W(m/s) NDL(1/m/s)\n" + "\n".join(
        f"{EN[i]:.6e} {alphaN[i]:.6e} {etaN[i]:.6e} {ve[i]:.6e} {DLN[i]:.6e}" for i in range(6)
    )
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c6, gas_name="C6_nodt", K0_p_cm2Vs=0.55, default_en_td=361.0)
    t6, _ = parse_bolsig_swarm_table(
        c6, gas_name="C6_ok", K0_p_cm2Vs=0.55, default_en_td=361.0, dt_policy="copy_DL"
    )
    _assert_exact(t6, check_dt=False)

    # Case 7: No diffusion columns -> MUST raise ValueError
    c7 = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s)\n" + "\n".join(
        f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e}" for i in range(6)
    )
    with pytest.raises(ValueError):
        parse_bolsig_swarm_table(c7, gas_name="C7", K0_p_cm2Vs=0.55, default_en_td=361.0)

    # Case 8: cm units (W in cm/s, alpha/N in cm^2) -> exact SI conversion with dt_policy='copy_DL'
    c8 = "E/N (Td),alpha/N (cm^2),eta/N (cm^2),W (cm/s),N*DL (1/(m*s))\n" + "\n".join(
        f"{EN[i]},{alphaN[i]*1e4:.6e},{etaN[i]*1e4:.6e},{ve[i]*100:.6e},{DLN[i]:.6e}" for i in range(6)
    )
    t8, _ = parse_bolsig_swarm_table(
        c8, gas_name="C8", K0_p_cm2Vs=0.55, default_en_td=361.0, dt_policy="copy_DL"
    )
    _assert_exact(t8, check_dt=False)

    # Physical sanity ranges: bogus 1e5x alpha/N (like a frequency mis-import) MUST be rejected
    c_bad_alpha = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n" + "\n".join(
        f"{EN[i]},{nu_i[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e},{DLN[i]:.6e},{DTN[i]:.6e}" for i in range(6)
    )
    with pytest.raises(ValueError, match="sanity|range"):
        parse_bolsig_swarm_table(c_bad_alpha, gas_name="BAD_ALPHA", K0_p_cm2Vs=0.55, default_en_td=361.0)

    # CLI import-gas --status MUST default to 'unverified'
    in_f = tmp_path / "c1.csv"
    in_f.write_text(c1, encoding="utf-8")
    out_j = tmp_path / "c1.json"
    rc = simav_axisimetrico.main([
        "import-gas", str(in_f), "--name", "SF6_DEF_STATUS", "--out", str(out_j), "--K0-p", "0.55",
    ])
    assert rc == 0
    _, prov_cli = load_gas_table_json(out_j)
    assert prov_cli.verification_status == "unverified"


def test_a03_f3_gas_table_cli_enforcement_manifest_and_validate_consistency(tmp_path):
    """Audit A03 F3:
    1. run --gas-table fails if table name != config gas name.
    2. run --gas-table fails in fixed_coefficients mode without --coefficients-from-table.
    3. run --gas-table --coefficients-from-table evaluates table at config E/N to 1e-12 and records
       gas_table_used=True + numerical content_sha256 in manifest.
    4. Fixed-coefficients run without table has gas_table_used=False and NO gas_table_provenance.
    5. SimulationConfig.validate() enforces bulk/flux consistency matrix."""
    import json
    import simav_axisimetrico
    from shared.config import (
        SimulationConfig, MeshConfig, LaserCathodeConfig, SwarmConfig, NumericsConfig, SpaceChargeConfig
    )
    from cpu_version.solver import run_cpu_simulation

    # Prepare a valid JSON gas table named 'SF6_F3_TEST'
    EN = np.array([200.0, 300.0, 361.0, 500.0])
    ve = np.array([7.8e4, 1.08e5, 1.25e5, 1.72e5])
    alphaN = np.array([0.035, 0.34, 0.92, 3.6]) * 1e-21
    etaN = np.array([1.85, 1.18, 0.92, 0.56]) * 1e-21
    DLN = np.array([1.6, 2.3, 2.55, 3.4]) * 1e24
    DTN = np.array([2.3, 3.2, 3.7, 5.1]) * 1e24
    csv_txt = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n" + "\n".join(
        f"{EN[i]},{alphaN[i]:.12e},{etaN[i]:.12e},{ve[i]:.12e},{DLN[i]:.12e},{DTN[i]:.12e}" for i in range(4)
    )
    prov = GasProvenance(
        verification_status="verified_lxcat",
        source_database="LXCat / F3Test",
        cross_section_set="Biagi-v7.1",
        boltzmann_solver="BOLSIG+ v12/2019",
        transport_definition="bulk",
        townsend_definition="pulsed_townsend",
        lxcat_download_date="2026-12-06",
        ion_mobility_source="ICF-UNAM",
    )
    tbl, prov = parse_bolsig_swarm_table(
        csv_txt, gas_name="SF6_F3_TEST", K0_p_cm2Vs=0.55, default_en_td=361.0, provenance=prov
    )
    tbl_json = tmp_path / "sf6_f3.json"
    save_gas_table_json(tbl_json, tbl, prov)

    # Base config with fixed_coefficients and different gas name ('N2')
    cfg_mismatch = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=4, nz=32),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", n0_electrons=1e4, back_diffusion_model="ideal"),
        swarm=SwarmConfig(gas_name="N2", pressure_torr=50.0, en_td=361.0, reaction_mode="standard_drift"),
        space_charge=SpaceChargeConfig(enabled=False, swarm_scaling_mode="fixed_coefficients"),
        numerics=NumericsConfig(t_end_ns=20.0, output_samples=20),
    )
    cfg_mis_path = tmp_path / "cfg_mismatch.json"
    cfg_mis_path.write_text(cfg_mismatch.to_json(), encoding="utf-8")

    # 1. Name mismatch MUST fail
    try:
        rc = simav_axisimetrico.main(["run", "--config", str(cfg_mis_path), "--gas-table", str(tbl_json)])
    except ValueError:
        rc = 1
    assert rc != 0, "run --gas-table with mismatched gas name must fail"

    # Matching gas name, still fixed_coefficients without --coefficients-from-table
    cfg_match = SimulationConfig.from_dict(cfg_mismatch.to_dict())
    cfg_match.swarm.gas_name = "SF6_F3_TEST"
    cfg_match.swarm.alpha_cm1 = 1.0  # intentionally different from table!
    cfg_match.swarm.ve_cms = 5.0e6
    cfg_match_path = tmp_path / "cfg_match.json"
    cfg_match_path.write_text(cfg_match.to_json(), encoding="utf-8")

    # 2. fixed_coefficients without --coefficients-from-table MUST fail
    try:
        rc2 = simav_axisimetrico.main(["run", "--config", str(cfg_match_path), "--gas-table", str(tbl_json)])
    except ValueError:
        rc2 = 1
    assert rc2 != 0, "run --gas-table in fixed_coefficients mode without --coefficients-from-table must fail"

    # 3. With --coefficients-from-table: coefficients match table at E/N=361 Td to 1e-12 & manifest has content_sha256
    out_npz = tmp_path / "f3_from_table.npz"
    try:
        rc3 = simav_axisimetrico.main([
            "run", "--config", str(cfg_match_path), "--gas-table", str(tbl_json),
            "--coefficients-from-table", "--out", str(out_npz),
        ])
        assert rc3 == 0
        arc = np.load(out_npz, allow_pickle=False)
        man = json.loads(str(arc["manifest_json"]))
        assert man.get("gas_table_used") is True
        assert "gas_table_provenance" in man
        gtp = man["gas_table_provenance"]
        assert gtp["table_name"] == "SF6_F3_TEST"
        assert len(gtp.get("content_sha256", "")) == 64

        # Check evaluated coefficients match table at 361 Td to 1e-12
        N_m3 = cfg_match.swarm.gas_density_m3
        vals = tbl.evaluate_si(np.array([361.0]), N_m3, warn_out_of_range=False)
        sw_used = man["config"]["swarm"]
        assert np.isclose(sw_used["alpha_cm1"], float(vals["alpha"][0]) * 1e-2, rtol=1e-12)
        assert np.isclose(sw_used["eta_cm1"], float(vals["eta"][0]) * 1e-2, rtol=1e-12)
        assert np.isclose(sw_used["ve_cms"], float(vals["ve"][0]) * 1e2, rtol=1e-12)
        assert np.isclose(sw_used["DL_e_cm2s"], float(vals["DL_e"][0]) * 1e4, rtol=1e-12)
        assert np.isclose(sw_used["DT_e_cm2s"], float(vals["DT_e"][0]) * 1e4, rtol=1e-12)

        # 5. Consistency matrix in validate(): verified bulk+PT with flux_coupled_2007 MUST raise ValueError
        cfg_bad_mode = SimulationConfig.from_dict(man["config"])
        cfg_bad_mode.swarm.reaction_mode = "flux_coupled_2007"
        with pytest.raises(ValueError, match="consistency|bulk|flux"):
            cfg_bad_mode.validate()
    finally:
        GAS_SWARM_TABLES.pop("SF6_F3_TEST", None)
        GAS_TABLE_PROVENANCE.pop("SF6_F3_TEST", None)

    # 4. Fixed-coefficients run WITHOUT table MUST have gas_table_used=False and NO gas_table_provenance
    cfg_plain = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=4, nz=32),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", n0_electrons=1e4, back_diffusion_model="ideal"),
        swarm=SwarmConfig(gas_name="SF6", alpha_cm1=2.0, eta_cm1=1.0, ve_cms=1.25e7),
        space_charge=SpaceChargeConfig(enabled=False, swarm_scaling_mode="fixed_coefficients"),
        numerics=NumericsConfig(t_end_ns=20.0, output_samples=20),
    )
    res_plain = run_cpu_simulation(cfg_plain)
    man_plain = res_plain.metadata["manifest"]
    assert man_plain.get("gas_table_used") is False
    assert "gas_table_provenance" not in man_plain
