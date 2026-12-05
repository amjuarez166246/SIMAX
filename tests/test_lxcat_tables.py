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
