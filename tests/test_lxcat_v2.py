"""Unit and acceptance tests for Audit A03 E1.1 (LXCat v2 conversions, readers, schema v2, PCHIP, GUI)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from shared.lxcat_convert import (
    bulk_to_flux_first_order,
    flux_to_bulk_first_order,
    pt_to_sst_alpha,
    sst_to_pt_nu,
    sst_to_pt_alpha,
    convert_pt_bulk_to_sst_flux,
    convert_sst_flux_to_pt_bulk,
)

ROOT = Path(__file__).resolve().parent.parent


def test_e1_1_convert_bulk_flux_and_pt_sst_exact_continuity():
    """Audit A03 E1.1: bulk<->flux and PT<->SST conversions match exact steady-state continuity to 1e-10."""
    W = np.array([5.0e4, 1.25e5, 2.4e5])        # m/s
    DL = np.array([0.2, 1.0, 5.0])              # m^2/s
    alpha_pt = np.array([-100.0, 80.0, 500.0])  # m^-1
    nu = alpha_pt * W                           # s^-1

    # 1. Exact steady-state continuity: W * alpha_SST - D_L * alpha_SST^2 = nu
    alpha_sst = pt_to_sst_alpha(W, DL, nu)
    lhs = W * alpha_sst - DL * (alpha_sst ** 2)
    assert np.allclose(lhs, nu, rtol=1e-12, atol=1e-12)

    # 2. Direct formula match [W - sqrt(W^2 - 4*DL*nu)] / (2*DL) to 1e-10
    alpha_sst_direct = (W - np.sqrt(W ** 2 - 4.0 * DL * nu)) / (2.0 * DL)
    assert np.allclose(alpha_sst, alpha_sst_direct, rtol=1e-10, atol=1e-10)

    # 3. Exact round-trip PT -> SST -> PT
    nu_rt = sst_to_pt_nu(W, DL, alpha_sst)
    assert np.allclose(nu_rt, nu, rtol=1e-12)
    alpha_pt_rt = sst_to_pt_alpha(W, DL, alpha_sst)
    assert np.allclose(alpha_pt_rt, alpha_pt, rtol=1e-12)

    # 4. Zero-diffusion limit D_L -> 0: alpha_SST == nu / W == alpha_PT (no 0/0 NaN!)
    assert np.isclose(pt_to_sst_alpha(1.25e5, 0.0, 80.0 * 1.25e5), 80.0, rtol=1e-14)

    # 5. Bulk <-> Flux first-order round-trip to 1e-12
    w_flux = bulk_to_flux_first_order(W, alpha_pt, DL)
    assert np.allclose(w_flux, W - alpha_pt * DL, rtol=1e-14)
    W_rt = flux_to_bulk_first_order(w_flux, alpha_pt, DL)
    assert np.allclose(W_rt, W, rtol=1e-14)

    # 6. Helper dict conversions
    d1 = convert_pt_bulk_to_sst_flux(1.25e5, 80.0, 1.0)
    assert np.isclose(d1["w_flux_ms"], 1.25e5 - 80.0, rtol=1e-14)
    assert np.isclose(d1["alpha_sst_net_m1"], pt_to_sst_alpha(1.25e5, 1.0, 80.0 * 1.25e5), rtol=1e-14)

    d2 = convert_sst_flux_to_pt_bulk(d1["w_flux_ms"], d1["alpha_sst_net_m1"], 1.0)
    assert np.isclose(d2["W_bulk_ms"], d1["w_flux_ms"] + d1["alpha_sst_net_m1"] * 1.0, rtol=1e-14)

    # 7. Non-physical discriminant W^2 < 4*DL*nu raises ValueError
    with pytest.raises(ValueError, match="discriminant"):
        pt_to_sst_alpha(1.0e4, 100.0, 1.0e9)


def test_e1_1_all_six_format_readers_exact_to_1e12(tmp_path):
    """Audit A03 E1.1-1: all 6 format-specific readers in shared/lxcat_readers reproduce values to 1e-12."""
    from shared.lxcat_readers import (
        read_lxcat_swarm_legacy,
        read_lxcat3_json,
        read_bolsig_output,
        read_lokib_swarm,
        read_magboltz_table,
        read_csv_with_map,
    )

    EN1 = np.array([200.0, 300.0, 361.0, 500.0])
    EN2 = np.array([150.0, 250.0, 361.0, 450.0, 600.0])
    ve1 = np.array([7.8e4, 1.08e5, 1.25e5, 1.72e5])
    mu_N = ve1 / (EN1 * 1.0e-21)
    alphaN2 = np.array([0.015, 0.13, 0.92, 2.1, 6.4]) * 1.0e-21
    etaN1 = np.array([1.85, 1.18, 0.92, 0.56]) * 1.0e-21
    DLN1 = np.array([1.6, 2.3, 2.55, 3.4]) * 1.0e24
    DTN1 = np.array([2.3, 3.2, 3.7, 5.1]) * 1.0e24

    # 1. Legacy LXCat multi-block with DIFFERENT E/N grids per block
    legacy_txt = (
        "DATABASE: UNAM\n"
        "UPDATED: 2026-12-06\n"
        "SPECIES: e / SF6\n"
        "PROCESS: E + SF6, Drift velocity (bulk, pulsed Townsend)\n"
        "COLUMNS: E/N (Td) | W (m/s)\n"
        "-----------------------------\n"
        + "\n".join(f" {EN1[i]:.12e}\t{ve1[i]:.12e}" for i in range(len(EN1)))
        + "\n-----------------------------\n"
        "SPECIES: e / SF6\n"
        "PROCESS: E + SF6, Ionization coefficient (PT)\n"
        "COLUMNS: E/N (Td) | alpha/N (m2)\n"
        "-----------------------------\n"
        + "\n".join(f" {EN2[i]:.12e}\t{alphaN2[i]:.12e}" for i in range(len(EN2)))
        + "\n-----------------------------\n"
    )
    ds_leg = read_lxcat_swarm_legacy(legacy_txt)
    assert ds_leg.database == "UNAM"
    assert np.allclose(ds_leg.columns["ve_ms"].en_td, EN1, rtol=1e-12)
    assert np.allclose(ds_leg.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_leg.columns["alpha_over_N_e21"].en_td, EN2, rtol=1e-12)
    assert np.allclose(ds_leg.columns["alpha_over_N_e21"].values, alphaN2 * 1e21, rtol=1e-12)
    assert ds_leg.columns["ve_ms"].transport_definition == "bulk"

    # 2. LXCat 3 JSON
    lx3_path = tmp_path / "lxcat3.json"
    lx3_path.write_text(json.dumps({
        "database": "UNAM-LXCat3",
        "species": "SF6",
        "doi": "10.1000/test-lxcat3",
        "download_date": "2026-12-06",
        "quantities": [
            {"quantity": "drift_velocity", "unit": "cm/s", "en_td": EN1.tolist(), "values": (ve1 * 100.0).tolist(),
             "transport_definition": "bulk", "townsend_definition": "pulsed_townsend"},
            {"quantity": "ionization_coefficient", "unit": "m^2", "en_td": EN2.tolist(), "values": alphaN2.tolist(),
             "uncertainty": [0.03] * len(EN2), "uncertainty_kind": "relative"},
        ],
    }), encoding="utf-8")
    ds_lx3 = read_lxcat3_json(lx3_path)
    assert np.allclose(ds_lx3.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_lx3.columns["alpha_over_N_e21"].values, alphaN2 * 1e21, rtol=1e-12)
    assert ds_lx3.columns["alpha_over_N_e21"].uncertainty is not None

    # 3. Multi-block BOLSIG+ output (select run_block=1, ignores freq column, converts Mobility*N)
    nu_i = alphaN2[:4] * ve1
    bolsig_txt = (
        "Run 1\n"
        "E/N (Td)\tDrift velocity (m/s)\tTownsend ioniz. coef. alpha/N (m2)\tN*DL (1/(m*s))\n"
        "100.0\t5.0e4\t1.0e-23\t1.0e24\n"
        "200.0\t7.8e4\t4.0e-23\t1.6e24\n\n"
        "Run 2\n"
        "E/N (Td)\tMobility *N (1/m/V/s)\tTotal ionization freq. /N (m3/s)\t"
        "Townsend ioniz. coef. alpha/N (m2)\tTownsend attach. coef. eta/N (m2)\tDiffusion coefficient *N (1/m/s)\n"
        + "\n".join(
            f"{EN1[i]:.14e}\t{mu_N[i]:.14e}\t{nu_i[i]:.14e}\t{alphaN2[i]:.14e}\t{etaN1[i]:.14e}\t{DLN1[i]:.14e}"
            for i in range(4)
        )
    )
    ds_bol = read_bolsig_output(bolsig_txt, run_block=1, dt_policy="isotropic_D")
    assert ds_bol.metadata["total_blocks"] == 2
    assert np.allclose(ds_bol.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_bol.columns["alpha_over_N_e21"].values, alphaN2[:4] * 1e21, rtol=1e-12)
    assert np.allclose(ds_bol.columns["DL_N_e24"].values, DLN1 * 1e-24, rtol=1e-12)

    # 4. LoKI-B swarm output
    lokib_txt = (
        "% LoKI-B swarm output\n"
        "RedField(Td)  RedMob((msV)^-1)  RedDiff((ms)^-1)  RedTow(m2)  RedAtt(m2)\n"
        + "\n".join(
            f"{EN1[i]:.14e}  {mu_N[i]:.14e}  {DTN1[i]:.14e}  {alphaN2[i]:.14e}  {etaN1[i]:.14e}"
            for i in range(4)
        )
    )
    ds_loki = read_lokib_swarm(lokib_txt, dt_policy="isotropic_D")
    assert np.allclose(ds_loki.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_loki.columns["alpha_over_N_e21"].values, alphaN2[:4] * 1e21, rtol=1e-12)
    assert np.allclose(ds_loki.columns["DT_N_e24"].values, DTN1 * 1e-24, rtol=1e-12)

    # 5. Magboltz table with inline +/- % uncertainties
    mag_txt = (
        "E/N (Td),W (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n"
        + "\n".join(
            f"{EN1[i]:.12e},{ve1[i]:.12e} +/- 0.5%,{DLN1[i]:.12e} ± 1.2%,{DTN1[i]:.12e} +/- 0.8%"
            for i in range(4)
        )
    )
    ds_mag = read_magboltz_table(mag_txt)
    assert np.allclose(ds_mag.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_mag.columns["ve_ms"].uncertainty, 0.005, rtol=1e-12)
    assert np.allclose(ds_mag.columns["DL_N_e24"].uncertainty, 0.012, rtol=1e-12)

    # 6. CSV with explicit YAML map
    csv_path = tmp_path / "custom.csv"
    csv_path.write_text(
        "Field_Td,W_cms,W_err_pct,alpha_cm2\n"
        + "\n".join(f"{EN1[i]:.12e},{ve1[i]*100:.12e},1.5,{alphaN2[i]*1e4:.12e}" for i in range(4)),
        encoding="utf-8",
    )
    map_path = tmp_path / "custom.map.yaml"
    map_path.write_text(
        "source: ICF-UNAM-Exp\n"
        "doi: 10.1000/icf\n"
        "columns:\n"
        "  Field_Td:\n"
        "    quantity: en_td\n"
        "    unit: Td\n"
        "  W_cms:\n"
        "    quantity: ve_ms\n"
        "    unit: cm/s\n"
        "    transport_definition: bulk\n"
        "    townsend_definition: pulsed_townsend\n"
        "    uncertainty_column: W_err_pct\n"
        "    uncertainty_kind: relative\n"
        "    uncertainty_unit: '%'\n"
        "  alpha_cm2:\n"
        "    quantity: alpha_over_N_e21\n"
        "    unit: cm^2\n",
        encoding="utf-8",
    )
    ds_csv = read_csv_with_map(csv_path, map_path)
    assert np.allclose(ds_csv.columns["ve_ms"].values, ve1, rtol=1e-12)
    assert np.allclose(ds_csv.columns["ve_ms"].uncertainty, 0.015, rtol=1e-12)
    assert np.allclose(ds_csv.columns["alpha_over_N_e21"].values, alphaN2[:4] * 1e21, rtol=1e-12)


@pytest.mark.parametrize(
    "fixture_name,reader_name",
    [
        ("unam_lxcat_legacy.txt", "read_lxcat_swarm_legacy"),
        ("lxcat3_swarm.json", "read_lxcat3_json"),
        ("bolsig_output.txt", "read_bolsig_output"),
        ("lokib_swarm.txt", "read_lokib_swarm"),
        ("magboltz_table.txt", "read_magboltz_table"),
        ("icf_unam_experimental.csv", "read_csv_with_map"),
    ],
)
def test_e1_1_real_group_export_fixtures(fixture_name, reader_name):
    """Audit A03 E1.1: real unmodified group exports in tests/fixtures/gas_data/ (xfail until supplied)."""
    import shared.lxcat_readers as readers

    fpath = ROOT / "tests" / "fixtures" / "gas_data" / fixture_name
    if not fpath.exists():
        pytest.xfail(
            f"Pending real group export fixture in tests/fixtures/gas_data/{fixture_name} "
            "(see tests/fixtures/gas_data/README.md)."
        )
    fn = getattr(readers, reader_name)
    if reader_name == "read_csv_with_map":
        mpath = fpath.with_suffix(".map.yaml")
        ds = fn(fpath, mpath)
    else:
        ds = fn(fpath)
    assert len(ds.columns) >= 1


def test_e1_1_gas_pack_v2_union_grid_pchip_monotone_and_v1_compat(tmp_path):
    """Audit A03 E1.1: Gas-pack v2 with multi-source columns, union E/N grid, monotone log-log PCHIP,
    per-column strict ranges, E/N-dependent K0/delta, mixture/Blanc guards, and v1 backward compat."""
    import warnings
    from shared.lxcat import (
        GasProvenance,
        assemble_gas_pack_v2,
        load_gas_table_json,
        save_gas_table_json,
        validate_gas_table,
    )
    from shared.lxcat_readers import SwarmColumn

    # Columns from different sources on DIFFERENT E/N grids (steep alpha/N across 3 orders of magnitude)
    cols = {
        "alpha_over_N_e21": SwarmColumn(
            quantity="alpha_over_N_e21",
            en_td=np.array([150.0, 200.0, 280.0, 361.0, 460.0, 600.0]),
            values=np.array([0.004, 0.035, 0.25, 0.92, 2.70, 6.20]),
            source="UNAM-PT", doi="10.1000/unam", download_date="2026-12-06",
            transport_definition="bulk", townsend_definition="pulsed_townsend",
        ),
        "eta_over_N_e21": SwarmColumn(
            quantity="eta_over_N_e21",
            en_td=np.array([150.0, 250.0, 361.0, 500.0, 600.0]),
            values=np.array([2.40, 1.48, 0.92, 0.56, 0.42]),
            source="UNAM-PT",
        ),
        "ve_ms": SwarmColumn(
            quantity="ve_ms",
            en_td=np.array([200.0, 300.0, 361.0, 500.0]),
            values=np.array([7.8e4, 1.08e5, 1.25e5, 1.72e5]),
            source="UNAM-PT",
            transport_definition="bulk", townsend_definition="pulsed_townsend",
        ),
        "DL_N_e24": SwarmColumn(
            quantity="DL_N_e24",
            en_td=np.array([200.0, 361.0, 500.0]),
            values=np.array([1.6, 2.55, 3.4]),
            source="Magboltz-11",
        ),
        "DT_N_e24": SwarmColumn(
            quantity="DT_N_e24",
            en_td=np.array([200.0, 361.0, 500.0]),
            values=np.array([2.3, 3.7, 5.1]),
            source="BOLSIG+-Biagi",
        ),
        "K0_p_en": SwarmColumn(
            quantity="K0_p_en",
            en_td=np.array([200.0, 361.0, 500.0]),
            values=np.array([0.52, 0.58, 0.65]),
            source="ICF-UNAM-Ions",
        ),
        "delta_over_N_e21": SwarmColumn(
            quantity="delta_over_N_e21",
            en_td=np.array([200.0, 361.0, 500.0]),
            values=np.array([0.005, 0.04, 0.15]),
            source="ICF-UNAM-Detach",
        ),
    }
    prov = GasProvenance(
        verification_status="verified_lxcat",
        source_database="UNAM + Magboltz + Biagi",
        cross_section_set="Biagi-v7.1",
        boltzmann_solver="BOLSIG+ / Magboltz",
        transport_definition="bulk",
        townsend_definition="pulsed_townsend",
        lxcat_download_date="2026-12-06",
        ion_mobility_source="ICF-UNAM (E/N dependent)",
    )
    tbl, prov_out = assemble_gas_pack_v2(
        gas_name="SF6_V2_TEST", columns=cols, default_en_td=361.0, provenance=prov
    )
    assert tbl.interp_method == "pchip_loglog"
    assert tbl.strict_column_ranges is True
    assert set(prov_out.column_provenance.keys()) == set(cols.keys())
    assert tbl.column_ranges["ve_ms"] == (200.0, 500.0)
    assert tbl.column_ranges["alpha_over_N_e21"] == (150.0, 600.0)

    # Save v2 JSON and reload
    out_v2 = tmp_path / "sf6_v2.json"
    save_gas_table_json(out_v2, tbl, prov_out)
    raw_doc = json.loads(out_v2.read_text(encoding="utf-8"))
    assert raw_doc["schema_version"] == "2.0"
    assert len(raw_doc["content_sha256"]) == 64

    tbl2, prov2 = load_gas_table_json(out_v2)
    assert tbl2.interp_method == "pchip_loglog"
    assert tbl2.K0_p_en is not None and tbl2.delta_over_N_e21 is not None

    # Dense evaluation inside common valid range [200, 500] Td: strictly positive & monotone alpha/N!
    en_dense = np.linspace(200.0, 500.0, 500)
    vals = tbl2.evaluate_si(en_dense, 1.0e24, warn_out_of_range=True)
    assert np.all(vals["alpha"] > 0.0)
    assert np.all(np.diff(vals["alpha"]) >= -1e-12), "Log-log PCHIP alpha/N must be monotone without oscillations"
    assert "delta" in vals and np.all(vals["delta"] > 0.0)
    # Field-dependent K0_p varies across E/N (vp/(E/N) increases from 200 to 500 Td)
    k_eff = vals["vp"] / en_dense
    assert k_eff[-1] > k_eff[0] * 1.20

    # Strict per-column range enforcement: E/N=160 Td is outside ve_ms [200, 500] -> ValueError in verified mode!
    with pytest.raises(ValueError, match="ve_ms"):
        tbl2.evaluate_si(np.array([160.0]), 1.0e24)

    # Unverified table warns instead of raising on column range exit
    tbl2.strict_column_ranges = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tbl2.evaluate_si(np.array([160.0]), 1.0e24, warn_out_of_range=True)
    assert any("ve_ms" in str(w.message) for w in caught)

    # Mixture & Blanc's law guards
    bad_blanc = GasProvenance(verification_status="unverified", blanc_law_applied=True, ion_species=[])
    with pytest.raises(ValueError, match="ion_species"):
        validate_gas_table(tbl2, bad_blanc)

    bad_mix_avg = GasProvenance(
        verification_status="unverified",
        gas_mixture=[{"species": "SF6", "fraction": 0.5}, {"species": "N2", "fraction": 0.5}],
        mixture_electron_source="linear_average",
    )
    with pytest.raises(ValueError, match="linear average"):
        validate_gas_table(tbl2, bad_mix_avg)

    # Backward compatibility: v1.0 TEMPLATE JSON still loads cleanly
    tpl_tbl, tpl_prov = load_gas_table_json(ROOT / "shared" / "gas_data" / "TEMPLATE_lxcat_gas.json")
    assert tpl_tbl.interp_method == "cubic_spline"
    assert tpl_prov.verification_status == "unverified"


def test_e1_1_gui_autoload_badge_and_consistency_run_block(tmp_path):
    """Audit A03 E1.1-5: GUI auto-loads non-TEMPLATE JSONs, shows provenance badge, and blocks Run on
    verified table-model consistency mismatch; docs/es/Criterios_Tablas_de_Gas.md exists."""
    from shared.config import SimulationConfig, SwarmConfig, SpaceChargeConfig
    from shared.lxcat import (
        GAS_TABLE_PROVENANCE,
        GasProvenance,
        parse_bolsig_swarm_table,
        save_gas_table_json,
    )
    from shared.swarm_presets import GAS_SWARM_TABLES
    from gui.app import _autoload_gas_tables, _format_gas_provenance_badge, _check_gui_run_consistency

    # Create a temp gas_data dir with a TEMPLATE file (must be skipped) and a verified bulk+PT gas-pack
    EN = np.array([200.0, 300.0, 361.0, 500.0])
    csv_txt = (
        "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n"
        "200,3.5e-23,1.85e-21,7.8e4,1.6e24,2.3e24\n"
        "300,3.4e-22,1.18e-21,1.08e5,2.3e24,3.2e24\n"
        "361,9.2e-22,9.2e-22,1.25e5,2.55e24,3.7e24\n"
        "500,3.6e-21,5.6e-22,1.72e5,3.4e24,5.1e24\n"
    )
    prov = GasProvenance(
        verification_status="verified_lxcat",
        source_database="LXCat / UNAM-GUI",
        cross_section_set="Biagi-v7.1",
        boltzmann_solver="BOLSIG+",
        transport_definition="bulk",
        townsend_definition="pulsed_townsend",
        lxcat_download_date="2026-12-06",
    )
    tbl, prov = parse_bolsig_swarm_table(csv_txt, gas_name="SF6_GUI_E11", K0_p_cm2Vs=0.55, default_en_td=361.0, provenance=prov)
    save_gas_table_json(tmp_path / "SF6_GUI_E11.json", tbl, prov)
    save_gas_table_json(tmp_path / "TEMPLATE_ignored.json", tbl, prov)

    try:
        loaded = _autoload_gas_tables(tmp_path)
        assert loaded == ["SF6_GUI_E11"]
        assert "SF6_GUI_E11" in GAS_SWARM_TABLES

        level, badge = _format_gas_provenance_badge("SF6_GUI_E11")
        assert level == "success" and "verified_lxcat" in badge and "bulk" in badge

        level_u, badge_u = _format_gas_provenance_badge("SF6")
        assert level_u == "warning" and "unverified" in badge_u

        # Verified bulk+PT with flux_coupled_2007 -> Run BLOCKED!
        cfg_bad = SimulationConfig(
            swarm=SwarmConfig(gas_name="SF6_GUI_E11", reaction_mode="flux_coupled_2007", coefficients_from_table="SF6_GUI_E11"),
            space_charge=SpaceChargeConfig(enabled=False, swarm_scaling_mode="fixed_coefficients"),
        )
        ok_bad, msg_bad = _check_gui_run_consistency(cfg_bad)
        assert ok_bad is False and msg_bad is not None and "bulk" in msg_bad.lower()

        # Verified bulk+PT with standard_drift -> Run ALLOWED!
        cfg_ok = SimulationConfig(
            swarm=SwarmConfig(gas_name="SF6_GUI_E11", reaction_mode="standard_drift", coefficients_from_table="SF6_GUI_E11"),
            space_charge=SpaceChargeConfig(enabled=False, swarm_scaling_mode="fixed_coefficients"),
        )
        ok_good, msg_good = _check_gui_run_consistency(cfg_ok)
        assert ok_good is True and msg_good is None
    finally:
        GAS_SWARM_TABLES.pop("SF6_GUI_E11", None)
        GAS_TABLE_PROVENANCE.pop("SF6_GUI_E11", None)

    crit_doc = ROOT / "docs" / "es" / "Criterios_Tablas_de_Gas.md"
    assert crit_doc.exists()
    txt = crit_doc.read_text(encoding="utf-8")
    for kw in ("100 – 600", "80 %", "gaspack-", "content_sha256", "LXCat"):
        assert kw in txt


def test_a04_g6_field_dependent_delta_sigma_and_pressure_table_both_backends():
    """G6 (L6, Option a): delta(E/N), sigma(E/N), and 2D pressure tables actively enter
    field_dependent_table physics in BOTH Numba and TF-XLA backends, matching to 1e-10."""
    from cpu_version.solver import run_cpu_simulation
    from cpu_version.tf_xla_solver import TRT2DTFXLACPU
    from shared.config import (
        LaserCathodeConfig,
        MeshConfig,
        NumericsConfig,
        SimulationConfig,
        SpaceChargeConfig,
        SwarmConfig,
    )
    from shared.swarm_presets import GAS_SWARM_TABLES, GasSwarmTable

    en = np.array([150.0, 250.0, 361.0, 500.0, 600.0], dtype=np.float64)
    base_kw = dict(
        description="G6 L6 test table",
        en_td=en,
        alpha_over_N_e21=np.array([0.05, 0.30, 0.92, 3.0, 5.5]),
        eta_over_N_e21=np.array([2.20, 1.50, 1.80, 1.0, 0.6]),
        ve_ms=np.array([6.5e4, 9.5e4, 1.25e5, 1.70e5, 2.05e5]),
        DL_N_e24=np.array([1.2, 2.0, 2.55, 3.4, 4.1]),
        DT_N_e24=np.array([1.8, 2.8, 3.7, 5.1, 6.2]),
        K0_p_cm2Vs=0.55,
        K0_nu_cm2Vs=0.55,
        K0_ns_cm2Vs=0.55,
        default_en_td=361.0,
        source="unverified",
        interp_method="pchip_loglog",
    )
    tbl_zero = GasSwarmTable(
        name="G6_ZERO",
        delta_over_N_e21=np.zeros_like(en),
        sigma_over_N_e21=np.zeros_like(en),
        **base_kw,
    )
    tbl_ds = GasSwarmTable(
        name="G6_DETACH_STAB",
        delta_over_N_e21=np.full_like(en, 5.0),
        sigma_over_N_e21=np.full_like(en, 5.0),
        **base_kw,
    )
    tbl_p2d = GasSwarmTable(
        name="G6_PRESS_2D",
        pressure_torr_grid=np.array([10.0, 100.0], dtype=np.float64),
        eta_over_N_e21_2d=np.vstack([
            np.full_like(en, 0.50),   # low pressure: weak attachment
            np.full_like(en, 3.50),   # high pressure: strong 3-body attachment
        ]),
        **base_kw,
    )

    def _make_cfg(gname: str, p_torr: float = 50.0, t_end_ns: float = 220.0) -> SimulationConfig:
        return SimulationConfig(
            mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.0, nr=4, nz=48),
            laser=LaserCathodeConfig(
                pulse_type="dirac_delta", n0_electrons=1.0e6, back_diffusion_model="ideal",
                surface_reflection_rc=0.0,
            ),
            swarm=SwarmConfig(
                gas_name=gname, pressure_torr=p_torr, temperature_k=293.15, en_td=361.0,
                alpha_cm1=1.0, eta_cm1=1.0, delta_cm1=0.0, sigma_cm1=0.0,
                ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
                DL_e_cm2s=1.0e4, DT_e_cm2s=1.5e4, reaction_mode="standard_drift",
            ),
            space_charge=SpaceChargeConfig(
                enabled=True, swarm_scaling_mode="field_dependent_table",
                gas_table_name=gname, poisson_update_interval=1,
            ),
            numerics=NumericsConfig(t_end_ns=t_end_ns, cfl=0.40, output_samples=120, use_multirate=False),
        )

    GAS_SWARM_TABLES[tbl_zero.name] = tbl_zero
    GAS_SWARM_TABLES[tbl_ds.name] = tbl_ds
    GAS_SWARM_TABLES[tbl_p2d.name] = tbl_p2d
    try:
        r_zero_nb = run_cpu_simulation(_make_cfg("G6_ZERO"))
        r_ds_nb = run_cpu_simulation(_make_cfg("G6_DETACH_STAB"))
        r_ds_tf = TRT2DTFXLACPU(_make_cfg("G6_DETACH_STAB"), force_cpu=True).run()

        # 1. delta/N = sigma/N = 5e-21 m^2 MUST visibly change the current vs 0 (and produce stable neg ions!)
        rel_diff_ds = float(np.linalg.norm(r_ds_nb.I_sato - r_zero_nb.I_sato) / np.linalg.norm(r_zero_nb.I_sato))
        assert rel_diff_ds > 1.0e-3, f"G6: delta/sigma table had no effect on current (rel_diff={rel_diff_ds:.3e})"
        assert float(np.max(r_ds_nb.I_ns)) > 0.0, "G6: sigma(E/N) from table must populate stable negative ions (I_ns > 0)"

        # 2. Numba vs TF-XLA parity to 1e-10!
        rel_nb_tf = float(np.linalg.norm(r_ds_nb.I_sato - r_ds_tf.I_sato) / np.linalg.norm(r_ds_nb.I_sato))
        assert rel_nb_tf < 1.0e-10, f"G6: Numba vs TF-XLA mismatch with delta/sigma table: {rel_nb_tf:.3e}"
        rel_ns_nb_tf = float(np.linalg.norm(r_ds_nb.I_ns - r_ds_tf.I_ns) / max(np.linalg.norm(r_ds_nb.I_ns), 1e-30))
        assert rel_ns_nb_tf < 1.0e-10, f"G6: I_ns Numba vs TF-XLA mismatch: {rel_ns_nb_tf:.3e}"

        # 3. 2D pressure table: eta(E/N, p=20 Torr) != eta(E/N, p=100 Torr) -> distinct normalized avalanche growth
        r_p20_nb = run_cpu_simulation(_make_cfg("G6_PRESS_2D", p_torr=20.0, t_end_ns=120.0))
        r_p100_nb = run_cpu_simulation(_make_cfg("G6_PRESS_2D", p_torr=100.0, t_end_ns=120.0))
        r_p100_tf = TRT2DTFXLACPU(_make_cfg("G6_PRESS_2D", p_torr=100.0, t_end_ns=120.0), force_cpu=True).run()
        # At p=20 Torr alpha(0.92) > eta(0.95ish) -> much higher growth ratio I(end)/I(early) than at p=100 Torr (eta=3.5)
        ratio_20 = float(r_p20_nb.I_e[80] / max(r_p20_nb.I_e[10], 1e-30))
        ratio_100 = float(r_p100_nb.I_e[80] / max(r_p100_nb.I_e[10], 1e-30))
        assert ratio_20 > 5.0 * ratio_100, f"G6 2D pressure table did not affect eta(E/N, p): ratio_20={ratio_20:.3g}, ratio_100={ratio_100:.3g}"
        rel_p2d_nb_tf = float(np.linalg.norm(r_p100_nb.I_sato - r_p100_tf.I_sato) / np.linalg.norm(r_p100_nb.I_sato))
        assert rel_p2d_nb_tf < 1.0e-10, f"G6 2D pressure table Numba vs TF-XLA mismatch: {rel_p2d_nb_tf:.3e}"
    finally:
        for k in ("G6_ZERO", "G6_DETACH_STAB", "G6_PRESS_2D"):
            GAS_SWARM_TABLES.pop(k, None)


def test_a04_g7_piecewise_loglog_pchip_and_per_column_oob_telemetry():
    """G7 (L2 & L7):
    (1) L2: A single zero at 100 Td in alpha/N keeps piecewise log-log PCHIP error <= 1% above 150 Td.
    (2) L7: Unverified table with a narrower column range (ve_ms on [300, 500] Td) emits 1 summary
        warning and records column_oob_fractions_max['ve_ms'] > 0 in BOTH Numba and TF-XLA solvers."""
    import warnings
    from cpu_version.solver import run_cpu_simulation
    from cpu_version.tf_xla_solver import TRT2DTFXLACPU
    from shared.config import (
        LaserCathodeConfig,
        MeshConfig,
        NumericsConfig,
        SimulationConfig,
        SpaceChargeConfig,
        SwarmConfig,
    )
    from shared.lxcat import GasProvenance, assemble_gas_pack_v2
    from shared.lxcat_readers import SwarmColumn
    from shared.swarm_presets import GAS_SWARM_TABLES, _LogLogPchip

    # --- Part 1 (L2): Single zero at 100 Td should NOT degrade log-log accuracy above 150 Td ---
    en_knots = np.array([100.0, 150.0, 200.0, 250.0, 300.0, 361.0, 450.0, 600.0], dtype=np.float64)
    true_fn = lambda e: 20.0 * np.exp(-1500.0 / e)
    y_with_zero = true_fn(en_knots)
    y_with_zero[0] = 0.0

    interp = _LogLogPchip(en_knots, y_with_zero)
    en_dense = np.linspace(150.0, 600.0, 400)
    y_pred = interp(en_dense)
    y_true = true_fn(en_dense)
    max_rel_err = float(np.max(np.abs(y_pred - y_true) / y_true))
    assert max_rel_err <= 0.01, f"G7 L2 piecewise log-log PCHIP error above 150 Td = {max_rel_err*100:.2f}% > 1%"
    # Segment touching zero [100, 150] must remain non-negative and monotone
    y_zero_seg = interp(np.linspace(100.0, 150.0, 50))
    assert np.all(y_zero_seg >= 0.0) and np.all(np.diff(y_zero_seg) >= -1e-12)

    # --- Part 2 (L7): Unverified table with narrower column range in field_dependent_table solver ---
    en_wide = np.array([150.0, 220.0, 300.0, 400.0, 500.0, 600.0], dtype=np.float64)
    en_narrow = np.array([300.0, 400.0, 500.0], dtype=np.float64)
    cols = {
        "alpha_over_N_e21": SwarmColumn("alpha_over_N_e21", en_wide, np.array([0.01, 0.1, 0.34, 1.5, 3.6, 6.2])),
        "eta_over_N_e21": SwarmColumn("eta_over_N_e21", en_wide, np.array([2.4, 1.7, 1.18, 0.8, 0.56, 0.42])),
        "ve_ms": SwarmColumn("ve_ms", en_narrow, np.array([1.08e5, 1.40e5, 1.72e5])),
        "DL_N_e24": SwarmColumn("DL_N_e24", en_wide, np.array([1.2, 1.7, 2.3, 2.8, 3.4, 4.1])),
        "DT_N_e24": SwarmColumn("DT_N_e24", en_wide, np.array([1.8, 2.4, 3.2, 4.1, 5.1, 6.2])),
    }
    prov = GasProvenance(verification_status="unverified", transport_definition="bulk", townsend_definition="pulsed_townsend")
    tbl_l7, _ = assemble_gas_pack_v2(gas_name="G7_L7_TEST", columns=cols, K0_p_cm2Vs=0.55, provenance=prov)

    cfg = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.0, nr=4, nz=32),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", n0_electrons=1.0e6, back_diffusion_model="ideal", surface_reflection_rc=0.0),
        swarm=SwarmConfig(
            gas_name="G7_L7_TEST", pressure_torr=50.0, temperature_k=293.15, en_td=220.0,  # inside [150, 600], OUTSIDE ve_ms [300, 500]!
            alpha_cm1=0.5, eta_cm1=0.5, ve_cms=1.08e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=1.0e4, DT_e_cm2s=1.5e4, reaction_mode="standard_drift",
        ),
        space_charge=SpaceChargeConfig(
            enabled=True, swarm_scaling_mode="field_dependent_table", gas_table_name="G7_L7_TEST", poisson_update_interval=1,
        ),
        numerics=NumericsConfig(t_end_ns=40.0, cfl=0.40, output_samples=40, use_multirate=False),
    )

    GAS_SWARM_TABLES["G7_L7_TEST"] = tbl_l7
    try:
        with warnings.catch_warnings(record=True) as w_nb:
            warnings.simplefilter("always")
            res_nb = run_cpu_simulation(cfg)
        col_warns_nb = [str(w.message) for w in w_nb if "ve_ms" in str(w.message)]
        assert len(col_warns_nb) == 1, f"G7 L7 Numba: expected 1 warning for ve_ms OOB, got {len(col_warns_nb)}: {col_warns_nb}"
        assert res_nb.metadata.get("column_oob_fractions_max", {}).get("ve_ms", 0.0) > 0.99

        with warnings.catch_warnings(record=True) as w_tf:
            warnings.simplefilter("always")
            res_tf = TRT2DTFXLACPU(cfg, force_cpu=True).run()
        col_warns_tf = [str(w.message) for w in w_tf if "ve_ms" in str(w.message)]
        assert len(col_warns_tf) == 1, f"G7 L7 TF-XLA: expected 1 warning for ve_ms OOB, got {len(col_warns_tf)}: {col_warns_tf}"
        assert res_tf.metadata.get("column_oob_fractions_max", {}).get("ve_ms", 0.0) > 0.99
    finally:
        GAS_SWARM_TABLES.pop("G7_L7_TEST", None)


def test_a04_g8_flux_pt_consistency_mixtures_and_convert_warning():
    """G8 (L3, L4, L5):
    - L4: flux + pulsed_townsend with flux_coupled_2007 warns in unverified, raises ValueError
          in verified mode unless provenance.flux_pt_justification is explicitly provided.
    - L5: multi-component mixture with empty mixture_electron_source raises ValueError in verified
          mode and warns + appends advisory in unverified mode.
    - L3: convert_* / bulk_to_flux_first_order emits UserWarning when 4*D_L*nu/W^2 > 0.2 (e.g. 95%
          of discriminant limit), and does NOT warn at Fig. 1(b) (x ≈ 0.0025)."""
    import warnings
    from shared.lxcat import (
        GAS_TABLE_PROVENANCE,
        GasProvenance,
        validate_gas_table,
        validate_table_model_consistency,
    )
    from shared.lxcat_convert import (
        bulk_to_flux_first_order,
        convert_pt_bulk_to_sst_flux,
        convert_sst_flux_to_pt_bulk,
        flux_to_bulk_first_order,
    )
    from shared.swarm_presets import GAS_SWARM_TABLES

    base_tbl = GAS_SWARM_TABLES["SF6"]

    # --- L4: flux + pulsed_townsend with flux_coupled_2007 ---
    try:
        # Unverified -> warning
        GAS_TABLE_PROVENANCE["G8_FLUX_PT_UNV"] = GasProvenance(
            verification_status="unverified",
            transport_definition="flux",
            townsend_definition="pulsed_townsend",
        )
        with warnings.catch_warnings(record=True) as w_unv:
            warnings.simplefilter("always")
            msg_unv = validate_table_model_consistency("G8_FLUX_PT_UNV", "flux_coupled_2007")
        assert msg_unv is not None and any("pulsed_townsend" in str(w.message) for w in w_unv)

        # Verified without justification -> ValueError
        GAS_TABLE_PROVENANCE["G8_FLUX_PT_VER"] = GasProvenance(
            verification_status="verified_lxcat",
            cross_section_set="Biagi-v7.1",
            boltzmann_solver="BOLSIG+",
            lxcat_download_date="2026-12-07",
            transport_definition="flux",
            townsend_definition="pulsed_townsend",
        )
        with pytest.raises(ValueError, match="flux_pt_justification|pulsed_townsend"):
            validate_table_model_consistency("G8_FLUX_PT_VER", "flux_coupled_2007")

        # Verified WITH explicit justification -> allowed (returns None)
        GAS_TABLE_PROVENANCE["G8_FLUX_PT_JUST"] = GasProvenance(
            verification_status="verified_lxcat",
            cross_section_set="Biagi-v7.1",
            boltzmann_solver="BOLSIG+",
            lxcat_download_date="2026-12-07",
            transport_definition="flux",
            townsend_definition="pulsed_townsend",
            flux_pt_justification="4*D_L*nu/W^2 < 0.01 across entire E/N range (de Urquijo 2007 limit)",
        )
        assert validate_table_model_consistency("G8_FLUX_PT_JUST", "flux_coupled_2007") is None
    finally:
        for k in ("G8_FLUX_PT_UNV", "G8_FLUX_PT_VER", "G8_FLUX_PT_JUST"):
            GAS_TABLE_PROVENANCE.pop(k, None)

    # --- L5: mixture (>1 component) with empty mixture_electron_source ---
    mix = [{"species": "SF6", "fraction": 0.1}, {"species": "N2", "fraction": 0.9}]
    prov_mix_ver = GasProvenance(
        verification_status="verified_lxcat",
        cross_section_set="Biagi-v7.1",
        boltzmann_solver="BOLSIG+",
        lxcat_download_date="2026-12-07",
        transport_definition="bulk",
        townsend_definition="pulsed_townsend",
        gas_mixture=mix,
        mixture_electron_source="",
    )
    with pytest.raises(ValueError, match="mixture_electron_source"):
        validate_gas_table(base_tbl, prov_mix_ver)

    prov_mix_unv = GasProvenance(
        verification_status="unverified",
        gas_mixture=mix,
        mixture_electron_source="",
    )
    with warnings.catch_warnings(record=True) as w_mix:
        warnings.simplefilter("always")
        adv = validate_gas_table(base_tbl, prov_mix_unv)
    assert any("mixture_electron_source" in a for a in adv)
    assert any("mixture_electron_source" in str(w.message) for w in w_mix)

    # --- L3: convert_* warning when x = 4*D_L*nu/W^2 > 0.2 ---
    # Fig. 1(b): x ≈ 0.00256 << 0.2 -> NO warning
    with warnings.catch_warnings(record=True) as w_small:
        warnings.simplefilter("always")
        convert_pt_bulk_to_sst_flux(1.25e5, 80.0, 1.0)
    assert len(w_small) == 0, f"Unexpected warning for small x: {[str(w.message) for w in w_small]}"

    # 95% of discriminant limit: 4*D_L*alpha_pt / W = 0.95 -> MUST emit UserWarning!
    W = 1.0e5
    DL = 1.0
    alpha_95 = 0.95 * W / (4.0 * DL)
    with warnings.catch_warnings(record=True) as w_high:
        warnings.simplefilter("always")
        conv = convert_pt_bulk_to_sst_flux(W, alpha_95, DL)
    assert any("0.2" in str(w.message) for w in w_high), f"Expected x>0.2 warning, got {[str(w.message) for w in w_high]}"

    with warnings.catch_warnings(record=True) as w_back:
        warnings.simplefilter("always")
        convert_sst_flux_to_pt_bulk(conv["w_flux_ms"], conv["alpha_sst_net_m1"], DL)
    assert any("0.2" in str(w.message) for w in w_back), f"Expected x>0.2 warning on reverse conversion"
    with warnings.catch_warnings(record=True) as w_bf:
        warnings.simplefilter("always")
        bulk_to_flux_first_order(W, alpha_95, DL)
        flux_to_bulk_first_order(conv["w_flux_ms"], conv["alpha_sst_net_m1"], DL)
    assert len(w_bf) >= 2



