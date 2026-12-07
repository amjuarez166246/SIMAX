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

