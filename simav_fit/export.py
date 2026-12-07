"""Export a series of SIMAV-Fit results across E/N into a validated Gas-Pack v2 JSON
with verification_status='experimental_icf_unam' (Audit A03 E2-1)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from shared.config import SimulationConfig
from shared.constants import CM_TO_M, CM2_TO_M2
from shared.lxcat import (
    GasProvenance,
    assemble_gas_pack_v2,
    save_gas_table_json,
)
from shared.lxcat_readers.common import SwarmColumn
from shared.swarm_presets import GasSwarmTable
from simav_fit.model import apply_params_to_config
from simav_fit.multifidelity import MultiFidelityFitResult
from simav_fit.uncertainty import compute_reduced_quantities_uncertainties


def export_en_series_to_gas_pack_v2(
    en_fits: Sequence[Tuple[float, SimulationConfig, MultiFidelityFitResult]],
    *,
    gas_name: str,
    out_path: Path | str,
    K0_p_cm2Vs: float = 0.55,
    K0_nu_cm2Vs: Optional[float] = None,
    K0_ns_cm2Vs: Optional[float] = None,
    dt_policy: str = "copy_DL",
    notes: str = "",
) -> Tuple[GasSwarmTable, GasProvenance]:
    """
    Aggregate >= 3 SIMAV-Fit results at distinct E/N [Td] values into a schema v2.0 JSON gas-pack
    with `verification_status='experimental_icf_unam'` and propagated fit uncertainties.
    """
    if len(en_fits) < 3:
        raise ValueError(f"export_en_series_to_gas_pack_v2 requires >= 3 E/N points, got {len(en_fits)}.")

    sorted_fits = sorted(en_fits, key=lambda item: float(item[0]))
    en_arr = np.array([float(x[0]) for x in sorted_fits], dtype=np.float64)

    alpha_e21, eta_e21, ve_ms, dl_e24 = [], [], [], []
    alpha_unc, eta_unc, ve_unc, dl_unc = [], [], [], []
    rxn_modes = set()

    for en_td, base_cfg, fres in sorted_fits:
        cfg_f, _ = apply_params_to_config(base_cfg, fres.params_phys)
        sw = cfg_f.swarm
        rxn_modes.add(sw.reaction_mode)
        N_m3 = sw.gas_density_m3
        a_val = sw.alpha_m1 / (1.0e-21 * N_m3)
        e_val = sw.eta_m1 / (1.0e-21 * N_m3)
        ndl_val = (sw.DL_e_m2s * N_m3) * 1.0e-24
        alpha_e21.append(a_val)
        eta_e21.append(e_val)
        ve_ms.append(sw.ve_ms)
        dl_e24.append(ndl_val)

        rq = (
            fres.uncertainty.reduced_quantities
            if fres.uncertainty.reduced_quantities
            else compute_reduced_quantities_uncertainties(base_cfg, fres.params_phys, fres.uncertainty)
        )
        sig = fres.uncertainty.sigma_total_phys
        a_sig = rq["alpha_over_N_e21"]["sigma_total"]
        e_sig = rq["eta_over_N_e21"]["sigma_total"]
        ndl_sig = rq["DL_N_e24"]["sigma_total"]
        alpha_unc.append(a_sig / a_val if a_val > 1.0e-30 else 0.0)
        eta_unc.append(e_sig / e_val if e_val > 1.0e-30 else 0.0)
        ve_unc.append(sig.get("ve", 0.0) / max(sw.ve_cms, 1.0e-30))
        dl_unc.append(ndl_sig / ndl_val if ndl_val > 1.0e-30 else 0.0)

    if rxn_modes == {"standard_drift"}:
        tdef, twdef = "bulk", "pulsed_townsend"
    elif rxn_modes == {"flux_coupled_2007"}:
        tdef, twdef = "flux", "steady_state_townsend"
    else:
        tdef, twdef = "mixed", "unspecified"

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cols: Dict[str, SwarmColumn] = {
        "alpha_over_N_e21": SwarmColumn(
            quantity="alpha_over_N_e21", en_td=en_arr, values=np.asarray(alpha_e21),
            uncertainty=np.asarray(alpha_unc), uncertainty_kind="relative",
            source="SIMAV-Fit / ICF-UNAM", download_date=today,
            transport_definition=tdef, townsend_definition=twdef,
        ),
        "eta_over_N_e21": SwarmColumn(
            quantity="eta_over_N_e21", en_td=en_arr, values=np.asarray(eta_e21),
            uncertainty=np.asarray(eta_unc), uncertainty_kind="relative",
            source="SIMAV-Fit / ICF-UNAM", download_date=today,
            transport_definition=tdef, townsend_definition=twdef,
        ),
        "ve_ms": SwarmColumn(
            quantity="ve_ms", en_td=en_arr, values=np.asarray(ve_ms),
            uncertainty=np.asarray(ve_unc), uncertainty_kind="relative",
            source="SIMAV-Fit / ICF-UNAM", download_date=today,
            transport_definition=tdef, townsend_definition=twdef,
        ),
        "DL_N_e24": SwarmColumn(
            quantity="DL_N_e24", en_td=en_arr, values=np.asarray(dl_e24),
            uncertainty=np.asarray(dl_unc), uncertainty_kind="relative",
            source="SIMAV-Fit / ICF-UNAM", download_date=today,
            transport_definition=tdef, townsend_definition=twdef,
        ),
    }

    prov = GasProvenance(
        verification_status="experimental_icf_unam",
        source_database="ICF-UNAM Pulsed Townsend (SIMAV-Fit)",
        transport_definition=tdef,
        townsend_definition=twdef,
        lxcat_download_date=today,
        ion_mobility_source="ICF-UNAM / user-supplied K0",
        notes=notes or "Exported from SIMAV-Fit E/N series.",
    )
    tbl, prov = assemble_gas_pack_v2(
        gas_name=gas_name,
        columns=cols,
        K0_p_cm2Vs=K0_p_cm2Vs,
        K0_nu_cm2Vs=K0_nu_cm2Vs,
        K0_ns_cm2Vs=K0_ns_cm2Vs,
        default_en_td=float(en_arr[len(en_arr) // 2]),
        provenance=prov,
        dt_policy=dt_policy,
    )
    save_gas_table_json(out_path, tbl, prov)
    return tbl, prov
