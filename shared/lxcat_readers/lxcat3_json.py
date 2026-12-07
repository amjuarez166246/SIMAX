"""Reader for LXCat 3 JSON swarm datasets (Audit A03 E1.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np

from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    read_text_and_sha256,
    unit_scale_for_quantity,
)

_LXCAT3_QTY_MAP: Dict[str, str] = {
    "drift_velocity": "ve_ms",
    "ve": "ve_ms",
    "w": "ve_ms",
    "reduced_mobility": "mu_N_si",
    "mu_n": "mu_N_si",
    "ionization_coefficient": "alpha_over_N_e21",
    "alpha_over_n": "alpha_over_N_e21",
    "alpha/n": "alpha_over_N_e21",
    "attachment_coefficient": "eta_over_N_e21",
    "eta_over_n": "eta_over_N_e21",
    "eta/n": "eta_over_N_e21",
    "effective_ionization_coefficient": "alpha_eff_over_N_e21",
    "longitudinal_diffusion": "DL_N_e24",
    "n_dl": "DL_N_e24",
    "n*dl": "DL_N_e24",
    "transverse_diffusion": "DT_N_e24",
    "n_dt": "DT_N_e24",
    "n*dt": "DT_N_e24",
    "detachment_coefficient": "delta_over_N_e21",
    "delta/n": "delta_over_N_e21",
    "stabilization_coefficient": "sigma_over_N_e21",
    "sigma/n": "sigma_over_N_e21",
    "ion_mobility_p": "K0_p_en",
    "k0_p": "K0_p_en",
    "ion_mobility_nu": "K0_nu_en",
    "k0_nu": "K0_nu_en",
    "ion_mobility_ns": "K0_ns_en",
    "k0_ns": "K0_ns_en",
}


def read_lxcat3_json(source: Path | str) -> ParsedSwarmDataset:
    """Parse an LXCat 3 JSON swarm export into a ParsedSwarmDataset with per-column provenance."""
    text, sha256_hex = read_text_and_sha256(source)
    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError("LXCat 3 JSON root must be an object.")

    database = str(doc.get("database", doc.get("meta", {}).get("database", "")))
    species = str(doc.get("species", doc.get("meta", {}).get("species", "")))
    global_doi = str(doc.get("doi", doc.get("meta", {}).get("doi", "")))
    global_date = str(doc.get("download_date", doc.get("meta", {}).get("download_date", "")))

    entries = doc.get("quantities") or doc.get("datasets") or doc.get("blocks")
    if not isinstance(entries, list) or not entries:
        raise ValueError("LXCat 3 JSON missing non-empty 'quantities'/'datasets'/'blocks' list.")

    columns: Dict[str, SwarmColumn] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each LXCat 3 dataset entry must be a JSON object.")
        raw_q = str(entry.get("quantity", entry.get("name", ""))).strip().lower().replace(" ", "_")
        if raw_q not in _LXCAT3_QTY_MAP:
            raise ValueError(f"Unsupported LXCat 3 swarm quantity: {entry.get('quantity')!r}")
        canon_q = _LXCAT3_QTY_MAP[raw_q]

        en_unit = str(entry.get("en_unit", entry.get("x_unit", "Td")))
        val_unit = str(entry.get("unit", entry.get("y_unit", ""))).strip()
        if not val_unit:
            raise ValueError(f"LXCat 3 entry '{raw_q}' is missing explicit 'unit'.")
        en_scale = unit_scale_for_quantity("en_td", en_unit)
        val_scale = unit_scale_for_quantity(canon_q, val_unit)

        en_raw = entry.get("en_td", entry.get("E_N", entry.get("x")))
        val_raw = entry.get("values", entry.get("y"))
        if en_raw is None or val_raw is None:
            raise ValueError(f"LXCat 3 entry '{raw_q}' missing E/N or values array.")

        en_arr = np.asarray(en_raw, dtype=np.float64) * en_scale
        y_arr = np.asarray(val_raw, dtype=np.float64) * val_scale
        if canon_q == "mu_N_si":
            y_arr = y_arr * (en_arr * 1.0e-21)
            canon_q = "ve_ms"

        unc_raw = entry.get("uncertainty")
        unc_kind = str(entry.get("uncertainty_kind", "relative" if unc_raw is not None else "none"))
        unc_arr = np.asarray(unc_raw, dtype=np.float64) if unc_raw is not None else None

        columns[canon_q] = SwarmColumn(
            quantity=canon_q,
            en_td=en_arr,
            values=y_arr,
            uncertainty=unc_arr,
            uncertainty_kind=unc_kind if unc_kind in ("none", "relative", "absolute") else "none",
            source=str(entry.get("source", database or "LXCat3")),
            doi=str(entry.get("doi", global_doi)),
            download_date=str(entry.get("download_date", global_date)),
            file_sha256=sha256_hex,
            transport_definition=str(entry.get("transport_definition", "unspecified")),
            townsend_definition=str(entry.get("townsend_definition", "unspecified")),
            notes=str(entry.get("notes", "")),
        )

    return ParsedSwarmDataset(
        format_name="lxcat3_json",
        file_sha256=sha256_hex,
        database=database,
        species=species,
        columns=columns,
    )
