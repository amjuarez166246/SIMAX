"""Reader for LoKI-B reduced swarm parameter output files (Audit A03 E1.1)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np

from shared.lxcat import _split_quantity_and_unit
from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    parse_float_token,
    read_text_and_sha256,
    unit_scale_for_quantity,
)

_LOKIB_QTY_MAP: Dict[str, str] = {
    "redfield": "en_td",
    "e/n": "en_td",
    "redmob": "mu_N_si",
    "redmob_flux": "mu_N_si",
    "redmob_bulk": "mu_N_si",
    "driftvel": "ve_ms",
    "driftvel_bulk": "ve_ms",
    "driftvel_flux": "ve_ms",
    "reddiff": "D_iso_N_e24",
    "reddiff_t": "DT_N_e24",
    "redtransdiff": "DT_N_e24",
    "reddiff_l": "DL_N_e24",
    "redlongdiff": "DL_N_e24",
    "redtow": "alpha_over_N_e21",
    "redtowion": "alpha_over_N_e21",
    "redatt": "eta_over_N_e21",
    "redtowatt": "eta_over_N_e21",
}


def read_lokib_swarm(
    source: Path | str,
    *,
    dt_policy: Optional[Literal["copy_DL", "isotropic_D", "missing"]] = None,
    transport_definition: str = "flux",
    townsend_definition: str = "pulsed_townsend",
) -> ParsedSwarmDataset:
    """Parse a LoKI-B swarm output table with exact Red* column+unit matching."""
    text, sha256_hex = read_text_and_sha256(source)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%") and not ln.strip().startswith("#")]
    if len(lines) < 3:
        raise ValueError("LoKI-B swarm file too short.")

    header_idx = None
    col_map: Dict[str, Tuple[int, float]] = {}
    hdr_tokens: List[str] = []
    for idx, ln in enumerate(lines[:30]):
        toks = re.split(r"\s{2,}|\t", ln)
        if len(toks) < 2:
            toks = ln.split()
        cand: Dict[str, Tuple[int, float]] = {}
        for j, tok in enumerate(toks):
            qty, unit = _split_quantity_and_unit(tok)
            if not qty or not unit:
                continue
            qkey = qty.replace(" ", "").lower()
            if qkey in _LOKIB_QTY_MAP:
                canon = _LOKIB_QTY_MAP[qkey]
                scale = unit_scale_for_quantity(canon, unit)
                cand[canon] = (j, scale)
        if "en_td" in cand and len(cand) >= 2:
            header_idx = idx
            col_map = cand
            hdr_tokens = toks
            break

    if header_idx is None:
        raise ValueError("Could not find valid LoKI-B RedField(...) header row.")

    rows: List[List[float]] = []
    for ln in lines[header_idx + 1:]:
        toks = re.split(r"[\t,; ]+", ln)
        if len(toks) < len(hdr_tokens):
            continue
        try:
            rows.append([parse_float_token(toks[k]) for k in range(len(hdr_tokens))])
        except ValueError:
            continue
    if len(rows) < 2:
        raise ValueError("LoKI-B swarm file contains fewer than 2 numeric rows.")

    arr = np.asarray(rows, dtype=np.float64)
    en_idx, en_sc = col_map["en_td"]
    en_td = arr[:, en_idx] * en_sc

    columns: Dict[str, SwarmColumn] = {}
    for role in ("alpha_over_N_e21", "eta_over_N_e21", "ve_ms", "DL_N_e24", "DT_N_e24"):
        if role in col_map:
            idx, sc = col_map[role]
            columns[role] = SwarmColumn(
                quantity=role,
                en_td=en_td,
                values=arr[:, idx] * sc,
                source="LoKI-B",
                file_sha256=sha256_hex,
                transport_definition=transport_definition,
                townsend_definition=townsend_definition,
            )

    if "ve_ms" not in columns and "mu_N_si" in col_map:
        idx, sc = col_map["mu_N_si"]
        columns["ve_ms"] = SwarmColumn(
            quantity="ve_ms",
            en_td=en_td,
            values=(arr[:, idx] * sc) * (en_td * 1.0e-21),
            source="LoKI-B",
            file_sha256=sha256_hex,
            transport_definition=transport_definition,
            townsend_definition=townsend_definition,
            notes="Converted from RedMob via ve = RedMob*(E/N)*1e-21.",
        )

    if "DL_N_e24" not in columns and "D_iso_N_e24" in col_map:
        if dt_policy != "isotropic_D":
            raise ValueError(
                "LoKI-B table provides isotropic RedDiff only; pass dt_policy='isotropic_D' explicitly."
            )
        idx, sc = col_map["D_iso_N_e24"]
        d_vals = arr[:, idx] * sc
        for role in ("DL_N_e24", "DT_N_e24"):
            columns[role] = SwarmColumn(
                quantity=role,
                en_td=en_td,
                values=d_vals.copy(),
                source="LoKI-B",
                file_sha256=sha256_hex,
                transport_definition=transport_definition,
                townsend_definition=townsend_definition,
                notes="Isotropic RedDiff assigned via dt_policy='isotropic_D'.",
            )

    return ParsedSwarmDataset(
        format_name="lokib_swarm",
        file_sha256=sha256_hex,
        database="LoKI-B",
        columns=columns,
    )
