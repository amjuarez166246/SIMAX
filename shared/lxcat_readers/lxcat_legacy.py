"""Reader for legacy LXCat multi-block swarm text exports (DATABASE/SPECIES/PROCESS/COLUMNS)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

from shared.lxcat import _normalize_unit, _split_quantity_and_unit
from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    parse_float_token,
    read_text_and_sha256,
    unit_scale_for_quantity,
)


def _classify_lxcat_block(process_line: str, col_header: str) -> Tuple[str, float, str, str]:
    """Map exact (PROCESS, column_header_with_unit) to (canonical_qty, scale, transport_def, townsend_def)."""
    qty_col, unit = _split_quantity_and_unit(col_header)
    if not unit:
        raise ValueError(f"LXCat block column header missing explicit unit: {col_header!r}")
    u_norm = _normalize_unit(unit)
    if u_norm in ("m3/s", "m^3/s", "cm3/s", "cm^3/s", "ev", "1/s", "s^-1"):
        raise ValueError(
            f"LXCat block '{process_line}' has non-swarm frequency/energy unit {unit!r} ({col_header!r})."
        )

    proc_l = process_line.lower()
    col_compact = qty_col.replace(" ", "")

    # Infer transport/townsend definition from explicit qualifiers in PROCESS or header
    tdef = "unspecified"
    if "bulk" in proc_l or "bulk" in qty_col or col_compact == "w":
        tdef = "bulk"
    elif "flux" in proc_l or "flux" in qty_col:
        tdef = "flux"

    twdef = "unspecified"
    if "pulsed" in proc_l or "pt" in re.findall(r"\bpt\b", proc_l):
        twdef = "pulsed_townsend"
    elif "steady" in proc_l or "sst" in re.findall(r"\bsst\b", proc_l):
        twdef = "steady_state_townsend"

    if col_compact in ("w", "ve", "v_e", "driftvelocity", "w_bulk", "w_flux") or (
        "drift velocity" in proc_l and "freq" not in proc_l
    ):
        return "ve_ms", unit_scale_for_quantity("ve_ms", unit), tdef, twdef

    if col_compact in ("mu*n", "mun", "n*mu", "mobility*n") or "mobility" in proc_l:
        return "mu_N_si", unit_scale_for_quantity("mu_N_si", unit), tdef, twdef

    if col_compact in ("alpha/n", "alpha_i/n") or (
        ("ionization coefficient" in proc_l or "ionisation coefficient" in proc_l)
        and "effective" not in proc_l
        and "freq" not in proc_l
    ):
        return "alpha_over_N_e21", unit_scale_for_quantity("alpha_over_N_e21", unit), tdef, twdef

    if col_compact in ("eta/n", "alpha_a/n") or (
        "attachment coefficient" in proc_l and "freq" not in proc_l
    ):
        return "eta_over_N_e21", unit_scale_for_quantity("eta_over_N_e21", unit), tdef, twdef

    if col_compact in ("alpha_eff/n", "(alpha-eta)/n") or "effective ionization" in proc_l:
        return "alpha_eff_over_N_e21", unit_scale_for_quantity("alpha_eff_over_N_e21", unit), tdef, twdef

    if col_compact in ("n*dl", "dl*n", "ndl", "dln", "n*d_l") or "longitudinal diffusion" in proc_l:
        return "DL_N_e24", unit_scale_for_quantity("DL_N_e24", unit), tdef, twdef

    if col_compact in ("n*dt", "dt*n", "ndt", "dtn", "n*d_t") or "transverse diffusion" in proc_l:
        return "DT_N_e24", unit_scale_for_quantity("DT_N_e24", unit), tdef, twdef

    raise ValueError(
        f"Unrecognized LXCat legacy block: PROCESS={process_line!r}, column={col_header!r}"
    )


def read_lxcat_swarm_legacy(source: Path | str) -> ParsedSwarmDataset:
    """Parse legacy LXCat multi-block swarm text file preserving each block's own E/N grid."""
    text, sha256_hex = read_text_and_sha256(source)
    lines = text.splitlines()

    database = ""
    species_global = ""
    download_date = ""
    columns: Dict[str, SwarmColumn] = {}

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i].strip()
        if ln.upper().startswith("DATABASE:"):
            database = ln.split(":", 1)[1].strip()
            i += 1
            continue
        if ln.upper().startswith("UPDATED:") or ln.upper().startswith("RETRIEVED:"):
            download_date = ln.split(":", 1)[1].strip()
            i += 1
            continue

        if ln.upper().startswith("SPECIES:"):
            blk_species = ln.split(":", 1)[1].strip()
            if not species_global:
                species_global = blk_species
            blk_process = ""
            blk_columns_hdr = ""
            blk_updated = download_date
            blk_comment = ""
            i += 1
            while i < n:
                s = lines[i].strip()
                if s.startswith("-----"):
                    break
                if s.upper().startswith("PROCESS:"):
                    blk_process = s.split(":", 1)[1].strip()
                elif s.upper().startswith("COLUMNS:"):
                    blk_columns_hdr = s.split(":", 1)[1].strip()
                elif s.upper().startswith("UPDATED:"):
                    blk_updated = s.split(":", 1)[1].strip()
                elif s.upper().startswith("COMMENT:"):
                    blk_comment = s.split(":", 1)[1].strip()
                elif s.upper().startswith("SPECIES:"):
                    break
                i += 1

            if i >= n or not lines[i].strip().startswith("-----"):
                continue

            # Parse column header split by '|'
            col_parts = [p.strip() for p in blk_columns_hdr.split("|") if p.strip()]
            if len(col_parts) < 2:
                raise ValueError(f"LXCat block missing 'E/N | Quantity' COLUMNS header: {blk_columns_hdr!r}")
            en_qty, en_unit = _split_quantity_and_unit(col_parts[0])
            en_scale = unit_scale_for_quantity("en_td", en_unit)
            canon_qty, val_scale, tdef, twdef = _classify_lxcat_block(blk_process, col_parts[1])

            # Read data lines until closing '-----'
            i += 1
            en_vals: List[float] = []
            y_vals: List[float] = []
            while i < n and not lines[i].strip().startswith("-----"):
                row = lines[i].strip()
                if row and not row.startswith("#"):
                    toks = re.split(r"[\t,; ]+", row)
                    if len(toks) >= 2:
                        en_vals.append(parse_float_token(toks[0]) * en_scale)
                        y_vals.append(parse_float_token(toks[1]))
                i += 1
            i += 1  # consume closing dashes

            if len(en_vals) < 2:
                raise ValueError(f"LXCat block '{blk_process}' has fewer than 2 data rows.")

            en_arr = np.asarray(en_vals, dtype=np.float64)
            y_arr = np.asarray(y_vals, dtype=np.float64) * val_scale
            if canon_qty == "mu_N_si":
                y_arr = y_arr * (en_arr * 1.0e-21)
                canon_qty = "ve_ms"

            columns[canon_qty] = SwarmColumn(
                quantity=canon_qty,
                en_td=en_arr,
                values=y_arr,
                source=f"LXCat/{database}" if database else "LXCat",
                download_date=blk_updated,
                file_sha256=sha256_hex,
                transport_definition=tdef,
                townsend_definition=twdef,
                notes=blk_comment,
            )
            continue
        i += 1

    if not columns:
        raise ValueError("No valid LXCat legacy swarm blocks found in input.")

    return ParsedSwarmDataset(
        format_name="lxcat_legacy",
        file_sha256=sha256_hex,
        database=database,
        species=species_global,
        columns=columns,
    )
