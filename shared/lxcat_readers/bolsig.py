"""Reader for multi-block BOLSIG+ swarm output files (Audit A03 E1.1)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np

from shared.lxcat import _match_column_role
from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    parse_float_token,
    read_text_and_sha256,
)


def _split_bolsig_header(line: str) -> List[str]:
    if "\t" in line:
        return [c.strip() for c in line.split("\t") if c.strip()]
    if "," in line:
        return [c.strip() for c in line.split(",") if c.strip()]
    if re.search(r" {2,}", line):
        return [c.strip() for c in re.split(r" {2,}", line) if c.strip()]
    return [c.strip() for c in line.split() if c.strip()]


def _extract_bolsig_blocks(lines: List[str]) -> List[Tuple[str, List[str], List[List[float]]]]:
    """Detect all tabular run blocks in a BOLSIG+ text output."""
    blocks: List[Tuple[str, List[str], List[List[float]]]] = []
    i = 0
    n = len(lines)
    current_label = "Run 0"
    while i < n:
        ln = lines[i].strip()
        if re.match(r"^(run|block)\s*#?\s*\d+", ln, re.I):
            current_label = ln
            i += 1
            continue
        hdrs = _split_bolsig_header(ln)
        if len(hdrs) >= 2 and _match_column_role(hdrs[0]) == ("en_td", 1.0):
            # Collect numeric data rows immediately following this header
            rows: List[List[float]] = []
            j = i + 1
            while j < n:
                s = lines[j].strip()
                if not s or s.startswith("#") or s.startswith("----"):
                    if rows:
                        break
                    j += 1
                    continue
                if re.match(r"^(run|block)\s*#?\s*\d+", s, re.I):
                    break
                toks = re.split(r"[\t,; ]+", s)
                if len(toks) < len(hdrs):
                    if rows:
                        break
                    j += 1
                    continue
                try:
                    vals = [parse_float_token(toks[k]) for k in range(len(hdrs))]
                    rows.append(vals)
                except ValueError:
                    if rows:
                        break
                j += 1
            if len(rows) >= 2:
                blocks.append((current_label, hdrs, rows))
                i = j
                continue
        i += 1
    return blocks


def read_bolsig_output(
    source: Path | str,
    *,
    run_block: int = 0,
    dt_policy: Optional[Literal["copy_DL", "isotropic_D", "missing"]] = None,
    transport_definition: str = "flux",
    townsend_definition: str = "pulsed_townsend",
) -> ParsedSwarmDataset:
    """Parse a single or multi-run BOLSIG+ output selecting `run_block` (0-indexed)."""
    text, sha256_hex = read_text_and_sha256(source)
    blocks = _extract_bolsig_blocks(text.splitlines())
    if not blocks:
        raise ValueError("No valid BOLSIG+ swarm table blocks found.")
    if run_block < 0 or run_block >= len(blocks):
        raise ValueError(f"Requested run_block={run_block} out of range (found {len(blocks)} blocks).")

    label, hdrs, rows = blocks[run_block]
    arr = np.asarray(rows, dtype=np.float64)

    col_map: Dict[str, Tuple[int, float]] = {}
    for idx, h in enumerate(hdrs):
        matched = _match_column_role(h)
        if matched is None:
            continue
        role, scale = matched
        if role in col_map:
            raise ValueError(f"Ambiguous duplicate BOLSIG+ column for role '{role}': {h!r}")
        col_map[role] = (idx, scale)

    if "en_td" not in col_map:
        raise ValueError("BOLSIG+ block missing E/N (Td) column.")
    en_idx, en_scale = col_map["en_td"]
    en_td = arr[:, en_idx] * en_scale

    columns: Dict[str, SwarmColumn] = {}
    for role in ("alpha_over_N_e21", "eta_over_N_e21", "ve_ms", "DL_N_e24", "DT_N_e24"):
        if role in col_map:
            idx, sc = col_map[role]
            columns[role] = SwarmColumn(
                quantity=role,
                en_td=en_td,
                values=arr[:, idx] * sc,
                source=f"BOLSIG+ ({label})",
                file_sha256=sha256_hex,
                transport_definition=transport_definition,
                townsend_definition=townsend_definition,
            )

    if "ve_ms" not in columns and "mu_N_si" in col_map:
        idx, sc = col_map["mu_N_si"]
        ve_vals = (arr[:, idx] * sc) * (en_td * 1.0e-21)
        columns["ve_ms"] = SwarmColumn(
            quantity="ve_ms",
            en_td=en_td,
            values=ve_vals,
            source=f"BOLSIG+ ({label})",
            file_sha256=sha256_hex,
            transport_definition=transport_definition,
            townsend_definition=townsend_definition,
            notes="Converted from Mobility*N via ve = muN*(E/N)*1e-21.",
        )

    if "DL_N_e24" not in columns and "D_iso_N_e24" in col_map:
        if dt_policy != "isotropic_D":
            raise ValueError(
                "BOLSIG+ block only supplies isotropic 'Diffusion coefficient *N'; "
                "pass dt_policy='isotropic_D' explicitly to assign DL = DT = D_iso."
            )
        idx, sc = col_map["D_iso_N_e24"]
        d_vals = arr[:, idx] * sc
        for role in ("DL_N_e24", "DT_N_e24"):
            columns[role] = SwarmColumn(
                quantity=role,
                en_td=en_td,
                values=d_vals.copy(),
                source=f"BOLSIG+ ({label})",
                file_sha256=sha256_hex,
                transport_definition=transport_definition,
                townsend_definition=townsend_definition,
                notes="Isotropic diffusion assigned via dt_policy='isotropic_D'.",
            )
    elif "DL_N_e24" in columns and "DT_N_e24" not in columns:
        if dt_policy == "copy_DL":
            columns["DT_N_e24"] = SwarmColumn(
                quantity="DT_N_e24",
                en_td=en_td,
                values=columns["DL_N_e24"].values.copy(),
                source=f"BOLSIG+ ({label})",
                file_sha256=sha256_hex,
                transport_definition=transport_definition,
                townsend_definition=townsend_definition,
                notes="Copied from DL_N via dt_policy='copy_DL'.",
            )

    return ParsedSwarmDataset(
        format_name="bolsig_output",
        file_sha256=sha256_hex,
        database="BOLSIG+",
        columns=columns,
        metadata={"run_block": run_block, "total_blocks": len(blocks), "block_label": label},
    )
