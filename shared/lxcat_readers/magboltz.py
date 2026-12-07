"""Reader for transcribed Magboltz swarm tables with explicit (+/- %) uncertainties (Audit A03 E1.1)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

from shared.lxcat import _match_column_role
from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    parse_float_token,
    read_text_and_sha256,
)

_VAL_PM_PCT_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eEdD][+-]?\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)\s*%?\s*$"
)


def _split_row(line: str, delim: str) -> List[str]:
    if delim == ",":
        return [c.strip() for c in line.split(",")]
    if delim == "\t":
        return [c.strip() for c in line.split("\t")]
    return [c.strip() for c in re.split(r"\s{2,}", line) if c.strip()]


def read_magboltz_table(
    source: Path | str,
    *,
    transport_definition: str = "bulk",
    townsend_definition: str = "pulsed_townsend",
) -> ParsedSwarmDataset:
    """
    Parse a transcribed Magboltz table supporting BOTH:
      - inline uncertainty tokens like `1.25e5 +/- 0.4%` or `1.25e5 ± 0.4%`
      - explicit paired uncertainty columns immediately following a value column (`err (%)` or `± (%)`)
    """
    text, sha256_hex = read_text_and_sha256(source)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 3:
        raise ValueError("Magboltz table input too short.")

    delim = "\t" if "\t" in lines[0] else ("," if "," in lines[0] else "  ")
    hdrs = _split_row(lines[0], delim)

    role_indices: Dict[str, Tuple[int, float, Optional[int]]] = {}
    i = 0
    while i < len(hdrs):
        matched = _match_column_role(hdrs[i])
        if matched is not None:
            role, scale = matched
            err_idx: Optional[int] = None
            if i + 1 < len(hdrs):
                nh = hdrs[i + 1].lower()
                if any(k in nh for k in ("err", "unc", "±", "+/-", "%")):
                    err_idx = i + 1
            role_indices[role] = (i, scale, err_idx)
        i += 1

    if "en_td" not in role_indices:
        raise ValueError("Magboltz table missing E/N (Td) column.")

    data_rows: List[List[str]] = []
    for ln in lines[1:]:
        toks = _split_row(ln, delim)
        if len(toks) >= len(hdrs):
            data_rows.append(toks)
    if len(data_rows) < 2:
        raise ValueError("Magboltz table contains fewer than 2 data rows.")

    en_idx, en_sc, _ = role_indices["en_td"]
    en_td = np.array([parse_float_token(r[en_idx]) * en_sc for r in data_rows], dtype=np.float64)

    columns: Dict[str, SwarmColumn] = {}
    for role, (cidx, scale, err_idx) in role_indices.items():
        if role == "en_td":
            continue
        vals = np.empty(len(data_rows), dtype=np.float64)
        rel_unc = np.full(len(data_rows), np.nan, dtype=np.float64)
        has_unc = False
        for k, row in enumerate(data_rows):
            cell = row[cidx]
            m = _VAL_PM_PCT_RE.match(cell)
            if m:
                vals[k] = parse_float_token(m.group(1)) * scale
                rel_unc[k] = parse_float_token(m.group(2)) * 0.01
                has_unc = True
            else:
                vals[k] = parse_float_token(cell) * scale
                if err_idx is not None:
                    etok = row[err_idx].replace("%", "").replace("±", "").replace("+/-", "").strip()
                    rel_unc[k] = parse_float_token(etok) * 0.01
                    has_unc = True
        if role == "mu_N_si":
            vals = vals * (en_td * 1.0e-21)
            role = "ve_ms"
        columns[role] = SwarmColumn(
            quantity=role,
            en_td=en_td,
            values=vals,
            uncertainty=rel_unc if has_unc else None,
            uncertainty_kind="relative" if has_unc else "none",
            source="Magboltz",
            file_sha256=sha256_hex,
            transport_definition=transport_definition,
            townsend_definition=townsend_definition,
        )

    return ParsedSwarmDataset(
        format_name="magboltz_table",
        file_sha256=sha256_hex,
        database="Magboltz",
        columns=columns,
    )
