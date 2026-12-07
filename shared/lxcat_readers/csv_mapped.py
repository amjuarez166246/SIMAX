"""Reader for arbitrary CSV files paired with an explicit YAML or JSON column mapping (Audit A03 E1.1)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict
import numpy as np

from shared.lxcat_readers.common import (
    ParsedSwarmDataset,
    SwarmColumn,
    parse_float_token,
    read_text_and_sha256,
    unit_scale_for_quantity,
)


def _load_mapping_file(map_source: Path | str | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(map_source, dict):
        return map_source
    text, _ = read_text_and_sha256(map_source)
    # Try JSON first (valid YAML subset)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Try PyYAML if available
    try:
        import yaml  # type: ignore
        obj = yaml.safe_load(text)
        if isinstance(obj, dict):
            return obj
    except ImportError:
        pass
    # Minimal stdlib fallback parser for clean 2-level key: value YAML maps
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_ln in text.splitlines():
        ln = raw_ln.split("#", 1)[0].rstrip()
        if not ln.strip():
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        k, sep, v = ln.strip().partition(":")
        if not sep:
            continue
        k = k.strip().strip("'\"")
        v = v.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if v == "":
            child: Dict[str, Any] = {}
            parent[k] = child
            stack.append((indent, child))
        else:
            v_clean = v.strip("'\"")
            if v_clean.isdigit():
                parent[k] = int(v_clean)
            else:
                parent[k] = v_clean
    return root


def read_csv_with_map(
    source: Path | str,
    map_file: Path | str | Dict[str, Any],
) -> ParsedSwarmDataset:
    """Parse a CSV swarm file using an explicit YAML/JSON mapping file (column -> quantity, unit, definition)."""
    text, sha256_hex = read_text_and_sha256(source)
    cfg = _load_mapping_file(map_file)
    col_specs = cfg.get("columns")
    if not isinstance(col_specs, dict) or not col_specs:
        raise ValueError("Mapping file must define a non-empty 'columns' dictionary.")

    delimiter = str(cfg.get("delimiter", ","))
    skip_rows = int(cfg.get("skip_rows", 0))
    lines = text.splitlines()[skip_rows:]
    lines = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]

    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")
    field_lookup = {fn.strip(): fn for fn in reader.fieldnames}
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError("CSV file has fewer than 2 data rows.")

    # Locate mandatory E/N column
    en_col_name = None
    en_scale = 1.0
    for cname, spec in col_specs.items():
        if spec.get("quantity") == "en_td":
            en_col_name = cname
            en_scale = unit_scale_for_quantity("en_td", str(spec.get("unit", "Td")))
            break
    if en_col_name is None or en_col_name not in field_lookup:
        raise ValueError("Mapping must specify an 'en_td' column present in the CSV header.")

    en_key = field_lookup[en_col_name]
    en_td = np.array([parse_float_token(r[en_key]) * en_scale for r in rows], dtype=np.float64)

    default_source = str(cfg.get("source", "CSV"))
    default_doi = str(cfg.get("doi", ""))
    default_date = str(cfg.get("download_date", ""))

    columns: Dict[str, SwarmColumn] = {}
    for cname, spec in col_specs.items():
        qty = str(spec.get("quantity", "")).strip()
        if qty == "en_td":
            continue
        if cname not in field_lookup:
            raise ValueError(f"Mapped column {cname!r} not found in CSV headers {list(field_lookup.keys())}.")
        unit = str(spec.get("unit", "")).strip()
        if not unit:
            raise ValueError(f"Mapped column {cname!r} is missing explicit 'unit'.")
        scale = unit_scale_for_quantity(qty, unit)
        raw_vals = np.array([parse_float_token(r[field_lookup[cname]]) for r in rows], dtype=np.float64) * scale
        if qty == "mu_N_si":
            raw_vals = raw_vals * (en_td * 1.0e-21)
            qty = "ve_ms"

        unc_arr = None
        unc_kind = "none"
        unc_col = spec.get("uncertainty_column")
        if unc_col:
            if unc_col not in field_lookup:
                raise ValueError(f"Mapped uncertainty_column {unc_col!r} not found in CSV headers.")
            unc_kind = str(spec.get("uncertainty_kind", "relative"))
            u_vals = np.array([parse_float_token(r[field_lookup[unc_col]]) for r in rows], dtype=np.float64)
            if str(spec.get("uncertainty_unit", "")).strip() == "%":
                u_vals = u_vals * 0.01
            elif unc_kind == "absolute":
                u_vals = u_vals * scale
            unc_arr = u_vals

        columns[qty] = SwarmColumn(
            quantity=qty,
            en_td=en_td,
            values=raw_vals,
            uncertainty=unc_arr,
            uncertainty_kind=unc_kind if unc_kind in ("none", "relative", "absolute") else "none",
            source=str(spec.get("source", default_source)),
            doi=str(spec.get("doi", default_doi)),
            download_date=str(spec.get("download_date", default_date)),
            file_sha256=sha256_hex,
            transport_definition=str(spec.get("transport_definition", cfg.get("transport_definition", "unspecified"))),
            townsend_definition=str(spec.get("townsend_definition", cfg.get("townsend_definition", "unspecified"))),
            notes=str(spec.get("notes", "")),
        )

    return ParsedSwarmDataset(
        format_name="csv_mapped",
        file_sha256=sha256_hex,
        database=default_source,
        species=str(cfg.get("species", "")),
        columns=columns,
    )
