"""
LXCat / BOLSIG+ / Magboltz gas swarm table schema, parser, provenance tracker,
and validator (v1) for SIMAV_AXISIMETRICO (ICF-UNAM).

Important physics scope note:
  - LXCat (www.lxcat.net) distributes electron-neutral collision cross sections
    (e.g. Biagi/Magboltz, Phelps, Morgan, IST-Lisbon, Hayashi, Itikawa) and
    Boltzmann-solver outputs (BOLSIG+, Magboltz, LoKI-B) providing electron swarm
    parameters vs. E/N [Td]: alpha/N, eta/N, v_e, N*D_{L,e}, N*D_{T,e}.
  - LXCat electron databases do NOT provide ion reduced mobilities (K_{0,p},
    K_{0,nu}, K_{0,ns}) or negative-ion detachment/stabilization coefficients
    (delta/N, sigma/N); those must be supplied from ion swarm compilations
    (e.g. Viehland & Mason, Ellis et al., or ICF-UNAM pulsed-Townsend data) and
    cited separately in `GasProvenance`.
  - Bulk vs. Flux transport parameters (W_bulk vs W_flux, D_bulk vs D_flux) and
    Pulsed-Townsend (PT) vs. Steady-State Townsend (SST) ionization coefficients
    are explicitly tracked so users never mix definitions silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np

from shared.swarm_presets import GAS_SWARM_TABLES, GasSwarmTable

SCHEMA_VERSION = "1.0"

VerificationStatus = Literal[
    "unverified",
    "verified_lxcat",
    "verified_literature",
    "experimental_icf_unam",
]
TransportDefinition = Literal["flux", "bulk", "mixed", "unspecified"]
TownsendDefinition = Literal["pulsed_townsend", "steady_state_townsend", "unspecified"]


@dataclass
class GasProvenance:
    """Scientific provenance metadata for a tabulated gas or gas-mixture swarm dataset."""

    verification_status: VerificationStatus = "unverified"
    source_database: str = "unverified"
    cross_section_set: str = ""
    boltzmann_solver: str = ""
    transport_definition: TransportDefinition = "unspecified"
    townsend_definition: TownsendDefinition = "unspecified"
    citation_doi: str = ""
    lxcat_download_date: str = ""
    temperature_k: float = 293.15
    ion_mobility_source: str = ""
    detachment_stabilization_source: str = ""
    gas_mixture: List[Dict[str, Any]] = field(default_factory=list)
    raw_file_sha256: str = ""
    notes: str = ""

    def source_label(self) -> str:
        """Compact provenance label stored on GasSwarmTable.source."""
        if self.verification_status == "unverified":
            return "unverified"
        parts = [self.verification_status]
        if self.source_database and self.source_database != "unverified":
            parts.append(self.source_database)
        if self.transport_definition != "unspecified":
            parts.append(f"transport={self.transport_definition}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GasProvenance":
        allowed = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


# Registry mapping gas table name -> GasProvenance (for both built-in and imported tables)
GAS_TABLE_PROVENANCE: Dict[str, GasProvenance] = {
    name: GasProvenance(
        verification_status="unverified",
        source_database=tbl.source,
        notes="Built-in placeholder table pending group LXCat/literature source selection (Audit M9).",
    )
    for name, tbl in GAS_SWARM_TABLES.items()
}


def validate_gas_table(
    table: GasSwarmTable,
    provenance: Optional[GasProvenance] = None,
) -> List[str]:
    """
    Validate numerical integrity and scientific metadata of a GasSwarmTable.

    Raises ValueError on hard errors (non-monotonic E/N, negative rates, NaN/Inf,
    invalid mixture sum, or 'verified_lxcat' missing mandatory citation metadata).
    Returns a list of non-fatal advisory warning strings.
    """
    en = np.asarray(table.en_td, dtype=np.float64)
    if en.ndim != 1 or en.size < 3:
        raise ValueError(f"Gas table '{table.name}': en_td must be a 1D array with >= 3 points.")
    if not np.all(np.isfinite(en)) or np.any(en <= 0.0):
        raise ValueError(f"Gas table '{table.name}': en_td must contain strictly positive finite values.")
    if np.any(np.diff(en) <= 0.0):
        raise ValueError(f"Gas table '{table.name}': en_td must be strictly increasing.")

    n_pts = en.size
    arrays = {
        "alpha_over_N_e21": np.asarray(table.alpha_over_N_e21, dtype=np.float64),
        "eta_over_N_e21": np.asarray(table.eta_over_N_e21, dtype=np.float64),
        "ve_ms": np.asarray(table.ve_ms, dtype=np.float64),
        "DL_N_e24": np.asarray(table.DL_N_e24, dtype=np.float64),
        "DT_N_e24": np.asarray(table.DT_N_e24, dtype=np.float64),
    }
    for k, arr in arrays.items():
        if arr.ndim != 1 or arr.size != n_pts:
            raise ValueError(f"Gas table '{table.name}': {k} length ({arr.size}) != len(en_td) ({n_pts}).")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Gas table '{table.name}': {k} contains non-finite values.")
        if k == "ve_ms":
            if np.any(arr <= 0.0):
                raise ValueError(f"Gas table '{table.name}': ve_ms must be strictly positive.")
        else:
            if np.any(arr < 0.0):
                raise ValueError(f"Gas table '{table.name}': {k} must be non-negative.")

    for k_name in ("K0_p_cm2Vs", "K0_nu_cm2Vs", "K0_ns_cm2Vs"):
        kv = float(getattr(table, k_name))
        if not np.isfinite(kv) or kv <= 0.0:
            raise ValueError(f"Gas table '{table.name}': {k_name} must be positive and finite, got {kv}.")

    if not (table.en_min <= table.default_en_td <= table.en_max):
        raise ValueError(
            f"Gas table '{table.name}': default_en_td={table.default_en_td} lies outside "
            f"[{table.en_min}, {table.en_max}] Td."
        )

    advisories: List[str] = []
    if np.any((arrays["DL_N_e24"] > 0.0) & (arrays["DT_N_e24"] <= 0.0)):
        advisories.append("DT_N_e24 is zero at some E/N points where DL_N_e24 > 0.")

    if provenance is not None:
        if provenance.temperature_k <= 0.0:
            raise ValueError(f"Gas table '{table.name}': temperature_k must be positive.")
        if provenance.verification_status not in (
            "unverified", "verified_lxcat", "verified_literature", "experimental_icf_unam"
        ):
            raise ValueError(f"Invalid verification_status: {provenance.verification_status!r}")
        if provenance.transport_definition not in ("flux", "bulk", "mixed", "unspecified"):
            raise ValueError(f"Invalid transport_definition: {provenance.transport_definition!r}")
        if provenance.townsend_definition not in (
            "pulsed_townsend", "steady_state_townsend", "unspecified"
        ):
            raise ValueError(f"Invalid townsend_definition: {provenance.townsend_definition!r}")

        if provenance.gas_mixture:
            frac_sum = 0.0
            for item in provenance.gas_mixture:
                sp = str(item.get("species", "")).strip()
                fr = float(item.get("fraction", -1.0))
                if not sp or fr <= 0.0 or fr > 1.0:
                    raise ValueError(f"Invalid gas_mixture entry in '{table.name}': {item}")
                frac_sum += fr
            if abs(frac_sum - 1.0) > 1.0e-4:
                raise ValueError(
                    f"Gas table '{table.name}': gas_mixture mole fractions sum to {frac_sum:.6f} != 1.0."
                )

        if provenance.verification_status == "verified_lxcat":
            missing = []
            if not provenance.cross_section_set.strip():
                missing.append("cross_section_set")
            if not provenance.boltzmann_solver.strip():
                missing.append("boltzmann_solver")
            if not provenance.lxcat_download_date.strip():
                missing.append("lxcat_download_date")
            if provenance.transport_definition == "unspecified":
                missing.append("transport_definition ('flux' or 'bulk')")
            if missing:
                raise ValueError(
                    f"Gas table '{table.name}' marked 'verified_lxcat' is missing required provenance: "
                    + ", ".join(missing)
                )

        if provenance.verification_status == "unverified":
            advisories.append("Table verification_status is 'unverified'.")
        if provenance.transport_definition == "unspecified":
            advisories.append("transport_definition ('flux' vs 'bulk') is unspecified.")
        if not provenance.ion_mobility_source.strip():
            advisories.append("ion_mobility_source is not documented (LXCat covers electrons only).")

    return advisories


def check_table_model_consistency(table_name: str, reaction_mode: str) -> Optional[str]:
    """Return an advisory string if table transport/Townsend definitions may clash with solver mode."""
    prov = GAS_TABLE_PROVENANCE.get(table_name)
    if prov is None:
        return None
    if prov.transport_definition == "bulk" and reaction_mode == "flux_coupled_2007":
        return (
            f"Gas table '{table_name}' declares bulk transport coefficients while "
            "reaction_mode='flux_coupled_2007' uses flux-coupled continuity terms; verify consistency "
            "or use flux transport coefficients for high-growth/high-attachment E/N."
        )
    if prov.townsend_definition == "steady_state_townsend":
        return (
            f"Gas table '{table_name}' declares steady-state Townsend (SST) ionization/attachment "
            "coefficients; for pulsed-Townsend (PT) transients at high D_L, verify PT-vs-SST conversion."
        )
    return None


def _match_column_role(header: str) -> Optional[Tuple[str, float]]:
    """
    Map a BOLSIG+ / Magboltz / CSV column header to (canonical_key, scale_to_internal_units).
    Internal table units:
      - en_td:            Td
      - alpha_over_N_e21: 1e-21 m^2
      - eta_over_N_e21:   1e-21 m^2
      - ve_ms:            m/s
      - DL_N_e24:         1e24 m^-1 s^-1
      - DT_N_e24:         1e24 m^-1 s^-1
    """
    h = header.strip().lower()
    h_compact = re.sub(r"[\s_\-\(\)\[\]]+", "", h)

    if "e/n" in h or h_compact in ("entd", "en", "reducedfield"):
        return "en_td", 1.0

    if "alpha" in h or "ionization" in h or "ionisation" in h:
        if "1e-21" in h or "e-21" in h or "10^-21" in h or "e21" in h_compact:
            return "alpha_over_N_e21", 1.0
        if "cm2" in h_compact or "cm^2" in h:
            return "alpha_over_N_e21", 1.0e17  # 1 cm^2 = 1e-4 m^2 = 1e17 * 1e-21 m^2
        return "alpha_over_N_e21", 1.0e21  # default SI m^2 -> 1e-21 m^2

    if "eta" in h or "attach" in h:
        if "1e-21" in h or "e-21" in h or "10^-21" in h or "e21" in h_compact:
            return "eta_over_N_e21", 1.0
        if "cm2" in h_compact or "cm^2" in h:
            return "eta_over_N_e21", 1.0e17
        return "eta_over_N_e21", 1.0e21

    if "drift" in h or h_compact in ("ve", "vems", "w", "wms", "vecms", "wcms", "velocity"):
        if "cm/s" in h or "cms" in h_compact:
            return "ve_ms", 1.0e-2
        return "ve_ms", 1.0

    if ("dl" in h_compact or "longitudinal" in h) and ("n" in h_compact or "diff" in h):
        if "1e24" in h or "e24" in h_compact or "10^24" in h:
            return "DL_N_e24", 1.0
        return "DL_N_e24", 1.0e-24  # default SI 1/(m*s) -> 1e24 m^-1 s^-1

    if ("dt" in h_compact or "transverse" in h) and ("n" in h_compact or "diff" in h):
        if "1e24" in h or "e24" in h_compact or "10^24" in h:
            return "DT_N_e24", 1.0
        return "DT_N_e24", 1.0e-24

    return None


def parse_bolsig_swarm_table(
    source: Path | str,
    *,
    gas_name: str,
    description: str = "",
    K0_p_cm2Vs: float,
    K0_nu_cm2Vs: Optional[float] = None,
    K0_ns_cm2Vs: Optional[float] = None,
    default_en_td: Optional[float] = None,
    provenance: Optional[GasProvenance] = None,
    delimiter: Optional[str] = None,
) -> Tuple[GasSwarmTable, GasProvenance]:
    """
    Parse a tabular BOLSIG+ / Magboltz / LXCat swarm export (CSV, TSV, or whitespace-delimited
    with header row) into a validated (GasSwarmTable, GasProvenance) pair.

    Missing eta/N columns default to zeros (appropriate for non-attaching gases like N2, Ar).
    If only one of N*D_L or N*D_T is present, the missing one defaults to the other (with an
    advisory note recorded in provenance).
    """
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
    else:
        text = str(source)
        raw_bytes = text.encode("utf-8")

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty BOLSIG+/LXCat swarm table input.")

    # Locate the last header line preceding numeric data rows
    header_line: Optional[str] = None
    data_lines: List[str] = []
    num_row_re = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?(?:[\s,;]+|$)")

    for ln in lines:
        if ln.startswith("#") or ln.startswith("%") or ln.startswith("!"):
            cleaned = ln.lstrip("#%! ").strip()
            if "e/n" in cleaned.lower():
                header_line = cleaned
            continue
        if num_row_re.match(ln) and header_line is not None:
            data_lines.append(ln)
        elif not data_lines:
            # Candidate header line
            if "e/n" in ln.lower() or "drift" in ln.lower() or "alpha" in ln.lower():
                header_line = ln

    if header_line is None or len(data_lines) < 3:
        raise ValueError(
            "Could not locate column header containing 'E/N' followed by >= 3 numeric data rows."
        )

    def _split_row(row: str) -> List[str]:
        if delimiter is not None:
            return [c.strip() for c in row.split(delimiter) if c.strip()]
        if "\t" in row:
            return [c.strip() for c in row.split("\t") if c.strip()]
        if "," in row:
            return [c.strip() for c in row.split(",") if c.strip()]
        if ";" in row:
            return [c.strip() for c in row.split(";") if c.strip()]
        return re.split(r"\s{2,}", row.strip()) if len(re.split(r"\s{2,}", row.strip())) >= 3 else row.split()

    headers = _split_row(header_line)
    col_map: Dict[str, Tuple[int, float]] = {}
    for idx, h in enumerate(headers):
        matched = _match_column_role(h)
        if matched is not None and matched[0] not in col_map:
            col_map[matched[0]] = (idx, matched[1])

    for req in ("en_td", "alpha_over_N_e21", "ve_ms"):
        if req not in col_map:
            raise ValueError(
                f"Required column '{req}' not recognized in header {headers!r}. "
                "Expected headers like 'E/N (Td)', 'alpha/N (m^2)', 'eta/N (m^2)', "
                "'ve (m/s)', 'N*DL (1/(m*s))', 'N*DT (1/(m*s))'."
            )

    rows_num: List[List[float]] = []
    for ln in data_lines:
        parts = re.split(r"[\s,;]+", ln.replace("D", "E").replace("d", "e").strip())
        if len(parts) < len(headers):
            continue
        try:
            rows_num.append([float(x) for x in parts[: len(headers)]])
        except ValueError:
            continue

    if len(rows_num) < 3:
        raise ValueError(f"Parsed fewer than 3 valid numeric rows ({len(rows_num)}).")

    mat = np.asarray(rows_num, dtype=np.float64)
    order = np.argsort(mat[:, col_map["en_td"][0]])
    mat = mat[order]

    def _extract(key: str, default_arr: Optional[np.ndarray] = None) -> np.ndarray:
        if key in col_map:
            cidx, scale = col_map[key]
            return mat[:, cidx] * scale
        if default_arr is not None:
            return default_arr.copy()
        return np.zeros(mat.shape[0], dtype=np.float64)

    en_td = _extract("en_td")
    alpha_e21 = _extract("alpha_over_N_e21")
    eta_e21 = _extract("eta_over_N_e21")
    ve_ms = _extract("ve_ms")
    dl_e24 = _extract("DL_N_e24")
    dt_e24 = _extract("DT_N_e24", default_arr=dl_e24 if "DL_N_e24" in col_map else None)
    if "DL_N_e24" not in col_map and "DT_N_e24" in col_map:
        dl_e24 = dt_e24.copy()

    k0_nu = float(K0_p_cm2Vs if K0_nu_cm2Vs is None else K0_nu_cm2Vs)
    k0_ns = float(k0_nu if K0_ns_cm2Vs is None else K0_ns_cm2Vs)
    def_en = float(default_en_td if default_en_td is not None else en_td[len(en_td) // 2])

    prov = provenance if provenance is not None else GasProvenance()
    prov.raw_file_sha256 = sha256_hex

    table = GasSwarmTable(
        name=gas_name,
        description=description or f"{gas_name} swarm table ({prov.source_label()})",
        en_td=en_td,
        alpha_over_N_e21=alpha_e21,
        eta_over_N_e21=eta_e21,
        ve_ms=ve_ms,
        DL_N_e24=dl_e24,
        DT_N_e24=dt_e24,
        K0_p_cm2Vs=float(K0_p_cm2Vs),
        K0_nu_cm2Vs=k0_nu,
        K0_ns_cm2Vs=k0_ns,
        default_en_td=def_en,
        source=prov.source_label(),
    )
    validate_gas_table(table, prov)
    return table, prov


def save_gas_table_json(
    path: Path | str,
    table: GasSwarmTable,
    provenance: GasProvenance,
) -> None:
    """Serialize a validated (GasSwarmTable, GasProvenance) pair to SIMAV JSON gas-pack format."""
    validate_gas_table(table, provenance)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": table.name,
        "description": table.description,
        "default_en_td": float(table.default_en_td),
        "provenance": provenance.to_dict(),
        "ion_mobilities_cm2Vs": {
            "K0_p": float(table.K0_p_cm2Vs),
            "K0_nu": float(table.K0_nu_cm2Vs),
            "K0_ns": float(table.K0_ns_cm2Vs),
        },
        "units": {
            "en_td": "Td (1e-21 V*m^2)",
            "alpha_over_N_e21": "1e-21 m^2",
            "eta_over_N_e21": "1e-21 m^2",
            "ve_ms": "m/s",
            "DL_N_e24": "1e24 m^-1 s^-1",
            "DT_N_e24": "1e24 m^-1 s^-1",
        },
        "table": {
            "en_td": [float(x) for x in table.en_td],
            "alpha_over_N_e21": [float(x) for x in table.alpha_over_N_e21],
            "eta_over_N_e21": [float(x) for x in table.eta_over_N_e21],
            "ve_ms": [float(x) for x in table.ve_ms],
            "DL_N_e24": [float(x) for x in table.DL_N_e24],
            "DT_N_e24": [float(x) for x in table.DT_N_e24],
        },
    }
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_gas_table_json(path: Path | str) -> Tuple[GasSwarmTable, GasProvenance]:
    """Load and validate a SIMAV JSON gas-pack file."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    ver = str(data.get("schema_version", ""))
    if not ver.startswith("1."):
        raise ValueError(f"Unsupported gas table schema_version={ver!r} in {p} (expected '1.x').")

    prov = GasProvenance.from_dict(data.get("provenance", {}))
    ions = data["ion_mobilities_cm2Vs"]
    tbl_data = data["table"]
    table = GasSwarmTable(
        name=str(data["name"]),
        description=str(data.get("description", "")),
        en_td=np.asarray(tbl_data["en_td"], dtype=np.float64),
        alpha_over_N_e21=np.asarray(tbl_data["alpha_over_N_e21"], dtype=np.float64),
        eta_over_N_e21=np.asarray(tbl_data["eta_over_N_e21"], dtype=np.float64),
        ve_ms=np.asarray(tbl_data["ve_ms"], dtype=np.float64),
        DL_N_e24=np.asarray(tbl_data["DL_N_e24"], dtype=np.float64),
        DT_N_e24=np.asarray(tbl_data["DT_N_e24"], dtype=np.float64),
        K0_p_cm2Vs=float(ions["K0_p"]),
        K0_nu_cm2Vs=float(ions["K0_nu"]),
        K0_ns_cm2Vs=float(ions["K0_ns"]),
        default_en_td=float(data["default_en_td"]),
        source=prov.source_label(),
    )
    validate_gas_table(table, prov)
    return table, prov


def register_gas_table(
    table: GasSwarmTable,
    provenance: Optional[GasProvenance] = None,
    *,
    overwrite: bool = False,
) -> GasSwarmTable:
    """Validate and register a GasSwarmTable in the active SIMAV_AXISIMETRICO registry."""
    prov = provenance if provenance is not None else GasProvenance(source_database=table.source)
    validate_gas_table(table, prov)
    if table.name in GAS_SWARM_TABLES and not overwrite:
        raise ValueError(
            f"Gas table '{table.name}' already exists in registry. Pass overwrite=True to replace it."
        )
    table.source = prov.source_label()
    GAS_SWARM_TABLES[table.name] = table
    GAS_TABLE_PROVENANCE[table.name] = prov
    return table


def load_gas_directory(directory: Path | str, *, overwrite: bool = False) -> List[str]:
    """Load and register all non-template *.json gas tables in a folder."""
    dp = Path(directory)
    if not dp.exists():
        return []
    loaded: List[str] = []
    for fp in sorted(dp.glob("*.json")):
        if fp.name.upper().startswith("TEMPLATE_"):
            continue
        tbl, prov = load_gas_table_json(fp)
        register_gas_table(tbl, prov, overwrite=overwrite)
        loaded.append(tbl.name)
    return loaded
