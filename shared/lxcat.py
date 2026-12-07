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

SCHEMA_VERSION = "2.0"

VerificationStatus = Literal[
    "unverified",
    "verified_lxcat",
    "verified_literature",
    "experimental_icf_unam",
]
TransportDefinition = Literal["flux", "bulk", "mixed", "unspecified"]
TownsendDefinition = Literal["pulsed_townsend", "steady_state_townsend", "unspecified"]


@dataclass
class ColumnProvenance:
    """Per-column scientific provenance and uncertainty metadata for gas-pack v2 (Audit A03 E1.1)."""

    source: str = ""
    doi: str = ""
    download_date: str = ""
    file_sha256: str = ""
    transport_definition: TransportDefinition = "unspecified"
    townsend_definition: TownsendDefinition = "unspecified"
    uncertainty_kind: Literal["none", "relative", "absolute"] = "none"
    uncertainty_values: Optional[List[float]] = None
    en_range_td: Optional[List[float]] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColumnProvenance":
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in allowed})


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
    mixture_electron_source: str = ""
    ion_species: List[str] = field(default_factory=list)
    blanc_law_applied: bool = False
    column_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    reviewers: List[Dict[str, str]] = field(default_factory=list)
    raw_file_sha256: str = ""
    dt_policy: Optional[Literal["copy_DL", "isotropic_D", "missing"]] = None
    flux_pt_justification: str = ""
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

    # Audit A03 F2: Physical sanity ranges per quantity to catch unit/column mis-imports
    ve_arr = arrays["ve_ms"]
    if np.any((ve_arr < 1.0e3) | (ve_arr > 1.0e7)):
        raise ValueError(
            f"Gas table '{table.name}': ve_ms sanity range violated "
            f"[{float(np.min(ve_arr)):.3e}, {float(np.max(ve_arr)):.3e}] m/s "
            "(expected 1e3 to 1e7 m/s)."
        )
    for coef_name in ("alpha_over_N_e21", "eta_over_N_e21"):
        pos = arrays[coef_name][arrays[coef_name] > 0.0]
        if pos.size > 0:
            pos_si = pos * 1.0e-21
            if np.any((pos_si < 1.0e-28) | (pos_si > 1.0e-18)):
                raise ValueError(
                    f"Gas table '{table.name}': {coef_name} sanity range violated "
                    f"[{float(np.min(pos_si)):.3e}, {float(np.max(pos_si)):.3e}] m^2 "
                    "(expected 1e-28 to 1e-18 m^2)."
                )
    for diff_name in ("DL_N_e24", "DT_N_e24"):
        pos_d = arrays[diff_name][arrays[diff_name] > 0.0]
        if pos_d.size > 0:
            pos_d_si = pos_d * 1.0e24
            if np.any((pos_d_si < 1.0e20) | (pos_d_si > 1.0e28)):
                raise ValueError(
                    f"Gas table '{table.name}': {diff_name} sanity range violated "
                    f"[{float(np.min(pos_d_si)):.3e}, {float(np.max(pos_d_si)):.3e}] 1/(m*s) "
                    "(expected 1e20 to 1e28 1/(m*s))."
                )
    dl_pos_mask = arrays["DL_N_e24"] > 0.0
    if np.any(dl_pos_mask):
        # D_L / mu = (N * D_L) * (E/N * 1e-21) / ve [V]
        d_over_mu = (arrays["DL_N_e24"][dl_pos_mask] * 1.0e24) * (en[dl_pos_mask] * 1.0e-21) / ve_arr[dl_pos_mask]
        if np.any((d_over_mu < 0.01) | (d_over_mu > 100.0)):
            raise ValueError(
                f"Gas table '{table.name}': D_L/mu sanity range violated "
                f"[{float(np.min(d_over_mu)):.3e}, {float(np.max(d_over_mu)):.3e}] V "
                "(expected 0.01 to 100 V)."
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
        if provenance.dt_policy is not None and provenance.dt_policy not in (
            "copy_DL", "isotropic_D", "missing"
        ):
            raise ValueError(f"Invalid dt_policy: {provenance.dt_policy!r}")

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
            if len(provenance.gas_mixture) > 1:
                src_clean = provenance.mixture_electron_source.strip()
                if not src_clean:
                    msg_mix = (
                        f"Gas table '{table.name}': multi-component gas_mixture ({len(provenance.gas_mixture)} "
                        "species) has empty mixture_electron_source; document the exact mixture Boltzmann "
                        "calculation or experimental measurement."
                    )
                    if provenance.verification_status != "unverified":
                        raise ValueError(msg_mix)
                    advisories.append(msg_mix)
                    import warnings
                    warnings.warn(msg_mix, UserWarning, stacklevel=2)
                elif src_clean.lower() in ("linear_average", "pure_gas_average", "blanc_law"):
                    raise ValueError(
                        f"Gas table '{table.name}': electron swarm tables for gas mixtures must come from "
                        "measurements or a Boltzmann solver for the exact mixture composition, never a linear average."
                    )

        if provenance.blanc_law_applied and not provenance.ion_species:
            raise ValueError(
                f"Gas table '{table.name}': blanc_law_applied=True requires explicit declaration of ion_species."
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

    # Validate optional v2 E/N-dependent and pressure-dependent arrays if present
    for opt_name in ("delta_over_N_e21", "sigma_over_N_e21", "K0_p_en", "K0_nu_en", "K0_ns_en"):
        val = getattr(table, opt_name, None)
        if val is not None:
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim != 1 or arr.size != n_pts or not np.all(np.isfinite(arr)):
                raise ValueError(f"Gas table '{table.name}': {opt_name} must be finite 1D of length {n_pts}.")
            if opt_name.startswith("K0_"):
                if np.any(arr <= 0.0):
                    raise ValueError(f"Gas table '{table.name}': {opt_name} must be strictly positive.")
            else:
                if np.any(arr < 0.0):
                    raise ValueError(f"Gas table '{table.name}': {opt_name} must be non-negative.")

    if table.pressure_torr_grid is not None:
        pg = np.asarray(table.pressure_torr_grid, dtype=np.float64)
        if pg.ndim != 1 or pg.size < 2 or np.any(pg <= 0.0) or np.any(np.diff(pg) <= 0.0):
            raise ValueError(f"Gas table '{table.name}': pressure_torr_grid must be strictly increasing > 0.")
        for g2_name in ("eta_over_N_e21_2d", "delta_over_N_e21_2d"):
            g2 = getattr(table, g2_name, None)
            if g2 is not None:
                arr2 = np.asarray(g2, dtype=np.float64)
                if arr2.shape != (pg.size, n_pts) or not np.all(np.isfinite(arr2)) or np.any(arr2 < 0.0):
                    raise ValueError(
                        f"Gas table '{table.name}': {g2_name} must be non-negative finite with shape {(pg.size, n_pts)}."
                    )

    return advisories


def compute_table_content_sha256(table: GasSwarmTable) -> str:
    """Deterministic SHA-256 of the numerical arrays and ion mobilities stored in a GasSwarmTable (A03 F3)."""
    h = hashlib.sha256()
    for field_name in (
        "en_td",
        "alpha_over_N_e21",
        "eta_over_N_e21",
        "ve_ms",
        "DL_N_e24",
        "DT_N_e24",
    ):
        arr = np.ascontiguousarray(np.asarray(getattr(table, field_name), dtype="<f8"))
        h.update(field_name.encode("utf-8"))
        h.update(b":")
        h.update(arr.tobytes())
    for opt_field in (
        "delta_over_N_e21",
        "sigma_over_N_e21",
        "K0_p_en",
        "K0_nu_en",
        "K0_ns_en",
        "pressure_torr_grid",
    ):
        val = getattr(table, opt_field, None)
        if val is not None:
            arr = np.ascontiguousarray(np.asarray(val, dtype="<f8"))
            h.update(opt_field.encode("utf-8"))
            h.update(b":")
            h.update(arr.tobytes())
    scalars = np.array(
        [float(table.K0_p_cm2Vs), float(table.K0_nu_cm2Vs), float(table.K0_ns_cm2Vs)],
        dtype="<f8",
    )
    h.update(b"K0_scalars:")
    h.update(scalars.tobytes())
    return h.hexdigest()


def check_table_model_consistency(table_name: str, reaction_mode: str) -> Optional[str]:
    """Return an advisory string if table transport/Townsend definitions clash with solver reaction_mode.

    Consistency matrix (Audit A03 F3 / E1.1-4):
      - bulk + pulsed_townsend            -> compatible with 'standard_drift'
      - flux + steady_state_townsend      -> compatible with 'flux_coupled_2007'
      - flux + pulsed_townsend            -> compatible with 'flux_coupled_2007'
      - mixed / unspecified / bulk + SST  -> incompatible in verified mode
    """
    prov = GAS_TABLE_PROVENANCE.get(table_name)
    if prov is None:
        return None
    tdef = prov.transport_definition
    twdef = prov.townsend_definition

    if tdef in ("mixed", "unspecified") or twdef == "unspecified":
        return (
            f"Gas table '{table_name}' has transport_definition={tdef!r} and "
            f"townsend_definition={twdef!r}; consistency with reaction_mode={reaction_mode!r} "
            "cannot be guaranteed (specify explicit bulk/flux and PT/SST definitions)."
        )
    if tdef == "bulk" and twdef == "pulsed_townsend":
        if reaction_mode != "standard_drift":
            return (
                f"Table-model consistency mismatch: gas table '{table_name}' declares "
                "bulk + pulsed_townsend coefficients, which are compatible with "
                "reaction_mode='standard_drift', not 'flux_coupled_2007' "
                "(convert bulk->flux via shared.lxcat_convert or switch to 'standard_drift')."
            )
        return None
    if tdef == "flux" and twdef == "steady_state_townsend":
        if reaction_mode != "flux_coupled_2007":
            return (
                f"Table-model consistency mismatch: gas table '{table_name}' declares "
                "flux + steady_state_townsend coefficients, which are compatible with "
                "reaction_mode='flux_coupled_2007', not 'standard_drift'."
            )
        return None
    if tdef == "flux" and twdef == "pulsed_townsend":
        if reaction_mode == "flux_coupled_2007" and prov.flux_pt_justification.strip():
            return None
        return (
            f"Table-model consistency mismatch: gas table '{table_name}' combines "
            "transport_definition='flux' with townsend_definition='pulsed_townsend' "
            f"(used with reaction_mode={reaction_mode!r}); convert to consistent bulk+PT "
            "or flux+SST via shared.lxcat_convert, or supply an explicit provenance "
            "flux_pt_justification (e.g. 4*D_L*nu/W^2 << 1)."
        )
    # Remaining combination: bulk + steady_state_townsend (mixed definitions)
    return (
        f"Table-model consistency mismatch: gas table '{table_name}' mixes "
        f"transport_definition={tdef!r} with townsend_definition={twdef!r}."
    )


def validate_table_model_consistency(
    table_name: str,
    reaction_mode: str,
    *,
    emit_warning: bool = True,
) -> Optional[str]:
    """Enforce the A03 consistency matrix: ValueError in verified mode, UserWarning in unverified mode."""
    import warnings

    msg = check_table_model_consistency(table_name, reaction_mode)
    if msg is None:
        return None
    prov = GAS_TABLE_PROVENANCE.get(table_name)
    is_verified = prov is not None and prov.verification_status != "unverified"
    if is_verified:
        raise ValueError(msg)
    if emit_warning:
        warnings.warn(msg, UserWarning, stacklevel=3)
    return msg


def _normalize_unit(unit_raw: str) -> str:
    """Normalize a physical unit string for exact lookup."""
    u = unit_raw.strip().lower()
    u = u.replace("²", "^2").replace("³", "^3").replace("·", "*").replace("−", "-")
    u = re.sub(r"\s+", " ", u)
    return u


def _split_quantity_and_unit(header: str) -> Tuple[str, str]:
    """Split a header like 'alpha/N (m^2)' or 'E/N(Td)' into (quantity, unit). Returns ('', '') if no unit."""
    h = header.strip()
    m = re.match(r"^(.*?)\s*[\(\[]([^\(\)\[\]]*(?:\([^\(\)]*\)[^\(\)\[\]]*)*)[\)\]]\s*$", h)
    if not m:
        return "", ""
    qty = re.sub(r"\s+", " ", m.group(1).strip().lower())
    unit = _normalize_unit(m.group(2))
    return qty, unit


_AREA_UNITS_TO_E21: Dict[str, float] = {
    "m^2": 1.0e21,
    "m2": 1.0e21,
    "cm^2": 1.0e17,
    "cm2": 1.0e17,
    "1e-21 m^2": 1.0,
    "1e-21 m2": 1.0,
    "10^-21 m^2": 1.0,
    "10^-21 m2": 1.0,
}

_VEL_UNITS_TO_MS: Dict[str, float] = {
    "m/s": 1.0,
    "m s^-1": 1.0,
    "m*s^-1": 1.0,
    "cm/s": 1.0e-2,
    "cm s^-1": 1.0e-2,
    "cm*s^-1": 1.0e-2,
}

_MOB_N_UNITS_TO_SI: Dict[str, float] = {
    "1/m/v/s": 1.0,
    "1/(m*v*s)": 1.0,
    "1/(m v s)": 1.0,
    "1/(m*s*v)": 1.0,
    "(m*v*s)^-1": 1.0,
    "(m v s)^-1": 1.0,
    "(msv)^-1": 1.0,
    "m^-1 v^-1 s^-1": 1.0,
    "m^-1 s^-1 v^-1": 1.0,
}

_DIFF_N_UNITS_TO_E24: Dict[str, float] = {
    "1/(m*s)": 1.0e-24,
    "1/m/s": 1.0e-24,
    "1/(m s)": 1.0e-24,
    "(m*s)^-1": 1.0e-24,
    "(ms)^-1": 1.0e-24,
    "m^-1 s^-1": 1.0e-24,
    "1e24 m^-1 s^-1": 1.0,
    "1e24 1/(m*s)": 1.0,
    "10^24 m^-1 s^-1": 1.0,
}


def _match_column_role(header: str) -> Optional[Tuple[str, float]]:
    """
    Exact quantity + unit matcher (Audit A03 F2).
    Never matches by loose substrings (so ionization frequencies in m^3/s can NEVER be
    confused with Townsend alpha/N in m^2). Returns (canonical_key, scale) or None.
    """
    qty, unit = _split_quantity_and_unit(header)
    if not qty or not unit:
        return None

    # Explicitly ignore frequency / rate / mean energy columns
    if "freq" in qty or "rate" in qty or "energy" in qty:
        return None
    if unit in ("m3/s", "m^3/s", "cm3/s", "cm^3/s", "ev", "1/s", "s^-1"):
        return None

    qty_compact = qty.replace(" ", "")

    if qty_compact in ("e/n", "en", "reducedfield", "reducedelectricfield"):
        if unit == "td":
            return "en_td", 1.0
        return None

    if qty_compact in (
        "alpha/n",
        "alpha_eff/n",
        "townsendioniz.coef.alpha/n",
        "townsendionizationcoef.alpha/n",
        "townsendionizationcoeff.alpha/n",
        "townsendionisationcoef.alpha/n",
        "townsendionisationcoeff.alpha/n",
        "ionizationcoefficientalpha/n",
        "ionisationcoefficientalpha/n",
        "townsendionizationcoefficient",
    ):
        if unit in _AREA_UNITS_TO_E21:
            return "alpha_over_N_e21", _AREA_UNITS_TO_E21[unit]
        return None

    if qty_compact in (
        "eta/n",
        "townsendattach.coef.eta/n",
        "townsendattachmentcoef.eta/n",
        "townsendattachmentcoeff.eta/n",
        "attachmentcoefficienteta/n",
        "townsendattachmentcoefficient",
    ):
        if unit in _AREA_UNITS_TO_E21:
            return "eta_over_N_e21", _AREA_UNITS_TO_E21[unit]
        return None

    if qty_compact in ("ve", "v_e", "w", "driftvelocity", "electrondriftvelocity"):
        if unit in _VEL_UNITS_TO_MS:
            return "ve_ms", _VEL_UNITS_TO_MS[unit]
        return None

    if qty_compact in ("mobility*n", "mu*n", "mun", "n*mu", "reducedmobility"):
        if unit in _MOB_N_UNITS_TO_SI:
            return "mu_N_si", _MOB_N_UNITS_TO_SI[unit]
        return None

    if qty_compact in (
        "n*dl", "dl*n", "ndl", "dln", "n*d_l", "d_l*n",
        "longitudinaldiffusion*n", "longitudinaldiffusioncoefficient*n",
    ):
        if unit in _DIFF_N_UNITS_TO_E24:
            return "DL_N_e24", _DIFF_N_UNITS_TO_E24[unit]
        return None

    if qty_compact in (
        "n*dt", "dt*n", "ndt", "dtn", "n*d_t", "d_t*n",
        "transversediffusion*n", "transversediffusioncoefficient*n",
    ):
        if unit in _DIFF_N_UNITS_TO_E24:
            return "DT_N_e24", _DIFF_N_UNITS_TO_E24[unit]
        return None

    if qty_compact in ("diffusioncoefficient*n", "diffusion*n", "n*d", "d*n", "nd"):
        if unit in _DIFF_N_UNITS_TO_E24:
            return "D_iso_N_e24", _DIFF_N_UNITS_TO_E24[unit]
        return None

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
    dt_policy: Optional[Literal["copy_DL", "isotropic_D", "missing"]] = None,
) -> Tuple[GasSwarmTable, GasProvenance]:
    """
    Parse a tabular BOLSIG+ / Magboltz / CSV swarm export with strict exact quantity+unit
    matching (Audit A03 F2).

    Mandatory columns: E/N (Td), alpha/N, ve (or Mobility *N -> ve = muN*(E/N)*1e-21), and N*DL.
    N*DT is mandatory unless `dt_policy` is explicitly set to 'copy_DL', 'isotropic_D', or 'missing'.
    Missing eta/N defaults to zeros (non-attaching gases).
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

    # Explicitly reject legacy LXCat multi-block format rather than mis-parsing it
    if any(ln.upper().startswith(("SPECIES:", "PROCESS:", "COLUMNS:")) for ln in lines[:20]):
        raise ValueError(
            "Legacy LXCat block format detected (SPECIES/PROCESS/COLUMNS); "
            "use shared.lxcat_readers.read_lxcat_swarm_legacy instead of tabular parser."
        )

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
            if "e/n" in ln.lower():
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
        multi = re.split(r"\s{2,}", row.strip())
        if len(multi) >= 3:
            return [c.strip() for c in multi if c.strip()]
        return row.split()

    headers = _split_row(header_line)
    col_map: Dict[str, Tuple[int, float]] = {}
    for idx, h in enumerate(headers):
        matched = _match_column_role(h)
        if matched is None:
            continue
        role, scale = matched
        if role in col_map:
            raise ValueError(
                f"Ambiguous duplicate column for '{role}': header[{col_map[role][0]}]={headers[col_map[role][0]]!r} "
                f"and header[{idx}]={h!r}."
            )
        col_map[role] = (idx, scale)

    prov = provenance if provenance is not None else GasProvenance()
    eff_dt_policy = dt_policy if dt_policy is not None else prov.dt_policy
    if eff_dt_policy is not None and eff_dt_policy not in ("copy_DL", "isotropic_D", "missing"):
        raise ValueError(f"Invalid dt_policy: {eff_dt_policy!r} (expected 'copy_DL', 'isotropic_D', or 'missing').")

    if "en_td" not in col_map:
        raise ValueError(f"Required column 'E/N (Td)' not recognized in header {headers!r}.")
    if "alpha_over_N_e21" not in col_map:
        raise ValueError(f"Required column 'alpha/N' not recognized in header {headers!r}.")
    if "ve_ms" not in col_map and "mu_N_si" not in col_map:
        raise ValueError(
            f"Required drift velocity column ('ve (m/s)', 'W (m/s)', 'Drift velocity (m/s)', "
            f"or 'Mobility *N (1/m/V/s)') not recognized in header {headers!r}."
        )

    has_dl = "DL_N_e24" in col_map
    has_dt = "DT_N_e24" in col_map
    has_iso = "D_iso_N_e24" in col_map

    if not has_dl:
        if has_iso and eff_dt_policy == "isotropic_D":
            pass
        else:
            raise ValueError(
                f"Required longitudinal diffusion column 'N*DL' not found in header {headers!r}. "
                "(For isotropic 'Diffusion coefficient *N', pass explicit dt_policy='isotropic_D'.)"
            )
    if not has_dt and eff_dt_policy is None:
        raise ValueError(
            f"Transverse diffusion column 'N*DT' not found in header {headers!r}. "
            "Provide 'N*DT' or declare an explicit dt_policy ('copy_DL', 'isotropic_D', or 'missing')."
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

    def _extract(key: str) -> np.ndarray:
        cidx, scale = col_map[key]
        return mat[:, cidx] * scale

    en_td = _extract("en_td")
    alpha_e21 = _extract("alpha_over_N_e21")
    eta_e21 = _extract("eta_over_N_e21") if "eta_over_N_e21" in col_map else np.zeros(mat.shape[0], dtype=np.float64)

    if "ve_ms" in col_map:
        ve_ms = _extract("ve_ms")
    else:
        mu_n = _extract("mu_N_si")
        ve_ms = mu_n * (en_td * 1.0e-21)

    if has_dl:
        dl_e24 = _extract("DL_N_e24")
    else:
        # eff_dt_policy == "isotropic_D" and has_iso guaranteed above
        dl_e24 = _extract("D_iso_N_e24")

    if has_dt:
        dt_e24 = _extract("DT_N_e24")
    elif eff_dt_policy == "copy_DL":
        dt_e24 = dl_e24.copy()
    elif eff_dt_policy == "isotropic_D":
        dt_e24 = _extract("D_iso_N_e24") if has_iso else dl_e24.copy()
    else:  # eff_dt_policy == "missing"
        dt_e24 = np.zeros_like(dl_e24)

    k0_nu = float(K0_p_cm2Vs if K0_nu_cm2Vs is None else K0_nu_cm2Vs)
    k0_ns = float(k0_nu if K0_ns_cm2Vs is None else K0_ns_cm2Vs)
    def_en = float(default_en_td if default_en_td is not None else en_td[len(en_td) // 2])

    prov.raw_file_sha256 = sha256_hex
    prov.dt_policy = eff_dt_policy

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


def assemble_gas_pack_v2(
    *,
    gas_name: str,
    columns: Dict[str, Any],
    K0_p_cm2Vs: Optional[float] = None,
    K0_nu_cm2Vs: Optional[float] = None,
    K0_ns_cm2Vs: Optional[float] = None,
    default_en_td: Optional[float] = None,
    description: str = "",
    provenance: Optional[GasProvenance] = None,
    dt_policy: Optional[Literal["copy_DL", "isotropic_D", "missing"]] = None,
) -> Tuple[GasSwarmTable, GasProvenance]:
    """
    Assemble a Gas-Pack v2 GasSwarmTable on the UNION of per-column E/N grids using
    shape-preserving log-log PCHIP interpolation (Audit A03 E1.1-2 & E1.1-3).

    Each input `SwarmColumn` retains its own valid E/N range in `table.column_ranges`
    and its own provenance entry in `provenance.column_provenance`.
    """
    from shared.swarm_presets import _LogLogPchip

    req_cols = ("alpha_over_N_e21", "ve_ms", "DL_N_e24")
    for r in req_cols:
        if r not in columns:
            raise ValueError(f"assemble_gas_pack_v2 '{gas_name}': missing mandatory column {r!r}.")

    prov = provenance if provenance is not None else GasProvenance()
    eff_dt_policy = dt_policy if dt_policy is not None else prov.dt_policy
    if "DT_N_e24" not in columns and eff_dt_policy is None:
        raise ValueError(
            f"assemble_gas_pack_v2 '{gas_name}': missing 'DT_N_e24' without explicit dt_policy."
        )

    # Build strictly increasing union E/N grid across all supplied columns
    all_en = np.concatenate([np.asarray(col.en_td, dtype=np.float64) for col in columns.values()])
    union_en = np.unique(np.round(all_en, decimals=10))
    if union_en.size < 3:
        raise ValueError(f"assemble_gas_pack_v2 '{gas_name}': union E/N grid has fewer than 3 points.")

    col_ranges: Dict[str, Tuple[float, float]] = {}
    col_prov: Dict[str, Dict[str, Any]] = dict(prov.column_provenance)
    interp_vals: Dict[str, np.ndarray] = {}

    for qname, col in columns.items():
        cmin, cmax = float(col.en_td[0]), float(col.en_td[-1])
        col_ranges[qname] = (cmin, cmax)
        pchip = _LogLogPchip(col.en_td, col.values)
        # Clamp storage evaluation to column's own valid bounds (strict_column_ranges enforces validity on query!)
        en_cl = np.clip(union_en, cmin, cmax)
        interp_vals[qname] = np.asarray(pchip(en_cl), dtype=np.float64)
        col_prov[qname] = ColumnProvenance(
            source=col.source,
            doi=col.doi,
            download_date=col.download_date,
            file_sha256=col.file_sha256,
            transport_definition=col.transport_definition,
            townsend_definition=col.townsend_definition,
            uncertainty_kind=col.uncertainty_kind,
            uncertainty_values=[float(u) for u in col.uncertainty] if col.uncertainty is not None else None,
            en_range_td=[cmin, cmax],
            notes=col.notes,
        ).to_dict()

    eta_arr = interp_vals.get("eta_over_N_e21", np.zeros_like(union_en))
    if "DT_N_e24" in interp_vals:
        dt_arr = interp_vals["DT_N_e24"]
    elif eff_dt_policy in ("copy_DL", "isotropic_D"):
        dt_arr = interp_vals["DL_N_e24"].copy()
    else:
        dt_arr = np.zeros_like(union_en)

    # Scalar fallback ion mobilities (computed from midpoint of K0_*_en if E/N-dependent provided)
    k0_p_en = interp_vals.get("K0_p_en")
    k0_nu_en = interp_vals.get("K0_nu_en")
    k0_ns_en = interp_vals.get("K0_ns_en")
    k0_p_sc = float(K0_p_cm2Vs if K0_p_cm2Vs is not None else (float(np.median(k0_p_en)) if k0_p_en is not None else 0.0))
    if k0_p_sc <= 0.0:
        raise ValueError(f"assemble_gas_pack_v2 '{gas_name}': supply K0_p_cm2Vs or K0_p_en column.")
    k0_nu_sc = float(K0_nu_cm2Vs if K0_nu_cm2Vs is not None else (float(np.median(k0_nu_en)) if k0_nu_en is not None else k0_p_sc))
    k0_ns_sc = float(K0_ns_cm2Vs if K0_ns_cm2Vs is not None else (float(np.median(k0_ns_en)) if k0_ns_en is not None else k0_nu_sc))

    def_en = float(default_en_td if default_en_td is not None else union_en[len(union_en) // 2])
    prov.column_provenance = col_prov
    prov.dt_policy = eff_dt_policy

    is_verified = prov.verification_status != "unverified"
    table = GasSwarmTable(
        name=gas_name,
        description=description or f"{gas_name} v2 swarm table ({prov.source_label()})",
        en_td=union_en,
        alpha_over_N_e21=interp_vals["alpha_over_N_e21"],
        eta_over_N_e21=eta_arr,
        ve_ms=interp_vals["ve_ms"],
        DL_N_e24=interp_vals["DL_N_e24"],
        DT_N_e24=dt_arr,
        K0_p_cm2Vs=k0_p_sc,
        K0_nu_cm2Vs=k0_nu_sc,
        K0_ns_cm2Vs=k0_ns_sc,
        default_en_td=def_en,
        source=prov.source_label(),
        delta_over_N_e21=interp_vals.get("delta_over_N_e21"),
        sigma_over_N_e21=interp_vals.get("sigma_over_N_e21"),
        K0_p_en=k0_p_en,
        K0_nu_en=k0_nu_en,
        K0_ns_en=k0_ns_en,
        column_ranges=col_ranges,
        interp_method="pchip_loglog",
        strict_column_ranges=is_verified,
    )
    validate_gas_table(table, prov)
    return table, prov


def save_gas_table_json(
    path: Path | str,
    table: GasSwarmTable,
    provenance: GasProvenance,
    *,
    schema_version: Optional[str] = None,
) -> None:
    """Serialize a validated (GasSwarmTable, GasProvenance) pair to SIMAV JSON gas-pack format (v1 or v2)."""
    validate_gas_table(table, provenance)
    ver = schema_version or SCHEMA_VERSION
    tbl_dict: Dict[str, Any] = {
        "en_td": [float(x) for x in table.en_td],
        "alpha_over_N_e21": [float(x) for x in table.alpha_over_N_e21],
        "eta_over_N_e21": [float(x) for x in table.eta_over_N_e21],
        "ve_ms": [float(x) for x in table.ve_ms],
        "DL_N_e24": [float(x) for x in table.DL_N_e24],
        "DT_N_e24": [float(x) for x in table.DT_N_e24],
    }
    for opt_name in ("delta_over_N_e21", "sigma_over_N_e21", "K0_p_en", "K0_nu_en", "K0_ns_en"):
        val = getattr(table, opt_name, None)
        if val is not None:
            tbl_dict[opt_name] = [float(x) for x in val]
    if table.pressure_torr_grid is not None:
        tbl_dict["pressure_torr_grid"] = [float(x) for x in table.pressure_torr_grid]
    if table.eta_over_N_e21_2d is not None:
        tbl_dict["eta_over_N_e21_2d"] = [[float(x) for x in row] for row in table.eta_over_N_e21_2d]
    if table.delta_over_N_e21_2d is not None:
        tbl_dict["delta_over_N_e21_2d"] = [[float(x) for x in row] for row in table.delta_over_N_e21_2d]

    payload: Dict[str, Any] = {
        "schema_version": ver,
        "name": table.name,
        "description": table.description,
        "default_en_td": float(table.default_en_td),
        "interp_method": table.interp_method,
        "content_sha256": compute_table_content_sha256(table),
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
            "delta_over_N_e21": "1e-21 m^2",
            "sigma_over_N_e21": "1e-21 m^2",
            "K0_en": "cm^2/(V*s)",
            "pressure_torr_grid": "Torr",
        },
        "table": tbl_dict,
    }
    if table.column_ranges:
        payload["column_ranges"] = {k: [float(v[0]), float(v[1])] for k, v in table.column_ranges.items()}
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_gas_table_json(path: Path | str) -> Tuple[GasSwarmTable, GasProvenance]:
    """Load and validate a SIMAV JSON gas-pack file (supports schema v1.x and v2.x)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    ver = str(data.get("schema_version", ""))
    if not (ver.startswith("1.") or ver.startswith("2.")):
        raise ValueError(f"Unsupported gas table schema_version={ver!r} in {p} (expected '1.x' or '2.x').")

    prov = GasProvenance.from_dict(data.get("provenance", {}))
    ions = data["ion_mobilities_cm2Vs"]
    tbl_data = data["table"]
    default_interp = "pchip_loglog" if ver.startswith("2.") else "cubic_spline"
    interp_method = str(data.get("interp_method", default_interp))
    raw_ranges = data.get("column_ranges")
    col_ranges = (
        {k: (float(v[0]), float(v[1])) for k, v in raw_ranges.items()}
        if isinstance(raw_ranges, dict) and raw_ranges
        else None
    )

    def _opt_1d(key: str) -> Optional[np.ndarray]:
        return np.asarray(tbl_data[key], dtype=np.float64) if key in tbl_data and tbl_data[key] is not None else None

    def _opt_2d(key: str) -> Optional[np.ndarray]:
        return np.asarray(tbl_data[key], dtype=np.float64) if key in tbl_data and tbl_data[key] is not None else None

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
        delta_over_N_e21=_opt_1d("delta_over_N_e21"),
        sigma_over_N_e21=_opt_1d("sigma_over_N_e21"),
        K0_p_en=_opt_1d("K0_p_en"),
        K0_nu_en=_opt_1d("K0_nu_en"),
        K0_ns_en=_opt_1d("K0_ns_en"),
        pressure_torr_grid=_opt_1d("pressure_torr_grid"),
        eta_over_N_e21_2d=_opt_2d("eta_over_N_e21_2d"),
        delta_over_N_e21_2d=_opt_2d("delta_over_N_e21_2d"),
        column_ranges=col_ranges,
        interp_method=interp_method,
        strict_column_ranges=(prov.verification_status != "unverified") and (col_ranges is not None),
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
