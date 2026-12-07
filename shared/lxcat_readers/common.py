"""Shared dataclasses and exact unit helpers for format-specific LXCat/Boltzmann readers (A03 E1.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any, Dict, Literal, Optional, Tuple
import numpy as np

from shared.lxcat import (
    _AREA_UNITS_TO_E21,
    _DIFF_N_UNITS_TO_E24,
    _MOB_N_UNITS_TO_SI,
    _VEL_UNITS_TO_MS,
    _normalize_unit,
    _split_quantity_and_unit,
)

ION_K0_UNITS_TO_CM2VS: Dict[str, float] = {
    "cm^2/(v*s)": 1.0,
    "cm2/(v*s)": 1.0,
    "cm^2/v/s": 1.0,
    "cm2/v/s": 1.0,
    "cm^2 v^-1 s^-1": 1.0,
    "m^2/(v*s)": 1.0e4,
    "m2/(v*s)": 1.0e4,
    "m^2/v/s": 1.0e4,
    "m2/v/s": 1.0e4,
}


@dataclass
class SwarmColumn:
    """Single swarm quantity tabulated on its own E/N grid with per-column provenance."""

    quantity: str
    en_td: np.ndarray
    values: np.ndarray
    uncertainty: Optional[np.ndarray] = None
    uncertainty_kind: Literal["none", "relative", "absolute"] = "none"
    source: str = ""
    doi: str = ""
    download_date: str = ""
    file_sha256: str = ""
    transport_definition: str = "unspecified"
    townsend_definition: str = "unspecified"
    notes: str = ""

    def __post_init__(self) -> None:
        self.en_td = np.asarray(self.en_td, dtype=np.float64)
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.en_td.ndim != 1 or self.values.ndim != 1 or self.en_td.size != self.values.size:
            raise ValueError(f"SwarmColumn '{self.quantity}': en_td and values must be 1D arrays of equal length.")
        if self.en_td.size < 2:
            raise ValueError(f"SwarmColumn '{self.quantity}': requires at least 2 E/N points.")
        if np.any(~np.isfinite(self.en_td)) or np.any(self.en_td <= 0.0):
            raise ValueError(f"SwarmColumn '{self.quantity}': en_td must be finite and strictly positive.")
        order = np.argsort(self.en_td)
        if not np.all(order == np.arange(self.en_td.size)):
            self.en_td = self.en_td[order]
            self.values = self.values[order]
            if self.uncertainty is not None:
                self.uncertainty = np.asarray(self.uncertainty, dtype=np.float64)[order]
        if np.any(np.diff(self.en_td) <= 0.0):
            raise ValueError(f"SwarmColumn '{self.quantity}': duplicate E/N points found.")
        if self.uncertainty is not None:
            self.uncertainty = np.asarray(self.uncertainty, dtype=np.float64)

    @property
    def en_range(self) -> Tuple[float, float]:
        return float(self.en_td[0]), float(self.en_td[-1])


@dataclass
class ParsedSwarmDataset:
    """Output of any format-specific swarm reader in shared/lxcat_readers/."""

    format_name: str
    file_sha256: str
    database: str = ""
    species: str = ""
    columns: Dict[str, SwarmColumn] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


def read_text_and_sha256(source: Path | str) -> Tuple[str, str]:
    """Read raw file path or inline string and return (utf8_text, sha256_hex)."""
    if isinstance(source, Path):
        raw = source.read_bytes()
        return raw.decode("utf-8", errors="replace"), hashlib.sha256(raw).hexdigest()
    p = Path(source)
    if "\n" not in source and "\r" not in source and len(source) < 300 and p.exists() and p.is_file():
        raw = p.read_bytes()
        return raw.decode("utf-8", errors="replace"), hashlib.sha256(raw).hexdigest()
    raw = str(source).encode("utf-8")
    return str(source), hashlib.sha256(raw).hexdigest()


def unit_scale_for_quantity(quantity: str, unit_raw: str) -> float:
    """Return multiplicative scale converting `unit_raw` into canonical SIMAV storage units."""
    u = _normalize_unit(unit_raw)
    if quantity == "en_td":
        if u == "td":
            return 1.0
        raise ValueError(f"Unsupported E/N unit {unit_raw!r}; expected 'Td'.")
    if quantity in ("alpha_over_N_e21", "eta_over_N_e21", "alpha_eff_over_N_e21", "delta_over_N_e21", "sigma_over_N_e21"):
        if u in _AREA_UNITS_TO_E21:
            return _AREA_UNITS_TO_E21[u]
        raise ValueError(f"Unsupported Townsend area unit {unit_raw!r} for {quantity}.")
    if quantity == "ve_ms":
        if u in _VEL_UNITS_TO_MS:
            return _VEL_UNITS_TO_MS[u]
        raise ValueError(f"Unsupported velocity unit {unit_raw!r} for {quantity}.")
    if quantity == "mu_N_si":
        if u in _MOB_N_UNITS_TO_SI:
            return _MOB_N_UNITS_TO_SI[u]
        raise ValueError(f"Unsupported reduced mobility unit {unit_raw!r} for {quantity}.")
    if quantity in ("DL_N_e24", "DT_N_e24", "D_iso_N_e24"):
        if u in _DIFF_N_UNITS_TO_E24:
            return _DIFF_N_UNITS_TO_E24[u]
        raise ValueError(f"Unsupported reduced diffusion unit {unit_raw!r} for {quantity}.")
    if quantity in ("K0_p_en", "K0_nu_en", "K0_ns_en"):
        if u in ION_K0_UNITS_TO_CM2VS:
            return ION_K0_UNITS_TO_CM2VS[u]
        raise ValueError(f"Unsupported ion reduced mobility unit {unit_raw!r} for {quantity}.")
    raise ValueError(f"Unknown canonical swarm quantity: {quantity!r}")


def parse_float_token(tok: str) -> float:
    return float(tok.strip().replace("D", "E").replace("d", "e"))
