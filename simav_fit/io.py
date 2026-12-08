"""Trace I/O for SIMAV-Fit: generic CSV, oscilloscope CSV (Tektronix/Keysight/LeCroy), and .npz (A03 E2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


_TIME_UNITS_TO_S: Dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "ms": 1.0e-3,
    "us": 1.0e-6,
    "µs": 1.0e-6,
    "ns": 1.0e-9,
    "ps": 1.0e-12,
}

_CURRENT_UNITS_TO_A: Dict[str, float] = {
    "a": 1.0,
    "ma": 1.0e-3,
    "ua": 1.0e-6,
    "µa": 1.0e-6,
    "na": 1.0e-9,
}

_VOLTAGE_UNITS_TO_V: Dict[str, float] = {
    "v": 1.0,
    "mv": 1.0e-3,
    "uv": 1.0e-6,
    "µv": 1.0e-6,
}


def parse_time_value_s(expr: str) -> float:
    """Parse a time value with unit suffix such as '5ns', '-200ns', '0.86ns', '2.5us', '1e-9s'."""
    s = expr.strip().lower().replace("µ", "u")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(ps|ns|us|ms|s)?$", s)
    if not m:
        raise ValueError(f"Cannot parse time value {expr!r}.")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    return val * _TIME_UNITS_TO_S[unit]


def parse_current_value_a(expr: str) -> float:
    """Parse a current value with unit suffix such as '0.95mA', '120uA', '500nA', '1e-4A' into Amperes (A05 H2)."""
    s = expr.strip().lower().replace("µ", "u")
    m = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(na|ua|ma|a)?$", s)
    if not m:
        raise ValueError(f"Cannot parse current value {expr!r} (expected e.g. '0.95mA', '120uA', '500nA', '1e-3A').")
    val = float(m.group(1))
    unit = m.group(2) or "a"
    return val * _CURRENT_UNITS_TO_A[unit]


def parse_time_window_s(expr: str) -> Tuple[float, float]:
    """Parse a window string like '-5:8ns' or '-200:-20ns' or '0ns:5ns' into (t_start_s, t_end_s)."""
    s = expr.strip().replace("µ", "u")
    if ":" not in s:
        raise ValueError(f"Window expression must be 'start:end[unit]', got {expr!r}.")
    left, right = s.split(":", 1)
    # Check if right side carries a shared unit suffix while left is bare number
    m_r = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(ps|ns|us|ms|s)?$", right.strip().lower())
    if not m_r:
        raise ValueError(f"Cannot parse window right bound {right!r} in {expr!r}.")
    unit_r = m_r.group(2) or "s"
    t1 = float(m_r.group(1)) * _TIME_UNITS_TO_S[unit_r]
    m_l = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(ps|ns|us|ms|s)?$", left.strip().lower())
    if not m_l:
        raise ValueError(f"Cannot parse window left bound {left!r} in {expr!r}.")
    unit_l = m_l.group(2) or unit_r
    t0 = float(m_l.group(1)) * _TIME_UNITS_TO_S[unit_l]
    if t1 <= t0:
        raise ValueError(f"Time window end ({t1} s) must exceed start ({t0} s) in {expr!r}.")
    return t0, t1


@dataclass
class TraceData:
    """Experimental or synthetic current transient trace with full provenance hash."""

    name: str
    time_s: np.ndarray
    current_a: np.ndarray
    sha256: str
    source_path: Optional[str] = None
    pretrigger_window_s: Optional[Tuple[float, float]] = None
    mask_windows_s: List[Tuple[float, float]] = field(default_factory=list)
    sigma_override_a: Optional[float] = None
    blank_trace: Optional["TraceData"] = None
    phase_weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=np.float64)
        self.current_a = np.asarray(self.current_a, dtype=np.float64)
        if self.time_s.ndim != 1 or self.current_a.ndim != 1 or self.time_s.size != self.current_a.size:
            raise ValueError(f"Trace '{self.name}': time_s and current_a must be 1D arrays of equal length.")
        if self.time_s.size < 5:
            raise ValueError(f"Trace '{self.name}': requires at least 5 samples.")
        order = np.argsort(self.time_s)
        if not np.all(order == np.arange(self.time_s.size)):
            self.time_s = self.time_s[order]
            self.current_a = self.current_a[order]

    @classmethod
    def from_arrays(
        cls,
        time_s: np.ndarray,
        current_a: np.ndarray,
        *,
        name: str = "trace",
        pretrigger_window_s: Optional[Tuple[float, float]] = None,
        mask_windows_s: Optional[List[Tuple[float, float]]] = None,
        sigma_override_a: Optional[float] = None,
        blank_trace: Optional["TraceData"] = None,
        phase_weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "TraceData":
        t_arr = np.ascontiguousarray(np.asarray(time_s, dtype="<f8"))
        i_arr = np.ascontiguousarray(np.asarray(current_a, dtype="<f8"))
        h = hashlib.sha256()
        h.update(t_arr.tobytes())
        h.update(i_arr.tobytes())
        return cls(
            name=name,
            time_s=t_arr.astype(np.float64),
            current_a=i_arr.astype(np.float64),
            sha256=h.hexdigest(),
            pretrigger_window_s=pretrigger_window_s,
            mask_windows_s=list(mask_windows_s or []),
            sigma_override_a=sigma_override_a,
            blank_trace=blank_trace,
            phase_weight=phase_weight,
            metadata=dict(metadata or {}),
        )


def _detect_unit_from_header(header: str, default: str) -> str:
    m = re.search(r"[\(\[_](ns|us|µs|ms|ps|s|ma|ua|µa|na|a|mv|uv|µv|v)[\)\]]?$", header.strip(), re.I)
    if m:
        return m.group(1).lower()
    m2 = re.search(r"_(ns|us|ms|s|ma|ua|na|a|mv|v)\b", header.strip(), re.I)
    if m2:
        return m2.group(1).lower()
    return default


def load_trace(
    path: Path | str,
    *,
    time_unit: str = "auto",
    current_unit: str = "auto",
    r_load_ohm: float = 50.0,
    time_col: Optional[int | str] = None,
    current_col: Optional[int | str] = None,
    name: Optional[str] = None,
    pretrigger_window_s: Optional[Tuple[float, float]] = None,
    mask_windows_s: Optional[List[Tuple[float, float]]] = None,
    phase_weight: float = 1.0,
) -> TraceData:
    """
    Load an experimental or synthetic trace from `.npz` or CSV (generic or Tektronix/Keysight/LeCroy
    oscilloscope export with metadata preamble), converting explicit units to SI `(s, A)`.
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    trace_name = name or p.stem

    if p.suffix.lower() == ".npz":
        arc = np.load(p, allow_pickle=False)
        files = set(arc.files)
        if "time_s" in files:
            t_s = np.asarray(arc["time_s"], dtype=np.float64)
        elif "time_ns" in files:
            t_s = np.asarray(arc["time_ns"], dtype=np.float64) * 1.0e-9
        else:
            raise ValueError(f"NPZ '{p}' missing 'time_s' or 'time_ns' array (found {sorted(files)}).")

        if "current_a" in files:
            i_a = np.asarray(arc["current_a"], dtype=np.float64)
        elif "I_meas" in files:
            i_a = np.asarray(arc["I_meas"], dtype=np.float64)
        elif "I_sato" in files:
            i_a = np.asarray(arc["I_sato"], dtype=np.float64)
        elif "V_meas" in files:
            i_a = np.asarray(arc["V_meas"], dtype=np.float64) / float(r_load_ohm)
        else:
            raise ValueError(f"NPZ '{p}' missing current/voltage array (found {sorted(files)}).")

        return TraceData(
            name=trace_name,
            time_s=t_s,
            current_a=i_a,
            sha256=sha256_hex,
            source_path=str(p),
            pretrigger_window_s=pretrigger_window_s,
            mask_windows_s=list(mask_windows_s or []),
            phase_weight=phase_weight,
            metadata={"format": "npz"},
        )

    # Text / CSV / Oscilloscope CSV (Tektronix, Keysight, LeCroy)
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError(f"Empty trace file: {p}")

    # Detect delimiter from the tail numeric lines
    sample_line = lines[-1]
    delim = "," if "," in sample_line else (";" if ";" in sample_line else ("\t" if "\t" in sample_line else None))

    def _split(ln: str) -> List[str]:
        if delim is not None:
            return [c.strip() for c in ln.split(delim)]
        return ln.split()

    # Locate the start of numeric data rows (skipping oscilloscope metadata preambles like Tektronix/Keysight/LeCroy)
    data_start = None
    osc_meta: Dict[str, str] = {}
    headers: List[str] = []
    for idx, ln in enumerate(lines):
        toks = _split(ln)
        if len(toks) >= 2:
            # Check for Tektronix side-by-side 5-column format: meta_k, meta_v, '', t, v
            if len(toks) >= 5:
                try:
                    float(toks[3])
                    float(toks[4])
                    # Tektronix style where cols 3, 4 are (t, V)
                    if time_col is None and current_col is None:
                        try:
                            float(toks[0])
                        except ValueError:
                            data_start = idx
                            time_col = 3
                            current_col = 4
                            osc_meta["oscilloscope_format"] = "tektronix_5col"
                            break
                except ValueError:
                    pass
            try:
                float(toks[0])
                float(toks[1])
                data_start = idx
                break
            except ValueError:
                # Possible metadata key,val or column header row
                if len(toks) == 2:
                    osc_meta[toks[0]] = toks[1]
                headers = toks

    if data_start is None:
        raise ValueError(f"Could not find numeric (time, signal) rows in {p}")

    # Resolve column indices
    def _resolve_col(spec: Optional[int | str], default_idx: int) -> int:
        if spec is None:
            return default_idx
        if isinstance(spec, int):
            return spec
        for j, h in enumerate(headers):
            if h.lower() == spec.lower():
                return j
        raise ValueError(f"Column {spec!r} not found in headers {headers!r}")

    t_idx = _resolve_col(time_col, 0)
    y_idx = _resolve_col(current_col, 1)

    t_list: List[float] = []
    y_list: List[float] = []
    for ln in lines[data_start:]:
        toks = _split(ln)
        if len(toks) <= max(t_idx, y_idx):
            continue
        try:
            tv = float(toks[t_idx])
            yv = float(toks[y_idx])
            t_list.append(tv)
            y_list.append(yv)
        except ValueError:
            continue

    if len(t_list) < 5:
        raise ValueError(f"Parsed fewer than 5 numeric samples from {p}")

    # Determine units
    t_hdr = headers[t_idx] if t_idx < len(headers) else ""
    y_hdr = headers[y_idx] if y_idx < len(headers) else ""
    tu = _detect_unit_from_header(t_hdr, "s") if time_unit == "auto" else time_unit.lower()
    cu = _detect_unit_from_header(y_hdr, "a") if current_unit == "auto" else current_unit.lower()
    if osc_meta.get("oscilloscope_format") == "tektronix_5col" and current_unit == "auto":
        cu = "v"
    if current_unit == "auto" and ("volt" in y_hdr.lower() or y_hdr.lower().startswith("v_")):
        cu = "v"

    if tu not in _TIME_UNITS_TO_S:
        raise ValueError(f"Unsupported time_unit {tu!r} (expected one of {sorted(_TIME_UNITS_TO_S)}).")
    t_s = np.asarray(t_list, dtype=np.float64) * _TIME_UNITS_TO_S[tu]

    y_raw = np.asarray(y_list, dtype=np.float64)
    if cu in _CURRENT_UNITS_TO_A:
        i_a = y_raw * _CURRENT_UNITS_TO_A[cu]
    elif cu in _VOLTAGE_UNITS_TO_V:
        if r_load_ohm <= 0.0:
            raise ValueError("r_load_ohm must be positive when converting oscilloscope voltage to current.")
        i_a = (y_raw * _VOLTAGE_UNITS_TO_V[cu]) / float(r_load_ohm)
    else:
        raise ValueError(f"Unsupported current/voltage unit {cu!r}.")

    return TraceData(
        name=trace_name,
        time_s=t_s,
        current_a=i_a,
        sha256=sha256_hex,
        source_path=str(p),
        pretrigger_window_s=pretrigger_window_s,
        mask_windows_s=list(mask_windows_s or []),
        phase_weight=phase_weight,
        metadata={"format": "csv", "time_unit": tu, "signal_unit": cu, "headers": headers, **osc_meta},
    )
