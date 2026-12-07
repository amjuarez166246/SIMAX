"""Run-manifest traceability (Audit E5) and NumPy 1.26 / 2.x compatibility helpers (Audit M7)."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
import platform
import sys
from typing import Any, Dict
import numpy as np


def trapezoid_compat(y, x=None, dx: float = 1.0, axis: int = -1):
    """NumPy 1.26 / 2.x compatible trapezoidal integration (np.trapezoid with np.trapz fallback)."""
    fn = getattr(np, "trapezoid", None)
    if fn is not None:
        return fn(y, x=x, dx=dx, axis=axis)
    return np.trapz(y, x=x, dx=dx, axis=axis)


def get_git_hash(repo_root: Path | None = None) -> str:
    """Resolve current git HEAD short hash directly from .git metadata (zero subprocess overhead)."""
    root = repo_root or Path(__file__).resolve().parent.parent
    git_dir = root / ".git"
    if not git_dir.exists():
        return "unknown"
    try:
        head_file = git_dir / "HEAD"
        if not head_file.exists():
            return "unknown"
        head = head_file.read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_name = head.split(":", 1)[1].strip()
            ref_file = git_dir / ref_name
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()[:12]
            packed = git_dir / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line and not line.startswith("#") and not line.startswith("^"):
                        parts = line.split()
                        if len(parts) == 2 and parts[1] == ref_name:
                            return parts[0][:12]
            return "unknown"
        return head[:12]
    except Exception:
        return "unknown"


def get_package_versions() -> Dict[str, str]:
    """Return installed versions of core scientific and UI dependencies."""
    pkgs = ("numpy", "scipy", "numba", "llvmlite", "tensorflow", "matplotlib", "plotly", "streamlit")
    versions: Dict[str, str] = {}
    for name in pkgs:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not-installed"
        except Exception:
            versions[name] = "unknown"
    return versions


def build_run_manifest(config: Any, backend_used: str) -> Dict[str, Any]:
    """Build a JSON-serializable run manifest for traceability of exported results (Audit E5, Re-audit R5, A03 F1)."""
    from shared import __version__

    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}
    manifest: Dict[str, Any] = {
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_hash": get_git_hash(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "backend": str(backend_used),
        "packages": get_package_versions(),
        "config": cfg_dict,
    }
    if hasattr(config, "laser") and hasattr(config, "swarm"):
        from shared.cathode import compute_escape_probability

        p_esc, v_inj, v_th = compute_escape_probability(config.laser, config.swarm)
        bd_model = str(config.laser.back_diffusion_model)
        if bd_model == "thomson_loeb":
            eff_speed = float(v_inj)
        elif bd_model == "robin":
            eff_speed = float(v_th)
        else:
            eff_speed = 0.0
        manifest["cathode_back_diffusion"] = {
            "back_diffusion_model": bd_model,
            "epsilon_0_ev": float(config.laser.epsilon_0_ev),
            "robin_thermal_energy_ev": (
                float(config.laser.robin_thermal_energy_ev)
                if config.laser.robin_thermal_energy_ev is not None
                else None
            ),
            "v_inj_ms": float(v_inj),
            "v_th_ms": float(v_th),
            "effective_speed_ms": eff_speed,
            "p_esc_effective": float(p_esc),
        }
    if hasattr(config, "swarm"):
        from shared.swarm_presets import GAS_SWARM_TABLES
        from shared.lxcat import GAS_TABLE_PROVENANCE, compute_table_content_sha256

        sc = getattr(config, "space_charge", None)
        sc_table_active = bool(
            sc is not None
            and getattr(sc, "enabled", False)
            and getattr(sc, "swarm_scaling_mode", "") == "field_dependent_table"
        )
        coeff_tbl_name = getattr(config.swarm, "coefficients_from_table", None)
        gas_table_used = bool(sc_table_active or (coeff_tbl_name is not None))
        manifest["gas_table_used"] = gas_table_used

        if gas_table_used:
            tbl_name = (
                (getattr(sc, "gas_table_name", None) or config.swarm.gas_name)
                if sc_table_active
                else coeff_tbl_name
            )
            tbl = GAS_SWARM_TABLES.get(tbl_name)
            prov = GAS_TABLE_PROVENANCE.get(tbl_name)
            if tbl is not None:
                manifest["gas_table_provenance"] = {
                    "table_name": tbl.name,
                    "source": tbl.source,
                    "en_range_td": [float(tbl.en_min), float(tbl.en_max)],
                    "content_sha256": compute_table_content_sha256(tbl),
                    **(prov.to_dict() if prov is not None else {}),
                }
    return manifest
