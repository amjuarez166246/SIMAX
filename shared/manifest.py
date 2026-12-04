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
    """Build a JSON-serializable run manifest for traceability of exported results (Audit E5)."""
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_hash": get_git_hash(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "backend": str(backend_used),
        "packages": get_package_versions(),
        "config": cfg_dict,
    }
