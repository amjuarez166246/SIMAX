"""Reproducibility, dependency locking, pytest pythonpath, and run-manifest tests (Audit P7 / M7, E5)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def test_p7_pytest_collect_without_pythonpath():
    """Audit P7 (M7): pyproject sets pythonpath=['.'] and pytest --collect-only works with no PYTHONPATH."""
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.pytest.ini_options]" in pyproj and 'pythonpath = ["."]' in pyproj
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    pytest_exe = Path(sys.executable).with_name("pytest.exe")
    cmd = [str(pytest_exe), "--collect-only", "-q"] if pytest_exe.exists() else [sys.executable, "-m", "pytest", "--collect-only", "-q"]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"pytest collection failed without PYTHONPATH:\n{proc.stdout}\n{proc.stderr}"


def test_p7_lock_files_and_dockerfile_gpu_numpy_pin():
    """Audit P7 (M7): lock files per edition exist with pinned core deps; Dockerfile.gpu pins NumPy < 2.1."""
    for fname in ("requirements-cpu.lock", "requirements-gpu.lock"):
        p = ROOT / fname
        assert p.exists(), f"Missing lock file: {fname}"
        txt = p.read_text(encoding="utf-8")
        for pkg in ("numpy==", "scipy==", "numba==", "tensorflow"):
            assert pkg in txt, f"{fname} missing pinned {pkg}"

    dock_gpu = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "numpy>=1.26" in dock_gpu or "numpy==2.0" in dock_gpu or "numpy<2.1" in dock_gpu, (
        "Dockerfile.gpu must pin NumPy to TensorFlow 2.18's supported range (<2.1)"
    )


def test_p7_e5_run_manifest_in_result_and_exports(tmp_path):
    """Audit P7 / E5: SimulationResult.metadata and NPZ exports include full run manifest."""
    import simav_axisimetrico
    from shared.config import SimulationConfig, MeshConfig, LaserCathodeConfig, SwarmConfig, NumericsConfig
    from cpu_version.solver import run_cpu_simulation

    cfg = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=6, nz=48),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=2.0, eta_cm1=1.0, ve_cms=1.25e7, DL_e_cm2s=0.0, DT_e_cm2s=0.0),
        numerics=NumericsConfig(t_end_ns=50.0, cfl=0.35, output_samples=50),
    )
    res = run_cpu_simulation(cfg)
    assert "manifest" in res.metadata, "SimulationResult.metadata missing 'manifest'"
    man = res.metadata["manifest"]
    for key in ("git_hash", "python_version", "packages", "backend", "config"):
        assert key in man, f"Manifest missing key {key!r}"
    assert "numpy" in man["packages"] and "numba" in man["packages"] and "scipy" in man["packages"]

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(cfg.to_json(), encoding="utf-8")
    out_npz = tmp_path / "run.npz"
    rc = simav_axisimetrico.main(["run", "--config", str(cfg_path), "--out", str(out_npz)])
    assert rc == 0
    arc = np.load(out_npz, allow_pickle=False)
    assert "manifest_json" in arc.files, "NPZ export missing 'manifest_json'"
    parsed = json.loads(str(arc["manifest_json"]))
    assert parsed["backend"] == "numba_cpu"
    assert "numpy" in parsed["packages"]
