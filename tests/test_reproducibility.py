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
    """Audit P7 (M7) & Re-audit R7: lock files per edition exist with pinned core deps,
    and every version pinned in Dockerfile.gpu (including its TensorFlow base image)
    matches the exact lockfile that Dockerfile.gpu installs."""
    import re

    for fname in ("requirements-cpu.lock", "requirements-gpu.lock"):
        p = ROOT / fname
        assert p.exists(), f"Missing lock file: {fname}"
        txt = p.read_text(encoding="utf-8")
        for pkg in ("numpy==", "scipy==", "numba==", "tensorflow"):
            assert pkg in txt, f"{fname} missing pinned {pkg}"

    dock_gpu = (ROOT / "Dockerfile.gpu").read_text(encoding="utf-8")

    # Parse FROM tensorflow/tensorflow:<ver>-gpu
    m_from = re.search(r"FROM\s+tensorflow/tensorflow:([0-9]+\.[0-9]+\.[0-9]+)-gpu", dock_gpu)
    assert m_from is not None, "Dockerfile.gpu must specify a pinned tensorflow/tensorflow:<ver>-gpu base image"
    tf_base_ver = m_from.group(1)

    # Dockerfile.gpu must install directly from a lockfile (-r requirements-*.lock)
    m_lock = re.search(r"pip\s+install[^\n]*-r\s+(requirements-[A-Za-z0-9_.-]+\.lock)", dock_gpu)
    assert m_lock is not None, "Dockerfile.gpu must install packages directly from a pinned requirements-*.lock file"
    installed_lock = m_lock.group(1)
    lock_path = ROOT / installed_lock
    assert lock_path.exists(), f"Dockerfile.gpu references missing lockfile: {installed_lock}"
    lock_txt = lock_path.read_text(encoding="utf-8")

    # Parse all pinned package==ver entries from a lockfile
    def _parse_lock(path: Path) -> dict[str, str]:
        pins: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pkg_part = line.split(";", 1)[0].strip()
            m_pin = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==([A-Za-z0-9_.-]+)$", pkg_part)
            if m_pin:
                pins[m_pin.group(1).lower()] = m_pin.group(2)
        return pins

    # Audit A03 F6: Dockerfile.gpu installs requirements-gpu-docker.lock (excluding tensorflow[and-cuda])
    # while its FROM tensorflow/tensorflow:<ver>-gpu matches requirements-gpu.lock's tensorflow pin.
    assert installed_lock == "requirements-gpu-docker.lock", (
        f"Dockerfile.gpu should install requirements-gpu-docker.lock to avoid redownloading CUDA, got {installed_lock}"
    )
    gpu_lock_pins = _parse_lock(ROOT / "requirements-gpu.lock")
    lock_pins = _parse_lock(lock_path)

    assert "tensorflow" not in lock_pins, (
        "requirements-gpu-docker.lock must exclude tensorflow so Docker does not redownload CUDA wheels"
    )
    assert "tensorflow" in gpu_lock_pins, "requirements-gpu.lock must pin tensorflow=="
    assert gpu_lock_pins["tensorflow"] == tf_base_ver, (
        f"Dockerfile.gpu base image TF {tf_base_ver} != requirements-gpu.lock TF {gpu_lock_pins['tensorflow']}"
    )
    expected_non_tf = {k: v for k, v in gpu_lock_pins.items() if k != "tensorflow"}
    assert lock_pins == expected_non_tf, (
        f"requirements-gpu-docker.lock pins {lock_pins} != non-TF pins of requirements-gpu.lock {expected_non_tf}"
    )
    assert "numpy" in lock_pins, f"{installed_lock} must pin numpy=="

    # Any explicit package version pin inside Dockerfile.gpu RUN lines must also match the lockfile
    for m_spec in re.finditer(r'["\']([A-Za-z0-9_.-]+)\s*(==|>=|<=|<|>)\s*([0-9][0-9A-Za-z_.-]*)', dock_gpu):
        pkg_name = m_spec.group(1).lower()
        op = m_spec.group(2)
        ver = m_spec.group(3)
        assert op == "==" and lock_pins.get(pkg_name) == ver, (
            f"Dockerfile.gpu pin {pkg_name}{op}{ver} conflicts with {installed_lock} "
            f"({pkg_name}=={lock_pins.get(pkg_name)})"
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


def test_r1_installer_payload_git_hash_and_dirty_guard(tmp_path):
    """Re-audit R1: payload builder includes simav_axisimetrico.py, shared/reference_1d.py,
    current HEAD git_hash in metadata and payload, aborts on dirty .py files, and manuals match exe names."""
    import importlib.util
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "simav_build_installers", ROOT / "packaging" / "build_installers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    head_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
    ).strip()

    assert hasattr(mod, "get_git_status"), "build_installers missing get_git_status()"
    assert hasattr(mod, "assert_clean_python_tree"), "build_installers missing assert_clean_python_tree()"
    assert hasattr(mod, "build_variant_meta"), "build_installers missing build_variant_meta()"

    git_info = mod.get_git_status(ROOT)
    assert git_info["git_hash"] == head_hash
    assert isinstance(git_info["git_dirty"], bool)

    cpu_exe, cpu_meta = mod.build_variant_meta("cpu", git_info=git_info)
    gpu_exe, gpu_meta = mod.build_variant_meta("gpu", git_info=git_info)
    assert cpu_exe.startswith("SIMAV_AXISIMETRICO_CPU_Installer")
    assert gpu_exe.startswith("SIMAV_AXISIMETRICO_GPU_Installer")
    for m in (cpu_meta, gpu_meta):
        assert m["git_hash"] == head_hash
        assert "git_dirty" in m

    payload_zip = tmp_path / "simav_axisimetrico_payload.zip"
    mod._create_payload_zip(payload_zip, git_info=git_info)
    with zipfile.ZipFile(payload_zip, "r") as zf:
        names = set(zf.namelist())
        assert "simav_axisimetrico.py" in names
        assert "shared/reference_1d.py" in names or "shared\\reference_1d.py" in names
        assert "installer_build_meta.json" in names
        pmeta = json.loads(zf.read("installer_build_meta.json").decode("utf-8"))
        assert pmeta["git_hash"] == head_hash
        assert "git_dirty" in pmeta

    # Verify dirty .py guard aborts in an isolated temp git repo
    dirty_repo = tmp_path / "dirty_repo"
    dirty_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(dirty_repo), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(dirty_repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(dirty_repo), check=True)
    (dirty_repo / "sample.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.py"], cwd=str(dirty_repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(dirty_repo), check=True)
    # Clean repo passes
    mod.assert_clean_python_tree(dirty_repo)
    # Modified .py triggers RuntimeError
    (dirty_repo / "sample.py").write_text("x = 2\n", encoding="utf-8")
    try:
        mod.assert_clean_python_tree(dirty_repo)
    except RuntimeError as exc:
        assert "sample.py" in str(exc)
    else:
        raise AssertionError("assert_clean_python_tree did not abort on dirty .py file")

    # Verify EN and ES migration manuals match exact generated exe filenames
    for doc_rel in (
        "docs/SIMAV_AXISIMETRICO_Migration_and_Deployment_Guide.tex",
        "docs/es/Guia_Migracion_e_Instalacion_SIMAV_AXISIMETRICO.tex",
    ):
        txt = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert "SIMAV_AXISIMETRICO_CPU_Installer.exe" in txt or "SIMAV\\_AXISIMETRICO\\_CPU\\_Installer.exe" in txt
        assert "SIMAV_AXISIMETRICO_GPU_Installer.exe" in txt or "SIMAV\\_AXISIMETRICO\\_GPU\\_Installer.exe" in txt
        assert "Simav3D_CPU_Installer.exe" not in txt
        assert "Simav3D_GPU_Installer.exe" not in txt


def test_a03_f1_git_archive_payload_and_single_version(tmp_path):
    """Audit A03 F1: single __version__ synced with pyproject/manifest/CLI, payload built from
    git archive <commit> (ignoring working-tree edits), dirty non-.py payload file aborts build,
    per-file SHA-256 and git_dirty=False recorded, and versioned installer names used."""
    import hashlib
    import importlib.util
    import tomllib
    import zipfile
    import shared
    from shared.config import SimulationConfig
    from shared.manifest import build_run_manifest

    # 1. Single source of version across shared.__version__, pyproject.toml, manifest, and CLI --version
    assert hasattr(shared, "__version__"), "shared.__init__ missing __version__"
    pyproj_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert shared.__version__ == pyproj_ver, f"shared.__version__ ({shared.__version__}) != pyproject ({pyproj_ver})"

    man = build_run_manifest(SimulationConfig(), "numba_cpu")
    assert man.get("version") == shared.__version__

    cli_ver = subprocess.run(
        [sys.executable, str(ROOT / "simav_axisimetrico.py"), "--version"],
        capture_output=True, text=True, timeout=30,
    )
    assert cli_ver.returncode == 0
    assert shared.__version__ in (cli_ver.stdout + cli_ver.stderr)

    # 2. Load build_installers and test git archive isolation + non-.py dirty guard in temp repo
    spec = importlib.util.spec_from_file_location(
        "simav_build_installers_f1", ROOT / "packaging" / "build_installers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    cpu_exe, cpu_meta = mod.build_variant_meta("cpu")
    gpu_exe, gpu_meta = mod.build_variant_meta("gpu")
    assert cpu_exe == f"SIMAV_AXISIMETRICO_CPU_Installer_v{shared.__version__}"
    assert gpu_exe == f"SIMAV_AXISIMETRICO_GPU_Installer_v{shared.__version__}"
    assert cpu_meta["version"] == shared.__version__
    assert gpu_meta["version"] == shared.__version__

    repo = tmp_path / "f1_repo"
    (repo / "shared" / "gas_data").mkdir(parents=True)
    (repo / "simav_axisimetrico.py").write_text("print('ok')\n", encoding="utf-8")
    committed_json = '{"table": "committed_v1"}\n'
    (repo / "shared" / "gas_data" / "sample.json").write_text(committed_json, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)
    subprocess.run(["git", "tag", "v1.4.0-test"], cwd=str(repo), check=True)
    commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()

    # Clean tree passes
    mod.assert_clean_payload_tree(repo)

    # Modify a non-.py file in shared/gas_data/ in working tree
    (repo / "shared" / "gas_data" / "sample.json").write_text('{"table": "DIRTY_EDIT"}\n', encoding="utf-8")

    # Build guard MUST abort on dirty .json in shared/gas_data/
    try:
        mod.assert_clean_payload_tree(repo)
    except RuntimeError as exc:
        assert "sample.json" in str(exc)
    else:
        raise AssertionError("assert_clean_payload_tree did not abort on dirty shared/gas_data/sample.json")

    # Payload built from git archive HEAD MUST NOT contain working-tree edit and MUST include SHA-256 + git_dirty=False
    out_zip = tmp_path / "payload_f1.zip"
    mod._create_payload_zip(out_zip, commit="HEAD", root=repo)
    with zipfile.ZipFile(out_zip, "r") as zf:
        packed_json = zf.read("shared/gas_data/sample.json").decode("utf-8")
        assert packed_json == committed_json, "Payload leaked uncommitted working-tree JSON edit!"
        meta = json.loads(zf.read("installer_build_meta.json").decode("utf-8"))
        assert meta["version"] == shared.__version__
        assert meta["git_hash"] == commit_hash
        assert meta["git_describe"] == "v1.4.0-test"
        assert meta["git_dirty"] is False
        assert "file_sha256" in meta
        exp_sha = hashlib.sha256(committed_json.encode("utf-8")).hexdigest()
        assert meta["file_sha256"]["shared/gas_data/sample.json"] == exp_sha


def test_a04_g9_commit_sha_gui_autoload_errors_and_transverse_dt(tmp_path):
    """G9:
    1. build_installers.get_git_status(commit=<annotated_tag>) resolves to commit SHA (^{commit}),
       NOT annotated tag object SHA.
    2. gui.app._autoload_gas_tables reports failed JSON gas-packs instead of swallowing exceptions,
       while still loading valid siblings.
    3. ForwardModel in transverse_volume geometry defaults couple_dt_to_dl=False (preserving DT_e)
       and emits a UserWarning when fitting DL.
    4. README.md, README_ES.md, and Criterios_Tablas_de_Gas.md document GUI vs CLI autoload & SIMAV-Fit."""
    import importlib.util
    import warnings
    from shared.config import LaserCathodeConfig, SimulationConfig, SwarmConfig
    from shared.lxcat import GAS_TABLE_PROVENANCE, GasProvenance, save_gas_table_json
    from shared.swarm_presets import GAS_SWARM_TABLES
    from simav_fit.model import ForwardModel, apply_params_to_config

    # 1. Annotated tag v1.5.0-simav-fit must resolve to commit SHA (d93bd18...), not tag object SHA
    spec = importlib.util.spec_from_file_location(
        "simav_build_installers_g9", ROOT / "packaging" / "build_installers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    expected_commit = subprocess.check_output(
        ["git", "rev-parse", "v1.5.0-simav-fit^{commit}"], cwd=str(ROOT), text=True
    ).strip()
    git_info_tag = mod.get_git_status(ROOT, commit="v1.5.0-simav-fit")
    assert git_info_tag["git_hash"] == expected_commit, (
        f"G9: get_git_status on annotated tag returned {git_info_tag['git_hash']} != commit {expected_commit}"
    )

    # 2. GUI _autoload_gas_tables reports failed gas-pack without hiding error or aborting valid siblings
    from gui.app import _autoload_gas_tables

    good_tbl = GAS_SWARM_TABLES["SF6"]
    good_tbl_copy = type(good_tbl)(
        name="G9_GOOD_GAS",
        description=good_tbl.description,
        en_td=good_tbl.en_td.copy(),
        alpha_over_N_e21=good_tbl.alpha_over_N_e21.copy(),
        eta_over_N_e21=good_tbl.eta_over_N_e21.copy(),
        ve_ms=good_tbl.ve_ms.copy(),
        DL_N_e24=good_tbl.DL_N_e24.copy(),
        DT_N_e24=good_tbl.DT_N_e24.copy(),
        K0_p_cm2Vs=good_tbl.K0_p_cm2Vs,
        K0_nu_cm2Vs=good_tbl.K0_nu_cm2Vs,
        K0_ns_cm2Vs=good_tbl.K0_ns_cm2Vs,
        default_en_td=good_tbl.default_en_td,
        source="unverified",
    )
    save_gas_table_json(tmp_path / "01_good.json", good_tbl_copy, GasProvenance(verification_status="unverified"))
    (tmp_path / "02_broken.json").write_text("{not valid json!!!", encoding="utf-8")

    errs: list = []
    try:
        loaded = _autoload_gas_tables(tmp_path, errors_out=errs)
        assert "G9_GOOD_GAS" in loaded
        assert len(errs) == 1 and errs[0][0] == "02_broken.json" and len(errs[0][1]) > 0
    finally:
        GAS_SWARM_TABLES.pop("G9_GOOD_GAS", None)
        GAS_TABLE_PROVENANCE.pop("G9_GOOD_GAS", None)

    # 3. SIMAV-Fit transverse geometry defaults couple_dt_to_dl=False and warns
    cfg_tr = SimulationConfig(
        laser=LaserCathodeConfig(excitation_mode="transverse_volume"),
        swarm=SwarmConfig(DL_e_cm2s=1.0e4, DT_e_cm2s=2.5e4),
    )
    with warnings.catch_warnings(record=True) as w_tr:
        warnings.simplefilter("always")
        m_tr = ForwardModel(cfg_tr, ("ve", "DL"))
    assert m_tr.couple_dt_to_dl is False
    assert any("DT_e" in str(w.message) or "transverse" in str(w.message).lower() for w in w_tr)
    cfg_upd, _ = apply_params_to_config(cfg_tr, {"DL": 1.8e4}, couple_dt_to_dl=m_tr.couple_dt_to_dl)
    assert cfg_upd.swarm.DL_e_cm2s == 1.8e4
    assert cfg_upd.swarm.DT_e_cm2s == 2.5e4

    # Axial geometry keeps couple_dt_to_dl=True by default
    cfg_ax = SimulationConfig(laser=LaserCathodeConfig(excitation_mode="axial_cathode"))
    m_ax = ForwardModel(cfg_ax, ("ve", "DL"))
    assert m_ax.couple_dt_to_dl is True

    # 4. README.md, README_ES.md, and Criterios_Tablas_de_Gas.md updated
    for doc_rel in ("README.md", "README_ES.md"):
        txt = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert "SIMAV-Fit" in txt
        assert "ESTRUCTURA_DEL_PROYECTO.md" in txt
        assert "LXCat" in txt
        assert "overwrite=True" in txt
    crit_txt = (ROOT / "docs" / "es" / "Criterios_Tablas_de_Gas.md").read_text(encoding="utf-8")
    assert "overwrite=True" in crit_txt
