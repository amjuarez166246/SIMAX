"""
Build script to compile the standalone Windows Setup Installer executables:
  1. dist/SIMAV_AXISIMETRICO_CPU_Installer_v<version>.exe
  2. dist/SIMAV_AXISIMETRICO_GPU_Installer_v<version>.exe

Audit A03 F1 guarantees:
  - Single version source: shared.__version__ (synchronized with pyproject.toml).
  - Payload ZIP built exclusively from `git archive <commit>` (never from the working tree).
  - Aborts if ANY file destined for the payload (not only .py) has uncommitted changes.
  - Records version, git_describe, git_hash, git_dirty=False, and per-file SHA-256 in
    installer_build_meta.json and installer_variant.json (-> .simav_installed).
  - Archives previous dist/*.exe installers into dist/archive/<prev>/ without deleting them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared import __version__ as APP_VERSION

INCLUDE_DIRS = ["shared", "cpu_version", "gpu_version", "gui", "simav_fit", "tests", "docs"]
INCLUDE_FILES = [
    "simav_axisimetrico.py",
    "pyproject.toml",
    "requirements-cpu.txt",
    "requirements-gpu.txt",
    "requirements-cpu.lock",
    "requirements-gpu.lock",
    "requirements-gpu-docker.lock",
    "environment-cpu.yml",
    "environment-gpu.yml",
    "Dockerfile.cpu",
    "Dockerfile.gpu",
    "docker-compose.yml",
    "README.md",
    "README_ES.md",
]


def _is_payload_path(rel_posix: str) -> bool:
    """Return True if a repository-relative POSIX path belongs to the installer payload."""
    p = Path(rel_posix)
    parts = p.parts
    if not parts:
        return False
    if any(seg in ("__pycache__", ".pytest_cache", "_to_delete") for seg in parts):
        return False
    if p.suffix in (".pyc", ".pyo"):
        return False
    if len(parts) == 1:
        name = parts[0]
        return (name in INCLUDE_FILES) or (name.startswith("simav") and name.endswith(".py"))
    return parts[0] in INCLUDE_DIRS


def _is_guarded_path(rel_posix: str) -> bool:
    """Return True if changes to rel_posix must abort an installer build (payload + packaging + root .py)."""
    if _is_payload_path(rel_posix):
        return True
    p = Path(rel_posix)
    parts = p.parts
    if not parts:
        return False
    if len(parts) == 1 and parts[0].lower().endswith(".py"):
        return True
    return parts[0] == "packaging"


def get_git_status(root: Path = ROOT_DIR, commit: str = "HEAD") -> dict:
    """Return commit hash (dereferencing annotated tags via ^{commit}), git describe,
    and any uncommitted payload/packaging files."""
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", f"{commit}^{{commit}}"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_hash = "unknown"

    try:
        git_describe = subprocess.check_output(
            ["git", "describe", "--tags", "--always", commit],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_describe = git_hash[:10] if git_hash != "unknown" else "unknown"

    dirty_payload_files: list[str] = []
    dirty_py_files: list[str] = []
    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for ln in status_out.splitlines():
            if not ln.strip():
                continue
            path_part = ln[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            path_part = path_part.strip('"').replace("\\", "/")
            if _is_guarded_path(path_part):
                dirty_payload_files.append(path_part)
                if path_part.lower().endswith(".py"):
                    dirty_py_files.append(path_part)
    except Exception:
        dirty_payload_files = ["<git-status-error>"]

    return {
        "git_hash": git_hash,
        "git_describe": git_describe,
        "git_dirty": len(dirty_payload_files) > 0,
        "dirty_payload_files": dirty_payload_files,
        "dirty_py_files": dirty_py_files,
    }


def assert_clean_payload_tree(root: Path = ROOT_DIR) -> dict:
    """Abort installer build if ANY file destined for the payload (or packaging/) has uncommitted changes."""
    info = get_git_status(root)
    if info["dirty_payload_files"]:
        joined = ", ".join(info["dirty_payload_files"])
        raise RuntimeError(
            f"Aborting installer build: uncommitted changes in payload files: {joined}"
        )
    return info


# Backward-compatible alias for R1 tests
assert_clean_python_tree = assert_clean_payload_tree


def build_variant_meta(
    variant: str,
    git_info: dict | None = None,
    *,
    commit: str = "HEAD",
    root: Path = ROOT_DIR,
) -> tuple[str, dict]:
    """Return (versioned_exe_base_name, installer_variant_meta) from shared.__version__ & git commit."""
    info = git_info if git_info is not None else get_git_status(root, commit=commit)
    ver = APP_VERSION
    if variant == "cpu":
        exe_name = f"SIMAV_AXISIMETRICO_CPU_Installer_v{ver}"
        meta = {
            "variant": "cpu",
            "app_name": "SIMAV_AXISIMETRICO (CPU)",
            "version": ver,
            "default_folder": "SIMAV_AXISIMETRICO_CPU",
            "requirements_file": "requirements-cpu.txt",
            "git_describe": info["git_describe"],
            "git_hash": info["git_hash"],
            "git_dirty": False,
        }
    elif variant == "gpu":
        exe_name = f"SIMAV_AXISIMETRICO_GPU_Installer_v{ver}"
        meta = {
            "variant": "gpu",
            "app_name": "SIMAV_AXISIMETRICO (GPU)",
            "version": ver,
            "default_folder": "SIMAV_AXISIMETRICO_GPU",
            "requirements_file": "requirements-gpu.txt",
            "git_describe": info["git_describe"],
            "git_hash": info["git_hash"],
            "git_dirty": False,
        }
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return exe_name, meta


def _create_payload_zip(
    out_zip: Path,
    git_info: dict | None = None,
    *,
    commit: str = "HEAD",
    root: Path = ROOT_DIR,
) -> dict:
    """Build deterministic payload ZIP exclusively from `git archive <commit>` with per-file SHA-256."""
    info = git_info if git_info is not None else get_git_status(root, commit=commit)
    file_sha256: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="simav_git_archive_") as arch_tmp:
        raw_archive = Path(arch_tmp) / "git_archive.zip"
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-o", str(raw_archive), commit],
            cwd=str(root),
            check=True,
        )
        with zipfile.ZipFile(raw_archive, "r") as src_zf, zipfile.ZipFile(
            out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as dst_zf:
            for member in sorted(src_zf.infolist(), key=lambda z: z.filename):
                if member.is_dir():
                    continue
                arcname = member.filename.replace("\\", "/")
                if not _is_payload_path(arcname):
                    continue
                data = src_zf.read(member.filename)
                file_sha256[arcname] = hashlib.sha256(data).hexdigest()
                dst_zf.writestr(arcname, data)

            build_meta = {
                "app": "SIMAV_AXISIMETRICO",
                "version": APP_VERSION,
                "git_describe": info["git_describe"],
                "git_hash": info["git_hash"],
                "git_dirty": False,
                "file_sha256": file_sha256,
            }
            dst_zf.writestr("installer_build_meta.json", json.dumps(build_meta, indent=2, sort_keys=True))

    return build_meta


def _archive_previous_installers(dist_dir: Path, current_version: str) -> list[Path]:
    """Move older dist/SIMAV_AXISIMETRICO_*_Installer*.exe into dist/archive/<prev>/ without deleting."""
    archived: list[Path] = []
    if not dist_dir.exists():
        return archived
    for exe in sorted(dist_dir.glob("SIMAV_AXISIMETRICO_*_Installer*.exe")):
        if f"_v{current_version}.exe" in exe.name:
            continue
        m = re.search(r"_v([0-9]+\.[0-9]+\.[0-9]+)\.exe$", exe.name)
        prev_label = f"v{m.group(1)}" if m else "pre-v1.4.0"
        arch_dir = dist_dir / "archive" / prev_label
        arch_dir.mkdir(parents=True, exist_ok=True)
        dst = arch_dir / exe.name
        shutil.move(str(exe), str(dst))
        archived.append(dst)
    return archived


def build_variant(
    variant: str,
    staging_dir: Path,
    payload_zip: Path,
    git_info: dict | None = None,
    *,
    commit: str = "HEAD",
) -> Path:
    exe_name, meta = build_variant_meta(variant, git_info=git_info, commit=commit, root=ROOT_DIR)

    meta_path = staging_dir / f"installer_variant_{variant}.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    bundle_meta = staging_dir / "installer_variant.json"
    shutil.copy2(meta_path, bundle_meta)

    work_dir = staging_dir / f"build_{variant}"
    spec_dir = staging_dir / f"spec_{variant}"
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    sep = ";" if os.name == "nt" else ":"
    exclude_args = []
    for mod in (
        "shared", "numpy", "scipy", "numba", "llvmlite", "tensorflow", "torch",
        "matplotlib", "pandas", "plotly", "streamlit", "pytest", "PIL", "sympy", "pyarrow",
    ):
        exclude_args.extend(["--exclude-module", mod])
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name", exe_name,
        "--distpath", str(DIST_DIR),
        "--workpath", str(work_dir),
        "--specpath", str(spec_dir),
        *exclude_args,
        "--add-data", f"{payload_zip}{sep}.",
        "--add-data", f"{bundle_meta}{sep}.",
        str(ROOT_DIR / "packaging" / "installer_gui.py"),
    ]
    print(f"\nBuilding {exe_name}.exe (v{meta['version']}, git {meta['git_hash'][:10]}) ...")
    subprocess.run(cmd, check=True)
    exe_path = DIST_DIR / f"{exe_name}.exe"
    print(f"Built: {exe_path} ({exe_path.stat().st_size / (1024*1024):.2f} MB)")
    return exe_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build SIMAV_AXISIMETRICO Windows installers from git archive")
    parser.add_argument("--commit", type=str, default="HEAD", help="Git commit or tag to archive (default: HEAD)")
    args = parser.parse_args(argv)

    git_info = assert_clean_payload_tree(ROOT_DIR)
    if args.commit != "HEAD":
        git_info = get_git_status(ROOT_DIR, commit=args.commit)

    archived = _archive_previous_installers(DIST_DIR, APP_VERSION)
    for ap in archived:
        print(f"Archived previous installer -> {ap}")

    with tempfile.TemporaryDirectory(prefix="simav_axisimetrico_build_") as tmp:
        staging = Path(tmp)
        payload_zip = staging / "simav_axisimetrico_payload.zip"
        print(
            f"Packing SIMAV_AXISIMETRICO v{APP_VERSION} payload via git archive "
            f"({args.commit} -> {git_info['git_hash'][:10]})..."
        )
        bmeta = _create_payload_zip(payload_zip, git_info=git_info, commit=args.commit, root=ROOT_DIR)
        print(f"Payload size: {payload_zip.stat().st_size / 1024:.1f} KB ({len(bmeta['file_sha256'])} files)")
        build_variant("cpu", staging, payload_zip, git_info=git_info, commit=args.commit)
        build_variant("gpu", staging, payload_zip, git_info=git_info, commit=args.commit)
    print("\nAll Windows installers built successfully in:", DIST_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
