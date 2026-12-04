"""
Build script to compile the standalone Windows Setup Installer executables:
  1. dist/SIMAV_AXISIMETRICO_CPU_Installer.exe
  2. dist/SIMAV_AXISIMETRICO_GPU_Installer.exe

Uses PyInstaller (--onefile --windowed) to bundle:
  - packaging/installer_gui.py (interactive Tkinter setup wizard + --silent CLI mode)
  - simav_axisimetrico_payload.zip (complete clean source tree + Dockerfiles + requirements)
  - installer_variant.json (CPU vs GPU edition metadata)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"

INCLUDE_DIRS = ["shared", "cpu_version", "gpu_version", "gui", "tests", "docs"]
INCLUDE_FILES = [
    "simav_axisimetrico.py",
    "pyproject.toml",
    "requirements-cpu.txt",
    "requirements-gpu.txt",
    "requirements-cpu.lock",
    "requirements-gpu.lock",
    "environment-cpu.yml",
    "environment-gpu.yml",
    "Dockerfile.cpu",
    "Dockerfile.gpu",
    "docker-compose.yml",
    "README.md",
    "README_ES.md",
]


def _create_payload_zip(out_zip: Path) -> None:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        added = set()
        for rel_file in INCLUDE_FILES:
            fp = ROOT_DIR / rel_file
            if fp.exists():
                zf.write(fp, arcname=rel_file)
                added.add(rel_file)
        for fp in ROOT_DIR.glob("simav*.py"):
            if fp.name not in added and fp.is_file():
                zf.write(fp, arcname=fp.name)
                added.add(fp.name)
        for rel_dir in INCLUDE_DIRS:
            dp = ROOT_DIR / rel_dir
            if not dp.exists():
                continue
            for p in dp.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
                    zf.write(p, arcname=str(p.relative_to(ROOT_DIR)))


def build_variant(variant: str, staging_dir: Path, payload_zip: Path) -> Path:
    if variant == "cpu":
        exe_name = "SIMAV_AXISIMETRICO_CPU_Installer"
        meta = {
            "variant": "cpu",
            "app_name": "SIMAV_AXISIMETRICO (CPU)",
            "version": "1.2.0",
            "default_folder": "SIMAV_AXISIMETRICO_CPU",
            "requirements_file": "requirements-cpu.txt",
        }
    elif variant == "gpu":
        exe_name = "SIMAV_AXISIMETRICO_GPU_Installer"
        meta = {
            "variant": "gpu",
            "app_name": "SIMAV_AXISIMETRICO (GPU)",
            "version": "1.2.0",
            "default_folder": "SIMAV_AXISIMETRICO_GPU",
            "requirements_file": "requirements-gpu.txt",
        }
    else:
        raise ValueError(f"Unknown variant: {variant}")

    meta_path = staging_dir / f"installer_variant_{variant}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    bundle_meta = staging_dir / "installer_variant.json"
    shutil.copy2(meta_path, bundle_meta)

    work_dir = staging_dir / f"build_{variant}"
    spec_dir = staging_dir / f"spec_{variant}"
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    sep = ";" if os.name == "nt" else ":"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name", exe_name,
        "--distpath", str(DIST_DIR),
        "--workpath", str(work_dir),
        "--specpath", str(spec_dir),
        "--add-data", f"{payload_zip}{sep}.",
        "--add-data", f"{bundle_meta}{sep}.",
        str(ROOT_DIR / "packaging" / "installer_gui.py"),
    ]
    print(f"\nBuilding {exe_name}.exe ...")
    subprocess.run(cmd, check=True)
    exe_path = DIST_DIR / f"{exe_name}.exe"
    print(f"Built: {exe_path} ({exe_path.stat().st_size / (1024*1024):.2f} MB)")
    return exe_path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="simav_axisimetrico_build_") as tmp:
        staging = Path(tmp)
        payload_zip = staging / "simav_axisimetrico_payload.zip"
        print("Packing SIMAV_AXISIMETRICO payload archive...")
        _create_payload_zip(payload_zip)
        print(f"Payload size: {payload_zip.stat().st_size / 1024:.1f} KB")
        build_variant("cpu", staging, payload_zip)
        build_variant("gpu", staging, payload_zip)
    print("\nAll Windows installers built successfully in:", DIST_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
