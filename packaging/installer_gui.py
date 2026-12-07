"""
SIMAV_AXISIMETRICO — Windows Setup Installer Wizard (CPU & GPU Editions).

Compiled into standalone executables:
  - dist/SIMAV_AXISIMETRICO_CPU_Installer.exe   (ASUS Zenbook DUO UX8407 & standard Windows PCs)
  - dist/SIMAV_AXISIMETRICO_GPU_Installer.exe   (NVIDIA CUDA GPU workstations — native + WSL2/Docker CUDA)

Supports:
  - Interactive Tkinter GUI wizard (default when double-clicked)
  - Unattended CLI silent mode:
      SIMAV_AXISIMETRICO_CPU_Installer.exe --silent --install-dir "C:\\SIMAV_AXISIMETRICO_CPU" [--no-pip] [--no-shortcuts]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path


def _resource_path(rel_name: str) -> Path:
    """Resolve embedded resource path for both PyInstaller onefile (_MEIPASS) and dev runs."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / rel_name


def _read_repo_version() -> str:
    """Read version from pyproject.toml without importing scientific packages into PyInstaller."""
    import re

    pyproj = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproj.exists():
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    return "1.4.0"


def _load_variant_meta() -> dict:
    meta_file = _resource_path("installer_variant.json")
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    fallback_ver = _read_repo_version()
    return {
        "variant": "cpu",
        "app_name": "SIMAV_AXISIMETRICO (CPU)",
        "version": fallback_ver,
        "default_folder": "SIMAV_AXISIMETRICO_CPU",
        "requirements_file": "requirements-cpu.txt",
    }


def _find_system_python() -> str | None:
    """Locate a tested host Python interpreter (3.11–3.14; avoiding frozen sys.executable)."""
    candidates = []
    # Check py launcher first on Windows (prefer tested Python versions)
    py_exe = shutil.which("py")
    if py_exe:
        for ver in ("-3.12", "-3.13", "-3.14", "-3.11"):
            try:
                out = subprocess.check_output(
                    [py_exe, ver, "-c", "import sys; print(sys.executable)"],
                    stderr=subprocess.DEVNULL, text=True, timeout=5,
                ).strip()
                if out and Path(out).exists():
                    candidates.append(out)
                    break
            except Exception:
                pass
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found and "WindowsApps" not in found:
            candidates.append(found)
    if not getattr(sys, "frozen", False):
        candidates.append(sys.executable)
    for c in candidates:
        try:
            ver_out = subprocess.check_output(
                [c, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                stderr=subprocess.DEVNULL, text=True, timeout=5,
            ).strip()
            maj, mn = map(int, ver_out.split("."))
            if (3, 11) <= (maj, mn) <= (3, 14):
                return c
        except Exception:
            continue
    return None


def _resolve_windows_desktop() -> Path:
    """Resolve the active Windows Desktop folder (handles OneDrive Known-Folder-Move)."""
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        if out and Path(out).exists():
            return Path(out)
    except Exception:
        pass
    return Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"


def _detect_nvidia_gpu() -> str | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def _create_windows_shortcut(
    lnk_path: Path, target: str, arguments: str, workdir: str, description: str, log_cb=print
) -> None:
    """Create a native Windows .lnk shortcut via PowerShell using env vars (safe for apostrophes/spaces)."""
    env = os.environ.copy()
    env["SIMAV_LNK_PATH"] = str(lnk_path)
    env["SIMAV_TARGET"] = str(target)
    env["SIMAV_ARGS"] = str(arguments)
    env["SIMAV_WORKDIR"] = str(workdir)
    env["SIMAV_DESC"] = str(description)
    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        "$sc = $ws.CreateShortcut($env:SIMAV_LNK_PATH); "
        "$sc.TargetPath = $env:SIMAV_TARGET; "
        "$sc.Arguments = $env:SIMAV_ARGS; "
        "$sc.WorkingDirectory = $env:SIMAV_WORKDIR; "
        "$sc.Description = $env:SIMAV_DESC; "
        "$sc.Save()"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 and res.stderr:
        log_cb(f"WARNING: Failed to create shortcut {lnk_path}: {res.stderr.strip()}")


def perform_install(
    install_dir: Path,
    meta: dict,
    install_deps: bool = True,
    create_shortcuts: bool = True,
    run_selftest: bool = True,
    log_cb=print,
) -> bool:
    """Execute complete SIMAV_AXISIMETRICO installation cleanly."""
    variant = meta["variant"]
    app_name = meta["app_name"]
    payload_zip = _resource_path("simav_axisimetrico_payload.zip")
    if not payload_zip.exists():
        log_cb(f"ERROR: Embedded payload archive not found at {payload_zip}")
        return False

    log_cb(f"=== Installing {app_name} v{meta['version']} ===")
    log_cb(f"Target directory: {install_dir}")

    # Safety check (Audit m11): refuse non-empty directory unless it bears our installer marker
    marker_file = install_dir / ".simav_installed"
    if install_dir.exists() and any(install_dir.iterdir()) and not marker_file.exists():
        log_cb(
            f"ERROR: Target directory '{install_dir}' is not empty and was not created by this installer. "
            "Choose a new or empty folder to protect existing files."
        )
        return False

    install_dir.mkdir(parents=True, exist_ok=True)
    marker_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Extract source payload
    log_cb("[1/5] Extracting SIMAV_AXISIMETRICO simulation suite...")
    with zipfile.ZipFile(payload_zip, "r") as zf:
        zf.extractall(install_dir)
    log_cb("      Extracted shared/, cpu_version/, gpu_version/, gui/, tests/, Dockerfiles.")

    # 2. Detect Python & build isolated venv
    venv_dir = install_dir / ".venv"
    venv_python = venv_dir / "Scripts" / "python.exe"
    sys_py = _find_system_python()

    if install_deps:
        if not sys_py:
            log_cb("ERROR: Python 3.11+ not found on PATH. Please install Python 3.12 from python.org and re-run.")
            return False
        log_cb(f"[2/5] Creating isolated virtual environment using {sys_py}...")
        subprocess.run([sys_py, "-m", "venv", str(venv_dir)], check=True)
        log_cb(f"[3/5] Installing {variant.upper()} dependencies ({meta['requirements_file']})...")
        req_path = install_dir / meta["requirements_file"]
        subprocess.run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run([str(venv_python), "-m", "pip", "install", "-r", str(req_path)], check=True)
    else:
        log_cb("[2/5] Skipped virtual environment creation (--no-pip mode).")
        log_cb("[3/5] Skipped dependency installation.")

    py_launcher_ref = str(venv_python) if venv_python.exists() else (sys_py or "python")

    # 3. Create Windows batch launchers, GPU CUDA helpers, and Uninstaller
    log_cb("[4/5] Generating launchers, GPU scripts, and uninstaller...")
    gui_bat = install_dir / "Launch_SIMAV_AXISIMETRICO_GUI.bat"
    gui_bat.write_text(
        "@echo off\r\n"
        f"cd /d \"{install_dir}\"\r\n"
        f"\"{py_launcher_ref}\" simav_axisimetrico.py gui\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    cli_bat = install_dir / "simav_axisimetrico_cli.bat"
    cli_bat.write_text(
        "@echo off\r\n"
        f"cd /d \"{install_dir}\"\r\n"
        f"\"{py_launcher_ref}\" simav_axisimetrico.py %*\r\n",
        encoding="utf-8",
    )

    if variant == "gpu":
        # Generate WSL2 CUDA installer & Docker GPU launcher for Windows NVIDIA machines
        wsl_sh = install_dir / "setup_wsl2_cuda.sh"
        wsl_sh.write_text(
            "#!/usr/bin/env bash\n"
            "set -e\n"
            "echo '=== SIMAV_AXISIMETRICO GPU (WSL2 + NVIDIA CUDA 12) Setup ==='\n"
            "python3 -m venv .venv_wsl_gpu\n"
            "source .venv_wsl_gpu/bin/activate\n"
            "pip install --upgrade pip\n"
            "pip install -r requirements-gpu.txt\n"
            "python simav_axisimetrico.py info\n"
            "echo 'Run GUI with: source .venv_wsl_gpu/bin/activate && python simav_axisimetrico.py gui'\n",
            encoding="utf-8",
        )
        docker_bat = install_dir / "Launch_SIMAV_AXISIMETRICO_GPU_Docker.bat"
        docker_bat.write_text(
            "@echo off\r\n"
            f"cd /d \"{install_dir}\"\r\n"
            "echo Launching SIMAV_AXISIMETRICO NVIDIA CUDA GPU Container on http://localhost:8502 ...\r\n"
            "docker compose up --build simav-axisimetrico-gpu\r\n"
            "pause\r\n",
            encoding="utf-8",
        )

    uninstall_bat = install_dir / "Uninstall_SIMAV_AXISIMETRICO.bat"
    uninstall_bat.write_text(
        "@echo off\r\n"
        f"echo Uninstalling {app_name} from {install_dir}...\r\n"
        f"del /q \"%USERPROFILE%\\Desktop\\{app_name}.lnk\" 2>nul\r\n"
        f"rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\{app_name}\" 2>nul\r\n"
        "cd /d \"%TEMP%\"\r\n"
        f"rmdir /s /q \"{install_dir}\"\r\n"
        "echo Uninstall complete.\r\n"
        "pause\r\n",
        encoding="utf-8",
    )

    if create_shortcuts and platform.system() == "Windows":
        desktop = _resolve_windows_desktop()
        if desktop.exists():
            _create_windows_shortcut(
                desktop / f"{app_name}.lnk",
                str(gui_bat), "", str(install_dir),
                f"Launch {app_name} — ICF-UNAM 2D Pulsed Townsend Simulator",
                log_cb=log_cb,
            )
        start_menu = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / app_name
        try:
            start_menu.mkdir(parents=True, exist_ok=True)
            _create_windows_shortcut(
                start_menu / f"{app_name}.lnk",
                str(gui_bat), "", str(install_dir), f"Launch {app_name}",
                log_cb=log_cb,
            )
            _create_windows_shortcut(
                start_menu / f"Uninstall {app_name}.lnk",
                str(uninstall_bat), "", str(install_dir), f"Uninstall {app_name}",
                log_cb=log_cb,
            )
        except Exception as exc:
            log_cb(f"WARNING: Could not create Start Menu shortcuts: {exc}")

    # 4. Optional post-install self-test
    if run_selftest and venv_python.exists():
        log_cb("[5/5] Running post-install physics self-test...")
        res = subprocess.run(
            [str(venv_python), "simav_axisimetrico.py", "info"],
            cwd=str(install_dir),
            capture_output=True, text=True,
        )
        for line in res.stdout.splitlines():
            log_cb("      " + line)
        if res.returncode != 0:
            log_cb("WARNING: Self-test returned non-zero status.")
    else:
        log_cb("[5/5] Installation files finalized.")

    log_cb(f"\nSUCCESS! {app_name} installed to: {install_dir}")
    log_cb(f"Launch GUI: {gui_bat}")
    return True


def run_gui_wizard(meta: dict) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    root = tk.Tk()
    root.title(f"{meta['app_name']} v{meta['version']} — Setup Wizard")
    root.geometry("680x520")
    root.resizable(False, False)

    local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    default_dir = str(local_app / meta["default_folder"])

    header = tk.Frame(root, bg="#1B365D", height=74)
    header.pack(fill="x")
    tk.Label(
        header, text=f"{meta['app_name']}",
        fg="white", bg="#1B365D", font=("Segoe UI", 15, "bold"),
    ).pack(anchor="w", padx=18, pady=(12, 2))
    tk.Label(
        header, text="2D Axisymmetric Pulsed Townsend (TRT) Simulation Suite | ICF-UNAM",
        fg="#D0E1F9", bg="#1B365D", font=("Segoe UI", 9),
    ).pack(anchor="w", padx=18, pady=(0, 10))

    body = tk.Frame(root, padx=18, pady=12)
    body.pack(fill="both", expand=True)

    # Hardware detection box
    gpu_info = _detect_nvidia_gpu()
    sys_py = _find_system_python()
    hw_text = (
        f"Host OS: {platform.system()} {platform.release()} | CPU Logical Cores: {os.cpu_count()}\n"
        f"Python 3.11+ detected: {sys_py if sys_py else 'NOT FOUND (install Python 3.12 from python.org)'}\n"
        f"NVIDIA GPU detected:   {gpu_info if gpu_info else 'None (CPU mode / WSL2-Docker CUDA ready)'}"
    )
    if meta["variant"] == "gpu":
        hw_text += "\nNote: GPU Edition creates local GUI + one-click WSL2 CUDA & Docker GPU launchers."
    tk.Label(body, text=hw_text, justify="left", bg="#F2F4F8", relief="groove", padx=10, pady=8, font=("Consolas", 8.5)).pack(fill="x", pady=(0, 10))

    # Install directory picker
    dir_row = tk.Frame(body)
    dir_row.pack(fill="x", pady=4)
    tk.Label(dir_row, text="Install Folder:", font=("Segoe UI", 9, "bold")).pack(side="left")
    dir_var = tk.StringVar(value=default_dir)
    tk.Entry(dir_row, textvariable=dir_var, width=54).pack(side="left", padx=8)

    def _browse():
        d = filedialog.askdirectory(initialdir=dir_var.get())
        if d:
            dir_var.set(d)

    ttk.Button(dir_row, text="Browse...", command=_browse).pack(side="left")

    # Checkboxes
    v_deps = tk.BooleanVar(value=True)
    v_sc = tk.BooleanVar(value=True)
    v_test = tk.BooleanVar(value=True)
    opt_row = tk.Frame(body)
    opt_row.pack(fill="x", pady=6)
    tk.Checkbutton(opt_row, text="Create isolated .venv & install packages", variable=v_deps).pack(anchor="w")
    tk.Checkbutton(opt_row, text="Create Desktop & Start Menu shortcuts", variable=v_sc).pack(anchor="w")
    tk.Checkbutton(opt_row, text="Run post-install diagnostics self-test", variable=v_test).pack(anchor="w")

    # Log output
    log_box = scrolledtext.ScrolledText(body, height=11, font=("Consolas", 8.5), state="disabled")
    log_box.pack(fill="both", expand=True, pady=(6, 10))

    def _append_log(msg: str):
        def _do():
            log_box.configure(state="normal")
            log_box.insert("end", msg + "\n")
            log_box.see("end")
            log_box.configure(state="disabled")
        root.after(0, _do)

    btn_row = tk.Frame(body)
    btn_row.pack(fill="x")
    install_btn = ttk.Button(btn_row, text=f"Install {meta['app_name']}", width=28)
    close_btn = ttk.Button(btn_row, text="Close", command=root.destroy, width=12)
    close_btn.pack(side="right")
    install_btn.pack(side="right", padx=8)

    def _start_install():
        install_btn.configure(state="disabled")
        target_dir = Path(dir_var.get())

        def _worker():
            try:
                ok = perform_install(
                    target_dir, meta,
                    install_deps=v_deps.get(),
                    create_shortcuts=v_sc.get(),
                    run_selftest=v_test.get(),
                    log_cb=_append_log,
                )
                if ok:
                    root.after(0, lambda: messagebox.showinfo("Installation Complete", f"{meta['app_name']} installed successfully!\n\nFolder: {target_dir}"))
                else:
                    root.after(0, lambda: messagebox.showerror("Installation Failed", "See installation log for details."))
            except Exception as exc:
                _append_log(f"ERROR: {exc}")
                root.after(0, lambda: messagebox.showerror("Installation Error", str(exc)))
            finally:
                root.after(0, lambda: install_btn.configure(state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    install_btn.configure(command=_start_install)
    root.mainloop()
    return 0


def main(argv=None) -> int:
    meta = _load_variant_meta()
    parser = argparse.ArgumentParser(description=f"{meta['app_name']} Installer")
    parser.add_argument("--silent", action="store_true", help="Run unattended CLI installation")
    parser.add_argument("--install-dir", type=str, default=None, help="Target installation directory")
    parser.add_argument("--no-pip", action="store_true", help="Skip venv & pip installation (extract payload only)")
    parser.add_argument("--no-shortcuts", action="store_true", help="Skip Desktop & Start Menu shortcuts")
    args = parser.parse_args(argv)

    if args.silent:
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        target = Path(args.install_dir) if args.install_dir else (local_app / meta["default_folder"])
        ok = perform_install(
            target, meta,
            install_deps=not args.no_pip,
            create_shortcuts=not args.no_shortcuts,
            run_selftest=not args.no_pip,
        )
        return 0 if ok else 1

    return run_gui_wizard(meta)


if __name__ == "__main__":
    raise SystemExit(main())
