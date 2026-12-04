"""
SIMAV_AXISIMETRICO — Unified Command-Line Interface (CLI) for the ICF-UNAM 2D Axisymmetric
Time-Resolved Pulsed Townsend (TRT) Simulation Suite.

Usage:
  python simav_axisimetrico.py gui                          # Launch interactive Streamlit + Plotly GUI
  python simav_axisimetrico.py list-presets                 # List all ICF-UNAM & de Urquijo 2007 presets
  python simav_axisimetrico.py run --preset deUrquijo2007_Fig1a_Dirac --backend numba_cpu --out out.npz
  python simav_axisimetrico.py verify --out-dir verification_results   # Run full literature verification suite
  python simav_axisimetrico.py info                         # Print hardware, backends, and CUDA status
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shared.config import SimulationConfig
from shared.grid import assess_hardware_mesh
from shared.swarm_presets import list_all_preset_names, load_preset_by_name


def _cmd_info(_args) -> int:
    import platform
    print("SIMAV_AXISIMETRICO — 2D Axisymmetric Pulsed Townsend (TRT) Simulator (ICF-UNAM)")
    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")
    print(f"CPU cores: {os.cpu_count()}")
    for mod in ("numpy", "scipy", "numba", "tensorflow", "streamlit", "plotly", "matplotlib"):
        try:
            m = __import__(mod)
            print(f"  {mod:12s}: {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  {mod:12s}: NOT INSTALLED")
    try:
        from gpu_version.solver import detect_cuda_devices
        gpus = detect_cuda_devices()
        print(f"CUDA GPUs: {gpus if gpus else 'None detected (CPU mode active)'}")
    except Exception as exc:
        print(f"CUDA check error: {exc}")
    return 0


def _cmd_list(_args) -> int:
    print("Available presets:")
    for name in list_all_preset_names():
        print(f"  - {name}")
    return 0


def _cmd_gui(args) -> int:
    from gui.launcher import launch_gui
    return launch_gui(port=args.port)


def _cmd_run(args) -> int:
    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg = SimulationConfig.from_dict(data)
    else:
        preset_kwargs = {}
        if args.nr is not None:
            preset_kwargs["nr"] = args.nr
        if args.nz is not None:
            preset_kwargs["nz"] = args.nz
        cfg = load_preset_by_name(args.preset, **preset_kwargs)

    if args.nr is not None:
        cfg.mesh.nr = args.nr
    if args.nz is not None:
        cfg.mesh.nz = args.nz
    if args.t_end_ns is not None:
        cfg.numerics.t_end_ns = args.t_end_ns
    if args.space_charge:
        cfg.space_charge.enabled = True
    if args.backend is not None:
        cfg.numerics.backend = args.backend
    if args.allow_large_mesh:
        cfg.numerics.allow_large_mesh = True

    target = "gpu" if cfg.numerics.backend == "tf_xla_gpu" else "cpu"
    assessment = assess_hardware_mesh(
        cfg.mesh, cfg.swarm, cfg.numerics,
        space_charge_enabled=cfg.space_charge.enabled, target=target,
    )
    print(f"[Guardrail] {assessment.message}")
    if assessment.requires_confirmation and not cfg.numerics.allow_large_mesh:
        print("ERROR: Red mesh guardrail triggered. Pass --allow-large-mesh to confirm.")
        return 2

    if target == "gpu":
        from gpu_version.solver import run_gpu_simulation
        res = run_gpu_simulation(cfg)
    else:
        from cpu_version.solver import run_cpu_simulation
        res = run_cpu_simulation(cfg)

    print(
        f"Done in {res.wall_time_s:.3f} s ({res.n_steps} steps, backend={res.backend_used}) | "
        f"Peak I_Sato={np.max(res.I_sato)*1e6:.4f} uA | Peak field distortion={res.peak_field_distortion*100:.4f}%"
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_json = json.dumps(res.metadata.get("manifest", {}), sort_keys=True)
        np.savez_compressed(
            out_path,
            time_s=res.time_s, I_sato=res.I_sato, I_meas=res.I_meas, V_meas=res.V_meas,
            I_e=res.I_e, I_p=res.I_p, I_nu=res.I_nu, I_ns=res.I_ns,
            r_centers_m=res.r_centers_m, z_centers_m=res.z_centers_m,
            ne_final=res.ne_final, np_final=res.np_final, nnu_final=res.nnu_final, nns_final=res.nns_final,
            manifest_json=np.array(manifest_json),
        )
        print(f"Saved results to {out_path}")
    return 0


def _cmd_verify(args) -> int:
    from shared.verification import run_full_literature_verification
    report = run_full_literature_verification(out_dir=Path(args.out_dir))
    return 0 if report["all_passed"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="simav_axisimetrico",
        description="SIMAV_AXISIMETRICO — ICF-UNAM 2D Axisymmetric TRT Simulator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gui = sub.add_parser("gui", help="Launch interactive Streamlit + Plotly GUI")
    p_gui.add_argument("--port", type=int, default=8501)
    p_gui.set_defaults(func=_cmd_gui)

    p_info = sub.add_parser("info", help="Display hardware and backend diagnostics")
    p_info.set_defaults(func=_cmd_info)

    p_list = sub.add_parser("list-presets", help="List available simulation presets")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run a 2D axisymmetric TRT simulation")
    p_run.add_argument("--preset", type=str, default="ICF-UNAM 3.0cm SF6 (50 Torr, 361 Td)")
    p_run.add_argument("--config", type=str, default=None, help="Optional JSON config file")
    p_run.add_argument("--backend", choices=["numba_cpu", "tf_xla_cpu", "tf_xla_gpu"], default=None)
    p_run.add_argument("--nr", type=int, default=None)
    p_run.add_argument("--nz", type=int, default=None)
    p_run.add_argument("--t-end-ns", type=float, default=None)
    p_run.add_argument("--space-charge", action="store_true")
    p_run.add_argument("--allow-large-mesh", action="store_true")
    p_run.add_argument("--out", type=str, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_ver = sub.add_parser("verify", help="Run automated literature verification suite (de Urquijo 2007 Figs. 1-9)")
    p_ver.add_argument("--out-dir", type=str, default="verification_results")
    p_ver.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
