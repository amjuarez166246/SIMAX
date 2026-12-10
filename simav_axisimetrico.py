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

    if getattr(args, "gas_table", None):
        from shared.constants import CM_TO_M, CM2_TO_M2
        from shared.lxcat import load_gas_table_json, register_gas_table

        tbl, prov = load_gas_table_json(Path(args.gas_table))
        expected_gas = cfg.space_charge.gas_table_name or cfg.swarm.gas_name
        if tbl.name != expected_gas:
            raise ValueError(
                f"Gas table '{tbl.name}' from '{args.gas_table}' does not match configuration "
                f"gas '{expected_gas}'."
            )
        sc_table_active = bool(
            cfg.space_charge.enabled
            and cfg.space_charge.swarm_scaling_mode == "field_dependent_table"
        )
        use_coeff_from_table = bool(getattr(args, "coefficients_from_table", False))
        if (not sc_table_active) and (not use_coeff_from_table):
            raise ValueError(
                "Cannot supply --gas-table when space_charge field_dependent_table mode is inactive "
                "without passing --coefficients-from-table (otherwise the table would be ignored)."
            )
        register_gas_table(tbl, prov, overwrite=True)
        if use_coeff_from_table:
            vals = tbl.evaluate_si(
                np.array([cfg.swarm.en_td], dtype=np.float64),
                cfg.swarm.gas_density_m3,
                warn_out_of_range=False,
            )
            cfg.swarm.alpha_cm1 = float(vals["alpha"][0]) * CM_TO_M
            cfg.swarm.eta_cm1 = float(vals["eta"][0]) * CM_TO_M
            cfg.swarm.ve_cms = float(vals["ve"][0]) / CM_TO_M
            cfg.swarm.vnu_cms = float(vals["vnu"][0]) / CM_TO_M
            cfg.swarm.vns_cms = float(vals["vns"][0]) / CM_TO_M
            cfg.swarm.vp_cms = float(vals["vp"][0]) / CM_TO_M
            cfg.swarm.DL_e_cm2s = float(vals["DL_e"][0]) / CM2_TO_M2
            cfg.swarm.DT_e_cm2s = float(vals["DT_e"][0]) / CM2_TO_M2
            cfg.swarm.coefficients_from_table = tbl.name
    elif getattr(args, "coefficients_from_table", False):
        from shared.constants import CM_TO_M, CM2_TO_M2
        from shared.swarm_presets import GAS_SWARM_TABLES

        expected_gas = cfg.space_charge.gas_table_name or cfg.swarm.gas_name
        if expected_gas not in GAS_SWARM_TABLES:
            raise ValueError(f"Registered gas table '{expected_gas}' not found.")
        tbl = GAS_SWARM_TABLES[expected_gas]
        vals = tbl.evaluate_si(
            np.array([cfg.swarm.en_td], dtype=np.float64),
            cfg.swarm.gas_density_m3,
            warn_out_of_range=False,
        )
        cfg.swarm.alpha_cm1 = float(vals["alpha"][0]) * CM_TO_M
        cfg.swarm.eta_cm1 = float(vals["eta"][0]) * CM_TO_M
        cfg.swarm.ve_cms = float(vals["ve"][0]) / CM_TO_M
        cfg.swarm.vnu_cms = float(vals["vnu"][0]) / CM_TO_M
        cfg.swarm.vns_cms = float(vals["vns"][0]) / CM_TO_M
        cfg.swarm.vp_cms = float(vals["vp"][0]) / CM_TO_M
        cfg.swarm.DL_e_cm2s = float(vals["DL_e"][0]) / CM2_TO_M2
        cfg.swarm.DT_e_cm2s = float(vals["DT_e"][0]) / CM2_TO_M2
        cfg.swarm.coefficients_from_table = tbl.name

    cfg.validate()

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


def _cmd_gas_tables(_args) -> int:
    from shared.swarm_presets import GAS_SWARM_TABLES
    from shared.lxcat import GAS_TABLE_PROVENANCE
    print("Registered gas swarm tables:")
    for name, tbl in GAS_SWARM_TABLES.items():
        prov = GAS_TABLE_PROVENANCE.get(name)
        tdef = prov.transport_definition if prov is not None else "unspecified"
        status = prov.verification_status if prov is not None else "unverified"
        print(
            f"  - {name:18s} | E/N=[{tbl.en_min:5.1f}, {tbl.en_max:6.1f}] Td | "
            f"status={status} | transport={tdef} | source={tbl.source}"
        )
    return 0


def _cmd_validate_gas(args) -> int:
    from shared.lxcat import load_gas_table_json, validate_gas_table
    tbl, prov = load_gas_table_json(Path(args.file))
    advisories = validate_gas_table(tbl, prov)
    print(f"VALID: {tbl.name} ({len(tbl.en_td)} E/N points, [{tbl.en_min:.1f}, {tbl.en_max:.1f}] Td)")
    print(f"  status={prov.verification_status} | transport={prov.transport_definition} | townsend={prov.townsend_definition}")
    if advisories:
        print("  Advisories:")
        for a in advisories:
            print(f"    - {a}")
    return 0


def _cmd_import_gas(args) -> int:
    from shared.lxcat import GasProvenance, parse_bolsig_swarm_table, save_gas_table_json
    prov = GasProvenance(
        verification_status=args.status,
        source_database=args.source_db,
        cross_section_set=args.cross_section_set,
        boltzmann_solver=args.solver,
        transport_definition=args.transport_def,
        townsend_definition=args.townsend_def,
        citation_doi=args.doi,
        lxcat_download_date=args.download_date,
        temperature_k=args.temperature_k,
        ion_mobility_source=args.ion_source,
        notes=args.notes,
    )
    tbl, prov = parse_bolsig_swarm_table(
        Path(args.input),
        gas_name=args.name,
        K0_p_cm2Vs=args.K0_p,
        K0_nu_cm2Vs=args.K0_nu,
        K0_ns_cm2Vs=args.K0_ns,
        default_en_td=args.default_en_td,
        provenance=prov,
        dt_policy=args.dt_policy,
    )
    save_gas_table_json(Path(args.out), tbl, prov)
    print(f"Imported '{tbl.name}' ({len(tbl.en_td)} E/N points, sha256={prov.raw_file_sha256[:12]}) -> {args.out}")
    return 0


def _cmd_fit(args) -> int:
    from simav_fit import (
        FidelitySpec,
        ForwardModel,
        default_fidelities,
        default_worker_count,
        estimate_analytical_seed,
        extract_physical_params,
        load_trace,
        pack_params,
        parse_current_value_a,
        parse_time_value_s,
        parse_time_window_s,
        preprocess_trace,
        run_multifidelity_fit,
        save_fit_report,
    )

    if args.config:
        cfg = SimulationConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    else:
        cfg = load_preset_by_name(args.preset)

    free_params = [p.strip() for p in args.free.split(",") if p.strip()]
    if not free_params:
        raise ValueError("--free must specify at least one parameter name.")

    mask_windows = [parse_time_window_s(m) for m in (args.mask or [])]
    pretrigger = parse_time_window_s(args.pretrigger) if args.pretrigger else None
    tau_rc_fixed = parse_time_value_s(args.tau_rc) if args.tau_rc else None

    raw_traces = [
        load_trace(
            Path(dp),
            r_load_ohm=cfg.circuit.r_load_ohm,
            pretrigger_window_s=pretrigger,
            mask_windows_s=mask_windows,
        )
        for dp in args.data
    ]
    sat_level_a = parse_current_value_a(args.saturation_level) if args.saturation_level else None
    traces = [
        preprocess_trace(
            tr,
            weight_mode=args.weight_mode,
            baseline_model=args.baseline,
            saturation_level_a=sat_level_a,
            saturation_margin=args.saturation_margin,
        )
        for tr in raw_traces
    ]
    t0_bounds = parse_time_window_s(args.t0_bounds) if args.t0_bounds else (-5.0e-9, 5.0e-9)

    t_max_ns = max(float(np.max(tr.time_s)) * 1.0e9 for tr in traces)
    model = ForwardModel(
        cfg,
        free_params,
        tau_rc_fixed_s=tau_rc_fixed,
        t_end_ns_override=max(t_max_ns * 1.02, 10.0),
    )

    def_coarse, def_fine = default_fidelities(cfg)
    coarse_fid = FidelitySpec(
        name="coarse",
        nr=def_coarse.nr,
        nz=args.coarse_nz if args.coarse_nz is not None else def_coarse.nz,
        output_samples=def_coarse.output_samples,
        cfl=def_coarse.cfl,
        use_multirate=def_coarse.use_multirate,
    )
    fine_fid = (
        None
        if args.max_corrections <= 0
        else FidelitySpec(
            name="fine",
            nr=def_fine.nr,
            nz=args.fine_nz if args.fine_nz is not None else def_fine.nz,
            output_samples=def_fine.output_samples,
            cfl=def_fine.cfl,
            use_multirate=def_fine.use_multirate,
        )
    )

    init_phys = (
        estimate_analytical_seed(traces[0], cfg, free_params)
        if args.analytical_seed
        else extract_physical_params(cfg, free_params)
    )
    x0 = pack_params(init_phys, free_params)
    workers = args.workers if args.workers is not None else default_worker_count(len(free_params))

    fres = run_multifidelity_fit(
        model,
        traces,
        x0,
        coarse_fidelity=coarse_fid,
        fine_fidelity=fine_fid,
        max_corrections=args.max_corrections,
        damping=args.damping,
        f_rel=args.f_rel,
        fit_baseline=not args.no_fit_baseline,
        baseline_model=args.baseline,
        fit_t0=args.fit_t0,
        t0_bounds_s=t0_bounds,
        n_multistart=args.multistart,
        seed=args.seed,
        n_workers=workers,
        numba_threads_per_worker=args.numba_threads_per_worker,
        verify_mesh=not args.no_verify_mesh,
    )

    written = save_fit_report(Path(args.out), cfg, traces, fres, make_figures=not args.no_figures)
    print(f"SIMAV-Fit completed in {fres.wall_time_s:.2f} s | chi2/dof = {fres.uncertainty.chi2_red:.3f}")
    for pname in fres.param_names:
        v = fres.params_phys[pname]
        s = fres.uncertainty.sigma_total_phys[pname]
        print(f"  {pname:12s} = {v:.6g} +/- {s:.3g}")
    print(f"  Mesh check: {fres.mesh_verification.message}")
    bsel = fres.baseline_selection
    if bsel:
        stat_str = (
            f" (F={bsel['f_statistic']:.2f}, F_eff={bsel['f_effective']:.2f}, dBIC={bsel['delta_bic']:+.2f})"
            if "f_statistic" in bsel
            else ""
        )
        print(f"  Baseline model: {fres.baseline_model_selected} [requested={fres.baseline_model_requested}]{stat_str}")
    for summ in fres.trace_summaries:
        if summ.possible_partial_saturation:
            print(
                f"    [WARNING] Trace '{summ.name}': posible recorte parcial (possible_partial_saturation=True); "
                "revisar tope de la traza y declarar --saturation-level."
            )
    if fres.solver_warnings:
        print(f"  Solver warnings ({len(fres.solver_warnings)}):")
        for sw_msg in fres.solver_warnings:
            print(f"    [WARNING] {sw_msg}")
    if fres.solver_flags.get("fixed_coeff_validity_exceeded"):
        print("    [FLAG F4] fixed_coeff_validity_exceeded=True (Delta E / E_0 > 10% in fixed_coefficients mode).")
    print(f"  Report saved -> {written['json']}")
    return 0


def main(argv=None) -> int:
    from shared import __version__

    parser = argparse.ArgumentParser(
        prog="simav_axisimetrico",
        description="SIMAV_AXISIMETRICO — ICF-UNAM 2D Axisymmetric TRT Simulator",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"SIMAV_AXISIMETRICO {__version__}",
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
    p_run.add_argument("--gas-table", type=str, default=None, help="Optional external LXCat/SIMAV JSON gas table")
    p_run.add_argument(
        "--coefficients-from-table",
        action="store_true",
        help="Evaluate the gas table at config E/N and populate fixed SwarmConfig coefficients",
    )
    p_run.add_argument("--out", type=str, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_ver = sub.add_parser("verify", help="Run automated literature verification suite (de Urquijo 2007 Figs. 1-9)")
    p_ver.add_argument("--out-dir", type=str, default="verification_results")
    p_ver.set_defaults(func=_cmd_verify)

    p_gt = sub.add_parser("gas-tables", help="List registered gas swarm tables and provenance status")
    p_gt.set_defaults(func=_cmd_gas_tables)

    p_vg = sub.add_parser("validate-gas", help="Validate a curated LXCat/SIMAV JSON gas table file")
    p_vg.add_argument("file", type=str, help="Path to JSON gas table file")
    p_vg.set_defaults(func=_cmd_validate_gas)

    p_ig = sub.add_parser("import-gas", help="Convert a BOLSIG+/Magboltz/LXCat swarm table export into SIMAV JSON")
    p_ig.add_argument("input", type=str, help="Input BOLSIG+/Magboltz/CSV swarm export file")
    p_ig.add_argument("--name", type=str, required=True, help="Gas or mixture registry name (e.g. SF6_Biagi)")
    p_ig.add_argument("--out", type=str, required=True, help="Output JSON gas-pack path")
    p_ig.add_argument("--K0-p", dest="K0_p", type=float, required=True, help="Positive-ion reduced mobility [cm^2/(V s)]")
    p_ig.add_argument("--K0-nu", dest="K0_nu", type=float, default=None, help="Unstable neg-ion K0 [cm^2/(V s)]")
    p_ig.add_argument("--K0-ns", dest="K0_ns", type=float, default=None, help="Stable neg-ion K0 [cm^2/(V s)]")
    p_ig.add_argument("--default-en-td", type=float, default=None)
    p_ig.add_argument("--status", choices=["unverified", "verified_lxcat", "verified_literature", "experimental_icf_unam"], default="unverified")
    p_ig.add_argument("--dt-policy", choices=["copy_DL", "isotropic_D", "missing"], default=None)
    p_ig.add_argument("--source-db", type=str, default="LXCat")
    p_ig.add_argument("--cross-section-set", type=str, default="")
    p_ig.add_argument("--solver", type=str, default="")
    p_ig.add_argument("--transport-def", choices=["flux", "bulk", "mixed", "unspecified"], default="flux")
    p_ig.add_argument("--townsend-def", choices=["pulsed_townsend", "steady_state_townsend", "unspecified"], default="pulsed_townsend")
    p_ig.add_argument("--doi", type=str, default="")
    p_ig.add_argument("--download-date", type=str, default="")
    p_ig.add_argument("--temperature-k", type=float, default=293.15)
    p_ig.add_argument("--ion-source", type=str, default="")
    p_ig.add_argument("--notes", type=str, default="")
    p_ig.set_defaults(func=_cmd_import_gas)

    p_fit = sub.add_parser("fit", help="Fit SIMAV_AXISIMETRICO swarm parameters to experimental transient data (SIMAV-Fit)")
    p_fit.add_argument("--data", action="append", required=True, help="Input trace file (CSV or .npz); repeatable for multi-trace fits")
    p_fit.add_argument("--config", type=str, default=None, help="Base SimulationConfig JSON file")
    p_fit.add_argument("--preset", type=str, default="deUrquijo2007_Fig1b_5ns", help="Preset name when --config is omitted")
    p_fit.add_argument("--free", type=str, default="ve,net,sum,DL", help="Comma-separated list of free parameters")
    p_fit.add_argument("--mask", action="append", default=[], help="Artifact mask window e.g. '-5:8ns' (repeatable)")
    p_fit.add_argument("--pretrigger", type=str, default=None, help="Pretrigger baseline/noise window e.g. '-200:-20ns'")
    p_fit.add_argument("--tau-rc", dest="tau_rc", type=str, default=None, help="Fixed calibrated RC time constant e.g. '0.86ns'")
    p_fit.add_argument("--out", type=str, default="fit_out", help="Output directory for fit report and figures")
    p_fit.add_argument("--coarse-nz", type=int, default=None)
    p_fit.add_argument("--fine-nz", type=int, default=None)
    p_fit.add_argument("--max-corrections", type=int, default=4)
    p_fit.add_argument("--damping", type=float, default=0.85)
    p_fit.add_argument("--f-rel", type=float, default=0.005)
    p_fit.add_argument("--weight-mode", choices=["uniform", "decade_balanced"], default="uniform")
    p_fit.add_argument("--baseline", choices=["auto", "constant", "linear"], default="auto", help="Baseline model (auto F/BIC selection, constant, or linear drift)")
    p_fit.add_argument("--saturation-level", dest="saturation_level", type=str, default=None, help="Digitizer saturation level with units e.g. '0.95mA' or '120uA' (masks |I| >= level*(1-margin))")
    p_fit.add_argument("--saturation-margin", dest="saturation_margin", type=float, default=0.02, help="Relative safety margin below --saturation-level (default 0.02)")
    p_fit.add_argument("--fit-t0", action="store_true")
    p_fit.add_argument("--t0-bounds", dest="t0_bounds", type=str, default="-5:5ns", help="t0 search bounds e.g. '-30:30ns'")
    p_fit.add_argument("--no-fit-baseline", action="store_true")
    p_fit.add_argument("--analytical-seed", action="store_true")
    p_fit.add_argument("--multistart", type=int, default=1)
    p_fit.add_argument("--workers", type=int, default=None)
    p_fit.add_argument(
        "--numba-threads-per-worker",
        dest="numba_threads_per_worker",
        type=int,
        default=None,
        help="Numba threads per worker process (default: auto = max(1, available_cores // workers))",
    )
    p_fit.add_argument("--seed", type=int, default=42)
    p_fit.add_argument("--no-verify-mesh", action="store_true")
    p_fit.add_argument("--no-figures", action="store_true")
    p_fit.set_defaults(func=_cmd_fit)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Python <= 3.13 argparse treats space-separated negative range strings like
    # `--pretrigger -50:-2ns` or `--t0-bounds -30:30ns` as unknown flags; bind with '='.
    _range_opts = {"--pretrigger", "--mask", "--t0-bounds"}
    norm_argv: list[str] = []
    i_arg = 0
    while i_arg < len(raw_argv):
        tok = raw_argv[i_arg]
        if tok in _range_opts and (i_arg + 1) < len(raw_argv) and raw_argv[i_arg + 1].startswith("-"):
            norm_argv.append(f"{tok}={raw_argv[i_arg + 1]}")
            i_arg += 2
        else:
            norm_argv.append(tok)
            i_arg += 1
    args = parser.parse_args(norm_argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
