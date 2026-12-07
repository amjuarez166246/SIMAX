"""Auditoría A03 — Tarea 1: verificación independiente de R2–R8 sobre HEAD 152ceb9 y casos borde de R3."""
import copy, json, os, sys, time, warnings
import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_a03")
BASE_SRC = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_src")   # línea base f314eb0
sys.path.insert(0, ROOT); os.chdir(ROOT)
from shared.swarm_presets import get_deurquijo_2007_presets, make_gas_default_config, GAS_SWARM_TABLES
from shared.analytical import positive_ion_diffusion_analytical, laser_convolved_electron_current
from shared.verification import _extract_drift_velocity_midpoints
from shared.constants import EQ7_FWHM_OVER_T0
from cpu_version.solver import run_cpu_simulation
OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "audit_A03"); os.makedirs(OUT, exist_ok=True)
PART = os.environ.get("A03_PART", "all")
rows = []
def add(item, check, value, criterion, ok):
    rows.append(dict(item=item, check=check, value=value, criterion=criterion, ok=ok)); print(rows[-1], flush=True)
def rel_rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-300))
def save():
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"tarea1_checks_{PART}.csv"), index=False)

if PART in ("all", "A"):
    # ---------- R2 ----------
    for be in ("numba_cpu", "tf_xla_cpu"):
        est = {}
        for t_end in (110.0, 24000.0):
            for n0 in (1e6, 2e6):
                c = get_deurquijo_2007_presets()["deUrquijo2007_Fig4_IonDrift"]
                c.numerics.t_end_ns = t_end; c.numerics.backend = be; c.laser.n0_electrons = n0
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always"); r = run_cpu_simulation(c)
                fired = any("distortion" in str(x.message) for x in w)
                est[(t_end, n0)] = (r.metadata["estimated_sc_field_distortion"], fired)
        d = abs(est[(24000.0, 1e6)][0] / est[(110.0, 1e6)][0] - 1)
        add("R2", f"{be}: estimador 110 ns vs 24 µs (N0=1e6)", f"{est[(110.0,1e6)][0]:.4e} / {est[(24000.0,1e6)][0]:.4e}", "dif. < 5 %", d < 0.05)
        add("R2", f"{be}: aviso con N0=2e6 en 110 ns y 24 µs", f"{est[(110.0,2e6)][1]} / {est[(24000.0,2e6)][1]}", "True / True", est[(110.0,2e6)][1] and est[(24000.0,2e6)][1])
    save()
    # ---------- R4 ----------
    def sf6_sc(n0=3e8, mode="field_dependent_table", pui=1, sc=True, be="numba_cpu", t_end=140.0):
        c = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
        c.mesh.nr, c.mesh.nz = 24, 128
        c.laser.pulse_type = "dirac_delta"; c.laser.n0_electrons = n0; c.laser.back_diffusion_model = "ideal"
        c.space_charge.enabled = sc; c.space_charge.swarm_scaling_mode = mode; c.space_charge.poisson_update_interval = pui
        c.numerics.t_end_ns = t_end; c.numerics.output_samples = 200; c.numerics.backend = be
        return c
    for be in ("numba_cpu", "tf_xla_cpu"):
        for sc in (True, False):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always"); r = run_cpu_simulation(sf6_sc(sc=sc, be=be))
            nw = sum("leaves tabulated range" in str(x.message) or "out of range" in str(x.message).lower() for x in w)
            add("R4", f"{be} SC={sc}: frac_max / t_fuera / n_avisos",
                f"{r.metadata.get('en_out_of_range_fraction_max')} / {r.metadata.get('en_out_of_range_time_s')} / {nw}",
                "SC: >0, 1 aviso; sin SC: 0, 0 avisos", (nw == 1) if sc else (nw == 0 and not r.metadata.get('en_out_of_range_fraction_max')))
    sys.path.insert(0, BASE_SRC)
    import importlib.util
    spec = importlib.util.spec_from_file_location("base_presets", os.path.join(BASE_SRC, "shared", "swarm_presets.py"))
    # compare raw arrays by text parsing to avoid import clashes
    import re
    def table_arrays(path):
        txt = open(path, encoding="utf-8").read()
        return re.findall(r"np\.array\(\[([^\]]*)\]", txt)
    same = table_arrays(os.path.join(BASE_SRC, "shared", "swarm_presets.py"))[:60] == table_arrays(os.path.join(ROOT, "shared", "swarm_presets.py"))[:60]
    add("R4/M9", "arreglos numéricos de las tablas vs línea base f314eb0", same, "idénticos", same)
    save()

if PART in ("all", "B"):
    # ---------- R3 (rechazo) y casos borde ----------
    def sf6_sc(n0=3e8, mode="field_dependent_table", pui=1, be="numba_cpu", t_end=140.0, cfl=None):
        c = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
        c.mesh.nr, c.mesh.nz = 24, 128
        c.laser.pulse_type = "dirac_delta"; c.laser.n0_electrons = n0; c.laser.back_diffusion_model = "ideal"
        c.space_charge.enabled = True; c.space_charge.swarm_scaling_mode = mode; c.space_charge.poisson_update_interval = pui
        c.numerics.t_end_ns = t_end; c.numerics.output_samples = 200; c.numerics.backend = be
        if cfl: c.numerics.cfl = cfl
        return c
    for be in ("numba_cpu", "tf_xla_cpu"):
        try:
            run_cpu_simulation(sf6_sc(pui=4, be=be)); rej = False
        except ValueError:
            rej = True
        add("R3", f"{be}: table + pui=4 rechazado", rej, "ValueError", rej)
    # casos borde: pui = 1 con más carga (N0 10x y 30x)
    edge = []
    for mode in ("fixed_coefficients", "field_dependent_table"):
        for n0 in (3e8, 3e9, 1e10):
            for be in ("numba_cpu", "tf_xla_cpu"):
                w0 = time.perf_counter()
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore"); r = run_cpu_simulation(sf6_sc(n0=n0, mode=mode, be=be))
                    edge.append(dict(mode=mode, n0=n0, backend=be, status="ok", peak_dist=r.peak_field_distortion,
                                     max_Isato=float(np.max(np.abs(r.I_sato))), finite=bool(np.all(np.isfinite(r.I_sato))),
                                     steps=r.n_steps, wall_s=round(time.perf_counter() - w0, 1)))
                except Exception as ex:
                    edge.append(dict(mode=mode, n0=n0, backend=be, status=f"{type(ex).__name__}: {str(ex)[:90]}", wall_s=round(time.perf_counter() - w0, 1)))
                print(edge[-1], flush=True)
                pd.DataFrame(edge).to_csv(os.path.join(OUT, "r3_casos_borde_carga_espacial.csv"), index=False)
    save()

if PART in ("all", "C"):
    # ---------- R5 ----------
    def robin_cfg(rte):
        c = copy.deepcopy(get_deurquijo_2007_presets(nr=4, nz=160)["deUrquijo2007_Fig1b_5ns"])
        c.swarm.alpha_cm1 = 0.0; c.swarm.eta_cm1 = 0.0; c.swarm.sigma_cm1 = 0.0
        c.laser.back_diffusion_model = "robin"; c.laser.surface_reflection_rc = 0.15; c.laser.epsilon_0_ev = 0.30
        c.laser.robin_thermal_energy_ev = rte; c.swarm.DL_e_cm2s = 1e4; c.swarm.DT_e_cm2s = 1e4
        c.numerics.t_end_ns = 240.0
        return c
    r_none = run_cpu_simulation(robin_cfg(None)); r_same = run_cpu_simulation(robin_cfg(0.30)); r_low = run_cpu_simulation(robin_cfg(0.05))
    q = lambda r: float(np.trapezoid(r.I_e, r.time_s))
    add("R5", "None vs 0.30 eV: max|dI|", float(np.max(np.abs(r_none.I_sato - r_same.I_sato))), "0 (idéntico)", float(np.max(np.abs(r_none.I_sato - r_same.I_sato))) == 0.0)
    add("R5", "carga colectada 0.05 eV / None", q(r_low) / q(r_none), "> 1 (v_th menor → menos sumidero)", q(r_low) / q(r_none) > 1)
    man = r_none.metadata.get("manifest") or {}
    if not man:
        try:
            from shared.manifest import build_manifest
            man = build_manifest(robin_cfg(None), backend="numba_cpu")
        except Exception as ex:
            man = {"error": str(ex)}
    txt = json.dumps(man, default=str)
    add("R5", "manifiesto incluye cathode_back_diffusion y effective_speed_ms", ("cathode_back_diffusion" in txt) and ("effective_speed_ms" in txt), "True", ("cathode_back_diffusion" in txt) and ("effective_speed_ms" in txt))
    # ---------- R6 ----------
    c5 = get_deurquijo_2007_presets()["deUrquijo2007_Fig5_IonDiff"]
    add("R6", "nz nativo del preset Fig. 5", c5.mesh.nz, "750", c5.mesh.nz == 750)
    for bc in ("absorbing", "zero_flux"):
        c = copy.deepcopy(c5); c.mesh.positive_ion_anode_bc = bc
        r = run_cpu_simulation(c)
        ref = positive_ion_diffusion_analytical(r.time_s, n0=c.laser.n0_electrons, d_m=c.mesh.d_m, alpha_m1=c.swarm.alpha_m1,
                                                vp_ms=c.swarm.vp_ms, DL_p_m2s=c.swarm.DL_p_m2s, anode_bc=bc, ve_ms=c.swarm.ve_ms)
        e = rel_rms(r.I_p, ref)
        add("R6", f"Fig. 5 nativa ({bc}) vs referencia desde t=0", e, "< 5e-3", e < 5e-3)
    # independent FV of A01 (absorbing / zero-flux, instantaneous electrons)
    fv = pd.read_csv("/mnt/user-data/uploads/Simav 3D/verification_results/audit_2026-12-04/fig5_anode_bc_comparison.csv")
    for bc, col in (("absorbing", "FV_absorbing_anode_A (N0=1)"), ("zero_flux", "FV_zero_flux_anode_A")):
        ref = positive_ion_diffusion_analytical(fv["t_ns"].values * 1e-9, n0=1.0, d_m=c5.mesh.d_m, alpha_m1=c5.swarm.alpha_m1,
                                                vp_ms=c5.swarm.vp_ms, DL_p_m2s=c5.swarm.DL_p_m2s, anode_bc=bc)
        add("R6", f"referencia de la Fig. 5 ({bc}) vs VF independiente A01", rel_rms(ref, fv[col].values), "< 5e-3", rel_rms(ref, fv[col].values) < 5e-3)
    # ---------- R8 ----------
    d = 0.02; ve = 1.25e5
    for net in (-2.0, -0.5, 0.0):
        t = np.linspace(0, 260e-9, 26001); al = 900.0; et = al - net * 100
        i = laser_convolved_electron_current(t, 1e6, d, ve, al, et, 0.0, 5.0 / EQ7_FWHM_OVER_T0 * 1e-9)
        try:
            _extract_drift_velocity_midpoints(t, i, d, net_ionization_m1=net * 100); ok = False
        except ValueError:
            ok = True
        add("R8", f"ValueError con α−η = {net} cm⁻¹", ok, "True", ok)
    for net, fw in ((0.8, 15.0), (2.0, 15.0), (4.0, 5.0)):
        t = np.linspace(0, 260e-9, 26001); al = 900.0; et = al - net * 100
        i = laser_convolved_electron_current(t, 1e6, d, ve, al, et, 0.0, fw / EQ7_FWHM_OVER_T0 * 1e-9)
        v = _extract_drift_velocity_midpoints(t, i, d, net_ionization_m1=net * 100)
        add("R8", f"sesgo α−η={net} cm⁻¹, FWHM={fw} ns", v / ve - 1, "<1 % en el dominio documentado (≤0.8 cm⁻¹, ≤15 ns)", abs(v / ve - 1) < 0.01 if net <= 0.8 else None)
    import inspect
    doc = inspect.getdoc(_extract_drift_velocity_midpoints) or ""
    add("R8", "docstring advierte contra uso experimental", ("experiment" in doc.lower()) or ("experimental" in doc.lower()), "True", ("experiment" in doc.lower()))
    save()
