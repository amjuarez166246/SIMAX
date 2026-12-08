"""Auditoría A05 — G6, G7 y G8 (LXCat v2) con casos propios, en los dos motores.

G6: delta(E/N), sigma(E/N) y eta(E/N, p) en modo field_dependent_table: efecto en la corriente, I_ns, paridad
    Numba frente a TF-XLA. Tabla base: copia de la tabla integrada SF6 (sin modificar la integrada).
G7: L2 (un cero en 100 Td) y L7 (columna v_e más corta, consulta a 220 Td) en el solucionador de cada motor.
G8: L3 (umbral x = 4 D_L nu / W^2), L4 (flux + PT) y L5 (mezclas).
Variables: SIMAV_ROOT, A05_OUT. Salida: lxcat_g6_g7_g8.csv
"""
import copy, csv, dataclasses, os, sys, time, warnings
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A05_OUT"]; os.makedirs(OUT, exist_ok=True)
from shared.config import (LaserCathodeConfig, MeshConfig, NumericsConfig, SimulationConfig, SpaceChargeConfig, SwarmConfig)
from shared.swarm_presets import GAS_SWARM_TABLES, _LogLogPchip
from cpu_version.solver import run_cpu_simulation
from cpu_version.tf_xla_solver import TRT2DTFXLACPU
rows = []
def rec(**kw):
    rows.append(kw); print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in kw.items()}, flush=True)
def rel(a, b):
    a = np.asarray(a); b = np.asarray(b); return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300))

SF6 = GAS_SWARM_TABLES["SF6"]
def cfg_for(gname, p_torr=50.0, en=None, t_end=200.0, nr=6, nz=96):
    return SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.0, nr=nr, nz=nz),
        laser=LaserCathodeConfig(pulse_type="dirac_delta", n0_electrons=3.0e7, back_diffusion_model="ideal", surface_reflection_rc=0.0),
        swarm=SwarmConfig(gas_name=gname, pressure_torr=p_torr, temperature_k=293.15, en_td=en or float(SF6.default_en_td),
                          alpha_cm1=1.0, eta_cm1=1.0, delta_cm1=0.0, sigma_cm1=0.0, ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4,
                          vp_cms=6.3e4, DL_e_cm2s=1.0e4, DT_e_cm2s=1.5e4, reaction_mode="standard_drift"),
        space_charge=SpaceChargeConfig(enabled=True, swarm_scaling_mode="field_dependent_table", gas_table_name=gname, poisson_update_interval=1),
        numerics=NumericsConfig(t_end_ns=t_end, cfl=0.40, output_samples=150, use_multirate=False))
def run_both(cfg):
    with warnings.catch_warnings(record=True) as wn:
        warnings.simplefilter("always"); rn = run_cpu_simulation(cfg)
    with warnings.catch_warnings(record=True) as wt:
        warnings.simplefilter("always"); rt = TRT2DTFXLACPU(cfg, force_cpu=True).run()
    return rn, rt, [str(w.message) for w in wn], [str(w.message) for w in wt]

# ---------------- G6 ----------------
n = SF6.en_td.size
t0 = dataclasses.replace(SF6, name="A05_ZERO", delta_over_N_e21=np.zeros(n), sigma_over_N_e21=np.zeros(n), source="unverified")
t5 = dataclasses.replace(SF6, name="A05_DS5", delta_over_N_e21=np.full(n, 5.0), sigma_over_N_e21=np.full(n, 5.0), source="unverified")
t2d = dataclasses.replace(SF6, name="A05_P2D", source="unverified", pressure_torr_grid=np.array([10.0, 100.0]),
                          eta_over_N_e21_2d=np.vstack([np.asarray(SF6.eta_over_N_e21) * 0.5, np.asarray(SF6.eta_over_N_e21) * 2.0]))
for t in (t0, t5, t2d): GAS_SWARM_TABLES[t.name] = t
try:
    tic = time.perf_counter()
    rz_n, rz_t, _, _ = run_both(cfg_for("A05_ZERO"))
    r5_n, r5_t, _, _ = run_both(cfg_for("A05_DS5"))
    rec(grupo="G6", caso="delta/N = sigma/N: 0 frente a 5e-21 m2 (Numba)", dif_rel_I_sato=rel(rz_n.I_sato, r5_n.I_sato),
        max_I_ns_A=float(np.max(np.abs(r5_n.I_ns))), max_I_ns_cero_A=float(np.max(np.abs(rz_n.I_ns))))
    rec(grupo="G6", caso="delta/N = sigma/N: 0 frente a 5e-21 m2 (TF-XLA)", dif_rel_I_sato=rel(rz_t.I_sato, r5_t.I_sato),
        max_I_ns_A=float(np.max(np.abs(r5_t.I_ns))))
    rec(grupo="G6", caso="paridad Numba/TF con delta, sigma = 5e-21", rel_I_sato=rel(r5_n.I_sato, r5_t.I_sato),
        rel_I_ns=rel(r5_n.I_ns, r5_t.I_ns), rel_I_e=rel(r5_n.I_e, r5_t.I_e), umbral="1e-10")
    rec(grupo="G6", caso="paridad Numba/TF con delta, sigma = 0", rel_I_sato=rel(rz_n.I_sato, rz_t.I_sato))
    rp = {}
    for p in (10.0, 31.6, 100.0):
        rn, rt, _, _ = run_both(cfg_for("A05_P2D", p_torr=p))
        rp[p] = (rn, rt)
        rec(grupo="G6", caso=f"tabla 2D eta(E/N,p): p = {p} Torr", carga_total_Isato_C=float(np.trapezoid(rn.I_sato, rn.time_s)),
            rel_Numba_TF=rel(rn.I_sato, rt.I_sato))
    rec(grupo="G6", caso="tabla 2D: cociente de carga 10/100 Torr",
        cociente=float(np.trapezoid(rp[10.0][0].I_sato, rp[10.0][0].time_s) / np.trapezoid(rp[100.0][0].I_sato, rp[100.0][0].time_s)),
        wall_s=round(time.perf_counter() - tic, 1))
finally:
    for t in (t0, t5, t2d): GAS_SWARM_TABLES.pop(t.name, None)

# ---------------- G7 L2 ----------------
en = np.array([100., 150., 200., 250., 300., 361., 400., 450., 500., 600.])
f = lambda x: 20.0 * np.exp(-1500.0 / x)
y0 = f(en); y0[0] = 0.0
P = _LogLogPchip(en, y0)
xs = np.linspace(150.0, 600.0, 2000); e = np.abs(P(xs) / f(xs) - 1)
seg = P(np.linspace(100.0, 150.0, 200))
rec(grupo="G7 L2", caso="alpha/N con cero en 100 Td (A04: 15 %)", max_err_rel_150_600=float(e.max()),
    max_err_rel_150_200=float(e[xs <= 200].max()), tramo_100_150_no_negativo=bool(np.all(seg >= 0)),
    tramo_100_150_monotono=bool(np.all(np.diff(seg) >= -1e-12)))
y1 = f(en); y1[3] = 0.0  # cero interior (250 Td)
P1 = _LogLogPchip(en, y1)
mk = (xs < 200) | (xs > 300); e1 = np.abs(P1(xs) / f(xs) - 1)[mk]
rec(grupo="G7 L2", caso="cero interior en 250 Td: error fuera de [200, 300] Td", max_err_rel=float(e1.max()))

# ---------------- G7 L7 ----------------
from shared.lxcat import GasProvenance, assemble_gas_pack_v2
from shared.lxcat_readers import SwarmColumn
ENw = np.asarray(SF6.en_td, dtype=float)
sel = (ENw >= 300) & (ENw <= 500)
cols = {"alpha_over_N_e21": SwarmColumn("alpha_over_N_e21", ENw, np.asarray(SF6.alpha_over_N_e21)),
        "eta_over_N_e21": SwarmColumn("eta_over_N_e21", ENw, np.asarray(SF6.eta_over_N_e21)),
        "ve_ms": SwarmColumn("ve_ms", ENw[sel], np.asarray(SF6.ve_ms)[sel]),
        "DL_N_e24": SwarmColumn("DL_N_e24", ENw, np.asarray(SF6.DL_N_e24)),
        "DT_N_e24": SwarmColumn("DT_N_e24", ENw, np.asarray(SF6.DT_N_e24))}
tblR, _ = assemble_gas_pack_v2(gas_name="A05_L7", columns=cols, K0_p_cm2Vs=0.55,
                               provenance=GasProvenance(verification_status="unverified", transport_definition="bulk", townsend_definition="pulsed_townsend"))
GAS_SWARM_TABLES["A05_L7"] = tblR
try:
    for en_q in (220.0, 361.0):
        if not (ENw.min() <= en_q <= ENw.max()):
            continue
        rn, rt, wn, wt = run_both(cfg_for("A05_L7", en=en_q, t_end=60.0))
        rec(grupo="G7 L7", caso=f"v_e tabulada solo en [{ENw[sel].min():.0f}, {ENw[sel].max():.0f}] Td; corrida a {en_q:.0f} Td",
            avisos_ve_Numba=sum("ve_ms" in m for m in wn), avisos_ve_TF=sum("ve_ms" in m for m in wt),
            oob_ve_Numba=float(rn.metadata.get("column_oob_fractions_max", {}).get("ve_ms", float("nan"))),
            oob_ve_TF=float(rt.metadata.get("column_oob_fractions_max", {}).get("ve_ms", float("nan"))),
            rel_Numba_TF=rel(rn.I_sato, rt.I_sato))
finally:
    GAS_SWARM_TABLES.pop("A05_L7", None)

# ---------------- G8 ----------------
from shared.lxcat import GAS_TABLE_PROVENANCE, validate_gas_table, validate_table_model_consistency
from shared.lxcat_convert import convert_pt_bulk_to_sst_flux, bulk_to_flux_first_order
W, DL = 1.0e5, 1.0
for x in (0.0026, 0.10, 0.19, 0.21, 0.50, 0.95):
    a = x * W / (4 * DL)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            convert_pt_bulk_to_sst_flux(W, a, DL); bulk_to_flux_first_order(W, a, DL); r = "ok"
        except Exception as ex:
            r = "error: " + str(ex)[:80]
    rec(grupo="G8 L3", caso=f"x = 4 D_L nu / W^2 = {x}", avisos=len(wl), resultado=r)
ver = dict(verification_status="verified_lxcat", cross_section_set="A05-test", boltzmann_solver="BOLSIG+", lxcat_download_date="2026-12-07")
for lab, prov in (("unverified", GasProvenance(verification_status="unverified", transport_definition="flux", townsend_definition="pulsed_townsend")),
                  ("verificada sin justificación", GasProvenance(transport_definition="flux", townsend_definition="pulsed_townsend", **ver)),
                  ("verificada con justificación", GasProvenance(transport_definition="flux", townsend_definition="pulsed_townsend", flux_pt_justification="A05: prueba", **ver)),
                  ("verificada, flux + SST (control)", GasProvenance(transport_definition="flux", townsend_definition="steady_state_townsend", **ver))):
    GAS_TABLE_PROVENANCE["A05_L4"] = prov
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            m = validate_table_model_consistency("A05_L4", "flux_coupled_2007"); r = "aceptada" if m is None else "aceptada con mensaje"
        except ValueError as ex:
            r = "ValueError"
    rec(grupo="G8 L4", caso=f"flux + PT con flux_coupled_2007, {lab}", resultado=r, avisos=len(wl))
GAS_TABLE_PROVENANCE.pop("A05_L4", None)
mix = [{"species": "SF6", "fraction": 0.1}, {"species": "N2", "fraction": 0.9}]
for lab, prov in (("verificada, fuente vacía", GasProvenance(gas_mixture=mix, mixture_electron_source="", transport_definition="bulk", townsend_definition="pulsed_townsend", **ver)),
                  ("unverified, fuente vacía", GasProvenance(verification_status="unverified", gas_mixture=mix, mixture_electron_source="")),
                  ("verificada, fuente declarada", GasProvenance(gas_mixture=mix, mixture_electron_source="bolsig_mixture", transport_definition="bulk", townsend_definition="pulsed_townsend", **ver))):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            adv = validate_gas_table(SF6, prov); r = f"aceptada ({sum('mixture_electron_source' in a for a in (adv or []))} recomendaciones)"
        except ValueError as ex:
            r = "ValueError: " + str(ex)[:70]
    rec(grupo="G8 L5", caso=f"mezcla SF6/N2 10/90, {lab}", resultado=r, avisos=len(wl))

keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, "lxcat_g6_g7_g8.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("OK", len(rows))
