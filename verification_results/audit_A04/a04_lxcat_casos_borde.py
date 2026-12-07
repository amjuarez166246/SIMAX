"""Auditoría A04 — LXCat v2: casos borde de lectores, interpolación, conversiones y uso en el solucionador.
Salida: results/audit_A04/lxcat_v2_casos_borde.csv
"""
import copy, csv, os, sys, warnings, dataclasses, json, traceback
import numpy as np

ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ.get("A04_OUT", "results/audit_A04"); os.makedirs(OUT, exist_ok=True)
from shared.lxcat import (parse_bolsig_swarm_table, GasProvenance, validate_gas_table, register_gas_table,
                          assemble_gas_pack_v2, check_table_model_consistency)
from shared.lxcat_readers import (read_bolsig_output, read_lxcat_swarm_legacy, read_lokib_swarm, SwarmColumn)
from shared.lxcat_convert import (convert_pt_bulk_to_sst_flux, convert_sst_flux_to_pt_bulk, pt_to_sst_alpha)
from shared.swarm_presets import _LogLogPchip, get_gas_table, GAS_SWARM_TABLES

rows = []
def rec(**kw):
    rows.append(kw); print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in kw.items()}, flush=True)

# ---------- L1: los 8 casos de formato de A03 con el código v1.5.0 ----------
EN = np.array([200., 250., 300., 361., 400., 500.])
ve = np.array([0.78, 0.93, 1.08, 1.25, 1.35, 1.72]) * 1e5
mu_N = ve / (EN * 1e-21)
alphaN = np.array([0.035, 0.13, 0.34, 0.92, 1.4, 3.6]) * 1e-21
etaN = np.array([1.85, 1.48, 1.18, 0.92, 0.80, 0.56]) * 1e-21
DLN = np.array([1.6, 2.0, 2.3, 2.55, 2.8, 3.4]) * 1e24
DTN = np.array([2.3, 2.8, 3.2, 3.7, 4.0, 5.1]) * 1e24
nu_i = alphaN * ve; nu_a = etaN * ve
cases = {}
cases["CSV simple"] = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n" + "\n".join(
    f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e},{DLN[i]:.6e},{DTN[i]:.6e}" for i in range(6))
cases["BOLSIG+ (movilidad*N, frecuencias)"] = "\t".join(
    ["E/N (Td)", "Mean energy (eV)", "Mobility *N (1/m/V/s)", "Diffusion coefficient *N (1/m/s)",
     "Total ionization freq. /N (m3/s)", "Total attachment freq. /N (m3/s)",
     "Townsend ioniz. coef. alpha/N (m2)", "Townsend attach. coef. eta/N (m2)"]) + "\n" + "\n".join(
    "\t".join(f"{x:.6e}" for x in (EN[i], 5.0, mu_N[i], DTN[i], nu_i[i], nu_a[i], alphaN[i], etaN[i])) for i in range(6))
cases["BOLSIG+ con 'Drift velocity'"] = "\t".join(
    ["E/N (Td)", "Total ionization freq. /N (m3/s)", "Drift velocity (m/s)", "Townsend ioniz. coef. alpha/N (m2)",
     "Townsend attach. coef. eta/N (m2)"]) + "\n" + "\n".join(
    "\t".join(f"{x:.6e}" for x in (EN[i], nu_i[i], ve[i], alphaN[i], etaN[i])) for i in range(6))
blk = lambda proc, col, vals: (f"SPECIES: e / SF6\nPROCESS: E + SF6, {proc}\nCOLUMNS: E/N (Td) | {col}\n-----------------------------\n"
                               + "\n".join(f" {EN[i]:.6e}\t{vals[i]:.6e}" for i in range(6)) + "\n-----------------------------\n")
cases["Bloques LXCat"] = ("DATABASE: UNAM\n" + blk("Drift velocity", "W (m/s)", ve)
    + blk("Ionization coefficient", "alpha/N (m2)", alphaN) + blk("Attachment coefficient", "eta/N (m2)", etaN)
    + blk("Longitudinal diffusion", "N*DL (1/m/s)", DLN))
cases["LoKI-B (Red*)"] = "RedField(Td)  RedDiff((ms)^-1)  RedMob((msV)^-1)  RedTow(m2)  RedAtt(m2)\n" + "\n".join(
    f"{EN[i]:.6e}  {DTN[i]:.6e}  {mu_N[i]:.6e}  {alphaN[i]:.6e}  {etaN[i]:.6e}" for i in range(6))
cases["Un solo espacio"] = "E/N(Td) alpha/N(m2) eta/N(m2) W(m/s) NDL(1/m/s)\n" + "\n".join(
    f"{EN[i]:.6e} {alphaN[i]:.6e} {etaN[i]:.6e} {ve[i]:.6e} {DLN[i]:.6e}" for i in range(6))
cases["Sin difusión"] = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s)\n" + "\n".join(
    f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e}" for i in range(6))
cases["Unidades cm"] = "E/N (Td),alpha/N (cm^2),eta/N (cm^2),W (cm/s),N*DL (1/(m*s))\n" + "\n".join(
    f"{EN[i]},{alphaN[i]*1e4:.6e},{etaN[i]*1e4:.6e},{ve[i]*100:.6e},{DLN[i]:.6e}" for i in range(6))
truth = dict(alpha_over_N_e21=alphaN * 1e21, eta_over_N_e21=etaN * 1e21, ve_ms=ve, DL_N_e24=DLN / 1e24)

def cmp_table(tbl):
    err = {}
    for k, v in truth.items():
        a = np.asarray(getattr(tbl, k))
        if a.size == v.size:
            err[k] = float(np.max(np.abs(a - v) / np.abs(v)))
    return err

for name, text in cases.items():
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tbl = parse_bolsig_swarm_table(text, gas_name="X", K0_p_cm2Vs=0.5, dt_policy="copy_DL")
        tbl = tbl[0] if isinstance(tbl, tuple) else tbl
        e = cmp_table(tbl)
        rec(grupo="L1 lector genérico v1.5.0", caso=name, resultado="importado", max_err_rel=max(e.values()) if e else None,
            detalle=json.dumps({k: float(f"{v:.2e}") for k, v in e.items()}))
    except Exception as ex:  # noqa
        rec(grupo="L1 lector genérico v1.5.0", caso=name, resultado="rechazado", detalle=str(ex)[:160])

# Lectores específicos con los casos que les corresponden
spec = [("read_bolsig_output", read_bolsig_output, "BOLSIG+ (movilidad*N, frecuencias)"),
        ("read_lxcat_swarm_legacy", read_lxcat_swarm_legacy, "Bloques LXCat"),
        ("read_lokib_swarm", read_lokib_swarm, "LoKI-B (Red*)")]
for fname, fn, cname in spec:
    try:
        ds = fn(cases[cname])
        out = {}
        for q, col in ds.columns.items():
            if q in truth:
                out[q] = float(np.max(np.abs(col.values - truth[q]) / truth[q]))
            elif q == "mu_N_si":
                out[q] = float(np.max(np.abs(col.values - mu_N) / mu_N))
        rec(grupo="L1b lector específico", caso=f"{fname} ← {cname}", resultado="importado",
            columnas=",".join(ds.columns.keys()), max_err_rel=max(out.values()) if out else None,
            detalle=json.dumps({k: float(f"{v:.2e}") for k, v in out.items()}))
    except Exception as ex:  # noqa
        rec(grupo="L1b lector específico", caso=f"{fname} ← {cname}", resultado="rechazado", detalle=str(ex)[:200])

# ---------- L2: interpolación log-log frente a respaldo semilog cuando hay un cero ----------
en = np.array([100., 150., 200., 250., 300., 361., 400., 450., 500., 600.])
f_true = lambda x: 20.0 * np.exp(-1500.0 / x)        # alpha/N en 1e-21 m^2, varía 4 órdenes
y = f_true(en)
xq = np.sqrt(en[:-1] * en[1:])                        # puntos medios geométricos
p_ll = _LogLogPchip(en, y)
y0 = y.copy(); y0[0] = 0.0                            # un solo cero (umbral) fuerza el modo semilogx
p_sl = _LogLogPchip(en, y0)
mask = xq > en[1]                                     # comparar solo lejos del punto modificado
e_ll = np.abs(p_ll(xq) / f_true(xq) - 1)[mask]
e_sl = np.abs(p_sl(xq) / f_true(xq) - 1)[mask]
rec(grupo="L2 interpolación", caso="alpha/N 100–600 Td, sin ceros (log-log)", modo=p_ll._mode, max_err_rel=float(e_ll.max()))
rec(grupo="L2 interpolación", caso="mismos datos con alpha/N=0 en 100 Td (cae a semilogx en toda la columna)",
    modo=p_sl._mode, max_err_rel=float(e_sl.max()), detalle=f"error en el tramo 150–200 Td: {float(abs(p_sl(np.array([173.2]))[0]/f_true(173.2)-1)):.3f}")

# ---------- L3: conversiones PT/bulk <-> SST/flux: ida y vuelta ----------
for lab, W, anet, DL in [("Fig. 1(b) SF6 (net=0.8 cm^-1)", 1.25e5, 80.0, 1.0),
                         ("ionización fuerte (net=50 cm^-1, D_L=0.3 m2/s)", 2.5e5, 5000.0, 0.3),
                         ("captura dominante (net=-20 cm^-1)", 1.0e5, -2000.0, 0.5),
                         ("cerca del límite W^2=4 D_L nu (95 %)", 1.0e5, 0.95 * (1.0e5) / (4 * 1.0), 1.0)]:
    try:
        f = convert_pt_bulk_to_sst_flux(W, anet, DL)
        b = convert_sst_flux_to_pt_bulk(f["w_flux_ms"], f["alpha_sst_net_m1"], DL)
        rec(grupo="L3 conversión ida y vuelta", caso=lab,
            alpha_sst_sobre_alpha_pt=f["alpha_sst_net_m1"] / anet,
            err_W_ida_vuelta=(b["W_bulk_ms"] - W) / W, err_alpha_ida_vuelta=(b["alpha_pt_net_m1"] - anet) / anet,
            w_flux_sobre_W=f["w_flux_ms"] / W)
    except Exception as ex:  # noqa
        rec(grupo="L3 conversión ida y vuelta", caso=lab, resultado="error", detalle=str(ex)[:160])

# ---------- L4: matriz de consistencia: flux + PT aceptado con flux_coupled_2007 ----------
GAS_SWARM_TABLES_backup = dict(GAS_SWARM_TABLES)
from shared.lxcat import GAS_TABLE_PROVENANCE
for tdef, twdef in [("flux", "pulsed_townsend"), ("flux", "steady_state_townsend"), ("bulk", "pulsed_townsend")]:
    GAS_TABLE_PROVENANCE["SF6"] = GasProvenance(transport_definition=tdef, townsend_definition=twdef)
    rec(grupo="L4 matriz de consistencia", caso=f"{tdef}+{twdef}",
        con_flux_coupled=str(check_table_model_consistency("SF6", "flux_coupled_2007") is None),
        con_standard_drift=str(check_table_model_consistency("SF6", "standard_drift") is None))

# ---------- L5: mezcla sin fuente electrónica declarada ----------
base = get_gas_table("SF6")
mix_tbl = dataclasses.replace(base, name="SF6N2_test")
for src in ("", "linear_average"):
    try:
        validate_gas_table(mix_tbl, GasProvenance(gas_mixture=[{"species": "SF6", "fraction": 0.1}, {"species": "N2", "fraction": 0.9}],
                                                  mixture_electron_source=src))
        rec(grupo="L5 mezclas", caso=f"SF6/N2 10/90, mixture_electron_source={src!r}", resultado="aceptada")
    except Exception as ex:  # noqa
        rec(grupo="L5 mezclas", caso=f"SF6/N2 10/90, mixture_electron_source={src!r}", resultado="rechazada", detalle=str(ex)[:140])

# ---------- L6: ¿usa el solucionador delta/N y sigma/N dependientes de E/N? ----------
from shared.swarm_presets import get_deurquijo_2007_presets
from cpu_version.solver import run_cpu_simulation
cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
cfg.space_charge.enabled = True
cfg.space_charge.swarm_scaling_mode = "field_dependent_table"
cfg.space_charge.poisson_update_interval = 1
cfg.space_charge.gas_table_name = "SF6"
cfg.mesh.nr, cfg.mesh.nz = 12, 150
cfg.numerics.output_samples = 200
cfg.laser.n0_electrons = 3.0e8
cfg.swarm.gas_name = 'SF6'
res = {}
for lab, dval in (("delta/N=0", 0.0), ("delta/N=5e-21 m2", 5.0)):
    t2 = dataclasses.replace(base, name="SF6", delta_over_N_e21=np.full(base.en_td.size, dval),
                             sigma_over_N_e21=np.full(base.en_td.size, dval))
    register_gas_table(t2, GasProvenance(), overwrite=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_cpu_simulation(cfg)
    res[lab] = np.asarray(r.I_sato if hasattr(r, "I_sato") else r.current_sato_a)
d = float(np.max(np.abs(res["delta/N=0"] - res["delta/N=5e-21 m2"])) / max(float(np.max(np.abs(res["delta/N=0"]))), 1e-30))
rec(grupo="L6 uso en el solucionador", caso="tabla SF6 con delta/N y sigma/N = 0 frente a 5e-21 m2 (modo tabla, carga espacial)",
    max_dif_rel_corriente=d, resultado=("sin efecto: el solucionador no usa estas columnas" if d == 0.0 else "con efecto"))

# ---------- L7: rango por columna silenciado en el solucionador ----------
colA = SwarmColumn("alpha_over_N_e21", EN, alphaN * 1e21)
colV = SwarmColumn("ve_ms", np.array([300., 361., 400., 500.]), ve[2:])     # rango más corto: 300–500 Td
colD = SwarmColumn("DL_N_e24", EN, DLN / 1e24)
colE = SwarmColumn("eta_over_N_e21", EN, etaN * 1e21)
tblR, provR = assemble_gas_pack_v2(gas_name="RANGO", columns={"alpha_over_N_e21": colA, "ve_ms": colV, "DL_N_e24": colD,
                                                             "eta_over_N_e21": colE}, K0_p_cm2Vs=0.5, dt_policy="copy_DL")
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    v1 = tblR.evaluate_si(np.array([220.0]), 1.0e24, warn_out_of_range=False)
n_silent = len(wl)
with warnings.catch_warnings(record=True) as wl2:
    warnings.simplefilter("always")
    tblR.evaluate_si(np.array([220.0]), 1.0e24, warn_out_of_range=True)
rec(grupo="L7 rango por columna", caso="v_e tabulada 300–500 Td, consulta a 220 Td (unverified)",
    avisos_como_lo_llama_el_solucionador=n_silent, avisos_con_warn_true=len(wl2),
    ve_devuelta_ms=float(v1["ve"][0]), ve_en_300Td_ms=float(ve[2]))

keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, "lxcat_v2_casos_borde.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("OK", len(rows))
