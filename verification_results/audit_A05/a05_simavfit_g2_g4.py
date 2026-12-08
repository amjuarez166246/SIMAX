"""Auditoría A05 — G2 y G4 de SIMAV-Fit con mediciones propias sobre v1.5.1-a04.

Mismo caso que A04 (Fig. 1(b) 5 ns, malla 1x200, osciloscopio 4 GS/s con 50 ns de pretrigger, ruido 1 % del pico
estimado del pretrigger, f_rel=0.005, fit_baseline=True). Cada caso registra sesgo relativo, z = (est - verdad)/sigma
y las banderas nuevas (baseline_drift_warning, n_saturated_points, t0_at_bound_warning, aviso DW).
Variables: SIMAV_ROOT, A05_OUT. Salida: simavfit_g2_g4.csv
"""
import copy, csv, os, sys, time, warnings
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A05_OUT"]; os.makedirs(OUT, exist_ok=True)
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import (FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace,
                       run_multifidelity_fit, build_fit_report_dict)

PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
CFG = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
CFG.swarm.DL_e_cm2s = 1.0e4; CFG.swarm.DT_e_cm2s = 1.0e4; CFG.numerics.output_samples = 400
MODEL = ForwardModel(CFG, PN)
T_SIM, I_SIM = MODEL.evaluate(pack_params(TRUE, PN), FID, use_cache=False)
IPK = float(np.max(I_SIM)); DT = 0.25e-9; SIG = 0.01 * IPK
T = np.arange(-50e-9, 210e-9 + DT / 2, DT)
X0 = pack_params({"ve": TRUE["ve"] * 1.05, "net": 0.7, "DL": TRUE["DL"] * 1.2}, PN)
PRE = (-50e-9, -2e-9)
rows = []

def clean(shift=0.0):
    return np.interp(T - shift, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1]))

def noise(rng, sig=SIG, rho=0.0):
    w = rng.standard_normal(T.size)
    if rho <= 0: return sig * w
    e = np.empty_like(w); e[0] = w[0]; s = np.sqrt(1 - rho * rho)
    for i in range(1, w.size): e[i] = rho * e[i - 1] + s * w[i]
    return sig * e

def prep(y, name, **kw):
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter("always")
        tr = preprocess_trace(TraceData.from_arrays(T, y, name=name, pretrigger_window_s=PRE), **kw)
    return tr, [str(w.message) for w in cw]

def fit(trs, **kw):
    kw.setdefault("f_rel", 0.005); kw.setdefault("fit_baseline", True)
    kw.setdefault("verify_mesh", False); kw.setdefault("fine_fidelity", None)
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        res = run_multifidelity_fit(MODEL, trs, kw.pop("x0", X0), coarse_fidelity=FID, **kw)
        wall = time.perf_counter() - t0
    return res, [str(w.message) for w in cw], wall

def rec(case, res, tr, pw, fw, wall, extra=None):
    d = {"caso": case}
    for p in PN:
        est, s = res.params_phys[p], res.uncertainty.sigma_phys[p]
        d[f"{p}_sesgo_rel"] = (est - TRUE[p]) / TRUE[p]; d[f"{p}_z"] = (est - TRUE[p]) / s
    s0 = res.trace_summaries[0]
    d["max_abs_z"] = max(abs(d[f"{p}_z"]) for p in PN)
    d["DW"] = s0.durbin_watson; d["aviso_DW"] = bool(s0.systematic_residual_warning)
    d["t0_ns"] = s0.t0_s * 1e9; d["t0_at_bound_warning"] = bool(getattr(s0, "t0_at_bound_warning", False))
    d["baseline_drift_warning"] = bool(tr.baseline_drift_warning); d["n_saturated_points"] = int(tr.n_saturated_points)
    d["avisos_preproceso"] = " | ".join(m[:90] for m in pw); d["avisos_ajuste"] = " | ".join(sorted(set(m[:90] for m in fw)))[:400]
    d["wall_s"] = round(wall, 1)
    if extra: d.update(extra)
    rows.append(d)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if not k.startswith("avisos")}, flush=True)

# ---- E2: deriva lineal de línea base
for amp in (0.02, 0.05):
    rng = np.random.default_rng(3)
    drift = amp * IPK * (T - T[0]) / (T[-1] - T[0])
    y = clean() + drift + noise(rng)
    for bm in ("constant", "linear"):
        tr, pw = prep(y, f"E2_{bm}", baseline_model=bm)
        res, fw, wall = fit([tr], baseline_model=bm)
        rec(f"E2 deriva {amp*100:.0f} %, ruido 1 %, baseline_model={bm}", res, tr, pw, fw, wall)
# Condición de la prueba de Antigravity: deriva 5 %, ruido 0.2 %
rng = np.random.default_rng(3)
y = clean() + 0.05 * IPK * (T - T[0]) / (T[-1] - T[0]) + noise(rng, sig=0.002 * IPK)
tr, pw = prep(y, "E2_test", baseline_model="constant")
rows.append({"caso": "E2 condición de la prueba: deriva 5 %, ruido 0.2 %, constant (solo preproceso)",
             "baseline_drift_warning": bool(tr.baseline_drift_warning)}); print(rows[-1], flush=True)
# Barrido de detección del aviso de deriva (solo preproceso, 20 semillas por punto, ruido 1 %)
for amp in (0.02, 0.05, 0.10, 0.20):
    n_warn = 0
    for s in range(20):
        rng = np.random.default_rng(1000 + s)
        y = clean() + amp * IPK * (T - T[0]) / (T[-1] - T[0]) + noise(rng)
        tr, _ = prep(y, "E2_scan", baseline_model="constant")
        n_warn += int(tr.baseline_drift_warning)
    rows.append({"caso": f"E2 detección: deriva {amp*100:.0f} %, ruido 1 %, 20 semillas", "avisos_de_deriva_de_20": n_warn})
    print(rows[-1], flush=True)
n_fp = 0
for s in range(20):
    rng = np.random.default_rng(2000 + s)
    tr, _ = prep(clean() + noise(rng), "E2_null", baseline_model="constant"); n_fp += int(tr.baseline_drift_warning)
rows.append({"caso": "E2 falsos positivos: sin deriva, ruido 1 %, 20 semillas", "avisos_de_deriva_de_20": n_fp}); print(rows[-1], flush=True)

# ---- E3: saturación
for clip in (0.90, 0.75):
    rng = np.random.default_rng(4)
    y = np.minimum(clean() + noise(rng), clip * IPK)
    tr, pw = prep(y, f"E3_{clip}")
    res, fw, wall = fit([tr])
    rec(f"E3 saturación al {clip*100:.0f} % (recorte exacto)", res, tr, pw, fw, wall,
        extra={"muestras_recortadas_reales": int(np.sum(y >= clip * IPK))})
# Variante realista: la cuantización del digitalizador sobre una traza promediada de 16 disparos
rng = np.random.default_rng(14)
shots = [np.minimum(clean() + noise(rng, sig=SIG * 4.0), 0.90 * IPK) for _ in range(16)]
y = np.mean(shots, axis=0)
tr, pw = prep(y, "E3_promedio16")
res, fw, wall = fit([tr])
rec("E3 saturación 90 % en cada disparo, traza = promedio de 16", res, tr, pw, fw, wall,
    extra={"muestras_recortadas_reales": int(np.sum(np.max(shots, axis=0) >= 0.90 * IPK))})

# ---- E1: desfase de t0
for sh, bounds in ((20e-9, (-30e-9, 30e-9)), (20e-9, (-5e-9, 5e-9)), (8e-9, (-5e-9, 5e-9)), (3e-9, (-5e-9, 5e-9))):
    rng = np.random.default_rng(2)
    tr, pw = prep(clean(sh) + noise(rng), "E1")
    res, fw, wall = fit([tr], fit_t0=True, t0_bounds_s=bounds)
    rec(f"E1 t0=+{sh*1e9:.0f} ns, cotas ±{bounds[1]*1e9:.0f} ns", res, tr, pw, fw, wall, extra={"t0_true_ns": sh * 1e9})

# ---- E0b: Durbin–Watson con ruido AR(1) tau = 2 ns y con ruido blanco (ajuste completo, 20 semillas)
rho = float(np.exp(-DT / 2e-9))
for label, r in (("AR(1) tau=2 ns", rho), ("blanco", 0.0)):
    n_dw = 0; hits = {p: 0 for p in PN}; t0w = time.perf_counter()
    for s in range(20):
        rng = np.random.default_rng(500 + s)
        tr, _ = prep(clean() + noise(rng, rho=r), f"E0b_{s}")
        res, _, _ = fit([tr])
        n_dw += int(res.trace_summaries[0].systematic_residual_warning)
        for p in PN:
            hits[p] += int(abs(res.params_phys[p] - TRUE[p]) <= res.uncertainty.sigma_phys[p])
    rows.append({"caso": f"E0b ajuste completo, ruido {label}, 20 semillas", "avisos_DW_de_20": n_dw,
                 **{f"cobertura_1sigma_{p}": hits[p] / 20 for p in PN}, "wall_s": round(time.perf_counter() - t0w, 1)})
    print(rows[-1], flush=True)

# ---- G4: calibraciones
rng = np.random.default_rng(7)
tr, pw = prep(clean() + noise(rng), "G4")
dd = 0.01 * CFG.mesh.gap_d_cm
res, fw, wall = fit([tr], calibrations={"d": dd, "p": 0.01 * CFG.swarm.pressure_torr,
                                        "T": 0.01 * CFG.swarm.temperature_k, "tau_rc": 0.2e-9})
for ck, sh in res.uncertainty.calibration_shifts.items():
    d = {"caso": f"G4 desplazamiento reportado: {ck}"}
    for p in PN:
        d[f"{p}_desplazamiento_rel"] = sh[p] / res.params_phys[p]; d[f"{p}_desplazamiento/sigma"] = sh[p] / res.uncertainty.sigma_phys[p]
    rows.append(d); print(d, flush=True)
# Reajustes independientes (modelo perturbado, misma traza, semilla = óptimo nominal)
from shared.grid import CylindricalGrid
from shared.circuit import rc_time_constant_s
g = CylindricalGrid(CFG.mesh, CFG.laser.diameter_m); tau0, _ = rc_time_constant_s(CFG.circuit, g.r_elec, g.d)
c_d = copy.deepcopy(CFG); c_d.mesh.gap_d_cm += dd
for key, m2 in (("d", ForwardModel(c_d, PN)), ("tau_rc", ForwardModel(CFG, PN, tau_rc_fixed_s=tau0 + 0.2e-9))):
    r2 = run_multifidelity_fit(m2, [tr], res.x_opt, coarse_fidelity=FID, fine_fidelity=None,
                               f_rel=0.005, fit_baseline=True, verify_mesh=False)
    d = {"caso": f"G4 reajuste independiente: {key}", "metodo": res.uncertainty.calibration_methods.get(key, "")}
    for p in PN:
        act = r2.params_phys[p] - res.params_phys[p]; rp = res.uncertainty.calibration_shifts[key][p]
        d[f"{p}_desplazamiento_rel"] = act / res.params_phys[p]
        d[f"{p}_reportado/real"] = rp / act if act != 0 else float("nan")
    rows.append(d); print(d, flush=True)
rows.append({"caso": "G4 métodos", "metodo": str(res.uncertainty.calibration_methods), "tau0_ns": tau0 * 1e9}); print(rows[-1], flush=True)
rep = build_fit_report_dict(CFG, [tr], res)
rq = rep.get("reduced_quantities", {})
for k, v in rq.items():
    cs = v.get("calibration_shifts", {})
    rows.append({"caso": f"G4 cantidad reducida {k}", "valor": v.get("value"),
                 **{f"desplazamiento_rel_{c}": (cs[c] / v["value"] if v.get("value") else float("nan")) for c in cs},
                 "sigma_total_rel": (v.get("sigma_total", 0) / v["value"] if v.get("value") else float("nan"))})
    print(rows[-1], flush=True)

keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, "simavfit_g2_g4.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("OK", len(rows))
