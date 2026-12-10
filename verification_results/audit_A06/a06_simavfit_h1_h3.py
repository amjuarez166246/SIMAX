"""Auditoría A06 — H1, H2 y H3 de SIMAV-Fit con mediciones propias sobre v1.5.2-a05.

Mismo caso que A05 (a05_simavfit_g2_g4.py): Fig. 1(b) 5 ns, malla 1x200, osciloscopio 4 GS/s, pretrigger de 50 ns,
ruido 1 % del pico estimado del pretrigger, f_rel=0.005, fit_baseline=True y, salvo que se diga, el flujo por omisión
de v1.5.2 (baseline_model="auto", umbral DW estadístico, detector de recorte parcial).
Uso: python a06_simavfit_h1_h3.py <indice_trabajador> <n_trabajadores>   (reparte los casos por índice)
Variables: SIMAV_ROOT, A06_OUT. Salida: simavfit_h1_h3_parte<k>.csv
"""
import copy, csv, os, sys, time, warnings
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A06_OUT"]; os.makedirs(OUT, exist_ok=True)
K, NW = int(sys.argv[1]), int(sys.argv[2])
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
RHO = float(np.exp(-DT / 2e-9))

def clean(shift=0.0):
    return np.interp(T - shift, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1]))
def noise(rng, sig=SIG, rho=0.0):
    w = rng.standard_normal(T.size)
    if rho <= 0: return sig * w
    e = np.empty_like(w); e[0] = w[0]; s = np.sqrt(1 - rho * rho)
    for i in range(1, w.size): e[i] = rho * e[i - 1] + s * w[i]
    return sig * e
def drift(amp):
    return amp * IPK * (T - T[0]) / (T[-1] - T[0])
def averaged16(clip_frac=0.90, seed=14):
    rng = np.random.default_rng(seed)
    shots = [np.minimum(clean() + noise(rng, sig=SIG * 4.0), clip_frac * IPK) for _ in range(16)]
    return np.mean(shots, axis=0), int(np.sum(np.max(shots, axis=0) >= clip_frac * IPK))

def run_case(case, y, prep_kw=None, fit_kw=None, extra=None, pn=PN, report=False):
    prep_kw = prep_kw or {}; fit_kw = dict(fit_kw or {})
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter("always")
        tr = preprocess_trace(TraceData.from_arrays(T, y, name=case[:40], pretrigger_window_s=PRE), **prep_kw)
        t0 = time.perf_counter()
        model = MODEL if pn == PN else ForwardModel(CFG, pn)
        x0 = X0 if pn == PN else pack_params({"ve": TRUE["ve"] * 1.05, "net": 0.7, "sum": 16.4, "DL": TRUE["DL"] * 1.2}, pn)
        res = run_multifidelity_fit(model, [tr], x0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.005,
                                    fit_baseline=True, verify_mesh=False, **fit_kw)
        wall = time.perf_counter() - t0
    msgs = sorted(set(str(w.message)[:80] for w in cw))
    s0 = res.trace_summaries[0]; bs = res.baseline_selection or {}
    d = {"caso": case, "baseline_seleccionado": res.baseline_model_selected, "baseline_pedido": res.baseline_model_requested,
         "delta_bic": bs.get("delta_bic", ""), "F_eff": bs.get("f_effective", ""), "n_eff": bs.get("n_eff", ""),
         "DW": s0.durbin_watson, "DW_umbral": s0.dw_threshold, "aviso_DW": bool(s0.systematic_residual_warning),
         "recorte_parcial": bool(s0.possible_partial_saturation), "n_saturados_enmascarados": int(tr.n_saturated_points),
         "aviso_recorte_parcial_emitido": any("partial saturation" in m for m in msgs), "wall_s": round(wall, 1)}
    for p in ("ve", "net", "DL"):
        est, s = res.params_phys[p], res.uncertainty.sigma_phys[p]
        d[f"{p}_sesgo_rel"] = (est - TRUE[p]) / TRUE[p]; d[f"{p}_z"] = (est - TRUE[p]) / s
    if report:
        rep = build_fit_report_dict(CFG, [tr], res)
        d["json_baseline_selection_presente"] = bool(rep.get("baseline_selection"))
        d["json_dw_threshold_presente"] = "dw_threshold" in rep["traces"][0]
        d["json_possible_partial_saturation"] = rep["traces"][0].get("possible_partial_saturation")
        d["json_nota_sum"] = len(rep.get("reduced_quantities_notes", []))
        d["json_nota_en_alpha_over_N"] = "note" in rep["reduced_quantities"].get("alpha_over_N_e21", {})
    if extra: d.update(extra)
    return d

JOBS = []
# H1
JOBS.append(("H1 E2 deriva 2 %, ruido 1 %, semilla 3, flujo por omisión (auto)", lambda: run_case(
    "H1 E2 deriva 2 %, ruido 1 %, semilla 3, flujo por omisión (auto)", clean() + drift(0.02) + noise(np.random.default_rng(3)), report=True)))
JOBS.append(("H1 E2 deriva 5 %, ruido 1 %, semilla 3, auto", lambda: run_case(
    "H1 E2 deriva 5 %, ruido 1 %, semilla 3, auto", clean() + drift(0.05) + noise(np.random.default_rng(3)))))
for s in range(1000, 1020):
    JOBS.append((f"H1 barrido deriva 2 % semilla {s}", (lambda s=s: run_case(f"H1 barrido deriva 2 % semilla {s}",
        clean() + drift(0.02) + noise(np.random.default_rng(s)), extra={"grupo": "barrido_2pct", "semilla": s}))))
for s in range(2000, 2020):
    JOBS.append((f"H1 sin deriva semilla {s}", (lambda s=s: run_case(f"H1 sin deriva, ruido blanco 1 %, semilla {s}",
        clean() + noise(np.random.default_rng(s)), extra={"grupo": "sin_deriva_blanco", "semilla": s}))))
# H2
yavg, n_aff = averaged16()
JOBS.append(("H2 promedio 16 con nivel", lambda: run_case("H2 promedio de 16 disparos recortados al 90 %, con saturation_level = nivel de recorte",
    yavg, prep_kw={"saturation_level_a": 0.90 * IPK}, extra={"muestras_afectadas": n_aff}, report=True)))
JOBS.append(("H2 promedio 16 sin nivel", lambda: run_case("H2/H3 promedio de 16 disparos recortados al 90 %, sin nivel declarado",
    yavg, extra={"muestras_afectadas": n_aff}, report=True)))
for clip in (0.90, 0.75):
    JOBS.append((f"H2 recorte exacto {clip}", (lambda clip=clip: run_case(f"H2 recorte exacto al {clip*100:.0f} %, sin nivel declarado",
        np.minimum(clean() + noise(np.random.default_rng(4)), clip * IPK)))))
# H2/H3 falsos positivos
for s in range(500, 520):
    JOBS.append((f"E0b AR1 {s}", (lambda s=s: run_case(f"E0b AR(1) tau=2 ns, semilla {s}", clean() + noise(np.random.default_rng(s), rho=RHO),
        extra={"grupo": "E0b_AR1", "semilla": s}))))
    JOBS.append((f"E0 blanco {s}", (lambda s=s: run_case(f"E0 ruido blanco, semilla {s}", clean() + noise(np.random.default_rng(s)),
        extra={"grupo": "E0_blanco", "semilla": s}))))
# H3 sensibilidad
JOBS.append(("H3 E2 5 % constante", lambda: run_case("H3 E2 deriva 5 %, ruido 1 %, semilla 3, baseline constant explícito",
    clean() + drift(0.05) + noise(np.random.default_rng(3)), fit_kw={"baseline_model": "constant"})))
JOBS.append(("H3 E2 2 % constante", lambda: run_case("H3 E2 deriva 2 %, ruido 1 %, semilla 3, baseline constant explícito",
    clean() + drift(0.02) + noise(np.random.default_rng(3)), fit_kw={"baseline_model": "constant"})))
JOBS.append(("H3 E2 5 % constante AR1", lambda: run_case("H3 (informativo) E2 deriva 5 %, ruido AR(1) tau=2 ns, semilla 3, constant explícito",
    clean() + drift(0.05) + noise(np.random.default_rng(3), rho=RHO), fit_kw={"baseline_model": "constant"})))
# H5 nota de 'sum'
JOBS.append(("H5 sum libre", lambda: run_case("H5 reporte con sum libre (ve, net, sum, DL), sin deriva, semilla 3",
    clean() + noise(np.random.default_rng(3)), pn=("ve", "net", "sum", "DL"), report=True)))

mine = [j for i, j in enumerate(JOBS) if i % NW == K]
rows = []
for name, fn in mine:
    try:
        rows.append(fn())
    except Exception as ex:
        rows.append({"caso": name, "error": repr(ex)[:300]})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, f"simavfit_h1_h3_parte{K}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("OK", len(rows), "de", len(JOBS))
