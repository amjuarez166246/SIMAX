"""Auditoría A07 — I2: dw_threshold_basis / dw_threshold_note en el reporte JSON y validez del argumento de la Opción (b).

Mismo caso que A06 (a06_simavfit_h1_h3.py): Fig. 1(b) 5 ns, malla 1x200, 4 GS/s, pretrigger 50 ns, ruido 1 % del pico.
Casos: (1) ruido blanco sin deriva; (2) AR(1) tau = 2 ns sin deriva; (3) caso informativo de A06: deriva 5 % + AR(1),
baseline constant explícito. Para cada uno se registra DW (preblanqueado y crudo), umbral con N_eff (implementado) y el
umbral que daría la Opción (a) con N_fit, max(0.5, 2 - 3*2/sqrt(N_fit)), y la base declarada en el JSON.
Además se recalcula, sobre las 20 semillas AR(1) y las 20 blancas de audit_A06/simavfit_h1_h3.csv, cuántos avisos daría la Opción (a).
Variables: SIMAV_ROOT, A07_OUT, A06_CSV. Salida: i2_dw_threshold_basis.txt
"""
import copy, csv, os, sys, warnings
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A07_OUT"]; os.makedirs(OUT, exist_ok=True)
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import (FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace,
                       run_multifidelity_fit, build_fit_report_dict)
L = []
def log(s=""):
    L.append(s); print(s, flush=True)

PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
CFG = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
CFG.swarm.DL_e_cm2s = 1.0e4; CFG.swarm.DT_e_cm2s = 1.0e4; CFG.numerics.output_samples = 400
MODEL = ForwardModel(CFG, PN)
T_SIM, I_SIM = MODEL.evaluate(pack_params(TRUE, PN), FID, use_cache=False)
IPK = float(np.max(I_SIM)); DT = 0.25e-9; SIG = 0.01 * IPK
T = np.arange(-50e-9, 210e-9 + DT / 2, DT)
X0 = pack_params({"ve": TRUE["ve"] * 1.05, "net": 0.7, "DL": TRUE["DL"] * 1.2}, PN)
PRE = (-50e-9, -2e-9); RHO = float(np.exp(-DT / 2e-9))
clean = np.interp(T, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1]))
def noise(rng, rho=0.0):
    w = rng.standard_normal(T.size)
    if rho <= 0: return SIG * w
    e = np.empty_like(w); e[0] = w[0]; s = np.sqrt(1 - rho * rho)
    for i in range(1, w.size): e[i] = rho * e[i - 1] + s * w[i]
    return SIG * e
drift = 0.05 * IPK * (T - T[0]) / (T[-1] - T[0])
CASES = [("blanco, sin deriva, semilla 3", clean + noise(np.random.default_rng(3)), {}),
         ("AR(1) tau=2 ns, sin deriva, semilla 3", clean + noise(np.random.default_rng(3), RHO), {}),
         ("informativo A06: deriva 5 % + AR(1), constant explícito, semilla 3", clean + drift + noise(np.random.default_rng(3), RHO),
          {"baseline_model": "constant"})]
log(f"rho(AR(1), tau = 2 ns, dt = 0.25 ns) = {RHO:.4f}; atenuación de una deriva lenta por el preblanqueo, 1 - rho = {1 - RHO:.4f}")
for name, y, kw in CASES:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = preprocess_trace(TraceData.from_arrays(T, y, name=name[:40], pretrigger_window_s=PRE))
        res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.005,
                                    fit_baseline=True, verify_mesh=False, **kw)
        rep = build_fit_report_dict(CFG, [tr], res)
    t0 = rep["traces"][0]; s0 = res.trace_summaries[0]
    n_fit = int(s0.n_fit_points)
    thr_a = max(0.5, 2 - 3 * 2 / np.sqrt(n_fit)) if n_fit else float("nan")
    log(f"- {name}: rho1_pretrigger = {tr.rho1_pretrigger:.3f}; DW preblanqueado = {t0['durbin_watson']:.3f}, DW crudo = {t0['durbin_watson_raw']:.3f}; "
        f"umbral implementado = {t0['dw_threshold']:.3f}; umbral Opción (a) con N_fit = {n_fit}: {thr_a:.3f}; "
        f"aviso = {t0['systematic_residual_warning']}; net_z = {(res.params_phys['net'] - 0.8) / res.uncertainty.sigma_phys['net']:.2f}; "
        f"baseline = {res.baseline_model_selected}")
    log(f"    dw_threshold_basis = {t0.get('dw_threshold_basis')!r}")
    log(f"    dw_threshold_note presente = {bool(t0.get('dw_threshold_note'))}")

# Opción (a) sobre las semillas de A06
rows = list(csv.DictReader(open(os.environ["A06_CSV"], encoding="utf-8")))
for g in ("E0b_AR1", "E0_blanco"):
    s = [r for r in rows if r.get("grupo") == g]
    dw = np.array([float(r["DW"]) for r in s]); thr = np.array([float(r["DW_umbral"]) for r in s])
    log(f"A06 {g} ({len(s)} semillas): avisos con el umbral implementado = {int(np.sum(dw < thr))}; "
        f"avisos con la Opción (a), umbral N_fit = 1.793 = {int(np.sum(dw < 1.793))}; DW mín = {dw.min():.3f}")
open(os.path.join(OUT, "i2_dw_threshold_basis.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
