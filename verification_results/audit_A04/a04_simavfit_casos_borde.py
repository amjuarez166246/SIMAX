"""Auditoría A04 — casos borde de SIMAV-Fit con el flujo por omisión (como lo usaría el grupo).

Todas las trazas son sintéticas, generadas con el mismo ForwardModel (Fig. 1(b), 5 ns) salvo E7,
que genera la "verdad" con una malla 4x más fina que la fidelidad fina del ajuste.
A diferencia de las pruebas A1–A10, aquí NO se pasa sigma_override_a: el ruido se estima del pretrigger
(o sin él), y se usan f_rel=0.005 y fit_baseline=True como en la CLI.
Salida: results/audit_A04/simavfit_casos_borde.csv
"""
import copy, csv, os, sys, time, json
import numpy as np

ROOT = os.environ["SIMAV_ROOT"]
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import (FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace,
                       run_multifidelity_fit, estimate_analytical_seed, MeshInsufficientError)
from simav_fit.uncertainty import propagate_calibration_uncertainties

OUT = os.environ.get("A04_OUT", "results/audit_A04")
os.makedirs(OUT, exist_ok=True)
PN = ("ve", "net", "DL")
TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)


def base_cfg():
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4
    cfg.swarm.DT_e_cm2s = 1.0e4
    cfg.numerics.output_samples = 400
    return cfg


CFG = base_cfg()
MODEL = ForwardModel(CFG, PN)
T_SIM, I_SIM = MODEL.evaluate(pack_params(TRUE, PN), FID, use_cache=False)
IPK = float(np.max(I_SIM))
DT = 0.25e-9  # 4 GS/s
X0 = pack_params({"ve": TRUE["ve"] * 1.05, "net": 0.7, "DL": TRUE["DL"] * 1.2}, PN)
rows = []


def clean(t, shift=0.0, true=TRUE, model=MODEL, fid=FID):
    if true is TRUE and model is MODEL and fid is FID:
        ts, Is = T_SIM, I_SIM
    else:
        ts, Is = model.evaluate(pack_params(true, PN), fid, use_cache=False)
    return np.interp(t - shift, ts, Is, left=0.0, right=float(Is[-1]))


def noise(rng, n, sig, rho=0.0):
    w = rng.standard_normal(n)
    if rho <= 0:
        return sig * w
    e = np.empty(n); e[0] = w[0]
    s = np.sqrt(1 - rho * rho)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + s * w[i]
    return sig * e


def fit(tr_list, model=MODEL, x0=X0, **kw):
    kw.setdefault("f_rel", 0.005); kw.setdefault("fit_baseline", True)
    kw.setdefault("verify_mesh", False); kw.setdefault("fine_fidelity", None)
    return run_multifidelity_fit(model, tr_list, x0, coarse_fidelity=FID, **kw)


def record(case, res, true=TRUE, extra=None, sig_true=None, tr=None):
    d = {"caso": case}
    for p in PN:
        est, s = res.params_phys[p], res.uncertainty.sigma_phys[p]
        d[f"{p}_est"] = est; d[f"{p}_sigma"] = s
        d[f"{p}_sesgo_rel"] = (est - true[p]) / true[p] if true[p] != 0 else est - true[p]
        d[f"{p}_z"] = (est - true[p]) / s
    d["chi2_red"] = res.uncertainty.chi2_red
    d["rho_eff"] = res.uncertainty.rho1_effective
    s0 = res.trace_summaries[0]
    d["DW"] = s0.durbin_watson; d["aviso_sistematico"] = s0.systematic_residual_warning
    d["t0_ns"] = s0.t0_s * 1e9; d["A"] = s0.amplitude; d["b_rel"] = s0.baseline / IPK
    if tr is not None:
        d["sigma_est_rel"] = tr.sigma_a / IPK
        if sig_true:
            d["sigma_est/sigma_true"] = tr.sigma_a / sig_true
    if extra:
        d.update(extra)
    rows.append(d)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)


# Common time axis with 50 ns pretrigger
t_pre = np.arange(-50e-9, 210e-9 + DT / 2, DT)
t_nopre = np.arange(0.0, 210e-9 + DT / 2, DT)
SIG = 0.01 * IPK

# E0: flujo por omisión, pretrigger, ruido blanco 1 %
rng = np.random.default_rng(1)
y = clean(t_pre) + noise(rng, t_pre.size, SIG)
tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E0", pretrigger_window_s=(-50e-9, -2e-9)))
record("E0 omisión, pretrigger, blanco 1 %", fit([tr]), sig_true=SIG, tr=tr)

# E0b: ruido AR(1) (tau = 2 ns -> rho = exp(-0.25/2))
rho = float(np.exp(-DT / 2e-9))
y = clean(t_pre) + noise(rng, t_pre.size, SIG, rho)
tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E0b", pretrigger_window_s=(-50e-9, -2e-9)))
record("E0b omisión, pretrigger, AR(1) tau=2 ns", fit([tr]), sig_true=SIG, tr=tr, extra={"rho_true": rho})

# E1: desfase t0 = +3, +8 y +20 ns, con fit_t0 y límites por omisión (±5 ns); luego con límites amplios
for sh in (3e-9, 8e-9, 20e-9):
    rng = np.random.default_rng(2)
    y = clean(t_pre, shift=sh) + noise(rng, t_pre.size, SIG)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E1", pretrigger_window_s=(-50e-9, -2e-9)))
    try:
        record(f"E1 t0=+{sh*1e9:.0f} ns, fit_t0, límites ±5 ns", fit([tr], fit_t0=True), tr=tr, extra={"t0_true_ns": sh * 1e9})
    except Exception as e:  # noqa
        rows.append({"caso": f"E1 t0=+{sh*1e9:.0f} ns", "error": repr(e)[:200]})
    if sh > 5e-9:
        try:
            record(f"E1 t0=+{sh*1e9:.0f} ns, fit_t0, límites ±30 ns", fit([tr], fit_t0=True, t0_bounds_s=(-30e-9, 30e-9)), tr=tr, extra={"t0_true_ns": sh * 1e9})
        except Exception as e:  # noqa
            rows.append({"caso": f"E1b t0=+{sh*1e9:.0f} ns", "error": repr(e)[:200]})

# E2: deriva lineal de línea base (0 -> +2 % y 0 -> +5 % del pico en 260 ns)
for amp in (0.02, 0.05):
    rng = np.random.default_rng(3)
    drift = amp * IPK * (t_pre - t_pre[0]) / (t_pre[-1] - t_pre[0])
    y = clean(t_pre) + drift + noise(rng, t_pre.size, SIG)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E2", pretrigger_window_s=(-50e-9, -2e-9)))
    record(f"E2 deriva lineal {amp*100:.0f} % del pico", fit([tr]), tr=tr)

# E3: saturación del osciloscopio (recorte al 90 % y 75 % del pico)
for clip in (0.90, 0.75):
    rng = np.random.default_rng(4)
    y = np.minimum(clean(t_pre) + noise(rng, t_pre.size, SIG), clip * IPK)
    tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E3", pretrigger_window_s=(-50e-9, -2e-9)))
    record(f"E3 saturación al {clip*100:.0f} % del pico", fit([tr]), tr=tr,
           extra={"muestras_recortadas": int(np.sum(y >= clip * IPK))})

# E4: régimen alpha < eta (net = -1.5 cm^-1), con semilla analítica
true4 = {"ve": 1.25e7, "net": -1.5, "DL": 1.0e4}
rng = np.random.default_rng(5)
I4 = clean(t_pre, true=true4)
y = I4 + noise(rng, t_pre.size, 0.01 * float(np.max(I4)))
tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E4", pretrigger_window_s=(-50e-9, -2e-9)))
seed4 = estimate_analytical_seed(tr, CFG, PN)
try:
    record("E4 alpha<eta (net=-1.5), semilla analítica", fit([tr], x0=pack_params(seed4, PN)), true=true4, tr=tr,
           extra={"semilla": json.dumps({k: float(f"{v:.4g}") for k, v in seed4.items()})})
except Exception as e:  # noqa
    rows.append({"caso": "E4", "error": repr(e)[:200]})
try:
    res4m = fit([tr], x0=pack_params(seed4, PN), verify_mesh=True, abort_on_insufficient_mesh=False)
    rows.append({"caso": "E4b alpha<eta, verificación de malla", "mesh_msg": res4m.mesh_verification.message,
                 "mesh_passed": res4m.mesh_verification.passed})
    print(rows[-1], flush=True)
except Exception as e:  # noqa
    rows.append({"caso": "E4b", "error": repr(e)[:200]})

# E5: sin pretrigger (traza desde t = 0): estimación de sigma por diferencias
rng = np.random.default_rng(6)
y = clean(t_nopre) + noise(rng, t_nopre.size, SIG)
tr = preprocess_trace(TraceData.from_arrays(t_nopre, y, name="E5"))
record("E5 sin pretrigger, blanco 1 %", fit([tr]), sig_true=SIG, tr=tr)
y = clean(t_nopre) + noise(rng, t_nopre.size, SIG, rho)
tr = preprocess_trace(TraceData.from_arrays(t_nopre, y, name="E5b"))
record("E5b sin pretrigger, AR(1) tau=2 ns", fit([tr]), sig_true=SIG, tr=tr)

# E6: propagación de calibraciones d, p, T (+1 %) — ¿cambian los parámetros?
rng = np.random.default_rng(7)
y = clean(t_pre) + noise(rng, t_pre.size, SIG)
tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E6", pretrigger_window_s=(-50e-9, -2e-9)))
res6 = fit([tr], calibrations={"d": 0.01 * CFG.mesh.gap_d_cm, "p": 0.01 * CFG.swarm.pressure_torr,
                                "T": 0.01 * CFG.swarm.temperature_k, "tau_rc": 0.2e-9})
for ck, sh in res6.uncertainty.calibration_shifts.items():
    d = {"caso": f"E6 calibración {ck} (+1 %; tau_rc +0.2 ns)"}
    for p in PN:
        d[f"{p}_desplazamiento_rel"] = sh[p] / res6.params_phys[p]
        d[f"{p}_desplazamiento/sigma"] = sh[p] / res6.uncertainty.sigma_phys[p]
    rows.append(d); print(d, flush=True)

# E7: "crimen inverso": verdad en 1x3200, fidelidad fina 1x800, gruesa 1x200, con corrección en dos fidelidades
fid_truth = FidelitySpec("truth3200", nr=1, nz=3200, output_samples=800, cfl=0.40)
fid_fine = FidelitySpec("fine800", nr=1, nz=800, output_samples=400, cfl=0.40)
rng = np.random.default_rng(8)
ts, Is = MODEL.evaluate(pack_params(TRUE, PN), fid_truth, use_cache=False)
y = np.interp(t_pre, ts, Is, left=0.0, right=float(Is[-1])) + noise(rng, t_pre.size, SIG)
tr = preprocess_trace(TraceData.from_arrays(t_pre, y, name="E7", pretrigger_window_s=(-50e-9, -2e-9)))
t0w = time.perf_counter()
res7 = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=fid_fine, max_corrections=4,
                             f_rel=0.005, fit_baseline=True, verify_mesh=True, abort_on_insufficient_mesh=False)
record("E7 verdad 1x3200, ajuste 200+800 con verificación de malla", res7, tr=tr,
       extra={"n_finas": res7.n_fine_evals, "mesh_msg": res7.mesh_verification.message,
              "wall_s": time.perf_counter() - t0w})

keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(os.path.join(OUT, "simavfit_casos_borde.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("OK", len(rows))
