"""Auditoría A04 — SIMAV-Fit: cobertura con el flujo por omisión, verificación de malla y propagación de d.
Salida: results/audit_A04/simavfit_cobertura.csv y simavfit_malla_y_calibracion.csv
"""
import copy, csv, os, sys, time
import numpy as np

ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ.get("A04_OUT", "results/audit_A04"); os.makedirs(OUT, exist_ok=True)
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace, run_multifidelity_fit

PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
def base_cfg():
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.swarm.DL_e_cm2s = 1.0e4; cfg.swarm.DT_e_cm2s = 1.0e4; cfg.numerics.output_samples = 400
    return cfg
CFG = base_cfg(); MODEL = ForwardModel(CFG, PN)
FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
XT = pack_params(TRUE, PN)
T_SIM, I_SIM = MODEL.evaluate(XT, FID, use_cache=False)
IPK = float(np.max(I_SIM)); SIG = 0.01 * IPK
X0 = pack_params({"ve": TRUE["ve"] * 1.04, "net": 0.72, "DL": TRUE["DL"] * 1.12}, PN)
t_scope = np.arange(-50e-9, 210e-9 + 0.125e-9, 0.25e-9)
rho = float(np.exp(-0.25 / 2.0))

def ar1(rng, n, r):
    w = rng.standard_normal(n); e = np.empty(n); e[0] = w[0]; s = np.sqrt(1 - r * r)
    for i in range(1, n): e[i] = r * e[i - 1] + s * w[i]
    return e

rows = []
regimes = [
    # nombre, malla de tiempo, flujo, correlado
    ("A3 original: malla del modelo, sigma dada, sin b, f_rel=0", "model", "a3", False),
    ("Malla de osciloscopio 4 GS/s, sigma dada, sin b, f_rel=0", "scope", "a3", False),
    ("Malla de osciloscopio, flujo por omisión de la CLI", "scope", "cli", False),
    ("Malla de osciloscopio, flujo por omisión, AR(1) tau=2 ns", "scope", "cli", True),
]
NS = 20
for name, grid, flow, corr in regimes:
    hits = {p: 0 for p in PN}; zs = {p: [] for p in PN}; dw_flag = 0; t0 = time.perf_counter()
    for s in range(NS):
        rng = np.random.default_rng(1000 + s)
        if grid == "model":
            t = T_SIM; yc = I_SIM
        else:
            t = t_scope; yc = np.interp(t, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1]))
        n = ar1(rng, t.size, rho) if corr else rng.standard_normal(t.size)
        y = yc + SIG * n
        if flow == "a3":
            tr = preprocess_trace(TraceData.from_arrays(t, y, name="c", sigma_override_a=SIG))
            res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.0,
                                        fit_baseline=False, verify_mesh=False, max_nfev=35)
        else:
            tr = preprocess_trace(TraceData.from_arrays(t, y, name="c", pretrigger_window_s=(-50e-9, -2e-9)))
            res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.005,
                                        fit_baseline=True, verify_mesh=False, max_nfev=35)
        for p in PN:
            z = (res.params_phys[p] - TRUE[p]) / res.uncertainty.sigma_phys[p]
            zs[p].append(z); hits[p] += int(abs(z) <= 1.0)
        dw_flag += int(res.trace_summaries[0].systematic_residual_warning)
    d = {"regimen": name, "n_semillas": NS, "aviso_DW_fraccion": dw_flag / NS, "wall_s": time.perf_counter() - t0}
    for p in PN:
        z = np.array(zs[p])
        d[f"{p}_cobertura_1sigma"] = hits[p] / NS
        d[f"{p}_z_medio"] = float(np.mean(z)); d[f"{p}_z_std"] = float(np.std(z, ddof=1))
    rows.append(d); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)

with open(os.path.join(OUT, "simavfit_cobertura.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------- Malla: ¿cuánto cambia D_L de verdad al refinar? ----------------
rows2 = []
rng = np.random.default_rng(8)
fid_truth = FidelitySpec("truth3200", nr=1, nz=3200, output_samples=800, cfl=0.40)
ts, Is = MODEL.evaluate(XT, fid_truth, use_cache=False)
y = np.interp(t_scope, ts, Is, left=0.0, right=float(Is[-1])) + SIG * rng.standard_normal(t_scope.size)
tr = preprocess_trace(TraceData.from_arrays(t_scope, y, name="m", pretrigger_window_s=(-50e-9, -2e-9)))
for nz in (200, 400, 800, 1600):
    fid = FidelitySpec(f"direct{nz}", nr=1, nz=nz, output_samples=400, cfl=0.40)
    t0 = time.perf_counter()
    res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=fid, fine_fidelity=None, f_rel=0.005,
                                fit_baseline=True, verify_mesh=False, max_nfev=40)
    d = {"caso": f"ajuste directo con malla 1x{nz} (verdad 1x3200)", "wall_s": time.perf_counter() - t0}
    for p in PN:
        d[f"{p}_sesgo_rel"] = (res.params_phys[p] - TRUE[p]) / TRUE[p]
        d[f"{p}_z"] = (res.params_phys[p] - TRUE[p]) / res.uncertainty.sigma_phys[p]
    rows2.append(d); print(d, flush=True)

# verificación de malla tal como la hace el código, partiendo de un ajuste en dos fidelidades 200+800
fid_fine = FidelitySpec("fine800", nr=1, nz=800, output_samples=400, cfl=0.40)
res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=fid_fine, max_corrections=4,
                            f_rel=0.005, fit_baseline=True, verify_mesh=True, abort_on_insufficient_mesh=False)
mv = res.mesh_verification
rows2.append({"caso": "verificación de malla del código (800 -> 1600) tras ajuste 200+800",
              "DL_cambio_reportado_rel": mv.dl_shift_rel, "DL_cambio_reportado_sigma": mv.dl_shift_sigma,
              "mensaje": mv.message, "DL_ajustado": res.params_phys["DL"]})
print(rows2[-1], flush=True)

# ---------------- Propagación de d: lineal frente a reajuste no lineal ----------------
rng = np.random.default_rng(7)
y = np.interp(t_scope, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1])) + SIG * rng.standard_normal(t_scope.size)
tr = preprocess_trace(TraceData.from_arrays(t_scope, y, name="d", pretrigger_window_s=(-50e-9, -2e-9)))
dd = 0.01 * CFG.mesh.gap_d_cm
res_b = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.005, fit_baseline=True,
                              verify_mesh=False, calibrations={"d": dd})
lin = res_b.uncertainty.calibration_shifts["d"]
cfg_d = base_cfg(); cfg_d.mesh.gap_d_cm += dd
res_d = run_multifidelity_fit(ForwardModel(cfg_d, PN), [tr], res_b.x_opt, coarse_fidelity=FID, fine_fidelity=None,
                              f_rel=0.005, fit_baseline=True, verify_mesh=False)
d = {"caso": "d +1 %: propagación lineal frente a reajuste"}
for p in PN:
    d[f"{p}_lineal_rel"] = lin[p] / res_b.params_phys[p]
    d[f"{p}_reajuste_rel"] = (res_d.params_phys[p] - res_b.params_phys[p]) / res_b.params_phys[p]
rows2.append(d); print(d, flush=True)

keys = []
for r in rows2:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, "simavfit_malla_y_calibracion.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows2)
print("OK")
