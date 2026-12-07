"""Auditoría A04 — efecto del paso de diferencias finitas del Jacobiano (diff_step) en σ y en la cobertura.
Malla de osciloscopio de 4 GS/s, sigma dada, sin línea base, f_rel = 0 (igual que el régimen 2 de simavfit_cobertura.csv).
Salida: results/audit_A04/simavfit_paso_jacobiano.csv
"""
import copy, csv, os, sys
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ.get("A04_OUT", "results/audit_A04")
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace, run_multifidelity_fit

PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
cfg.swarm.DL_e_cm2s = 1.0e4; cfg.swarm.DT_e_cm2s = 1.0e4; cfg.numerics.output_samples = 400
MODEL = ForwardModel(cfg, PN); FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
T, I = MODEL.evaluate(pack_params(TRUE, PN), FID, use_cache=False)
SIG = 0.01 * float(np.max(I))
X0 = pack_params({"ve": TRUE["ve"] * 1.04, "net": 0.72, "DL": TRUE["DL"] * 1.12}, PN)
t = np.arange(0.0, 210e-9 + 0.125e-9, 0.25e-9); yc = np.interp(t, T, I)
rows = []
for step in (1e-3, 1e-5):
    hits = {p: 0 for p in PN}; zs = {p: [] for p in PN}; sig = {p: [] for p in PN}
    for s in range(20):
        rng = np.random.default_rng(1000 + s)
        tr = preprocess_trace(TraceData.from_arrays(t, yc + SIG * rng.standard_normal(t.size), name="j", sigma_override_a=SIG))
        res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=None, f_rel=0.0, fit_baseline=False,
                                    verify_mesh=False, max_nfev=35, diff_step=step)
        for p in PN:
            z = (res.params_phys[p] - TRUE[p]) / res.uncertainty.sigma_phys[p]
            zs[p].append(z); hits[p] += int(abs(z) <= 1); sig[p].append(res.uncertainty.sigma_phys[p] / TRUE[p])
    d = {"diff_step": step}
    for p in PN:
        d[f"{p}_cobertura"] = hits[p] / 20; d[f"{p}_z_medio"] = float(np.mean(zs[p])); d[f"{p}_z_std"] = float(np.std(zs[p], ddof=1))
        d[f"{p}_sigma_rel_mediana"] = float(np.median(sig[p]))
    rows.append(d); print(d, flush=True)
with open(os.path.join(OUT, "simavfit_paso_jacobiano.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("OK")
