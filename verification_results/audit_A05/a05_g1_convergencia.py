"""Auditoría A05 — G1: difusión numérica efectiva y sesgo del ajuste directo de D_L con la malla, sobre v1.5.1-a04.

Parte 1: mismo método que A04 (a04_difusion_numerica_esquemas.py): deriva-difusión pura con solución exacta por
imágenes; se ajusta D_ef en la caída final. Esquemas: el de omisión de v1.5.1 (sin fijar flux_scheme) y 'sg_muscl'.
Parte 2: mismo caso que A04 (a04_simavfit_cobertura_y_malla.py, semilla 8): verdad 1x3200 con ruido 1 % en malla de
osciloscopio 4 GS/s; ajuste directo con 1x200, 1x400, 1x800 y 1x1600 con el flujo por omisión; verificación de malla
del código tras ajuste 200+800.
Variables: SIMAV_ROOT, A05_OUT. Salida: g1_difusion_numerica.csv, g1_ajuste_DL_malla.csv
"""
import copy, csv, os, sys, time, warnings
import numpy as np
from scipy.optimize import minimize_scalar
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A05_OUT"]; os.makedirs(OUT, exist_ok=True)
from shared.config import NumericsConfig
from shared.swarm_presets import get_deurquijo_2007_presets
from cpu_version.solver import run_cpu_simulation
from simav_fit import FidelitySpec, ForwardModel, TraceData, pack_params, preprocess_trace, run_multifidelity_fit
E = 1.602176634e-19
DEFAULT = NumericsConfig().flux_scheme

def N_inside_quad(t, W, D, d, nz=20001):
    z = np.linspace(0, d, nz)
    g1 = np.exp(-(z - W * t) ** 2 / (4 * D * t)); g2 = np.exp(W * d / D - (z - 2 * d - W * t) ** 2 / (4 * D * t))
    return np.trapezoid((g1 - g2) / np.sqrt(4 * np.pi * D * t), z)
def exact_I(t, N0, W, D, d):
    Nin = np.array([N_inside_quad(tt, W, D, d) if tt > 0 else 1.0 for tt in t])
    tt = np.maximum(t, 1e-15)
    n0 = np.where(t > 0, (np.exp(-(W * tt) ** 2 / (4 * D * tt)) - np.exp(W * d / D - (2 * d + W * tt) ** 2 / (4 * D * tt))) / np.sqrt(4 * np.pi * D * tt), 0.0)
    return N0 * E / d * (W * Nin + D * n0)

base = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1a_Dirac"])
base.mesh.nr = 1; base.swarm.alpha_cm1 = 0.0; base.swarm.eta_cm1 = 0.0
base.swarm.DL_e_cm2s = 1.0e4; base.swarm.DT_e_cm2s = 1.0e4
base.laser.back_diffusion_model = "ideal"; base.numerics.output_samples = 1000
W = base.swarm.ve_cms * 1e-2; D = base.swarm.DL_e_cm2s * 1e-4; d = base.mesh.d_m; N0 = base.laser.n0_electrons; Te = d / W
rows = []
for scheme in (None, "sg_muscl"):
    for nz in (200, 400, 800, 1600, 3200):
        cfg = copy.deepcopy(base); cfg.mesh.nz = nz
        if scheme: cfg.numerics.flux_scheme = scheme
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); r = run_cpu_simulation(cfg)
        win = (r.time_s > 0.85 * Te) & (r.time_s < 1.15 * Te); tw = r.time_s[win]; Iw = r.I_sato[win]
        opt = minimize_scalar(lambda lnD: float(np.sum((exact_I(tw, N0, W, np.exp(lnD), d) - Iw) ** 2)),
                              bounds=(np.log(0.2 * D), np.log(5 * D)), method="bounded", options={"xatol": 1e-6})
        rows.append({"esquema": scheme or f"omisión ({cfg.numerics.flux_scheme})", "nz": nz, "Pe_celda": W * (d / nz) / D,
                     "D_efectivo/D": float(np.exp(opt.x)) / D, "wall_s": round(time.perf_counter() - t0, 1)})
        print(rows[-1], flush=True)
with open(os.path.join(OUT, "g1_difusion_numerica.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
CFG = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
CFG.swarm.DL_e_cm2s = 1.0e4; CFG.swarm.DT_e_cm2s = 1.0e4; CFG.numerics.output_samples = 400
MODEL = ForwardModel(CFG, PN); XT = pack_params(TRUE, PN)
FID = FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40)
T_SIM, I_SIM = MODEL.evaluate(XT, FID, use_cache=False); SIG = 0.01 * float(np.max(I_SIM))
X0 = pack_params({"ve": TRUE["ve"] * 1.04, "net": 0.72, "DL": TRUE["DL"] * 1.12}, PN)
t_scope = np.arange(-50e-9, 210e-9 + 0.125e-9, 0.25e-9)
rng = np.random.default_rng(8)
ts, Is = MODEL.evaluate(XT, FidelitySpec("truth3200", nr=1, nz=3200, output_samples=800, cfl=0.40), use_cache=False)
y = np.interp(t_scope, ts, Is, left=0.0, right=float(Is[-1])) + SIG * rng.standard_normal(t_scope.size)
tr = preprocess_trace(TraceData.from_arrays(t_scope, y, name="m", pretrigger_window_s=(-50e-9, -2e-9)))
rows2 = []
for nz in (200, 400, 800, 1600):
    t0 = time.perf_counter()
    res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FidelitySpec(f"direct{nz}", nr=1, nz=nz, output_samples=400, cfl=0.40),
                                fine_fidelity=None, f_rel=0.005, fit_baseline=True, verify_mesh=False, max_nfev=40)
    dd = {"caso": f"ajuste directo 1x{nz} (verdad 1x3200, esquema {DEFAULT})", "wall_s": round(time.perf_counter() - t0, 1)}
    for p in PN:
        dd[f"{p}_sesgo_rel"] = (res.params_phys[p] - TRUE[p]) / TRUE[p]; dd[f"{p}_z"] = (res.params_phys[p] - TRUE[p]) / res.uncertainty.sigma_phys[p]
    rows2.append(dd); print(dd, flush=True)
res = run_multifidelity_fit(MODEL, [tr], X0, coarse_fidelity=FID, fine_fidelity=FidelitySpec("fine800", nr=1, nz=800, output_samples=400, cfl=0.40),
                            max_corrections=4, f_rel=0.005, fit_baseline=True, verify_mesh=True, abort_on_insufficient_mesh=False)
mv = res.mesh_verification
rows2.append({"caso": "verificación de malla del código (800 -> 1600) tras ajuste 200+800", "DL_cambio_reportado_rel": mv.dl_shift_rel,
              "DL_cambio_reportado_sigma": mv.dl_shift_sigma, "mensaje": mv.message, "DL_sesgo_rel": (res.params_phys["DL"] - TRUE["DL"]) / TRUE["DL"]})
print(rows2[-1], flush=True)
keys = []
for r in rows2:
    for k in r:
        if k not in keys: keys.append(k)
with open(os.path.join(OUT, "g1_ajuste_DL_malla.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows2)
print("OK")
