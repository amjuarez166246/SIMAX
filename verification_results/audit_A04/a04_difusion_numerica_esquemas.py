"""Auditoría A04 — Difusión numérica efectiva del esquema de flujo frente a la malla.
Caso: deriva y difusión pura (alpha = eta = 0), pulso de Dirac en el cátodo, ánodo absorbente, nr = 1.
Solución exacta (método de imágenes para pared absorbente en z = d):
  n(z,t) = N0 [g(z - W t) - exp(W d / D) g(z - 2d - W t)],  g = exp(-x^2/(4Dt)) / sqrt(4 pi D t)
  I(t) = (e/d) * [W * N_dentro(t) + D * n(0,t)]   (n(d,t) = 0)
Se ajusta D_ef (un solo parámetro) para que la corriente exacta reproduzca la numérica en la caída final.
Salida: results/audit_A04/difusion_numerica_esquemas.csv
"""
import copy, csv, os, sys, warnings
import numpy as np
from scipy.optimize import minimize_scalar

ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ.get("A04_OUT", "results/audit_A04")
from shared.swarm_presets import get_deurquijo_2007_presets
from cpu_version.solver import run_cpu_simulation

E = 1.602176634e-19

# Verificación numérica de la fórmula de N_dentro por cuadratura directa
def N_inside_quad(t, W, D, d, nz=20001):
    z = np.linspace(0, d, nz)
    g1 = np.exp(-(z - W * t) ** 2 / (4 * D * t)); g2 = np.exp(W * d / D - (z - 2 * d - W * t) ** 2 / (4 * D * t))
    return np.trapezoid((g1 - g2) / np.sqrt(4 * np.pi * D * t), z)

def exact_I(t, N0, W, D, d):
    Nin = np.array([N_inside_quad(tt, W, D, d) if tt > 0 else 1.0 for tt in t])
    n0 = np.where(t > 0, (np.exp(-(W * np.maximum(t, 1e-15)) ** 2 / (4 * D * np.maximum(t, 1e-15))) -
                          np.exp(W * d / D - (2 * d + W * np.maximum(t, 1e-15)) ** 2 / (4 * D * np.maximum(t, 1e-15)))) /
                  np.sqrt(4 * np.pi * D * np.maximum(t, 1e-15)), 0.0)
    return N0 * E / d * (W * Nin + D * n0)

base = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1a_Dirac"])
base.mesh.nr = 1
base.swarm.alpha_cm1 = 0.0; base.swarm.eta_cm1 = 0.0
base.swarm.DL_e_cm2s = 1.0e4; base.swarm.DT_e_cm2s = 1.0e4
base.laser.back_diffusion_model = "ideal"
base.numerics.output_samples = 1000
W = base.swarm.ve_cms * 1e-2; D = base.swarm.DL_e_cm2s * 1e-4; d = base.mesh.d_m
N0 = base.laser.n0_electrons
Te = d / W
print("W", W, "D", D, "d", d, "Te_ns", Te * 1e9, flush=True)

rows = []
for scheme in ("sg_muscl", "muscl_koren", "scharfetter_gummel"):
    for nz in (200, 400, 800, 1600, 3200, 6400):
        if scheme == "scharfetter_gummel" and nz < 400:
            continue
        cfg = copy.deepcopy(base); cfg.mesh.nz = nz; cfg.numerics.flux_scheme = scheme
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = run_cpu_simulation(cfg)
        t = r.time_s; I = r.I_sato
        win = (t > 0.85 * Te) & (t < 1.15 * Te)
        tw = t[win]; Iw = I[win]
        def loss(lnD):
            Ie = exact_I(tw, N0, W, np.exp(lnD), d)
            return float(np.sum((Ie - Iw) ** 2))
        opt = minimize_scalar(loss, bounds=(np.log(0.2 * D), np.log(5 * D)), method="bounded", options={"xatol": 1e-6})
        Deff = float(np.exp(opt.x))
        Iex = exact_I(tw, N0, W, D, d)
        rms = float(np.sqrt(np.mean((Iw - Iex) ** 2)) / np.max(Iex))
        pe = W * (d / nz) / D
        rows.append({"esquema": scheme, "nz": nz, "Pe_celda": pe, "D_efectivo/D": Deff / D, "rms_caida_vs_exacta": rms})
        print(rows[-1], flush=True)

with open(os.path.join(OUT, "difusion_numerica_esquemas.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("OK")
