"""
Prueba de estrategias de ajuste con SIMAV_AXISIMETRICO (2026-12-05).

Genera una "medición" sintética de la Fig. 1(b) de de Urquijo et al. (2007) con una malla fina,
le añade ruido de 1 % del pico y recupera (v_e, alpha-eta, alpha+eta, D_L) con:
  1) ajuste directo (Gauss-Newton / región de confianza) con mallas nz = 200, 400, 800;
  2) dos fidelidades: modelo barato (nr = 1, nz = 200) + corrección con el modelo fino (16 x 800);
  3) comparación 1D (nr = 1) contra 2D (16 x 200) y covarianza de los parámetros.

Uso:  python ajuste_datos_experimentales/scripts/prueba_ajuste_sintetico.py [--parte 1|2|3|todo]
Ejecutar desde la raíz del repositorio. Resultados en ajuste_datos_experimentales/resultados/.
Tiempo aproximado en 2 núcleos: parte 1 ≈ 1 min, parte 2 ≈ 20 min (la malla 800 domina), parte 3 ≈ 3–4 min.
"""
import argparse, copy, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
from shared.swarm_presets import get_deurquijo_2007_presets
from cpu_version.solver import run_cpu_simulation

OUT = os.path.join(ROOT, "ajuste_datos_experimentales", "resultados")
os.makedirs(OUT, exist_ok=True)
BASE = get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"]
TRUE = dict(ve=1.25e7, net=0.8, sum=16.4, DL=1.0e4)          # v_e [cm/s], alpha-eta, alpha+eta [cm^-1], D_L [cm^2/s]
NAMES = list(TRUE)
KW = dict(method="trf", x_scale="jac", diff_step=1e-3, max_nfev=200, xtol=1e-8, ftol=1e-10)


def sim(th, nr, nz):
    c = copy.deepcopy(BASE)
    c.mesh.nr, c.mesh.nz = nr, nz
    al = 0.5 * (th["sum"] + th["net"]); et = 0.5 * (th["sum"] - th["net"])
    c.swarm.ve_cms, c.swarm.alpha_cm1, c.swarm.eta_cm1 = th["ve"], max(al, 0.0), max(et, 0.0)
    c.swarm.DL_e_cm2s = th["DL"]; c.swarm.DT_e_cm2s = th["DL"]
    c.numerics.output_samples = 400
    r = run_cpu_simulation(c)
    return r.time_s, r.I_meas


def pack(th):
    return np.array([np.log(th["ve"]), th["net"], np.log(th["sum"]), np.log(th["DL"])])


def unpack(x):
    return dict(ve=float(np.exp(x[0])), net=float(x[1]), sum=float(np.exp(x[2])), DL=float(np.exp(x[3])))


def make_data(nr, nz, seed=1):
    t, I = sim(TRUE, nr, nz)
    rng = np.random.default_rng(seed)
    sig = 0.01 * I.max()
    return t, I + sig * rng.standard_normal(I.size), sig


class Counter:
    def __init__(self):
        self.n = 0; self.t = 0.0


def make_res(t_dat, I_dat, sig, nr, nz, cnt, corr=None):
    def res(x):
        w = time.perf_counter(); tt, I = sim(unpack(x), nr, nz)
        cnt.n += 1; cnt.t += time.perf_counter() - w
        m = np.interp(t_dat, tt, I) + (0 if corr is None else corr)
        A = float(m @ I_dat / (m @ m))      # amplitud (N0 x ganancia) por mínimos cuadrados lineales, sin iterar
        return (I_dat - A * m) / sig
    return res


X0 = pack(dict(ve=TRUE["ve"] * 1.15, net=0.5, sum=TRUE["sum"] * 1.3, DL=TRUE["DL"] * 2))


def row(tag, x, n_lo, n_hi, tsec):
    th = unpack(x); err = {k: 100 * (th[k] / TRUE[k] - 1) for k in NAMES}
    print(f"{tag:44s} baratas={n_lo:3d} finas={n_hi:3d} t={tsec:6.1f}s | " + "  ".join(f"{k}:{err[k]:+6.2f}%" for k in NAMES), flush=True)
    return dict(metodo=tag, sims_baratas=n_lo, sims_finas=n_hi, tiempo_s=round(tsec, 1), **{f"err_{k}_pct": round(err[k], 3) for k in NAMES})


def parte1():
    """1D (nr=1) frente a 2D (16x200) con datos de 16x400; covarianza."""
    t_dat, I_dat, sig = make_data(16, 400)
    rows = []
    for tag, (nr, nz) in (("directo 2D 16x200", (16, 200)), ("directo 1D nr=1 nz=200", (1, 200))):
        cnt = Counter(); s = least_squares(make_res(t_dat, I_dat, sig, nr, nz, cnt), X0, **KW)
        rows.append(row(tag, s.x, cnt.n, 0, cnt.t))
        if nr == 16:
            cov = np.linalg.inv(s.jac.T @ s.jac); sd = np.sqrt(np.diag(cov))
            print("incertidumbre 1 sigma (ruido 1 %):", dict(zip(["ve_rel", "net_cm-1", "sum_rel", "DL_rel"], np.round(sd, 4))))
            print(pd.DataFrame(cov / np.outer(sd, sd), index=NAMES, columns=NAMES).round(2))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "parte1_1D_vs_2D.csv"), index=False)


def parte2():
    """Ajuste directo con tres mallas; datos de 16x800."""
    t_dat, I_dat, sig = make_data(16, 800)
    rows = []
    for nz in (200, 400, 800):
        cnt = Counter(); s = least_squares(make_res(t_dat, I_dat, sig, 1, nz, cnt), X0, **KW)
        rows.append(row(f"directo nr=1 nz={nz}", s.x, cnt.n, 0, cnt.t))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "parte2_directo_por_malla.csv"), index=False)


def parte3(n_corr=3, damping=1.0):
    """Dos fidelidades: barato (1, 200) + corrección con fino (16, 800). damping<1 amortigua la oscilación."""
    t_dat, I_dat, sig = make_data(16, 800)
    LO, HI = (1, 200), (16, 800)
    rows = []
    cnt = Counter(); s = least_squares(make_res(t_dat, I_dat, sig, *LO, cnt), X0, **KW)
    x = s.x; n_lo, n_hi, t_all = cnt.n, 0, cnt.t
    rows.append(row("solo modelo barato", x, n_lo, 0, t_all))
    corr = np.zeros_like(I_dat)
    for k in range(n_corr):
        w = time.perf_counter()
        th_, Ih = sim(unpack(x), *HI); tl_, Il = sim(unpack(x), *LO)
        t_all += time.perf_counter() - w; n_hi += 1; n_lo += 1
        new = np.interp(t_dat, th_, Ih) - np.interp(t_dat, tl_, Il)
        corr = (1 - damping) * corr + damping * new
        cnt = Counter(); s = least_squares(make_res(t_dat, I_dat, sig, *LO, cnt, corr=corr), x, **KW)
        x = s.x; n_lo += cnt.n; t_all += cnt.t
        rows.append(row(f"+ corrección fina #{k + 1}", x, n_lo, n_hi, t_all))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "parte3_dos_fidelidades.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parte", default="todo"); a = ap.parse_args()
    if a.parte in ("1", "todo"): parte1()
    if a.parte in ("2", "todo"): parte2()
    if a.parte in ("3", "todo"): parte3()
