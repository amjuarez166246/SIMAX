"""Genera las figuras de explicacion/figuras/ a partir de corridas reales de SIMAV_AXISIMETRICO v1.5.0
y de evidencia guardada (A03/A04). Uso: SIMAV_ROOT=<repo> FIG_OUT=<dir> python generar_figuras.py
"""
import copy, os, sys, json, csv, warnings
import numpy as np

ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ.get("FIG_OUT", "explicacion/figuras"); os.makedirs(OUT, exist_ok=True)
A03 = os.environ.get("A03_DIR", "verification_results/audit_A03")
A04 = os.environ.get("A04_DIR", "verification_results/audit_A04")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from shared.swarm_presets import get_deurquijo_2007_presets
from shared.circuit import rc_time_constant_s
from shared.grid import CylindricalGrid
from shared.config import SimulationConfig
from cpu_version.solver import run_cpu_simulation
from shared.lxcat_convert import pt_to_sst_alpha, bulk_to_flux_first_order

if "apply_figure_style" in globals():
    apply_figure_style(sizes=(9, 8, 7))  # noqa: F821  (cargado por el preámbulo del entorno)
else:
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})

C1, C2, C3, C4, GR = "#1B7F79", "#6C3FC5", "#E8862A", "#C0392B", "#6B7C80"
log = {}

def fig1b(nz=800):
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    cfg.mesh.nr = 1; cfg.mesh.nz = nz; cfg.numerics.output_samples = 600
    return cfg

def run(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_cpu_simulation(cfg)

# ---------------- Fig. 1: esquema ----------------
cfg0 = SimulationConfig()
g = CylindricalGrid(cfg0.mesh, cfg0.laser.diameter_m)
tau0, cch = rc_time_constant_s(cfg0.circuit, g.r_elec, g.d)
log["tau_rc_por_omision_ns"] = tau0 * 1e9; log["C_camara_pF"] = cch * 1e12
fig, ax = plt.subplots(figsize=(7.2, 3.6))
d, Re, Rm = cfg0.mesh.gap_d_cm, cfg0.mesh.r_elec_cm, cfg0.mesh.r_max_cm
ax.add_patch(Rectangle((-Rm, -0.25), 2 * Rm, 0.25, color="#9FB5B5"))
ax.add_patch(Rectangle((-Re, d), 2 * Re, 0.25, color=C1))
ax.add_patch(Rectangle((-Rm, d), Rm - Re - 0.1, 0.25, color="#9FB5B5"))
ax.add_patch(Rectangle((Re + 0.1, d), Rm - Re - 0.1, 0.25, color="#9FB5B5"))
ax.text(0, -0.55, "cátodo Al/Al$_2$O$_3$ (z = 0, a tierra)", ha="center", va="top")
ax.text(0, d + 0.45, f"colector, R$_{{elec}}$ = {Re:.0f} cm (al circuito RC)", ha="center", va="bottom")
ax.text(Rm - 0.05, d + 0.45, "anillo de guarda", ha="right", va="bottom", color=GR)
Dcm = cfg0.laser.beam_diameter_1e2_mm / 10
ax.add_patch(Rectangle((-Dcm / 2, 0), Dcm, 0.35, color=C3, alpha=0.8))
ax.annotate("láser axial (355 nm)\nsobre el cátodo", xy=(0.2, 0.2), xytext=(0.9, 0.55), arrowprops=dict(arrowstyle="->", color=C3), color=C3, va="center")
z0 = cfg0.laser.beam_height_z0_cm
ax.add_patch(Rectangle((-Rm, z0 - Dcm / 2), 2 * Rm, Dcm, color=C2, alpha=0.25))
ax.text(-Rm + 0.1, z0, f"láser\ntransversal\nz$_0$ = {z0:.1f} cm", color=C2, va="center", ha="left")
ax.add_patch(FancyArrowPatch((4.4, 0.5), (4.4, 2.5), arrowstyle="->", mutation_scale=10, color="k"))
ax.text(4.25, 2.35, "deriva de electrones", va="center", ha="right")
ax.add_patch(FancyArrowPatch((-2.4, 2.5), (-2.4, 0.5), arrowstyle="->", mutation_scale=10, color=C4))
ax.text(-2.25, 0.65, "deriva de iones +", va="center", ha="left", color=C4)
ax.plot([0, 0], [-0.25, d + 0.25], ls=":", color=GR, lw=0.8)
ax.text(-0.12, 2.45, "eje r = 0", color=GR, ha="right", va="center")
ax.annotate("", xy=(Rm, -1.25), xytext=(0, -1.25), arrowprops=dict(arrowstyle="<->", color=GR))
ax.text(Rm / 2, -1.3, f"R$_{{max}}$ = {Rm:.0f} cm", ha="center", va="top", color=GR)
ax.annotate("", xy=(-Rm - 0.3, d), xytext=(-Rm - 0.3, 0), arrowprops=dict(arrowstyle="<->", color=GR))
ax.text(-Rm - 0.45, d / 2, f"d = {d:.0f} cm", ha="right", va="center", color=GR, rotation=90)
ax.set_xlim(-Rm - 1.0, Rm + 0.4); ax.set_ylim(-1.9, d + 1.0); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(os.path.join(OUT, "fig01_esquema_camara.png")); plt.close(fig)

# ---------------- Fig. 2: alpha - eta ----------------
fig, ax = plt.subplots(figsize=(4.8, 2.6))
SUM = 16.4
for net, col in ((-1.0, C4), (0.0, GR), (0.8, C1), (2.0, C2)):
    cfg = fig1b(); cfg.swarm.alpha_cm1 = 0.5 * (SUM + net); cfg.swarm.eta_cm1 = 0.5 * (SUM - net)
    r = run(cfg)
    ax.plot(r.time_s * 1e9, r.I_e / np.max(np.abs(r.I_e[r.time_s < 20e-9]) + 1e-300), color=col, label=f"α−η = {net:+.1f} cm$^{{-1}}$")
ax.set_xlabel("tiempo (ns)"); ax.set_ylabel("I$_e$ / I$_e$(t ≈ 20 ns)")
ax.set_yscale("log"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0)); ax.set_xlim(0, 185); ax.set_ylim(0.03, 60)
fig.savefig(os.path.join(OUT, "fig02_formas_de_onda_alpha_eta.png")); plt.close(fig)
log["fig02"] = {"preset": "deUrquijo2007_Fig1b_5ns", "malla": "1x800", "alpha+eta_cm1": SUM}

# ---------------- Fig. 3: D_L ----------------
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for DL, col in ((10.0, GR), (2.0e3, C1), (1.0e4, C2), (5.0e4, C3)):
    cfg = fig1b(); cfg.swarm.DL_e_cm2s = DL; cfg.swarm.DT_e_cm2s = DL
    r = run(cfg)
    ax.plot(r.time_s * 1e9, r.I_e * 1e9, color=col, label={10.0: "D$_L$ = 10 cm$^2$/s", 2.0e3: r"D$_L$ = 2×10$^{3}$ cm$^2$/s", 1.0e4: r"D$_L$ = 10$^{4}$ cm$^2$/s", 5.0e4: r"D$_L$ = 5×10$^{4}$ cm$^2$/s"}[DL])
ax.set_xlabel("tiempo (ns)"); ax.set_ylabel("I$_e$ (nA)"); ax.set_xlim(100, 200)
ax.legend(frameon=False, loc="lower left")
fig.savefig(os.path.join(OUT, "fig03_efecto_DL.png")); plt.close(fig)

# ---------------- Fig. 5: retrodifusión ----------------
eps = np.array([0.05, 0.10, 0.20, 0.30, 0.50, 0.80])
rows = []
fig, ax = plt.subplots(figsize=(3.5, 2.6))
q_ref = None
for model, col in (("ideal", GR), ("thomson_loeb", C1), ("robin", C2)):
    qs = []
    for e in eps:
        cfg = fig1b(nz=400); cfg.laser.back_diffusion_model = model; cfg.laser.epsilon_0_ev = float(e)
        cfg.laser.robin_thermal_energy_ev = None
        r = run(cfg); q = float(np.trapezoid(r.I_sato, r.time_s)); qs.append(q)
        rows.append({"modelo": model, "epsilon0_eV": e, "carga_C": q})
    qs = np.array(qs)
    if model == "ideal": q_ref = qs
    ax.plot(eps, qs / q_ref, "o-", color=col, ms=3, label=model)
ax.set_xlabel("ε$_0$ (eV)"); ax.set_ylabel("carga colectada / caso ideal"); ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "fig05_retrodifusion_modelos.png")); plt.close(fig)
with open(os.path.join(OUT, "datos_fig05_retrodifusion.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------- Fig. 6: carga espacial (A03) ----------------
data = list(csv.DictReader(open(os.path.join(A03, "r3_casos_borde_carga_espacial.csv"), encoding="utf-8")))
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for mode, col, lab in (("fixed_coefficients", C3, "coeficientes fijos"), ("field_dependent_table", C1, "tabla E/N local")):
    pts = sorted({(float(r["n0"]), float(r["peak_dist"])) for r in data if r["mode"] == mode and r["backend"] == "numba_cpu"})
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, ms=4, label=lab)
ax.axhline(0.02, color=GR, ls=":", lw=0.8); ax.text(3.2e8, 0.025, "2 %: aviso", color=GR)
ax.axhline(0.10, color=C4, ls=":", lw=0.8); ax.text(3.2e8, 0.12, "10 %: aviso de validez", color=C4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N$_0$ (electrones iniciales)"); ax.set_ylabel("distorsión máxima ΔE/E$_0$")
ax.legend(frameon=False, loc="lower right")
fig.savefig(os.path.join(OUT, "fig06_carga_espacial_distorsion.png")); plt.close(fig)

# ---------------- Fig. 7: bulk/flux, PT/SST ----------------
W, DL = 1.25e5, 1.0
x = np.linspace(-3.0, 0.99, 300)
nu = x * W * W / (4 * DL)
a_pt = nu / W
a_sst = np.asarray(pt_to_sst_alpha(np.full_like(nu, W), np.full_like(nu, DL), nu))
w_flux = np.asarray(bulk_to_flux_first_order(np.full_like(nu, W), a_pt, np.full_like(nu, DL)))
fig, ax = plt.subplots(figsize=(3.5, 2.6))
nz_ = np.abs(a_pt) > 1e-9
ax.plot(x[nz_], (a_sst / a_pt)[nz_], color=C1, label="α$_{SST}$/α$_{PT}$ (exacta)")
ax.plot(x, w_flux / W, color=C3, label="w/W (primer orden)")
ax.axvline(1.0, color=GR, ls=":", lw=0.8); ax.text(0.95, 1.6, "sin raíz real\npara x > 1", ha="right", color=GR)
ax.set_xlabel("x = 4 D$_L$ ν / W$^2$"); ax.set_ylabel("cociente"); ax.legend(frameon=False, loc="upper left")
fig.savefig(os.path.join(OUT, "fig07_bulk_flux_pt_sst.png")); plt.close(fig)


# ---------------- Fig. 8: casos borde de SIMAV-Fit (A04) ----------------
cb = list(csv.DictReader(open(os.path.join(A04, "simavfit_casos_borde.csv"), encoding="utf-8")))
sel = [("E0 omisión, pretrigger, blanco 1 %", "referencia\n(ruido blanco 1 %)"),
       ("E1 t0=+8 ns, fit_t0, límites ±5 ns", "t$_0$ = +8 ns\n(límite ±5 ns)"),
       ("E2 deriva lineal 2 % del pico", "deriva de línea\nbase 2 %"),
       ("E3 saturación al 90 % del pico", "saturación\nal 90 %"),
       ("E5b sin pretrigger, AR(1) tau=2 ns", "sin pretrigger,\nruido AR(1)")]
rowsd = {r["caso"]: r for r in cb}
fig, ax = plt.subplots(figsize=(7.2, 3.0))
xs = np.arange(len(sel)); wbar = 0.26
for k, (p, col, lab) in enumerate((("ve", C1, "v$_e$"), ("net", C3, "α−η"), ("DL", C2, "D$_L$"))):
    vals = [100 * float(rowsd[c][f"{p}_sesgo_rel"]) for c, _ in sel]
    ax.bar(xs + (k - 1) * wbar, vals, wbar, color=col, label=lab)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in sel])
ax.set_ylabel("sesgo relativo (%)"); ax.legend(frameon=False, ncol=3, loc="upper left")
fig.savefig(os.path.join(OUT, "fig08_simavfit_casos_borde.png")); plt.close(fig)

# ---------------- Fig. 9: difusión numérica por esquema (A04) ----------------
dn = list(csv.DictReader(open(os.path.join(A04, "difusion_numerica_esquemas.csv"), encoding="utf-8")))
fig, ax = plt.subplots(figsize=(3.5, 2.6))
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
for sch, col, lab, ls, mk in (("scharfetter_gummel", GR, "Scharfetter–Gummel", "--", "s"), ("muscl_koren", C1, "muscl_koren", "-", "o"), ("sg_muscl", C4, "sg_muscl (por omisión)", ":", "^")):
    pts = [(int(r["nz"]), float(r["D_efectivo/D"])) for r in dn if r["esquema"] == sch]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, label=lab, ls=ls, marker=mk, ms=4, mfc="none" if sch == "sg_muscl" else col)
ax.axhline(1.0, color="k", lw=0.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.xaxis.set_major_locator(FixedLocator([200, 400, 800, 1600, 3200, 6400])); ax.xaxis.set_major_formatter(FixedFormatter(["200", "400", "800", "1600", "3200", "6400"])); ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([1.0, 1.2, 1.5, 2.0, 3.0])); ax.yaxis.set_major_formatter(FixedFormatter(["1.0", "1.2", "1.5", "2.0", "3.0"])); ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("celdas axiales n$_z$ (d = 2 cm)"); ax.set_ylabel("D$_{ef}$ / D")
ax.legend(frameon=False)
fig.savefig(os.path.join(OUT, "fig09_difusion_numerica_esquemas.png")); plt.close(fig)

json.dump(log, open(os.path.join(OUT, "registro_figuras.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(log, ensure_ascii=False))
print("OK")
