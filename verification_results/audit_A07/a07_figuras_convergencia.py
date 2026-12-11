"""Auditoría A07: figuras de convergencia (docs/es/figuras_convergencia/).
Lee hallazgos_por_auditoria.csv y versiones_tags.csv de esta misma carpeta.
Uso: python a07_figuras_convergencia.py [carpeta_de_salida]   (por omisión ../../docs/es/figuras_convergencia)"""
import os, pathlib, sys

def apply_figure_style(sizes=(9, 8, 7)):
    import matplotlib.pyplot as plt
    b, m, s = sizes
    plt.rcParams.update({"font.size": b, "axes.titlesize": b, "axes.labelsize": b, "legend.fontsize": m,
                         "xtick.labelsize": s, "ytick.labelsize": s, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

def set_frame(ax, style="open"):
    for sp in ax.spines.values():
        sp.set_visible(style != "none")

render_check = lambda *a, **k: {}
panel_crops = lambda *a, **k: {}

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))
HERE = pathlib.Path(__file__).resolve().parent
OUTDIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "docs" / "es" / "figuras_convergencia"
OUTDIR.mkdir(parents=True, exist_ok=True)
H = pd.read_csv(HERE / "hallazgos_por_auditoria.csv")
V = pd.read_csv(HERE / "versiones_tags.csv")


def check(fig, path, final_w=7.2, min_pt=7):
    print("guardada:", path)

def letters(fig, *axes):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, l in zip(axes, "ab"):
        bb = ax.get_tightbbox(r).transformed(fig.transFigure.inverted())
        fig.text(bb.x0 - 0.028, 0.985, l, fontsize=10, fontweight="bold", va="top", ha="left")

# ---------- Figura 1: hallazgos por auditoría y estado ----------
# Methods: convergencia_hallazgos.png
# 1. Cada hallazgo se contó en el reporte de la auditoría que lo emitió (A01 a A07), con la severidad que ese reporte le asignó.
# 2. Escala común: crítica, alta (incluye "major" de A01), media, baja (incluye "minor" de A01 y "baja-media" de A04), mejora y informativa sin acción.
# 3. El estado actual sale de la auditoría siguiente que verificó cada cierre (A02 a A07, incluida esta).
# 4. El anillo cuenta solo hallazgos que pedían una acción (sin las observaciones informativas).
sev = ["critica", "alta", "media", "baja", "mejora", "informativa_sin_accion"]
sev_lab = ["Crítica", "Alta", "Media", "Baja", "Mejora", "Informativa (sin acción)"]
sev_col = ["#7f0000", "#c0392b", "#e67e22", "#f5c16c", "#9aa5b1", "#dde1e6"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1.9, 1]})
x = np.arange(len(H)); bottom = np.zeros(len(H))
for s, lab, c in zip(sev, sev_lab, sev_col):
    v = H[s].to_numpy(float)
    ax1.bar(x, v, bottom=bottom, color=c, width=0.68, label=lab, edgecolor="white", linewidth=0.4)
    bottom += v
for xi, tot in zip(x, bottom):
    ax1.text(xi, tot + 0.5, f"{int(tot)}", ha="center", va="bottom", fontsize=7)
ax1.set_xticks(x, [f"{a}\n{v.split(' ')[0]}" for a, v in zip(H.auditoria, H.version_auditada)])
ax1.set_ylabel("Hallazgos emitidos")
ax1.set_ylim(0, 33)
ax1.set_title("La gravedad máxima bajó de crítica (A01) a informativa (A07)")
ax1.legend(loc="upper right", fontsize=7, handlelength=1.0, frameon=False)
n_act = int(H[["critica", "alta", "media", "baja", "mejora"]].to_numpy().sum())
n_open = int(H.abiertos_hoy.sum()); n_closed = n_act - n_open
ax2.pie([n_closed, n_open], colors=["#2e7d6b", "#e67e22"], startangle=90, counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white"))
ax2.text(0, 0.08, f"{n_closed}/{n_act}", ha="center", va="center", fontsize=9, fontweight="bold")
ax2.text(0, -0.2, "cerrados", ha="center", va="center", fontsize=7)
ax2.set_title(f"{n_closed} de {n_act} hallazgos con acción, cerrados")
ax2.legend(["Cerrados y verificados", "Abierto: M9, espera datos\nexperimentales del grupo"],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=7, frameon=False, handlelength=1.0)
ax2.set_aspect("equal")
fig.tight_layout()
letters(fig, ax1, ax2)
p1 = OUTDIR / "convergencia_hallazgos.png"; fig.savefig(p1); check(fig, p1); plt.close(fig)

# ---------- Figura 2: avance hacia el objetivo inicial ----------
# Methods: avance_objetivo.png
# 1. Los cinco usos y su calificación inicial son los de la tabla "Fitness by use case" de la auditoría A01 (§1).
# 2. La calificación en A04 y hoy (A07) se tomó de los veredictos de A04 (§1), A06 (§1) y de las mediciones de A07.
# 3. Los hitos del anillo son los de la hoja de ruta acordada en A01 (§4) y A03 (§5-7); cada hito cuenta 1, sin ponderar esfuerzo.
uses = ["Numba, cátodo axial,\nsin carga espacial", "Láser transversal o híbrido,\nsin carga espacial",
        "TF-XLA, GPU y barridos", "Con carga espacial\n(cualquier motor)", "Ajuste de trazas\nexperimentales"]
cols = ["A01\n4 dic", "A04\n7 dic", "A07\nhoy"]
# 0 revisiones mayores, 1 listo con revisiones menores o supervisión, 2 listo
M = np.array([[1, 2, 2], [1, 2, 2], [0, 2, 2], [0, 2, 2], [0, 1, 2]])
st_col = {0: "#c0392b", 1: "#f5c16c", 2: "#2e7d6b"}
st_lab = {0: "Revisiones mayores", 1: "Listo con revisiones menores\no con supervisión", 2: "Listo"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax1.scatter(j, i, s=260, color=st_col[M[i, j]], edgecolor="white", linewidth=0.6, zorder=3)
ax1.plot([], [])
ax1.set_xticks(range(3), cols); ax1.set_yticks(range(len(uses)), uses)
ax1.set_xlim(-0.5, 2.5); ax1.set_ylim(len(uses) - 0.5, -0.5)
ax1.tick_params(length=0); set_frame(ax1, "none")
ax1.set_title("Los 5 usos de A01 están listos hoy")
for k in (2, 1, 0):
    ax1.scatter([], [], s=50, color=st_col[k], label=st_lab[k])
ax1.legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=3, fontsize=7, frameon=False, handletextpad=0.2, columnspacing=0.8)
hitos_ok = 6; hito_req = 1; hito_opc = 1
ax2.pie([hitos_ok, hito_req, hito_opc], colors=["#2e7d6b", "#e67e22", "#dde1e6"], startangle=90, counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white"))
ax2.text(0, 0.08, f"{hitos_ok}/{hitos_ok + hito_req}", ha="center", va="center", fontsize=9, fontweight="bold")
ax2.text(0, -0.2, "obligatorios", ha="center", va="center", fontsize=7)
ax2.set_title("6 de 7 hitos obligatorios cumplidos")
ax2.legend(["Cumplidos (v1.1 a v1.5.3)", "Pendiente: M9, congelar tablas\ncon trazas del ICF-UNAM", "Opcional: Bloque E3"],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=7, frameon=False, handlelength=1.0)
ax2.set_aspect("equal")
fig.tight_layout()
letters(fig, ax1, ax2)
p2 = OUTDIR / "avance_objetivo.png"; fig.savefig(p2); check(fig, p2); plt.close(fig)

# ---------- Figura 3: evolución de versiones ----------
# Methods: evolucion_versiones.png
# 1. Para el commit base (f314eb0) y cada etiqueta de git se contaron, en el clon del repositorio, las funciones test_ de tests/ (con ast).
# 2. Las líneas de código son líneas no vacías y no comentario de los módulos de shared/, cpu_version/, gpu_version/, simav_fit/, gui/ y del CLI.
# 3. La banda sombreada marca cada auditoría externa A01 a A07 en la versión que revisó.
rows = [("base", "4 dic", 19, None)] + [(r.etiqueta, r.fecha[8:10] + " dic", r.funciones_test, r.lineas_python_codigo) for r in V.itertuples()]
labels = [r[0].replace("-audit-fixes", "").replace("-reaudit-fixes", "").replace("-es-docs", " docs").replace("-rename", " ren.") for r in rows]
tests = [r[2] for r in rows]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
xx = np.arange(len(rows))
ax.plot(xx, tests, "-o", color="#1f4e79", markersize=4, linewidth=1.4, zorder=3)
for xi, t in zip(xx, tests):
    ax.text(xi, t + 3, str(t), ha="center", va="bottom", fontsize=7, color="#1f4e79")
aud = {"A01": 0, "A02": 3, "A03": 5, "A04": 8, "A05": 9, "A06": 10, "A07": 11}
for a, xi in aud.items():
    ax.axvspan(xi - 0.35, xi + 0.35, color="#eef0f3", zorder=0)
    ax.text(xi, 103, a, ha="center", va="bottom", fontsize=7, color="#555555")
ax.set_xticks(xx, [f"{l}\n{r[1]}" for l, r in zip(labels, rows)], rotation=0)
ax.tick_params(axis="x", labelsize=7)
for lbl in ax.get_xticklabels(): lbl.set_fontsize(7)
ax.set_ylabel("Funciones de prueba (test_)")
ax.set_ylim(0, 112); ax.set_xlim(-0.6, len(rows) - 0.4)
ax.set_title("Las pruebas automáticas pasaron de 19 a 86 en 11 versiones (4–10 dic 2026)")
fig.tight_layout()
for lbl in ax.get_xticklabels(): lbl.set_rotation(35); lbl.set_ha("right")
fig.tight_layout()
p3 = OUTDIR / "evolucion_versiones.png"; fig.savefig(p3); check(fig, p3); plt.close(fig)
print("líneas de código:", [(r[0], r[3]) for r in rows])
