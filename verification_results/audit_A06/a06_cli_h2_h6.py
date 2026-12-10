"""Auditoría A06 — CLI de SIMAV-Fit en Linux (Python del entorno): --saturation-level, aviso de recorte parcial,
--baseline auto por omisión y rangos negativos separados por espacio (--pretrigger, --t0-bounds, --mask).
Genera las mismas trazas que a06_simavfit_h1_h3.py, las escribe en CSV y llama a `simav_axisimetrico.py fit`.
Variables: SIMAV_ROOT, A06_OUT. Salida: cli_h2_h6.txt
"""
import copy, json, os, subprocess, sys, tempfile
import numpy as np
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); os.chdir(ROOT)
OUT = os.environ["A06_OUT"]; os.makedirs(OUT, exist_ok=True)
from shared.swarm_presets import get_deurquijo_2007_presets
from simav_fit import FidelitySpec, ForwardModel, pack_params
PN = ("ve", "net", "DL"); TRUE = {"ve": 1.25e7, "net": 0.8, "DL": 1.0e4}
CFG = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
CFG.swarm.DL_e_cm2s = 1.0e4; CFG.swarm.DT_e_cm2s = 1.0e4; CFG.numerics.output_samples = 400
M = ForwardModel(CFG, PN)
T_SIM, I_SIM = M.evaluate(pack_params(TRUE, PN), FidelitySpec("coarse", nr=1, nz=200, output_samples=400, cfl=0.40), use_cache=False)
IPK = float(np.max(I_SIM)); SIG = 0.01 * IPK; DT = 0.25e-9
T = np.arange(-50e-9, 210e-9 + DT / 2, DT)
clean = np.interp(T, T_SIM, I_SIM, left=0.0, right=float(I_SIM[-1]))
rng = np.random.default_rng(14)
y_avg = np.mean([np.minimum(clean + SIG * 4.0 * rng.standard_normal(T.size), 0.90 * IPK) for _ in range(16)], axis=0)
y_e2 = clean + 0.02 * IPK * (T - T[0]) / (T[-1] - T[0]) + SIG * np.random.default_rng(3).standard_normal(T.size)
td = tempfile.mkdtemp()
def wcsv(name, y):
    p = os.path.join(td, name)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("time_s,current_A\n")
        for ti, yi in zip(T, y): fh.write(f"{ti:.10e},{yi:.10e}\n")
    return p
p_avg, p_e2 = wcsv("avg16.csv", y_avg), wcsv("e2_2pct.csv", y_e2)
common = ["--preset", "deUrquijo2007_Fig1b_5ns", "--free", "ve,net,DL", "--coarse-nz", "200", "--max-corrections", "0",
          "--no-verify-mesh", "--no-figures"]
lines = [f"Python {sys.version.split()[0]}; I_pico = {IPK:.6e} A; nivel de recorte 0.90*I_pico = {0.90*IPK*1e6:.4f} uA", ""]
cases = [
    ("1 promedio de 16, --saturation-level = nivel de recorte (uA), --pretrigger con espacio",
     [p_avg, "--pretrigger", "-50:-2ns", "--saturation-level", f"{0.90*IPK*1e6:.6f}uA", "--workers", "1"]),
    ("2 promedio de 16, sin nivel declarado", [p_avg, "--pretrigger", "-50:-2ns", "--workers", "1"]),
    ("3 deriva 2 %, flujo por omisión (sin --baseline), --fit-t0 --t0-bounds -30:30ns, --mask -45:-40ns",
     [p_e2, "--pretrigger", "-50:-2ns", "--fit-t0", "--t0-bounds", "-30:30ns", "--mask", "-45:-40ns", "--workers", "1"]),
    ("4 mismo nivel expresado en mA y opciones con '=' (prueba de unidades y de sintaxis)",
     [p_avg, "--pretrigger=-50:-2ns", f"--saturation-level={0.90*IPK*1e3:.9f}mA", "--workers", "1"]),
]
for title, args in cases:
    out = os.path.join(td, "out_" + title[0])
    cmd = [sys.executable, "simav_axisimetrico.py", "fit", "--data", args[0], *common, *args[1:], "--out", out]
    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    lines.append(f"== Caso {title}")
    lines.append("   " + " ".join(["fit"] + [a if a != args[0] else os.path.basename(a) for a in cmd[3:] if not a.startswith(td + '/out')]))
    lines.append(f"   código de salida: {pr.returncode}")
    for l in pr.stdout.splitlines():
        if any(k in l for k in ("Baseline model", "WARNING", "recorte", "=", "Mesh check")) and "+/-" in l or "Baseline" in l or "WARNING" in l:
            lines.append("   stdout> " + l.strip())
    if pr.returncode != 0:
        lines.append("   stderr> " + pr.stderr.strip()[-600:])
    rp = os.path.join(out, "fit_report.json")
    if os.path.exists(rp):
        r = json.load(open(rp, encoding="utf-8")); t0 = r["traces"][0]
        z = {p: (r["parameters"][p]["value"] - TRUE[p]) / r["parameters"][p]["sigma_stat"] if "sigma_stat" in r["parameters"][p] else None for p in PN} if isinstance(r["parameters"], dict) else {}
        lines.append(f"   JSON: baseline_selection.selected={r.get('baseline_selection', {}).get('selected')}, "
                     f"n_saturated_points={t0.get('n_saturated_points')}, saturation_level_a={t0.get('saturation_level_a')}, "
                     f"possible_partial_saturation={t0.get('possible_partial_saturation')}, dw={t0.get('durbin_watson'):.3f}, "
                     f"dw_threshold={t0.get('dw_threshold'):.3f}, systematic_residual_warning={t0.get('systematic_residual_warning')}")
        lines.append(f"   JSON parámetros: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('value', 'sigma_stat', 'sigma', 'sigma_total')} for k, v in r["parameters"].items()} if isinstance(r["parameters"], dict) else r["parameters"])[:600])
    lines.append("")
open(os.path.join(OUT, "cli_h2_h6.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
