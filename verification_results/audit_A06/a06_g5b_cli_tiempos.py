"""Auditoría A06 — diagnóstico de la falla de test_a04_g5b_cli_fit_parallel_workers_2 (timeout de 180 s en Linux, 2 núcleos).
Reproduce exactamente la traza y el comando de la prueba y mide el tiempo de pared con --workers 2 y --workers 1,
con el --baseline por omisión (auto) y con --baseline constant (comportamiento de v1.5.1).
Variables: SIMAV_ROOT, A06_OUT. Salida: g5b_cli_tiempos.txt
"""
import os, subprocess, sys, tempfile, time
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests")); os.chdir(ROOT)
OUT = os.environ["A06_OUT"]
from test_simav_fit import _make_fig1b_synthetic
base, true_p, t_s, I_clean, I_noisy, _sig = _make_fig1b_synthetic(1, 120, noise_rel=0.01, seed=91)
td = tempfile.mkdtemp(); csv = os.path.join(td, "g5b_trace.csv")
with open(csv, "w", encoding="utf-8") as f:
    f.write("time_s,current_A\n")
    for ti, ii in zip(t_s, I_noisy): f.write(f"{ti:.10e},{ii:.10e}\n")
lines = [f"Python {sys.version.split()[0]}, nproc={os.cpu_count()}", "Comando de la prueba: fit --preset deUrquijo2007_Fig1b_5ns --free ve,net --coarse-nz 120 --max-corrections 0 --no-verify-mesh --no-figures", ""]
for workers in ("2", "1"):
    for bl in (None, "constant"):
        cmd = [sys.executable, "simav_axisimetrico.py", "fit", "--preset", "deUrquijo2007_Fig1b_5ns", "--data", csv, "--free", "ve,net",
               "--coarse-nz", "120", "--max-corrections", "0", "--workers", workers, "--no-verify-mesh", "--no-figures",
               "--out", os.path.join(td, f"o{workers}{bl}")] + (["--baseline", bl] if bl else [])
        t0 = time.perf_counter()
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800); rc = pr.returncode; so = pr.stdout
        except subprocess.TimeoutExpired:
            rc = "timeout 1800 s"; so = ""
        dt = time.perf_counter() - t0
        bline = [l.strip() for l in so.splitlines() if "Baseline model" in l]
        lines.append(f"--workers {workers}, --baseline {bl or 'auto (omisión)'}: código {rc}, tiempo de pared {dt:.1f} s; {bline[0] if bline else ''}")
        print(lines[-1], flush=True)
open(os.path.join(OUT, "g5b_cli_tiempos.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
