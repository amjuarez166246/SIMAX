"""Auditoría A06 — ¿la lentitud de `fit --workers 2` es una regresión de v1.5.2 o del entorno?
Corre el comando de test_a04_g5b con v1.5.1-a04 y con v1.5.2-a05 (mismo clon, worktrees), con --workers 2 y la
línea base constante (igual en ambas versiones), y mide además 2 trabajadores spawn simultáneos con 1 y 2 hilos de Numba.
Variables: SIMAV_ROOT, A06_OUT. Salida: g5b_regresion.txt
"""
import os, subprocess, sys, tempfile, time
ROOT = os.environ["SIMAV_ROOT"]; OUT = os.environ["A06_OUT"]
lines = []
td = tempfile.mkdtemp()
wts = {}
for tag in ("v1.5.1-a04", "v1.5.2-a05"):
    wt = os.path.join(td, tag); subprocess.check_call(["git", "worktree", "add", "-f", "--detach", wt, tag], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); wts[tag] = wt
# misma traza que la prueba, generada con v1.5.2
gen = ("import sys;sys.path.insert(0,'.');sys.path.insert(0,'tests');from test_simav_fit import _make_fig1b_synthetic as m;"
       "b,tp,t,Ic,In,s=m(1,120,noise_rel=0.01,seed=91);f=open(sys.argv[1],'w');f.write('time_s,current_A\\n');"
       "[f.write(f'{a:.10e},{c:.10e}\\n') for a,c in zip(t,In)]")
csv = os.path.join(td, "g5b.csv")
subprocess.check_call([sys.executable, "-c", gen, csv], cwd=wts["v1.5.2-a05"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for tag, wt in wts.items():
    for workers in ("2", "1"):
        cmd = [sys.executable, "simav_axisimetrico.py", "fit", "--preset", "deUrquijo2007_Fig1b_5ns", "--data", csv, "--free", "ve,net",
               "--coarse-nz", "120", "--max-corrections", "0", "--workers", workers, "--no-verify-mesh", "--no-figures",
               "--baseline", "constant", "--out", os.path.join(td, f"o_{tag}_{workers}")]
        t0 = time.perf_counter(); pr = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, timeout=1800)
        lines.append(f"{tag}: fit --workers {workers} --baseline constant -> código {pr.returncode}, {time.perf_counter()-t0:.1f} s"); print(lines[-1], flush=True)
bench = r'''
import os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "."); sys.path.insert(0, "tests")
from simav_fit.optimize import _eval_sim_worker, _worker_init
def main():
    import copy
    from shared.swarm_presets import get_deurquijo_2007_presets
    from simav_fit import ForwardModel, FidelitySpec, pack_params
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"]); pn = ("ve", "net")
    m = ForwardModel(cfg, pn); fid = FidelitySpec("coarse", nr=1, nz=120, output_samples=400, cfl=0.40)
    x = pack_params({"ve": 1.25e7, "net": 0.8}, pn)
    for nth in (1, 2):
        task = (m.base_cfg.to_dict(), pn, m.tau_rc_fixed_s, m.tau_amp_s, m.couple_dt_to_dl, m.t_end_ns_override, fid, x, nth)
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init, initargs=(nth,)) as ex:
            list(ex.map(_eval_sim_worker, [task, task]))
            t0 = time.perf_counter(); list(ex.map(_eval_sim_worker, [task] * 6)); dt = time.perf_counter() - t0
        print(f"2 trabajadores spawn x {nth} hilo(s) de Numba: 6 evaluaciones en {dt:.2f} s")
if __name__ == "__main__":
    main()
'''
bp = os.path.join(td, "bench.py"); open(bp, "w").write(bench)
pr = subprocess.run([sys.executable, bp], cwd=wts["v1.5.2-a05"], capture_output=True, text=True, timeout=1800)
lines += [l for l in pr.stdout.splitlines() if "trabajadores" in l] or ["bench stderr: " + pr.stderr[-500:]]
print("\n".join(lines[-2:]))
for wt in wts.values():
    subprocess.call(["git", "worktree", "remove", "--force", wt], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open(os.path.join(OUT, "g5b_regresion.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
