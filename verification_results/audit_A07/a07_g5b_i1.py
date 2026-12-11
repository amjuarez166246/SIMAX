"""Auditoría A07 — I1: hilos de Numba por trabajador según los núcleos disponibles (v1.5.3-a06).

Repite el diagnóstico de A06 (a06_g5b_regresion.py y a06_g5b_cli_tiempos.py) sobre v1.5.3-a06:
  1. API: available_cpu_cores(), resolución automática de hilos y UserWarning de sobresuscripción.
  2. CLI con la traza y el comando exactos de test_a04_g5b: --workers 2 frente a --workers 1 (línea base auto
     y constant), tiempo de pared, parámetros de fit_report.json (diferencia relativa) y bloque "parallelism".
  3. CLI con --workers 2 --numba-threads-per-worker 4 (sobresuscripción pedida): aviso en stderr (se corta a 60 s).
  4. Banco de 2 trabajadores spawn con los hilos automáticos (1) y con 2 hilos, como en A06.
Variables: SIMAV_ROOT (clon en v1.5.3-a06), A07_OUT. Salida: g5b_i1_v1.5.3.txt
"""
import json, multiprocessing, os, subprocess, sys, tempfile, time, warnings
ROOT = os.environ["SIMAV_ROOT"]; OUT = os.environ["A07_OUT"]; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests")); os.chdir(ROOT)
L = []
def log(s=""):
    L.append(s); print(s, flush=True)

head = subprocess.check_output(["git", "describe", "--tags", "--always"], text=True).strip()
log(f"Python {sys.version.split()[0]}, os.cpu_count()={os.cpu_count()}, len(sched_getaffinity)={len(os.sched_getaffinity(0))}, "
    f"NUMBA_THREADING_LAYER={'definida' if 'NUMBA_THREADING_LAYER' in os.environ else 'no definida'}, código: {head}")

# 1. API
import simav_fit
from simav_fit.optimize import available_cpu_cores, resolve_numba_threads_per_worker
log(f"available_cpu_cores() = {available_cpu_cores()}")
for nw, nt, ac in ((1, None, 2), (2, None, 2), (2, None, 16), (8, None, 16), (2, 4, 2), (2, 1, 2), (3, None, 2)):
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter("always")
        th, cores = resolve_numba_threads_per_worker(nw, nt, available_cores=ac)
    ws = [str(w.message) for w in cw if issubclass(w.category, UserWarning)]
    log(f"  resolve(workers={nw}, threads={nt}, cores={ac}) -> hilos={th}; UserWarning: {'sí: ' + ws[0][:95] if ws else 'no'}")
import inspect
from simav_fit import ParallelJacobianEvaluator, run_single_fidelity_fit, run_multifidelity_fit
for f in (ParallelJacobianEvaluator.__init__, run_single_fidelity_fit, run_multifidelity_fit):
    log(f"  valor por omisión de numba_threads_per_worker en {f.__qualname__}: {inspect.signature(f).parameters['numba_threads_per_worker'].default!r}")

# 2. CLI
from test_simav_fit import _make_fig1b_synthetic
base, true_p, t_s, I_clean, I_noisy, _sig = _make_fig1b_synthetic(1, 120, noise_rel=0.01, seed=91)
td = tempfile.mkdtemp(); csv = os.path.join(td, "g5b_trace.csv")
with open(csv, "w", encoding="utf-8") as f:
    f.write("time_s,current_A\n")
    for ti, ii in zip(t_s, I_noisy): f.write(f"{ti:.10e},{ii:.10e}\n")
BASE = [sys.executable, "simav_axisimetrico.py", "fit", "--preset", "deUrquijo2007_Fig1b_5ns", "--data", csv, "--free", "ve,net",
        "--coarse-nz", "120", "--max-corrections", "0", "--no-verify-mesh", "--no-figures"]
log("")
log("Comando de test_a04_g5b: fit --preset deUrquijo2007_Fig1b_5ns --free ve,net --coarse-nz 120 --max-corrections 0 --no-verify-mesh --no-figures")
reps = {}
for bl in (None, "constant"):
    for workers in ("2", "1"):
        out = os.path.join(td, f"o{workers}{bl}")
        cmd = BASE + ["--workers", workers, "--out", out] + (["--baseline", bl] if bl else [])
        t0 = time.perf_counter(); pr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800); dt = time.perf_counter() - t0
        rep = json.load(open(os.path.join(out, "fit_report.json"), encoding="utf-8")) if pr.returncode == 0 else {}
        reps[(bl, workers)] = rep
        par = rep.get("parallelism"); mpar = rep.get("manifest", {}).get("simav_fit", {}).get("parallelism")
        oversub = "oversubscription" in pr.stderr
        log(f"--workers {workers}, --baseline {bl or 'auto (omisión)'}: código {pr.returncode}, {dt:.1f} s; "
            f"parallelism={par}; manifest.simav_fit.parallelism={mpar}; aviso de sobresuscripción: {'sí' if oversub else 'no'}")

def flat_params(rep):
    out = {}
    for k in ("params_phys", "parameters", "params"):
        if isinstance(rep.get(k), dict):
            for p, v in rep[k].items():
                val = v.get("value") if isinstance(v, dict) else v
                if isinstance(val, (int, float)): out[p] = float(val)
            if out: return k, out
    return None, out
for bl in (None, "constant"):
    k2, p2 = flat_params(reps[(bl, "2")]); k1, p1 = flat_params(reps[(bl, "1")])
    diffs = {p: abs(p2[p] - p1[p]) / max(abs(p1[p]), 1e-300) for p in p1 if p in p2}
    mx = max(diffs.values()) if diffs else float("nan")
    log(f"Parámetros ({k1}) --workers 2 frente a --workers 1, baseline {bl or 'auto'}: "
        + ", ".join(f"{p}: {p1[p]:.10g} vs {p2[p]:.10g} (rel {d:.2e})" for p, d in diffs.items())
        + f" -> máx. rel {mx:.2e} {'<= 1e-8: PASS' if mx <= 1e-8 else '> 1e-8'}")

# 3. sobresuscripción pedida en la CLI
cmd = BASE + ["--workers", "2", "--numba-threads-per-worker", "4", "--out", os.path.join(td, "o_over")]
try:
    pr = subprocess.run(cmd, capture_output=True, text=True, timeout=60); err = pr.stderr; fin = f"código {pr.returncode}"
except subprocess.TimeoutExpired as ex:
    err = ex.stderr.decode() if isinstance(ex.stderr, bytes) else (ex.stderr or ""); fin = "cortado a los 60 s"
w = [l for l in err.splitlines() if "oversubscription" in l]
log(f"--workers 2 --numba-threads-per-worker 4 ({fin}): aviso en stderr: {w[0].strip()[:200] if w else 'NO'}")

# 4. banco de trabajadores
bench = r'''
import os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, ".")
from simav_fit.optimize import _eval_sim_worker, _worker_init, resolve_numba_threads_per_worker
def main():
    import copy
    from shared.swarm_presets import get_deurquijo_2007_presets
    from simav_fit import ForwardModel, FidelitySpec, pack_params
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"]); pn = ("ve", "net")
    m = ForwardModel(cfg, pn); fid = FidelitySpec("coarse", nr=1, nz=120, output_samples=400, cfl=0.40)
    x = pack_params({"ve": 1.25e7, "net": 0.8}, pn)
    auto, _ = resolve_numba_threads_per_worker(2, None)
    for nth, lab in ((auto, "automático"), (2, "fijo de v1.5.2")):
        task = (m.base_cfg.to_dict(), pn, m.tau_rc_fixed_s, m.tau_amp_s, m.couple_dt_to_dl, m.t_end_ns_override, fid, x, nth)
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init, initargs=(nth,)) as ex:
            list(ex.map(_eval_sim_worker, [task, task]))
            t0 = time.perf_counter(); list(ex.map(_eval_sim_worker, [task] * 6)); dt = time.perf_counter() - t0
        print(f"2 trabajadores spawn x {nth} hilo(s) de Numba ({lab}): 6 evaluaciones en {dt:.2f} s")
if __name__ == "__main__":
    main()
'''
bp = os.path.join(td, "bench.py"); open(bp, "w").write(bench)
pr = subprocess.run([sys.executable, bp], cwd=ROOT, capture_output=True, text=True, timeout=1800)
log("")
for l in [l for l in pr.stdout.splitlines() if "trabajadores" in l] or ["bench stderr: " + pr.stderr[-500:]]:
    log(l)
open(os.path.join(OUT, "g5b_i1_v1.5.3.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
