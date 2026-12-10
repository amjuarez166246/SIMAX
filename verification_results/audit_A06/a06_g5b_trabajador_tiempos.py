"""Auditoría A06 — tiempo de una evaluación del modelo directo en el proceso principal frente a un trabajador `spawn`
(mismo caso que test_a04_g5b: Fig. 1(b), --free ve,net, nz=120, t_end = 1.02 * duración de la traza).
Variables: SIMAV_ROOT, A06_OUT. Salida: g5b_trabajador_tiempos.txt
"""
import os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor
ROOT = os.environ["SIMAV_ROOT"]; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests")); os.chdir(ROOT)
OUT = os.environ["A06_OUT"]

def worker_layer(_):
    import numba
    return numba.config.THREADING_LAYER, numba.get_num_threads()

if __name__ == "__main__":
    import numpy as np, numba
    from shared.swarm_presets import get_deurquijo_2007_presets
    from simav_fit import ForwardModel, FidelitySpec, pack_params
    from simav_fit.optimize import _eval_sim_worker
    import copy
    cfg = copy.deepcopy(get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"])
    pn = ("ve", "net")
    model = ForwardModel(cfg, pn, t_end_ns_override=None)
    fid = FidelitySpec("coarse", nr=1, nz=120, output_samples=400, cfl=0.40)
    x = pack_params({"ve": 1.25e7, "net": 0.8}, pn)
    lines = [f"Python {sys.version.split()[0]}, numba {numba.__version__}, nproc={os.cpu_count()}"]
    for k in range(3):
        t0 = time.perf_counter(); model.evaluate(x, fid, use_cache=False); lines.append(f"principal, evaluación {k+1}: {time.perf_counter()-t0:.2f} s")
    task = (model.base_cfg.to_dict(), pn, model.tau_rc_fixed_s, model.tau_amp_s, model.couple_dt_to_dl, model.t_end_ns_override, fid, x, 1)
    for k in range(3):
        t0 = time.perf_counter(); _eval_sim_worker(task); lines.append(f"principal vía _eval_sim_worker (num_threads=1), evaluación {k+1}: {time.perf_counter()-t0:.2f} s")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as ex:
        t0 = time.perf_counter(); lay = ex.submit(worker_layer, 0).result(); lines.append(f"trabajador spawn: arranque {time.perf_counter()-t0:.2f} s; capa de hilos configurada={lay[0]}, hilos={lay[1]}")
        for k in range(3):
            t0 = time.perf_counter(); ex.submit(_eval_sim_worker, task).result(); lines.append(f"trabajador spawn, evaluación {k+1}: {time.perf_counter()-t0:.2f} s")
    open(os.path.join(OUT, "g5b_trabajador_tiempos.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
