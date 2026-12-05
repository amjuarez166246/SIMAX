"""Re-audit batch 3: (a) bias of the Fig. 1 drift-velocity extractor on exact analytic waveforms,
(b) measured wall time per mesh on this 2-core container vs the guardrail estimate."""
import copy, os, sys, time, warnings
import numpy as np
import pandas as pd
ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_head")
sys.path.insert(0, ROOT); os.chdir(ROOT)
from shared.analytical import laser_convolved_electron_current, raether_electron_current
from shared.verification import _extract_drift_velocity_midpoints
from shared.swarm_presets import get_deurquijo_2007_presets
from shared.grid import assess_hardware_mesh
from cpu_version.solver import run_cpu_simulation
from shared.constants import EQ7_FWHM_OVER_T0
OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "reaudit_2026-12-04"); os.makedirs(OUT, exist_ok=True)

# (a) extractor bias on analytic waveforms (no discretisation error)
d = 0.02; ve = 1.25e5; rows = []
for net in (-2.0, 0.0, 0.8, 2.0, 4.0, 8.0):          # (alpha - eta) [cm^-1]
    for fwhm in (0.0, 5.0, 15.0):
        t = np.linspace(0, 260e-9, 26001)
        al = (max(net, 0) + 1.0) * 100; et = al - net * 100
        if fwhm == 0.0:
            i = raether_electron_current(t, 1e6, d, ve, al, et)
        else:
            t0 = fwhm / EQ7_FWHM_OVER_T0 * 1e-9
            i = laser_convolved_electron_current(t, 1e6, d, ve, al, et, 0.0, t0)
        v = _extract_drift_velocity_midpoints(t, i, d)
        rows.append(dict(net_alpha_minus_eta_cm1=net, fwhm_ns=fwhm, ve_extracted_over_true_minus_1=v / ve - 1))
bias = pd.DataFrame(rows); bias.to_csv(os.path.join(OUT, "fig1_ve_extractor_bias.csv"), index=False)
print(bias.pivot(index="net_alpha_minus_eta_cm1", columns="fwhm_ns", values="ve_extracted_over_true_minus_1").to_string())

# (b) timing per mesh, Fig. 1(b) physics, t_end = 210 ns, both CPU backends
tim = []
for nr, nz in ((16, 400), (64, 512), (128, 1024), (256, 1024)):
    for be in ("numba_cpu", "tf_xla_cpu"):
        c = get_deurquijo_2007_presets(nr=nr, nz=nz)["deUrquijo2007_Fig1b_5ns"]
        c.swarm.DL_e_cm2s = 1e4; c.swarm.DT_e_cm2s = 1e4; c.numerics.backend = be
        a = assess_hardware_mesh(c.mesh, c.swarm, c.numerics, False, "cpu")
        run_cpu_simulation(copy.deepcopy(c)) if (nr, nz) == (16, 400) else None   # JIT warm-up
        w = time.perf_counter(); r = run_cpu_simulation(c); w = time.perf_counter() - w
        tim.append(dict(nr=nr, nz=nz, cells=nr * nz, backend=be, steps=r.n_steps, wall_s=w,
                        cell_stage_updates_per_s=nr * nz * r.n_steps * 2 / w,
                        guardrail_level=a.level, guardrail_est_s=a.estimated_runtime_s, guardrail_ram_mb=a.estimated_ram_mb))
        print(tim[-1], flush=True)
pd.DataFrame(tim).to_csv(os.path.join(OUT, "timing_2core_container.csv"), index=False)
print(pd.DataFrame(tim).to_string())
