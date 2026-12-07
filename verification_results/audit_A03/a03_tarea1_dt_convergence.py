"""A03 — caso borde R3: ¿las corridas con carga espacial fuerte (pui = 1) convergen en el paso de tiempo?
Compara CFL 0.40 contra 0.10 y estima el tiempo de relajación dieléctrica tau_d = eps0 / (e * mu_e * n_e,max)."""
import os, sys, copy, time, warnings
import numpy as np, pandas as pd
ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_a03"); sys.path.insert(0, ROOT); os.chdir(ROOT)
warnings.filterwarnings("ignore")
from shared.swarm_presets import make_gas_default_config
from shared.constants import E_CHARGE, EPSILON_0
from cpu_version.solver import run_cpu_simulation
OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "audit_A03")
def cfg(n0, mode, cfl):
    c = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
    c.mesh.nr, c.mesh.nz = 24, 128
    c.laser.pulse_type = "dirac_delta"; c.laser.n0_electrons = n0; c.laser.back_diffusion_model = "ideal"
    c.space_charge.enabled = True; c.space_charge.swarm_scaling_mode = mode; c.space_charge.poisson_update_interval = 1
    c.numerics.t_end_ns = 140.0; c.numerics.output_samples = 200; c.numerics.backend = "numba_cpu"; c.numerics.cfl = cfl
    return c
rows = []
for mode in ("fixed_coefficients", "field_dependent_table"):
    for n0 in (3e8, 3e9, 1e10):
        res = {}
        for cfl in (0.40, 0.10):
            w = time.perf_counter(); r = run_cpu_simulation(cfg(n0, mode, cfl)); res[cfl] = (r, time.perf_counter() - w)
        a, b = res[0.40][0], res[0.10][0]
        ia = np.interp(b.time_s, a.time_s, a.I_sato)
        d = float(np.sqrt(np.mean((ia - b.I_sato) ** 2)) / np.sqrt(np.mean(b.I_sato ** 2)))
        c0 = cfg(n0, mode, 0.4)
        # dielectric relaxation estimate from the injected charge in the beam over one swarm length (Dirac, initial)
        mu_e = c0.swarm.ve_ms / c0.swarm.E0_vm
        dt_cfl = 0.4 * (c0.mesh.d_m / c0.mesh.nz) / c0.swarm.ve_ms
        rows.append(dict(mode=mode, n0=n0, peak_dist_cfl040=a.peak_field_distortion, peak_dist_cfl010=b.peak_field_distortion,
                         relRMS_Isato_cfl040_vs_010=d, steps_040=a.n_steps, steps_010=b.n_steps,
                         en_oob_frac_max=a.metadata.get("en_out_of_range_fraction_max"), mu_e=mu_e, dt_cfl_nominal_s=dt_cfl))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "r3_convergencia_dt_carga_espacial.csv"), index=False)
