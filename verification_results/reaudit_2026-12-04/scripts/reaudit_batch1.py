"""Re-audit batch 1 (HEAD c86b11c): C1/P1, M1/P2, M3/P3, M5/P8, quick minor checks.
Independent of the repository's own tests: configurations follow the original audit (2026-12-04)."""
import copy, json, os, subprocess, sys, time, warnings
import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_head")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from shared.swarm_presets import get_deurquijo_2007_presets, make_gas_default_config
from cpu_version.solver import run_cpu_simulation
from shared.constants import E_CHARGE

OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "reaudit_2026-12-04")
os.makedirs(OUT, exist_ok=True)
rows = []
def _save():
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "batch1_checks_partial.csv"), index=False)

def rel_rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-300))

# ---------------- C1 / P1: TF ionic phase with electron diffusion (native preset mesh 16x200) ----
t0 = time.time()
cfg = get_deurquijo_2007_presets()["deUrquijo2007_Fig4_IonDrift"]
cfg.swarm.DL_e_cm2s = 1.0e4
cfg.swarm.DT_e_cm2s = 1.0e4
res = {}
for be in ("numba_cpu", "tf_xla_cpu"):
    c = copy.deepcopy(cfg); c.numerics.backend = be
    res[be] = run_cpu_simulation(c)
nb, tf = res["numba_cpu"], res["tf_xla_cpu"]
finite = all(np.all(np.isfinite(getattr(tf, k))) for k in ("I_e", "I_p", "I_nu", "I_ns", "I_sato", "I_meas"))
ion_nb = nb.I_p + nb.I_nu + nb.I_ns
ion_tf = np.interp(nb.time_s, tf.time_s, tf.I_p + tf.I_nu + tf.I_ns)
isato_tf = np.interp(nb.time_s, tf.time_s, tf.I_sato)
rows.append(dict(check="C1 Fig4+DLe=1e4 mesh", value=f"{nb.metadata.get('nr')}x{nb.metadata.get('nz')}", criterion="16x200 native", ok=None))
rows.append(dict(check="C1 TF all currents finite", value=finite, criterion="True", ok=finite))
r = rel_rms(ion_tf, ion_nb); rows.append(dict(check="C1 ion current relRMS TF vs Numba", value=r, criterion="<1e-3", ok=r < 1e-3))
r = rel_rms(isato_tf, nb.I_sato); rows.append(dict(check="C1 I_Sato relRMS TF vs Numba", value=r, criterion="<1e-3", ok=r < 1e-3))
rows.append(dict(check="C1 max|I_e| TF after 1us [A]", value=float(np.max(np.abs(tf.I_e[tf.time_s > 1e-6]))), criterion="~0", ok=None))
print("C1 done", time.time() - t0); _save()

# ---------------- M3 / P3: CLI mesh, JSON round-trip, shim ----------------
env = dict(os.environ); env.pop("PYTHONPATH", None); env["MPLBACKEND"] = "Agg"
tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "reaudit_cli"); os.makedirs(tmp, exist_ok=True)
p = subprocess.run([sys.executable, "simav_axisimetrico.py", "run", "--preset", "deUrquijo2007_Fig4_IonDrift",
                    "--t-end-ns", "400", "--out", f"{tmp}/fig4.npz"], capture_output=True, text=True, env=env)
d = np.load(f"{tmp}/fig4.npz")
mesh = f"{len(d['r_centers_m'])}x{len(d['z_centers_m'])}"
rows.append(dict(check="M3 CLI preset Fig4 mesh", value=mesh, criterion="16x200", ok=mesh == "16x200"))
cj = get_deurquijo_2007_presets()["deUrquijo2007_Fig1b_5ns"]; cj.mesh.nr = 12; cj.mesh.nz = 180
open(f"{tmp}/cfg.json", "w").write(cj.to_json())
p2 = subprocess.run([sys.executable, "simav_axisimetrico.py", "run", "--config", f"{tmp}/cfg.json", "--out", f"{tmp}/json.npz"],
                    capture_output=True, text=True, env=env)
dj = np.load(f"{tmp}/json.npz"); rdirect = run_cpu_simulation(copy.deepcopy(cj))
dev = float(np.max(np.abs(dj["I_sato"] - rdirect.I_sato)) / np.max(np.abs(rdirect.I_sato)))
rows.append(dict(check="M3 JSON round-trip max rel dev", value=dev, criterion="<1e-12", ok=dev < 1e-12))
man = json.loads(str(dj["manifest_json"]))
rows.append(dict(check="E5 manifest keys in CLI npz", value=",".join(sorted(man.keys()))[:120], criterion="git/versions/config", ok=len(man) > 0))
p3 = subprocess.run([sys.executable, "simav3d.py", "list-presets"], capture_output=True, text=True, env=env)
rows.append(dict(check="M3 simav3d.py shim works + deprecation", value=f"rc={p3.returncode}; notice={'DEPRECATION' in p3.stderr}",
                 criterion="rc=0, notice", ok=p3.returncode == 0 and "DEPRECATION" in p3.stderr))
print("M3 done", time.time() - t0); _save()

# ---------------- M5: batch-sweep validation ----------------
from gpu_version.batch_sweep import run_gpu_parameter_sweep
def batch_rejects(mut):
    a = get_deurquijo_2007_presets(nr=4, nz=64)["deUrquijo2007_Fig1a_Dirac"]; b = copy.deepcopy(a)
    mut(b)
    try:
        run_gpu_parameter_sweep([a, b]); return False
    except ValueError:
        return True
    except Exception as e:
        return f"other:{type(e).__name__}"
cases = {
    "space_charge on": lambda c: setattr(c.space_charge, "enabled", True),
    "robin": lambda c: setattr(c.laser, "back_diffusion_model", "robin"),
    "ssprk3": lambda c: setattr(c.numerics, "time_integrator", "ssprk3"),
    "r_elec differs": lambda c: setattr(c.mesh, "r_elec_cm", 3.0),
    "r_max differs": lambda c: setattr(c.mesh, "r_max_cm", 6.0),
    "reaction_mode differs": lambda c: setattr(c.swarm, "reaction_mode", "standard_drift"),
    "flux_scheme differs": lambda c: setattr(c.numerics, "flux_scheme", "muscl_koren"),
    "anode bc differs": lambda c: setattr(c.mesh, "positive_ion_anode_bc", "zero_flux"),
}
for k, f in cases.items():
    v = batch_rejects(f)
    rows.append(dict(check=f"M5 batch rejects {k}", value=v, criterion="True", ok=v is True))
print("M5 done", time.time() - t0)

# ---------------- M1 / P2: back-diffusion models ----------------
def m1_case(ve_cms, DL, model, cfl, sink=False, nz=160):
    c = copy.deepcopy(get_deurquijo_2007_presets(nr=4, nz=nz)["deUrquijo2007_Fig1b_5ns"])
    c.swarm.alpha_cm1 = 0.0; c.swarm.eta_cm1 = 0.0; c.swarm.sigma_cm1 = 0.0
    c.swarm.ve_cms = ve_cms; c.swarm.DL_e_cm2s = DL; c.swarm.DT_e_cm2s = DL
    c.laser.back_diffusion_model = model; c.laser.enable_robin_sink = sink
    c.laser.surface_reflection_rc = 0.15; c.laser.epsilon_0_ev = 0.30
    te_ns = 2.0 / ve_cms * 1e9
    c.numerics.t_end_ns = 1.6 * te_ns + 40.0
    c.numerics.cfl = cfl; c.numerics.output_samples = 600
    r = run_cpu_simulation(c)
    q = float(np.trapezoid(r.I_e, r.time_s))
    return q, r
m1 = []
for name, ve, DL in (("SF6-like", 1.25e7, 1.0e4), ("Ar-like lowDL", 1.8e6, 2.0e3), ("Ar-like", 1.8e6, 2.0e5)):
    q_ideal, _ = m1_case(ve, DL, "ideal", 0.4)
    for model, cfl in (("thomson_loeb", 0.4), ("robin", 0.4), ("robin", 0.05)):
        q, r = m1_case(ve, DL, model, cfl)
        m1.append(dict(case=name, DL_cm2s=DL, model=model, cfl=cfl, P_esc=r.p_esc_effective,
                       collected_over_ideal=q / q_ideal, steps=r.n_steps))
    print("M1", name, time.time() - t0, flush=True); pd.DataFrame(m1).to_csv(os.path.join(OUT, "m1_partial.csv"), index=False)
m1 = pd.DataFrame(m1); m1.to_csv(os.path.join(OUT, "m1_back_diffusion_models.csv"), index=False)
print(m1.to_string())
for name in m1.case.unique():
    d = m1[m1.case == name]
    tl = d[d.model == "thomson_loeb"].iloc[0]
    rows.append(dict(check=f"M1 {name}: TL collected/ideal vs P_esc", value=f"{tl.collected_over_ideal:.4f} vs {tl.P_esc:.4f}",
                     criterion="equal (<1%)", ok=abs(tl.collected_over_ideal / tl.P_esc - 1) < 0.01))
    r4 = d[(d.model == "robin") & (d.cfl == 0.4)].iloc[0].collected_over_ideal
    r05 = d[(d.model == "robin") & (d.cfl == 0.05)].iloc[0].collected_over_ideal
    rows.append(dict(check=f"M1 {name}: robin CFL 0.4 vs 0.05 rel diff", value=abs(r4 / r05 - 1), criterion="<1e-3", ok=abs(r4 / r05 - 1) < 1e-3))
try:
    c = get_deurquijo_2007_presets(nr=4, nz=100)["deUrquijo2007_Fig1b_5ns"]
    c.laser.back_diffusion_model = "thomson_loeb"; c.laser.enable_robin_sink = True
    c.validate(); rej = False
except ValueError:
    rej = True
rows.append(dict(check="M1 validate() rejects thomson_loeb+robin_sink", value=rej, criterion="True", ok=rej))

_save()
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "batch1_checks.csv"), index=False)
print(df.to_string())
