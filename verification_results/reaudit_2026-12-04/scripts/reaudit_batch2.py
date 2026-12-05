"""Re-audit batch 2 (HEAD c86b11c): M4 Fig.5 vs the 2026-12-04 independent FV, Figs. 8/9(b) vs the
independent 1D oracle of the original audit, M2 space-charge parity with default numerics, E2 estimator,
and flux-coupled positivity at the low-pressure gas presets."""
import copy, os, sys, time, warnings
import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_head")
AUD = "/mnt/user-data/uploads/Simav 3D/verification_results/audit_2026-12-04"
sys.path.insert(0, ROOT); os.chdir(ROOT)
from shared.swarm_presets import get_deurquijo_2007_presets, make_gas_default_config, load_preset_by_name
from shared.analytical import positive_ion_diffusion_analytical
from cpu_version.solver import run_cpu_simulation
OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "reaudit_2026-12-04"); os.makedirs(OUT, exist_ok=True)
rows = []; t0 = time.time()
def rel_rms(a, b, mask=None):
    if mask is not None: a, b = a[mask], b[mask]
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-300))

PART = os.environ.get('REAUDIT_PART','all')
NZ_LIST=(200,)
if PART in ('all','B'):
    # ---------------- M4: Fig. 5 reference vs independent FV of the original audit ----------------
    fv = pd.read_csv(f"{AUD}/fig5_anode_bc_comparison.csv")
    t = fv["t_ns"].values * 1e-9
    c5 = get_deurquijo_2007_presets()["deUrquijo2007_Fig5_IonDiff"]
    args = dict(n0=1.0, d_m=c5.mesh.d_m, alpha_m1=c5.swarm.alpha_m1, vp_ms=c5.swarm.vp_ms, DL_p_m2s=c5.swarm.DL_p_m2s)
    for bc, col in (("absorbing", "FV_absorbing_anode_A (N0=1)"), ("zero_flux", "FV_zero_flux_anode_A")):
        ref = positive_ion_diffusion_analytical(t, anode_bc=bc, **args)
        rows.append(dict(check=f"M4 new Fig5 reference ({bc}) vs audit FV, all t", value=rel_rms(ref, fv[col].values), criterion="<5e-3", ok=rel_rms(ref, fv[col].values) < 5e-3))
        rows.append(dict(check=f"M4 new reference I(0+) ({bc}) / audit FV", value=float(ref[0] / fv[col].values[0]), criterion="~1", ok=abs(ref[0] / fv[col].values[0] - 1) < 5e-3))
    sim = {}
    for bc in ("absorbing", "zero_flux"):
        c = copy.deepcopy(c5); c.mesh.positive_ion_anode_bc = bc
        r = run_cpu_simulation(c); sim[bc] = r
        ip = r.I_p
        ref = positive_ion_diffusion_analytical(r.time_s, anode_bc=bc, ve_ms=c.swarm.ve_ms, **{**args, "n0": c.laser.n0_electrons})
        e = rel_rms(ip, ref)
        rows.append(dict(check=f"M4 SIMAV Fig5 I_p ({bc}) vs reference, from t=0", value=e, criterion="<5e-3", ok=e < 5e-3))
    d_bc = rel_rms(sim["zero_flux"].I_p, sim["absorbing"].I_p)
    rows.append(dict(check="M4 absorbing vs zero_flux I_p difference (SIMAV)", value=d_bc, criterion="~7% (BC matters)", ok=None))
    print("M4 done", time.time() - t0)
    
if PART in ('all','A'):
    # ---------------- M6/M8/E3: Figs. 8 and 9(b) vs the original audit's independent oracle ----------------
    for fig, key in (("Fig8", "deUrquijo2007_Fig8_StrongDetach"), ("Fig9b", "deUrquijo2007_Fig9b_IonicDetach")):
        ref = pd.read_csv(f"{AUD}/ref1d/ref1d_{fig}_N800.csv")
        for nz in NZ_LIST:
            c = get_deurquijo_2007_presets(nr=16, nz=nz)[key]; c.mesh.nz = nz
            r = run_cpu_simulation(c)
            tn = r.time_s * 1e9; n0 = c.laser.n0_electrons
            rr = lambda col: np.interp(tn, ref["t_ns"].values, ref[col].values) * n0
            itot = rr("Ie_A") + rr("Inu_A") + rr("Ins_A") + rr("Ip_A (N0=1)")
            e = rel_rms(r.I_e + r.I_nu + r.I_ns + r.I_p, itot)
            rows.append(dict(check=f"E3 {fig} nz={nz} I_tot vs audit 1D oracle (N=800)", value=e, criterion="<2% (orig 1.49%/0.55%)", ok=e < 0.02))
        print(fig, "done", time.time() - t0)
    
if PART in ('all','B'):
    # ---------------- M2: space-charge parity with DEFAULT numerics ----------------
    def sc_cfg(mode, integ="ssprk2", pui=None, cfl=None):
        c = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=2.0)
        c.mesh.nr, c.mesh.nz = 24, 128
        c.laser.pulse_type = "dirac_delta"; c.laser.n0_electrons = 3.0e8; c.laser.back_diffusion_model = "ideal"
        c.space_charge.enabled = True; c.space_charge.swarm_scaling_mode = mode
        if pui is not None: c.space_charge.poisson_update_interval = pui
        if cfl is not None: c.numerics.cfl = cfl
        c.numerics.time_integrator = integ
        c.numerics.t_end_ns = 140.0; c.numerics.output_samples = 200
        return c
    sc_rows = []
    for mode in ("fixed_coefficients", "field_dependent_table"):
        for integ, pui in (("ssprk2", None), ("ssprk3", None), ("ssprk2", 4)):
            out = {}
            for be in ("numba_cpu", "tf_xla_cpu"):
                c = sc_cfg(mode, integ, pui); c.numerics.backend = be
                try:
                    out[be] = run_cpu_simulation(c)
                except Exception as ex:
                    out[be] = f"{type(ex).__name__}: {ex}"[:120]
            nb, tf = out["numba_cpu"], out["tf_xla_cpu"]
            if isinstance(nb, str) or isinstance(tf, str):
                sc_rows.append(dict(mode=mode, integrator=integ, pui=pui, note=f"nb={nb if isinstance(nb,str) else 'ok'} tf={tf if isinstance(tf,str) else 'ok'}"))
                continue
            i_tf = np.interp(nb.time_s, tf.time_s, tf.I_sato)
            sc_rows.append(dict(mode=mode, integrator=integ, pui=pui, peak_dist_nb=nb.peak_field_distortion, peak_dist_tf=tf.peak_field_distortion,
                                relRMS_Isato=rel_rms(i_tf, nb.I_sato), rel_peak=float(np.max(tf.I_sato) / np.max(nb.I_sato) - 1),
                                steps_nb=nb.n_steps, steps_tf=tf.n_steps))
        print("M2", mode, time.time() - t0)
    sc = pd.DataFrame(sc_rows); sc.to_csv(os.path.join(OUT, "m2_space_charge_parity.csv"), index=False); print(sc.to_string())
    for _, s in sc.iterrows():
        if "relRMS_Isato" in s and pd.notna(s.get("relRMS_Isato")):
            rows.append(dict(check=f"M2 TF vs Numba I_Sato {s['mode']} {s['integrator']} pui={s['pui']}", value=s["relRMS_Isato"], criterion="<1e-3", ok=s["relRMS_Isato"] < 1e-3))
    
    # ---------------- E2: distortion estimator with space charge OFF ----------------
    peak_on = sc[(sc["mode"] == "fixed_coefficients") & (sc["integrator"] == "ssprk2") & (sc["pui"].isna())]["peak_dist_nb"].values
    for t_end in (140.0, None):
        c = sc_cfg("fixed_coefficients"); c.space_charge.enabled = False
        if t_end is None:
            c.numerics.t_end_ns = round(1.3 * c.mesh.d_m / c.swarm.vp_ms * 1e9, 0)
        else:
            c.numerics.t_end_ns = t_end
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); r = run_cpu_simulation(c)
        fired = any("space-charge field distortion" in str(x.message) for x in w)
        rows.append(dict(check=f"E2 estimate (SC off) t_end={c.numerics.t_end_ns:.0f} ns; warning fired={fired}",
                         value=r.metadata.get("estimated_sc_field_distortion"), criterion=f"~peak with SC on ({float(peak_on[0]) if len(peak_on) else float('nan'):.3f}); warn",
                         ok=fired))
    print("E2 done", time.time() - t0)
    
    # ---------------- Flux-coupled positivity at low-pressure gas presets ----------------
    for name in ("ICF-UNAM 3.0cm Ar (10 Torr, 80 Td)", "ICF-UNAM 3.0cm N2 (20 Torr, 150 Td)", "ICF-UNAM 3.0cm SF6 (50 Torr, 361 Td)"):
        q = {}
        for mode in ("flux_coupled_2007", "standard_drift"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = load_preset_by_name(name, nr=16, nz=192); c.swarm.reaction_mode = mode
                r = run_cpu_simulation(c)
            q[mode] = (float(np.trapezoid(r.I_sato, r.time_s)), r.metadata.get("clipped_carrier_count"), r.total_injected_electrons,
                       c.swarm.ve_ms * c.mesh.d_m / max(c.swarm.DL_e_m2s, 1e-30), (c.swarm.alpha_m1 - c.swarm.eta_m1) * c.swarm.DL_e_m2s / c.swarm.ve_ms)
        fc, sd = q["flux_coupled_2007"], q["standard_drift"]
        rows.append(dict(check=f"Pos {name}: Pe_gap={fc[3]:.1f}, (a-e)D/v={fc[4]:.3g}; clipped/N0 (fc)", value=fc[1] / max(fc[2], 1), criterion="0", ok=fc[1] / max(fc[2], 1) < 1e-6))
        rows.append(dict(check=f"Pos {name}: charge fc/sd - 1", value=fc[0] / sd[0] - 1, criterion="model difference", ok=None))
        print(name, time.time() - t0)
    
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f"batch2_checks_{PART}.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(df.to_string())
