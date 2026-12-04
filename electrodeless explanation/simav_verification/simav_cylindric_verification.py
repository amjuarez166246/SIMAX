"""
Numerical verification runs for the manuscript of González-Magaña, Juárez and de Urquijo
(transverse 355 nm laser in a pulsed-Townsend cell) with SIMAV Cylindric.

Usage:  python simav_cylindric_verification.py "<path to the SIMAV Cylindric code folder>"
Writes CSV tables and the three figures next to this script.
Requires numpy, scipy, numba and matplotlib (as listed in requirements-cpu.txt of the code).
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erfc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
from shared.config import (SimulationConfig, MeshConfig, LaserCathodeConfig, SwarmConfig,
                           SpaceChargeConfig, NumericsConfig)
from shared.constants import gas_number_density
from cpu_version.solver import run_cpu_simulation

W = 1.907e7          # cm/s, O2 at 110 Td (PTT)
NDL = 3.2e22         # cm^-1 s^-1 (PTT)
D_FWHM6 = 10.19      # mm, 1/e^2 diameter of a 6 mm FWHM Gaussian beam


def ncm3(p):
    return gas_number_density(p, 293.15) * 1e-6


def cfg(p=13.0, mode="transverse_volume", z0=1.7, Dmm=D_FWHM6, alpha=None, eta=None, DL=None,
        tend=260, nr=24, nz=300, vp=6.5e4, frac=0.1):
    N = ncm3(p)
    a = 2.996e-18 * N if alpha is None else alpha
    e = 2.996e-18 * N if eta is None else eta
    dl = NDL / N if DL is None else DL
    return SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=7.0, r_elec_cm=6.0, nr=nr, nz=nz, beta_stretch=2.0,
                        refine_z_around_z0=(mode != "axial_cathode")),
        laser=LaserCathodeConfig(excitation_mode=mode, beam_diameter_1e2_mm=Dmm, pulse_type="uv_laser_eq7",
                                 fwhm_ns=4.5, n0_electrons=1e6, pulse_energy_mj=27.0, energy_ref_mj=27.0,
                                 volume_yield_eta=1e6 / (27 * 1.7871e15), ionization_order_m=1,
                                 beam_height_z0_cm=z0, back_diffusion_model="ideal", surface_reflection_rc=0.0,
                                 hybrid_cathode_fraction=frac),
        swarm=SwarmConfig(gas_name="O2", pressure_torr=p, en_td=110.0, alpha_cm1=a, eta_cm1=e, ve_cms=W,
                          vp_cms=vp, vnu_cms=vp, vns_cms=vp, DL_e_cm2s=dl, DT_e_cm2s=dl,
                          reaction_mode="standard_drift"),
        numerics=NumericsConfig(t_end_ns=tend, cfl=0.40, output_samples=1300, backend="numba_cpu"))


def cfg_xe(N0, Dmm, tend=500):
    return SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=7.0, r_elec_cm=6.0, nr=24, nz=200, beta_stretch=2.0,
                        refine_z_around_z0=True),
        laser=LaserCathodeConfig(excitation_mode="transverse_volume", beam_diameter_1e2_mm=Dmm,
                                 pulse_type="uv_laser_eq7", fwhm_ns=4.5, pulse_energy_mj=20.0, energy_ref_mj=20.0,
                                 volume_yield_eta=N0 / (20 * 1.7871e15), ionization_order_m=1,
                                 beam_height_z0_cm=3.0 - 0.86, back_diffusion_model="ideal"),
        swarm=SwarmConfig(gas_name="Xe", pressure_torr=8.13, en_td=30.0, alpha_cm1=0.0, eta_cm1=0.0,
                          ve_cms=2.0e6, vp_cms=6.4e3, vnu_cms=6.4e3, vns_cms=6.4e3, DL_e_cm2s=1.0e3,
                          DT_e_cm2s=1.0e3, reaction_mode="standard_drift"),
        space_charge=SpaceChargeConfig(enabled=True, swarm_scaling_mode="fixed_coefficients"),
        numerics=NumericsConfig(t_end_ns=tend, cfl=0.35, output_samples=500, backend="numba_cpu"))


def mid_transit(res):
    I = res.I_e; t = res.time_s * 1e9; half = I.max() / 2
    i1 = np.argmax(I > half); i2 = len(I) - 1 - np.argmax(I[::-1] > half)
    return t[i2] - t[i1]


def fit_DL(res, zguess, Dguess):
    t = res.time_s; I = res.I_e; Im = I.max(); idx = np.arange(len(I))
    i_last = len(I) - 1 - np.argmax(I[::-1] > 0.9 * Im)
    sel = (idx >= i_last) & (I > 0.02 * Im)
    i_mid = np.argmax(I > 0.5 * Im)
    Ipl = np.median(I[(t > t[i_mid] + 10e-9) & (idx < i_last)]) if i_last > i_mid + 5 else Im

    def resid(q):
        A, z, D = q[0] * Ipl, q[1] * 1e-2, q[2] * 1e-4
        return (A * 0.5 * erfc((W * 1e-2 * t[sel] - z) / np.sqrt(4 * D * t[sel])) - I[sel]) / Ipl
    return least_squares(resid, [1.0, zguess, Dguess], bounds=([0.5, 0.3, 1e2], [2, 3.2, 1e8]),
                         x_scale=[0.1, 0.1, Dguess]).x


def main():
    t0 = time.time()
    runs = {"cathode": run_cpu_simulation(cfg(mode="axial_cathode")),
            "n1": run_cpu_simulation(cfg()),
            "n3": run_cpu_simulation(cfg(Dmm=D_FWHM6 / np.sqrt(3))),
            "f02": run_cpu_simulation(cfg(mode="hybrid_volume_cathode", frac=0.02)),
            "f10": run_cpu_simulation(cfg(mode="hybrid_volume_cathode", frac=0.10))}
    for k, r in runs.items():
        print(k, "midpoint transit (ns):", round(mid_transit(r), 1))
    scan = []
    for z0 in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4):
        r = run_cpu_simulation(cfg(z0=z0, tend=40 + (3 - z0) / W * 1e9 * 1.6, nz=260))
        scan.append((z0, 3 - z0, mid_transit(r)))
    scan = np.array(scan); sl, ic = np.polyfit(scan[:, 1], scan[:, 2], 1)
    print(f"height scan: W = {1e9 / sl:.4e} cm/s")
    np.savetxt(OUT / "height_scan.csv", scan, delimiter=",", header="z0_cm,zstar_cm,Tstar_ns", comments="")
    part = []
    for zs in (0.86, 1.05, 1.30, 1.50):
        z0 = 3 - zs
        r = run_cpu_simulation(cfg(z0=z0, alpha=0, eta=0, vp=2.0e6, tend=z0 / 2.0e6 * 1e9 * 1.3 + 50, nz=220))
        qe = np.trapezoid(r.I_e, r.time_s); qp = np.trapezoid(r.I_p, r.time_s)
        part.append((zs, qe / (qe + qp), qp / qe, (3 - zs) / zs))
    part = np.array(part)
    np.savetxt(OUT / "seed_ion_partition.csv", part, delimiter=",", header="zstar_cm,Qe_over_Qtot,Qp_over_Qe,geometric", comments="")
    rows = []
    for p in (3.1, 6.8, 10.0, 13.0):
        N = ncm3(p); dl = NDL / N
        fc = fit_DL(run_cpu_simulation(cfg(p=p, mode="axial_cathode", alpha=0, eta=0)), 3.0, dl)
        for m in (1, 2, 3):
            Db = D_FWHM6 / np.sqrt(m)
            ft = fit_DL(run_cpu_simulation(cfg(p=p, Dmm=Db, alpha=0, eta=0)), 1.3, dl)
            rows.append((p, m, N * (ft[2] - fc[2]), N * (Db / 40) ** 2 * W / (2 * ft[1])))
    rows = np.array(rows)
    np.savetxt(OUT / "apparent_NDL.csv", rows, delimiter=",", header="p_torr,n,excess_NDL_sim,excess_NDL_analytic", comments="")
    sc = []
    for Dmm in (0.5, D_FWHM6):
        for N0 in (1e5, 1e6, 1e7, 1e8, 1e9, 1e10):
            sc.append((Dmm, N0, run_cpu_simulation(cfg_xe(N0, Dmm)).peak_field_distortion))
    sc = np.array(sc)
    np.savetxt(OUT / "spacecharge_Xe.csv", sc, delimiter=",", header="D_1e2_mm,N0,peak_field_distortion", comments="")
    print(f"done in {time.time() - t0:.0f} s")
    plot(runs, scan, sl, ic, part, rows, sc)


def plot(runs, scan, sl, ic, part, rows, sc):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    c_cath, c1, c3 = "#555555", "#1f4e9f", "#d9822b"
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.32))
    for k, col, lab in (("cathode", c_cath, "PTT"), ("n1", c1, "n = 1"), ("n3", c3, "n = 3")):
        r = runs[k]; ax[0].plot(r.time_s * 1e9, r.I_e / r.I_e.max(), color=col, lw=1.4, label=lab)
    ax[0].set(xlabel="Time (ns)", ylabel="Electron current (normalised)", xlim=(0, 230), ylim=(0, 1.15),
              title="Volume source shortens the transit"); ax[0].legend(loc="lower left", bbox_to_anchor=(0.06, 0.04))
    for k, col, lab in (("n1", c1, "no stray light"), ("f02", "#6a3d9a", "2 % at cathode"), ("f10", "#b15928", "10 % at cathode")):
        r = runs[k]; ax[1].semilogy(r.time_s * 1e9, np.clip(r.I_e / runs["n1"].I_e.max(), 1e-4, None), color=col, lw=1.4, label=lab)
    ax[1].set(xlabel="Time (ns)", ylabel="Electron current (rel. to plateau)", xlim=(0, 230), ylim=(1e-4, 3),
              title="Stray light adds a tail ending at d/W"); ax[1].legend(loc="lower left")
    fig.savefig(OUT / "fig_simav_transients.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.32))
    zz = np.linspace(0, 2.6, 10); ax[0].plot(zz, sl * zz + ic, color=c1, lw=1); ax[0].plot(scan[:, 1], scan[:, 2], "o", color=c1, ms=5)
    ax[0].set(xlabel="Beam distance to anode z* (cm)", ylabel="Midpoint transit time (ns)", xlim=(0, 2.6), ylim=(0, 140),
              title="Height scan recovers W within 1 %")
    zg = np.linspace(0.6, 2.0, 50); ax[1].plot(zg, (3 - zg) / zg, color="#9b9b9b", lw=1, label="geometric (d − z*)/z*")
    ax[1].plot(part[:, 0], part[:, 2], "o", color=c1, ms=5, label="SIMAV Cylindric")
    ax[1].set(xlabel="Beam distance to anode z* (cm)", ylabel="Seed-ion / electron charge", title="Seed ions add charge unrelated to ionisation")
    ax[1].legend(loc="upper right"); fig.savefig(OUT / "fig_simav_scan_partition.png"); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.34))
    for m, col, mk in ((1, c1, "o"), (2, "#33a02c", "s"), (3, c3, "^")):
        s = rows[:, 1] == m
        ax[0].plot(rows[s, 0], rows[s, 2] / 1e22, mk, color=col, ms=5, label=f"n = {m}")
        ax[0].plot(rows[s, 0], rows[s, 3] / 1e22, "-", color=col, lw=0.9)
    ax[0].axhline(3.2, color=c_cath, lw=0.8, ls="--")
    ax[0].set(xlabel="Pressure (Torr)", ylabel="Excess ND$_L$ (10$^{22}$ cm$^{-1}$s$^{-1}$)", xlim=(2, 14), ylim=(0, 21),
              title="Source width inflates ND$_L$ ∝ N"); ax[0].legend(loc="upper left")
    for Dm, col, lab in ((0.5, "#b15928", "0.5 mm source (focused)"), (D_FWHM6, c1, "10.2 mm source (unfocused)")):
        s = sc[:, 0] == Dm; ax[1].loglog(sc[s, 1], sc[s, 2] * 100, "o-", color=col, ms=4, lw=1, label=lab)
    ax[1].axhline(2, color=c_cath, lw=0.8, ls="--")
    ax[1].set(xlabel="Seed electron–ion pairs N$_0$", ylabel="Peak field distortion (%)", title="Focused source distorts the field sooner")
    ax[1].legend(loc="lower right"); fig.savefig(OUT / "fig_simav_diffusion_spacecharge.png"); plt.close(fig)


if __name__ == "__main__":
    main()
