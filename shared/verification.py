"""
Automated Literature Verification Suite for SIMAV_AXISIMETRICO.

Reproduces and quantitatively verifies key benchmarks from:
  - J. de Urquijo et al., IEEE Trans. Plasma Sci., 35(5), 1204–1209 (2007) [Figs. 1–9]
  - H. Raether, Electron Avalanches and Breakdown in Gases (1964)
  - J. Brambring, Z. Phys. 179, 532–538 (1964)
  - J. de Urquijo et al., J. Phys. D: Appl. Phys. 18, 29–40 (1985)
  - 2D Axisymmetric Radial Gaussian Diffusion & Shockley–Ramo Charge Conservation

Generates publication-grade Matplotlib comparison figures and a structured JSON/Markdown report.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared.constants import E_CHARGE, EPSILON_0
from shared.manifest import trapezoid_compat
from shared.swarm_presets import get_deurquijo_2007_presets
from shared.analytical import (
    raether_electron_current,
    brambring_electron_current,
    laser_convolved_electron_current,
    ionic_drift_analytical,
    positive_ion_diffusion_analytical,
    radial_gaussian_msd_analytical,
)
from shared.reference_1d import (
    run_1d_drift_reference,
    run_1d_flux_coupled_electron_reference,
)
from cpu_version.solver import run_cpu_simulation


def _rel_rms(num: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        num = num[mask]
        ref = ref[mask]
    denom = float(np.sqrt(np.mean(ref ** 2)))
    if denom <= 1e-30:
        return 0.0
    return float(np.sqrt(np.mean((num - ref) ** 2)) / denom)


def _extract_drift_velocity_midpoints(
    time_s: np.ndarray,
    current: np.ndarray,
    d_m: float,
    net_ionization_m1: float | None = None,
) -> float:
    """
    Extract v_e from rising-edge and falling-edge half-maximum midpoints (de Urquijo 2007 Sec. III.A).

    Parameters
    ----------
    time_s : np.ndarray
        Monotonic time grid [s].
    current : np.ndarray
        Electron current transient I_e(t) [A].
    d_m : float
        Inter-electrode gap distance d [m].
    net_ionization_m1 : float | None, optional
        Effective net ionization coefficient (alpha - eta) [m^-1]. When provided,
        raises ``ValueError`` if ``net_ionization_m1 * d_m <= 0.0``.

    Domain & Measured Systematic Bias (Re-audit R8)
    -----------------------------------------------
    - **Domain of validity:** strictly net-ionizing avalanches (``alpha > eta``, i.e.
      ``net_ionization_m1 * d_m > 0``) with weak-to-moderate growth and narrow laser pulses.
      In attaching regimes (``alpha < eta``), the current peak occurs near ``t = 0`` rather
      than ``t = T_e``, causing +225% to +477% error (measured at ``alpha - eta = -2 cm^-1``).
    - **Measured bias on exact analytical waveforms** (``d = 2 cm``, ``v_e = 1.25e7 cm/s``):
      - ``alpha - eta = 0.8 cm^-1``: ``0.00%`` (Dirac), ``-0.054%`` (FWHM 5 ns), ``-0.567%`` (FWHM 15 ns) (< 1%).
      - ``alpha - eta = 2.0 cm^-1``: ``-0.163%`` (5 ns), ``-1.358%`` (15 ns).
      - ``alpha - eta = 4.0 cm^-1``: ``-0.302%`` (5 ns), ``-2.228%`` (15 ns).
      - ``alpha - eta = 8.0 cm^-1``: ``-0.564%`` (5 ns), ``-3.755%`` (15 ns).
    - **WARNING:** Do NOT use this midpoint heuristic to fit experimental data; it is solely
      a verification helper reproducing de Urquijo et al. (2007) Sec. III.A. For experimental
      parameter extraction, fit the full transient model directly.

    Algorithm
    ---------
    - Dirac-delta pulse (I(0) > 0.2 * I_peak): t_rise = 0.
    - Finite UV laser pulse: t_rise is the half-maximum of the de-exponentialized rising edge
      I_flat(t) = I(t) * exp(-lambda * t) estimated over [0.40 * peak_idx, 0.80 * peak_idx].
    - Falling edge: t_fall is the 50% peak-current crossing on the falling edge after I_peak.
    """
    if net_ionization_m1 is not None and (net_ionization_m1 * d_m) <= 0.0:
        raise ValueError(
            f"_extract_drift_velocity_midpoints requires net_ionization_m1 * d_m > 0 "
            f"(alpha > eta), got net_ionization_m1={net_ionization_m1:.4g} m^-1, "
            f"d_m={d_m:.4g} m (product={net_ionization_m1 * d_m:.4g}). "
            "Do not use midpoint extraction in attaching or zero-growth regimes."
        )
    peak_idx = int(np.argmax(current))
    peak_val = float(current[peak_idx])
    if current[0] > 0.2 * peak_val:
        t_rise = 0.0
    else:
        # Estimate exponential avalanche slope on the interior plateau [0.40*T_e, 0.80*T_e]
        # so the rising-edge half-maximum is evaluated on the de-exponentialized onset
        # I_flat(t) = I(t) * exp(-lambda * t) (de Urquijo 2007 Sec. III.A).
        i1 = max(2, int(0.40 * peak_idx))
        i2 = max(i1 + 3, int(0.80 * peak_idx))
        seg_t = time_s[i1:i2]
        seg_i = current[i1:i2]
        pos = seg_i > 0.0
        if np.count_nonzero(pos) >= 3:
            slope, intercept = np.polyfit(seg_t[pos], np.log(seg_i[pos]), 1)
            i0_extrap = float(np.exp(intercept))
            i_flat = current[: peak_idx + 1] * np.exp(-slope * time_s[: peak_idx + 1])
            half_rise = 0.5 * i0_extrap
        else:
            i_flat = current[: peak_idx + 1]
            half_rise = 0.5 * peak_val
        t_rise = float(time_s[0])
        for k in range(peak_idx):
            if i_flat[k] <= half_rise <= i_flat[k + 1]:
                frac = (half_rise - i_flat[k]) / max(i_flat[k + 1] - i_flat[k], 1e-30)
                t_rise = float(time_s[k] + frac * (time_s[k + 1] - time_s[k]))
                break

    # Falling midpoint after peak
    half_fall = 0.5 * peak_val
    t_fall = float(time_s[peak_idx])
    for k in range(peak_idx, len(time_s) - 1):
        if current[k] >= half_fall >= current[k + 1]:
            frac = (current[k] - half_fall) / max(current[k] - current[k + 1], 1e-30)
            t_fall = float(time_s[k] + frac * (time_s[k + 1] - time_s[k]))
            break

    return float(d_m / max(t_fall - t_rise, 1e-18))


def run_full_literature_verification(out_dir: Path | str = "verification_results") -> Dict[str, Any]:
    """Run all de Urquijo et al. (2007) Figs. 1–9 & 2D axisymmetric physics benchmarks."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    presets = get_deurquijo_2007_presets(nr=8, nz=320)

    metrics: Dict[str, Dict[str, Any]] = {}
    all_passed = True

    # ------------------------------------------------------------------
    # Benchmark 1: de Urquijo 2007 Fig. 1 (a, b, c) — Dirac, 5ns, 15ns
    # ------------------------------------------------------------------
    print("[1/9] Running de Urquijo (2007) Fig. 1 (Dirac, 5 ns, 15 ns SF6 electron avalanches)...")
    presets_hi = get_deurquijo_2007_presets(nr=4, nz=800)
    c1a = presets_hi["deUrquijo2007_Fig1a_Dirac"]
    c1b = presets_hi["deUrquijo2007_Fig1b_5ns"]
    c1c = presets_hi["deUrquijo2007_Fig1c_15ns"]
    r1a = run_cpu_simulation(c1a)
    r1b = run_cpu_simulation(c1b)
    r1c = run_cpu_simulation(c1c)

    ana_1a = raether_electron_current(r1a.time_s, c1a.laser.n0_electrons, c1a.mesh.d_m, c1a.swarm.ve_ms, c1a.swarm.alpha_m1, c1a.swarm.eta_m1)
    ana_1b = laser_convolved_electron_current(r1b.time_s, c1b.laser.n0_electrons, c1b.mesh.d_m, c1b.swarm.ve_ms, c1b.swarm.alpha_m1, c1b.swarm.eta_m1, 0.0, c1b.laser.t0_s)
    ana_1c = laser_convolved_electron_current(r1c.time_s, c1c.laser.n0_electrons, c1c.mesh.d_m, c1c.swarm.ve_ms, c1c.swarm.alpha_m1, c1c.swarm.eta_m1, 0.0, c1c.laser.t0_s)

    # Exclude 3 ns around the discontinuous Dirac shock at T_e = 160 ns for interior RMS
    mask_1a = np.abs(r1a.time_ns - 160.0) > 3.0
    err_1a = _rel_rms(r1a.I_e, ana_1a, mask=mask_1a)
    err_1b = _rel_rms(r1b.I_e, ana_1b)
    err_1c = _rel_rms(r1c.I_e, ana_1c)
    ve_1a = _extract_drift_velocity_midpoints(
        r1a.time_s, r1a.I_e, c1a.mesh.d_m, net_ionization_m1=c1a.swarm.alpha_m1 - c1a.swarm.eta_m1
    ) * 100.0
    ve_1b = _extract_drift_velocity_midpoints(
        r1b.time_s, r1b.I_e, c1b.mesh.d_m, net_ionization_m1=c1b.swarm.alpha_m1 - c1b.swarm.eta_m1
    ) * 100.0
    ve_1c = _extract_drift_velocity_midpoints(
        r1c.time_s, r1c.I_e, c1c.mesh.d_m, net_ionization_m1=c1c.swarm.alpha_m1 - c1c.swarm.eta_m1
    ) * 100.0

    p1 = (
        (err_1a < 0.015)
        and (err_1b < 0.015)
        and (err_1c < 0.015)
        and (abs(ve_1a - 1.25e7) / 1.25e7 < 0.01)
        and (abs(ve_1b - 1.25e7) / 1.25e7 < 0.01)
        and (abs(ve_1c - 1.25e7) / 1.25e7 < 0.01)
    )
    all_passed = all_passed and p1
    metrics["Fig1_Electron_LaserPulses"] = {
        "passed": p1,
        "rms_err_dirac": err_1a,
        "rms_err_5ns": err_1b,
        "rms_err_15ns": err_1c,
        "extracted_ve_dirac_cms": ve_1a,
        "extracted_ve_5ns_cms": ve_1b,
        "extracted_ve_15ns_cms": ve_1c,
        "target_ve_cms": 1.25e7,
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(r1a.time_ns, r1a.I_e * 1e6, "k-", lw=2.0, label=f"SIMAV_AXISIMETRICO: Dirac (err={err_1a*100:.2f}%)")
    ax.plot(r1a.time_ns[::12], ana_1a[::12] * 1e6, "ko", ms=4, mfc="none", label="Raether (1964) Analytic")
    ax.plot(r1b.time_ns, r1b.I_e * 1e6, "b-", lw=2.0, label=f"SIMAV_AXISIMETRICO: 5 ns UV (err={err_1b*100:.2f}%)")
    ax.plot(r1b.time_ns[::14], ana_1b[::14] * 1e6, "bs", ms=4, mfc="none", label="Analytic Conv. (5 ns)")
    ax.plot(r1c.time_ns, r1c.I_e * 1e6, "r-", lw=2.0, label=f"SIMAV_AXISIMETRICO: 15 ns UV (err={err_1c*100:.2f}%)")
    ax.plot(r1c.time_ns[::14], ana_1c[::14] * 1e6, "r^", ms=4, mfc="none", label="Analytic Conv. (15 ns)")
    ax.set_xlabel("Time [ns]")
    ax.set_ylabel("Electron Current I_e [µA]")
    ax.set_title("Verification — de Urquijo et al. (2007) Fig. 1 (SF6, 361 Td, d = 2 cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path / "verify_fig1_laser_pulses.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 2: de Urquijo 2007 Fig. 2 — Electron Longitudinal Diffusion (both reaction modes)
    # ------------------------------------------------------------------
    print("[2/9] Running de Urquijo (2007) Fig. 2 (Electron diffusion: flux_coupled vs 1D FV & standard_drift vs Brambring)...")
    c2_fc = presets_hi["deUrquijo2007_Fig2_Diff"]
    r2_fc = run_cpu_simulation(c2_fc)
    ref_2_fc = run_1d_flux_coupled_electron_reference(
        r2_fc.time_s, c2_fc.laser.n0_electrons, c2_fc.mesh.d_m, c2_fc.swarm.ve_ms,
        c2_fc.swarm.alpha_m1, c2_fc.swarm.eta_m1, c2_fc.swarm.DL_e_m2s,
        pulse_type="dirac_delta",
    )
    err_2_fc = _rel_rms(r2_fc.I_e, ref_2_fc, mask=(r2_fc.time_ns > 5.0))

    c2_sd = copy.deepcopy(c2_fc)
    c2_sd.swarm.reaction_mode = "standard_drift"
    r2_sd = run_cpu_simulation(c2_sd)
    ana_2_br = brambring_electron_current(
        r2_sd.time_s, c2_sd.laser.n0_electrons, c2_sd.mesh.d_m, c2_sd.swarm.ve_ms,
        c2_sd.swarm.alpha_m1, c2_sd.swarm.eta_m1, c2_sd.swarm.DL_e_m2s, absorbing_anode=True,
    )
    err_2_sd = _rel_rms(r2_sd.I_e, ana_2_br, mask=(r2_sd.time_ns > 5.0))
    p2 = (err_2_fc < 0.01) and (err_2_sd < 0.01)
    all_passed = all_passed and p2
    metrics["Fig2_Electron_Diffusion_Brambring"] = {
        "passed": p2,
        "rms_err_flux_coupled": err_2_fc,
        "rms_err_standard_drift_brambring": err_2_sd,
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(r2_fc.time_ns, r2_fc.I_e * 1e6, "b-", lw=2.2, label=f"Flux-coupled (err={err_2_fc*100:.2f}%)")
    ax.plot(r2_fc.time_ns[::12], ref_2_fc[::12] * 1e6, "bo", ms=4.0, mfc="none", label="1D Flux-Coupled Ref.")
    ax.plot(r2_sd.time_ns, r2_sd.I_e * 1e6, "r--", lw=1.8, label=f"Standard-drift (err={err_2_sd*100:.2f}%)")
    ax.plot(r2_sd.time_ns[::12], ana_2_br[::12] * 1e6, "rs", ms=4.0, mfc="none", label="Brambring (1964) Analytical")
    ax.set_xlabel("Time [ns]")
    ax.set_ylabel("Electron Current I_e [µA]")
    ax.set_title("Verification — de Urquijo et al. (2007) Fig. 2 (Flux-Coupled & Brambring)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path / "verify_fig2_brambring_diffusion.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 3: de Urquijo 2007 Fig. 3 — 5 ns UV Laser + 3 D_L Values (0, 2e3, 5e4)
    # ------------------------------------------------------------------
    print("[3/9] Running de Urquijo (2007) Fig. 3 (5 ns UV laser, D_L = 0, 2e3, 5e4 cm^2/s)...")
    presets_f3 = get_deurquijo_2007_presets(nr=2, nz=800)
    f3_specs = [
        ("DL0", "deUrquijo2007_Fig3_LaserDiff_DL0", "k"),
        ("DL2e3", "deUrquijo2007_Fig3_LaserDiff_DL2e3", "b"),
        ("DL5e4", "deUrquijo2007_Fig3_LaserDiff", "r"),
    ]
    f3_errs: Dict[str, float] = {}
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    for tag, pname, col in f3_specs:
        c3 = presets_f3[pname]
        r3 = run_cpu_simulation(c3)
        ref3 = run_1d_flux_coupled_electron_reference(
            r3.time_s, c3.laser.n0_electrons, c3.mesh.d_m, c3.swarm.ve_ms,
            c3.swarm.alpha_m1, c3.swarm.eta_m1, c3.swarm.DL_e_m2s,
            pulse_type="uv_laser_eq7", t0_s=c3.laser.t0_s,
        )
        e3 = _rel_rms(r3.I_e, ref3)
        f3_errs[f"rms_err_{tag}"] = e3
        ax.plot(r3.time_ns, r3.I_e * 1e6, f"{col}-", lw=2.0, label=f"D_L={c3.swarm.DL_e_cm2s:.0e} (err={e3*100:.2f}%)")
        ax.plot(r3.time_ns[::14], ref3[::14] * 1e6, f"{col}o", ms=3.8, mfc="none")
    p3_fig = all(v < 0.015 for v in f3_errs.values())
    all_passed = all_passed and p3_fig
    metrics["Fig3_Laser_Diffusion"] = {"passed": p3_fig, **f3_errs}
    ax.set_xlabel("Time [ns]")
    ax.set_ylabel("Electron Current I_e [µA]")
    ax.set_title("Verification — de Urquijo et al. (2007) Fig. 3 (5 ns Laser, 3 D_L Values)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path / "verify_fig3_laser_diffusion.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 4: de Urquijo 2007 Fig. 4 — Ionic Drift (h=d/200 vs h=d/1000)
    # ------------------------------------------------------------------
    print("[4/9] Running de Urquijo (2007) Fig. 4 (Ionic drift cutoff accuracy, Nz=200 vs Nz=1000)...")
    c4_200 = presets["deUrquijo2007_Fig4_IonDrift"]
    c4_200.mesh.nr = 4
    c4_200.mesh.nz = 200
    r4_200 = run_cpu_simulation(c4_200)

    c4_1000 = get_deurquijo_2007_presets(nr=4, nz=1000)["deUrquijo2007_Fig4_IonDrift"]
    c4_1000.mesh.nz = 1000
    r4_1000 = run_cpu_simulation(c4_1000)

    _, _, ana_4_200 = ionic_drift_analytical(
        r4_200.time_s, c4_200.laser.n0_electrons, c4_200.mesh.d_m,
        c4_200.swarm.alpha_m1, c4_200.swarm.eta_m1, c4_200.swarm.vp_ms, c4_200.swarm.vnu_ms, c4_200.swarm.ve_ms,
    )
    _, _, ana_4_1000 = ionic_drift_analytical(
        r4_1000.time_s, c4_1000.laser.n0_electrons, c4_1000.mesh.d_m,
        c4_1000.swarm.alpha_m1, c4_1000.swarm.eta_m1, c4_1000.swarm.vp_ms, c4_1000.swarm.vnu_ms, c4_1000.swarm.ve_ms,
    )
    ion_num_200 = r4_200.I_p + r4_200.I_nu + r4_200.I_ns
    ion_num_1000 = r4_1000.I_p + r4_1000.I_nu + r4_1000.I_ns
    err_4_200 = _rel_rms(ion_num_200, ana_4_200, mask=(r4_200.time_ns > 500.0))
    err_4_1000 = _rel_rms(ion_num_1000, ana_4_1000, mask=(r4_1000.time_ns > 500.0))
    p4 = (err_4_200 < 0.015) and (err_4_1000 < 0.005)
    all_passed = all_passed and p4
    metrics["Fig4_Ionic_Drift_Cutoff"] = {
        "passed": p4,
        "rms_err_nz200": err_4_200,
        "rms_err_nz1000": err_4_1000,
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(r4_1000.time_ns, ana_4_1000 * 1e6, "k-", lw=2.0, label="Analytical (Raether 1964)")
    ax.plot(r4_200.time_ns, ion_num_200 * 1e6, "b--", lw=1.8, label=f"SIMAV_AXISIMETRICO MUSCL-Koren h=d/200 (err={err_4_200*100:.2f}%)")
    ax.plot(r4_1000.time_ns, ion_num_1000 * 1e6, "r:", lw=2.0, label=f"SIMAV_AXISIMETRICO MUSCL-Koren h=d/1000 (err={err_4_1000*100:.2f}%)")
    ax.set_xlabel("Time [ns]")
    ax.set_ylabel("Ionic Current I_p + I_n [µA]")
    ax.set_title("Verification — de Urquijo et al. (2007) Fig. 4 (Ionic Drift & Cutoff Accuracy)")
    ax.grid(alpha=0.3)
    ax.legend()
    # Inset zoom near t = 18000..22500 ns matching Fig. 4 inset
    ax_in = ax.inset_axes([0.14, 0.14, 0.38, 0.38])
    ax_in.plot(r4_1000.time_ns, ana_4_1000 * 1e6, "k-", lw=1.8)
    ax_in.plot(r4_200.time_ns, ion_num_200 * 1e6, "b--", lw=1.5)
    ax_in.plot(r4_1000.time_ns, ion_num_1000 * 1e6, "r:", lw=1.8)
    ax_in.set_xlim(18000, 22500)
    ax_in.set_ylim(-0.02 * np.max(ana_4_1000) * 1e6, 0.25 * np.max(ana_4_1000) * 1e6)
    ax_in.set_title("Cutoff Zoom (18–22.5 µs)", fontsize=8)
    ax_in.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "verify_fig4_ionic_drift.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 4: de Urquijo 2007 Fig. 5 — Positive-Ion Longitudinal Diffusion
    # ------------------------------------------------------------------
    print("[5/9] Running de Urquijo (2007) Fig. 5 (Positive-ion longitudinal diffusion)...")
    c5 = presets["deUrquijo2007_Fig5_IonDiff"]
    c5.mesh.nr = 2
    r5 = run_cpu_simulation(c5)
    ana_5 = positive_ion_diffusion_analytical(
        r5.time_s, c5.laser.n0_electrons, c5.mesh.d_m,
        c5.swarm.alpha_m1, c5.swarm.vp_ms, c5.swarm.DL_p_m2s,
        anode_bc=c5.mesh.positive_ion_anode_bc,
        ve_ms=c5.swarm.ve_ms,
    )
    err_5 = _rel_rms(r5.I_p, ana_5)
    p5 = err_5 < 0.005
    all_passed = all_passed and p5
    metrics["Fig5_Ionic_Diffusion"] = {
        "passed": p5,
        "rms_err": err_5,
        "positive_ion_anode_bc": c5.mesh.positive_ion_anode_bc,
    }

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.plot(r5.time_ns, r5.I_p * 1e6, "b-", lw=2.2, label=f"SIMAV_AXISIMETRICO ({c5.mesh.positive_ion_anode_bc} anode, D_Lp=3.8e3 cm²/s, err={err_5*100:.2f}%)")
    ax.plot(r5.time_ns[::12], ana_5[::12] * 1e6, "ko", ms=4.5, mfc="none", label="1D FV Reference (matching BC)")
    ax.set_xlabel("Time [ns]")
    ax.set_ylabel("Positive-Ion Current I_p [µA]")
    ax.set_title("Verification — de Urquijo et al. (2007) Fig. 5 (Ion Longitudinal Diffusion)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path / "verify_fig5_ionic_diffusion.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 5: de Urquijo 2007 Figs. 6, 7, 8, 9(a) — Detachment & Stabilization
    # ------------------------------------------------------------------
    print("[6/9] Running de Urquijo (2007) Figs. 6, 7 & 9(a) (Detachment & Stabilization)...")
    c6 = presets["deUrquijo2007_Fig6_EqualAlphaEta"]
    c6.mesh.nr = 4
    r6 = run_cpu_simulation(c6)
    ip6_a, in6_a, it6_a = ionic_drift_analytical(
        r6.time_s, c6.laser.n0_electrons, c6.mesh.d_m,
        c6.swarm.alpha_m1, c6.swarm.eta_m1, c6.swarm.vp_ms, c6.swarm.vnu_ms, c6.swarm.ve_ms,
    )
    err_6 = _rel_rms(r6.I_p + r6.I_nu, it6_a, mask=(r6.time_ns > 500.0))
    overlap_6 = _rel_rms(r6.I_p, r6.I_nu, mask=(r6.time_ns > 500.0))

    c7 = presets["deUrquijo2007_Fig7_DetachStab"]
    c7.mesh.nr = 1
    c7.mesh.nz = 160
    r7 = run_cpu_simulation(c7)
    # In Fig. 7: positive-ion current rises to a peak (> initial ionic value) and overwhelms negative ions
    mask7 = r7.time_ns > 500.0
    ip7_peak = float(np.max(r7.I_p[mask7]))
    ip7_start = float(r7.I_p[mask7][0])
    in7_peak = float(np.max((r7.I_nu + r7.I_ns)[mask7]))
    fig7_ok = (ip7_peak > 1.25 * ip7_start) and (ip7_peak > 1.3 * in7_peak)

    c9a = presets["deUrquijo2007_Fig9a_ElectronDetach"]
    c9a.mesh.nr = 4
    r9a = run_cpu_simulation(c9a)
    # In Fig. 9(a): sudden drop at T_e = 160 ns followed by continuing positive rise of I_e for t > 165 ns!
    idx_before = np.where((r9a.time_ns >= 150.0) & (r9a.time_ns <= 159.0))[0]
    idx_after1 = np.where((r9a.time_ns >= 165.0) & (r9a.time_ns <= 175.0))[0]
    idx_after2 = np.where((r9a.time_ns >= 235.0) & (r9a.time_ns <= 249.0))[0]
    ie_before = float(np.max(r9a.I_e[idx_before]))
    ie_after_drop = float(np.mean(r9a.I_e[idx_after1]))
    ie_after_rise = float(np.mean(r9a.I_e[idx_after2]))
    fig9a_ok = (ie_after_drop < 0.75 * ie_before) and (ie_after_rise > 1.15 * ie_after_drop)

    p679 = (err_6 < 0.015) and (overlap_6 < 0.01) and fig7_ok and fig9a_ok
    all_passed = all_passed and p679
    metrics["Figs6_7_9a_Detachment_Stabilization"] = {
        "passed": p679,
        "fig6_rms_err": err_6,
        "fig6_ip_in_overlap_err": overlap_6,
        "fig7_ip_growth_ratio": ip7_peak / max(ip7_start, 1e-30),
        "fig9a_drop_ratio": ie_after_drop / max(ie_before, 1e-30),
        "fig9a_post_transit_rise_ratio": ie_after_rise / max(ie_after_drop, 1e-30),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)
    axes[0].plot(r6.time_ns, (r6.I_p + r6.I_nu) * 1e6, "k-", lw=2, label="Total Ions")
    axes[0].plot(r6.time_ns, r6.I_p * 1e6, "b--", lw=1.8, label="I_p")
    axes[0].plot(r6.time_ns, r6.I_nu * 1e6, "r:", lw=2.0, label="I_n (overlaps I_p)")
    axes[0].plot(r6.time_ns[::20], it6_a[::20] * 1e6, "go", ms=4, mfc="none", label="Analytic")
    axes[0].set_title("Fig. 6 (α=η=5.1, δ=σ=0)")
    axes[0].set_xlabel("Time [ns]")
    axes[0].set_ylabel("Current [µA]")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3)

    axes[1].plot(r7.time_ns[mask7], r7.I_sato[mask7] * 1e6, "k-", lw=2, label="I_tot")
    axes[1].plot(r7.time_ns[mask7], r7.I_p[mask7] * 1e6, "b-", lw=1.8, label="I_p")
    axes[1].plot(r7.time_ns[mask7], (r7.I_nu + r7.I_ns)[mask7] * 1e6, "g--", lw=1.6, label="I_n")
    axes[1].plot(r7.time_ns[mask7], r7.I_e[mask7] * 1e6, "r:", lw=1.6, label="I_e (detached)")
    axes[1].set_title("Fig. 7 (α=η=5.1, δ=σ=0.5)")
    axes[1].set_xlabel("Time [ns]")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    axes[2].plot(r9a.time_ns, r9a.I_sato * 1e6, "k-", lw=2, label="I_tot")
    axes[2].plot(r9a.time_ns, r9a.I_e * 1e6, "r--", lw=1.8, label="I_e")
    axes[2].plot(r9a.time_ns, r9a.I_p * 1e6 * 10, "b-", lw=1.4, label="I_p × 10")
    axes[2].plot(r9a.time_ns, r9a.I_nu * 1e6 * 10, "g:", lw=1.5, label="I_n × 10")
    axes[2].set_title("Fig. 9(a) (δ=40 cm⁻¹, Strong Detach.)")
    axes[2].set_xlabel("Time [ns]")
    axes[2].legend(fontsize=7.5)
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "verify_figs6_7_9a_detachment.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 7: de Urquijo 2007 Figs. 8 & 9(b) vs Independent 1D Oracle
    # ------------------------------------------------------------------
    print("[7/9] Running de Urquijo (2007) Figs. 8 & 9(b) vs independent 1D drift-reaction oracle...")
    c8 = get_deurquijo_2007_presets(nr=2, nz=200)["deUrquijo2007_Fig8_StrongDetach"]
    r8 = run_cpu_simulation(c8)
    t8_ref, I8_ref = run_1d_drift_reference(
        400, c8.mesh.d_m, c8.swarm.ve_ms, c8.swarm.vnu_ms, c8.swarm.vp_ms,
        c8.swarm.alpha_m1, c8.swarm.eta_m1, c8.swarm.delta_m1, c8.swarm.sigma_m1,
        c8.numerics.t_end_s, 601, 0.5,
    )
    it8_ref = np.interp(r8.time_s, t8_ref, I8_ref.sum(axis=1) * c8.laser.n0_electrons)
    err_8 = _rel_rms(r8.I_sato, it8_ref, mask=(r8.time_ns > 500.0))

    c9b = get_deurquijo_2007_presets(nr=2, nz=200)["deUrquijo2007_Fig9b_IonicDetach"]
    r9b = run_cpu_simulation(c9b)
    t9b_ref, I9b_ref = run_1d_drift_reference(
        400, c9b.mesh.d_m, c9b.swarm.ve_ms, c9b.swarm.vnu_ms, c9b.swarm.vp_ms,
        c9b.swarm.alpha_m1, c9b.swarm.eta_m1, c9b.swarm.delta_m1, c9b.swarm.sigma_m1,
        c9b.numerics.t_end_s, 601, 0.5,
    )
    it9b_ref = np.interp(r9b.time_s, t9b_ref, I9b_ref.sum(axis=1) * c9b.laser.n0_electrons)
    err_9b = _rel_rms(r9b.I_sato, it9b_ref, mask=(r9b.time_ns > 500.0))

    p89b = (err_8 < 0.02) and (err_9b < 0.02)
    all_passed = all_passed and p89b
    metrics["Figs8_9b_Independent_1D_Oracle"] = {
        "passed": p89b,
        "fig8_rms_err_vs_oracle": err_8,
        "fig9b_rms_err_vs_oracle": err_9b,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
    m8 = r8.time_ns > 500.0
    axes[0].plot(r8.time_ns[m8] * 1e-3, r8.I_sato[m8] * 1e6, "b-", lw=2.0, label=f"2D Solver (err={err_8*100:.2f}%)")
    axes[0].plot(r8.time_ns[m8][::12] * 1e-3, it8_ref[m8][::12] * 1e6, "ko", ms=3.8, mfc="none", label="1D Oracle (N=400)")
    axes[0].set_title("Fig. 8 (α=η=51, δ=0.5, σ=0) vs 1D Oracle")
    axes[0].set_xlabel("Time [µs]")
    axes[0].set_ylabel("Total Current [µA]")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    m9 = r9b.time_ns > 500.0
    axes[1].plot(r9b.time_ns[m9] * 1e-3, r9b.I_sato[m9] * 1e6, "b-", lw=2.0, label=f"2D Solver (err={err_9b*100:.2f}%)")
    axes[1].plot(r9b.time_ns[m9][::12] * 1e-3, it9b_ref[m9][::12] * 1e6, "ko", ms=3.8, mfc="none", label="1D Oracle (N=400)")
    axes[1].set_title("Fig. 9(b) (α=4.80, η=3.96, δ=40) vs 1D Oracle")
    axes[1].set_xlabel("Time [µs]")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "verify_figs8_9b_oracle.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 8: 2D Axisymmetric Radial Diffusion & Beam-Diameter Invariance
    # ------------------------------------------------------------------
    print("[8/9] Running 2D axisymmetric radial Gaussian diffusion & N_0 invariance verification...")
    from shared.config import SimulationConfig, MeshConfig, LaserCathodeConfig, SwarmConfig, NumericsConfig
    cfg_2d_a = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.5, nr=48, nz=128, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="dirac_delta", n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=0.0, eta_cm1=0.0, ve_cms=1.5e7, DL_e_cm2s=0.0, DT_e_cm2s=5.0e4),
        numerics=NumericsConfig(t_end_ns=120.0, cfl=0.40, output_samples=200),
    )
    cfg_2d_b = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.5, nr=48, nz=128, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=8.0, pulse_type="dirac_delta", n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=0.0, eta_cm1=0.0, ve_cms=1.5e7, DL_e_cm2s=0.0, DT_e_cm2s=5.0e4),
        numerics=NumericsConfig(t_end_ns=120.0, cfl=0.40, output_samples=200),
    )
    res_2d_a = run_cpu_simulation(cfg_2d_a)
    res_2d_b = run_cpu_simulation(cfg_2d_b)

    # Check N_0 invariance of Sato current across D = 4 mm vs D = 8 mm
    invar_err = _rel_rms(res_2d_a.I_e, res_2d_b.I_e)
    # Check radial MSD <r^2(t_end)> vs exact analytical D^2/8 + 4 * D_T * t_end
    from shared.grid import CylindricalGrid
    g2d = CylindricalGrid(cfg_2d_a.mesh, cfg_2d_a.laser.diameter_m)
    w_cell = g2d.cell_areas[:, None] * g2d.dz
    total_n = float(np.sum(res_2d_a.ne_final * w_cell))
    r2_num = float(np.sum(res_2d_a.ne_final * (g2d.r_centers[:, None] ** 2) * w_cell) / max(total_n, 1e-30))
    r2_ana = float(radial_gaussian_msd_analytical(np.array([120.0e-9]), 4.0e-3, 5.0)[0])
    msd_err = abs(r2_num - r2_ana) / r2_ana
    p2d = (invar_err < 1.0e-4) and (msd_err < 0.02)
    all_passed = all_passed and p2d
    metrics["2D_Radial_Diffusion_and_Invariance"] = {
        "passed": p2d,
        "sato_invariance_D4mm_vs_D8mm": invar_err,
        "radial_msd_num_mm2": r2_num * 1e6,
        "radial_msd_ana_mm2": r2_ana * 1e6,
        "radial_msd_rel_err": msd_err,
    }

    # ------------------------------------------------------------------
    # Benchmark 9: Shockley-Ramo Exact Charge Conservation + 2D Poisson MMS Order
    # ------------------------------------------------------------------
    print("[9/9] Running Shockley–Ramo charge conservation & 2D Cylindrical Poisson MMS verification...")
    cfg_q = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.5, nr=16, nz=200, beta_stretch=2.0),
        laser=LaserCathodeConfig(beam_diameter_1e2_mm=4.0, pulse_type="uv_laser_eq7", fwhm_ns=5.0, n0_electrons=1e6, back_diffusion_model="ideal"),
        swarm=SwarmConfig(alpha_cm1=0.0, eta_cm1=0.0, ve_cms=2.0e7, DL_e_cm2s=2.0e3, DT_e_cm2s=3.0e3),
        numerics=NumericsConfig(t_end_ns=180.0, cfl=0.40, output_samples=400),
    )
    res_q = run_cpu_simulation(cfg_q)
    q_integrated = float(trapezoid_compat(res_q.I_sato, res_q.time_s))
    q_expected = cfg_q.laser.n0_electrons * E_CHARGE
    q_err = abs(q_integrated - q_expected) / q_expected

    from cpu_version.poisson_cpu import CylindricalPoissonCPU
    from scipy.special import j0, j1, jn_zeros

    j11 = float(jn_zeros(1, 1)[0])
    d_m_p = 0.03
    r_max_m_p = 0.05
    kr = j11 / r_max_m_p
    kz = np.pi / d_m_p
    lam_mms = kr * kr + kz * kz

    mms_orders: Dict[str, float] = {}
    for label_g, refine_z in (("uniform", False), ("z0_refined", True)):
        ep, ez_l, er_l = [], [], []
        for nr_m, nz_m in ((32, 64), (64, 128), (128, 256)):
            m_cfg = MeshConfig(
                gap_d_cm=3.0, r_max_cm=5.0, r_elec_cm=4.0,
                nr=nr_m, nz=nz_m, beta_stretch=2.0, refine_z_around_z0=refine_z,
            )
            g_m = CylindricalGrid(m_cfg, 0.004, z0_m=0.015 if refine_z else None, refine_z=refine_z)
            pois = CylindricalPoissonCPU(g_m, v_app_v=0.0, dst_mode="dst2_cell")
            rr, zz = np.meshgrid(g_m.r_centers, g_m.z_centers, indexing="ij")
            phi_ex = j0(kr * rr) * np.sin(kz * zz)
            rho_mms = EPSILON_0 * lam_mms * phi_ex
            phi_sc = pois.solve_potential_sc(rho_mms)
            er_ex = kr * j1(kr * rr) * np.sin(kz * zz)
            ez_ex = -kz * j0(kr * rr) * np.cos(kz * zz)
            E_rf = np.zeros((nr_m + 1, nz_m), dtype=np.float64)
            E_rf[1:-1, :] = -(phi_sc[1:, :] - phi_sc[:-1, :]) / g_m.dr_centers[:, None]
            E_zf = np.empty((nr_m, nz_m + 1), dtype=np.float64)
            E_zf[:, 1:-1] = -(phi_sc[:, 1:] - phi_sc[:, :-1]) / g_m.dz_centers[None, :]
            E_zf[:, 0] = -2.0 * phi_sc[:, 0] / g_m.dz_arr[0]
            E_zf[:, -1] = 2.0 * phi_sc[:, -1] / g_m.dz_arr[-1]
            er_num = 0.5 * (E_rf[:-1, :] + E_rf[1:, :])
            ez_num = 0.5 * (E_zf[:, :-1] + E_zf[:, 1:])
            ep.append(float(np.max(np.abs(phi_sc - phi_ex))))
            ez_l.append(float(np.max(np.abs(ez_num - ez_ex))))
            er_l.append(float(np.max(np.abs(er_num - er_ex))))
        mms_orders[f"poisson_mms_order_phi_{label_g}"] = float(np.log2(ep[-2] / ep[-1]))
        mms_orders[f"poisson_mms_order_ez_{label_g}"] = float(np.log2(ez_l[-2] / ez_l[-1]))
        mms_orders[f"poisson_mms_order_er_{label_g}"] = float(np.log2(er_l[-2] / er_l[-1]))

    pq = (q_err < 0.005) and all(v >= 1.8 for v in mms_orders.values())
    all_passed = all_passed and pq
    metrics["Charge_Conservation_and_Poisson"] = {
        "passed": pq,
        "charge_conservation_rel_err": q_err,
        **mms_orders,
    }

    report = {
        "all_passed": all_passed,
        "benchmarks": metrics,
        "output_dir": str(out_path.resolve()),
    }
    (out_path / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Summary print
    print("\n=== SIMAV_AXISIMETRICO Literature Verification Summary ===")
    for name, info in metrics.items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"  [{status}] {name}: { {k: round(v, 6) if isinstance(v, float) else v for k, v in info.items() if k != 'passed'} }")
    print(f"Overall: {'ALL PASSED' if all_passed else 'FAILURES DETECTED'} -> {out_path.resolve()}")
    return report
