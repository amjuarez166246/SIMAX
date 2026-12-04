"""
External induced displacement current (Ampere–Maxwell / Sato / Shockley–Ramo theorem)
and RC measuring circuit filter for Time-Resolved Pulsed Townsend (TRT) diagnostics.

Maxwell-to-Continuity Derivation:
  From div(J_cond + eps_0 dE/dt) = 0 and integral_0^d E_z(r, z, t) dz = -V_gap(t),
  applying the Shockley–Ramo weighting field E_L = (0, -1/d) across the parallel-plate
  chamber yields Sato's exact induced external current:

    I_Sato(t) = sum_{k in {e, p, nu, ns}} (q_k / d) * (-1) *
                integral_0^d integral_0^{R_elec} Gamma_{k,z}(r, z, t) * 2*pi*r dr dz

  With cathode at z = 0, anode at z = d (V_anode > 0):
    - Electrons & negative ions (q = -e) drift in +z (Gamma_{k,z} > 0) => +e * Gamma_{k,z} / d
    - Positive ions (q = +e) drift in -z (Gamma_{p,z} < 0) => -e * Gamma_{p,z} / d = +e |Gamma_{p,z}| / d

  Using finite-volume cell-face fluxes Gamma_{k,z,i,j+1/2}, the exact trapezoidal/FV
  axial integral captures BOTH drift AND boundary diffusion currents without loss:
    integral_0^d Gamma_{k,z}(r_i, z, t) dz = dz * sum_{j=0}^{Nz-1} 0.5 * (Gamma_{i,j-1/2} + Gamma_{i,j+1/2})

External Measuring Circuit (Capacitive Displacement & Oscilloscope Load):
  C_chamber = eps_0 * pi * R_elec^2 / d
  tau_RC    = R_load * (C_chamber + C_stray)
  tau_RC * dI_meas/dt + I_meas(t) = I_Sato(t),   V_meas(t) = R_load * I_meas(t)
"""

from __future__ import annotations

import numpy as np

from shared.constants import E_CHARGE, EPSILON_0
from shared.config import CircuitConfig
from shared.grid import CylindricalGrid


def chamber_capacitance_f(r_elec_m: float, d_m: float) -> float:
    """Parallel-plate chamber geometric capacitance C_chamber = eps_0 * pi * R_elec^2 / d [F]."""
    return float(EPSILON_0 * np.pi * (r_elec_m ** 2) / d_m)


def rc_time_constant_s(circuit: CircuitConfig, r_elec_m: float, d_m: float) -> tuple[float, float]:
    """Return (tau_RC [s], C_chamber [F])."""
    c_ch = chamber_capacitance_f(r_elec_m, d_m)
    tau_rc = circuit.r_load_ohm * (c_ch + circuit.c_stray_f)
    return float(tau_rc), float(c_ch)


def sato_current_from_face_fluxes(
    gamma_z_faces: np.ndarray,
    grid: CylindricalGrid,
    charge_sign: float,
) -> float:
    """
    Compute exact Sato external current contribution [A] for a single species from
    its axial finite-volume face fluxes Gamma_{k,z} of shape (Nr, Nz + 1).

    charge_sign:
      +1.0 for electrons / negative ions (q = -e, positive current for +z flux)
      -1.0 for positive ions             (q = +e, positive current for -z flux)
    """
    # Cell-averaged axial flux = 0.5 * (left face + right face)
    gamma_cell_avg = 0.5 * (gamma_z_faces[:, :-1] + gamma_z_faces[:, 1:])
    # Integrate radially over collector [0, R_elec] and axially over [0, d] using exact dz_arr[j]
    radial_sum = np.sum(gamma_cell_avg * grid.collector_areas[:, None], axis=0)
    integral_flux = float(np.sum(radial_sum * grid.dz_arr))
    return float(charge_sign * (E_CHARGE / grid.d) * integral_flux)


def apply_rc_circuit_filter(
    time_s: np.ndarray,
    i_sato: np.ndarray,
    tau_rc_s: float,
    r_load_ohm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve tau_RC * dI_meas/dt + I_meas(t) = I_Sato(t) with I_meas(0) = 0
    using an exact piecewise-linear exponential integrator (unconditionally stable
    for arbitrary dt / tau_RC, including stiff tau_RC -> 0).

    Returns (I_meas [A], V_meas [V]).
    """
    n = len(time_s)
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if tau_rc_s <= 1.0e-18:
        i_meas = i_sato.astype(np.float64).copy()
        return i_meas, i_meas * r_load_ohm

    i_meas = np.zeros(n, dtype=np.float64)
    # Initial condition at t = 0: capacitor is uncharged => I_meas(0) = 0 unless t[0] > 0
    i_meas[0] = 0.0
    for k in range(n - 1):
        dt = float(time_s[k + 1] - time_s[k])
        if dt <= 0.0:
            i_meas[k + 1] = i_meas[k]
            continue
        x = dt / tau_rc_s
        s0 = float(i_sato[k])
        s1 = float(i_sato[k + 1])
        if x > 40.0:
            # Exact asymptotic steady limit for dt >> tau_RC
            i_meas[k + 1] = s1 - (s1 - s0) / x
        elif x < 1.0e-6:
            # Taylor-safe trapezoidal update
            e_m = 1.0 - x + 0.5 * x * x
            i_meas[k + 1] = i_meas[k] * e_m + 0.5 * x * (s0 + s1) * (1.0 - 0.5 * x)
        else:
            e_m = float(np.exp(-x))
            # Exact integral for linear ramp s(u) = s0 + (s1 - s0) * (u / dt):
            # I(t+dt) = I(t)*e^{-x} + s1 - s0*e^{-x} - (s1 - s0)*(1 - e^{-x})/x
            i_meas[k + 1] = (
                i_meas[k] * e_m
                + s1
                - s0 * e_m
                - (s1 - s0) * (1.0 - e_m) / x
            )

    v_meas = i_meas * float(r_load_ohm)
    return i_meas, v_meas
