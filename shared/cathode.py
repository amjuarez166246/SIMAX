"""
355 nm frequency-tripled Nd:YAG UV laser & Al/Al2O3 cathode photoemission models:
  - Radial 1/e^2 Gaussian profile S_r(r) = (8 / (pi D^2)) exp(-8 r^2 / D^2)
    with exact cell-integrated normalization guaranteeing strict N_0 invariance vs D.
  - Temporal profiles: Dirac-delta pulse and Eq. (7) UV laser pulse
    S_t(t) = (4 / (sqrt(pi) T_0)) (t / T_0)^2 exp(-(t / T_0)^2), FWHM = 1.15 T_0,
    strictly normalized so integral_0^inf S_t(t) dt = 1.
  - Initial photoelectron kinetic energy epsilon_0 [eV] and Thomson/Loeb cathode
    back-diffusion escape probability P_esc(epsilon_0, E/N, p, R_c).
  - Conservative Robin boundary flux condition at z = 0:
    Gamma_{e,z}(r, 0+, t) = N_0 S_r(r) S_t(t) P_esc
                            + gamma_i |Gamma_{p,z}(r, 0+, t)|
                            - (1/4) v_th (1 - R_c) n_e(r, 0+, t)
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import erf, i0e

from shared.config import LaserCathodeConfig, SwarmConfig
from shared.constants import kinetic_energy_to_speed, thermal_speed_from_energy
from shared.grid import CylindricalGrid


def transverse_chord_source_2d(
    grid: CylindricalGrid,
    beam_diameter_m: float,
    z0_m: float,
) -> np.ndarray:
    """
    Exact azimuthally averaged 2D cylindrical chord source profile S_rz(r, z) [m^-3]
    for a transverse Gaussian laser beam of 1/e^2 intensity diameter D = 2*w_0 traversing
    the chamber perpendicularly to the z-axis at height z_0 in (0, d):

      S_3D(x, y, z) proportional to exp(-8 * (y^2 + (z - z_0)^2) / D^2)

    Averaging analytically over azimuth theta in [0, 2*pi] (with y = r sin(theta)):
      (1 / 2*pi) int_0^{2*pi} exp(-8 r^2 sin^2(theta) / D^2) dtheta
        = exp(-4 r^2 / D^2) * I_0(4 r^2 / D^2)
        = scipy.special.i0e(4 r^2 / D^2)    (strictly overflow-free for arbitrarily large r/D!)

    Therefore:
      S_rz(r_i, z_j) = C_norm * i0e(4 r_i^2 / D^2) * exp(-8 (z_j - z_0)^2 / D^2)

    where C_norm enforces exact discrete volume normalization:
      sum_{i, j} S_rz(r_i, z_j) * A_i * dz_j == 1.0   to float64 machine precision.
    """
    D = float(beam_diameter_m)
    if D <= 0.0:
        raise ValueError(f"beam_diameter_m must be positive, got {D}")
    inv_D2 = 1.0 / (D * D)

    # Radial chord average via exponentially scaled modified Bessel function I_0: i0e(x) = exp(-x) * I_0(x)
    x_r = 4.0 * (grid.r_centers ** 2) * inv_D2
    radial_chord = i0e(x_r)  # shape (Nr,), strictly in (0, 1], overflow-free

    # Axial Gaussian envelope centered at z_0
    axial_gauss = np.exp(-np.minimum(8.0 * ((grid.z_centers - z0_m) ** 2) * inv_D2, 700.0))  # shape (Nz,)

    raw = np.outer(radial_chord, axial_gauss).astype(np.float64)  # shape (Nr, Nz)
    vol_integral = float(np.sum(raw * grid.cell_volumes))
    if vol_integral <= 1.0e-300:
        # Fallback: place all probability in the cell closest to (r=0, z=z_0)
        j0 = int(np.argmin(np.abs(grid.z_centers - z0_m)))
        out = np.zeros((grid.nr, grid.nz), dtype=np.float64)
        out[0, j0] = 1.0 / grid.cell_volumes[0, j0]
        return out
    return raw / vol_integral


def radial_profile_analytic(r_m: np.ndarray, beam_diameter_m: float) -> np.ndarray:
    """
    Normalized 1/e^2 Gaussian radial laser profile:
      S_r(r) = (8 / (pi D^2)) * exp(-8 r^2 / D^2)   [m^-2]
    satisfying integral_0^inf S_r(r) 2*pi*r dr = 1.
    """
    D = float(beam_diameter_m)
    return (8.0 / (np.pi * D * D)) * np.exp(-8.0 * (r_m ** 2) / (D * D))


def radial_profile_fv_cells(grid: CylindricalGrid, beam_diameter_m: float) -> np.ndarray:
    """
    Exact finite-volume cell-averaged radial distribution S_r_bar[i] [m^-2]:
      S_r_bar[i] = (1 / A_i) * integral_{r_{i-1/2}}^{r_{i+1/2}} S_r(r) 2*pi*r dr
                 = [exp(-8 r_{i-1/2}^2 / D^2) - exp(-8 r_{i+1/2}^2 / D^2)] / A_i

    Normalized over [0, R_max] so sum_i S_r_bar[i] * A_i == 1.0 to machine precision,
    guaranteeing strict invariance of total injected photoelectron count N_0 when D varies.
    """
    if grid.nr == 1:
        # 1D equivalent mode: uniform across single annulus of area A_0
        return np.array([1.0 / grid.cell_areas[0]], dtype=np.float64)

    D = float(beam_diameter_m)
    inv_D2 = 8.0 / (D * D)
    exp_faces = np.exp(-inv_D2 * (grid.r_faces ** 2))
    cell_prob = exp_faces[:-1] - exp_faces[1:]
    total_captured = float(np.sum(cell_prob))
    if total_captured <= 1e-300:
        cell_prob = np.zeros(grid.nr, dtype=np.float64)
        cell_prob[0] = 1.0
    else:
        cell_prob = cell_prob / total_captured
    return (cell_prob / grid.cell_areas).astype(np.float64)


def uv_laser_pulse_eq7(t_s: float | np.ndarray, t0_s: float) -> float | np.ndarray:
    """
    Normalized temporal UV laser pulse from Eq. (7) of de Urquijo et al. (2007):
      S_t(t) = (4 / (sqrt(pi) * T_0)) * (t / T_0)^2 * exp(-(t / T_0)^2)   [s^-1]
    where FWHM = 1.15 * T_0 and integral_0^inf S_t(t) dt = 1.
    """
    if t0_s <= 0.0:
        raise ValueError("t0_s must be positive.")
    pref = 4.0 / (math.sqrt(math.pi) * t0_s)
    if np.ndim(t_s) == 0:
        t = float(t_s)
        if t <= 0.0:
            return 0.0
        u = t / t0_s
        if u > 25.0:
            return 0.0
        return pref * (u * u) * math.exp(-u * u)
    t_arr = np.asarray(t_s, dtype=np.float64)
    u = np.maximum(t_arr, 0.0) / t0_s
    out = np.where(t_arr > 0.0, pref * (u * u) * np.exp(-np.minimum(u * u, 700.0)), 0.0)
    return out


def uv_laser_pulse_cdf(t_s: float, t0_s: float) -> float:
    """
    Exact antiderivative F(t) = integral_0^t S_t(t') dt' for Eq. (7) UV laser pulse:
      F(t) = erf(u) - (2 / sqrt(pi)) * u * exp(-u^2),  u = t / T_0.
    Used for conservative step-averaged flux injection so sum_n S_t_avg * dt == 1 exactly.
    """
    if t_s <= 0.0:
        return 0.0
    u = t_s / t0_s
    if u > 25.0:
        return 1.0
    return float(erf(u) - (2.0 / math.sqrt(math.pi)) * u * math.exp(-u * u))


def uv_laser_step_average(t_start_s: float, t_end_s: float, t0_s: float) -> float:
    """Exact time-averaged laser pulse rate over [t_start_s, t_end_s] [s^-1]."""
    dt = t_end_s - t_start_s
    if dt <= 0.0:
        return float(uv_laser_pulse_eq7(t_start_s, t0_s))
    return (uv_laser_pulse_cdf(t_end_s, t0_s) - uv_laser_pulse_cdf(t_start_s, t0_s)) / dt


def compute_escape_probability(
    laser: LaserCathodeConfig,
    swarm: SwarmConfig,
) -> tuple[float, float, float]:
    """
    Compute Thomson–Loeb cathode back-diffusion escape probability P_esc,
    initial ejection velocity v_inj [m/s], and cathode thermal velocity v_th [m/s].

    Thomson–Loeb back-diffusion theory (Thomson 1928; Theobald 1953; Loeb 1955):
      P_esc = (4 * v_e) / ((1 - R_c) * v_inj + 4 * v_e)
    where v_inj = sqrt(2 * e * epsilon_0 / m_e) is the photoelectron ejection speed
    for 355 nm UV on Al/Al2O3 (default epsilon_0 = 0.30 eV => v_inj ~ 3.25e5 m/s).

    In "ideal" mode (for direct comparison against de Urquijo et al. 2007) and
    "robin" mode (where back-diffusion is modeled directly via the kinetic Robin
    sink at z = 0 rather than a pre-multiplied escape factor), P_esc = 1.0.
    """
    v_inj = kinetic_energy_to_speed(laser.epsilon_0_ev)
    v_th = thermal_speed_from_energy(max(laser.epsilon_0_ev, 0.025))

    if laser.back_diffusion_model in ("ideal", "robin"):
        return 1.0, v_inj, v_th

    ve = max(swarm.ve_ms, 0.0)
    one_minus_rc = max(0.0, 1.0 - laser.surface_reflection_rc)
    denom = one_minus_rc * v_inj + 4.0 * ve
    if denom <= 0.0:
        p_esc = 1.0
    else:
        p_esc = (4.0 * ve) / denom
    return float(np.clip(p_esc, 0.0, 1.0)), v_inj, v_th


def compute_cathode_electron_flux(
    sr_cells: np.ndarray,
    t_s: float,
    laser: LaserCathodeConfig,
    p_esc: float,
    v_th: float,
    ne_z0: np.ndarray,
    gamma_pz_cathode: np.ndarray,
    dt_s: float | None = None,
) -> np.ndarray:
    """
    Evaluate conservative Robin cathode electron flux Gamma_{e,z}(r, 0+, t) [m^-2 s^-1]:
      Gamma_{e,z}(r, 0+, t) = N_{0,cath} * S_r(r) * S_t(t) * P_esc
                            + gamma_i * |Gamma_{p,z}(r, 0+, t)|
                            - (1/4) * v_th * (1 - R_c) * n_e(r, 0+, t)   [if enable_robin_sink]

    Note: N_{0,cath} is automatically 0 in pure `transverse_volume` mode,
    `n0_electrons` in `axial_cathode` mode, and `hybrid_cathode_fraction * n0_volume_pairs`
    in `hybrid_volume_cathode` mode.
    """
    n0_cath = laser.effective_cathode_n0
    if laser.pulse_type == "uv_laser_eq7" and n0_cath > 0.0:
        if dt_s is not None and dt_s > 0.0:
            st = uv_laser_step_average(t_s, t_s + dt_s, laser.t0_s)
        else:
            st = float(uv_laser_pulse_eq7(t_s, laser.t0_s))
        flux = n0_cath * sr_cells * st * p_esc
    else:
        # Dirac-delta pulse is injected at t = 0+ directly into cell j = 0 (or zero in transverse mode)
        flux = np.zeros_like(sr_cells)

    if laser.secondary_emission_gamma_i > 0.0:
        flux = flux + laser.secondary_emission_gamma_i * np.abs(gamma_pz_cathode)

    if laser.back_diffusion_model == "robin":
        sink = 0.25 * v_th * (1.0 - laser.surface_reflection_rc) * np.maximum(ne_z0, 0.0)
        flux = flux - sink

    return flux
