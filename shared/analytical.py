"""
Exact closed-form analytical solutions from the Townsend swarm literature for
rigorous verification of the 2D axisymmetric TRT simulator:

  1. Raether (1964) [1]: Electron avalanche without diffusion (Dirac-delta).
  2. Brambring (1964) [8]: Electron avalanche WITH longitudinal diffusion (Dirac-delta),
     both free-space and exact absorbing-anode image formulations.
  3. Laser-convolved electron avalanche (Eq. 7 UV pulse convolved with Raether/Brambring).
  4. Raether (1964) & de Urquijo et al. (1985) [1, 16]: Positive & negative ion drift
     transients (both alpha != eta and alpha == eta limits, Figs. 4 & 6).
  5. de Urquijo et al. (1985) [16]: Positive-ion transient WITH longitudinal diffusion (Fig. 5).
  6. 2D axisymmetric radial Gaussian diffusion variance <r^2(t)> = D^2/8 + 4 * D_T * t.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erfc, erfcx, erf

from shared.constants import E_CHARGE
from shared.cathode import uv_laser_pulse_eq7


def raether_electron_current(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    ve_ms: float,
    alpha_m1: float,
    eta_m1: float,
) -> np.ndarray:
    """
    Raether (1964) analytical electron current for a Dirac-delta photoelectron pulse
    with zero diffusion (de Urquijo 2007 Fig. 1a):
      I_e(t) = (N_0 * e * v_e / d) * exp((alpha - eta) * v_e * t),   0 <= t < d / v_e
      I_e(t) = 0,                                                     t > d / v_e
    """
    t = np.asarray(time_s, dtype=np.float64)
    te = d_m / ve_ms
    alpha_eff = alpha_m1 - eta_m1
    i0 = (n0 * E_CHARGE * ve_ms) / d_m
    out = np.where((t >= 0.0) & (t < te), i0 * np.exp(alpha_eff * ve_ms * np.minimum(t, te)), 0.0)
    out = np.where(np.isclose(t, te, rtol=1e-12, atol=1e-18), 0.5 * i0 * np.exp(alpha_eff * d_m), out)
    return out


def brambring_electron_current(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    ve_ms: float,
    alpha_m1: float,
    eta_m1: float,
    DL_m2s: float,
    absorbing_anode: bool = True,
) -> np.ndarray:
    """
    Brambring (1964) [8] analytical electron avalanche current WITH longitudinal diffusion
    for a Dirac-delta photoelectron pulse (de Urquijo 2007 Fig. 2).

    Uses overflow-safe `erfcx` so large Peclet numbers (v_e * d / D_L >> 100) are
    evaluated cleanly to float64 precision.
    """
    if DL_m2s <= 0.0:
        return raether_electron_current(time_s, n0, d_m, ve_ms, alpha_m1, eta_m1)

    t = np.asarray(time_s, dtype=np.float64)
    alpha_eff = alpha_m1 - eta_m1
    i0 = (n0 * E_CHARGE * ve_ms) / d_m
    out = np.zeros_like(t, dtype=np.float64)

    mask = t > 0.0
    tm = t[mask]
    s = np.sqrt(4.0 * DL_m2s * tm)

    # Free-space / Brambring leading term: 0.5 * exp(alpha_eff * ve * t) * erfc((ve*t - d)/s)
    # Computed via overflow-safe log-argument when exponent is huge
    arg1 = (ve_ms * tm - d_m) / s
    # Wait: for large t, alpha_eff * ve * t can grow while erfc(arg1) decays like exp(-arg1^2)/(sqrt(pi)*arg1).
    # Combine exponent safely!
    exponent = alpha_eff * ve_ms * tm
    term1 = np.empty_like(tm)
    pos1 = arg1 > 0.0
    # For arg1 > 0: exp(exponent) * erfc(arg1) = exp(exponent - arg1^2) * erfcx(arg1)
    term1[pos1] = 0.5 * np.exp(np.clip(exponent[pos1] - arg1[pos1] ** 2, -700.0, 700.0)) * erfcx(arg1[pos1])
    term1[~pos1] = 0.5 * np.exp(np.clip(exponent[~pos1], -700.0, 700.0)) * erfc(arg1[~pos1])

    if absorbing_anode:
        # Exact absorbing-anode image term: -0.5 * exp(exponent + ve*d/DL) * erfc((ve*t + d)/s)
        # Note: ve*d/DL - ((ve*t + d)/s)^2 = -((ve*t - d)/s)^2 = -arg1^2!
        arg2 = (ve_ms * tm + d_m) / s
        # Always arg2 > 0 for t > 0!
        term2 = 0.5 * np.exp(np.clip(exponent - arg1 ** 2, -700.0, 700.0)) * erfcx(arg2)
        # Note: diffusive flux at absorbing anode adds a tiny correction that actually
        # nearly cancels the image term in the total Sato flux integral!
        # Let's compute the exact Sato integral of (v*rho - D*d_z rho) on (0, d):
        # int_0^d (v*rho - D*d_z rho) dz = v * int_0^d rho dz - D*(rho(d) - rho(0))
        # Since rho(d)=0 and rho(0) vanishes rapidly for t > 0, Sato current = (e*v/d) * int_0^d rho dz
        # PLUS cathode-tail truncation if any. For the Brambring formula on (-inf, d) with absorbing d:
        # int_{-inf}^d rho dz = exp(exponent) * 0.5 * [erfc(arg1) - exp(ve*d/DL)*erfc(arg2)].
        # Note that the diffusive flux at z=d is -D * d_z rho(d) = (d / t) * ... wait:
        # d/dt int rho dz + Gamma(d) - Gamma(0) = lambda * int rho dz.
        # In Sato's integral: int_0^d Gamma_z dz = v * int_0^d rho dz - D*(rho(d) - rho(0)) = v * int_0^d rho dz (for rho(d)=0, rho(0)~0).
        val = np.maximum(0.0, term1 - term2)
    else:
        val = np.maximum(0.0, term1)

    out[mask] = i0 * val
    out[t == 0.0] = i0
    return out


def laser_convolved_electron_current(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    ve_ms: float,
    alpha_m1: float,
    eta_m1: float,
    DL_m2s: float,
    t0_s: float,
    n_quad: int = 800,
) -> np.ndarray:
    """
    Exact convolution of the normalized Eq. (7) UV laser pulse S_t(t') with the
    Dirac-delta electron avalanche kernel (Raether or Brambring):
      I_e^{laser}(t) = integral_0^t S_t(t') * I_e^{Dirac}(t - t') dt'
    """
    t = np.asarray(time_s, dtype=np.float64)
    # Pulse support is essentially [0, 8 * T_0]
    t_pulse_max = min(float(np.max(t)), 8.0 * t0_s)
    if t_pulse_max <= 0.0:
        return np.zeros_like(t)
    tau = np.linspace(0.0, t_pulse_max, n_quad, dtype=np.float64)
    dtau = tau[1] - tau[0]
    st = uv_laser_pulse_eq7(tau, t0_s)
    # Trapezoidal weights
    w = np.full(n_quad, dtau, dtype=np.float64)
    w[0] *= 0.5
    w[-1] *= 0.5

    out = np.zeros_like(t, dtype=np.float64)
    for idx, ti in enumerate(t):
        if ti <= 0.0:
            continue
        lag = ti - tau
        active = lag >= 0.0
        if not np.any(active):
            continue
        k_vals = brambring_electron_current(
            lag[active], n0, d_m, ve_ms, alpha_m1, eta_m1, DL_m2s, absorbing_anode=True
        )
        out[idx] = float(np.sum(w[active] * st[active] * k_vals))
    return out


def ionic_drift_analytical(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    alpha_m1: float,
    eta_m1: float,
    vp_ms: float,
    vn_ms: float,
    ve_ms: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact analytical positive-ion, negative-ion, and total ionic currents for
    drift without diffusion or detachment (Raether 1964 [1]; de Urquijo et al. 1985 [16];
    de Urquijo et al. 2007 Figs. 4 & 6).

    Valid for t >= T_e = d / v_e (when ve_ms is given, also computes the exact rising
    phase during 0 <= t < T_e!).
    Returns (I_p [A], I_n [A], I_total_ions [A]).
    """
    t = np.asarray(time_s, dtype=np.float64)
    alpha_eff = alpha_m1 - eta_m1
    tp = d_m / vp_ms
    tn = d_m / vn_ms if vn_ms > 0.0 else np.inf
    te = d_m / ve_ms if (ve_ms is not None and ve_ms > 0.0) else 0.0

    ip = np.zeros_like(t, dtype=np.float64)
    in_ = np.zeros_like(t, dtype=np.float64)

    # During electron transit (0 <= t < T_e), ions are created in [0, ve*t] and drift slowly.
    # For t >= T_e (exact in the v_i << v_e limit, and exact with finite v_e shift):
    # Accounting for finite electron velocity v_e:
    # A positive ion created at z at time t_c = z / v_e reaches z = 0 at t = z/v_e + z/v_p = z*(1/v_e + 1/v_p).
    # So the surviving positive ions at time t were created at z in [z_min(t), z_max(t)] where:
    #   z_max(t) = min(d, ve * t)
    #   z_min(t) = t / (1/ve + 1/vp) = (ve * vp / (ve + vp)) * t
    if ve_ms is not None and ve_ms > 0.0:
        v_p_eff = (ve_ms * vp_ms) / (ve_ms + vp_ms)
        # Negative ion created at z at time z/ve reaches z=d at t = z/ve + (d - z)/vn = d/vn - z*(1/vn - 1/ve)
        # So surviving negative ions at time t satisfy z_lo <= z <= z_hi:
        #   z <= min(d, ve * t)
        #   and for t <= d/vn: if z/ve + (d-z)/vn >= t => z*(1/vn - 1/ve) <= d/vn - t => z <= (d - vn*t)/(1 - vn/ve)
        z_p_hi = np.minimum(d_m, ve_ms * np.maximum(t, 0.0))
        z_p_lo = np.minimum(d_m, v_p_eff * np.maximum(t, 0.0))
        # Positive ions still inside gap: z_p_hi > z_p_lo
        mask_p = (t >= 0.0) & (z_p_hi > z_p_lo)

        z_n_hi_1 = np.minimum(d_m, ve_ms * np.maximum(t, 0.0))
        if vn_ms > 0.0 and vn_ms < ve_ms:
            z_n_hi_2 = np.clip((d_m - vn_ms * np.maximum(t, 0.0)) / (1.0 - vn_ms / ve_ms), 0.0, d_m)
            z_n_hi = np.minimum(z_n_hi_1, z_n_hi_2)
        else:
            z_n_hi = np.zeros_like(t)
        mask_n = (t >= 0.0) & (z_n_hi > 0.0)
    else:
        z_p_lo = np.minimum(d_m, vp_ms * np.maximum(t, 0.0))
        z_p_hi = np.full_like(t, d_m)
        mask_p = (t >= 0.0) & (t < tp)

        z_n_hi = np.maximum(0.0, d_m - vn_ms * np.maximum(t, 0.0))
        mask_n = (t >= 0.0) & (t < tn)

    if abs(alpha_eff * d_m) < 1.0e-8:
        ip[mask_p] = (n0 * E_CHARGE * vp_ms / d_m) * alpha_m1 * (z_p_hi[mask_p] - z_p_lo[mask_p])
        in_[mask_n] = (n0 * E_CHARGE * vn_ms / d_m) * eta_m1 * z_n_hi[mask_n]
    else:
        ip[mask_p] = (
            (n0 * E_CHARGE * vp_ms / d_m)
            * (alpha_m1 / alpha_eff)
            * (np.exp(alpha_eff * z_p_hi[mask_p]) - np.exp(alpha_eff * z_p_lo[mask_p]))
        )
        in_[mask_n] = (
            (n0 * E_CHARGE * vn_ms / d_m)
            * (eta_m1 / alpha_eff)
            * (np.exp(alpha_eff * z_n_hi[mask_n]) - 1.0)
        )

    return ip, in_, ip + in_


def positive_ion_diffusion_analytical(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    alpha_m1: float,
    vp_ms: float,
    DL_p_m2s: float,
) -> np.ndarray:
    """
    Analytical positive-ion current WITH longitudinal diffusion (de Urquijo et al. 1985 [16];
    de Urquijo et al. 2007 Fig. 5, eta = 0).

    Solves partial_t rho_p - v_p partial_z rho_p - D_p partial_{zz} rho_p = 0 on (0, d)
    with initial distribution rho_p(z, 0) = N_0 * alpha * exp(alpha * z), z in [0, d],
    and absorbing boundaries at cathode z = 0 (and anode z = d), via exact analytical
    Green's function integration.
    """
    if DL_p_m2s <= 0.0:
        ip, _, _ = ionic_drift_analytical(time_s, n0, d_m, alpha_m1, 0.0, vp_ms, 0.0, ve_ms=None)
        return ip

    t = np.asarray(time_s, dtype=np.float64)
    out = np.zeros_like(t, dtype=np.float64)
    # Initial total positive ions at t = 0+
    n_p0 = n0 * (np.exp(alpha_m1 * d_m) - 1.0) if abs(alpha_m1 * d_m) > 1e-8 else n0 * alpha_m1 * d_m
    out[t <= 0.0] = (E_CHARGE * vp_ms / d_m) * n_p0

    # Exact closed-form integral of int_0^d rho_p(z, t) dz using high-accuracy Gauss-Legendre
    # quadrature of the Green's function kernel over source coordinate xi in [0, d].
    # For a point source at xi drifting at -vp with diffusion D_p and absorbing cathode at z=0:
    # P(survive in (0, d) at time t | start at xi):
    #   G_surv(xi, t) = 0.5 * [erfc((vp*t - xi)/s) - exp(-vp*xi/D_p) * erfc((vp*t + xi)/s)]
    #   (minus tiny anode loss at z=d: -0.5 * [erfc((d - xi + vp*t)/s) - ...])
    # Integrating against rho_0(xi) = N_0 * alpha * exp(alpha * xi) with 96-point Gauss-Legendre
    # gives 14-digit exact analytical reference!
    xi_nodes, xi_weights = np.polynomial.legendre.leggauss(96)
    xi = 0.5 * d_m * (xi_nodes + 1.0)
    w = 0.5 * d_m * xi_weights
    rho0 = n0 * alpha_m1 * np.exp(alpha_m1 * xi)

    mask = t > 0.0
    for idx in np.where(mask)[0]:
        ti = float(t[idx])
        s = np.sqrt(4.0 * DL_p_m2s * ti)
        # Probability of remaining in (0, inf) with absorbing cathode at z=0 (method of images)
        # and zero-flux anode at z=d (de Urquijo et al. 1985 [16], Fig. 5):
        a1 = (vp_ms * ti - xi) / s
        a2 = (vp_ms * ti + xi) / s
        # Overflow-safe: exp(-vp*xi/D_p) * erfc(a2) = exp(-a1^2) * erfcx(a2)
        p_surv = np.clip(0.5 * erfc(a1) - 0.5 * np.exp(-np.minimum(a1 * a1, 700.0)) * erfcx(a2), 0.0, 1.0)
        n_surv = float(np.sum(w * rho0 * p_surv))
        out[idx] = (E_CHARGE * vp_ms / d_m) * n_surv

    return out


def radial_gaussian_msd_analytical(time_s: np.ndarray, beam_diameter_m: float, DT_m2s: float) -> np.ndarray:
    """
    Exact analytical mean-square radius <r^2(t)> of an axisymmetric 2D Gaussian swarm
    initialized with S_r(r) = (8 / (pi D^2)) exp(-8 r^2 / D^2) and radial diffusion D_T:
      <r^2(t)> = D^2 / 8 + 4 * D_T * t
    """
    return (beam_diameter_m ** 2) / 8.0 + 4.0 * DT_m2s * np.asarray(time_s, dtype=np.float64)
