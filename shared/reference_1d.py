"""
Independent 1D verification reference oracles (Audit E3, M6, M8):

1. `run_1d_drift_reference`: Independent 1D drift-only (D = 0) 4-species TRT MUSCL-van Leer +
   SSPRK2 finite-volume oracle (ported verbatim from verification_results/audit_2026-12-04/
   independent_reference_1d.py) for Figs. 4, 6, 7, 8, and 9(b).
2. `run_1d_flux_coupled_electron_reference`: Converged 1D Crank-Nicolson finite-volume oracle
   for the conservative flux-coupled electron equation:
     dn_e/dt = -dGamma_e/dz + (alpha - eta) * Gamma_e,   Gamma_e = v_e n_e - D_L dn_e/dz
   with absorbing anode at z = d, supporting both Dirac-delta and Eq. (7) UV laser pulses.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy.linalg import solve_banded

from shared.constants import E_CHARGE
from shared.cathode import uv_laser_step_average
from shared.analytical import raether_electron_current, laser_convolved_electron_current


@njit(cache=True)
def _vl(a: float, b: float) -> float:
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@njit(cache=True)
def _adv_pos(n: np.ndarray, v: float, dz: float, out: np.ndarray, F: np.ndarray) -> None:
    N = n.shape[0]
    F[0] = 0.0
    for j in range(N):
        lm = n[j - 1] if j > 0 else 0.0
        rp = n[j + 1] if j < N - 1 else n[j]
        F[j + 1] = v * (n[j] + 0.5 * _vl(n[j] - lm, rp - n[j]))
    for j in range(N):
        out[j] = -(F[j + 1] - F[j]) / dz


@njit(cache=True)
def _adv_neg(n: np.ndarray, v: float, dz: float, out: np.ndarray, F: np.ndarray) -> None:
    N = n.shape[0]
    F[N] = 0.0
    for j in range(N):
        rp = n[j + 1] if j < N - 1 else 0.0
        lm = n[j - 1] if j > 0 else n[j]
        F[j] = v * (n[j] - 0.5 * _vl(rp - n[j], n[j] - lm))
    for j in range(N):
        out[j] = -(F[j] - F[j + 1]) / dz


@njit(cache=True)
def run_1d_drift_reference(
    N: int,
    d: float,
    ve: float,
    vn: float,
    vp: float,
    al: float,
    et: float,
    de: float,
    sg: float,
    t_end: float,
    n_out: int,
    cfl: float = 0.5,
):
    """
    Independent 1D drift-only (D = 0) 4-species TRT oracle (Dirac release, per electron).
    Returns (time_s [n_out], I_matrix [n_out, 4] for [Ie, Inu, Ins, Ip] per released electron).
    Multiply I_matrix by N_0 for total current in Amperes.
    """
    dz = d / N
    ne = np.zeros(N)
    nu = np.zeros(N)
    ns = np.zeros(N)
    npp = np.zeros(N)
    ne[0] = 1.0 / dz
    dt0 = cfl / max(ve / dz, (al + et) * ve, (de + sg) * vn, 1.0e-30)
    tout = np.linspace(0.0, t_end, n_out)
    I = np.zeros((n_out, 4))
    a1 = np.zeros(N)
    a2 = np.zeros(N)
    a3 = np.zeros(N)
    a4 = np.zeros(N)
    F = np.zeros(N + 1)
    ne1 = np.zeros(N)
    nu1 = np.zeros(N)
    ns1 = np.zeros(N)
    np1 = np.zeros(N)
    t = 0.0
    k = 0
    while k < n_out:
        if t >= tout[k] - 1.0e-18:
            I[k, 0] = E_CHARGE * ve / d * ne.sum() * dz
            I[k, 1] = E_CHARGE * vn / d * nu.sum() * dz
            I[k, 2] = E_CHARGE * vn / d * ns.sum() * dz
            I[k, 3] = E_CHARGE * vp / d * npp.sum() * dz
            k += 1
            continue
        dt = min(dt0, tout[k] - t)
        _adv_pos(ne, ve, dz, a1, F)
        _adv_pos(nu, vn, dz, a2, F)
        _adv_pos(ns, vn, dz, a3, F)
        _adv_neg(npp, vp, dz, a4, F)
        for j in range(N):
            ge = ve * ne[j]
            gn = vn * nu[j]
            ne1[j] = ne[j] + dt * (a1[j] + (al - et) * ge + de * gn)
            nu1[j] = nu[j] + dt * (a2[j] + et * ge - (de + sg) * gn)
            ns1[j] = ns[j] + dt * (a3[j] + sg * gn)
            np1[j] = npp[j] + dt * (a4[j] + al * ge)
        _adv_pos(ne1, ve, dz, a1, F)
        _adv_pos(nu1, vn, dz, a2, F)
        _adv_pos(ns1, vn, dz, a3, F)
        _adv_neg(np1, vp, dz, a4, F)
        for j in range(N):
            ge = ve * ne1[j]
            gn = vn * nu1[j]
            ne[j] = 0.5 * (ne[j] + ne1[j] + dt * (a1[j] + (al - et) * ge + de * gn))
            nu[j] = 0.5 * (nu[j] + nu1[j] + dt * (a2[j] + et * ge - (de + sg) * gn))
            ns[j] = 0.5 * (ns[j] + ns1[j] + dt * (a3[j] + sg * gn))
            npp[j] = 0.5 * (npp[j] + np1[j] + dt * (a4[j] + al * ge))
        t += dt
    return tout, I


def _bernoulli(x: float) -> float:
    ax = abs(x)
    if ax < 1.0e-4:
        x2 = x * x
        return 1.0 - 0.5 * x + x2 / 12.0 - (x2 * x2) / 720.0
    if x > 500.0:
        return 0.0
    if x < -500.0:
        return -x
    return x / math.expm1(x)


def run_1d_flux_coupled_electron_reference(
    time_s: np.ndarray,
    n0: float,
    d_m: float,
    ve_ms: float,
    alpha_m1: float,
    eta_m1: float,
    DL_m2s: float,
    pulse_type: str = "dirac_delta",
    t0_s: float | None = None,
    n_cells: int = 1000,
    n_steps: int = 800,
) -> np.ndarray:
    """
    Converged 1D Crank-Nicolson finite-volume reference for the conservative flux-coupled
    electron equation (Eqs. 1-4 / 8 of de Urquijo et al. 2007):
      dn_e/dt = -dGamma_e/dz + (alpha - eta) * Gamma_e,   Gamma_e = v_e n_e - D_L dn_e/dz
    with absorbing anode at z = d and prescribed cathode flux at z = 0.
    """
    t_req = np.asarray(time_s, dtype=np.float64)
    if t_req.size == 0:
        return np.zeros_like(t_req, dtype=np.float64)

    if DL_m2s <= 0.0:
        if pulse_type == "uv_laser_eq7":
            if t0_s is None or t0_s <= 0.0:
                raise ValueError("t0_s must be positive for uv_laser_eq7.")
            return laser_convolved_electron_current(
                t_req, n0, d_m, ve_ms, alpha_m1, eta_m1, 0.0, t0_s
            )
        return raether_electron_current(t_req, n0, d_m, ve_ms, alpha_m1, eta_m1)

    t_max = float(np.max(t_req))
    # Ensure cell Peclet number Pe = v_e * dz / D_L <= 1.0 so the centered 2nd-order
    # finite-volume flux is strictly monotone and has zero 1st-order upwind diffusion.
    n_pe = int(math.ceil(ve_ms * d_m / max(DL_m2s, 1.0e-30)))
    N = max(int(n_cells), n_pe)
    dz = d_m / N
    alpha_eff = alpha_m1 - eta_m1

    # Centered 2nd-order face flux coefficients for velocity +v_e and diffusivity D_L:
    #   Gamma_j = f_m * n_{j-1} - f_p * n_j,  j = 1 .. N-1
    # With Pe = ve*dz/DL <= 1.0, both f_m > 0 and f_p > 0 (exact M-matrix, O(dz^2) accuracy).
    f_m = 0.5 * ve_ms + DL_m2s / dz
    f_p = -0.5 * ve_ms + DL_m2s / dz
    f_an = ve_ms + 2.0 * DL_m2s / dz

    # Cell equation: dn_j/dt = c_in * Gamma_j + c_out * Gamma_{j+1}
    # where c_in = +1/dz + 0.5*alpha_eff, c_out = -1/dz + 0.5*alpha_eff
    c_in = (1.0 / dz) + 0.5 * alpha_eff
    c_out = (-1.0 / dz) + 0.5 * alpha_eff

    sub = np.full(N - 1, c_in * f_m, dtype=np.float64)
    sup = np.full(N - 1, -c_out * f_p, dtype=np.float64)
    diag = np.full(N, c_out * f_m - c_in * f_p, dtype=np.float64)
    diag[0] = c_out * f_m  # Gamma_0 is prescribed (0 for Dirac, N0*S_t(t) for laser)
    diag[-1] = c_out * f_an - c_in * f_p

    M = max(int(n_steps), 400)
    t_grid = np.linspace(0.0, t_max, M + 1, dtype=np.float64)
    dt = t_max / M
    half_dt = 0.5 * dt

    ab = np.zeros((3, N), dtype=np.float64)
    ab[0, 1:] = -half_dt * sup
    ab[1, :] = 1.0 - half_dt * diag
    ab[2, :-1] = -half_dt * sub

    n_state = np.zeros(N, dtype=np.float64)
    if pulse_type == "dirac_delta":
        n_state[0] = n0 / dz

    def _sato_e(n_arr: np.ndarray, g0: float) -> float:
        g_int = f_m * n_arr[:-1] - f_p * n_arr[1:]
        gn = f_an * n_arr[-1]
        return float((E_CHARGE * dz / d_m) * (0.5 * g0 + float(np.sum(g_int)) + 0.5 * gn))

    i_grid = np.empty(M + 1, dtype=np.float64)
    i_grid[0] = _sato_e(n_state, 0.0)

    for k in range(M):
        t_a = float(t_grid[k])
        t_b = float(t_grid[k + 1])
        if pulse_type == "uv_laser_eq7":
            g0_avg = n0 * uv_laser_step_average(t_a, t_b, float(t0_s))
        else:
            g0_avg = 0.0

        rhs = (1.0 + half_dt * diag) * n_state
        rhs[1:] += (half_dt * sub) * n_state[:-1]
        rhs[:-1] += (half_dt * sup) * n_state[1:]
        if g0_avg != 0.0:
            rhs[0] += dt * c_in * g0_avg

        n_state = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=True)
        i_grid[k + 1] = _sato_e(n_state, g0_avg)

    out = np.interp(np.maximum(t_req, 0.0), t_grid, i_grid)
    out = np.where(t_req < 0.0, 0.0, out)
    return out
