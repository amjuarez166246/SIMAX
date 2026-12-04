"""
High-performance Numba (@njit(parallel=True)) float64 finite-volume kernels for the
2D axisymmetric Time-Resolved Pulsed Townsend (TRT) coupled 4-species continuity system.

Features:
  - Strict float64 precision across all spatial fluxes and Sato current integrals.
  - Selectable 2nd-order positivity-preserving flux schemes:
      0 = sg_muscl           (Hybrid: MUSCL-Koren at high Pe / D->0, Scharfetter-Gummel at low Pe)
      1 = muscl_koren        (2nd/3rd-order TVD MUSCL with Koren flux limiter + central diffusion)
      2 = muscl_vanleer      (2nd-order TVD MUSCL with van Leer limiter + central diffusion)
      3 = scharfetter_gummel (Exponentially-fitted Scharfetter-Gummel drift-diffusion)
  - Full anisotropic diffusion tensor:
      D_k = D_{T,k} I + (D_{L,k} - D_{T,k}) (E outer E) / |E|^2
    reducing identically to diag(D_{T,k}, D_{L,k}) when E_r == 0.
  - Toggleable reaction formulations:
      0 = flux_coupled_2007  (Eqs. 1–4 of de Urquijo et al. 2007)
      1 = standard_drift     (Classical drift-reaction source terms)
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


@njit(inline="always")
def _bernoulli(x: float) -> float:
    """Overflow-safe Bernoulli function B(x) = x / (exp(x) - 1) in float64."""
    ax = abs(x)
    if ax < 1.0e-4:
        x2 = x * x
        return 1.0 - 0.5 * x + x2 / 12.0 - (x2 * x2) / 720.0
    if x > 500.0:
        return 0.0
    if x < -500.0:
        return -x
    return x / math.expm1(x)


@njit(inline="always")
def _koren_limiter(r: float) -> float:
    """Koren 3rd-order-accurate TVD flux limiter."""
    if r <= 0.0:
        return 0.0
    v = (1.0 + 2.0 * r) / 3.0
    a = 2.0 * r
    if a < v:
        v = a
    if 2.0 < v:
        v = 2.0
    return v


@njit(inline="always")
def _vanleer_limiter(r: float) -> float:
    """van Leer 2nd-order symmetric TVD flux limiter."""
    if r <= 0.0:
        return 0.0
    return (2.0 * r) / (1.0 + r)


@njit(inline="always")
def _muscl_face_value(
    n_mm: float,
    n_m: float,
    n_p: float,
    n_pp: float,
    vel: float,
    limiter_id: int,
) -> float:
    """Reconstruct upwind-biased TVD face state using Koren (0/1) or van Leer (2) limiter."""
    if vel >= 0.0:
        denom = n_p - n_m
        if abs(denom) < 1.0e-300:
            return n_m
        r = (n_m - n_mm) / denom
        phi = _vanleer_limiter(r) if limiter_id == 2 else _koren_limiter(r)
        val = n_m + 0.5 * phi * denom
        return val if val > 0.0 else 0.0
    else:
        denom = n_m - n_p
        if abs(denom) < 1.0e-300:
            return n_p
        r = (n_p - n_pp) / denom
        phi = _vanleer_limiter(r) if limiter_id == 2 else _koren_limiter(r)
        val = n_p + 0.5 * phi * denom
        return val if val > 0.0 else 0.0


@njit(inline="always")
def _face_flux_1d(
    n_mm: float,
    n_m: float,
    n_p: float,
    n_pp: float,
    vel: float,
    diff: float,
    ds: float,
    scheme_id: int,
) -> float:
    """Compute conservative 1D drift-diffusion face flux Gamma = v * n - D * dn/ds."""
    if scheme_id == 3:
        # Pure Scharfetter-Gummel exponential fitting
        if diff <= 1.0e-30:
            return vel * n_m if vel >= 0.0 else vel * n_p
        pe = vel * ds / diff
        return (diff / ds) * (_bernoulli(-pe) * n_m - _bernoulli(pe) * n_p)

    if scheme_id == 0:
        # Adaptive SG-MUSCL hybrid: SG at low Peclet (<= 2), MUSCL-Koren + central diff at high Pe / D->0
        if diff > 1.0e-30:
            pe_abs = abs(vel) * ds / diff
            if pe_abs <= 2.0:
                pe = vel * ds / diff
                return (diff / ds) * (_bernoulli(-pe) * n_m - _bernoulli(pe) * n_p)
        n_face = _muscl_face_value(n_mm, n_m, n_p, n_pp, vel, 1)
        return vel * n_face - diff * (n_p - n_m) / ds

    # MUSCL-Koren (1) or MUSCL-van Leer (2) + centered diffusion
    n_face = _muscl_face_value(n_mm, n_m, n_p, n_pp, vel, scheme_id)
    return vel * n_face - diff * (n_p - n_m) / ds


@njit(parallel=True, cache=True)
def compute_species_fluxes_2d(
    n: np.ndarray,
    vz_face: np.ndarray,
    vr_face: np.ndarray,
    Dzz_face: np.ndarray,
    Drr_face: np.ndarray,
    Drz_zface: np.ndarray,
    Drz_rface: np.ndarray,
    dz_arr: np.ndarray,
    dz_centers: np.ndarray,
    dr: np.ndarray,
    dr_centers: np.ndarray,
    cathode_bc_type: int,
    cathode_flux_in: np.ndarray,
    anode_bc_type: int,
    outer_r_absorbing: int,
    scheme_id: int,
    has_cross_diff: int,
    gamma_z: np.ndarray,
    gamma_r: np.ndarray,
) -> None:
    """
    Compute exact finite-volume axial face fluxes gamma_z[Nr, Nz+1] and radial face fluxes
    gamma_r[Nr+1, Nz] for a single charge-carrier species on general stretched (r, z) meshes.

    cathode_bc_type:
      0 = prescribed flux cathode_flux_in[i] (electrons)
      1 = zero flux (negative ions at cathode)
      2 = absorbing outflow (positive ions at cathode, v_z <= 0)
    anode_bc_type:
      0 = absorbing outflow (electrons & negative ions at anode, v_z >= 0)
      1 = zero-flux repelling anode (positive ions at anode)
    """
    nr, nz = n.shape
    dz0 = dz_arr[0]
    dzn = dz_arr[nz - 1]

    # 1. Axial fluxes gamma_z[i, j] for j = 0 .. nz
    for i in prange(nr):
        # Cathode face j = 0
        if cathode_bc_type == 0:
            gamma_z[i, 0] = cathode_flux_in[i]
        elif cathode_bc_type == 1:
            gamma_z[i, 0] = 0.0
        else:
            # Positive ion absorbing cathode (z = 0, outward is -z)
            v0 = vz_face[i, 0]
            d0 = Dzz_face[i, 0]
            adv0 = v0 * n[i, 0] if v0 < 0.0 else 0.0
            diff0 = -2.0 * d0 * n[i, 0] / dz0 if d0 > 1.0e-30 else 0.0
            gamma_z[i, 0] = adv0 + diff0

        # Anode face j = nz
        vn = vz_face[i, nz]
        dn = Dzz_face[i, nz]
        if anode_bc_type == 0:
            # Absorbing collector at z = d (outward is +z) for electrons & negative ions
            adv_n = vn * n[i, nz - 1] if vn > 0.0 else 0.0
            diff_n = 2.0 * dn * n[i, nz - 1] / dzn if dn > 1.0e-30 else 0.0
            gamma_z[i, nz] = adv_n + diff_n
        else:
            # Positive ions at anode (z = d): electrostatically repelled (zero-flux boundary)
            gamma_z[i, nz] = 0.0

        # Interior axial faces j = 1 .. nz - 1
        for j in range(1, nz):
            n_m = n[i, j - 1]
            n_p = n[i, j]
            n_mm = n[i, j - 2] if j >= 2 else n_m
            n_pp = n[i, j + 1] if j <= nz - 2 else n_p
            dzc = dz_centers[j - 1]
            flx = _face_flux_1d(
                n_mm, n_m, n_p, n_pp,
                vz_face[i, j], Dzz_face[i, j], dzc, scheme_id
            )
            if has_cross_diff != 0 and nr > 1:
                drz = Drz_zface[i, j]
                if drz != 0.0:
                    if i == 0:
                        dn_dr = 0.0
                    elif i == nr - 1:
                        n_c = 0.5 * (n[i, j - 1] + n[i, j])
                        n_l = 0.5 * (n[i - 1, j - 1] + n[i - 1, j])
                        dn_dr = (n_c - n_l) / dr_centers[i - 1]
                    else:
                        n_hi = 0.5 * (n[i + 1, j - 1] + n[i + 1, j])
                        n_lo = 0.5 * (n[i - 1, j - 1] + n[i - 1, j])
                        dn_dr = (n_hi - n_lo) / (dr_centers[i - 1] + dr_centers[i])
                    flx -= drz * dn_dr
            gamma_z[i, j] = flx

    # 2. Radial fluxes gamma_r[i, j] for i = 0 .. nr
    for j in prange(nz):
        # Symmetry axis r = 0: exact zero-flux
        gamma_r[0, j] = 0.0
        # Outer radial boundary r = R_max
        if outer_r_absorbing != 0 and nr > 1:
            vr_out = vr_face[nr, j]
            drr_out = Drr_face[nr, j]
            adv_r = vr_out * n[nr - 1, j] if vr_out > 0.0 else 0.0
            diff_r = 2.0 * drr_out * n[nr - 1, j] / dr[nr - 1] if drr_out > 1.0e-30 else 0.0
            gamma_r[nr, j] = adv_r + diff_r
        else:
            gamma_r[nr, j] = 0.0

        # Interior radial faces i = 1 .. nr - 1
        for i in range(1, nr):
            n_m = n[i - 1, j]
            n_p = n[i, j]
            n_mm = n[i - 2, j] if i >= 2 else n_m
            n_pp = n[i + 1, j] if i <= nr - 2 else n_p
            drc = dr_centers[i - 1]
            flx = _face_flux_1d(
                n_mm, n_m, n_p, n_pp,
                vr_face[i, j], Drr_face[i, j], drc, scheme_id
            )
            if has_cross_diff != 0 and nz > 1:
                drz = Drz_rface[i, j]
                if drz != 0.0:
                    if j == 0:
                        n_hi = 0.5 * (n[i - 1, 1] + n[i, 1])
                        n_c = 0.5 * (n[i - 1, 0] + n[i, 0])
                        dn_dz = (n_hi - n_c) / dz_centers[0]
                    elif j == nz - 1:
                        n_c = 0.5 * (n[i - 1, nz - 1] + n[i, nz - 1])
                        n_lo = 0.5 * (n[i - 1, nz - 2] + n[i, nz - 2])
                        dn_dz = (n_c - n_lo) / dz_centers[nz - 2]
                    else:
                        n_hi = 0.5 * (n[i - 1, j + 1] + n[i, j + 1])
                        n_lo = 0.5 * (n[i - 1, j - 1] + n[i, j - 1])
                        dn_dz = (n_hi - n_lo) / (dz_centers[j - 1] + dz_centers[j])
                    flx -= drz * dn_dz
            gamma_r[i, j] = flx


@njit(parallel=True, cache=True)
def compute_flux_divergence_2d(
    gamma_z: np.ndarray,
    gamma_r: np.ndarray,
    r_faces: np.ndarray,
    r_centers: np.ndarray,
    dr: np.ndarray,
    dz_arr: np.ndarray,
    div_out: np.ndarray,
) -> None:
    """
    Conservative cylindrical finite-volume flux divergence on stretched (r, z) mesh:
      (div Gamma)_{i,j} = [r_{i+1/2} Gamma_r[i+1,j] - r_{i-1/2} Gamma_r[i,j]] / (r_i * dr_i)
                        + [Gamma_z[i,j+1] - Gamma_z[i,j]] / dz_j
    """
    nr, nz = div_out.shape
    for i in prange(nr):
        inv_r_dr = 1.0 / (r_centers[i] * dr[i])
        r_lo = r_faces[i]
        r_hi = r_faces[i + 1]
        for j in range(nz):
            div_r = (r_hi * gamma_r[i + 1, j] - r_lo * gamma_r[i, j]) * inv_r_dr
            div_z = (gamma_z[i, j + 1] - gamma_z[i, j]) / dz_arr[j]
            div_out[i, j] = div_r + div_z


@njit(parallel=True, cache=True)
def compute_reactions_2d(
    ne: np.ndarray,
    nnu: np.ndarray,
    gamma_ez: np.ndarray,
    gamma_er: np.ndarray,
    gamma_nuz: np.ndarray,
    gamma_nur: np.ndarray,
    ve_mag_cell: np.ndarray,
    vnu_mag_cell: np.ndarray,
    ehat_r_cell: np.ndarray,
    ehat_z_cell: np.ndarray,
    alpha_cell: np.ndarray,
    eta_cell: np.ndarray,
    delta_cell: np.ndarray,
    sigma_cell: np.ndarray,
    reaction_mode: int,
    se_out: np.ndarray,
    snu_out: np.ndarray,
    sns_out: np.ndarray,
    sp_out: np.ndarray,
) -> None:
    """
    Compute coupled 4-species Townsend reaction source terms [m^-3 s^-1]:
      reaction_mode == 0 (flux_coupled_2007, Eqs. 1-4 of de Urquijo et al. 2007):
        Uses local drift-aligned flux Gamma_{k,||} = Gamma_k . (-E_hat)
        (reduces exactly to v_k n_k - D_{L,k} dn_k/dz when E_r = 0, E_z < 0).
      reaction_mode == 1 (standard_drift):
        Uses |v_k| * n_k.
    """
    nr, nz = ne.shape
    for i in prange(nr):
        for j in range(nz):
            al = alpha_cell[i, j]
            et = eta_cell[i, j]
            dl = delta_cell[i, j]
            sg = sigma_cell[i, j]

            if reaction_mode == 0:
                # Project cell-averaged face flux onto drift direction (-E_hat)
                gez = 0.5 * (gamma_ez[i, j] + gamma_ez[i, j + 1])
                ger = 0.5 * (gamma_er[i, j] + gamma_er[i + 1, j])
                gnz = 0.5 * (gamma_nuz[i, j] + gamma_nuz[i, j + 1])
                gnr = 0.5 * (gamma_nur[i, j] + gamma_nur[i + 1, j])
                ex = -ehat_r_cell[i, j]
                ez = -ehat_z_cell[i, j]
                rate_e = ger * ex + gez * ez
                rate_nu = gnr * ex + gnz * ez
                # Positivity safeguard only if negative diffusive back-flux occurs at steep boundary
                if rate_e < 0.0 and ne[i, j] <= 0.0:
                    rate_e = 0.0
                if rate_nu < 0.0 and nnu[i, j] <= 0.0:
                    rate_nu = 0.0
            else:
                rate_e = ve_mag_cell[i, j] * ne[i, j]
                rate_nu = vnu_mag_cell[i, j] * nnu[i, j]

            se_out[i, j] = (al - et) * rate_e + dl * rate_nu
            snu_out[i, j] = et * rate_e - (dl + sg) * rate_nu
            sns_out[i, j] = sg * rate_nu
            sp_out[i, j] = al * rate_e


@njit(parallel=True, cache=True)
def build_anisotropic_tensor_faces(
    E_r_face: np.ndarray,
    E_z_face: np.ndarray,
    DL_cell: np.ndarray,
    DT_cell: np.ndarray,
    Dzz_face: np.ndarray,
    Drr_face: np.ndarray,
    Drz_zface: np.ndarray,
    Drz_rface: np.ndarray,
) -> None:
    """
    Build face-centered anisotropic diffusion tensor components:
      D = D_T I + (D_L - D_T) (E outer E) / |E|^2
    """
    nr, nz = DL_cell.shape

    # Axial faces (Nr, Nz + 1)
    for i in prange(nr):
        for j in range(nz + 1):
            if j == 0:
                j0 = 0
                j1 = 0
            elif j == nz:
                j0 = nz - 1
                j1 = nz - 1
            else:
                j0 = j - 1
                j1 = j
            dl = 0.5 * (DL_cell[i, j0] + DL_cell[i, j1])
            dt = 0.5 * (DT_cell[i, j0] + DT_cell[i, j1])
            ez = E_z_face[i, j]
            # Interpolate E_r to axial face (i, j)
            er0 = 0.5 * (E_r_face[i, j0] + E_r_face[i + 1, j0])
            er1 = 0.5 * (E_r_face[i, j1] + E_r_face[i + 1, j1])
            er = 0.5 * (er0 + er1)
            e2 = er * er + ez * ez
            if e2 > 1.0e-30:
                inv_e2 = 1.0 / e2
                Dzz_face[i, j] = dt + (dl - dt) * (ez * ez * inv_e2)
                Drz_zface[i, j] = (dl - dt) * (er * ez * inv_e2)
            else:
                Dzz_face[i, j] = dl
                Drz_zface[i, j] = 0.0

    # Radial faces (Nr + 1, Nz)
    for idx_r in prange(nr + 1):
        ii = np.int64(idx_r)
        if ii == 0:
            i0 = np.int64(0)
            i1 = np.int64(0)
        elif ii == nr:
            i0 = np.int64(nr - 1)
            i1 = np.int64(nr - 1)
        else:
            i0 = ii - np.int64(1)
            i1 = ii
        for j in range(nz):
            dl = 0.5 * (DL_cell[i0, j] + DL_cell[i1, j])
            dt = 0.5 * (DT_cell[i0, j] + DT_cell[i1, j])
            er = E_r_face[ii, j]
            ez0 = 0.5 * (E_z_face[i0, j] + E_z_face[i0, j + 1])
            ez1 = 0.5 * (E_z_face[i1, j] + E_z_face[i1, j + 1])
            ez = 0.5 * (ez0 + ez1)
            e2 = er * er + ez * ez
            if e2 > 1.0e-30:
                inv_e2 = 1.0 / e2
                Drr_face[ii, j] = dt + (dl - dt) * (er * er * inv_e2)
                Drz_rface[ii, j] = (dl - dt) * (er * ez * inv_e2)
            else:
                Drr_face[ii, j] = dt
                Drz_rface[ii, j] = 0.0


@njit(parallel=True, cache=True)
def sato_current_numba(
    gamma_z: np.ndarray,
    collector_areas: np.ndarray,
    dz_arr: np.ndarray,
    d_m: float,
    e_charge: float,
    charge_sign: float,
) -> float:
    """Fast parallel Sato current integral from exact finite-volume axial face fluxes."""
    nr = gamma_z.shape[0]
    nz = gamma_z.shape[1] - 1
    total = 0.0
    for i in prange(nr):
        area_i = collector_areas[i]
        if area_i <= 0.0:
            continue
        row_sum = 0.0
        for j in range(nz):
            row_sum += 0.5 * (gamma_z[i, j] + gamma_z[i, j + 1]) * dz_arr[j]
        total += row_sum * area_i
    return charge_sign * (e_charge / d_m) * total
