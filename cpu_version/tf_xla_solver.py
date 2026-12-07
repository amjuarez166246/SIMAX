"""
TensorFlow 2 XLA (@tf.function(jit_compile=True)) float64 2D axisymmetric TRT solver
configured for multi-threaded CPU execution (ASUS Zenbook DUO UX8407 — Intel Core Ultra 9
386H, 16 threads, 32 GB RAM) as well as GPU acceleration.

All spatial fluxes, anisotropic diffusion tensor terms, reactions, SSPRK2/3 stages,
and Sato current integrals run in strict tf.float64 inside XLA-compiled kernels.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Dict, Optional, Tuple
import numpy as np

# Suppress noisy TensorFlow C++ INFO/WARNING startup spam before importing tf
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from shared.config import SimulationConfig, SimulationResult
from shared.constants import E_CHARGE, EPSILON_0, VM2_TO_TD
from shared.grid import CylindricalGrid, assess_hardware_mesh
from shared.cathode import (
    radial_profile_fv_cells,
    transverse_chord_source_2d,
    compute_escape_probability,
    uv_laser_pulse_eq7,
    uv_laser_step_average,
)
from shared.circuit import rc_time_constant_s, apply_rc_circuit_filter
from shared.manifest import build_run_manifest
from shared.swarm_presets import get_gas_table


def _import_tf(num_threads: int = 16, force_cpu: bool = True):
    import tensorflow as tf
    if force_cpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        try:
            tf.config.threading.set_intra_op_parallelism_threads(int(num_threads))
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            # Threads already initialized in this process
            pass
    return tf


def _tf_bernoulli(tf, x):
    """Overflow-safe float64 Bernoulli function B(x) = x / (exp(x) - 1) in TensorFlow."""
    ax = tf.abs(x)
    x2 = x * x
    small = 1.0 - 0.5 * x + x2 / 12.0 - (x2 * x2) / 720.0
    lo = tf.constant(-500.0, dtype=tf.float64)
    hi = tf.constant(500.0, dtype=tf.float64)
    x_safe = tf.clip_by_value(x, lo, hi)
    # Avoid 0/0 in tf.where gradient/eager evaluation
    x_nz = tf.where(ax < 1.0e-4, tf.ones_like(x_safe), x_safe)
    regular = x_nz / tf.math.expm1(x_nz)
    val = tf.where(ax < 1.0e-4, small, regular)
    val = tf.where(x > hi, tf.zeros_like(val), val)
    val = tf.where(x < lo, -x, val)
    return val


def _tf_koren(tf, r):
    z = tf.constant(0.0, dtype=tf.float64)
    two = tf.constant(2.0, dtype=tf.float64)
    return tf.maximum(z, tf.minimum(tf.minimum(2.0 * r, (1.0 + 2.0 * r) / 3.0), two))


def _tf_vanleer(tf, r):
    z = tf.constant(0.0, dtype=tf.float64)
    r_pos = tf.maximum(z, r)
    return (2.0 * r_pos) / (1.0 + r_pos)


def _tf_face_flux_1d(tf, n_mm, n_m, n_p, n_pp, vel, diff, ds, scheme_id: int):
    """Vectorized 1D drift-diffusion flux in float64 supporting SG, MUSCL-Koren, MUSCL-van Leer, and hybrid."""
    eps = tf.constant(1.0e-30, dtype=tf.float64)
    z0 = tf.constant(0.0, dtype=tf.float64)
    # Scharfetter-Gummel flux
    diff_safe = tf.maximum(diff, eps)
    pe = vel * ds / diff_safe
    sg_flux = (diff_safe / ds) * (_tf_bernoulli(tf, -pe) * n_m - _tf_bernoulli(tf, pe) * n_p)
    upwind_flux = tf.where(vel >= z0, vel * n_m, vel * n_p)
    sg_or_upwind = tf.where(diff > eps, sg_flux, upwind_flux)

    if scheme_id == 3:
        return sg_or_upwind

    # MUSCL reconstruction
    denom_pos = n_p - n_m
    safe_dp = tf.where(tf.abs(denom_pos) > 1.0e-300, denom_pos, tf.ones_like(denom_pos))
    r_pos = tf.where(tf.abs(denom_pos) > 1.0e-300, (n_m - n_mm) / safe_dp, tf.zeros_like(denom_pos))

    denom_neg = n_m - n_p
    safe_dn = tf.where(tf.abs(denom_neg) > 1.0e-300, denom_neg, tf.ones_like(denom_neg))
    r_neg = tf.where(tf.abs(denom_neg) > 1.0e-300, (n_p - n_pp) / safe_dn, tf.zeros_like(denom_neg))

    if scheme_id == 2:
        phi_pos = _tf_vanleer(tf, r_pos)
        phi_neg = _tf_vanleer(tf, r_neg)
    else:
        phi_pos = _tf_koren(tf, r_pos)
        phi_neg = _tf_koren(tf, r_neg)

    n_face_pos = tf.maximum(z0, n_m + 0.5 * phi_pos * denom_pos)
    n_face_neg = tf.maximum(z0, n_p + 0.5 * phi_neg * denom_neg)
    n_face = tf.where(vel >= z0, n_face_pos, n_face_neg)
    muscl_flux = vel * n_face - diff * (n_p - n_m) / ds

    if scheme_id == 0:
        # Adaptive hybrid: SG for low Peclet <= 2 when diff > 0, MUSCL-Koren otherwise
        use_sg = tf.logical_and(diff > eps, tf.abs(vel) * ds <= 2.0 * diff_safe)
        return tf.where(use_sg, sg_flux, muscl_flux)
    return muscl_flux


def tf_build_anisotropic_tensor_faces(tf, E_r_face, E_z_face, DL_cell, DT_cell):
    """
    Exact TensorFlow float64 port of numba_kernels.build_anisotropic_tensor_faces:
      D = D_T I + (D_L - D_T) (E outer E) / |E|^2
    Returns (Dzz_face [Nr, Nz+1], Drr_face [Nr+1, Nz], Drz_zface [Nr, Nz+1], Drz_rface [Nr+1, Nz]).
    """
    eps = tf.constant(1.0e-30, dtype=tf.float64)
    z0 = tf.constant(0.0, dtype=tf.float64)
    nr = DL_cell.shape[0]

    # Axial faces (Nr, Nz + 1)
    DL_zf = tf.concat([DL_cell[:, :1], 0.5 * (DL_cell[:, :-1] + DL_cell[:, 1:]), DL_cell[:, -1:]], axis=1)
    DT_zf = tf.concat([DT_cell[:, :1], 0.5 * (DT_cell[:, :-1] + DT_cell[:, 1:]), DT_cell[:, -1:]], axis=1)
    Er_c = 0.5 * (E_r_face[:-1, :] + E_r_face[1:, :])
    Er_zf = tf.concat([Er_c[:, :1], 0.5 * (Er_c[:, :-1] + Er_c[:, 1:]), Er_c[:, -1:]], axis=1)
    e2_zf = Er_zf * Er_zf + E_z_face * E_z_face
    mask_z = e2_zf > eps
    inv_e2_z = tf.where(mask_z, 1.0 / tf.maximum(e2_zf, eps), tf.zeros_like(e2_zf))
    Dzz_face = tf.where(mask_z, DT_zf + (DL_zf - DT_zf) * (E_z_face * E_z_face * inv_e2_z), DL_zf)
    Drz_zface = tf.where(mask_z, (DL_zf - DT_zf) * (Er_zf * E_z_face * inv_e2_z), z0)

    # Radial faces (Nr + 1, Nz)
    if nr == 1:
        Drr_face = tf.concat([DT_cell[:1, :], DT_cell[-1:, :]], axis=0)
        Drz_rface = tf.zeros_like(Drr_face)
    else:
        DL_rf = tf.concat([DL_cell[:1, :], 0.5 * (DL_cell[:-1, :] + DL_cell[1:, :]), DL_cell[-1:, :]], axis=0)
        DT_rf = tf.concat([DT_cell[:1, :], 0.5 * (DT_cell[:-1, :] + DT_cell[1:, :]), DT_cell[-1:, :]], axis=0)
        Ez_c = 0.5 * (E_z_face[:, :-1] + E_z_face[:, 1:])
        Ez_rf = tf.concat([Ez_c[:1, :], 0.5 * (Ez_c[:-1, :] + Ez_c[1:, :]), Ez_c[-1:, :]], axis=0)
        e2_rf = E_r_face * E_r_face + Ez_rf * Ez_rf
        mask_r = e2_rf > eps
        inv_e2_r = tf.where(mask_r, 1.0 / tf.maximum(e2_rf, eps), tf.zeros_like(e2_rf))
        Drr_face = tf.where(mask_r, DT_rf + (DL_rf - DT_rf) * (E_r_face * E_r_face * inv_e2_r), DT_rf)
        Drz_rface = tf.where(mask_r, (DL_rf - DT_rf) * (E_r_face * Ez_rf * inv_e2_r), z0)

    return Dzz_face, Drr_face, Drz_zface, Drz_rface


def tf_compute_species_fluxes(
    tf,
    n,
    vz_face,
    vr_face,
    Dzz_face,
    Drr_face,
    dz_arr,
    dz_centers,
    dr_last,
    dr_centers,
    cathode_bc_type: int,
    cathode_flux_in,
    anode_bc_type: int,
    outer_r_absorbing: bool,
    scheme_id: int,
    Drz_zface=None,
    Drz_rface=None,
):
    """
    Compute (gamma_z [..., Nr, Nz+1], gamma_r [..., Nr+1, Nz]) for a single species in pure TensorFlow float64.
    Supports uniform & z_0-refined stretched grids, optional D_rz cross-diffusion, and batched tensors (B, Nr, Nz).
    """
    eps = tf.constant(1.0e-30, dtype=tf.float64)
    z0 = tf.constant(0.0, dtype=tf.float64)
    dz0 = dz_arr[0]
    dzn = dz_arr[-1]
    nr = n.shape[-2]
    nz = n.shape[-1]

    # --- Axial faces along last axis (z) ---
    n_m = n[..., :-1]
    n_p = n[..., 1:]
    n_mm = tf.concat([n[..., :1], n[..., :-2]], axis=-1)
    n_pp = tf.concat([n[..., 2:], n[..., -1:]], axis=-1)

    gamma_z_int = _tf_face_flux_1d(
        tf, n_mm, n_m, n_p, n_pp,
        vz_face[..., 1:-1], Dzz_face[..., 1:-1], dz_centers, scheme_id,
    )
    if Drz_zface is not None and nr > 1:
        n_zf = 0.5 * (n_m + n_p)  # [..., Nr, Nz-1]
        dn_dr_0 = tf.zeros_like(n_zf[..., :1, :])
        dn_dr_last = (n_zf[..., -1:, :] - n_zf[..., -2:-1, :]) / dr_centers[-1]
        if nr > 2:
            denom_r = tf.reshape(dr_centers[:-1] + dr_centers[1:], [nr - 2, 1])
            dn_dr_mid = (n_zf[..., 2:, :] - n_zf[..., :-2, :]) / denom_r
            dn_dr = tf.concat([dn_dr_0, dn_dr_mid, dn_dr_last], axis=-2)
        else:
            dn_dr = tf.concat([dn_dr_0, dn_dr_last], axis=-2)
        gamma_z_int = gamma_z_int - Drz_zface[..., 1:-1] * dn_dr

    # Cathode face j = 0
    if cathode_bc_type == 0:
        gz_0 = tf.expand_dims(cathode_flux_in, axis=-1)
    elif cathode_bc_type == 1:
        gz_0 = tf.zeros_like(n[..., :1])
    else:
        v0 = vz_face[..., :1]
        d0 = Dzz_face[..., :1]
        gz_0 = tf.minimum(v0, z0) * n[..., :1] - tf.where(d0 > eps, 2.0 * d0 * n[..., :1] / dz0, z0)

    # Anode face j = Nz
    if anode_bc_type == 0:
        vn = vz_face[..., -1:]
        dn = Dzz_face[..., -1:]
        gz_n = tf.maximum(vn, z0) * n[..., -1:] + tf.where(dn > eps, 2.0 * dn * n[..., -1:] / dzn, z0)
    else:
        # Positive ions at anode (z = d): zero-flux boundary
        gz_n = tf.zeros_like(n[..., -1:])

    gamma_z = tf.concat([gz_0, gamma_z_int, gz_n], axis=-1)

    # --- Radial faces along axis -2 (r) ---
    gr_0 = tf.zeros_like(n[..., :1, :])
    if nr == 1:
        gamma_r = tf.concat([gr_0, gr_0], axis=-2)
    else:
        rn_m = n[..., :-1, :]
        rn_p = n[..., 1:, :]
        rn_mm = tf.concat([n[..., :1, :], n[..., :-2, :]], axis=-2)
        rn_pp = tf.concat([n[..., 2:, :], n[..., -1:, :]], axis=-2)
        drc = tf.reshape(dr_centers, [nr - 1, 1])
        gamma_r_int = _tf_face_flux_1d(
            tf, rn_mm, rn_m, rn_p, rn_pp,
            vr_face[..., 1:-1, :], Drr_face[..., 1:-1, :], drc, scheme_id,
        )
        if Drz_rface is not None and nz > 1:
            n_rf = 0.5 * (rn_m + rn_p)  # [..., Nr-1, Nz]
            dn_dz_0 = (n_rf[..., 1:2] - n_rf[..., 0:1]) / dz_centers[0]
            dn_dz_last = (n_rf[..., -1:] - n_rf[..., -2:-1]) / dz_centers[-1]
            if nz > 2:
                denom_z = dz_centers[:-1] + dz_centers[1:]
                dn_dz_mid = (n_rf[..., 2:] - n_rf[..., :-2]) / denom_z
                dn_dz = tf.concat([dn_dz_0, dn_dz_mid, dn_dz_last], axis=-1)
            else:
                dn_dz = tf.concat([dn_dz_0, dn_dz_last], axis=-1)
            gamma_r_int = gamma_r_int - Drz_rface[..., 1:-1, :] * dn_dz
        if outer_r_absorbing:
            vr_out = vr_face[..., -1:, :]
            drr_out = Drr_face[..., -1:, :]
            gr_n = tf.maximum(vr_out, z0) * n[..., -1:, :] + tf.where(
                drr_out > eps, 2.0 * drr_out * n[..., -1:, :] / dr_last, z0
            )
        else:
            gr_n = tf.zeros_like(n[..., :1, :])
        gamma_r = tf.concat([gr_0, gamma_r_int, gr_n], axis=-2)

    return gamma_z, gamma_r


def tf_flux_divergence(tf, gamma_z, gamma_r, r_faces, inv_r_dr, inv_dz_arr):
    """Conservative cylindrical FV divergence matching Numba kernel to machine precision."""
    r_lo = tf.reshape(r_faces[:-1], [-1, 1])
    r_hi = tf.reshape(r_faces[1:], [-1, 1])
    inv_rdr = tf.reshape(inv_r_dr, [-1, 1])
    div_r = (r_hi * gamma_r[..., 1:, :] - r_lo * gamma_r[..., :-1, :]) * inv_rdr
    div_z = (gamma_z[..., 1:] - gamma_z[..., :-1]) * inv_dz_arr
    return div_r + div_z


class TRT2DTFXLACPU:
    """
    TensorFlow 2 XLA (@tf.function(jit_compile=True)) float64 CPU solver tuned for
    16-thread execution on Intel Core Ultra 9 386H (ASUS Zenbook DUO UX8407).
    """

    def __init__(self, config: SimulationConfig, force_cpu: bool = True):
        config.validate()
        self.config = config
        self.tf = _import_tf(config.numerics.num_threads, force_cpu=force_cpu)
        is_transverse = config.laser.excitation_mode in ("transverse_volume", "hybrid_volume_cathode")
        self.grid = CylindricalGrid(
            config.mesh,
            config.laser.diameter_m,
            z0_m=config.laser.z0_m if is_transverse else None,
            refine_z=is_transverse,
        )
        self.force_cpu = force_cpu

        target = "cpu" if force_cpu else "gpu"
        assessment = assess_hardware_mesh(
            config.mesh, config.swarm, config.numerics,
            space_charge_enabled=config.space_charge.enabled,
            target=target,
        )
        if assessment.requires_confirmation and not config.numerics.allow_large_mesh:
            raise RuntimeError(
                f"Mesh guardrail blocked execution: {assessment.message}. "
                "Set numerics.allow_large_mesh=True to override."
            )
        self.assessment = assessment

    def run(self, progress_callback=None) -> SimulationResult:
        tf = self.tf
        cfg = self.config
        grid = self.grid
        t_wall0 = time.perf_counter()

        p_esc, _, v_th = compute_escape_probability(cfg.laser, cfg.swarm)
        sr_cells = radial_profile_fv_cells(grid, cfg.laser.diameter_m)
        n0_cath = cfg.laser.effective_cathode_n0
        n0_vol = cfg.laser.effective_volume_n0
        has_volume_source = n0_vol > 0.0
        s_rz_np = (
            transverse_chord_source_2d(
                grid, cfg.laser.diameter_m, cfg.laser.z0_m, ionization_order_m=cfg.laser.ionization_order_m
            )
            if has_volume_source
            else np.zeros((grid.nr, grid.nz), dtype=np.float64)
        )
        tau_rc, c_ch = rc_time_constant_s(cfg.circuit, grid.r_elec, grid.d)

        # Scheme & reaction codes
        scheme_map = {"sg_muscl": 0, "muscl_koren": 1, "muscl_vanleer": 2, "scharfetter_gummel": 3}
        scheme_id = scheme_map[cfg.numerics.flux_scheme]
        reaction_mode = 0 if cfg.swarm.reaction_mode == "flux_coupled_2007" else 1
        outer_r_abs = cfg.mesh.outer_radial_bc == "absorbing"
        pos_ion_anode_bc = 0 if cfg.mesh.positive_ion_anode_bc == "absorbing" else 1

        # Static grid tensors (float64)
        nr, nz = grid.nr, grid.nz
        dz_arr_t = tf.constant(grid.dz_arr, dtype=tf.float64)
        dz_centers_t = tf.constant(grid.dz_centers, dtype=tf.float64)
        inv_dz_arr_t = tf.constant(1.0 / grid.dz_arr, dtype=tf.float64)
        dr_last_t = tf.constant(grid.dr[-1], dtype=tf.float64)
        dr_centers_t = tf.constant(grid.dr_centers if nr > 1 else np.array([1.0]), dtype=tf.float64)
        r_faces_t = tf.constant(grid.r_faces, dtype=tf.float64)
        inv_r_dr_t = tf.constant(1.0 / (grid.r_centers * grid.dr), dtype=tf.float64)
        sr_t = tf.constant(sr_cells, dtype=tf.float64)
        s_rz_t = tf.constant(s_rz_np, dtype=tf.float64)
        collector_areas_t = tf.constant(grid.collector_areas, dtype=tf.float64)
        cell_volumes_t = tf.constant(grid.cell_volumes, dtype=tf.float64)

        # Optional Poisson solver (reuse GPU-compatible TF Poisson or CPU DST+Thomas)
        poisson = None
        if cfg.space_charge.enabled:
            from gpu_version.poisson_gpu import CylindricalPoissonTF
            v_app = cfg.swarm.E0_vm * grid.d
            poisson = CylindricalPoissonTF(grid, v_app, tf_module=tf)

        # Swarm constants (float64)
        E0_mag = max(cfg.swarm.E0_vm, 1.0e-30)
        E0_z = -E0_mag
        mu_e = cfg.swarm.ve_ms / E0_mag
        mu_nu = cfg.swarm.vnu_ms / E0_mag
        mu_ns = cfg.swarm.vns_ms / E0_mag
        mu_p = cfg.swarm.vp_ms / E0_mag

        alpha_0 = cfg.swarm.alpha_m1
        eta_0 = cfg.swarm.eta_m1
        delta_0 = cfg.swarm.delta_m1
        sigma_0 = cfg.swarm.sigma_m1
        DL_e_0, DT_e_0 = cfg.swarm.DL_e_m2s, cfg.swarm.DT_e_m2s
        DL_nu_0, DT_nu_0 = cfg.swarm.DL_nu_m2s, cfg.swarm.DT_nu_m2s
        DL_ns_0, DT_ns_0 = cfg.swarm.DL_ns_m2s, cfg.swarm.DT_ns_m2s
        DL_p_0, DT_p_0 = cfg.swarm.DL_p_m2s, cfg.swarm.DT_p_m2s

        # Uniform-field face velocity/diffusion tensors
        shape_zf = (nr, nz + 1)
        shape_rf = (nr + 1, nz)
        shape_c = (nr, nz)

        vz_e_0 = tf.fill(shape_zf, tf.constant(cfg.swarm.ve_ms, dtype=tf.float64))
        vz_nu_0 = tf.fill(shape_zf, tf.constant(cfg.swarm.vnu_ms, dtype=tf.float64))
        vz_ns_0 = tf.fill(shape_zf, tf.constant(cfg.swarm.vns_ms, dtype=tf.float64))
        vz_p_0 = tf.fill(shape_zf, tf.constant(-cfg.swarm.vp_ms, dtype=tf.float64))
        zeros_rf = tf.zeros(shape_rf, dtype=tf.float64)

        Dzz_e_0 = tf.fill(shape_zf, tf.constant(DL_e_0, dtype=tf.float64))
        Drr_e_0 = tf.fill(shape_rf, tf.constant(DT_e_0, dtype=tf.float64))
        Dzz_nu_0 = tf.fill(shape_zf, tf.constant(DL_nu_0, dtype=tf.float64))
        Drr_nu_0 = tf.fill(shape_rf, tf.constant(DT_nu_0, dtype=tf.float64))
        Dzz_ns_0 = tf.fill(shape_zf, tf.constant(DL_ns_0, dtype=tf.float64))
        Drr_ns_0 = tf.fill(shape_rf, tf.constant(DT_ns_0, dtype=tf.float64))
        Dzz_p_0 = tf.fill(shape_zf, tf.constant(DL_p_0, dtype=tf.float64))
        Drr_p_0 = tf.fill(shape_rf, tf.constant(DT_p_0, dtype=tf.float64))
        zeros_drz_zf = tf.zeros(shape_zf, dtype=tf.float64)
        zeros_drz_rf = tf.zeros(shape_rf, dtype=tf.float64)

        DL_e_0c = tf.fill(shape_c, tf.constant(DL_e_0, dtype=tf.float64))
        DT_e_0c = tf.fill(shape_c, tf.constant(DT_e_0, dtype=tf.float64))
        DL_nu_0c = tf.fill(shape_c, tf.constant(DL_nu_0, dtype=tf.float64))
        DT_nu_0c = tf.fill(shape_c, tf.constant(DT_nu_0, dtype=tf.float64))
        DL_ns_0c = tf.fill(shape_c, tf.constant(DL_ns_0, dtype=tf.float64))
        DT_ns_0c = tf.fill(shape_c, tf.constant(DT_ns_0, dtype=tf.float64))
        DL_p_0c = tf.fill(shape_c, tf.constant(DL_p_0, dtype=tf.float64))
        DT_p_0c = tf.fill(shape_c, tf.constant(DT_p_0, dtype=tf.float64))

        alpha_t = tf.fill(shape_c, tf.constant(alpha_0, dtype=tf.float64))
        eta_t = tf.fill(shape_c, tf.constant(eta_0, dtype=tf.float64))
        delta_t = tf.fill(shape_c, tf.constant(delta_0, dtype=tf.float64))
        sigma_t = tf.fill(shape_c, tf.constant(sigma_0, dtype=tf.float64))
        ve_mag_t = tf.fill(shape_c, tf.constant(cfg.swarm.ve_ms, dtype=tf.float64))
        vnu_mag_t = tf.fill(shape_c, tf.constant(cfg.swarm.vnu_ms, dtype=tf.float64))
        ehat_r_0 = tf.zeros(shape_c, dtype=tf.float64)
        ehat_z_0 = tf.fill(shape_c, tf.constant(-1.0, dtype=tf.float64))

        gamma_i_t = tf.constant(cfg.laser.secondary_emission_gamma_i, dtype=tf.float64)
        robin_coeff_val = (
            0.25 * v_th * (1.0 - cfg.laser.surface_reflection_rc)
            if cfg.laser.back_diffusion_model == "robin"
            else 0.0
        )
        robin_coeff_t = tf.constant(robin_coeff_val, dtype=tf.float64)
        n0_pesc_t = tf.constant(n0_cath * p_esc, dtype=tf.float64)
        n0_vol_t = tf.constant(n0_vol, dtype=tf.float64)
        e_over_d_t = tf.constant(E_CHARGE / grid.d, dtype=tf.float64)
        use_ssprk3 = cfg.numerics.time_integrator == "ssprk3"
        sc_enabled = cfg.space_charge.enabled

        z0_f64 = tf.constant(0.0, dtype=tf.float64)

        def _rhs_and_currents(
            ne, nnu, nns, np_i, st_rate,
            vz_e, vr_e, vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
            Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
            Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
            Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
            Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
            al_c, et_c, dl_c, sg_c, vem_c, vnum_c, er_hat, ez_hat,
        ):
            # Positive ion fluxes first (for secondary emission gamma_i |Gamma_pz(0+)|)
            gz_p, gr_p = tf_compute_species_fluxes(
                tf, np_i, vz_p, vr_p, Dzz_p, Drr_p, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                2, sr_t, pos_ion_anode_bc, outer_r_abs, scheme_id, Drz_p_zf, Drz_p_rf,
            )
            cath_e = n0_pesc_t * sr_t * st_rate + gamma_i_t * tf.abs(gz_p[:, 0]) - robin_coeff_t * tf.maximum(ne[:, 0], z0_f64)
            gz_e, gr_e = tf_compute_species_fluxes(
                tf, ne, vz_e, vr_e, Dzz_e, Drr_e, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                0, cath_e, 0, outer_r_abs, scheme_id, Drz_e_zf, Drz_e_rf,
            )
            gz_nu, gr_nu = tf_compute_species_fluxes(
                tf, nnu, vz_nu, vr_nu, Dzz_nu, Drr_nu, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                1, sr_t, 0, outer_r_abs, scheme_id, Drz_nu_zf, Drz_nu_rf,
            )
            gz_ns, gr_ns = tf_compute_species_fluxes(
                tf, nns, vz_ns, vr_ns, Dzz_ns, Drr_ns, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                1, sr_t, 0, outer_r_abs, scheme_id, Drz_ns_zf, Drz_ns_rf,
            )

            div_e = tf_flux_divergence(tf, gz_e, gr_e, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
            div_nu = tf_flux_divergence(tf, gz_nu, gr_nu, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
            div_ns = tf_flux_divergence(tf, gz_ns, gr_ns, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
            div_p = tf_flux_divergence(tf, gz_p, gr_p, r_faces_t, inv_r_dr_t, inv_dz_arr_t)

            if reaction_mode == 0:
                gez_c = 0.5 * (gz_e[:, :-1] + gz_e[:, 1:])
                ger_c = 0.5 * (gr_e[:-1, :] + gr_e[1:, :])
                gnz_c = 0.5 * (gz_nu[:, :-1] + gz_nu[:, 1:])
                gnr_c = 0.5 * (gr_nu[:-1, :] + gr_nu[1:, :])
                rate_e = ger_c * (-er_hat) + gez_c * (-ez_hat)
                rate_nu = gnr_c * (-er_hat) + gnz_c * (-ez_hat)
                rate_e = tf.where(tf.logical_and(rate_e < z0_f64, ne <= z0_f64), tf.zeros_like(rate_e), rate_e)
                rate_nu = tf.where(tf.logical_and(rate_nu < z0_f64, nnu <= z0_f64), tf.zeros_like(rate_nu), rate_nu)
            else:
                rate_e = vem_c * ne
                rate_nu = vnum_c * nnu

            vol_src = (n0_vol_t * st_rate) * s_rz_t
            rhs_e = -div_e + (al_c - et_c) * rate_e + dl_c * rate_nu + vol_src
            rhs_nu = -div_nu + et_c * rate_e - (dl_c + sg_c) * rate_nu
            rhs_ns = -div_ns + sg_c * rate_nu
            rhs_p = -div_p + al_c * rate_e + vol_src

            # Sato currents with exact cell-volume weighting A_i * dz_j
            ca_dz = tf.reshape(collector_areas_t, [-1, 1]) * tf.reshape(dz_arr_t, [1, -1])
            Ie = e_over_d_t * tf.reduce_sum(0.5 * (gz_e[:, :-1] + gz_e[:, 1:]) * ca_dz)
            Inu = e_over_d_t * tf.reduce_sum(0.5 * (gz_nu[:, :-1] + gz_nu[:, 1:]) * ca_dz)
            Ins = e_over_d_t * tf.reduce_sum(0.5 * (gz_ns[:, :-1] + gz_ns[:, 1:]) * ca_dz)
            Ip = -e_over_d_t * tf.reduce_sum(0.5 * (gz_p[:, :-1] + gz_p[:, 1:]) * ca_dz)

            return rhs_e, rhs_nu, rhs_ns, rhs_p, Ie, Inu, Ins, Ip

        gas_table = None
        if sc_enabled and cfg.space_charge.swarm_scaling_mode == "field_dependent_table":
            gname = cfg.space_charge.gas_table_name or cfg.swarm.gas_name
            gas_table = get_gas_table(gname)

        has_detachment = (delta_0 > 0.0) or (
            gas_table is not None
            and (gas_table.delta_over_N_e21 is not None or gas_table.delta_over_N_e21_2d is not None)
        )
        has_sigma = (sigma_0 > 0.0) or (
            gas_table is not None and gas_table.sigma_over_N_e21 is not None
        )

        def _rhs_ions_and_currents(
            nnu, nns, np_i,
            vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
            Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
            Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
            Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
            sg_c, vnum_c, er_hat, ez_hat,
        ):
            gz_p, gr_p = tf_compute_species_fluxes(
                tf, np_i, vz_p, vr_p, Dzz_p, Drr_p, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                2, sr_t, pos_ion_anode_bc, outer_r_abs, scheme_id, Drz_p_zf, Drz_p_rf,
            )
            gz_nu, gr_nu = tf_compute_species_fluxes(
                tf, nnu, vz_nu, vr_nu, Dzz_nu, Drr_nu, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                1, sr_t, 0, outer_r_abs, scheme_id, Drz_nu_zf, Drz_nu_rf,
            )
            gz_ns, gr_ns = tf_compute_species_fluxes(
                tf, nns, vz_ns, vr_ns, Dzz_ns, Drr_ns, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
                1, sr_t, 0, outer_r_abs, scheme_id, Drz_ns_zf, Drz_ns_rf,
            )

            div_p = tf_flux_divergence(tf, gz_p, gr_p, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
            div_nu = tf_flux_divergence(tf, gz_nu, gr_nu, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
            div_ns = tf_flux_divergence(tf, gz_ns, gr_ns, r_faces_t, inv_r_dr_t, inv_dz_arr_t)

            if has_sigma:
                if reaction_mode == 0:
                    gnz_c = 0.5 * (gz_nu[:, :-1] + gz_nu[:, 1:])
                    gnr_c = 0.5 * (gr_nu[:-1, :] + gr_nu[1:, :])
                    rate_nu = gnr_c * (-er_hat) + gnz_c * (-ez_hat)
                    rate_nu = tf.where(tf.logical_and(rate_nu < z0_f64, nnu <= z0_f64), tf.zeros_like(rate_nu), rate_nu)
                else:
                    rate_nu = vnum_c * nnu
                rhs_nu = -div_nu - sg_c * rate_nu
                rhs_ns = -div_ns + sg_c * rate_nu
            else:
                rhs_nu = -div_nu
                rhs_ns = -div_ns
            rhs_p = -div_p

            ca_dz = tf.reshape(collector_areas_t, [-1, 1]) * tf.reshape(dz_arr_t, [1, -1])
            Inu = e_over_d_t * tf.reduce_sum(0.5 * (gz_nu[:, :-1] + gz_nu[:, 1:]) * ca_dz)
            Ins = e_over_d_t * tf.reduce_sum(0.5 * (gz_ns[:, :-1] + gz_ns[:, 1:]) * ca_dz)
            Ip = -e_over_d_t * tf.reduce_sum(0.5 * (gz_p[:, :-1] + gz_p[:, 1:]) * ca_dz)
            return rhs_nu, rhs_ns, rhs_p, z0_f64, Inu, Ins, Ip

        @tf.function(jit_compile=True)
        def _step_ions_xla(nnu, nns, np_i, dt):
            r1 = _rhs_ions_and_currents(
                nnu, nns, np_i,
                vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                Dzz_nu_0, Drr_nu_0, None, None,
                Dzz_ns_0, Drr_ns_0, None, None,
                Dzz_p_0, Drr_p_0, None, None,
                sigma_t, vnu_mag_t, ehat_r_0, ehat_z_0,
            )
            def _clip_tf(raw_t):
                clip_c = tf.reduce_sum(tf.maximum(z0_f64, -raw_t) * cell_volumes_t)
                return tf.maximum(z0_f64, raw_t), clip_c

            nnu1, c1 = _clip_tf(nnu + dt * r1[0])
            nns1, c2 = _clip_tf(nns + dt * r1[1])
            np1, c3 = _clip_tf(np_i + dt * r1[2])
            clip_tot = c1 + c2 + c3

            r2 = _rhs_ions_and_currents(
                nnu1, nns1, np1,
                vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                Dzz_nu_0, Drr_nu_0, None, None,
                Dzz_ns_0, Drr_ns_0, None, None,
                Dzz_p_0, Drr_p_0, None, None,
                sigma_t, vnu_mag_t, ehat_r_0, ehat_z_0,
            )
            if not use_ssprk3:
                nnu_new, ca = _clip_tf(0.5 * (nnu + nnu1 + dt * r2[0]))
                nns_new, cb = _clip_tf(0.5 * (nns + nns1 + dt * r2[1]))
                np_new, cc = _clip_tf(0.5 * (np_i + np1 + dt * r2[2]))
                clip_tot = clip_tot + ca + cb + cc
            else:
                nnu2, ca = _clip_tf(0.75 * nnu + 0.25 * (nnu1 + dt * r2[0]))
                nns2, cb = _clip_tf(0.75 * nns + 0.25 * (nns1 + dt * r2[1]))
                np2, cc = _clip_tf(0.75 * np_i + 0.25 * (np1 + dt * r2[2]))
                clip_tot = clip_tot + ca + cb + cc
                r3 = _rhs_ions_and_currents(
                    nnu2, nns2, np2,
                    vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                    Dzz_nu_0, Drr_nu_0, None, None,
                    Dzz_ns_0, Drr_ns_0, None, None,
                    Dzz_p_0, Drr_p_0, None, None,
                    sigma_t, vnu_mag_t, ehat_r_0, ehat_z_0,
                )
                one_third = tf.constant(1.0 / 3.0, dtype=tf.float64)
                two_third = tf.constant(2.0 / 3.0, dtype=tf.float64)
                nnu_new, cd = _clip_tf(one_third * nnu + two_third * (nnu2 + dt * r3[0]))
                nns_new, ce = _clip_tf(one_third * nns + two_third * (nns2 + dt * r3[1]))
                np_new, cf = _clip_tf(one_third * np_i + two_third * (np2 + dt * r3[2]))
                clip_tot = clip_tot + cd + ce + cf

            return nnu_new, nns_new, np_new, r1[3], r1[4], r1[5], r1[6], clip_tot

        @tf.function(jit_compile=True)
        def _step_uniform_xla(ne, nnu, nns, np_i, dt, st_rate):
            def _clip_tf(raw_t):
                clip_c = tf.reduce_sum(tf.maximum(z0_f64, -raw_t) * cell_volumes_t)
                return tf.maximum(z0_f64, raw_t), clip_c

            r1 = _rhs_and_currents(
                ne, nnu, nns, np_i, st_rate,
                vz_e_0, zeros_rf, vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                Dzz_e_0, Drr_e_0, None, None,
                Dzz_nu_0, Drr_nu_0, None, None,
                Dzz_ns_0, Drr_ns_0, None, None,
                Dzz_p_0, Drr_p_0, None, None,
                alpha_t, eta_t, delta_t, sigma_t, ve_mag_t, vnu_mag_t, ehat_r_0, ehat_z_0,
            )
            ne1, c0 = _clip_tf(ne + dt * r1[0])
            nnu1, c1 = _clip_tf(nnu + dt * r1[1])
            nns1, c2 = _clip_tf(nns + dt * r1[2])
            np1, c3 = _clip_tf(np_i + dt * r1[3])
            clip_tot = c0 + c1 + c2 + c3

            r2 = _rhs_and_currents(
                ne1, nnu1, nns1, np1, st_rate,
                vz_e_0, zeros_rf, vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                Dzz_e_0, Drr_e_0, None, None,
                Dzz_nu_0, Drr_nu_0, None, None,
                Dzz_ns_0, Drr_ns_0, None, None,
                Dzz_p_0, Drr_p_0, None, None,
                alpha_t, eta_t, delta_t, sigma_t, ve_mag_t, vnu_mag_t, ehat_r_0, ehat_z_0,
            )
            if not use_ssprk3:
                ne_new, ca = _clip_tf(0.5 * (ne + ne1 + dt * r2[0]))
                nnu_new, cb = _clip_tf(0.5 * (nnu + nnu1 + dt * r2[1]))
                nns_new, cc = _clip_tf(0.5 * (nns + nns1 + dt * r2[2]))
                np_new, cd = _clip_tf(0.5 * (np_i + np1 + dt * r2[3]))
                clip_tot = clip_tot + ca + cb + cc + cd
            else:
                ne2, ca = _clip_tf(0.75 * ne + 0.25 * (ne1 + dt * r2[0]))
                nnu2, cb = _clip_tf(0.75 * nnu + 0.25 * (nnu1 + dt * r2[1]))
                nns2, cc = _clip_tf(0.75 * nns + 0.25 * (nns1 + dt * r2[2]))
                np2, cd = _clip_tf(0.75 * np_i + 0.25 * (np1 + dt * r2[3]))
                clip_tot = clip_tot + ca + cb + cc + cd
                r3 = _rhs_and_currents(
                    ne2, nnu2, nns2, np2, st_rate,
                    vz_e_0, zeros_rf, vz_nu_0, zeros_rf, vz_ns_0, zeros_rf, vz_p_0, zeros_rf,
                    Dzz_e_0, Drr_e_0, None, None,
                    Dzz_nu_0, Drr_nu_0, None, None,
                    Dzz_ns_0, Drr_ns_0, None, None,
                    Dzz_p_0, Drr_p_0, None, None,
                    alpha_t, eta_t, delta_t, sigma_t, ve_mag_t, vnu_mag_t, ehat_r_0, ehat_z_0,
                )
                one_third = tf.constant(1.0 / 3.0, dtype=tf.float64)
                two_third = tf.constant(2.0 / 3.0, dtype=tf.float64)
                ne_new, ce = _clip_tf(one_third * ne + two_third * (ne2 + dt * r3[0]))
                nnu_new, cf = _clip_tf(one_third * nnu + two_third * (nnu2 + dt * r3[1]))
                nns_new, cg = _clip_tf(one_third * nns + two_third * (nns2 + dt * r3[2]))
                np_new, ch = _clip_tf(one_third * np_i + two_third * (np2 + dt * r3[3]))
                clip_tot = clip_tot + ce + cf + cg + ch

            return ne_new, nnu_new, nns_new, np_new, r1[4], r1[5], r1[6], r1[7], clip_tot

        @tf.function(jit_compile=True)
        def _eval_rhs_sc_xla(
            ne, nnu, nns, np_i, st_rate,
            vz_e, vr_e, vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
            Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
            Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
            Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
            Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
            al_c, et_c, dl_c, sg_c, vem_c, vnum_c, er_hat, ez_hat,
        ):
            return _rhs_and_currents(
                ne, nnu, nns, np_i, st_rate,
                vz_e, vr_e, vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
                Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                al_c, et_c, dl_c, sg_c, vem_c, vnum_c, er_hat, ez_hat,
            )

        @tf.function(jit_compile=True)
        def _eval_ions_rhs_sc_xla(
            nnu, nns, np_i,
            vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
            Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
            Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
            Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
            sg_c, vnum_c, er_hat, ez_hat,
        ):
            return _rhs_ions_and_currents(
                nnu, nns, np_i,
                vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                sg_c, vnum_c, er_hat, ez_hat,
            )

        @tf.function(jit_compile=True)
        def _build_tensors_xla(Er_f, Ez_f, DL_c, DT_c):
            return tf_build_anisotropic_tensor_faces(tf, Er_f, Ez_f, DL_c, DT_c)

        @tf.function(jit_compile=True)
        def _solve_poisson_xla(ne, nnu, nns, np_i):
            return poisson.solve_from_densities(ne, nnu, nns, np_i)

        # Initialize densities
        ne_init = np.zeros((nr, nz), dtype=np.float64)
        np_init = np.zeros((nr, nz), dtype=np.float64)
        if cfg.laser.pulse_type == "dirac_delta":
            if n0_cath > 0.0:
                ne_init[:, 0] += (n0_cath * p_esc * sr_cells) / grid.dz_arr[0]
            if has_volume_source:
                ne_init += n0_vol * s_rz_np
                np_init += n0_vol * s_rz_np

        ne = tf.constant(ne_init, dtype=tf.float64)
        nnu = tf.zeros(shape_c, dtype=tf.float64)
        nns = tf.zeros(shape_c, dtype=tf.float64)
        np_i = tf.constant(np_init, dtype=tf.float64)

        # Compute baseline CFL dt using grid.min_dz
        min_dr = grid.min_dr if nr > 1 else grid.min_dz
        min_dz = grid.min_dz
        dt_e_adv = cfg.numerics.cfl * min_dz / max(cfg.swarm.ve_ms, 1.0)
        dt_diff = np.inf
        if DL_e_0 > 0.0:
            dt_diff = min(dt_diff, 0.22 * (min_dz ** 2) / DL_e_0)
        if DT_e_0 > 0.0 and nr > 1:
            dt_diff = min(dt_diff, 0.22 * (min_dr ** 2) / DT_e_0)
        max_ion_D = max(DL_p_0, DT_p_0, DL_nu_0, DT_nu_0, DL_ns_0, DT_ns_0)
        if max_ion_D > 0.0:
            dt_diff = min(dt_diff, 0.22 * (min(min_dz, min_dr) ** 2) / max_ion_D)
        robin_rate = robin_coeff_val / grid.dz_arr[0] if robin_coeff_val > 0.0 else 0.0
        max_react = max(
            (alpha_0 + eta_0) * cfg.swarm.ve_ms,
            (delta_0 + sigma_0) * cfg.swarm.vnu_ms,
            robin_rate,
            0.0,
        )
        dt_react = 0.35 / max_react if max_react > 0.0 else np.inf
        dt_e_base = min(dt_e_adv, dt_diff, dt_react)
        if cfg.numerics.dt_max_ns is not None:
            dt_e_base = min(dt_e_base, cfg.numerics.dt_max_ns * 1.0e-9)

        # Ionic phase dt (used when delta == 0 and electrons have exited)
        vi_max = max(cfg.swarm.vp_ms, cfg.swarm.vnu_ms, cfg.swarm.vns_ms, 1.0)
        dt_i_adv = cfg.numerics.cfl * min_dz / vi_max
        dt_i_diff = 0.22 * (min(min_dz, min_dr) ** 2) / max_ion_D if max_ion_D > 0.0 else np.inf
        r_i_rate = sigma_0 * cfg.swarm.vnu_ms
        dt_i_react = 0.35 / r_i_rate if r_i_rate > 0.0 else np.inf
        dt_i_base = min(dt_i_adv, dt_i_diff, dt_i_react)
        if cfg.numerics.dt_max_ns is not None:
            dt_i_base = min(dt_i_base, cfg.numerics.dt_max_ns * 1.0e-9)

        t_end = cfg.numerics.t_end_s
        n_out = max(10, int(cfg.numerics.output_samples))
        t_targets = np.linspace(0.0, t_end, n_out, dtype=np.float64)
        sample_idx = 0

        time_hist, Ie_hist, Inu_hist, Ins_hist, Ip_hist, dist_hist = [], [], [], [], [], []
        snapshots: Dict[str, Dict[str, np.ndarray]] = {}
        snap_targets = sorted([float(ts) * 1.0e-9 for ts in cfg.numerics.snapshot_times_ns])
        snap_idx = 0

        N_m3 = cfg.swarm.gas_density_m3

        t = 0.0
        step = 0
        peak_distort = 0.0
        cur_distort = 0.0
        cur_en_oob_frac = 0.0
        en_oob_frac_max = 0.0
        en_oob_time_s = 0.0
        en_oob_min_td = np.inf
        en_oob_max_td = -np.inf
        col_oob_frac_max: Dict[str, float] = {}
        phi_last = None
        Er_last = None
        Ez_last = None
        te_clear = (grid.d / max(cfg.swarm.ve_ms, 1.0)) + (8.0 * cfg.laser.t0_s if cfg.laser.pulse_type == "uv_laser_eq7" else 0.0)
        ionic_phase = False
        poisson_interval = max(1, int(cfg.space_charge.poisson_update_interval))
        has_e_diff = (DL_e_0 > 0.0) or (DT_e_0 > 0.0) or (gas_table is not None)
        has_nu_diff = (DL_nu_0 > 0.0) or (DT_nu_0 > 0.0)
        has_ns_diff = (DL_ns_0 > 0.0) or (DT_ns_0 > 0.0)
        has_p_diff = (DL_p_0 > 0.0) or (DT_p_0 > 0.0)
        zero_r_edge = tf.zeros((1, nz), dtype=tf.float64)

        def _update_sc_fields(ne_s, nnu_s, nns_s, np_s):
            nonlocal phi_last, Er_last, Ez_last, cur_distort, peak_distort
            nonlocal cur_en_oob_frac, en_oob_frac_max, en_oob_min_td, en_oob_max_td
            phi_t, Er_f, Ez_f, Er_c, Ez_c, dist_t = _solve_poisson_xla(ne_s, nnu_s, nns_s, np_s)
            dist_v = float(dist_t.numpy())
            cur_distort = dist_v
            if dist_v > peak_distort:
                peak_distort = dist_v
            phi_last, Er_last, Ez_last = phi_t, Er_c, Ez_c

            E_mag_c = tf.sqrt(Er_c * Er_c + Ez_c * Ez_c)
            E_safe = tf.maximum(E_mag_c, 1.0e-30)
            er_hat = Er_c / E_safe
            ez_hat = Ez_c / E_safe

            if gas_table is not None:
                en_np = (E_mag_c.numpy() / N_m3) * VM2_TO_TD
                vals = gas_table.evaluate_si(
                    en_np, N_m3, warn_out_of_range=False, pressure_torr=cfg.swarm.pressure_torr
                )
                cur_en_oob_frac = float(vals["out_of_range_fraction"])
                if cur_en_oob_frac > 0.0:
                    if cur_en_oob_frac > en_oob_frac_max:
                        en_oob_frac_max = cur_en_oob_frac
                    if vals["en_min_queried"] < en_oob_min_td:
                        en_oob_min_td = vals["en_min_queried"]
                    if vals["en_max_queried"] > en_oob_max_td:
                        en_oob_max_td = vals["en_max_queried"]
                for cname, cfrac in (vals.get("column_oob_fractions") or {}).items():
                    if cfrac > col_oob_frac_max.get(cname, 0.0):
                        col_oob_frac_max[cname] = float(cfrac)
                al_c = tf.constant(vals["alpha"], dtype=tf.float64)
                et_c = tf.constant(vals["eta"], dtype=tf.float64)
                dl_c = tf.constant(vals["delta"], dtype=tf.float64) if "delta" in vals else delta_t
                sg_c = tf.constant(vals["sigma"], dtype=tf.float64) if "sigma" in vals else sigma_t
                vem_c = tf.constant(vals["ve"], dtype=tf.float64)
                vnum_c = tf.constant(vals["vnu"], dtype=tf.float64)
                dl_e_c = tf.constant(vals["DL_e"], dtype=tf.float64)
                dt_e_c = tf.constant(vals["DT_e"], dtype=tf.float64)

                mu_e_c = vem_c / E_safe
                mu_nu_c = vnum_c / E_safe
                mu_ns_c = tf.constant(vals["vns"], dtype=tf.float64) / E_safe
                mu_p_c = tf.constant(vals["vp"], dtype=tf.float64) / E_safe

                def _face_vel(mu_c, sign_val):
                    mu_zf = tf.concat([mu_c[:, :1], 0.5 * (mu_c[:, :-1] + mu_c[:, 1:]), mu_c[:, -1:]], axis=1)
                    vz_out = sign_val * mu_zf * Ez_f
                    if nr > 1:
                        mu_rf_int = 0.5 * (mu_c[:-1, :] + mu_c[1:, :])
                        vr_int = sign_val * mu_rf_int * Er_f[1:-1, :]
                        vr_out = tf.concat([zero_r_edge, vr_int, zero_r_edge], axis=0)
                    else:
                        vr_out = zeros_rf
                    return vz_out, vr_out

                vz_e, vr_e = _face_vel(mu_e_c, -1.0)
                vz_nu, vr_nu = _face_vel(mu_nu_c, -1.0)
                vz_ns, vr_ns = _face_vel(mu_ns_c, -1.0)
                vz_p, vr_p = _face_vel(mu_p_c, +1.0)
            else:
                al_c, et_c = alpha_t, eta_t
                dl_c, sg_c = delta_t, sigma_t
                vem_c = mu_e * E_mag_c
                vnum_c = mu_nu * E_mag_c
                dl_e_c, dt_e_c = DL_e_0c, DT_e_0c
                vz_e, vr_e = -mu_e * Ez_f, -mu_e * Er_f
                vz_nu, vr_nu = -mu_nu * Ez_f, -mu_nu * Er_f
                vz_ns, vr_ns = -mu_ns * Ez_f, -mu_ns * Er_f
                vz_p, vr_p = mu_p * Ez_f, mu_p * Er_f

            # Rotate anisotropic diffusion tensors along local E for ALL species (exact Numba parity)
            if has_e_diff:
                Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf = _build_tensors_xla(Er_f, Ez_f, dl_e_c, dt_e_c)
            else:
                Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf = Dzz_e_0, Drr_e_0, zeros_drz_zf, zeros_drz_rf
            if has_nu_diff:
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf = _build_tensors_xla(Er_f, Ez_f, DL_nu_0c, DT_nu_0c)
            else:
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf = Dzz_nu_0, Drr_nu_0, zeros_drz_zf, zeros_drz_rf
            if has_ns_diff:
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf = _build_tensors_xla(Er_f, Ez_f, DL_ns_0c, DT_ns_0c)
            else:
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf = Dzz_ns_0, Drr_ns_0, zeros_drz_zf, zeros_drz_rf
            if has_p_diff:
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf = _build_tensors_xla(Er_f, Ez_f, DL_p_0c, DT_p_0c)
            else:
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf = Dzz_p_0, Drr_p_0, zeros_drz_zf, zeros_drz_rf

            return (
                vz_e, vr_e, vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
                Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                al_c, et_c, dl_c, sg_c, vem_c, vnum_c, er_hat, ez_hat,
            )

        def _compute_sc_dt(ionic_only: bool, flds) -> float:
            (
                vz_e, vr_e, vz_nu, vr_nu, vz_ns, vr_ns, vz_p, vr_p,
                Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                al_c, et_c, dl_c, sg_c, vem_c, vnum_c, _er_hat, _ez_hat,
            ) = flds
            if ionic_only:
                vz_max = max(
                    float(tf.reduce_max(tf.abs(vz_p)).numpy()),
                    float(tf.reduce_max(tf.abs(vz_nu)).numpy()),
                    float(tf.reduce_max(tf.abs(vz_ns)).numpy()),
                    1.0,
                )
                vr_max = max(
                    float(tf.reduce_max(tf.abs(vr_p)).numpy()),
                    float(tf.reduce_max(tf.abs(vr_nu)).numpy()),
                    float(tf.reduce_max(tf.abs(vr_ns)).numpy()),
                    0.0,
                ) if nr > 1 else 0.0
                dt_adv = cfg.numerics.cfl / (vz_max / min_dz + (vr_max / min_dr if nr > 1 else 0.0))
                D_zmax = max(float(tf.reduce_max(Dzz_p).numpy()), float(tf.reduce_max(Dzz_nu).numpy()), float(tf.reduce_max(Dzz_ns).numpy()), 0.0)
                D_rmax = max(float(tf.reduce_max(Drr_p).numpy()), float(tf.reduce_max(Drr_nu).numpy()), float(tf.reduce_max(Drr_ns).numpy()), 0.0) if nr > 1 else 0.0
                D_rzmax = max(
                    float(tf.reduce_max(tf.abs(Drz_p_zf)).numpy()),
                    float(tf.reduce_max(tf.abs(Drz_nu_zf)).numpy()),
                    float(tf.reduce_max(tf.abs(Drz_ns_zf)).numpy()),
                    0.0,
                ) if nr > 1 else 0.0
                diff_rate = (D_zmax / (min_dz ** 2)) + ((D_rmax / (min_dr ** 2) + D_rzmax / (min_dr * min_dz)) if nr > 1 else 0.0)
                dt_d = 0.22 / diff_rate if diff_rate > 0.0 else np.inf
                r_rate = float(tf.reduce_max((dl_c + sg_c) * vnum_c).numpy())
                dt_r = 0.35 / r_rate if r_rate > 0.0 else np.inf
            else:
                vz_max = max(float(tf.reduce_max(tf.abs(vz_e)).numpy()), 1.0)
                vr_max = float(tf.reduce_max(tf.abs(vr_e)).numpy()) if nr > 1 else 0.0
                dt_adv = cfg.numerics.cfl / (vz_max / min_dz + (vr_max / min_dr if nr > 1 else 0.0))
                D_zmax = max(float(tf.reduce_max(Dzz_e).numpy()), float(tf.reduce_max(Dzz_p).numpy()), float(tf.reduce_max(Dzz_nu).numpy()), 0.0)
                D_rmax = max(float(tf.reduce_max(Drr_e).numpy()), float(tf.reduce_max(Drr_p).numpy()), float(tf.reduce_max(Drr_nu).numpy()), 0.0) if nr > 1 else 0.0
                D_rzmax = max(
                    float(tf.reduce_max(tf.abs(Drz_e_zf)).numpy()),
                    float(tf.reduce_max(tf.abs(Drz_e_rf)).numpy()),
                    0.0,
                ) if nr > 1 else 0.0
                diff_rate = (D_zmax / (min_dz ** 2)) + ((D_rmax / (min_dr ** 2) + D_rzmax / (min_dr * min_dz)) if nr > 1 else 0.0)
                dt_d = 0.22 / diff_rate if diff_rate > 0.0 else np.inf
                r_rate = max(
                    float(tf.reduce_max((al_c + et_c) * vem_c).numpy()),
                    float(tf.reduce_max((dl_c + sg_c) * vnum_c).numpy()),
                    robin_rate,
                    0.0,
                )
                dt_r = 0.35 / r_rate if r_rate > 0.0 else np.inf
            dt_v = min(dt_adv, dt_d, dt_r)
            if cfg.numerics.dt_max_ns is not None:
                dt_v = min(dt_v, cfg.numerics.dt_max_ns * 1.0e-9)
            return float(dt_v)

        def _laser_step_rate(t_a: float, dt_step: float):
            if cfg.laser.pulse_type == "uv_laser_eq7":
                return tf.constant(float(uv_laser_step_average(t_a, t_a + dt_step, cfg.laser.t0_s)), dtype=tf.float64)
            return z0_f64

        def _laser_point_rate(t_eval: float):
            if cfg.laser.pulse_type == "uv_laser_eq7":
                return tf.constant(float(uv_laser_pulse_eq7(t_eval, cfg.laser.t0_s)), dtype=tf.float64)
            return z0_f64

        clipped_acc = tf.constant(0.0, dtype=tf.float64)
        peak_carriers_est = float(n0_cath * p_esc + n0_vol)

        def _update_peak_carriers_tf(ne_t, nnu_t, nns_t, np_t) -> None:
            nonlocal peak_carriers_est
            peak_carriers_est = max(
                peak_carriers_est,
                float(tf.reduce_sum(np_t * cell_volumes_t).numpy()),
                float(tf.reduce_sum((nnu_t + nns_t) * cell_volumes_t).numpy()),
                float(tf.reduce_sum(ne_t * cell_volumes_t).numpy()),
            )

        def _clip_sc(raw_t):
            nonlocal clipped_acc
            clipped_acc = clipped_acc + tf.reduce_sum(tf.maximum(z0_f64, -raw_t) * cell_volumes_t)
            return tf.maximum(z0_f64, raw_t)

        def _record_sample(t_val, Ie_t, Inu_t, Ins_t, Ip_t, dist_v):
            ie_v = float(Ie_t.numpy())
            inu_v = float(Inu_t.numpy())
            ins_v = float(Ins_t.numpy())
            ip_v = float(Ip_t.numpy())
            if not (np.isfinite(ie_v) and np.isfinite(inu_v) and np.isfinite(ins_v) and np.isfinite(ip_v)):
                raise FloatingPointError(
                    f"Non-finite Sato current encountered in TF-XLA solver at t={t_val*1e9:.3f} ns, step={step}: "
                    f"Ie={ie_v}, Inu={inu_v}, Ins={ins_v}, Ip={ip_v}"
                )
            _update_peak_carriers_tf(ne, nnu, nns, np_i)
            time_hist.append(t_val)
            Ie_hist.append(ie_v)
            Inu_hist.append(inu_v)
            Ins_hist.append(ins_v)
            Ip_hist.append(ip_v)
            dist_hist.append(dist_v)

        sc_fields = None
        if sc_enabled:
            sc_fields = _update_sc_fields(ne, nnu, nns, np_i)
            r0 = _eval_rhs_sc_xla(ne, nnu, nns, np_i, _laser_point_rate(0.0), *sc_fields)
            _record_sample(0.0, r0[4], r0[5], r0[6], r0[7], cur_distort)
            while sample_idx < n_out and t_targets[sample_idx] <= 0.0:
                sample_idx += 1

        while t < t_end - 1.0e-18:
            # Check switch to ionic-only dt when no detachment and electrons have cleared
            if (not ionic_phase) and (not has_detachment) and cfg.laser.secondary_emission_gamma_i == 0.0 and t > 1.25 * te_clear:
                if float(tf.reduce_max(ne).numpy()) < 1.0e-12 * max(float(tf.reduce_max(np_i + nnu + nns).numpy()), 1.0):
                    _update_peak_carriers_tf(ne, nnu, nns, np_i)
                    ne = tf.zeros_like(ne)
                    ionic_phase = True

            if not sc_enabled:
                dt = dt_i_base if ionic_phase else dt_e_base
                if t + dt > t_end:
                    dt = t_end - t
                if dt <= 1.0e-22:
                    break

                st_val = uv_laser_step_average(t, t + dt, cfg.laser.t0_s) if cfg.laser.pulse_type == "uv_laser_eq7" else 0.0
                dt_t = tf.constant(dt, dtype=tf.float64)
                st_t = tf.constant(st_val, dtype=tf.float64)

                if ionic_phase:
                    nnu, nns, np_i, Ie, Inu, Ins, Ip, clip_s = _step_ions_xla(nnu, nns, np_i, dt_t)
                else:
                    ne, nnu, nns, np_i, Ie, Inu, Ins, Ip, clip_s = _step_uniform_xla(ne, nnu, nns, np_i, dt_t, st_t)
                clipped_acc = clipped_acc + clip_s
                dist_val = 0.0

                if sample_idx < n_out and (t >= t_targets[sample_idx] or step == 0):
                    _record_sample(t, Ie, Inu, Ins, Ip, dist_val)
                    while sample_idx < n_out and t_targets[sample_idx] <= t:
                        sample_idx += 1

                t += dt
                step += 1
            else:
                if step > 0 and (step % poisson_interval == 0):
                    sc_fields = _update_sc_fields(ne, nnu, nns, np_i)

                dt = _compute_sc_dt(ionic_phase, sc_fields)
                if t + dt > t_end:
                    dt = t_end - t
                if dt <= 1.0e-22:
                    break
                dt_t = tf.constant(dt, dtype=tf.float64)

                if ionic_phase:
                    # Ion-only space-charge SSPRK2 / SSPRK3 with per-stage Poisson when interval == 1
                    ion_args = (
                        sc_fields[2], sc_fields[3], sc_fields[4], sc_fields[5], sc_fields[6], sc_fields[7],
                        sc_fields[12], sc_fields[13], sc_fields[14], sc_fields[15],
                        sc_fields[16], sc_fields[17], sc_fields[18], sc_fields[19],
                        sc_fields[20], sc_fields[21], sc_fields[22], sc_fields[23],
                        sc_fields[27], sc_fields[29], sc_fields[30], sc_fields[31],
                    )
                    r1 = _eval_ions_rhs_sc_xla(nnu, nns, np_i, *ion_args)
                    nnu1 = _clip_sc(nnu + dt_t * r1[0])
                    nns1 = _clip_sc(nns + dt_t * r1[1])
                    np1 = _clip_sc(np_i + dt_t * r1[2])

                    if poisson_interval == 1:
                        sc_fields = _update_sc_fields(ne, nnu1, nns1, np1)
                        ion_args = (
                            sc_fields[2], sc_fields[3], sc_fields[4], sc_fields[5], sc_fields[6], sc_fields[7],
                            sc_fields[12], sc_fields[13], sc_fields[14], sc_fields[15],
                            sc_fields[16], sc_fields[17], sc_fields[18], sc_fields[19],
                            sc_fields[20], sc_fields[21], sc_fields[22], sc_fields[23],
                            sc_fields[27], sc_fields[29], sc_fields[30], sc_fields[31],
                        )
                    r2 = _eval_ions_rhs_sc_xla(nnu1, nns1, np1, *ion_args)
                    if not use_ssprk3:
                        nnu = _clip_sc(0.5 * (nnu + nnu1 + dt_t * r2[0]))
                        nns = _clip_sc(0.5 * (nns + nns1 + dt_t * r2[1]))
                        np_i = _clip_sc(0.5 * (np_i + np1 + dt_t * r2[2]))
                    else:
                        nnu2 = _clip_sc(0.75 * nnu + 0.25 * (nnu1 + dt_t * r2[0]))
                        nns2 = _clip_sc(0.75 * nns + 0.25 * (nns1 + dt_t * r2[1]))
                        np2 = _clip_sc(0.75 * np_i + 0.25 * (np1 + dt_t * r2[2]))
                        if poisson_interval == 1:
                            sc_fields = _update_sc_fields(ne, nnu2, nns2, np2)
                            ion_args = (
                                sc_fields[2], sc_fields[3], sc_fields[4], sc_fields[5], sc_fields[6], sc_fields[7],
                                sc_fields[12], sc_fields[13], sc_fields[14], sc_fields[15],
                                sc_fields[16], sc_fields[17], sc_fields[18], sc_fields[19],
                                sc_fields[20], sc_fields[21], sc_fields[22], sc_fields[23],
                                sc_fields[27], sc_fields[29], sc_fields[30], sc_fields[31],
                            )
                        r3 = _eval_ions_rhs_sc_xla(nnu2, nns2, np2, *ion_args)
                        one_third = tf.constant(1.0 / 3.0, dtype=tf.float64)
                        two_third = tf.constant(2.0 / 3.0, dtype=tf.float64)
                        nnu = _clip_sc(one_third * nnu + two_third * (nnu2 + dt_t * r3[0]))
                        nns = _clip_sc(one_third * nns + two_third * (nns2 + dt_t * r3[1]))
                        np_i = _clip_sc(one_third * np_i + two_third * (np2 + dt_t * r3[2]))
                else:
                    # Full 4-species space-charge SSPRK2 / SSPRK3 with CDF step-averaged laser rate (Audit m12)
                    st_step_t = _laser_step_rate(t, dt)
                    r1 = _eval_rhs_sc_xla(ne, nnu, nns, np_i, st_step_t, *sc_fields)
                    ne1 = _clip_sc(ne + dt_t * r1[0])
                    nnu1 = _clip_sc(nnu + dt_t * r1[1])
                    nns1 = _clip_sc(nns + dt_t * r1[2])
                    np1 = _clip_sc(np_i + dt_t * r1[3])

                    if poisson_interval == 1:
                        sc_fields = _update_sc_fields(ne1, nnu1, nns1, np1)

                    r2 = _eval_rhs_sc_xla(ne1, nnu1, nns1, np1, st_step_t, *sc_fields)
                    if not use_ssprk3:
                        ne = _clip_sc(0.5 * (ne + ne1 + dt_t * r2[0]))
                        nnu = _clip_sc(0.5 * (nnu + nnu1 + dt_t * r2[1]))
                        nns = _clip_sc(0.5 * (nns + nns1 + dt_t * r2[2]))
                        np_i = _clip_sc(0.5 * (np_i + np1 + dt_t * r2[3]))
                    else:
                        ne2 = _clip_sc(0.75 * ne + 0.25 * (ne1 + dt_t * r2[0]))
                        nnu2 = _clip_sc(0.75 * nnu + 0.25 * (nnu1 + dt_t * r2[1]))
                        nns2 = _clip_sc(0.75 * nns + 0.25 * (nns1 + dt_t * r2[2]))
                        np2 = _clip_sc(0.75 * np_i + 0.25 * (np1 + dt_t * r2[3]))
                        if poisson_interval == 1:
                            sc_fields = _update_sc_fields(ne2, nnu2, nns2, np2)
                        r3 = _eval_rhs_sc_xla(ne2, nnu2, nns2, np2, st_step_t, *sc_fields)
                        one_third = tf.constant(1.0 / 3.0, dtype=tf.float64)
                        two_third = tf.constant(2.0 / 3.0, dtype=tf.float64)
                        ne = _clip_sc(one_third * ne + two_third * (ne2 + dt_t * r3[0]))
                        nnu = _clip_sc(one_third * nnu + two_third * (nnu2 + dt_t * r3[1]))
                        nns = _clip_sc(one_third * nns + two_third * (nns2 + dt_t * r3[2]))
                        np_i = _clip_sc(one_third * np_i + two_third * (np2 + dt_t * r3[3]))

                if cur_en_oob_frac > 0.0:
                    en_oob_time_s += dt
                t += dt
                step += 1

                need_sample = (sample_idx < n_out and t >= t_targets[sample_idx]) or (t >= t_end - 1.0e-18)
                if need_sample:
                    r_samp = _eval_rhs_sc_xla(ne, nnu, nns, np_i, _laser_point_rate(t), *sc_fields)
                    Ie, Inu, Ins, Ip = r_samp[4], r_samp[5], r_samp[6], r_samp[7]
                    dist_val = cur_distort
                    _record_sample(t, Ie, Inu, Ins, Ip, dist_val)
                    while sample_idx < n_out and t_targets[sample_idx] <= t:
                        sample_idx += 1

            while snap_idx < len(snap_targets) and t >= snap_targets[snap_idx]:
                key = f"{snap_targets[snap_idx] * 1e9:.2f} ns"
                snapshots[key] = {
                    "ne": ne.numpy().copy(),
                    "nnu": nnu.numpy().copy(),
                    "nns": nns.numpy().copy(),
                    "np": np_i.numpy().copy(),
                }
                snap_idx += 1

            if progress_callback is not None and (step % 50 == 0):
                progress_callback(min(1.0, t / t_end))

        # Final sample at t_end (uniform mode; space-charge mode already records at t >= t_end)
        if (not sc_enabled) and (len(time_hist) == 0 or time_hist[-1] < t_end - 1.0e-18):
            _record_sample(t, Ie, Inu, Ins, Ip, dist_val)

        time_arr = np.asarray(time_hist, dtype=np.float64)
        Ie_arr = np.asarray(Ie_hist, dtype=np.float64)
        Inu_arr = np.asarray(Inu_hist, dtype=np.float64)
        Ins_arr = np.asarray(Ins_hist, dtype=np.float64)
        Ip_arr = np.asarray(Ip_hist, dtype=np.float64)
        I_sato = Ie_arr + Inu_arr + Ins_arr + Ip_arr
        I_meas, V_meas = apply_rc_circuit_filter(time_arr, I_sato, tau_rc, cfg.circuit.r_load_ohm)

        ne_final_np = ne.numpy().copy()
        nnu_final_np = nnu.numpy().copy()
        nns_final_np = nns.numpy().copy()
        np_final_np = np_i.numpy().copy()
        clipped_carriers = float(clipped_acc.numpy())

        if gas_table is not None and en_oob_frac_max > 0.0:
            sev_note = (
                " [SEVERE: > 1% of cells exceeded tabulated E/N bounds]"
                if en_oob_frac_max > 0.01
                else ""
            )
            warnings.warn(
                f"Gas swarm table '{gas_table.name}' (source={gas_table.source!r}): local E/N "
                f"[{en_oob_min_td:.2f}, {en_oob_max_td:.2f}] Td left tabulated range "
                f"[{gas_table.en_min:.2f}, {gas_table.en_max:.2f}] Td "
                f"(peak out-of-range cell fraction = {en_oob_frac_max * 100:.2f}%, "
                f"total time out of range = {en_oob_time_s * 1e9:.2f} ns); clamped to table bounds.{sev_note}",
                UserWarning,
                stacklevel=2,
            )

        if gas_table is not None and col_oob_frac_max:
            details = []
            for cname, cfrac in sorted(col_oob_frac_max.items()):
                crng = (gas_table.column_ranges or {}).get(cname)
                rng_s = f"[{crng[0]:.2f}, {crng[1]:.2f}] Td" if crng else "column range"
                details.append(f"{cname} ({cfrac * 100:.2f}% peak cells outside {rng_s})")
            warnings.warn(
                f"Gas swarm table '{gas_table.name}' (source={gas_table.source!r}): per-column E/N "
                f"bounds exceeded during simulation: {'; '.join(details)}; clamped to column boundary.",
                UserWarning,
                stacklevel=2,
            )

        # Audit A03 F4: fixed_coefficients validity warning when peak field distortion > 10%
        fixed_coeff_validity_exceeded = bool(
            sc_enabled
            and cfg.space_charge.swarm_scaling_mode == "fixed_coefficients"
            and peak_distort > 0.10
        )
        if fixed_coeff_validity_exceeded:
            warnings.warn(
                f"Space-charge peak field distortion Delta E / E_0 = {peak_distort * 100:.2f}% > 10% "
                "in swarm_scaling_mode='fixed_coefficients'; constant nominal-field swarm coefficients "
                "are no longer physically valid. Switch to swarm_scaling_mode='field_dependent_table' "
                "with poisson_update_interval=1.",
                UserWarning,
                stacklevel=2,
            )

        # Audit E2 / Re-audit R2: estimate peak space-charge field distortion Delta E / E_0 across the run
        n_carriers_est = max(
            peak_carriers_est,
            float(np.sum(np_final_np * grid.cell_volumes)),
            float(np.sum((nnu_final_np + nns_final_np) * grid.cell_volumes)),
            float(np.sum(ne_final_np * grid.cell_volumes)),
            float(n0_cath * p_esc + n0_vol),
        )
        beam_area = np.pi * ((0.5 * cfg.laser.diameter_m) ** 2)
        est_sc_distortion = float(
            (E_CHARGE * n_carriers_est) / max(EPSILON_0 * beam_area * cfg.swarm.E0_vm, 1.0e-30)
        )
        if (not sc_enabled) and est_sc_distortion > 0.02:
            warnings.warn(
                f"Estimated space-charge field distortion Delta E / E_0 ≈ {est_sc_distortion * 100:.2f}% > 2% "
                "with space_charge.enabled=False. Consider enabling the 2D Poisson space-charge solver.",
                UserWarning,
                stacklevel=2,
            )

        return SimulationResult(
            time_s=time_arr,
            I_e=Ie_arr,
            I_nu=Inu_arr,
            I_ns=Ins_arr,
            I_p=Ip_arr,
            I_sato=I_sato,
            I_meas=I_meas,
            V_meas=V_meas,
            r_centers_m=grid.r_centers.copy(),
            z_centers_m=grid.z_centers.copy(),
            ne_final=ne_final_np,
            nnu_final=nnu_final_np,
            nns_final=nns_final_np,
            np_final=np_final_np,
            snapshots=snapshots,
            max_field_distortion_history=np.asarray(dist_hist, dtype=np.float64),
            peak_field_distortion=peak_distort,
            azimuthal_symmetry_warning=(has_volume_source and (peak_distort > 0.02)),
            E_r_final=Er_last.numpy().copy() if Er_last is not None else None,
            E_z_final=Ez_last.numpy().copy() if Ez_last is not None else None,
            phi_final=phi_last.numpy().copy() if phi_last is not None else None,
            wall_time_s=time.perf_counter() - t_wall0,
            n_steps=step,
            backend_used="tf_xla_cpu" if self.force_cpu else "tf_xla_gpu",
            p_esc_effective=p_esc,
            tau_rc_s=tau_rc,
            c_chamber_f=c_ch,
            total_injected_electrons=n0_cath * p_esc + n0_vol,
            metadata={
                "label": cfg.label,
                "nr": nr,
                "nz": nz,
                "excitation_mode": cfg.laser.excitation_mode,
                "clipped_carrier_count": clipped_carriers,
                "estimated_sc_field_distortion": est_sc_distortion,
                "en_out_of_range_fraction_max": float(en_oob_frac_max),
                "en_out_of_range_time_s": float(en_oob_time_s),
                "en_oob_exceeds_1pct": bool(en_oob_frac_max > 0.01),
                "column_oob_fractions_max": dict(col_oob_frac_max),
                "fixed_coeff_validity_exceeded": fixed_coeff_validity_exceeded,
                "manifest": build_run_manifest(cfg, "tf_xla_cpu" if self.force_cpu else "tf_xla_gpu"),
            },
        )
