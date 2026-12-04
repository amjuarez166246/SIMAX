"""
Vectorized GPU Multi-Parameter Sweep Engine (TensorFlow 2 XLA, float64).

Executes `B = batch_size` complete 2D axisymmetric TRT simulations SIMULTANEOUSLY
in a single fused 3D tensor layout `(B, Nr, Nz)` on CUDA GPU (with transparent CPU
XLA fallback), dramatically accelerating E/N, laser diameter D, FWHM, detachment,
or pressure parameter scans for experimental fitting at ICF-UNAM.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from shared.config import SimulationConfig, SimulationResult
from shared.constants import E_CHARGE
from shared.grid import CylindricalGrid
from shared.cathode import (
    radial_profile_fv_cells,
    transverse_chord_source_2d,
    compute_escape_probability,
    uv_laser_step_average,
)
from shared.circuit import rc_time_constant_s, apply_rc_circuit_filter
from shared.manifest import build_run_manifest
from cpu_version.tf_xla_solver import tf_compute_species_fluxes, tf_flux_divergence
from gpu_version.solver import detect_cuda_devices


def run_gpu_parameter_sweep(
    configs: List[SimulationConfig],
    progress_callback=None,
) -> List[SimulationResult]:
    """
    Run a batch of B SimulationConfig instances simultaneously on GPU via vectorized
    (B, Nr, Nz) XLA kernels. All configs in the batch must share the same (nr, nz, gap_d_cm,
    r_max_cm, r_elec_cm) grid geometry while varying laser diameter D, FWHM, N_0,
    alpha, eta, delta, sigma, v_e, v_i, D_L, D_T, R_load, or C_stray.
    """
    if len(configs) == 0:
        return []
    if len(configs) == 1:
        from gpu_version.solver import run_gpu_simulation
        return [run_gpu_simulation(configs[0], progress_callback=progress_callback)]

    import tensorflow as tf
    gpus = detect_cuda_devices()
    has_gpu = len(gpus) > 0
    t_wall0 = time.perf_counter()

    B = len(configs)
    base = configs[0]
    for idx, cfg in enumerate(configs):
        cfg.validate()
        if cfg.space_charge.enabled:
            raise ValueError(
                f"Batch sweep config[{idx}] has space_charge.enabled=True, which is not supported "
                "by run_gpu_parameter_sweep. Run single-simulation solver instead."
            )
        if cfg.laser.back_diffusion_model == "robin" or cfg.laser.enable_robin_sink:
            raise ValueError(
                f"Batch sweep config[{idx}] uses robin cathode back-diffusion sink, which is not "
                "supported by run_gpu_parameter_sweep. Use 'ideal' or 'thomson_loeb', or run single solver."
            )
        if cfg.numerics.time_integrator != "ssprk2":
            raise ValueError(
                f"Batch sweep config[{idx}] requested time_integrator={cfg.numerics.time_integrator!r}, "
                "but run_gpu_parameter_sweep only supports 'ssprk2'."
            )
        if cfg.laser.effective_volume_n0 > 0.0 and cfg.mesh.refine_z_around_z0:
            raise ValueError(
                f"Batch sweep config[{idx}] has transverse/hybrid volume source with refine_z_around_z0=True, "
                "which is not supported in uniform-z batch sweeps (set refine_z_around_z0=False or run single solver)."
            )
        if (cfg.mesh.nr != base.mesh.nr) or (cfg.mesh.nz != base.mesh.nz) or (
            abs(cfg.mesh.gap_d_cm - base.mesh.gap_d_cm) > 1e-12
        ):
            raise ValueError("All configs in a GPU batch sweep must share identical (nr, nz, gap_d_cm).")
        if abs(cfg.mesh.r_max_cm - base.mesh.r_max_cm) > 1e-12:
            raise ValueError("All configs in a GPU batch sweep must share identical r_max_cm.")
        if abs(cfg.mesh.r_elec_cm - base.mesh.r_elec_cm) > 1e-12:
            raise ValueError("All configs in a GPU batch sweep must share identical r_elec_cm.")
        if abs(cfg.mesh.beta_stretch - base.mesh.beta_stretch) > 1e-12:
            raise ValueError("All configs in a GPU batch sweep must share identical beta_stretch.")
        if abs(cfg.mesh.n_core_frac - base.mesh.n_core_frac) > 1e-12 or (
            cfg.mesh.n_core_override != base.mesh.n_core_override
        ):
            raise ValueError("All configs in a GPU batch sweep must share identical radial core zoning.")
        if cfg.mesh.outer_radial_bc != base.mesh.outer_radial_bc:
            raise ValueError("All configs in a GPU batch sweep must share identical outer_radial_bc.")
        if cfg.mesh.positive_ion_anode_bc != base.mesh.positive_ion_anode_bc:
            raise ValueError("All configs in a GPU batch sweep must share identical positive_ion_anode_bc.")
        if cfg.numerics.flux_scheme != base.numerics.flux_scheme:
            raise ValueError("All configs in a GPU batch sweep must share identical flux_scheme.")
        if cfg.swarm.reaction_mode != base.swarm.reaction_mode:
            raise ValueError("All configs in a GPU batch sweep must share identical reaction_mode.")

    grid = CylindricalGrid(base.mesh, base.laser.diameter_m)
    nr, nz = grid.nr, grid.nz
    scheme_map = {"sg_muscl": 0, "muscl_koren": 1, "muscl_vanleer": 2, "scharfetter_gummel": 3}
    scheme_id = scheme_map[base.numerics.flux_scheme]
    reaction_mode = 0 if base.swarm.reaction_mode == "flux_coupled_2007" else 1
    outer_r_abs = base.mesh.outer_radial_bc == "absorbing"
    pos_ion_anode_bc = 0 if base.mesh.positive_ion_anode_bc == "absorbing" else 1

    # Assemble per-batch parameters into (B, 1, 1) tensors
    ve_b = np.array([c.swarm.ve_ms for c in configs], dtype=np.float64)
    vnu_b = np.array([c.swarm.vnu_ms for c in configs], dtype=np.float64)
    vns_b = np.array([c.swarm.vns_ms for c in configs], dtype=np.float64)
    vp_b = np.array([c.swarm.vp_ms for c in configs], dtype=np.float64)

    al_b = np.array([c.swarm.alpha_m1 for c in configs], dtype=np.float64)
    et_b = np.array([c.swarm.eta_m1 for c in configs], dtype=np.float64)
    dl_b = np.array([c.swarm.delta_m1 for c in configs], dtype=np.float64)
    sg_b = np.array([c.swarm.sigma_m1 for c in configs], dtype=np.float64)

    DLe_b = np.array([c.swarm.DL_e_m2s for c in configs], dtype=np.float64)
    DTe_b = np.array([c.swarm.DT_e_m2s for c in configs], dtype=np.float64)
    DLnu_b = np.array([c.swarm.DL_nu_m2s for c in configs], dtype=np.float64)
    DTnu_b = np.array([c.swarm.DT_nu_m2s for c in configs], dtype=np.float64)
    DLns_b = np.array([c.swarm.DL_ns_m2s for c in configs], dtype=np.float64)
    DTns_b = np.array([c.swarm.DT_ns_m2s for c in configs], dtype=np.float64)
    DLp_b = np.array([c.swarm.DL_p_m2s for c in configs], dtype=np.float64)
    DTp_b = np.array([c.swarm.DT_p_m2s for c in configs], dtype=np.float64)

    sr_batch = np.zeros((B, nr), dtype=np.float64)
    srz_batch = np.zeros((B, nr, nz), dtype=np.float64)
    p_esc_b = np.zeros(B, dtype=np.float64)
    n0_pesc_b = np.zeros(B, dtype=np.float64)
    n0_vol_b = np.zeros(B, dtype=np.float64)
    gamma_i_b = np.array([c.laser.secondary_emission_gamma_i for c in configs], dtype=np.float64)
    ne_init = np.zeros((B, nr, nz), dtype=np.float64)
    np_init = np.zeros((B, nr, nz), dtype=np.float64)

    for b_idx, c in enumerate(configs):
        pe, _, _ = compute_escape_probability(c.laser, c.swarm)
        p_esc_b[b_idx] = pe
        n0_pesc_b[b_idx] = c.laser.effective_cathode_n0 * pe
        n0_vol_b[b_idx] = c.laser.effective_volume_n0
        sr_batch[b_idx, :] = radial_profile_fv_cells(grid, c.laser.diameter_m)
        if n0_vol_b[b_idx] > 0.0:
            srz_batch[b_idx, :, :] = transverse_chord_source_2d(
                grid, c.laser.diameter_m, c.laser.z0_m, ionization_order_m=c.laser.ionization_order_m
            )
        if c.laser.pulse_type == "dirac_delta":
            if n0_pesc_b[b_idx] > 0.0:
                ne_init[b_idx, :, 0] += (n0_pesc_b[b_idx] * sr_batch[b_idx, :]) / grid.dz_arr[0]
            if n0_vol_b[b_idx] > 0.0:
                ne_init[b_idx] += n0_vol_b[b_idx] * srz_batch[b_idx]
                np_init[b_idx] += n0_vol_b[b_idx] * srz_batch[b_idx]

    # Convert to TF float64 tensors
    dz_arr_t = tf.constant(grid.dz_arr, dtype=tf.float64)
    dz_centers_t = tf.constant(grid.dz_centers, dtype=tf.float64)
    inv_dz_arr_t = tf.constant(1.0 / grid.dz_arr, dtype=tf.float64)
    dr_last_t = tf.constant(grid.dr[-1], dtype=tf.float64)
    dr_centers_t = tf.constant(grid.dr_centers if nr > 1 else np.array([1.0]), dtype=tf.float64)
    r_faces_t = tf.constant(grid.r_faces, dtype=tf.float64)
    inv_r_dr_t = tf.constant(1.0 / (grid.r_centers * grid.dr), dtype=tf.float64)
    ca_dz_t = tf.constant((grid.collector_areas[:, None] * grid.dz_arr[None, :])[None, :, :], dtype=tf.float64)
    e_over_d_t = tf.constant(E_CHARGE / grid.d, dtype=tf.float64)

    def _bcast_zf(arr):
        return tf.broadcast_to(tf.constant(arr.reshape(B, 1, 1), dtype=tf.float64), [B, nr, nz + 1])

    def _bcast_rf(arr):
        return tf.broadcast_to(tf.constant(arr.reshape(B, 1, 1), dtype=tf.float64), [B, nr + 1, nz])

    vz_e = _bcast_zf(ve_b)
    vz_nu = _bcast_zf(vnu_b)
    vz_ns = _bcast_zf(vns_b)
    vz_p = _bcast_zf(-vp_b)
    zeros_rf = tf.zeros([B, nr + 1, nz], dtype=tf.float64)

    Dzz_e, Drr_e = _bcast_zf(DLe_b), _bcast_rf(DTe_b)
    Dzz_nu, Drr_nu = _bcast_zf(DLnu_b), _bcast_rf(DTnu_b)
    Dzz_ns, Drr_ns = _bcast_zf(DLns_b), _bcast_rf(DTns_b)
    Dzz_p, Drr_p = _bcast_zf(DLp_b), _bcast_rf(DTp_b)

    al_t = tf.constant(al_b.reshape(B, 1, 1), dtype=tf.float64)
    et_t = tf.constant(et_b.reshape(B, 1, 1), dtype=tf.float64)
    dl_t = tf.constant(dl_b.reshape(B, 1, 1), dtype=tf.float64)
    sg_t = tf.constant(sg_b.reshape(B, 1, 1), dtype=tf.float64)
    vem_t = tf.constant(ve_b.reshape(B, 1, 1), dtype=tf.float64)
    vnum_t = tf.constant(vnu_b.reshape(B, 1, 1), dtype=tf.float64)
    sr_t = tf.constant(sr_batch, dtype=tf.float64)
    srz_t = tf.constant(srz_batch, dtype=tf.float64)
    n0_pesc_t = tf.constant(n0_pesc_b.reshape(B, 1), dtype=tf.float64)
    n0_vol_t = tf.constant(n0_vol_b.reshape(B, 1, 1), dtype=tf.float64)
    gamma_i_t = tf.constant(gamma_i_b.reshape(B, 1), dtype=tf.float64)

    def _rhs_batch(ne, nnu, nns, np_i, st_vec):
        gz_p, gr_p = tf_compute_species_fluxes(
            tf, np_i, vz_p, zeros_rf, Dzz_p, Drr_p, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
            2, sr_t, pos_ion_anode_bc, outer_r_abs, scheme_id,
        )
        cath_e = n0_pesc_t * sr_t * tf.reshape(st_vec, [B, 1]) + gamma_i_t * tf.abs(gz_p[:, :, 0])
        gz_e, gr_e = tf_compute_species_fluxes(
            tf, ne, vz_e, zeros_rf, Dzz_e, Drr_e, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
            0, cath_e, 0, outer_r_abs, scheme_id,
        )
        gz_nu, gr_nu = tf_compute_species_fluxes(
            tf, nnu, vz_nu, zeros_rf, Dzz_nu, Drr_nu, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
            1, sr_t, 0, outer_r_abs, scheme_id,
        )
        gz_ns, gr_ns = tf_compute_species_fluxes(
            tf, nns, vz_ns, zeros_rf, Dzz_ns, Drr_ns, dz_arr_t, dz_centers_t, dr_last_t, dr_centers_t,
            1, sr_t, 0, outer_r_abs, scheme_id,
        )
        div_e = tf_flux_divergence(tf, gz_e, gr_e, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
        div_nu = tf_flux_divergence(tf, gz_nu, gr_nu, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
        div_ns = tf_flux_divergence(tf, gz_ns, gr_ns, r_faces_t, inv_r_dr_t, inv_dz_arr_t)
        div_p = tf_flux_divergence(tf, gz_p, gr_p, r_faces_t, inv_r_dr_t, inv_dz_arr_t)

        if reaction_mode == 0:
            rate_e = 0.5 * (gz_e[:, :, :-1] + gz_e[:, :, 1:])
            rate_nu = 0.5 * (gz_nu[:, :, :-1] + gz_nu[:, :, 1:])
            rate_e = tf.where(tf.logical_and(rate_e < 0.0, ne <= 0.0), tf.zeros_like(rate_e), rate_e)
            rate_nu = tf.where(tf.logical_and(rate_nu < 0.0, nnu <= 0.0), tf.zeros_like(rate_nu), rate_nu)
        else:
            rate_e = vem_t * ne
            rate_nu = vnum_t * nnu

        vol_src = n0_vol_t * tf.reshape(st_vec, [B, 1, 1]) * srz_t
        rhs_e = -div_e + (al_t - et_t) * rate_e + dl_t * rate_nu + vol_src
        rhs_nu = -div_nu + et_t * rate_e - (dl_t + sg_t) * rate_nu
        rhs_ns = -div_ns + sg_t * rate_nu
        rhs_p = -div_p + al_t * rate_e + vol_src

        Ie = e_over_d_t * tf.reduce_sum(0.5 * (gz_e[:, :, :-1] + gz_e[:, :, 1:]) * ca_dz_t, axis=[1, 2])
        Inu = e_over_d_t * tf.reduce_sum(0.5 * (gz_nu[:, :, :-1] + gz_nu[:, :, 1:]) * ca_dz_t, axis=[1, 2])
        Ins = e_over_d_t * tf.reduce_sum(0.5 * (gz_ns[:, :, :-1] + gz_ns[:, :, 1:]) * ca_dz_t, axis=[1, 2])
        Ip = -e_over_d_t * tf.reduce_sum(0.5 * (gz_p[:, :, :-1] + gz_p[:, :, 1:]) * ca_dz_t, axis=[1, 2])
        return rhs_e, rhs_nu, rhs_ns, rhs_p, Ie, Inu, Ins, Ip

    z0_f64 = tf.constant(0.0, dtype=tf.float64)

    @tf.function(jit_compile=True)
    def _step_batch_xla(ne, nnu, nns, np_i, dt, st_vec):
        r1 = _rhs_batch(ne, nnu, nns, np_i, st_vec)
        ne1 = tf.maximum(z0_f64, ne + dt * r1[0])
        nnu1 = tf.maximum(z0_f64, nnu + dt * r1[1])
        nns1 = tf.maximum(z0_f64, nns + dt * r1[2])
        np1 = tf.maximum(z0_f64, np_i + dt * r1[3])
        r2 = _rhs_batch(ne1, nnu1, nns1, np1, st_vec)
        ne_n = tf.maximum(z0_f64, 0.5 * (ne + ne1 + dt * r2[0]))
        nnu_n = tf.maximum(z0_f64, 0.5 * (nnu + nnu1 + dt * r2[1]))
        nns_n = tf.maximum(z0_f64, 0.5 * (nns + nns1 + dt * r2[2]))
        np_n = tf.maximum(z0_f64, 0.5 * (np_i + np1 + dt * r2[3]))
        return ne_n, nnu_n, nns_n, np_n, r1[4], r1[5], r1[6], r1[7]

    # Global safe CFL dt across all B runs
    min_dr = grid.min_dr if nr > 1 else grid.dz
    dt_adv = base.numerics.cfl * grid.dz / max(float(np.max(ve_b)), 1.0)
    D_zmax = max(float(np.max(DLe_b)), float(np.max(DLp_b)), float(np.max(DLnu_b)), 0.0)
    D_rmax = max(float(np.max(DTe_b)), float(np.max(DTp_b)), float(np.max(DTnu_b)), 0.0) if nr > 1 else 0.0
    diff_rate = (D_zmax / (grid.dz ** 2)) + (D_rmax / (min_dr ** 2) if nr > 1 else 0.0)
    dt_diff = 0.22 / diff_rate if diff_rate > 0.0 else np.inf
    r_rate = max(float(np.max((al_b + et_b) * ve_b)), float(np.max((dl_b + sg_b) * vnu_b)), 0.0)
    dt_react = 0.35 / r_rate if r_rate > 0.0 else np.inf
    dt_base = min(dt_adv, dt_diff, dt_react)

    t_end = max(c.numerics.t_end_s for c in configs)
    n_out = max(10, int(base.numerics.output_samples))
    t_targets = np.linspace(0.0, t_end, n_out, dtype=np.float64)
    sample_idx = 0

    ne = tf.constant(ne_init, dtype=tf.float64)
    nnu = tf.zeros([B, nr, nz], dtype=tf.float64)
    nns = tf.zeros([B, nr, nz], dtype=tf.float64)
    np_i = tf.constant(np_init, dtype=tf.float64)

    time_hist, Ie_hist, Inu_hist, Ins_hist, Ip_hist = [], [], [], [], []
    t = 0.0
    step = 0

    while t < t_end - 1.0e-18:
        dt = min(dt_base, t_end - t)
        if dt <= 1.0e-22:
            break
        st_np = np.array([
            uv_laser_step_average(t, t + dt, c.laser.t0_s) if c.laser.pulse_type == "uv_laser_eq7" else 0.0
            for c in configs
        ], dtype=np.float64)
        ne, nnu, nns, np_i, Ie, Inu, Ins, Ip = _step_batch_xla(
            ne, nnu, nns, np_i,
            tf.constant(dt, dtype=tf.float64),
            tf.constant(st_np, dtype=tf.float64),
        )
        if sample_idx < n_out and (t >= t_targets[sample_idx] or step == 0):
            time_hist.append(t)
            Ie_hist.append(Ie.numpy().copy())
            Inu_hist.append(Inu.numpy().copy())
            Ins_hist.append(Ins.numpy().copy())
            Ip_hist.append(Ip.numpy().copy())
            while sample_idx < n_out and t_targets[sample_idx] <= t:
                sample_idx += 1
        t += dt
        step += 1
        if progress_callback is not None and (step % 50 == 0):
            progress_callback(min(1.0, t / t_end))

    time_arr = np.asarray(time_hist, dtype=np.float64)
    Ie_mat = np.asarray(Ie_hist, dtype=np.float64)    # (Nt, B)
    Inu_mat = np.asarray(Inu_hist, dtype=np.float64)
    Ins_mat = np.asarray(Ins_hist, dtype=np.float64)
    Ip_mat = np.asarray(Ip_hist, dtype=np.float64)

    ne_np = ne.numpy()
    nnu_np = nnu.numpy()
    nns_np = nns.numpy()
    np_np = np_i.numpy()
    wall_total = time.perf_counter() - t_wall0

    results: List[SimulationResult] = []
    for b_idx, c in enumerate(configs):
        tau_rc, c_ch = rc_time_constant_s(c.circuit, grid.r_elec, grid.d)
        I_sato = Ie_mat[:, b_idx] + Inu_mat[:, b_idx] + Ins_mat[:, b_idx] + Ip_mat[:, b_idx]
        I_meas, V_meas = apply_rc_circuit_filter(time_arr, I_sato, tau_rc, c.circuit.r_load_ohm)
        results.append(
            SimulationResult(
                time_s=time_arr.copy(),
                I_e=Ie_mat[:, b_idx].copy(),
                I_nu=Inu_mat[:, b_idx].copy(),
                I_ns=Ins_mat[:, b_idx].copy(),
                I_p=Ip_mat[:, b_idx].copy(),
                I_sato=I_sato,
                I_meas=I_meas,
                V_meas=V_meas,
                r_centers_m=grid.r_centers.copy(),
                z_centers_m=grid.z_centers.copy(),
                ne_final=ne_np[b_idx].copy(),
                nnu_final=nnu_np[b_idx].copy(),
                nns_final=nns_np[b_idx].copy(),
                np_final=np_np[b_idx].copy(),
                wall_time_s=wall_total,
                n_steps=step,
                backend_used=f"gpu_batch_xla ({'CUDA' if has_gpu else 'CPU-fallback'}, B={B})",
                p_esc_effective=float(p_esc_b[b_idx]),
                tau_rc_s=tau_rc,
                c_chamber_f=c_ch,
                total_injected_electrons=float(n0_pesc_b[b_idx]),
                metadata={
                    "label": c.label,
                    "batch_index": b_idx,
                    "batch_size": B,
                    "manifest": build_run_manifest(
                        c, f"gpu_batch_xla ({'CUDA' if has_gpu else 'CPU-fallback'}, B={B})"
                    ),
                },
            )
        )
    return results
