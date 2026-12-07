"""
Production CPU 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Solver.

Tuned for ASUS Zenbook DUO UX8407 (Intel Core Ultra 9 386H, 16 threads, 32 GB RAM):
  - Default fast backend: Numba (@njit(parallel=True)) float64 finite-volume solver
    with exact DST-II/DST-I + batched Thomas 2D cylindrical Poisson coupling.
  - Secondary backend: TensorFlow 2 XLA (@tf.function(jit_compile=True)) 16-thread CPU.
  - SSPRK2 / SSPRK3 adaptive CFL time integration (CFL <= 0.45).
  - Multi-rate ion sub-cycling + automatic post-electron ionic acceleration.
  - Exact hardware guardrails (Green <= 512x1024, Amber <= 1024x2048, Red > 1024x2048).
"""

from __future__ import annotations

import time
import warnings
from typing import Callable, Dict, Optional
import numpy as np
from numba import set_num_threads, get_num_threads

from shared.config import SimulationConfig, SimulationResult
from shared.constants import E_CHARGE, EPSILON_0, VM2_TO_TD
from shared.grid import CylindricalGrid, assess_hardware_mesh
from shared.cathode import (
    radial_profile_fv_cells,
    transverse_chord_source_2d,
    compute_escape_probability,
    compute_cathode_electron_flux,
    uv_laser_pulse_eq7,
    uv_laser_step_average,
)
from shared.circuit import rc_time_constant_s, apply_rc_circuit_filter
from shared.manifest import build_run_manifest
from shared.swarm_presets import get_gas_table

from cpu_version.poisson_cpu import CylindricalPoissonCPU
from cpu_version.numba_kernels import (
    compute_species_fluxes_2d,
    compute_flux_divergence_2d,
    compute_reactions_2d,
    build_anisotropic_tensor_faces,
    sato_current_numba,
)


class TRT2DCPUSolver:
    """
    2D Axisymmetric (r, z) Pulsed Townsend Finite-Volume Solver (CPU Edition).
    """

    def __init__(self, config: SimulationConfig):
        config.validate()
        self.config = config
        is_transverse = config.laser.excitation_mode in ("transverse_volume", "hybrid_volume_cathode")
        self.grid = CylindricalGrid(
            config.mesh,
            config.laser.diameter_m,
            z0_m=config.laser.z0_m if is_transverse else None,
            refine_z=is_transverse,
        )

        # Enforce ASUS Zenbook DUO UX8407 hardware guardrails
        self.assessment = assess_hardware_mesh(
            config.mesh,
            config.swarm,
            config.numerics,
            space_charge_enabled=config.space_charge.enabled,
            target="cpu",
        )
        if self.assessment.requires_confirmation and not config.numerics.allow_large_mesh:
            raise RuntimeError(
                f"Hardware mesh guardrail triggered: {self.assessment.message}. "
                "Confirm override by setting numerics.allow_large_mesh=True."
            )

        # Configure Numba thread pool safely (clamped to available logical cores)
        try:
            max_t = get_num_threads()
            set_num_threads(max(1, min(int(config.numerics.num_threads), max_t)))
        except Exception:
            pass

    def run(self, progress_callback: Optional[Callable[[float], None]] = None) -> SimulationResult:
        """Execute the 2D axisymmetric TRT simulation using the configured CPU backend."""
        if self.config.numerics.backend == "tf_xla_cpu":
            from cpu_version.tf_xla_solver import TRT2DTFXLACPU
            return TRT2DTFXLACPU(self.config, force_cpu=True).run(progress_callback=progress_callback)
        return self._run_numba(progress_callback=progress_callback)

    def _run_numba(self, progress_callback: Optional[Callable[[float], None]] = None) -> SimulationResult:
        cfg = self.config
        grid = self.grid
        nr, nz = grid.nr, grid.nz
        t_wall0 = time.perf_counter()

        p_esc, _, v_th = compute_escape_probability(cfg.laser, cfg.swarm)
        sr_cells = radial_profile_fv_cells(grid, cfg.laser.diameter_m)
        n0_cath = cfg.laser.effective_cathode_n0
        n0_vol = cfg.laser.effective_volume_n0
        has_volume_source = n0_vol > 0.0
        s_rz = (
            transverse_chord_source_2d(
                grid, cfg.laser.diameter_m, cfg.laser.z0_m, ionization_order_m=cfg.laser.ionization_order_m
            )
            if has_volume_source
            else np.zeros((nr, nz), dtype=np.float64)
        )
        tau_rc, c_ch = rc_time_constant_s(cfg.circuit, grid.r_elec, grid.d)

        scheme_map = {
            "sg_muscl": 0,
            "muscl_koren": 1,
            "muscl_vanleer": 2,
            "scharfetter_gummel": 3,
        }
        scheme_id = scheme_map[cfg.numerics.flux_scheme]
        reaction_mode = 0 if cfg.swarm.reaction_mode == "flux_coupled_2007" else 1
        outer_r_abs = 1 if cfg.mesh.outer_radial_bc == "absorbing" else 0
        pos_ion_anode_bc = 0 if cfg.mesh.positive_ion_anode_bc == "absorbing" else 1
        sc_enabled = cfg.space_charge.enabled
        use_ssprk3 = cfg.numerics.time_integrator == "ssprk3"

        # Allocate float64 species state arrays and RK scratch buffers
        ne = np.zeros((nr, nz), dtype=np.float64)
        nnu = np.zeros((nr, nz), dtype=np.float64)
        nns = np.zeros((nr, nz), dtype=np.float64)
        np_i = np.zeros((nr, nz), dtype=np.float64)

        if cfg.laser.pulse_type == "dirac_delta":
            if n0_cath > 0.0:
                ne[:, 0] += (n0_cath * p_esc * sr_cells) / grid.dz_arr[0]
            if has_volume_source:
                # Symmetric charge-neutral electron-ion pair creation
                ne += n0_vol * s_rz
                np_i += n0_vol * s_rz

        # Scratch RK stages
        ne1 = np.empty_like(ne)
        nnu1 = np.empty_like(nnu)
        nns1 = np.empty_like(nns)
        np1 = np.empty_like(np_i)
        ne2 = np.empty_like(ne)
        nnu2 = np.empty_like(nnu)
        nns2 = np.empty_like(nns)
        np2 = np.empty_like(np_i)

        # Flux arrays
        gz_e = np.zeros((nr, nz + 1), dtype=np.float64)
        gr_e = np.zeros((nr + 1, nz), dtype=np.float64)
        gz_nu = np.zeros((nr, nz + 1), dtype=np.float64)
        gr_nu = np.zeros((nr + 1, nz), dtype=np.float64)
        gz_ns = np.zeros((nr, nz + 1), dtype=np.float64)
        gr_ns = np.zeros((nr + 1, nz), dtype=np.float64)
        gz_p = np.zeros((nr, nz + 1), dtype=np.float64)
        gr_p = np.zeros((nr + 1, nz), dtype=np.float64)

        div_e = np.zeros((nr, nz), dtype=np.float64)
        div_nu = np.zeros((nr, nz), dtype=np.float64)
        div_ns = np.zeros((nr, nz), dtype=np.float64)
        div_p = np.zeros((nr, nz), dtype=np.float64)

        se = np.zeros((nr, nz), dtype=np.float64)
        snu = np.zeros((nr, nz), dtype=np.float64)
        sns = np.zeros((nr, nz), dtype=np.float64)
        sp = np.zeros((nr, nz), dtype=np.float64)

        # Field & transport arrays
        E0_mag = max(cfg.swarm.E0_vm, 1.0e-30)
        E0_z = -E0_mag
        N_m3 = cfg.swarm.gas_density_m3
        mu_e = cfg.swarm.ve_ms / E0_mag
        mu_nu = cfg.swarm.vnu_ms / E0_mag
        mu_ns = cfg.swarm.vns_ms / E0_mag
        mu_p = cfg.swarm.vp_ms / E0_mag

        vz_e = np.full((nr, nz + 1), cfg.swarm.ve_ms, dtype=np.float64)
        vr_e = np.zeros((nr + 1, nz), dtype=np.float64)
        vz_nu = np.full((nr, nz + 1), cfg.swarm.vnu_ms, dtype=np.float64)
        vr_nu = np.zeros((nr + 1, nz), dtype=np.float64)
        vz_ns = np.full((nr, nz + 1), cfg.swarm.vns_ms, dtype=np.float64)
        vr_ns = np.zeros((nr + 1, nz), dtype=np.float64)
        vz_p = np.full((nr, nz + 1), -cfg.swarm.vp_ms, dtype=np.float64)
        vr_p = np.zeros((nr + 1, nz), dtype=np.float64)

        Dzz_e = np.full((nr, nz + 1), cfg.swarm.DL_e_m2s, dtype=np.float64)
        Drr_e = np.full((nr + 1, nz), cfg.swarm.DT_e_m2s, dtype=np.float64)
        Drz_e_zf = np.zeros((nr, nz + 1), dtype=np.float64)
        Drz_e_rf = np.zeros((nr + 1, nz), dtype=np.float64)

        Dzz_nu = np.full((nr, nz + 1), cfg.swarm.DL_nu_m2s, dtype=np.float64)
        Drr_nu = np.full((nr + 1, nz), cfg.swarm.DT_nu_m2s, dtype=np.float64)
        Drz_nu_zf = np.zeros((nr, nz + 1), dtype=np.float64)
        Drz_nu_rf = np.zeros((nr + 1, nz), dtype=np.float64)

        Dzz_ns = np.full((nr, nz + 1), cfg.swarm.DL_ns_m2s, dtype=np.float64)
        Drr_ns = np.full((nr + 1, nz), cfg.swarm.DT_ns_m2s, dtype=np.float64)
        Drz_ns_zf = np.zeros((nr, nz + 1), dtype=np.float64)
        Drz_ns_rf = np.zeros((nr + 1, nz), dtype=np.float64)

        Dzz_p = np.full((nr, nz + 1), cfg.swarm.DL_p_m2s, dtype=np.float64)
        Drr_p = np.full((nr + 1, nz), cfg.swarm.DT_p_m2s, dtype=np.float64)
        Drz_p_zf = np.zeros((nr, nz + 1), dtype=np.float64)
        Drz_p_rf = np.zeros((nr + 1, nz), dtype=np.float64)

        alpha_c = np.full((nr, nz), cfg.swarm.alpha_m1, dtype=np.float64)
        eta_c = np.full((nr, nz), cfg.swarm.eta_m1, dtype=np.float64)
        delta_c = np.full((nr, nz), cfg.swarm.delta_m1, dtype=np.float64)
        sigma_c = np.full((nr, nz), cfg.swarm.sigma_m1, dtype=np.float64)
        ve_mag_c = np.full((nr, nz), cfg.swarm.ve_ms, dtype=np.float64)
        vnu_mag_c = np.full((nr, nz), cfg.swarm.vnu_ms, dtype=np.float64)
        ehat_r_c = np.zeros((nr, nz), dtype=np.float64)
        ehat_z_c = np.full((nr, nz), -1.0, dtype=np.float64)

        DL_e_c = np.full((nr, nz), cfg.swarm.DL_e_m2s, dtype=np.float64)
        DT_e_c = np.full((nr, nz), cfg.swarm.DT_e_m2s, dtype=np.float64)
        DL_nu_c = np.full((nr, nz), cfg.swarm.DL_nu_m2s, dtype=np.float64)
        DT_nu_c = np.full((nr, nz), cfg.swarm.DT_nu_m2s, dtype=np.float64)
        DL_ns_c = np.full((nr, nz), cfg.swarm.DL_ns_m2s, dtype=np.float64)
        DT_ns_c = np.full((nr, nz), cfg.swarm.DT_ns_m2s, dtype=np.float64)
        DL_p_c = np.full((nr, nz), cfg.swarm.DL_p_m2s, dtype=np.float64)
        DT_p_c = np.full((nr, nz), cfg.swarm.DT_p_m2s, dtype=np.float64)

        zero_cath = np.zeros(nr, dtype=np.float64)
        dr_centers_safe = grid.dr_centers if nr > 1 else np.array([1.0], dtype=np.float64)

        # Space-charge Poisson solver & optional gas swarm table
        poisson = CylindricalPoissonCPU(grid, cfg.swarm.E0_vm * grid.d) if sc_enabled else None
        gas_table = None
        if sc_enabled and cfg.space_charge.swarm_scaling_mode == "field_dependent_table":
            gname = cfg.space_charge.gas_table_name or cfg.swarm.gas_name
            gas_table = get_gas_table(gname)

        has_cross_diff = 1 if (sc_enabled and nr > 1) else 0
        phi_last = None
        Er_last = None
        Ez_last = None
        cur_distort = 0.0
        peak_distort = 0.0
        cur_en_oob_frac = 0.0
        en_oob_frac_max = 0.0
        en_oob_time_s = 0.0
        en_oob_min_td = np.inf
        en_oob_max_td = -np.inf
        col_oob_frac_max: Dict[str, float] = {}

        def _update_fields_and_coeffs(ne_s, nnu_s, nns_s, np_s):
            nonlocal phi_last, Er_last, Ez_last, cur_distort, peak_distort
            nonlocal cur_en_oob_frac, en_oob_frac_max, en_oob_min_td, en_oob_max_td
            phi_t, Er_f, Ez_f, Er_c, Ez_c, dist = poisson.solve_from_densities(ne_s, nnu_s, nns_s, np_s)
            phi_last, Er_last, Ez_last = phi_t, Er_c, Ez_c
            cur_distort = dist
            if dist > peak_distort:
                peak_distort = dist

            E_mag_c = np.sqrt(Er_c * Er_c + Ez_c * Ez_c)
            E_safe = np.maximum(E_mag_c, 1.0e-30)
            ehat_r_c[:] = Er_c / E_safe
            ehat_z_c[:] = Ez_c / E_safe

            if gas_table is not None:
                en_local = (E_mag_c / N_m3) * VM2_TO_TD
                vals = gas_table.evaluate_si(
                    en_local, N_m3, warn_out_of_range=False, pressure_torr=cfg.swarm.pressure_torr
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
                alpha_c[:] = vals["alpha"]
                eta_c[:] = vals["eta"]
                if "delta" in vals:
                    delta_c[:] = vals["delta"]
                if "sigma" in vals:
                    sigma_c[:] = vals["sigma"]
                ve_mag_c[:] = vals["ve"]
                vnu_mag_c[:] = vals["vnu"]
                DL_e_c[:] = vals["DL_e"]
                DT_e_c[:] = vals["DT_e"]

                # Compute local mobilities and interpolate to faces
                mu_e_c = vals["ve"] / E_safe
                mu_nu_c = vals["vnu"] / E_safe
                mu_ns_c = vals["vns"] / E_safe
                mu_p_c = vals["vp"] / E_safe

                def _face_v(mu_c, sign, vz_out, vr_out):
                    vz_out[:, 0] = sign * mu_c[:, 0] * Ez_f[:, 0]
                    vz_out[:, -1] = sign * mu_c[:, -1] * Ez_f[:, -1]
                    vz_out[:, 1:-1] = sign * 0.5 * (mu_c[:, :-1] + mu_c[:, 1:]) * Ez_f[:, 1:-1]
                    if nr > 1:
                        vr_out[0, :] = 0.0
                        vr_out[-1, :] = 0.0
                        vr_out[1:-1, :] = sign * 0.5 * (mu_c[:-1, :] + mu_c[1:, :]) * Er_f[1:-1, :]

                _face_v(mu_e_c, -1.0, vz_e, vr_e)
                _face_v(mu_nu_c, -1.0, vz_nu, vr_nu)
                _face_v(mu_ns_c, -1.0, vz_ns, vr_ns)
                _face_v(mu_p_c, +1.0, vz_p, vr_p)
            else:
                ve_mag_c[:] = mu_e * E_mag_c
                vnu_mag_c[:] = mu_nu * E_mag_c
                vz_e[:] = -mu_e * Ez_f
                vr_e[:] = -mu_e * Er_f
                vz_nu[:] = -mu_nu * Ez_f
                vr_nu[:] = -mu_nu * Er_f
                vz_ns[:] = -mu_ns * Ez_f
                vr_ns[:] = -mu_ns * Er_f
                vz_p[:] = mu_p * Ez_f
                vr_p[:] = mu_p * Er_f

            # Rotate anisotropic diffusion tensors along local E
            if cfg.swarm.DL_e_m2s > 0.0 or cfg.swarm.DT_e_m2s > 0.0 or gas_table is not None:
                build_anisotropic_tensor_faces(Er_f, Ez_f, DL_e_c, DT_e_c, Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf)
            if cfg.swarm.DL_nu_m2s > 0.0 or cfg.swarm.DT_nu_m2s > 0.0:
                build_anisotropic_tensor_faces(Er_f, Ez_f, DL_nu_c, DT_nu_c, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf)
            if cfg.swarm.DL_ns_m2s > 0.0 or cfg.swarm.DT_ns_m2s > 0.0:
                build_anisotropic_tensor_faces(Er_f, Ez_f, DL_ns_c, DT_ns_c, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf)
            if cfg.swarm.DL_p_m2s > 0.0 or cfg.swarm.DT_p_m2s > 0.0:
                build_anisotropic_tensor_faces(Er_f, Ez_f, DL_p_c, DT_p_c, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf)

        def _eval_rhs_full(ne_s, nnu_s, nns_s, np_s, t_cur, dt_cur, compute_currents: bool = False):
            # Positive ions first (for gamma_i secondary emission at cathode z = 0)
            compute_species_fluxes_2d(
                np_s, vz_p, vr_p, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 2, zero_cath, pos_ion_anode_bc, outer_r_abs,
                scheme_id, has_cross_diff, gz_p, gr_p,
            )
            cath_e = compute_cathode_electron_flux(
                sr_cells, t_cur, cfg.laser, p_esc, v_th, ne_s[:, 0], gz_p[:, 0], dt_s=dt_cur
            )
            compute_species_fluxes_2d(
                ne_s, vz_e, vr_e, Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 0, cath_e, 0, outer_r_abs,
                scheme_id, has_cross_diff, gz_e, gr_e,
            )
            compute_species_fluxes_2d(
                nnu_s, vz_nu, vr_nu, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                scheme_id, has_cross_diff, gz_nu, gr_nu,
            )
            compute_species_fluxes_2d(
                nns_s, vz_ns, vr_ns, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                scheme_id, has_cross_diff, gz_ns, gr_ns,
            )

            compute_flux_divergence_2d(gz_e, gr_e, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_e)
            compute_flux_divergence_2d(gz_nu, gr_nu, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_nu)
            compute_flux_divergence_2d(gz_ns, gr_ns, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_ns)
            compute_flux_divergence_2d(gz_p, gr_p, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_p)

            compute_reactions_2d(
                ne_s, nnu_s, gz_e, gr_e, gz_nu, gr_nu,
                ve_mag_c, vnu_mag_c, ehat_r_c, ehat_z_c,
                alpha_c, eta_c, delta_c, sigma_c, reaction_mode,
                se, snu, sns, sp,
            )

            # Symmetric transverse volume laser source +S_vol(r, z, t) = N_0 * S_rz(r, z) * S_t(t)
            if has_volume_source and cfg.laser.pulse_type == "uv_laser_eq7":
                if dt_cur > 0.0:
                    st_vol = uv_laser_step_average(t_cur, t_cur + dt_cur, cfg.laser.t0_s)
                else:
                    st_vol = float(uv_laser_pulse_eq7(t_cur, cfg.laser.t0_s))
                if st_vol > 0.0:
                    vol_rate = n0_vol * st_vol
                    se[:] += vol_rate * s_rz
                    sp[:] += vol_rate * s_rz

            if compute_currents:
                Ie = sato_current_numba(gz_e, grid.collector_areas, grid.dz_arr, grid.d, E_CHARGE, +1.0)
                Inu = sato_current_numba(gz_nu, grid.collector_areas, grid.dz_arr, grid.d, E_CHARGE, +1.0)
                Ins = sato_current_numba(gz_ns, grid.collector_areas, grid.dz_arr, grid.d, E_CHARGE, +1.0)
                Ip = sato_current_numba(gz_p, grid.collector_areas, grid.dz_arr, grid.d, E_CHARGE, -1.0)
                return Ie, Inu, Ins, Ip
            return 0.0, 0.0, 0.0, 0.0

        def _compute_dt(ionic_only: bool) -> float:
            min_dr = grid.min_dr if nr > 1 else grid.min_dz
            min_dz = grid.min_dz
            robin_rate = (
                0.25 * v_th * (1.0 - cfg.laser.surface_reflection_rc) / grid.dz_arr[0]
                if cfg.laser.back_diffusion_model == "robin"
                else 0.0
            )
            if ionic_only:
                vz_max = max(float(np.max(np.abs(vz_p))), float(np.max(np.abs(vz_nu))), float(np.max(np.abs(vz_ns))), 1.0)
                vr_max = max(float(np.max(np.abs(vr_p))), float(np.max(np.abs(vr_nu))), float(np.max(np.abs(vr_ns))), 0.0) if sc_enabled else 0.0
                dt_adv = cfg.numerics.cfl / (vz_max / min_dz + (vr_max / min_dr if nr > 1 else 0.0))
                D_zmax = max(float(np.max(Dzz_p)), float(np.max(Dzz_nu)), float(np.max(Dzz_ns)), 0.0)
                D_rmax = max(float(np.max(Drr_p)), float(np.max(Drr_nu)), float(np.max(Drr_ns)), 0.0) if nr > 1 else 0.0
                D_rzmax = (
                    max(
                        float(np.max(np.abs(Drz_p_zf))), float(np.max(np.abs(Drz_p_rf))),
                        float(np.max(np.abs(Drz_nu_zf))), float(np.max(np.abs(Drz_nu_rf))),
                        float(np.max(np.abs(Drz_ns_zf))), float(np.max(np.abs(Drz_ns_rf))),
                        0.0,
                    )
                    if (nr > 1 and has_cross_diff)
                    else 0.0
                )
                diff_rate = (D_zmax / (min_dz ** 2)) + ((D_rmax / (min_dr ** 2) + D_rzmax / (min_dr * min_dz)) if nr > 1 else 0.0)
                dt_diff = 0.22 / diff_rate if diff_rate > 0.0 else np.inf
                r_rate = float(np.max((delta_c + sigma_c) * vnu_mag_c))
                dt_react = 0.35 / r_rate if r_rate > 0.0 else np.inf
                dt_val = min(dt_adv, dt_diff, dt_react)
            else:
                vz_max = max(float(np.max(np.abs(vz_e))), 1.0)
                vr_max = float(np.max(np.abs(vr_e))) if sc_enabled else 0.0
                dt_adv = cfg.numerics.cfl / (vz_max / min_dz + (vr_max / min_dr if nr > 1 else 0.0))
                D_zmax = max(float(np.max(Dzz_e)), float(np.max(Dzz_p)), float(np.max(Dzz_nu)), 0.0)
                D_rmax = max(float(np.max(Drr_e)), float(np.max(Drr_p)), float(np.max(Drr_nu)), 0.0) if nr > 1 else 0.0
                D_rzmax = (
                    max(float(np.max(np.abs(Drz_e_zf))), float(np.max(np.abs(Drz_e_rf))), 0.0)
                    if (nr > 1 and has_cross_diff)
                    else 0.0
                )
                diff_rate = (D_zmax / (min_dz ** 2)) + ((D_rmax / (min_dr ** 2) + D_rzmax / (min_dr * min_dz)) if nr > 1 else 0.0)
                dt_diff = 0.22 / diff_rate if diff_rate > 0.0 else np.inf
                r_rate = max(
                    float(np.max((alpha_c + eta_c) * ve_mag_c)),
                    float(np.max((delta_c + sigma_c) * vnu_mag_c)),
                    robin_rate,
                    0.0,
                )
                dt_react = 0.35 / r_rate if r_rate > 0.0 else np.inf
                dt_val = min(dt_adv, dt_diff, dt_react)

            if cfg.numerics.dt_max_ns is not None:
                dt_val = min(dt_val, cfg.numerics.dt_max_ns * 1.0e-9)
            return float(dt_val)

        # Output sampling & snapshot bookkeeping
        t_end = cfg.numerics.t_end_s
        n_out = max(10, int(cfg.numerics.output_samples))
        t_targets = np.linspace(0.0, t_end, n_out, dtype=np.float64)
        sample_idx = 0

        time_hist, Ie_hist, Inu_hist, Ins_hist, Ip_hist, dist_hist = [], [], [], [], [], []
        snapshots: Dict[str, Dict[str, np.ndarray]] = {}
        snap_targets = sorted([float(ts) * 1.0e-9 for ts in cfg.numerics.snapshot_times_ns])
        snap_idx = 0

        t = 0.0
        step = 0
        te_clear = (grid.d / max(cfg.swarm.ve_ms, 1.0)) + (
            8.0 * cfg.laser.t0_s if cfg.laser.pulse_type == "uv_laser_eq7" else 0.0
        )
        ionic_phase = False
        has_detachment = (cfg.swarm.delta_m1 > 0.0) or (
            gas_table is not None
            and (gas_table.delta_over_N_e21 is not None or gas_table.delta_over_N_e21_2d is not None)
        )
        has_sigma = (cfg.swarm.sigma_m1 > 0.0) or (
            gas_table is not None and gas_table.sigma_over_N_e21 is not None
        )
        can_subcycle_ions = (
            cfg.numerics.use_multirate
            and has_detachment
            and (not sc_enabled)
            and cfg.laser.secondary_emission_gamma_i == 0.0
            and cfg.swarm.DL_nu_m2s == 0.0
            and cfg.swarm.DL_ns_m2s == 0.0
            and cfg.swarm.DL_p_m2s == 0.0
            and cfg.numerics.max_subcycle_ratio >= 2
        )

        # Record exact t = 0 state
        peak_carriers_est = float(n0_cath * p_esc + n0_vol)

        def _update_peak_carriers() -> None:
            nonlocal peak_carriers_est
            peak_carriers_est = max(
                peak_carriers_est,
                float(np.sum(np_i * grid.cell_volumes)),
                float(np.sum((nnu + nns) * grid.cell_volumes)),
                float(np.sum(ne * grid.cell_volumes)),
            )

        if sc_enabled:
            _update_fields_and_coeffs(ne, nnu, nns, np_i)
        Ie_c, Inu_c, Ins_c, Ip_c = _eval_rhs_full(ne, nnu, nns, np_i, 0.0, 0.0, compute_currents=True)
        _update_peak_carriers()
        time_hist.append(0.0)
        Ie_hist.append(Ie_c)
        Inu_hist.append(Inu_c)
        Ins_hist.append(Ins_c)
        Ip_hist.append(Ip_c)
        dist_hist.append(cur_distort)
        while sample_idx < n_out and t_targets[sample_idx] <= 0.0:
            sample_idx += 1

        # Multi-rate sub-cycling counters for detachment regime (M fast electron steps per ion transport step)
        sub_M = 1
        if can_subcycle_ions:
            dt_e_est = _compute_dt(ionic_only=False)
            dt_i_est = _compute_dt(ionic_only=True)
            sub_M = int(min(cfg.numerics.max_subcycle_ratio, max(1, int(0.5 * dt_i_est / max(dt_e_est, 1e-18)))))
        ion_accum_dt = 0.0
        clipped_carriers = 0.0

        def _clip_nonneg(raw: np.ndarray, out: np.ndarray) -> None:
            nonlocal clipped_carriers
            if raw.min() < 0.0:
                clipped_carriers += float(np.sum(np.maximum(0.0, -raw) * grid.cell_volumes))
            np.maximum(0.0, raw, out=out)

        while t < t_end - 1.0e-18:
            # Automatic post-electron ionic acceleration when detachment == 0 and electrons exited gap
            if (
                (not ionic_phase)
                and (not has_detachment)
                and cfg.laser.secondary_emission_gamma_i == 0.0
                and t > 1.25 * te_clear
            ):
                ion_peak = float(np.max(np_i) + np.max(nnu) + np.max(nns))
                if float(np.max(ne)) <= 1.0e-13 * max(ion_peak, 1.0):
                    _update_peak_carriers()
                    ne.fill(0.0)
                    ionic_phase = True

            if sc_enabled and (step % max(1, cfg.space_charge.poisson_update_interval) == 0):
                _update_fields_and_coeffs(ne, nnu, nns, np_i)

            dt = _compute_dt(ionic_only=ionic_phase)
            if t + dt > t_end:
                dt = t_end - t
            if dt <= 1.0e-22:
                break

            if ionic_phase:
                # Fast ionic-only SSPRK2/3 step (zero electron work!)
                compute_species_fluxes_2d(
                    np_i, vz_p, vr_p, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 2, zero_cath, pos_ion_anode_bc, outer_r_abs,
                    scheme_id, has_cross_diff, gz_p, gr_p,
                )
                compute_species_fluxes_2d(
                    nnu, vz_nu, vr_nu, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_nu, gr_nu,
                )
                compute_species_fluxes_2d(
                    nns, vz_ns, vr_ns, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_ns, gr_ns,
                )
                compute_flux_divergence_2d(gz_p, gr_p, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_p)
                compute_flux_divergence_2d(gz_nu, gr_nu, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_nu)
                compute_flux_divergence_2d(gz_ns, gr_ns, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_ns)
                # Stabilization sigma * rate_nu if sigma > 0
                if has_sigma:
                    compute_reactions_2d(
                        ne, nnu, gz_e, gr_e, gz_nu, gr_nu, ve_mag_c, vnu_mag_c, ehat_r_c, ehat_z_c,
                        alpha_c, eta_c, delta_c, sigma_c, reaction_mode, se, snu, sns, sp,
                    )
                else:
                    snu.fill(0.0)
                    sns.fill(0.0)

                _clip_nonneg(np_i - dt * div_p, np1)
                _clip_nonneg(nnu + dt * (-div_nu + snu), nnu1)
                _clip_nonneg(nns + dt * (-div_ns + sns), nns1)

                # Stage 2
                compute_species_fluxes_2d(
                    np1, vz_p, vr_p, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 2, zero_cath, pos_ion_anode_bc, outer_r_abs,
                    scheme_id, has_cross_diff, gz_p, gr_p,
                )
                compute_species_fluxes_2d(
                    nnu1, vz_nu, vr_nu, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_nu, gr_nu,
                )
                compute_species_fluxes_2d(
                    nns1, vz_ns, vr_ns, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_ns, gr_ns,
                )
                compute_flux_divergence_2d(gz_p, gr_p, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_p)
                compute_flux_divergence_2d(gz_nu, gr_nu, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_nu)
                compute_flux_divergence_2d(gz_ns, gr_ns, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_ns)
                if has_sigma:
                    compute_reactions_2d(
                        ne, nnu1, gz_e, gr_e, gz_nu, gr_nu, ve_mag_c, vnu_mag_c, ehat_r_c, ehat_z_c,
                        alpha_c, eta_c, delta_c, sigma_c, reaction_mode, se, snu, sns, sp,
                    )

                _clip_nonneg(0.5 * (np_i + np1 - dt * div_p), np_i)
                _clip_nonneg(0.5 * (nnu + nnu1 + dt * (-div_nu + snu)), nnu)
                _clip_nonneg(0.5 * (nns + nns1 + dt * (-div_ns + sns)), nns)

            elif can_subcycle_ions and sub_M > 1 and t > 1.5 * te_clear:
                # Multi-rate sub-cycling for detachment regime:
                cath_e = compute_cathode_electron_flux(
                    sr_cells, t, cfg.laser, p_esc, v_th, ne[:, 0], zero_cath, dt_s=dt
                )
                compute_species_fluxes_2d(
                    ne, vz_e, vr_e, Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 0, cath_e, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_e, gr_e,
                )
                compute_flux_divergence_2d(gz_e, gr_e, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_e)
                if reaction_mode == 0:
                    rate_e_1 = 0.5 * (gz_e[:, :-1] + gz_e[:, 1:])
                    rate_e_1 = np.where((rate_e_1 < 0.0) & (ne <= 0.0), 0.0, rate_e_1)
                else:
                    rate_e_1 = ve_mag_c * ne
                rate_nu_1 = vnu_mag_c * nnu

                _clip_nonneg(ne + dt * (-div_e + (alpha_c - eta_c) * rate_e_1 + delta_c * rate_nu_1), ne1)
                _clip_nonneg(nnu + dt * (eta_c * rate_e_1 - (delta_c + sigma_c) * rate_nu_1), nnu1)
                _clip_nonneg(nns + dt * (sigma_c * rate_nu_1), nns1)
                _clip_nonneg(np_i + dt * (alpha_c * rate_e_1), np1)

                # SSPRK2 Stage 2 for electrons + reactions
                compute_species_fluxes_2d(
                    ne1, vz_e, vr_e, Dzz_e, Drr_e, Drz_e_zf, Drz_e_rf,
                    grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 0, cath_e, 0, outer_r_abs,
                    scheme_id, has_cross_diff, gz_e, gr_e,
                )
                compute_flux_divergence_2d(gz_e, gr_e, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_e)
                if reaction_mode == 0:
                    rate_e_2 = 0.5 * (gz_e[:, :-1] + gz_e[:, 1:])
                    rate_e_2 = np.where((rate_e_2 < 0.0) & (ne1 <= 0.0), 0.0, rate_e_2)
                else:
                    rate_e_2 = ve_mag_c * ne1
                rate_nu_2 = vnu_mag_c * nnu1

                _clip_nonneg(0.5 * (ne + ne1 + dt * (-div_e + (alpha_c - eta_c) * rate_e_2 + delta_c * rate_nu_2)), ne)
                _clip_nonneg(0.5 * (nnu + nnu1 + dt * (eta_c * rate_e_2 - (delta_c + sigma_c) * rate_nu_2)), nnu)
                _clip_nonneg(0.5 * (nns + nns1 + dt * (sigma_c * rate_nu_2)), nns)
                _clip_nonneg(0.5 * (np_i + np1 + dt * (alpha_c * rate_e_2)), np_i)

                ion_accum_dt += dt
                if ((step + 1) % sub_M == 0) or (t + dt >= t_end - 1.0e-18):
                    dti = ion_accum_dt
                    compute_species_fluxes_2d(
                        np_i, vz_p, vr_p, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 2, zero_cath, pos_ion_anode_bc, outer_r_abs,
                        scheme_id, has_cross_diff, gz_p, gr_p,
                    )
                    compute_species_fluxes_2d(
                        nnu, vz_nu, vr_nu, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                        scheme_id, has_cross_diff, gz_nu, gr_nu,
                    )
                    compute_species_fluxes_2d(
                        nns, vz_ns, vr_ns, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                        scheme_id, has_cross_diff, gz_ns, gr_ns,
                    )
                    compute_flux_divergence_2d(gz_p, gr_p, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_p)
                    compute_flux_divergence_2d(gz_nu, gr_nu, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_nu)
                    compute_flux_divergence_2d(gz_ns, gr_ns, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_ns)
                    _clip_nonneg(np_i - dti * div_p, np1)
                    _clip_nonneg(nnu - dti * div_nu, nnu1)
                    _clip_nonneg(nns - dti * div_ns, nns1)

                    compute_species_fluxes_2d(
                        np1, vz_p, vr_p, Dzz_p, Drr_p, Drz_p_zf, Drz_p_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 2, zero_cath, pos_ion_anode_bc, outer_r_abs,
                        scheme_id, has_cross_diff, gz_p, gr_p,
                    )
                    compute_species_fluxes_2d(
                        nnu1, vz_nu, vr_nu, Dzz_nu, Drr_nu, Drz_nu_zf, Drz_nu_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                        scheme_id, has_cross_diff, gz_nu, gr_nu,
                    )
                    compute_species_fluxes_2d(
                        nns1, vz_ns, vr_ns, Dzz_ns, Drr_ns, Drz_ns_zf, Drz_ns_rf,
                        grid.dz_arr, grid.dz_centers, grid.dr, dr_centers_safe, 1, zero_cath, 0, outer_r_abs,
                        scheme_id, has_cross_diff, gz_ns, gr_ns,
                    )
                    compute_flux_divergence_2d(gz_p, gr_p, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_p)
                    compute_flux_divergence_2d(gz_nu, gr_nu, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_nu)
                    compute_flux_divergence_2d(gz_ns, gr_ns, grid.r_faces, grid.r_centers, grid.dr, grid.dz_arr, div_ns)
                    _clip_nonneg(0.5 * (np_i + np1 - dti * div_p), np_i)
                    _clip_nonneg(0.5 * (nnu + nnu1 - dti * div_nu), nnu)
                    _clip_nonneg(0.5 * (nns + nns1 - dti * div_ns), nns)
                    ion_accum_dt = 0.0

            else:
                # Full coupled 4-species SSPRK2 / SSPRK3 step
                # Use exact CDF step-averaged laser rate over [t, t + dt] consistently with TF-XLA (Audit m12)
                _eval_rhs_full(ne, nnu, nns, np_i, t, dt, compute_currents=False)
                _clip_nonneg(ne + dt * (-div_e + se), ne1)
                _clip_nonneg(nnu + dt * (-div_nu + snu), nnu1)
                _clip_nonneg(nns + dt * (-div_ns + sns), nns1)
                _clip_nonneg(np_i + dt * (-div_p + sp), np1)

                if sc_enabled and cfg.space_charge.poisson_update_interval == 1:
                    _update_fields_and_coeffs(ne1, nnu1, nns1, np1)

                _eval_rhs_full(ne1, nnu1, nns1, np1, t, dt, compute_currents=False)
                if not use_ssprk3:
                    _clip_nonneg(0.5 * (ne + ne1 + dt * (-div_e + se)), ne)
                    _clip_nonneg(0.5 * (nnu + nnu1 + dt * (-div_nu + snu)), nnu)
                    _clip_nonneg(0.5 * (nns + nns1 + dt * (-div_ns + sns)), nns)
                    _clip_nonneg(0.5 * (np_i + np1 + dt * (-div_p + sp)), np_i)
                else:
                    _clip_nonneg(0.75 * ne + 0.25 * (ne1 + dt * (-div_e + se)), ne2)
                    _clip_nonneg(0.75 * nnu + 0.25 * (nnu1 + dt * (-div_nu + snu)), nnu2)
                    _clip_nonneg(0.75 * nns + 0.25 * (nns1 + dt * (-div_ns + sns)), nns2)
                    _clip_nonneg(0.75 * np_i + 0.25 * (np1 + dt * (-div_p + sp)), np2)

                    if sc_enabled and cfg.space_charge.poisson_update_interval == 1:
                        _update_fields_and_coeffs(ne2, nnu2, nns2, np2)

                    _eval_rhs_full(ne2, nnu2, nns2, np2, t, dt, compute_currents=False)
                    _clip_nonneg((1.0 / 3.0) * ne + (2.0 / 3.0) * (ne2 + dt * (-div_e + se)), ne)
                    _clip_nonneg((1.0 / 3.0) * nnu + (2.0 / 3.0) * (nnu2 + dt * (-div_nu + snu)), nnu)
                    _clip_nonneg((1.0 / 3.0) * nns + (2.0 / 3.0) * (nns2 + dt * (-div_ns + sns)), nns)
                    _clip_nonneg((1.0 / 3.0) * np_i + (2.0 / 3.0) * (np2 + dt * (-div_p + sp)), np_i)

            if cur_en_oob_frac > 0.0:
                en_oob_time_s += dt
            t += dt
            step += 1

            # Record waveform sample if we reached next output target (or final step)
            need_sample = (sample_idx < n_out and t >= t_targets[sample_idx]) or (t >= t_end - 1.0e-18)
            if need_sample:
                Ie_c, Inu_c, Ins_c, Ip_c = _eval_rhs_full(ne, nnu, nns, np_i, t, 0.0, compute_currents=True)
                if not (np.isfinite(Ie_c) and np.isfinite(Inu_c) and np.isfinite(Ins_c) and np.isfinite(Ip_c)):
                    raise FloatingPointError(
                        f"Non-finite Sato current encountered in Numba solver at t={t*1e9:.3f} ns, step={step}: "
                        f"Ie={Ie_c}, Inu={Inu_c}, Ins={Ins_c}, Ip={Ip_c}"
                    )
                _update_peak_carriers()
                time_hist.append(t)
                Ie_hist.append(Ie_c)
                Inu_hist.append(Inu_c)
                Ins_hist.append(Ins_c)
                Ip_hist.append(Ip_c)
                dist_hist.append(cur_distort)
                while sample_idx < n_out and t_targets[sample_idx] <= t:
                    sample_idx += 1

            # Record 2D field snapshots at requested times
            while snap_idx < len(snap_targets) and t >= snap_targets[snap_idx]:
                key = f"{snap_targets[snap_idx] * 1e9:.2f} ns"
                snap = {
                    "ne": ne.copy(),
                    "nnu": nnu.copy(),
                    "nns": nns.copy(),
                    "np": np_i.copy(),
                }
                if phi_last is not None:
                    snap["phi"] = phi_last.copy()
                    snap["E_r"] = Er_last.copy()
                    snap["E_z"] = Ez_last.copy()
                snapshots[key] = snap
                snap_idx += 1

            if progress_callback is not None and (step % 50 == 0):
                progress_callback(min(1.0, t / t_end))

        time_arr = np.asarray(time_hist, dtype=np.float64)
        Ie_arr = np.asarray(Ie_hist, dtype=np.float64)
        Inu_arr = np.asarray(Inu_hist, dtype=np.float64)
        Ins_arr = np.asarray(Ins_hist, dtype=np.float64)
        Ip_arr = np.asarray(Ip_hist, dtype=np.float64)
        I_sato = Ie_arr + Inu_arr + Ins_arr + Ip_arr
        I_meas, V_meas = apply_rc_circuit_filter(time_arr, I_sato, tau_rc, cfg.circuit.r_load_ohm)

        if progress_callback is not None:
            progress_callback(1.0)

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
        _update_peak_carriers()
        n_carriers_est = peak_carriers_est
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
            ne_final=ne.copy(),
            nnu_final=nnu.copy(),
            nns_final=nns.copy(),
            np_final=np_i.copy(),
            snapshots=snapshots,
            max_field_distortion_history=np.asarray(dist_hist, dtype=np.float64),
            peak_field_distortion=peak_distort,
            azimuthal_symmetry_warning=(has_volume_source and (peak_distort > 0.02)),
            E_r_final=Er_last.copy() if Er_last is not None else None,
            E_z_final=Ez_last.copy() if Ez_last is not None else None,
            phi_final=phi_last.copy() if phi_last is not None else None,
            wall_time_s=time.perf_counter() - t_wall0,
            n_steps=step,
            backend_used="numba_cpu",
            p_esc_effective=p_esc,
            tau_rc_s=tau_rc,
            c_chamber_f=c_ch,
            total_injected_electrons=n0_cath * p_esc + n0_vol,
            metadata={
                "label": cfg.label,
                "nr": nr,
                "nz": nz,
                "excitation_mode": cfg.laser.excitation_mode,
                "n0_cathode": n0_cath * p_esc,
                "n0_volume": n0_vol,
                "is_z_uniform": grid.is_z_uniform,
                "flux_scheme": cfg.numerics.flux_scheme,
                "reaction_mode": cfg.swarm.reaction_mode,
                "sub_M": sub_M if can_subcycle_ions else 1,
                "clipped_carrier_count": float(clipped_carriers),
                "estimated_sc_field_distortion": est_sc_distortion,
                "en_out_of_range_fraction_max": float(en_oob_frac_max),
                "en_out_of_range_time_s": float(en_oob_time_s),
                "en_oob_exceeds_1pct": bool(en_oob_frac_max > 0.01),
                "column_oob_fractions_max": dict(col_oob_frac_max),
                "fixed_coeff_validity_exceeded": fixed_coeff_validity_exceeded,
                "manifest": build_run_manifest(cfg, "numba_cpu"),
            },
        )


def run_cpu_simulation(
    config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> SimulationResult:
    """Convenience entry point to execute a 2D TRT simulation on CPU."""
    return TRT2DCPUSolver(config).run(progress_callback=progress_callback)
