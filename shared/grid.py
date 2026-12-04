"""
Laser-aware parametric stretched cylindrical (r, z) finite-volume grid,
RAM/runtime estimator, and hardware guardrails tuned for:
  - CPU target: ASUS Zenbook DUO UX8407 (Intel Core Ultra 9 386H, 16 cores, 32 GB RAM)
  - GPU target: Discrete NVIDIA CUDA GPUs (2048 x 4096+ grids & batched sweeps)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple
import numpy as np

from shared.config import MeshConfig, LaserCathodeConfig, SwarmConfig, NumericsConfig


@dataclass
class HardwareAssessment:
    """Traffic-light mesh guardrail assessment and resource estimate."""
    level: Literal["green", "amber", "red"]
    cells: int
    estimated_ram_mb: float
    estimated_runtime_s: float
    message: str
    requires_confirmation: bool


class CylindricalGrid:
    """
    2D axisymmetric cell-centered finite-volume grid in cylindrical coordinates (r, z).

    - Axial coordinate z in [0, d]:
        * Uniform (dz = d / N_z) in standard Axial Cathode mode, enabling exact
          O(Nr Nz log Nz) DST-based 2D Poisson solves.
        * Locally refined around transverse beam height z_0 (|z - z_0| <= 1.2 D)
          via smooth hyperbolic-sine stretching toward z = 0 and z = d when
          Transverse/Hybrid laser mode with `refine_z_around_z0=True` is active.
    - Radial coordinate r in [0, R_max] uses a laser-aware two-zone stretched mapping:
        * Core zone [0, r_core] with r_core = min(1.2 * D, 0.85 * R_max) uses
          N_core quasi-uniform cells for high resolution across the Gaussian UV spot.
        * Outer zone [r_core, R_max] uses N_out = N_r - N_core cells smoothly
          stretched via hyperbolic sine sinh(beta * xi) / sinh(beta).
    - Exact cell volumes V_ij = pi * (r_{i+1/2}^2 - r_{i-1/2}^2) * dz_j guarantee
      machine-precision conservation and exact zero-flux enforcement at r = 0.
    """

    def __init__(
        self,
        mesh: MeshConfig,
        beam_diameter_m: float,
        z0_m: float | None = None,
        refine_z: bool = False,
    ):
        mesh.validate()
        self.mesh = mesh
        self.nr = int(mesh.nr)
        self.nz = int(mesh.nz)
        self.d = float(mesh.d_m)
        self.r_max = float(mesh.r_max_m)
        self.r_elec = float(mesh.r_elec_m)
        self.beam_diameter_m = float(beam_diameter_m)
        self.beta = float(mesh.beta_stretch)
        self.z0_m = float(z0_m) if z0_m is not None else None
        self.refine_z = bool(refine_z and (z0_m is not None) and mesh.refine_z_around_z0)

        # Build axial grid (uniform or locally refined around z_0)
        if self.refine_z:
            self.z_faces, self.z_core_lo, self.z_core_hi = self._build_axial_faces_z0()
            self.is_z_uniform = False
        else:
            self.z_faces = np.linspace(0.0, self.d, self.nz + 1, dtype=np.float64)
            self.z_core_lo = 0.0
            self.z_core_hi = self.d
            self.is_z_uniform = True

        self.z_centers = 0.5 * (self.z_faces[:-1] + self.z_faces[1:])
        self.dz_arr = np.diff(self.z_faces).astype(np.float64)
        self.dz_centers = np.diff(self.z_centers).astype(np.float64)
        self.dz = float(self.d / self.nz) if self.is_z_uniform else float(np.mean(self.dz_arr))
        self.min_dz = float(np.min(self.dz_arr))
        self.max_dz = float(np.max(self.dz_arr))

        # Build laser-aware stretched radial grid
        self.r_faces, self.n_core, self.r_core = self._build_radial_faces()
        self.r_centers = 0.5 * (self.r_faces[:-1] + self.r_faces[1:])
        self.dr = np.diff(self.r_faces)

        # Center-to-center radial distances (for diffusion and Poisson radial operator)
        if self.nr > 1:
            self.dr_centers = np.diff(self.r_centers)  # shape (Nr - 1,)
        else:
            self.dr_centers = np.array([], dtype=np.float64)

        # Exact annular cross-sectional areas A_i = pi * (r_{i+1/2}^2 - r_{i-1/2}^2)
        self.cell_areas = np.pi * (self.r_faces[1:] ** 2 - self.r_faces[:-1] ** 2)
        self.cell_volumes = self.cell_areas[:, None] * self.dz_arr[None, :]  # shape (Nr, Nz)

        # Exact fractional weight of each radial cell lying inside the collector R_elec.
        # In 1D equivalent mode (nr == 1), assign full collector weight = 1.0 (1D semantics).
        if self.nr == 1:
            self.collector_weights = np.array([1.0], dtype=np.float64)
            self.collector_areas = self.cell_areas.astype(np.float64).copy()
        else:
            r_lo = self.r_faces[:-1]
            r_hi = self.r_faces[1:]
            r_hi_clipped = np.clip(r_hi, r_lo, self.r_elec)
            area_in_elec = np.pi * np.maximum(0.0, r_hi_clipped ** 2 - r_lo ** 2)
            self.collector_weights = np.where(
                self.cell_areas > 0.0, area_in_elec / self.cell_areas, 0.0
            ).astype(np.float64)
            self.collector_areas = area_in_elec.astype(np.float64)

    def _build_axial_faces_z0(self) -> Tuple[np.ndarray, float, float]:
        """Build 3-zone smooth axial grid refined around transverse beam height z_0."""
        nz = self.nz
        z0 = float(np.clip(self.z0_m, 0.02 * self.d, 0.98 * self.d))
        half_w = min(1.2 * self.beam_diameter_m, 0.4 * self.d)
        z_lo = max(0.0, z0 - half_w)
        z_hi = min(self.d, z0 + half_w)

        if (z_hi - z_lo) >= 0.90 * self.d or nz < 16 or self.mesh.beta_z_stretch <= 1e-6:
            return np.linspace(0.0, self.d, nz + 1, dtype=np.float64), z_lo, z_hi

        n_core = int(np.clip(round(nz * self.mesh.z_core_frac), 6, nz - 6))
        n_rem = nz - n_core
        len_lo = z_lo
        len_hi = self.d - z_hi
        tot_out = max(len_lo + len_hi, 1e-30)

        if len_lo <= 1e-12:
            n_lo = 0
            n_hi = n_rem
        elif len_hi <= 1e-12:
            n_hi = 0
            n_lo = n_rem
        else:
            n_lo = int(np.clip(round(n_rem * (len_lo / tot_out)), 3, n_rem - 3))
            n_hi = n_rem - n_lo

        beta_z = float(self.mesh.beta_z_stretch)
        z_core = np.linspace(z_lo, z_hi, n_core + 1, dtype=np.float64)
        parts = []
        if n_lo > 0:
            # Stretch from z_lo (fine) down to 0 (coarser)
            xi = np.linspace(0.0, 1.0, n_lo + 1, dtype=np.float64)
            s = np.sinh(beta_z * xi) / np.sinh(beta_z)
            z_bot = z_lo - len_lo * s[::-1]
            z_bot[0] = 0.0
            parts.append(z_bot[:-1])
        parts.append(z_core if n_hi == 0 else z_core[:-1])
        if n_hi > 0:
            # Stretch from z_hi (fine) up to d (coarser)
            xi = np.linspace(0.0, 1.0, n_hi + 1, dtype=np.float64)
            s = np.sinh(beta_z * xi) / np.sinh(beta_z)
            z_top = z_hi + len_hi * s
            z_top[-1] = self.d
            parts.append(z_top)

        z_faces = np.concatenate(parts)
        z_faces[0] = 0.0
        z_faces[-1] = self.d
        return z_faces, z_lo, z_hi

    def _build_radial_faces(self) -> Tuple[np.ndarray, int, float]:
        nr = self.nr
        if nr == 1:
            return np.array([0.0, self.r_max], dtype=np.float64), 1, self.r_max

        # Laser core radius r_core = 1.2 * D (capped safely inside R_max)
        r_core = min(1.2 * self.beam_diameter_m, 0.85 * self.r_max)
        if r_core <= 0.0 or nr <= 4:
            return np.linspace(0.0, self.r_max, nr + 1, dtype=np.float64), nr, self.r_max

        if self.mesh.n_core_override is not None:
            n_core = int(np.clip(self.mesh.n_core_override, 1, nr - 1))
        else:
            n_core = int(np.clip(round(nr * self.mesh.n_core_frac), 2, nr - 2))
        n_out = nr - n_core

        r_core_faces = np.linspace(0.0, r_core, n_core + 1, dtype=np.float64)
        xi = np.linspace(0.0, 1.0, n_out + 1, dtype=np.float64)

        if self.beta <= 1e-6:
            # Uniform outer spacing
            r_out_faces = r_core + (self.r_max - r_core) * xi
        else:
            # Smooth geometric stretching matched to dr_core across r_core (Audit m4):
            # dr_k = dr_core * q^k (k = 1..n_out), with q solved so sum dr_k = R_max - r_core.
            # This eliminates the C0 spacing jump at r_core and keeps stretch_ratio_max < 1.3.
            dr_core = r_core / n_core
            len_out = self.r_max - r_core
            target = len_out / max(dr_core, 1.0e-30)
            if abs(target - n_out) < 1.0e-9 or n_out <= 1:
                r_out_faces = r_core + len_out * xi
            else:
                from scipy.optimize import brentq

                def _geom_residual(q: float) -> float:
                    if abs(q - 1.0) < 1.0e-9:
                        return float(n_out - target)
                    return float(q * (q ** n_out - 1.0) / (q - 1.0) - target)

                q_lo, q_hi = 0.05, 1.0
                if target > n_out:
                    q_lo, q_hi = 1.0, 2.0
                    while _geom_residual(q_hi) < 0.0:
                        q_hi *= 2.0
                else:
                    q_lo, q_hi = 1.0e-4, 1.0
                q = float(brentq(_geom_residual, q_lo, q_hi, xtol=1.0e-13))
                dr_out = dr_core * (q ** np.arange(1, n_out + 1, dtype=np.float64))
                r_out_faces = np.empty(n_out + 1, dtype=np.float64)
                r_out_faces[0] = r_core
                r_out_faces[1:] = r_core + np.cumsum(dr_out)
                r_out_faces[-1] = self.r_max

        r_faces = np.concatenate([r_core_faces[:-1], r_out_faces])
        r_faces[0] = 0.0
        r_faces[-1] = self.r_max
        return r_faces, n_core, r_core

    @property
    def min_dr(self) -> float:
        return float(np.min(self.dr))

    @property
    def max_dr(self) -> float:
        return float(np.max(self.dr))

    @property
    def stretch_ratio_max(self) -> float:
        if len(self.dr) < 2:
            return 1.0
        ratios = np.maximum(self.dr[1:] / self.dr[:-1], self.dr[:-1] / self.dr[1:])
        return float(np.max(ratios))


def assess_hardware_mesh(
    mesh: MeshConfig,
    swarm: SwarmConfig,
    numerics: NumericsConfig,
    space_charge_enabled: bool = False,
    target: Literal["cpu", "gpu"] = "cpu",
) -> HardwareAssessment:
    """
    Evaluate mesh guardrails, RAM footprint, and wall-clock runtime estimate.

    CPU Guardrails (ASUS Zenbook DUO UX8407 — Intel Core Ultra 9 386H, 16 cores, 32 GB RAM):
      - Green: <= 512 x 1024 (524,288 cells)
      - Amber: 512 x 1024 to 1024 x 2048 (2,097,152 cells)
      - Red:   > 1024 x 2048 (requires explicit user confirmation)
    """
    cells = int(mesh.nr) * int(mesh.nz)

    # float64 working set: 4 species x (u, u1, u2, rhs) + fluxes + E_r, E_z, phi (~28 arrays of float64)
    arrays_count = 34 if space_charge_enabled else 22
    bytes_per_cell = arrays_count * 8
    # Add overhead for Python/TF/Numba runtime + waveform history
    ram_mb = (cells * bytes_per_cell) / (1024.0 ** 2) + (180.0 if "tf" in numerics.backend else 45.0)

    # Estimate number of adaptive time steps
    dz = mesh.d_m / mesh.nz
    ve = max(swarm.ve_ms, 1.0)
    dt_adv = numerics.cfl * dz / ve
    D_max = max(swarm.DL_e_m2s, swarm.DT_e_m2s, 0.0)
    if D_max > 0.0:
        dt_diff = 0.25 * (dz ** 2) / D_max
        dt_est = min(dt_adv, dt_diff)
    else:
        dt_est = dt_adv
    est_steps = max(1, int(np.ceil(numerics.t_end_s / max(dt_est, 1e-18))))
    # Multi-rate ionic phase speedup when simulating well past electron transit
    t_e_transit = mesh.d_m / ve
    if numerics.t_end_s > 3.0 * t_e_transit and swarm.delta_m1 == 0.0:
        vi = max(swarm.vp_ms, swarm.vnu_ms, swarm.vns_ms, 1.0)
        steps_e = int(np.ceil(2.5 * t_e_transit / max(dt_est, 1e-18)))
        dt_i = numerics.cfl * dz / vi
        steps_i = int(np.ceil((numerics.t_end_s - 2.5 * t_e_transit) / max(dt_i, 1e-18)))
        est_steps = min(est_steps, steps_e + steps_i)

    # Empirical throughput (cell-updates/sec)
    if target == "gpu":
        throughput = 1.8e9 if not space_charge_enabled else 9.0e8
    else:
        # 16-core Core Ultra 9 386H with Numba parallel or TF XLA
        throughput = 8.5e7 if not space_charge_enabled else 4.5e7
    rk_stages = 2 if numerics.time_integrator == "ssprk2" else 3
    est_runtime_s = (cells * est_steps * rk_stages) / throughput

    if target == "cpu":
        green_limit = 512 * 1024
        amber_limit = 1024 * 2048
        if cells <= green_limit:
            return HardwareAssessment(
                level="green",
                cells=cells,
                estimated_ram_mb=ram_mb,
                estimated_runtime_s=est_runtime_s,
                message=(
                    f"GREEN (Zenbook UX8407 optimal): {mesh.nr}x{mesh.nz} = {cells:,} cells | "
                    f"Est. RAM: {ram_mb:.1f} MB | Est. time: {est_runtime_s:.2f} s"
                ),
                requires_confirmation=False,
            )
        elif cells <= amber_limit:
            return HardwareAssessment(
                level="amber",
                cells=cells,
                estimated_ram_mb=ram_mb,
                estimated_runtime_s=est_runtime_s,
                message=(
                    f"AMBER WARNING (heavy CPU load on 16-core UX8407): {mesh.nr}x{mesh.nz} = {cells:,} cells | "
                    f"Est. RAM: {ram_mb:.1f} MB | Est. time: {est_runtime_s:.1f} s"
                ),
                requires_confirmation=False,
            )
        else:
            return HardwareAssessment(
                level="red",
                cells=cells,
                estimated_ram_mb=ram_mb,
                estimated_runtime_s=est_runtime_s,
                message=(
                    f"RED GUARDRAIL EXCEEDED (> 1024x2048): {mesh.nr}x{mesh.nz} = {cells:,} cells | "
                    f"Est. RAM: {ram_mb:.1f} MB | Est. time: {est_runtime_s:.1f} s. "
                    "Switch to GPU mode or explicitly confirm override."
                ),
                requires_confirmation=True,
            )
    else:
        green_limit = 2048 * 4096
        amber_limit = 4096 * 8192
        if cells <= green_limit:
            level: Literal["green", "amber", "red"] = "green"
            req = False
            msg = f"GREEN (CUDA GPU ready): {mesh.nr}x{mesh.nz} = {cells:,} cells | Est. VRAM: {ram_mb:.1f} MB | Est. time: {est_runtime_s:.2f} s"
        elif cells <= amber_limit:
            level = "amber"
            req = False
            msg = f"AMBER (high VRAM usage): {mesh.nr}x{mesh.nz} = {cells:,} cells | Est. VRAM: {ram_mb:.1f} MB | Est. time: {est_runtime_s:.1f} s"
        else:
            level = "red"
            req = True
            msg = f"RED (extreme GPU mesh): {mesh.nr}x{mesh.nz} = {cells:,} cells | Est. VRAM: {ram_mb:.1f} MB. Explicit confirmation required."
        return HardwareAssessment(
            level=level,
            cells=cells,
            estimated_ram_mb=ram_mb,
            estimated_runtime_s=est_runtime_s,
            message=msg,
            requires_confirmation=req,
        )
