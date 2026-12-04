"""
Fast, exact, non-iterative 2D axisymmetric cylindrical Poisson solver (float64):

  (1/r) d/dr (r dphi/dr) + d^2 phi / dz^2 = -e * (n_p - n_e - n_nu - n_ns) / eps_0

Boundary conditions:
  - Cathode (z = 0):       phi(r, 0) = 0
  - Anode   (z = d):       phi(r, d) = V_app = (E/N)_0 * N * d
  - Symmetry axis (r = 0): dphi/dr = 0
  - Outer wall (r = Rmax): dphi/dr = 0

Method:
  Decompose phi(r, z) = V_app * (z / d) + phi_sc(r, z), where phi_sc has homogeneous
  Dirichlet BCs at z = 0 and z = d.
  1. Apply a 1D Discrete Sine Transform along uniform z (DST-II for exact cell-centered
     boundary alignment at z = 0, d; optional DST-I mode for node-aligned verification).
  2. For each axial sine mode m = 0..Nz-1, solve the strictly diagonally dominant
     tridiagonal system (L_r + lambda_m I) phi_hat[:, m] = -rho_hat[:, m] / eps_0
     along stretched r using a pre-factored batched Thomas algorithm in Numba.
  3. Apply the inverse 1D DST along z.

Complexity: O(Nr * Nz * log Nz), exact to machine precision (~1e-14 residual).
"""

from __future__ import annotations

from typing import Literal, Tuple
import numpy as np
from numba import njit, prange
from scipy.fft import dst, idst
from scipy.linalg import eigh_tridiagonal

from shared.constants import E_CHARGE, EPSILON_0
from shared.grid import CylindricalGrid


@njit(parallel=True, cache=True)
def _thomas_factor_batched(
    a_r: np.ndarray,
    b_r: np.ndarray,
    c_r: np.ndarray,
    lam_z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute LU multipliers and inverse modified pivots for all Nz axial modes.
    For mode m, tridiagonal diagonal is d_i = b_r[i] + lam_z[m] < 0 (strictly diagonally dominant).
    """
    nr = len(b_r)
    nz = len(lam_z)
    inv_diag = np.empty((nr, nz), dtype=np.float64)
    mult = np.empty((nr, nz), dtype=np.float64)

    for m in prange(nz):
        lm = lam_z[m]
        d_prev = b_r[0] + lm
        inv_diag[0, m] = 1.0 / d_prev
        mult[0, m] = 0.0
        for i in range(1, nr):
            w = a_r[i] * inv_diag[i - 1, m]
            mult[i, m] = w
            d_curr = (b_r[i] + lm) - w * c_r[i - 1]
            inv_diag[i, m] = 1.0 / d_curr

    return mult, inv_diag


@njit(parallel=True, cache=True)
def _thomas_solve_batched(
    rhs_hat: np.ndarray,
    c_r: np.ndarray,
    mult: np.ndarray,
    inv_diag: np.ndarray,
) -> np.ndarray:
    """Solve all Nz tridiagonal radial systems simultaneously in O(Nr * Nz)."""
    nr, nz = rhs_hat.shape
    sol_hat = np.empty((nr, nz), dtype=np.float64)

    for m in prange(nz):
        # Forward elimination
        sol_hat[0, m] = rhs_hat[0, m]
        for i in range(1, nr):
            sol_hat[i, m] = rhs_hat[i, m] - mult[i, m] * sol_hat[i - 1, m]

        # Back substitution
        sol_hat[nr - 1, m] = sol_hat[nr - 1, m] * inv_diag[nr - 1, m]
        for i in range(nr - 2, -1, -1):
            sol_hat[i, m] = (sol_hat[i, m] - c_r[i] * sol_hat[i + 1, m]) * inv_diag[i, m]

    return sol_hat


class CylindricalPoissonCPU:
    """
    Exact O(Nr Nz log Nz) 2D axisymmetric Poisson solver on a uniform-z, stretched-r
    cylindrical finite-volume grid.
    """

    def __init__(
        self,
        grid: CylindricalGrid,
        v_app_v: float,
        dst_mode: Literal["dst2_cell", "dst1_node"] = "dst2_cell",
    ):
        self.grid = grid
        self.v_app = float(v_app_v)
        self.dst_mode = dst_mode
        self.nr = grid.nr
        self.nz = grid.nz
        self.dz = grid.dz

        # Applied Laplacian background potential phi_L(z) = V_app * (z / d)
        self.phi_laplace_z = self.v_app * (grid.z_centers / grid.d)  # shape (Nz,)
        self.E0_z = -self.v_app / grid.d  # Negative because cathode=0, anode=+V_app

        # Axial eigenvalues for homogeneous Dirichlet BCs at z = 0, d
        m = np.arange(1, self.nz + 1, dtype=np.float64)
        if dst_mode == "dst2_cell":
            # Exact cell-centered Dirichlet eigenvalues (ghost reflection phi_{-1} = -phi_0, phi_{Nz} = -phi_{Nz-1})
            self.dst_type = 2
            self.lam_z = -(4.0 / (self.dz ** 2)) * (np.sin(0.5 * np.pi * m / self.nz) ** 2)
        elif dst_mode == "dst1_node":
            # Classic DST-I eigenvalues for Nz interior nodes (phi_0 = 0, phi_{Nz+1} = 0)
            self.dst_type = 1
            self.lam_z = -(4.0 / (self.dz ** 2)) * (np.sin(0.5 * np.pi * m / (self.nz + 1)) ** 2)
        else:
            raise ValueError(f"Unknown dst_mode: {dst_mode}")

        # Build radial FV Laplacian tridiagonal operator L_r on stretched r:
        self.a_r = np.zeros(self.nr, dtype=np.float64)
        self.b_r = np.zeros(self.nr, dtype=np.float64)
        self.c_r = np.zeros(self.nr, dtype=np.float64)
        if self.nr > 1:
            for i in range(self.nr):
                denom_cell = grid.r_centers[i] * grid.dr[i]
                if i > 0:
                    self.a_r[i] = grid.r_faces[i] / (denom_cell * (grid.r_centers[i] - grid.r_centers[i - 1]))
                if i < self.nr - 1:
                    self.c_r[i] = grid.r_faces[i + 1] / (denom_cell * (grid.r_centers[i + 1] - grid.r_centers[i]))
                self.b_r[i] = -(self.a_r[i] + self.c_r[i])

        self.is_z_uniform = grid.is_z_uniform
        if self.is_z_uniform:
            if self.nr > 1:
                self._mult, self._inv_diag = _thomas_factor_batched(self.a_r, self.b_r, self.c_r, self.lam_z)
            else:
                self._mult = np.zeros((1, self.nz), dtype=np.float64)
                self._inv_diag = (1.0 / self.lam_z)[None, :]
        else:
            # Exact non-uniform z mode (Transverse laser with z_0 axial refinement):
            # Symmetrize radial operator L_r via M_r = diag(r_i * dr_i), diagonalize once via
            # eigh_tridiagonal, and pre-factor batched Thomas solver along stretched z!
            self.a_z = np.zeros(self.nz, dtype=np.float64)
            self.b_z = np.zeros(self.nz, dtype=np.float64)
            self.c_z = np.zeros(self.nz, dtype=np.float64)
            for j in range(self.nz):
                dz_j = grid.dz_arr[j]
                if j > 0:
                    self.a_z[j] = 1.0 / (dz_j * grid.dz_centers[j - 1])
                else:
                    # Homogeneous Dirichlet phi(z=0) = 0 => flux at z=0 is -phi_0 / (dz_0 / 2)
                    self.b_z[j] -= 2.0 / (dz_j * dz_j)
                if j < self.nz - 1:
                    self.c_z[j] = 1.0 / (dz_j * grid.dz_centers[j])
                else:
                    # Homogeneous Dirichlet phi(z=d) = 0
                    self.b_z[j] -= 2.0 / (dz_j * dz_j)
                self.b_z[j] -= (self.a_z[j] + self.c_z[j])

            if self.nr > 1:
                w_sqrt = np.sqrt(grid.r_centers * grid.dr)
                self._w_sqrt = w_sqrt
                self._inv_w_sqrt = 1.0 / w_sqrt
                off_sym = np.sqrt(self.c_r[:-1] * self.a_r[1:])
                eigvals, eigvecs = eigh_tridiagonal(self.b_r, off_sym)
                self._lam_r = np.minimum(eigvals, 0.0).astype(np.float64)
                self._Q_r = np.ascontiguousarray(eigvecs, dtype=np.float64)
            else:
                self._w_sqrt = np.ones(1, dtype=np.float64)
                self._inv_w_sqrt = np.ones(1, dtype=np.float64)
                self._lam_r = np.zeros(1, dtype=np.float64)
                self._Q_r = np.ones((1, 1), dtype=np.float64)

            # Pre-factor Thomas along z for all Nr radial modes: shapes (Nz, Nr)
            self._mult_z, self._inv_diag_z = _thomas_factor_batched(self.a_z, self.b_z, self.c_z, self._lam_r)

    def solve_potential_sc(self, rho_c_m3: np.ndarray) -> np.ndarray:
        """
        Solve for space-charge perturbation potential phi_sc [V] given net charge density
        rho_c_m3 = e * (n_p - n_e - n_nu - n_ns) [C/m^3], shape (Nr, Nz).
        """
        rhs = -rho_c_m3 / EPSILON_0
        if self.is_z_uniform:
            rhs_hat = np.ascontiguousarray(dst(rhs, type=self.dst_type, axis=1, norm="ortho"))
            if self.nr == 1:
                phi_hat = rhs_hat / self.lam_z[None, :]
            else:
                phi_hat = _thomas_solve_batched(rhs_hat, self.c_r, self._mult, self._inv_diag)
            phi_sc = idst(phi_hat, type=self.dst_type, axis=1, norm="ortho")
            return np.ascontiguousarray(phi_sc, dtype=np.float64)

        # Stretched-z exact solve via radial eigenmodes + batched Thomas along z
        rhs_sym = rhs * self._w_sqrt[:, None]
        rhs_hat_T = np.ascontiguousarray((self._Q_r.T @ rhs_sym).T)  # shape (Nz, Nr)
        sol_hat_T = _thomas_solve_batched(rhs_hat_T, self.c_z, self._mult_z, self._inv_diag_z)
        phi_sym = self._Q_r @ sol_hat_T.T
        phi_sc = phi_sym * self._inv_w_sqrt[:, None]
        return np.ascontiguousarray(phi_sc, dtype=np.float64)

    def solve_from_densities(
        self,
        ne: np.ndarray,
        nnu: np.ndarray,
        nns: np.ndarray,
        np_ion: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Solve 2D Poisson equation from carrier densities [m^-3] and compute exact
        electric field components at faces and cell centers.
        """
        rho = E_CHARGE * (np_ion - ne - nnu - nns)
        phi_sc = self.solve_potential_sc(rho)
        phi_total = phi_sc + self.phi_laplace_z[None, :]

        # Radial face E_r = -d(phi_sc)/dr
        E_r_face = np.zeros((self.nr + 1, self.nz), dtype=np.float64)
        if self.nr > 1:
            E_r_face[1:-1, :] = -(phi_sc[1:, :] - phi_sc[:-1, :]) / self.grid.dr_centers[:, None]

        # Axial face E_z = E0_z - d(phi_sc)/dz (exact on both uniform and stretched z)
        E_z_face = np.empty((self.nr, self.nz + 1), dtype=np.float64)
        E_z_face[:, 1:-1] = self.E0_z - (phi_sc[:, 1:] - phi_sc[:, :-1]) / self.grid.dz_centers[None, :]
        if self.dst_mode == "dst2_cell" or not self.is_z_uniform:
            E_z_face[:, 0] = self.E0_z - 2.0 * phi_sc[:, 0] / self.grid.dz_arr[0]
            E_z_face[:, -1] = self.E0_z + 2.0 * phi_sc[:, -1] / self.grid.dz_arr[-1]
        else:
            E_z_face[:, 0] = self.E0_z - phi_sc[:, 0] / self.dz
            E_z_face[:, -1] = self.E0_z + phi_sc[:, -1] / self.dz

        E_r_cell = 0.5 * (E_r_face[:-1, :] + E_r_face[1:, :])
        E_z_cell = 0.5 * (E_z_face[:, :-1] + E_z_face[:, 1:])

        E0_mag = max(abs(self.E0_z), 1.0e-30)
        dE_mag = np.sqrt(E_r_cell ** 2 + (E_z_cell - self.E0_z) ** 2)
        max_distort = float(np.max(dE_mag) / E0_mag)

        return phi_total, E_r_face, E_z_face, E_r_cell, E_z_cell, max_distort

    def discrete_laplacian(self, phi_sc: np.ndarray) -> np.ndarray:
        """Apply the exact discrete cylindrical Laplacian L_r + L_z to verify machine-precision residual."""
        lap = np.zeros_like(phi_sc)
        if self.is_z_uniform:
            if self.dst_mode == "dst2_cell":
                phi_left = np.concatenate([-phi_sc[:, :1], phi_sc[:, :-1]], axis=1)
                phi_right = np.concatenate([phi_sc[:, 1:], -phi_sc[:, -1:]], axis=1)
            else:
                z0 = np.zeros((self.nr, 1), dtype=np.float64)
                phi_left = np.concatenate([z0, phi_sc[:, :-1]], axis=1)
                phi_right = np.concatenate([phi_sc[:, 1:], z0], axis=1)
            lap += (phi_left - 2.0 * phi_sc + phi_right) / (self.dz ** 2)
        else:
            lap += phi_sc * self.b_z[None, :]
            lap[:, 1:] += phi_sc[:, :-1] * self.a_z[None, 1:]
            lap[:, :-1] += phi_sc[:, 1:] * self.c_z[None, :-1]

        if self.nr > 1:
            lap += self.b_r[:, None] * phi_sc
            lap[1:, :] += self.a_r[1:, None] * phi_sc[:-1, :]
            lap[:-1, :] += self.c_r[:-1, None] * phi_sc[1:, :]
        return lap
