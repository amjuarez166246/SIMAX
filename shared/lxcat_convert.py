"""
Exact and first-order physical conversions between Pulsed-Townsend (PT) / Bulk
and Steady-State Townsend (SST) / Flux swarm transport definitions (Audit A03 E1.1-4).

Physics reference:
  - 1D steady-state electron continuity equation with constant coefficients (W, D_L, nu):
        W * dn/dz - D_L * d^2n/dz^2 = nu * n
    Substituting n(z) = n_0 * exp(alpha_SST * z) gives the exact quadratic relation:
        W * alpha_SST - D_L * alpha_SST^2 = nu = alpha_PT * W
    whose physical branch (smooth as D_L -> 0) is:
        alpha_SST = [W - sqrt(W^2 - 4 * D_L * nu)] / (2 * D_L)
                  = 2 * nu / [W + sqrt(W^2 - 4 * D_L * nu)]
  - First-order bulk <-> flux drift velocity relation (Tagashira / Robson / Petrovic):
        w_flux ≈ W_bulk - (alpha - eta) * D_L
        W_bulk ≈ w_flux + (alpha - eta) * D_L
"""

from __future__ import annotations

from typing import Dict, Union
import warnings
import numpy as np

ArrayLike = Union[float, np.ndarray]

_FIRST_ORDER_X_WARN_THRESHOLD = 0.2


def _warn_if_large_x(W_ms: np.ndarray, DL_m2s: np.ndarray, alpha_or_nu: np.ndarray, *, is_nu: bool = False) -> None:
    """Emit UserWarning when dimensionless diffusion-reaction parameter x = |4 * D_L * nu / W^2| > 0.2 (A04 G8)."""
    W_safe = np.maximum(np.abs(W_ms), 1.0e-30)
    if is_nu:
        x = np.abs(4.0 * DL_m2s * alpha_or_nu / (W_safe * W_safe))
    else:
        x = np.abs(4.0 * DL_m2s * alpha_or_nu / W_safe)
    max_x = float(np.max(x)) if x.size > 0 else 0.0
    if max_x > _FIRST_ORDER_X_WARN_THRESHOLD:
        warnings.warn(
            f"First-order bulk/flux conversion loses accuracy when x = 4*D_L*nu/W^2 = {max_x:.3f} "
            f"> {_FIRST_ORDER_X_WARN_THRESHOLD:.1f}; use direct Boltzmann bulk/flux coefficients "
            "rather than first-order conversion in strong diffusion-reaction regimes.",
            UserWarning,
            stacklevel=3,
        )


def _maybe_scalar(val: np.ndarray, was_scalar: bool) -> ArrayLike:
    return float(val.item()) if was_scalar else val


def bulk_to_flux_first_order(
    W_bulk_ms: ArrayLike,
    alpha_net_m1: ArrayLike,
    DL_m2s: ArrayLike,
) -> ArrayLike:
    """First-order conversion from bulk drift velocity W [m/s] to flux drift velocity w [m/s]:
    w = W - (alpha - eta) * D_L."""
    was_scalar = np.ndim(W_bulk_ms) == 0 and np.ndim(alpha_net_m1) == 0 and np.ndim(DL_m2s) == 0
    W = np.asarray(W_bulk_ms, dtype=np.float64)
    anet = np.asarray(alpha_net_m1, dtype=np.float64)
    DL = np.asarray(DL_m2s, dtype=np.float64)
    if np.any(W <= 0.0):
        raise ValueError("W_bulk_ms must be strictly positive.")
    if np.any(DL < 0.0):
        raise ValueError("DL_m2s must be non-negative.")
    _warn_if_large_x(W, DL, anet, is_nu=False)
    w = W - anet * DL
    return _maybe_scalar(w, was_scalar)


def flux_to_bulk_first_order(
    w_flux_ms: ArrayLike,
    alpha_net_m1: ArrayLike,
    DL_m2s: ArrayLike,
) -> ArrayLike:
    """First-order conversion from flux drift velocity w [m/s] to bulk drift velocity W [m/s]:
    W = w + (alpha - eta) * D_L."""
    was_scalar = np.ndim(w_flux_ms) == 0 and np.ndim(alpha_net_m1) == 0 and np.ndim(DL_m2s) == 0
    w = np.asarray(w_flux_ms, dtype=np.float64)
    anet = np.asarray(alpha_net_m1, dtype=np.float64)
    DL = np.asarray(DL_m2s, dtype=np.float64)
    if np.any(w <= 0.0):
        raise ValueError("w_flux_ms must be strictly positive.")
    if np.any(DL < 0.0):
        raise ValueError("DL_m2s must be non-negative.")
    W = w + anet * DL
    _warn_if_large_x(W, DL, anet, is_nu=False)
    return _maybe_scalar(W, was_scalar)


def pt_to_sst_alpha(
    W_ms: ArrayLike,
    DL_m2s: ArrayLike,
    nu_s1: ArrayLike,
) -> ArrayLike:
    """Exact Pulsed-Townsend net ionization rate nu [s^-1] -> Steady-State Townsend alpha_SST [m^-1]:
    alpha_SST = [W - sqrt(W^2 - 4 * D_L * nu)] / (2 * D_L)
              = 2 * nu / [W + sqrt(W^2 - 4 * D_L * nu)]  (cancellation-free as D_L -> 0)."""
    was_scalar = np.ndim(W_ms) == 0 and np.ndim(DL_m2s) == 0 and np.ndim(nu_s1) == 0
    W = np.asarray(W_ms, dtype=np.float64)
    DL = np.asarray(DL_m2s, dtype=np.float64)
    nu = np.asarray(nu_s1, dtype=np.float64)
    if np.any(W <= 0.0):
        raise ValueError("W_ms must be strictly positive.")
    if np.any(DL < 0.0):
        raise ValueError("DL_m2s must be non-negative.")
    disc = W * W - 4.0 * DL * nu
    if np.any(disc < 0.0):
        raise ValueError(
            f"Non-physical discriminant W^2 - 4*D_L*nu = {float(np.min(disc)):.4e} < 0; "
            "no real steady-state Townsend spatial growth root exists."
        )
    alpha_sst = (2.0 * nu) / (W + np.sqrt(disc))
    return _maybe_scalar(alpha_sst, was_scalar)


def sst_to_pt_nu(
    W_ms: ArrayLike,
    DL_m2s: ArrayLike,
    alpha_sst_m1: ArrayLike,
) -> ArrayLike:
    """Exact Steady-State Townsend alpha_SST [m^-1] -> Pulsed-Townsend net ionization rate nu [s^-1]:
    nu = alpha_SST * W - D_L * alpha_SST^2."""
    was_scalar = np.ndim(W_ms) == 0 and np.ndim(DL_m2s) == 0 and np.ndim(alpha_sst_m1) == 0
    W = np.asarray(W_ms, dtype=np.float64)
    DL = np.asarray(DL_m2s, dtype=np.float64)
    a_sst = np.asarray(alpha_sst_m1, dtype=np.float64)
    if np.any(W <= 0.0):
        raise ValueError("W_ms must be strictly positive.")
    if np.any(DL < 0.0):
        raise ValueError("DL_m2s must be non-negative.")
    nu = a_sst * W - DL * (a_sst * a_sst)
    return _maybe_scalar(nu, was_scalar)


def sst_to_pt_alpha(
    W_ms: ArrayLike,
    DL_m2s: ArrayLike,
    alpha_sst_m1: ArrayLike,
) -> ArrayLike:
    """Exact alpha_PT = nu / W = alpha_SST - (D_L / W) * alpha_SST^2 [m^-1]."""
    was_scalar = np.ndim(W_ms) == 0 and np.ndim(DL_m2s) == 0 and np.ndim(alpha_sst_m1) == 0
    nu = sst_to_pt_nu(W_ms, DL_m2s, alpha_sst_m1)
    W = np.asarray(W_ms, dtype=np.float64)
    alpha_pt = np.asarray(nu, dtype=np.float64) / W
    return _maybe_scalar(alpha_pt, was_scalar)


def convert_pt_bulk_to_sst_flux(
    W_bulk_ms: float,
    alpha_pt_net_m1: float,
    DL_m2s: float,
) -> Dict[str, float]:
    """Convert fitted (standard_drift: W_bulk, alpha_PT) -> equivalent (flux_coupled: w_flux, alpha_SST)."""
    nu_s1 = float(alpha_pt_net_m1) * float(W_bulk_ms)
    w_flux = float(bulk_to_flux_first_order(W_bulk_ms, alpha_pt_net_m1, DL_m2s))
    alpha_sst = float(pt_to_sst_alpha(W_bulk_ms, DL_m2s, nu_s1))
    return {
        "W_bulk_ms": float(W_bulk_ms),
        "alpha_pt_net_m1": float(alpha_pt_net_m1),
        "nu_s1": nu_s1,
        "w_flux_ms": w_flux,
        "alpha_sst_net_m1": alpha_sst,
    }


def convert_sst_flux_to_pt_bulk(
    w_flux_ms: float,
    alpha_sst_net_m1: float,
    DL_m2s: float,
) -> Dict[str, float]:
    """Convert fitted (flux_coupled: w_flux, alpha_SST) -> equivalent (standard_drift: W_bulk, alpha_PT)."""
    W_bulk = float(flux_to_bulk_first_order(w_flux_ms, alpha_sst_net_m1, DL_m2s))
    nu_s1 = float(sst_to_pt_nu(W_bulk, DL_m2s, alpha_sst_net_m1))
    alpha_pt = nu_s1 / W_bulk
    return {
        "w_flux_ms": float(w_flux_ms),
        "alpha_sst_net_m1": float(alpha_sst_net_m1),
        "W_bulk_ms": W_bulk,
        "nu_s1": nu_s1,
        "alpha_pt_net_m1": alpha_pt,
    }
