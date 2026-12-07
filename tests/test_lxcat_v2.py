"""Unit and acceptance tests for Audit A03 E1.1 (LXCat v2 conversions, readers, schema v2, PCHIP, GUI)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from shared.lxcat_convert import (
    bulk_to_flux_first_order,
    flux_to_bulk_first_order,
    pt_to_sst_alpha,
    sst_to_pt_nu,
    sst_to_pt_alpha,
    convert_pt_bulk_to_sst_flux,
    convert_sst_flux_to_pt_bulk,
)

ROOT = Path(__file__).resolve().parent.parent


def test_e1_1_convert_bulk_flux_and_pt_sst_exact_continuity():
    """Audit A03 E1.1: bulk<->flux and PT<->SST conversions match exact steady-state continuity to 1e-10."""
    W = np.array([5.0e4, 1.25e5, 2.4e5])        # m/s
    DL = np.array([0.2, 1.0, 5.0])              # m^2/s
    alpha_pt = np.array([-100.0, 80.0, 500.0])  # m^-1
    nu = alpha_pt * W                           # s^-1

    # 1. Exact steady-state continuity: W * alpha_SST - D_L * alpha_SST^2 = nu
    alpha_sst = pt_to_sst_alpha(W, DL, nu)
    lhs = W * alpha_sst - DL * (alpha_sst ** 2)
    assert np.allclose(lhs, nu, rtol=1e-12, atol=1e-12)

    # 2. Direct formula match [W - sqrt(W^2 - 4*DL*nu)] / (2*DL) to 1e-10
    alpha_sst_direct = (W - np.sqrt(W ** 2 - 4.0 * DL * nu)) / (2.0 * DL)
    assert np.allclose(alpha_sst, alpha_sst_direct, rtol=1e-10, atol=1e-10)

    # 3. Exact round-trip PT -> SST -> PT
    nu_rt = sst_to_pt_nu(W, DL, alpha_sst)
    assert np.allclose(nu_rt, nu, rtol=1e-12)
    alpha_pt_rt = sst_to_pt_alpha(W, DL, alpha_sst)
    assert np.allclose(alpha_pt_rt, alpha_pt, rtol=1e-12)

    # 4. Zero-diffusion limit D_L -> 0: alpha_SST == nu / W == alpha_PT (no 0/0 NaN!)
    assert np.isclose(pt_to_sst_alpha(1.25e5, 0.0, 80.0 * 1.25e5), 80.0, rtol=1e-14)

    # 5. Bulk <-> Flux first-order round-trip to 1e-12
    w_flux = bulk_to_flux_first_order(W, alpha_pt, DL)
    assert np.allclose(w_flux, W - alpha_pt * DL, rtol=1e-14)
    W_rt = flux_to_bulk_first_order(w_flux, alpha_pt, DL)
    assert np.allclose(W_rt, W, rtol=1e-14)

    # 6. Helper dict conversions
    d1 = convert_pt_bulk_to_sst_flux(1.25e5, 80.0, 1.0)
    assert np.isclose(d1["w_flux_ms"], 1.25e5 - 80.0, rtol=1e-14)
    assert np.isclose(d1["alpha_sst_net_m1"], pt_to_sst_alpha(1.25e5, 1.0, 80.0 * 1.25e5), rtol=1e-14)

    d2 = convert_sst_flux_to_pt_bulk(d1["w_flux_ms"], d1["alpha_sst_net_m1"], 1.0)
    assert np.isclose(d2["W_bulk_ms"], d1["w_flux_ms"] + d1["alpha_sst_net_m1"] * 1.0, rtol=1e-14)

    # 7. Non-physical discriminant W^2 < 4*DL*nu raises ValueError
    with pytest.raises(ValueError, match="discriminant"):
        pt_to_sst_alpha(1.0e4, 100.0, 1.0e9)
