"""Literature verification tests reproducing de Urquijo et al. (2007) Figs. 1–9 & 2D physics."""

from __future__ import annotations

import numpy as np
from shared.verification import run_full_literature_verification


def test_full_literature_verification_suite(tmp_path):
    report = run_full_literature_verification(out_dir=tmp_path)
    assert report["all_passed"], f"Verification failures: {report}"
    bm = report["benchmarks"]
    assert "Fig3_Laser_Diffusion" in bm and bm["Fig3_Laser_Diffusion"]["passed"]
    assert "Figs8_9b_Independent_1D_Oracle" in bm and bm["Figs8_9b_Independent_1D_Oracle"]["passed"]
    cp = bm["Charge_Conservation_and_Poisson"]
    for key in (
        "poisson_mms_order_phi_uniform",
        "poisson_mms_order_ez_uniform",
        "poisson_mms_order_er_uniform",
        "poisson_mms_order_phi_z0_refined",
        "poisson_mms_order_ez_z0_refined",
        "poisson_mms_order_er_z0_refined",
    ):
        assert key in cp and cp[key] >= 1.8, f"Missing or low Poisson MMS order {key}: {cp}"
