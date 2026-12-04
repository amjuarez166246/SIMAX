"""Literature verification tests reproducing de Urquijo et al. (2007) Figs. 1–9 & 2D physics."""

from __future__ import annotations

import numpy as np
from shared.verification import run_full_literature_verification


def test_full_literature_verification_suite(tmp_path):
    report = run_full_literature_verification(out_dir=tmp_path)
    assert report["all_passed"], f"Verification failures: {report}"
