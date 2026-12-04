"""CLI acceptance tests (Audit P3 / M3 and round-trip reproducibility)."""

from __future__ import annotations

import numpy as np

from shared.config import (
    SimulationConfig,
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    NumericsConfig,
)
from cpu_version.solver import run_cpu_simulation
import simav_axisimetrico


def test_p3_cli_preserves_preset_mesh_and_json_roundtrip(tmp_path, capsys):
    """Audit P3 (M3): CLI must preserve preset mesh (16x200 for Fig. 4) and JSON config mesh/waveform."""
    # 1. Preset run without --nr/--nz must keep Fig. 4's native 16x200 mesh
    out_preset = tmp_path / "fig4.npz"
    rc = simav_axisimetrico.main([
        "run",
        "--preset", "deUrquijo2007_Fig4_IonDrift",
        "--t-end-ns", "400",
        "--out", str(out_preset),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "16x200" in captured, f"Expected 16x200 in CLI output, got:\n{captured}"
    data = np.load(out_preset)
    assert data["ne_final"].shape == (16, 200), f"Expected (16, 200), got {data['ne_final'].shape}"

    # 2. JSON config exported from GUI / SimulationConfig.to_json() must reproduce exact waveform & mesh
    cfg = SimulationConfig(
        mesh=MeshConfig(gap_d_cm=2.0, r_max_cm=4.0, r_elec_cm=3.5, nr=10, nz=96, beta_stretch=1.8),
        laser=LaserCathodeConfig(
            beam_diameter_1e2_mm=4.0,
            pulse_type="uv_laser_eq7",
            fwhm_ns=5.0,
            n0_electrons=1.0e6,
            back_diffusion_model="ideal",
        ),
        swarm=SwarmConfig(alpha_cm1=5.0, eta_cm1=4.0, ve_cms=1.25e7, DL_e_cm2s=5.0e3, DT_e_cm2s=5.0e3),
        numerics=NumericsConfig(t_end_ns=120.0, cfl=0.35, output_samples=120, backend="numba_cpu"),
        label="GUI Export Round-Trip",
    )
    cfg_path = tmp_path / "gui_export.json"
    cfg_path.write_text(cfg.to_json(), encoding="utf-8")

    direct_res = run_cpu_simulation(cfg)

    out_json = tmp_path / "cli_roundtrip.npz"
    rc2 = simav_axisimetrico.main(["run", "--config", str(cfg_path), "--out", str(out_json)])
    assert rc2 == 0
    cli_data = np.load(out_json)
    assert cli_data["ne_final"].shape == (10, 96), f"Expected (10, 96), got {cli_data['ne_final'].shape}"
    assert np.allclose(cli_data["time_s"], direct_res.time_s, rtol=1e-12, atol=1e-18)
    assert np.allclose(cli_data["I_sato"], direct_res.I_sato, rtol=1e-12, atol=1e-18)


def test_phase_b_cli_and_deprecation_shim(capsys):
    """Phase B rename acceptance: simav_axisimetrico list-presets and legacy shim both work."""
    import importlib

    rc_new = simav_axisimetrico.main(["list-presets"])
    assert rc_new == 0
    out_new = capsys.readouterr().out
    assert "deUrquijo2007_Fig1a_Dirac" in out_new

    legacy_mod = importlib.import_module("simav" + "3d")
    rc_old = legacy_mod.main(["list-presets"])
    assert rc_old == 0
    cap_old = capsys.readouterr()
    assert "DEPRECATION NOTICE" in cap_old.err
    assert "deUrquijo2007_Fig1a_Dirac" in cap_old.out
