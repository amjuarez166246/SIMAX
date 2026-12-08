"""
SIMAV_AXISIMETRICO — Interactive GUI for 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Simulation.
Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM).

Run via:
  streamlit run gui/app.py
or via the desktop shortcut / CLI launcher (`python simav_axisimetrico.py gui`).
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
from pathlib import Path

# Ensure repository root is importable when Streamlit runs gui/app.py directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from shared.config import (
    SimulationConfig,
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    CircuitConfig,
    SpaceChargeConfig,
    NumericsConfig,
)
from shared.constants import gas_number_density, reduced_field_to_E, pulse_energy_to_photons, HV_355NM_EV, E_PHOTON_355NM_J
from shared.grid import CylindricalGrid, assess_hardware_mesh
from shared.cathode import (
    radial_profile_analytic,
    transverse_chord_source_2d,
    uv_laser_pulse_eq7,
    compute_escape_probability,
)
from shared.circuit import rc_time_constant_s
from shared.swarm_presets import (
    list_all_preset_names,
    load_preset_by_name,
    GAS_SWARM_TABLES,
)
from shared.lxcat import (
    GAS_TABLE_PROVENANCE,
    load_gas_table_json,
    register_gas_table,
    validate_table_model_consistency,
)
from shared.analytical import (
    raether_electron_current,
    brambring_electron_current,
    ionic_drift_analytical,
)
from cpu_version.solver import run_cpu_simulation
from gpu_version.solver import detect_cuda_devices, run_gpu_simulation


st.set_page_config(
    page_title="SIMAV_AXISIMETRICO — ICF-UNAM 2D Pulsed Townsend Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


AUTOLOAD_GAS_ERRORS: list[tuple[str, str]] = []


def _autoload_gas_tables(
    gas_data_dir: Path | None = None,
    *,
    errors_out: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Auto-load all non-TEMPLATE *.json gas-packs from shared/gas_data/ on GUI startup (A03 E1.1-5 & A04 G9).

    Uses overwrite=True for valid gas-packs and records every failed file (filename, reason)
    into `AUTOLOAD_GAS_ERRORS` and optional `errors_out` instead of hiding errors silently.
    """
    target_dir = gas_data_dir if gas_data_dir is not None else (ROOT_DIR / "shared" / "gas_data")
    loaded: list[str] = []
    errs: list[tuple[str, str]] = []
    if target_dir.exists():
        for fp in sorted(target_dir.glob("*.json")):
            if fp.name.upper().startswith("TEMPLATE_"):
                continue
            try:
                tbl, prov = load_gas_table_json(fp)
                register_gas_table(tbl, prov, overwrite=True)
                loaded.append(tbl.name)
            except Exception as exc:
                errs.append((fp.name, str(exc)))
    AUTOLOAD_GAS_ERRORS[:] = errs
    if errors_out is not None:
        errors_out.extend(errs)
    return loaded


def _format_gas_provenance_badge(gas_name: str) -> tuple[str, str]:
    """Return (level, badge_markdown) summarizing table verification status and bulk/flux definition."""
    prov = GAS_TABLE_PROVENANCE.get(gas_name)
    if prov is None:
        return "warning", f"**{gas_name}** — `unverified` | transport=`unspecified` | townsend=`unspecified`"
    status = prov.verification_status
    level = "warning" if status == "unverified" else "success"
    badge = (
        f"**{gas_name}** — `{status}` | "
        f"transport=`{prov.transport_definition}` | "
        f"townsend=`{prov.townsend_definition}` | "
        f"source: {prov.source_database or 'n/a'}"
    )
    return level, badge


def _check_gui_run_consistency(cfg: SimulationConfig) -> tuple[bool, str | None]:
    """Check A03 E1.1-4 table-model consistency matrix for the GUI Run button.
    Returns (allowed, message). If verified mode fails consistency, allowed=False blocks Run."""
    sc_active = bool(cfg.space_charge.enabled and cfg.space_charge.swarm_scaling_mode == "field_dependent_table")
    tbl_name = (
        (cfg.space_charge.gas_table_name or cfg.swarm.gas_name)
        if sc_active
        else cfg.swarm.coefficients_from_table
    )
    if tbl_name is None:
        return True, None
    try:
        adv = validate_table_model_consistency(tbl_name, cfg.swarm.reaction_mode, emit_warning=False)
        return True, adv
    except ValueError as exc:
        return False, str(exc)


def _init_state():
    if "gas_tables_autoloaded" not in st.session_state:
        autoload_errs: list[tuple[str, str]] = []
        st.session_state.gas_tables_autoloaded = _autoload_gas_tables(errors_out=autoload_errs)
        st.session_state.gas_tables_autoload_errors = autoload_errs
    if "active_config" not in st.session_state:
        st.session_state.active_config = load_preset_by_name("ICF-UNAM 3.0cm SF6 (50 Torr, 361 Td)", nr=48, nz=256)
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "selected_preset" not in st.session_state:
        st.session_state.selected_preset = "ICF-UNAM 3.0cm SF6 (50 Torr, 361 Td)"


def _plot_grid_preview(
    grid: CylindricalGrid,
    beam_d_mm: float,
    r_elec_cm: float,
    excitation_mode: str = "axial_cathode",
    z0_cm: float = 1.5,
    ionization_order_m: int = 1,
) -> go.Figure:
    """Interactive stretched (r, z) mesh preview overlaid with 1/e^2 laser diameter D, z_0 beam, and R_elec."""
    is_transverse = excitation_mode in ("transverse_volume", "hybrid_volume_cathode")
    right_title = (
        f"Azimuthally Averaged Chord Source S_rz(r, z) at z₀ = {z0_cm:.2f} cm"
        if is_transverse
        else "Cathode Radial Laser Profile S_r(r) & 1/e² Spot"
    )
    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=(
            "Stretched Axisymmetric (r, z) Mesh (decimated for clarity)",
            right_title,
        ),
    )

    r_cm = grid.r_faces * 100.0
    z_cm = grid.z_faces * 100.0
    r_step = max(1, len(r_cm) // 48)
    z_step = max(1, len(z_cm) // 56)
    r_sub = r_cm[::r_step]
    z_sub = z_cm[::z_step]

    xs, ys = [], []
    for rv in r_sub:
        xs.extend([0.0, grid.d * 100.0, None])
        ys.extend([rv, rv, None])
    for zv in z_sub:
        xs.extend([zv, zv, None])
        ys.extend([0.0, grid.r_max * 100.0, None])

    fig.add_trace(
        go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(100,149,237,0.45)", width=1), name="FV Mesh"),
        row=1, col=1,
    )

    r_beam_cm = 0.5 * beam_d_mm / 10.0
    r_core_cm = grid.r_core * 100.0
    fig.add_hline(
        y=r_beam_cm, line_dash="dash", line_color="#FF4B4B", line_width=2.0,
        annotation_text=f"1/e² radius D/2 = {r_beam_cm*10:.2f} mm",
        annotation_position="top right", row=1, col=1,
    )
    fig.add_hline(
        y=r_elec_cm, line_dash="dashdot", line_color="#2ECC71", line_width=2.0,
        annotation_text=f"Collector R_elec = {r_elec_cm:.2f} cm",
        annotation_position="top left", row=1, col=1,
    )

    if is_transverse:
        # Highlight transverse laser beam height z_0 and 1/e^2 axial envelope z_0 +/- D/2
        fig.add_vline(
            x=z0_cm, line_dash="solid", line_color="#E74C3C", line_width=2.5,
            annotation_text=f"Transverse z₀ = {z0_cm:.2f} cm",
            annotation_position="top right", row=1, col=1,
        )
        fig.add_vrect(
            x0=max(0.0, z0_cm - r_beam_cm), x1=min(grid.d * 100.0, z0_cm + r_beam_cm),
            fillcolor="rgba(231, 76, 60, 0.16)", line_width=0, row=1, col=1,
        )
        # Right subplot: 2D chord source heatmap S_rz(r, z)
        s_rz = transverse_chord_source_2d(grid, beam_d_mm * 1e-3, z0_cm * 1e-2, ionization_order_m=ionization_order_m)
        s_norm = s_rz / max(float(np.max(s_rz)), 1e-30)
        fig.add_trace(
            go.Heatmap(
                x=grid.z_centers * 100.0,
                y=grid.r_centers * 100.0,
                z=s_norm,
                colorscale="Plasma",
                colorbar=dict(title="S_rz / S_max", x=1.02),
                showscale=True,
            ),
            row=1, col=2,
        )
        fig.update_xaxes(title_text="Axial z [cm]", row=1, col=2)
        fig.update_yaxes(title_text="Radius r [cm]", row=1, col=2)
    else:
        fig.add_hline(
            y=r_core_cm, line_dash="dot", line_color="#FFA500", line_width=1.8,
            annotation_text=f"Fine Core 1.2D = {r_core_cm*10:.2f} mm",
            annotation_position="bottom right", row=1, col=1,
        )
        r_mm_plot = np.linspace(0.0, min(grid.r_max * 1000.0, max(3.0 * beam_d_mm, 12.0)), 300)
        sr_vals = radial_profile_analytic(r_mm_plot * 1e-3, beam_d_mm * 1e-3)
        sr_norm = sr_vals / max(float(np.max(sr_vals)), 1e-30)
        fig.add_trace(
            go.Scatter(
                x=r_mm_plot, y=sr_norm, mode="lines",
                fill="tozeroy", line=dict(color="#E74C3C", width=2.5),
                name="I(r) / I_0",
            ),
            row=1, col=2,
        )
        fig.add_vline(
            x=0.5 * beam_d_mm, line_dash="dash", line_color="#FF4B4B",
            annotation_text="D/2 (1/e²)", row=1, col=2,
        )
        r_c_mm = grid.r_centers * 1000.0
        mask_vis = r_c_mm <= r_mm_plot[-1]
        fig.add_trace(
            go.Scatter(
                x=r_c_mm[mask_vis], y=np.zeros(int(np.sum(mask_vis))),
                mode="markers", marker=dict(size=5, color="#3498DB", symbol="line-ns-open"),
                name="Radial cell centers",
            ),
            row=1, col=2,
        )
        fig.update_xaxes(title_text="Radius r [mm]", row=1, col=2)
        fig.update_yaxes(title_text="Normalized UV Intensity I(r)/I₀", row=1, col=2)

    fig.update_xaxes(title_text="Axial z [cm] (Cathode=0 → Anode=d)", row=1, col=1)
    fig.update_yaxes(title_text="Radius r [cm]", row=1, col=1)
    fig.update_layout(height=410, margin=dict(l=40, r=20, t=45, b=40), legend=dict(orientation="h", y=-0.22))
    return fig


def _plot_waveforms(res, cfg: SimulationConfig, log_y: bool, show_analytic: bool) -> go.Figure:
    """Interactive Plotly waveforms of Sato decomposed currents + RC oscilloscope signal."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.08,
        subplot_titles=(
            "Induced External Current (Sato / Shockley–Ramo) & RC-Filtered Oscilloscope Current",
            f"Oscilloscope Voltage V_meas(t) = R_load · I_meas(t)   (R_load = {cfg.circuit.r_load_ohm:.1f} Ω, τ_RC = {res.tau_rc_s*1e9:.2f} ns)",
        ),
    )

    t_ns = res.time_ns
    fig.add_trace(go.Scatter(x=t_ns, y=res.I_sato * 1e6, name="I_Sato (Total Ideal)", line=dict(color="#1F77B4", width=2.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_ns, y=res.I_meas * 1e6, name="I_meas (RC Filtered)", line=dict(color="#111111", width=2.0, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_ns, y=res.I_e * 1e6, name="I_e (Electrons)", line=dict(color="#E74C3C", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_ns, y=res.I_p * 1e6, name="I_p (Positive Ions)", line=dict(color="#27AE60", width=1.8)), row=1, col=1)
    if np.max(np.abs(res.I_nu)) > 0:
        fig.add_trace(go.Scatter(x=t_ns, y=res.I_nu * 1e6, name="I_nu (Unstable Neg. Ions)", line=dict(color="#9B59B6", width=1.6, dash="dot")), row=1, col=1)
    if np.max(np.abs(res.I_ns)) > 0:
        fig.add_trace(go.Scatter(x=t_ns, y=res.I_ns * 1e6, name="I_ns (Stable Neg. Ions)", line=dict(color="#F39C12", width=1.6, dash="dashdot")), row=1, col=1)

    if (
        show_analytic
        and (not cfg.space_charge.enabled)
        and cfg.swarm.delta_cm1 == 0.0
        and cfg.laser.excitation_mode == "axial_cathode"
    ):
        n0_eff = res.total_injected_electrons
        if cfg.laser.pulse_type == "dirac_delta":
            if cfg.swarm.DL_e_cm2s > 0:
                if cfg.swarm.reaction_mode == "standard_drift":
                    ie_ana = brambring_electron_current(
                        res.time_s, n0_eff, cfg.mesh.d_m, cfg.swarm.ve_ms,
                        cfg.swarm.alpha_m1, cfg.swarm.eta_m1, cfg.swarm.DL_e_m2s,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=t_ns, y=ie_ana * 1e6, name="Analytical I_e (Brambring 1964)",
                            mode="markers", marker=dict(size=4, color="#FF7F0E", symbol="circle-open"),
                        ),
                        row=1, col=1,
                    )
            else:
                ie_ana = raether_electron_current(
                    res.time_s, n0_eff, cfg.mesh.d_m, cfg.swarm.ve_ms,
                    cfg.swarm.alpha_m1, cfg.swarm.eta_m1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=t_ns, y=ie_ana * 1e6, name="Analytical I_e (Raether 1964)",
                        mode="markers", marker=dict(size=4, color="#FF7F0E", symbol="circle-open"),
                    ),
                    row=1, col=1,
                )
            if cfg.numerics.t_end_ns > 5.0 * (cfg.mesh.d_m / cfg.swarm.ve_ms) * 1e9 and cfg.swarm.DL_p_cm2s == 0.0:
                ip_a, in_a, itot_a = ionic_drift_analytical(
                    res.time_s, n0_eff, cfg.mesh.d_m, cfg.swarm.alpha_m1, cfg.swarm.eta_m1,
                    cfg.swarm.vp_ms, cfg.swarm.vnu_ms, cfg.swarm.ve_ms,
                )
                fig.add_trace(
                    go.Scatter(
                        x=t_ns, y=itot_a * 1e6, name="Analytical I_ions (Raether 1964)",
                        mode="markers", marker=dict(size=4, color="#2ECC71", symbol="diamond-open"),
                    ),
                    row=1, col=1,
                )

    fig.add_trace(
        go.Scatter(x=t_ns, y=res.V_meas * 1e3, name="V_meas [mV]", line=dict(color="#2C3E50", width=2.2), fill="tozeroy", fillcolor="rgba(44,62,80,0.12)"),
        row=2, col=1,
    )

    if log_y:
        fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(title_text="Current [µA]", row=1, col=1)
    fig.update_yaxes(title_text="Voltage [mV]", row=2, col=1)
    fig.update_xaxes(title_text="Time [ns]", row=2, col=1)
    fig.update_layout(height=620, margin=dict(l=55, r=25, t=45, b=45), hovermode="x unified")
    return fig


def _plot_2d_field(field: np.ndarray, r_centers_m: np.ndarray, z_centers_m: np.ndarray, title: str, unit: str, log_scale: bool = False) -> go.Figure:
    """Plot mirrored axisymmetric 2D (-r, +r) x z heatmap."""
    z_cm = z_centers_m * 100.0
    r_cm = r_centers_m * 100.0
    # Mirror across r = 0 for physical cross-section display
    r_full = np.concatenate([-r_cm[::-1], r_cm])
    data_full = np.concatenate([field[::-1, :], field], axis=0)
    if log_scale:
        vmax = max(float(np.max(data_full)), 1e-30)
        data_plot = np.log10(np.maximum(data_full, vmax * 1e-8))
        cb_title = f"log10({unit})"
    else:
        data_plot = data_full
        cb_title = unit

    fig = go.Figure(
        data=go.Heatmap(
            x=z_cm,
            y=r_full,
            z=data_plot,
            colorscale="Inferno",
            colorbar=dict(title=cb_title),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Axial position z [cm] (Cathode = 0 → Anode = d)",
        yaxis_title="Radial coordinate r [cm]",
        height=440,
        margin=dict(l=50, r=25, t=45, b=45),
    )
    return fig


def main():
    _init_state()
    st.title("⚡ SIMAV_AXISIMETRICO — 2D Axisymmetric Pulsed Townsend (TRT) Suite")
    st.caption(
        "Instituto de Ciencias Físicas, UNAM (ICF-UNAM) | Generalization of J. de Urquijo et al., "
        "IEEE Trans. Plasma Sci., 35(5), 1204–1209 (2007) to realistic 2D (r, z) parallel-plate chambers"
    )

    # Sidebar: Preset loader + 4 structured control panels
    with st.sidebar:
        st.header("Preset & Quick Load")
        presets = list_all_preset_names()
        chosen = st.selectbox("Experiment / Literature Preset", presets, index=presets.index(st.session_state.selected_preset))
        if st.button("Load Selected Preset", use_container_width=True):
            st.session_state.selected_preset = chosen
            st.session_state.active_config = load_preset_by_name(chosen, nr=32, nz=256)
            st.rerun()

        autoload_errors = st.session_state.get("gas_tables_autoload_errors") or []
        if autoload_errors:
            details = "\n".join(f"- `{fname}`: {err}" for fname, err in autoload_errors)
            st.warning(f"⚠️ Error al autocargar gas-packs en `shared/gas_data/`:\n{details}")

        cfg: SimulationConfig = st.session_state.active_config
        cuda_devs = detect_cuda_devices()

        # ---------------- PANEL 1: HARDWARE & MESH ----------------
        with st.expander("1. Hardware & Stretched (r, z) Mesh", expanded=True):
            target_label = st.radio(
                "Compute Target",
                ["CPU — Zenbook UX8407 (16-core)", "GPU — NVIDIA CUDA"],
                index=0,
            )
            is_gpu = target_label.startswith("GPU")
            if is_gpu:
                if cuda_devs:
                    st.success(f"CUDA GPU detected: {cuda_devs[0]}")
                else:
                    st.warning("No CUDA GPU detected on this host — will execute via TF-XLA CPU fallback.")
                backend = "tf_xla_gpu"
            else:
                backend = st.selectbox(
                    "CPU Compute Backend",
                    ["numba_cpu", "tf_xla_cpu"],
                    format_func=lambda x: "Numba Parallel JIT (Fastest, lightweight)" if x == "numba_cpu" else "TensorFlow XLA (16-thread float64)",
                )
            num_threads = st.slider("CPU Threads (UX8407 = 16)", 1, 32, int(cfg.numerics.num_threads))

            c1, c2 = st.columns(2)
            gap_d_cm = c1.number_input("Gap d [cm]", min_value=0.1, max_value=20.0, value=float(cfg.mesh.gap_d_cm), step=0.5)
            r_max_cm = c2.number_input("Wall R_max [cm]", min_value=0.5, max_value=30.0, value=float(cfg.mesh.r_max_cm), step=0.5)
            r_elec_cm = st.number_input("Collector R_elec [cm]", min_value=0.2, max_value=float(r_max_cm), value=min(float(cfg.mesh.r_elec_cm), float(r_max_cm)), step=0.2)

            c3, c4 = st.columns(2)
            nr = c3.number_input("Radial cells Nr", min_value=1, max_value=4096, value=int(cfg.mesh.nr), step=16)
            nz = c4.number_input("Axial cells Nz", min_value=16, max_value=8192, value=int(cfg.mesh.nz), step=64)
            c5, c6 = st.columns(2)
            beta_stretch = c5.slider("Stretch β", 0.0, 6.0, float(cfg.mesh.beta_stretch), 0.1)
            n_core_frac = c6.slider("Core cell fraction", 0.15, 0.85, float(cfg.mesh.n_core_frac), 0.05)
            outer_radial_bc = st.selectbox("Outer Wall BC (r = R_max)", ["zero_flux", "absorbing"], index=0 if cfg.mesh.outer_radial_bc == "zero_flux" else 1)
            pos_ion_anode_bc = st.selectbox(
                "Positive-Ion Anode BC (z = d)",
                ["absorbing", "zero_flux"],
                index=0 if cfg.mesh.positive_ion_anode_bc == "absorbing" else 1,
            )

        # ---------------- PANEL 2: 355 nm LASER & Al2O3 CATHODE / TRANSVERSE VOLUME ----------------
        with st.expander("2. 355 nm Nd:YAG Laser (Axial / Transverse / Hybrid)", expanded=True):
            mode_options = ["axial_cathode", "transverse_volume", "hybrid_volume_cathode"]
            mode_labels = {
                "axial_cathode": "Axial Cathode Photoemission (z = 0)",
                "transverse_volume": "Transverse Volume Laser (z₀ ∈ (0, d))",
                "hybrid_volume_cathode": "Hybrid (Volume + Stray Cathode Light)",
            }
            excitation_mode = st.selectbox(
                "Laser Excitation Mode",
                mode_options,
                index=mode_options.index(cfg.laser.excitation_mode),
                format_func=lambda x: mode_labels[x],
            )
            is_transverse = excitation_mode in ("transverse_volume", "hybrid_volume_cathode")

            beam_d_mm = st.number_input("1/e² Beam Diameter D = 2w₀ [mm]", min_value=0.2, max_value=40.0, value=float(cfg.laser.beam_diameter_1e2_mm), step=0.5)
            pulse_type = st.selectbox(
                "Temporal Pulse Profile",
                ["uv_laser_eq7", "dirac_delta"],
                index=0 if cfg.laser.pulse_type == "uv_laser_eq7" else 1,
                format_func=lambda x: "UV Laser Pulse Eq. (7) [FWHM = 1.15 T₀]" if x == "uv_laser_eq7" else "Instantaneous Dirac-Delta Pulse (t = 0)",
            )
            fwhm_ns = st.number_input("Laser Duration FWHM [ns]", min_value=0.1, max_value=100.0, value=float(cfg.laser.fwhm_ns), step=0.5, disabled=(pulse_type == "dirac_delta"))

            # Energy-parameterized transverse volume laser inputs
            if is_transverse:
                st.markdown("**Transverse Volume Laser Energy & Geometry (λ = 355 nm)**")
                e_unit = st.radio("Pulse Energy Unit", ["mJ", "µJ"], horizontal=True)
                if e_unit == "mJ":
                    e_pulse_mj = st.number_input("Pulse Energy E_pulse [mJ]", min_value=1e-4, max_value=1000.0, value=float(cfg.laser.pulse_energy_mj), step=0.5, format="%.4f")
                else:
                    e_pulse_uj = st.number_input("Pulse Energy E_pulse [µJ]", min_value=0.1, max_value=1e6, value=float(cfg.laser.pulse_energy_mj * 1e3), step=100.0, format="%.1f")
                    e_pulse_mj = e_pulse_uj * 1e-3

                yv1, yv2 = st.columns(2)
                eta_vol_exp = yv1.number_input("log₁₀(η_vol) [pairs/photon]", min_value=-18.0, max_value=-1.0, value=float(np.log10(max(cfg.laser.volume_yield_eta, 1e-18))), step=0.5)
                eta_vol = 10.0 ** eta_vol_exp
                ion_order_m = yv2.selectbox("Photoionization Order m", [1, 2], index=0 if cfg.laser.ionization_order_m == 1 else 1, format_func=lambda m: "m = 1 (Linear photodetach./aerosol)" if m == 1 else "m = 2 (1+1 REMPI quadratic)")
                e_ref_mj = st.number_input("Reference Energy E_ref [mJ] (for m = 2)", min_value=1e-4, max_value=1000.0, value=float(cfg.laser.energy_ref_mj), step=0.5, disabled=(ion_order_m == 1))

                z0_min = 0.05
                z0_max = max(0.10, float(gap_d_cm) - 0.05)
                z0_default = float(np.clip(cfg.laser.beam_height_z0_cm, z0_min, z0_max))
                beam_z0_cm = st.slider("Axial Beam Height z₀ [cm]", min_value=z0_min, max_value=z0_max, value=z0_default, step=0.05)
                refine_z = st.checkbox("Refine Δz locally around z₀", value=bool(cfg.mesh.refine_z_around_z0))

                n_ph_live = pulse_energy_to_photons(e_pulse_mj, 355.0)
                if ion_order_m == 1:
                    n0_vol_live = eta_vol * n_ph_live
                else:
                    n0_vol_live = eta_vol * pulse_energy_to_photons(e_ref_mj, 355.0) * ((e_pulse_mj / max(e_ref_mj, 1e-30)) ** ion_order_m)
                st.info(
                    f"355 nm (hν = {HV_355NM_EV:.3f} eV = {E_PHOTON_355NM_J:.3e} J)\n\n"
                    f"Photons/pulse **N_ph = {n_ph_live:.3e}**\n\n"
                    f"Created e⁻–ion pairs **N₀ = {n0_vol_live:.3e}**"
                )
                hybrid_frac = (
                    st.slider("Stray Cathode Fraction (N₀,cath / N₀,vol)", 0.0, 1.0, float(cfg.laser.hybrid_cathode_fraction), 0.02)
                    if excitation_mode == "hybrid_volume_cathode"
                    else float(cfg.laser.hybrid_cathode_fraction)
                )
                n0_electrons = float(cfg.laser.n0_electrons)
            else:
                e_pulse_mj = float(cfg.laser.pulse_energy_mj)
                eta_vol = float(cfg.laser.volume_yield_eta)
                ion_order_m = int(cfg.laser.ionization_order_m)
                e_ref_mj = float(cfg.laser.energy_ref_mj)
                beam_z0_cm = float(np.clip(cfg.laser.beam_height_z0_cm, 0.05, max(0.10, float(gap_d_cm) - 0.05)))
                refine_z = bool(cfg.mesh.refine_z_around_z0)
                hybrid_frac = float(cfg.laser.hybrid_cathode_fraction)
                n0_exp = st.number_input("log₁₀(N₀) Injected Photoelectrons", min_value=2.0, max_value=12.0, value=float(np.log10(max(cfg.laser.n0_electrons, 100.0))), step=0.5)
                n0_electrons = 10.0 ** n0_exp

            eps0_ev = st.number_input("Initial Kinetic Energy ε₀ [eV] (355 nm Al/Al₂O₃ ≈ 0.30)", min_value=0.0, max_value=5.0, value=float(cfg.laser.epsilon_0_ev), step=0.05)
            bd_options = ["thomson_loeb", "robin", "ideal"]
            bd_labels = {
                "thomson_loeb": "Thomson–Loeb Escape Factor (P_esc, no Robin sink)",
                "robin": "Kinetic Robin Sink (-(1/4) v_th (1-R_c) n_e, P_esc = 1)",
                "ideal": "Ideal 100% Escape (2007 Paper Mode)",
            }
            bd_idx = bd_options.index(cfg.laser.back_diffusion_model) if cfg.laser.back_diffusion_model in bd_options else 0
            bd_model = st.selectbox(
                "Cathode Back-Diffusion Model",
                bd_options,
                index=bd_idx,
                format_func=lambda x: bd_labels[x],
            )
            robin_kbt_ev = cfg.laser.robin_thermal_energy_ev
            if bd_model == "robin":
                use_custom_robin_e = st.checkbox(
                    "Set separate Robin thermal energy k_B T_e [eV] (default: use ε₀)",
                    value=(cfg.laser.robin_thermal_energy_ev is not None),
                )
                if use_custom_robin_e:
                    robin_kbt_ev = st.number_input(
                        "Robin Thermal Energy k_B T_e [eV] (v_th = √(8 e k_B T_e / π m_e))",
                        min_value=0.025,
                        max_value=5.0,
                        value=float(
                            cfg.laser.robin_thermal_energy_ev
                            if cfg.laser.robin_thermal_energy_ev is not None
                            else eps0_ev
                        ),
                        step=0.05,
                    )
                else:
                    robin_kbt_ev = None
            c7, c8 = st.columns(2)
            rc_refl = c7.slider("Al₂O₃ Reflection R_c", 0.0, 1.0, float(cfg.laser.surface_reflection_rc), 0.05, disabled=(bd_model == "ideal"))
            gamma_i = c8.number_input("Secondary γ_i", min_value=0.0, max_value=0.5, value=float(cfg.laser.secondary_emission_gamma_i), step=0.005, format="%.4f")

        # ---------------- PANEL 3: GAS, SWARM KINETICS & CIRCUIT ----------------
        with st.expander("3. Gas, Swarm Kinetics & RC Circuit", expanded=False):
            gas_name = st.selectbox("Gas Species", list(GAS_SWARM_TABLES.keys()), index=list(GAS_SWARM_TABLES.keys()).index(cfg.swarm.gas_name) if cfg.swarm.gas_name in GAS_SWARM_TABLES else 0)
            badge_level, badge_text = _format_gas_provenance_badge(gas_name)
            if badge_level == "success":
                st.success(f"🏷️ {badge_text}")
            else:
                st.warning(f"🏷️ {badge_text}")
            g1, g2, g3 = st.columns(3)
            p_torr = g1.number_input("p [Torr]", min_value=0.01, max_value=5000.0, value=float(cfg.swarm.pressure_torr), step=1.0)
            t_kelvin = g2.number_input("T [K]", min_value=100.0, max_value=1000.0, value=float(cfg.swarm.temperature_k), step=5.0)
            en_td = g3.number_input("E/N [Td]", min_value=1.0, max_value=2000.0, value=float(cfg.swarm.en_td), step=5.0)

            k1, k2 = st.columns(2)
            alpha_cm1 = k1.number_input("α [cm⁻¹]", min_value=0.0, max_value=500.0, value=float(cfg.swarm.alpha_cm1), step=0.1, format="%.3f")
            eta_cm1 = k2.number_input("η [cm⁻¹]", min_value=0.0, max_value=500.0, value=float(cfg.swarm.eta_cm1), step=0.1, format="%.3f")
            k3, k4 = st.columns(2)
            delta_cm1 = k3.number_input("δ [cm⁻¹] (Detachment)", min_value=0.0, max_value=500.0, value=float(cfg.swarm.delta_cm1), step=0.1, format="%.3f")
            sigma_cm1 = k4.number_input("σ [cm⁻¹] (Stabilization)", min_value=0.0, max_value=500.0, value=float(cfg.swarm.sigma_cm1), step=0.1, format="%.3f")

            v1, v2 = st.columns(2)
            ve_cms = v1.number_input("v_e [cm/s]", min_value=1e3, max_value=1e9, value=float(cfg.swarm.ve_cms), format="%.3e")
            vp_cms = v2.number_input("v_p [cm/s]", min_value=1e2, max_value=1e8, value=float(cfg.swarm.vp_cms), format="%.3e")
            v3, v4 = st.columns(2)
            vnu_cms = v3.number_input("v_nu [cm/s]", min_value=1e2, max_value=1e8, value=float(cfg.swarm.vnu_cms), format="%.3e")
            vns_cms = v4.number_input("v_ns [cm/s]", min_value=1e2, max_value=1e8, value=float(cfg.swarm.vns_cms), format="%.3e")

            d1, d2 = st.columns(2)
            DL_e = d1.number_input("D_{L,e} [cm²/s]", min_value=0.0, max_value=1e8, value=float(cfg.swarm.DL_e_cm2s), format="%.3e")
            DT_e = d2.number_input("D_{T,e} [cm²/s]", min_value=0.0, max_value=1e8, value=float(cfg.swarm.DT_e_cm2s), format="%.3e")
            d3, d4 = st.columns(2)
            DL_p = d3.number_input("D_{L,p} [cm²/s]", min_value=0.0, max_value=1e7, value=float(cfg.swarm.DL_p_cm2s), format="%.3e")
            DT_p = d4.number_input("D_{T,p} [cm²/s]", min_value=0.0, max_value=1e7, value=float(cfg.swarm.DT_p_cm2s), format="%.3e")

            reaction_mode = st.selectbox(
                "Reaction Term Formulation",
                ["flux_coupled_2007", "standard_drift"],
                index=0 if cfg.swarm.reaction_mode == "flux_coupled_2007" else 1,
                format_func=lambda x: "de Urquijo 2007 Flux-Coupled (Eqs. 1–4)" if x == "flux_coupled_2007" else "Standard Drift-Reaction Source",
            )
            st.markdown("**External RC Measuring Circuit**")
            rc1, rc2 = st.columns(2)
            r_load_ohm = rc1.number_input("R_load [Ω]", min_value=0.0, max_value=1e6, value=float(cfg.circuit.r_load_ohm), step=10.0)
            c_stray_pf = rc2.number_input("C_stray [pF]", min_value=0.0, max_value=5000.0, value=float(cfg.circuit.c_stray_pf), step=5.0)

        # ---------------- PANEL 4: SPACE-CHARGE (POISSON) & NUMERICS ----------------
        with st.expander("4. Space-Charge (2D Poisson) & Numerics", expanded=False):
            sc_enabled = st.checkbox("Enable Self-Consistent 2D Cylindrical Poisson Solver", value=bool(cfg.space_charge.enabled))
            sc_mode = st.selectbox(
                "Space-Charge Swarm Scaling",
                ["fixed_coefficients", "field_dependent_table"],
                index=0 if cfg.space_charge.swarm_scaling_mode == "fixed_coefficients" else 1,
                disabled=not sc_enabled,
                format_func=lambda x: "Fixed-Swarm-Coefficient (v_k scales with E)" if x == "fixed_coefficients" else "Field-Dependent Cubic-Spline Swarm Table (E/N)",
            )
            t_end_ns = st.number_input("Simulation End Time t_end [ns]", min_value=1.0, max_value=1e7, value=float(cfg.numerics.t_end_ns), step=20.0)
            n1, n2 = st.columns(2)
            cfl = n1.slider("CFL (≤ 0.45)", 0.05, 0.45, float(cfg.numerics.cfl), 0.05)
            flux_opts = ["muscl_koren", "sg_muscl", "muscl_vanleer", "scharfetter_gummel"]
            flux_idx = flux_opts.index(cfg.numerics.flux_scheme) if cfg.numerics.flux_scheme in flux_opts else 0
            flux_scheme = n2.selectbox("FV Flux Scheme", flux_opts, index=flux_idx)
            ti_opts = ["ssprk2", "ssprk3"]
            ti_idx = ti_opts.index(cfg.numerics.time_integrator) if cfg.numerics.time_integrator in ti_opts else 0
            time_int = st.selectbox("Time Integrator", ti_opts, index=ti_idx)
            use_multirate = st.checkbox("Enable Multi-Rate Ionic Sub-Cycling", value=bool(cfg.numerics.use_multirate))

    # Build current SimulationConfig by deepcopying cfg and updating only exposed widgets (Audit m10)
    live_cfg = copy.deepcopy(cfg)
    live_cfg.mesh.gap_d_cm = gap_d_cm
    live_cfg.mesh.r_max_cm = r_max_cm
    live_cfg.mesh.r_elec_cm = r_elec_cm
    live_cfg.mesh.nr = int(nr)
    live_cfg.mesh.nz = int(nz)
    live_cfg.mesh.beta_stretch = beta_stretch
    live_cfg.mesh.n_core_frac = n_core_frac
    live_cfg.mesh.outer_radial_bc = outer_radial_bc
    live_cfg.mesh.positive_ion_anode_bc = pos_ion_anode_bc
    live_cfg.mesh.refine_z_around_z0 = refine_z

    live_cfg.laser.excitation_mode = excitation_mode
    live_cfg.laser.beam_diameter_1e2_mm = beam_d_mm
    live_cfg.laser.pulse_type = pulse_type
    live_cfg.laser.fwhm_ns = fwhm_ns
    live_cfg.laser.n0_electrons = n0_electrons
    live_cfg.laser.epsilon_0_ev = eps0_ev
    live_cfg.laser.robin_thermal_energy_ev = robin_kbt_ev
    live_cfg.laser.back_diffusion_model = bd_model
    live_cfg.laser.surface_reflection_rc = rc_refl
    live_cfg.laser.secondary_emission_gamma_i = gamma_i
    live_cfg.laser.enable_robin_sink = False
    live_cfg.laser.pulse_energy_mj = e_pulse_mj
    live_cfg.laser.energy_ref_mj = e_ref_mj
    live_cfg.laser.volume_yield_eta = eta_vol
    live_cfg.laser.ionization_order_m = ion_order_m
    live_cfg.laser.beam_height_z0_cm = beam_z0_cm
    live_cfg.laser.hybrid_cathode_fraction = hybrid_frac

    live_cfg.swarm.gas_name = gas_name
    live_cfg.swarm.pressure_torr = p_torr
    live_cfg.swarm.temperature_k = t_kelvin
    live_cfg.swarm.en_td = en_td
    live_cfg.swarm.alpha_cm1 = alpha_cm1
    live_cfg.swarm.eta_cm1 = eta_cm1
    live_cfg.swarm.delta_cm1 = delta_cm1
    live_cfg.swarm.sigma_cm1 = sigma_cm1
    live_cfg.swarm.ve_cms = ve_cms
    live_cfg.swarm.vnu_cms = vnu_cms
    live_cfg.swarm.vns_cms = vns_cms
    live_cfg.swarm.vp_cms = vp_cms
    live_cfg.swarm.DL_e_cm2s = DL_e
    live_cfg.swarm.DT_e_cm2s = DT_e
    live_cfg.swarm.DL_p_cm2s = DL_p
    live_cfg.swarm.DT_p_cm2s = DT_p
    live_cfg.swarm.reaction_mode = reaction_mode

    live_cfg.circuit.r_load_ohm = r_load_ohm
    live_cfg.circuit.c_stray_pf = c_stray_pf

    live_cfg.space_charge.enabled = sc_enabled
    live_cfg.space_charge.swarm_scaling_mode = sc_mode
    live_cfg.space_charge.gas_table_name = gas_name

    live_cfg.numerics.t_end_ns = t_end_ns
    live_cfg.numerics.cfl = cfl
    live_cfg.numerics.flux_scheme = flux_scheme
    live_cfg.numerics.time_integrator = time_int
    live_cfg.numerics.use_multirate = use_multirate
    live_cfg.numerics.backend = backend
    live_cfg.numerics.num_threads = num_threads

    # Live physics & hardware telemetry banner
    grid_preview = CylindricalGrid(
        live_cfg.mesh,
        live_cfg.laser.diameter_m,
        z0_m=live_cfg.laser.z0_m if is_transverse else None,
        refine_z=is_transverse,
    )
    assessment = assess_hardware_mesh(
        live_cfg.mesh, live_cfg.swarm, live_cfg.numerics,
        space_charge_enabled=sc_enabled,
        target="gpu" if is_gpu else "cpu",
    )
    p_esc_live, v_inj_live, _ = compute_escape_probability(live_cfg.laser, live_cfg.swarm)
    tau_rc_live, c_ch_live = rc_time_constant_s(live_cfg.circuit, grid_preview.r_elec, grid_preview.d)
    N_live = gas_number_density(p_torr, t_kelvin)
    V_app_kv = (reduced_field_to_E(en_td, N_live) * grid_preview.d) / 1000.0
    z_drift_e = (grid_preview.d - live_cfg.laser.z0_m) if excitation_mode == "transverse_volume" else grid_preview.d
    Te_ns = (z_drift_e / max(live_cfg.swarm.ve_ms, 1.0)) * 1e9

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Applied Voltage V_app", f"{V_app_kv:.2f} kV", f"N = {N_live:.2e} m⁻³")
    m2.metric("Electron Transit T_e", f"{Te_ns:.1f} ns", f"z₀={beam_z0_cm:.2f} cm" if is_transverse else f"α_eff={alpha_cm1 - eta_cm1:+.2f} cm⁻¹")
    if is_transverse:
        m3.metric("Volume Pairs N₀", f"{live_cfg.laser.n0_volume_pairs:.2e}", f"E = {e_pulse_mj:.3g} mJ (m={ion_order_m})")
    else:
        m3.metric("Cathode Escape P_esc", f"{p_esc_live*100:.1f}%", f"v_inj = {v_inj_live*1e-5:.2f}×10⁵ m/s")
    m4.metric("Circuit τ_RC", f"{tau_rc_live*1e9:.2f} ns", f"C_ch = {c_ch_live*1e12:.2f} pF")
    last_dist = st.session_state.last_result.peak_field_distortion * 100.0 if st.session_state.last_result is not None else 0.0
    m5.metric("Peak Field Distortion", f"{last_dist:.3f}%", "Poisson ON" if sc_enabled else "Uniform Field")

    # Space-Charge Azimuthal Symmetry Warning Badge for Transverse/Hybrid Mode
    last_res = st.session_state.last_result
    if is_transverse and sc_enabled and last_res is not None and last_res.azimuthal_symmetry_warning:
        st.warning(
            f"⚠️ **SPACE-CHARGE SYMMETRY WARNING (`max(|E - E₀|/|E₀|) = {last_dist:.2f}% > 2%`):** "
            "At high pulse energy `E_pulse` with space-charge Poisson active, nonlinear drift coupling "
            "`∇·(μ_k n_k E)` does not commute with azimuthal averaging (`⟨n E⟩ ≠ ⟨n⟩⟨E⟩`). "
            "The 2D chord-averaged model is an axisymmetric approximation; reduce `E_pulse` or use a full 3D `(x, y, z)` solver."
        )
    elif is_transverse and not sc_enabled:
        st.info(
            "✓ **Exact 3D→2D Azimuthal Reduction Active:** In the space-charge-free Townsend regime (`E = E₀ ẑ`), "
            "linearity + Sato's theorem guarantee that the chord-averaged 2D `(r, z)` source `S_rz` reproduces the exact 3D measurable current `I_meas(t)`."
        )

    # Hardware guardrail banner
    if assessment.level == "green":
        st.success(f"🟢 {assessment.message}")
    elif assessment.level == "amber":
        st.warning(f"🟠 {assessment.message}")
    else:
        st.error(f"🔴 {assessment.message}")
        live_cfg.numerics.allow_large_mesh = st.checkbox("Confirm override of RED mesh guardrail", value=False)

    # Table-model consistency check (Audit A03 E1.1-5: block Run on verified inconsistency)
    run_allowed_consistency, consistency_msg = _check_gui_run_consistency(live_cfg)
    if not run_allowed_consistency and consistency_msg:
        st.error(f"⛔ **Table–Model Consistency Block:** {consistency_msg}")
    elif consistency_msg:
        st.info(f"ℹ️ **Table–Model Advisory:** {consistency_msg}")

    # Run button
    run_col, opt_col1, opt_col2 = st.columns([0.4, 0.3, 0.3])
    run_clicked = run_col.button(
        "▶ Run 2D Axisymmetric Simulation",
        type="primary",
        use_container_width=True,
        disabled=not run_allowed_consistency,
    )
    log_y = opt_col1.checkbox("Logarithmic Current Axis", value=False)
    show_ana = opt_col2.checkbox("Overlay Analytical Solution", value=True)

    if run_clicked:
        if not run_allowed_consistency:
            st.error(f"Execution blocked by table-model consistency matrix: {consistency_msg}")
        elif assessment.requires_confirmation and not live_cfg.numerics.allow_large_mesh:
            st.error("Execution blocked by RED hardware guardrail. Check the confirmation box above to proceed.")
        else:
            st.session_state.active_config = live_cfg
            pbar = st.progress(0.0, text="Running 2D axisymmetric TRT simulation...")
            try:
                if is_gpu:
                    res = run_gpu_simulation(live_cfg, progress_callback=lambda f: pbar.progress(f, text=f"GPU XLA progress: {f*100:.0f}%"))
                else:
                    res = run_cpu_simulation(live_cfg, progress_callback=lambda f: pbar.progress(f, text=f"CPU ({backend}) progress: {f*100:.0f}%"))
                st.session_state.last_result = res
                pbar.empty()
                st.toast(f"Completed in {res.wall_time_s:.2f} s ({res.n_steps:,} steps, {res.backend_used})", icon="✅")
            except Exception as exc:
                pbar.empty()
                st.error(f"Simulation failed: {exc}")

    # Main display tabs
    tab_wave, tab_2d, tab_grid, tab_export, tab_fit = st.tabs([
        "📈 External Current & Oscilloscope",
        "🌡️ 2D Axisymmetric Densities & E-Field",
        "🕸️ Stretched Mesh & 355 nm Laser Preview",
        "💾 Export Data & Config",
        "🎯 SIMAV-Fit (Ajuste Experimental)",
    ])

    with tab_wave:
        res = st.session_state.last_result
        if res is None:
            st.info("Configure parameters on the left and click **▶ Run 2D Axisymmetric Simulation** to compute electronic and ionic transients.")
        else:
            st.plotly_chart(_plot_waveforms(res, live_cfg, log_y=log_y, show_analytic=show_ana), use_container_width=True)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Wall Clock Time", f"{res.wall_time_s:.3f} s")
            s2.metric("Adaptive Steps", f"{res.n_steps:,}")
            s3.metric("Peak I_Sato", f"{np.max(res.I_sato)*1e6:.3f} µA")
            s4.metric("Peak V_meas", f"{np.max(res.V_meas)*1e3:.3f} mV")
            if sc_enabled and len(res.max_field_distortion_history) > 0:
                fig_d = go.Figure(
                    go.Scatter(x=res.time_ns, y=res.max_field_distortion_history * 100.0, line=dict(color="#E74C3C", width=2.2))
                )
                fig_d.update_layout(
                    title="Live Space-Charge Peak Field Distortion max(|E - E₀| / |E₀|) [%]",
                    xaxis_title="Time [ns]", yaxis_title="Distortion [%]", height=260,
                )
                st.plotly_chart(fig_d, use_container_width=True)

    with tab_2d:
        res = st.session_state.last_result
        if res is None:
            st.info("Run a simulation to inspect 2D axisymmetric (r, z) carrier density and space-charge electric field distributions.")
        else:
            sp_choice = st.selectbox(
                "Field to Visualize (Final Time)",
                ["Electrons n_e [m⁻³]", "Positive Ions n_p [m⁻³]", "Unstable Neg. Ions n_nu [m⁻³]", "Stable Neg. Ions n_ns [m⁻³]"]
                + (["Electric Potential φ [V]", "Axial Field E_z [V/m]", "Radial Field E_r [V/m]"] if res.phi_final is not None else []),
            )
            log_2d = st.checkbox("Log10 color scale", value=False)
            fmap = {
                "Electrons n_e [m⁻³]": (res.ne_final, "m⁻³"),
                "Positive Ions n_p [m⁻³]": (res.np_final, "m⁻³"),
                "Unstable Neg. Ions n_nu [m⁻³]": (res.nnu_final, "m⁻³"),
                "Stable Neg. Ions n_ns [m⁻³]": (res.nns_final, "m⁻³"),
            }
            if res.phi_final is not None:
                fmap["Electric Potential φ [V]"] = (res.phi_final, "V")
                fmap["Axial Field E_z [V/m]"] = (res.E_z_final, "V/m")
                fmap["Radial Field E_r [V/m]"] = (res.E_r_final, "V/m")
            arr, unit = fmap[sp_choice]
            st.plotly_chart(
                _plot_2d_field(arr, res.r_centers_m, res.z_centers_m, f"2D Axisymmetric {sp_choice}", unit, log_scale=log_2d),
                use_container_width=True,
            )

    with tab_grid:
        st.plotly_chart(
            _plot_grid_preview(
                grid_preview, beam_d_mm, r_elec_cm,
                excitation_mode=excitation_mode, z0_cm=beam_z0_cm, ionization_order_m=ion_order_m,
            ),
            use_container_width=True,
        )
        ginfo1, ginfo2, ginfo3, ginfo4 = st.columns(4)
        ginfo1.metric("Core Cells N_core", f"{grid_preview.n_core} / {grid_preview.nr}")
        ginfo2.metric("Min Δr (Laser Core)", f"{grid_preview.min_dr*1e3:.3f} mm")
        ginfo3.metric("Min / Max Δz", f"{grid_preview.min_dz*1e3:.3f} / {grid_preview.max_dz*1e3:.3f} mm")
        ginfo4.metric("Max Radial Stretch", f"{grid_preview.stretch_ratio_max:.3f}")

        if pulse_type == "uv_laser_eq7":
            tp = np.linspace(0.0, 5.0 * fwhm_ns, 300)
            st_vals = uv_laser_pulse_eq7(tp * 1e-9, live_cfg.laser.t0_s)
            fig_p = go.Figure(go.Scatter(x=tp, y=st_vals * 1e-9, fill="tozeroy", line=dict(color="#8E44AD", width=2.4)))
            fig_p.update_layout(
                title=f"355 nm Nd:YAG Temporal Profile Eq. (7) — FWHM = {fwhm_ns:.2f} ns, T₀ = {live_cfg.laser.t0_s*1e9:.2f} ns",
                xaxis_title="Time [ns]", yaxis_title="Normalized Rate S_t(t) [ns⁻¹]", height=270,
            )
            st.plotly_chart(fig_p, use_container_width=True)

    with tab_export:
        st.download_button(
            "Download Configuration (JSON)",
            data=live_cfg.to_json(),
            file_name="simav_axisimetrico_config.json",
            mime="application/json",
        )
        res = st.session_state.last_result
        if res is not None:
            manifest_json = json.dumps(res.metadata.get("manifest", {}), sort_keys=True)
            # CSV waveform export (with embedded run manifest header comment for traceability)
            header = f"# manifest: {manifest_json}\ntime_ns,I_sato_A,I_meas_A,V_meas_V,I_e_A,I_p_A,I_nu_A,I_ns_A\n"
            rows = [
                f"{res.time_ns[k]:.6f},{res.I_sato[k]:.8e},{res.I_meas[k]:.8e},{res.V_meas[k]:.8e},"
                f"{res.I_e[k]:.8e},{res.I_p[k]:.8e},{res.I_nu[k]:.8e},{res.I_ns[k]:.8e}"
                for k in range(len(res.time_ns))
            ]
            st.download_button(
                "Download Waveforms (CSV)",
                data=header + "\n".join(rows),
                file_name="simav_axisimetrico_waveforms.csv",
                mime="text/csv",
            )
            # NPZ binary archive
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                time_s=res.time_s, I_sato=res.I_sato, I_meas=res.I_meas, V_meas=res.V_meas,
                I_e=res.I_e, I_p=res.I_p, I_nu=res.I_nu, I_ns=res.I_ns,
                r_centers_m=res.r_centers_m, z_centers_m=res.z_centers_m,
                ne_final=res.ne_final, np_final=res.np_final, nnu_final=res.nnu_final, nns_final=res.nns_final,
                manifest_json=np.array(manifest_json),
            )
            st.download_button(
                "Download Full 2D Fields Archive (.npz)",
                data=buf.getvalue(),
                file_name="simav_axisimetrico_fields.npz",
                mime="application/octet-stream",
            )

    with tab_fit:
        _render_simav_fit_tab(live_cfg)


def _render_simav_fit_tab(live_cfg: SimulationConfig) -> None:
    """Interactive SIMAV-Fit tab (Audit A03 E2-3): upload CSV/.npz, mask/pretrigger preview,
    parameter selection, analytical seed, background fit with progress, results & JSON/PDF/gas-pack export."""
    import tempfile
    from simav_fit import (
        FidelitySpec,
        ForwardModel,
        PARAM_REGISTRY,
        build_fit_report_dict,
        default_fidelities,
        estimate_analytical_seed,
        extract_physical_params,
        load_trace,
        pack_params,
        preprocess_trace,
        run_multifidelity_fit,
        save_fit_report,
    )

    st.subheader("🎯 SIMAV-Fit — Ajuste Inverso a Transitorios Experimentales (ICF-UNAM)")
    uploaded = st.file_uploader(
        "Cargar trazas experimentales (CSV genérico, CSV de osciloscopio o .npz)",
        type=["csv", "txt", "npz"],
        accept_multiple_files=True,
        key="simav_fit_uploader",
    )

    if not uploaded:
        st.info("Arrastra uno o varios archivos CSV o `.npz` para previsualizar la traza, definir el pretrigger/máscara y ejecutar SIMAV-Fit.")
        return

    fc1, fc2, fc3 = st.columns(3)
    use_pretrig = fc1.checkbox("Usar ventana de pretrigger", value=False, key="fit_use_pretrig")
    pretrig_a_ns = fc2.number_input("Pretrigger inicio [ns]", value=-200.0, step=10.0, disabled=not use_pretrig, key="fit_pt_a")
    pretrig_b_ns = fc3.number_input("Pretrigger fin [ns]", value=-20.0, step=5.0, disabled=not use_pretrig, key="fit_pt_b")

    mc1, mc2, mc3 = st.columns(3)
    use_mask = mc1.checkbox("Enmascarar artefacto de disparo", value=False, key="fit_use_mask")
    mask_a_ns = mc2.number_input("Máscara inicio [ns]", value=-5.0, step=1.0, disabled=not use_mask, key="fit_mk_a")
    mask_b_ns = mc3.number_input("Máscara fin [ns]", value=8.0, step=1.0, disabled=not use_mask, key="fit_mk_b")

    pretrig_win = (pretrig_a_ns * 1e-9, pretrig_b_ns * 1e-9) if use_pretrig and pretrig_b_ns > pretrig_a_ns else None
    mask_wins = [(mask_a_ns * 1e-9, mask_b_ns * 1e-9)] if use_mask and mask_b_ns > mask_a_ns else []

    sc1, sc2, sc3 = st.columns(3)
    use_sat_level = sc1.checkbox("Declarar nivel de saturación del digitalizador", value=False, key="fit_use_sat")
    sat_level_str = sc2.text_input("Nivel de saturación (ej. 0.95mA, 120uA)", value="1.0mA", disabled=not use_sat_level, key="fit_sat_lvl")
    sat_margin = float(sc3.number_input("Margen de saturación", min_value=0.0, max_value=0.5, value=0.02, step=0.01, disabled=not use_sat_level, key="fit_sat_margin"))
    sat_level_a = None
    if use_sat_level and sat_level_str.strip():
        try:
            from simav_fit import parse_current_value_a
            sat_level_a = parse_current_value_a(sat_level_str)
        except Exception as exc:
            st.error(f"Nivel de saturación inválido: {exc}")
            return

    raw_traces = []
    with tempfile.TemporaryDirectory(prefix="simav_fit_gui_") as tmp_dir:
        for uf in uploaded:
            tmp_p = Path(tmp_dir) / uf.name
            tmp_p.write_bytes(uf.getvalue())
            raw_traces.append(
                load_trace(
                    tmp_p,
                    r_load_ohm=live_cfg.circuit.r_load_ohm,
                    pretrigger_window_s=pretrig_win,
                    mask_windows_s=mask_wins,
                    name=uf.name,
                )
            )
    proc_traces = [
        preprocess_trace(tr, saturation_level_a=sat_level_a, saturation_margin=sat_margin)
        for tr in raw_traces
    ]

    # Trace preview with pretrigger and mask overlays
    fig_prev = go.Figure()
    for tr in proc_traces:
        t_ns = tr.time_s * 1e9
        fig_prev.add_trace(go.Scatter(x=t_ns, y=tr.current_a * 1e6, mode="lines", name=f"{tr.name} (σ={tr.sigma_a*1e6:.3g} µA)"))
    if pretrig_win is not None:
        fig_prev.add_vrect(x0=pretrig_a_ns, x1=pretrig_b_ns, fillcolor="rgba(52,152,219,0.18)", line_width=0, annotation_text="Pretrigger")
    if mask_wins:
        fig_prev.add_vrect(x0=mask_a_ns, x1=mask_b_ns, fillcolor="rgba(231,76,60,0.22)", line_width=0, annotation_text="Máscara")
    fig_prev.update_layout(title="Vista previa de trazas cargadas", xaxis_title="Tiempo [ns]", yaxis_title="Corriente [µA]", height=300)
    st.plotly_chart(fig_prev, use_container_width=True)

    # Parameter selection & analytical seed
    st.markdown("**Parámetros libres y semillas iniciales**")
    all_opts = ["ve", "net", "sum", "DL", "K0_p", "K0_n", "delta", "sigma", "tau_rc"]
    free_params = st.multiselect(
        "Parámetros libres a ajustar",
        all_opts,
        default=["ve", "net", "sum", "DL"],
        format_func=lambda p: f"{p} [{PARAM_REGISTRY[p].unit}] — {PARAM_REGISTRY[p].description}",
        key="fit_free_params",
    )
    if not free_params:
        st.warning("Selecciona al menos un parámetro libre.")
        return

    if "fit_seed_values" not in st.session_state:
        st.session_state.fit_seed_values = extract_physical_params(live_cfg, all_opts)

    if st.button("🔍 Semilla analítica", key="fit_btn_seed"):
        st.session_state.fit_seed_values.update(estimate_analytical_seed(proc_traces[0], live_cfg, free_params))
        st.success("Semilla analítica calculada a partir de la primera traza.")

    init_phys: dict[str, float] = {}
    pcols = st.columns(min(4, len(free_params)))
    for idx, pname in enumerate(free_params):
        spec = PARAM_REGISTRY[pname]
        cur_val = float(st.session_state.fit_seed_values.get(pname, extract_physical_params(live_cfg, [pname])[pname]))
        init_phys[pname] = pcols[idx % len(pcols)].number_input(
            f"{pname} [{spec.unit}]",
            value=cur_val,
            format="%.4g",
            key=f"fit_init_{pname}",
        )

    oc1, oc2, oc3, oc4, oc5 = st.columns(5)
    max_corr = int(oc1.number_input("Correcciones finas máx.", min_value=0, max_value=6, value=3, key="fit_max_corr"))
    damping = float(oc2.slider("Amortiguamiento", 0.5, 1.0, 0.85, 0.05, key="fit_damping"))
    baseline_mode = oc3.selectbox("Línea base", ["auto", "constant", "linear"], index=0, key="fit_baseline_mode")
    fit_t0 = oc4.checkbox("Ajustar t₀ (Brent 1D)", value=False, key="fit_t0")
    verify_mesh = oc5.checkbox("Verificar malla duplicada", value=True, key="fit_ver_mesh")

    if st.button("▶ Ejecutar SIMAV-Fit", type="primary", key="fit_btn_run"):
        pbar = st.progress(0.0, text="Ejecutando SIMAV-Fit...")
        status_box = st.empty()
        t_max_ns = max(float(np.max(tr.time_s)) * 1e9 for tr in proc_traces)
        model = ForwardModel(live_cfg, free_params, t_end_ns_override=max(t_max_ns * 1.02, 10.0))
        def_c, def_f = default_fidelities(live_cfg)

        def _prog(stage: str, n_eval: int, chi2_val: float):
            status_box.caption(f"Etapa `{stage}` | simulaciones={n_eval} | χ²={chi2_val:.2f}")
            pbar.progress(min(0.95, 0.05 * (n_eval % 19)))

        try:
            fres = run_multifidelity_fit(
                model,
                proc_traces,
                pack_params(init_phys, free_params),
                coarse_fidelity=def_c,
                fine_fidelity=def_f if max_corr > 0 else None,
                max_corrections=max_corr,
                damping=damping,
                baseline_model=baseline_mode,
                fit_t0=fit_t0,
                verify_mesh=verify_mesh,
                abort_on_insufficient_mesh=False,
                progress_callback=_prog,
            )
            pbar.empty()
            st.session_state["last_fit_result"] = (live_cfg, proc_traces, fres)
        except Exception as exc:
            pbar.empty()
            st.error(f"SIMAV-Fit falló: {exc}")

    if "last_fit_result" in st.session_state:
        f_cfg, f_traces, fres = st.session_state["last_fit_result"]
        rep = build_fit_report_dict(f_cfg, f_traces, fres)
        st.markdown("### Resultados de SIMAV-Fit")
        r1, r2, r3 = st.columns(3)
        r1.metric("χ² / gl", f"{fres.uncertainty.chi2_red:.3f}", f"gl = {fres.uncertainty.dof}")
        r2.metric("Simulaciones (baratas / finas)", f"{fres.n_coarse_evals} / {fres.n_fine_evals}", f"{fres.wall_time_s:.1f} s")
        r3.metric("Verificación de malla", "PASS" if fres.mesh_verification.passed else "INSUFICIENTE", f"ΔD_L={fres.mesh_verification.dl_shift_sigma:.2f}σ")
        if not fres.mesh_verification.passed:
            st.error(f"⛔ {fres.mesh_verification.message}")
        for summ in fres.trace_summaries:
            if summ.possible_partial_saturation:
                st.warning(
                    f"⚠️ Traza `{summ.name}`: **posible recorte parcial** detectado en la meseta superior "
                    "(curvatura incompatible con el modelo). Declara el nivel de saturación del digitalizador."
                )
        if fres.solver_flags.get("fixed_coeff_validity_exceeded"):
            st.warning(
                "⚠️ [F4] La distorsión por carga espacial superó 10 % en modo `fixed_coefficients`; "
                "los coeficientes constantes pierden validez física local."
            )
        for sw_msg in fres.solver_warnings:
            st.warning(f"⚠️ Aviso del solucionador: {sw_msg}")

        rows = [
            {
                "Parámetro": p,
                "Valor": f"{fres.params_phys[p]:.6g}",
                "± σ_stat": f"{fres.uncertainty.sigma_phys[p]:.3g}",
                "± σ_total": f"{fres.uncertainty.sigma_total_phys[p]:.3g}",
                "Unidad": PARAM_REGISTRY[p].unit,
            }
            for p in fres.param_names
        ]
        st.table(rows)

        # Residual & fit plot
        fig_fit = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35])
        for tr, summ in zip(f_traces, fres.trace_summaries):
            t_ns = tr.time_s * 1e9
            fig_fit.add_trace(go.Scatter(x=t_ns, y=tr.current_a * 1e6, mode="markers", marker=dict(size=3), name=f"{tr.name} datos"), row=1, col=1)
            fig_fit.add_trace(go.Scatter(x=t_ns, y=summ.model_on_trace * 1e6, mode="lines", name=f"{tr.name} modelo"), row=1, col=1)
            fig_fit.add_trace(go.Scatter(x=t_ns, y=summ.residuals_all, mode="markers", marker=dict(size=3), name=f"{tr.name} residuo (DW={summ.durbin_watson:.2f})"), row=2, col=1)
        fig_fit.update_yaxes(title_text="I [µA]", row=1, col=1)
        fig_fit.update_yaxes(title_text="Residuo [σ]", row=2, col=1)
        fig_fit.update_xaxes(title_text="Tiempo [ns]", row=2, col=1)
        fig_fit.update_layout(height=440)
        st.plotly_chart(fig_fit, use_container_width=True)

        # Export JSON & PDF
        st.download_button(
            "Descargar reporte completo (JSON)",
            data=json.dumps(rep, indent=2, sort_keys=True),
            file_name="simav_fit_report.json",
            mime="application/json",
            key="fit_dl_json",
        )
        with tempfile.TemporaryDirectory(prefix="simav_fit_pdf_") as ptmp:
            written = save_fit_report(Path(ptmp), f_cfg, f_traces, fres, make_figures=True)
            pdf_bytes = written["waveforms_pdf"].read_bytes()
            st.download_button(
                "Descargar figura de ajuste y residuos (PDF)",
                data=pdf_bytes,
                file_name="simav_fit_waveforms_residuals.pdf",
                mime="application/pdf",
                key="fit_dl_pdf",
            )


if __name__ == "__main__":
    main()
