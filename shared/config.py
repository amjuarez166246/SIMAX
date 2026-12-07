"""
Typed configuration and result dataclasses for the 2D axisymmetric TRT simulator.
All user-facing parameters use clear physical/experimental units with explicit suffixes,
and helper properties provide exact SI conversions for the numerical kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal, Optional, Dict, Any
import json
import numpy as np

from shared.constants import (
    CM_TO_M,
    MM_TO_M,
    NS_TO_S,
    CM2_TO_M2,
    PF_TO_F,
    EQ7_FWHM_OVER_T0,
    gas_number_density,
    reduced_field_to_E,
)


@dataclass
class MeshConfig:
    """2D cylindrical (r, z) chamber geometry and laser-aware stretched radial/axial grid."""
    gap_d_cm: float = 3.0                # Parallel-plate gap d [cm] (ICF-UNAM default: 3.0 cm)
    r_max_cm: float = 5.0                # Outer radial wall R_max [cm]
    r_elec_cm: float = 4.0               # Collector electrode radius R_elec [cm]
    nr: int = 64                         # Radial cell count N_r
    nz: int = 256                        # Axial cell count N_z
    beta_stretch: float = 2.5            # Hyperbolic-sine radial stretch factor beta
    n_core_frac: float = 0.45            # Fraction of radial cells placed in laser core r <= 1.2 D
    n_core_override: Optional[int] = None  # Explicit N_core if desired
    outer_radial_bc: Literal["zero_flux", "absorbing"] = "zero_flux"
    positive_ion_anode_bc: Literal["absorbing", "zero_flux"] = "absorbing"
    # Axial z_0 refinement (automatically used in Transverse/Hybrid volume laser modes)
    refine_z_around_z0: bool = True      # Refine Delta z locally around transverse beam height z_0
    beta_z_stretch: float = 1.8          # Axial hyperbolic-sine stretch factor away from z_0 core
    z_core_frac: float = 0.40            # Fraction of axial cells placed in |z - z_0| <= 1.2 D

    @property
    def d_m(self) -> float:
        return self.gap_d_cm * CM_TO_M

    @property
    def r_max_m(self) -> float:
        return self.r_max_cm * CM_TO_M

    @property
    def r_elec_m(self) -> float:
        return self.r_elec_cm * CM_TO_M

    def validate(self) -> None:
        if self.gap_d_cm <= 0:
            raise ValueError("gap_d_cm must be positive.")
        if self.r_max_cm <= 0:
            raise ValueError("r_max_cm must be positive.")
        if self.r_elec_cm <= 0 or self.r_elec_cm > self.r_max_cm + 1e-12:
            raise ValueError("r_elec_cm must satisfy 0 < r_elec_cm <= r_max_cm.")
        if self.nr < 1 or self.nz < 4:
            raise ValueError("nr must be >= 1 and nz >= 4.")
        if self.beta_stretch < 0:
            raise ValueError("beta_stretch must be >= 0.")
        if self.beta_z_stretch < 0:
            raise ValueError("beta_z_stretch must be >= 0.")
        if self.outer_radial_bc not in ("zero_flux", "absorbing"):
            raise ValueError(f"outer_radial_bc must be 'zero_flux' or 'absorbing', got {self.outer_radial_bc!r}.")
        if self.positive_ion_anode_bc not in ("absorbing", "zero_flux"):
            raise ValueError(
                f"positive_ion_anode_bc must be 'absorbing' or 'zero_flux', got {self.positive_ion_anode_bc!r}."
            )


@dataclass
class LaserCathodeConfig:
    """
    355 nm frequency-tripled Nd:YAG UV laser & Al/Al2O3 photoemission / transverse volume ionization.

    Excitation modes:
      - "axial_cathode":         Standard cathode photoemission at z = 0
      - "transverse_volume":     Transverse off-cathode Gaussian laser at height z_0 in (0, d)
      - "hybrid_volume_cathode": Transverse volume source + stray cathode photoemission at z = 0
    """
    excitation_mode: Literal[
        "axial_cathode", "transverse_volume", "hybrid_volume_cathode"
    ] = "axial_cathode"
    beam_diameter_1e2_mm: float = 4.0    # 1/e^2 intensity diameter D = 2*w_0 [mm]
    pulse_type: Literal["uv_laser_eq7", "dirac_delta"] = "uv_laser_eq7"
    fwhm_ns: float = 5.0                 # Laser FWHM [ns] (FWHM = 1.15 * T_0)
    n0_electrons: float = 1.0e6          # Cathode photoelectrons N_0 (used in axial/hybrid modes)
    epsilon_0_ev: float = 0.30           # Initial photoelectron kinetic energy [eV] (Al/Al2O3 @ 355 nm; v_inj for Thomson-Loeb)
    robin_thermal_energy_ev: Optional[float] = None  # Separate Robin thermal energy k_B T_e [eV] (None => use epsilon_0_ev)
    back_diffusion_model: Literal["ideal", "thomson_loeb", "robin"] = "thomson_loeb"
    surface_reflection_rc: float = 0.15  # Al2O3 cathode reflection coefficient R_c in [0, 1]
    secondary_emission_gamma_i: float = 0.0  # Ion-induced secondary electron emission gamma_i
    enable_robin_sink: bool = False      # Deprecated toggle; use back_diffusion_model="robin" (rejected with thomson_loeb)

    # Energy-parameterized Transverse Volume Gaussian Laser inputs (355 nm Nd:YAG)
    wavelength_nm: float = 355.0         # Laser wavelength lambda [nm] (355 nm => hv = 3.4925 eV)
    pulse_energy_mj: float = 1.0         # Laser pulse energy E_pulse [mJ]
    energy_ref_mj: float = 1.0           # Reference energy E_ref [mJ] for multiphoton order m >= 2
    volume_yield_eta: float = 1.0e-9     # Effective volume photoionization yield eta_vol [pairs/photon]
    ionization_order_m: int = 1          # 1 = linear photodetachment/aerosol; 2 = 1+1 REMPI quadratic
    beam_height_z0_cm: float = 1.5       # Transverse laser axis height z_0 [cm] in (0, d)
    hybrid_cathode_fraction: float = 0.10  # In hybrid mode: stray cathode photoelectrons = frac * N0_vol (if > 0)

    @property
    def diameter_m(self) -> float:
        return self.beam_diameter_1e2_mm * MM_TO_M

    @property
    def z0_m(self) -> float:
        return self.beam_height_z0_cm * CM_TO_M

    @property
    def t0_s(self) -> float:
        # Exact FWHM of Eq. (7) pulse (t/T_0)^2 exp(-(t/T_0)^2): FWHM = 1.154942254 * T_0
        return (self.fwhm_ns / EQ7_FWHM_OVER_T0) * NS_TO_S

    @property
    def photons_per_pulse(self) -> float:
        from shared.constants import pulse_energy_to_photons
        return pulse_energy_to_photons(self.pulse_energy_mj, self.wavelength_nm)

    @property
    def n0_volume_pairs(self) -> float:
        """
        Total electron-ion pairs created by the transverse volume laser pulse:
          N_0 = eta_vol * N_ph(E_ref) * (E_pulse / E_ref)^m
        Reduces identically to eta_vol * N_ph(E_pulse) when m = 1, and scales quadratically
        with pulse energy for 1+1 REMPI when m = 2.
        """
        from shared.constants import pulse_energy_to_photons
        if self.ionization_order_m == 1:
            return float(self.volume_yield_eta * self.photons_per_pulse)
        n_ph_ref = pulse_energy_to_photons(self.energy_ref_mj, self.wavelength_nm)
        ratio = self.pulse_energy_mj / max(self.energy_ref_mj, 1.0e-30)
        return float(self.volume_yield_eta * n_ph_ref * (ratio ** self.ionization_order_m))

    @property
    def effective_cathode_n0(self) -> float:
        """Cathode photoelectron count N_0 active at z = 0 for the current excitation mode."""
        if self.excitation_mode == "axial_cathode":
            return float(self.n0_electrons)
        if self.excitation_mode == "hybrid_volume_cathode":
            return float(self.hybrid_cathode_fraction * self.n0_volume_pairs)
        return 0.0

    @property
    def effective_volume_n0(self) -> float:
        """Volume electron-ion pair count N_0 active in (0, d) for the current excitation mode."""
        if self.excitation_mode in ("transverse_volume", "hybrid_volume_cathode"):
            return float(self.n0_volume_pairs)
        return 0.0

    def validate(self) -> None:
        if self.beam_diameter_1e2_mm <= 0:
            raise ValueError("beam_diameter_1e2_mm must be positive.")
        if self.fwhm_ns <= 0 and self.pulse_type == "uv_laser_eq7":
            raise ValueError("fwhm_ns must be positive for UV laser pulse.")
        if self.n0_electrons < 0:
            raise ValueError("n0_electrons must be non-negative.")
        if self.epsilon_0_ev < 0:
            raise ValueError("epsilon_0_ev must be non-negative.")
        if self.robin_thermal_energy_ev is not None and self.robin_thermal_energy_ev < 0:
            raise ValueError("robin_thermal_energy_ev must be non-negative when specified.")
        if not (0.0 <= self.surface_reflection_rc <= 1.0):
            raise ValueError("surface_reflection_rc must be in [0, 1].")
        if self.back_diffusion_model not in ("ideal", "thomson_loeb", "robin"):
            raise ValueError(
                f"back_diffusion_model must be 'ideal', 'thomson_loeb', or 'robin', got {self.back_diffusion_model!r}."
            )
        if self.back_diffusion_model == "thomson_loeb" and self.enable_robin_sink:
            raise ValueError(
                "Cannot combine back_diffusion_model='thomson_loeb' with enable_robin_sink=True "
                "(double-counts cathode back-diffusion). Use back_diffusion_model='robin' for "
                "Robin-sink back-diffusion (with P_esc = 1) or set enable_robin_sink=False."
            )
        if self.secondary_emission_gamma_i < 0:
            raise ValueError("secondary_emission_gamma_i must be >= 0.")
        if self.pulse_energy_mj < 0:
            raise ValueError("pulse_energy_mj must be non-negative.")
        if self.volume_yield_eta < 0:
            raise ValueError("volume_yield_eta must be non-negative.")
        if self.ionization_order_m < 1:
            raise ValueError("ionization_order_m must be >= 1.")
        if self.beam_height_z0_cm <= 0:
            raise ValueError("beam_height_z0_cm must be positive.")


@dataclass
class SwarmConfig:
    """Gas conditions and 4-species swarm transport & reaction coefficients."""
    gas_name: str = "SF6"
    pressure_torr: float = 50.0          # Background pressure p [Torr]
    temperature_k: float = 293.15        # Gas temperature T [K]
    en_td: float = 361.0                 # Reduced electric field E/N [Td]

    # Spatial reaction coefficients [cm^-1] (number of events per cm)
    alpha_cm1: float = 5.1               # Electron-impact ionization alpha [cm^-1]
    eta_cm1: float = 5.1                 # Electron attachment eta [cm^-1]
    delta_cm1: float = 0.0               # Electron detachment delta [cm^-1]
    sigma_cm1: float = 0.0               # Negative-ion stabilization sigma [cm^-1]

    # Drift velocity magnitudes [cm/s] at nominal E/N
    ve_cms: float = 1.25e7               # Electron drift velocity v_e [cm/s]
    vnu_cms: float = 6.3e4               # Unstable negative-ion drift velocity v_nu [cm/s]
    vns_cms: float = 6.3e4               # Stable negative-ion drift velocity v_ns [cm/s]
    vp_cms: float = 6.3e4                # Positive-ion drift velocity v_p [cm/s]

    # Anisotropic diffusion coefficients [cm^2/s] at nominal (E/N, p)
    DL_e_cm2s: float = 1.0e4             # Electron longitudinal diffusion D_{L,e}
    DT_e_cm2s: float = 1.5e4             # Electron transverse/radial diffusion D_{T,e}
    DL_nu_cm2s: float = 0.0              # Unstable neg-ion longitudinal diffusion
    DT_nu_cm2s: float = 0.0              # Unstable neg-ion transverse diffusion
    DL_ns_cm2s: float = 0.0              # Stable neg-ion longitudinal diffusion
    DT_ns_cm2s: float = 0.0              # Stable neg-ion transverse diffusion
    DL_p_cm2s: float = 0.0               # Positive-ion longitudinal diffusion
    DT_p_cm2s: float = 0.0               # Positive-ion transverse diffusion

    # Reaction formulation mode:
    # - "flux_coupled_2007": Eqs. (1)-(4) of de Urquijo et al. (2007)
    # - "standard_drift":    Classical drift-reaction source terms
    reaction_mode: Literal["flux_coupled_2007", "standard_drift"] = "flux_coupled_2007"
    # Audit A03 F3: Explicit provenance link when fixed coefficients were populated from a gas table
    coefficients_from_table: Optional[str] = None

    @property
    def gas_density_m3(self) -> float:
        return gas_number_density(self.pressure_torr, self.temperature_k)

    @property
    def E0_vm(self) -> float:
        return reduced_field_to_E(self.en_td, self.gas_density_m3)

    # SI reaction coefficients [m^-1]
    @property
    def alpha_m1(self) -> float:
        return self.alpha_cm1 / CM_TO_M

    @property
    def eta_m1(self) -> float:
        return self.eta_cm1 / CM_TO_M

    @property
    def delta_m1(self) -> float:
        return self.delta_cm1 / CM_TO_M

    @property
    def sigma_m1(self) -> float:
        return self.sigma_cm1 / CM_TO_M

    # SI drift velocity magnitudes [m/s]
    @property
    def ve_ms(self) -> float:
        return self.ve_cms * CM_TO_M

    @property
    def vnu_ms(self) -> float:
        return self.vnu_cms * CM_TO_M

    @property
    def vns_ms(self) -> float:
        return self.vns_cms * CM_TO_M

    @property
    def vp_ms(self) -> float:
        return self.vp_cms * CM_TO_M

    # SI diffusion coefficients [m^2/s]
    @property
    def DL_e_m2s(self) -> float:
        return self.DL_e_cm2s * CM2_TO_M2

    @property
    def DT_e_m2s(self) -> float:
        return self.DT_e_cm2s * CM2_TO_M2

    @property
    def DL_nu_m2s(self) -> float:
        return self.DL_nu_cm2s * CM2_TO_M2

    @property
    def DT_nu_m2s(self) -> float:
        return self.DT_nu_cm2s * CM2_TO_M2

    @property
    def DL_ns_m2s(self) -> float:
        return self.DL_ns_cm2s * CM2_TO_M2

    @property
    def DT_ns_m2s(self) -> float:
        return self.DT_ns_cm2s * CM2_TO_M2

    @property
    def DL_p_m2s(self) -> float:
        return self.DL_p_cm2s * CM2_TO_M2

    @property
    def DT_p_m2s(self) -> float:
        return self.DT_p_cm2s * CM2_TO_M2

    def validate(self) -> None:
        if self.pressure_torr <= 0.0:
            raise ValueError(f"pressure_torr must be positive, got {self.pressure_torr}.")
        if self.temperature_k <= 0.0:
            raise ValueError(f"temperature_k must be positive, got {self.temperature_k}.")
        if self.en_td <= 0.0:
            raise ValueError(f"en_td must be positive, got {self.en_td}.")
        for name in ("ve_cms", "vnu_cms", "vns_cms", "vp_cms"):
            val = getattr(self, name)
            if val <= 0.0:
                raise ValueError(f"Swarm drift velocity {name} must be positive, got {val}.")
        for name in (
            "alpha_cm1", "eta_cm1", "delta_cm1", "sigma_cm1",
            "DL_e_cm2s", "DT_e_cm2s", "DL_nu_cm2s", "DT_nu_cm2s",
            "DL_ns_cm2s", "DT_ns_cm2s", "DL_p_cm2s", "DT_p_cm2s",
        ):
            val = getattr(self, name)
            if val < 0.0:
                raise ValueError(f"Swarm parameter {name} must be non-negative, got {val}.")
        if self.reaction_mode not in ("flux_coupled_2007", "standard_drift"):
            raise ValueError(
                f"reaction_mode must be 'flux_coupled_2007' or 'standard_drift', got {self.reaction_mode!r}."
            )


@dataclass
class CircuitConfig:
    """External measuring circuit for capacitive displacement current & oscilloscope output."""
    r_load_ohm: float = 50.0             # Measuring resistor R_load [Ohm]
    c_stray_pf: float = 15.0             # Stray cable + feedthrough capacitance C_stray [pF]

    @property
    def c_stray_f(self) -> float:
        return self.c_stray_pf * PF_TO_F


@dataclass
class SpaceChargeConfig:
    """2D cylindrical Poisson self-consistent space-charge coupling configuration."""
    enabled: bool = False
    swarm_scaling_mode: Literal["fixed_coefficients", "field_dependent_table"] = "fixed_coefficients"
    poisson_update_interval: int = 1     # Re-solve Poisson every k steps (1 = every RK stage)
    gas_table_name: Optional[str] = None  # Defaults to SwarmConfig.gas_name if None

    def validate(self) -> None:
        if self.swarm_scaling_mode not in ("fixed_coefficients", "field_dependent_table"):
            raise ValueError(
                f"swarm_scaling_mode must be 'fixed_coefficients' or 'field_dependent_table', "
                f"got {self.swarm_scaling_mode!r}."
            )
        if self.poisson_update_interval < 1:
            raise ValueError(
                f"poisson_update_interval must be >= 1, got {self.poisson_update_interval}."
            )
        if (
            self.enabled
            and self.swarm_scaling_mode == "field_dependent_table"
            and self.poisson_update_interval > 1
        ):
            raise ValueError(
                "space_charge.swarm_scaling_mode='field_dependent_table' requires "
                "poisson_update_interval=1 (freezing field-dependent alpha(E/N) and eta(E/N) "
                "across multiple steps causes runaway space-charge instability in both Numba "
                "and TF-XLA). Set poisson_update_interval=1 or use "
                "swarm_scaling_mode='fixed_coefficients'."
            )


@dataclass
class NumericsConfig:
    """Numerical discretization, time-integration, and hardware execution controls."""
    t_end_ns: float = 300.0              # Simulation end time [ns]
    cfl: float = 0.40                    # Adaptive CFL safety factor (<= 0.45)
    flux_scheme: Literal["muscl_koren", "sg_muscl", "muscl_vanleer", "scharfetter_gummel"] = "muscl_koren"
    time_integrator: Literal["ssprk2", "ssprk3"] = "ssprk2"
    use_multirate: bool = True           # Multi-rate sub-cycling for slow ions when detachment is weak/moderate
    max_subcycle_ratio: int = 20         # Max M = dt_ion / dt_e when multi-rate is active
    dt_max_ns: Optional[float] = None    # Optional upper bound on dt [ns]
    output_samples: int = 600            # Number of waveform time samples to record
    snapshot_times_ns: list[float] = field(default_factory=list)  # Times to store full 2D (r,z) fields
    backend: Literal["numba_cpu", "tf_xla_cpu", "tf_xla_gpu"] = "numba_cpu"
    num_threads: int = 16                # Tuned for ASUS Zenbook DUO UX8407 (16 threads)
    allow_large_mesh: bool = False       # Guardrail override for > 1024 x 2048 meshes

    @property
    def t_end_s(self) -> float:
        return self.t_end_ns * NS_TO_S

    def validate(self) -> None:
        if self.t_end_ns <= 0:
            raise ValueError("t_end_ns must be positive.")
        if not (0.01 <= self.cfl <= 0.45):
            raise ValueError("cfl must be in [0.01, 0.45] for SSP stability.")


@dataclass
class SimulationConfig:
    """Complete self-contained configuration for a 2D axisymmetric TRT run."""
    mesh: MeshConfig = field(default_factory=MeshConfig)
    laser: LaserCathodeConfig = field(default_factory=LaserCathodeConfig)
    swarm: SwarmConfig = field(default_factory=SwarmConfig)
    circuit: CircuitConfig = field(default_factory=CircuitConfig)
    space_charge: SpaceChargeConfig = field(default_factory=SpaceChargeConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    label: str = "ICF-UNAM TRT 2D Default"

    def validate(self) -> None:
        self.mesh.validate()
        self.laser.validate()
        self.swarm.validate()
        self.space_charge.validate()
        self.numerics.validate()
        if self.laser.excitation_mode in ("transverse_volume", "hybrid_volume_cathode"):
            if not (0.0 < self.laser.beam_height_z0_cm < self.mesh.gap_d_cm):
                raise ValueError(
                    f"beam_height_z0_cm ({self.laser.beam_height_z0_cm} cm) must lie strictly inside "
                    f"(0, gap_d_cm = {self.mesh.gap_d_cm} cm)."
                )
        # Audit A03 F3 / E1.1-4: Enforce table-model consistency whenever a gas table is active
        sc_table_active = bool(
            self.space_charge.enabled
            and self.space_charge.swarm_scaling_mode == "field_dependent_table"
        )
        active_table_name: Optional[str] = None
        if sc_table_active:
            active_table_name = self.space_charge.gas_table_name or self.swarm.gas_name
        elif self.swarm.coefficients_from_table is not None:
            active_table_name = self.swarm.coefficients_from_table
        if active_table_name is not None:
            from shared.lxcat import validate_table_model_consistency
            validate_table_model_consistency(active_table_name, self.swarm.reaction_mode)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        num_dict = dict(data.get("numerics", {}))
        num_dict.pop("use_imex_reactions", None)  # Backward compatibility with pre-P8 JSON files
        return cls(
            mesh=MeshConfig(**data.get("mesh", {})),
            laser=LaserCathodeConfig(**data.get("laser", {})),
            swarm=SwarmConfig(**data.get("swarm", {})),
            circuit=CircuitConfig(**data.get("circuit", {})),
            space_charge=SpaceChargeConfig(**data.get("space_charge", {})),
            numerics=NumericsConfig(**num_dict),
            label=data.get("label", "Loaded Config"),
        )


@dataclass
class SimulationResult:
    """Output container with decomposed Sato currents, RC-filtered oscilloscope signals,
    2D field snapshots, and space-charge/diagnostic telemetry."""
    time_s: np.ndarray                   # Shape (Nt,)
    I_e: np.ndarray                      # Electron Sato current [A]
    I_nu: np.ndarray                     # Unstable negative-ion Sato current [A]
    I_ns: np.ndarray                     # Stable negative-ion Sato current [A]
    I_p: np.ndarray                      # Positive-ion Sato current [A]
    I_sato: np.ndarray                   # Total ideal Sato current [A]
    I_meas: np.ndarray                   # RC-filtered oscilloscope current [A]
    V_meas: np.ndarray                   # Oscilloscope voltage R_load * I_meas [V]

    # Grid coordinates for plotting
    r_centers_m: np.ndarray              # Shape (Nr,)
    z_centers_m: np.ndarray              # Shape (Nz,)

    # Final 2D densities [m^-3], shape (Nr, Nz)
    ne_final: np.ndarray
    nnu_final: np.ndarray
    nns_final: np.ndarray
    np_final: np.ndarray

    # Optional field snapshots at requested times
    snapshots: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)

    # Space-charge & diagnostic telemetry
    max_field_distortion_history: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    peak_field_distortion: float = 0.0
    azimuthal_symmetry_warning: bool = False  # True if Transverse/Hybrid + peak_field_distortion > 2%
    E_r_final: Optional[np.ndarray] = None
    E_z_final: Optional[np.ndarray] = None
    phi_final: Optional[np.ndarray] = None

    # Metadata
    wall_time_s: float = 0.0
    n_steps: int = 0
    backend_used: str = ""
    p_esc_effective: float = 1.0
    tau_rc_s: float = 0.0
    c_chamber_f: float = 0.0
    total_injected_electrons: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def time_ns(self) -> np.ndarray:
        return self.time_s * 1.0e9
