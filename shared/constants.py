"""
Physical constants (CODATA 2018/2022 exact SI values) and unit conversions
for Time-Resolved Pulsed Townsend (TRT) plasma swarm simulations.
"""

from __future__ import annotations
import numpy as np

# Fundamental SI constants
E_CHARGE: float = 1.602176634e-19          # Elementary charge [C]
EPSILON_0: float = 8.8541878128e-12        # Vacuum permittivity [F/m]
K_BOLTZMANN: float = 1.380649e-23          # Boltzmann constant [J/K]
M_ELECTRON: float = 9.1093837015e-31       # Electron mass [kg]
H_PLANCK: float = 6.62607015e-34           # Planck constant [J*s]
C_LIGHT: float = 299792458.0               # Speed of light [m/s]

# Experimental unit conversion factors to SI
TORR_TO_PA: float = 101325.0 / 760.0       # 133.32236842105263 Pa/Torr
PA_TO_TORR: float = 1.0 / TORR_TO_PA
TD_TO_VM2: float = 1.0e-21                 # 1 Td = 1e-21 V*m^2 = 1e-17 V*cm^2
VM2_TO_TD: float = 1.0e21
CM_TO_M: float = 1.0e-2
M_TO_CM: float = 1.0e2
MM_TO_M: float = 1.0e-3
M_TO_MM: float = 1.0e3
CM2_TO_M2: float = 1.0e-4
M2_TO_CM2: float = 1.0e4
CM3_TO_M3: float = 1.0e-6
NS_TO_S: float = 1.0e-9
S_TO_NS: float = 1.0e9
PF_TO_F: float = 1.0e-12
F_TO_PF: float = 1.0e12

# 355 nm frequency-tripled Nd:YAG laser photon energy
LAMBDA_NDYAG_355_NM: float = 355.0
E_PHOTON_355NM_J: float = (H_PLANCK * C_LIGHT) / (LAMBDA_NDYAG_355_NM * 1.0e-9)  # 5.59562e-19 J
HV_355NM_EV: float = E_PHOTON_355NM_J / E_CHARGE                                 # 3.49251 eV
PHOTONS_PER_MJ_355NM: float = 1.0e-3 / E_PHOTON_355NM_J                          # 1.78711e15 photons/mJ


def pulse_energy_to_photons(energy_mj: float, wavelength_nm: float = LAMBDA_NDYAG_355_NM) -> float:
    """Compute photon count per pulse N_ph = E_pulse / (h c / lambda) from E_pulse [mJ]."""
    if energy_mj < 0.0:
        raise ValueError(f"Laser pulse energy must be non-negative, got {energy_mj} mJ.")
    if wavelength_nm <= 0.0:
        raise ValueError(f"Laser wavelength must be positive, got {wavelength_nm} nm.")
    e_photon_j = (H_PLANCK * C_LIGHT) / (wavelength_nm * 1.0e-9)
    return float((energy_mj * 1.0e-3) / e_photon_j)


def gas_number_density(pressure_torr: float, temperature_k: float = 293.15) -> float:
    """Compute background gas number density N = p / (k_B T) in m^-3."""
    if pressure_torr <= 0.0:
        raise ValueError(f"Pressure must be positive, got {pressure_torr} Torr.")
    if temperature_k <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature_k} K.")
    p_pa = pressure_torr * TORR_TO_PA
    return p_pa / (K_BOLTZMANN * temperature_k)


def reduced_field_to_E(EN_td: float, N_m3: float) -> float:
    """Convert reduced electric field E/N [Td] and gas density N [m^-3] to |E| [V/m]."""
    return EN_td * TD_TO_VM2 * N_m3


def E_to_reduced_field(E_vm: float | np.ndarray, N_m3: float) -> float | np.ndarray:
    """Convert electric field magnitude |E| [V/m] and gas density N [m^-3] to E/N [Td]."""
    return (E_vm / N_m3) * VM2_TO_TD


# Eq. (7) UV laser pulse exact FWHM / T_0 ratio:
# Root of u^2 exp(-u^2) = 0.5 * exp(-1) gives u_2 - u_1 = 1.154942254...
EQ7_FWHM_OVER_T0: float = 1.154942254


def kinetic_energy_to_speed(energy_ev: float) -> float:
    """Convert photoelectron kinetic energy epsilon_0 [eV] to monoenergetic ejection speed v_inj = sqrt(2 e eps / m_e) [m/s]."""
    if energy_ev < 0.0:
        raise ValueError(f"Initial kinetic energy must be non-negative, got {energy_ev} eV.")
    return float(np.sqrt(2.0 * E_CHARGE * energy_ev / M_ELECTRON))


def thermal_speed_from_energy(energy_ev: float) -> float:
    """
    Mean Maxwellian thermal speed v_th = sqrt(8 e eps / (pi m_e)) [m/s].

    Convention: `energy_ev` parameterizes the thermal energy scale k_B T_e [eV]
    (so v_th = sqrt(8 k_B T_e / (pi m_e))). For a 3D Maxwellian specified by
    mean kinetic energy <eps> = (3/2) k_B T_e, pass energy_ev = (2/3) * <eps>.
    """
    if energy_ev <= 0.0:
        return 0.0
    return float(np.sqrt(8.0 * E_CHARGE * energy_ev / (np.pi * M_ELECTRON)))
