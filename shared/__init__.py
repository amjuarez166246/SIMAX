"""
SIMAV_AXISIMETRICO — 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Simulation Suite.

Shared physics core, constants, configuration dataclasses, laser/cathode models,
stretched cylindrical grid, swarm parameter presets, Sato/RC external circuit,
and analytical literature benchmarks.

Developed for the Time-Resolved Pulsed Townsend experiment at the
Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM),
generalizing J. de Urquijo et al., IEEE Trans. Plasma Sci., 35(5), 1204–1209 (2007).
"""

from shared.constants import (
    E_CHARGE,
    EPSILON_0,
    K_BOLTZMANN,
    M_ELECTRON,
    TORR_TO_PA,
    TD_TO_VM2,
    CM_TO_M,
    MM_TO_M,
    NS_TO_S,
    gas_number_density,
    reduced_field_to_E,
    E_to_reduced_field,
)
from shared.config import (
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    CircuitConfig,
    SpaceChargeConfig,
    NumericsConfig,
    SimulationConfig,
    SimulationResult,
)

__version__ = "1.5.1"

__all__ = [
    "__version__",
    "E_CHARGE",
    "EPSILON_0",
    "K_BOLTZMANN",
    "M_ELECTRON",
    "TORR_TO_PA",
    "TD_TO_VM2",
    "CM_TO_M",
    "MM_TO_M",
    "NS_TO_S",
    "gas_number_density",
    "reduced_field_to_E",
    "E_to_reduced_field",
    "MeshConfig",
    "LaserCathodeConfig",
    "SwarmConfig",
    "CircuitConfig",
    "SpaceChargeConfig",
    "NumericsConfig",
    "SimulationConfig",
    "SimulationResult",
]
