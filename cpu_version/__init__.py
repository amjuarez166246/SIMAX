"""
CPU-optimized 2D Axisymmetric TRT Solver Package.

Tuned for ASUS Zenbook DUO UX8407 (Intel Core Ultra 9 386H, 16 threads, 32 GB RAM)
with dual float64 backends:
  1. Numba (@njit(parallel=True)) fast finite-volume & Thomas Poisson backend
  2. TensorFlow XLA (@tf.function(jit_compile=True)) 16-thread CPU backend
"""

from cpu_version.poisson_cpu import CylindricalPoissonCPU
from cpu_version.solver import TRT2DCPUSolver, run_cpu_simulation

__all__ = [
    "CylindricalPoissonCPU",
    "TRT2DCPUSolver",
    "run_cpu_simulation",
]
