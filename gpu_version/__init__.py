"""
GPU-accelerated (NVIDIA CUDA / TensorFlow XLA) 2D Axisymmetric TRT Solver Package.

Supports:
  - Large high-resolution grids (2048 x 4096+) in strict float64 on discrete CUDA GPUs.
  - GPU-native FFT-based DST + batched tridiagonal Thomas 2D cylindrical Poisson solver.
  - Vectorized multi-parameter batch sweep engine executing B simulations simultaneously.
"""

from gpu_version.poisson_gpu import CylindricalPoissonTF
from gpu_version.solver import TRT2DGPUSolver, run_gpu_simulation, detect_cuda_devices
from gpu_version.batch_sweep import run_gpu_parameter_sweep

__all__ = [
    "CylindricalPoissonTF",
    "TRT2DGPUSolver",
    "run_gpu_simulation",
    "detect_cuda_devices",
    "run_gpu_parameter_sweep",
]
