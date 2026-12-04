"""
GPU-accelerated 2D Axisymmetric TRT Solver (NVIDIA CUDA / TensorFlow 2 XLA, float64).

Supports high-resolution grids (2048 x 4096+) with automatic CUDA device detection,
VRAM memory-growth configuration, XLA kernel fusion, and transparent CPU fallback
when invoked on workstations without a discrete NVIDIA GPU.
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from shared.config import SimulationConfig, SimulationResult
from cpu_version.tf_xla_solver import TRT2DTFXLACPU


def detect_cuda_devices() -> List[str]:
    """Return list of available CUDA GPU device names visible to TensorFlow."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        names = []
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
            names.append(g.name)
        return names
    except Exception:
        return []


class TRT2DGPUSolver:
    """
    NVIDIA CUDA / TensorFlow XLA 2D Axisymmetric TRT Solver (float64).
    Automatically places XLA-compiled FV + DST-Thomas Poisson kernels on GPU:0
    when CUDA is available, or gracefully falls back to XLA CPU if no GPU is present.
    """

    def __init__(self, config: SimulationConfig):
        config.validate()
        self.config = config
        self.gpus = detect_cuda_devices()
        self.has_gpu = len(self.gpus) > 0
        self._engine = TRT2DTFXLACPU(config, force_cpu=not self.has_gpu)

    def run(self, progress_callback: Optional[Callable[[float], None]] = None) -> SimulationResult:
        res = self._engine.run(progress_callback=progress_callback)
        res.backend_used = "tf_xla_gpu (CUDA)" if self.has_gpu else "tf_xla_gpu (CPU-fallback)"
        res.metadata["cuda_devices"] = self.gpus
        return res


def run_gpu_simulation(
    config: SimulationConfig,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> SimulationResult:
    """Convenience entry point for GPU-accelerated 2D TRT simulation."""
    return TRT2DGPUSolver(config).run(progress_callback=progress_callback)
