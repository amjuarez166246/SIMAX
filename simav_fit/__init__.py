"""SIMAV-Fit: Inverse parameter estimation package for SIMAV_AXISIMETRICO (ICF-UNAM, Audit A03 E2)."""

from simav_fit.io import TraceData, load_trace, parse_current_value_a, parse_time_value_s, parse_time_window_s
from simav_fit.preprocess import PreprocessedTrace, preprocess_trace
from simav_fit.model import (
    FidelitySpec,
    ForwardModel,
    PARAM_REGISTRY,
    apply_params_to_config,
    default_fidelities,
    extract_physical_params,
    pack_params,
    unpack_params,
)
from simav_fit.objective import (
    TraceFitSummary,
    durbin_watson_statistic,
    durbin_watson_threshold,
    evaluate_multi_trace_residuals,
    evaluate_trace_projection,
)
from simav_fit.optimize import (
    OptimizationOutcome,
    ParallelJacobianEvaluator,
    available_cpu_cores,
    default_worker_count,
    estimate_analytical_seed,
    resolve_numba_threads_per_worker,
    run_single_fidelity_fit,
)
from simav_fit.multifidelity import (
    MeshInsufficientError,
    MeshVerificationResult,
    MultiFidelityFitResult,
    run_multifidelity_fit,
    verify_doubled_mesh,
)
from simav_fit.stages import StagedFitResult, run_staged_fit
from simav_fit.uncertainty import (
    UncertaintySummary,
    compute_uncertainties,
    propagate_calibration_uncertainties,
)
from simav_fit.report import build_fit_report_dict, compute_physical_definition_report, save_fit_report
from simav_fit.export import export_en_series_to_gas_pack_v2

__all__ = [
    "TraceData",
    "load_trace",
    "parse_current_value_a",
    "parse_time_value_s",
    "parse_time_window_s",
    "PreprocessedTrace",
    "preprocess_trace",
    "FidelitySpec",
    "ForwardModel",
    "PARAM_REGISTRY",
    "apply_params_to_config",
    "default_fidelities",
    "extract_physical_params",
    "pack_params",
    "unpack_params",
    "TraceFitSummary",
    "durbin_watson_statistic",
    "durbin_watson_threshold",
    "evaluate_multi_trace_residuals",
    "evaluate_trace_projection",
    "OptimizationOutcome",
    "ParallelJacobianEvaluator",
    "available_cpu_cores",
    "default_worker_count",
    "estimate_analytical_seed",
    "resolve_numba_threads_per_worker",
    "run_single_fidelity_fit",
    "MeshInsufficientError",
    "MeshVerificationResult",
    "MultiFidelityFitResult",
    "run_multifidelity_fit",
    "verify_doubled_mesh",
    "StagedFitResult",
    "run_staged_fit",
    "UncertaintySummary",
    "compute_uncertainties",
    "propagate_calibration_uncertainties",
    "build_fit_report_dict",
    "compute_physical_definition_report",
    "save_fit_report",
    "export_en_series_to_gas_pack_v2",
]
