"""Forward model adapter for SIMAV-Fit: physical parameter transforms, fidelity levels,
and deterministic simulation cache (Audit A03 E2)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import warnings
import numpy as np

from shared.circuit import apply_rc_circuit_filter, rc_time_constant_s
from shared.config import SimulationConfig
from shared.constants import CM_TO_M, TD_TO_VM2
from shared.grid import CylindricalGrid
from cpu_version.solver import run_cpu_simulation


@dataclass(frozen=True)
class ParamSpec:
    """Metadata and transformation rule for a single fittable physical parameter."""

    name: str
    transform: Literal["log", "linear"]
    unit: str
    lower: float  # physical space lower bound
    upper: float  # physical space upper bound
    description: str


PARAM_REGISTRY: Dict[str, ParamSpec] = {
    "ve": ParamSpec("ve", "log", "cm/s", 1.0e5, 5.0e8, "Electron drift velocity v_e"),
    "net": ParamSpec("net", "linear", "cm^-1", -500.0, 500.0, "Net ionization coefficient (alpha - eta)"),
    "sum": ParamSpec("sum", "log", "cm^-1", 1.0e-3, 1.0e3, "Total ionization+attachment (alpha + eta)"),
    "DL": ParamSpec("DL", "log", "cm^2/s", 1.0e1, 1.0e7, "Electron longitudinal diffusion D_{L,e}"),
    "K0_p": ParamSpec("K0_p", "log", "cm^2/(V*s)", 0.05, 50.0, "Positive-ion reduced mobility K_{0,p}"),
    "K0_n": ParamSpec("K0_n", "log", "cm^2/(V*s)", 0.05, 50.0, "Negative-ion reduced mobility K_{0,n}"),
    "vp": ParamSpec("vp", "log", "cm/s", 1.0e2, 5.0e6, "Positive-ion drift velocity v_p"),
    "vn": ParamSpec("vn", "log", "cm/s", 1.0e2, 5.0e6, "Negative-ion drift velocity v_nu = v_ns"),
    "delta": ParamSpec("delta", "linear", "cm^-1", 0.0, 500.0, "Detachment coefficient delta"),
    "sigma": ParamSpec("sigma", "linear", "cm^-1", 0.0, 500.0, "Stabilization coefficient sigma"),
    "delta_over_N": ParamSpec("delta_over_N", "linear", "1e-21 m^2", 0.0, 50.0, "Reduced detachment delta/N"),
    "sigma_over_N": ParamSpec("sigma_over_N", "linear", "1e-21 m^2", 0.0, 50.0, "Reduced stabilization sigma/N"),
    "tau_rc": ParamSpec("tau_rc", "log", "s", 1.0e-12, 1.0e-5, "External RC measuring time constant tau_RC"),
}

N_LOSCHMIDT = 2.686780111e25


def extract_physical_params(cfg: SimulationConfig, param_names: Sequence[str]) -> Dict[str, float]:
    """Read physical parameter values from a SimulationConfig."""
    sw = cfg.swarm
    N_m3 = sw.gas_density_m3
    E_vm = sw.E0_vm
    k0_scale = (N_LOSCHMIDT / max(N_m3, 1.0)) * E_vm * 1.0e-4  # v_i [m/s] = K0 [cm^2/Vs] * k0_scale
    grid = CylindricalGrid(cfg.mesh, cfg.laser.diameter_m)
    tau_rc_s, _ = rc_time_constant_s(cfg.circuit, grid.r_elec, grid.d)

    out: Dict[str, float] = {}
    for p in param_names:
        if p == "ve":
            out[p] = float(sw.ve_cms)
        elif p == "net":
            out[p] = float(sw.alpha_cm1 - sw.eta_cm1)
        elif p == "sum":
            out[p] = float(max(sw.alpha_cm1 + sw.eta_cm1, 1.0e-3))
        elif p == "DL":
            out[p] = float(max(sw.DL_e_cm2s, 10.0))
        elif p == "vp":
            out[p] = float(sw.vp_cms)
        elif p == "vn":
            out[p] = float(sw.vnu_cms)
        elif p == "K0_p":
            out[p] = float((sw.vp_ms) / max(k0_scale, 1.0e-30))
        elif p == "K0_n":
            out[p] = float((sw.vnu_ms) / max(k0_scale, 1.0e-30))
        elif p == "delta":
            out[p] = float(sw.delta_cm1)
        elif p == "sigma":
            out[p] = float(sw.sigma_cm1)
        elif p == "delta_over_N":
            out[p] = float(sw.delta_m1 / (1.0e-21 * N_m3))
        elif p == "sigma_over_N":
            out[p] = float(sw.sigma_m1 / (1.0e-21 * N_m3))
        elif p == "tau_rc":
            out[p] = float(max(tau_rc_s, 1.0e-12))
        else:
            raise ValueError(f"Unknown SIMAV-Fit parameter {p!r}.")
    return out


def pack_params(phys: Dict[str, float], param_names: Sequence[str]) -> np.ndarray:
    """Transform physical parameter dictionary into optimization vector x."""
    vec = np.empty(len(param_names), dtype=np.float64)
    for i, name in enumerate(param_names):
        spec = PARAM_REGISTRY[name]
        v = float(phys[name])
        vec[i] = np.log(max(v, spec.lower)) if spec.transform == "log" else v
    return vec


def unpack_params(x: np.ndarray, param_names: Sequence[str]) -> Dict[str, float]:
    """Transform optimization vector x back to physical parameter dictionary."""
    out: Dict[str, float] = {}
    for i, name in enumerate(param_names):
        spec = PARAM_REGISTRY[name]
        out[name] = float(np.exp(x[i])) if spec.transform == "log" else float(x[i])
    return out


def get_transformed_bounds(
    param_names: Sequence[str],
    custom_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lb, ub) arrays in optimization space."""
    lb = np.empty(len(param_names), dtype=np.float64)
    ub = np.empty(len(param_names), dtype=np.float64)
    cb = custom_bounds or {}
    for i, name in enumerate(param_names):
        spec = PARAM_REGISTRY[name]
        lo, hi = cb.get(name, (spec.lower, spec.upper))
        if spec.transform == "log":
            lb[i] = np.log(max(lo, 1.0e-30))
            ub[i] = np.log(max(hi, lo * 1.01))
        else:
            lb[i] = float(lo)
            ub[i] = float(hi)
    return lb, ub


def apply_params_to_config(
    base_cfg: SimulationConfig,
    phys: Dict[str, float],
    *,
    couple_dt_to_dl: bool = True,
) -> Tuple[SimulationConfig, Optional[float]]:
    """Return (updated SimulationConfig, explicit_tau_rc_override_s)."""
    cfg = copy.deepcopy(base_cfg)
    sw = cfg.swarm
    N_m3 = sw.gas_density_m3
    E_vm = sw.E0_vm
    k0_scale = (N_LOSCHMIDT / max(N_m3, 1.0)) * E_vm * 1.0e-4

    if "ve" in phys:
        sw.ve_cms = float(phys["ve"])

    # Update alpha & eta consistently from (net, sum) or either alone
    cur_net = sw.alpha_cm1 - sw.eta_cm1
    cur_sum = sw.alpha_cm1 + sw.eta_cm1
    if "net" in phys or "sum" in phys:
        new_net = float(phys.get("net", cur_net))
        new_sum = float(phys.get("sum", max(cur_sum, abs(new_net))))
        new_sum = max(new_sum, abs(new_net))
        sw.alpha_cm1 = max(0.0, 0.5 * (new_sum + new_net))
        sw.eta_cm1 = max(0.0, 0.5 * (new_sum - new_net))

    if "DL" in phys:
        sw.DL_e_cm2s = max(0.0, float(phys["DL"]))
        if couple_dt_to_dl:
            sw.DT_e_cm2s = sw.DL_e_cm2s

    if "vp" in phys:
        sw.vp_cms = float(phys["vp"])
    if "vn" in phys:
        sw.vnu_cms = float(phys["vn"])
        sw.vns_cms = float(phys["vn"])
    if "K0_p" in phys:
        sw.vp_cms = float(phys["K0_p"]) * k0_scale / CM_TO_M
    if "K0_n" in phys:
        vn_cms = float(phys["K0_n"]) * k0_scale / CM_TO_M
        sw.vnu_cms = vn_cms
        sw.vns_cms = vn_cms

    if "delta" in phys:
        sw.delta_cm1 = max(0.0, float(phys["delta"]))
    if "sigma" in phys:
        sw.sigma_cm1 = max(0.0, float(phys["sigma"]))
    if "delta_over_N" in phys:
        sw.delta_cm1 = max(0.0, float(phys["delta_over_N"]) * 1.0e-21 * N_m3 * CM_TO_M)
    if "sigma_over_N" in phys:
        sw.sigma_cm1 = max(0.0, float(phys["sigma_over_N"]) * 1.0e-21 * N_m3 * CM_TO_M)

    tau_override = float(phys["tau_rc"]) if "tau_rc" in phys else None
    return cfg, tau_override


@dataclass(frozen=True)
class FidelitySpec:
    """Mesh and numerical fidelity level for SIMAV-Fit evaluations."""

    name: str
    nr: int
    nz: int
    output_samples: int = 400
    cfl: float = 0.40
    use_multirate: Optional[bool] = None

    def key(self) -> Tuple[Any, ...]:
        return (self.name, self.nr, self.nz, self.output_samples, round(self.cfl, 4), self.use_multirate)


def default_fidelities(base_cfg: SimulationConfig) -> Tuple[FidelitySpec, FidelitySpec]:
    """Build default (coarse, fine) FidelitySpec pair appropriate for axial or transverse geometry."""
    is_axial_linear = (
        base_cfg.laser.excitation_mode == "axial_cathode"
        and not base_cfg.space_charge.enabled
    )
    coarse_nr = 1 if is_axial_linear else min(12, max(4, base_cfg.mesh.nr // 2))
    coarse_nz = min(200, base_cfg.mesh.nz)
    coarse = FidelitySpec(
        name="coarse",
        nr=coarse_nr,
        nz=coarse_nz,
        output_samples=min(400, max(200, base_cfg.numerics.output_samples)),
        cfl=base_cfg.numerics.cfl,
        use_multirate=base_cfg.numerics.use_multirate,
    )
    fine = FidelitySpec(
        name="fine",
        nr=base_cfg.mesh.nr,
        nz=base_cfg.mesh.nz,
        output_samples=max(400, base_cfg.numerics.output_samples),
        cfl=base_cfg.numerics.cfl,
        use_multirate=base_cfg.numerics.use_multirate,
    )
    return coarse, fine


class ForwardModel:
    """Cached wrapper around `run_cpu_simulation` with optional RC and amplifier pole filtering."""

    def __init__(
        self,
        base_cfg: SimulationConfig,
        param_names: Sequence[str],
        *,
        tau_rc_fixed_s: Optional[float] = None,
        tau_amp_s: float = 0.0,
        couple_dt_to_dl: Optional[bool] = None,
        t_end_ns_override: Optional[float] = None,
    ) -> None:
        self.base_cfg = copy.deepcopy(base_cfg)
        self.param_names = tuple(param_names)
        self.tau_rc_fixed_s = tau_rc_fixed_s
        self.tau_amp_s = float(tau_amp_s)
        is_transverse = self.base_cfg.laser.excitation_mode in ("transverse_volume", "hybrid_volume_cathode")
        if couple_dt_to_dl is None:
            if is_transverse:
                self.couple_dt_to_dl = False
                if "DL" in self.param_names:
                    warnings.warn(
                        "SIMAV-Fit in transverse/hybrid geometry keeps DT_e fixed from base_cfg "
                        "(couple_dt_to_dl=False by default) instead of forcing DT_e = DL_e. "
                        "Pass couple_dt_to_dl=True explicitly to couple them.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                self.couple_dt_to_dl = True
        else:
            self.couple_dt_to_dl = bool(couple_dt_to_dl)
        self.t_end_ns_override = t_end_ns_override
        self._cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
        self.eval_counts: Dict[str, int] = {}
        self.captured_warnings: List[str] = []
        self._warning_keys: Dict[str, int] = {}
        self.solver_flags: Dict[str, Any] = {
            "fixed_coeff_validity_exceeded": False,
            "en_oob_exceeds_1pct": False,
            "azimuthal_symmetry_warning": False,
            "peak_field_distortion_max": 0.0,
            "estimated_sc_field_distortion_max": 0.0,
            "en_out_of_range_fraction_max": 0.0,
            "column_oob_fractions_max": {},
        }

    @staticmethod
    def _warning_dedup_key(msg: str) -> str:
        """Collapse numeric fluctuations across optimizer iterations so equivalent warnings deduplicate."""
        return re.sub(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", "#", msg.strip())

    def record_warning(self, msg: str) -> None:
        cleaned = msg.strip()
        if not cleaned:
            return
        key = self._warning_dedup_key(cleaned)
        if key not in self._warning_keys:
            self._warning_keys[key] = len(self.captured_warnings)
            self.captured_warnings.append(cleaned)
        else:
            # Keep the most recent wording (closer to converged x_opt)
            self.captured_warnings[self._warning_keys[key]] = cleaned

    def merge_diagnostics(self, warns: Sequence[str], flags: Dict[str, Any]) -> None:
        for w in warns:
            self.record_warning(w)
        if not flags:
            return
        for bkey in ("fixed_coeff_validity_exceeded", "en_oob_exceeds_1pct", "azimuthal_symmetry_warning"):
            if flags.get(bkey):
                self.solver_flags[bkey] = True
        for fkey in ("peak_field_distortion_max", "estimated_sc_field_distortion_max", "en_out_of_range_fraction_max"):
            if fkey in flags:
                self.solver_flags[fkey] = max(float(self.solver_flags.get(fkey, 0.0)), float(flags[fkey]))
        col_oob = flags.get("column_oob_fractions_max") or {}
        if col_oob:
            cur = dict(self.solver_flags.get("column_oob_fractions_max", {}))
            for col, frac in col_oob.items():
                cur[col] = max(float(cur.get(col, 0.0)), float(frac))
            self.solver_flags["column_oob_fractions_max"] = cur

    def _cache_key(self, x: np.ndarray, fidelity: FidelitySpec) -> Tuple[Any, ...]:
        return (tuple(round(float(v), 12) for v in x), fidelity.key())

    def evaluate(
        self,
        x: np.ndarray,
        fidelity: FidelitySpec,
        *,
        use_cache: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run SIMAV_AXISIMETRICO forward model and return (time_s, I_model_a)."""
        key = self._cache_key(x, fidelity)
        if use_cache and key in self._cache:
            return self._cache[key]

        phys = unpack_params(x, self.param_names)
        cfg, tau_param = apply_params_to_config(self.base_cfg, phys, couple_dt_to_dl=self.couple_dt_to_dl)
        cfg.mesh.nr = int(fidelity.nr)
        cfg.mesh.nz = int(fidelity.nz)
        cfg.numerics.output_samples = int(fidelity.output_samples)
        cfg.numerics.cfl = float(fidelity.cfl)
        cfg.numerics.backend = "numba_cpu"
        if fidelity.use_multirate is not None:
            cfg.numerics.use_multirate = bool(fidelity.use_multirate)
        if self.t_end_ns_override is not None:
            cfg.numerics.t_end_ns = float(self.t_end_ns_override)

        # Audit A04 G5: capture solver warnings and F4/OOB/symmetry flags instead of suppressing them
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = run_cpu_simulation(cfg)

        meta = getattr(res, "metadata", None) or {}
        eval_flags: Dict[str, Any] = {
            "fixed_coeff_validity_exceeded": bool(meta.get("fixed_coeff_validity_exceeded", False)),
            "en_oob_exceeds_1pct": bool(meta.get("en_oob_exceeds_1pct", False)),
            "azimuthal_symmetry_warning": bool(getattr(res, "azimuthal_symmetry_warning", False)),
            "peak_field_distortion_max": float(getattr(res, "peak_field_distortion", 0.0)),
            "estimated_sc_field_distortion_max": float(meta.get("estimated_sc_field_distortion", 0.0)),
            "en_out_of_range_fraction_max": float(meta.get("en_out_of_range_fraction_max", 0.0)),
            "column_oob_fractions_max": dict(meta.get("column_oob_fractions_max") or {}),
        }
        self.merge_diagnostics([str(w.message) for w in caught], eval_flags)

        tau_eff = tau_param if tau_param is not None else self.tau_rc_fixed_s
        if tau_eff is not None:
            I_mod, _ = apply_rc_circuit_filter(res.time_s, res.I_sato, float(tau_eff), cfg.circuit.r_load_ohm)
        else:
            I_mod = res.I_meas.copy()

        if self.tau_amp_s > 0.0:
            I_mod, _ = apply_rc_circuit_filter(res.time_s, I_mod, self.tau_amp_s, cfg.circuit.r_load_ohm)

        out = (res.time_s.copy(), I_mod)
        if use_cache:
            self._cache[key] = out
        self.eval_counts[fidelity.name] = self.eval_counts.get(fidelity.name, 0) + 1
        return out
