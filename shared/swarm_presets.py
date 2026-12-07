"""
Gas swarm parameter tables (SF6, N2, CO2, Ar) with cubic-spline interpolation vs E/N [Td],
and exact benchmark presets reproducing Figs. 1–9 of:
  J. de Urquijo, A. M. Juarez, J. C. Rodriguez-Luna, and J. S. Ramos-Salas,
  IEEE Trans. Plasma Sci., Vol. 35, No. 5, pp. 1204–1209 (2007).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from shared.config import (
    SimulationConfig,
    MeshConfig,
    LaserCathodeConfig,
    SwarmConfig,
    CircuitConfig,
    SpaceChargeConfig,
    NumericsConfig,
)
from shared.constants import CM_TO_M, CM2_TO_M2, TD_TO_VM2


class _LogLogPchip:
    """Monotone shape-preserving piecewise log-log PCHIP interpolator for swarm quantities (A03 E1.1 & A04 G7).

    Uses log-log PCHIP on every contiguous positive run (length >= 2) and falls back to monotone
    linear interpolation ONLY on segments touching values <= 0, so a single zero knot never
    degrades log-log accuracy on the positive domain.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self._log_x = np.log(self._x)
        self._pos_runs: List[Tuple[float, float, PchipInterpolator]] = []
        if np.all(self._y <= 0.0):
            self._mode = "zero"
            self._interp = None
        elif np.all(self._y > 0.0):
            self._mode = "loglog"
            self._interp = PchipInterpolator(self._log_x, np.log(self._y), extrapolate=True)
        else:
            self._mode = "piecewise"
            # Fallback linear interpolation for segments touching <= 0 (strictly monotone, non-negative)
            self._interp = None
            pos = self._y > 0.0
            n = self._y.size
            i = 0
            while i < n:
                if pos[i]:
                    j = i
                    while j + 1 < n and pos[j + 1]:
                        j += 1
                    if j > i:
                        pchip_run = PchipInterpolator(
                            self._log_x[i : j + 1], np.log(self._y[i : j + 1]), extrapolate=False
                        )
                        self._pos_runs.append((float(self._x[i]), float(self._x[j]), pchip_run))
                    i = j + 1
                else:
                    i += 1

    def __call__(self, x_q: np.ndarray) -> np.ndarray:
        xq = np.asarray(x_q, dtype=np.float64)
        scalar_in = xq.ndim == 0
        if self._mode == "zero":
            out = np.zeros_like(xq, dtype=np.float64)
            return float(out) if scalar_in else out
        lx = np.log(np.maximum(xq, 1.0e-30))
        if self._mode == "loglog":
            out = np.exp(self._interp(lx))
            return float(out) if scalar_in else out
        # Piecewise mode: linear in x on segments touching <= 0, log-log PCHIP on positive runs
        out = np.maximum(0.0, np.interp(xq, self._x, self._y))
        out_arr = np.asarray(out, dtype=np.float64)
        xq_arr = np.atleast_1d(xq)
        lx_arr = np.atleast_1d(lx)
        res = np.atleast_1d(out_arr).copy()
        for x_lo, x_hi, pchip_run in self._pos_runs:
            mask = (xq_arr >= x_lo) & (xq_arr <= x_hi)
            if np.any(mask):
                res[mask] = np.exp(pchip_run(lx_arr[mask]))
        if scalar_in:
            return float(res[0])
        return res.reshape(xq.shape)


@dataclass
class GasSwarmTable:
    """
    Tabulated gas swarm data vs reduced electric field E/N [Td] for self-consistent
    field-dependent space-charge mode (supports schema v1 cubic spline and schema v2 log-log PCHIP).

    Units in tables:
      - en_td:          E/N [Td] (strictly increasing)
      - alpha_over_N:   alpha / N [10^-21 m^2] (multiply by 1e-21 * N [m^-3] => alpha [m^-1])
      - eta_over_N:     eta / N   [10^-21 m^2]
      - ve_ms:          electron drift velocity v_e [m/s]
      - DL_N:           N * D_{L,e} [10^24 m^-1 s^-1] (divide by N => D_L [m^2/s])
      - DT_N:           N * D_{T,e} [10^24 m^-1 s^-1] (divide by N => D_T [m^2/s])
      - K0_p, K0_nu, K0_ns: reduced ion mobilities [cm^2 V^-1 s^-1] at N_0 = 2.68678e25 m^-3
    Optional v2 E/N-dependent / pressure-dependent columns:
      - delta_over_N_e21, sigma_over_N_e21 [10^-21 m^2]
      - K0_p_en, K0_nu_en, K0_ns_en [cm^2 V^-1 s^-1]
      - pressure_torr_grid [Torr] with eta_over_N_e21_2d / delta_over_N_e21_2d [shape (n_p, n_en)]
      - column_ranges: Dict[col_name, (en_min, en_max)]
    """
    name: str
    description: str
    en_td: np.ndarray
    alpha_over_N_e21: np.ndarray
    eta_over_N_e21: np.ndarray
    ve_ms: np.ndarray
    DL_N_e24: np.ndarray
    DT_N_e24: np.ndarray
    K0_p_cm2Vs: float
    K0_nu_cm2Vs: float
    K0_ns_cm2Vs: float
    default_en_td: float
    source: str = "unverified"
    delta_over_N_e21: Optional[np.ndarray] = None
    sigma_over_N_e21: Optional[np.ndarray] = None
    K0_p_en: Optional[np.ndarray] = None
    K0_nu_en: Optional[np.ndarray] = None
    K0_ns_en: Optional[np.ndarray] = None
    pressure_torr_grid: Optional[np.ndarray] = None
    eta_over_N_e21_2d: Optional[np.ndarray] = None
    delta_over_N_e21_2d: Optional[np.ndarray] = None
    column_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    interp_method: str = "cubic_spline"
    strict_column_ranges: bool = False

    def _make_interp(self, y: np.ndarray):
        if self.interp_method == "pchip_loglog":
            return _LogLogPchip(self.en_td, y)
        return CubicSpline(self.en_td, y, bc_type="natural", extrapolate=True)

    def __post_init__(self) -> None:
        self._sp_alpha = self._make_interp(self.alpha_over_N_e21)
        self._sp_eta = self._make_interp(self.eta_over_N_e21)
        self._sp_ve = self._make_interp(self.ve_ms)
        self._sp_DLN = self._make_interp(self.DL_N_e24)
        self._sp_DTN = self._make_interp(self.DT_N_e24)
        self._sp_delta = self._make_interp(self.delta_over_N_e21) if self.delta_over_N_e21 is not None else None
        self._sp_sigma = self._make_interp(self.sigma_over_N_e21) if self.sigma_over_N_e21 is not None else None
        self._sp_K0p = self._make_interp(self.K0_p_en) if self.K0_p_en is not None else None
        self._sp_K0nu = self._make_interp(self.K0_nu_en) if self.K0_nu_en is not None else None
        self._sp_K0ns = self._make_interp(self.K0_ns_en) if self.K0_ns_en is not None else None
        self.en_min = float(self.en_td[0])
        self.en_max = float(self.en_td[-1])

    def _eval_2d_pressure(self, grid_2d: np.ndarray, en_clamped: np.ndarray, pressure_torr: float) -> np.ndarray:
        p_grid = np.asarray(self.pressure_torr_grid, dtype=np.float64)
        p_clamped = float(np.clip(pressure_torr, p_grid[0], p_grid[-1]))
        # Evaluate each pressure slice at en_clamped then interpolate linearly in log(p)
        vals_per_p = np.array([self._make_interp(grid_2d[i])(en_clamped) for i in range(p_grid.size)])
        log_p = np.log(p_grid)
        lp_q = np.log(p_clamped)
        idx = int(np.searchsorted(log_p, lp_q, side="right")) - 1
        idx = max(0, min(idx, p_grid.size - 2))
        w = (lp_q - log_p[idx]) / max(log_p[idx + 1] - log_p[idx], 1.0e-30)
        return (1.0 - w) * vals_per_p[idx] + w * vals_per_p[idx + 1]

    def evaluate_si(
        self,
        en_td: np.ndarray,
        N_m3: float,
        warn_out_of_range: bool = True,
        pressure_torr: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate field-dependent SI swarm parameters via clamped spline or log-log PCHIP interpolation."""
        en_arr = np.asarray(en_td, dtype=np.float64)
        en_min_q = float(np.min(en_arr)) if en_arr.size > 0 else self.en_min
        en_max_q = float(np.max(en_arr)) if en_arr.size > 0 else self.en_max

        # Per-column range enforcement & telemetry (A03 E1.1-3 & A04 G7)
        column_oob_fractions: Dict[str, float] = {}
        if self.column_ranges and en_arr.size > 0:
            violated = []
            for cname, (cmin, cmax) in self.column_ranges.items():
                cmask = (en_arr < cmin - 1.0e-12) | (en_arr > cmax + 1.0e-12)
                cfrac = float(np.mean(cmask))
                if cfrac > 0.0:
                    column_oob_fractions[cname] = cfrac
                    violated.append(f"{cname} [{cmin:.2f}, {cmax:.2f}] Td")
            if violated:
                msg = (
                    f"Gas swarm table '{self.name}': queried E/N [{en_min_q:.2f}, {en_max_q:.2f}] Td "
                    f"leaves valid column range(s): {', '.join(violated)}."
                )
                if self.strict_column_ranges:
                    raise ValueError(msg)
                if warn_out_of_range:
                    warnings.warn(msg, UserWarning, stacklevel=2)

        oob_mask = (en_arr < self.en_min) | (en_arr > self.en_max)
        oob_fraction = float(np.mean(oob_mask)) if en_arr.size > 0 else 0.0
        if warn_out_of_range and oob_fraction > 0.0:
            warnings.warn(
                f"Gas swarm table '{self.name}' (source={self.source!r}): queried E/N "
                f"[{en_min_q:.2f}, {en_max_q:.2f}] Td leaves tabulated range "
                f"[{self.en_min:.2f}, {self.en_max:.2f}] Td ({oob_fraction * 100:.2f}% of cells); "
                "clamping to table bounds.",
                UserWarning,
                stacklevel=2,
            )
        en_clamped = np.clip(en_arr, self.en_min, self.en_max)
        alpha_m1 = np.maximum(0.0, self._sp_alpha(en_clamped)) * 1.0e-21 * N_m3
        if self.eta_over_N_e21_2d is not None and self.pressure_torr_grid is not None and pressure_torr is not None:
            eta_m1 = np.maximum(0.0, self._eval_2d_pressure(self.eta_over_N_e21_2d, en_clamped, pressure_torr)) * 1.0e-21 * N_m3
        else:
            eta_m1 = np.maximum(0.0, self._sp_eta(en_clamped)) * 1.0e-21 * N_m3
        ve_ms = np.maximum(1.0e2, self._sp_ve(en_clamped))
        DL_e_m2s = np.maximum(0.0, self._sp_DLN(en_clamped)) * 1.0e24 / N_m3
        DT_e_m2s = np.maximum(0.0, self._sp_DTN(en_clamped)) * 1.0e24 / N_m3
        # Ion drift velocities: v_i = K0(E/N) * (N_loschmidt / N) * E
        N_loschmidt = 2.686780111e25  # m^-3 (STP)
        E_vm = np.maximum(en_arr, 0.0) * TD_TO_VM2 * N_m3
        k0_p_val = np.maximum(1.0e-4, self._sp_K0p(en_clamped)) if self._sp_K0p is not None else self.K0_p_cm2Vs
        k0_nu_val = np.maximum(1.0e-4, self._sp_K0nu(en_clamped)) if self._sp_K0nu is not None else self.K0_nu_cm2Vs
        k0_ns_val = np.maximum(1.0e-4, self._sp_K0ns(en_clamped)) if self._sp_K0ns is not None else self.K0_ns_cm2Vs
        vp_ms = (k0_p_val * 1.0e-4) * (N_loschmidt / N_m3) * E_vm
        vnu_ms = (k0_nu_val * 1.0e-4) * (N_loschmidt / N_m3) * E_vm
        vns_ms = (k0_ns_val * 1.0e-4) * (N_loschmidt / N_m3) * E_vm
        out: Dict[str, Any] = {
            "alpha": alpha_m1,
            "eta": eta_m1,
            "ve": ve_ms,
            "DL_e": DL_e_m2s,
            "DT_e": DT_e_m2s,
            "vp": vp_ms,
            "vnu": vnu_ms,
            "vns": vns_ms,
            "out_of_range_fraction": oob_fraction,
            "column_oob_fractions": column_oob_fractions,
            "en_min_queried": en_min_q,
            "en_max_queried": en_max_q,
        }
        if self.delta_over_N_e21_2d is not None and self.pressure_torr_grid is not None and pressure_torr is not None:
            out["delta"] = np.maximum(0.0, self._eval_2d_pressure(self.delta_over_N_e21_2d, en_clamped, pressure_torr)) * 1.0e-21 * N_m3
        elif self._sp_delta is not None:
            out["delta"] = np.maximum(0.0, self._sp_delta(en_clamped)) * 1.0e-21 * N_m3
        if self._sp_sigma is not None:
            out["sigma"] = np.maximum(0.0, self._sp_sigma(en_clamped)) * 1.0e-21 * N_m3
        return out


# Literature-grounded swarm tables (Christophorou & Olthoff 2000 for SF6;
# Dutton 1975 / LXCat Biagi-Magboltz / de Urquijo et al. for N2, CO2, Ar)
GAS_SWARM_TABLES: Dict[str, GasSwarmTable] = {
    "SF6": GasSwarmTable(
        name="SF6",
        description="Sulfur hexafluoride (Christophorou & Olthoff 2000; critical E/N ~ 361 Td)",
        en_td=np.array([150.0, 200.0, 250.0, 300.0, 340.0, 361.0, 380.0, 420.0, 500.0, 600.0], dtype=np.float64),
        alpha_over_N_e21=np.array([0.005, 0.035, 0.130, 0.340, 0.680, 0.920, 1.180, 1.850, 3.600, 6.200], dtype=np.float64),
        eta_over_N_e21=np.array([2.400, 1.850, 1.480, 1.180, 0.990, 0.920, 0.855, 0.740, 0.560, 0.420], dtype=np.float64),
        ve_ms=np.array([6.2e4, 7.8e4, 9.3e4, 1.08e5, 1.19e5, 1.25e5, 1.31e5, 1.44e5, 1.72e5, 2.08e5], dtype=np.float64),
        DL_N_e24=np.array([1.2, 1.6, 2.0, 2.3, 2.45, 2.55, 2.65, 2.9, 3.4, 4.1], dtype=np.float64),
        DT_N_e24=np.array([1.8, 2.3, 2.8, 3.2, 3.5, 3.7, 3.9, 4.3, 5.1, 6.2], dtype=np.float64),
        K0_p_cm2Vs=0.55,
        K0_nu_cm2Vs=0.55,
        K0_ns_cm2Vs=0.55,
        default_en_td=361.0,
        source="unverified",
    ),
    "N2": GasSwarmTable(
        name="N2",
        description="Molecular nitrogen (non-attaching reference gas, Purdie & Fletcher 1989 / ICF-UNAM)",
        en_td=np.array([50.0, 80.0, 100.0, 120.0, 150.0, 200.0, 250.0, 300.0, 400.0], dtype=np.float64),
        alpha_over_N_e21=np.array([0.0005, 0.008, 0.032, 0.088, 0.280, 0.950, 2.100, 3.600, 7.200], dtype=np.float64),
        eta_over_N_e21=np.zeros(9, dtype=np.float64),
        ve_ms=np.array([6.0e4, 8.8e4, 1.06e5, 1.24e5, 1.52e5, 1.98e5, 2.45e5, 2.90e5, 3.75e5], dtype=np.float64),
        DL_N_e24=np.array([1.5, 2.0, 2.3, 2.6, 3.1, 4.0, 5.0, 6.2, 8.8], dtype=np.float64),
        DT_N_e24=np.array([2.8, 3.6, 4.2, 4.8, 5.7, 7.2, 8.9, 10.8, 14.5], dtype=np.float64),
        K0_p_cm2Vs=1.87,
        K0_nu_cm2Vs=1.87,
        K0_ns_cm2Vs=1.87,
        default_en_td=150.0,
        source="unverified",
    ),
    "CO2": GasSwarmTable(
        name="CO2",
        description="Carbon dioxide (Hernandez-Avila, Basurto & de Urquijo 2002, ICF-UNAM)",
        en_td=np.array([50.0, 80.0, 100.0, 130.0, 160.0, 200.0, 250.0, 300.0, 400.0], dtype=np.float64),
        alpha_over_N_e21=np.array([0.002, 0.025, 0.085, 0.300, 0.720, 1.650, 3.300, 5.200, 9.400], dtype=np.float64),
        eta_over_N_e21=np.array([0.045, 0.082, 0.095, 0.088, 0.072, 0.055, 0.042, 0.034, 0.024], dtype=np.float64),
        ve_ms=np.array([1.10e5, 1.38e5, 1.56e5, 1.82e5, 2.08e5, 2.42e5, 2.85e5, 3.25e5, 4.05e5], dtype=np.float64),
        DL_N_e24=np.array([1.4, 2.1, 2.5, 3.2, 3.9, 4.9, 6.1, 7.4, 10.2], dtype=np.float64),
        DT_N_e24=np.array([2.2, 3.3, 4.0, 5.0, 6.1, 7.6, 9.4, 11.4, 15.6], dtype=np.float64),
        K0_p_cm2Vs=1.12,
        K0_nu_cm2Vs=1.18,
        K0_ns_cm2Vs=1.18,
        default_en_td=160.0,
        source="unverified",
    ),
    "Ar": GasSwarmTable(
        name="Ar",
        description="Argon (noble gas, high electron mobility and anisotropic diffusion D_T >> D_L)",
        en_td=np.array([10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0, 300.0], dtype=np.float64),
        alpha_over_N_e21=np.array([0.0002, 0.004, 0.048, 0.190, 0.480, 0.920, 2.550, 4.650, 9.200], dtype=np.float64),
        eta_over_N_e21=np.zeros(9, dtype=np.float64),
        ve_ms=np.array([1.8e4, 3.1e4, 5.6e4, 8.2e4, 1.09e5, 1.38e5, 2.12e5, 2.88e5, 4.30e5], dtype=np.float64),
        DL_N_e24=np.array([0.6, 1.0, 1.7, 2.4, 3.1, 3.9, 6.1, 8.4, 13.5], dtype=np.float64),
        DT_N_e24=np.array([3.6, 5.2, 7.6, 9.6, 11.5, 13.4, 18.2, 23.0, 33.0], dtype=np.float64),
        K0_p_cm2Vs=1.54,
        K0_nu_cm2Vs=1.54,
        K0_ns_cm2Vs=1.54,
        default_en_td=80.0,
        source="unverified",
    ),
}


def get_gas_table(gas_name: str) -> GasSwarmTable:
    key = gas_name.strip().upper()
    for k, tbl in GAS_SWARM_TABLES.items():
        if k.upper() == key:
            return tbl
    raise KeyError(f"Unknown gas table '{gas_name}'. Available: {list(GAS_SWARM_TABLES.keys())}")


def make_gas_default_config(
    gas_name: str = "SF6",
    pressure_torr: float = 50.0,
    temperature_k: float = 293.15,
    en_td: float | None = None,
    gap_d_cm: float = 3.0,
) -> SimulationConfig:
    """Create a realistic ICF-UNAM 3.0 cm chamber config initialized from a gas swarm table."""
    tbl = get_gas_table(gas_name)
    en = tbl.default_en_td if en_td is None else float(en_td)
    from shared.constants import gas_number_density
    N = gas_number_density(pressure_torr, temperature_k)
    vals = tbl.evaluate_si(np.array([en], dtype=np.float64), N, pressure_torr=pressure_torr)

    ve_cms = float(vals["ve"][0]) / CM_TO_M
    te_ns = (gap_d_cm / ve_cms) * 1.0e9

    from shared.lxcat import GAS_TABLE_PROVENANCE
    prov = GAS_TABLE_PROVENANCE.get(tbl.name)
    default_rxn_mode = (
        "standard_drift"
        if (prov is not None and prov.transport_definition == "bulk")
        else "flux_coupled_2007"
    )

    return SimulationConfig(
        mesh=MeshConfig(gap_d_cm=gap_d_cm, r_max_cm=5.0, r_elec_cm=4.0, nr=48, nz=256, beta_stretch=2.5),
        laser=LaserCathodeConfig(
            beam_diameter_1e2_mm=4.0,
            pulse_type="uv_laser_eq7",
            fwhm_ns=5.0,
            n0_electrons=1.0e6,
            epsilon_0_ev=0.30,
            back_diffusion_model="thomson_loeb",
            surface_reflection_rc=0.15,
            secondary_emission_gamma_i=0.0,
        ),
        swarm=SwarmConfig(
            gas_name=tbl.name,
            pressure_torr=pressure_torr,
            temperature_k=temperature_k,
            en_td=en,
            alpha_cm1=float(vals["alpha"][0]) * CM_TO_M,
            eta_cm1=float(vals["eta"][0]) * CM_TO_M,
            delta_cm1=float(vals["delta"][0]) * CM_TO_M if "delta" in vals else 0.0,
            sigma_cm1=float(vals["sigma"][0]) * CM_TO_M if "sigma" in vals else 0.0,
            ve_cms=ve_cms,
            vnu_cms=float(vals["vnu"][0]) / CM_TO_M,
            vns_cms=float(vals["vns"][0]) / CM_TO_M,
            vp_cms=float(vals["vp"][0]) / CM_TO_M,
            DL_e_cm2s=float(vals["DL_e"][0]) / CM2_TO_M2,
            DT_e_cm2s=float(vals["DT_e"][0]) / CM2_TO_M2,
            DL_nu_cm2s=0.0,
            DT_nu_cm2s=0.0,
            DL_ns_cm2s=0.0,
            DT_ns_cm2s=0.0,
            DL_p_cm2s=0.0,
            DT_p_cm2s=0.0,
            reaction_mode=default_rxn_mode,
            coefficients_from_table=tbl.name,
        ),
        circuit=CircuitConfig(r_load_ohm=50.0, c_stray_pf=15.0),
        space_charge=SpaceChargeConfig(enabled=False, swarm_scaling_mode="field_dependent_table"),
        numerics=NumericsConfig(t_end_ns=round(1.6 * te_ns, 1), cfl=0.40),
        label=f"ICF-UNAM 3.0 cm Chamber ({tbl.name}, {pressure_torr} Torr, {en} Td)",
    )


def get_deurquijo_2007_presets(nr: int = 16, nz: int = 400) -> Dict[str, SimulationConfig]:
    """
    Exact reproduction presets for Figures 1–9 of:
      J. de Urquijo et al., IEEE Trans. Plasma Sci., 35(5), 1204–1209 (2007).
    All parameters match the published figure captions verbatim (d = 2.0 cm, ideal 100% escape).
    """
    base_mesh = lambda n_z=nz: MeshConfig(
        gap_d_cm=2.0, r_max_cm=5.0, r_elec_cm=4.0, nr=nr, nz=n_z, beta_stretch=2.0
    )
    ideal_laser = lambda ptype="dirac_delta", fwhm=5.0: LaserCathodeConfig(
        beam_diameter_1e2_mm=4.0,
        pulse_type=ptype,
        fwhm_ns=fwhm,
        n0_electrons=1.0e6,
        epsilon_0_ev=0.30,
        back_diffusion_model="ideal",
        surface_reflection_rc=0.0,
        secondary_emission_gamma_i=0.0,
        enable_robin_sink=False,
    )

    presets: Dict[str, SimulationConfig] = {}

    # Fig. 1(a): Dirac-delta electron avalanche
    presets["deUrquijo2007_Fig1a_Dirac"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.8, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=210.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 1(a) — SF6 Electron Avalanche (Dirac-delta)",
    )

    # Fig. 1(b): 5 ns FWHM UV laser pulse
    presets["deUrquijo2007_Fig1b_5ns"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("uv_laser_eq7", fwhm=5.0),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.8, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=210.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 1(b) — SF6 Electron Avalanche (5 ns UV laser)",
    )

    # Fig. 1(c): 15 ns FWHM UV laser pulse
    presets["deUrquijo2007_Fig1c_15ns"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("uv_laser_eq7", fwhm=15.0),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.8, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=220.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 1(c) — SF6 Electron Avalanche (15 ns UV laser)",
    )

    # Fig. 2: Electron longitudinal diffusion (Dirac-delta, DL = 1e4 cm^2/s, eta = 7.0 cm^-1)
    presets["deUrquijo2007_Fig2_Diff"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.0, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=1.0e4, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=210.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 2 — SF6 Electron Diffusion (DL=1e4 cm^2/s)",
    )

    # Fig. 3: 5 ns UV laser + diffusion sweep (DL = 0, 2e3, 5e4 cm^2/s)
    presets["deUrquijo2007_Fig3_LaserDiff_DL0"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("uv_laser_eq7", fwhm=5.0),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.0, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=220.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 3 — SF6 5 ns Laser + DL=0 cm^2/s",
    )

    presets["deUrquijo2007_Fig3_LaserDiff_DL2e3"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("uv_laser_eq7", fwhm=5.0),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.0, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=2.0e3, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=220.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 3 — SF6 5 ns Laser + DL=2e3 cm^2/s",
    )

    presets["deUrquijo2007_Fig3_LaserDiff"] = SimulationConfig(
        mesh=base_mesh(),
        laser=ideal_laser("uv_laser_eq7", fwhm=5.0),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=8.6, eta_cm1=7.0, delta_cm1=0.0, sigma_cm1=2.816,
            ve_cms=1.25e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=5.0e4, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=220.0, cfl=0.40, output_samples=500),
        label="de Urquijo 2007 Fig. 3 — SF6 5 ns Laser + DL=5e4 cm^2/s",
    )

    # Fig. 4: Ionic transient (positive + negative ion drift, no diffusion, Tp = 20 us)
    presets["deUrquijo2007_Fig4_IonDrift"] = SimulationConfig(
        mesh=base_mesh(n_z=200),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=778.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=3.0, eta_cm1=1.0, delta_cm1=0.0, sigma_cm1=0.0,
            ve_cms=2.0e7, vnu_cms=1.4e5, vns_cms=1.4e5, vp_cms=1.0e5,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, DL_p_cm2s=0.0, DL_nu_cm2s=0.0,
            reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=24000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 4 — SF6 Ionic Drift (alpha=3, eta=1, Nz=200)",
    )

    # Fig. 5: Ionic transient with longitudinal ion diffusion (DL_p = 3.8e3 cm^2/s, p = 0.383 Torr)
    # Re-audit R6: nz=750 is the minimum mesh giving <0.5% RMS from t=0 for both anode BCs
    # (nz=250: 1.38%, nz=500: 0.68%/0.71%, nz=750: 0.45%/0.49%, nz=1000: 0.33%/0.37%).
    presets["deUrquijo2007_Fig5_IonDiff"] = SimulationConfig(
        mesh=base_mesh(n_z=750),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=0.383, temperature_k=293.15, en_td=370.0,
            alpha_cm1=3.27, eta_cm1=0.0, delta_cm1=0.0, sigma_cm1=0.0,
            ve_cms=2.0e7, vnu_cms=1.4e5, vns_cms=1.4e5, vp_cms=1.97e5,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, DL_p_cm2s=3.8e3, DT_p_cm2s=0.0,
            reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=15000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 5 — SF6 Positive-Ion Diffusion (DL_p=3.8e3 cm^2/s)",
    )

    # Fig. 6: Equal alpha = eta = 5.1 cm^-1, vn = vp = 6.3e4 cm/s, no detachment
    presets["deUrquijo2007_Fig6_EqualAlphaEta"] = SimulationConfig(
        mesh=base_mesh(n_z=250),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=50.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=5.1, eta_cm1=5.1, delta_cm1=0.0, sigma_cm1=0.0,
            ve_cms=2.2e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=35000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 6 — SF6 Equal alpha=eta=5.1 (No Detachment)",
    )

    # Fig. 7: Detachment + Stabilization (alpha=eta=5.1, delta=sigma=0.5 cm^-1, p=5 Torr)
    presets["deUrquijo2007_Fig7_DetachStab"] = SimulationConfig(
        mesh=base_mesh(n_z=200),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=5.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=5.1, eta_cm1=5.1, delta_cm1=0.5, sigma_cm1=0.5,
            ve_cms=2.2e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=50000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 7 — SF6 Detachment + Stabilization (delta=sigma=0.5)",
    )

    # Fig. 8: High pressure strong ionization/attachment with detachment, sigma=0
    presets["deUrquijo2007_Fig8_StrongDetach"] = SimulationConfig(
        mesh=base_mesh(n_z=200),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=50.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=51.0, eta_cm1=51.0, delta_cm1=0.5, sigma_cm1=0.0,
            ve_cms=2.2e7, vnu_cms=6.3e4, vns_cms=6.3e4, vp_cms=6.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=55000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 8 — SF6 High-p Detachment (alpha=eta=51, delta=0.5)",
    )

    # Fig. 9(a): Strong detachment electron transient (alpha=4.80, eta=3.96, delta=40 cm^-1)
    presets["deUrquijo2007_Fig9a_ElectronDetach"] = SimulationConfig(
        mesh=base_mesh(n_z=250),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=400.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=4.80, eta_cm1=3.96, delta_cm1=40.0, sigma_cm1=0.0,
            ve_cms=1.25e7, vnu_cms=5.3e4, vns_cms=5.3e4, vp_cms=5.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=250.0, cfl=0.40, output_samples=500, use_multirate=False),
        label="de Urquijo 2007 Fig. 9(a) — SF6 Strong Detachment (Electron Scale, delta=40)",
    )

    # Fig. 9(b): Strong detachment ionic transient extended scale
    presets["deUrquijo2007_Fig9b_IonicDetach"] = SimulationConfig(
        mesh=base_mesh(n_z=200),
        laser=ideal_laser("dirac_delta"),
        swarm=SwarmConfig(
            gas_name="SF6", pressure_torr=400.0, temperature_k=293.15, en_td=361.0,
            alpha_cm1=4.80, eta_cm1=3.96, delta_cm1=40.0, sigma_cm1=0.0,
            ve_cms=1.25e7, vnu_cms=5.3e4, vns_cms=5.3e4, vp_cms=5.3e4,
            DL_e_cm2s=0.0, DT_e_cm2s=0.0, reaction_mode="flux_coupled_2007",
        ),
        numerics=NumericsConfig(t_end_ns=55000.0, cfl=0.40, output_samples=600, use_multirate=True),
        label="de Urquijo 2007 Fig. 9(b) — SF6 Strong Detachment (Ionic Scale, delta=40)",
    )

    return presets


def list_all_preset_names() -> List[str]:
    return [
        "ICF-UNAM 3.0cm SF6 (50 Torr, 361 Td)",
        "ICF-UNAM 3.0cm N2 (20 Torr, 150 Td)",
        "ICF-UNAM 3.0cm CO2 (30 Torr, 160 Td)",
        "ICF-UNAM 3.0cm Ar (10 Torr, 80 Td)",
        *get_deurquijo_2007_presets().keys(),
    ]


def load_preset_by_name(
    name: str,
    nr: int | None = None,
    nz: int | None = None,
) -> SimulationConfig:
    if name.startswith("ICF-UNAM 3.0cm SF6"):
        cfg = make_gas_default_config("SF6", pressure_torr=50.0, en_td=361.0, gap_d_cm=3.0)
    elif name.startswith("ICF-UNAM 3.0cm N2"):
        cfg = make_gas_default_config("N2", pressure_torr=20.0, en_td=150.0, gap_d_cm=3.0)
    elif name.startswith("ICF-UNAM 3.0cm CO2"):
        cfg = make_gas_default_config("CO2", pressure_torr=30.0, en_td=160.0, gap_d_cm=3.0)
    elif name.startswith("ICF-UNAM 3.0cm Ar"):
        cfg = make_gas_default_config("Ar", pressure_torr=10.0, en_td=80.0, gap_d_cm=3.0)
    else:
        presets = get_deurquijo_2007_presets()
        if name not in presets:
            raise KeyError(f"Preset '{name}' not found.")
        cfg = presets[name]

    if nr is not None:
        cfg.mesh.nr = int(nr)
    if nz is not None:
        cfg.mesh.nz = int(nz)
    return cfg
