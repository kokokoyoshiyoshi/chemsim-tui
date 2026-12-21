"""Transport properties and reaction kinetics helpers for rate-based columns (data-free core)."""

from __future__ import annotations

import math
from typing import Any

from chemsim.core.components import AmineKinetics, get_component
from chemsim.core.units import P_REF, R_GAS, T_REF


def liquid_viscosity(
    T: float,
    wt_frac: float,
    co2_loading: float,
    params: dict[str, Any] | None = None,
) -> float:
    """Estimate aqueous solvent viscosity [Pa*s] from injected transport parameters."""
    p = params or {}
    T_safe = max(250.0, min(T, 550.0))
    mu_ref = float(p.get("mu_ref_Pa_s", 1.0e-3))
    mu_B = float(p.get("mu_B_K", 1800.0))
    c_wt = float(p.get("mu_wt_coeff", 2.5))
    c_alpha = float(p.get("mu_loading_coeff", 0.3))
    c_alpha2 = float(p.get("mu_loading_coeff2", 0.0))
    c_Ta = float(p.get("mu_T_loading_coeff", 0.0))
    wt = max(0.0, min(1.0, float(wt_frac)))
    alpha = max(0.0, min(1.5, float(co2_loading)))
    inv_dT = 1.0 / T_safe - 1.0 / T_REF
    exponent = (
        mu_B * inv_dT
        + c_wt * wt
        + c_alpha * alpha
        + c_alpha2 * alpha * alpha
        + c_Ta * inv_dT * alpha
    )
    return float(max(1.0e-4, min(0.2, mu_ref * math.exp(max(-6.0, min(6.0, exponent))))))


def liquid_surface_tension(
    T: float,
    wt_frac: float,
    params: dict[str, Any] | None = None,
) -> float:
    """Estimate aqueous solvent surface tension [N/m]."""
    p = params or {}
    T_safe = max(250.0, min(T, 550.0))
    sigma_ref = float(p.get("sigma_ref_N_m", 0.070))
    d_sigma_dT = float(p.get("sigma_dT", -1.5e-4))
    c_wt = float(p.get("sigma_wt_coeff", -0.025))
    wt = max(0.0, min(1.0, float(wt_frac)))
    return float(max(0.015, min(0.10, sigma_ref + d_sigma_dT * (T_safe - T_REF) + c_wt * wt)))


def gas_density(T: float, P: float, v_dict: dict[str, float]) -> float:
    """Compute ideal gas mixture density [kg/m^3]."""
    T_safe = max(200.0, min(T, 800.0))
    P_safe = max(1000.0, P)
    tot_n = sum(max(0.0, val) for val in v_dict.values())
    if tot_n <= 1.0e-18:
        mw_avg = 0.029
    else:
        mw_avg = sum(
            max(0.0, val) * get_component(name).mw for name, val in v_dict.items()
        ) / tot_n
    return float(max(0.05, P_safe * mw_avg / (R_GAS * T_safe)))


def gas_viscosity(T: float, params: dict[str, Any] | None = None) -> float:
    """Estimate gas mixture viscosity [Pa*s]."""
    p = params or {}
    T_safe = max(200.0, min(T, 800.0))
    mu_g_ref = float(p.get("mu_gas_ref_Pa_s", 1.8e-5))
    return float(max(5.0e-6, mu_g_ref * (T_safe / T_REF) ** 0.7))


def gas_diffusivity(T: float, P: float, params: dict[str, Any] | None = None) -> float:
    """Estimate gas-phase CO2 binary diffusivity [m^2/s] using Chapman-Enskog T/P scaling."""
    p = params or {}
    T_safe = max(200.0, min(T, 800.0))
    P_safe = max(1000.0, P)
    d_g_ref = float(p.get("D_gas_ref_m2_s", 1.5e-5))
    return float(max(1.0e-7, d_g_ref * ((T_safe / T_REF) ** 1.75) * (P_REF / P_safe)))


def liquid_co2_diffusivity(
    T: float, mu_L: float, params: dict[str, Any] | None = None
) -> float:
    """Estimate dissolved CO2 liquid diffusivity [m^2/s] via modified Stokes-Einstein."""
    p = params or {}
    T_safe = max(250.0, min(T, 550.0))
    d_l_ref = float(p.get("D_co2_ref_m2_s", 1.8e-9))
    mu_ref = float(p.get("mu_ref_Pa_s", 1.0e-3))
    return float(
        max(5.0e-11, d_l_ref * (T_safe / T_REF) * ((mu_ref / max(mu_L, 1.0e-4)) ** 0.8))
    )


def amine_rate_constant(kinetics: AmineKinetics, T: float) -> float:
    """Evaluate Arrhenius second-order rate constant k2(T) [m^3/(mol*s)]."""
    T_safe = max(250.0, min(T, 550.0))
    exponent = -(kinetics.ea_J_mol / R_GAS) * (1.0 / T_safe - 1.0 / max(kinetics.T_ref_K, 200.0))
    return float(kinetics.k2_ref * math.exp(max(-30.0, min(30.0, exponent))))
