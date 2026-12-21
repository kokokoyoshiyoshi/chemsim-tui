"""Pure-component thermophysical property correlation evaluators (data-free)."""

from __future__ import annotations

import math
from typing import Any

from chemsim.core.components import COMPONENT_DATABANK, Component, get_component
from chemsim.core.units import T_REF


def psat(comp: Component | str, T: float) -> float:
    """Compute pure-component vapor pressure [Pa] at temperature T [K]."""
    c = get_component(comp) if isinstance(comp, str) else comp
    if c.psat_model == "none" or not c.volatile:
        return 0.0
    T_safe = max(200.0, min(T, 700.0))
    if c.psat_model == "dippr101":
        A, B, C, D = (list(c.psat_params) + [0.0, 0.0, 0.0, 0.0])[:4]
        val = A + B / T_safe + C * math.log(T_safe) + D * T_safe * T_safe
        return math.exp(min(val, 40.0))
    if c.psat_model == "antoine":
        A, B, C = (list(c.psat_params) + [0.0, 0.0, 0.0])[:3]
        denom = max(1.0, T_safe + C)
        return math.exp(min(A + B / denom, 40.0))
    raise ValueError(f"Unsupported psat_model: {c.psat_model}")


def cp_ig(comp: Component | str, T: float) -> float:
    """Ideal-gas molar heat capacity [J/(mol*K)] at T [K]."""
    c = get_component(comp) if isinstance(comp, str) else comp
    a, b, c2, d = c.cp_ig_coeffs
    return a + b * T + c2 * T * T + d * T * T * T


def h_ig(comp: Component | str, T: float) -> float:
    """Ideal-gas molar enthalpy [J/mol] relative to pure ideal gas at T_REF=298.15 K."""
    c = get_component(comp) if isinstance(comp, str) else comp
    a, b, c2, d = c.cp_ig_coeffs
    return (
        a * (T - T_REF)
        + 0.5 * b * (T * T - T_REF * T_REF)
        + (c2 / 3.0) * (T**3 - T_REF**3)
        + 0.25 * d * (T**4 - T_REF**4)
    )


def cp_liq_pure(comp: Component | str, T: float) -> float:
    """Pure liquid molar heat capacity [J/(mol*K)] at T [K]."""
    c = get_component(comp) if isinstance(comp, str) else comp
    a, b = c.cp_liq_coeffs
    return a + b * (T - T_REF)


def h_liq_pure(comp: Component | str, T: float) -> float:
    """Pure liquid molar enthalpy [J/mol] relative to ideal gas at T_REF=298.15 K."""
    c = get_component(comp) if isinstance(comp, str) else comp
    a, b = c.cp_liq_coeffs
    dt = T - T_REF
    sensible = a * dt + 0.5 * b * dt * dt
    return -c.dh_vap_ref + sensible


def henry_inert(comp: Component | str, T: float) -> float:
    """Mole-fraction Henry's law constant [Pa] for inert gas in aqueous solution."""
    c = get_component(comp) if isinstance(comp, str) else comp
    if c.henry_inert_params is None:
        return 1.0e12
    H_298, E_T = c.henry_inert_params
    T_safe = max(250.0, min(T, 650.0))
    return H_298 * math.exp(E_T * (1.0 / T_REF - 1.0 / T_safe))


def pure_liquid_density(comp: Component | str, T: float) -> float:
    """Pure liquid mass density [kg/m^3] evaluated from component parameters."""
    c = get_component(comp) if isinstance(comp, str) else comp
    if c.density_model == "kell":
        if len(c.density_params) < 4:
            raise ValueError(f"Component '{c.name}' uses 'kell' model requiring 4 density_params.")
        t0, c1, c2, c3 = c.density_params[:4]
        t_c = max(0.0, min(T - 273.15, 220.0))
        return 1000.0 * (1.0 - ((t_c - t0) ** 2 * (t_c + c1)) / (c2 * (t_c + c3)))
    if c.density_model == "linear":
        rho_ref, d_rho_dt = c.density_params[:2]
        return max(300.0, rho_ref + d_rho_dt * (T - T_REF))
    v_m = c.density_params[0]
    return c.mw / max(v_m, 1.0e-7)


def pure_liquid_molar_volume(comp: Component | str, T: float) -> float:
    """Pure or apparent liquid molar volume [m^3/mol] at T [K]."""
    c = get_component(comp) if isinstance(comp, str) else comp
    if c.density_model == "molar_vol":
        return float(c.density_params[0])
    rho = pure_liquid_density(c, T)
    return c.mw / max(rho, 100.0)


def liquid_density(
    T: float,
    n_liq: dict[str, float],
    co2_loading: float = 0.0,
    density_corr_params: dict[str, Any] | None = None,
) -> float:
    """Mixture liquid mass density [kg/m^3] with optional CO2-loading correlation.

    When ``density_corr_params`` contains a loaded-density correlation (e.g.
    ``rho_model == "loaded_poly"`` or ``rho_loading_coeff``), the CO2-loading
    effect on aqueous amine density is applied; otherwise falls back to the
    ideal-volume mixing rule.
    """
    p = density_corr_params or {}
    alpha = max(0.0, min(1.5, float(co2_loading)))
    T_safe = max(250.0, min(T, 550.0))

    if p.get("rho_model") == "loaded_poly" and "rho_ref_kg_m3" in p:
        dT = T_safe - T_REF
        rho_val = (
            float(p["rho_ref_kg_m3"])
            + float(p.get("rho_dT", -0.65)) * dT
            + float(p.get("rho_dT2", 0.0)) * dT * dT
            + float(p.get("rho_dalpha", 0.0)) * alpha
            + float(p.get("rho_dalpha2", 0.0)) * alpha * alpha
            + float(p.get("rho_dT_dalpha", 0.0)) * dT * alpha
        )
        return float(max(400.0, min(1800.0, rho_val)))

    total_mass = 0.0
    total_vol = 0.0
    for name, n_dot in n_liq.items():
        if n_dot <= 0.0:
            continue
        c = get_component(name)
        total_mass += n_dot * c.mw
        total_vol += n_dot * pure_liquid_molar_volume(c, T_safe)
    if total_vol <= 1.0e-18 or total_mass <= 1.0e-18:
        rho_ideal = pure_liquid_density("H2O", T_safe) if "H2O" in COMPONENT_DATABANK else 1000.0
    else:
        rho_ideal = total_mass / total_vol

    if alpha > 0.0 and ("rho_loading_coeff" in p or "rho_loading_coeff2" in p):
        c1 = float(p.get("rho_loading_coeff", 0.0))
        c2 = float(p.get("rho_loading_coeff2", 0.0))
        factor = max(0.5, min(1.8, 1.0 + c1 * alpha + c2 * alpha * alpha))
        return float(max(400.0, min(1800.0, rho_ideal * factor)))

    return float(rho_ideal)
