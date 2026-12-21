"""Two-film rate-based mass transfer & packing/tray hydraulics for ChemSim columns."""

from __future__ import annotations

import math
from typing import Any

from chemsim.core.components import get_component
from chemsim.core.units import G_ACCEL, R_GAS
from chemsim.thermo.base import PropertyPackage, SpeciationResult
from chemsim.thermo.transport import (
    amine_rate_constant,
    gas_density,
    gas_diffusivity,
    gas_viscosity,
    liquid_co2_diffusivity,
    liquid_surface_tension,
    liquid_viscosity,
)
from chemsim.units.internals import (
    PackingSpec,
    StageModel,
    TraySpec,
    get_packing,
    get_tray,
    packing_from_dict,
    tray_from_dict,
)


def decoursey_enhancement(ha: float, e_inf: float) -> float:
    """DeCoursey (1974) closed-form enhancement factor E(Ha, E_inf) for reversible reactions."""
    e_inf_safe = max(1.05, float(e_inf))
    ha_safe = max(0.0, float(ha))
    if ha_safe <= 1.0e-4:
        return 1.0
    ratio = (ha_safe * ha_safe) / (2.0 * (e_inf_safe - 1.0))
    return float(
        min(
            e_inf_safe,
            max(1.0, -ratio + math.sqrt(ratio * ratio + (2.0 * e_inf_safe * ratio) + 1.0)),
        )
    )


def _stream_mass_flow(flows: dict[str, float]) -> float:
    return sum(max(0.0, val) * get_component(c).mw for c, val in flows.items())


def _compute_enhancement_co2(
    T: float,
    P: float,
    y_co2: float,
    spec: SpeciationResult,
    thermo: PropertyPackage,
    k_L: float,
    D_L: float,
    transport_params: dict[str, Any],
) -> tuple[float, float, float]:
    """Compute Hatta number, E_inf, and enhancement factor E for CO2 reactive absorption."""
    k1 = 0.0
    free_amine_equiv = 0.0
    for amine in thermo.system.amines:
        c_free_M = max(0.0, spec.concentrations.get(amine.component_name, 0.0))
        # Diamines (e.g. PZ) retain a second reactive amine site on monocarbamate
        if amine.is_diamine:
            c_mono_carb_M = max(0.0, spec.concentrations.get(f"{amine.component_name}COO-", 0.0))
            c_free_m3 = 1000.0 * (2.0 * c_free_M + c_mono_carb_M)
        else:
            c_free_m3 = 1000.0 * c_free_M  # mol / m^3
        nu = 2.0 if amine.forms_carbamate else 1.0
        free_amine_equiv += c_free_m3 / nu
        if amine.kinetics is not None and c_free_m3 > 1.0e-9:
            k2 = amine_rate_constant(amine.kinetics, T)
            k1 += k2 * (c_free_m3 ** amine.kinetics.reaction_order_amine)

    # Hydroxide and carbonate alkali contribution (for strong-electrolyte solvents like NaOH / K2CO3)
    c_oh_m3 = 1000.0 * max(0.0, spec.concentrations.get("OH-", 0.0))
    if c_oh_m3 > 1.0e-9:
        k1 += 8.0 * c_oh_m3 * 1.0e-3
    c_co3_m3 = 1000.0 * max(0.0, spec.concentrations.get("CO3^2-", 0.0))
    alkali_equiv = free_amine_equiv + c_oh_m3 + c_co3_m3

    ha = math.sqrt(max(0.0, k1 * D_L)) / max(k_L, 1.0e-7)

    equilibria = getattr(thermo, "equilibria", None)
    H_co2 = equilibria.H_CO2.eval(T) if equilibria is not None else 3.0e6
    p_co2_i = max(1.0, float(y_co2) * P)
    c_co2_int = max(1.0e-4, 1000.0 * p_co2_i / max(H_co2, 1.0e3))
    d_ratio = float(transport_params.get("D_amine_ratio", 0.55))
    e_inf = max(1.5, min(50000.0, 1.0 + d_ratio * alkali_equiv / c_co2_int))
    enh = decoursey_enhancement(ha, e_inf)
    return float(ha), float(e_inf), float(enh)


def _sherwood_flood_capacity(f_lg: float) -> float:
    """SI Eckert/Sherwood flooding capacity Y_flood = (u_G^2 * Fp * rho_G)/(rho_L * g) * (mu_L/1e-3)^0.1."""
    x = max(0.01, min(3.0, f_lg))
    log_y = -0.45 - 1.35 * (x**0.45)
    return float(max(0.005, min(0.35, 10.0**log_y)))


def compute_packing_stage_transfer(
    packing: PackingSpec,
    diameter_m: float,
    stage_height_m: float,
    l_dict: dict[str, float],
    v_dict: dict[str, float],
    T: float,
    P: float,
    spec: SpeciationResult,
    thermo: PropertyPackage,
    foaming_factor: float = 1.0,
) -> dict[str, Any]:
    """Evaluate packing hydraulics (flooding, dP, holdup) and two-film E_MV on one stage."""
    t_params = (thermo.system.enrtl_params or {}).get("transport_params", {})
    wt_frac = 0.30
    am_mass = sum(
        max(0.0, l_dict.get(a.component_name, 0.0)) * get_component(a.component_name).mw
        for a in thermo.system.amines
    )
    w_mass = max(0.0, l_dict.get("H2O", 0.0)) * get_component("H2O").mw
    if am_mass + w_mass > 1.0e-12:
        wt_frac = am_mass / (am_mass + w_mass)
    alpha = spec.co2_loading if spec.co2_loading is not None else 0.0

    rho_L = max(200.0, float(spec.liquid_density))
    mu_L = liquid_viscosity(T, wt_frac, alpha, t_params)
    sigma_L = liquid_surface_tension(T, wt_frac, t_params)

    rho_G = gas_density(T, P, v_dict)
    mu_G = gas_viscosity(T, t_params)
    D_G = gas_diffusivity(T, P, t_params)
    D_L = liquid_co2_diffusivity(T, mu_L, t_params)

    A_c = math.pi * (max(0.05, diameter_m) ** 2) / 4.0
    G_m = max(1.0e-6, _stream_mass_flow(v_dict))
    L_m = max(1.0e-6, _stream_mass_flow(l_dict))
    u_G = G_m / (rho_G * A_c)
    u_L = L_m / (rho_L * A_c)

    # Flooding velocity via generalized Sherwood-Eckert correlation
    f_lg = (L_m / G_m) * math.sqrt(rho_G / rho_L)
    y_flood = _sherwood_flood_capacity(f_lg)
    visc_corr = (mu_L / 1.0e-3) ** 0.1
    sf = max(0.30, min(1.0, float(foaming_factor)))
    u_G_flood = sf * math.sqrt(
        max(1.0e-4, y_flood * rho_L * G_ACCEL / (max(packing.packing_factor, 5.0) * rho_G * visc_corr))
    )
    flood_frac = max(0.01, min(1.5, u_G / max(u_G_flood, 1.0e-4)))
    flooding_pct = 100.0 * flood_frac
    flood_gas_flow_kg_s = float(u_G_flood * rho_G * A_c)
    design_max_gas_flow_kg_s = float(0.80 * flood_gas_flow_kg_s)

    a_p = max(20.0, packing.specific_area)
    eps = max(0.30, min(0.995, packing.void_fraction))
    d_ch = max(0.004, packing.channel_side)

    if packing.packing_type == "structured":
        theta = math.radians(max(15.0, min(80.0, packing.corrugation_angle_deg)))
        sin_t = math.sin(theta)
        u_Le = u_L / (eps * sin_t)
        u_Ge = u_G / (eps * sin_t)

        # Effective interfacial area a_e (Rocha-Bravo-Fair 1992)
        we_l = (rho_L * u_L * u_L * d_ch) / max(sigma_L, 1.0e-3)
        fr_l = (u_L * u_L * a_p) / G_ACCEL
        re_l = max(0.5, (rho_L * u_L) / max(mu_L * a_p, 1.0e-6))
        a_ratio = min(
            1.0,
            max(0.25, packing.c_e * 1.45 * ((we_l * fr_l) ** 0.08) * (re_l**0.12)),
        )
        a_e = a_p * a_ratio

        # Liquid film thickness & holdup (Rocha-Bravo-Fair gravity-film: h_L = a_e * delta_L)
        delta_L = ((3.0 * mu_L * u_Le) / (rho_L * G_ACCEL * sin_t)) ** (1.0 / 3.0)
        holdup = min(eps * 0.45, max(0.005, a_e * delta_L))

        # Mass transfer coefficients (Bravo-Rocha-Fair)
        re_g_eff = max(10.0, rho_G * (u_Ge + u_Le) * d_ch / max(mu_G, 1.0e-7))
        sc_g = max(0.2, mu_G / max(rho_G * D_G, 1.0e-9))
        sh_g = packing.c_v * (re_g_eff**0.8) * (sc_g ** (1.0 / 3.0))
        k_G = max(1.0e-4, sh_g * D_G / d_ch)
        k_L = max(1.0e-5, packing.c_l * 2.0 * math.sqrt((D_L * max(u_Le, 1.0e-4)) / (math.pi * d_ch)))

        # Dry + wet pressure drop [Pa/m]
        dp_dry = packing.c_h * (a_p / (eps**4.65)) * 0.5 * rho_G * (u_G * u_G) / max(sin_t, 0.2)
    else:
        # Random packing: Onda (1968) wetted area & k_L / k_G + Billet-Schultes holdup
        d_h = 4.0 * eps / a_p
        re_l = max(0.5, (rho_L * u_L) / max(a_p * mu_L, 1.0e-6))
        we_l = (rho_L * u_L * u_L) / max(a_p * sigma_L, 1.0e-4)
        fr_l = (u_L * u_L * a_p) / G_ACCEL
        sigma_crit = 0.075
        onda_exp = (
            -1.45
            * ((sigma_crit / max(sigma_L, 1.0e-3)) ** 0.75)
            * (re_l**0.1)
            * (fr_l**-0.05)
            * (we_l**0.2)
        )
        a_ratio = min(0.95, max(0.25, packing.c_e * (1.0 - math.exp(onda_exp))))
        a_e = a_p * a_ratio
        holdup = min(eps * 0.45, max(0.01, (12.0 * fr_l / max(re_l, 1.0)) ** (1.0 / 3.0) * a_p * d_h))

        re_g = max(10.0, (rho_G * u_G) / max(a_p * mu_G, 1.0e-7))
        sc_g = max(0.2, mu_G / max(rho_G * D_G, 1.0e-9))
        # Onda (1968) gas-film and liquid-film correlations
        k_g_scale = packing.c_v if packing.c_v >= 0.2 else 1.0
        k_G = max(
            1.0e-4,
            k_g_scale * 5.23 * (a_p * D_G) * (re_g**0.7) * (sc_g ** (1.0 / 3.0)) * ((a_p * d_ch) ** -2.0),
        )
        re_w = max(0.5, (rho_L * u_L) / max(a_e * mu_L, 1.0e-6))
        sc_l = max(1.0, mu_L / max(rho_L * D_L, 1.0e-9))
        k_L = max(
            1.0e-5,
            packing.c_l
            * 0.0051
            * ((mu_L * G_ACCEL / max(rho_L, 1.0)) ** (1.0 / 3.0))
            * (re_w ** (2.0 / 3.0))
            * (sc_l**-0.5)
            * ((a_p * d_ch) ** 0.4),
        )

        dp_dry = packing.c_h * (a_p / (eps**3)) * 0.5 * rho_G * (u_G * u_G)

    # Wet pressure drop correlation escalating cleanly near flooding
    dp_per_m = dp_dry * math.exp(min(4.0, 2.2 * flood_frac + 1.5 * holdup))
    dP_stage_Pa = float(dp_per_m * stage_height_m)

    V_tot = max(1.0e-12, sum(max(0.0, val) for val in v_dict.values()))
    y_co2 = max(0.0, v_dict.get("CO2", 0.0)) / V_tot

    ha, e_inf, enh_co2 = _compute_enhancement_co2(
        T, P, y_co2, spec, thermo, k_L, D_L, t_params
    )

    equilibria = getattr(thermo, "equilibria", None)
    H_co2 = equilibria.H_CO2.eval(T) if equilibria is not None else 3.0e6
    m_phys_co2 = H_co2 / (1000.0 * R_GAS * T)

    K_OG_co2 = 1.0 / ((1.0 / k_G) + m_phys_co2 / max(enh_co2 * k_L, 1.0e-9))
    N_OG_co2 = (K_OG_co2 * a_e * stage_height_m) / max(u_G, 1.0e-3)
    emv_co2 = max(0.02, min(0.995, 1.0 - math.exp(-max(0.0, N_OG_co2))))

    ag_map = equilibria.get_acid_gas_map() if equilibria is not None else {}
    active_acid_gases = set(thermo.system.acid_gases)
    c_base_strong_m3 = 1000.0 * (
        sum(max(0.0, spec.concentrations.get(a.component_name, 0.0)) for a in thermo.system.amines)
        + max(0.0, spec.concentrations.get("OH-", 0.0))
        + 2.0 * max(0.0, spec.concentrations.get("CO3^2-", 0.0))
    )
    c_hco3_m3 = 1000.0 * max(0.0, spec.concentrations.get("HCO3-", 0.0))
    k_co2_1 = equilibria.K_CO2_1.eval(T) if equilibria is not None else 4.5e-7
    d_ratio = float(t_params.get("D_amine_ratio", 0.55))

    eff_map: dict[str, float] = {}
    for cname in thermo.system.components:
        comp = get_component(cname)
        if not comp.volatile:
            eff_map[cname] = 1.0
        elif cname == "CO2":
            eff_map[cname] = float(emv_co2)
        elif cname in ag_map and cname in active_acid_gases:
            ag_eq = ag_map[cname]
            H_ag = ag_eq.H.eval(T)
            m_ag = H_ag / (1000.0 * R_GAS * T)
            y_ag = max(0.0, v_dict.get(cname, 0.0)) / V_tot
            c_ag_int = max(1.0e-5, 1000.0 * max(0.5, y_ag * P) / max(H_ag, 1.0e2))
            base_m3 = c_base_strong_m3 + (c_hco3_m3 if ag_eq.K_a1.eval(T) > k_co2_1 else 0.0)
            e_inf_ag = max(e_inf, min(50000.0, 1.0 + d_ratio * base_m3 / c_ag_int))
            # Instantaneous proton-transfer reaction with amine/alkali gives high E_ag
            K_OG_ag = 1.0 / ((1.0 / k_G) + m_ag / max(e_inf_ag * 0.5 * k_L, 1.0e-9))
            n_ag = (K_OG_ag * a_e * stage_height_m) / max(u_G, 1.0e-3)
            eff_map[cname] = max(0.05, min(0.995, 1.0 - math.exp(-max(0.0, n_ag))))
        else:
            # Gas-film controlled volatile solvent / amine
            n_other = (k_G * a_e * stage_height_m) / max(u_G, 1.0e-3)
            eff_map[cname] = max(0.10, min(0.995, 1.0 - math.exp(-max(0.0, n_other))))

    hetp_eq = (
        stage_height_m * (-math.log(max(1.0e-3, 1.0 - emv_co2))) ** -1
        if emv_co2 > 0.05
        else stage_height_m * 15.0
    )
    return {
        "murphree_eff": eff_map,
        "dP_stage_Pa": dP_stage_Pa,
        "dP_Pa_m": float(dp_per_m),
        "flooding_pct": float(flooding_pct),
        "holdup": float(holdup),
        "Ha": float(ha),
        "E_inf": float(e_inf),
        "E_enhancement": float(enh_co2),
        "k_G_m_s": float(k_G),
        "k_L_m_s": float(k_L),
        "mu_L_Pa_s": float(mu_L),
        "rho_L_kg_m3": float(rho_L),
        "a_e_m2_m3": float(a_e),
        "K_OG": float(K_OG_co2),
        "N_OG_CO2": float(N_OG_co2),
        "HETP_equiv_m": float(hetp_eq),
        "weeping": False,
        "gas_flow_kg_s": float(G_m),
        "liquid_flow_kg_s": float(L_m),
        "flood_gas_flow_kg_s": flood_gas_flow_kg_s,
        "design_max_gas_flow_kg_s": design_max_gas_flow_kg_s,
        "weep_gas_flow_kg_s": None,
    }


def compute_tray_stage_transfer(
    tray: TraySpec,
    diameter_m: float,
    l_dict: dict[str, float],
    v_dict: dict[str, float],
    T: float,
    P: float,
    spec: SpeciationResult,
    thermo: PropertyPackage,
    foaming_factor: float = 1.0,
) -> dict[str, Any]:
    """Evaluate sieve/valve tray hydraulics (Fair flooding, Francis weir, weeping) and AIChE E_MV."""
    t_params = (thermo.system.enrtl_params or {}).get("transport_params", {})
    wt_frac = 0.30
    am_mass = sum(
        max(0.0, l_dict.get(a.component_name, 0.0)) * get_component(a.component_name).mw
        for a in thermo.system.amines
    )
    w_mass = max(0.0, l_dict.get("H2O", 0.0)) * get_component("H2O").mw
    if am_mass + w_mass > 1.0e-12:
        wt_frac = am_mass / (am_mass + w_mass)
    alpha = spec.co2_loading if spec.co2_loading is not None else 0.0

    rho_L = max(200.0, float(spec.liquid_density))
    mu_L = liquid_viscosity(T, wt_frac, alpha, t_params)
    sigma_L = liquid_surface_tension(T, wt_frac, t_params)
    rho_G = gas_density(T, P, v_dict)
    D_G = gas_diffusivity(T, P, t_params)
    D_L = liquid_co2_diffusivity(T, mu_L, t_params)

    D_c = max(0.10, diameter_m)
    A_t = math.pi * (D_c**2) / 4.0
    phi_a = max(0.40, min(0.95, tray.active_area_fraction))
    phi_h = max(0.03, min(0.25, tray.open_area_fraction))
    A_a = phi_a * A_t
    A_h = phi_h * A_a
    # Net disengagement area (tray area minus one downcomer)
    A_n = A_t * (1.0 - 0.5 * (1.0 - phi_a))
    L_w = max(0.05, tray.weir_length_ratio * D_c)

    G_m = max(1.0e-6, _stream_mass_flow(v_dict))
    L_m = max(1.0e-6, _stream_mass_flow(l_dict))
    Q_G = G_m / rho_G
    Q_L = L_m / rho_L
    u_n = Q_G / A_n
    u_a = Q_G / A_a
    u_h = Q_G / A_h

    # Fair jet flooding correlation
    f_lg = max(0.01, (L_m / G_m) * math.sqrt(rho_G / rho_L))
    h_t = max(0.15, min(1.2, tray.tray_spacing))
    c_sb = max(0.02, min(0.14, (0.04 + 0.08 * h_t) * math.exp(-0.65 * (f_lg**0.45))))
    sf = max(0.30, min(1.0, float(foaming_factor)))
    u_n_flood = sf * c_sb * ((sigma_L / 0.020) ** 0.2) * math.sqrt(max(0.1, (rho_L - rho_G) / rho_G))
    flooding_pct = float(100.0 * (u_n / max(u_n_flood, 1.0e-4)))
    flood_gas_flow_kg_s = float(u_n_flood * rho_G * A_n)
    design_max_gas_flow_kg_s = float(0.80 * flood_gas_flow_kg_s)

    # Francis weir clear liquid height [m]
    h_ow = 0.666 * ((Q_L / L_w) ** (2.0 / 3.0))
    h_cl = tray.weir_height + h_ow

    # Dry + wet tray pressure drop [m liquid -> Pa]
    c_0 = max(0.4, min(1.0, tray.dry_dp_coeff))
    h_dry = (1.0 / (2.0 * G_ACCEL * c_0 * c_0)) * (rho_G / rho_L) * (u_h * u_h)
    beta_aer = 0.65
    dP_stage_Pa = float(rho_L * G_ACCEL * (h_dry + beta_aer * h_cl))

    # Minimum vapor hole velocity to avoid weeping
    u_h_weep = math.sqrt(max(0.01, 2.0 * G_ACCEL * (0.25 * h_cl + 4.0 * sigma_L / (rho_L * G_ACCEL * max(tray.hole_diameter, 0.002))) * (rho_L / rho_G))) * c_0
    if tray.tray_type == "valve":
        u_h_weep *= 0.55
    weeping = bool(u_h < u_h_weep)
    weep_gas_flow_kg_s = float(u_h_weep * rho_G * A_h)

    # AIChE tray gas & liquid transfer units (N_G, N_L)
    sc_g = max(0.2, gas_viscosity(T, t_params) / max(rho_G * D_G, 1.0e-9))
    f_va = u_a * math.sqrt(rho_G)
    n_G = (0.776 + 4.57 * h_cl - 0.238 * f_va + 104.6 * (Q_L / L_w)) / (sc_g**0.5)
    n_G = max(0.2, min(8.0, n_G))

    tau_L = max(0.3, (h_cl * A_a) / max(Q_L, 1.0e-5))
    # Film k_L [m/s] for Hatta number, and AIChE volumetric liquid-phase N_L [-]
    k_L_t = max(2.0e-5, 2.5e-4 * math.sqrt(D_L / 1.8e-9) * (0.4 * f_va + 0.17))
    n_L = max(0.2, math.sqrt(1.97e8 * D_L) * (0.4 * f_va + 0.17) * tau_L)

    V_tot = max(1.0e-12, sum(max(0.0, val) for val in v_dict.values()))
    y_co2 = max(0.0, v_dict.get("CO2", 0.0)) / V_tot
    ha, e_inf, enh_co2 = _compute_enhancement_co2(
        T, P, y_co2, spec, thermo, k_L_t, D_L, t_params
    )

    equilibria = getattr(thermo, "equilibria", None)
    H_co2 = equilibria.H_CO2.eval(T) if equilibria is not None else 3.0e6
    m_phys_co2 = H_co2 / (1000.0 * R_GAS * T)
    lambda_co2 = m_phys_co2 * (V_tot / max(sum(max(0.0, val) for val in l_dict.values()), 1.0e-6))

    n_OG_co2 = 1.0 / ((1.0 / n_G) + lambda_co2 / max(enh_co2 * n_L, 1.0e-6))
    e_og_co2 = 1.0 - math.exp(-max(0.0, n_OG_co2))
    emv_co2 = max(0.02, min(0.995, e_og_co2))

    ag_map = equilibria.get_acid_gas_map() if equilibria is not None else {}
    active_acid_gases = set(thermo.system.acid_gases)
    c_base_strong_m3 = 1000.0 * (
        sum(max(0.0, spec.concentrations.get(a.component_name, 0.0)) for a in thermo.system.amines)
        + max(0.0, spec.concentrations.get("OH-", 0.0))
        + 2.0 * max(0.0, spec.concentrations.get("CO3^2-", 0.0))
    )
    c_hco3_m3 = 1000.0 * max(0.0, spec.concentrations.get("HCO3-", 0.0))
    k_co2_1 = equilibria.K_CO2_1.eval(T) if equilibria is not None else 4.5e-7
    d_ratio = float(t_params.get("D_amine_ratio", 0.55))

    eff_map: dict[str, float] = {}
    for cname in thermo.system.components:
        comp = get_component(cname)
        if not comp.volatile:
            eff_map[cname] = 1.0
        elif cname == "CO2":
            eff_map[cname] = float(emv_co2)
        elif cname in ag_map and cname in active_acid_gases:
            ag_eq = ag_map[cname]
            H_ag = ag_eq.H.eval(T)
            y_ag = max(0.0, v_dict.get(cname, 0.0)) / V_tot
            c_ag_int = max(1.0e-5, 1000.0 * max(0.5, y_ag * P) / max(H_ag, 1.0e2))
            base_m3 = c_base_strong_m3 + (c_hco3_m3 if ag_eq.K_a1.eval(T) > k_co2_1 else 0.0)
            e_inf_ag = max(e_inf, min(50000.0, 1.0 + d_ratio * base_m3 / c_ag_int))
            lam_ag = (H_ag / (1000.0 * R_GAS * T)) * (
                V_tot / max(sum(max(0.0, val) for val in l_dict.values()), 1.0e-6)
            )
            n_og_ag = 1.0 / ((1.0 / n_G) + lam_ag / max(e_inf_ag * 0.5 * n_L, 1.0e-6))
            eff_map[cname] = max(0.05, min(0.995, 1.0 - math.exp(-max(0.0, n_og_ag))))
        else:
            eff_map[cname] = max(0.10, min(0.995, 1.0 - math.exp(-max(0.0, n_G))))

    return {
        "murphree_eff": eff_map,
        "dP_stage_Pa": dP_stage_Pa,
        "dP_Pa_m": float(dP_stage_Pa / h_t),
        "flooding_pct": float(flooding_pct),
        "holdup": float(h_cl),
        "Ha": float(ha),
        "E_inf": float(e_inf),
        "E_enhancement": float(enh_co2),
        "k_G_m_s": float(n_G * u_a / max(max(50.0, 120.0 * min(2.0, f_va)) * max(h_cl, 0.02), 1.0)),
        "k_L_m_s": float(k_L_t),
        "a_e_m2_m3": float(max(50.0, 120.0 * min(2.0, f_va))),
        "K_OG": float(n_OG_co2 * u_a),
        "N_OG_CO2": float(n_OG_co2),
        "HETP_equiv_m": None,
        "weeping": weeping,
        "gas_flow_kg_s": float(G_m),
        "liquid_flow_kg_s": float(L_m),
        "flood_gas_flow_kg_s": flood_gas_flow_kg_s,
        "design_max_gas_flow_kg_s": design_max_gas_flow_kg_s,
        "weep_gas_flow_kg_s": weep_gas_flow_kg_s,
    }


class RateBasedStageModel(StageModel):
    """Two-film chemical-reaction rate-based stage model for packed and tray columns."""

    def __init__(self, internals: dict[str, Any] | None = None) -> None:
        cfg = dict(internals or {})
        self.internals_type: str = str(cfg.get("type", "packing")).strip().lower()
        self.diameter_m: float = float(cfg.get("diameter_m", 1.2))
        self.height_m: float = float(cfg.get("height_m", 10.0))
        self.foaming_factor: float = max(0.30, min(1.0, float(cfg.get("foaming_factor", 1.0))))
        self.update_pressure_drop: bool = bool(cfg.get("update_pressure_drop", False))
        self.spec_id: str | None = cfg.get("spec_id")

        inline_spec = cfg.get("spec")
        if self.internals_type == "tray":
            if isinstance(inline_spec, TraySpec):
                self._tray = inline_spec
            elif isinstance(inline_spec, dict):
                self._tray = tray_from_dict(inline_spec)
            else:
                self._tray = get_tray(self.spec_id) if self.spec_id else None
            if self._tray is None:
                raise ValueError("RateBasedStageModel(type='tray') requires 'spec_id' or inline 'spec'.")
            self._packing: PackingSpec | None = None
            self.spec_id = self._tray.id
        else:
            if isinstance(inline_spec, PackingSpec):
                self._packing = inline_spec
            elif isinstance(inline_spec, dict):
                self._packing = packing_from_dict(inline_spec)
            else:
                self._packing = get_packing(self.spec_id) if self.spec_id else None
            if self._packing is None:
                raise ValueError("RateBasedStageModel(type='packing') requires 'spec_id' or inline 'spec'.")
            self._tray = None
            self.spec_id = self._packing.id

    def phase_equilibrium_residual(
        self,
        stage_idx: int,
        comp_name: str,
        y_stage: float,
        y_below: float,
        p_eq: float,
        P_stage: float,
        is_condenser: bool,
        is_reboiler: bool,
    ) -> float:
        """Equilibrium residual fallback when called directly without precomputed stage eff."""
        y_eq = p_eq / max(P_stage, 100.0)
        return y_stage - y_eq

    def evaluate_stage(
        self,
        stage_idx: int,
        n_active_stages: int,
        l_dict: dict[str, float],
        v_dict: dict[str, float],
        T_j: float,
        P_j: float,
        spec_j: SpeciationResult,
        thermo: PropertyPackage,
        is_condenser: bool = False,
        is_reboiler: bool = False,
    ) -> dict[str, Any]:
        """Compute stage-level transfer efficiency, kinetics, and hydraulics."""
        if is_condenser or is_reboiler:
            return {
                "murphree_eff": {c: 1.0 for c in thermo.system.components},
                "dP_stage_Pa": 0.0,
                "dP_Pa_m": 0.0,
                "flooding_pct": 0.0,
                "holdup": 0.0,
                "Ha": 0.0,
                "E_inf": 1.0,
                "E_enhancement": 1.0,
                "k_G_m_s": 0.0,
                "k_L_m_s": 0.0,
                "a_e_m2_m3": 0.0,
                "K_OG": 0.0,
                "N_OG_CO2": 0.0,
                "HETP_equiv_m": None,
                "weeping": False,
                "gas_flow_kg_s": 0.0,
                "liquid_flow_kg_s": 0.0,
                "flood_gas_flow_kg_s": None,
                "design_max_gas_flow_kg_s": None,
                "weep_gas_flow_kg_s": None,
            }

        if self._tray is not None:
            return compute_tray_stage_transfer(
                self._tray,
                self.diameter_m,
                l_dict,
                v_dict,
                T_j,
                P_j,
                spec_j,
                thermo,
                foaming_factor=self.foaming_factor,
            )
        assert self._packing is not None
        dz = self.height_m / max(1, n_active_stages)
        return compute_packing_stage_transfer(
            self._packing,
            self.diameter_m,
            dz,
            l_dict,
            v_dict,
            T_j,
            P_j,
            spec_j,
            thermo,
            foaming_factor=self.foaming_factor,
        )
