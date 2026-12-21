"""Tests for CO2-loading-dependent density & viscosity correlations and fitters."""

from __future__ import annotations

import math
from dataclasses import replace

from chemsim.thermo.systems import get_system
from chemsim.core.units import C_to_K
from chemsim.fitting import fit_loaded_density, fit_loaded_viscosity
from chemsim.thermo.kent_eisenberg import KentEisenbergPackage
from chemsim.thermo.pure_props import liquid_density
from chemsim.thermo.transport import liquid_viscosity
from chemsim.units.internals import PackingSpec
from chemsim.units.rate_based import compute_packing_stage_transfer


def test_fit_loaded_density_and_speciation_coupling() -> None:
    """Loading-dependent density fitter integrates into liquid_density and speciation."""
    csv_rho = """T_C,alpha,rho_kg_m3
25.0,0.0,1012.0
40.0,0.0,1003.0
60.0,0.0,990.0
25.0,0.25,1055.0
40.0,0.25,1045.0
60.0,0.25,1031.0
25.0,0.50,1095.0
40.0,0.50,1084.0
60.0,0.50,1069.0
"""
    res = fit_loaded_density(csv_text=csv_rho)
    assert res["metrics"]["rmse_kg_m3"] < 0.5
    assert res["metrics"]["r2"] > 0.999
    tp = res["transport_params"]
    assert tp["rho_model"] == "loaded_poly"
    assert tp["rho_dalpha"] > 100.0

    # Verify liquid_density uses the fitted loaded_poly model
    rho_lean = liquid_density(C_to_K(40.0), {"H2O": 38.0, "CO2": 0.0}, co2_loading=0.0, density_corr_params=tp)
    rho_rich = liquid_density(C_to_K(40.0), {"H2O": 38.0, "CO2": 2.5}, co2_loading=0.5, density_corr_params=tp)
    assert math.isclose(rho_lean, 1003.0, abs_tol=1.0)
    assert math.isclose(rho_rich, 1084.0, abs_tol=1.0)
    assert rho_rich > rho_lean + 70.0

    # Verify KentEisenbergPackage.speciate picks up transport_params automatically
    base_sys = get_system("MEA_CO2")
    enrtl_p = dict(base_sys.enrtl_params or {})
    enrtl_p["transport_params"] = tp
    sys_loaded = replace(base_sys, enrtl_params=enrtl_p)
    pkg = KentEisenbergPackage(sys_loaded)

    spec_lean = pkg.speciate(C_to_K(40.0), {"H2O": 38.8, "MEA": 4.9, "CO2": 0.05})
    spec_rich = pkg.speciate(C_to_K(40.0), {"H2O": 38.8, "MEA": 4.9, "CO2": 2.45})
    assert spec_rich.liquid_density > spec_lean.liquid_density + 60.0


def test_fit_loaded_viscosity_and_rate_based_impact() -> None:
    """Loading-dependent viscosity fitter normalizes mPa*s and affects rate-based k_L and flooding."""
    csv_mu = """T_C,wt_frac,alpha,mu_mPa_s
25.0,0.35,0.0,2.80
40.0,0.35,0.0,1.85
60.0,0.35,0.0,1.15
25.0,0.35,0.3,4.20
40.0,0.35,0.3,2.70
60.0,0.35,0.3,1.62
25.0,0.35,0.5,5.90
40.0,0.35,0.5,3.70
60.0,0.35,0.5,2.15
"""
    res = fit_loaded_viscosity(csv_text=csv_mu, default_wt_frac=0.35)
    assert res["metrics"]["aard_pct"] < 2.0
    assert res["metrics"]["r2_log"] > 0.995
    tp_visc = res["transport_params"]

    mu_0 = liquid_viscosity(C_to_K(40.0), 0.35, 0.0, tp_visc)
    mu_5 = liquid_viscosity(C_to_K(40.0), 0.35, 0.5, tp_visc)
    assert math.isclose(mu_0, 1.85e-3, rel_tol=0.05)
    assert math.isclose(mu_5, 3.70e-3, rel_tol=0.05)
    assert mu_5 > 1.8 * mu_0

    # Check rate-based stage transfer response: higher loading viscosity lowers k_L
    base_sys = get_system("MEA_CO2")
    tp_low = dict(tp_visc, mu_loading_coeff=0.0, mu_loading_coeff2=0.0, mu_T_loading_coeff=0.0)
    sys_low = replace(base_sys, enrtl_params={**(base_sys.enrtl_params or {}), "transport_params": tp_low})
    sys_hi = replace(base_sys, enrtl_params={**(base_sys.enrtl_params or {}), "transport_params": tp_visc})

    packing = PackingSpec(
        id="TEST_STRUCT",
        name="TEST_STRUCT",
        packing_type="structured",
        specific_area=250.0,
        void_fraction=0.97,
        packing_factor=66.0,
        channel_side=0.012,
        corrugation_angle_deg=45.0,
    )
    l_dict = {"H2O": 38.8, "MEA": 4.9, "CO2": 2.2, "N2": 0.0, "O2": 0.0}
    v_dict = {"H2O": 1.0, "CO2": 2.0, "MEA": 0.0, "N2": 14.0, "O2": 1.0}
    T = C_to_K(45.0)
    P = 101325.0

    pkg_low = KentEisenbergPackage(sys_low)
    pkg_hi = KentEisenbergPackage(sys_hi)
    tr_low = compute_packing_stage_transfer(packing, 1.2, 0.5, l_dict, v_dict, T, P, pkg_low.speciate(T, l_dict), pkg_low)
    tr_hi = compute_packing_stage_transfer(packing, 1.2, 0.5, l_dict, v_dict, T, P, pkg_hi.speciate(T, l_dict), pkg_hi)

    assert tr_hi["mu_L_Pa_s"] > tr_low["mu_L_Pa_s"] * 1.5
    assert tr_hi["k_L_m_s"] < tr_low["k_L_m_s"]
    assert tr_hi["flooding_pct"] > tr_low["flooding_pct"]
