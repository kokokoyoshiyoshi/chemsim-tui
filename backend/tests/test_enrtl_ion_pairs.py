"""Tests for ion-pair-specific e-NRTL tau parameters and batch fit_enrtl_tau."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from chemsim.core.components import (
    COMPONENT_DATABANK,
    AmineSpec,
    ChemicalSystem,
    Component,
    register_component,
)
from chemsim.core.units import C_to_K
from chemsim.fitting.enrtl_fitter import default_ion_pairs_for_system, fit_enrtl_tau
from chemsim.thermo.chemistry import get_default_equilibria_id
from chemsim.thermo.enrtl import ElectrolyteNRTLPackage


def _make_synthetic_blend_system(tau_map: dict[str, list[float]]) -> ChemicalSystem:
    """Create a synthetic blended amine system (hindered + carbamate-forming) for testing."""
    for name, mw in [("SYNA", 0.089), ("SYNB", 0.086)]:
        if name not in COMPONENT_DATABANK:
            register_component(
                Component(
                    name=name,
                    formula=name,
                    mw=mw,
                    role="amine",
                    volatile=True,
                    cp_ig_coeffs=(15.0, 0.40, -2.0e-4, 4.0e-8),
                    cp_liq_coeffs=(210.0, 0.30),
                    dh_vap_ref=60000.0,
                    psat_model="dippr101",
                    psat_params=(155.0, -14000.0, -18.5, 0.0),
                    density_model="linear",
                    density_params=(980.0, -0.75),
                )
            )

    am_a = AmineSpec(
        component_name="SYNA",
        protonation_lnK_coeffs=(-3.5, -5600.0, 0.0, 0.0),
        forms_carbamate=False,
        carbamate_lnK_coeffs=None,
        dh_abs_carbamate=0.0,
        dh_abs_bicarbonate=-62000.0,
        enrtl_true_K_coeffs={"protonation": (-3.5, -5600.0, 0.0, 0.0)},
    )
    am_b = AmineSpec(
        component_name="SYNB",
        protonation_lnK_coeffs=(-4.0, -5400.0, 0.0, 0.0),
        forms_carbamate=True,
        carbamate_lnK_coeffs=(-2.0, -2500.0, 0.0, 0.0),
        dh_abs_carbamate=-76000.0,
        dh_abs_bicarbonate=-60000.0,
        enrtl_true_K_coeffs={
            "protonation": (-4.0, -5400.0, 0.0, 0.0),
            "carbamate": (-2.0, -2500.0, 0.0, 0.0),
        },
    )
    return ChemicalSystem(
        id="TEST_SYN_BLEND",
        name="Synthetic Blend",
        description="Synthetic blended amine system for ion-pair e-NRTL tests",
        components=["H2O", "CO2", "SYNA", "SYNB", "N2", "O2"],
        amines=[am_a, am_b],
        acid_gases=["CO2"],
        default_solvent_wt_frac=0.35,
        primary_amine="SYNA",
        equilibria_id=get_default_equilibria_id(),
        enrtl_params={"alpha": 0.2, "rho_pdh": 14.9, "tau": tau_map},
    )


def test_ion_pair_tau_matches_generic_when_uniform() -> None:
    """Ion-pair path must match generic electrolyte path to machine precision when tau is uniform."""
    tau_generic = {
        "H2O|electrolyte": [7.5, -300.0],
        "electrolyte|H2O": [-3.8, 150.0],
        "CO2|electrolyte": [1.2, 0.0],
    }
    # Add an explicit ion-pair key with identical values to trigger _has_ion_pair_tau=True
    tau_ip = dict(tau_generic)
    tau_ip["H2O|(SYNAH+,HCO3-)"] = [7.5, -300.0]
    tau_ip["(SYNAH+,HCO3-)|H2O"] = [-3.8, 150.0]

    sys_gen = _make_synthetic_blend_system(tau_generic)
    sys_ip = _make_synthetic_blend_system(tau_ip)
    pkg_gen = ElectrolyteNRTLPackage(sys_gen)
    pkg_ip = ElectrolyteNRTLPackage(sys_ip)

    assert not pkg_gen._has_ion_pair_tau
    assert pkg_ip._has_ion_pair_tau

    sp_moles = {
        "H2O": 35.0,
        "CO2": 0.01,
        "SYNA": 1.2,
        "SYNB": 0.6,
        "SYNAH+": 1.1,
        "SYNBH+": 0.7,
        "HCO3-": 1.2,
        "SYNBCOO-": 0.6,
    }
    T = C_to_K(40.0)
    gs_g, gu_g, gex_g = pkg_gen.compute_activity_and_g_excess(T, sp_moles)
    gs_i, gu_i, gex_i = pkg_ip.compute_activity_and_g_excess(T, sp_moles)

    assert math.isclose(gex_g, gex_i, rel_tol=1.0e-10, abs_tol=1.0e-10)
    for sp in sp_moles:
        assert math.isclose(gs_g[sp], gs_i[sp], rel_tol=1.0e-9, abs_tol=1.0e-9), sp
        assert math.isclose(gu_g[sp], gu_i[sp], rel_tol=1.0e-9, abs_tol=1.0e-9), sp


def test_ion_pair_tau_gibbs_duhem_and_sensitivity() -> None:
    """Distinct ion-pair tau values satisfy Euler/Gibbs-Duhem identity and shift VLE."""
    tau_sep = {
        "H2O|electrolyte": [7.0, 0.0],
        "electrolyte|H2O": [-3.5, 0.0],
        "H2O|(SYNAH+,HCO3-)": [9.5, 0.0],
        "(SYNAH+,HCO3-)|H2O": [-4.8, 0.0],
        "H2O|(SYNBH+,SYNBCOO-)": [5.0, 0.0],
        "(SYNBH+,SYNBCOO-)|H2O": [-2.2, 0.0],
    }
    sys_sep = _make_synthetic_blend_system(tau_sep)
    pkg_sep = ElectrolyteNRTLPackage(sys_sep)

    sp_moles = {
        "H2O": 35.0,
        "CO2": 0.01,
        "SYNA": 1.2,
        "SYNB": 0.6,
        "SYNAH+": 1.1,
        "SYNBH+": 0.7,
        "HCO3-": 1.2,
        "SYNBCOO-": 0.6,
    }
    T = C_to_K(60.0)
    g_sym, _, g_ex_tot = pkg_sep.compute_activity_and_g_excess(T, sp_moles)

    # Euler's theorem for homogeneous degree-1 G^E/(RT): sum_i n_i * ln(gamma_sym_i) == G^E/(RT)
    euler_sum = sum(n * math.log(g_sym[sp]) for sp, n in sp_moles.items())
    assert math.isclose(euler_sum, g_ex_tot, rel_tol=1.0e-8, abs_tol=1.0e-8)

    # Verify equilibrium CO2 partial pressure responds to changing a single ion-pair tau
    n_liq = {"H2O": 35.0, "SYNA": 2.5, "SYNB": 1.2, "CO2": 1.3, "N2": 0.0, "O2": 0.0}
    p1 = pkg_sep.equilibrium_partial_pressures(T, n_liq)["CO2"]
    tau_mod = dict(tau_sep)
    tau_mod["H2O|(SYNAH+,HCO3-)"] = [12.0, 0.0]
    pkg_mod = ElectrolyteNRTLPackage(replace(sys_sep, enrtl_params={"alpha": 0.2, "rho_pdh": 14.9, "tau": tau_mod}))
    p2 = pkg_mod.equilibrium_partial_pressures(T, n_liq)["CO2"]
    assert abs(p1 - p2) / max(p1, 1.0) > 0.05


def test_fit_enrtl_tau_recovers_blended_vle() -> None:
    """fit_enrtl_tau batch-fits ion-pair tau parameters on a synthetic blended amine VLE dataset."""
    true_tau = {
        "H2O|electrolyte": [7.0, 0.0],
        "electrolyte|H2O": [-3.5, 0.0],
        "H2O|(SYNAH+,HCO3-)": [9.2, 0.0],
        "(SYNAH+,HCO3-)|H2O": [-4.4, 0.0],
        "H2O|(SYNBH+,SYNBCOO-)": [5.5, 0.0],
        "(SYNBH+,SYNBCOO-)|H2O": [-2.6, 0.0],
        "CO2|electrolyte": [1.5, 0.0],
    }
    sys_true = _make_synthetic_blend_system(true_tau)
    pkg_true = ElectrolyteNRTLPackage(sys_true)

    assert default_ion_pairs_for_system(sys_true) == [
        ("SYNAH+", "HCO3-"),
        ("SYNBH+", "SYNBCOO-"),
    ]

    # Generate synthetic VLE points at 40 C and 80 C
    wt_fracs = {"SYNA": 0.25, "SYNB": 0.10}
    mw_w = COMPONENT_DATABANK["H2O"].mw
    n_a = wt_fracs["SYNA"] / COMPONENT_DATABANK["SYNA"].mw
    n_b = wt_fracs["SYNB"] / COMPONENT_DATABANK["SYNB"].mw
    n_w = (1.0 - 0.35) / mw_w
    pts = []
    for tc in (40.0, 80.0):
        tk = C_to_K(tc)
        for alpha in (0.15, 0.30, 0.45, 0.60):
            fl = {"H2O": n_w, "SYNA": n_a, "SYNB": n_b, "CO2": alpha * (n_a + n_b), "N2": 0.0, "O2": 0.0}
            p_pa = pkg_true.equilibrium_partial_pressures(tk, fl)["CO2"]
            pts.append({"T_C": tc, "wt_frac": 0.35, "alpha": alpha, "P_kPa": p_pa * 1.0e-3})

    # Start from neutral initial tau
    sys_init = _make_synthetic_blend_system({"H2O|electrolyte": [6.0, 0.0], "electrolyte|H2O": [-3.0, 0.0]})
    res = fit_enrtl_tau(
        sys_init,
        points=pts,
        amine_wt_fracs=wt_fracs,
        fit_temp_slope=False,
        max_nfev=60,
    )
    assert res["n_points"] == len(pts)
    assert res["ion_pairs"] == ["(SYNAH+,HCO3-)", "(SYNBH+,SYNBCOO-)"]
    assert "H2O|(SYNAH+,HCO3-)" in res["enrtl_params"]["tau"]
    assert "H2O|(SYNBH+,SYNBCOO-)" in res["enrtl_params"]["tau"]
    assert res["metrics"]["aard_pct"] < 3.0
    assert res["metrics"]["r2_log"] > 0.995
