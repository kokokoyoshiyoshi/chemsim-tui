"""Tests for the Electrolyte-NRTL thermodynamic package and fitter."""

from __future__ import annotations

import math

import numpy as np

from chemsim.core import COMPONENT_DATABANK, C_to_K, MaterialStream
from chemsim.fitting import fit_vle_enrtl, get_fitting_samples
from chemsim.flowsheet import FlowsheetSolver, flowsheet_from_dict, flowsheet_to_dict, get_preset
from chemsim.thermo import ElectrolyteNRTLPackage, create_property_package, get_system


def _mea_30wt_flows(alpha: float) -> dict[str, float]:
    n_mea = 0.30 / COMPONENT_DATABANK["MEA"].mw
    n_h2o = 0.70 / COMPONENT_DATABANK["H2O"].mw
    return {"H2O": n_h2o, "MEA": n_mea, "CO2": alpha * n_mea, "N2": 0.0, "O2": 0.0}


def test_enrtl_euler_identity_and_infinite_dilution():
    """Verify G^E/(RT) Euler homogeneity and pure-water infinite-dilution normalization."""
    pkg = ElectrolyteNRTLPackage(get_system("MEA_CO2"))

    # Infinite-dilution check in pure water
    inf_moles = {
        "H2O": 55.5,
        "H+": 1.0e-7,
        "OH-": 1.0e-7,
        "CO2": 1.0e-7,
        "MEA": 1.0e-7,
        "MEAH+": 1.0e-7,
        "MEACOO-": 1.0e-7,
        "HCO3-": 1.0e-7,
    }
    g_sym_inf, g_uns_inf, _ = pkg.compute_activity_and_g_excess(313.15, inf_moles)
    assert abs(g_sym_inf["H2O"] - 1.0) < 1.0e-4
    assert abs(g_uns_inf["H+"] - 1.0) < 1.0e-3
    assert abs(g_uns_inf["CO2"] - 1.0) < 1.0e-4

    # Finite ionic strength Euler check: sum_i n_i * ln(gamma_sym, i) == G^E/(RT)
    conc_moles = {
        "H2O": 38.0,
        "MEA": 2.5,
        "MEAH+": 2.2,
        "MEACOO-": 1.8,
        "HCO3-": 0.4,
        "CO2": 0.01,
        "OH-": 1.0e-4,
        "H+": 1.0e-9,
    }
    g_sym, _, ge_rt_tot = pkg.compute_activity_and_g_excess(323.15, conc_moles)
    euler_sum = sum(m * math.log(g_sym[sp]) for sp, m in conc_moles.items())
    assert abs(euler_sum - ge_rt_tot) < 1.0e-10


def test_enrtl_complex_step_matches_finite_difference():
    """Verify complex-step LC-NRTL ln(gamma) matches central finite-difference dG_lc/dn_i."""
    pkg = ElectrolyteNRTLPackage(get_system("MEA_CO2"))
    sp_moles = {
        "H2O": 40.0,
        "MEA": 3.0,
        "MEAH+": 1.5,
        "MEACOO-": 1.3,
        "HCO3-": 0.2,
        "CO2": 0.02,
    }
    T = 333.15
    names = list(sp_moles.keys())
    charges_list = [0, 0, 1, -1, -1, 0]
    charges = np.array(charges_list, dtype=int)
    tau, G, C_vec, mol_idx = pkg._build_lc_matrices(names, charges_list, T)
    cat_idx = np.where(charges > 0)[0]
    an_idx = np.where(charges < 0)[0]
    n_vec = np.array([sp_moles[k] for k in names], dtype=float)

    h = 1.0e-30
    n_pert = np.broadcast_to(n_vec.astype(np.complex128), (len(names), len(names))).copy()
    n_pert[np.arange(len(names)), np.arange(len(names))] += 1j * h
    ln_g_cs = np.imag(
        pkg._g_excess_lc_total(n_pert, charges, C_vec, tau, G, mol_idx, cat_idx, an_idx, True)
    ) / h

    eps = 1.0e-6
    for i in range(len(names)):
        np_p = n_vec.copy()
        np_m = n_vec.copy()
        np_p[i] += eps
        np_m[i] -= eps
        gp = float(np.real(pkg._g_excess_lc_total(np_p, charges, C_vec, tau, G, mol_idx, cat_idx, an_idx, True)))
        gm = float(np.real(pkg._g_excess_lc_total(np_m, charges, C_vec, tau, G, mol_idx, cat_idx, an_idx, True)))
        fd_i = (gp - gm) / (2.0 * eps)
        assert abs(ln_g_cs[i] - fd_i) < 1.0e-8


def test_enrtl_speciation_electroneutrality_and_zero_amine_limit():
    """Verify activity-coupled speciation maintains charge balance and water-condenser stability."""
    pkg = ElectrolyteNRTLPackage(get_system("MEA_CO2"))
    spec = pkg.speciate(C_to_K(40.0), _mea_30wt_flows(0.40))
    c = spec.concentrations

    cat_sum = c.get("H+", 0.0) + c.get("MEAH+", 0.0)
    an_sum = c.get("OH-", 0.0) + c.get("HCO3-", 0.0) + 2.0 * c.get("CO3^2-", 0.0) + c.get("MEACOO-", 0.0)
    assert abs(cat_sum - an_sum) < 1.0e-9
    assert 8.0 < spec.pH < 10.5
    assert "H2O" in spec.activity_coefficients
    assert "MEAH+" in spec.activity_coefficients

    # Zero-amine condensed water limit (stripper overhead condenser edge case)
    spec_w = pkg.speciate(C_to_K(40.0), {"H2O": 50.0, "CO2": 0.05, "MEA": 0.0, "N2": 0.0, "O2": 0.0})
    assert math.isfinite(spec_w.pH)
    assert 3.0 < spec_w.pH < 7.0
    assert spec_w.concentrations.get("MEAH+", 0.0) == 0.0


def test_enrtl_excess_enthalpy_and_flash_roundtrip():
    """Verify nonzero H^E and flash_TP -> flash_PH temperature roundtrip."""
    pkg = ElectrolyteNRTLPackage(get_system("MEA_CO2"))
    flows = _mea_30wt_flows(0.35)
    T0 = C_to_K(50.0)
    P0 = 150000.0
    h_ex = pkg.excess_enthalpy(T0, flows)
    assert math.isfinite(h_ex)
    assert abs(h_ex) > 1.0

    tp = pkg.flash_TP(T0, P0, flows)
    ph = pkg.flash_PH(P0, tp.enthalpy, flows, T_guess=T0 + 8.0)
    assert abs(ph.T - T0) < 1.0e-3


def test_enrtl_mea_vle_and_fitter():
    """Verify e-NRTL reproduces 30 wt% MEA VLE trends and fits dataset with true pKa ~ 9.44."""
    pkg = ElectrolyteNRTLPackage(get_system("MEA_CO2"))
    p40_25 = pkg.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.25))["CO2"] / 1e3
    p40_45 = pkg.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.45))["CO2"] / 1e3
    p40_50 = pkg.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.50))["CO2"] / 1e3
    assert 0.005 < p40_25 < 0.08
    assert 0.3 < p40_45 < 3.0
    assert 2.0 < p40_50 < 15.0
    assert p40_25 < p40_45 < p40_50

    p120_25 = pkg.equilibrium_partial_pressures(C_to_K(120.0), _mea_30wt_flows(0.25))["CO2"] / 1e3
    assert 15.0 < p120_25 < 55.0
    assert p120_25 > p40_25 * 500.0

    samples = get_fitting_samples()
    fit_res = fit_vle_enrtl(
        amine_name="MEA_ENRTL_TEST",
        mw_g_mol=samples["mea_jou1995_vle"]["mw_g_mol"],
        forms_carbamate=True,
        csv_text=samples["mea_jou1995_vle"]["csv_text"],
    )
    assert fit_res["metrics"]["aard_pct"] < 5.0
    assert fit_res["metrics"]["r2_log"] > 0.995
    assert 8.5 <= fit_res["pKa_25C"] <= 10.5

    # Anchored to thermodynamic true pKa(25C) ~ 9.44
    fit_anchored = fit_vle_enrtl(
        amine_name="MEA_ENRTL_ANCHORED",
        mw_g_mol=samples["mea_jou1995_vle"]["mw_g_mol"],
        forms_carbamate=True,
        csv_text=samples["mea_jou1995_vle"]["csv_text"],
        true_protonation_lnK=(-2.131384, -5845.236455, 0.0, 0.0),
    )
    assert fit_anchored["metrics"]["aard_pct"] < 5.0
    assert fit_anchored["metrics"]["r2_log"] > 0.995
    assert abs(fit_anchored["pKa_25C"] - 9.44) < 0.05


def test_enrtl_closed_loop_flowsheet_and_roundtrip():
    """Verify property_package='enrtl' roundtrips JSON and converges closed-loop plant."""
    fs = get_preset("mea_closed_loop")
    d = flowsheet_to_dict(fs)
    d["property_package"] = "enrtl"
    fs_enrtl = flowsheet_from_dict(d)
    assert fs_enrtl.property_package == "enrtl"
    assert isinstance(create_property_package(get_system(fs_enrtl.chemical_system_id), "enrtl"), ElectrolyteNRTLPackage)

    res = FlowsheetSolver(fs_enrtl, max_iter=60, tol=1.0e-5).solve()
    assert res.converged
    assert res.mass_balance["mass_rel_error"] < 1.0e-5
    assert res.energy_balance["energy_rel_error"] < 1.0e-3
    assert 80.0 <= res.kpis["co2_capture_rate_pct"] <= 96.0
