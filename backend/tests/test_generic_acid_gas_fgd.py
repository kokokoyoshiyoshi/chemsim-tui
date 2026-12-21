"""Tests for data-driven dissociating acid gases (SO2, HCl), strong electrolytes, and wet FGD."""

from __future__ import annotations

import math

import pytest

from chemsim.core import COMPONENT_DATABANK, ChemicalSystem, Component, C_to_K, register_component
from chemsim.databank import ensure_bootstrapped
from chemsim.flowsheet import Flowsheet, FlowsheetSolver
from chemsim.thermo import (
    ElectrolyteNRTLPackage,
    KentEisenbergPackage,
    SYSTEM_REGISTRY,
    get_system,
)
from chemsim.thermo import kent_eisenberg as ke_mod
from chemsim.thermo._numba_kernels import HAS_NUMBA
from chemsim.thermo.systems import register_system
from chemsim.units import Absorber, DirectContactCooler, Feed, Product


def test_so2_speciation_electroneutrality_and_numba_parity(monkeypatch):
    """Verify NAOH_SO2 speciation closes charge & sulfur balances and matches Numba vs Python."""
    ensure_bootstrapped()
    sys_obj = get_system("NAOH_SO2")
    n_liq = {"H2O": 50.0, "NaOH": 1.2, "CO2": 0.2, "SO2": 0.4, "N2": 0.0, "O2": 0.0}

    pkg_nb = KentEisenbergPackage(sys_obj)
    spec_nb = pkg_nb.speciate(C_to_K(40.0), n_liq)
    peq_nb = pkg_nb.equilibrium_partial_pressures(C_to_K(40.0), n_liq, spec=spec_nb)
    h_nb = pkg_nb.liquid_enthalpy(C_to_K(40.0), n_liq, spec=spec_nb)

    c = spec_nb.concentrations
    V_L = spec_nb.liquid_volume_L
    assert V_L > 0.0
    assert c["HSO3-"] > 0.0
    assert c["SO3^2-"] > 0.0

    # Strict charge balance & sulfur mass balance
    pos = c["H+"] + c["Na+"]
    neg = c["OH-"] + c["HCO3-"] + 2.0 * c["CO3^2-"] + c["HSO3-"] + 2.0 * c["SO3^2-"]
    assert abs(pos - neg) < 1.0e-11
    s_tot = c["SO2"] + c["HSO3-"] + c["SO3^2-"]
    assert abs(s_tot - n_liq["SO2"] / V_L) < 1.0e-11

    # Acidic vs alkaline regime transitions: excess SO2 shifts pH acidic and favors HSO3-/SO2(aq)
    spec_acid = pkg_nb.speciate(C_to_K(40.0), {"H2O": 50.0, "NaOH": 0.05, "CO2": 0.0, "SO2": 0.4})
    assert spec_acid.pH < 3.0
    assert spec_acid.concentrations["HSO3-"] > spec_acid.concentrations["SO3^2-"] * 100.0
    assert spec_nb.concentrations["SO3^2-"] > spec_acid.concentrations["SO3^2-"]

    # e-NRTL check
    pkg_enrtl = ElectrolyteNRTLPackage(sys_obj)
    spec_e = pkg_enrtl.speciate(C_to_K(40.0), n_liq)
    ce = spec_e.concentrations
    pos_e = ce["H+"] + ce["Na+"]
    neg_e = ce["OH-"] + ce["HCO3-"] + 2.0 * ce["CO3^2-"] + ce["HSO3-"] + 2.0 * ce["SO3^2-"]
    assert abs(pos_e - neg_e) < 1.0e-9
    assert "HSO3-" in spec_e.activity_coefficients
    assert "SO3^2-" in spec_e.activity_coefficients
    assert "Na+" in spec_e.activity_coefficients

    # Numba vs pure-Python parity
    if HAS_NUMBA:
        monkeypatch.setattr(ke_mod, "HAS_NUMBA", False)
        pkg_py = KentEisenbergPackage(sys_obj)
        spec_py = pkg_py.speciate(C_to_K(40.0), n_liq)
        peq_py = pkg_py.equilibrium_partial_pressures(C_to_K(40.0), n_liq, spec=spec_py)
        h_py = pkg_py.liquid_enthalpy(C_to_K(40.0), n_liq, spec=spec_py)
        assert abs(spec_nb.pH - spec_py.pH) < 1.0e-10
        assert abs(peq_nb["SO2"] - peq_py["SO2"]) / max(peq_py["SO2"], 1.0e-12) < 1.0e-10
        assert abs(h_nb - h_py) / max(abs(h_py), 1.0) < 1.0e-10


def _build_fgd_flowsheet(
    property_package: str = "kent_eisenberg",
    stage_model: str = "equilibrium",
    internals: dict | None = None,
) -> Flowsheet:
    fs = Flowsheet(
        name=f"WetFGD_{property_package}_{stage_model}",
        chemical_system_id="NAOH_SO2",
        property_package=property_package,
    )
    flue_flows = {"N2": 75.0, "O2": 6.0, "CO2": 12.0, "H2O": 6.9, "SO2": 0.1}
    fs.add_unit(Feed("GasIn", {"T": C_to_K(150.0), "P": 105000.0, "molar_flows": flue_flows}))
    fs.add_unit(Feed("LiqIn", {"T": C_to_K(35.0), "P": 105000.0, "molar_flows": {"H2O": 150.0, "NaOH": 1.0}}))
    fs.add_unit(DirectContactCooler("DCC", {"T_out": C_to_K(45.0), "dP": 2000.0}))
    col_params: dict = {
        "n_stages": 6,
        "P_top": 101325.0,
        "P_bot": 103000.0,
        "stage_model": stage_model,
        "murphree_eff": {"CO2": 0.20, "SO2": 0.85, "H2O": 0.90},
    }
    if internals is not None:
        col_params["internals"] = internals
    fs.add_unit(Absorber("Scrubber", col_params))
    fs.add_unit(Product("CleanGas"))
    fs.add_unit(Product("SpentLiq"))
    fs.add_unit(Product("DCC_Cond"))

    fs.connect("S1", "GasIn", "out", "DCC", "gas_in")
    fs.connect("S2", "DCC", "condensate", "DCC_Cond", "in")
    fs.connect("S3", "DCC", "gas_out", "Scrubber", "vapor_feed")
    fs.connect("S4", "LiqIn", "out", "Scrubber", "liquid_feed")
    fs.connect("S5", "Scrubber", "vapor_out", "CleanGas", "in")
    fs.connect("S6", "Scrubber", "liquid_out", "SpentLiq", "in")
    return fs


def test_native_wet_fgd_absorber_equilibrium_rate_based_and_enrtl():
    """Verify native NAOH_SO2 wet FGD works across KE equilibrium, KE rate-based, and e-NRTL."""
    ensure_bootstrapped()

    # 1. Kent-Eisenberg Equilibrium stages
    res_ke = FlowsheetSolver(_build_fgd_flowsheet("kent_eisenberg", "equilibrium")).solve()
    assert res_ke.converged
    assert res_ke.mass_balance["mass_rel_error"] < 1.0e-6
    assert res_ke.energy_balance["energy_rel_error"] < 1.0e-5
    so2_rem_ke = (1.0 - res_ke.streams["S5"].molar_flows["SO2"] / 0.1) * 100.0
    co2_rem_ke = (1.0 - res_ke.streams["S5"].molar_flows["CO2"] / 12.0) * 100.0
    assert so2_rem_ke > 99.0
    assert co2_rem_ke < 10.0

    # 2. Kent-Eisenberg Rate-Based structured packing
    res_rb = FlowsheetSolver(
        _build_fgd_flowsheet(
            "kent_eisenberg",
            "rate_based",
            internals={
                "type": "packing",
                "spec_id": "MELLAPAK_250Y",
                "diameter_m": 1.6,
                "height_m": 6.0,
            },
        )
    ).solve()
    assert res_rb.converged
    assert res_rb.mass_balance["mass_rel_error"] < 1.0e-6
    assert res_rb.energy_balance["energy_rel_error"] < 1.0e-5
    so2_rem_rb = (1.0 - res_rb.streams["S5"].molar_flows["SO2"] / 0.1) * 100.0
    assert so2_rem_rb > 90.0
    assert res_rb.unit_results["Scrubber"]["hydraulics"]["max_flooding_pct"] > 0.0

    # 3. Electrolyte-NRTL Equilibrium stages
    res_enrtl = FlowsheetSolver(_build_fgd_flowsheet("enrtl", "equilibrium")).solve()
    assert res_enrtl.converged
    assert res_enrtl.mass_balance["mass_rel_error"] < 1.0e-6
    assert res_enrtl.energy_balance["energy_rel_error"] < 1.0e-4
    so2_rem_e = (1.0 - res_enrtl.streams["S5"].molar_flows["SO2"] / 0.1) * 100.0
    assert so2_rem_e > 99.0


def test_monoprotic_hcl_and_custom_electrolyte_data_driven():
    """Verify adding a new electrolyte (KOH) + monoprotic strong acid (HCl) + SO2 requires zero code."""
    ensure_bootstrapped()
    register_component(
        Component(
            name="KOH_TEST",
            formula="KOH",
            mw=0.0561056,
            role="strong_electrolyte",
            volatile=False,
            cation_charge=1,
            apparent_co2_stoich=0.0,
            cation_name="K+",
            cation_stoich=1.0,
            cation_valence=1,
            cp_ig_coeffs=(80.0, 0.0, 0.0, 0.0),
            cp_liq_coeffs=(80.0, 0.0),
            density_model="molar_vol",
            density_params=(2.7e-5,),
        )
    )
    sys_multi = ChemicalSystem(
        id="KOH_SO2_HCL_TEST",
        name="KOH Wet FGD + HCl",
        description="Simultaneous SO2 + HCl + CO2 scrubbing with data-driven KOH electrolyte",
        components=["H2O", "CO2", "SO2", "HCl", "KOH_TEST", "N2", "O2"],
        amines=[],
        acid_gases=["CO2", "SO2", "HCl"],
        strong_electrolytes=["KOH_TEST"],
        default_solvent_wt_frac=0.06,
        equilibria_id="edwards_austgen",
    )
    register_system(sys_multi)
    try:
        # Speciation balance check with both diprotic SO2 and monoprotic HCl
        pkg = KentEisenbergPackage(sys_multi)
        n_liq = {"H2O": 50.0, "KOH_TEST": 1.2, "CO2": 0.1, "SO2": 0.3, "HCl": 0.2}
        spec = pkg.speciate(C_to_K(45.0), n_liq)
        c = spec.concentrations
        V_L = spec.liquid_volume_L
        pos = c["H+"] + c["K+"]
        neg = c["OH-"] + c["HCO3-"] + 2.0 * c["CO3^2-"] + c["HSO3-"] + 2.0 * c["SO3^2-"] + c["Cl-"]
        assert abs(pos - neg) < 1.0e-11
        assert abs(c["HCl"] + c["Cl-"] - n_liq["HCl"] / V_L) < 1.0e-11
        assert c["Cl-"] / (c["HCl"] + c["Cl-"]) > 0.9999  # Strong acid fully dissociated

        # Multi-stage absorber simultaneous SO2 + HCl scrubbing
        fs = Flowsheet(
            name="MultiAcidFGD",
            chemical_system_id="KOH_SO2_HCL_TEST",
            property_package="kent_eisenberg",
        )
        fs.add_unit(
            Feed(
                "GasIn",
                {
                    "T": C_to_K(45.0),
                    "P": 103000.0,
                    "molar_flows": {"N2": 75.0, "O2": 6.0, "CO2": 12.0, "H2O": 6.85, "SO2": 0.1, "HCl": 0.05},
                },
            )
        )
        fs.add_unit(Feed("LiqIn", {"T": C_to_K(35.0), "P": 103000.0, "molar_flows": {"H2O": 150.0, "KOH_TEST": 1.0}}))
        fs.add_unit(
            Absorber(
                "Scrubber",
                {
                    "n_stages": 5,
                    "P_top": 101325.0,
                    "P_bot": 103000.0,
                    "murphree_eff": {"CO2": 0.20, "SO2": 0.85, "HCl": 0.90, "H2O": 0.90},
                },
            )
        )
        fs.add_unit(Product("CleanGas"))
        fs.add_unit(Product("SpentLiq"))
        fs.connect("M1", "GasIn", "out", "Scrubber", "vapor_feed")
        fs.connect("M2", "LiqIn", "out", "Scrubber", "liquid_feed")
        fs.connect("M3", "Scrubber", "vapor_out", "CleanGas", "in")
        fs.connect("M4", "Scrubber", "liquid_out", "SpentLiq", "in")

        res = FlowsheetSolver(fs).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1.0e-6
        so2_rem = (1.0 - res.streams["M3"].molar_flows["SO2"] / 0.1) * 100.0
        hcl_rem = (1.0 - res.streams["M3"].molar_flows["HCl"] / 0.05) * 100.0
        assert so2_rem > 99.0
        assert hcl_rem > 99.9
    finally:
        SYSTEM_REGISTRY.pop("KOH_SO2_HCL_TEST", None)
        COMPONENT_DATABANK.pop("KOH_TEST", None)


def test_physical_inert_fallback_when_acid_gas_not_activated():
    """An acid_gas component omitted from system.acid_gases must fall back to physical Henry's law."""
    ensure_bootstrapped()
    sys_phys = ChemicalSystem(
        id="NAOH_SO2_PHYS_ONLY_TEST",
        name="Physical SO2 Test",
        description="SO2 not listed in acid_gases",
        components=["H2O", "CO2", "SO2", "NaOH", "N2", "O2"],
        amines=[],
        acid_gases=["CO2"],
        strong_electrolytes=["NaOH"],
        equilibria_id="edwards_austgen",
    )
    pkg = KentEisenbergPackage(sys_phys)
    n_liq = {"H2O": 50.0, "NaOH": 1.0, "CO2": 0.1, "SO2": 0.05, "N2": 0.0, "O2": 0.0}
    spec = pkg.speciate(C_to_K(40.0), n_liq)
    assert "HSO3-" not in spec.concentrations
    assert "SO3^2-" not in spec.concentrations
    peq_phys = pkg.equilibrium_partial_pressures(C_to_K(40.0), n_liq, spec=spec)["SO2"]
    assert math.isfinite(peq_phys) and peq_phys > 1000.0  # High physical vapor pressure (not dissociated)
