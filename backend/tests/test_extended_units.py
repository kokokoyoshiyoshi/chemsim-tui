"""Unit and flowsheet tests for DCC, WaterWash, MultiStageCompressor, Reclaimer, Reactor, and Membrane."""

from __future__ import annotations

import pytest

from chemsim.core import C_to_K, MaterialStream, bar_to_Pa
from chemsim.flowsheet import Flowsheet, FlowsheetSolver
from chemsim.thermo import create_property_package, get_system
from chemsim.units import (
    DirectContactCooler,
    Feed,
    Membrane,
    MultiStageCompressor,
    Product,
    Reactor,
    Reclaimer,
    WaterWash,
)


def _thermo():
    return create_property_package(get_system("MEA_CO2"), "kent_eisenberg")


def test_direct_contact_cooler_condenses_water_and_closes_energy() -> None:
    thermo = _thermo()
    s_in = MaterialStream(
        "HotFlueGas",
        C_to_K(120.0),
        bar_to_Pa(1.06),
        {"N2": 75.0, "CO2": 12.0, "H2O": 15.0, "O2": 5.0, "MEA": 0.0},
    )
    thermo.update_stream(s_in)

    dcc = DirectContactCooler("DCC", {"T_out": C_to_K(40.0), "dP": 2000.0})
    outs = dcc.solve({"gas_in": s_in}, thermo)
    gas_out, cond = outs["gas_out"], outs["condensate"]

    assert dcc.results["duty_W"] < 0.0  # cooling
    assert dcc.results["water_condensed_mol_s"] > 5.0
    assert gas_out.molar_flows["CO2"] + cond.molar_flows["CO2"] == pytest.approx(12.0, rel=1.0e-6)
    assert gas_out.enthalpy + cond.enthalpy == pytest.approx(
        s_in.enthalpy + dcc.results["duty_W"], rel=1.0e-6
    )


def test_water_wash_reduces_amine_emissions() -> None:
    thermo = _thermo()
    s_gas = MaterialStream(
        "AbsTopGas",
        C_to_K(55.0),
        bar_to_Pa(1.02),
        {"N2": 77.0, "CO2": 1.2, "H2O": 12.0, "O2": 5.0, "MEA": 0.02},
    )
    thermo.update_stream(s_gas)

    ww = WaterWash("WaterWash", {"T_out": C_to_K(40.0), "amine_removal_eff": 0.96})
    outs = ww.solve({"gas_in": s_gas}, thermo)
    gas_out, blow = outs["gas_out"], outs["blowdown"]

    assert ww.results["amine_removal_pct"] > 95.0
    assert gas_out.molar_flows["MEA"] + blow.molar_flows["MEA"] == pytest.approx(0.02, rel=1.0e-9)
    assert gas_out.enthalpy + blow.enthalpy == pytest.approx(
        s_gas.enthalpy + ww.results["duty_W"], rel=1.0e-6
    )


def test_multistage_co2_compressor_train_to_110_bar() -> None:
    thermo = _thermo()
    s_co2 = MaterialStream(
        "WetCO2",
        C_to_K(40.0),
        bar_to_Pa(1.8),
        {"N2": 0.0, "CO2": 10.8, "H2O": 0.45, "O2": 0.0, "MEA": 0.0},
    )
    thermo.update_stream(s_co2)

    msc = MultiStageCompressor(
        "CO2Train",
        {"P_out": bar_to_Pa(110.0), "n_stages": 4, "efficiency": 0.78, "T_intercool": C_to_K(38.0)},
    )
    outs = msc.solve({"in": s_co2}, thermo)
    out, cond = outs["out"], outs["condensate"]

    assert out.P == pytest.approx(bar_to_Pa(110.0), rel=1.0e-5)
    assert len(msc.results["stage_profiles"]) == 4
    assert msc.results["work_kW"] > 100.0
    assert msc.results["cooling_duty_kW"] < -100.0
    assert msc.results["water_knockout_kg_s"] > 0.0
    # Typical CO2 compression 1.8 -> 110 bar is ~85-135 kWh/tCO2
    assert 60.0 < msc.results["specific_work_kWh_per_tCO2"] < 160.0
    # Strict first-law energy balance
    assert out.enthalpy + cond.enthalpy == pytest.approx(
        s_co2.enthalpy + msc.results["work_W"] + msc.results["duty_W"], rel=1.0e-5
    )


def test_reclaimer_recovers_amine_and_closes_balance() -> None:
    thermo = _thermo()
    s_slip = MaterialStream(
        "SlipStream",
        C_to_K(120.0),
        bar_to_Pa(1.9),
        {"N2": 0.0, "CO2": 0.2, "H2O": 10.0, "O2": 0.0, "MEA": 1.0},
    )
    thermo.update_stream(s_slip)

    rec = Reclaimer("Reclaimer", {"T_reclaim": C_to_K(145.0), "recovery_frac": 0.92})
    outs = rec.solve({"in": s_slip}, thermo)
    vap, sludge = outs["vapor_out"], outs["sludge_out"]

    assert vap.molar_flows["MEA"] == pytest.approx(0.92, rel=1.0e-6)
    assert sludge.molar_flows["MEA"] == pytest.approx(0.08, rel=1.0e-6)
    assert rec.results["duty_W"] > 0.0
    assert vap.enthalpy + sludge.enthalpy == pytest.approx(
        s_slip.enthalpy + rec.results["duty_W"], rel=1.0e-6
    )


def test_reactor_isothermal_and_adiabatic() -> None:
    thermo = _thermo()
    s_in = MaterialStream(
        "RxFeed",
        C_to_K(60.0),
        bar_to_Pa(2.0),
        {"N2": 50.0, "CO2": 10.0, "H2O": 5.0, "O2": 5.0, "MEA": 0.0},
    )
    thermo.update_stream(s_in)

    # Synthetic exothermic reaction converting CO2 -> H2O (stoichiometric test)
    rx_iso = Reactor(
        "RxIso",
        {
            "stoichiometry": {"CO2": -1.0, "H2O": 1.0},
            "key_component": "CO2",
            "conversion": 0.5,
            "dh_rxn_J_mol": -40000.0,
            "mode": "isothermal",
        },
    )
    out_iso = rx_iso.solve({"in": s_in}, thermo)["out"]
    assert out_iso.molar_flows["CO2"] == pytest.approx(5.0, rel=1.0e-6)
    assert out_iso.molar_flows["H2O"] == pytest.approx(10.0, rel=1.0e-6)
    assert rx_iso.results["actual_conversion"] == pytest.approx(0.5, rel=1.0e-6)

    rx_ad = Reactor(
        "RxAd",
        {
            "stoichiometry": {"CO2": -1.0, "H2O": 1.0},
            "key_component": "CO2",
            "conversion": 0.2,
            "dh_rxn_J_mol": -40000.0,
            "mode": "adiabatic",
        },
    )
    out_ad = rx_ad.solve({"in": s_in}, thermo)["out"]
    assert out_ad.T > s_in.T  # exothermic adiabatic temperature rise


def test_membrane_enriches_co2_and_flowsheet_closure() -> None:
    fs = Flowsheet("DCC + Membrane + CO2 Compression", chemical_system_id="MEA_CO2")
    fs.add_unit(
        Feed(
            "FlueGas",
            {
                "T": C_to_K(110.0),
                "P": bar_to_Pa(2.0),
                "molar_flows": {"N2": 75.0, "CO2": 15.0, "H2O": 10.0, "O2": 5.0, "MEA": 0.0},
            },
        )
    )
    fs.add_unit(DirectContactCooler("DCC", {"T_out": C_to_K(40.0), "dP": 5000.0}))
    fs.add_unit(Membrane("CO2Membrane", {"stage_cut": 0.25, "P_permeate": bar_to_Pa(1.0)}))
    fs.add_unit(MultiStageCompressor("CO2Comp", {"P_out": bar_to_Pa(50.0), "n_stages": 3}))
    fs.add_unit(Product("CompressedCO2"))
    fs.add_unit(Product("RetentateGas"))
    fs.add_unit(Product("DCCCond"))
    fs.add_unit(Product("CompCond"))

    fs.connect("HotGas", "FlueGas", "out", "DCC", "gas_in")
    fs.connect("CooledGas", "DCC", "gas_out", "CO2Membrane", "in")
    fs.connect("DCCWater", "DCC", "condensate", "DCCCond", "in")
    fs.connect("PermCO2", "CO2Membrane", "permeate", "CO2Comp", "in")
    fs.connect("RetGas", "CO2Membrane", "retentate", "RetentateGas", "in")
    fs.connect("CO2Out", "CO2Comp", "out", "CompressedCO2", "in")
    fs.connect("CompWater", "CO2Comp", "condensate", "CompCond", "in")

    res = FlowsheetSolver(fs).solve()
    assert res.converged
    assert res.unit_results["CO2Membrane"]["co2_recovery_pct"] > 75.0
    assert res.unit_results["CO2Membrane"]["co2_permeate_purity_pct"] > 45.0
    assert res.kpis["compressor_work_kW"] > 50.0
    assert res.mass_balance["mass_rel_error"] < 1.0e-6
    assert res.energy_balance["energy_rel_error"] < 1.0e-5
