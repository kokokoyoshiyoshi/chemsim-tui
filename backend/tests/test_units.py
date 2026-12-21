"""Tests for basic unit operations mass and energy conservation."""

from __future__ import annotations

import pytest

from chemsim.core import MaterialStream, C_to_K, bar_to_Pa
from chemsim.thermo import KentEisenbergPackage, get_system
from chemsim.units import (
    Flash,
    HeatExchanger,
    Heater,
    Mixer,
    Pump,
    SolventMakeup,
    Splitter,
    Valve,
)


@pytest.fixture
def mea_thermo():
    return KentEisenbergPackage(get_system("MEA_CO2"))


def _lean_stream(thermo, name="Lean", T_C=40.0, P_bar=1.1, co2=10.8):
    s = MaterialStream(
        name=name,
        T=C_to_K(T_C),
        P=bar_to_Pa(P_bar),
        molar_flows={"H2O": 356.0, "MEA": 45.0, "CO2": co2, "N2": 0.0, "O2": 0.0},
    )
    return thermo.update_stream(s)


def test_mixer_and_splitter_balances(mea_thermo):
    """Mixer and Splitter must conserve component moles and total enthalpy."""
    s1 = _lean_stream(mea_thermo, "S1", T_C=40.0, P_bar=1.5, co2=10.0)
    s2 = _lean_stream(mea_thermo, "S2", T_C=80.0, P_bar=1.2, co2=18.0)
    mixed = Mixer("Mix1").solve({"in_1": s1, "in_2": s2}, mea_thermo)["out"]

    assert abs(mixed.P - bar_to_Pa(1.2)) < 1.0
    assert abs(mixed.enthalpy - (s1.enthalpy + s2.enthalpy)) / abs(mixed.enthalpy) < 1e-7
    for c in mea_thermo.system.components:
        assert abs(mixed.molar_flows[c] - (s1.molar_flows[c] + s2.molar_flows[c])) < 1e-10

    sp = Splitter("Split1", {"splits": {"a": 0.3, "b": 0.7}}).solve({"in": mixed}, mea_thermo)
    assert abs(sp["a"].enthalpy + sp["b"].enthalpy - mixed.enthalpy) < 1e-6
    assert abs(sp["a"].total_molar_flow() - 0.3 * mixed.total_molar_flow()) < 1e-10


def test_heater_pump_valve_flash(mea_thermo):
    """Verify Heater, Pump, Valve, and Flash conservation laws."""
    lean = _lean_stream(mea_thermo, T_C=40.0, P_bar=1.1, co2=20.0)

    # Pump
    pump = Pump("P1", {"P_out": bar_to_Pa(2.5), "efficiency": 0.75})
    p_out = pump.solve({"in": lean}, mea_thermo)["out"]
    assert pump.results["work_W"] > 0.0
    assert abs((lean.enthalpy + pump.results["work_W"]) - p_out.enthalpy) / abs(p_out.enthalpy) < 1e-7

    # Heater
    heater = Heater("H1", {"spec": "outlet_temp", "T_out": C_to_K(110.0)})
    h_out = heater.solve({"in": p_out}, mea_thermo)["out"]
    assert heater.results["duty_W"] > 0.0
    assert abs(h_out.T - C_to_K(110.0)) < 1e-4

    # Valve throttling flashes two-phase stream
    valve = Valve("V1", {"P_out": bar_to_Pa(1.2)})
    v_out = valve.solve({"in": h_out}, mea_thermo)["out"]
    assert abs(v_out.enthalpy - h_out.enthalpy) / abs(h_out.enthalpy) < 1e-7
    assert v_out.vapor_fraction > 0.0

    # Flash separation
    fl = Flash("F1", {"spec": "adiabatic"})
    fl_out = fl.solve({"in": v_out}, mea_thermo)
    vap, liq = fl_out["vapor"], fl_out["liquid"]
    assert abs(vap.enthalpy + liq.enthalpy - v_out.enthalpy) / abs(v_out.enthalpy) < 1e-6
    for c in mea_thermo.system.components:
        assert abs(vap.molar_flows[c] + liq.molar_flows[c] - v_out.molar_flows[c]) < 1e-10


def test_heat_exchanger_min_approach(mea_thermo):
    """Cross HX must enforce dT_min and conserve total enthalpy."""
    hot = _lean_stream(mea_thermo, "Hot", T_C=120.0, P_bar=2.4, co2=10.0)
    cold = _lean_stream(mea_thermo, "Cold", T_C=55.0, P_bar=2.2, co2=20.0)
    hx = HeatExchanger("HX", {"spec": "min_approach", "dT_min": 10.0})
    out = hx.solve({"hot_in": hot, "cold_in": cold}, mea_thermo)
    hot_out, cold_out = out["hot_out"], out["cold_out"]

    dT_min_actual = min(hot.T - cold_out.T, hot_out.T - cold.T)
    assert abs(dT_min_actual - 10.0) < 0.05
    e_in = hot.enthalpy + cold.enthalpy
    e_out = hot_out.enthalpy + cold_out.enthalpy
    assert abs(e_in - e_out) / abs(e_in) < 1e-7


def test_solvent_makeup_conservation(mea_thermo):
    """SolventMakeup must restore target MEA wt% and report exact makeup mass/enthalpy."""
    depleted = MaterialStream(
        name="Depleted",
        T=C_to_K(60.0),
        P=bar_to_Pa(1.2),
        molar_flows={"H2O": 350.0, "MEA": 44.8, "CO2": 10.5, "N2": 0.0, "O2": 0.0},
    )
    mea_thermo.update_stream(depleted)
    mk = SolventMakeup(
        "MK",
        {"target_amine_mol_s": 45.0, "target_amine_wt_frac": 0.30, "amine_component": "MEA"},
    )
    out = mk.solve({"in": depleted}, mea_thermo)["out"]
    assert abs(out.molar_flows["MEA"] - 45.0) < 1e-10
    assert abs(out.amine_wt_frac - 0.30) < 1e-6
    assert abs(out.enthalpy - (depleted.enthalpy + mk.results["makeup_enthalpy_W"])) / abs(out.enthalpy) < 1e-7


def test_solvent_makeup_multi_amine_blend():
    """SolventMakeup must support multi-amine target_amine_flows blends (e.g. MEA + MDEA)."""
    blend_thermo = KentEisenbergPackage(get_system("MEA_MDEA_BLEND"))
    depleted = MaterialStream(
        name="DepletedBlend",
        T=C_to_K(60.0),
        P=bar_to_Pa(1.2),
        molar_flows={"H2O": 360.0, "MEA": 24.8, "MDEA": 16.9, "CO2": 6.0, "N2": 0.0, "O2": 0.0},
    )
    blend_thermo.update_stream(depleted)
    mk = SolventMakeup(
        "MK_Blend",
        {"target_amine_flows": {"MEA": 25.0, "MDEA": 17.0}, "target_amine_wt_frac": 0.35},
    )
    out = mk.solve({"in": depleted}, blend_thermo)["out"]
    assert abs(out.molar_flows["MEA"] - 25.0) < 1e-10
    assert abs(out.molar_flows["MDEA"] - 17.0) < 1e-10
    assert abs(out.amine_wt_frac - 0.35) < 1e-6
    assert abs(out.enthalpy - (depleted.enthalpy + mk.results["makeup_enthalpy_W"])) / abs(out.enthalpy) < 1e-7
