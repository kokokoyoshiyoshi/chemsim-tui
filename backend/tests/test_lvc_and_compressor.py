"""Tests for Compressor unit operation and Lean Vapor Compression (LVC) flowsheets."""

from __future__ import annotations

import math

import pytest

from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, bar_to_Pa
from chemsim.flowsheet import (
    FlowsheetSolver,
    flowsheet_to_d2,
    flowsheet_to_obsidian_canvas,
    get_preset,
    list_presets,
)
from chemsim.thermo import create_property_package, get_system
from chemsim.units import Compressor


def test_compressor_isentropic_energy_balance() -> None:
    thermo = create_property_package(get_system("MEA_CO2"), "kent_eisenberg")
    s_in = MaterialStream(
        name="VaporIn",
        T=C_to_K(105.0),
        P=bar_to_Pa(1.15),
        molar_flows={"H2O": 10.0, "CO2": 2.0, "MEA": 0.0, "N2": 0.0, "O2": 0.0},
    )
    thermo.update_stream(s_in)

    comp = Compressor("LVCComp", {"P_out": bar_to_Pa(1.95), "efficiency": 0.75})
    out = comp.solve({"in": s_in}, thermo)["out"]

    assert out.P == pytest.approx(bar_to_Pa(1.95), rel=1.0e-6)
    assert out.T > s_in.T + 30.0  # compression heats superheated steam/CO2
    assert comp.results["work_W"] > 0.0
    assert comp.results["isentropic_work_W"] == pytest.approx(
        comp.results["work_W"] * 0.75, rel=1.0e-6
    )
    # Exact first-law energy closure: H_out == H_in + W_shaft
    assert out.enthalpy == pytest.approx(s_in.enthalpy + comp.results["work_W"], rel=1.0e-4)
    assert 1.15 < comp.results["gamma"] < 1.50
    assert not comp.warnings


def test_compressor_low_pressure_ratio_warns() -> None:
    thermo = create_property_package(get_system("MEA_CO2"), "kent_eisenberg")
    s_in = MaterialStream(
        name="VaporIn",
        T=C_to_K(110.0),
        P=bar_to_Pa(2.0),
        molar_flows={"H2O": 5.0, "CO2": 1.0, "MEA": 0.0, "N2": 0.0, "O2": 0.0},
    )
    thermo.update_stream(s_in)

    comp = Compressor("CompDown", {"P_out": bar_to_Pa(1.2), "efficiency": 0.75})
    comp.solve({"in": s_in}, thermo)
    assert comp.results["work_W"] == 0.0
    assert any("zero shaft work" in w for w in comp.warnings)


def test_toy_lvc_capture_converges_and_exports() -> None:
    preset_ids = {p["id"] for p in list_presets()}
    assert "toy_lvc_capture" in preset_ids

    fs = get_preset("toy_lvc_capture")
    res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-5).solve()

    assert res.converged
    assert res.kpis["co2_capture_rate_pct"] > 85.0
    assert res.kpis["compressor_work_kW"] > 5.0
    assert res.kpis["total_work_kW"] >= res.kpis["compressor_work_kW"]
    assert res.kpis["specific_compressor_work_GJ_per_tCO2"] > 0.0
    assert res.kpis["mass_balance_rel_error"] < 1.0e-4
    assert res.kpis["energy_balance_rel_error"] < 1.0e-4

    # Verify D2 and Obsidian Canvas render Compressor cleanly
    d2_src = flowsheet_to_d2(fs, res)
    assert "LVCCompressor" in d2_src
    canvas = flowsheet_to_obsidian_canvas(fs, res)
    assert any("LVCCompressor" in str(n.get("text", "")) for n in canvas["nodes"])


def test_mea_lvc_reduces_srd_vs_baseline() -> None:
    fs_base = get_preset("mea_closed_loop")
    res_base = FlowsheetSolver(fs_base, max_iter=50, tol=1.0e-5).solve()

    fs_lvc = get_preset("mea_lvc_capture")
    res_lvc = FlowsheetSolver(fs_lvc, max_iter=60, tol=1.0e-5).solve()

    assert res_base.converged
    assert res_lvc.converged
    assert res_lvc.kpis["co2_capture_rate_pct"] > 90.0
    assert res_lvc.kpis["compressor_work_kW"] > 5.0
    assert res_lvc.kpis["energy_balance_rel_error"] < 1.0e-4
    # LVC significantly cuts specific reboiler duty compared to standard closed loop
    assert (
        res_lvc.kpis["specific_reboiler_duty_GJ_per_tCO2"]
        < res_base.kpis["specific_reboiler_duty_GJ_per_tCO2"] - 0.3
    )
