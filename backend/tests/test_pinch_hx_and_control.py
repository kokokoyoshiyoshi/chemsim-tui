"""Tests for HX zone analysis / UA rating, Pinch Analysis, Set/Calculator blocks, Energy streams, and Multi-Design-Spec."""

from __future__ import annotations

import pytest
from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, bar_to_Pa
from chemsim.flowsheet import (
    Flowsheet,
    FlowsheetSolver,
    ThermalStream,
    flowsheet_from_dict,
    flowsheet_to_dict,
    get_preset,
    run_pinch_analysis,
    solve_multi_design_specs,
)
from chemsim.thermo import create_property_package, get_system
from chemsim.units import CalculatorBlock, Feed, HeatExchanger, Heater, Product, SetBlock


class TestHeatExchangerZonesAndRating:
    """Validate HeatExchanger zone division, internal pinch checks, and UA/area/fouling rating."""

    def test_ua_and_area_rating_reproduce_design_duty_and_fouling_effect(self) -> None:
        sys = get_system("MEA_CO2")
        ke = create_property_package(sys, "kent_eisenberg")

        hot = MaterialStream("hot", T=C_to_K(120.0), P=bar_to_Pa(2.2), molar_flows={"H2O": 350.0, "MEA": 45.0, "CO2": 10.0})
        cold = MaterialStream("cold", T=C_to_K(45.0), P=bar_to_Pa(2.5), molar_flows={"H2O": 350.0, "MEA": 45.0, "CO2": 20.0})
        ke.update_stream(hot)
        ke.update_stream(cold)

        # 1. Design mode (min_approach = 10 K) with 10 enthalpy zones
        hx_design = HeatExchanger("HX_D", {"spec": "min_approach", "dT_min": 10.0, "U_clean": 1200.0, "n_zones": 10})
        hx_design.solve({"hot_in": hot, "cold_in": cold}, ke)
        assert len(hx_design.results["zones"]) == 10
        assert hx_design.results["min_internal_dT_K"] >= 9.5
        assert not hx_design.results["has_internal_cross"]
        ua_req = hx_design.results["UA_zoned_W_K"]
        area_req = hx_design.results["area_required_m2"]
        q_design = hx_design.results["duty_W"]
        assert ua_req > 0.0 and area_req > 0.0

        # 2. Rating mode spec="UA" recovers identical duty
        hx_ua = HeatExchanger("HX_UA", {"spec": "UA", "UA": ua_req, "n_zones": 10})
        hx_ua.solve({"hot_in": hot, "cold_in": cold}, ke)
        assert hx_ua.results["duty_W"] == pytest.approx(q_design, rel=1e-3)

        # 3. Rating mode spec="area" recovers identical duty; adding fouling reduces heat transfer
        hx_clean = HeatExchanger("HX_A", {"spec": "area", "area": area_req, "U_clean": 1200.0, "n_zones": 10})
        hx_clean.solve({"hot_in": hot, "cold_in": cold}, ke)
        assert hx_clean.results["duty_W"] == pytest.approx(q_design, rel=1e-3)

        hx_fouled = HeatExchanger(
            "HX_F",
            {
                "spec": "area",
                "area": area_req,
                "U_clean": 1200.0,
                "fouling_hot": 0.0003,
                "fouling_cold": 0.0003,
                "n_zones": 10,
            },
        )
        hx_fouled.solve({"hot_in": hot, "cold_in": cold}, ke)
        assert hx_fouled.results["U_eff_W_m2K"] < hx_clean.results["U_eff_W_m2K"]
        assert hx_fouled.results["duty_W"] < hx_clean.results["duty_W"] * 0.98


class TestPinchAnalysis:
    """Validate Problem Table Algorithm against analytical textbook benchmark and solved flowsheets."""

    def test_textbook_four_stream_pinch_problem(self) -> None:
        # Classic 4-stream problem (dT_min = 10 K):
        # H1: 170 -> 60 C, CP = 3 kW/K (Q = 330 kW)
        # H2: 150 -> 30 C, CP = 1.5 kW/K (Q = 180 kW)
        # C1: 20 -> 135 C, CP = 2 kW/K (Q = 230 kW)
        # C2: 80 -> 140 C, CP = 4 kW/K (Q = 240 kW)
        # Analytical PTA solution: Q_H_min = 20 kW, Q_C_min = 60 kW, Pinch shifted = 85 C (Hot=90 C, Cold=80 C)
        streams = [
            ThermalStream("H1", "hot", 170.0, 60.0, 330.0),
            ThermalStream("H2", "hot", 150.0, 30.0, 180.0),
            ThermalStream("C1", "cold", 20.0, 135.0, 230.0),
            ThermalStream("C2", "cold", 80.0, 140.0, 240.0),
        ]
        res = run_pinch_analysis(streams, dT_min_K=10.0)
        assert res["Q_H_min_kW"] == pytest.approx(20.0, abs=1e-6)
        assert res["Q_C_min_kW"] == pytest.approx(60.0, abs=1e-6)
        assert res["max_heat_recovery_kW"] == pytest.approx(450.0, abs=1e-6)
        assert res["pinch_shifted_T_C"] == pytest.approx(85.0, abs=1e-6)
        assert res["pinch_hot_T_C"] == pytest.approx(90.0, abs=1e-6)
        assert res["pinch_cold_T_C"] == pytest.approx(80.0, abs=1e-6)
        assert len(res["hot_composite_curve"]) >= 4
        assert len(res["cold_composite_curve"]) >= 4
        assert len(res["grand_composite_curve"]) >= 5

    def test_pinch_analysis_on_capture_and_compression_flowsheet(self) -> None:
        fs = get_preset("mea_capture_and_compression")
        sim = FlowsheetSolver(fs, max_iter=60, tol=1.0e-6).solve()
        assert sim.converged

        pinch = run_pinch_analysis(fs, sim_result=sim, dT_min_K=10.0)
        assert pinch["Q_H_min_kW"] > 0.0
        assert pinch["Q_C_min_kW"] > 0.0
        assert pinch["max_heat_recovery_kW"] > 0.0
        assert pinch["current_hot_utility_kW"] is not None
        assert pinch["Q_H_min_kW"] <= pinch["current_hot_utility_kW"] + 1.0e-3
        assert len(pinch["streams"]) >= 6


class TestControlBlocksAndEnergyStreams:
    """Validate SetBlock, CalculatorBlock, EnergyConnection, and Multi-Design-Spec."""

    def test_set_calculator_and_energy_stream_flowsheet(self) -> None:
        fs = Flowsheet(
            name="ControlAndEnergyDemo",
            chemical_system_id="MEA_CO2",
            property_package="kent_eisenberg",
        )
        fs.add_unit(
            Feed("HotFeed", {"T": C_to_K(100.0), "P": bar_to_Pa(2.0), "molar_flows": {"H2O": 50.0, "CO2": 2.0, "N2": 0.0, "O2": 0.0, "MEA": 0.0}})
        )
        fs.add_unit(
            Feed("ColdFeed", {"T": C_to_K(25.0), "P": bar_to_Pa(2.0), "molar_flows": {"H2O": 50.0, "CO2": 2.0, "N2": 0.0, "O2": 0.0, "MEA": 0.0}})
        )
        # Cooler removes heat from HotFeed (negative duty_W)
        fs.add_unit(Heater("HotCooler", {"spec": "outlet_temp", "T_out": C_to_K(60.0), "P_out": bar_to_Pa(2.0)}))
        # ColdHeater receives -1.0 * HotCooler.duty_W via EnergyConnection (internal heat integration!)
        fs.add_unit(Heater("ColdHeater", {"spec": "duty", "duty": 0.0, "P_out": bar_to_Pa(2.0)}))
        # SetBlock sets outlet T to ColdHeater outlet T + 5 K
        fs.add_unit(SetBlock("SetTemp", {"property": "T", "multiplier": 1.0, "offset": 5.0}))
        # CalculatorBlock evaluates conditional expression and applies downstream P_out
        fs.add_unit(
            CalculatorBlock(
                "CalcLogic",
                {
                    "expressions": {
                        "T_boost_K": "T_in + 3.0 if T_in_C < 80.0 else T_in + 1.0",
                        "flow_check": "total_molar_flow * 2.0",
                    },
                    "apply_to_outlet": {"T": "T_boost_K"},
                },
            )
        )
        fs.add_unit(Product("HotProd"))
        fs.add_unit(Product("ColdProd"))

        fs.connect("S_hot_in", "HotFeed", "out", "HotCooler", "in")
        fs.connect("S_hot_out", "HotCooler", "out", "HotProd", "in")
        fs.connect("S_cold_in", "ColdFeed", "out", "ColdHeater", "in")
        fs.connect("S_cold_heated", "ColdHeater", "out", "SetTemp", "in")
        fs.connect("S_cold_ref", "ColdHeater", "out", "SetTemp", "ref")
        fs.connect("S_set_out", "SetTemp", "out", "CalcLogic", "in")
        fs.connect("S_calc_out", "CalcLogic", "out", "ColdProd", "in")
        # Heat integration energy stream: transfer cooling duty (-Q) as positive heating (+Q)
        fs.connect_energy("Q_integration", "HotCooler", "ColdHeater", kind="heat", scale=-1.0)

        # Verify serialization roundtrip preserves Set, Calculator, and EnergyConnection
        fs2 = flowsheet_from_dict(flowsheet_to_dict(fs))
        assert len(fs2.energy_connections) == 1

        res = FlowsheetSolver(fs2).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1.0e-8
        assert res.energy_balance["energy_rel_error"] < 1.0e-6

        # Energy stream transferred exact magnitude of HotCooler duty to ColdHeater
        q_cool = res.unit_results["HotCooler"]["duty_W"]
        q_heat = res.unit_results["ColdHeater"]["duty_W"]
        assert q_cool < -1.0e4
        assert q_heat == pytest.approx(-q_cool, rel=1e-5)
        assert res.energy_streams["Q_integration"]["power_W"] == pytest.approx(-q_cool, rel=1e-5)

        # SetBlock added +5 K; CalculatorBlock took the else branch (+1 K since T_in_C > 80 C)
        t_heated = res.streams["S_cold_heated"].T
        t_set = res.streams["S_set_out"].T
        t_calc = res.streams["S_calc_out"].T
        assert t_set == pytest.approx(t_heated + 5.0, abs=1e-4)
        expected_boost = 3.0 if (t_set - 273.15) < 80.0 else 1.0
        assert t_calc == pytest.approx(t_set + expected_boost, abs=1e-4)
        assert res.unit_results["CalcLogic"]["computed"]["flow_check"] == pytest.approx(104.0, rel=1e-6)

    def test_multi_design_spec_simultaneous_convergence(self) -> None:
        fs = get_preset("mea_closed_loop")
        specs = [
            {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": 1.2e6,
                "max_value": 2.4e6,
                "target_metric": "co2_capture_rate_pct",
                "target_value": 88.0,
                "target_tol": 0.25,
            },
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 35.0,
                "max_value": 60.0,
                "target_metric": "rich_loading",
                "target_value": 0.47,
                "target_tol": 0.005,
            },
        ]
        res = solve_multi_design_specs(fs, specs=specs, max_evals=30, max_iter=50, tol=1.0e-5)
        assert res["converged"] is True
        assert res["specs"][0]["satisfied"] is True
        assert res["specs"][1]["satisfied"] is True
        assert abs(res["specs"][0]["achieved_value"] - 88.0) <= 0.25
        assert abs(res["specs"][1]["achieved_value"] - 0.47) <= 0.005
