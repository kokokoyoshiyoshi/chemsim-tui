"""Tests for NRTL, UNIQUAC, Steam Table, Phase Hazards, and advanced units (Reactors, Expander, Pipe, VLLE, Adsorber, DSTWU)."""

from __future__ import annotations

import pytest

from chemsim.core.components import ChemicalSystem
from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar, bar_to_Pa
from chemsim.flowsheet import Flowsheet, FlowsheetSolver
from chemsim.thermo import (
    NRTLPackage,
    SteamTablePackage,
    UNIQUACPackage,
    check_stream_phase_hazards,
    create_property_package,
    water_psat_iapws,
    water_tsat_iapws,
)
from chemsim.thermo.systems import register_system
from chemsim.units import (
    Adsorber,
    EquilibriumReactor,
    Expander,
    Feed,
    GibbsReactor,
    KineticReactor,
    PipeSegment,
    Product,
    ShortcutColumn,
    ThreePhaseFlash,
)


def _register_test_system(sys_id: str, comps: list[str]) -> ChemicalSystem:
    sys_obj = ChemicalSystem(
        id=sys_id,
        name=sys_id,
        description="Test system",
        components=comps,
        amines=[],
        acid_gases=["CO2"] if "CO2" in comps else [],
    )
    register_system(sys_obj)
    return sys_obj


class TestAdvancedThermodynamics:
    """Validate NRTL, UNIQUAC, Steam Table (IAPWS), and solid/hydrate phase hazard checks."""

    def test_nrtl_and_uniquac_water_methanol_vle(self) -> None:
        sys_obj = _register_test_system("TEST_MEOH_H2O", ["H2O", "CH3OH"])
        nrtl = create_property_package(sys_obj, "nrtl")
        uniquac = create_property_package(sys_obj, "uniquac")
        assert isinstance(nrtl, NRTLPackage)
        assert isinstance(uniquac, UNIQUACPackage)

        # At 75 C, 1.013 bar, 50/50 MeOH-H2O is two-phase with MeOH enriched in vapor
        for pkg in (nrtl, uniquac):
            fl = pkg.flash_TP(C_to_K(75.0), bar_to_Pa(1.01325), {"H2O": 5.0, "CH3OH": 5.0})
            assert fl.converged
            assert 0.1 < fl.vapor_fraction < 0.9
            y_meoh = fl.vapor_flows["CH3OH"] / sum(fl.vapor_flows.values())
            x_meoh = fl.liquid_flows["CH3OH"] / sum(fl.liquid_flows.values())
            assert y_meoh > x_meoh + 0.15

            # PH flash roundtrip recovers exact T
            fl_ph = pkg.flash_PH(bar_to_Pa(1.01325), fl.enthalpy, {"H2O": 5.0, "CH3OH": 5.0}, T_guess=C_to_K(70.0))
            assert fl_ph.T == pytest.approx(fl.T, abs=0.05)

    def test_steam_table_iapws_saturation_and_wet_steam(self) -> None:
        assert Pa_to_bar(water_psat_iapws(C_to_K(100.0))) == pytest.approx(1.01325, rel=1e-3)
        assert Pa_to_bar(water_psat_iapws(C_to_K(200.0))) == pytest.approx(15.549, rel=2e-3)
        assert K_to_C(water_tsat_iapws(bar_to_Pa(10.0))) == pytest.approx(179.88, abs=0.15)

        sys_obj = _register_test_system("TEST_STEAM", ["H2O"])
        st = create_property_package(sys_obj, "iapws97")
        assert isinstance(st, SteamTablePackage)

        # Subcooled water vs superheated steam
        fl_l = st.flash_TP(C_to_K(80.0), bar_to_Pa(5.0), {"H2O": 10.0})
        fl_v = st.flash_TP(C_to_K(250.0), bar_to_Pa(5.0), {"H2O": 10.0})
        assert fl_l.vapor_fraction == pytest.approx(0.0)
        assert fl_v.vapor_fraction == pytest.approx(1.0)
        assert fl_v.enthalpy > fl_l.enthalpy

        # Midpoint enthalpy at 5 bar yields wet steam at T_sat(5 bar) ~ 151.8 C with 0 < V < 1
        h_mid = 0.5 * (fl_l.enthalpy + fl_v.enthalpy)
        fl_wet = st.flash_PH(bar_to_Pa(5.0), h_mid, {"H2O": 10.0})
        assert K_to_C(fl_wet.T) == pytest.approx(151.84, abs=0.2)
        assert 0.2 < fl_wet.vapor_fraction < 0.8
        assert fl_wet.enthalpy == pytest.approx(h_mid, rel=1e-6)

    def test_phase_hazard_detection_dry_ice_hydrate_and_freezing(self) -> None:
        # 1. CO2 dry-ice hazard (-65 C, 6 bar)
        s_dry = MaterialStream("dry_co2", T=C_to_K(-65.0), P=bar_to_Pa(6.0), molar_flows={"CO2": 10.0})
        h_dry = check_stream_phase_hazards(s_dry)
        assert any(h["hazard_type"] == "co2_dry_ice" and h["severity"] == "critical" for h in h_dry)

        # 2. Wet CO2 hydrate hazard (+4 C, 50 bar, 1% H2O)
        s_hyd = MaterialStream("wet_co2", T=C_to_K(4.0), P=bar_to_Pa(50.0), molar_flows={"CO2": 9.9, "H2O": 0.1})
        h_hyd = check_stream_phase_hazards(s_hyd)
        assert any(h["hazard_type"] == "co2_hydrate" for h in h_hyd)

        # 3. Safe supercritical CO2 (38 C, 110 bar) -> zero hazards
        s_ok = MaterialStream("sc_co2", T=C_to_K(38.0), P=bar_to_Pa(110.0), molar_flows={"CO2": 10.0})
        assert check_stream_phase_hazards(s_ok) == []


class TestAdvancedReactors:
    """Validate EquilibriumReactor, GibbsReactor, and KineticReactor (CSTR & PFR)."""

    def test_equilibrium_and_gibbs_water_gas_shift(self) -> None:
        # Water-gas shift: CO + H2O <-> CO2 + H2 at 600 K
        sys_obj = _register_test_system("TEST_WGS", ["CO", "H2O", "CO2", "H2"])
        pr = create_property_package(sys_obj, "peng_robinson")

        feed = MaterialStream("wgs_in", T=600.0, P=bar_to_Pa(10.0), molar_flows={"CO": 10.0, "H2O": 10.0, "CO2": 0.0, "H2": 0.0})
        pr.update_stream(feed)

        # 1. EquilibriumReactor with K_eq = 25.0 -> analytical x = sqrt(25)/(1+sqrt(25)) = 5/6 = 0.8333
        r_eq = EquilibriumReactor(
            "WGS_Eq",
            {
                "stoichiometry": {"CO": -1.0, "H2O": -1.0, "CO2": 1.0, "H2": 1.0},
                "K_eq": 25.0,
                "dh_rxn_J_mol": -41100.0,
                "mode": "isothermal",
                "T_out": 600.0,
            },
        )
        out_eq = r_eq.solve({"in": feed}, pr)["out"]
        assert out_eq.molar_flows["CO2"] == pytest.approx(10.0 * 5.0 / 6.0, rel=1e-3)
        assert out_eq.molar_flows["H2"] == pytest.approx(10.0 * 5.0 / 6.0, rel=1e-3)

        # 2. GibbsReactor at 600 K predicts high CO -> CO2 conversion & exact elemental conservation
        r_g = GibbsReactor("WGS_Gibbs", {"T_out": 600.0, "P_out": bar_to_Pa(10.0)})
        out_g = r_g.solve({"in": feed}, pr)["out"]
        assert r_g.results["converged"] is True
        # C balance: CO + CO2 == 10.0; H balance: 2*H2O + 2*H2 == 20.0
        assert out_g.molar_flows["CO"] + out_g.molar_flows["CO2"] == pytest.approx(10.0, abs=1e-4)
        assert out_g.molar_flows["H2O"] + out_g.molar_flows["H2"] == pytest.approx(10.0, abs=1e-4)
        assert out_g.molar_flows["CO2"] > 7.5  # Strongly favored at 600 K

    def test_kinetic_cstr_vs_pfr_conversion_ordering(self) -> None:
        # For positive-order isothermal kinetics, PFR achieves strictly higher conversion than CSTR at same V
        sys_obj = _register_test_system("TEST_KIN", ["CO", "H2O", "CO2", "H2"])
        pr = create_property_package(sys_obj, "peng_robinson")
        feed = MaterialStream("kin_in", T=600.0, P=bar_to_Pa(5.0), molar_flows={"CO": 5.0, "H2O": 10.0, "CO2": 0.0, "H2": 0.0})
        pr.update_stream(feed)

        common = {
            "volume_m3": 2.0,
            "stoichiometry": {"CO": -1.0, "H2O": -1.0, "CO2": 1.0, "H2": 1.0},
            "orders": {"CO": 1.0},
            "A_preexp": 1.0e3,
            "Ea_J_mol": 45000.0,
            "mode": "isothermal",
            "T_out": 600.0,
        }
        cstr = KineticReactor("CSTR1", {**common, "reactor_type": "cstr"})
        pfr = KineticReactor("PFR1", {**common, "reactor_type": "pfr"})
        cstr.solve({"in": feed}, pr)
        pfr.solve({"in": feed}, pr)
        assert 0.05 < cstr.results["conversion"] < pfr.results["conversion"] < 0.999


class TestAdvancedProcessUnits:
    """Validate Expander, PipeSegment, ThreePhaseFlash, Adsorber, and ShortcutColumn."""

    def test_expander_and_pipe_with_peng_robinson(self) -> None:
        sys_obj = _register_test_system("TEST_EXP_PIPE", ["CO2", "H2O"])
        fs = Flowsheet("ExpPipe", chemical_system_id="TEST_EXP_PIPE", property_package="peng_robinson")
        fs.add_unit(Feed("HP_CO2", {"T": C_to_K(80.0), "P": bar_to_Pa(100.0), "molar_flows": {"CO2": 20.0, "H2O": 0.0}}))
        fs.add_unit(PipeSegment("Pipeline", {"length_m": 500.0, "diameter_m": 0.08, "U_ambient_W_m2K": 5.0, "T_ambient_K": C_to_K(20.0)}))
        fs.add_unit(Expander("Turbine", {"P_out": bar_to_Pa(25.0), "efficiency": 0.82}))
        fs.add_unit(Product("LP_CO2"))

        fs.connect("S1", "HP_CO2", "out", "Pipeline", "in")
        fs.connect("S2", "Pipeline", "out", "Turbine", "in")
        fs.connect("S3", "Turbine", "out", "LP_CO2", "in")

        res = FlowsheetSolver(fs).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1e-8
        assert res.energy_balance["energy_rel_error"] < 1e-6
        assert res.unit_results["Pipeline"]["dP_total_bar"] > 0.0
        assert res.unit_results["Pipeline"]["heat_loss_kW"] > 0.0
        assert res.unit_results["Turbine"]["power_generated_kW"] > 10.0
        assert res.streams["S3"].T < res.streams["S2"].T

    def test_three_phase_flash_vlle_decanter(self) -> None:
        sys_obj = _register_test_system("TEST_VLLE", ["H2O", "C7H8", "N2"])
        fs = Flowsheet("VLLE", chemical_system_id="TEST_VLLE", property_package="nrtl")
        fs.add_unit(Feed("Mix", {"T": C_to_K(40.0), "P": bar_to_Pa(2.0), "molar_flows": {"H2O": 10.0, "C7H8": 5.0, "N2": 3.0}}))
        fs.add_unit(ThreePhaseFlash("Decanter", {"spec": "TP", "T": C_to_K(40.0), "P": bar_to_Pa(2.0)}))
        fs.add_unit(Product("Gas"))
        fs.add_unit(Product("WaterPhase"))
        fs.add_unit(Product("OrgPhase"))

        fs.connect("S_in", "Mix", "out", "Decanter", "in")
        fs.connect("S_v", "Decanter", "vapor", "Gas", "in")
        fs.connect("S_l1", "Decanter", "liquid_1", "WaterPhase", "in")
        fs.connect("S_l2", "Decanter", "liquid_2", "OrgPhase", "in")

        res = FlowsheetSolver(fs).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1e-8
        assert res.energy_balance["energy_rel_error"] < 1e-6
        assert res.unit_results["Decanter"]["has_two_liquid_phases"] is True
        assert res.streams["S_l1"].molar_flows["H2O"] > 9.5
        assert res.streams["S_l2"].molar_flows["C7H8"] > 4.0
        assert res.streams["S_v"].molar_flows["N2"] > 2.8

    def test_adsorber_and_shortcut_distillation_column(self) -> None:
        # 1. TSA Adsorber for CO2/N2 capture
        sys_ads = _register_test_system("TEST_ADS", ["CO2", "N2"])
        fs_ads = Flowsheet("TSA", chemical_system_id="TEST_ADS", property_package="peng_robinson")
        fs_ads.add_unit(Feed("Flue", {"T": C_to_K(40.0), "P": bar_to_Pa(1.1), "molar_flows": {"CO2": 12.0, "N2": 88.0}}))
        fs_ads.add_unit(Adsorber("TSA1", {"adsorbed_component": "CO2", "capture_fraction": 0.92, "co_adsorption_fraction": 0.01}))
        fs_ads.add_unit(Product("Clean"))
        fs_ads.add_unit(Product("CO2Rich"))
        fs_ads.connect("S_in", "Flue", "out", "TSA1", "in")
        fs_ads.connect("S_r", "TSA1", "raffinate", "Clean", "in")
        fs_ads.connect("S_d", "TSA1", "desorbate", "CO2Rich", "in")

        res_ads = FlowsheetSolver(fs_ads).solve()
        assert res_ads.converged
        assert res_ads.mass_balance["mass_rel_error"] < 1e-8
        assert res_ads.energy_balance["energy_rel_error"] < 1e-6
        assert res_ads.unit_results["TSA1"]["desorbate_purity"] > 0.90

        # 2. DSTWU ShortcutColumn for MeOH / H2O separation using NRTL
        sys_dst = _register_test_system("TEST_DSTWU", ["CH3OH", "H2O"])
        fs_dst = Flowsheet("DSTWU", chemical_system_id="TEST_DSTWU", property_package="nrtl")
        fs_dst.add_unit(Feed("F_meoh", {"T": C_to_K(75.0), "P": bar_to_Pa(1.01325), "molar_flows": {"CH3OH": 5.0, "H2O": 5.0}}))
        fs_dst.add_unit(
            ShortcutColumn(
                "Col1",
                {"light_key": "CH3OH", "heavy_key": "H2O", "lk_recovery": 0.98, "hk_recovery": 0.02, "R_over_Rmin": 1.25},
            )
        )
        fs_dst.add_unit(Product("Dist"))
        fs_dst.add_unit(Product("Bot"))
        fs_dst.connect("S_f", "F_meoh", "out", "Col1", "feed")
        fs_dst.connect("S_d", "Col1", "distillate", "Dist", "in")
        fs_dst.connect("S_b", "Col1", "bottoms", "Bot", "in")

        res_dst = FlowsheetSolver(fs_dst).solve()
        assert res_dst.converged
        assert res_dst.mass_balance["mass_rel_error"] < 1e-8
        assert res_dst.energy_balance["energy_rel_error"] < 1e-6
        col_r = res_dst.unit_results["Col1"]
        assert col_r["N_stages"] > col_r["N_min"] >= 3.0
        assert col_r["R_actual"] > col_r["R_min"] > 0.1
        assert col_r["T_distillate_C"] < col_r["T_bottoms_C"]
        assert res_dst.streams["S_d"].molar_flows["CH3OH"] == pytest.approx(4.9, abs=1e-4)
        assert res_dst.streams["S_b"].molar_flows["H2O"] == pytest.approx(4.9, abs=1e-4)
