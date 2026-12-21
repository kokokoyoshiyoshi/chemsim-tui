"""Tests for Peng-Robinson EOS property package and per-unit/section property package overrides."""

from __future__ import annotations

import pytest

from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, bar_to_Pa
from chemsim.flowsheet import (
    Flowsheet,
    FlowsheetSolver,
    flowsheet_from_dict,
    flowsheet_to_dict,
    get_preset,
)
from chemsim.thermo import (
    CubicEOSPackage,
    PengRobinsonPackage,
    PRPenelouxPackage,
    PRSVPackage,
    RedlichKwongPackage,
    SRKPackage,
    canonical_property_package_name,
    create_property_package,
    get_system,
)
from chemsim.units import Compressor, Feed, Heater, MultiStageCompressor, Product, Valve


class TestPengRobinsonEOS:
    """Validate pure-component and mixture thermodynamics of Peng-Robinson EOS."""

    def test_factory_aliases(self) -> None:
        sys = get_system("MEA_CO2")
        for alias in ("peng_robinson", "pr", "peng-robinson", "PR_EOS"):
            assert canonical_property_package_name(alias) == "peng_robinson"
            pkg = create_property_package(sys, alias)
            assert isinstance(pkg, PengRobinsonPackage)
            assert pkg.package_name == "peng_robinson"

    def test_supercritical_and_liquid_co2_density(self) -> None:
        sys = get_system("MEA_CO2")
        pr = create_property_package(sys, "peng_robinson")

        # Supercritical CO2 at 38 C, 110 bar (NIST ~696 kg/m^3; PR ~650 kg/m^3)
        fl_sc = pr.flash_TP(C_to_K(38.0), bar_to_Pa(110.0), {"CO2": 10.0})
        assert fl_sc.converged
        assert fl_sc.vapor_fraction == pytest.approx(1.0)
        assert fl_sc.compressibility_factor is not None
        assert 0.22 < fl_sc.compressibility_factor < 0.36
        assert fl_sc.gas_density is not None
        assert 580.0 < fl_sc.gas_density < 760.0

        # Subcritical liquid CO2 at 15 C, 60 bar (NIST ~835 kg/m^3; PR ~796 kg/m^3)
        fl_liq = pr.flash_TP(C_to_K(15.0), bar_to_Pa(60.0), {"CO2": 10.0})
        assert fl_liq.converged
        assert fl_liq.vapor_fraction == pytest.approx(0.0)
        assert 740.0 < fl_liq.speciation.liquid_density < 900.0

        # Low-pressure ideal-gas limit at 40 C, 1 bar
        fl_ig = pr.flash_TP(C_to_K(40.0), bar_to_Pa(1.0), {"CO2": 10.0})
        assert fl_ig.vapor_fraction == pytest.approx(1.0)
        assert fl_ig.compressibility_factor is not None
        assert 0.99 < fl_ig.compressibility_factor < 1.001

    def test_joule_thomson_isenthalpic_throttling(self) -> None:
        sys = get_system("MEA_CO2")
        pr = create_property_package(sys, "peng_robinson")

        fl_in = pr.flash_TP(C_to_K(38.0), bar_to_Pa(110.0), {"CO2": 10.0})
        fl_out = pr.flash_PH(bar_to_Pa(20.0), fl_in.enthalpy, {"CO2": 10.0}, T_guess=C_to_K(0.0))

        assert fl_out.converged
        # Strong Joule-Thomson cooling into CO2 two-phase saturation region around -19 C
        assert -25.0 < K_to_C(fl_out.T) < -12.0
        assert 0.2 < fl_out.vapor_fraction < 0.8
        assert abs(fl_out.enthalpy - fl_in.enthalpy) < 1.0e-4

    def test_wet_co2_water_knockout_vle(self) -> None:
        sys = get_system("MEA_CO2")
        pr = create_property_package(sys, "peng_robinson")

        # 96 mol% CO2 + 4 mol% H2O at 40 C, 30 bar -> water condenses out
        fl = pr.flash_TP(C_to_K(40.0), bar_to_Pa(30.0), {"CO2": 9.6, "H2O": 0.4})
        assert fl.converged
        assert 0.90 < fl.vapor_fraction < 0.995
        v_tot = sum(fl.vapor_flows.values())
        y_h2o = fl.vapor_flows["H2O"] / v_tot
        assert y_h2o < 0.01
        assert fl.liquid_flows["H2O"] > 0.30

    def test_real_gas_isentropic_compression_work(self) -> None:
        sys = get_system("MEA_CO2")
        pr = create_property_package(sys, "peng_robinson")
        ke = create_property_package(sys, "kent_eisenberg")

        s_pr = MaterialStream("co2_in", T=C_to_K(40.0), P=bar_to_Pa(25.0), molar_flows={"CO2": 10.0})
        pr.update_stream(s_pr)
        comp_pr = Compressor("C_PR", {"P_out": bar_to_Pa(110.0), "efficiency": 0.80})
        out_pr = comp_pr.solve({"in": s_pr}, pr)["out"]

        s_ke = MaterialStream("co2_in", T=C_to_K(40.0), P=bar_to_Pa(25.0), molar_flows={"CO2": 10.0})
        ke.update_stream(s_ke)
        comp_ke = Compressor("C_KE", {"P_out": bar_to_Pa(110.0), "efficiency": 0.80})
        comp_ke.solve({"in": s_ke}, ke)

        # Energy balance closes strictly for real-gas PR compressor
        assert abs((out_pr.enthalpy - s_pr.enthalpy) - comp_pr.results["work_W"]) < 1.0e-3
        # Because Z < 1 for dense CO2, real-gas PR compression work is lower than ideal-gas KE
        assert comp_pr.results["work_W"] < comp_ke.results["work_W"]

    @pytest.mark.parametrize(
        "alias,expected_canon,expected_cls",
        [
            ("pr", "peng_robinson", PengRobinsonPackage),
            ("pr_peneloux", "pr_peneloux", PRPenelouxPackage),
            ("pr-vt", "pr_peneloux", PRPenelouxPackage),
            ("prsv", "prsv", PRSVPackage),
            ("peng-robinson-stryjek-vera", "prsv", PRSVPackage),
            ("srk", "srk", SRKPackage),
            ("soave-redlich-kwong", "srk", SRKPackage),
            ("rk", "rk", RedlichKwongPackage),
            ("redlich-kwong", "rk", RedlichKwongPackage),
        ],
    )
    def test_all_cubic_eos_factory_and_physics(
        self, alias: str, expected_canon: str, expected_cls: type[CubicEOSPackage]
    ) -> None:
        sys = get_system("MEA_CO2")
        assert canonical_property_package_name(alias) == expected_canon
        eos = create_property_package(sys, alias)
        assert isinstance(eos, expected_cls)
        assert eos.package_name == expected_canon

        # Supercritical CO2 at 38 C, 110 bar
        fl_sc = eos.flash_TP(C_to_K(38.0), bar_to_Pa(110.0), {"CO2": 10.0})
        assert fl_sc.converged
        assert fl_sc.vapor_fraction == pytest.approx(1.0)
        assert fl_sc.gas_density is not None
        assert 450.0 < fl_sc.gas_density < 820.0

        # Liquid CO2 at 15 C, 60 bar
        fl_liq = eos.flash_TP(C_to_K(15.0), bar_to_Pa(60.0), {"CO2": 10.0})
        assert fl_liq.converged
        assert fl_liq.vapor_fraction == pytest.approx(0.0)
        assert 650.0 < fl_liq.speciation.liquid_density < 950.0

        # Wet CO2 knockout at 40 C, 30 bar
        fl_wet = eos.flash_TP(C_to_K(40.0), bar_to_Pa(30.0), {"CO2": 9.6, "H2O": 0.4})
        assert fl_wet.converged
        assert fl_wet.liquid_flows["H2O"] > 0.25

        # Isenthalpic Joule-Thomson throttling closes enthalpy balance strictly
        fl_jt = eos.flash_PH(bar_to_Pa(20.0), fl_sc.enthalpy, {"CO2": 10.0}, T_guess=C_to_K(0.0))
        assert fl_jt.converged
        assert K_to_C(fl_jt.T) < 0.0
        assert abs(fl_jt.enthalpy - fl_sc.enthalpy) < 1.0e-3

    def test_pr_peneloux_volume_shift_improves_liquid_density_without_changing_vle(self) -> None:
        sys = get_system("MEA_CO2")
        pr = create_property_package(sys, "peng_robinson")
        pr_vt = create_property_package(sys, "pr_peneloux")

        # Liquid CO2 at 15 C, 60 bar (NIST ~835 kg/m^3): PR-Peneloux shifts closer to NIST
        rho_pr = pr.flash_TP(C_to_K(15.0), bar_to_Pa(60.0), {"CO2": 10.0}).speciation.liquid_density
        rho_vt = pr_vt.flash_TP(C_to_K(15.0), bar_to_Pa(60.0), {"CO2": 10.0}).speciation.liquid_density
        assert abs(rho_vt - 835.0) < abs(rho_pr - 835.0)
        assert 820.0 < rho_vt < 855.0

        # Peneloux translation leaves VLE phase split invariant
        fl_pr = pr.flash_TP(C_to_K(40.0), bar_to_Pa(30.0), {"CO2": 9.6, "H2O": 0.4})
        fl_vt = pr_vt.flash_TP(C_to_K(40.0), bar_to_Pa(30.0), {"CO2": 9.6, "H2O": 0.4})
        assert fl_vt.vapor_fraction == pytest.approx(fl_pr.vapor_fraction, abs=1.0e-6)

    @pytest.mark.parametrize("eos_pkg", ["peng_robinson", "pr_peneloux", "prsv", "srk", "rk"])
    def test_capture_and_compression_section_with_each_eos(self, eos_pkg: str) -> None:
        fs = get_preset("mea_capture_and_compression")
        fs.set_unit_property_package("CO2Compressor", eos_pkg)
        res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-6).solve()
        assert res.converged
        assert res.unit_property_packages["CO2Compressor"] == eos_pkg
        assert res.streams["DenseCO2Product"].property_package == eos_pkg
        assert res.streams["DenseCO2Product"].molar_flows["CO2"] > 8.0
        spec_w = res.unit_results["CO2Compressor"]["specific_work_kWh_per_tCO2"]
        assert spec_w is not None and 70.0 < spec_w < 130.0
        assert res.mass_balance["mass_rel_error"] < 1.0e-5
        assert res.energy_balance["energy_rel_error"] < 1.0e-4


class TestSectionPropertyPackages:
    """Validate per-unit / section property package overrides and multi-package flowsheets."""

    def test_serialization_roundtrip_preserves_unit_packages(self) -> None:
        fs = Flowsheet(
            name="MixedPkg",
            chemical_system_id="MEA_CO2",
            property_package="kent_eisenberg",
        )
        fs.add_unit(Feed("F1", {"T": C_to_K(40.0), "P": bar_to_Pa(2.0), "molar_flows": {"CO2": 10.0, "H2O": 0.3}}))
        fs.add_unit(MultiStageCompressor("C1", {"P_out": bar_to_Pa(110.0)}), property_package="peng_robinson")
        fs.add_unit(Heater("Cool1", {"spec": "outlet_temp", "T_out": C_to_K(15.0), "P_out": bar_to_Pa(65.0)}))
        fs.add_unit(Valve("V1", {"P_out": bar_to_Pa(20.0)}))
        fs.add_unit(Product("P1"))
        fs.set_section_property_package(["Cool1", "V1"], "peng_robinson")

        assert fs.get_unit_property_package("F1") == "kent_eisenberg"
        assert fs.get_unit_property_package("C1") == "peng_robinson"
        assert fs.get_unit_property_package("Cool1") == "peng_robinson"
        assert fs.get_unit_property_package("V1") == "peng_robinson"

        raw = flowsheet_to_dict(fs)
        fs2 = flowsheet_from_dict(raw)
        assert fs2.get_unit_property_package("F1") == "kent_eisenberg"
        assert fs2.get_unit_property_package("C1") == "peng_robinson"
        assert fs2.get_unit_property_package("Cool1") == "peng_robinson"
        assert fs2.get_unit_property_package("V1") == "peng_robinson"

    def test_compression_liquefaction_jt_section_chain(self) -> None:
        """Test KE Feed -> PR MultiStageCompressor -> PR Liquefier -> PR JT Valve."""
        fs = Flowsheet(
            name="CO2_Liquefaction_Chain",
            chemical_system_id="MEA_CO2",
            property_package="kent_eisenberg",
        )
        fs.add_unit(
            Feed(
                "WetCO2Feed",
                {
                    "T": C_to_K(40.0),
                    "P": bar_to_Pa(1.8),
                    "molar_flows": {"CO2": 10.0, "H2O": 0.4, "N2": 0.0, "O2": 0.0, "MEA": 0.0},
                },
            )
        )
        fs.add_unit(
            MultiStageCompressor(
                "Comp",
                {"P_out": bar_to_Pa(65.0), "n_stages": 3, "T_intercool": C_to_K(38.0), "aftercool": True},
            ),
            property_package="peng_robinson",
        )
        fs.add_unit(
            Heater("Liquefier", {"spec": "outlet_temp", "T_out": C_to_K(15.0), "P_out": bar_to_Pa(65.0)}),
            property_package="peng_robinson",
        )
        fs.add_unit(Valve("JTValve", {"P_out": bar_to_Pa(20.0)}), property_package="peng_robinson")
        fs.add_unit(Product("ColdCO2"))
        fs.add_unit(Product("CondWater"))

        fs.connect("S_feed", "WetCO2Feed", "out", "Comp", "in")
        fs.connect("S_comp", "Comp", "out", "Liquefier", "in")
        fs.connect("S_cond", "Comp", "condensate", "CondWater", "in")
        fs.connect("S_liq", "Liquefier", "out", "JTValve", "in")
        fs.connect("S_jt", "JTValve", "out", "ColdCO2", "in")

        res = FlowsheetSolver(fs).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1.0e-8
        assert res.energy_balance["energy_rel_error"] < 1.0e-6

        # Liquefier produces dense liquid CO2 (V ~ 0)
        s_liq = res.streams["S_liq"]
        assert s_liq.property_package == "peng_robinson"
        assert s_liq.vapor_fraction < 0.05
        assert s_liq.liquid_density > 700.0

        # JT valve cools liquefied CO2 well below 0 C with two-phase flash
        s_jt = res.streams["S_jt"]
        assert s_jt.property_package == "peng_robinson"
        assert K_to_C(s_jt.T) < -10.0
        assert 0.05 < s_jt.vapor_fraction < 0.85

    @pytest.mark.parametrize(
        "preset_id",
        ["mea_capture_and_compression", "toy_capture_and_compression"],
    )
    def test_integrated_capture_and_compression_presets(self, preset_id: str) -> None:
        fs = get_preset(preset_id)
        res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-6).solve()

        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1.0e-5
        assert res.energy_balance["energy_rel_error"] < 1.0e-4
        assert res.unit_property_packages["Absorber"] == "kent_eisenberg"
        assert res.unit_property_packages["Stripper"] == "kent_eisenberg"
        assert res.unit_property_packages["CO2Compressor"] == "peng_robinson"

        s_co2 = res.streams["DenseCO2Product"]
        assert s_co2.property_package == "peng_robinson"
        assert s_co2.P * 1.0e-5 == pytest.approx(110.0, rel=1e-3)
        assert K_to_C(s_co2.T) == pytest.approx(38.0, abs=0.5)
        assert s_co2.vapor_fraction == pytest.approx(1.0)
        assert s_co2.compressibility_factor is not None
        assert 0.20 < s_co2.compressibility_factor < 0.40
        assert s_co2.gas_density is not None
        assert 550.0 < s_co2.gas_density < 780.0

        spec_work = res.unit_results["CO2Compressor"]["specific_work_kWh_per_tCO2"]
        assert spec_work is not None
        assert 70.0 < spec_work < 130.0
