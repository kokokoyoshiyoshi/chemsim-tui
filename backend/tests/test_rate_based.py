"""Tests for Phase 2 two-film RateBasedStageModel, packing/tray hydraulics, and kinetics."""

from __future__ import annotations

from dataclasses import replace

from chemsim.core import C_to_K, MaterialStream
from chemsim.flowsheet import FlowsheetSolver, flowsheet_from_dict, flowsheet_to_dict, get_preset
from chemsim.thermo import KentEisenbergPackage, get_system
from chemsim.units.column import Absorber
from chemsim.units.rate_based import decoursey_enhancement


def test_decoursey_enhancement_limits():
    """Verify DeCoursey E(Ha, E_inf) satisfies slow/instantaneous asymptotic bounds."""
    assert decoursey_enhancement(0.0, 50.0) == 1.0
    e_mid = decoursey_enhancement(20.0, 100.0)
    assert 15.0 < e_mid < 25.0
    e_inf_lim = decoursey_enhancement(500.0, 25.0)
    assert 24.0 < e_inf_lim <= 25.0


def _run_rate_based_absorber(
    system_id: str,
    internals: dict,
    n_stages: int = 10,
    gas_scale: float = 1.0,
    liq_scale: float = 1.0,
):
    sys_obj = get_system(system_id)
    thermo = KentEisenbergPackage(sys_obj)
    wt = sys_obj.default_solvent_wt_frac
    amine = sys_obj.primary_amine
    gas = MaterialStream(
        "gas_in",
        C_to_K(40.0),
        105000.0,
        {"H2O": 4.0 * gas_scale, "CO2": 12.0 * gas_scale, amine: 0.0, "N2": 76.0 * gas_scale, "O2": 0.0},
    )
    # Equal total liquid mass-flow basis (~11.1 kg/s at 1.0x) across amines
    total_liq_mass = 11.1 * liq_scale
    m_h2o = (1.0 - wt) * total_liq_mass / 0.01801528
    mw_am = {"MEA": 0.06108, "DEA": 0.10514, "MDEA": 0.11916}[amine]
    m_am = wt * total_liq_mass / mw_am
    l_flows = {"H2O": m_h2o, amine: m_am, "CO2": 0.20 * m_am, "N2": 0.0, "O2": 0.0}
    if "CH4" in sys_obj.components:
        gas.molar_flows["CH4"] = 0.0
        l_flows["CH4"] = 0.0
    lean = MaterialStream("lean_in", C_to_K(40.0), 105000.0, l_flows)
    thermo.update_stream(gas)
    thermo.update_stream(lean)

    col = Absorber(
        "abs_rb",
        {
            "n_stages": n_stages,
            "P_top": 101000.0,
            "P_bot": 105000.0,
            "stage_model": "rate_based",
            "internals": internals,
        },
    )
    outs = col.solve({"vapor_feed": gas, "liquid_feed": lean}, thermo)
    return col, outs


def test_kinetics_capture_ordering_mea_dea_mdea():
    """Rate-based structured column must rank capture/EMV/Ha as MEA > DEA > MDEA."""
    internals = {
        "type": "packing",
        "spec_id": "MELLAPAK_250Y",
        "diameter_m": 1.25,
        "height_m": 10.0,
        "update_pressure_drop": True,
    }
    res_map = {}
    for sid in ("MEA_CO2", "DEA_CO2", "MDEA_CO2"):
        col, _ = _run_rate_based_absorber(sid, internals)
        assert col.results["converged"] is True
        assert col.results["stage_model"] == "rate_based"
        hyd = col.results["hydraulics"]
        assert hyd["total_dP_kPa"] > 0.5
        assert 5.0 < hyd["max_flooding_pct"] < 85.0
        assert hyd["effective_HETP_m"] > 0.5
        # Verify update_pressure_drop increased bottom P vs top P
        profs = col.results["profiles"]
        assert profs[-1]["P_bar"] > profs[0]["P_bar"]
        res_map[sid] = (
            col.results["co2_capture_rate"],
            hyd["avg_E_MV_CO2"],
            hyd["avg_Ha"],
        )

    assert res_map["MEA_CO2"][0] > res_map["DEA_CO2"][0] > res_map["MDEA_CO2"][0]
    assert res_map["MEA_CO2"][1] > res_map["DEA_CO2"][1] > res_map["MDEA_CO2"][1]
    assert res_map["MEA_CO2"][2] > res_map["DEA_CO2"][2] > res_map["MDEA_CO2"][2]


def test_structured_vs_random_packing_and_height_monotonicity():
    """Structured Mellapak 250Y outperforms random IMTP 40, and taller bed increases capture."""
    col_str, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "packing", "spec_id": "MELLAPAK_250Y", "diameter_m": 1.25, "height_m": 10.0},
    )
    col_rnd, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "packing", "spec_id": "IMTP_40", "diameter_m": 1.25, "height_m": 10.0},
    )
    col_tall, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "packing", "spec_id": "MELLAPAK_250Y", "diameter_m": 1.25, "height_m": 16.0},
    )
    col_short, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "packing", "spec_id": "MELLAPAK_250Y", "diameter_m": 1.25, "height_m": 5.0},
    )

    assert col_str.results["co2_capture_rate"] > col_rnd.results["co2_capture_rate"]
    assert col_tall.results["co2_capture_rate"] > col_str.results["co2_capture_rate"] > col_short.results["co2_capture_rate"]


def test_sieve_tray_hydraulics_flooding_and_weeping_warnings():
    """Verify sieve tray rate-based run and automatic flooding / weeping warnings."""
    col_ok, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "tray", "spec_id": "SIEVE_TRAY_STD", "diameter_m": 1.50, "height_m": 6.0},
    )
    assert col_ok.results["converged"] is True
    assert col_ok.results["hydraulics"]["avg_E_MV_CO2"] > 0.2

    # Tiny diameter triggers flooding warning (> 80%)
    col_flood, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "tray", "spec_id": "SIEVE_TRAY_STD", "diameter_m": 0.45, "height_m": 6.0},
    )
    assert col_flood.results["hydraulics"]["max_flooding_pct"] > 80.0
    assert any("flooding" in w.lower() for w in col_flood.warnings)

    # Oversized diameter triggers weeping warning
    col_weep, _ = _run_rate_based_absorber(
        "MEA_CO2",
        {"type": "tray", "spec_id": "SIEVE_TRAY_STD", "diameter_m": 4.0, "height_m": 6.0},
        gas_scale=0.35,
    )
    assert len(col_weep.results["hydraulics"]["weeping_stages"]) > 0
    assert any("weeping" in w.lower() for w in col_weep.warnings)


def test_phase2_enrtl_plus_rate_based_closed_loop():
    """Verify combined Phase 2 flowsheet (e-NRTL + Rate-Based MELLAPAK_250Y) closes mass & energy."""
    fs_dict = flowsheet_to_dict(get_preset("mea_closed_loop"))
    fs_dict["property_package"] = "enrtl"
    for u in fs_dict["units"]:
        if u["name"] == "Absorber":
            u["params"]["stage_model"] = "rate_based"
            u["params"]["internals"] = {
                "type": "packing",
                "spec_id": "MELLAPAK_250Y",
                "diameter_m": 1.25,
                "height_m": 11.0,
            }

    fs_p2 = flowsheet_from_dict(fs_dict)
    res = FlowsheetSolver(fs_p2, max_iter=60, tol=1.0e-5).solve()
    assert res.converged
    assert res.mass_balance["mass_rel_error"] < 1.0e-5
    assert res.energy_balance["energy_rel_error"] < 1.0e-3
    assert res.unit_results["Absorber"]["stage_model"] == "rate_based"
    assert res.unit_results["Absorber"]["hydraulics"]["avg_E_MV_CO2"] > 0.1


def test_rate_based_low_co2_ccgt_deep_capture_and_physical_bounds():
    """Verify SI k2 kinetics, unclamped E_inf, and physical holdup on 3.8% CO2 24m Mellapak 250Y."""
    thermo = KentEisenbergPackage(get_system("MEA_CO2"))
    gas = MaterialStream(
        "ccgt_gas",
        C_to_K(51.0),
        105000.0,
        {"N2": 90.0, "CO2": 4.78, "H2O": 15.2, "O2": 14.0, "MEA": 0.0},
    )
    liq = MaterialStream(
        "lean_35wt",
        C_to_K(49.0),
        105000.0,
        {"N2": 0.0, "CO2": 14.7 * 0.12, "H2O": 92.6, "O2": 0.0, "MEA": 14.7},
    )
    thermo.update_stream(gas)
    thermo.update_stream(liq)

    col = Absorber(
        "abs_ccgt",
        {
            "n_stages": 16,
            "P_top": 101000.0,
            "P_bot": 105000.0,
            "stage_model": "rate_based",
            "internals": {
                "type": "packing",
                "spec_id": "MELLAPAK_250Y",
                "diameter_m": 1.18,
                "height_m": 24.0,
            },
        },
    )
    col.solve({"vapor_feed": gas, "liquid_feed": liq}, thermo)
    hyd = col.results["hydraulics"]
    assert col.results["converged"] is True
    assert col.results["co2_capture_rate"] > 0.94
    assert 50.0 < hyd["avg_Ha"] < 2000.0
    assert hyd["avg_E_enhancement"] > 200.0
    assert 40.0 < hyd["max_flooding_pct"] < 80.0
    assert all(p["holdup"] < 0.25 for p in col.results["profiles"] if "holdup" in p)


def test_flue_bfg_cog_impurities_and_foaming_factor():
    """Verify flue gas, BFG, and COG impurities load cleanly and foaming_factor scales flood flow."""
    from dataclasses import replace

    import pytest

    from chemsim.core.components import get_component
    from chemsim.core.stream import MaterialStream
    from chemsim.databank.datapack import ensure_bootstrapped
    from chemsim.thermo.kent_eisenberg import KentEisenbergPackage
    from chemsim.thermo.pure_props import h_ig, henry_inert
    from chemsim.thermo.systems import get_system
    from chemsim.units.column import Absorber

    ensure_bootstrapped()
    impurities = [
        "H2S", "CO", "H2", "C2H4", "C2H6",
        "C3H8", "nC4H10", "C3H6", "He", "N2O", "CH3SH", "CH3OH",
        "SO2", "SO3", "NO", "NO2", "HCl", "HF",
        "COS", "CS2", "NH3", "HCN",
        "C6H6", "C7H8", "C8H10", "C10H8",
    ]
    for sp in impurities:
        c = get_component(sp)
        assert c.mw > 0.0
        assert henry_inert(c, 313.15) > 0.0
        assert isinstance(h_ig(c, 313.15), float)
        assert "10.5194/acp-23-10901-2023" in c.source
        assert c.provenance.get("cas_rn")
        assert c.provenance.get("acquisition_method")
        assert c.provenance.get("henry_inert", {}).get("doi") == "10.5194/acp-23-10901-2023"
        assert c.provenance.get("henry_inert", {}).get("conversion")

    # Highly soluble species (HF, NH3, SO2) must have much lower Henry constant than BTX and CO/H2
    assert henry_inert("HF", 313.15) < henry_inert("NH3", 313.15) < henry_inert("SO2", 313.15) < henry_inert("C7H8", 313.15) < henry_inert("CO", 313.15)

    base_sys = get_system("MEA_CO2")
    sys_imp = replace(
        base_sys,
        components=list(dict.fromkeys(list(base_sys.components) + ["CO", "H2", "SO2", "NH3", "HCN", "C6H6"])),
    )
    thermo = KentEisenbergPackage(sys_imp)
    gas = MaterialStream(
        name="BFG_COG",
        T=313.15,
        P=105000.0,
        molar_flows={
            "N2": 50.0,
            "CO2": 12.0,
            "O2": 4.0,
            "H2O": 6.0,
            "CO": 17.0,
            "H2": 8.0,
            "SO2": 0.05,
            "NH3": 0.05,
            "HCN": 0.01,
            "C6H6": 0.05,
        },
    )
    liq = MaterialStream(
        name="Lean",
        T=313.15,
        P=105000.0,
        molar_flows={"H2O": 600.0, "MEA": 75.0, "CO2": 18.0},
    )

    ab1 = Absorber(
        "Abs_SF1",
        params={
            "n_stages": 6,
            "P_top": 101325.0,
            "P_bot": 105000.0,
            "stage_model": "rate_based",
            "internals": {"type": "packing", "spec_id": "MELLAPAK_250Y", "diameter_m": 1.6, "height_m": 10.0, "foaming_factor": 1.0},
        },
    )
    ab2 = Absorber(
        "Abs_SF075",
        params={
            "n_stages": 6,
            "P_top": 101325.0,
            "P_bot": 105000.0,
            "stage_model": "rate_based",
            "internals": {"type": "packing", "spec_id": "MELLAPAK_250Y", "diameter_m": 1.6, "height_m": 10.0, "foaming_factor": 0.75},
        },
    )
    outs1 = ab1.solve({"vapor_feed": gas, "liquid_feed": liq}, thermo)
    outs2 = ab2.solve({"vapor_feed": gas, "liquid_feed": liq}, thermo)
    assert ab1.results["converged"] is True
    assert ab2.results["converged"] is True
    assert ab2.results["hydraulics"]["foaming_factor"] == pytest.approx(0.75)
    assert ab2.results["hydraulics"]["flood_gas_flow_kg_s"] == pytest.approx(
        0.75 * ab1.results["hydraulics"]["flood_gas_flow_kg_s"], rel=0.05
    )
    # NH3 is strongly absorbed into liquid while CO stays mostly in vapor
    assert outs2["liquid_out"].molar_flows["NH3"] > 0.04
    assert outs2["vapor_out"].molar_flows["CO"] > 16.9
