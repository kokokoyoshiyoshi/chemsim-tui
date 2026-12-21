"""Tests for Kent-Eisenberg VLE, speciation, enthalpy, and flash solvers."""

from __future__ import annotations

import math

import pytest

from chemsim.core import COMPONENT_DATABANK, C_to_K, bar_to_Pa
from chemsim.thermo import KentEisenbergPackage, get_system, list_systems


def _mea_30wt_flows(alpha: float) -> dict[str, float]:
    """Build 1 kg-basis 30 wt% MEA + H2O flows at given CO2 loading alpha."""
    n_mea = 0.30 / COMPONENT_DATABANK["MEA"].mw
    n_h2o = 0.70 / COMPONENT_DATABANK["H2O"].mw
    return {"H2O": n_h2o, "MEA": n_mea, "CO2": alpha * n_mea, "N2": 0.0, "O2": 0.0}


def test_mea_vle_isotherms_against_jou_1995():
    """Verify 30 wt% MEA P_CO2 isotherms match Jou et al. (1995) physical trends and ranges."""
    thermo = KentEisenbergPackage(get_system("MEA_CO2"))

    # 40 C isotherm: alpha = 0.25 -> ~0.01-0.06 kPa; alpha = 0.50 -> ~2-15 kPa
    p40_25 = thermo.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.25))["CO2"] / 1e3
    p40_45 = thermo.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.45))["CO2"] / 1e3
    p40_50 = thermo.equilibrium_partial_pressures(C_to_K(40.0), _mea_30wt_flows(0.50))["CO2"] / 1e3
    assert 0.005 < p40_25 < 0.08
    assert 0.3 < p40_45 < 3.0
    assert 2.0 < p40_50 < 15.0
    assert p40_25 < p40_45 < p40_50

    # 120 C isotherm: alpha = 0.25 -> ~15-50 kPa; alpha = 0.35 -> ~80-220 kPa; alpha = 0.45 -> ~300-700 kPa
    p120_25 = thermo.equilibrium_partial_pressures(C_to_K(120.0), _mea_30wt_flows(0.25))["CO2"] / 1e3
    p120_35 = thermo.equilibrium_partial_pressures(C_to_K(120.0), _mea_30wt_flows(0.35))["CO2"] / 1e3
    p120_45 = thermo.equilibrium_partial_pressures(C_to_K(120.0), _mea_30wt_flows(0.45))["CO2"] / 1e3
    assert 15.0 < p120_25 < 50.0
    assert 80.0 < p120_35 < 220.0
    assert 300.0 < p120_45 < 700.0
    assert p120_25 > p40_25 * 500.0


def test_heat_of_absorption_clausius_and_enthalpy():
    """Verify MEA heat of absorption (~75-92 kJ/mol) from both VLE slope and liquid enthalpy."""
    thermo = KentEisenbergPackage(get_system("MEA_CO2"))
    flows_lo = _mea_30wt_flows(0.28)
    flows_hi = _mea_30wt_flows(0.32)

    # 1. Enthalpy difference method at 40 C
    T = C_to_K(40.0)
    h_lo = thermo.liquid_enthalpy(T, flows_lo)
    h_hi = thermo.liquid_enthalpy(T, flows_hi)
    dn_co2 = flows_hi["CO2"] - flows_lo["CO2"]
    dh_abs = (h_hi - h_lo) / dn_co2  # J/mol CO2 (relative to CO2 ideal gas at T_REF)
    # Note: h_ig(CO2, 40C) is ~ +560 J/mol
    assert -92000.0 < dh_abs < -74000.0

    # 2. Clausius-Clapeyron check on VLE at alpha = 0.30 between 40 C and 60 C
    # d(ln P)/d(1/T) = +DeltaH_abs / R -> DeltaH_abs = R * ln(p2/p1) / (1/T2 - 1/T1) < 0
    T1, T2 = C_to_K(40.0), C_to_K(60.0)
    f30 = _mea_30wt_flows(0.30)
    p1 = thermo.equilibrium_partial_pressures(T1, f30)["CO2"]
    p2 = thermo.equilibrium_partial_pressures(T2, f30)["CO2"]
    dh_cc = 8.31446 * math.log(p2 / p1) / (1.0 / T2 - 1.0 / T1)
    assert -98000.0 < dh_cc < -70000.0


def test_all_seven_systems_speciation_electroneutrality_and_mass_balance():
    """Verify exact charge neutrality (< 1e-11) and mass conservation across all aqueous CO2 systems."""
    for sys in list_systems():
        if "H2O" not in sys.components or "CO2" not in sys.components:
            continue
        if not sys.amines and not sys.strong_electrolytes:
            continue
        pkg = KentEisenbergPackage(sys)
        n_liq = {c: 0.0 for c in sys.components}
        n_liq["H2O"] = 40.0
        n_liq["CO2"] = 1.5
        for a in sys.amines:
            n_liq[a.component_name] = 4.0
        for ag in sys.acid_gases:
            if ag != "CO2" and ag in n_liq:
                n_liq[ag] = 0.2
        for el in sys.strong_electrolytes:
            n_liq[el] = 1.5

        spec = pkg.speciate(C_to_K(40.0), n_liq)
        c = spec.concentrations
        V_L = spec.liquid_volume_L
        assert V_L > 0.0
        assert 6.5 < spec.pH < 13.5

        # Electroneutrality check
        pos = c["H+"] + c.get("K+", 0.0) + c.get("Na+", 0.0)
        neg = (
            c["OH-"]
            + c["HCO3-"]
            + 2.0 * c["CO3^2-"]
            + c.get("HS-", 0.0)
            + 2.0 * c.get("S2-", 0.0)
            + c.get("HSO3-", 0.0)
            + 2.0 * c.get("SO3^2-", 0.0)
            + c.get("Cl-", 0.0)
        )
        for a in sys.amines:
            am = a.component_name
            pos += c.get(f"{am}H+", 0.0) + 2.0 * c.get(f"{am}H2^2+", 0.0)
            neg += c.get(f"{am}COO-", 0.0) + 2.0 * c.get(f"{am}(COO-)2", 0.0)
        assert abs(pos - neg) < 1.0e-11, f"Charge imbalance in {sys.id}: {pos} vs {neg}"

        # Carbon & Amine mass balance
        c_carb_species = c["CO2"] + c["HCO3-"] + c["CO3^2-"] + sum(
            c.get(f"{a.component_name}COO-", 0.0)
            + c.get(f"H+{a.component_name}COO-", 0.0)
            + 2.0 * c.get(f"{a.component_name}(COO-)2", 0.0)
            for a in sys.amines
        )
        c_co2_expected = (n_liq["CO2"] + n_liq.get("K2CO3", 0.0)) / V_L
        assert abs(c_carb_species - c_co2_expected) < 1.0e-11

        for a in sys.amines:
            am = a.component_name
            m_tot = (
                c.get(am, 0.0)
                + c.get(f"{am}H+", 0.0)
                + c.get(f"{am}H2^2+", 0.0)
                + c.get(f"{am}COO-", 0.0)
                + c.get(f"H+{am}COO-", 0.0)
                + c.get(f"{am}(COO-)2", 0.0)
            )
            assert abs(m_tot - n_liq[am] / V_L) < 1.0e-11


def test_zero_amine_water_speciation():
    """Speciation must handle pure water / carbonic acid with zero amine (condenser liquid)."""
    pkg = KentEisenbergPackage(get_system("MEA_CO2"))
    spec = pkg.speciate(C_to_K(40.0), {"H2O": 10.0, "CO2": 0.01, "MEA": 0.0})
    assert 3.0 < spec.pH < 5.5
    assert abs(spec.concentrations["H+"] - (spec.concentrations["OH-"] + spec.concentrations["HCO3-"] + 2 * spec.concentrations["CO3^2-"])) < 1e-11


def test_flash_tp_and_ph_consistency():
    """Verify flash_TP and flash_PH round-trip temperature, mass, and enthalpy closure."""
    pkg = KentEisenbergPackage(get_system("MEA_CO2"))
    # Subcooled liquid
    lean = {"H2O": 356.0, "MEA": 45.0, "CO2": 10.8, "N2": 0.0, "O2": 0.0}
    res_liq = pkg.flash_TP(C_to_K(40.0), bar_to_Pa(1.1), lean)
    assert res_liq.vapor_fraction == 0.0
    res_liq_ph = pkg.flash_PH(bar_to_Pa(1.1), res_liq.enthalpy, lean)
    assert abs(res_liq_ph.T - res_liq.T) < 1.0e-5

    # Two-phase heated rich solvent
    rich = {"H2O": 356.0, "MEA": 45.0, "CO2": 22.0, "N2": 0.0, "O2": 0.0}
    res_2p = pkg.flash_TP(C_to_K(105.0), bar_to_Pa(2.2), rich)
    assert 0.0 < res_2p.vapor_fraction < 0.1
    assert res_2p.converged
    for c in rich:
        assert abs(res_2p.vapor_flows[c] + res_2p.liquid_flows[c] - rich[c]) < 1.0e-10
    res_2p_ph = pkg.flash_PH(bar_to_Pa(2.2), res_2p.enthalpy, rich)
    assert abs(res_2p_ph.T - res_2p.T) < 1.0e-4

    # Pure vapor flue gas
    flue = {"N2": 77.0, "CO2": 12.0, "H2O": 6.0, "O2": 5.0, "MEA": 0.0}
    res_vap = pkg.flash_TP(C_to_K(40.0), bar_to_Pa(1.05), flue)
    assert res_vap.vapor_fraction == 1.0


@pytest.mark.parametrize("sys_id", ["NAOH_CO2", "K2CO3_CO2"])
def test_flash_tp_nonvolatile_system_pure_vapor_and_two_phase(sys_id: str, monkeypatch):
    """Non-volatile electrolyte systems (K=0) must not ZeroDivisionError when flashing vapor-only feeds."""
    import chemsim.thermo.kent_eisenberg as ke_mod
    from chemsim.thermo import ElectrolyteNRTLPackage

    flue = {"N2": 75.0, "O2": 6.0, "CO2": 12.0, "H2O": 6.9}
    sys_obj = get_system(sys_id)

    # 1. Kent-Eisenberg (default Numba path)
    pkg_ke = KentEisenbergPackage(sys_obj)
    res_vap = pkg_ke.flash_TP(C_to_K(150.0), bar_to_Pa(1.05), flue)
    assert res_vap.converged
    assert res_vap.vapor_fraction == pytest.approx(1.0, abs=1.0e-9)

    # 2. Wet gas below dew point (two-phase with zero non-volatile component)
    res_2p = pkg_ke.flash_TP(C_to_K(30.0), bar_to_Pa(1.05), flue)
    assert res_2p.converged
    assert 0.9 < res_2p.vapor_fraction < 1.0

    # 3. Electrolyte-NRTL (uses Python Rachford-Rice fallback)
    pkg_enrtl = ElectrolyteNRTLPackage(sys_obj)
    res_enrtl = pkg_enrtl.flash_TP(C_to_K(150.0), bar_to_Pa(1.05), flue)
    assert res_enrtl.converged
    assert res_enrtl.vapor_fraction == pytest.approx(1.0, abs=1.0e-9)

    # 4. Pure-Python Kent-Eisenberg fallback (HAS_NUMBA = False)
    monkeypatch.setattr(ke_mod, "HAS_NUMBA", False)
    pkg_py = KentEisenbergPackage(sys_obj)
    res_py = pkg_py.flash_TP(C_to_K(150.0), bar_to_Pa(1.05), flue)
    assert res_py.converged
    assert res_py.vapor_fraction == pytest.approx(1.0, abs=1.0e-9)
