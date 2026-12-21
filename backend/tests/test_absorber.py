"""Tests for multi-stage MESH Absorber column."""

from __future__ import annotations

from chemsim.core import MaterialStream, C_to_K, bar_to_Pa
from chemsim.thermo import KentEisenbergPackage, get_system
from chemsim.units import Absorber


def test_mea_absorber_bulge_capture_and_balances():
    """MEA absorber must capture ~85-95% CO2, show thermal bulge, and close mass/energy balances."""
    thermo = KentEisenbergPackage(get_system("MEA_CO2"))
    flue = MaterialStream(
        "FlueGas",
        T=C_to_K(40.0),
        P=bar_to_Pa(1.05),
        molar_flows={"N2": 77.0, "CO2": 12.0, "H2O": 6.0, "O2": 5.0, "MEA": 0.0},
    )
    lean = MaterialStream(
        "LeanSolvent",
        T=C_to_K(40.0),
        P=bar_to_Pa(1.10),
        molar_flows={"H2O": 356.0, "MEA": 45.0, "CO2": 10.8, "N2": 0.0, "O2": 0.0},
    )
    thermo.update_stream(flue)
    thermo.update_stream(lean)

    ab = Absorber("Absorber", {"n_stages": 10, "P_top": bar_to_Pa(1.01), "P_bot": bar_to_Pa(1.05)})
    out = ab.solve({"liquid_feed": lean, "vapor_feed": flue}, thermo)

    assert ab.results["converged"]
    assert 0.80 <= ab.results["co2_capture_rate"] <= 0.96
    # Classic exothermic MEA temperature bulge (> 10 K above inlet temperatures)
    assert ab.results["max_T_C"] > 55.0

    # Mass & energy closure
    for c in thermo.system.components:
        m_in = flue.molar_flows[c] + lean.molar_flows[c]
        m_out = out["vapor_out"].molar_flows[c] + out["liquid_out"].molar_flows[c]
        assert abs(m_in - m_out) < 1.0e-7

    e_in = flue.enthalpy + lean.enthalpy
    e_out = out["vapor_out"].enthalpy + out["liquid_out"].enthalpy
    assert abs(e_in - e_out) / max(abs(e_in), 1.0) < 1.0e-5
