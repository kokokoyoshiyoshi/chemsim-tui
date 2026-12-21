"""Tests for multi-stage MESH Stripper column under all reboiler specs."""

from __future__ import annotations

import pytest

from chemsim.core import MaterialStream, C_to_K, bar_to_Pa
from chemsim.thermo import KentEisenbergPackage, get_system
from chemsim.units import Stripper


@pytest.mark.parametrize(
    "spec,extra",
    [
        ("duty", {"reboiler_duty": 1.85e6}),
        ("bottoms_temp", {"reboiler_temp": C_to_K(120.0)}),
        ("lean_loading", {"target_lean_loading": 0.24}),
    ],
)
def test_mea_stripper_specs_and_balances(spec, extra):
    """Stripper must converge across all 3 reboiler specs and produce high-purity CO2 overhead."""
    thermo = KentEisenbergPackage(get_system("MEA_CO2"))
    rich = MaterialStream(
        "RichHeated",
        T=C_to_K(105.0),
        P=bar_to_Pa(2.2),
        molar_flows={"H2O": 356.0, "MEA": 45.0, "CO2": 21.5, "N2": 0.0, "O2": 0.0},
    )
    thermo.update_stream(rich)

    st = Stripper("Stripper", {"n_stages": 8, "reboiler_spec": spec, **extra})
    out = st.solve({"liquid_feed": rich}, thermo)

    assert st.results["converged"]
    assert 0.16 <= st.results["lean_loading"] <= 0.30
    assert 112.0 <= st.results["bottom_T_C"] <= 126.0
    assert out["vapor_out"].mole_fractions("vapor")["CO2"] > 0.90

    if spec == "bottoms_temp":
        assert abs(st.results["bottom_T_C"] - 120.0) < 1.0e-3
    elif spec == "lean_loading":
        assert abs(st.results["lean_loading"] - 0.24) < 1.0e-4

    for c in thermo.system.components:
        m_in = rich.molar_flows[c]
        m_out = out["vapor_out"].molar_flows[c] + out["liquid_out"].molar_flows[c]
        assert abs(m_in - m_out) < 1.0e-7

    e_in = rich.enthalpy + st.results["Q_cond_W"] + st.results["Q_reb_W"]
    e_out = out["vapor_out"].enthalpy + out["liquid_out"].enthalpy
    assert abs(e_in - e_out) / max(abs(e_in), 1.0) < 1.0e-5
