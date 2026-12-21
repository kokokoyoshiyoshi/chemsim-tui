"""Tests verifying Numba-accelerated kernels match pure-Python fallback to machine precision."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from chemsim.thermo import create_property_package, get_system
from chemsim.thermo import enrtl as enrtl_mod
from chemsim.thermo import kent_eisenberg as ke_mod
from chemsim.thermo._numba_kernels import HAS_NUMBA


def test_numba_vs_python_parity_enrtl_and_ke(monkeypatch):
    """Numba kernels and pure-Python fallback must produce identical activity & speciation."""
    if not HAS_NUMBA:
        pytest.skip("Optional [fast] numba dependency not installed")

    sys_obj = get_system("TOY_AMINE_A_CO2")
    n_liq = {"H2O": 40.0, "ToyAmineA": 5.0, "CO2": 2.0, "N2": 0.0, "O2": 0.0}

    # 1. Run with Numba enabled
    pkg_numba = create_property_package(sys_obj, "enrtl")
    spec_numba = pkg_numba.speciate(313.15, n_liq)
    peq_numba = pkg_numba.equilibrium_partial_pressures(313.15, n_liq, spec=spec_numba)
    h_numba = pkg_numba.liquid_enthalpy(313.15, n_liq, spec=spec_numba)

    # 2. Run with pure-Python fallback forced via monkeypatch
    monkeypatch.setattr(enrtl_mod, "HAS_NUMBA", False)
    monkeypatch.setattr(ke_mod, "HAS_NUMBA", False)
    pkg_py = create_property_package(sys_obj, "enrtl")
    spec_py = pkg_py.speciate(313.15, n_liq)
    peq_py = pkg_py.equilibrium_partial_pressures(313.15, n_liq, spec=spec_py)
    h_py = pkg_py.liquid_enthalpy(313.15, n_liq, spec=spec_py)

    assert abs(spec_numba.pH - spec_py.pH) < 1.0e-10
    assert abs(peq_numba["CO2"] - peq_py["CO2"]) / max(peq_py["CO2"], 1.0) < 1.0e-10
    assert abs(h_numba - h_py) / max(abs(h_py), 1.0) < 1.0e-10
    for k, v in spec_py.activity_coefficients.items():
        assert abs(spec_numba.activity_coefficients[k] - v) < 1.0e-10


def test_disable_numba_env_fallback():
    """Setting CHEMSIM_DISABLE_NUMBA=1 must cleanly fall back to pure Python."""
    env = dict(os.environ)
    env["CHEMSIM_DISABLE_NUMBA"] = "1"
    env["CHEMSIM_DATAPACKS"] = "synthetic_demo"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from chemsim.thermo._numba_kernels import HAS_NUMBA; "
                "assert HAS_NUMBA is False; "
                "from chemsim.flowsheet import get_preset, FlowsheetSolver; "
                "res = FlowsheetSolver(get_preset('toy_absorber_only')).solve(); "
                "assert res.converged"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
