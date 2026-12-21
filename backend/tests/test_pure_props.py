"""Tests for pure-component thermophysical correlations."""

from __future__ import annotations

import math

import pytest

from chemsim.core import COMPONENT_DATABANK, C_to_K
from chemsim.thermo.pure_props import h_ig, h_liq_pure, liquid_density, psat


def test_water_vapor_pressure_nist():
    """Verify DIPPR 101 water Psat against standard steam table values."""
    # 25 C: 3.169 kPa; 40 C: 7.385 kPa; 100 C: 101.325 kPa
    p25 = psat("H2O", C_to_K(25.0))
    p40 = psat("H2O", C_to_K(40.0))
    p100 = psat("H2O", C_to_K(100.0))
    assert abs(p25 - 3169.0) / 3169.0 < 0.01
    assert abs(p40 - 7385.0) / 7385.0 < 0.01
    assert abs(p100 - 101325.0) / 101325.0 < 0.005


def test_mea_vapor_pressure():
    """Verify MEA normal boiling point (~170.8 C) and low volatility at 40 C."""
    p40 = psat("MEA", C_to_K(40.0))
    p_bp = psat("MEA", C_to_K(170.8))
    assert 100.0 < p40 < 250.0  # ~166 Pa at 40 C
    assert abs(p_bp - 101325.0) / 101325.0 < 0.02


def test_water_enthalpy_of_vaporization():
    """Verify water latent heat at 25 C (44.01 kJ/mol) and 100 C (~40.66 kJ/mol)."""
    dh_25 = h_ig("H2O", C_to_K(25.0)) - h_liq_pure("H2O", C_to_K(25.0))
    dh_100 = h_ig("H2O", C_to_K(100.0)) - h_liq_pure("H2O", C_to_K(100.0))
    assert abs(dh_25 - 44010.0) < 5.0
    assert 39500.0 < dh_100 < 42000.0


def test_30wt_mea_liquid_density():
    """Verify density of pure water and 30 wt% aqueous MEA at 25 C and 40 C."""
    rho_h2o_25 = liquid_density(C_to_K(25.0), {"H2O": 1.0})
    assert abs(rho_h2o_25 - 997.07) < 0.5

    # 30 wt% MEA: 300 g MEA (4.911 mol) + 700 g H2O (38.856 mol)
    mea_30 = {"MEA": 0.30 / COMPONENT_DATABANK["MEA"].mw, "H2O": 0.70 / COMPONENT_DATABANK["H2O"].mw}
    rho_40 = liquid_density(C_to_K(40.0), mea_30)
    assert 985.0 < rho_40 < 1015.0  # ~995 kg/m3


def test_nonvolatile_electrolytes_zero_psat():
    """Strong electrolytes must have zero vapor pressure."""
    assert psat("K2CO3", C_to_K(120.0)) == 0.0
    assert psat("NaOH", C_to_K(120.0)) == 0.0
