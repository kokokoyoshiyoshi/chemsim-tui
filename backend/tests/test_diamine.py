"""Unit tests for multi-site diamine speciation, e-NRTL coupling, and serialization."""

from __future__ import annotations

import math

import pytest

from chemsim.core.components import AmineSpec, ChemicalSystem, Component, register_component
from chemsim.databank.datapack import ensure_bootstrapped
from chemsim.databank.store import amine_spec_from_dict, amine_spec_to_dict
from chemsim.thermo import create_property_package
from chemsim.thermo.enrtl import _species_charge


def _make_synthetic_diamine_system() -> ChemicalSystem:
    """Create a purely synthetic diamine system (no literature constants) for testing."""
    ensure_bootstrapped()
    comp = Component(
        name="TOY_DIAMINE",
        formula="C4H10N2",
        mw=0.086,
        role="amine",
        volatile=True,
        cp_ig_coeffs=(15.0, 0.4, -2.0e-4, 4.0e-8),
        cp_liq_coeffs=(180.0, 0.3),
        dh_vap_ref=60000.0,
        psat_model="dippr101",
        psat_params=(110.0, -10500.0, -12.5, 0.0),
        density_model="linear",
        density_params=(1200.0, -2.0),
        is_custom=True,
    )
    register_component(comp)

    diamine = AmineSpec(
        component_name="TOY_DIAMINE",
        protonation_lnK_coeffs=(-5.0, -5200.0, 0.0, 0.0),  # pKa1 ~ 9.7 at 25 C
        forms_carbamate=True,
        carbamate_lnK_coeffs=(6.5, -3000.0, 0.0, 0.0),  # monocarbamate
        dh_abs_carbamate=-70000.0,
        dh_abs_bicarbonate=-58000.0,
        valence=2,
        protonation2_lnK_coeffs=(-3.0, -3000.0, 0.0, 0.0),  # pKa2 ~ 5.7 at 25 C
        zwitterion_lnK_coeffs=(-4.5, -5000.0, 0.0, 0.0),  # pKa(H+BCOO-) ~ 9.2 at 25 C
        dicarbamate_lnK_coeffs=(7.5, -2700.0, 0.0, 0.0),  # dicarbamate hydrolysis
        dh_abs_dicarbamate=-65000.0,
        enrtl_true_K_coeffs={
            "protonation": (-5.0, -5200.0, 0.0, 0.0),
            "protonation2": (-3.0, -3000.0, 0.0, 0.0),
            "carbamate": (6.5, -3000.0, 0.0, 0.0),
            "zwitterion": (-4.5, -5000.0, 0.0, 0.0),
            "dicarbamate": (7.5, -2700.0, 0.0, 0.0),
        },
    )
    return ChemicalSystem(
        id="TOY_DIAMINE_CO2",
        name="Synthetic Diamine CO2 System",
        description="Test-only synthetic diamine system.",
        components=["H2O", "CO2", "TOY_DIAMINE", "N2"],
        amines=[diamine],
        acid_gases=["CO2"],
        default_solvent_wt_frac=0.20,
        primary_amine="TOY_DIAMINE",
        equilibria_id="default",
        enrtl_params={
            "alpha": 0.2,
            "rho_pdh": 14.9,
            "dielectric_water": [78.5, 31000.0, 298.15],
            "tau": {
                "H2O|electrolyte": [8.0, 0.0],
                "electrolyte|H2O": [-4.0, 0.0],
                "CO2|electrolyte": [6.0, 0.0],
                "electrolyte|CO2": [-3.0, 0.0],
            },
        },
        is_custom=True,
    )


def test_diamine_species_charges():
    assert _species_charge("TOY_DIAMINE", []) == 0
    assert _species_charge("TOY_DIAMINEH+", []) == 1
    assert _species_charge("TOY_DIAMINEH2^2+", []) == 2
    assert _species_charge("TOY_DIAMINECOO-", []) == -1
    assert _species_charge("H+TOY_DIAMINECOO-", []) == 0
    assert _species_charge("TOY_DIAMINE(COO-)2", []) == -2


def test_diamine_spec_serialization_roundtrip():
    sys_d = _make_synthetic_diamine_system()
    spec = sys_d.amines[0]
    assert spec.is_diamine is True
    raw = amine_spec_to_dict(spec)
    rebuilt = amine_spec_from_dict(raw)
    assert rebuilt == spec
    assert rebuilt.is_diamine is True
    assert rebuilt.valence == 2
    assert rebuilt.protonation2_lnK_coeffs == spec.protonation2_lnK_coeffs
    assert rebuilt.zwitterion_lnK_coeffs == spec.zwitterion_lnK_coeffs
    assert rebuilt.dicarbamate_lnK_coeffs == spec.dicarbamate_lnK_coeffs
    assert rebuilt.dh_abs_dicarbamate == spec.dh_abs_dicarbamate


@pytest.mark.parametrize("package_name", ["kent_eisenberg", "enrtl"])
@pytest.mark.parametrize("loading", [0.0, 0.25, 0.65, 1.05])
def test_diamine_mass_carbon_and_charge_balances(package_name: str, loading: float):
    sys_d = _make_synthetic_diamine_system()
    pkg = create_property_package(sys_d, package_name)
    T = 313.15
    n_am = 2.0
    n_co2 = loading * n_am
    n_liq = {"H2O": 40.0, "TOY_DIAMINE": n_am, "CO2": n_co2, "N2": 0.0}

    sp = pkg.speciate(T, n_liq)
    c = sp.concentrations
    V = sp.liquid_volume_L
    assert V > 0.0

    # All 6 diamine species should be present in concentrations
    am = "TOY_DIAMINE"
    for key in (am, f"{am}H+", f"{am}H2^2+", f"{am}COO-", f"H+{am}COO-", f"{am}(COO-)2"):
        assert key in c
        assert c[key] >= 0.0

    # 1. Amine mass balance
    c_am_sum = (
        c[am]
        + c[f"{am}H+"]
        + c[f"{am}H2^2+"]
        + c[f"{am}COO-"]
        + c[f"H+{am}COO-"]
        + c[f"{am}(COO-)2"]
    )
    assert c_am_sum * V == pytest.approx(n_am, rel=1e-9, abs=1e-10)

    # 2. Carbon mass balance (dicarbamate carries 2 CO2 per mole!)
    c_co2_sum = (
        c["CO2"]
        + c["HCO3-"]
        + c["CO3^2-"]
        + c[f"{am}COO-"]
        + c[f"H+{am}COO-"]
        + 2.0 * c[f"{am}(COO-)2"]
    )
    assert c_co2_sum * V == pytest.approx(n_co2, rel=1e-8, abs=1e-10)

    # 3. Electroneutrality (zwitterion H+BCOO- has charge 0)
    pos = c["H+"] + c[f"{am}H+"] + 2.0 * c[f"{am}H2^2+"]
    neg = (
        c["OH-"]
        + c["HCO3-"]
        + 2.0 * c["CO3^2-"]
        + c[f"{am}COO-"]
        + 2.0 * c[f"{am}(COO-)2"]
    )
    assert abs(pos - neg) < 1e-8

    # At non-zero loading, zwitterion and dicarbamate should actually populate
    if loading >= 0.25:
        assert c[f"H+{am}COO-"] > 1e-4
        assert c[f"{am}(COO-)2"] > 1e-4
    # At high loading (>1.0), diprotonated BH2^2+ should also be non-trivial
    if loading >= 1.0:
        assert c[f"{am}H2^2+"] > 1e-6


def test_diamine_ke_equilibrium_relations_and_enthalpy():
    sys_d = _make_synthetic_diamine_system()
    pkg = create_property_package(sys_d, "kent_eisenberg")
    T = 313.15
    n_liq = {"H2O": 40.0, "TOY_DIAMINE": 2.0, "CO2": 1.2, "N2": 0.0}
    sp = pkg.speciate(T, n_liq)
    c = sp.concentrations
    am = "TOY_DIAMINE"
    spec = sys_d.amines[0]

    def _eval_k(coeffs):
        return math.exp(coeffs[0] + coeffs[1] / T + coeffs[2] * math.log(T) + coeffs[3] * T)

    assert (c[am] * c["H+"] / c[f"{am}H+"]) == pytest.approx(
        _eval_k(spec.protonation_lnK_coeffs), rel=1e-8
    )
    assert (c[f"{am}H+"] * c["H+"] / c[f"{am}H2^2+"]) == pytest.approx(
        _eval_k(spec.protonation2_lnK_coeffs), rel=1e-8
    )
    assert (c[am] * c["HCO3-"] / c[f"{am}COO-"]) == pytest.approx(
        _eval_k(spec.carbamate_lnK_coeffs), rel=1e-8
    )
    assert (c[f"{am}COO-"] * c["H+"] / c[f"H+{am}COO-"]) == pytest.approx(
        _eval_k(spec.zwitterion_lnK_coeffs), rel=1e-8
    )
    assert (c[f"{am}COO-"] * c["HCO3-"] / c[f"{am}(COO-)2"]) == pytest.approx(
        _eval_k(spec.dicarbamate_lnK_coeffs), rel=1e-8
    )

    # Loaded liquid enthalpy should be lower (exothermic) than unloaded liquid enthalpy
    h_unloaded = pkg.liquid_enthalpy(T, {"H2O": 40.0, "TOY_DIAMINE": 2.0, "CO2": 0.0, "N2": 0.0})
    h_loaded = pkg.liquid_enthalpy(T, n_liq, spec=sp)
    assert h_loaded < h_unloaded - 50000.0
