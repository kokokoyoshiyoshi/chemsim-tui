"""Comprehensive tests for data parsing, parameter fitting, and custom solvent persistence."""

from __future__ import annotations

import math

import pytest

from chemsim.core import COMPONENT_DATABANK, AmineSpec, ChemicalSystem, Component, MaterialStream, C_to_K, bar_to_Pa
from chemsim.databank import delete_custom_system, load_custom_databank, save_custom_system
from chemsim.fitting import (
    convert_dft_or_pka,
    fit_absorption_heat,
    fit_column_murphree_efficiency,
    fit_pure_component_bundle,
    fit_vle_kent_eisenberg,
    get_fitting_samples,
    parse_table,
)
from chemsim.thermo import KentEisenbergPackage, SYSTEM_REGISTRY, get_system
from chemsim.units import Absorber


def test_parse_table_aliases_and_units():
    """Parser must normalize TSV, unit conversions (K, bar, g/cm3, kJ/kg/K), and aliases."""
    tsv = """# comment line
T_K\twt%\tloading\tP_CO2_bar\trho_g_cm3\tCp_kJ_kg_K
313.15\t30\t0.25\t0.01\t0.934\t2.41
353.15\t30\t0.50\t1.20\t0.891\t2.70
"""
    rows = parse_table(tsv, mw_g_mol=89.14)
    assert len(rows) == 2
    assert abs(rows[0]["T_C"] - 40.0) < 1e-6
    assert abs(rows[0]["wt_frac"] - 0.30) < 1e-6
    assert abs(rows[0]["P_kPa"] - 1.0) < 1e-6
    assert abs(rows[0]["rho_kg_m3"] - 934.0) < 1e-6
    assert abs(rows[0]["Cp_J_mol_K"] - 2.41 * 89.14) < 1e-4


def test_vle_fitting_mea_and_amp_and_single_temp_warning():
    """VLE fitter must recover low AARD% on both carbamate (MEA) and non-carbamate (AMP) amines."""
    samples = get_fitting_samples()

    mea_fit = fit_vle_kent_eisenberg(
        amine_name="MEA_FIT",
        mw_g_mol=samples["mea_jou1995_vle"]["mw_g_mol"],
        forms_carbamate=True,
        csv_text=samples["mea_jou1995_vle"]["csv_text"],
    )
    assert mea_fit["metrics"]["aard_pct"] < 15.0
    assert mea_fit["metrics"]["r2_log"] > 0.98
    assert mea_fit["carbamate_lnK_coeffs"] is not None

    amp_fit = fit_vle_kent_eisenberg(
        amine_name="AMP_FIT",
        mw_g_mol=samples["amp_vle"]["mw_g_mol"],
        forms_carbamate=False,
        csv_text=samples["amp_vle"]["csv_text"],
    )
    assert amp_fit["metrics"]["aard_pct"] < 12.0
    assert amp_fit["metrics"]["r2_log"] > 0.98
    assert amp_fit["carbamate_lnK_coeffs"] is None
    assert 9.2 < amp_fit["pKa_25C"] < 10.2
    assert -75.0 < amp_fit["estimated_dh_abs_kJ_mol"] < -45.0

    # Single-temperature dataset should warn cleanly and still converge
    single_csv = "T_C,wt_pct,alpha,P_CO2_kPa\n40,30,0.10,0.123\n40,30,0.25,1.15\n40,30,0.40,3.58\n"
    s_fit = fit_vle_kent_eisenberg(
        amine_name="AMP_1T",
        mw_g_mol=89.14,
        forms_carbamate=False,
        csv_text=single_csv,
    )
    assert len(s_fit["warnings"]) >= 1
    assert s_fit["metrics"]["aard_pct"] < 15.0


def test_absorption_heat_fitter():
    """Calorimetry fitter must recover MEA carbamate/bicarbonate absorption enthalpies."""
    samples = get_fitting_samples()
    res = fit_absorption_heat(
        amine_name="MEA",
        mw_g_mol=61.083,
        forms_carbamate=True,
        system_id="MEA_CO2",
        csv_text=samples["mea_heat_of_absorption"]["csv_text"],
    )
    assert res["sign_flipped_exothermic"] is True
    assert -92000.0 < res["dh_abs_carbamate_J_mol"] < -78000.0
    assert -75000.0 < res["dh_abs_bicarbonate_J_mol"] < -45000.0
    assert res["metrics"]["rmse_kJ_mol"] < 3.0


def test_pure_component_fitter_bundle():
    """Pure property fitter must fit Psat, Tb, dh_vap_ref, density, and Cp."""
    samples = get_fitting_samples()["amp_pure_props"]
    res = fit_pure_component_bundle(
        name="AMP_P",
        mw_g_mol=samples["mw_g_mol"],
        formula=samples["formula"],
        psat_csv=samples["psat_csv"],
        density_csv=samples["density_csv"],
        cp_csv=samples["cp_csv"],
    )
    assert 160.0 < res["psat"]["normal_boiling_point_C"] < 170.0
    assert 45000.0 < res["component"]["dh_vap_ref"] < 80000.0
    assert abs(res["component"]["density_params"][0] - 934.0) < 1.5
    assert abs(res["component"]["cp_liq_coeffs"][0] - 215.0) < 1.0


def test_dft_and_pka_converter():
    """DFT/pKa converter must support multi-T pKa(T), single-T dG/dH, and mole-fraction basis."""
    samples = get_fitting_samples()["amp_dft_pka"]
    res_tbl = convert_dft_or_pka(csv_text=samples["csv_text"])
    assert abs(res_tbl["pKa_25C"] - 9.72) < 0.03
    assert 42.0 < res_tbl["dH_deprot_kJ_mol"] < 55.0
    assert res_tbl["r2"] > 0.999

    # Single-T dG/dH mode (deprotonation BH+ -> B + H+: dG = +55.5 kJ/mol, dH = +48.0 kJ/mol)
    res_single = convert_dft_or_pka(T_C=25.0, dG_kJ_mol=55.5, dH_kJ_mol=48.0)
    assert abs(res_single["pKa_25C"] - (55500.0 / (8.3144626 * 298.15 * math.log(10.0)))) < 0.01

    # Mole fraction basis shift = +ln(55.508)
    res_xf = convert_dft_or_pka(T_C=25.0, pKa=9.72, dH_kJ_mol=48.0, basis="mole_fraction")
    res_mol = convert_dft_or_pka(T_C=25.0, pKa=9.72, dH_kJ_mol=48.0, basis="molarity")
    diff_lnK = (res_xf["protonation_lnK_coeffs"][0] - res_mol["protonation_lnK_coeffs"][0])
    assert abs(diff_lnK - math.log(55.508)) < 1e-6


def test_column_murphree_reverse_fit():
    """Column efficiency fitter must recover true E_MV_CO2 = 0.30 from pilot/absorber output."""
    samples = get_fitting_samples()["pilot_absorber_output"]
    res = fit_column_murphree_efficiency(
        system_id="MEA_CO2",
        n_stages=10,
        P_top_bar=1.01,
        P_bot_bar=1.05,
        target_capture_pct=samples["target_capture_pct"],
        stage_profile_csv=samples["csv_text"],
    )
    assert abs(res["murphree_eff"]["CO2"] - 0.30) < 0.02
    assert res["rmse_T_C"] < 0.5


def test_custom_databank_persistence_and_simulation(tmp_path, monkeypatch):
    """Saved custom solvent must persist, reload, run VLE + Absorber, and delete cleanly."""
    db_file = tmp_path / "custom_db.json"
    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(db_file))

    samples = get_fitting_samples()
    amp_vle = fit_vle_kent_eisenberg(
        amine_name="AMP_TEST",
        mw_g_mol=89.14,
        forms_carbamate=False,
        csv_text=samples["amp_vle"]["csv_text"],
    )
    comp = Component(
        name="AMP_TEST",
        formula="C4H11NO",
        mw=0.08914,
        role="amine",
        volatile=True,
        cp_liq_coeffs=(215.0, 0.48),
        dh_vap_ref=64000.0,
        psat_model="dippr101",
        psat_params=(155.0, -14000.0, -18.5, 0.0),
        density_model="linear",
        density_params=(934.0, -0.78),
        is_custom=True,
    )
    sys_custom = ChemicalSystem(
        id="AMP_TEST_CO2",
        name="CO2 / H2O / AMP_TEST",
        description="Test custom AMP system",
        components=["H2O", "CO2", "AMP_TEST", "N2", "O2"],
        amines=[
            AmineSpec(
                component_name="AMP_TEST",
                protonation_lnK_coeffs=tuple(amp_vle["protonation_lnK_coeffs"]),
                forms_carbamate=False,
                dh_abs_bicarbonate=-62000.0,
            )
        ],
        acid_gases=["CO2"],
        default_solvent_wt_frac=0.30,
        primary_amine="AMP_TEST",
        is_custom=True,
    )

    try:
        save_custom_system(sys_custom, components=[comp])
        assert db_file.exists()

        # Clear from memory and reload from JSON file
        SYSTEM_REGISTRY.pop("AMP_TEST_CO2", None)
        COMPONENT_DATABANK.pop("AMP_TEST", None)
        load_custom_databank()

        loaded_sys = get_system("AMP_TEST_CO2")
        assert loaded_sys.primary_amine == "AMP_TEST"

        # Run 5-stage Absorber with newly registered custom amine
        thermo = KentEisenbergPackage(loaded_sys)
        fg = MaterialStream("FG", C_to_K(40.0), bar_to_Pa(1.05), {"N2": 83.0, "CO2": 12.0, "H2O": 5.0, "O2": 0.0, "AMP_TEST": 0.0})
        ls = MaterialStream("LS", C_to_K(40.0), bar_to_Pa(1.10), {"H2O": 350.0, "AMP_TEST": 35.0, "CO2": 3.5, "N2": 0.0, "O2": 0.0})
        thermo.update_stream(fg)
        thermo.update_stream(ls)
        ab = Absorber("AbAMP", {"n_stages": 5, "P_top": bar_to_Pa(1.01), "P_bot": bar_to_Pa(1.05)})
        ab.solve({"liquid_feed": ls, "vapor_feed": fg}, thermo)
        assert ab.results["converged"]
        assert ab.results["co2_capture_rate"] > 0.40
    finally:
        delete_custom_system("AMP_TEST_CO2")
        COMPONENT_DATABANK.pop("AMP_TEST", None)
