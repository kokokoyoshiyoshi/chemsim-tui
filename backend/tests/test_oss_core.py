"""Tests verifying literature-free OSS core isolation and synthetic datapack operation."""

from __future__ import annotations

from pathlib import Path

import pytest

from chemsim.core import COMPONENT_DATABANK
from chemsim.databank import bootstrap_datapacks, list_datapacks
from chemsim.fitting import fit_vle_enrtl, fit_vle_kent_eisenberg, get_fitting_samples
from chemsim.flowsheet import FlowsheetSolver, flowsheet_from_dict, flowsheet_to_dict, get_preset, list_presets
from chemsim.thermo import ElectrolyteNRTLPackage, create_property_package, get_system, list_systems
from chemsim.units.internals import list_packings, list_trays

FORBIDDEN_LITERATURE_LITERALS = [
    "73.649",
    "-7258.2",
    "132.899",
    "-13445.9",
    "-5851.11",
    "6.69425",
    "170.7126",
    "231.465",
    "216.049",
    "172.78",
    "-13492.0",
]


def test_zero_literature_constants_in_python_source():
    """Engine Python source and skill docs/scripts must contain zero hardcoded literature constants."""
    repo_root = Path(__file__).resolve().parents[2]
    backend_pkg = repo_root / "backend" / "chemsim"
    for py_file in backend_pkg.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for lit in FORBIDDEN_LITERATURE_LITERALS:
            assert lit not in text, f"Literature literal '{lit}' found in {py_file}"

    skills_dir = repo_root / ".agents" / "skills"
    if skills_dir.is_dir():
        for ext in ("*.py", "*.md"):
            for sfile in skills_dir.rglob(ext):
                text = sfile.read_text(encoding="utf-8")
                for lit in FORBIDDEN_LITERATURE_LITERALS:
                    assert lit not in text, f"Literature literal '{lit}' found in {sfile}"


def test_pure_oss_mode_standalone(tmp_path, monkeypatch):
    """Engine, fitting, flowsheet, and REST API must work purely on synthetic_demo.json."""
    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(tmp_path / "oss_custom.json"))
    try:
        bootstrap_datapacks("synthetic_demo", force=True)

        packs = list_datapacks()
        assert [p["id"] for p in packs] == ["synthetic_demo"]
        assert packs[0]["is_literature_free"] is True

        sys_ids = {s.id for s in list_systems()}
        assert sys_ids == {"TOY_AMINE_A_CO2", "TOY_AMINE_B_CO2"}
        assert "MEA_CO2" not in sys_ids

        preset_ids = {p["id"] for p in list_presets()}
        assert preset_ids == {
            "toy_closed_loop",
            "toy_absorber_only",
            "toy_advanced_capture",
            "toy_rate_based_packed",
            "toy_lvc_capture",
            "toy_capture_and_compression",
        }

        # Run toy_closed_loop flowsheet
        fs = get_preset("toy_closed_loop")
        res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()
        assert res.converged
        assert 75.0 <= res.kpis["co2_capture_rate_pct"] <= 97.0
        assert res.kpis["absorber_max_T_C"] > 52.0
        assert res.kpis["mass_balance_rel_error"] < 1.0e-6
        assert res.kpis["energy_balance_rel_error"] < 1.0e-4

        # Verify toy_advanced_capture achieves lower SRD in Pure-OSS mode
        res_adv = FlowsheetSolver(get_preset("toy_advanced_capture"), max_iter=50, tol=1.0e-6).solve()
        assert res_adv.converged
        assert res_adv.mass_balance["mass_rel_error"] < 1.0e-6
        assert res_adv.energy_balance["energy_rel_error"] < 1.0e-4
        assert (
            res_adv.kpis["specific_reboiler_duty_GJ_per_tCO2"]
            < res.kpis["specific_reboiler_duty_GJ_per_tCO2"]
        )

        # Verify toy_rate_based_packed converges in Pure-OSS mode
        res_rb_pack = FlowsheetSolver(
            get_preset("toy_rate_based_packed"), max_iter=50, tol=1.0e-6
        ).solve()
        assert res_rb_pack.converged
        assert res_rb_pack.unit_results["Absorber"]["hydraulics"] is not None

        # Fit synthetic VLE dataset (KE + e-NRTL)
        samples = get_fitting_samples()
        vle_fit = fit_vle_kent_eisenberg(
            amine_name="ToyAmineA_Fit",
            mw_g_mol=samples["toy_vle_carbamate"]["mw_g_mol"],
            forms_carbamate=True,
            csv_text=samples["toy_vle_carbamate"]["csv_text"],
        )
        assert vle_fit["metrics"]["aard_pct"] < 5.0
        assert vle_fit["metrics"]["r2_log"] > 0.99

        enrtl_fit = fit_vle_enrtl(
            amine_name="ToyAmineA_eNRTL_Fit",
            mw_g_mol=samples["toy_vle_carbamate"]["mw_g_mol"],
            forms_carbamate=True,
            csv_text=samples["toy_vle_carbamate"]["csv_text"],
        )
        assert enrtl_fit["metrics"]["aard_pct"] < 8.0
        assert enrtl_fit["metrics"]["r2_log"] > 0.98

        # Verify Phase 2 synthetic internals & e-NRTL + Rate-Based on pure OSS pack
        packing_ids = {p.id for p in list_packings()}
        tray_ids = {t.id for t in list_trays()}
        assert {"TOY_STRUCTURED_250", "TOY_RANDOM_40"} <= packing_ids
        assert "TOY_SIEVE_TRAY" in tray_ids

        toy_sys = get_system("TOY_AMINE_A_CO2")
        pkg_enrtl = create_property_package(toy_sys, "enrtl")
        assert isinstance(pkg_enrtl, ElectrolyteNRTLPackage)
        spec_toy = pkg_enrtl.speciate(313.15, {"H2O": 40.0, "ToyAmineA": 5.0, "CO2": 2.0})
        assert "H2O" in spec_toy.activity_coefficients

        # Run toy_absorber_only under Phase 2 (e-NRTL + rate_based TOY_STRUCTURED_250)
        fs_rb_dict = flowsheet_to_dict(get_preset("toy_absorber_only"))
        fs_rb_dict["property_package"] = "enrtl"
        for u in fs_rb_dict["units"]:
            if u["name"] == "Absorber":
                u["params"]["stage_model"] = "rate_based"
                u["params"]["internals"] = {
                    "type": "packing",
                    "spec_id": "TOY_STRUCTURED_250",
                    "diameter_m": 1.2,
                    "height_m": 10.0,
                }
        res_rb = FlowsheetSolver(flowsheet_from_dict(fs_rb_dict), max_iter=40).solve()
        assert res_rb.converged
        assert res_rb.unit_results["Absorber"]["hydraulics"] is not None
        assert res_rb.mass_balance["mass_rel_error"] < 1.0e-5
    finally:
        # Restore default datapacks cleanly for any remaining tests
        bootstrap_datapacks(None, force=True)


def test_tui_entrypoint_list_presets_and_canvas_export(tmp_path):
    """Verify chemsim-tui entrypoint lists synthetic presets and exports Obsidian Canvas."""
    from chemsim.tui_entry import main as tui_main

    canvas_out = tmp_path / "toy_closed_loop.canvas"
    rc_list = tui_main(["--datapacks", "synthetic_demo", "--list-presets"])
    assert rc_list == 0

    rc_exp = tui_main(
        [
            "--datapacks",
            "synthetic_demo",
            "--preset",
            "toy_closed_loop",
            "--export-canvas",
            str(canvas_out),
        ]
    )
    assert rc_exp == 0
    assert canvas_out.is_file()
    assert '"nodes"' in canvas_out.read_text(encoding="utf-8")
