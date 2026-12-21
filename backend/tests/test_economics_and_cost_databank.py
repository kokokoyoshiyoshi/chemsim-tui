"""Tests for TEA (CAPEX/OPEX/LCOC/NPV) and literature equipment cost databank & extrapolation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from chemsim.economics import (
    EconomicAssumptions,
    EquipmentCostRecord,
    delete_cost_record,
    escalate_cost,
    evaluate_tea,
    extrapolate_equipment_cost,
    extrapolate_from_store,
    fit_cost_correlation,
    get_cepci,
    import_cost_records_csv,
    load_cost_records,
    save_cost_record,
)
from chemsim.flowsheet import FlowsheetSolver, flowsheet_to_dict, get_preset


class TestCostDatabankAndExtrapolation:
    """Validate literature equipment cost persistence, CEPCI escalation, fitting, and extrapolation."""

    def test_cepci_and_escalation(self) -> None:
        c2018 = get_cepci(2018)
        c2024 = get_cepci(2024)
        assert c2024 > c2018 > 500.0
        esc = escalate_cost(100_000.0, 2018, 2024)
        assert esc == pytest.approx(100_000.0 * c2024 / c2018, rel=1e-9)

    def test_single_record_crud_and_extrapolation(self, tmp_path: Path) -> None:
        db = tmp_path / "costs.json"
        rec = EquipmentCostRecord(
            id="ieaghg_2019_abs",
            unit_type="Absorber",
            basis_metric="shell_volume_m3",
            reference_size=100.0,
            reference_cost_USD=1_000_000.0,
            reference_year=2019,
            scaling_exponent=0.65,
            cost_basis="purchased",
            material="SS316",
            install_factor=3.10,
            source="IEAGHG 2019",
        )
        save_cost_record(rec, path=db)
        loaded = load_cost_records(path=db)
        assert len(loaded) == 1
        assert loaded[0].id == "ieaghg_2019_abs"

        # Extrapolate to 200 m^3, year 2024, CS material
        ext = extrapolate_equipment_cost(
            loaded[0],
            target_size=200.0,
            target_year=2024,
            target_material="CS",
            target_cost_basis="installed",
        )
        expected_purchased = (
            1_000_000.0 * (2.0**0.65) * (get_cepci(2024) / get_cepci(2019)) * (1.0 / 2.10)
        )
        assert ext["purchased_cost_USD"] == pytest.approx(expected_purchased, rel=1e-6)
        assert ext["installed_cost_USD"] == pytest.approx(expected_purchased * 3.10, rel=1e-6)
        assert not ext["is_extrapolated"]

        # Extrapolate far outside heuristic range (10x) -> warning triggered
        ext_far = extrapolate_equipment_cost(loaded[0], target_size=1000.0, target_year=2024)
        assert ext_far["is_extrapolated"] is True
        assert ext_far["extrapolation_warning"] is not None

        assert delete_cost_record("ieaghg_2019_abs", path=db) is True
        assert load_cost_records(path=db) == []

    def test_csv_import_and_mixed_year_material_power_law_fit(self, tmp_path: Path) -> None:
        db = tmp_path / "costs_csv.json"
        # Construct exact synthetic literature points following C(S, 2024, CS, purchased) = 15000 * S^0.72
        n_true = 0.72
        a_true = 15_000.0
        c2024 = get_cepci(2024)
        rows = [
            ("lit_hx_1", "HeatExchanger", "area_m2", 20.0, 2018, "CS", "purchased", 1.0, 1.0),
            ("lit_hx_2", "HeatExchanger", "area_m2", 100.0, 2020, "SS316", "purchased", 2.1, 1.0),
            ("lit_hx_3", "HeatExchanger", "area_m2", 400.0, 2022, "SS304", "installed", 1.7, 3.29),
        ]
        csv_lines = [
            "id,unit_type,basis_metric,reference_size,reference_cost_USD,reference_year,material,cost_basis,install_factor,source"
        ]
        for rid, ut, bm, sz, yr, mat, basis, fm, inst_f in rows:
            c_base_2024_cs_purch = a_true * (sz**n_true)
            c_raw = c_base_2024_cs_purch * (get_cepci(yr) / c2024) * fm * (inst_f if basis == "installed" else 1.0)
            csv_lines.append(f"{rid},{ut},{bm},{sz},{c_raw:.4f},{yr},{mat},{basis},{inst_f},Paper_{yr}")

        imported = import_cost_records_csv("\n".join(csv_lines), persist=True, path=db)
        assert len(imported) == 3

        # Explicit fit recovers exact exponent n = 0.72 across mixed years/materials/bases
        fit_res = fit_cost_correlation(
            imported,
            unit_type="HeatExchanger",
            basis_metric="area_m2",
            target_year=2024,
            target_material="CS",
            target_cost_basis="purchased",
            persist=False,
        )
        assert fit_res["scaling_exponent"] == pytest.approx(n_true, abs=1e-4)
        assert fit_res["r2"] == pytest.approx(1.0, abs=1e-6)
        assert fit_res["aard_pct"] < 1.0e-3

        # Auto-fit extrapolation from store predicts S=250 m^2 accurately
        ext = extrapolate_from_store(
            unit_type="HeatExchanger",
            basis_metric="area_m2",
            target_size=250.0,
            target_year=2024,
            target_material="CS",
            target_cost_basis="purchased",
            auto_fit_multiple=True,
            path=db,
        )
        assert ext is not None
        assert ext["model_mode"] == "custom_auto_fit"
        assert ext["cost_USD"] == pytest.approx(a_true * (250.0**n_true), rel=1e-4)


class TestTEAEngineAndIntegration:
    """Validate full TEA evaluation, financial consistency, API, and CLI."""

    def test_tea_lcoc_and_npv_financial_identity(self) -> None:
        fs = get_preset("mea_capture_and_compression")
        sim = FlowsheetSolver(fs, max_iter=60, tol=1.0e-6).solve()
        assert sim.converged

        tea = evaluate_tea(fs, sim, EconomicAssumptions(cost_source="turton_only"))
        kpis = tea["kpis"]
        lcoc = kpis["co2_capture_cost_USD_per_tCO2"]
        assert lcoc is not None and 40.0 < lcoc < 250.0
        # Exact additive identity of LCOC components
        assert lcoc == pytest.approx(
            kpis["capex_USD_per_tCO2"]
            + kpis["variable_opex_USD_per_tCO2"]
            + kpis["fixed_opex_USD_per_tCO2"],
            rel=1e-9,
        )
        assert kpis["total_capex_MUSD"] > 0.5
        assert len(tea["equipment_breakdown"]) >= 7

        # Financial identity: when CO2 credit == LCOC, NPV == 0 and IRR == discount_rate
        tea_be = evaluate_tea(
            fs,
            sim,
            EconomicAssumptions(
                cost_source="turton_only",
                discount_rate=0.08,
                co2_credit_USD_per_tCO2=lcoc,
            ),
        )
        assert tea_be["cashflow"] is not None
        assert abs(tea_be["cashflow"]["npv_USD"]) < 1.0
        assert tea_be["cashflow"]["irr_pct"] == pytest.approx(8.0, abs=1e-3)

    def test_tea_uses_stored_literature_costs_for_extrapolation(self, tmp_path: Path) -> None:
        db = tmp_path / "custom_tea_costs.json"
        save_cost_record(
            EquipmentCostRecord(
                id="vendor_comp_2023",
                unit_type="MultiStageCompressor",
                basis_metric="power_kW",
                reference_size=200.0,
                reference_cost_USD=1_200_000.0,
                reference_year=2023,
                scaling_exponent=0.75,
                cost_basis="installed",
                material="CS",
                source="Vendor Quote 2023",
            ),
            path=db,
        )
        fs = get_preset("mea_capture_and_compression")
        sim = FlowsheetSolver(fs, max_iter=60, tol=1.0e-6).solve()

        tea_default = evaluate_tea(fs, sim, EconomicAssumptions(cost_source="turton_only"))
        tea_custom = evaluate_tea(
            fs, sim, EconomicAssumptions(cost_source="custom_first", cost_store_path=str(db))
        )

        comp_default = next(
            it for it in tea_default["equipment_breakdown"] if it["name"] == "CO2Compressor"
        )
        comp_custom = next(
            it for it in tea_custom["equipment_breakdown"] if it["name"] == "CO2Compressor"
        )
        assert comp_default["model_mode"] == "turton_default"
        assert comp_custom["model_mode"] == "custom_single_record:vendor_comp_2023"
        assert comp_custom["source"] == "Vendor Quote 2023"
        assert comp_custom["installed_cost_USD"] > comp_default["installed_cost_USD"]
        assert tea_custom["kpis"]["total_capex_MUSD"] > tea_default["kpis"]["total_capex_MUSD"]

    def test_cli_tea_and_cost_db(self, tmp_path: Path) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        cli = repo_root / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"
        db_file = tmp_path / "cli_costs.json"
        out_add = tmp_path / "add.json"
        out_tea = tmp_path / "tea.json"

        rec_json = json.dumps(
            {
                "id": "cli_hx_ref",
                "unit_type": "HeatExchanger",
                "basis_metric": "area_m2",
                "reference_size": 100.0,
                "reference_cost_USD": 95000.0,
                "reference_year": 2021,
                "material": "SS316",
                "cost_basis": "purchased",
                "source": "CLI Test Literature",
            }
        )
        p1 = subprocess.run(
            [
                sys.executable,
                str(cli),
                "cost-db",
                "--action",
                "add",
                "--cost-db",
                str(db_file),
                "--record",
                rec_json,
                "--output",
                str(out_add),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p1.returncode == 0, p1.stderr

        p2 = subprocess.run(
            [
                sys.executable,
                str(cli),
                "tea",
                "--preset",
                "mea_closed_loop",
                "--cost-db",
                str(db_file),
                "--co2-credit",
                "120",
                "--output",
                str(out_tea),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p2.returncode == 0, p2.stderr
        tea_payload = json.loads(out_tea.read_text(encoding="utf-8"))
        assert tea_payload["converged"] is True
        hx = next(
            it for it in tea_payload["tea"]["equipment_breakdown"] if it["name"] == "LeanRichHX"
        )
        assert hx["model_mode"] == "custom_single_record:cli_hx_ref"
