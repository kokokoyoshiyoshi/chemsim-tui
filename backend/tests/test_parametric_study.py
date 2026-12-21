"""Tests for parametric study engine (CSV input, unit normalization, constraints, OAT/grid)."""

from __future__ import annotations

import pytest
from chemsim.flowsheet import (
    export_parametric_bundle,
    generate_parametric_csv_template,
    get_preset,
    parse_constraint_expr,
    parse_parametric_csv,
    run_parametric_study,
)


def test_parse_parametric_csv_unit_normalization() -> None:
    csv_text = """
    # Comment line
    case_id,SolventMakeup.target_amine_mol_s,Stripper.reboiler_duty_MW,Stripper.P_column_bar,LeanCooler.T_out_C,SolventMakeup.target_amine_wt_pct,target_capture_pct
    c1,42.0,1.80,1.90,40.0,30.0,90.0
    c2,48.0,2.00,2.10,45.0,35.0,95.0
    """
    cases = parse_parametric_csv(csv_text)
    assert len(cases) == 2
    assert cases[0]["case_id"] == "c1"
    assert cases[0]["params"]["SolventMakeup.target_amine_mol_s"] == pytest.approx(42.0)
    assert cases[0]["params"]["Stripper.reboiler_duty"] == pytest.approx(1.80e6)
    assert cases[0]["params"]["Stripper.P_column"] == pytest.approx(1.90e5)
    assert cases[0]["params"]["LeanCooler.T_out"] == pytest.approx(313.15)
    assert cases[0]["params"]["SolventMakeup.target_amine_wt_frac"] == pytest.approx(0.30)
    assert cases[0]["meta"]["design_spec_target_value"] == pytest.approx(90.0)


def test_run_parametric_study_csv_with_constraints_and_bundle(tmp_path) -> None:
    fs = get_preset("toy_closed_loop")
    csv_text = (
        "case_id,SolventMakeup.target_amine_mol_s,Stripper.reboiler_duty_MW\n"
        "too_low_duty,45.0,1.10\n"
        "nominal,45.0,1.85\n"
        "higher_flow,50.0,1.90\n"
    )
    res = run_parametric_study(
        fs,
        cases_csv=csv_text,
        constraints=[
            parse_constraint_expr("co2_capture_rate_pct >= 88.0"),
            {"metric": "absorber_max_T_C", "op": "<=", "value": 85.0},
        ],
        custom_metrics={"srd_plus_work": "specific_reboiler_duty_GJ_per_tCO2 + total_work_kW / 1000"},
        objective={"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min"},
        max_iter=45,
        tol=1.0e-4,
    )

    assert res["mode"] == "csv"
    assert res["n_total"] == 3
    assert res["n_converged"] == 3
    # too_low_duty should fail >= 88% capture constraint while nominal/higher_flow pass
    by_id = {c["case_id"]: c for c in res["cases"]}
    assert by_id["too_low_duty"]["feasible"] is False
    assert len(by_id["too_low_duty"]["violated_constraints"]) >= 1
    assert by_id["nominal"]["feasible"] is True
    assert "srd_plus_work" in by_id["nominal"]["custom_metrics"]
    assert res["best_case"] is not None
    assert res["best_case"]["feasible"] is True
    assert res["best_flowsheet"] is not None

    bundle = export_parametric_bundle(res, tmp_path / "param_bundle")
    assert set(bundle["files"]) == {
        "results.csv",
        "report.md",
        "parametric_result.json",
        "best_flowsheet.json",
    }
    assert "too_low_duty" in (tmp_path / "param_bundle" / "results.csv").read_text(encoding="utf-8")


def test_run_parametric_study_oat() -> None:
    fs = get_preset("toy_closed_loop")
    tpl = generate_parametric_csv_template(fs)
    assert "SolventMakeup.target_amine_mol_s" in tpl
    assert "Stripper.reboiler_duty_MW" in tpl

    data = run_parametric_study(
        fs,
        variables=[
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 40.0,
                "max_value": 50.0,
                "n_points": 2,
            }
        ],
        mode="oat",
        constraints=["co2_capture_rate_pct >= 80"],
        objective={"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min"},
        max_iter=40,
        tol=1.0e-4,
    )
    assert data["n_total"] == 2
    assert data["n_feasible"] >= 1
    assert "results_csv" in data and "report_md" in data
