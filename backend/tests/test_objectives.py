"""Tests for user-defined objectives, safe custom KPI formulas, TUI Objectives modal, and API."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from chemsim.flowsheet import (
    FlowsheetSolver,
    evaluate_objectives,
    flowsheet_to_dict,
    get_preset,
    run_with_objectives,
    safe_eval_metric_expr,
)


def test_safe_custom_formula_evaluation_and_security():
    """Safe AST evaluator must compute arithmetic/unit/stream formulas and reject unsafe code."""
    fs = get_preset("toy_closed_loop")
    res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()
    assert res.converged

    srd = safe_eval_metric_expr("specific_reboiler_duty_GJ_per_tCO2", res)
    assert 2.0 < srd < 6.0

    cooling_mw = safe_eval_metric_expr("abs(unit.LeanCooler.duty_kW) / 1000.0", res)
    assert cooling_mw > 0.1

    t_clean = safe_eval_metric_expr("stream.CleanGas.T_C", res)
    assert 25.0 < t_clean < 85.0

    # Unsafe Python builtins / attribute access must be rejected
    for bad_expr in (
        "__import__('os').system('echo nope')",
        "open('/etc/passwd')",
        "eval('1+1')",
        "(lambda x: x)(1)",
    ):
        with pytest.raises((ValueError, KeyError)):
            safe_eval_metric_expr(bad_expr, res)


def test_run_with_objectives_evaluate_and_design_spec():
    """Verify evaluate pass/fail checks, chained custom KPIs, and design_spec auto-solving."""
    fs = get_preset("toy_closed_loop")

    # 1. Evaluate mode with custom formula & pass/fail targets
    ev_out = run_with_objectives(
        fs,
        {
            "mode": "evaluate",
            "custom_metrics": {
                "cooler_MW": "abs(unit.LeanCooler.duty_kW) / 1000.0",
                "energy_ratio": "reboiler_duty_MW / max(cooler_MW, 0.01)",
            },
            "targets": [
                {"metric": "co2_capture_rate_pct", "op": ">=", "value": 80.0},
                {"metric": "specific_reboiler_duty_GJ_per_tCO2", "op": "<=", "value": 4.5},
                {"metric": "energy_ratio", "op": ">", "value": 0.5},
            ],
        },
    )
    assert ev_out["converged"] is True
    assert ev_out["all_passed"] is True
    assert ev_out["evaluation"]["n_passed"] == 3
    assert ev_out["evaluation"]["custom_metrics"]["cooler_MW"] > 0.1
    assert ev_out["evaluation"]["custom_metrics"]["energy_ratio"] > 0.5

    # 2. Design Spec mode: auto-solve Stripper.reboiler_duty for 90% CO2 capture
    ds_out = run_with_objectives(
        fs,
        {
            "mode": "design_spec",
            "design_spec": {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": 1.2e6,
                "max_value": 2.4e6,
                "target_metric": "co2_capture_rate_pct",
                "target_value": 90.0,
                "target_tol": 0.1,
                "max_evals": 14,
            },
            "targets": [
                {"metric": "co2_capture_rate_pct", "op": "==", "value": 90.0, "tol": 0.15},
            ],
        },
    )
    assert ds_out["converged"] is True
    assert ds_out["all_passed"] is True
    assert abs(ds_out["kpis"]["co2_capture_rate_pct"] - 90.0) <= 0.15


def test_textual_tui_objectives_modal_headless():
    """Clicking Objectives / Run in Textual TUI must evaluate KPIs and show result modal."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    from chemsim.flowsheet.textual_tui import ChemSimTopologyApp, ObjectivesResultModal

    fs = get_preset("toy_closed_loop")

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs)
        async with app.run_test(size=(120, 38)) as pilot:
            await pilot.click("#btn-objectives")
            await pilot.pause()
            await pilot.click("#btn-ok")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert isinstance(app.screen, ObjectivesResultModal)
            await pilot.click("#btn-close")
            await pilot.pause()

    asyncio.run(_scenario())


def test_cli_objectives_subcommand(tmp_path):
    """Verify CLI `objectives` subcommand."""
    repo_root = Path(__file__).resolve().parents[2]
    cli_path = repo_root / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"
    out_json = tmp_path / "obj_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "objectives",
            "--datapacks",
            "synthetic_demo",
            "--preset",
            "toy_closed_loop",
            "--target-capture",
            "80.0",
            "--max-srd",
            "4.5",
            "--custom-metric",
            "cooler_MW=abs(unit.LeanCooler.duty_kW)/1000",
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert data["evaluation"]["custom_metrics"]["cooler_MW"] > 0.1
