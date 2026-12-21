"""Tests for energy-saving advanced presets, rate-based presets, Design Spec, sweep, and optimization."""

from __future__ import annotations

from chemsim.flowsheet import (
    FlowsheetSolver,
    flowsheet_to_dict,
    get_preset,
    optimize_operating_point,
    run_sensitivity_sweep,
    solve_design_spec,
)


def test_advanced_capture_presets_reduce_srd_with_exact_balances():
    """Intercooling + Rich Split presets must converge, close balances, and lower SRD vs baseline."""
    for base_id, adv_id in [
        ("toy_closed_loop", "toy_advanced_capture"),
        ("mea_closed_loop", "mea_advanced_capture"),
    ]:
        base_res = FlowsheetSolver(get_preset(base_id), max_iter=50, tol=1.0e-6).solve()
        adv_res = FlowsheetSolver(get_preset(adv_id), max_iter=50, tol=1.0e-6).solve()

        assert base_res.converged
        assert adv_res.converged
        assert adv_res.mass_balance["mass_rel_error"] < 1.0e-6
        assert adv_res.energy_balance["energy_rel_error"] < 1.0e-4
        assert adv_res.kpis["intercooling_duty_MW"] < -0.1
        assert adv_res.kpis["co2_capture_rate_pct"] >= base_res.kpis["co2_capture_rate_pct"] - 0.5
        assert (
            adv_res.kpis["specific_reboiler_duty_GJ_per_tCO2"]
            < base_res.kpis["specific_reboiler_duty_GJ_per_tCO2"]
        )


def test_rate_based_packed_presets_converge_with_hydraulics():
    """Rate-based packed closed-loop presets must converge with valid flooding and pressure drop."""
    for pid in ("toy_rate_based_packed", "mea_rate_based_packed"):
        res = FlowsheetSolver(get_preset(pid), max_iter=50, tol=1.0e-6).solve()
        assert res.converged
        assert res.mass_balance["mass_rel_error"] < 1.0e-6
        assert res.energy_balance["energy_rel_error"] < 1.0e-4
        abs_res = res.unit_results["Absorber"]
        assert abs_res["stage_model"] == "rate_based"
        hyd = abs_res["hydraulics"]
        assert hyd is not None
        assert 10.0 < hyd["max_flooding_pct"] < 80.0
        assert hyd["total_dP_kPa"] > 0.2


def test_design_spec_capture_target_and_unachievable_handling():
    """solve_design_spec hits 90% capture via Stripper.reboiler_duty and handles unachievable bounds."""
    fs_dict = flowsheet_to_dict(get_preset("toy_closed_loop"))
    ds = solve_design_spec(
        fs_dict,
        unit_name="Stripper",
        param_path="reboiler_duty",
        min_value=1.2e6,
        max_value=2.4e6,
        target_metric="co2_capture_rate_pct",
        target_value=90.0,
        target_tol=0.1,
        max_evals=15,
        tol=1.0e-5,
    )
    assert ds["converged"] is True
    assert abs(ds["achieved_value"] - 90.0) <= 0.1
    assert 1.4e6 < ds["optimal_value"] < 2.2e6
    assert ds["best_simulation"]["converged"] is True

    ds_unachievable = solve_design_spec(
        fs_dict,
        unit_name="Stripper",
        param_path="reboiler_duty",
        min_value=1.2e6,
        max_value=1.4e6,
        target_metric="co2_capture_rate_pct",
        target_value=99.5,
        target_tol=0.1,
        max_evals=8,
        tol=1.0e-5,
    )
    assert ds_unachievable["converged"] is False
    assert "not bracketed" in ds_unachievable["message"].lower()


def test_sensitivity_sweep_open_and_constrained_lg():
    """Verify open-loop duty sweep and Design-Spec-constrained L/G sweep identify an optimum."""
    fs_dict = flowsheet_to_dict(get_preset("toy_closed_loop"))

    # 1. Open-loop reboiler duty sweep
    sw_open = run_sensitivity_sweep(
        fs_dict,
        unit_name="Stripper",
        param_path="reboiler_duty",
        values=[1.5e6, 1.75e6, 2.0e6, 2.25e6],
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        tol=1.0e-5,
    )
    assert sw_open["n_points"] == 4
    assert sw_open["n_converged"] == 4
    assert sw_open["optimum"] is not None
    caps = [p["kpis"]["co2_capture_rate_pct"] for p in sw_open["points"]]
    assert caps == sorted(caps)  # higher reboiler duty increases capture

    # 2. L/G sweep holding 90% capture via Stripper.reboiler_duty
    sw_lg = run_sensitivity_sweep(
        fs_dict,
        unit_name="SolventMakeup",
        param_path="target_amine_mol_s",
        values=[38.0, 45.0, 56.0],
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        design_spec={
            "unit_name": "Stripper",
            "param_path": "reboiler_duty",
            "min_value": 1.2e6,
            "max_value": 2.6e6,
            "target_metric": "co2_capture_rate_pct",
            "target_value": 90.0,
            "target_tol": 0.15,
            "max_evals": 14,
        },
        tol=1.0e-5,
    )
    assert sw_lg["design_spec_active"] is True
    assert sw_lg["n_converged"] == 3
    assert sw_lg["optimum"] is not None
    assert sw_lg["optimal_flowsheet"] is not None
    for pt in sw_lg["points"]:
        assert pt["design_spec_converged"] is True
        assert abs(pt["kpis"]["co2_capture_rate_pct"] - 90.0) <= 0.2


def test_optimize_operating_point_rich_split():
    """Direct optimization finds optimal rich split bypass fraction on toy_advanced_capture."""
    fs_adv = flowsheet_to_dict(get_preset("toy_advanced_capture"))
    opt = optimize_operating_point(
        fs_adv,
        unit_name="RichSplitter",
        param_path="splits.out_2",
        min_value=0.05,
        max_value=0.35,
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        max_evals=7,
        tol=1.0e-5,
    )
    assert opt["converged"] is True
    assert 0.05 <= opt["optimal_param_value"] <= 0.35
    assert opt["optimal_objective_value"] is not None
    assert opt["optimal_objective_value"] < 3.90
    assert opt["optimal_flowsheet"] is not None


def test_auto_bracketing_without_bounds():
    """Design Spec and Optimization should auto-bracket from current value when min/max are omitted."""
    fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
    ds = solve_design_spec(
        fs,
        unit_name="Stripper",
        param_path="reboiler_duty",
        min_value=None,
        max_value=None,
        target_metric="co2_capture_rate_pct",
        target_value=93.0,
        target_tol=0.15,
        max_evals=16,
        tol=1.0e-5,
    )
    assert ds["converged"] is True
    assert abs(ds["achieved_value"] - 93.0) <= 0.2
    assert ds["optimal_value"] > 0.0

    opt = optimize_operating_point(
        fs,
        unit_name="LeanRichHX",
        param_path="dT_min",
        min_value=None,
        max_value=None,
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        max_evals=8,
        tol=1.0e-5,
    )
    assert opt["converged"] is True
    assert opt["optimal_param_value"] > 0.0
    assert opt["optimal_objective_value"] is not None
