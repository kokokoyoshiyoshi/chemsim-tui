"""Tests for closed-loop chemical absorption flowsheets and tear-stream convergence."""

from __future__ import annotations

from chemsim.flowsheet import FlowsheetSolver, flowsheet_from_dict, flowsheet_to_dict, get_preset


def test_mea_closed_loop_preset_convergence_and_kpis():
    """Default 30 wt% MEA closed loop must converge cleanly with realistic plant KPIs."""
    fs = get_preset("mea_closed_loop")
    res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()

    assert res.converged
    assert res.iterations <= 25
    assert res.max_rel_error < 1.0e-6
    assert res.mass_balance["mass_rel_error"] < 1.0e-6
    assert res.energy_balance["energy_rel_error"] < 1.0e-4

    kpis = res.kpis
    assert 85.0 <= kpis["co2_capture_rate_pct"] <= 95.0
    assert 3.0 <= kpis["specific_reboiler_duty_GJ_per_tCO2"] <= 4.8
    assert 0.18 <= kpis["lean_loading"] <= 0.32
    assert 0.44 <= kpis["rich_loading"] <= 0.54
    assert 52.0 <= kpis["absorber_max_T_C"] <= 74.0
    assert 110.0 <= kpis["stripper_bottom_T_C"] <= 126.0


def test_mdea_closed_loop_preset_convergence():
    """High-pressure 40 wt% MDEA closed loop must converge with exact mass/energy closure."""
    fs = get_preset("mdea_closed_loop")
    res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()

    assert res.converged
    assert res.mass_balance["mass_rel_error"] < 1.0e-6
    assert res.energy_balance["energy_rel_error"] < 1.0e-4
    assert res.kpis["co2_capture_rate_pct"] > 75.0


def test_flowsheet_json_roundtrip():
    """Serializing and deserializing a flowsheet must produce identical simulation results."""
    fs = get_preset("mea_absorber_only")
    payload = flowsheet_to_dict(fs)
    fs2 = flowsheet_from_dict(payload)
    res1 = FlowsheetSolver(fs).solve()
    res2 = FlowsheetSolver(fs2).solve()
    assert abs(res1.kpis["co2_capture_rate_pct"] - res2.kpis["co2_capture_rate_pct"]) < 1.0e-8
