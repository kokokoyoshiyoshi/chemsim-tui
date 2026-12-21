"""Tests for multi-objective Pareto optimization engine."""

from __future__ import annotations

from chemsim.flowsheet import (
    extract_pareto_front,
    get_preset,
    run_pareto_optimization,
)


def test_extract_pareto_front_dominance_and_knee() -> None:
    points = [
        {"id": 0, "feasible": True, "objectives": {"srd": 3.8, "flow": 35.0}},
        {"id": 1, "feasible": True, "objectives": {"srd": 3.4, "flow": 42.0}},  # knee
        {"id": 2, "feasible": True, "objectives": {"srd": 3.2, "flow": 55.0}},
        {"id": 3, "feasible": True, "objectives": {"srd": 3.6, "flow": 48.0}},  # dominated by #1
        {"id": 4, "feasible": False, "objectives": {"srd": 2.0, "flow": 20.0}},  # infeasible
    ]
    objs = [{"metric": "srd", "sense": "min"}, {"metric": "flow", "sense": "min"}]

    front, knee = extract_pareto_front(points, objs)
    front_ids = [p["id"] for p in front]
    assert front_ids == [2, 1, 0]  # sorted by first objective (srd ascending)
    assert points[3]["is_pareto"] is False
    assert points[4]["is_pareto"] is False
    assert knee is not None
    assert knee["id"] == 1


def test_run_pareto_optimization_toy_closed_loop() -> None:
    fs = get_preset("toy_closed_loop")
    res = run_pareto_optimization(
        fs,
        variables=[
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 36.0,
                "max_value": 52.0,
                "n_points": 3,
            }
        ],
        objectives=[
            {"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min"},
            {"metric": "var_0", "sense": "min", "label": "Amine Circulation (mol/s)"},
        ],
        targets=[{"metric": "co2_capture_rate_pct", "op": ">=", "value": 80.0}],
        sampling="grid",
        max_iter=45,
        tol=1.0e-4,
    )

    assert res["n_total"] == 3
    assert res["n_converged"] == 3
    assert res["n_feasible"] >= 2
    assert res["n_pareto"] >= 1
    assert res["knee_point"] is not None
    assert res["knee_flowsheet"] is not None
