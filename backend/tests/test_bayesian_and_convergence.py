"""Tests for Anderson Acceleration, Nearest-Neighbor Warm-Start, GPR, Constrained BO, and ParEGO."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from chemsim.flowsheet import (
    FlowsheetSolver,
    GaussianProcessRegressor,
    NearestNeighborWarmStartCache,
    flowsheet_to_dict,
    get_preset,
    run_bayesian_optimization,
    run_pareto_optimization,
)


def test_anderson_acceleration_faster_and_matches_wegstein():
    """Anderson Acceleration should converge to identical KPIs in fewer iterations than Wegstein."""
    for preset_id in ("mea_closed_loop", "mea_lvc_capture"):
        res_w = FlowsheetSolver(
            get_preset(preset_id), max_iter=50, tol=1.0e-6, acceleration="wegstein"
        ).solve()
        res_a = FlowsheetSolver(
            get_preset(preset_id), max_iter=50, tol=1.0e-6, acceleration="anderson"
        ).solve()
        assert res_w.converged is True
        assert res_a.converged is True
        assert res_a.iterations < res_w.iterations
        assert abs(res_a.kpis["co2_capture_rate_pct"] - res_w.kpis["co2_capture_rate_pct"]) < 1.0e-2
        assert (
            abs(
                res_a.kpis["specific_reboiler_duty_GJ_per_tCO2"]
                - res_w.kpis["specific_reboiler_duty_GJ_per_tCO2"]
            )
            < 1.0e-3
        )


def test_gaussian_process_regressor_accuracy_and_uncertainty():
    """Matérn 5/2 ARD GPR should accurately interpolate smooth 2D functions and calibrate std."""
    rng = np.random.default_rng(7)
    X_train = rng.uniform(0.0, 1.0, size=(20, 2))
    y_train = np.sin(3.0 * X_train[:, 0]) + 0.5 * (X_train[:, 1] - 0.5) ** 2

    gp = GaussianProcessRegressor(n_restarts=3, seed=7).fit(X_train, y_train)
    mu_tr, sd_tr = gp.predict(X_train)
    rmse_tr = float(np.sqrt(np.mean((mu_tr - y_train) ** 2)))
    assert rmse_tr < 0.05

    X_test = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], dtype=float)
    y_true = np.sin(3.0 * X_test[:, 0]) + 0.5 * (X_test[:, 1] - 0.5) ** 2
    mu_te, sd_te = gp.predict(X_test)
    rmse_te = float(np.sqrt(np.mean((mu_te - y_true) ** 2)))
    assert rmse_te < 0.15
    assert np.all(sd_te > 0.0)


def test_nearest_neighbor_warm_start_cache():
    """NearestNeighborWarmStartCache should return the closest converged point."""
    cache = NearestNeighborWarmStartCache()
    assert cache.nearest(np.array([0.5, 0.5])) == (None, None)

    cache.add(np.array([0.1, 0.1]), {"converged": True, "id": "A"}, ds_val=1.5e6)
    cache.add(np.array([0.9, 0.9]), {"converged": True, "id": "B"}, ds_val=2.2e6)
    cache.add(np.array([0.5, 0.5]), {"converged": False, "id": "BAD"}, ds_val=9.9e6)

    assert len(cache) == 2
    sim, ds = cache.nearest(np.array([0.85, 0.80]))
    assert sim is not None and sim["id"] == "B"
    assert ds == pytest.approx(2.2e6)


def test_bayesian_optimization_constrained_flowsheet():
    """Constrained BO should optimize multi-variable SRD while respecting CO2 capture constraint."""
    fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
    res = run_bayesian_optimization(
        fs,
        variables=[
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 36.0,
                "max_value": 56.0,
            },
            {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": 1.5e6,
                "max_value": 2.4e6,
            },
        ],
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        constraints=["co2_capture_rate_pct >= 90.0"],
        n_init=4,
        n_iter=4,
        seed=42,
    )
    assert res["n_evaluations"] == 8
    assert res["n_converged"] >= 6
    assert res["n_feasible"] >= 1
    assert res["converged"] is True
    assert res["best_case"] is not None
    assert res["best_case"]["kpis"]["co2_capture_rate_pct"] >= 90.0 - 1.0e-6
    assert res["optimal_flowsheet"] is not None


def test_parego_multiobjective_bayesian_optimization():
    """run_pareto_optimization(sampling='bo') should dispatch to ParEGO and return Pareto front."""
    fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
    res = run_pareto_optimization(
        fs,
        variables=[
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 38.0,
                "max_value": 54.0,
            },
            {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": 1.4e6,
                "max_value": 2.3e6,
            },
        ],
        objectives=[
            {"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min", "label": "SRD"},
            {"metric": "co2_capture_rate_pct", "sense": "max", "label": "Capture"},
        ],
        sampling="bo",
        n_samples=8,
        seed=42,
    )
    assert res["method"] == "parego_multiobjective_bo"
    assert res["n_total"] == 8
    assert res["n_pareto"] >= 2
    assert res["knee_point"] is not None
    assert res["optimal_flowsheet"] is not None


def test_tui_objectives_modal_has_bo_and_parego_modes():
    """TUI ObjectivesModal should expose customizable vars/objectives/constraints/workers and Pareto picker."""
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        ObjectivesModal,
        ObjectivesResultModal,
    )

    async def _run() -> None:
        fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
        app = ChemSimTopologyApp(fs)
        async with app.run_test(size=(120, 60)) as pilot:
            await pilot.pause(0.1)
            await pilot.click("#btn-objectives")
            await pilot.pause(0.1)
            modal = app.screen
            assert isinstance(modal, ObjectivesModal)
            sel = modal.query_one("#obj-mode-select")
            sel.value = "parego"
            await pilot.pause(0.1)

            # Customize variables, objectives, constraints, iterations, workers in TUI
            modal.query_one("#obj-bo-vars-input").value = (
                "SolventMakeup:target_amine_mol_s:38:52, Stripper:reboiler_duty:1500000:2200000"
            )
            modal.query_one("#obj-bo-obj-input").value = (
                "specific_reboiler_duty_GJ_per_tCO2:min, co2_capture_rate_pct:max"
            )
            modal.query_one("#obj-bo-con-input").value = "absorber_max_T_C<=90"
            modal.query_one("#obj-bo-iter-input").value = "2"
            modal.query_one("#obj-bo-workers-input").value = "2"
            await pilot.pause(0.05)

            btn_ok = modal.query_one("#btn-ok")
            btn_ok.focus()
            btn_ok.scroll_visible(animate=False)
            await pilot.press("enter")

            for _ in range(120):
                await pilot.pause(0.5)
                if isinstance(app.screen, ObjectivesResultModal):
                    break

            res_modal = app.screen
            assert isinstance(res_modal, ObjectivesResultModal)
            pareto_list = res_modal.query_one("#pareto-list")
            assert pareto_list.option_count >= 1
            # Select first Pareto solution and apply it to the flowsheet
            pareto_list.highlighted = 0
            await pilot.pause(0.05)
            btn_apply = res_modal.query_one("#btn-apply")
            btn_apply.focus()
            btn_apply.scroll_visible(animate=False)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert app.dirty is True

    asyncio.run(_run())


def test_batch_parallel_bayesian_optimization():
    """Batch-parallel BO (Kriging Believer + ProcessPoolExecutor) should converge cleanly."""
    fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
    res = run_bayesian_optimization(
        fs,
        variables=[
            {
                "unit_name": "SolventMakeup",
                "param_path": "target_amine_mol_s",
                "min_value": 36.0,
                "max_value": 56.0,
            },
            {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": 1.5e6,
                "max_value": 2.4e6,
            },
        ],
        objective_metric="specific_reboiler_duty_GJ_per_tCO2",
        objective_sense="min",
        constraints=["co2_capture_rate_pct >= 90.0"],
        n_init=4,
        n_iter=4,
        n_workers=2,
        batch_size=2,
        seed=42,
    )
    assert res["n_evaluations"] == 8
    assert res["n_workers"] == 2
    assert res["batch_size"] == 2
    assert res["n_feasible"] >= 1
    assert res["converged"] is True
    assert any(h["phase"] == "bo_cei_batch" for h in res["history"])


def test_feed_stream_as_decision_variable_and_generic_design_spec():
    """Feed stream properties (T_C, P_bar, molar_flows, total_molar_flow) should work as variables."""
    from chemsim.flowsheet import get_unit_param, set_unit_param, solve_design_spec

    fs = flowsheet_to_dict(get_preset("toy_closed_loop"))
    t_init = get_unit_param(fs, "FlueGas", "T_C")
    assert 20.0 <= t_init <= 80.0

    fs2 = set_unit_param(fs, "FlueGas", "T_C", 55.0)
    assert get_unit_param(fs2, "FlueGas", "T_C") == pytest.approx(55.0)
    assert get_unit_param(fs2, "Feed", "FlueGas.T_C") == pytest.approx(55.0)

    fs3 = set_unit_param(fs, "FlueGas", "P_bar", 1.5)
    assert get_unit_param(fs3, "FlueGas", "P_bar") == pytest.approx(1.5)

    tot0 = get_unit_param(fs, "FlueGas", "total_molar_flow")
    fs4 = set_unit_param(fs, "FlueGas", "total_molar_flow", tot0 * 1.2)
    assert get_unit_param(fs4, "FlueGas", "total_molar_flow") == pytest.approx(tot0 * 1.2)

    # Generic Design Spec: adjust feed stream T_C on a simple Feed -> Heater -> Product flowsheet
    generic_fs = {
        "name": "Generic Heater Loop",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [
            {
                "name": "Inlet",
                "unit_type": "Feed",
                "params": {
                    "T": 313.15,
                    "P": 101325.0,
                    "molar_flows": {"H2O": 100.0, "CO2": 5.0, "N2": 50.0, "O2": 5.0, "ToyAmineA": 0.0},
                },
            },
            {
                "name": "Heater1",
                "unit_type": "Heater",
                "params": {"spec": "duty", "duty": 50000.0},
            },
            {"name": "Outlet", "unit_type": "Product", "params": {}},
        ],
        "connections": [
            {
                "stream_name": "Feed1",
                "from_unit": "Inlet",
                "from_port": "out",
                "to_unit": "Heater1",
                "to_port": "in",
                "is_tear": False,
            },
            {
                "stream_name": "HotOut",
                "from_unit": "Heater1",
                "from_port": "out",
                "to_unit": "Outlet",
                "to_port": "in",
                "is_tear": False,
            },
        ],
        "feed_streams": {},
        "tear_guesses": {},
    }
    ds = solve_design_spec(
        generic_fs,
        unit_name="Feed1",
        param_path="T_C",
        target_metric="stream.HotOut.T_C",
        target_value=60.0,
        target_tol=0.1,
        max_evals=12,
    )
    assert ds["converged"] is True
    assert abs(ds["achieved_value"] - 60.0) <= 0.15


def test_tui_generic_flowsheet_objectives_modal():
    """On a non-absorption flowsheet, TUI ObjectivesModal should leave capture/SRD blank and run generic Design Spec."""
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        ObjectivesModal,
        ObjectivesResultModal,
    )

    generic_fs = {
        "name": "Generic Heater",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [
            {"name": "Inlet", "unit_type": "Feed", "params": {}},
            {
                "name": "Heater1",
                "unit_type": "Heater",
                "params": {"spec": "duty", "duty": 50000.0},
            },
            {"name": "Outlet", "unit_type": "Product", "params": {}},
        ],
        "connections": [
            {
                "stream_name": "Feed1",
                "from_unit": "Inlet",
                "from_port": "out",
                "to_unit": "Heater1",
                "to_port": "in",
                "is_tear": False,
            },
            {
                "stream_name": "HotOut",
                "from_unit": "Heater1",
                "from_port": "out",
                "to_unit": "Outlet",
                "to_port": "in",
                "is_tear": False,
            },
        ],
        "feed_streams": {
            "Feed1": {
                "name": "Feed1",
                "T": 313.15,
                "P": 101325.0,
                "molar_flows": {"H2O": 100.0, "CO2": 5.0, "N2": 50.0, "O2": 5.0, "ToyAmineA": 0.0},
            }
        },
        "tear_guesses": {},
    }

    async def _run() -> None:
        app = ChemSimTopologyApp(generic_fs)
        async with app.run_test(size=(120, 60)) as pilot:
            await pilot.pause(0.1)
            await pilot.click("#btn-objectives")
            await pilot.pause(0.1)
            modal = app.screen
            assert isinstance(modal, ObjectivesModal)
            # Non-absorption flowsheet leaves CO2 capture & SRD blank
            assert modal.query_one("#obj-cap-input").value == ""
            assert modal.query_one("#obj-srd-input").value == ""

            sel = modal.query_one("#obj-mode-select")
            sel.value = "design_spec"
            await pilot.pause(0.05)
            modal.query_one("#obj-ds-var-input").value = "Heater1:duty"
            modal.query_one("#obj-ds-metric-input").value = "stream.HotOut.T_C"
            modal.query_one("#obj-ds-target-input").value = "65.0"
            await pilot.pause(0.05)

            btn_ok = modal.query_one("#btn-ok")
            btn_ok.focus()
            btn_ok.scroll_visible(animate=False)
            await pilot.press("enter")

            for _ in range(60):
                await pilot.pause(0.25)
                if isinstance(app.screen, ObjectivesResultModal):
                    break

            res_modal = app.screen
            assert isinstance(res_modal, ObjectivesResultModal)
            assert res_modal._result["converged"] is True
            assert abs(res_modal._result["solver_details"]["achieved_value"] - 65.0) <= 0.15
            await pilot.click("#btn-close")

    asyncio.run(_run())
