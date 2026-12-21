"""Multi-objective Pareto front optimization for chemical absorption flowsheets."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from chemsim.flowsheet.analysis import (
    _apply_warm_tears,
    _kpis_summary,
    serialize_simulation_result,
    set_unit_param,
    solve_design_spec,
)
from chemsim.flowsheet.objectives import safe_eval_metric_expr
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver, SimulationResult

_INT_PARAM_PATHS = {"n_stages", "liquid_feed_stage", "liquid_feed_2_stage", "vapor_feed_stage"}


def _coerce_param_value(param_path: str, val: float) -> float | int:
    if param_path in _INT_PARAM_PATHS:
        return max(2, int(round(val)))
    return float(val)


def _apply_var_value(
    fs_dict: dict[str, Any], unit_name: str, param_path: str, value: float
) -> dict[str, Any]:
    coerced = _coerce_param_value(param_path, value)
    mutated = set_unit_param(fs_dict, unit_name, param_path, float(coerced))
    if isinstance(coerced, int):
        for u in mutated.get("units", []):
            if u.get("name") == unit_name:
                u.setdefault("params", {})[param_path] = coerced
                break
    return mutated


def _generate_candidates(
    variables: list[dict[str, Any]],
    sampling: str = "grid",
    n_samples: int | None = None,
    seed: int = 42,
) -> list[list[float]]:
    """Generate candidate parameter vectors with serpentine ordering for warm-start reuse."""
    if not variables:
        raise ValueError("At least one decision variable is required for Pareto optimization.")

    mode = str(sampling or "grid").strip().lower()
    if mode == "lhs":
        n_dim = len(variables)
        n_pts = int(n_samples) if n_samples is not None else max(8, 4 * n_dim)
        n_pts = max(2, n_pts)
        rng = np.random.default_rng(seed)
        samples = np.zeros((n_pts, n_dim), dtype=float)
        for j, v in enumerate(variables):
            lo = float(v["min_value"])
            hi = float(v["max_value"])
            if lo > hi:
                lo, hi = hi, lo
            perm = rng.permutation(n_pts)
            u = (perm + rng.uniform(0.0, 1.0, size=n_pts)) / float(n_pts)
            samples[:, j] = lo + u * (hi - lo)
        # Sort by first dimension to preserve warm-start continuity
        order = np.argsort(samples[:, 0])
        return [[float(x) for x in samples[idx]] for idx in order]

    # Deterministic Cartesian grid (with serpentine traversal on 2nd dim for warm-start stability)
    axes: list[list[float]] = []
    for v in variables:
        if v.get("values"):
            axis = [float(x) for x in v["values"]]
        else:
            lo = float(v["min_value"])
            hi = float(v["max_value"])
            n_p = max(2, int(v.get("n_points", 5)))
            axis = [float(x) for x in np.linspace(lo, hi, n_p)]
        axes.append(axis)

    if len(axes) == 1:
        return [[x] for x in axes[0]]

    if len(axes) == 2:
        combos: list[list[float]] = []
        for i, x0 in enumerate(axes[0]):
            y_axis = axes[1] if (i % 2 == 0) else list(reversed(axes[1]))
            for x1 in y_axis:
                combos.append([x0, x1])
        return combos

    # General N-D grid
    combos = [[]]
    for axis in axes:
        combos = [c + [val] for c in combos for val in axis]
    return combos


def extract_pareto_front(
    points: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Identify non-dominated Pareto-optimal points and the normalized utopia knee point.

    Each entry in ``objectives`` has ``{"metric": str, "sense": "min" | "max"}``.
    Mutates ``is_pareto`` and ``utopia_distance`` fields on each point in ``points``.
    """
    if len(objectives) < 2:
        raise ValueError("Pareto optimization requires at least 2 objectives.")

    senses = [str(o.get("sense", "min")).strip().lower() for o in objectives]
    metrics = [str(o["metric"]).strip() for o in objectives]
    for s in senses:
        if s not in ("min", "max"):
            raise ValueError(f"Unsupported objective sense '{s}'. Use 'min' or 'max'.")

    feasible_indices: list[int] = []
    vectors: dict[int, list[float]] = {}
    for idx, pt in enumerate(points):
        pt["is_pareto"] = False
        pt["utopia_distance"] = None
        if not pt.get("feasible", False):
            continue
        obj_map = pt.get("objectives", {}) or {}
        vec: list[float] = []
        valid = True
        for m, sense in zip(metrics, senses):
            val = obj_map.get(m)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                valid = False
                break
            # Convert all objectives into minimization form for dominance check
            vec.append(float(val) if sense == "min" else -float(val))
        if valid:
            feasible_indices.append(idx)
            vectors[idx] = vec

    pareto_indices: list[int] = []
    for i in feasible_indices:
        vi = vectors[i]
        dominated = False
        for j in feasible_indices:
            if i == j:
                continue
            vj = vectors[j]
            if all(a <= b + 1.0e-12 for a, b in zip(vj, vi)) and any(
                a < b - 1.0e-12 for a, b in zip(vj, vi)
            ):
                dominated = True
                break
        if not dominated:
            pareto_indices.append(i)
            points[i]["is_pareto"] = True

    if not pareto_indices:
        return [], None

    # Normalize on Pareto front to find closest point to utopia (0, 0, ...)
    p_vecs = np.array([vectors[i] for i in pareto_indices], dtype=float)
    mins = np.min(p_vecs, axis=0)
    maxs = np.max(p_vecs, axis=0)
    spans = np.where(maxs - mins > 1.0e-12, maxs - mins, 1.0)

    best_idx: int | None = None
    best_dist = float("inf")
    for row_i, pt_idx in enumerate(pareto_indices):
        norm = (p_vecs[row_i] - mins) / spans
        dist = float(np.linalg.norm(norm))
        points[pt_idx]["utopia_distance"] = round(dist, 6)
        if dist < best_dist:
            best_dist = dist
            best_idx = pt_idx

    # Sort Pareto front by first objective (in minimization orientation)
    pareto_indices.sort(key=lambda idx: vectors[idx][0])
    pareto_front = [points[idx] for idx in pareto_indices]
    knee = points[best_idx] if best_idx is not None else None
    return pareto_front, knee


def run_pareto_optimization(
    flowsheet: Any,
    variables: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    *,
    custom_metrics: dict[str, str] | None = None,
    targets: list[dict[str, Any]] | None = None,
    design_spec: dict[str, Any] | None = None,
    sampling: str = "grid",
    n_samples: int | None = None,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    seed: int = 42,
    n_workers: int = 1,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Explore multi-objective tradeoffs (e.g. SRD vs packing height / L/G / work) and extract Pareto front.

    Supports:
    - 1 to 4 decision variables (grid or Latin Hypercube sampling)
    - Optional inner ``design_spec`` at every candidate (e.g. hold 90% CO2 capture via reboiler duty)
    - User-defined ``custom_metrics`` expressions and ``targets`` hard constraints via ``objectives.py``
    - Variable aliases inside objective/custom expressions: ``var_0``, ``var_1``, and ``<Unit>__<param>``
    """
    if len(objectives) < 2:
        raise ValueError("Pareto optimization requires at least 2 objectives.")

    base_fs_dict = flowsheet_to_dict(flowsheet) if not isinstance(flowsheet, dict) else copy.deepcopy(flowsheet)

    if str(sampling or "grid").strip().lower() in ("bo", "parego", "bayesian"):
        from chemsim.flowsheet.bayesian import run_multiobjective_bayesian_optimization

        total_budget = int(n_samples) if n_samples is not None else max(12, 4 * len(variables) + 6)
        n_init = max(4, min(total_budget // 2, 2 * len(variables) + 2))
        n_iter = max(0, total_budget - n_init)
        return run_multiobjective_bayesian_optimization(
            base_fs_dict,
            variables=variables,
            objectives=objectives,
            constraints=targets,
            custom_metrics=custom_metrics,
            design_spec=design_spec,
            n_init=n_init,
            n_iter=n_iter,
            seed=seed,
            max_iter=max_iter,
            tol=tol,
            n_workers=n_workers,
            batch_size=batch_size,
        )

    candidates = _generate_candidates(variables, sampling=sampling, n_samples=n_samples, seed=seed)

    points: list[dict[str, Any]] = []
    point_flowsheets: dict[int, dict[str, Any]] = {}
    warm_res: SimulationResult | None = None
    last_ds_val: float | None = None

    for pt_id, vec in enumerate(candidates):
        mutated = copy.deepcopy(base_fs_dict)
        param_map: dict[str, float | int] = {}
        extra_vars: dict[str, float] = {}

        for v_idx, (v_cfg, raw_val) in enumerate(zip(variables, vec)):
            u_name = str(v_cfg["unit_name"])
            p_path = str(v_cfg["param_path"])
            coerced = _coerce_param_value(p_path, raw_val)
            mutated = _apply_var_value(mutated, u_name, p_path, float(coerced))
            key = f"{u_name}.{p_path}"
            param_map[key] = coerced
            extra_vars[f"var_{v_idx}"] = float(coerced)
            safe_alias = f"{u_name}__{p_path.replace('.', '_')}"
            extra_vars[safe_alias] = float(coerced)

        ds_val: float | None = None
        sim_dict: dict[str, Any] | None = None
        converged = False
        solved_fs_dict = mutated
        error_msg: str | None = None

        try:
            if design_spec:
                ds_min = design_spec.get("min_value")
                ds_max = design_spec.get("max_value")
                ds_res = solve_design_spec(
                    mutated,
                    unit_name=str(design_spec["unit_name"]),
                    param_path=str(design_spec["param_path"]),
                    min_value=float(ds_min) if ds_min is not None else None,
                    max_value=float(ds_max) if ds_max is not None else None,
                    target_metric=str(design_spec.get("target_metric", "co2_capture_rate_pct")),
                    target_value=float(design_spec.get("target_value", 90.0)),
                    target_tol=float(design_spec.get("target_tol", 0.15)),
                    max_evals=int(design_spec.get("max_evals", 16)),
                    max_iter=max_iter,
                    tol=tol,
                    initial_guess=last_ds_val,
                )
                converged = bool(ds_res.get("converged", False))
                sim_dict = ds_res.get("best_simulation")
                ds_val = ds_res.get("optimal_value")
                if ds_val is not None:
                    last_ds_val = float(ds_val)
                if ds_res.get("optimal_flowsheet"):
                    solved_fs_dict = ds_res["optimal_flowsheet"]
            else:
                if warm_res is not None and warm_res.converged:
                    warm_dict = _apply_warm_tears(copy.deepcopy(mutated), warm_res)
                    try:
                        fs_w = flowsheet_from_dict(warm_dict)
                        res_w = FlowsheetSolver(fs_w, max_iter=max_iter, tol=tol).solve()
                        if res_w.converged:
                            warm_res = res_w
                            converged = True
                            sim_dict = serialize_simulation_result(res_w, fs_w)
                            solved_fs_dict = sim_dict["flowsheet"]
                    except Exception:
                        sim_dict = None
                if sim_dict is None:
                    fs_b = flowsheet_from_dict(mutated)
                    res_b = FlowsheetSolver(fs_b, max_iter=max_iter, tol=tol).solve()
                    converged = bool(res_b.converged)
                    if converged:
                        warm_res = res_b
                    sim_dict = serialize_simulation_result(res_b, fs_b)
                    solved_fs_dict = sim_dict["flowsheet"]
        except Exception as exc:
            error_msg = str(exc)
            converged = False

        computed_custom: dict[str, float] = {}
        eval_passed = True
        target_results: list[dict[str, Any]] = []
        obj_values: dict[str, float | None] = {}

        if sim_dict is not None:
            # Evaluate custom metrics with decision variable aliases available
            for m_name, expr in (custom_metrics or {}).items():
                try:
                    computed_custom[str(m_name)] = safe_eval_metric_expr(
                        str(expr), sim_dict, {**extra_vars, **computed_custom}
                    )
                except Exception:
                    pass

            if targets:
                all_vars = {**extra_vars, **computed_custom}
                eval_passed = True
                target_results = []
                for t in targets:
                    metric_t = str(t.get("metric", "")).strip()
                    op_t = str(t.get("op", ">=")).strip()
                    if op_t not in (">=", ">", "<=", "<", "=="):
                        raise ValueError(
                            f"Unsupported target operator '{op_t}'. Valid: ['<', '<=', '==', '>', '>=']"
                        )
                    t_val = float(t.get("value", 0.0))
                    t_tol = float(t.get("tol", 0.05))
                    try:
                        actual = safe_eval_metric_expr(metric_t, sim_dict, all_vars)
                    except Exception:
                        actual = None
                    if actual is None:
                        passed = False
                    elif op_t == ">=":
                        passed = actual >= t_val - 1.0e-12
                    elif op_t == ">":
                        passed = actual > t_val
                    elif op_t == "<=":
                        passed = actual <= t_val + 1.0e-12
                    elif op_t == "<":
                        passed = actual < t_val
                    else:
                        passed = abs(actual - t_val) <= t_tol
                    if not passed:
                        eval_passed = False
                    target_results.append(
                        {"metric": metric_t, "op": op_t, "target": t_val, "actual": actual, "passed": passed}
                    )

            all_vars = {**extra_vars, **computed_custom}
            for o in objectives:
                m_expr = str(o["metric"]).strip()
                try:
                    obj_values[m_expr] = safe_eval_metric_expr(m_expr, sim_dict, all_vars)
                except Exception:
                    obj_values[m_expr] = None

        all_obj_valid = all(
            v is not None and math.isfinite(float(v)) for v in obj_values.values()
        ) and len(obj_values) == len(objectives)
        feasible = bool(converged and eval_passed and all_obj_valid)

        kpis_short = {}
        if sim_dict is not None:
            k = sim_dict.get("kpis", {}) or {}
            kpis_short = {
                "co2_capture_rate_pct": k.get("co2_capture_rate_pct"),
                "specific_reboiler_duty_GJ_per_tCO2": k.get("specific_reboiler_duty_GJ_per_tCO2"),
                "reboiler_duty_MW": k.get("reboiler_duty_MW"),
                "compressor_work_kW": k.get("compressor_work_kW"),
                "total_work_kW": k.get("total_work_kW"),
                "lean_loading": k.get("lean_loading"),
                "rich_loading": k.get("rich_loading"),
                "absorber_max_T_C": k.get("absorber_max_T_C"),
            }

        pt_entry = {
            "id": pt_id,
            "params": param_map,
            "converged": converged,
            "feasible": feasible,
            "design_spec_value": ds_val,
            "objectives": obj_values,
            "custom_metrics": computed_custom,
            "targets": target_results,
            "kpis": kpis_short,
            "error": error_msg,
            "is_pareto": False,
            "utopia_distance": None,
        }
        points.append(pt_entry)
        point_flowsheets[pt_id] = solved_fs_dict

    pareto_front, knee_point = extract_pareto_front(points, objectives)
    knee_flowsheet = point_flowsheets.get(knee_point["id"]) if knee_point is not None else None

    return {
        "variables": variables,
        "objectives": [
            {
                "metric": str(o["metric"]).strip(),
                "sense": str(o.get("sense", "min")).strip().lower(),
                "label": str(o.get("label") or o["metric"]),
            }
            for o in objectives
        ],
        "sampling": sampling,
        "n_total": len(points),
        "n_converged": sum(1 for p in points if p["converged"]),
        "n_feasible": sum(1 for p in points if p["feasible"]),
        "n_pareto": len(pareto_front),
        "points": points,
        "pareto_front": pareto_front,
        "knee_point": knee_point,
        "knee_flowsheet": knee_flowsheet,
    }
