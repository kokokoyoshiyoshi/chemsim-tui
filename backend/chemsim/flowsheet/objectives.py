"""User-defined process objectives, custom KPI formulas, target checks, and auto-solving."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

from chemsim.flowsheet.analysis import (
    extract_metric,
    optimize_operating_point,
    serialize_simulation_result,
    solve_design_spec,
)
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver, SimulationResult

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}
_VALID_OPS = {">=", "<=", "==", ">", "<"}

# Matches dotted metric identifiers like unit.Absorber.max_T_C or stream.CleanGas.T_C
_METRIC_PATH_RE = re.compile(r"\b(?:unit|stream)\.[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+\b")


def _extract_from_sim_dict(sim_dict: dict[str, Any], metric: str) -> float | None:
    kpis = sim_dict.get("kpis", {}) or {}
    if metric in kpis:
        val = kpis.get(metric)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
        return None

    if metric.startswith("unit."):
        parts = metric.split(".")[1:]
        curr: Any = sim_dict.get("unit_results", {})
        for p in parts:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
        return None

    if metric.startswith("stream."):
        parts = metric.split(".")[1:]
        curr = sim_dict.get("streams", {})
        for p in parts:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
        return None

    return None


def _resolve_metric(
    sim: SimulationResult | dict[str, Any],
    metric: str,
    extra_vars: dict[str, float] | None = None,
) -> float | None:
    if extra_vars and metric in extra_vars:
        return float(extra_vars[metric])
    if isinstance(sim, SimulationResult):
        return extract_metric(sim, metric)
    return _extract_from_sim_dict(sim, metric)


def safe_eval_metric_expr(
    expr: str,
    sim: SimulationResult | dict[str, Any],
    extra_vars: dict[str, float] | None = None,
) -> float:
    """Safely evaluate a user-defined arithmetic KPI expression against simulation results.

    Supports:
    - Arithmetic operators: ``+``, ``-``, ``*``, ``/``, ``**``, unary ``+``/``-``
    - Functions: ``abs``, ``min``, ``max``, ``sqrt``, ``log``, ``log10``, ``exp``
    - Built-in KPI names (e.g. ``co2_capture_rate_pct``, ``specific_reboiler_duty_GJ_per_tCO2``)
    - Dotted paths: ``unit.<Unit>.<field>`` and ``stream.<Stream>.<field>``
    - Previously defined custom metric names passed in ``extra_vars``
    """
    raw = (expr or "").strip()
    if not raw:
        raise ValueError("Metric expression cannot be empty.")

    # Rewrite dotted unit.*/stream.* paths into safe placeholder identifiers for AST parsing
    path_values: dict[str, float] = {}

    def _replace_path(match: re.Match[str]) -> str:
        full_path = match.group(0)
        val = _resolve_metric(sim, full_path, extra_vars)
        if val is None:
            raise KeyError(f"Metric '{full_path}' is not available in simulation results.")
        key = f"__m_{len(path_values)}"
        path_values[key] = float(val)
        return key

    rewritten = _METRIC_PATH_RE.sub(_replace_path, raw)
    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid metric expression '{expr}': {exc.msg}") from exc

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError(f"Unsupported constant in expression: {node.value!r}")
        if isinstance(node, ast.Name):
            ident = node.id
            if ident in path_values:
                return path_values[ident]
            val = _resolve_metric(sim, ident, extra_vars)
            if val is None:
                raise KeyError(f"Unknown metric variable '{ident}' in expression '{expr}'.")
            return float(val)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Div) and abs(right) <= 1.0e-30:
                raise ZeroDivisionError(f"Division by zero in expression '{expr}'.")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Function '{fname}' is not allowed in metric expressions.")
            args = [_eval_node(a) for a in node.args]
            return float(_SAFE_FUNCS[fname](*args))
        raise ValueError(f"Unsupported syntax '{type(node).__name__}' in metric expression '{expr}'.")

    result = _eval_node(tree)
    if not math.isfinite(result):
        raise ValueError(f"Expression '{expr}' evaluated to non-finite value {result}.")
    return result


def evaluate_objectives(
    sim: SimulationResult | dict[str, Any],
    objectives_spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate user-defined custom metrics and target constraints against a simulation result.

    ``objectives_spec`` format::

        {
            "custom_metrics": {
                "total_cooling_MW": "abs(unit.LeanCooler.duty_kW)/1000 + abs(intercooling_duty_MW)"
            },
            "targets": [
                {"metric": "co2_capture_rate_pct", "op": ">=", "value": 90.0},
                {"metric": "specific_reboiler_duty_GJ_per_tCO2", "op": "<=", "value": 3.6}
            ]
        }
    """
    custom_defs: dict[str, str] = dict(objectives_spec.get("custom_metrics") or {})
    computed_custom: dict[str, float] = {}
    custom_errors: dict[str, str] = {}

    for m_name, expr in custom_defs.items():
        try:
            computed_custom[str(m_name)] = safe_eval_metric_expr(str(expr), sim, computed_custom)
        except Exception as exc:
            custom_errors[str(m_name)] = str(exc)

    target_results: list[dict[str, Any]] = []
    all_passed = True

    for t in objectives_spec.get("targets") or []:
        metric = str(t.get("metric", "")).strip()
        op = str(t.get("op", ">=")).strip()
        target_val = float(t.get("value", 0.0))
        tol = float(t.get("tol", 0.05))
        label = str(t.get("label") or f"{metric} {op} {target_val:g}")

        if op not in _VALID_OPS:
            raise ValueError(f"Unsupported target operator '{op}'. Valid: {sorted(_VALID_OPS)}")

        actual = _resolve_metric(sim, metric, computed_custom)
        if actual is None:
            try:
                actual = safe_eval_metric_expr(metric, sim, computed_custom)
            except Exception:
                actual = None

        if actual is None:
            passed = False
            margin = None
        elif op == ">=":
            passed = actual >= target_val - 1.0e-12
            margin = actual - target_val
        elif op == ">":
            passed = actual > target_val
            margin = actual - target_val
        elif op == "<=":
            passed = actual <= target_val + 1.0e-12
            margin = target_val - actual
        elif op == "<":
            passed = actual < target_val
            margin = target_val - actual
        else:  # "=="
            passed = abs(actual - target_val) <= tol
            margin = tol - abs(actual - target_val)

        if not passed:
            all_passed = False

        target_results.append(
            {
                "label": label,
                "metric": metric,
                "op": op,
                "target": target_val,
                "actual": actual,
                "passed": bool(passed),
                "margin": margin,
            }
        )

    return {
        "all_passed": bool(all_passed and not custom_errors),
        "n_passed": sum(1 for r in target_results if r["passed"]),
        "n_targets": len(target_results),
        "custom_metrics": computed_custom,
        "custom_errors": custom_errors,
        "targets": target_results,
    }


def run_with_objectives(
    flowsheet: Any,
    objectives_spec: dict[str, Any],
    *,
    max_iter: int = 50,
    tol: float = 1.0e-6,
) -> dict[str, Any]:
    """Run simulation / Design Spec / Optimization and evaluate all user-defined objectives.

    Supported ``objectives_spec["mode"]`` values:
    - ``"evaluate"`` (default): Solve flowsheet once and evaluate custom metrics & targets.
    - ``"design_spec"``: Solve for a target metric via ``solve_design_spec`` using
      ``objectives_spec["design_spec"]``, then evaluate all custom metrics & targets.
    - ``"optimize"``: Optimize an objective metric via ``optimize_operating_point`` using
      ``objectives_spec["optimize"]``, then evaluate all custom metrics & targets.
    """
    fs_dict = flowsheet_to_dict(flowsheet) if not isinstance(flowsheet, dict) else dict(flowsheet)
    mode = str(objectives_spec.get("mode", "evaluate")).strip().lower()

    solver_details: dict[str, Any] = {}
    optimal_flowsheet = fs_dict

    if mode == "evaluate":
        fs_obj = flowsheet_from_dict(fs_dict)
        res = FlowsheetSolver(fs_obj, max_iter=max_iter, tol=tol).solve()
        sim_dict = serialize_simulation_result(res, fs_obj)
        converged = bool(res.converged)
    elif mode == "design_spec":
        ds_cfg = dict(objectives_spec.get("design_spec") or {})
        ds_min = ds_cfg.get("min_value")
        ds_max = ds_cfg.get("max_value")
        ds_init = ds_cfg.get("initial_guess")
        ds_res = solve_design_spec(
            fs_dict,
            unit_name=str(ds_cfg["unit_name"]),
            param_path=str(ds_cfg["param_path"]),
            min_value=float(ds_min) if ds_min is not None else None,
            max_value=float(ds_max) if ds_max is not None else None,
            target_metric=str(ds_cfg.get("target_metric", "co2_capture_rate_pct")),
            target_value=float(ds_cfg.get("target_value", 90.0)),
            target_tol=float(ds_cfg.get("target_tol", 0.05)),
            max_evals=int(ds_cfg.get("max_evals", 20)),
            max_iter=max_iter,
            tol=max(tol, 1.0e-5),
            initial_guess=float(ds_init) if ds_init is not None else None,
        )
        sim_dict = ds_res["best_simulation"]
        optimal_flowsheet = ds_res.get("optimal_flowsheet") or sim_dict.get("flowsheet") or fs_dict
        converged = bool(ds_res["converged"])
        solver_details = {
            "message": ds_res["message"],
            "unit_name": ds_res["unit_name"],
            "param_path": ds_res["param_path"],
            "optimal_value": ds_res["optimal_value"],
            "achieved_value": ds_res["achieved_value"],
            "evaluations": ds_res["evaluations"],
        }
    elif mode == "optimize":
        opt_cfg = dict(objectives_spec.get("optimize") or {})
        opt_min = opt_cfg.get("min_value")
        opt_max = opt_cfg.get("max_value")
        opt_init = opt_cfg.get("initial_guess")
        opt_res = optimize_operating_point(
            fs_dict,
            unit_name=str(opt_cfg["unit_name"]),
            param_path=str(opt_cfg["param_path"]),
            min_value=float(opt_min) if opt_min is not None else None,
            max_value=float(opt_max) if opt_max is not None else None,
            objective_metric=str(
                opt_cfg.get("objective_metric", "specific_reboiler_duty_GJ_per_tCO2")
            ),
            objective_sense=str(opt_cfg.get("objective_sense", "min")),
            design_spec=opt_cfg.get("design_spec"),
            max_evals=int(opt_cfg.get("max_evals", 12)),
            max_iter=max_iter,
            tol=max(tol, 1.0e-5),
            initial_guess=float(opt_init) if opt_init is not None else None,
        )
        sim_dict = opt_res["best_simulation"]
        optimal_flowsheet = opt_res["optimal_flowsheet"]
        converged = bool(opt_res["converged"])
        solver_details = {
            "message": opt_res["message"],
            "unit_name": opt_res["unit_name"],
            "param_path": opt_res["param_path"],
            "optimal_param_value": opt_res["optimal_param_value"],
            "optimal_objective_value": opt_res["optimal_objective_value"],
            "evaluations": opt_res["evaluations"],
        }
    elif mode == "bayes_opt":
        from chemsim.flowsheet.bayesian import run_bayesian_optimization

        bo_cfg = dict(objectives_spec.get("bayes_opt") or {})
        bo_res = run_bayesian_optimization(
            fs_dict,
            variables=list(bo_cfg.get("variables") or []),
            objective_metric=str(
                bo_cfg.get("objective_metric", "specific_reboiler_duty_GJ_per_tCO2")
            ),
            objective_sense=str(bo_cfg.get("objective_sense", "min")),
            constraints=bo_cfg.get("constraints") or objectives_spec.get("targets"),
            custom_metrics=objectives_spec.get("custom_metrics"),
            design_spec=bo_cfg.get("design_spec"),
            n_init=bo_cfg.get("n_init"),
            n_iter=int(bo_cfg.get("n_iter", 8)),
            seed=int(bo_cfg.get("seed", 42)),
            max_iter=max_iter,
            tol=max(tol, 1.0e-5),
            acceleration=str(bo_cfg.get("acceleration", "auto")),
            n_workers=int(bo_cfg.get("n_workers", 1)),
            batch_size=bo_cfg.get("batch_size"),
        )
        sim_dict = bo_res.get("best_simulation") or serialize_simulation_result(
            FlowsheetSolver(flowsheet_from_dict(fs_dict), max_iter=max_iter, tol=tol).solve(),
            flowsheet_from_dict(fs_dict),
        )
        optimal_flowsheet = bo_res.get("optimal_flowsheet") or fs_dict
        converged = bool(bo_res.get("converged"))
        best_case = bo_res.get("best_case") or {}
        solver_details = {
            "message": bo_res["message"],
            "method": bo_res["method"],
            "evaluations": bo_res["n_evaluations"],
            "n_feasible": bo_res["n_feasible"],
            "n_workers": bo_res.get("n_workers", 1),
            "best_params": best_case.get("params", {}),
            "optimal_objective_value": best_case.get("objective_value"),
        }
    elif mode == "parego":
        from chemsim.flowsheet.bayesian import run_multiobjective_bayesian_optimization

        pg_cfg = dict(objectives_spec.get("parego") or {})
        pg_res = run_multiobjective_bayesian_optimization(
            fs_dict,
            variables=list(pg_cfg.get("variables") or []),
            objectives=list(pg_cfg.get("objectives") or []),
            constraints=pg_cfg.get("constraints") or objectives_spec.get("targets"),
            custom_metrics=objectives_spec.get("custom_metrics"),
            design_spec=pg_cfg.get("design_spec"),
            n_init=pg_cfg.get("n_init"),
            n_iter=int(pg_cfg.get("n_iter", 10)),
            seed=int(pg_cfg.get("seed", 42)),
            max_iter=max_iter,
            tol=max(tol, 1.0e-5),
            acceleration=str(pg_cfg.get("acceleration", "auto")),
            n_workers=int(pg_cfg.get("n_workers", 1)),
            batch_size=pg_cfg.get("batch_size"),
        )
        sim_dict = pg_res.get("best_simulation") or serialize_simulation_result(
            FlowsheetSolver(flowsheet_from_dict(fs_dict), max_iter=max_iter, tol=tol).solve(),
            flowsheet_from_dict(fs_dict),
        )
        optimal_flowsheet = pg_res.get("optimal_flowsheet") or fs_dict
        converged = bool(pg_res.get("n_pareto", 0) > 0)
        knee = pg_res.get("knee_point") or {}
        solver_details = {
            "message": pg_res["message"],
            "method": pg_res["method"],
            "evaluations": pg_res["n_candidates"],
            "n_pareto": pg_res["n_pareto"],
            "n_workers": pg_res.get("n_workers", 1),
            "knee_index": knee.get("index"),
            "knee_params": knee.get("params", {}),
            "knee_objectives": knee.get("objectives", {}),
            "pareto_front": pg_res.get("pareto_front", []),
            "pareto_flowsheets": pg_res.get("pareto_flowsheets", {}),
        }
    else:
        raise ValueError(
            f"Unsupported objectives mode '{mode}'. Use 'evaluate', 'design_spec', 'optimize', 'bayes_opt', or 'parego'."
        )

    evaluation = evaluate_objectives(sim_dict, objectives_spec)
    return {
        "mode": mode,
        "converged": converged,
        "all_passed": evaluation["all_passed"],
        "evaluation": evaluation,
        "solver_details": solver_details,
        "kpis": dict(sim_dict.get("kpis", {})),
        "simulation": sim_dict,
        "optimal_flowsheet": optimal_flowsheet,
    }
