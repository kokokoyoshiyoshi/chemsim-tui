"""Process analysis tools: Design Spec solver, sensitivity sweeps, and operating-point optimization."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar, bar_to_Pa
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver, SimulationResult


class _EarlyStopOptimization(Exception):
    """Internal control-flow signal to stop Brent search once tolerance is satisfied."""


class _EvaluationFailed(Exception):
    """Internal signal when a trial simulation yields no finite target metric."""


_FEED_PREFIXES = {"feed", "feed_stream", "feed_streams", "stream"}


def _resolve_feed_stream_target(
    flowsheet_dict: dict[str, Any], unit_name: str, param_path: str
) -> tuple[dict[str, Any], str] | None:
    """Resolve a feed-stream parameter reference from either ``feed_streams`` or ``Feed`` unit params.

    Supported forms:
    - ``unit_name="Feed"`` (or ``"stream"`` / ``"feed_stream"``), ``param_path="FlueGas.T_C"``
    - ``unit_name="FlueGas"`` (direct key in ``feed_streams`` or ``Feed`` unit name), ``param_path="T_C"``
    - ``unit_name="<FeedUnitName>"`` (a Feed unit whose outlet stream is in ``feed_streams``), ``param_path="T_C"``
    """
    feeds = flowsheet_dict.get("feed_streams")
    feeds_dict = feeds if isinstance(feeds, dict) else {}
    units = flowsheet_dict.get("units", [])

    def _find_feed_unit_params(name: str) -> dict[str, Any] | None:
        # Also allow looking up by outlet connection stream_name
        conn_from = None
        for conn in flowsheet_dict.get("connections", []):
            if conn.get("stream_name") == name:
                conn_from = conn.get("from_unit")
                break
        for u in units:
            if u.get("unit_type") == "Feed":
                p = u.get("params")
                if not isinstance(p, dict):
                    continue
                if u.get("name") in (name, conn_from) or p.get("stream_name") == name:
                    if "T" in p or "P" in p or "molar_flows" in p:
                        return p
        return None

    # Form 1: unit_name is a generic prefix like "Feed" or "stream"
    if unit_name.lower() in _FEED_PREFIXES and "." in param_path:
        s_name, sub_path = param_path.split(".", 1)
        if s_name in feeds_dict and isinstance(feeds_dict[s_name], dict):
            return feeds_dict[s_name], sub_path
        fp = _find_feed_unit_params(s_name)
        if fp is not None:
            return fp, sub_path

    # Form 2: unit_name directly matches a feed stream name in feed_streams or Feed unit outlet stream
    if unit_name in feeds_dict and isinstance(feeds_dict[unit_name], dict):
        return feeds_dict[unit_name], param_path
    fp_direct = _find_feed_unit_params(unit_name)
    if fp_direct is not None:
        return fp_direct, param_path

    # Form 3: unit_name is a Feed unit (either backing feed_streams or storing T/P/molar_flows in params)
    unit_obj = next((u for u in units if u.get("name") == unit_name), None)
    if unit_obj and unit_obj.get("unit_type") == "Feed":
        for conn in flowsheet_dict.get("connections", []):
            if conn.get("from_unit") == unit_name:
                s_name = str(conn.get("stream_name", ""))
                if s_name in feeds_dict and isinstance(feeds_dict[s_name], dict):
                    return feeds_dict[s_name], param_path
        fp = _find_feed_unit_params(unit_name)
        if fp is not None:
            return fp, param_path

    return None


def _validate_param_target(flowsheet_dict: dict[str, Any], unit_name: str, param_path: str) -> None:
    if _resolve_feed_stream_target(flowsheet_dict, unit_name, param_path) is not None:
        return
    _find_unit_dict(flowsheet_dict, unit_name)


def _find_unit_dict(flowsheet_dict: dict[str, Any], unit_name: str) -> dict[str, Any]:
    units = flowsheet_dict.get("units", [])
    for u in units:
        if u.get("name") == unit_name:
            return u
    available = sorted(str(u.get("name", "")) for u in units)
    feeds = sorted(str(k) for k in (flowsheet_dict.get("feed_streams") or {}).keys())
    raise KeyError(
        f"Unit or feed stream '{unit_name}' not found in flowsheet. "
        f"Units: {available}; Feed streams: {feeds}"
    )


def get_unit_param(flowsheet_dict: dict[str, Any], unit_name: str, param_path: str) -> float:
    """Read a numeric unit parameter, virtual 'P_column', or feed-stream property."""
    feed_target = _resolve_feed_stream_target(flowsheet_dict, unit_name, param_path)
    if feed_target is not None:
        s_dict, sub_path = feed_target
        if sub_path in ("T", "T_K"):
            return float(s_dict.get("T", 298.15))
        if sub_path == "T_C":
            return float(K_to_C(float(s_dict.get("T", 298.15))))
        if sub_path in ("P", "P_Pa"):
            return float(s_dict.get("P", 101325.0))
        if sub_path == "P_bar":
            return float(Pa_to_bar(float(s_dict.get("P", 101325.0))))
        if sub_path == "total_molar_flow":
            mf = s_dict.get("molar_flows") or {}
            return float(sum(max(0.0, float(v)) for v in mf.values()))
        if sub_path.startswith("molar_flows."):
            comp = sub_path.split(".", 1)[1]
            mf = s_dict.get("molar_flows") or {}
            return float(mf.get(comp, 0.0))
        raise KeyError(f"Unsupported feed stream parameter path '{sub_path}' for '{unit_name}'.")

    unit = _find_unit_dict(flowsheet_dict, unit_name)
    params = unit.get("params", {}) or {}
    if param_path == "P_column" and unit.get("unit_type") in ("Column", "Absorber", "Stripper"):
        return float(params.get("P_top", 101325.0))

    curr: Any = params
    for part in param_path.split("."):
        if not isinstance(curr, dict) or part not in curr:
            raise KeyError(f"Parameter path '{param_path}' not found on unit '{unit_name}'.")
        curr = curr[part]
    return float(curr)


def set_unit_param(
    flowsheet_dict: dict[str, Any], unit_name: str, param_path: str, value: float
) -> dict[str, Any]:
    """Return a deep-copied flowsheet dictionary with ``unit_name.param_path`` set to ``value``.

    Supports both unit parameters and boundary ``feed_streams`` properties
    (``T``, ``T_K``, ``T_C``, ``P``, ``P_Pa``, ``P_bar``, ``molar_flows.<Comp>``, ``total_molar_flow``).
    """
    fs_copy = copy.deepcopy(flowsheet_dict)
    f_val = float(value)

    feed_target = _resolve_feed_stream_target(fs_copy, unit_name, param_path)
    if feed_target is not None:
        s_dict, sub_path = feed_target
        if sub_path in ("T", "T_K"):
            s_dict["T"] = f_val
            return fs_copy
        if sub_path == "T_C":
            s_dict["T"] = float(C_to_K(f_val))
            return fs_copy
        if sub_path in ("P", "P_Pa"):
            s_dict["P"] = max(1.0, f_val)
            return fs_copy
        if sub_path == "P_bar":
            s_dict["P"] = max(1.0, float(bar_to_Pa(f_val)))
            return fs_copy
        if sub_path == "total_molar_flow":
            mf = s_dict.setdefault("molar_flows", {})
            old_tot = sum(max(0.0, float(v)) for v in mf.values())
            if old_tot > 0.0:
                scale = max(0.0, f_val) / old_tot
                for k in list(mf.keys()):
                    mf[k] = max(0.0, float(mf[k])) * scale
            return fs_copy
        if sub_path.startswith("molar_flows."):
            comp = sub_path.split(".", 1)[1]
            mf = s_dict.setdefault("molar_flows", {})
            mf[comp] = max(0.0, f_val)
            return fs_copy
        raise KeyError(f"Unsupported feed stream parameter path '{sub_path}' for '{unit_name}'.")

    unit = _find_unit_dict(fs_copy, unit_name)
    params = unit.setdefault("params", {})

    if param_path == "P_column" and unit.get("unit_type") in ("Column", "Absorber", "Stripper"):
        p_top_old = float(params.get("P_top", f_val))
        p_bot_old = float(params.get("P_bot", f_val))
        dp = max(0.0, p_bot_old - p_top_old)
        params["P_top"] = f_val
        params["P_bot"] = f_val + dp
        return fs_copy

    if (
        param_path.startswith("splits.")
        and unit.get("unit_type") == "Splitter"
        and isinstance(params.get("splits"), dict)
    ):
        splits = params["splits"]
        target_port = param_path.split(".", 1)[1]
        if target_port in splits and len(splits) == 2 and 0.0 <= f_val <= 1.0:
            other_port = next(k for k in splits if k != target_port)
            splits[target_port] = f_val
            splits[other_port] = max(0.0, 1.0 - f_val)
            return fs_copy

    parts = param_path.split(".")
    curr: dict[str, Any] = params
    for part in parts[:-1]:
        nxt = curr.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            curr[part] = nxt
        curr = nxt
    curr[parts[-1]] = f_val
    return fs_copy


def extract_metric(res: SimulationResult, metric: str) -> float | None:
    """Extract a scalar KPI, unit result, or stream property from a SimulationResult."""
    if metric in res.kpis:
        val = res.kpis.get(metric)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
        return None

    if metric.startswith("unit."):
        parts = metric.split(".")[1:]
        if len(parts) < 2:
            return None
        uname = parts[0]
        curr: Any = res.unit_results.get(uname)
        for p in parts[1:]:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
        return None

    if metric.startswith("stream."):
        parts = metric.split(".")[1:]
        if len(parts) < 2:
            return None
        sname = parts[0]
        stream = res.streams.get(sname)
        if stream is None:
            return None
        summary = stream.to_summary_dict()
        curr: Any = summary
        for p in parts[1:]:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
        return None

    # Fallback: evaluate arithmetic expressions (e.g. "abs(unit.LeanCooler.duty_kW)")
    if any(ch in metric for ch in ("+", "-", "*", "/", "(", ")")):
        try:
            from chemsim.flowsheet.objectives import safe_eval_metric_expr

            val = float(safe_eval_metric_expr(metric, res))
            return val if math.isfinite(val) else None
        except Exception:
            return None

    return None


def _apply_warm_tears(
    fs_dict: dict[str, Any], prev_res: SimulationResult | None
) -> dict[str, Any]:
    """Update tear_guesses in ``fs_dict`` using converged stream states from ``prev_res``."""
    if prev_res is None or not prev_res.converged or not prev_res.tear_streams:
        return fs_dict
    tear_guesses = fs_dict.setdefault("tear_guesses", {})
    for t_name in prev_res.tear_streams:
        s = prev_res.streams.get(t_name)
        if s is not None:
            tear_guesses[t_name] = {
                "name": t_name,
                "T": float(s.T),
                "P": float(s.P),
                "molar_flows": {k: float(v) for k, v in s.molar_flows.items()},
            }
    return fs_dict


def _apply_warm_tears_from_sim_dict(
    fs_dict: dict[str, Any], sim_dict: dict[str, Any] | None
) -> dict[str, Any]:
    """Update tear_guesses in ``fs_dict`` using converged stream summaries."""
    if not sim_dict or not sim_dict.get("converged"):
        return fs_dict
    tear_guesses = fs_dict.setdefault("tear_guesses", {})
    for t_name in sim_dict.get("tear_streams", []):
        st = sim_dict.get("streams", {}).get(t_name)
        if st:
            tear_guesses[t_name] = {
                "name": t_name,
                "T": float(st["T_K"]),
                "P": float(st["P_Pa"]),
                "molar_flows": dict(st["molar_flows"]),
            }
    return fs_dict


def serialize_simulation_result(res: SimulationResult, fs: Any) -> dict[str, Any]:
    """Serialize a SimulationResult and Flowsheet into the standard API/CLI response payload."""
    return {
        "converged": bool(res.converged),
        "property_package": str(fs.property_package),
        "unit_property_packages": dict(res.unit_property_packages),
        "iterations": int(res.iterations),
        "max_rel_error": float(res.max_rel_error),
        "convergence_history": res.convergence_history,
        "tear_streams": list(res.tear_streams),
        "kpis": res.kpis,
        "mass_balance": res.mass_balance,
        "energy_balance": res.energy_balance,
        "streams": {k: s.to_summary_dict() for k, s in res.streams.items()},
        "unit_results": res.unit_results,
        "unit_warnings": res.unit_warnings,
        "energy_streams": res.energy_streams,
        "phase_hazards": res.phase_hazards,
        "flowsheet": flowsheet_to_dict(fs),
    }


def _run_with_warm_fallback(
    base_fs_dict: dict[str, Any],
    unit_name: str,
    param_path: str,
    val: float,
    warm_res: SimulationResult | None,
    max_iter: int,
    tol: float,
) -> tuple[SimulationResult, Any]:
    """Solve flowsheet at ``val`` using warm tears first, falling back to baseline tears."""
    mutated = set_unit_param(base_fs_dict, unit_name, param_path, val)
    if warm_res is not None and warm_res.converged:
        warm_fs_dict = _apply_warm_tears(copy.deepcopy(mutated), warm_res)
        try:
            fs_w = flowsheet_from_dict(warm_fs_dict)
            res_w = FlowsheetSolver(fs_w, max_iter=max_iter, tol=tol).solve()
            if res_w.converged:
                return res_w, fs_w
        except Exception:
            pass

    fs_b = flowsheet_from_dict(mutated)
    res_b = FlowsheetSolver(fs_b, max_iter=max_iter, tol=tol).solve()
    return res_b, fs_b


def _kpis_summary(res: SimulationResult) -> dict[str, Any]:
    k = res.kpis
    return {
        "co2_capture_rate_pct": k.get("co2_capture_rate_pct"),
        "specific_reboiler_duty_GJ_per_tCO2": k.get("specific_reboiler_duty_GJ_per_tCO2"),
        "reboiler_duty_MW": k.get("reboiler_duty_MW"),
        "lean_loading": k.get("lean_loading"),
        "rich_loading": k.get("rich_loading"),
        "absorber_max_T_C": k.get("absorber_max_T_C"),
    }


def solve_design_spec(
    flowsheet_dict: dict[str, Any],
    unit_name: str,
    param_path: str,
    min_value: float | None = None,
    max_value: float | None = None,
    target_metric: str = "co2_capture_rate_pct",
    target_value: float = 90.0,
    target_tol: float = 0.05,
    max_evals: int = 20,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    initial_guess: float | None = None,
) -> dict[str, Any]:
    """Find ``unit_name.param_path`` matching ``target_metric == target_value``.

    If ``min_value`` and/or ``max_value`` are omitted (``None``), the solver starts from
    ``initial_guess`` (or the current parameter value in ``flowsheet_dict``) and automatically
    expands the search bracket until the target is straddled.
    """
    lo: float | None = float(min_value) if min_value is not None else None
    hi: float | None = float(max_value) if max_value is not None else None
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError(f"min_value ({lo}) must be strictly less than max_value ({hi}).")

    # Validate target unit or feed stream exists upfront
    _validate_param_target(flowsheet_dict, unit_name, param_path)

    target_val = float(target_value)
    t_tol = max(1.0e-9, float(target_tol))
    budget = max(3, int(max_evals))

    # Determine starting value (recommended/current value) for unbounded auto-bracketing
    current_val: float | None = None
    try:
        current_val = float(get_unit_param(flowsheet_dict, unit_name, param_path))
    except Exception:
        current_val = None

    u0_seed = float(initial_guess) if initial_guess is not None else (
        current_val if current_val is not None else 1.0
    )
    if lo is not None and u0_seed < lo:
        u0_seed = lo
    if hi is not None and u0_seed > hi:
        u0_seed = hi

    # Physical positivity guard when lower bound is omitted for positive parameters
    phys_lo: float | None = None
    if lo is None and u0_seed > 0.0:
        phys_lo = max(1.0e-6, abs(u0_seed) * 1.0e-4)

    eff_lo_limit = lo if lo is not None else phys_lo
    eff_hi_limit = hi

    history: list[dict[str, Any]] = []
    cache: dict[float, float] = {}
    warm_ref: list[SimulationResult | None] = [None]

    best_entry: dict[str, Any] | None = None
    best_res: SimulationResult | None = None
    best_fs: Any = None

    def is_better(cand_res: SimulationResult, cand_metric: float | None, cand_err: float) -> bool:
        if best_entry is None:
            return True
        prev_conv = bool(best_entry["converged"])
        prev_metric = best_entry["metric_value"]
        prev_err = abs(best_entry["residual"]) if best_entry["residual"] is not None else float("inf")
        if cand_metric is None:
            return prev_metric is None and cand_res.converged and not prev_conv
        if prev_metric is None:
            return True
        if cand_res.converged != prev_conv:
            return bool(cand_res.converged)
        return cand_err < prev_err

    def _clamp_u(u: float) -> float:
        u_f = float(u)
        if eff_lo_limit is not None:
            u_f = max(eff_lo_limit, u_f)
        if eff_hi_limit is not None:
            u_f = min(eff_hi_limit, u_f)
        return u_f

    def _cache_scale() -> float:
        if lo is not None and hi is not None:
            return max(1.0, abs(hi - lo))
        if cache:
            return max(1.0, max(abs(k) for k in cache))
        return max(1.0, abs(u0_seed))

    def evaluate(u: float) -> float | None:
        u_f = _clamp_u(u)
        scale = _cache_scale()
        for k_u, k_f in cache.items():
            if abs(k_u - u_f) <= 1.0e-12 * scale:
                return k_f

        nonlocal best_entry, best_res, best_fs
        try:
            res, fs = _run_with_warm_fallback(
                flowsheet_dict, unit_name, param_path, u_f, warm_ref[0], max_iter, tol
            )
        except Exception:
            entry = {
                "eval": len(history) + 1,
                "param_value": u_f,
                "metric_value": None,
                "residual": None,
                "converged": False,
                "kpis_summary": {},
            }
            history.append(entry)
            return None

        if res.converged:
            warm_ref[0] = res

        m_val = extract_metric(res, target_metric)
        residual = (m_val - target_val) if m_val is not None else None
        err = abs(residual) if residual is not None else float("inf")

        entry = {
            "eval": len(history) + 1,
            "param_value": u_f,
            "metric_value": m_val,
            "residual": residual,
            "converged": bool(res.converged),
            "kpis_summary": _kpis_summary(res),
        }
        history.append(entry)
        if m_val is not None and residual is not None:
            cache[u_f] = residual

        if is_better(res, m_val, err):
            best_entry = entry
            best_res = res
            best_fs = fs

        return residual

    def find_bracket() -> tuple[float, float] | None:
        pts = sorted((u, f_u) for u, f_u in cache.items())
        for i in range(len(pts) - 1):
            u1, f1 = pts[i]
            u2, f2 = pts[i + 1]
            if f1 == 0.0:
                return (u1, u1)
            if f1 * f2 <= 0.0:
                return (u1, u2)
        return None

    early_hit = False
    bracket: tuple[float, float] | None = None

    if lo is not None and hi is not None:
        # Bounded mode: seed endpoints + optional initial guess
        seeds = [lo, hi]
        if initial_guess is not None and lo < float(initial_guess) < hi:
            seeds.insert(1, float(initial_guess))

        for s in seeds:
            if len(history) >= budget:
                break
            r_s = evaluate(s)
            if r_s is not None and abs(r_s) <= t_tol and best_entry is not None and best_entry["converged"]:
                early_hit = True
                break

        bracket = find_bracket() if not early_hit else None
        if not early_hit and bracket is None:
            for frac in (0.5, 0.25, 0.75):
                if len(history) >= budget:
                    break
                probe = lo + frac * (hi - lo)
                r_p = evaluate(probe)
                if r_p is not None and abs(r_p) <= t_tol and best_entry is not None and best_entry["converged"]:
                    early_hit = True
                    break
                bracket = find_bracket()
                if bracket is not None:
                    break
    else:
        # Unbounded / half-bounded auto-bracketing starting from u0_seed
        r0 = evaluate(u0_seed)
        if r0 is not None and abs(r0) <= t_tol and best_entry is not None and best_entry["converged"]:
            early_hit = True

        if not early_hit and len(history) < budget:
            base_step = max(abs(u0_seed) * 0.25, 1.0)
            u1 = u0_seed + base_step
            if eff_hi_limit is not None and u1 > eff_hi_limit:
                u1 = max(eff_lo_limit, u0_seed - base_step) if eff_lo_limit is not None else (u0_seed - base_step)
            r1 = evaluate(u1)
            if r1 is not None and abs(r1) <= t_tol and best_entry is not None and best_entry["converged"]:
                early_hit = True
            bracket = find_bracket() if not early_hit else None

            # Expand bracket adaptively using secant direction + geometric expansion
            step = base_step
            consecutive_failures = 0
            stagnant_steps = 0
            init_slope: float | None = None
            if r0 is not None and r1 is not None and abs(u1 - u0_seed) > 1.0e-15:
                s_init = abs((r1 - r0) / (u1 - u0_seed))
                if s_init > 1.0e-15:
                    init_slope = s_init

            while not early_hit and bracket is None and len(history) < budget:
                pts = sorted((u, f_u) for u, f_u in cache.items())
                if len(pts) < 2:
                    # Try opposite direction if one probe failed
                    cand = _clamp_u(u0_seed - step)
                    if any(abs(cand - k) <= 1.0e-12 * _cache_scale() for k in cache):
                        step *= 2.0
                        cand = _clamp_u(u0_seed + step)
                    if any(abs(cand - k) <= 1.0e-12 * _cache_scale() for k in cache):
                        break
                    r_c = evaluate(cand)
                    if r_c is None or not history[-1]["converged"]:
                        consecutive_failures += 1
                        if consecutive_failures >= 2:
                            break
                    else:
                        consecutive_failures = 0
                    if r_c is not None and abs(r_c) <= t_tol and best_entry is not None and best_entry["converged"]:
                        early_hit = True
                        break
                    bracket = find_bracket()
                    step *= 1.8
                    continue

                # Pick the two points closest to zero residual to estimate local slope
                pts_by_err = sorted(pts, key=lambda kv: abs(kv[1]))
                u_best, f_best = pts_by_err[0]
                u_prev, f_prev = pts_by_err[1]
                du = u_best - u_prev
                df = f_best - f_prev

                if abs(du) > 1.0e-15 and abs(df) > 1.0e-15:
                    slope = df / du
                    if init_slope is None:
                        init_slope = abs(slope)
                    raw_step = -f_best / slope
                    direction = 1.0 if raw_step > 0.0 else -1.0
                    # Clamp secant jump to [0.5*step, 2.5*step] for numerical stability
                    jump = direction * max(0.5 * step, min(abs(raw_step) * 1.2, 2.5 * step))
                else:
                    # Flat or noisy slope: expand outward from the smaller-residual side
                    direction = 1.0 if abs(pts[-1][1]) <= abs(pts[0][1]) else -1.0
                    jump = direction * step * 1.8

                # Anchor from the extreme point on the chosen direction
                anchor = pts[-1][0] if direction > 0.0 else pts[0][0]
                anchor_f = pts[-1][1] if direction > 0.0 else pts[0][1]
                if direction < 0.0 and eff_lo_limit is not None and anchor + jump <= eff_lo_limit:
                    # Geometrically approach lower physical bound
                    cand = max(eff_lo_limit, 0.5 * (anchor + eff_lo_limit))
                else:
                    cand = _clamp_u(anchor + jump)

                if any(abs(cand - k) <= 1.0e-12 * _cache_scale() for k in cache):
                    # Hit boundary without sign change
                    break

                r_c = evaluate(cand)
                if r_c is None or not history[-1]["converged"]:
                    consecutive_failures += 1
                    if consecutive_failures >= 2:
                        break
                else:
                    consecutive_failures = 0
                    # Detect asymptotic saturation (scale-free relative sensitivity drop or no progress)
                    step_du = abs(cand - anchor)
                    step_slope = abs(r_c - anchor_f) / step_du if step_du > 1.0e-15 else 0.0
                    no_progress = abs(r_c) >= abs(anchor_f) - max(1.0e-4, 0.01 * t_tol)
                    low_sensitivity = (
                        init_slope is not None
                        and abs(r_c) > t_tol
                        and step_slope < 0.05 * init_slope
                    )
                    if no_progress or low_sensitivity:
                        stagnant_steps += 1
                        if stagnant_steps >= 2:
                            break
                    else:
                        stagnant_steps = 0

                if r_c is not None and abs(r_c) <= t_tol and best_entry is not None and best_entry["converged"]:
                    early_hit = True
                    break
                bracket = find_bracket()
                step = max(step * 1.5, abs(cand - anchor))

    # 3. Brent root-finding on bracket
    if not early_hit and bracket is not None and bracket[0] < bracket[1] and len(history) < budget:
        a, b = bracket
        span = max(abs(b - a), 1.0)

        def brent_obj(u: float) -> float:
            for k_u, k_f in cache.items():
                if abs(k_u - u) <= 1.0e-12 * max(span, _cache_scale()):
                    return k_f
            if len(history) >= budget:
                raise _EarlyStopOptimization()
            r_val = evaluate(u)
            if r_val is None:
                raise _EvaluationFailed()
            if abs(r_val) <= t_tol and best_entry is not None and best_entry["converged"]:
                raise _EarlyStopOptimization()
            return r_val

        xtol_val = max(1.0e-9, 1.0e-4 * span)
        try:
            brentq(
                brent_obj,
                a,
                b,
                xtol=xtol_val,
                rtol=1.0e-6,
                maxiter=max(2, budget - len(history)),
            )
        except (_EarlyStopOptimization, _EvaluationFailed):
            pass

    if best_res is None or best_fs is None or best_entry is None:
        bound_desc = f"[{lo}, {hi}]" if (lo is not None and hi is not None) else f"from seed {u0_seed}"
        raise ValueError(
            f"Design spec evaluation failed for '{unit_name}.{param_path}' ({bound_desc})."
        )

    best_u = float(best_entry["param_value"])
    best_metric = best_entry["metric_value"]
    best_res_err = abs(best_entry["residual"]) if best_entry["residual"] is not None else float("inf")
    converged = bool(best_entry["converged"] and best_metric is not None and best_res_err <= max(t_tol, 1.0e-6))

    if converged:
        msg = (
            f"Design spec converged: {unit_name}.{param_path} = {best_u:.4g} "
            f"yields {target_metric} = {best_metric:.4g} (target {target_val:.4g})."
        )
    elif bracket is None and cache:
        achieved_vals = [v + target_val for v in cache.values()]
        u_vals = list(cache.keys())
        msg = (
            f"Target {target_metric} = {target_val:.4g} not bracketed in [{min(u_vals):.4g}, {max(u_vals):.4g}] "
            f"(achievable range: [{min(achieved_vals):.4g}, {max(achieved_vals):.4g}])."
        )
    else:
        msg = (
            f"Design spec did not reach tolerance ({t_tol}) within {len(history)} evaluations; "
            f"closest {target_metric} = {best_metric if best_metric is not None else 'N/A'} at {best_u:.4g}."
        )

    updated_fs = set_unit_param(flowsheet_dict, unit_name, param_path, best_u)

    return {
        "converged": converged,
        "message": msg,
        "unit_name": unit_name,
        "param_path": param_path,
        "target_metric": target_metric,
        "target_value": target_val,
        "optimal_value": best_u,
        "achieved_value": float(best_metric) if best_metric is not None else None,
        "residual": float(best_entry["residual"]) if best_entry["residual"] is not None else None,
        "evaluations": len(history),
        "history": history,
        "best_simulation": serialize_simulation_result(best_res, best_fs),
        "updated_flowsheet": updated_fs,
    }


def _extract_flooding(res: SimulationResult | dict[str, Any]) -> float | None:
    unit_results = res["unit_results"] if isinstance(res, dict) else res.unit_results
    abs_res = unit_results.get("Absorber")
    if isinstance(abs_res, dict):
        hyd = abs_res.get("hydraulics")
        if isinstance(hyd, dict) and hyd.get("max_flooding_pct") is not None:
            return float(hyd["max_flooding_pct"])
    return None


def _extract_metric_from_sim_dict(sim_dict: dict[str, Any], metric: str) -> float | None:
    kpis = sim_dict.get("kpis", {})
    if metric in kpis:
        val = kpis.get(metric)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
        return None
    if metric.startswith("unit."):
        parts = metric.split(".")[1:]
        if len(parts) < 2:
            return None
        curr: Any = sim_dict.get("unit_results", {}).get(parts[0])
        for p in parts[1:]:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
    if metric.startswith("stream."):
        parts = metric.split(".")[1:]
        if len(parts) < 2:
            return None
        curr = sim_dict.get("streams", {}).get(parts[0])
        for p in parts[1:]:
            if not isinstance(curr, dict) or p not in curr:
                return None
            curr = curr[p]
        if isinstance(curr, (int, float)) and not isinstance(curr, bool) and math.isfinite(float(curr)):
            return float(curr)
    return None


def run_sensitivity_sweep(
    flowsheet_dict: dict[str, Any],
    unit_name: str,
    param_path: str,
    values: list[float] | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    n_points: int = 7,
    objective_metric: str = "specific_reboiler_duty_GJ_per_tCO2",
    objective_sense: str = "min",
    design_spec: dict[str, Any] | None = None,
    max_iter: int = 50,
    tol: float = 1.0e-5,
) -> dict[str, Any]:
    """Sweep ``unit_name.param_path`` across a grid (optionally holding an inner Design Spec)."""
    _validate_param_target(flowsheet_dict, unit_name, param_path)
    if values is not None and len(values) > 0:
        grid = [float(v) for v in values]
    elif min_value is not None and max_value is not None:
        if float(min_value) >= float(max_value):
            raise ValueError("min_value must be strictly less than max_value.")
        n_pts = max(2, int(n_points))
        grid = [float(x) for x in np.linspace(float(min_value), float(max_value), n_pts)]
    else:
        raise ValueError("Provide either 'values' or both 'min_value' and 'max_value'.")

    sense = objective_sense.strip().lower()
    if sense not in ("min", "max"):
        raise ValueError("objective_sense must be 'min' or 'max'.")

    points: list[dict[str, Any]] = []
    sims_by_idx: dict[int, dict[str, Any]] = {}
    warm_res: SimulationResult | None = None
    warm_sim_dict: dict[str, Any] | None = None
    prev_ds_opt: float | None = None

    for idx, val in enumerate(grid):
        mutated_fs = set_unit_param(flowsheet_dict, unit_name, param_path, val)
        if warm_res is not None and warm_res.converged:
            mutated_fs = _apply_warm_tears(mutated_fs, warm_res)
        elif warm_sim_dict is not None:
            mutated_fs = _apply_warm_tears_from_sim_dict(mutated_fs, warm_sim_dict)

        if design_spec is not None:
            ds_min = design_spec.get("min_value")
            ds_max = design_spec.get("max_value")
            ds_res = solve_design_spec(
                mutated_fs,
                unit_name=str(design_spec["unit_name"]),
                param_path=str(design_spec["param_path"]),
                min_value=float(ds_min) if ds_min is not None else None,
                max_value=float(ds_max) if ds_max is not None else None,
                target_metric=str(design_spec.get("target_metric", "co2_capture_rate_pct")),
                target_value=float(design_spec.get("target_value", 90.0)),
                target_tol=float(design_spec.get("target_tol", 0.05)),
                max_evals=int(design_spec.get("max_evals", 18)),
                max_iter=max_iter,
                tol=tol,
                initial_guess=prev_ds_opt,
            )
            sim_dict = ds_res["best_simulation"]
            if ds_res["converged"]:
                prev_ds_opt = float(ds_res["optimal_value"])
            if sim_dict.get("converged"):
                warm_sim_dict = sim_dict

            obj_val = _extract_metric_from_sim_dict(sim_dict, objective_metric)
            pt = {
                "index": idx,
                "param_value": float(val),
                "converged": bool(sim_dict.get("converged", False)),
                "iterations": int(sim_dict.get("iterations", 0)),
                "objective_value": obj_val,
                "design_spec_value": float(ds_res["optimal_value"]),
                "design_spec_achieved": ds_res["achieved_value"],
                "design_spec_converged": bool(ds_res["converged"]),
                "kpis": dict(sim_dict.get("kpis", {})),
                "absorber_max_flooding_pct": _extract_flooding(sim_dict),
            }
            points.append(pt)
            sims_by_idx[idx] = sim_dict
        else:
            res, fs = _run_with_warm_fallback(
                flowsheet_dict, unit_name, param_path, val, warm_res, max_iter, tol
            )
            if res.converged:
                warm_res = res
            sim_dict = serialize_simulation_result(res, fs)
            obj_val = extract_metric(res, objective_metric)
            pt = {
                "index": idx,
                "param_value": float(val),
                "converged": bool(res.converged),
                "iterations": int(res.iterations),
                "objective_value": obj_val,
                "design_spec_value": None,
                "design_spec_achieved": None,
                "design_spec_converged": None,
                "kpis": dict(res.kpis),
                "absorber_max_flooding_pct": _extract_flooding(res),
            }
            points.append(pt)
            sims_by_idx[idx] = sim_dict

    # Pick optimal point
    if design_spec is not None:
        eligible = [
            p
            for p in points
            if p["converged"] and p["design_spec_converged"] and p["objective_value"] is not None
        ]
        if not eligible:
            eligible = [p for p in points if p["converged"] and p["objective_value"] is not None]
    else:
        eligible = [p for p in points if p["converged"] and p["objective_value"] is not None]

    optimum: dict[str, Any] | None = None
    optimal_flowsheet: dict[str, Any] | None = None
    optimal_simulation: dict[str, Any] | None = None

    if eligible:
        optimum = (
            min(eligible, key=lambda p: float(p["objective_value"]))
            if sense == "min"
            else max(eligible, key=lambda p: float(p["objective_value"]))
        )
        opt_idx = int(optimum["index"])
        optimal_simulation = sims_by_idx[opt_idx]
        optimal_flowsheet = set_unit_param(
            flowsheet_dict, unit_name, param_path, float(optimum["param_value"])
        )
        if design_spec is not None and optimum["design_spec_value"] is not None:
            optimal_flowsheet = set_unit_param(
                optimal_flowsheet,
                str(design_spec["unit_name"]),
                str(design_spec["param_path"]),
                float(optimum["design_spec_value"]),
            )

    n_conv = sum(1 for p in points if p["converged"])
    return {
        "unit_name": unit_name,
        "param_path": param_path,
        "objective_metric": objective_metric,
        "objective_sense": sense,
        "design_spec_active": design_spec is not None,
        "design_spec_config": dict(design_spec) if design_spec is not None else None,
        "n_points": len(points),
        "n_converged": n_conv,
        "points": points,
        "optimum": optimum,
        "optimal_flowsheet": optimal_flowsheet,
        "optimal_simulation": optimal_simulation,
    }


def optimize_operating_point(
    flowsheet_dict: dict[str, Any],
    unit_name: str,
    param_path: str,
    min_value: float | None = None,
    max_value: float | None = None,
    objective_metric: str = "specific_reboiler_duty_GJ_per_tCO2",
    objective_sense: str = "min",
    design_spec: dict[str, Any] | None = None,
    max_evals: int = 12,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    initial_guess: float | None = None,
) -> dict[str, Any]:
    """Optimize ``unit_name.param_path`` via Brent minimization (with auto-bracketing if bounds omitted)."""
    lo: float | None = float(min_value) if min_value is not None else None
    hi: float | None = float(max_value) if max_value is not None else None
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError(f"min_value ({lo}) must be strictly less than max_value ({hi}).")
    _validate_param_target(flowsheet_dict, unit_name, param_path)

    sense = objective_sense.strip().lower()
    if sense not in ("min", "max"):
        raise ValueError("objective_sense must be 'min' or 'max'.")

    current_val: float | None = None
    try:
        current_val = float(get_unit_param(flowsheet_dict, unit_name, param_path))
    except Exception:
        current_val = None
    u0_seed = float(initial_guess) if initial_guess is not None else (
        current_val if current_val is not None else 1.0
    )
    if lo is not None and u0_seed < lo:
        u0_seed = lo
    if hi is not None and u0_seed > hi:
        u0_seed = hi

    phys_lo: float | None = None
    if lo is None and u0_seed > 0.0:
        phys_lo = max(1.0e-3, abs(u0_seed) * 0.05)

    eff_lo_limit = lo if lo is not None else phys_lo
    eff_hi_limit = hi

    budget = max(4, int(max_evals))
    history: list[dict[str, Any]] = []
    cache: dict[float, float] = {}
    warm_res: SimulationResult | None = None
    warm_sim_dict: dict[str, Any] | None = None
    prev_ds_opt: float | None = None

    best_record: dict[str, Any] | None = None
    best_sim_dict: dict[str, Any] | None = None

    def score(obj_val: float | None, converged: bool, ds_conv: bool | None) -> float:
        if not converged or obj_val is None:
            return 1.0e6
        if design_spec is not None and not ds_conv:
            return 5.0e5 + (obj_val if sense == "min" else -obj_val)
        return obj_val if sense == "min" else -obj_val

    def _clamp_u(u: float) -> float:
        u_f = float(u)
        if eff_lo_limit is not None:
            u_f = max(eff_lo_limit, u_f)
        if eff_hi_limit is not None:
            u_f = min(eff_hi_limit, u_f)
        return u_f

    def eval_point(u: float) -> float:
        nonlocal warm_res, warm_sim_dict, prev_ds_opt, best_record, best_sim_dict
        u_f = _clamp_u(u)
        scale = max(1.0, abs(u_f), abs(u0_seed))
        for k_u, k_s in cache.items():
            if abs(k_u - u_f) <= 1.0e-9 * scale:
                return k_s

        mutated_fs = set_unit_param(flowsheet_dict, unit_name, param_path, u_f)
        if warm_res is not None and warm_res.converged:
            mutated_fs = _apply_warm_tears(mutated_fs, warm_res)
        elif warm_sim_dict is not None:
            mutated_fs = _apply_warm_tears_from_sim_dict(mutated_fs, warm_sim_dict)

        if design_spec is not None:
            ds_min = design_spec.get("min_value")
            ds_max = design_spec.get("max_value")
            ds_res = solve_design_spec(
                mutated_fs,
                unit_name=str(design_spec["unit_name"]),
                param_path=str(design_spec["param_path"]),
                min_value=float(ds_min) if ds_min is not None else None,
                max_value=float(ds_max) if ds_max is not None else None,
                target_metric=str(design_spec.get("target_metric", "co2_capture_rate_pct")),
                target_value=float(design_spec.get("target_value", 90.0)),
                target_tol=float(design_spec.get("target_tol", 0.05)),
                max_evals=int(design_spec.get("max_evals", 16)),
                max_iter=max_iter,
                tol=tol,
                initial_guess=prev_ds_opt,
            )
            sim_dict = ds_res["best_simulation"]
            conv = bool(sim_dict.get("converged", False))
            ds_conv = bool(ds_res["converged"])
            ds_val = float(ds_res["optimal_value"])
            if ds_conv:
                prev_ds_opt = ds_val
            if conv:
                warm_sim_dict = sim_dict
            obj_val = _extract_metric_from_sim_dict(sim_dict, objective_metric)
        else:
            res, fs = _run_with_warm_fallback(
                flowsheet_dict, unit_name, param_path, u_f, warm_res, max_iter, tol
            )
            if res.converged:
                warm_res = res
            sim_dict = serialize_simulation_result(res, fs)
            conv = bool(res.converged)
            ds_conv = None
            ds_val = None
            obj_val = extract_metric(res, objective_metric)

        s_val = score(obj_val, conv, ds_conv)
        rec = {
            "eval": len(history) + 1,
            "param_value": u_f,
            "objective_value": obj_val,
            "design_spec_value": ds_val,
            "design_spec_converged": ds_conv,
            "converged": conv,
            "score": s_val,
            "kpis": dict(sim_dict.get("kpis", {})),
        }
        history.append(rec)
        cache[u_f] = s_val

        if best_record is None or s_val < float(best_record["score"]):
            best_record = rec
            best_sim_dict = sim_dict

        return s_val

    if lo is not None and hi is not None:
        search_lo, search_hi = lo, hi
        rem_budget = budget
    else:
        # Auto-bracket around u0_seed by probing left/right and expanding while improving
        step = max(abs(u0_seed) * 0.4, 1.0)
        eval_point(u0_seed)
        u_left = _clamp_u(u0_seed - step)
        u_right = _clamp_u(u0_seed + step)
        if len(history) < budget:
            eval_point(u_left)
        if len(history) < budget:
            eval_point(u_right)

        expand_limit = max(1, budget // 2 - len(history))
        for _ in range(expand_limit):
            if len(history) >= budget - 2:
                break
            pts = sorted(cache.items())
            best_u_curr = min(pts, key=lambda kv: kv[1])[0]
            if best_u_curr == pts[0][0] and (eff_lo_limit is None or pts[0][0] > eff_lo_limit * 1.05):
                nxt = (
                    max(eff_lo_limit, 0.5 * (pts[0][0] + eff_lo_limit))
                    if eff_lo_limit is not None and pts[0][0] - step <= eff_lo_limit
                    else _clamp_u(pts[0][0] - step)
                )
                if abs(nxt - pts[0][0]) <= 1.0e-9 * max(1.0, abs(u0_seed)):
                    break
                eval_point(nxt)
                step *= 1.6
            elif best_u_curr == pts[-1][0] and (eff_hi_limit is None or pts[-1][0] < eff_hi_limit):
                nxt = _clamp_u(pts[-1][0] + step)
                if abs(nxt - pts[-1][0]) <= 1.0e-9 * max(1.0, abs(u0_seed)):
                    break
                eval_point(nxt)
                step *= 1.6
            else:
                break

        pts = sorted(cache.items())
        search_lo = pts[0][0]
        search_hi = pts[-1][0]
        if search_hi <= search_lo:
            search_hi = search_lo + max(1.0, abs(u0_seed) * 0.1)
        rem_budget = max(2, budget - len(history))

    xatol = max(1.0e-9, 5.0e-3 * (search_hi - search_lo))
    res_opt = minimize_scalar(
        eval_point,
        bounds=(search_lo, search_hi),
        method="bounded",
        options={"maxiter": rem_budget, "xatol": xatol},
    )

    if best_record is None or best_sim_dict is None:
        raise ValueError(
            f"Optimization failed for '{unit_name}.{param_path}' on [{search_lo}, {search_hi}]."
        )

    opt_u = float(best_record["param_value"])
    opt_ds_u = best_record["design_spec_value"]
    opt_obj = best_record["objective_value"]
    conv_ok = bool(
        best_record["converged"]
        and opt_obj is not None
        and (design_spec is None or best_record["design_spec_converged"])
    )

    optimal_flowsheet = set_unit_param(flowsheet_dict, unit_name, param_path, opt_u)
    if design_spec is not None and opt_ds_u is not None:
        optimal_flowsheet = set_unit_param(
            optimal_flowsheet,
            str(design_spec["unit_name"]),
            str(design_spec["param_path"]),
            float(opt_ds_u),
        )

    if res_opt.success:
        opt_note = "scipy converged"
    elif conv_ok:
        opt_note = "scipy stopped early; best converged point selected"
    else:
        opt_note = "scipy did not converge"

    msg = (
        f"Optimization {'converged' if conv_ok else 'finished with warnings'}: "
        f"{unit_name}.{param_path} = {opt_u:.4g} gives "
        f"{objective_metric} = {opt_obj if opt_obj is not None else 'N/A'} "
        f"({opt_note})."
    )

    return {
        "converged": conv_ok,
        "message": msg,
        "unit_name": unit_name,
        "param_path": param_path,
        "objective_metric": objective_metric,
        "objective_sense": sense,
        "optimal_param_value": opt_u,
        "optimal_design_spec_value": float(opt_ds_u) if opt_ds_u is not None else None,
        "optimal_objective_value": float(opt_obj) if opt_obj is not None else None,
        "evaluations": len(history),
        "history": history,
        "best_simulation": best_sim_dict,
        "optimal_flowsheet": optimal_flowsheet,
    }


def solve_multi_design_specs(
    flowsheet: Any,
    specs: list[dict[str, Any]],
    max_evals: int = 40,
    max_iter: int = 50,
    tol: float = 1.0e-5,
) -> dict[str, Any]:
    """Simultaneously solve multiple coupled Design Specs using damped Newton / LM with warm tears.

    Each item in ``specs`` requires:
    - ``unit_name``: str
    - ``param_path``: str
    - ``min_value``: float
    - ``max_value``: float
    - ``target_metric``: str
    - ``target_value``: float
    - ``target_tol`` (optional): float, default ``1.0e-3 * max(|target_value|, 1.0)``
    """
    if not specs:
        raise ValueError("specs must contain at least one design specification.")
    base_fs = flowsheet if isinstance(flowsheet, dict) else flowsheet_to_dict(flowsheet)

    n = len(specs)
    lo = np.zeros(n, dtype=float)
    hi = np.zeros(n, dtype=float)
    x0 = np.zeros(n, dtype=float)
    targets = np.zeros(n, dtype=float)
    tols = np.zeros(n, dtype=float)

    for i, sp in enumerate(specs):
        _validate_param_target(base_fs, str(sp["unit_name"]), str(sp["param_path"]))
        lo[i] = float(sp["min_value"])
        hi[i] = float(sp["max_value"])
        if hi[i] <= lo[i]:
            raise ValueError(f"Spec #{i}: max_value ({hi[i]}) must exceed min_value ({lo[i]}).")
        cur_val = get_unit_param(base_fs, str(sp["unit_name"]), str(sp["param_path"]))
        x0[i] = max(lo[i], min(hi[i], float(cur_val)))
        targets[i] = float(sp["target_value"])
        tols[i] = float(sp.get("target_tol") or max(1.0e-3 * abs(targets[i]), 1.0e-3))

    span = hi - lo
    scale_r = np.maximum(np.abs(targets), 1.0)

    def to_norm(x_phys: np.ndarray) -> np.ndarray:
        return np.clip((x_phys - lo) / span, 0.0, 1.0)

    def to_phys(u_norm: np.ndarray) -> np.ndarray:
        return lo + np.clip(u_norm, 0.0, 1.0) * span

    history: list[dict[str, Any]] = []
    warm_res: SimulationResult | None = None
    best_norm = float("inf")
    best_u = to_norm(x0)
    best_r = np.full(n, float("inf"))
    best_vals = np.full(n, float("nan"))
    best_res: SimulationResult | None = None
    best_fs: Any = None

    def evaluate(u_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, SimulationResult, Any]:
        nonlocal warm_res, best_norm, best_u, best_r, best_vals, best_res, best_fs
        x_phys = to_phys(u_norm)
        fs_dict = copy.deepcopy(base_fs)
        for i, sp in enumerate(specs):
            fs_dict = set_unit_param(fs_dict, str(sp["unit_name"]), str(sp["param_path"]), float(x_phys[i]))

        res_obj: SimulationResult | None = None
        fs_obj: Any = None
        if warm_res is not None and warm_res.converged:
            try:
                w_dict = _apply_warm_tears(copy.deepcopy(fs_dict), warm_res)
                fs_w = flowsheet_from_dict(w_dict)
                res_w = FlowsheetSolver(fs_w, max_iter=max_iter, tol=tol).solve()
                if res_w.converged:
                    res_obj, fs_obj = res_w, fs_w
            except Exception:
                pass
        if res_obj is None:
            fs_obj = flowsheet_from_dict(fs_dict)
            res_obj = FlowsheetSolver(fs_obj, max_iter=max_iter, tol=tol).solve()
        if res_obj.converged:
            warm_res = res_obj

        vals = np.zeros(n, dtype=float)
        r_vec = np.zeros(n, dtype=float)
        for i, sp in enumerate(specs):
            v = extract_metric(res_obj, str(sp["target_metric"]))
            if v is None or not math.isfinite(float(v)):
                vals[i] = float("nan")
                r_vec[i] = 1.0e6
            else:
                vals[i] = float(v)
                r_vec[i] = (vals[i] - targets[i]) / scale_r[i]

        r_norm = float(np.linalg.norm(r_vec))
        history.append(
            {
                "eval": len(history) + 1,
                "param_values": [float(v) for v in x_phys],
                "metric_values": [float(v) if math.isfinite(v) else None for v in vals],
                "residual_norm": r_norm,
                "converged": bool(res_obj.converged),
            }
        )
        if res_obj.converged and r_norm < best_norm:
            best_norm = r_norm
            best_u = u_norm.copy()
            best_r = r_vec.copy()
            best_vals = vals.copy()
            best_res = res_obj
            best_fs = fs_obj
        return r_vec, vals, res_obj, fs_obj

    u_curr = to_norm(x0)
    r_curr, vals_curr, _, _ = evaluate(u_curr)
    converged = False

    def is_satisfied(vals: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(vals)) and np.all(np.abs(vals - targets) <= tols))

    if is_satisfied(vals_curr):
        converged = True
    else:
        lam = 1.0e-3
        while len(history) < max_evals:
            # Finite-difference Jacobian in normalized coordinates
            J = np.zeros((n, n), dtype=float)
            fd_ok = True
            for j in range(n):
                if len(history) >= max_evals:
                    fd_ok = False
                    break
                du = 0.02 if u_curr[j] < 0.95 else -0.02
                u_pert = u_curr.copy()
                u_pert[j] = np.clip(u_curr[j] + du, 0.0, 1.0)
                actual_du = u_pert[j] - u_curr[j]
                if abs(actual_du) < 1.0e-8:
                    continue
                r_pert, vals_pert, _, _ = evaluate(u_pert)
                if is_satisfied(vals_pert):
                    u_curr, r_curr, vals_curr = u_pert, r_pert, vals_pert
                    converged = True
                    fd_ok = False
                    break
                J[:, j] = (r_pert - r_curr) / actual_du
            if converged or not fd_ok or len(history) >= max_evals:
                break

            # Levenberg-Marquardt damped Newton step with backtracking line search
            jtj = J.T @ J
            g = J.T @ r_curr
            step_accepted = False
            for _ in range(4):
                if len(history) >= max_evals:
                    break
                try:
                    delta = np.linalg.solve(jtj + lam * np.eye(n), -g)
                except np.linalg.LinAlgError:
                    delta, *_ = np.linalg.lstsq(J, -r_curr, rcond=None)
                # Cap step size in normalized space
                max_step = float(np.max(np.abs(delta)))
                if max_step > 0.35:
                    delta = delta * (0.35 / max_step)
                u_try = np.clip(u_curr + delta, 0.0, 1.0)
                if float(np.linalg.norm(u_try - u_curr)) < 1.0e-8:
                    break
                r_try, vals_try, _, _ = evaluate(u_try)
                if is_satisfied(vals_try):
                    u_curr, r_curr, vals_curr = u_try, r_try, vals_try
                    converged = True
                    step_accepted = True
                    break
                if float(np.linalg.norm(r_try)) < float(np.linalg.norm(r_curr)):
                    u_curr, r_curr, vals_curr = u_try, r_try, vals_try
                    lam = max(1.0e-5, lam * 0.5)
                    step_accepted = True
                    break
                lam = min(10.0, lam * 5.0)
            if converged or not step_accepted:
                break

    final_x = to_phys(best_u)
    final_fs_dict = copy.deepcopy(base_fs)
    spec_results = []
    for i, sp in enumerate(specs):
        final_fs_dict = set_unit_param(
            final_fs_dict, str(sp["unit_name"]), str(sp["param_path"]), float(final_x[i])
        )
        ach = float(best_vals[i]) if math.isfinite(best_vals[i]) else None
        err = (ach - targets[i]) if ach is not None else None
        spec_results.append(
            {
                "unit_name": str(sp["unit_name"]),
                "param_path": str(sp["param_path"]),
                "solution_value": float(final_x[i]),
                "target_metric": str(sp["target_metric"]),
                "target_value": float(targets[i]),
                "achieved_value": ach,
                "error": float(err) if err is not None else None,
                "satisfied": bool(err is not None and abs(err) <= tols[i]),
            }
        )

    converged = bool(converged or all(sr["satisfied"] for sr in spec_results))
    return {
        "converged": converged,
        "evaluations": len(history),
        "specs": spec_results,
        "residual_norm": float(best_norm) if math.isfinite(best_norm) else None,
        "history": history,
        "simulation": serialize_simulation_result(best_res, best_fs) if best_res is not None else None,
        "flowsheet": final_fs_dict,
    }
