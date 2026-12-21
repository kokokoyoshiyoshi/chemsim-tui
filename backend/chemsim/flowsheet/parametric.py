"""Parametric study engine supporting CSV case tables, multi-variable sweeps, constraints, and targets."""

from __future__ import annotations

import copy
import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from chemsim import __version__
from chemsim.core.units import C_to_K, bar_to_Pa
from chemsim.flowsheet.analysis import (
    _apply_warm_tears,
    get_unit_param,
    serialize_simulation_result,
    set_unit_param,
    solve_design_spec,
)
from chemsim.flowsheet.objectives import safe_eval_metric_expr
from chemsim.flowsheet.pareto import _apply_var_value, _coerce_param_value, _generate_candidates
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver, SimulationResult

_VALID_OPS = {">=", "<=", "==", ">", "<"}

# Suffix-based automatic unit normalization for CSV headers -> SI internal units
_CSV_UNIT_SUFFIXES: tuple[tuple[str, Any], ...] = (
    ("_MW", lambda v: float(v) * 1.0e6),
    ("_kW", lambda v: float(v) * 1.0e3),
    ("_bar", lambda v: bar_to_Pa(float(v))),
    ("_kPa", lambda v: float(v) * 1.0e3),
    ("_C", lambda v: C_to_K(float(v))),
    ("_wt_pct", lambda v: float(v) * 0.01),
)

_SPECIAL_META_COLS = {
    "case_id",
    "case",
    "name",
    "label",
    "property_package",
    "thermo",
    "chemical_system_id",
    "system_id",
    "design_spec.target_value",
    "target_capture_pct",
}


def normalize_param_spec(raw_key: str, raw_val: float) -> tuple[str, float]:
    """Normalize a unit-suffixed parameter path (e.g. ``Stripper.reboiler_duty_MW``) to SI."""
    key = raw_key.strip()
    if key.endswith("_wt_pct"):
        base = key[: -len("_wt_pct")]
        if base.endswith("target_amine"):
            return f"{base}_wt_frac", float(raw_val) * 0.01
        return f"{base}_wt_frac", float(raw_val) * 0.01
    for suffix, conv in _CSV_UNIT_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], float(conv(raw_val))
    return key, float(raw_val)


def parse_constraint_expr(text: str) -> dict[str, Any]:
    """Parse a shorthand constraint string like ``'co2_capture_rate_pct >= 90'``."""
    raw = text.strip()
    for op in (">=", "<=", "==", ">", "<"):
        if op in raw:
            lhs, rhs = raw.split(op, 1)
            return {
                "metric": lhs.strip(),
                "op": op,
                "value": float(rhs.strip()),
                "label": raw,
            }
    raise ValueError(
        f"Invalid constraint '{text}'. Expected '<metric> <op> <value>' with op in {sorted(_VALID_OPS)}."
    )


def parse_parametric_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse a CSV or TSV table of parametric study cases.

    Columns can be:
    - ``case_id`` / ``name`` / ``label``: optional case label
    - ``property_package`` / ``thermo``: optional ``kent_eisenberg`` or ``enrtl``
    - ``chemical_system_id`` / ``system_id``: optional chemical system override
    - ``design_spec.target_value`` / ``target_capture_pct``: optional per-case Design Spec target
    - ``<Unit>.<param_path>`` (SI) or unit-suffixed headers such as:
      ``Stripper.reboiler_duty_MW``, ``Stripper.P_column_bar``, ``LeanCooler.T_out_C``,
      ``SolventMakeup.target_amine_wt_pct``, ``Absorber.stage_duties.4_kW``
    """
    cleaned_lines = [
        ln.strip() for ln in csv_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not cleaned_lines:
        raise ValueError("CSV input is empty.")

    delimiter = "\t" if ("\t" in cleaned_lines[0] and "," not in cleaned_lines[0]) else ","
    reader = csv.DictReader(io.StringIO("\n".join(cleaned_lines)), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV header row is missing.")

    cases: list[dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=1):
        if not any((v or "").strip() for v in row.values()):
            continue
        case_id = (
            (row.get("case_id") or row.get("case") or row.get("name") or row.get("label") or "")
            .strip()
            or f"case_{row_idx:02d}"
        )
        params_si: dict[str, float | int] = {}
        display_params: dict[str, Any] = {}
        meta: dict[str, Any] = {}

        for raw_col, raw_cell in row.items():
            if raw_col is None:
                continue
            col = raw_col.strip()
            cell = (raw_cell or "").strip()
            if not col or not cell:
                continue
            low = col.lower()
            if low in ("case_id", "case", "name", "label"):
                continue
            if low in ("property_package", "thermo"):
                meta["property_package"] = cell
                display_params["property_package"] = cell
                continue
            if low in ("chemical_system_id", "system_id"):
                meta["chemical_system_id"] = cell
                display_params["chemical_system_id"] = cell
                continue
            if low in ("design_spec.target_value", "target_capture_pct"):
                meta["design_spec_target_value"] = float(cell)
                display_params[col] = float(cell)
                continue

            if "." not in col:
                raise ValueError(
                    f"Column '{col}' must be 'Unit.param_path' (e.g. 'SolventMakeup.target_amine_mol_s' "
                    "or 'Stripper.reboiler_duty_MW') or a recognized metadata column."
                )
            num_val = float(cell)
            si_key, si_val = normalize_param_spec(col, num_val)
            unit_name, p_path = si_key.split(".", 1)
            coerced = _coerce_param_value(p_path, si_val)
            params_si[f"{unit_name}.{p_path}"] = coerced
            display_params[col] = num_val

        cases.append(
            {
                "case_id": case_id,
                "params": params_si,
                "display_params": display_params,
                "meta": meta,
            }
        )

    if not cases:
        raise ValueError("No valid data rows found in CSV.")
    return cases


def generate_parametric_csv_template(flowsheet: Any) -> str:
    """Generate a ready-to-edit CSV template based on the units present in ``flowsheet``."""
    fs_dict = flowsheet if isinstance(flowsheet, dict) else flowsheet_to_dict(flowsheet)
    units_by_name = {u["name"]: u for u in fs_dict.get("units", [])}

    headers = ["case_id"]
    base_vals: list[str] = ["base"]
    low_vals: list[str] = ["low_flow"]
    high_vals: list[str] = ["high_flow"]

    if "SolventMakeup" in units_by_name:
        f0 = float(units_by_name["SolventMakeup"].get("params", {}).get("target_amine_mol_s", 45.0))
        headers.append("SolventMakeup.target_amine_mol_s")
        base_vals.append(f"{f0:.2f}")
        low_vals.append(f"{f0 * 0.85:.2f}")
        high_vals.append(f"{f0 * 1.15:.2f}")

    if "Stripper" in units_by_name:
        q0 = float(units_by_name["Stripper"].get("params", {}).get("reboiler_duty", 1.85e6)) * 1e-6
        p0 = float(units_by_name["Stripper"].get("params", {}).get("P_top", 1.8e5)) * 1e-5
        headers.extend(["Stripper.reboiler_duty_MW", "Stripper.P_column_bar"])
        base_vals.extend([f"{q0:.3f}", f"{p0:.2f}"])
        low_vals.extend([f"{q0 * 0.92:.3f}", f"{p0:.2f}"])
        high_vals.extend([f"{q0 * 1.08:.3f}", f"{p0 + 0.2:.2f}"])

    if "LeanCooler" in units_by_name:
        t0 = float(units_by_name["LeanCooler"].get("params", {}).get("T_out", 313.15)) - 273.15
        headers.append("LeanCooler.T_out_C")
        base_vals.append(f"{t0:.1f}")
        low_vals.append(f"{t0:.1f}")
        high_vals.append(f"{t0 + 5.0:.1f}")

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerow(base_vals)
    w.writerow(low_vals)
    w.writerow(high_vals)
    return buf.getvalue()


def _build_cases_from_variables(
    base_fs_dict: dict[str, Any],
    variables: list[dict[str, Any]],
    mode: str = "grid",
    n_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    mode_norm = str(mode or "grid").strip().lower()
    if mode_norm == "oat":
        # One-At-A-Time sensitivity around baseline values
        base_vec = []
        for v in variables:
            try:
                base_vec.append(get_unit_param(base_fs_dict, str(v["unit_name"]), str(v["param_path"])))
            except Exception:
                base_vec.append(0.5 * (float(v["min_value"]) + float(v["max_value"])))

        cases: list[dict[str, Any]] = []
        idx = 1
        for v_i, v in enumerate(variables):
            if v.get("values"):
                axis = [float(x) for x in v["values"]]
            else:
                lo, hi = float(v["min_value"]), float(v["max_value"])
                n_p = max(2, int(v.get("n_points", 5)))
                axis = [float(x) for x in np.linspace(lo, hi, n_p)]
            for val in axis:
                params_si: dict[str, float | int] = {}
                for j, vj in enumerate(variables):
                    u_n, p_p = str(vj["unit_name"]), str(vj["param_path"])
                    raw_x = val if j == v_i else base_vec[j]
                    params_si[f"{u_n}.{p_p}"] = _coerce_param_value(p_p, raw_x)
                cases.append(
                    {
                        "case_id": f"oat_{idx:02d}_{v['unit_name']}.{v['param_path']}",
                        "params": params_si,
                        "display_params": dict(params_si),
                        "meta": {},
                    }
                )
                idx += 1
        return cases

    # Grid or LHS
    vecs = _generate_candidates(variables, sampling=mode_norm, n_samples=n_samples, seed=seed)
    cases = []
    for idx, vec in enumerate(vecs, start=1):
        params_si = {}
        for v, raw_x in zip(variables, vec):
            u_n, p_p = str(v["unit_name"]), str(v["param_path"])
            params_si[f"{u_n}.{p_p}"] = _coerce_param_value(p_p, raw_x)
        cases.append(
            {
                "case_id": f"case_{idx:02d}",
                "params": params_si,
                "display_params": dict(params_si),
                "meta": {},
            }
        )
    return cases


def _evaluate_constraints(
    sim_dict: dict[str, Any],
    constraints: list[dict[str, Any]],
    all_vars: dict[str, float],
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    all_ok = True
    details: list[dict[str, Any]] = []
    violated: list[str] = []

    for c in constraints:
        metric = str(c.get("metric", "")).strip()
        op = str(c.get("op", ">=")).strip()
        target_val = float(c.get("value", 0.0))
        tol = float(c.get("tol", 0.05))
        label = str(c.get("label") or f"{metric} {op} {target_val:g}")
        if op not in _VALID_OPS:
            raise ValueError(f"Unsupported constraint operator '{op}'. Valid: {sorted(_VALID_OPS)}")

        try:
            actual = safe_eval_metric_expr(metric, sim_dict, all_vars)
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
        else:
            passed = abs(actual - target_val) <= tol
            margin = tol - abs(actual - target_val)

        if not passed:
            all_ok = False
            violated.append(label)

        details.append(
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
    return all_ok, details, violated


def render_parametric_results_csv(study_result: dict[str, Any]) -> str:
    """Render all parametric study cases into a flat UTF-8 CSV table."""
    rows = study_result.get("cases", []) or []
    param_cols: list[str] = []
    custom_cols: list[str] = []
    for r in rows:
        for k in (r.get("display_params") or r.get("params") or {}).keys():
            if k not in param_cols:
                param_cols.append(k)
        for k in (r.get("custom_metrics") or {}).keys():
            if k not in custom_cols:
                custom_cols.append(k)

    kpi_cols = [
        "co2_capture_rate_pct",
        "specific_reboiler_duty_GJ_per_tCO2",
        "reboiler_duty_MW",
        "compressor_work_kW",
        "total_work_kW",
        "lean_loading",
        "rich_loading",
        "absorber_max_T_C",
        "stripper_bottom_T_C",
    ]
    header = (
        ["case_id"]
        + param_cols
        + ["converged", "feasible", "design_spec_value", "objective_value"]
        + kpi_cols
        + custom_cols
        + ["violated_constraints", "error"]
    )
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        p_map = r.get("display_params") or r.get("params") or {}
        k_map = r.get("kpis") or {}
        c_map = r.get("custom_metrics") or {}
        row = (
            [r.get("case_id", "")]
            + [p_map.get(col, "") for col in param_cols]
            + [
                r.get("converged", False),
                r.get("feasible", False),
                "" if r.get("design_spec_value") is None else r["design_spec_value"],
                "" if r.get("objective_value") is None else r["objective_value"],
            ]
            + ["" if k_map.get(col) is None else k_map[col] for col in kpi_cols]
            + ["" if c_map.get(col) is None else c_map[col] for col in custom_cols]
            + ["; ".join(r.get("violated_constraints") or []), r.get("error") or ""]
        )
        w.writerow(row)
    return buf.getvalue()


def render_parametric_report_markdown(study_result: dict[str, Any], title: str | None = None) -> str:
    """Render an assumption-explicit Markdown summary report for a parametric study."""
    heading = title or f"ChemSim パラメトリックスタディ結果: {study_result.get('flowsheet_name', '')}"
    lines = [
        f"# {heading}",
        "",
        "## 1. スタディ前提条件（Assumptions & Study Setup）",
        "",
        "| 項目 | 設定値 |",
        "| :--- | :--- |",
        f"| **生成日時 (UTC)** | `{study_result.get('generated_at_utc', '')}` |",
        f"| **ChemSim バージョン** | `{study_result.get('chemsim_version', __version__)}` |",
        f"| **ベースフローシート** | {study_result.get('flowsheet_name', '')} (`{study_result.get('chemical_system_id', '')}`, `{study_result.get('property_package', '')}`) |",
        f"| **ケース生成方式** | `{study_result.get('mode', 'cases')}`（計 {study_result.get('n_total', 0)} ケース） |",
        f"| **収束 / 制約適合ケース数** | 収束 **{study_result.get('n_converged', 0)}** / 適合 **{study_result.get('n_feasible', 0)}** / 全 {study_result.get('n_total', 0)} |",
    ]
    if study_result.get("objective"):
        obj = study_result["objective"]
        lines.append(f"| **目的関数** | `{obj['metric']}` ({obj['sense']}) |")
    if study_result.get("design_spec"):
        ds = study_result["design_spec"]
        lines.append(
            f"| **内側 Design Spec** | `{ds['unit_name']}.{ds['param_path']}` で "
            f"`{ds.get('target_metric', 'co2_capture_rate_pct')} == {ds.get('target_value', 90.0)}` を自動維持 |"
        )
    if study_result.get("constraints"):
        c_parts = [
            f"`{c.get('label') or (str(c['metric']) + ' ' + str(c['op']) + ' ' + str(c['value']))}`"
            for c in study_result["constraints"]
        ]
        c_txt = ", ".join(c_parts)
        lines.append(f"| **制約条件** | {c_txt} |")

    best = study_result.get("best_case")
    if best:
        k = best.get("kpis") or {}
        lines.extend(
            [
                "",
                "## 2. 最良適合ケース（Best Feasible Case）",
                "",
                f"- **Case ID**: `{best['case_id']}`",
                f"- **設定パラメータ**: `{json.dumps(best.get('display_params') or best.get('params'), ensure_ascii=False)}`",
                f"- **CO₂ 回収率**: `{k.get('co2_capture_rate_pct'):.2f}%`"
                if k.get("co2_capture_rate_pct") is not None
                else "- **CO₂ 回収率**: —",
                f"- **SRD**: `{k.get('specific_reboiler_duty_GJ_per_tCO2'):.3f} GJ/tCO₂`"
                if k.get("specific_reboiler_duty_GJ_per_tCO2") is not None
                else "- **SRD**: —",
            ]
        )

    lines.extend(["", "## 3. 全ケース比較表（Case Results）", ""])
    lines.append("| Case | 適合 | CO₂回収率 (%) | SRD (GJ/tCO₂) | Q_reb (MW) | Lean / Rich | 違反制約 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in study_result.get("cases", []):
        k = r.get("kpis") or {}
        badge = "PASS" if r.get("feasible") else ("UNCONV" if not r.get("converged") else "FAIL")
        if best and r.get("case_id") == best.get("case_id"):
            badge = "★ BEST"
        cap = f"{k['co2_capture_rate_pct']:.2f}" if k.get("co2_capture_rate_pct") is not None else "—"
        srd = (
            f"{k['specific_reboiler_duty_GJ_per_tCO2']:.3f}"
            if k.get("specific_reboiler_duty_GJ_per_tCO2") is not None
            else "—"
        )
        qreb = f"{k['reboiler_duty_MW']:.3f}" if k.get("reboiler_duty_MW") is not None else "—"
        lr = (
            f"{k['lean_loading']:.3f} / {k['rich_loading']:.3f}"
            if k.get("lean_loading") is not None and k.get("rich_loading") is not None
            else "—"
        )
        viol = ", ".join(r.get("violated_constraints") or []) or "—"
        lines.append(f"| `{r['case_id']}` | **{badge}** | {cap} | {srd} | {qreb} | {lr} | {viol} |")

    lines.append("")
    return "\n".join(lines)


def run_parametric_study(
    flowsheet: Any,
    *,
    cases: list[dict[str, Any]] | None = None,
    cases_csv: str | None = None,
    variables: list[dict[str, Any]] | None = None,
    mode: str = "grid",
    n_samples: int | None = None,
    constraints: list[dict[str, Any]] | None = None,
    custom_metrics: dict[str, str] | None = None,
    objective: dict[str, Any] | None = None,
    design_spec: dict[str, Any] | None = None,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute a parametric study from a CSV table, explicit case list, or variable grid/OAT/LHS."""
    base_fs_dict = (
        flowsheet_to_dict(flowsheet) if not isinstance(flowsheet, dict) else copy.deepcopy(flowsheet)
    )

    if cases_csv is not None and cases_csv.strip():
        case_specs = parse_parametric_csv(cases_csv)
        effective_mode = "csv"
    elif cases:
        case_specs = []
        for idx, raw_c in enumerate(cases, start=1):
            c_id = str(raw_c.get("case_id") or raw_c.get("name") or f"case_{idx:02d}")
            raw_params = dict(raw_c.get("params") or {})
            params_si: dict[str, float | int] = {}
            for k, v in raw_params.items():
                si_key, si_val = normalize_param_spec(k, float(v))
                u_n, p_p = si_key.split(".", 1)
                params_si[f"{u_n}.{p_p}"] = _coerce_param_value(p_p, si_val)
            case_specs.append(
                {
                    "case_id": c_id,
                    "params": params_si,
                    "display_params": dict(raw_c.get("display_params") or raw_params),
                    "meta": dict(raw_c.get("meta") or {}),
                }
            )
        effective_mode = "cases"
    elif variables:
        case_specs = _build_cases_from_variables(
            base_fs_dict, variables, mode=mode, n_samples=n_samples, seed=seed
        )
        effective_mode = str(mode or "grid").strip().lower()
    else:
        raise ValueError("Provide one of 'cases_csv', 'cases', or 'variables'.")

    norm_constraints: list[dict[str, Any]] = []
    for c in constraints or []:
        if isinstance(c, str):
            norm_constraints.append(parse_constraint_expr(c))
        else:
            norm_constraints.append(dict(c))

    obj_cfg: dict[str, str] | None = None
    if objective:
        obj_sense = str(objective.get("sense", "min")).strip().lower()
        if obj_sense not in ("min", "max"):
            raise ValueError(f"Unsupported objective sense '{obj_sense}'. Use 'min' or 'max'.")
        obj_cfg = {"metric": str(objective["metric"]).strip(), "sense": obj_sense}

    evaluated: list[dict[str, Any]] = []
    case_flowsheets: dict[str, dict[str, Any]] = {}
    warm_res: SimulationResult | None = None
    last_ds_val: float | None = None

    for c_spec in case_specs:
        c_id = c_spec["case_id"]
        mutated = copy.deepcopy(base_fs_dict)
        meta = c_spec.get("meta") or {}
        if meta.get("property_package"):
            mutated["property_package"] = str(meta["property_package"])
        if meta.get("chemical_system_id"):
            mutated["chemical_system_id"] = str(meta["chemical_system_id"])

        extra_vars: dict[str, float] = {}
        for p_idx, (full_key, val) in enumerate(c_spec["params"].items()):
            u_name, p_path = full_key.split(".", 1)
            mutated = _apply_var_value(mutated, u_name, p_path, float(val))
            extra_vars[f"var_{p_idx}"] = float(val)
            extra_vars[f"{u_name}__{p_path.replace('.', '_')}"] = float(val)

        # Allow per-case Design Spec target override from CSV column
        active_ds = copy.deepcopy(design_spec) if design_spec else None
        if meta.get("design_spec_target_value") is not None:
            if active_ds is None:
                active_ds = {
                    "unit_name": "Stripper",
                    "param_path": "reboiler_duty",
                    "min_value": None,
                    "max_value": None,
                    "target_metric": "co2_capture_rate_pct",
                }
            active_ds["target_value"] = float(meta["design_spec_target_value"])

        sim_dict: dict[str, Any] | None = None
        converged = False
        ds_val: float | None = None
        solved_fs = mutated
        err_msg: str | None = None

        try:
            if active_ds:
                ds_min = active_ds.get("min_value")
                ds_max = active_ds.get("max_value")
                ds_res = solve_design_spec(
                    mutated,
                    unit_name=str(active_ds["unit_name"]),
                    param_path=str(active_ds["param_path"]),
                    min_value=float(ds_min) if ds_min is not None else None,
                    max_value=float(ds_max) if ds_max is not None else None,
                    target_metric=str(active_ds.get("target_metric", "co2_capture_rate_pct")),
                    target_value=float(active_ds.get("target_value", 90.0)),
                    target_tol=float(active_ds.get("target_tol", 0.10)),
                    max_evals=int(active_ds.get("max_evals", 18)),
                    max_iter=max_iter,
                    tol=tol,
                    initial_guess=last_ds_val,
                )
                converged = bool(ds_res.get("converged", False))
                sim_dict = ds_res.get("best_simulation")
                ds_val = ds_res.get("optimal_value")
                if ds_val is not None:
                    last_ds_val = float(ds_val)
                if ds_res.get("updated_flowsheet"):
                    solved_fs = ds_res["updated_flowsheet"]
            else:
                if (
                    warm_res is not None
                    and warm_res.converged
                    and not meta.get("chemical_system_id")
                ):
                    warm_dict = _apply_warm_tears(copy.deepcopy(mutated), warm_res)
                    try:
                        fs_w = flowsheet_from_dict(warm_dict)
                        res_w = FlowsheetSolver(fs_w, max_iter=max_iter, tol=tol).solve()
                        if res_w.converged:
                            warm_res = res_w
                            converged = True
                            sim_dict = serialize_simulation_result(res_w, fs_w)
                            solved_fs = sim_dict["flowsheet"]
                    except Exception:
                        sim_dict = None
                if sim_dict is None:
                    fs_b = flowsheet_from_dict(mutated)
                    res_b = FlowsheetSolver(fs_b, max_iter=max_iter, tol=tol).solve()
                    converged = bool(res_b.converged)
                    if converged and not meta.get("chemical_system_id"):
                        warm_res = res_b
                    sim_dict = serialize_simulation_result(res_b, fs_b)
                    solved_fs = sim_dict["flowsheet"]
        except Exception as exc:
            err_msg = str(exc)
            converged = False

        computed_custom: dict[str, float] = {}
        constraints_ok = True
        constraint_details: list[dict[str, Any]] = []
        violated: list[str] = []
        obj_val: float | None = None
        kpis_short: dict[str, Any] = {}

        if sim_dict is not None:
            for m_name, expr in (custom_metrics or {}).items():
                try:
                    computed_custom[str(m_name)] = safe_eval_metric_expr(
                        str(expr), sim_dict, {**extra_vars, **computed_custom}
                    )
                except Exception:
                    pass
            all_vars = {**extra_vars, **computed_custom}
            if norm_constraints:
                constraints_ok, constraint_details, violated = _evaluate_constraints(
                    sim_dict, norm_constraints, all_vars
                )
            if obj_cfg:
                try:
                    val_o = safe_eval_metric_expr(obj_cfg["metric"], sim_dict, all_vars)
                    if math.isfinite(val_o):
                        obj_val = float(val_o)
                except Exception:
                    obj_val = None
            k = sim_dict.get("kpis") or {}
            kpis_short = {
                "co2_capture_rate_pct": k.get("co2_capture_rate_pct"),
                "specific_reboiler_duty_GJ_per_tCO2": k.get("specific_reboiler_duty_GJ_per_tCO2"),
                "reboiler_duty_MW": k.get("reboiler_duty_MW"),
                "compressor_work_kW": k.get("compressor_work_kW"),
                "total_work_kW": k.get("total_work_kW"),
                "lean_loading": k.get("lean_loading"),
                "rich_loading": k.get("rich_loading"),
                "absorber_max_T_C": k.get("absorber_max_T_C"),
                "stripper_bottom_T_C": k.get("stripper_bottom_T_C"),
            }

        feasible = bool(converged and constraints_ok)
        evaluated.append(
            {
                "case_id": c_id,
                "params": c_spec["params"],
                "display_params": c_spec["display_params"],
                "converged": converged,
                "feasible": feasible,
                "design_spec_value": ds_val,
                "objective_value": obj_val,
                "kpis": kpis_short,
                "custom_metrics": computed_custom,
                "constraints": constraint_details,
                "violated_constraints": violated,
                "error": err_msg,
            }
        )
        case_flowsheets[c_id] = solved_fs

    # Select best feasible case according to objective (or first feasible if no objective specified)
    best_case: dict[str, Any] | None = None
    feasible_cases = [c for c in evaluated if c["feasible"]]
    if feasible_cases:
        if obj_cfg:
            scored = [c for c in feasible_cases if c["objective_value"] is not None]
            if scored:
                best_case = (
                    min(scored, key=lambda c: float(c["objective_value"]))
                    if obj_cfg["sense"] == "min"
                    else max(scored, key=lambda c: float(c["objective_value"]))
                )
        if best_case is None:
            best_case = feasible_cases[0]

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chemsim_version": __version__,
        "flowsheet_name": str(base_fs_dict.get("name", "ChemSim Flowsheet")),
        "chemical_system_id": str(base_fs_dict.get("chemical_system_id", "")),
        "property_package": str(base_fs_dict.get("property_package", "kent_eisenberg")),
        "mode": effective_mode,
        "objective": obj_cfg,
        "constraints": norm_constraints,
        "design_spec": design_spec,
        "n_total": len(evaluated),
        "n_converged": sum(1 for c in evaluated if c["converged"]),
        "n_feasible": len(feasible_cases),
        "cases": evaluated,
        "best_case": best_case,
        "best_flowsheet": case_flowsheets.get(best_case["case_id"]) if best_case else None,
    }
    result["results_csv"] = render_parametric_results_csv(result)
    result["report_md"] = render_parametric_report_markdown(result)
    return result


def export_parametric_bundle(
    study_result: dict[str, Any],
    output_dir: str | Path,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Write ``results.csv``, ``report.md``, ``parametric_result.json``, and ``best_flowsheet.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files_written: list[str] = []
    (out_dir / "results.csv").write_text(
        study_result.get("results_csv") or render_parametric_results_csv(study_result),
        encoding="utf-8",
    )
    files_written.append("results.csv")

    report_txt = (
        render_parametric_report_markdown(study_result, title=title)
        if title
        else (study_result.get("report_md") or render_parametric_report_markdown(study_result))
    )
    (out_dir / "report.md").write_text(report_txt, encoding="utf-8")
    files_written.append("report.md")

    slim_json = {k: v for k, v in study_result.items() if k not in ("results_csv", "report_md")}
    (out_dir / "parametric_result.json").write_text(
        json.dumps(slim_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    files_written.append("parametric_result.json")

    if study_result.get("best_flowsheet"):
        (out_dir / "best_flowsheet.json").write_text(
            json.dumps(study_result["best_flowsheet"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        files_written.append("best_flowsheet.json")

    return {"output_dir": str(out_dir.resolve()), "files": files_written}
