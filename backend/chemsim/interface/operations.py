"""Single source of truth for CLI and TUI operation schemas, validation, and execution."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chemsim.databank.datapack import DATAPACK_SYSTEM_IDS
from chemsim.databank.store import get_store_path, read_custom_store
from chemsim.fitting import import_solvent_pipeline
from chemsim.flowsheet.artifacts import export_calculation_bundle
from chemsim.flowsheet.objectives import run_with_objectives
from chemsim.flowsheet.obsidian_canvas import export_obsidian_canvas
from chemsim.flowsheet.run_store import (
    build_cli_repro_command,
    create_run,
    finalize_run,
)
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver

DEFAULT_SOLVE_MAX_ITER = 50
DEFAULT_SOLVE_TOL = 1.0e-6
DEFAULT_SOLVE_ACCELERATION = "auto"


class OperationValidationError(ValueError):
    """Structured validation error shared across CLI and TUI."""

    def __init__(self, code: str, message: str, *, field_id: str | None = None) -> None:
        super().__init__(message)
        self.code = str(code)
        self.field_id = field_id
        self.message = str(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "field_id": self.field_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class FieldSpec:
    """Canonical definition of an input field shared between CLI and TUI."""

    field_id: str
    label: str
    group: str
    value_type: str  # "str" | "float" | "int" | "bool" | "enum" | "path" | "expr_list"
    unit: str = ""
    required: bool = False
    default: Any = None
    choices: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None
    cli_flag: str = ""
    tui_widget_id: str | None = None
    tui_omitted_reason: str | None = None


@dataclass(frozen=True)
class ResultMetricSpec:
    """Canonical result metric metadata displayed by CLI and TUI."""

    metric_id: str
    label: str
    unit: str = ""


@dataclass(frozen=True)
class OperationSpec:
    """Canonical operation contract shared across CLI and TUI."""

    operation_id: str
    title: str
    fields: tuple[FieldSpec, ...]
    result_metrics: tuple[ResultMetricSpec, ...] = ()


OPERATIONS: dict[str, OperationSpec] = {
    "simulate": OperationSpec(
        operation_id="simulate",
        title="Steady-State Flowsheet Simulation",
        fields=(
            FieldSpec("max_iter", "Max Iterations", "solver", "int", default=DEFAULT_SOLVE_MAX_ITER, min_value=1, cli_flag="--max-iter", tui_omitted_reason="Fixed to default (50) in TUI quick run; override via `chemsim simulate --max-iter`."),
            FieldSpec("tol", "Tolerance", "solver", "float", default=DEFAULT_SOLVE_TOL, min_value=1e-12, cli_flag="--tol", tui_omitted_reason="Fixed to default (1e-6) in TUI quick run; override via `chemsim simulate --tol`."),
            FieldSpec("acceleration", "Tear Acceleration", "solver", "enum", default=DEFAULT_SOLVE_ACCELERATION, choices=("auto", "wegstein", "anderson", "direct"), cli_flag="--acceleration", tui_omitted_reason="Fixed to default ('auto') in TUI; override via `chemsim simulate --acceleration`."),
        ),
        result_metrics=(
            ResultMetricSpec("converged", "Converged"),
            ResultMetricSpec("co2_capture_rate_pct", "CO2 Capture Rate", "%"),
            ResultMetricSpec("specific_reboiler_duty_GJ_per_tCO2", "Specific Reboiler Duty", "GJ/tCO2"),
            ResultMetricSpec("reboiler_duty_MW", "Reboiler Duty", "MW"),
        ),
    ),
    "objectives": OperationSpec(
        operation_id="objectives",
        title="Objectives, Design Spec & Optimization",
        fields=(
            FieldSpec("mode", "Mode", "general", "enum", required=True, default="evaluate", choices=("evaluate", "design_spec", "optimize", "bayes_opt", "parego"), cli_flag="--mode", tui_widget_id="obj-mode-select"),
            FieldSpec("target_capture", "Target CO2 Capture Rate", "targets", "float", unit="%", min_value=0.0, max_value=100.0, cli_flag="--target-capture", tui_widget_id="obj-cap-input"),
            FieldSpec("max_srd", "Max Specific Heat Duty / SRD", "targets", "float", unit="GJ/tCO2", min_value=0.0, cli_flag="--max-srd", tui_widget_id="obj-srd-input"),
            FieldSpec("custom_metrics", "Custom KPI Formula", "targets", "expr_list", cli_flag="--custom-metric", tui_widget_id="obj-custom-input"),
            FieldSpec("ds_var", "Design Spec Variable", "design_spec", "str", cli_flag="--unit/--param", tui_widget_id="obj-ds-var-input"),
            FieldSpec("ds_metric", "Design Spec Target Metric", "design_spec", "str", cli_flag="--target-metric", tui_widget_id="obj-ds-metric-input"),
            FieldSpec("ds_target", "Design Spec Target Value", "design_spec", "float", cli_flag="--target-value", tui_widget_id="obj-ds-target-input"),
            FieldSpec("opt_var", "1D Optimize Variable", "optimize", "str", cli_flag="--unit/--param", tui_widget_id="obj-opt-var-input"),
            FieldSpec("opt_objective", "1D Objective", "optimize", "str", cli_flag="--objective-metric/--objective-sense", tui_widget_id="obj-opt-obj-input"),
            FieldSpec("bo_vars", "BO Decision Variables", "bayes_opt", "str", cli_flag="--bo-vars", tui_widget_id="obj-bo-vars-input"),
            FieldSpec("bo_objectives", "BO Objectives", "bayes_opt", "str", cli_flag="--bo-objectives", tui_widget_id="obj-bo-obj-input"),
            FieldSpec("bo_constraints", "BO Constraints", "bayes_opt", "str", cli_flag="--bo-constraints", tui_widget_id="obj-bo-con-input"),
            FieldSpec("bo_hold_capture", "Hold CO2 Capture via Design Spec", "bayes_opt", "bool", default=False, cli_flag="--bo-hold-capture", tui_widget_id="obj-bo-hold-cap"),
            FieldSpec("bo_iter", "BO Iterations", "bayes_opt", "int", default=8, min_value=0, cli_flag="--bo-iter", tui_widget_id="obj-bo-iter-input"),
            FieldSpec("bo_workers", "BO Parallel Workers", "bayes_opt", "int", default=1, min_value=1, cli_flag="--bo-workers", tui_widget_id="obj-bo-workers-input"),
            FieldSpec("max_iter", "Solver Max Iter", "solver", "int", default=DEFAULT_SOLVE_MAX_ITER, cli_flag="--max-iter", tui_omitted_reason="Fixed to default (50) in TUI to keep 80x24 modal compact; use `chemsim objectives --max-iter`."),
            FieldSpec("tol", "Solver Tolerance", "solver", "float", default=DEFAULT_SOLVE_TOL, cli_flag="--tol", tui_omitted_reason="Fixed to default (1e-6) in TUI; use `chemsim objectives --tol`."),
        ),
        result_metrics=(
            ResultMetricSpec("converged", "Converged"),
            ResultMetricSpec("all_passed", "All Targets Passed"),
            ResultMetricSpec("co2_capture_rate_pct", "CO2 Capture Rate", "%"),
            ResultMetricSpec("specific_reboiler_duty_GJ_per_tCO2", "Specific Reboiler Duty", "GJ/tCO2"),
        ),
    ),
    "import_solvent": OperationSpec(
        operation_id="import_solvent",
        title="Solvent Data Import & VLE Fitting",
        fields=(
            FieldSpec("sample_key", "Sample Dataset", "source", "enum", cli_flag="--sample", tui_widget_id="fit-sample-select"),
            FieldSpec("vle_csv_path", "VLE CSV Path", "source", "path", cli_flag="--vle", tui_widget_id="fit-csv-path"),
            FieldSpec("amine_name", "Amine Name", "solvent", "str", required=True, cli_flag="--spec(amine_name)", tui_widget_id="fit-amine"),
            FieldSpec("system_id", "System ID", "solvent", "str", required=True, cli_flag="--spec(system_id)", tui_widget_id="fit-sys-id"),
            FieldSpec("mw_g_mol", "Molecular Weight", "solvent", "float", unit="g/mol", required=True, min_value=0.0, cli_flag="--spec(mw_g_mol)", tui_widget_id="fit-mw"),
            FieldSpec("forms_carbamate", "Forms Carbamate", "solvent", "bool", default=True, cli_flag="--spec(forms_carbamate)", tui_widget_id="fit-carbamate"),
            FieldSpec("register", "Register to Local DB", "persistence", "bool", default=True, cli_flag="--dry-run(negated)", tui_widget_id="fit-register"),
            FieldSpec("overwrite", "Overwrite Existing Custom ID", "persistence", "bool", default=False, cli_flag="--overwrite", tui_widget_id="fit-overwrite"),
            FieldSpec("density_csv", "Density CSV", "advanced", "path", cli_flag="--density", tui_omitted_reason="Multi-CSV fitting is CLI-first (`chemsim import-solvent --density ...`); TUI FittingModal focuses on quick VLE fit."),
            FieldSpec("viscosity_csv", "Viscosity CSV", "advanced", "path", cli_flag="--viscosity", tui_omitted_reason="Multi-CSV fitting is CLI-first (`chemsim import-solvent --viscosity ...`)."),
            FieldSpec("psat_csv", "Psat CSV", "advanced", "path", cli_flag="--psat", tui_omitted_reason="Multi-CSV fitting is CLI-first (`chemsim import-solvent --psat ...`)."),
            FieldSpec("cp_csv", "Cp CSV", "advanced", "path", cli_flag="--cp", tui_omitted_reason="Multi-CSV fitting is CLI-first (`chemsim import-solvent --cp ...`)."),
            FieldSpec("heat_csv", "Heat of Absorption CSV", "advanced", "path", cli_flag="--heat", tui_omitted_reason="Multi-CSV fitting is CLI-first (`chemsim import-solvent --heat ...`)."),
            FieldSpec("fit_enrtl", "Fit e-NRTL", "advanced", "bool", default=False, cli_flag="--fit-enrtl", tui_omitted_reason="Use `chemsim import-solvent --fit-enrtl` for full e-NRTL regression."),
        ),
        result_metrics=(
            ResultMetricSpec("system_id", "System ID"),
            ResultMetricSpec("registered", "Registered"),
            ResultMetricSpec("vle_ke_aard_pct", "VLE AARD", "%"),
        ),
    ),
}


def _collect_sim_warnings(res: Any) -> list[str]:
    warnings: list[str] = []
    if not res.converged:
        warnings.append(
            f"Flowsheet did not converge (max_rel_error={res.max_rel_error:.3e}). "
            "Check tear streams, operating specs, or increase --max-iter."
        )
    m_err = float(res.kpis.get("mass_balance_rel_error", 0.0) or 0.0)
    if m_err > 1.0e-4:
        warnings.append(f"Mass balance relative error is elevated ({m_err:.3e} > 1e-4).")
    e_err = float(res.kpis.get("energy_balance_rel_error", 0.0) or 0.0)
    if e_err > 1.0e-2:
        warnings.append(f"Energy balance relative error is elevated ({e_err:.3e} > 1e-2).")
    for uname, u_warns in (res.unit_warnings or {}).items():
        for w in u_warns:
            warnings.append(f"[{uname}] {w}")
    return warnings


def execute_simulate(
    fs_dict: dict[str, Any],
    *,
    max_iter: int = DEFAULT_SOLVE_MAX_ITER,
    tol: float = DEFAULT_SOLVE_TOL,
    acceleration: str = DEFAULT_SOLVE_ACCELERATION,
    auto_retry: bool = True,
    interface: str = "cli",
    record_run: bool = True,
    run_dir: str | Path | None = None,
    flowsheet_path: str | Path | None = None,
    preset: str | None = None,
) -> tuple[Any, Any, dict[str, Any], int]:
    """Run unified steady-state flowsheet simulation with optional Anderson retry & Run Store."""
    if max_iter < 1:
        raise OperationValidationError("invalid_range", "max_iter must be >= 1.", field_id="max_iter")
    if tol <= 0.0:
        raise OperationValidationError("invalid_range", "tol must be > 0.", field_id="tol")

    cli_cmd = build_cli_repro_command("simulate", flowsheet_path=flowsheet_path, preset=preset)
    run_id: str | None = None
    if record_run:
        run_id, _ = create_run(
            "simulate",
            interface=interface,
            request={"max_iter": max_iter, "tol": tol, "acceleration": acceleration, "auto_retry": auto_retry},
            flowsheet=fs_dict,
            flowsheet_path=flowsheet_path,
            cli_command=cli_cmd,
            run_dir=run_dir,
        )

    try:
        fs = flowsheet_from_dict(fs_dict)
        solver = FlowsheetSolver(fs, max_iter=max_iter, tol=tol, acceleration=acceleration)
        res = solver.solve()

        retry_attempted = False
        initial_max_rel_error = float(res.max_rel_error)
        retry_max_iter = None

        if not res.converged and auto_retry:
            retry_attempted = True
            retry_max_iter = max(max_iter * 2, 100)
            fs = flowsheet_from_dict(fs_dict)
            solver = FlowsheetSolver(fs, max_iter=retry_max_iter, tol=tol, acceleration="anderson")
            res = solver.solve()

        quality_warnings = _collect_sim_warnings(res)
        payload: dict[str, Any] = {
            "converged": bool(res.converged),
            "property_package": fs.property_package,
            "iterations": int(res.iterations),
            "max_rel_error": float(res.max_rel_error),
            "retry_attempted": retry_attempted,
            "initial_max_rel_error": initial_max_rel_error if retry_attempted else None,
            "retry_max_iter": retry_max_iter,
            "tear_streams": list(res.tear_streams),
            "kpis": res.kpis,
            "mass_balance": res.mass_balance,
            "energy_balance": res.energy_balance,
            "quality_warnings": quality_warnings,
            "unit_warnings": res.unit_warnings,
            "streams": {k: s.to_summary_dict() for k, s in res.streams.items()},
            "unit_results": res.unit_results,
            "convergence_history": res.convergence_history,
            "flowsheet": flowsheet_to_dict(fs),
        }
        if run_id is not None:
            payload["run_id"] = run_id

        exit_code = 0 if res.converged else 2
        if run_id is not None:
            finalize_run(
                run_id,
                status="succeeded" if res.converged else "unconverged",
                exit_code=exit_code,
                result_payload=payload,
                run_dir=run_dir,
            )
        return fs, res, payload, exit_code
    except Exception as exc:
        if run_id is not None:
            finalize_run(run_id, status="failed", exit_code=1, error=str(exc), run_dir=run_dir)
        raise


def execute_export_canvas(
    fs_dict: dict[str, Any],
    output_canvas: str | Path,
    *,
    no_run: bool = False,
    max_iter: int = DEFAULT_SOLVE_MAX_ITER,
    tol: float = DEFAULT_SOLVE_TOL,
    auto_retry: bool = True,
    interface: str = "cli",
    record_run: bool = True,
    run_dir: str | Path | None = None,
    flowsheet_path: str | Path | None = None,
    preset: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Export an Obsidian Canvas file using the unified simulation contract."""
    if no_run:
        fs = flowsheet_from_dict(fs_dict)
        out_path = export_obsidian_canvas(output_canvas, fs, None, include_stream_table_card=False)
        canvas = json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "output": str(out_path),
            "nodes": len(canvas.get("nodes", [])),
            "edges": len(canvas.get("edges", [])),
            "converged": None,
        }, 0

    fs, res, sim_payload, exit_code = execute_simulate(
        fs_dict,
        max_iter=max_iter,
        tol=tol,
        auto_retry=auto_retry,
        interface=interface,
        record_run=record_run,
        run_dir=run_dir,
        flowsheet_path=flowsheet_path,
        preset=preset,
    )
    out_path = export_obsidian_canvas(output_canvas, fs, res, include_stream_table_card=True)
    canvas = json.loads(out_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "output": str(out_path),
        "nodes": len(canvas.get("nodes", [])),
        "edges": len(canvas.get("edges", [])),
        "converged": bool(res.converged),
        "kpis": res.kpis,
    }
    if "run_id" in sim_payload:
        out["run_id"] = sim_payload["run_id"]
    return out, exit_code


def execute_export_bundle(
    fs_dict: dict[str, Any],
    bundle_dir: str | Path,
    *,
    title: str | None = None,
    max_iter: int = DEFAULT_SOLVE_MAX_ITER,
    tol: float = DEFAULT_SOLVE_TOL,
    auto_retry: bool = True,
    interface: str = "cli",
    record_run: bool = True,
    run_dir: str | Path | None = None,
    flowsheet_path: str | Path | None = None,
    preset: str | None = None,
    extra_context: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Run unified simulation and export an Obsidian-ready calculation audit bundle."""
    fs, res, sim_payload, exit_code = execute_simulate(
        fs_dict,
        max_iter=max_iter,
        tol=tol,
        auto_retry=auto_retry,
        interface=interface,
        record_run=record_run,
        run_dir=run_dir,
        flowsheet_path=flowsheet_path,
        preset=preset,
    )
    run_id = sim_payload.get("run_id")
    info = export_calculation_bundle(
        fs,
        sim_payload,
        bundle_dir,
        title=title,
        extra_context=extra_context,
        run_id=run_id,
    )
    if run_id is not None:
        finalize_run(
            run_id,
            status="succeeded" if res.converged else "unconverged",
            exit_code=exit_code,
            result_payload=sim_payload,
            bundle_dir=info["output_dir"],
            run_dir=run_dir,
        )
    out = {
        "converged": bool(res.converged),
        "bundle_dir": info["output_dir"],
        "files": info["files"],
        "kpis": res.kpis,
    }
    if run_id is not None:
        out["run_id"] = run_id
    return out, exit_code


def parse_and_validate_objectives_input(
    fs_dict: dict[str, Any],
    *,
    mode: str = "evaluate",
    target_capture: str | float | None = None,
    max_srd: str | float | None = None,
    custom_metrics_raw: str | list[str] | None = None,
    ds_var: str = "",
    ds_metric: str = "",
    ds_target: str | float | None = None,
    ds_min: float | None = None,
    ds_max: float | None = None,
    opt_var: str = "",
    opt_objective: str = "",
    opt_min: float | None = None,
    opt_max: float | None = None,
    bo_vars: str = "",
    bo_objectives: str = "",
    bo_constraints: str = "",
    bo_hold_capture: bool = False,
    bo_iter: str | int = 8,
    bo_workers: str | int = 1,
) -> dict[str, Any]:
    """Validate and normalize objectives inputs identically for CLI and TUI."""
    valid_modes = ("evaluate", "design_spec", "optimize", "bayes_opt", "parego")
    mode_s = str(mode or "evaluate").strip()
    if mode_s not in valid_modes:
        raise OperationValidationError(
            "invalid_choice",
            f"Unsupported mode '{mode_s}'. Choose from {', '.join(valid_modes)}.",
            field_id="mode",
        )

    targets: list[dict[str, Any]] = []
    cap_val: float = 90.0
    cap_str = "" if target_capture is None else str(target_capture).strip()
    if cap_str != "":
        try:
            cap_val = float(cap_str)
        except ValueError as exc:
            raise OperationValidationError(
                "invalid_number",
                f"Target CO2 Capture Rate must be numeric: {exc}",
                field_id="target_capture",
            ) from exc
        if not (0.0 < cap_val <= 100.0):
            raise OperationValidationError(
                "invalid_range",
                f"Target CO2 Capture Rate must be in (0, 100], got {cap_val}.",
                field_id="target_capture",
            )
        targets.append(
            {
                "label": f"CO2 Capture >= {cap_val:.1f}%",
                "metric": "co2_capture_rate_pct",
                "op": ">=",
                "value": cap_val,
            }
        )

    srd_str = "" if max_srd is None else str(max_srd).strip()
    if srd_str != "":
        try:
            srd_val = float(srd_str)
        except ValueError as exc:
            raise OperationValidationError(
                "invalid_number",
                f"Max Specific Heat Duty / SRD must be numeric: {exc}",
                field_id="max_srd",
            ) from exc
        if srd_val <= 0.0:
            raise OperationValidationError(
                "invalid_range",
                f"Max Specific Heat Duty / SRD must be > 0, got {srd_val}.",
                field_id="max_srd",
            )
        targets.append(
            {
                "label": f"Specific Heat Duty <= {srd_val:.2f} GJ/tCO2",
                "metric": "specific_reboiler_duty_GJ_per_tCO2",
                "op": "<=",
                "value": srd_val,
            }
        )

    # Custom KPI formulas: strictly require "name=expr" in BOTH CLI and TUI!
    custom_metrics: dict[str, str] = {}
    if isinstance(custom_metrics_raw, str):
        raw_items = [c.strip() for c in custom_metrics_raw.split(";") if c.strip()] if ";" in custom_metrics_raw else ([custom_metrics_raw.strip()] if custom_metrics_raw.strip() else [])
    elif isinstance(custom_metrics_raw, list):
        raw_items = [str(c).strip() for c in custom_metrics_raw if str(c).strip()]
    else:
        raw_items = []

    for item in raw_items:
        if "=" not in item:
            raise OperationValidationError(
                "invalid_formula",
                f"Custom KPI formula must be 'name=expr', got '{item}'.",
                field_id="custom_metrics",
            )
        cname, cexpr = item.split("=", 1)
        if not cname.strip() or not cexpr.strip():
            raise OperationValidationError(
                "invalid_formula",
                f"Custom KPI formula must have non-empty name and expression, got '{item}'.",
                field_id="custom_metrics",
            )
        custom_metrics[cname.strip()] = cexpr.strip()

    spec: dict[str, Any] = {
        "mode": mode_s,
        "targets": targets,
        "custom_metrics": custom_metrics,
    }

    if mode_s == "design_spec":
        raw_ds_var = str(ds_var or "").strip()
        if ":" not in raw_ds_var:
            raise OperationValidationError(
                "invalid_format",
                "Design Spec variable must be 'Unit:param' or 'FeedStream:T_C'.",
                field_id="ds_var",
            )
        u_name, p_path = raw_ds_var.split(":", 1)
        if not u_name.strip() or not p_path.strip():
            raise OperationValidationError(
                "invalid_format",
                "Design Spec variable must be 'Unit:param'.",
                field_id="ds_var",
            )
        metric_s = str(ds_metric or "").strip() or "co2_capture_rate_pct"
        raw_ds_t = "" if ds_target is None else str(ds_target).strip()
        try:
            target_val = float(raw_ds_t) if raw_ds_t != "" else cap_val
        except ValueError as exc:
            raise OperationValidationError(
                "invalid_number",
                f"Design Spec Target Value must be numeric: {exc}",
                field_id="ds_target",
            ) from exc
        spec["design_spec"] = {
            "unit_name": u_name.strip(),
            "param_path": p_path.strip(),
            "min_value": ds_min,
            "max_value": ds_max,
            "target_metric": metric_s,
            "target_value": target_val,
            "target_tol": 0.1,
            "max_evals": 20,
        }

    elif mode_s == "optimize":
        raw_opt_var = str(opt_var or "").strip()
        if ":" not in raw_opt_var:
            raise OperationValidationError(
                "invalid_format",
                "1D Optimize variable must be 'Unit:param' or 'FeedStream:T_C'.",
                field_id="opt_var",
            )
        u_name, p_path = raw_opt_var.split(":", 1)
        raw_obj = str(opt_objective or "").strip()
        if ":" in raw_obj:
            opt_metric, opt_sense = raw_obj.rsplit(":", 1)
            opt_sense = opt_sense.strip().lower()
        else:
            opt_metric = raw_obj or "specific_reboiler_duty_GJ_per_tCO2"
            opt_sense = "min"
        if opt_sense not in ("min", "max"):
            raise OperationValidationError(
                "invalid_choice",
                f"Objective sense must be 'min' or 'max', got '{opt_sense}'.",
                field_id="opt_objective",
            )
        spec["optimize"] = {
            "unit_name": u_name.strip(),
            "param_path": p_path.strip(),
            "min_value": opt_min,
            "max_value": opt_max,
            "objective_metric": opt_metric.strip(),
            "objective_sense": opt_sense,
            "max_evals": 12,
        }

    elif mode_s in ("bayes_opt", "parego"):
        parsed_vars: list[dict[str, Any]] = []
        for chunk in [c.strip() for c in str(bo_vars or "").split(",") if c.strip()]:
            parts = chunk.split(":")
            if len(parts) < 4:
                raise OperationValidationError(
                    "invalid_format",
                    f"Decision variable must be 'Unit:param:min:max', got '{chunk}'.",
                    field_id="bo_vars",
                )
            try:
                lo_v = float(parts[2])
                hi_v = float(parts[3])
            except ValueError as exc:
                raise OperationValidationError(
                    "invalid_number",
                    f"Invalid numeric bounds in '{chunk}': {exc}",
                    field_id="bo_vars",
                ) from exc
            if lo_v >= hi_v:
                raise OperationValidationError(
                    "invalid_range",
                    f"Bounds must satisfy min < max in '{chunk}'.",
                    field_id="bo_vars",
                )
            parsed_vars.append(
                {
                    "unit_name": parts[0].strip(),
                    "param_path": parts[1].strip(),
                    "min_value": lo_v,
                    "max_value": hi_v,
                }
            )
        if not parsed_vars:
            raise OperationValidationError(
                "required",
                "Specify at least one decision variable ('Unit:param:min:max').",
                field_id="bo_vars",
            )

        parsed_objs: list[dict[str, str]] = []
        for chunk in [c.strip() for c in str(bo_objectives or "").split(",") if c.strip()]:
            if ":" in chunk:
                m_name, s_val = chunk.rsplit(":", 1)
                sense_s = s_val.strip().lower()
            else:
                m_name, sense_s = chunk, "min"
            if sense_s not in ("min", "max"):
                raise OperationValidationError(
                    "invalid_choice",
                    f"Objective sense must be 'min' or 'max', got '{sense_s}'.",
                    field_id="bo_objectives",
                )
            parsed_objs.append({"metric": m_name.strip(), "sense": sense_s, "label": m_name.strip()})

        if mode_s == "parego" and len(parsed_objs) < 2:
            raise OperationValidationError(
                "invalid_range",
                "ParEGO requires at least 2 comma-separated objectives.",
                field_id="bo_objectives",
            )
        if not parsed_objs:
            parsed_objs = [{"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min", "label": "SRD"}]

        try:
            n_iter = int(str(bo_iter).strip() or "8")
        except ValueError as exc:
            raise OperationValidationError("invalid_number", f"BO iterations must be integer: {exc}", field_id="bo_iter") from exc
        if n_iter < 0:
            raise OperationValidationError("invalid_range", "BO iterations must be >= 0.", field_id="bo_iter")

        try:
            n_workers = int(str(bo_workers).strip() or "1")
        except ValueError as exc:
            raise OperationValidationError("invalid_number", f"BO workers must be integer: {exc}", field_id="bo_workers") from exc
        if n_workers < 1:
            raise OperationValidationError("invalid_range", "BO workers must be >= 1.", field_id="bo_workers")

        extra_cons: list[Any] = [c.strip() for c in str(bo_constraints or "").split(",") if c.strip()]
        units_by_name = {str(u.get("name")): u for u in fs_dict.get("units", [])}
        ds_cfg = (
            {
                "unit_name": "Stripper",
                "param_path": "reboiler_duty",
                "min_value": None,
                "max_value": None,
                "target_metric": "co2_capture_rate_pct",
                "target_value": cap_val,
                "target_tol": 0.15,
                "max_evals": 14,
            }
            if (bo_hold_capture and "Stripper" in units_by_name)
            else None
        )
        all_cons: list[Any] = list(extra_cons)
        for t in targets:
            if ds_cfg is not None and t.get("metric") == "co2_capture_rate_pct":
                continue
            if mode_s == "parego" and any(o["metric"] == t.get("metric") for o in parsed_objs):
                continue
            all_cons.append(t)

        if mode_s == "bayes_opt":
            spec["bayes_opt"] = {
                "variables": parsed_vars,
                "objective_metric": parsed_objs[0]["metric"],
                "objective_sense": parsed_objs[0]["sense"],
                "constraints": all_cons,
                "design_spec": ds_cfg,
                "n_init": max(4, 2 * len(parsed_vars)),
                "n_iter": n_iter,
                "n_workers": n_workers,
            }
        else:
            spec["parego"] = {
                "variables": parsed_vars,
                "objectives": parsed_objs,
                "constraints": all_cons,
                "design_spec": ds_cfg,
                "n_init": max(6, 2 * len(parsed_vars) + 2),
                "n_iter": n_iter,
                "n_workers": n_workers,
            }

    return spec


def execute_objectives(
    fs_dict: dict[str, Any],
    spec: dict[str, Any],
    *,
    max_iter: int = DEFAULT_SOLVE_MAX_ITER,
    tol: float = DEFAULT_SOLVE_TOL,
    interface: str = "cli",
    record_run: bool = True,
    run_dir: str | Path | None = None,
    flowsheet_path: str | Path | None = None,
    preset: str | None = None,
    run_id: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute objectives/optimization with unified Run Store tracking and exit codes."""
    mode = str(spec.get("mode", "evaluate"))
    cli_cmd = build_cli_repro_command(
        "objectives", flowsheet_path=flowsheet_path, preset=preset, mode=mode
    )
    rid = run_id
    rdir_path: Path | None = None
    if record_run:
        rid, rdir_path = create_run(
            "objectives",
            interface=interface,
            request={"spec": copy.deepcopy(spec), "max_iter": max_iter, "tol": tol},
            flowsheet=fs_dict,
            flowsheet_path=flowsheet_path,
            cli_command=cli_cmd,
            run_dir=run_dir,
            run_id=rid,
        )

    try:
        res = run_with_objectives(fs_dict, spec, max_iter=max_iter, tol=tol)
        if rid is not None:
            res["run_id"] = rid
            res["run_path"] = str(rdir_path)
            res["cli_command"] = cli_cmd

        passed = bool(res.get("converged")) and bool(res.get("all_passed"))
        exit_code = 0 if passed else 2
        if rid is not None:
            finalize_run(
                rid,
                status="succeeded" if passed else "unconverged",
                exit_code=exit_code,
                result_payload=res,
                run_dir=run_dir,
            )
        return res, exit_code
    except Exception as exc:
        if rid is not None:
            finalize_run(rid, status="failed", exit_code=1, error=str(exc), run_dir=run_dir)
        raise


def parse_and_validate_import_solvent(
    *,
    amine_name: str,
    system_id: str,
    mw_g_mol: str | float,
    forms_carbamate: bool = True,
    default_wt_frac: float = 0.30,
    source: str = "",
    vle_csv_text: str | None = None,
    vle_csv_path: str | Path | None = None,
    register: bool = True,
    overwrite: bool = False,
    custom_db_path: str | Path | None = None,
    extra_spec: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Validate solvent import inputs identically for CLI and TUI."""
    amine = str(amine_name or "").strip()
    if not amine:
        raise OperationValidationError("required", "Amine name must not be empty.", field_id="amine_name")

    try:
        mw_val = float(str(mw_g_mol).strip())
    except (ValueError, TypeError) as exc:
        raise OperationValidationError(
            "invalid_number",
            "Molecular weight must be numeric.",
            field_id="mw_g_mol",
        ) from exc
    if mw_val <= 0.0:
        raise OperationValidationError(
            "invalid_range",
            f"Molecular weight must be > 0, got {mw_val}.",
            field_id="mw_g_mol",
        )

    sys_id = str(system_id or "").strip() or f"{amine.upper()}_CO2"
    if register:
        if sys_id in DATAPACK_SYSTEM_IDS:
            raise OperationValidationError(
                "protected_resource",
                f"Cannot overwrite protected datapack system '{sys_id}'. Choose a custom System ID.",
                field_id="system_id",
            )
        store_data = read_custom_store(custom_db_path or get_store_path())
        existing_systems = store_data.get("systems") or {}
        if sys_id in existing_systems and not overwrite:
            raise OperationValidationError(
                "already_exists",
                f"Custom system '{sys_id}' already exists. Pass --overwrite (or check Overwrite) to replace it.",
                field_id="system_id",
            )

    resolved_csv = vle_csv_text
    if vle_csv_path is not None and str(vle_csv_path).strip():
        p = Path(vle_csv_path)
        if not p.is_file():
            raise OperationValidationError(
                "file_not_found",
                f"VLE CSV file not found: {p}",
                field_id="vle_csv_path",
            )
        resolved_csv = p.read_text(encoding="utf-8")

    spec: dict[str, Any] = dict(extra_spec or {})
    spec.update(
        {
            "amine_name": amine,
            "system_id": sys_id,
            "mw_g_mol": mw_val,
            "forms_carbamate": bool(forms_carbamate),
            "default_wt_frac": float(default_wt_frac),
            "source": source or spec.get("source", ""),
        }
    )
    return spec, resolved_csv


def execute_import_solvent(
    spec: dict[str, Any],
    *,
    vle_csv: str | None = None,
    density_csv: str | None = None,
    viscosity_csv: str | None = None,
    psat_csv: str | None = None,
    cp_csv: str | None = None,
    heat_csv: str | None = None,
    fit_enrtl: bool = False,
    fit_ion_pair_tau: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    custom_db_path: str | Path | None = None,
    interface: str = "cli",
    record_run: bool = True,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run validated solvent import pipeline with duplicate guard and optional Run Store."""
    # Re-validate key fields & duplicate guard in case called directly
    validated_spec, resolved_csv = parse_and_validate_import_solvent(
        amine_name=str(spec.get("amine_name", "")),
        system_id=str(spec.get("system_id", "")),
        mw_g_mol=spec.get("mw_g_mol", ""),
        forms_carbamate=bool(spec.get("forms_carbamate", True)),
        default_wt_frac=float(spec.get("default_wt_frac", 0.30)),
        source=str(spec.get("source", "")),
        vle_csv_text=vle_csv,
        register=not dry_run,
        overwrite=overwrite,
        custom_db_path=custom_db_path,
        extra_spec=spec,
    )
    if (
        resolved_csv is None
        and density_csv is None
        and viscosity_csv is None
        and psat_csv is None
        and cp_csv is None
        and heat_csv is None
        and not validated_spec.get("protonation_lnK_coeffs")
    ):
        raise OperationValidationError(
            "required",
            "Specify a VLE CSV file, built-in sample, or explicit equilibrium coefficients.",
            field_id="vle_csv_path",
        )

    store_data = read_custom_store(custom_db_path or get_store_path())
    existed_before = validated_spec["system_id"] in (store_data.get("systems") or {})

    run_id: str | None = None
    if record_run:
        run_id, _ = create_run(
            "import-solvent",
            interface=interface,
            request={"system_id": validated_spec["system_id"], "dry_run": dry_run, "overwrite": overwrite},
            run_dir=run_dir,
        )

    try:
        out = import_solvent_pipeline(
            validated_spec,
            vle_csv=resolved_csv,
            density_csv=density_csv,
            viscosity_csv=viscosity_csv,
            psat_csv=psat_csv,
            cp_csv=cp_csv,
            heat_csv=heat_csv,
            fit_enrtl=fit_enrtl,
            ion_pair_tau=fit_ion_pair_tau,
            dry_run=dry_run,
        )
        out["status"] = "dry_run" if dry_run else ("updated" if existed_before else "created")
        if run_id is not None:
            out["run_id"] = run_id
            finalize_run(run_id, status="succeeded", exit_code=0, result_payload=out, run_dir=run_dir)
        return out
    except Exception as exc:
        if run_id is not None:
            finalize_run(run_id, status="failed", exit_code=1, error=str(exc), run_dir=run_dir)
        raise
