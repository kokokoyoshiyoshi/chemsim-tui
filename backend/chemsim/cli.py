#!/usr/bin/env python3
"""Multi-command CLI wrapper for the ChemSim chemical absorption simulator.

Supports both ``uv run python ...`` and standard ``pip`` / virtualenv Python
invocations without requiring FastAPI/Pydantic for core calculations. Every
subcommand writes structured JSON to ``--output`` and prints a concise status
summary to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from chemsim.core import (
    COMPONENT_DATABANK,
    AmineSpec,
    ChemicalSystem,
    Component,
    C_to_K,
)
from chemsim.databank import (
    DATAPACK_SYSTEM_IDS,
    bootstrap_datapacks,
    delete_custom_system,
    get_store_path,
    list_datapacks,
    load_datapack_dict,
    save_custom_system,
)
from chemsim.databank.store import read_custom_store
from chemsim.databank.datapack import DATAPACKS_DIR
from chemsim.economics import (
    EconomicAssumptions,
    delete_cost_record,
    evaluate_tea,
    extrapolate_equipment_cost,
    extrapolate_from_store,
    fit_cost_correlation,
    import_cost_records_csv,
    load_cost_records,
    save_cost_record,
)
from chemsim.fitting import (
    convert_dft_or_pka,
    export_fitting_bundle,
    fit_absorption_heat,
    fit_column_murphree_efficiency,
    fit_pure_component_bundle,
    fit_vle_enrtl,
    fit_vle_kent_eisenberg,
    get_fitting_samples,
    import_solvent_pipeline,
)
from chemsim.flowsheet import (
    FlowsheetSolver,
    create_run,
    export_calculation_bundle,
    export_d2,
    export_obsidian_canvas,
    export_parametric_bundle,
    export_validation_bundle,
    finalize_run,
    flowsheet_from_dict,
    flowsheet_to_dict,
    generate_parametric_csv_template,
    get_preset,
    list_presets,
    list_runs,
    load_run_flowsheet,
    load_run_status,
    make_blank_flowsheet,
    parse_constraint_expr,
    render_topology_text,
    run_parametric_study,
    run_pareto_optimization,
    run_pinch_analysis,
    run_sensitivity_sweep,
    run_topology_tui,
    run_with_objectives,
    solve_design_spec,
    solve_multi_design_specs,
    validate_simulation,
)
from chemsim.interface.operations import (
    OperationValidationError,
    execute_export_canvas,
    execute_import_solvent,
    execute_objectives,
    execute_simulate,
    parse_and_validate_objectives_input,
)
from chemsim.thermo import (
    create_property_package,
    get_system,
    list_systems,
)
from chemsim.thermo.chemistry import get_default_equilibria_id
from chemsim.units.internals import (
    list_packings,
    list_trays,
    packing_to_dict,
    tray_to_dict,
)

_CLI_CTX: dict[str, Any] = {
    "last_payload": None,
    "exit_code": 0,
}


def _init_chemsim(datapacks: str | None, custom_db: str | None) -> None:
    """Apply optional datapack and custom DB overrides, then bootstrap registries."""
    if custom_db:
        os.environ["CHEMSIM_CUSTOM_DB"] = str(Path(custom_db).resolve())
    if datapacks is not None:
        os.environ["CHEMSIM_DATAPACKS"] = datapacks
        bootstrap_datapacks(datapacks, force=True)
    else:
        bootstrap_datapacks(None, force=True)


def _write_json(data: Any, output_path: str | None) -> None:
    """Write JSON output to file (when path given) and stash payload for --json stdout."""
    _CLI_CTX["last_payload"] = data
    if not output_path or str(output_path) == "-":
        return
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _json_default(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON types."""
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _read_text_file(path: str) -> str:
    """Read a UTF-8 text file, raising a clear error if missing."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    return p.read_text(encoding="utf-8")


def _load_json_arg(raw: str) -> Any:
    """Parse JSON directly from a string or load from a JSON file path."""
    p = Path(raw)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(raw)


def _parse_float_list(raw: str, min_len: int = 1) -> list[float]:
    """Parse comma-separated float strings."""
    vals = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if len(vals) < min_len:
        raise ValueError(f"Expected at least {min_len} comma-separated float(s), got '{raw}'.")
    return vals


def _pad_4_coeffs(vals: list[float]) -> tuple[float, float, float, float]:
    """Pad a 2..4 coefficient list into a 4-tuple (A, B, C, D)."""
    padded = [float(x) for x in vals] + [0.0, 0.0, 0.0, 0.0]
    return (padded[0], padded[1], padded[2], padded[3])


def _get_sample(sample_id: str) -> dict[str, Any]:
    """Fetch a fitting sample from active loaded datapacks."""
    samples = get_fitting_samples()
    if sample_id not in samples:
        raise KeyError(
            f"Unknown sample '{sample_id}'. Available: {sorted(samples.keys())}"
        )
    return samples[sample_id]


def _serialize_system(sys_obj: ChemicalSystem) -> dict[str, Any]:
    """Serialize ChemicalSystem metadata without FastAPI schema dependency."""
    primary = sys_obj.primary_amine
    mw_g = None
    if primary and primary in COMPONENT_DATABANK:
        mw_g = float(COMPONENT_DATABANK[primary].mw * 1.0e3)
    return {
        "id": sys_obj.id,
        "name": sys_obj.name,
        "description": sys_obj.description,
        "components": list(sys_obj.components),
        "amines": [a.component_name for a in sys_obj.amines],
        "acid_gases": list(sys_obj.acid_gases),
        "strong_electrolytes": list(sys_obj.strong_electrolytes),
        "default_solvent_wt_frac": float(sys_obj.default_solvent_wt_frac),
        "primary_amine": sys_obj.primary_amine,
        "mw_g_mol": mw_g,
        "is_custom": bool(sys_obj.is_custom),
        "has_enrtl_params": bool(sys_obj.enrtl_params),
        "source": sys_obj.source,
        "notes": sys_obj.notes,
        "amine_specs": [
            {
                "component_name": a.component_name,
                "forms_carbamate": bool(a.forms_carbamate),
                "protonation_lnK_coeffs": [float(x) for x in a.protonation_lnK_coeffs],
                "carbamate_lnK_coeffs": (
                    [float(x) for x in a.carbamate_lnK_coeffs]
                    if a.carbamate_lnK_coeffs is not None
                    else None
                ),
                "dh_abs_carbamate": float(a.dh_abs_carbamate),
                "dh_abs_bicarbonate": float(a.dh_abs_bicarbonate),
                "enrtl_true_K_coeffs": {
                    k: [float(v) for v in vals] for k, vals in a.enrtl_true_K_coeffs.items()
                },
                "has_kinetics": a.kinetics is not None,
            }
            for a in sys_obj.amines
        ],
    }


def _deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries for flowsheet unit parameter overrides."""
    merged = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = v
    return merged


def _apply_flowsheet_override(fs_dict: dict[str, Any], override: dict[str, Any]) -> None:
    """Apply unit parameter, property_package, chemical_system_id, or tear_guesses overrides."""
    if not isinstance(override, dict):
        raise ValueError("--override must be a JSON object.")
    if "chemical_system_id" in override:
        fs_dict["chemical_system_id"] = str(override["chemical_system_id"])
    if "property_package" in override:
        fs_dict["property_package"] = str(override["property_package"])
    if "units" in override:
        unit_patches = override["units"]
        if not isinstance(unit_patches, dict):
            raise ValueError("--override 'units' must be an object mapping unit_name -> params.")
        units_by_name = {u["name"]: u for u in fs_dict.get("units", [])}
        for uname, patch in unit_patches.items():
            if uname not in units_by_name:
                raise ValueError(
                    f"Override unit '{uname}' not found in flowsheet. "
                    f"Available: {sorted(units_by_name.keys())}"
                )
            if not isinstance(patch, dict):
                raise ValueError(f"Override for unit '{uname}' must be a JSON object of params.")
            units_by_name[uname]["params"] = _deep_merge_dict(
                units_by_name[uname].get("params", {}), patch
            )
    if "tear_guesses" in override:
        tear_patches = override["tear_guesses"]
        if not isinstance(tear_patches, dict):
            raise ValueError("--override 'tear_guesses' must be a JSON object.")
        fs_dict["tear_guesses"] = _deep_merge_dict(
            fs_dict.get("tear_guesses", {}), tear_patches
        )


def _cmd_inspect(args: argparse.Namespace) -> str:
    samples = get_fitting_samples()
    sample_meta = {
        sid: {
            k: v
            for k, v in sdata.items()
            if k not in ("csv_text", "psat_csv", "density_csv", "cp_csv")
        }
        for sid, sdata in samples.items()
    }
    packs = list_datapacks()
    systems = [_serialize_system(s) for s in list_systems()]
    packings = [packing_to_dict(p) for p in list_packings()]
    trays = [tray_to_dict(t) for t in list_trays()]
    presets = list_presets()
    payload = {
        "custom_db_path": str(get_store_path()),
        "datapacks": packs,
        "systems": systems,
        "packings": packings,
        "trays": trays,
        "presets": presets,
        "fitting_samples": sample_meta,
    }
    _write_json(payload, args.output)
    return (
        f"Success! Loaded {len(packs)} datapack(s), {len(systems)} system(s), "
        f"{len(packings)} packing(s), {len(trays)} tray(s), "
        f"{len(presets)} preset(s), {len(sample_meta)} sample(s). Output: {args.output}"
    )


def _collect_sim_warnings(res: Any) -> list[str]:
    """Assemble convergence, balance, and unit diagnostics warnings."""
    warnings: list[str] = []
    if not res.converged:
        warnings.append(
            f"Flowsheet did not converge (max_rel_error={res.max_rel_error:.3e}). "
            "Check reboiler duty/spec, solvent circulation L/G, murphree_eff, or increase --max-iter."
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


def _simulate_flowsheet(args: argparse.Namespace):
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    acc = getattr(args, "acceleration", "auto")
    fs, res, payload, rc = execute_simulate(
        fs_dict,
        max_iter=args.max_iter,
        tol=args.tol,
        acceleration=acc,
        auto_retry=not getattr(args, "no_auto_retry", False),
        interface="cli",
        record_run=not getattr(args, "no_run_record", False),
        run_dir=getattr(args, "run_dir", None),
        flowsheet_path=getattr(args, "flowsheet", None),
        preset=getattr(args, "preset", None),
    )
    return fs, res, payload, rc


def _cmd_simulate(args: argparse.Namespace) -> str:
    fs, res, payload, rc = _simulate_flowsheet(args)
    retry_attempted = payload["retry_attempted"]
    _write_json(payload, args.output)

    bundle_note = ""
    if getattr(args, "bundle_dir", None):
        bundle_res = export_calculation_bundle(
            fs,
            payload,
            args.bundle_dir,
            title=getattr(args, "bundle_title", None),
            extra_context={
                "command": "simulate",
                "preset": args.preset,
                "overrides": _load_json_arg(args.override) if args.override else None,
            },
            run_id=payload.get("run_id"),
        )
        if payload.get("run_id"):
            finalize_run(
                payload["run_id"],
                status="succeeded" if res.converged else "unconverged",
                exit_code=rc,
                result_payload=payload,
                bundle_dir=bundle_res["output_dir"],
                run_dir=getattr(args, "run_dir", None),
            )
        bundle_note = (
            f" | Bundle ({len(bundle_res['files'])} files): {bundle_res['output_dir']}"
        )

    _CLI_CTX["exit_code"] = rc
    cap = res.kpis.get("co2_capture_rate_pct")
    sreb = res.kpis.get("specific_reboiler_duty_GJ_per_tCO2")
    cap_str = f"capture={cap:.2f}%" if cap is not None else "capture=N/A"
    sreb_str = f", SRD={sreb:.3f} GJ/tCO2" if sreb is not None else ""
    out_label = args.output or "stdout"
    if res.converged:
        prefix = "Success (after retry)!" if retry_attempted else "Success!"
        return (
            f"{prefix} Converged in {res.iterations} iter(s) "
            f"({cap_str}{sreb_str}). Output: {out_label}{bundle_note}"
        )
    return (
        f"WARNING: Did not converge (max_rel_error={res.max_rel_error:.3e}, "
        f"retry={'yes' if retry_attempted else 'no'}). See quality_warnings in: {out_label}{bundle_note}"
    )


def _load_and_prepare_flowsheet_dict(args: argparse.Namespace) -> dict[str, Any]:
    """Load preset or flowsheet JSON and apply optional --override and --thermo."""
    if args.preset:
        fs_dict = flowsheet_to_dict(get_preset(args.preset))
    else:
        fs_dict = json.loads(_read_text_file(args.flowsheet))

    if args.override:
        override_obj = _load_json_arg(args.override)
        _apply_flowsheet_override(fs_dict, override_obj)
    if args.thermo:
        fs_dict["property_package"] = str(args.thermo)
    return fs_dict


def _cmd_validate(args: argparse.Namespace) -> str:
    if not (args.kpi_csv or args.kpi_json or args.profile_csv):
        raise ValueError("Provide at least one of --kpi-csv, --kpi-json, or --profile-csv.")
    kpi_exp = _load_json_arg(args.kpi_json) if args.kpi_json else None
    if args.kpi_json and (
        not isinstance(kpi_exp, list) or not all(isinstance(row, dict) for row in kpi_exp)
    ):
        raise ValueError("--kpi-json requires a JSON array of KPI measurement objects.")
    kpi_csv = _read_text_file(args.kpi_csv) if args.kpi_csv else None
    profile_csv = _read_text_file(args.profile_csv) if args.profile_csv else None
    if args.sim_json:
        sim = json.loads(_read_text_file(args.sim_json))
        if not isinstance(sim, dict) or "converged" not in sim:
            raise ValueError("--sim-json requires a simulation result object.")
        fs = sim.get("flowsheet")
    else:
        fs, _, sim, _ = _simulate_flowsheet(args)
    validation = validate_simulation(
        sim, fs, kpi_exp=kpi_exp, kpi_csv=kpi_csv, profile_csv=profile_csv,
        default_column=args.column, default_rel_tol_pct=args.rel_tol_pct,
        height_from_bottom=args.height_from_bottom,
    )
    if args.report_dir:
        raw = {key: value for key, value in (("kpi", kpi_csv), ("profile", profile_csv))
               if value is not None}
        validation["validation_bundle"] = export_validation_bundle(
            validation, sim, fs, args.report_dir, raw_csv_map=raw,
        )
    _write_json(validation, args.output)
    summary = validation["summary"]
    _CLI_CTX["exit_code"] = 0 if summary["all_passed"] else 2
    status = "PASS" if summary["all_passed"] else "FAIL"
    return (
        f"{status}: {summary['n_kpi_passed']}/{summary['n_kpi_checked']} KPIs passed, "
        f"{summary['n_profile_points']} profile points. Output: {args.output or 'stdout'}"
    )


def _cmd_design_spec(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    res = solve_design_spec(
        fs_dict,
        unit_name=args.unit,
        param_path=args.param,
        min_value=args.min,
        max_value=args.max,
        target_metric=args.target_metric,
        target_value=args.target_value,
        target_tol=args.target_tol,
        max_evals=args.max_evals,
        max_iter=args.max_iter,
        tol=args.tol,
    )
    _write_json(res, args.output)
    _CLI_CTX["exit_code"] = 0 if res.get("converged") else 2
    status = "Success!" if res["converged"] else "WARNING: Design spec did not converge."
    ach = res["achieved_value"]
    ach_str = f"{ach:.4g}" if ach is not None else "N/A"
    return (
        f"{status} {args.unit}.{args.param}={res['optimal_value']:.4g} "
        f"({args.target_metric}={ach_str}, evals={res['evaluations']}). Output: {args.output or 'stdout'}"
    )


def _cmd_sweep(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    values = _parse_float_list(args.values) if args.values else None
    ds_cfg = _load_json_arg(args.design_spec_json) if args.design_spec_json else None
    if ds_cfg is not None and not isinstance(ds_cfg, dict):
        raise ValueError("--design-spec-json must be a JSON object.")

    res = run_sensitivity_sweep(
        fs_dict,
        unit_name=args.unit,
        param_path=args.param,
        values=values,
        min_value=args.min,
        max_value=args.max,
        n_points=args.n_points,
        objective_metric=args.objective_metric,
        objective_sense=args.objective_sense,
        design_spec=ds_cfg,
        max_iter=args.max_iter,
        tol=args.tol,
    )
    _write_json(res, args.output)
    opt = res.get("optimum")
    _CLI_CTX["exit_code"] = 0 if res.get("n_converged", 0) > 0 else 2
    if opt is not None:
        return (
            f"Success! Swept {res['n_points']} point(s) ({res['n_converged']} converged); "
            f"optimum {args.unit}.{args.param}={opt['param_value']:.4g} "
            f"({args.objective_metric}={opt['objective_value']:.4g}). Output: {args.output or 'stdout'}"
        )
    return (
        f"WARNING: Sweep completed {res['n_points']} point(s) with 0 eligible converged points. "
        f"Output: {args.output or 'stdout'}"
    )


def _cmd_export_canvas(args: argparse.Namespace) -> str:
    if not args.output:
        raise ValueError("--output <file.canvas> is required for export-canvas.")
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    res = None
    rc = 0
    if not args.no_run:
        fs, res, sim_payload, rc = execute_simulate(
            fs_dict,
            max_iter=args.max_iter,
            tol=args.tol,
            auto_retry=True,
            interface="cli",
            record_run=not getattr(args, "no_run_record", False),
            run_dir=getattr(args, "run_dir", None),
            flowsheet_path=getattr(args, "flowsheet", None),
            preset=getattr(args, "preset", None),
        )
    out_path = export_obsidian_canvas(
        args.output,
        fs_dict,
        res,
        include_summary_card=not args.no_summary,
        include_stream_table_card=args.include_stream_table,
        include_pfd_group=not args.no_group,
    )
    canvas_obj = json.loads(out_path.read_text(encoding="utf-8"))
    n_nodes = len(canvas_obj.get("nodes", []))
    n_edges = len(canvas_obj.get("edges", []))
    _CLI_CTX["exit_code"] = rc
    _CLI_CTX["last_payload"] = {
        "output": str(out_path),
        "nodes": n_nodes,
        "edges": n_edges,
        "converged": None if res is None else bool(res.converged),
    }
    if res is None:
        return (
            f"Success! Exported topology Obsidian Canvas ({n_nodes} nodes, {n_edges} edges). "
            f"Output: {out_path}"
        )
    status = "Success!" if res.converged else "WARNING: Flowsheet did not fully converge;"
    return (
        f"{status} Exported Obsidian Canvas ({n_nodes} nodes, {n_edges} edges, "
        f"converged={res.converged}). Output: {out_path}"
    )


def _cmd_tui(args: argparse.Namespace) -> str:
    explicit_source = any(
        (
            getattr(args, "preset", None),
            getattr(args, "flowsheet", None),
            getattr(args, "run_id", None),
            bool(getattr(args, "new", False)),
        )
    )
    save_target = args.output or getattr(args, "flowsheet", None)

    if getattr(args, "new", False):
        systems = list_systems()
        default_sys = args.system or (systems[0].id if systems else "TOY_AMINE_A_CO2")
        fs_dict: dict[str, Any] = make_blank_flowsheet(
            name=args.name or "Custom TUI Flowsheet",
            chemical_system_id=default_sys,
            property_package=args.thermo or "kent_eisenberg",
        )
    elif getattr(args, "run_id", None):
        fs_dict, st_doc = load_run_flowsheet(args.run_id, run_dir=getattr(args, "run_dir", None))
        if not save_target and st_doc.get("flowsheet_path"):
            save_target = st_doc["flowsheet_path"]
    elif explicit_source:
        fs_dict = _load_and_prepare_flowsheet_dict(args)
    else:
        if args.static:
            raise ValueError("Specify --preset, --flowsheet, --run-id, or --new when using --static.")
        fs_dict = make_blank_flowsheet()

    if args.static:
        import shutil

        width = args.width if args.width > 0 else shutil.get_terminal_size((100, 30)).columns
        use_color = (not args.no_color) and (args.output is None) and sys.stdout.isatty()
        rendered = render_topology_text(fs_dict, width=width, color=use_color)
        if args.output:
            out_file = Path(args.output)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(rendered + "\n", encoding="utf-8")
            return f"Success! Saved topology view to {out_file}"
        return rendered

    run_topology_tui(
        fs_dict,
        save_path=save_target,
        prefer_textual=not getattr(args, "curses", False),
        show_launcher=not explicit_source,
        run_dir=getattr(args, "run_dir", None),
        require_tty=True,
    )
    return ""


def _cmd_parametric(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)

    if args.write_template:
        tpl = generate_parametric_csv_template(fs_dict)
        out_p = Path(args.write_template)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(tpl, encoding="utf-8")
        return f"Wrote parametric CSV template to: {out_p}"

    if args.spec:
        spec = _load_json_arg(args.spec)
        if not isinstance(spec, dict):
            raise ValueError("--spec must be a JSON object.")
        cases_csv = (
            _read_text_file(args.cases_csv)
            if args.cases_csv
            else spec.get("cases_csv")
        )
        cases = spec.get("cases")
        variables = spec.get("variables")
        mode = str(spec.get("mode", args.mode))
        n_samples = spec.get("n_samples", args.n_samples)
        constraints = spec.get("constraints")
        custom_metrics = spec.get("custom_metrics")
        objective = spec.get("objective")
        design_spec = spec.get("design_spec")
    else:
        cases_csv = _read_text_file(args.cases_csv) if args.cases_csv else None
        cases = None
        variables = []
        for raw_v in args.var or []:
            parts = raw_v.split(":")
            if len(parts) not in (4, 5):
                raise ValueError(
                    f"--var must be 'Unit:param:min:max[:n_points]', got '{raw_v}'."
                )
            variables.append(
                {
                    "unit_name": parts[0].strip(),
                    "param_path": parts[1].strip(),
                    "min_value": float(parts[2]),
                    "max_value": float(parts[3]),
                    "n_points": int(parts[4]) if len(parts) == 5 else 4,
                }
            )
        constraints = [parse_constraint_expr(c) for c in (args.constraint or [])]
        custom_metrics = {}
        for item in args.custom_metric or []:
            if "=" not in item:
                raise ValueError(f"--custom-metric must be 'name=expr', got '{item}'.")
            cname, cexpr = item.split("=", 1)
            custom_metrics[cname.strip()] = cexpr.strip()
        objective = None
        if args.objective:
            if ":" in args.objective:
                m_str, s_str = args.objective.rsplit(":", 1)
                if s_str.strip().lower() in ("min", "max"):
                    objective = {"metric": m_str.strip(), "sense": s_str.strip().lower()}
            if objective is None:
                objective = {"metric": args.objective.strip(), "sense": "min"}
        design_spec = None
        if args.hold_capture is not None:
            design_spec = {
                "unit_name": args.ds_unit,
                "param_path": args.ds_param,
                "min_value": float(args.ds_min) if args.ds_min is not None else None,
                "max_value": float(args.ds_max) if args.ds_max is not None else None,
                "target_metric": "co2_capture_rate_pct",
                "target_value": float(args.hold_capture),
            }
        mode = args.mode
        n_samples = args.n_samples

    res = run_parametric_study(
        fs_dict,
        cases_csv=cases_csv,
        cases=cases,
        variables=variables or None,
        mode=mode,
        n_samples=n_samples,
        constraints=constraints or None,
        custom_metrics=custom_metrics or None,
        objective=objective,
        design_spec=design_spec,
        max_iter=int(args.max_iter),
        tol=float(args.tol),
    )
    slim_payload = {k: v for k, v in res.items() if k not in ("results_csv", "report_md")}
    _write_json(slim_payload, args.output)

    bundle_note = ""
    if args.bundle_dir:
        b_info = export_parametric_bundle(res, args.bundle_dir, title=args.bundle_title)
        bundle_note = f" | Bundle ({len(b_info['files'])} files): {b_info['output_dir']}"

    best = res.get("best_case")
    best_txt = (
        f"best={best['case_id']} (obj={best['objective_value']:.4g})"
        if (best and best.get("objective_value") is not None)
        else (f"best={best['case_id']}" if best else "best=None")
    )
    return (
        f"Parametric study done: {res['n_feasible']} feasible / {res['n_converged']} converged "
        f"/ {res['n_total']} total ({best_txt}). Output: {args.output}{bundle_note}"
    )


def _cmd_pareto(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    if args.spec:
        spec = _load_json_arg(args.spec)
        if not isinstance(spec, dict):
            raise ValueError("--spec must be a JSON object.")
        variables = list(spec.get("variables") or [])
        objectives = list(spec.get("objectives") or [])
        custom_metrics = spec.get("custom_metrics")
        targets = spec.get("targets")
        design_spec = spec.get("design_spec")
        sampling = str(spec.get("sampling", args.sampling))
        n_samples = spec.get("n_samples", args.n_samples)
    else:
        variables = []
        for raw_v in args.var or []:
            parts = raw_v.split(":")
            if len(parts) not in (4, 5):
                raise ValueError(
                    f"--var must be 'Unit:param:min:max[:n_points]', got '{raw_v}'."
                )
            v_item: dict[str, Any] = {
                "unit_name": parts[0].strip(),
                "param_path": parts[1].strip(),
                "min_value": float(parts[2]),
                "max_value": float(parts[3]),
                "n_points": int(parts[4]) if len(parts) == 5 else 4,
            }
            variables.append(v_item)
        objectives = []
        for raw_o in args.objective or []:
            if ":" in raw_o:
                m_str, s_str = raw_o.rsplit(":", 1)
                if s_str.strip().lower() in ("min", "max"):
                    objectives.append({"metric": m_str.strip(), "sense": s_str.strip().lower()})
                    continue
            objectives.append({"metric": raw_o.strip(), "sense": "min"})
        custom_metrics = {}
        for item in args.custom_metric or []:
            if "=" not in item:
                raise ValueError(f"--custom-metric must be 'name=expr', got '{item}'.")
            cname, cexpr = item.split("=", 1)
            custom_metrics[cname.strip()] = cexpr.strip()
        targets = []
        if args.min_capture is not None:
            targets.append(
                {
                    "metric": "co2_capture_rate_pct",
                    "op": ">=",
                    "value": float(args.min_capture),
                }
            )
        design_spec = None
        if args.hold_capture is not None:
            design_spec = {
                "unit_name": args.ds_unit,
                "param_path": args.ds_param,
                "min_value": float(args.ds_min) if args.ds_min is not None else None,
                "max_value": float(args.ds_max) if args.ds_max is not None else None,
                "target_metric": "co2_capture_rate_pct",
                "target_value": float(args.hold_capture),
            }
        sampling = args.sampling
        n_samples = args.n_samples

    res = run_pareto_optimization(
        fs_dict,
        variables=variables,
        objectives=objectives,
        custom_metrics=custom_metrics or None,
        targets=targets or None,
        design_spec=design_spec,
        sampling=sampling,
        n_samples=n_samples,
        max_iter=int(args.max_iter),
        tol=float(args.tol),
        n_workers=int(getattr(args, "workers", 1)),
        batch_size=getattr(args, "batch_size", None),
    )
    _write_json(res, args.output)
    knee = res.get("knee_point")
    knee_txt = f"knee={knee['objectives']}" if knee else "knee=None"
    return (
        f"Pareto done: {res['n_pareto']} non-dominated / {res['n_feasible']} feasible "
        f"(total={res['n_total']}), {knee_txt}. Output: {args.output}"
    )


def _cmd_bayes_opt(args: argparse.Namespace) -> str:
    from chemsim.flowsheet.bayesian import run_bayesian_optimization

    fs_dict = _load_and_prepare_flowsheet_dict(args)
    variables: list[dict[str, Any]] = []
    for raw in args.var:
        parts = raw.split(":")
        if len(parts) < 4:
            raise ValueError(f"--var must be 'Unit:param:min:max', got '{raw}'.")
        variables.append(
            {
                "unit_name": parts[0].strip(),
                "param_path": parts[1].strip(),
                "min_value": float(parts[2]),
                "max_value": float(parts[3]),
            }
        )
    if not variables:
        raise ValueError("Provide at least one --var 'Unit:param:min:max' for bayes-opt.")

    custom_metrics: dict[str, str] = {}
    for item in args.custom_metric:
        if "=" not in item:
            raise ValueError(f"--custom-metric must be 'name=expr', got '{item}'.")
        cname, cexpr = item.split("=", 1)
        custom_metrics[cname.strip()] = cexpr.strip()

    design_spec = None
    if args.design_spec_json:
        design_spec = _load_json_arg(args.design_spec_json)
    elif args.hold_capture is not None:
        design_spec = {
            "unit_name": args.ds_unit,
            "param_path": args.ds_param,
            "min_value": float(args.ds_min) if args.ds_min is not None else None,
            "max_value": float(args.ds_max) if args.ds_max is not None else None,
            "target_metric": "co2_capture_rate_pct",
            "target_value": float(args.hold_capture),
        }

    res = run_bayesian_optimization(
        fs_dict,
        variables=variables,
        objective_metric=str(args.objective),
        objective_sense=str(args.sense),
        constraints=list(args.constraint or []),
        custom_metrics=custom_metrics or None,
        design_spec=design_spec,
        n_init=args.n_init,
        n_iter=int(args.n_iter),
        seed=int(args.seed),
        max_iter=int(args.max_iter),
        tol=float(args.tol),
        acceleration=str(args.acceleration),
        n_workers=int(args.workers),
        batch_size=args.batch_size,
    )
    _write_json(res, args.output)
    return f"{res['message']} Output: {args.output}"


def _cmd_objectives(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    if args.spec:
        spec = _load_json_arg(args.spec)
        if not isinstance(spec, dict):
            raise OperationValidationError("invalid_type", "--spec must be a JSON object.")
    else:
        ds_var = f"{args.unit or 'Stripper'}:{args.param or 'reboiler_duty'}"
        opt_var = f"{args.unit or 'LeanRichHX'}:{args.param or 'dT_min'}"
        opt_obj = f"{args.objective_metric}:{args.objective_sense}"
        spec = parse_and_validate_objectives_input(
            fs_dict,
            mode=args.mode,
            target_capture=args.target_capture,
            max_srd=args.max_srd,
            custom_metrics_raw=list(args.custom_metric or []),
            ds_var=ds_var,
            ds_metric=getattr(args, "target_metric", None) or "co2_capture_rate_pct",
            ds_target=getattr(args, "target_value", None),
            ds_min=float(args.min) if args.min is not None else None,
            ds_max=float(args.max) if args.max is not None else None,
            opt_var=opt_var,
            opt_objective=opt_obj,
            opt_min=float(args.min) if args.min is not None else None,
            opt_max=float(args.max) if args.max is not None else None,
            bo_vars=getattr(args, "bo_vars", "") or "",
            bo_objectives=getattr(args, "bo_objectives", "") or "",
            bo_constraints=getattr(args, "bo_constraints", "") or "",
            bo_hold_capture=bool(getattr(args, "bo_hold_capture", False)),
            bo_iter=getattr(args, "bo_iter", 8),
            bo_workers=getattr(args, "bo_workers", 1),
        )

    res, rc = execute_objectives(
        fs_dict,
        spec,
        max_iter=args.max_iter,
        tol=args.tol,
        interface="cli",
        record_run=not getattr(args, "no_run_record", False),
        run_dir=getattr(args, "run_dir", None),
        flowsheet_path=getattr(args, "flowsheet", None),
        preset=getattr(args, "preset", None),
    )
    _write_json(res, args.output)
    _CLI_CTX["exit_code"] = rc
    ev = res["evaluation"]
    status = "Success! ALL PASS" if res["all_passed"] else "Completed (some targets not met)"
    return (
        f"{status} [{res['mode']}] ({ev['n_passed']}/{ev['n_targets']} targets passed, "
        f"converged={res['converged']}). Output: {args.output or 'stdout'}"
    )


def _cmd_export_d2(args: argparse.Namespace) -> str:
    fs_dict = _load_and_prepare_flowsheet_dict(args)
    res = None
    if not args.no_run:
        fs = flowsheet_from_dict(fs_dict)
        res = FlowsheetSolver(fs, max_iter=args.max_iter, tol=args.tol).solve()
        if not res.converged:
            fs = flowsheet_from_dict(fs_dict)
            res = FlowsheetSolver(fs, max_iter=max(args.max_iter * 2, 100), tol=args.tol).solve()

    render_fmt = None if args.render == "auto" else (None if args.render == "none" else args.render)
    out_info = export_d2(
        args.output,
        fs_dict,
        res,
        direction=args.direction,
        include_summary=not args.no_summary,
        include_stream_details=not args.no_stream_details,
        render_format=render_fmt,
        layout=args.layout,
        theme=args.theme,
        sketch=args.sketch,
    )
    if out_info["rendered"]:
        return (
            f"Success! Exported D2 ({out_info['d2_path']}) and rendered image: "
            f"{out_info['rendered_path']}"
        )
    return f"Success! Exported D2 diagram source to {out_info['d2_path']}"


def _cmd_vle(args: argparse.Namespace) -> str:
    system = get_system(args.system)
    pkg = create_property_package(system, model=args.thermo)
    wt = args.wt_frac if args.wt_frac is not None else system.default_solvent_wt_frac
    temps = _parse_float_list(args.temps)
    loadings = (
        _parse_float_list(args.loadings)
        if args.loadings
        else [round(float(x), 3) for x in np.linspace(0.02, 0.62, 21)]
    )

    base_flows: dict[str, float] = {c: 0.0 for c in system.components}
    base_flows["H2O"] = (1.0 - wt) / COMPONENT_DATABANK["H2O"].mw

    if system.amines:
        per_amine_mass = wt / len(system.amines)
        n_active_tot = 0.0
        for a in system.amines:
            n_a = per_amine_mass / COMPONENT_DATABANK[a.component_name].mw
            base_flows[a.component_name] = n_a
            n_active_tot += n_a
        active_label = " + ".join(a.component_name for a in system.amines)
    elif system.strong_electrolytes:
        el = system.strong_electrolytes[0]
        n_el = wt / COMPONENT_DATABANK[el].mw
        base_flows[el] = n_el
        n_active_tot = n_el
        active_label = el
    else:
        n_active_tot = 1.0
        active_label = "H2O"

    def make_flows(alpha: float) -> dict[str, float]:
        f = dict(base_flows)
        f["CO2"] = max(0.0, alpha) * n_active_tot
        if "H2S" in system.acid_gases and args.h2s_loading > 0.0:
            f["H2S"] = max(0.0, args.h2s_loading) * n_active_tot
        return f

    isotherms = []
    for t_c in temps:
        T_k = C_to_K(t_c)
        pts = []
        for alpha in loadings:
            flows = make_flows(alpha)
            spec = pkg.speciate(T_k, flows)
            peq = pkg.equilibrium_partial_pressures(T_k, flows, spec=spec)
            pts.append(
                {
                    "alpha": float(alpha),
                    "P_CO2_kPa": float(peq.get("CO2", 0.0) * 1.0e-3),
                    "P_H2S_kPa": float(peq.get("H2S", 0.0) * 1.0e-3),
                    "P_H2O_kPa": float(peq.get("H2O", 0.0) * 1.0e-3),
                    "pH": float(spec.pH),
                }
            )
        isotherms.append({"T_C": float(t_c), "points": pts})

    spec_T_k = C_to_K(args.spec_temp)
    speciation_curve = []
    for alpha in loadings:
        flows = make_flows(alpha)
        spec = pkg.speciate(spec_T_k, flows)
        entry: dict[str, Any] = {
            "alpha": float(alpha),
            "pH": float(spec.pH),
            "ionic_strength": float(spec.ionic_strength),
            "concentrations": {k: float(v) for k, v in spec.concentrations.items()},
        }
        if spec.activity_coefficients:
            entry["activity_coefficients"] = {
                k: float(v) for k, v in spec.activity_coefficients.items()
            }
        speciation_curve.append(entry)

    payload = {
        "system_id": system.id,
        "system_name": system.name,
        "property_package": args.thermo,
        "wt_frac": float(wt),
        "solvent_label": active_label,
        "speciation_temp_C": float(args.spec_temp),
        "isotherms": isotherms,
        "speciation_curve": speciation_curve,
    }
    _write_json(payload, args.output)
    return (
        f"Success! Computed {len(isotherms)} VLE isotherm(s) and speciation "
        f"for {system.id}. Output: {args.output}"
    )


def _export_fit_report(args: argparse.Namespace, result: dict[str, Any], **raw_csv) -> str:
    if not args.report_dir:
        return ""
    bundle = export_fitting_bundle(
        result, args.report_dir, raw_csv_map={name: text for name, text in raw_csv.items() if text}
    )
    result["report_bundle"] = {key: bundle[key] for key in ("output_dir", "files")}
    return f" Report bundle: {bundle['output_dir']}"


def _cmd_compare_vle(args: argparse.Namespace) -> str:
    from chemsim.fitting import compare_vle_models, export_model_comparison_bundle

    sample = _get_sample(args.sample) if args.sample else {}
    amine_name = args.amine or sample.get("amine_name")
    mw = args.mw if args.mw is not None else sample.get("mw_g_mol")
    if not amine_name or mw is None:
        raise ValueError("--amine and --mw are required unless provided by --sample.")
    csv_text = _read_text_file(args.csv) if args.csv else sample.get("csv_text")
    if not csv_text:
        raise ValueError("Provide --csv or a --sample containing VLE csv_text.")
    wt_frac = args.wt_frac if args.wt_frac is not None else sample.get("default_wt_frac", 0.30)
    result = compare_vle_models(
        amine_name, mw, csv_text=csv_text, default_wt_frac=wt_frac,
        include_enrtl=not args.no_enrtl, include_non_carbamate=not args.carbamate_only,
        criterion=args.criterion,
    )
    if args.report_dir:
        result["report_bundle"] = export_model_comparison_bundle(result, args.report_dir, raw_csv=csv_text)
    _write_json(result, args.output)
    if result["best_model_id"] is None:
        raise ValueError(f"No VLE model converged. See {args.output} for diagnostics.")
    return f"Best model by {result['criterion']}: {result['best_model_id']}. Output: {args.output}"


def _cmd_fit_vle(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    amine_name = args.amine or sample.get("amine_name")
    mw_g_mol = args.mw if args.mw is not None else sample.get("mw_g_mol")
    if not amine_name or mw_g_mol is None:
        raise ValueError("--amine and --mw are required unless provided by --sample.")

    if args.forms_carbamate is not None:
        forms_carb = bool(args.forms_carbamate)
    elif "forms_carbamate" in sample:
        forms_carb = bool(sample["forms_carbamate"])
    else:
        forms_carb = True

    wt_frac = (
        args.wt_frac
        if args.wt_frac is not None
        else float(sample.get("default_wt_frac", 0.30))
    )
    csv_text = _read_text_file(args.csv) if args.csv else sample.get("csv_text")
    if not csv_text:
        raise ValueError("Provide --csv or a --sample containing csv_text.")

    dens_vals = (
        tuple(_parse_float_list(args.density_params, min_len=2)[:2])
        if args.density_params
        else (1000.0, -0.75)
    )
    fixed_kp = (
        _pad_4_coeffs(_parse_float_list(args.fixed_protonation, min_len=2))
        if args.fixed_protonation
        else None
    )

    res = fit_vle_kent_eisenberg(
        amine_name=str(amine_name),
        mw_g_mol=float(mw_g_mol),
        forms_carbamate=forms_carb,
        csv_text=csv_text,
        default_wt_frac=wt_frac,
        density_params=(float(dens_vals[0]), float(dens_vals[1])),
        fixed_protonation_lnK=fixed_kp,
    )

    quality_warnings = list(res.get("warnings", []))
    aard = float(res["metrics"]["aard_pct"])
    r2_log = float(res["metrics"]["r2_log"])
    if aard > 10.0:
        quality_warnings.append(
            f"High VLE AARD ({aard:.2f}% > 10%). Verify --forms-carbamate vs --no-carbamate, "
            "CSV pressure/temperature units, or check for outlier data points."
        )
    if r2_log < 0.95:
        quality_warnings.append(
            f"Low log-pressure R2 ({r2_log:.4f} < 0.95). Check data consistency across temperatures."
        )
    res["quality_warnings"] = quality_warnings

    report = _export_fit_report(args, res, vle=csv_text)
    _write_json(res, args.output)
    return (
        f"Success! Fitted VLE for {amine_name} "
        f"(AARD={aard:.2f}%, R2_log={r2_log:.4f}, warnings={len(quality_warnings)}). "
        f"Output: {args.output}{report}"
    )


def _cmd_fit_enrtl(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    amine_name = args.amine or sample.get("amine_name")
    mw_g_mol = args.mw if args.mw is not None else sample.get("mw_g_mol")
    if not amine_name or mw_g_mol is None:
        raise ValueError("--amine and --mw are required unless provided by --sample.")

    if args.forms_carbamate is not None:
        forms_carb = bool(args.forms_carbamate)
    elif "forms_carbamate" in sample:
        forms_carb = bool(sample["forms_carbamate"])
    else:
        forms_carb = True

    wt_frac = (
        args.wt_frac
        if args.wt_frac is not None
        else float(sample.get("default_wt_frac", 0.30))
    )
    csv_text = _read_text_file(args.csv) if args.csv else sample.get("csv_text")
    if not csv_text:
        raise ValueError("Provide --csv or a --sample containing csv_text.")

    dens_vals = (
        tuple(_parse_float_list(args.density_params, min_len=2)[:2])
        if args.density_params
        else (1000.0, -0.75)
    )
    true_kp = (
        _pad_4_coeffs(_parse_float_list(args.true_protonation, min_len=2))
        if args.true_protonation
        else None
    )

    res = fit_vle_enrtl(
        amine_name=str(amine_name),
        mw_g_mol=float(mw_g_mol),
        forms_carbamate=forms_carb,
        csv_text=csv_text,
        default_wt_frac=wt_frac,
        density_params=(float(dens_vals[0]), float(dens_vals[1])),
        true_protonation_lnK=true_kp,
    )

    quality_warnings = []
    aard = float(res["metrics"]["aard_pct"])
    r2_log = float(res["metrics"]["r2_log"])
    if aard > 10.0:
        quality_warnings.append(
            f"High e-NRTL VLE AARD ({aard:.2f}% > 10%). Check --forms-carbamate, units, or outliers."
        )
    if r2_log < 0.95:
        quality_warnings.append(
            f"Low e-NRTL log-pressure R2 ({r2_log:.4f} < 0.95)."
        )
    res["quality_warnings"] = quality_warnings

    report = _export_fit_report(args, res, vle=csv_text)
    _write_json(res, args.output)
    return (
        f"Success! Fitted e-NRTL VLE for {amine_name} "
        f"(AARD={aard:.2f}%, R2_log={r2_log:.4f}, pKa_25C={res['pKa_25C']:.2f}). "
        f"Output: {args.output}{report}"
    )


def _cmd_fit_heat(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    vle_data = json.loads(_read_text_file(args.vle_json)) if args.vle_json else {}

    amine_name = args.amine or sample.get("amine_name") or vle_data.get("amine_name")
    mw_g_mol = (
        args.mw
        if args.mw is not None
        else (sample.get("mw_g_mol") if sample.get("mw_g_mol") is not None else vle_data.get("mw_g_mol"))
    )
    if not amine_name or mw_g_mol is None:
        raise ValueError("--amine and --mw are required unless provided by --sample or --vle-json.")

    if args.forms_carbamate is not None:
        forms_carb = bool(args.forms_carbamate)
    elif "forms_carbamate" in sample:
        forms_carb = bool(sample["forms_carbamate"])
    elif "forms_carbamate" in vle_data:
        forms_carb = bool(vle_data["forms_carbamate"])
    else:
        forms_carb = True

    kp_tuple = None
    if args.protonation_coeffs:
        kp_tuple = _pad_4_coeffs(_parse_float_list(args.protonation_coeffs, min_len=2))
    elif vle_data.get("protonation_lnK_coeffs"):
        kp_tuple = _pad_4_coeffs(vle_data["protonation_lnK_coeffs"])

    kc_tuple = None
    if args.carbamate_coeffs:
        kc_tuple = _pad_4_coeffs(_parse_float_list(args.carbamate_coeffs, min_len=2))
    elif vle_data.get("carbamate_lnK_coeffs"):
        kc_tuple = _pad_4_coeffs(vle_data["carbamate_lnK_coeffs"])

    system_id = args.system or sample.get("system_id")
    csv_text = _read_text_file(args.csv) if args.csv else sample.get("csv_text")
    if not csv_text:
        raise ValueError("Provide --csv or a --sample containing csv_text.")

    res = fit_absorption_heat(
        amine_name=str(amine_name),
        mw_g_mol=float(mw_g_mol),
        forms_carbamate=forms_carb,
        protonation_lnK_coeffs=kp_tuple,
        carbamate_lnK_coeffs=kc_tuple,
        system_id=system_id,
        csv_text=csv_text,
        default_wt_frac=args.wt_frac,
        exothermic_positive=args.exothermic_positive,
    )

    quality_warnings: list[str] = []
    rmse = float(res["metrics"]["rmse_kJ_mol"])
    aard = float(res["metrics"]["aard_pct"])
    if rmse > 10.0 or aard > 15.0:
        quality_warnings.append(
            f"Absorption heat residuals are high (RMSE={rmse:.2f} kJ/mol, AARD={aard:.2f}%). "
            "Verify enthalpy sign convention and equilibrium constants."
        )
    res["quality_warnings"] = quality_warnings

    report = _export_fit_report(args, res, heat=csv_text)
    _write_json(res, args.output)
    return (
        f"Success! Fitted absorption heat for {amine_name} "
        f"(RMSE={rmse:.2f} kJ/mol). Output: {args.output}{report}"
    )


def _cmd_fit_pure(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    name = args.name or sample.get("amine_name")
    mw_g_mol = args.mw if args.mw is not None else sample.get("mw_g_mol")
    formula = args.formula if args.formula is not None else sample.get("formula", "")
    if not name or mw_g_mol is None:
        raise ValueError("--name and --mw are required unless provided by --sample.")

    psat_csv = _read_text_file(args.psat_csv) if args.psat_csv else sample.get("psat_csv")
    density_csv = _read_text_file(args.density_csv) if args.density_csv else sample.get("density_csv")
    cp_csv = _read_text_file(args.cp_csv) if args.cp_csv else sample.get("cp_csv")
    if not any(bool(x and x.strip()) for x in (psat_csv, density_csv, cp_csv)):
        raise ValueError("Provide --sample or at least one of --psat-csv, --density-csv, --cp-csv.")

    res = fit_pure_component_bundle(
        name=str(name),
        mw_g_mol=float(mw_g_mol),
        formula=str(formula),
        psat_csv=psat_csv,
        density_csv=density_csv,
        cp_csv=cp_csv,
    )

    quality_warnings: list[str] = []
    if "psat" in res and float(res["psat"]["metrics"]["aard_pct"]) > 10.0:
        quality_warnings.append(
            f"Psat AARD is high ({res['psat']['metrics']['aard_pct']:.2f}% > 10%). Check pressure units."
        )
    if "density" in res and float(res["density"]["metrics"]["rmse_kg_m3"]) > 20.0:
        quality_warnings.append(
            f"Liquid density RMSE is high ({res['density']['metrics']['rmse_kg_m3']:.2f} kg/m3 > 20)."
        )
    res["quality_warnings"] = quality_warnings

    report = _export_fit_report(args, res, psat=psat_csv, density=density_csv, cp=cp_csv)
    _write_json(res, args.output)
    return f"Success! Fitted pure properties for {name}. Output: {args.output}{report}"


def _cmd_fit_dft(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    csv_text = _read_text_file(args.csv) if args.csv else sample.get("csv_text")

    res = convert_dft_or_pka(
        T_C=args.temp,
        pKa=args.pka,
        dG_kJ_mol=args.dg,
        dH_kJ_mol=args.dh,
        reaction_direction=args.direction,
        basis=args.basis,
        solvent_stoich_delta=args.solvent_stoich_delta,
        csv_text=csv_text,
    )

    quality_warnings: list[str] = []
    if res["mode"] == "table" and float(res["r2"]) < 0.95:
        quality_warnings.append(
            f"Linear van 't Hoff R2 is low ({res['r2']:.4f} < 0.95). Check basis/direction or outliers."
        )
    res["quality_warnings"] = quality_warnings

    _write_json(res, args.output)
    return (
        f"Success! Converted DFT/pKa ({res['mode']}, pKa_25C={res['pKa_25C']:.3f}). "
        f"Output: {args.output}"
    )


def _cmd_fit_column(args: argparse.Namespace) -> str:
    sample = _get_sample(args.sample) if args.sample else {}
    system_id = args.system or sample.get("system_id")
    n_stages = args.n_stages if args.n_stages is not None else int(sample.get("n_stages", 10))
    p_top_bar = args.p_top_bar if args.p_top_bar is not None else float(sample.get("P_top_bar", 1.01))
    p_bot_bar = args.p_bot_bar if args.p_bot_bar is not None else float(sample.get("P_bot_bar", 1.05))
    target_capture = (
        args.target_capture
        if args.target_capture is not None
        else sample.get("target_capture_pct")
    )
    profile_csv = _read_text_file(args.profile_csv) if args.profile_csv else sample.get("csv_text")
    flue_gas = _load_json_arg(args.flue_gas) if args.flue_gas else None
    lean_solvent = _load_json_arg(args.lean_solvent) if args.lean_solvent else None

    res = fit_column_murphree_efficiency(
        system_id=system_id,
        n_stages=n_stages,
        P_top_bar=p_top_bar,
        P_bot_bar=p_bot_bar,
        flue_gas=flue_gas,
        lean_solvent=lean_solvent,
        target_capture_pct=target_capture,
        stage_profile_csv=profile_csv,
        fit_h2o_eff=bool(args.fit_h2o),
    )

    e_co2 = float(res["murphree_eff"]["CO2"])
    quality_warnings: list[str] = []
    cap_err = res.get("capture_err_pct")
    if cap_err is not None and abs(float(cap_err)) > 2.0:
        quality_warnings.append(
            f"Capture rate mismatch is {float(cap_err):+.2f}%. Consider adjusting n_stages or L/G."
        )
    rmse_t = res.get("rmse_T_C")
    if rmse_t is not None and float(rmse_t) > 5.0:
        quality_warnings.append(
            f"Stage temperature profile RMSE is {float(rmse_t):.2f} C (> 5 C)."
        )
    if e_co2 <= 0.055 or e_co2 >= 0.995:
        quality_warnings.append(
            f"Fitted CO2 Murphree efficiency hit bound (E_MV={e_co2:.3f} in [0.05, 1.0]). "
            "Adjust column n_stages or solvent flowrate."
        )
    res["quality_warnings"] = quality_warnings

    report = _export_fit_report(args, res, profile=profile_csv)
    _write_json(res, args.output)
    return (
        f"Success! Fitted E_MV(CO2)={e_co2:.3f} "
        f"(capture={res['predicted_capture_pct']:.2f}%). Output: {args.output}{report}"
    )


def _cmd_register_system(args: argparse.Namespace) -> str:
    vle_data = json.loads(_read_text_file(args.vle_json)) if args.vle_json else {}
    heat_data = json.loads(_read_text_file(args.heat_json)) if args.heat_json else {}
    pure_data = json.loads(_read_text_file(args.pure_json)) if args.pure_json else {}
    pure_comp = pure_data.get("component", {})

    amine_name = (
        args.amine
        or vle_data.get("amine_name")
        or pure_data.get("name")
        or pure_comp.get("name")
    )
    mw_g_mol = (
        args.mw
        if args.mw is not None
        else (
            vle_data.get("mw_g_mol")
            if vle_data.get("mw_g_mol") is not None
            else pure_data.get("mw_g_mol")
        )
    )
    if not amine_name or mw_g_mol is None:
        raise ValueError(
            "--amine and --mw are required unless provided by --vle-json or --pure-json."
        )
    amine_name = str(amine_name).strip()
    sys_id = (args.system_id or f"{amine_name.upper()}_CO2").strip()
    if sys_id in DATAPACK_SYSTEM_IDS:
        raise ValueError(
            f"Cannot overwrite protected datapack system '{sys_id}'. Choose a custom --system-id."
        )

    if args.forms_carbamate is not None:
        forms_carb = bool(args.forms_carbamate)
    elif "forms_carbamate" in vle_data:
        forms_carb = bool(vle_data["forms_carbamate"])
    else:
        forms_carb = True

    if args.protonation_coeffs:
        kp_tuple = _pad_4_coeffs(_parse_float_list(args.protonation_coeffs, min_len=2))
    elif vle_data.get("protonation_lnK_coeffs"):
        kp_tuple = _pad_4_coeffs(vle_data["protonation_lnK_coeffs"])
    elif vle_data.get("enrtl_true_K_coeffs", {}).get("protonation"):
        kp_tuple = _pad_4_coeffs(vle_data["enrtl_true_K_coeffs"]["protonation"])
    else:
        raise ValueError(
            "Provide --protonation-coeffs or --vle-json containing protonation_lnK_coeffs."
        )

    kc_tuple = None
    if forms_carb:
        if args.carbamate_coeffs:
            kc_tuple = _pad_4_coeffs(_parse_float_list(args.carbamate_coeffs, min_len=2))
        elif vle_data.get("carbamate_lnK_coeffs"):
            kc_tuple = _pad_4_coeffs(vle_data["carbamate_lnK_coeffs"])
        elif vle_data.get("enrtl_true_K_coeffs", {}).get("carbamate"):
            kc_tuple = _pad_4_coeffs(vle_data["enrtl_true_K_coeffs"]["carbamate"])
        else:
            raise ValueError(
                "carbamate coefficients are required when forms_carbamate is True "
                "(use --carbamate-coeffs or --vle-json)."
            )

    est_dh_vle_j = (
        float(vle_data["estimated_dh_abs_kJ_mol"]) * 1.0e3
        if vle_data.get("estimated_dh_abs_kJ_mol") is not None
        else None
    )
    if args.dh_carbamate is not None:
        dh_carb = float(args.dh_carbamate)
    elif heat_data.get("dh_abs_carbamate_J_mol") is not None:
        dh_carb = float(heat_data["dh_abs_carbamate_J_mol"])
    elif forms_carb and est_dh_vle_j is not None:
        dh_carb = max(-120000.0, min(-35000.0, est_dh_vle_j))
    else:
        dh_carb = -80000.0 if forms_carb else 0.0

    if args.dh_bicarbonate is not None:
        dh_bicarb = float(args.dh_bicarbonate)
    elif heat_data.get("dh_abs_bicarbonate_J_mol") is not None:
        dh_bicarb = float(heat_data["dh_abs_bicarbonate_J_mol"])
    elif (not forms_carb) and est_dh_vle_j is not None:
        dh_bicarb = max(-90000.0, min(-30000.0, est_dh_vle_j))
    else:
        dh_bicarb = -58000.0

    psat_params = (
        _pad_4_coeffs(pure_comp["psat_params"])
        if pure_comp.get("psat_params")
        else (155.0, -14000.0, -18.5, 0.0)
    )
    dh_vap_ref = float(pure_comp.get("dh_vap_ref", 62000.0))
    dens_raw = pure_comp.get("density_params")
    dens_params = (
        (float(dens_raw[0]), float(dens_raw[1]))
        if dens_raw and len(dens_raw) >= 2
        else (1000.0, -0.75)
    )
    cp_raw = pure_comp.get("cp_liq_coeffs")
    cp_coeffs = (
        (float(cp_raw[0]), float(cp_raw[1]))
        if cp_raw and len(cp_raw) >= 2
        else (200.0, 0.30)
    )

    comp = Component(
        name=amine_name,
        formula=args.formula or str(pure_comp.get("formula") or amine_name),
        mw=float(mw_g_mol) * 1.0e-3,
        role="amine",
        volatile=True,
        cp_ig_coeffs=(15.0, 0.40, -2.2e-4, 5.0e-8),
        cp_liq_coeffs=cp_coeffs,
        dh_vap_ref=dh_vap_ref,
        psat_model="dippr101",
        psat_params=psat_params,
        density_model="linear",
        density_params=dens_params,
        source=args.source,
        notes=args.notes,
        is_custom=True,
    )
    enrtl_data = json.loads(_read_text_file(args.enrtl_json)) if args.enrtl_json else {}
    raw_true_k = enrtl_data.get("enrtl_true_K_coeffs") or vle_data.get("enrtl_true_K_coeffs") or {}
    enrtl_true_k = {
        str(k): _pad_4_coeffs([float(x) for x in vals])
        for k, vals in raw_true_k.items()
        if isinstance(vals, (list, tuple)) and len(vals) >= 2
    }
    enrtl_params = dict(enrtl_data.get("enrtl_params") or vle_data.get("enrtl_params") or {})

    amine_spec = AmineSpec(
        component_name=amine_name,
        protonation_lnK_coeffs=kp_tuple,
        forms_carbamate=forms_carb,
        carbamate_lnK_coeffs=kc_tuple,
        dh_abs_carbamate=dh_carb if forms_carb else 0.0,
        dh_abs_bicarbonate=dh_bicarb,
        enrtl_true_K_coeffs=enrtl_true_k,
        source=args.source,
        notes=args.notes,
    )
    sys_name = args.system_name or f"CO2 / H2O / {amine_name} (+ N2, O2)"
    desc = args.description or (
        f"Custom fitted {'carbamate-forming' if forms_carb else 'bicarbonate-forming'} "
        f"amine system ({amine_name})."
    )
    new_sys = ChemicalSystem(
        id=sys_id,
        name=sys_name,
        description=desc,
        components=["H2O", "CO2", amine_name, "N2", "O2"],
        amines=[amine_spec],
        acid_gases=["CO2"],
        strong_electrolytes=[],
        default_solvent_wt_frac=float(args.wt_frac),
        primary_amine=amine_name,
        equilibria_id=get_default_equilibria_id(),
        enrtl_params=enrtl_params,
        source=args.source,
        notes=args.notes,
        is_custom=True,
    )

    store_data = read_custom_store(get_store_path())
    existed_before = sys_id in (store_data.get("systems") or {})
    if existed_before and not getattr(args, "overwrite", False):
        raise OperationValidationError(
            "already_exists",
            f"Custom system '{sys_id}' already exists. Pass --overwrite to replace it.",
            field_id="system_id",
        )

    comps_to_save = (
        []
        if (amine_name in COMPONENT_DATABANK and not COMPONENT_DATABANK[amine_name].is_custom)
        else [comp]
    )
    saved = save_custom_system(new_sys, components=comps_to_save)
    payload = _serialize_system(saved)
    payload["status"] = "updated" if existed_before else "created"
    payload["store_path"] = str(get_store_path())
    _write_json(payload, args.output)
    return (
        f"Success! Registered custom system '{saved.id}' ({payload['status']}) to {get_store_path()}. "
        f"Output: {args.output or 'stdout'}"
    )


def _cmd_delete_system(args: argparse.Namespace) -> str:
    store_data = read_custom_store(get_store_path())
    existed = args.system_id in (store_data.get("systems") or {})
    if not existed:
        if getattr(args, "if_exists", False):
            status = "not_found"
        else:
            raise KeyError(f"Custom system '{args.system_id}' not found.")
    else:
        delete_custom_system(args.system_id)
        status = "deleted"
    payload = {
        "status": status,
        "system_id": args.system_id,
        "store_path": str(get_store_path()),
    }
    _write_json(payload, args.output)
    return f"Success! System '{args.system_id}' ({status}). Output: {args.output or 'stdout'}"


def _cmd_import_datapack(args: argparse.Namespace) -> str:
    pack = json.loads(_read_text_file(args.file))
    for req_key in ("meta", "components", "systems"):
        if req_key not in pack:
            raise ValueError(f"Invalid datapack: missing required top-level key '{req_key}'.")
    meta = pack["meta"]
    if not isinstance(meta, dict) or "id" not in meta or "name" not in meta:
        raise ValueError("Invalid datapack: 'meta' must contain 'id' and 'name'.")

    if args.persist_local:
        local_target = DATAPACKS_DIR / "local" / f"{meta['id']}.json"
        if local_target.is_file() and not getattr(args, "overwrite", False):
            raise OperationValidationError(
                "already_exists",
                f"Local datapack '{meta['id']}' already exists at {local_target}. Pass --overwrite to replace it.",
                field_id="file",
            )

    summary = load_datapack_dict(
        pack,
        mark_protected=False,
        persist_local=bool(args.persist_local),
    )
    _write_json(summary, args.output)
    return (
        f"Success! Imported datapack '{summary['id']}' "
        f"({len(summary['system_ids'])} system(s)). Output: {args.output or 'stdout'}"
    )


def _cmd_import_solvent(args: argparse.Namespace) -> str:
    spec = json.loads(_read_text_file(args.spec))
    vle_csv = _read_text_file(args.vle) if args.vle else None
    density_csv = _read_text_file(args.density) if args.density else None
    viscosity_csv = _read_text_file(args.viscosity) if args.viscosity else None
    psat_csv = _read_text_file(args.psat) if args.psat else None
    cp_csv = _read_text_file(args.cp) if args.cp else None
    heat_csv = _read_text_file(args.heat) if args.heat else None

    result = execute_import_solvent(
        spec,
        vle_csv=vle_csv,
        density_csv=density_csv,
        viscosity_csv=viscosity_csv,
        psat_csv=psat_csv,
        cp_csv=cp_csv,
        heat_csv=heat_csv,
        fit_enrtl=bool(args.fit_enrtl),
        fit_ion_pair_tau=bool(args.ion_pair_tau),
        dry_run=bool(args.dry_run),
        overwrite=bool(getattr(args, "overwrite", False)),
        interface="cli",
        record_run=not getattr(args, "no_run_record", False),
        run_dir=getattr(args, "run_dir", None),
    )
    report = _export_fit_report(
        args, result, vle=vle_csv, density=density_csv, viscosity=viscosity_csv,
        psat=psat_csv, cp=cp_csv, heat=heat_csv,
    )
    _write_json(result, args.output)
    metrics_parts = []
    for key, m in result["fit_reports"].items():
        if "aard_pct" in m:
            metrics_parts.append(f"{key} AARD={m['aard_pct']:.2f}%")
        elif "rmse_kg_m3" in m:
            metrics_parts.append(f"{key} RMSE={m['rmse_kg_m3']:.2f} kg/m3")
    summary_str = ", ".join(metrics_parts) if metrics_parts else "no CSV fits"
    warn_str = f" | {len(result['warnings'])} warning(s)" if result["warnings"] else ""
    action = "Dry-run validated" if result["dry_run"] else "Imported & registered"
    return (
        f"Success! {action} solvent '{result['system_id']}' ({summary_str}{warn_str}). "
        f"Report: {args.output or 'stdout'}{report}"
    )


def _cmd_tea(args: argparse.Namespace) -> str:
    if args.preset:
        fs_dict = flowsheet_to_dict(get_preset(args.preset))
    else:
        fs_dict = json.loads(_read_text_file(args.flowsheet))

    if args.override:
        _apply_flowsheet_override(fs_dict, _load_json_arg(args.override))
    if args.thermo:
        fs_dict["property_package"] = str(args.thermo)

    fs = flowsheet_from_dict(fs_dict)
    sim = FlowsheetSolver(fs, max_iter=args.max_iter, tol=args.tol).solve()

    assumptions_dict: dict[str, Any] = {}
    if args.assumptions:
        assumptions_dict.update(_load_json_arg(args.assumptions))
    if args.year is not None:
        assumptions_dict["target_year"] = int(args.year)
    if args.steam_price is not None:
        assumptions_dict["steam_price_USD_per_GJ"] = float(args.steam_price)
    if args.elec_price is not None:
        assumptions_dict["electricity_price_USD_per_kWh"] = float(args.elec_price)
    if args.co2_credit is not None:
        assumptions_dict["co2_credit_USD_per_tCO2"] = float(args.co2_credit)
    if args.cost_source:
        assumptions_dict["cost_source"] = str(args.cost_source)
    if args.cost_db:
        assumptions_dict["cost_store_path"] = str(Path(args.cost_db).resolve())

    tea = evaluate_tea(fs, sim, assumptions=EconomicAssumptions.from_dict(assumptions_dict))
    payload = {
        "converged": bool(sim.converged),
        "flowsheet_name": fs.name,
        "simulation_kpis": sim.kpis,
        "tea": tea,
    }
    _write_json(payload, args.output)
    lcoc = tea["kpis"]["co2_capture_cost_USD_per_tCO2"]
    capex_m = tea["kpis"]["total_capex_MUSD"]
    lcoc_txt = f"${lcoc:.2f}/tCO2" if lcoc is not None else "N/A"
    return f"TEA complete: LCOC={lcoc_txt}, CAPEX=${capex_m:.2f}M -> {args.output}"


def _cmd_cost_db(args: argparse.Namespace) -> str:
    db_path = str(Path(args.cost_db).resolve()) if args.cost_db else None
    action = args.action

    if action == "list":
        recs = [r.to_dict() for r in load_cost_records(path=db_path)]
        payload: dict[str, Any] = {"count": len(recs), "records": recs}
        _write_json(payload, args.output)
        return f"Listed {len(recs)} cost record(s) -> {args.output}"

    if action == "add":
        if not args.record:
            raise ValueError("--record (JSON string or path) is required for action 'add'.")
        rec_data = _load_json_arg(args.record)
        rec_id = rec_data.get("id") if isinstance(rec_data, dict) else None
        existing_ids = {r.id for r in load_cost_records(path=db_path)}
        if rec_id and rec_id in existing_ids and not getattr(args, "overwrite", False):
            raise OperationValidationError(
                "already_exists",
                f"Cost record '{rec_id}' already exists. Pass --overwrite to replace it.",
                field_id="record",
            )
        rec = save_cost_record(rec_data, path=db_path)
        _write_json({"record": rec.to_dict(), "status": "updated" if (rec_id in existing_ids) else "created"}, args.output)
        return f"Saved cost record '{rec.id}' ({rec.unit_type}/{rec.basis_metric}) -> {args.output or 'stdout'}"

    if action == "import-csv":
        if not args.csv:
            raise ValueError("--csv is required for action 'import-csv'.")
        recs = import_cost_records_csv(_read_text_file(args.csv), persist=True, path=db_path)
        _write_json({"count": len(recs), "records": [r.to_dict() for r in recs]}, args.output)
        return f"Imported {len(recs)} cost record(s) from CSV -> {args.output or 'stdout'}"

    if action == "delete":
        if not args.record_id:
            raise ValueError("--record-id is required for action 'delete'.")
        ok = delete_cost_record(args.record_id, path=db_path)
        if not ok and not getattr(args, "if_exists", False):
            raise KeyError(f"Cost record '{args.record_id}' not found.")
        _write_json({"deleted": ok, "status": "deleted" if ok else "not_found", "id": args.record_id}, args.output)
        return f"Deleted '{args.record_id}': {ok} -> {args.output or 'stdout'}"

    if action == "fit":
        if not (args.unit_type and args.basis_metric):
            raise ValueError("--unit-type and --basis-metric are required for action 'fit'.")
        if args.csv:
            pts = import_cost_records_csv(_read_text_file(args.csv), persist=False)
            pts = [r for r in pts if r.unit_type == args.unit_type and r.basis_metric == args.basis_metric]
        else:
            pts = [
                r
                for r in load_cost_records(path=db_path)
                if r.unit_type == args.unit_type and r.basis_metric == args.basis_metric
            ]
        res = fit_cost_correlation(
            pts,
            unit_type=args.unit_type,
            basis_metric=args.basis_metric,
            target_year=args.year,
            target_material=args.material or "CS",
            target_cost_basis=args.cost_basis or "purchased",
            record_id=args.record_id,
            persist=bool(args.persist),
            path=db_path,
        )
        _write_json(res, args.output)
        return (
            f"Fitted {args.unit_type}/{args.basis_metric}: n={res['scaling_exponent']:.3f}, "
            f"R2={res['r2']:.4f}, AARD={res['aard_pct']:.2f}% -> {args.output}"
        )

    if action == "extrapolate":
        if not (args.unit_type and args.basis_metric and args.size is not None):
            raise ValueError("--unit-type, --basis-metric, and --size are required for 'extrapolate'.")
        if args.record:
            out = extrapolate_equipment_cost(
                _load_json_arg(args.record),
                target_size=float(args.size),
                target_year=args.year,
                target_material=args.material,
                target_cost_basis=args.cost_basis or "installed",
            )
        else:
            out = extrapolate_from_store(
                unit_type=args.unit_type,
                basis_metric=args.basis_metric,
                target_size=float(args.size),
                target_year=args.year,
                target_material=args.material,
                target_cost_basis=args.cost_basis or "installed",
                path=db_path,
            )
            if out is None:
                raise KeyError(
                    f"No matching stored cost record for ({args.unit_type}, {args.basis_metric})."
                )
        _write_json(out, args.output)
        return (
            f"Extrapolated {args.unit_type} ({args.basis_metric}={args.size}): "
            f"${out['cost_USD']:,.0f} ({out['cost_basis']}) -> {args.output}"
        )

    raise ValueError(f"Unsupported cost-db action: {action}")


def _cmd_pinch(args: argparse.Namespace) -> str:
    if args.preset:
        fs_dict = flowsheet_to_dict(get_preset(args.preset))
    else:
        fs_dict = json.loads(_read_text_file(args.flowsheet))
    if args.override:
        _apply_flowsheet_override(fs_dict, _load_json_arg(args.override))
    if args.thermo:
        fs_dict["property_package"] = str(args.thermo)
    fs = flowsheet_from_dict(fs_dict)
    sim = FlowsheetSolver(fs, max_iter=args.max_iter, tol=args.tol).solve()
    pinch = run_pinch_analysis(
        fs,
        sim_result=sim,
        dT_min_K=float(args.dt_min),
        include_process_hx=not bool(args.exclude_process_hx),
    )
    _write_json({"converged": bool(sim.converged), "pinch": pinch}, args.output)
    return (
        f"Pinch analysis (dT_min={args.dt_min} K): Q_H_min={pinch['Q_H_min_kW']:.1f} kW, "
        f"Q_C_min={pinch['Q_C_min_kW']:.1f} kW, pinch_hot={pinch['pinch_hot_T_C']} C -> {args.output}"
    )


def _cmd_multi_design_spec(args: argparse.Namespace) -> str:
    if args.preset:
        fs_dict = flowsheet_to_dict(get_preset(args.preset))
    else:
        fs_dict = json.loads(_read_text_file(args.flowsheet))
    if args.override:
        _apply_flowsheet_override(fs_dict, _load_json_arg(args.override))
    if args.thermo:
        fs_dict["property_package"] = str(args.thermo)
    specs = _load_json_arg(args.specs)
    res = solve_multi_design_specs(
        fs_dict,
        specs=specs,
        max_evals=int(args.max_evals),
        max_iter=int(args.max_iter),
        tol=float(args.tol),
    )
    _write_json(res, args.output)
    _CLI_CTX["exit_code"] = 0 if res.get("converged") else 2
    return (
        f"Multi-Design-Spec converged={res['converged']} in {res['evaluations']} evals -> {args.output or 'stdout'}"
    )


def _cmd_run_list(args: argparse.Namespace) -> str:
    runs = list_runs(run_dir=getattr(args, "run_dir", None), limit=int(args.limit))
    payload = {"count": len(runs), "runs": runs}
    _write_json(payload, args.output)
    return f"Listed {len(runs)} run(s)."


def _cmd_run_status(args: argparse.Namespace) -> str:
    doc = load_run_status(
        args.run_id,
        run_dir=getattr(args, "run_dir", None),
        include_result=bool(args.include_result),
    )
    _write_json(doc, args.output)
    return f"Run {doc['run_id']}: status={doc.get('status')} (operation={doc.get('operation')}, exit_code={doc.get('exit_code')})"


def build_parser() -> argparse.ArgumentParser:
    """Construct the multi-subcommand ChemSim CLI parser."""
    common_base = argparse.ArgumentParser(add_help=False)
    common_base.add_argument(
        "--datapacks",
        default=None,
        help="Comma-separated datapack names/paths (e.g. 'synthetic_demo' for pure OSS mode).",
    )
    common_base.add_argument(
        "--custom-db",
        default=None,
        help="Path to custom solvent JSON store (sets CHEMSIM_CUSTOM_DB).",
    )
    common_base.add_argument(
        "--json",
        action="store_true",
        help="Emit strict JSON result to stdout (diagnostics/warnings go to stderr).",
    )
    common_base.add_argument(
        "--run-dir",
        default=None,
        help="Directory for lightweight Run Store history (default: CHEMSIM_RUN_DIR or .local/runs).",
    )
    common_base.add_argument(
        "--no-run-record",
        action="store_true",
        help="Disable Run Store recording for this invocation.",
    )
    common_base.add_argument(
        "--debug",
        action="store_true",
        help="Show full Python traceback on error.",
    )

    common = argparse.ArgumentParser(add_help=False, parents=[common_base])
    common.add_argument(
        "--output",
        default=None,
        help="Output JSON file path (omit or use '-' with --json to write JSON to stdout).",
    )

    parser = argparse.ArgumentParser(
        description="ChemSim Chemical Absorption Simulator CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser(
        "inspect", parents=[common], help="List active datapacks, systems, presets, and samples."
    )
    p_inspect.set_defaults(handler=_cmd_inspect)

    # validate
    p_validate = sub.add_parser(
        "validate", parents=[common], help="Compare simulated and measured KPIs and column profiles."
    )
    src_validate = p_validate.add_mutually_exclusive_group(required=True)
    src_validate.add_argument("--sim-json", help="Previously saved simulation result.")
    src_validate.add_argument("--preset", help="Preset flowsheet ID.")
    src_validate.add_argument("--flowsheet", help="Path to a custom flowsheet JSON file.")
    p_validate.add_argument("--thermo", help="Property package override for a live run.")
    p_validate.add_argument("--override", help="JSON string or file path with flowsheet overrides.")
    p_validate.add_argument("--max-iter", type=int, default=50, help="Max tear iterations.")
    p_validate.add_argument("--tol", type=float, default=1e-6, help="Relative tear tolerance.")
    p_validate.add_argument("--kpi-csv", help="Measured KPI CSV file.")
    p_validate.add_argument("--kpi-json", help="JSON array or file path with KPI measurements.")
    p_validate.add_argument("--profile-csv", help="Measured column profile CSV file.")
    p_validate.add_argument("--column", help="Default unit name for profile rows without a unit.")
    p_validate.add_argument("--rel-tol-pct", type=float, default=10.0, help="Default KPI tolerance.")
    p_validate.add_argument("--height-from-bottom", action="store_true",
                            help="Interpret profile height_m as a distance above the column bottom.")
    p_validate.add_argument("--report-dir", help="Directory for the validation audit bundle.")
    p_validate.set_defaults(handler=_cmd_validate, no_auto_retry=False)

    # simulate
    p_sim = sub.add_parser(
        "simulate", parents=[common], help="Run a preset or custom flowsheet simulation."
    )
    src_sim = p_sim.add_mutually_exclusive_group(required=True)
    src_sim.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_sim.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_sim.add_argument(
        "--override",
        default=None,
        help="JSON string or file path overriding chemical_system_id, property_package, units.<name>, or tear_guesses.",
    )
    p_sim.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override (kent_eisenberg or enrtl).",
    )
    p_sim.add_argument("--max-iter", type=int, default=50, help="Max tear iterations.")
    p_sim.add_argument("--tol", type=float, default=1.0e-6, help="Relative tear tolerance.")
    p_sim.add_argument(
        "--acceleration",
        choices=("auto", "wegstein", "anderson"),
        default="auto",
        help="Tear-stream acceleration method (auto, wegstein, anderson).",
    )
    p_sim.add_argument(
        "--no-auto-retry",
        action="store_true",
        help="Disable automatic single retry with expanded max_iter when unconverged.",
    )
    p_sim.add_argument(
        "--bundle-dir",
        default=None,
        help="Optional directory to simultaneously write full assumption-explicit artifact bundle (report.md, assumptions.json, streams.csv, flowsheet.d2, flowsheet.canvas, flowsheet.json, result.json, manifest.json).",
    )
    p_sim.add_argument(
        "--bundle-title",
        default=None,
        help="Optional title for report.md when --bundle-dir is specified.",
    )
    p_sim.set_defaults(handler=_cmd_simulate)

    # design-spec
    p_ds = sub.add_parser(
        "design-spec",
        parents=[common],
        help="Solve a single-variable Design Spec target via bracketed Brent root-finding.",
    )
    src_ds = p_ds.add_mutually_exclusive_group(required=True)
    src_ds.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_ds.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_ds.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_ds.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override (kent_eisenberg or enrtl).",
    )
    p_ds.add_argument("--unit", required=True, help="Manipulated unit name (e.g. Stripper).")
    p_ds.add_argument("--param", required=True, help="Manipulated param path (e.g. reboiler_duty).")
    p_ds.add_argument("--min", type=float, default=None, help="Optional lower bound (auto-bracketed if omitted).")
    p_ds.add_argument("--max", type=float, default=None, help="Optional upper bound (auto-bracketed if omitted).")
    p_ds.add_argument(
        "--target-metric",
        default="co2_capture_rate_pct",
        help="Target KPI or unit./stream. metric name.",
    )
    p_ds.add_argument("--target-value", type=float, required=True, help="Target metric value.")
    p_ds.add_argument("--target-tol", type=float, default=0.05, help="Absolute metric tolerance.")
    p_ds.add_argument("--max-evals", type=int, default=20, help="Maximum flowsheet evaluations.")
    p_ds.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations per eval.")
    p_ds.add_argument("--tol", type=float, default=1.0e-5, help="Relative tear tolerance.")
    p_ds.set_defaults(handler=_cmd_design_spec)

    # sweep
    p_sw = sub.add_parser(
        "sweep",
        parents=[common],
        help="Run a parametric sensitivity sweep with optional inner Design Spec constraint.",
    )
    src_sw = p_sw.add_mutually_exclusive_group(required=True)
    src_sw.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_sw.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_sw.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_sw.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override (kent_eisenberg or enrtl).",
    )
    p_sw.add_argument("--unit", required=True, help="Swept unit name (e.g. Stripper).")
    p_sw.add_argument("--param", required=True, help="Swept param path (e.g. reboiler_duty).")
    p_sw.add_argument("--values", default=None, help="Comma-separated explicit sweep values.")
    p_sw.add_argument("--min", type=float, default=None, help="Sweep lower bound (with --max).")
    p_sw.add_argument("--max", type=float, default=None, help="Sweep upper bound (with --min).")
    p_sw.add_argument("--n-points", type=int, default=7, help="Number of grid points for min..max.")
    p_sw.add_argument(
        "--objective-metric",
        default="specific_reboiler_duty_GJ_per_tCO2",
        help="Objective metric to rank optimum.",
    )
    p_sw.add_argument(
        "--objective-sense",
        choices=("min", "max"),
        default="min",
        help="Minimize or maximize objective_metric.",
    )
    p_sw.add_argument(
        "--design-spec-json",
        default=None,
        help="Optional JSON string or file path defining inner Design Spec.",
    )
    p_sw.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations per eval.")
    p_sw.add_argument("--tol", type=float, default=1.0e-5, help="Relative tear tolerance.")
    p_sw.set_defaults(handler=_cmd_sweep)

    # export-canvas
    p_canvas = sub.add_parser(
        "export-canvas",
        parents=[common],
        help="Export a flowsheet (and optional simulation KPIs) to Obsidian Canvas (.canvas).",
    )
    src_canvas = p_canvas.add_mutually_exclusive_group(required=True)
    src_canvas.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_canvas.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_canvas.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_canvas.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override (kent_eisenberg or enrtl).",
    )
    p_canvas.add_argument(
        "--no-run",
        action="store_true",
        help="Export topology and specs only without running simulation.",
    )
    p_canvas.add_argument(
        "--no-summary",
        action="store_true",
        help="Omit top summary KPI card.",
    )
    p_canvas.add_argument(
        "--include-stream-table",
        action="store_true",
        help="Include a full Markdown stream table card below the PFD.",
    )
    p_canvas.add_argument(
        "--no-group",
        action="store_true",
        help="Omit outer PFD group container node.",
    )
    p_canvas.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations.")
    p_canvas.add_argument("--tol", type=float, default=1.0e-6, help="Relative tear tolerance.")
    p_canvas.set_defaults(handler=_cmd_export_canvas)

    # tui
    p_tui = sub.add_parser(
        "tui",
        parents=[common_base],
        help="Inspect and edit flowsheets in the Textual TUI (with curses fallback and Start Launcher).",
    )
    src_tui = p_tui.add_mutually_exclusive_group(required=False)
    src_tui.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_tui.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    src_tui.add_argument("--run-id", help="Resume flowsheet from a previous Run Store run_id.")
    src_tui.add_argument(
        "--new",
        action="store_true",
        help="Start from an empty flowsheet and add units/flows interactively.",
    )
    p_tui.add_argument("--name", default=None, help="Flowsheet name when using --new.")
    p_tui.add_argument("--system", default=None, help="Chemical system ID when using --new.")
    p_tui.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_tui.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_tui.add_argument(
        "--curses",
        action="store_true",
        help="Force stdlib curses fallback instead of Textual.",
    )
    p_tui.add_argument(
        "--static",
        action="store_true",
        help="Print numbered flow lines and a stream list to stdout and exit.",
    )
    p_tui.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in --static output.",
    )
    p_tui.add_argument(
        "--width",
        type=int,
        default=0,
        help="Divider width for --static output (0 = auto terminal width).",
    )
    p_tui.add_argument(
        "--output",
        default=None,
        help="Default JSON save path in interactive TUI (or text output path with --static).",
    )
    p_tui.set_defaults(handler=_cmd_tui)

    # parametric
    p_param = sub.add_parser(
        "parametric",
        parents=[common],
        help="Run parametric study from CSV case table or multi-variable grid/OAT/LHS with constraints and targets.",
    )
    src_param = p_param.add_mutually_exclusive_group(required=True)
    src_param.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_param.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_param.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_param.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_param.add_argument("--cases-csv", default=None, help="CSV/TSV file specifying cases to sweep.")
    p_param.add_argument("--write-template", default=None, help="Write a starter CSV template and exit.")
    p_param.add_argument("--spec", default=None, help="Full parametric study JSON config or file path.")
    p_param.add_argument(
        "--var",
        action="append",
        default=[],
        help="Decision variable 'Unit:param:min:max[:n_points]' (repeatable).",
    )
    p_param.add_argument(
        "--mode",
        choices=("grid", "oat", "lhs"),
        default="grid",
        help="Variable sweep mode when using --var (grid, oat=one-at-a-time, lhs).",
    )
    p_param.add_argument("--n-samples", type=int, default=None, help="Sample count for LHS mode.")
    p_param.add_argument(
        "--constraint",
        action="append",
        default=[],
        help="Hard constraint e.g. 'co2_capture_rate_pct>=90' or 'absorber_max_T_C<=75' (repeatable).",
    )
    p_param.add_argument(
        "--objective",
        default=None,
        help="Best-case selection objective 'metric_or_expr[:min|max]' (e.g. specific_reboiler_duty_GJ_per_tCO2:min).",
    )
    p_param.add_argument(
        "--custom-metric",
        action="append",
        default=[],
        help="Custom KPI formula 'name=expr' (repeatable).",
    )
    p_param.add_argument("--hold-capture", type=float, default=None, help="Inner Design Spec: hold CO2 capture == X%%.")
    p_param.add_argument("--ds-unit", default="Stripper", help="Inner Design Spec unit (default: Stripper).")
    p_param.add_argument("--ds-param", default="reboiler_duty", help="Inner Design Spec param (default: reboiler_duty).")
    p_param.add_argument("--ds-min", type=float, default=9.0e5, help="Inner Design Spec lower bound.")
    p_param.add_argument("--ds-max", type=float, default=2.8e6, help="Inner Design Spec upper bound.")
    p_param.add_argument("--bundle-dir", default=None, help="Directory to export results.csv, report.md, best_flowsheet.json.")
    p_param.add_argument("--bundle-title", default=None, help="Optional title for report.md.")
    p_param.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations.")
    p_param.add_argument("--tol", type=float, default=1.0e-5, help="Flowsheet tear tolerance.")
    p_param.set_defaults(handler=_cmd_parametric)

    # pareto
    p_par = sub.add_parser(
        "pareto",
        parents=[common],
        help="Multi-objective Pareto front optimization (e.g. SRD vs L/G or packing height).",
    )
    src_par = p_par.add_mutually_exclusive_group(required=True)
    src_par.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_par.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_par.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_par.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_par.add_argument("--spec", default=None, help="Full Pareto JSON config string or file path.")
    p_par.add_argument(
        "--var",
        action="append",
        default=[],
        help="Decision variable 'Unit:param:min:max[:n_points]' (repeatable, 1-4 vars).",
    )
    p_par.add_argument(
        "--objective",
        action="append",
        default=[],
        help="Objective 'metric_or_expr[:min|max]' (repeatable, >=2).",
    )
    p_par.add_argument(
        "--custom-metric",
        action="append",
        default=[],
        help="Custom KPI formula 'name=expr' (repeatable).",
    )
    p_par.add_argument("--min-capture", type=float, default=None, help="Hard constraint: CO2 capture >= X%%.")
    p_par.add_argument("--hold-capture", type=float, default=None, help="Inner Design Spec: hold CO2 capture == X%%.")
    p_par.add_argument("--ds-unit", default="Stripper", help="Inner Design Spec unit (default: Stripper).")
    p_par.add_argument("--ds-param", default="reboiler_duty", help="Inner Design Spec param (default: reboiler_duty).")
    p_par.add_argument("--ds-min", type=float, default=None, help="Optional inner Design Spec lower bound (auto-bracketed if omitted).")
    p_par.add_argument("--ds-max", type=float, default=None, help="Optional inner Design Spec upper bound (auto-bracketed if omitted).")
    p_par.add_argument(
        "--sampling",
        choices=("grid", "lhs", "bo"),
        default="grid",
        help="Sampling strategy (grid, lhs, or bo=ParEGO multi-objective Bayesian optimization).",
    )
    p_par.add_argument("--n-samples", type=int, default=None, help="Number of LHS or BO samples.")
    p_par.add_argument("--workers", type=int, default=1, help="Parallel worker processes for BO/ParEGO.")
    p_par.add_argument("--batch-size", type=int, default=None, help="Batch size for parallel BO/ParEGO.")
    p_par.add_argument("--max-iter", type=int, default=50, help="Max tear iterations.")
    p_par.add_argument("--tol", type=float, default=1.0e-5, help="Flowsheet tear tolerance.")
    p_par.set_defaults(handler=_cmd_pareto)

    # bayes-opt
    p_bo = sub.add_parser(
        "bayes-opt",
        parents=[common],
        help="Constrained multi-variable Bayesian Optimization (Matérn 5/2 ARD GPR + cEI).",
    )
    src_bo = p_bo.add_mutually_exclusive_group(required=True)
    src_bo.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_bo.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_bo.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_bo.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_bo.add_argument(
        "--var",
        action="append",
        default=[],
        help="Decision variable 'Unit:param:min:max' (repeatable).",
    )
    p_bo.add_argument(
        "--objective",
        default="specific_reboiler_duty_GJ_per_tCO2",
        help="Objective KPI or custom metric name.",
    )
    p_bo.add_argument("--sense", choices=("min", "max"), default="min", help="Optimization sense.")
    p_bo.add_argument(
        "--constraint",
        action="append",
        default=[],
        help="Constraint expression e.g. 'co2_capture_rate_pct>=93' (repeatable).",
    )
    p_bo.add_argument("--custom-metric", action="append", default=[], help="Custom KPI 'name=expr'.")
    p_bo.add_argument("--hold-capture", type=float, default=None, help="Inner Design Spec target CO2 capture [%%].")
    p_bo.add_argument("--ds-unit", default="Stripper", help="Inner Design Spec unit.")
    p_bo.add_argument("--ds-param", default="reboiler_duty", help="Inner Design Spec param.")
    p_bo.add_argument("--ds-min", type=float, default=None, help="Optional inner Design Spec lower bound.")
    p_bo.add_argument("--ds-max", type=float, default=None, help="Optional inner Design Spec upper bound.")
    p_bo.add_argument("--design-spec-json", default=None, help="Optional full inner Design Spec JSON.")
    p_bo.add_argument("--n-init", type=int, default=None, help="Initial LHS evaluation count.")
    p_bo.add_argument("--n-iter", type=int, default=12, help="Sequential/batch BO iterations.")
    p_bo.add_argument("--workers", type=int, default=1, help="Parallel worker processes (Kriging Believer batch BO).")
    p_bo.add_argument("--batch-size", type=int, default=None, help="Batch size per BO round (defaults to --workers).")
    p_bo.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_bo.add_argument(
        "--acceleration",
        choices=("auto", "wegstein", "anderson"),
        default="auto",
        help="Flowsheet tear acceleration method.",
    )
    p_bo.add_argument("--max-iter", type=int, default=50, help="Max tear iterations.")
    p_bo.add_argument("--tol", type=float, default=1.0e-5, help="Flowsheet tear tolerance.")
    p_bo.set_defaults(handler=_cmd_bayes_opt)

    # objectives
    p_obj = sub.add_parser(
        "objectives",
        parents=[common],
        help="Evaluate or solve user-defined process objectives (CO2 capture, SRD, custom formulas).",
    )
    src_obj = p_obj.add_mutually_exclusive_group(required=True)
    src_obj.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_obj.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_obj.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_obj.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_obj.add_argument("--spec", default=None, help="Full objectives JSON string or file path.")
    p_obj.add_argument(
        "--mode",
        choices=("evaluate", "design_spec", "optimize", "bayes_opt", "parego"),
        default="evaluate",
        help="Execution mode when not using --spec.",
    )
    p_obj.add_argument("--target-capture", type=float, default=None, help="Target/min CO2 capture [%%].")
    p_obj.add_argument("--max-srd", type=float, default=None, help="Max specific heat duty [GJ/tCO2].")
    p_obj.add_argument(
        "--custom-metric",
        action="append",
        default=[],
        help="Custom KPI formula 'name=expr' (repeatable).",
    )
    p_obj.add_argument("--unit", default=None, help="Manipulated unit for design_spec/optimize.")
    p_obj.add_argument("--param", default=None, help="Manipulated param for design_spec/optimize.")
    p_obj.add_argument("--target-metric", default="co2_capture_rate_pct", help="Target metric for design_spec.")
    p_obj.add_argument("--target-value", type=float, default=None, help="Target value for design_spec.")
    p_obj.add_argument("--min", type=float, default=None, help="Lower bound for design_spec/optimize.")
    p_obj.add_argument("--max", type=float, default=None, help="Upper bound for design_spec/optimize.")
    p_obj.add_argument(
        "--objective-metric",
        default="specific_reboiler_duty_GJ_per_tCO2",
        help="Metric to optimize in optimize mode.",
    )
    p_obj.add_argument(
        "--objective-sense",
        choices=("min", "max"),
        default="min",
        help="Optimization sense.",
    )
    p_obj.add_argument("--bo-vars", default="", help="Comma-separated 'Unit:param:min:max' for bayes_opt/parego.")
    p_obj.add_argument("--bo-objectives", default="", help="Comma-separated 'metric:min|max' for bayes_opt/parego.")
    p_obj.add_argument("--bo-constraints", default="", help="Comma-separated constraints for bayes_opt/parego.")
    p_obj.add_argument("--bo-hold-capture", action="store_true", help="Hold target CO2 capture via inner Design Spec.")
    p_obj.add_argument("--bo-iter", type=int, default=8, help="BO iterations.")
    p_obj.add_argument("--bo-workers", type=int, default=1, help="BO parallel workers.")
    p_obj.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations.")
    p_obj.add_argument("--tol", type=float, default=1.0e-6, help="Relative tear tolerance.")
    p_obj.set_defaults(handler=_cmd_objectives)

    # export-d2
    p_d2 = sub.add_parser(
        "export-d2",
        parents=[common],
        help="Export flowsheet (and optional KPIs) to D2 (.d2) and optionally render SVG/PNG via d2 CLI.",
    )
    src_d2 = p_d2.add_mutually_exclusive_group(required=True)
    src_d2.add_argument("--preset", help="Preset flowsheet ID (from inspect).")
    src_d2.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_d2.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_d2.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_d2.add_argument("--no-run", action="store_true", help="Export topology only without running solver.")
    p_d2.add_argument("--no-summary", action="store_true", help="Omit KPI summary card.")
    p_d2.add_argument("--no-stream-details", action="store_true", help="Omit T/loading on stream labels.")
    p_d2.add_argument(
        "--direction",
        choices=("right", "down", "left", "up"),
        default="right",
        help="D2 layout flow direction.",
    )
    p_d2.add_argument(
        "--render",
        choices=("auto", "none", "svg", "png"),
        default="auto",
        help="Image render mode (auto infers from --output .svg/.png extension).",
    )
    p_d2.add_argument(
        "--layout",
        choices=("dagre", "elk", "tala"),
        default="elk",
        help="D2 layout engine when rendering SVG/PNG.",
    )
    p_d2.add_argument("--theme", type=int, default=0, help="D2 theme ID when rendering SVG/PNG.")
    p_d2.add_argument("--sketch", action="store_true", help="Enable D2 hand-drawn sketch style.")
    p_d2.add_argument("--max-iter", type=int, default=50, help="Max Wegstein iterations.")
    p_d2.add_argument("--tol", type=float, default=1.0e-6, help="Relative tear tolerance.")
    p_d2.set_defaults(handler=_cmd_export_d2)

    # vle
    p_vle = sub.add_parser(
        "vle", parents=[common], help="Compute VLE isotherms and liquid speciation."
    )
    p_vle.add_argument("--system", required=True, help="Chemical system ID.")
    p_vle.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default="kent_eisenberg",
        help="Thermodynamic property package (kent_eisenberg or enrtl).",
    )
    p_vle.add_argument("--wt-frac", type=float, default=None, help="Amine mass fraction.")
    p_vle.add_argument(
        "--temps", default="40,80,120", help="Comma-separated isotherm temperatures in C."
    )
    p_vle.add_argument(
        "--loadings", default=None, help="Optional comma-separated CO2 loadings."
    )
    p_vle.add_argument("--spec-temp", type=float, default=40.0, help="Speciation temperature in C.")
    p_vle.add_argument("--h2s-loading", type=float, default=0.0, help="H2S loading (mol/mol).")
    p_vle.set_defaults(handler=_cmd_vle)

    p_compare_vle = sub.add_parser(
        "compare-vle", parents=[common], help="Compare VLE models by AIC, AICc, or BIC."
    )
    compare_source = p_compare_vle.add_mutually_exclusive_group(required=True)
    compare_source.add_argument("--sample", help="Built-in VLE sample ID.")
    compare_source.add_argument("--csv", help="Path to VLE CSV/TSV file.")
    p_compare_vle.add_argument("--amine", help="Amine component name.")
    p_compare_vle.add_argument("--mw", type=float, help="Amine molecular weight [g/mol].")
    p_compare_vle.add_argument("--wt-frac", type=float, help="Default solvent weight fraction.")
    p_compare_vle.add_argument("--no-enrtl", action="store_true", help="Compare KE models only.")
    p_compare_vle.add_argument("--carbamate-only", action="store_true", help="Only fit carbamate models.")
    p_compare_vle.add_argument("--criterion", choices=("aicc", "aic", "bic"), default="aicc")
    p_compare_vle.add_argument("--report-dir", help="Write a model comparison audit bundle.")
    p_compare_vle.set_defaults(handler=_cmd_compare_vle)

    # fit-vle
    p_fvle = sub.add_parser(
        "fit-vle", parents=[common], help="Fit Kent-Eisenberg VLE parameters from CSV/sample."
    )
    p_fvle.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_fvle.add_argument("--amine", default=None, help="Amine component name.")
    p_fvle.add_argument("--mw", type=float, default=None, help="Amine molecular weight [g/mol].")
    carb_grp = p_fvle.add_mutually_exclusive_group()
    carb_grp.add_argument(
        "--forms-carbamate", dest="forms_carbamate", action="store_true", default=None
    )
    carb_grp.add_argument(
        "--no-carbamate", dest="forms_carbamate", action="store_false", default=None
    )
    src_fvle = p_fvle.add_mutually_exclusive_group(required=True)
    src_fvle.add_argument("--csv", help="Path to VLE CSV/TSV file.")
    src_fvle.add_argument("--sample", help="Built-in VLE sample ID (from inspect).")
    p_fvle.add_argument("--wt-frac", type=float, default=None, help="Default solvent wt_frac.")
    p_fvle.add_argument(
        "--density-params", default=None, help="Optional 'rho_ref,d_rho_dT' comma-separated."
    )
    p_fvle.add_argument(
        "--fixed-protonation",
        default=None,
        help="Optional fixed protonation lnK coeffs 'A,B[,C,D]'.",
    )
    p_fvle.set_defaults(handler=_cmd_fit_vle)

    # fit-enrtl
    p_fenrtl = sub.add_parser(
        "fit-enrtl",
        parents=[common],
        help="Fit Electrolyte-NRTL binary interaction & equilibrium parameters from CSV/sample.",
    )
    p_fenrtl.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_fenrtl.add_argument("--amine", default=None, help="Amine component name.")
    p_fenrtl.add_argument("--mw", type=float, default=None, help="Amine molecular weight [g/mol].")
    ecarb_grp = p_fenrtl.add_mutually_exclusive_group()
    ecarb_grp.add_argument(
        "--forms-carbamate", dest="forms_carbamate", action="store_true", default=None
    )
    ecarb_grp.add_argument(
        "--no-carbamate", dest="forms_carbamate", action="store_false", default=None
    )
    src_fenrtl = p_fenrtl.add_mutually_exclusive_group(required=True)
    src_fenrtl.add_argument("--csv", help="Path to VLE CSV/TSV file.")
    src_fenrtl.add_argument("--sample", help="Built-in VLE sample ID (from inspect).")
    p_fenrtl.add_argument("--wt-frac", type=float, default=None, help="Default solvent wt_frac.")
    p_fenrtl.add_argument(
        "--density-params", default=None, help="Optional 'rho_ref,d_rho_dT' comma-separated."
    )
    p_fenrtl.add_argument(
        "--true-protonation",
        default=None,
        help="Optional anchored true protonation lnK coeffs 'A,B[,C,D]'.",
    )
    p_fenrtl.set_defaults(handler=_cmd_fit_enrtl)

    # fit-heat
    p_fheat = sub.add_parser(
        "fit-heat", parents=[common], help="Fit differential CO2 absorption heat from calorimetry."
    )
    p_fheat.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_fheat.add_argument("--amine", default=None, help="Amine component name.")
    p_fheat.add_argument("--mw", type=float, default=None, help="Amine MW [g/mol].")
    hcarb_grp = p_fheat.add_mutually_exclusive_group()
    hcarb_grp.add_argument(
        "--forms-carbamate", dest="forms_carbamate", action="store_true", default=None
    )
    hcarb_grp.add_argument(
        "--no-carbamate", dest="forms_carbamate", action="store_false", default=None
    )
    p_fheat.add_argument("--system", default=None, help="Reference chemical system ID.")
    p_fheat.add_argument("--vle-json", default=None, help="Path to fit-vle output JSON.")
    p_fheat.add_argument("--protonation-coeffs", default=None, help="Comma-separated A,B[,C,D].")
    p_fheat.add_argument("--carbamate-coeffs", default=None, help="Comma-separated A,B[,C,D].")
    src_fheat = p_fheat.add_mutually_exclusive_group(required=True)
    src_fheat.add_argument("--csv", help="Path to calorimetry CSV/TSV file.")
    src_fheat.add_argument("--sample", help="Built-in heat sample ID (from inspect).")
    p_fheat.add_argument("--wt-frac", type=float, default=0.30, help="Default solvent wt_frac.")
    p_fheat.add_argument(
        "--exothermic-positive",
        choices=("auto", "true", "false"),
        default="auto",
        help="Exothermic sign convention in input table.",
    )
    p_fheat.set_defaults(handler=_cmd_fit_heat)

    # fit-pure
    p_fpure = sub.add_parser(
        "fit-pure", parents=[common], help="Fit pure-component Psat, density, and liquid Cp."
    )
    p_fpure.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_fpure.add_argument("--name", default=None, help="Component name.")
    p_fpure.add_argument("--mw", type=float, default=None, help="Molecular weight [g/mol].")
    p_fpure.add_argument("--formula", default=None, help="Chemical formula.")
    p_fpure.add_argument("--sample", default=None, help="Built-in pure-props sample ID.")
    p_fpure.add_argument("--psat-csv", default=None, help="Path to Psat CSV/TSV file.")
    p_fpure.add_argument("--density-csv", default=None, help="Path to density CSV/TSV file.")
    p_fpure.add_argument("--cp-csv", default=None, help="Path to liquid Cp CSV/TSV file.")
    p_fpure.set_defaults(handler=_cmd_fit_pure)

    # fit-dft
    p_fdft = sub.add_parser(
        "fit-dft", parents=[common], help="Convert DFT energetics or pKa(T) into ln K = A + B/T."
    )
    p_fdft.add_argument("--csv", default=None, help="Path to multi-temperature pKa/dG/lnK CSV.")
    p_fdft.add_argument("--sample", default=None, help="Built-in DFT/pKa sample ID.")
    p_fdft.add_argument("--pka", type=float, default=None, help="Single-point pKa value.")
    p_fdft.add_argument("--dg", type=float, default=None, help="Single-point dG [kJ/mol].")
    p_fdft.add_argument("--dh", type=float, default=None, help="Single-point dH [kJ/mol].")
    p_fdft.add_argument("--temp", type=float, default=25.0, help="Temperature [C] for single point.")
    p_fdft.add_argument(
        "--direction",
        choices=("deprotonation", "protonation"),
        default="deprotonation",
    )
    p_fdft.add_argument(
        "--basis",
        choices=("molarity", "molality", "mole_fraction"),
        default="molarity",
    )
    p_fdft.add_argument("--solvent-stoich-delta", type=int, default=1)
    p_fdft.set_defaults(handler=_cmd_fit_dft)

    # fit-column
    p_fcol = sub.add_parser(
        "fit-column", parents=[common], help="Back-calculate absorber Murphree efficiency E_MV."
    )
    p_fcol.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_fcol.add_argument("--system", default=None, help="Chemical system ID.")
    p_fcol.add_argument("--n-stages", type=int, default=None, help="Number of stages.")
    p_fcol.add_argument("--p-top-bar", type=float, default=None, help="Top pressure [bar].")
    p_fcol.add_argument("--p-bot-bar", type=float, default=None, help="Bottom pressure [bar].")
    p_fcol.add_argument("--flue-gas", default=None, help="JSON/path for flue gas feed dict.")
    p_fcol.add_argument("--lean-solvent", default=None, help="JSON/path for lean solvent feed dict.")
    p_fcol.add_argument("--target-capture", type=float, default=None, help="Target CO2 capture [%%].")
    p_fcol.add_argument("--profile-csv", default=None, help="Path to stage profile CSV/TSV.")
    p_fcol.add_argument("--sample", default=None, help="Built-in column profile sample ID.")
    p_fcol.add_argument("--fit-h2o", action="store_true", help="Also fit H2O Murphree efficiency.")
    p_fcol.set_defaults(handler=_cmd_fit_column)

    # register-system
    p_reg = sub.add_parser(
        "register-system", parents=[common], help="Persistently register a fitted custom solvent."
    )
    p_reg.add_argument("--vle-json", default=None, help="Path to fit-vle output JSON.")
    p_reg.add_argument("--enrtl-json", default=None, help="Optional path to fit-enrtl output JSON.")
    p_reg.add_argument("--heat-json", default=None, help="Path to fit-heat output JSON.")
    p_reg.add_argument("--pure-json", default=None, help="Path to fit-pure output JSON.")
    p_reg.add_argument("--amine", default=None, help="Amine component name.")
    p_reg.add_argument("--mw", type=float, default=None, help="Amine MW [g/mol].")
    p_reg.add_argument("--system-id", default=None, help="Custom system ID (e.g. MY_AMINE_CO2).")
    p_reg.add_argument("--system-name", default=None, help="Display system name.")
    p_reg.add_argument("--description", default="", help="System description.")
    p_reg.add_argument("--formula", default="", help="Chemical formula.")
    rcarb_grp = p_reg.add_mutually_exclusive_group()
    rcarb_grp.add_argument(
        "--forms-carbamate", dest="forms_carbamate", action="store_true", default=None
    )
    rcarb_grp.add_argument(
        "--no-carbamate", dest="forms_carbamate", action="store_false", default=None
    )
    p_reg.add_argument("--protonation-coeffs", default=None, help="Comma-separated A,B[,C,D].")
    p_reg.add_argument("--carbamate-coeffs", default=None, help="Comma-separated A,B[,C,D].")
    p_reg.add_argument("--dh-carbamate", type=float, default=None, help="J/mol (negative exothermic).")
    p_reg.add_argument("--dh-bicarbonate", type=float, default=None, help="J/mol (negative exothermic).")
    p_reg.add_argument("--wt-frac", type=float, default=0.30, help="Default solvent wt_frac.")
    p_reg.add_argument("--source", default="", help="Data source attribution.")
    p_reg.add_argument("--notes", default="", help="Additional notes.")
    p_reg.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing custom system ID.")
    p_reg.set_defaults(handler=_cmd_register_system)

    # delete-system
    p_del = sub.add_parser(
        "delete-system", parents=[common], help="Delete a custom system from local store."
    )
    p_del.add_argument("--system-id", required=True, help="Custom system ID to delete.")
    p_del.add_argument("--if-exists", action="store_true", help="Succeed idempotently if system ID is missing.")
    p_del.set_defaults(handler=_cmd_delete_system)

    # import-datapack
    p_imp = sub.add_parser(
        "import-datapack", parents=[common], help="Validate and import an external JSON datapack."
    )
    p_imp.add_argument("--file", required=True, help="Path to JSON datapack file.")
    p_imp.add_argument(
        "--persist-local",
        action="store_true",
        help="Persist imported pack into datapacks/local/.",
    )
    p_imp.add_argument("--overwrite", action="store_true", help="Overwrite existing local datapack with same ID.")
    p_imp.set_defaults(handler=_cmd_import_datapack)

    # import-solvent (one-command validate -> fit -> register -> report)
    p_imps = sub.add_parser(
        "import-solvent",
        parents=[common],
        help="One-command solvent import: anomaly check -> fit CSVs -> register to local DB -> error report.",
    )
    p_imps.add_argument("--report-dir", help="Write a fitting audit bundle to this directory.")
    p_imps.add_argument("--spec", required=True, help="Path to solvent specification JSON.")
    p_imps.add_argument("--vle", default=None, help="Optional VLE CSV file.")
    p_imps.add_argument("--density", default=None, help="Optional pure or CO2-loaded density CSV file.")
    p_imps.add_argument("--viscosity", default=None, help="Optional CO2-loaded viscosity CSV file.")
    p_imps.add_argument("--psat", default=None, help="Optional vapor pressure CSV file.")
    p_imps.add_argument("--cp", default=None, help="Optional liquid heat capacity CSV file.")
    p_imps.add_argument("--heat", default=None, help="Optional heat of absorption CSV file.")
    p_imps.add_argument("--fit-enrtl", action="store_true", help="Also fit e-NRTL parameters to VLE CSV.")
    p_imps.add_argument("--ion-pair-tau", action="store_true", help="Also refine ion-pair-specific e-NRTL tau.")
    p_imps.add_argument("--dry-run", action="store_true", help="Validate and fit without writing to local DB.")
    p_imps.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing custom system ID.")
    p_imps.set_defaults(handler=_cmd_import_solvent)

    # tea
    p_tea = sub.add_parser(
        "tea",
        parents=[common],
        help="Run Techno-Economic Analysis (CAPEX, OPEX, $/tCO2, optional NPV/IRR).",
    )
    src_tea = p_tea.add_mutually_exclusive_group(required=True)
    src_tea.add_argument("--preset", help="Preset flowsheet ID.")
    src_tea.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_tea.add_argument("--override", default=None, help="JSON string or file path overriding flowsheet.")
    p_tea.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
        help="Optional property package override.",
    )
    p_tea.add_argument("--assumptions", default=None, help="Optional EconomicAssumptions JSON string or file.")
    p_tea.add_argument("--year", type=int, default=None, help="Target CEPCI year (default 2024).")
    p_tea.add_argument("--steam-price", type=float, default=None, help="Steam price [$/GJ].")
    p_tea.add_argument("--elec-price", type=float, default=None, help="Electricity price [$/kWh].")
    p_tea.add_argument("--co2-credit", type=float, default=None, help="Optional CO2 credit [$/tCO2] for NPV/IRR.")
    p_tea.add_argument(
        "--cost-source",
        choices=("custom_first", "turton_only"),
        default="custom_first",
        help="Equipment cost resolution priority.",
    )
    p_tea.add_argument("--cost-db", default=None, help="Optional path to custom equipment cost JSON DB.")
    p_tea.add_argument("--max-iter", type=int, default=60, help="Max solver iterations.")
    p_tea.add_argument("--tol", type=float, default=1.0e-6, help="Convergence tolerance.")
    p_tea.set_defaults(handler=_cmd_tea)

    # cost-db
    p_cdb = sub.add_parser(
        "cost-db",
        parents=[common],
        help="Manage literature/vendor equipment cost databank, fit power-law scaling, and extrapolate.",
    )
    p_cdb.add_argument(
        "--action",
        required=True,
        choices=("list", "add", "import-csv", "delete", "fit", "extrapolate"),
        help="Cost databank operation.",
    )
    p_cdb.add_argument("--cost-db", default=None, help="Optional path to custom cost JSON DB.")
    p_cdb.add_argument("--record", default=None, help="Record JSON string or file (for add/extrapolate).")
    p_cdb.add_argument("--csv", default=None, help="CSV file path (for import-csv/fit).")
    p_cdb.add_argument("--record-id", default=None, help="Record ID (for delete/fit).")
    p_cdb.add_argument("--unit-type", default=None, help="Unit type (for fit/extrapolate).")
    p_cdb.add_argument("--basis-metric", default=None, help="Sizing metric (for fit/extrapolate).")
    p_cdb.add_argument("--size", type=float, default=None, help="Target size (for extrapolate).")
    p_cdb.add_argument("--year", type=int, default=2024, help="Target CEPCI year.")
    p_cdb.add_argument("--material", default=None, help="Target material (e.g. CS, SS316).")
    p_cdb.add_argument("--cost-basis", default=None, choices=("purchased", "bare_module", "installed"))
    p_cdb.add_argument("--persist", action="store_true", help="Persist fitted correlation to cost DB.")
    p_cdb.add_argument("--overwrite", action="store_true", help="Overwrite existing record ID on add.")
    p_cdb.add_argument("--if-exists", action="store_true", help="Succeed idempotently on delete when missing.")
    p_cdb.set_defaults(handler=_cmd_cost_db)

    # pinch
    p_pinch = sub.add_parser(
        "pinch",
        parents=[common],
        help="Run Pinch Analysis (PTA, Composite Curves, Grand Composite Curve) on a flowsheet.",
    )
    src_pinch = p_pinch.add_mutually_exclusive_group(required=True)
    src_pinch.add_argument("--preset", help="Preset flowsheet ID.")
    src_pinch.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_pinch.add_argument("--override", default=None, help="Optional JSON override.")
    p_pinch.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
    )
    p_pinch.add_argument("--dt-min", type=float, default=10.0, help="Minimum approach temperature dT_min [K].")
    p_pinch.add_argument("--exclude-process-hx", action="store_true", help="Exclude existing HeatExchanger streams.")
    p_pinch.add_argument("--max-iter", type=int, default=60)
    p_pinch.add_argument("--tol", type=float, default=1.0e-6)
    p_pinch.set_defaults(handler=_cmd_pinch)

    # multi-design-spec
    p_mds = sub.add_parser(
        "multi-design-spec",
        parents=[common],
        help="Simultaneously solve multiple coupled Design Specs.",
    )
    src_mds = p_mds.add_mutually_exclusive_group(required=True)
    src_mds.add_argument("--preset", help="Preset flowsheet ID.")
    src_mds.add_argument("--flowsheet", help="Path to custom flowsheet JSON file.")
    p_mds.add_argument("--specs", required=True, help="JSON list (string or file path) of Design Spec objects.")
    p_mds.add_argument("--override", default=None, help="Optional JSON override.")
    p_mds.add_argument(
        "--thermo",
        choices=("kent_eisenberg", "enrtl", "peng_robinson", "pr_peneloux", "prsv", "srk", "rk", "nrtl", "uniquac", "steam"),
        default=None,
    )
    p_mds.add_argument("--max-evals", type=int, default=40)
    p_mds.add_argument("--max-iter", type=int, default=50)
    p_mds.add_argument("--tol", type=float, default=1.0e-5)
    p_mds.set_defaults(handler=_cmd_multi_design_spec)

    # run-list
    p_rlist = sub.add_parser(
        "run-list",
        parents=[common],
        help="List recent CLI/TUI runs recorded in the lightweight Run Store.",
    )
    p_rlist.add_argument("--limit", type=int, default=20, help="Maximum runs to list.")
    p_rlist.set_defaults(handler=_cmd_run_list)

    # run-status
    p_rstat = sub.add_parser(
        "run-status",
        parents=[common],
        help="Inspect status, progress, and optional result payload for a run_id.",
    )
    p_rstat.add_argument("--run-id", required=True, help="Run ID to inspect.")
    p_rstat.add_argument("--include-result", action="store_true", help="Include full result.json payload.")
    p_rstat.set_defaults(handler=_cmd_run_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _CLI_CTX["last_payload"] = None
    _CLI_CTX["exit_code"] = 0
    parser = build_parser()
    args = parser.parse_args(argv)
    out_arg = getattr(args, "output", None)
    json_mode = (
        bool(getattr(args, "json", False))
        or (out_arg == "-")
        or (out_arg is None and args.command not in ("tui", "export-d2", "export-canvas"))
    )
    debug = bool(getattr(args, "debug", False)) or os.environ.get("CHEMSIM_DEBUG") == "1"

    try:
        _init_chemsim(args.datapacks, args.custom_db)
        msg = args.handler(args)
        rc = int(_CLI_CTX.get("exit_code", 0))
        if json_mode and _CLI_CTX.get("last_payload") is not None:
            print(
                json.dumps(
                    _CLI_CTX["last_payload"],
                    indent=2,
                    ensure_ascii=False,
                    default=_json_default,
                )
            )
            if msg:
                print(msg, file=sys.stderr)
        elif msg:
            print(msg)
        return rc
    except Exception as exc:
        if debug:
            traceback.print_exc(file=sys.stderr)
        if isinstance(exc, OperationValidationError):
            err_obj = exc.to_dict()
        else:
            err_obj = {"code": type(exc).__name__.lower(), "field_id": None, "message": str(exc)}
        if json_mode:
            print(
                json.dumps({"ok": False, "command": args.command, "error": err_obj}, ensure_ascii=False),
                file=sys.stderr,
            )
        else:
            print(f"Error [{args.command}]: {err_obj['message']}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
