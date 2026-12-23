"""Compare simulation results with measured KPIs and column profiles."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from chemsim import __version__
from chemsim.core.units import K_to_C
from chemsim.flowsheet.objectives import safe_eval_metric_expr
from chemsim.flowsheet.serialization import flowsheet_to_dict
from chemsim.flowsheet.solver import SimulationResult

_PROFILE_FIELDS = "stage T_C P_bar L_mol_s V_mol_s co2_loading y_CO2 y_H2O pH".split()
_HYDRAULIC_FIELDS = (
    "E_MV_CO2 flooding_pct Ha E_enhancement dP_stage_Pa dP_Pa_m holdup HETP_equiv_m".split()
)
_KPI_FIELDS = "metric unit exp calc abs_err rel_err_pct abs_tol rel_tol_pct passed note".split()
_ALIASES = {
    "T_C": ("T_K",),
    "y_CO2": ("y_CO2_pct",),
    "co2_loading": ("alpha", "loading"),
    "y_H2O": ("y_H2O_pct",),
}
_POINT_FIELDS = {
    "T_C": ("T_exp_C", "T_calc_C", "T_err_C"),
    "y_CO2": ("y_CO2_exp", "y_CO2_calc", "y_CO2_err"),
    "co2_loading": ("alpha_exp", "alpha_calc", "alpha_err"),
    "y_H2O": ("y_H2O_exp", "y_H2O_calc", "y_H2O_err"),
}
_POSITIONS = ("stage", "z_frac", "height_m")
_PALETTE = ("#2563a5", "#a64b20", "#17735e")
_INVALID_XML = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _csv_rows(csv_text):
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    for raw in reader:
        yield reader.line_num, {
            key.strip(): value.strip()
            for key, value in raw.items()
            if key is not None and value is not None and value.strip()
        }


def _csv_number(row, key, line):
    value = _number(row.get(key))
    if key in row and value is None:
        raise ValueError(f"CSV line {line}: {key} must be a finite number.")
    return value


def parse_validation_kpi_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse measurements and optional tolerances from KPI CSV."""
    rows = []
    for line, row in _csv_rows(csv_text):
        if not row:
            continue
        if not row.get("metric") or "exp_value" not in row:
            raise ValueError(f"CSV line {line}: metric and exp_value are required.")
        measurements = {
            key: _csv_number(row, key, line) for key in ("exp_value", "abs_tol", "rel_tol_pct")
        }
        rows.append({**row, **measurements})
    return rows


def _profile_value(row, metric):
    value = _number(row.get(metric))
    if value is not None:
        return value
    for alias in _ALIASES[metric]:
        value = _number(row.get(alias))
        if value is not None:
            if alias == "T_K":
                return K_to_C(value)
            return value / 100 if alias.endswith("_pct") else value
    return None


def parse_validation_profile_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse position and measurement columns, normalizing temperature and composition."""
    rows = []
    for line, row in _csv_rows(csv_text):
        if not row:
            continue
        normalized = {"unit": row.get("unit", "")}
        for key in _POSITIONS:
            if key in row:
                normalized[key] = _csv_number(row, key, line)
        for metric, aliases in _ALIASES.items():
            for key in (metric, *aliases):
                if key in row:
                    _csv_number(row, key, line)
            value = _profile_value(row, metric)
            if value is not None:
                normalized[metric] = value
        rows.append(normalized)
    return rows


def _as_validation_sim_dict(sim_result):
    if isinstance(sim_result, dict):
        return sim_result
    return {
        "converged": sim_result.converged,
        "iterations": sim_result.iterations,
        "max_rel_error": sim_result.max_rel_error,
        "tear_streams": sim_result.tear_streams,
        "mass_balance": sim_result.mass_balance,
        "energy_balance": sim_result.energy_balance,
        "unit_warnings": sim_result.unit_warnings,
        "kpis": sim_result.kpis,
        "streams": {name: stream.to_summary_dict() for name, stream in sim_result.streams.items()},
        "unit_results": sim_result.unit_results,
    }


def _profile_columns(sim_dict):
    return {
        name: sorted(unit["profiles"], key=lambda row: _number(row.get("stage")) or 0)
        for name, unit in (sim_dict.get("unit_results") or {}).items()
        if unit.get("profiles")
    }


def _safe_column_names(columns):
    names = {}
    used = set()
    for name in sorted(columns):
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:160] or "unit"
        candidate = base
        suffix = 2
        while candidate.lower() in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        names[name] = f"column_{candidate}"
        used.add(candidate.lower())
    return names


def _compare_kpis(sim, measurements, default_tol, warnings):
    comparisons = []
    for row in measurements:
        metric = str(row.get("metric", "")).strip()
        exp = _number(row.get("exp_value", row.get("exp")))
        abs_tol, rel_tol = (_number(row.get(key)) for key in ("abs_tol", "rel_tol_pct"))
        for key, tolerance in (("abs_tol", abs_tol), ("rel_tol_pct", rel_tol)):
            if row.get(key) not in (None, "") and (tolerance is None or tolerance < 0):
                raise ValueError(f"{metric}: {key} must be finite and nonnegative.")
        if abs_tol is None and rel_tol is None:
            abs_tol, rel_tol = (1e-6, None) if exp == 0 else (None, default_tol)
        calc = abs_err = rel_err = None
        passed = False
        try:
            if exp is None:
                raise ValueError("experimental value must be finite")
            calc = safe_eval_metric_expr(metric, sim)
            abs_err = _number(abs(calc - exp))
            if abs_err is None:
                raise ValueError("absolute error exceeds numeric range")
            relative_pass = True
            if rel_tol is not None:
                relative_pass = abs_err <= abs(exp) * (rel_tol / 100)
            if exp != 0:
                rel_err = _number(abs_err / abs(exp) * 100)
            passed = (abs_tol is None or abs_err <= abs_tol) and relative_pass
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            warnings.append(f"KPI {metric!r}: {exc}")
        comparisons.append({
            "metric": metric, "unit": row.get("unit", ""), "exp": exp, "calc": calc,
            "abs_err": abs_err, "rel_err_pct": rel_err, "abs_tol": abs_tol,
            "rel_tol_pct": rel_tol, "passed": passed, "note": row.get("note", ""),
        })
    return comparisons


def _stage_position(row, n_stages, height, from_bottom):
    positions = [key for key in _POSITIONS if row.get(key) not in (None, "")]
    if len(positions) != 1:
        raise ValueError("specify exactly one of stage, z_frac, or height_m")
    key = positions[0]
    value = _number(row[key])
    if value is None:
        raise ValueError(f"{key} must be finite")
    if key == "stage":
        if not 1 <= value <= n_stages:
            raise ValueError(f"stage {value:g} is out of range [1, {n_stages}]")
        return value, (value - 1) / max(n_stages - 1, 1)
    if key == "height_m":
        height = _number(height)
        if height is None or height <= 0:
            raise ValueError("height_m requires a positive column height")
        if not 0 <= value <= height:
            raise ValueError(f"height_m {value:g} is out of range [0, {height:g}]")
        value = 1 - value / height if from_bottom else value / height
    if not 0 <= value <= 1:
        raise ValueError(f"z_frac {value:g} is out of range [0, 1]")
    return 1 + value * (n_stages - 1), value


def _metric_curve(profiles, metric):
    points = []
    for row in profiles:
        stage = _number(row.get("stage"))
        value = _profile_value(row, metric) if metric in _ALIASES else _number(row.get(metric))
        if stage is not None and value is not None:
            points.append((stage, value))
    return sorted(points)


def _compare_profiles(columns, measurements, default, heights, from_bottom, warnings):
    results = {}
    curves = {}
    for index, row in enumerate(measurements, 1):
        unit = row.get("unit") or default
        if unit not in columns:
            warnings.append(f"Profile row {index}: column {unit!r} has no profiles.")
            continue
        profiles = columns[unit]
        n_stages = len(profiles)
        try:
            stage, z_frac = _stage_position(row, n_stages, heights.get(unit), from_bottom)
        except ValueError as exc:
            warnings.append(f"Profile row {index} ({unit}): {exc}.")
            continue
        if unit not in curves:
            curves[unit] = {metric: _metric_curve(profiles, metric) for metric in _ALIASES}
        point = {"stage": stage, "z_frac": z_frac, "height_m": _number(row.get("height_m"))}
        for metric, (exp_key, calc_key, err_key) in _POINT_FIELDS.items():
            exp = _profile_value(row, metric)
            if exp is None:
                continue
            point[exp_key] = exp
            curve = curves[unit][metric]
            if not curve or not curve[0][0] <= stage <= curve[-1][0]:
                warnings.append(f"Profile row {index} ({unit}): {metric} unavailable at stage {stage:g}.")
                continue
            xs, ys = zip(*curve)
            calc = _number(np.interp(stage, xs, ys))
            point[calc_key] = calc
            point[err_key] = _number(calc - exp) if calc is not None else None
        if not any(fields[0] in point for fields in _POINT_FIELDS.values()):
            warnings.append(f"Profile row {index} ({unit}): no supported measurement.")
            continue
        result = results.setdefault(unit, {
            "n_stages": n_stages, "metrics": {}, "points": [], "profiles": _json_compatible(profiles),
        })
        result["points"].append(point)
    for result in results.values():
        for metric, (_, _, err_key) in _POINT_FIELDS.items():
            errors = [row[err_key] for row in result["points"] if row.get(err_key) is not None]
            if errors:
                peak = max(map(abs, errors))
                result["metrics"][metric] = {
                    "n": len(errors),
                    "rmse": peak * math.sqrt(mean((err / peak) ** 2 for err in errors)) if peak else 0.0,
                    "mae": mean(map(abs, errors)), "bias": mean(errors), "max_abs_err": peak,
                }
    return results


def validate_simulation(
    sim_result: SimulationResult | dict[str, Any],
    flowsheet: Any | None = None,
    *,
    kpi_exp: list[dict[str, Any]] | None = None,
    kpi_csv: str | None = None,
    profile_exp: list[dict[str, Any]] | None = None,
    profile_csv: str | None = None,
    default_column: str | None = None,
    default_rel_tol_pct: float = 10.0,
    column_heights_m: dict[str, float] | None = None,
    height_from_bottom: bool = False,
) -> dict[str, Any]:
    """Validate a live or cached result without recalculating the flowsheet."""
    sim = _as_validation_sim_dict(sim_result)
    fs = flowsheet if flowsheet is not None else sim.get("flowsheet")
    fs_dict = fs if isinstance(fs, dict) else flowsheet_to_dict(fs) if fs is not None else {}
    heights = {
        name: (unit.get("hydraulics") or {}).get("height_m")
        for name, unit in (sim.get("unit_results") or {}).items()
    }
    for item in fs_dict.get("units", []):
        height = ((item.get("params") or {}).get("internals") or {}).get("height_m")
        if height is not None:
            heights[item["name"]] = height
    heights.update(column_heights_m or {})
    columns = _profile_columns(sim)
    default = default_column or ("Absorber" if "Absorber" in columns else next(iter(columns), None))
    tolerance = _number(default_rel_tol_pct)
    if tolerance is None or tolerance < 0:
        raise ValueError("default_rel_tol_pct must be finite and nonnegative.")
    converged = bool(sim.get("converged"))
    warnings = [] if converged else ["Simulation did not converge."]
    kpis = _compare_kpis(
        sim, [*(kpi_exp or []), *parse_validation_kpi_csv(kpi_csv or "")], tolerance, warnings,
    )
    comparisons = _compare_profiles(
        columns, [*(profile_exp or []), *parse_validation_profile_csv(profile_csv or "")],
        default, heights, height_from_bottom, warnings,
    )
    rel_errors = [row["rel_err_pct"] for row in kpis if row["rel_err_pct"] is not None]
    n_passed = sum(row["passed"] for row in kpis)
    return {
        "schema_version": "1.0",
        "summary": {
            "all_passed": converged and n_passed == len(kpis), "converged": converged,
            "n_kpi_checked": len(kpis), "n_kpi_passed": n_passed,
            "kpi_aard_pct": mean(rel_errors) if rel_errors else None,
            "kpi_max_rel_err_pct": max(rel_errors, default=None),
            "n_profile_points": sum(len(column["points"]) for column in comparisons.values()),
            "columns_validated": list(comparisons),
        },
        "kpi_comparisons": kpis, "column_validations": comparisons, "warnings": warnings,
    }


def _csv_table(fields, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(fields)
    writer.writerows(rows)
    return buffer.getvalue()


def render_column_profiles_csv(profiles) -> str:
    """Render the solver stage table with optional rate-based fields."""
    fields = _PROFILE_FIELDS + (
        _HYDRAULIC_FIELDS if any(set(_HYDRAULIC_FIELDS).intersection(row) for row in profiles) else []
    )
    return _csv_table(
        fields,
        ([row[key] if _number(row.get(key)) is not None else None for key in fields] for row in profiles),
    )


def render_validation_kpi_csv(val_result) -> str:
    """Render a flat table of measured and calculated KPIs."""
    return _csv_table(_KPI_FIELDS, ([row.get(key) for key in _KPI_FIELDS]
                                   for row in val_result["kpi_comparisons"]))


def render_validation_profile_csv(val_result) -> str:
    """Render a flat table of measured and interpolated column values."""
    fields = [*_POSITIONS, *(key for keys in _POINT_FIELDS.values() for key in keys)]
    return _csv_table(
        ["unit", *fields],
        ([unit, *(row.get(key) for key in fields)]
         for unit, result in val_result["column_validations"].items() for row in result["points"]),
    )


def _element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key.replace("_", "-"): str(value) for key, value in attrs.items()})


def _text(parent, x, y, label, **attrs):
    _element(parent, "text", x=x, y=y, **attrs).text = _INVALID_XML.sub("�", str(label))


def _svg(width, height, title):
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", version="1.1",
        viewBox=f"0 0 {width} {height}", role="img",
    )
    _element(root, "title").text = _INVALID_XML.sub("�", title)
    _element(root, "style").text = (
        "text{font:12px system-ui,sans-serif;fill:#172536}.title{font-size:17px;font-weight:600}"
        ".grid{stroke:#dbe3ea}.axis{stroke:#526677}.curve{fill:none;stroke-width:2}"
    )
    _element(root, "rect", width=width, height=height, fill="white")
    _text(root, 20, 24, title, **{"class": "title"})
    return root


def _svg_string(root):
    return ET.tostring(root, encoding="unicode")


def _line(root, x1, y1, x2, y2, **attrs):
    _element(root, "line", x1=x1, y1=y1, x2=x2, y2=y2, **attrs)


def _bounds(values):
    low, high = min(values, default=0), max(values, default=1)
    if low == high:
        if low == 0:
            return 0, 1
        inner = low * 0.95
        return tuple(sorted((inner if inner != low else math.nextafter(low, 0), low)))
    return low, high


def _fraction(value, low, high):
    # Scale before subtracting to keep large, finite inputs within floating-point range.
    if math.isfinite(high - low):
        return (value - low) / (high - low)
    scale = max(abs(low), abs(high))
    return (value / scale - low / scale) / (high / scale - low / scale)


def _render_profile_panels(title, profiles, panels, width, height, *, points=(), hydraulics=False):
    root = _svg(width, height, title)
    last_stage = max(1, max((_number(row.get("stage")) or 1 for row in profiles), default=1))
    top, bottom = 90, height - 44

    def y(stage):
        return top + _fraction(stage, 1, max(2, last_stage)) * (bottom - top)

    panel_width = (width - 48) / 3
    _text(root, 10, top - 10, "Stage")
    stage_ticks = sorted({round(1 + (last_stage - 1) * i / 4) for i in range(5)})
    for index, panel in enumerate(panels):
        left = 52 + index * panel_width
        right = left + panel_width - 42
        for stage in stage_ticks:
            _line(root, left, y(stage), right, y(stage), **{"class": "grid"})
            if index == 0:
                _text(root, left - 8, y(stage) + 4, stage, text_anchor="end")
        _line(root, left, top, left, bottom, **{"class": "axis"})
        thresholds = (80, 100) if hydraulics and index == 0 else ()
        curves = [_metric_curve(profiles, key) for key, _ in panel]
        markers = []
        if not hydraulics:
            key = panel[0][0]
            exp_key = _POINT_FIELDS[key][0]
            for row in points:
                stage = _number(row.get("stage"))
                value = _number(row[exp_key]) if exp_key in row else _profile_value(row, key)
                if stage is not None and 1 <= stage <= last_stage and value is not None:
                    markers.append((stage, value))
        # Pressure drop uses its own scale because its units differ from efficiency.
        separate_axes = hydraulics and index == 2
        combined = [v for curve in curves for _, v in curve] + [v for _, v in markers] + list(thresholds)
        for series, ((key, label), curve) in enumerate(zip(panel, curves)):
            color = _PALETTE[(index + series) % len(_PALETTE)]
            low, high = _bounds([v for _, v in curve] if separate_axes else combined)

            def x(value):
                return left + _fraction(value, low, high) * (right - left)

            axis_y = top if series == 1 and separate_axes else bottom
            if series == 0 or separate_axes:
                _line(root, left, axis_y, right, axis_y, stroke=color)
                for tick in range(3):
                    fraction = tick / 2
                    _text(root, left + fraction * (right - left),
                          axis_y - 6 if axis_y == top else axis_y + 17,
                          f"{low * (1 - fraction) + high * fraction:.4g}", text_anchor="middle")
            _text(root, left, 48 + series * 17, label, style=f"fill:{color}")
            if curve:
                _element(root, "polyline", points=" ".join(f"{x(v):.2f},{y(s):.2f}" for s, v in curve),
                         stroke=color, **{"class": "curve"})
            for stage, value in markers:
                _element(root, "circle", cx=x(value), cy=y(stage), r=4, fill="#bb4c2a",
                         stroke="white")
            for threshold, label, style in zip(
                thresholds, ("80% warning", "100% danger"), ("5 4", "none"),
            ):
                _line(root, x(threshold), top, x(threshold), bottom, stroke="#b34337",
                      stroke_dasharray=style)
                _text(root, x(threshold) + 3, top + 12, label,
                      transform=f"rotate(90 {x(threshold) + 3} {top + 12})")
            if key == "T_C" and curve:
                stage, peak = max(curve, key=lambda item: item[1])
                _element(root, "circle", cx=x(peak), cy=y(stage), r=3, fill=color)
                _text(root, min(x(peak), right - 64), max(top + 12, y(stage) - 9),
                      f"Peak: S{stage:g} ({peak:.1f} °C)")
    if points:
        _text(root, 20, height - 8, "Line: simulated   ● measured")
    return _svg_string(root)


def render_column_stage_profiles_svg(
    unit_name, profiles, *, exp_points=None, title=None, width=920, height=440,
) -> str:
    """Draw temperature, CO₂ vapor fraction and loading on a top-down stage axis."""
    panels = [
        [("T_C", "Temperature T [°C]")],
        [("y_CO2", "Gas y(CO₂) [mol/mol]")],
        [("co2_loading", "Liquid loading α [mol/mol]")],
    ]
    return _render_profile_panels(title or f"{unit_name} — Column stage profiles", profiles,
                                  panels, width, height, points=exp_points or ())


def render_column_hydraulics_svg(
    unit_name, profiles, *, hydraulics=None, title=None, width=920, height=420,
) -> str:
    """Draw rate-based hydraulics when at least two flooding observations are available."""
    if len(_metric_curve(profiles, "flooding_pct")) < 2:
        return ""
    status = (hydraulics or {}).get("hydraulic_status")
    heading = f"{unit_name} — Column hydraulics" + (f" ({status})" if status else "")
    panels = [
        [("flooding_pct", "Flooding rate [%]")],
        [("Ha", "Hatta number (Ha)"), ("E_enhancement", "Enhancement factor (E)")],
        [("E_MV_CO2", "Effective E_MV(CO₂)"), ("dP_Pa_m", "Pressure drop ΔP [Pa/m]")],
    ]
    return _render_profile_panels(title or heading, profiles, panels, width, height, hydraulics=True)


def render_validation_kpi_bar_svg(val_result, *, width=760, height=360) -> str:
    """Draw absolute relative errors and per-KPI effective tolerance bands."""
    rows = val_result["kpi_comparisons"]
    height = max(height, 80 + 26 * len(rows))
    root = _svg(width, height, "KPI error — green: PASS, red: FAIL, shaded: tolerance")
    bands = []
    for row in rows:
        exp = row["exp"]
        tolerances = [
            value for value in (
                row["rel_tol_pct"],
                _number(row["abs_tol"] / abs(exp) * 100) if exp and row["abs_tol"] is not None else None,
            )
            if value is not None and exp
        ]
        bands.append(min(tolerances, default=None))
    maximum = max([1, *(bound for bound in bands if bound is not None),
                   *(row["rel_err_pct"] or 0 for row in rows)])
    left, right = width * 0.42, width - 70
    for i, (row, band) in enumerate(zip(rows, bands)):
        y = 48 + i * 26
        label = row["metric"]
        label = label if len(label) <= 43 else f"{label[:40]}…"
        node = _element(root, "g")
        _element(node, "title").text = _INVALID_XML.sub("�", row["metric"])
        _text(node, left - 8, y + 13, label, text_anchor="end")
        if band is not None:
            _element(node, "rect", x=left, y=y, width=(band / maximum) * (right - left),
                     height=18, fill="#e4e9f0")
        error = row["rel_err_pct"]
        color = "#147359" if row["passed"] else "#bb3f38"
        if error is not None:
            extent = (error / maximum) * (right - left)
            _element(node, "rect", x=left, y=y + 4, width=max(2, extent), height=10, fill=color)
        _text(node, right + 7, y + 13, "—" if error is None else f"{error:.3g}%", style=f"fill:{color}")
    return _svg_string(root)


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.5g}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(map(_cell, row)) + " |" for row in rows)


def render_validation_report_markdown(val_result, *, svg_files=None, title=None) -> str:
    """Summarize validation results in Markdown with Obsidian-friendly SVG embeds."""
    summary = val_result["summary"]
    svg_files = list(svg_files or [])
    lines = [
        f"# {title or 'ChemSim 検証レポート'}", "",
        "## 1. 検証サマリー", "",
        f"- 総合判定 **{'PASS' if summary['all_passed'] else 'FAIL'}**",
        f"- 収束 {'Yes' if summary['converged'] else 'No'}",
        f"- KPI 合格 {summary['n_kpi_passed']} / {summary['n_kpi_checked']}",
        f"- KPI AARD / 最大相対誤差 [%] {_cell(summary['kpi_aard_pct'])} / "
        f"{_cell(summary['kpi_max_rel_err_pct'])}",
        f"- プロファイル測定点 {summary['n_profile_points']}", "",
        "## 2. KPI・ストリーム・機器指標", "",
    ]
    _table(lines, ["Metric", "Unit", "Measured", "Calculated", "Abs error", "Rel error (%)",
                   "Abs tol", "Rel tol (%)", "Status", "Note"],
           ([*(row[field] for field in _KPI_FIELDS[:8]), "PASS" if row["passed"] else "FAIL", row["note"]]
            for row in val_result["kpi_comparisons"]))
    lines.extend(["", "## 3. 塔プロファイル誤差統計", ""])
    _table(lines, ["Column", "Metric", "N", "RMSE", "MAE", "Bias", "Max abs error"],
           ((unit, metric, *(stats[key] for key in ("n", "rmse", "mae", "bias", "max_abs_err")))
            for unit, column in val_result["column_validations"].items()
            for metric, stats in column["metrics"].items()))
    if svg_files:
        lines.extend(["", "## 4. 図", ""])
        lines.extend(f"![{name}](./{name})" for name in svg_files)
    lines.extend(["", "## 5. 警告・同梱ファイル", ""])
    lines.extend(f"- {warning}" for warning in val_result["warnings"])
    files = ["validation_report.md", "validation_result.json", *svg_files, "manifest.json"]
    if val_result["kpi_comparisons"]:
        files.append("kpi_comparison.csv")
    if val_result["column_validations"]:
        files.append("profile_comparison.csv")
    lines.extend(f"- [{name}](./{name})" for name in files)
    return "\n".join(lines) + "\n"


def export_validation_bundle(
    val_result, sim_result, flowsheet, output_dir, *, title=None, raw_csv_map=None,
) -> dict[str, Any]:
    """Write comparisons, SVGs, source data and a SHA-256 audit manifest."""
    from chemsim.flowsheet.artifacts import build_assumptions_snapshot

    sim = _as_validation_sim_dict(sim_result)
    if flowsheet is None:
        flowsheet = sim.get("flowsheet")
    files = {"validation_result.json": _json_bytes(val_result)}
    if val_result["kpi_comparisons"]:
        files["kpi_comparison.csv"] = render_validation_kpi_csv(val_result).encode()
        files["kpi_errors.svg"] = render_validation_kpi_bar_svg(val_result).encode()
    if val_result["column_validations"]:
        files["profile_comparison.csv"] = render_validation_profile_csv(val_result).encode()
    columns = _profile_columns(sim)
    comparisons = val_result["column_validations"]
    names = _safe_column_names(columns.keys() | comparisons.keys())
    for unit, result in comparisons.items():
        files[f"{names[unit]}_validation.svg"] = render_column_stage_profiles_svg(
            unit, result["profiles"], exp_points=result["points"],
        ).encode()
    for unit, profiles in columns.items():
        svg = render_column_hydraulics_svg(
            unit, profiles, hydraulics=sim["unit_results"][unit].get("hydraulics"),
        )
        if svg:
            files[f"{names[unit]}_hydraulics.svg"] = svg.encode()
    extra_files = []
    if flowsheet is not None:
        files["assumptions.json"] = _json_bytes(build_assumptions_snapshot(flowsheet, sim))
        extra_files.append("assumptions.json")
    for name, content in (raw_csv_map or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid raw CSV name: {name!r}")
        filename = f"raw_{name}.csv"
        if isinstance(content, Path):
            content = content.read_bytes()
        files[filename] = content.encode() if isinstance(content, str) else content
        extra_files.append(filename)
    svg_files = sorted(name for name in files if name.endswith(".svg"))
    report = render_validation_report_markdown(val_result, svg_files=svg_files, title=title)
    files["validation_report.md"] = (
        report + "".join(f"- [{name}](./{name})\n" for name in extra_files)
    ).encode()
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chemsim_version": __version__,
        "files": [
            {"filename": name, "size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in sorted(files.items())
        ],
    }
    files["manifest.json"] = _json_bytes(manifest)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out_dir / name).write_bytes(content)
    return {
        "output_dir": str(out_dir.resolve()), "files": sorted(files),
        "written_paths": [str(out_dir / name) for name in sorted(files)], "manifest": manifest,
    }


def _json_compatible(value):
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _json_bytes(value):
    return (json.dumps(_json_compatible(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
