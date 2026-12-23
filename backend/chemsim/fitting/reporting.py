"""Experimental comparisons and audit artifacts for fitter result dictionaries."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from chemsim import __version__

_PALETTE = ("#1464a0", "#bd422a", "#128064", "#8144a5", "#956000", "#b23370")
_PRESSURE = ("P_exp_kPa", "P_calc_kPa")
_INVALID_XML = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


@dataclass(frozen=True)
class _Series:
    name: str
    x: str
    exp: str
    calc: str
    label: str
    log: bool = False


_SERIES = {
    "vle": _Series("vle", "alpha", *_PRESSURE, "CO₂ pressure (kPa)", True),
    "absorption_heat": _Series(
        "absorption_heat", "alpha", "dH_exp_kJ_mol", "dH_calc_kJ_mol", "Absorption heat (kJ/mol)"
    ),
    "psat": _Series("psat", "T_C", *_PRESSURE, "Vapor pressure (kPa)", True),
    "density": _Series("density", "T_C", "rho_exp", "rho_calc", "Density (kg/m³)"),
    "loaded_density": _Series("loaded_density", "alpha", "rho_exp", "rho_calc", "Density (kg/m³)"),
    "viscosity": _Series(
        "viscosity", "alpha", "mu_exp_mPa_s", "mu_calc_mPa_s", "Viscosity (mPa·s)", True
    ),
    "cp_liq": _Series("cp_liq", "T_C", "Cp_exp", "Cp_calc", "Liquid Cp (J/mol/K)"),
    "dft_pka": _Series("dft_pka", "T_C", "lnK_exp", "lnK_calc", "ln K"),
    "column_T": _Series("column_T", "stage", "T_exp_C", "T_calc_C", "Temperature (°C)"),
    "column_y_CO2": _Series(
        "column_y_CO2", "stage", "y_CO2_exp", "y_CO2_calc", "Gas CO₂ mole fraction"
    ),
}
_X_LABELS = {"alpha": "CO₂ loading α", "T_C": "Temperature (°C)", "stage": "Stage"}


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _kind(result):
    for key, kind in (
        ("fit_reports", "solvent_import"),
        ("fit_details", "solvent_import"),
        ("component", "pure_props"),
        ("stage_comparison", "column"),
        ("murphree_eff", "column"),
        ("ion_pairs", "enrtl_tau"),
        ("enrtl_params", "vle_enrtl"),
        ("parity_points", "vle_ke"),
        ("fitted_isotherms", "vle_ke"),
        ("mode", "dft_pka"),
        ("dh_abs_carbamate_J_mol", "absorption_heat"),
        ("psat_params", "psat"),
        ("density_params", "density"),
        ("cp_liq_coeffs", "cp_liq"),
    ):
        if key in result:
            return kind
    if "transport_params" in result:
        return (
            "loaded_viscosity"
            if (
                "mu_ref_Pa_s" in (result["transport_params"] or {})
                or any("mu_calc_mPa_s" in point for point in result.get("points") or [])
            )
            else "loaded_density"
        )
    return "unknown"


def _children(result, kind):
    if kind == "solvent_import":
        reports = result.get("fit_reports") or {}
        details = result.get("fit_details") or {}
        return {
            name: details.get(name) or {"metrics": reports[name]}
            for name in dict.fromkeys([*details, *reports])
        }
    if kind == "pure_props":
        return {key: result[key] for key in ("psat", "density", "cp_liq") if result.get(key)}
    return {}


def _series(result, kind):
    if kind == "column":
        stages = result.get("stage_comparison") or []
        return [(_SERIES[key], stages) for key in ("column_T", "column_y_CO2")]
    if kind in ("vle_ke", "vle_enrtl", "enrtl_tau"):
        return [(_SERIES["vle"], result.get("parity_points") or [])]
    key = "viscosity" if kind == "loaded_viscosity" else kind
    return [(_SERIES[key], result.get("points") or [])] if key in _SERIES else []


def _residual(exp, calc):
    if exp is None or calc is None:
        return None, None
    delta = _number(calc - exp)
    relative = _number(delta / exp * 100) if exp and delta is not None else None
    return delta, relative


def _rows(result, kind):
    for series, points in _series(result, kind):
        for point in points:
            exp = _number(point.get(series.exp))
            calc = _number(point.get(series.calc))
            delta, relative = _residual(exp, calc)
            yield {
                **{key: point[key] for key in ("stage", "T_C", "alpha", "wt_frac") if key in point},
                "series": series.name,
                "quantity": series.label,
                "experimental": exp,
                "calculated": calc,
                "residual": delta,
                "rel_err_pct": relative,
            }


def _row_stats(rows):
    errors = [row["rel_err_pct"] for row in rows if row["rel_err_pct"] is not None]
    stats = {"n_points": len(rows)}
    if errors:
        count = len(errors)
        stats.update(
            aard_pct=math.fsum(abs(error) / count for error in errors),
            bias_pct=math.fsum(error / count for error in errors),
            max_rel_err_pct=max(map(abs, errors)),
        )
    return stats


def summarize_fit_diagnostics(fit_result: dict[str, Any]) -> dict[str, Any]:
    """Summarize paired measurements, with separate diagnostics for each nested fit."""
    kind = _kind(fit_result)
    children = {
        name: summarize_fit_diagnostics(child)
        for name, child in _children(fit_result, kind).items()
    }
    rows = [row for row in _rows(fit_result, kind) if row["residual"] is not None]
    overall = _row_stats(rows)
    metrics = fit_result.get("metrics") or {}
    for key, value in metrics.items():
        if _number(value) is not None:
            overall.setdefault("rmse" if key.startswith("rmse_") else key, value)
    for key in ("r2", "capture_err_pct", "rmse_T_C"):
        if _number(fit_result.get(key)) is not None:
            overall["rmse" if key == "rmse_T_C" else key] = fit_result[key]
    if not rows:
        overall["n_points"] = (
            fit_result.get("n_points")
            or metrics.get("n_points")
            or sum(child["overall"]["n_points"] for child in children.values())
        )
    groups = defaultdict(list)
    stages = defaultdict(list)
    for row in rows:
        temp = _number(row.get("T_C"))
        if temp is not None:
            groups[round(temp, 1)].append(row)
        if row.get("stage") is not None:
            stages[row["stage"]].append(row)

    threshold = max(20.0, 2.5 * overall.get("aard_pct", 0))
    ranked = sorted(
        (row for row in rows if row["rel_err_pct"] is not None),
        key=lambda row: abs(row["rel_err_pct"]),
        reverse=True,
    )
    outliers = [row for row in ranked if abs(row["rel_err_pct"]) > threshold]
    if not outliers:
        outliers = sorted(rows, key=lambda row: abs(row["residual"]), reverse=True)
    return {
        "fit_kind": kind,
        "overall": overall,
        "by_temperature": [
            {"T_C": temp, **_row_stats(group)} for temp, group in sorted(groups.items())
        ],
        "by_stage": [
            {"stage": stage, **_row_stats(group)} for stage, group in sorted(stages.items())
        ],
        "outliers": outliers[:10],
        "fits": children,
    }


def _element(parent, tag, **attrs):
    return ET.SubElement(
        parent, tag, {key.replace("_", "-"): str(value) for key, value in attrs.items()}
    )


def _text(parent, x, y, label, **attrs):
    _element(parent, "text", x=x, y=y, **attrs).text = _INVALID_XML.sub("�", str(label))


def _svg(width, height, title):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        version="1.1",
        viewBox=f"0 0 {width} {height}",
        role="img",
    )
    _element(root, "title").text = _INVALID_XML.sub("�", title)
    _element(root, "style").text = (
        "text{font:12px system-ui,-apple-system,sans-serif;fill:#172536}"
        ".heading{font-size:17px;font-weight:600}.grid{stroke:#dbe3ea;stroke-width:1}"
        ".axis{stroke:#526677;fill:none}.ref{stroke:#526677;fill:none}"
        ".band{stroke-dasharray:5 4}.calc{fill:none;stroke-width:2}"
    )
    _element(root, "rect", width=width, height=height, fill="white")
    _text(root, 20, 25, title, **{"class": "heading"})
    return root


def _fmt(value):
    return "—" if value is None else str(value) if isinstance(value, bool) else f"{value:.5g}"


def _bounds(values):
    lo, hi = (min(values), max(values)) if values else (0, 1)
    if lo == hi:
        pad = max(abs(lo) * 0.05, 0.01)
        lo, hi = max(-1.7976931348623157e308, lo - pad), min(1.7976931348623157e308, hi + pad)
    return lo, hi


def _fraction(value, bounds):
    lo, hi = bounds
    if math.isfinite(hi - lo):
        return (value - lo) / (hi - lo)
    return (value / 2 - lo / 2) / (hi / 2 - lo / 2)


def _ticks(bounds, log=False, stages=None):
    if stages:
        step = max(1, math.ceil(len(stages) / 10))
        return [(value, _fmt(value)) for value in stages[::step]]
    lo, hi = bounds
    if log:
        start, stop = math.ceil(lo), math.floor(hi)
        if start <= stop:
            return [
                (power, f"10^{power}")
                for power in range(start, stop + 1, max(1, (stop - start + 5) // 5))
            ]
        return [(value, f"10^{value:.3f}") for value in (lo, hi)]
    return [
        (lo * (1 - i / 4) + hi * (i / 4), _fmt(lo * (1 - i / 4) + hi * (i / 4))) for i in range(5)
    ]


class _Plot:
    def __init__(
        self, root, area, xb, yb, xlabel, ylabel, *, log_x=False, log_y=False, stages=None
    ):
        self.root = root
        self.left, self.top, self.width, self.height = area
        self.xb, self.yb = xb, yb
        self.reverse = stages is not None
        left, top, width, height = area
        for value, label in _ticks(xb, log_x):
            x, _ = self.xy(value, yb[0])
            _element(root, "line", x1=x, y1=top, x2=x, y2=top + height, **{"class": "grid"})
            _text(root, x, top + height + 17, label, text_anchor="middle")
        for value, label in _ticks(yb, log_y, stages):
            _, y = self.xy(xb[0], value)
            _element(root, "line", x1=left, y1=y, x2=left + width, y2=y, **{"class": "grid"})
            _text(root, left - 8, y + 4, label, text_anchor="end")
        _element(root, "rect", x=left, y=top, width=width, height=height, **{"class": "axis"})
        _text(root, left + width / 2, top + height + 39, xlabel, text_anchor="middle")
        center = top + height / 2
        _text(
            root,
            left - 56,
            center,
            ylabel,
            transform=f"rotate(-90 {left - 56} {center})",
            text_anchor="middle",
        )

    def xy(self, x, y):
        frac = _fraction(y, self.yb)
        return self.left + self.width * _fraction(x, self.xb), self.top + self.height * (
            frac if self.reverse else 1 - frac
        )

    def line(self, points, style="calc", color=None, fill=None):
        if points:
            attrs = {
                "class": style,
                "points": " ".join(
                    f"{x:.3f},{y:.3f}" for x, y in (self.xy(*point) for point in points)
                ),
            }
            if color:
                attrs["stroke"] = color
            if fill:
                attrs["fill"] = fill
            _element(self.root, "polygon" if fill else "polyline", **attrs)

    def mark(self, points, color):
        for point in points:
            x, y = self.xy(*point)
            _element(
                self.root, "circle", cx=x, cy=y, r=3.6, fill=color, stroke="white", stroke_width=0.7
            )


def _coords(points, x_key, y_key, log_y=False):
    coords = []
    for point in points:
        x, y = _number(point.get(x_key)), _number(point.get(y_key))
        if x is not None and y is not None and (not log_y or y > 0):
            coords.append((x, math.log10(y) if log_y else y))
    return coords


def _groups(points, key):
    if not key:
        return {None: points}
    groups = defaultdict(list)
    for point in points:
        value = point.get(key)
        if key == "T_C":
            value = _number(value)
            value = round(value, 1) if value is not None else None
        groups[value].append(point)
    return dict(sorted(groups.items(), key=lambda item: (item[0] is None, str(item[0]))))


def _legend(root, width, groups, key, caption):
    _text(root, 20, 46, caption)
    x, y = 20, 65
    for index, group in enumerate(groups):
        if group is None:
            continue
        label = f"{group:g} °C" if key == "T_C" else str(group)
        span = max(66, 24 + len(label) * 7)
        if x > 20 and x + span > width - 20:
            x, y = 20, y + 17
        _element(
            root, "rect", x=x, y=y - 8, width=10, height=8, fill=_PALETTE[index % len(_PALETTE)]
        )
        _text(root, x + 15, y, label)
        x += span
    return y + 12


def _overlay(
    title, width, height, xlabel, ylabel, datasets, *, log_y=False, color_key=None, badge=""
):
    root = _svg(width, height, title)
    top = _legend(root, width, datasets, color_key, "● Exp  ━ Calc")
    if badge:
        _text(root, width - 20, 46, badge, text_anchor="end")
    all_coords = [coord for exp, calc in datasets.values() for coord in [*exp, *calc]]
    plot = _Plot(
        root,
        (78, top, width - 108, max(1, height - top - 55)),
        _bounds([x for x, _ in all_coords]),
        _bounds([y for _, y in all_coords]),
        xlabel,
        ylabel,
        log_y=log_y,
    )
    for index, (exp, calc) in enumerate(datasets.values()):
        color = _PALETTE[index % len(_PALETTE)]
        plot.line(sorted(calc), color=color)
        plot.mark(exp, color)
    if not all_coords:
        _text(root, width / 2, top + 26, "No usable data", text_anchor="middle")
    return ET.tostring(root, encoding="unicode")


def render_vle_isotherm_svg(
    fit_result: dict[str, Any], *, title=None, width=760, height=460
) -> str:
    """Overlay temperature-specific VLE predictions and experimental pressures."""
    points = _groups(fit_result.get("parity_points") or [], "T_C")
    curves = _groups(fit_result.get("fitted_isotherms") or [], "T_C")
    datasets = {}
    for temp in sorted(points.keys() | curves.keys(), key=lambda value: (value is None, value)):
        exp = _coords(points.get(temp, []), "alpha", _PRESSURE[0], True)
        calc = _coords(
            [point for curve in curves.get(temp, []) for point in curve.get("points") or []],
            "alpha",
            "P_CO2_kPa",
            True,
        ) or _coords(points.get(temp, []), "alpha", _PRESSURE[1], True)
        datasets[temp] = exp, calc
    stats = summarize_fit_diagnostics(fit_result)["overall"]
    badge = f"AARD {_fmt(stats.get('aard_pct'))}%  |  R² {_fmt(stats.get('r2_log'))}"
    return _overlay(
        title or "VLE isotherms",
        width,
        height,
        _X_LABELS["alpha"],
        _SERIES["vle"].label,
        datasets,
        log_y=True,
        color_key="T_C",
        badge=badge,
    )


def render_xy_fit_svg(
    points,
    x_key,
    exp_key,
    calc_key,
    *,
    curve=None,
    curve_x_key=None,
    curve_y_key=None,
    log_y=False,
    color_key=None,
    title=None,
    xlabel="",
    ylabel="",
    width=760,
    height=420,
) -> str:
    """Plot experimental markers and corresponding calculated curves."""
    measured = _groups(points, color_key)
    fitted = _groups(curve if curve is not None else points, color_key)
    datasets = {}
    for key in dict.fromkeys([*measured, *fitted]):
        datasets[key] = (
            _coords(measured.get(key, []), x_key, exp_key, log_y),
            _coords(fitted.get(key, []), curve_x_key or x_key, curve_y_key or calc_key, log_y),
        )
    return _overlay(
        title or "Experimental comparison",
        width,
        height,
        xlabel or x_key,
        ylabel or exp_key,
        datasets,
        log_y=log_y,
        color_key=color_key,
    )


def render_parity_svg(
    points,
    exp_key,
    calc_key,
    *,
    log_scale=True,
    band_pct=15.0,
    color_key="T_C",
    title=None,
    xlabel="Experimental",
    ylabel="Calculated",
    width=560,
    height=480,
) -> str:
    """Plot paired measurements against y=x and a relative-error band."""
    raw = _coords(points, exp_key, calc_key)
    log_scale = log_scale and bool(raw) and all(min(x, y) > 0 for x, y in raw)
    groups = {}
    for key, group in _groups(points, color_key).items():
        coords = _coords(group, exp_key, calc_key)
        groups[key] = [(math.log10(x), math.log10(y)) for x, y in coords] if log_scale else coords
    bounds = _bounds([v for coords in groups.values() for point in coords for v in point])
    root = _svg(width, height, title or "Parity plot")
    top = _legend(root, width, groups, color_key, f"● Data  ━ y=x  – – ±{band_pct:g}%")
    size = max(1, min(width - 112, height - top - 55))
    plot = _Plot(
        root,
        ((width - size + 40) / 2, top, size, size),
        bounds,
        bounds,
        xlabel,
        ylabel,
        log_x=log_scale,
        log_y=log_scale,
    )
    lo, hi = bounds
    band = abs(_number(band_pct) or 0) / 100
    bands = []
    for factor in (1 - band, 1 + band):
        if log_scale and factor <= 0:
            bands.append([(lo, lo), (hi, lo)])
            continue
        if log_scale:
            shift = math.log10(factor)
            xs = sorted({lo, hi, max(lo, min(hi, lo - shift)), max(lo, min(hi, hi - shift))})
            bands.append([(x, max(lo, min(hi, x + shift))) for x in xs])
        else:
            xs = {lo, hi}
            if factor:
                xs.update(x for y in bounds if lo < (x := y / factor) < hi)
            if lo < 0 < hi:
                xs.add(0)
            bands.append([(x, max(lo, min(hi, x * factor))) for x in sorted(xs)])
    # Traverse the lower and upper boundaries in opposite directions.
    if not log_scale and lo < 0:
        xs = sorted({x for edge in bands for x, _ in edge})
        edges = [[max(lo, min(hi, x * f)) for f in (1 - band, 1 + band)] for x in xs]
        bands = [list(zip(xs, map(min, edges))), list(zip(xs, map(max, edges)))]
    plot.line(bands[0] + bands[1][::-1], style="band-fill", fill="#eaf2fa")
    for edge in bands:
        plot.line(edge, "ref band")
    plot.line([(lo, lo), (hi, hi)], "ref")
    for index, coords in enumerate(groups.values()):
        plot.mark(coords, _PALETTE[index % len(_PALETTE)])
    return ET.tostring(root, encoding="unicode")


def render_residual_svg(
    points,
    x_key,
    exp_key,
    calc_key,
    *,
    relative=True,
    color_key="T_C",
    ref_band=10.0,
    title=None,
    xlabel="CO2 Loading α",
    ylabel="Relative Residual (%)",
    width=760,
    height=340,
) -> str:
    """Plot signed residuals with a zero reference and symmetric error limits."""
    groups = {}
    for key, group in _groups(points, color_key).items():
        groups[key] = []
        for point in group:
            x = _number(point.get(x_key))
            delta, percent = _residual(_number(point.get(exp_key)), _number(point.get(calc_key)))
            error = percent if relative else delta
            if x is not None and error is not None:
                groups[key].append((x, error))
    if not relative and ylabel == "Relative Residual (%)":
        ylabel = "Residual (calculated − experimental)"
    coords = [point for group in groups.values() for point in group]
    band = abs(_number(ref_band) or 0)
    xb = _bounds([x for x, _ in coords])
    yb = _bounds([-band, band, *[y for _, y in coords]])
    root = _svg(width, height, title or "Residuals")
    top = _legend(root, width, groups, color_key, f"● Residual  ━ Zero  – – ±{band:g}")
    plot = _Plot(root, (78, top, width - 108, max(1, height - top - 55)), xb, yb, xlabel, ylabel)
    for error in (-band, band, 0):
        plot.line([(xb[0], error), (xb[1], error)], "ref band" if error else "ref")
    for index, group in enumerate(groups.values()):
        plot.mark(group, _PALETTE[index % len(_PALETTE)])
    return ET.tostring(root, encoding="unicode")


def render_column_profile_svg(
    col_fit_result: dict[str, Any], *, title=None, width=780, height=460
) -> str:
    """Plot temperature and gas composition with stage 1 at the top."""
    root = _svg(width, height, title or "Column stage profiles")
    eff = (col_fit_result.get("murphree_eff") or {}).get("CO2")
    _text(
        root,
        20,
        46,
        f"E_MV(CO₂) {_fmt(eff)}  |  Capture error {_fmt(col_fit_result.get('capture_err_pct'))}"
        f" pp  |  RMSE_T {_fmt(col_fit_result.get('rmse_T_C'))} °C  |  ● Exp  ━ Calc",
    )
    panel_width = width / 2 - 105
    for index, (series, points) in enumerate(_series(col_fit_result, "column")):
        exp = _coords(points, series.exp, "stage")
        calc = sorted(_coords(points, series.calc, "stage"), key=lambda point: point[1])
        stages = sorted({y for _, y in exp + calc})
        plot = _Plot(
            root,
            (78 + index * width / 2, 64, panel_width, height - 120),
            _bounds([x for x, _ in exp + calc]),
            _bounds(stages),
            series.label,
            "Stage",
            stages=stages,
        )
        plot.line(calc, color=_PALETTE[index])
        plot.mark(exp, _PALETTE[index])
    return ET.tostring(root, encoding="unicode")


def _comparison_rows(result):
    kind = _kind(result)
    for name, child in _children(result, kind).items():
        for row in _comparison_rows(child):
            yield {**row, "fit": name}
    yield from _rows(result, kind)


def render_fitting_comparison_csv(fit_result: dict[str, Any]) -> str:
    """Return one CSV row per property observation, including missing measurements."""
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out,
        fieldnames=[
            "fit",
            "series",
            "quantity",
            "stage",
            "T_C",
            "alpha",
            "wt_frac",
            "experimental",
            "calculated",
            "residual",
            "rel_err_pct",
        ],
    )
    writer.writeheader()
    writer.writerows(_comparison_rows(fit_result))
    return out.getvalue()


def _table_cell(value):
    if isinstance(value, (int, float)) or value is None:
        return _fmt(value)
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(_table_cell, row)) + " |" for row in rows)
    return lines


def _results(result, label=None):
    kind = _kind(result)
    yield label or kind, result
    for name, child in _children(result, kind).items():
        yield from _results(child, name)


def _uncertainty_lines(uncertainty):
    level = f"{uncertainty['confidence_level']:.0%} CI"
    fields = ("name", "value", "std_err", "ci_low", "ci_high")
    lines = []
    for key, heading in (("parameters", "Fitted parameters"), ("derived_parameters", "Derived parameters")):
        parameters = uncertainty.get(key)
        if parameters:
            columns = (*fields, "rel_se_pct") if key == "parameters" else fields
            headers = ["Parameter", "Estimate", "SE", f"{level} low", f"{level} high"]
            if key == "parameters":
                headers.append("Rel SE %")
            lines += [f"**{heading}**", ""] + _table(
                headers, [tuple(row.get(field) for field in columns) for row in parameters]
            ) + [""]
    lines += _table(
        ["AIC", "AICc", "BIC", "Condition number"],
        [tuple(uncertainty.get(key) for key in ("aic", "aicc", "bic", "condition_number"))],
    )
    lines.extend(f"\n- {_table_cell(warning)}" for warning in uncertainty.get("warnings", ()))
    return lines


def render_fitting_report_markdown(
    fit_result: dict[str, Any], *, svg_files=None, title=None
) -> str:
    """Build an Obsidian-compatible report with relative links to SVG artifacts."""
    parameters = []
    diagnoses = []
    temperatures = []
    stages = []
    outliers = []
    warnings = []
    for name, result in _results(fit_result):
        stats = summarize_fit_diagnostics(result)
        diagnoses.append((name, stats["overall"]))
        temperatures.extend((name, item["T_C"], item) for item in stats["by_temperature"])
        stages.extend((name, item["stage"], item) for item in stats["by_stage"])
        outliers.extend((name, item) for item in stats["outliers"])
        warnings.extend(result.get("warnings") or [])
        warnings.extend(result.get("quality_warnings") or [])
        child_keys = _children(result, _kind(result))
        for key, value in result.items():
            if key in (
                "component",
                "metrics",
                "warnings",
                "n_points",
                "curve",
                "points",
                "parity_points",
                "fitted_isotherms",
                "stage_comparison",
                "fit_details",
                "fit_reports",
                "system",
                "report_bundle",
                "validation",
                "quality_warnings",
                "uncertainty",
            ):
                continue
            if key not in child_keys and value is not None:
                parameters.append((name, key, value))
    metrics = [
        "n_points",
        "aard_pct",
        "bias_pct",
        "rmsle",
        "rmse",
        "r2_log",
        "r2",
        "max_rel_err_pct",
    ]
    labels = ["N", "AARD %", "Bias %", "RMSLE", "RMSE", "R² log", "R²", "Max err %"]
    lines = [f"# {title or 'Fitting comparison'}", "", "## Model assumptions and parameters", ""]
    lines += _table(["Fit", "Parameter", "Value"], parameters)
    uncertainties = [(name, result["uncertainty"]) for name, result in _results(fit_result)
                     if result.get("uncertainty")]
    if uncertainties:
        lines += ["", "## Parameter uncertainty & information criteria", ""]
        for name, uncertainty in uncertainties:
            lines += [f"### {name}", "", *_uncertainty_lines(uncertainty), ""]
    lines += ["", "## Error diagnostics", ""]
    lines += _table(
        ["Fit", *labels], [(name, *(m.get(key) for key in metrics)) for name, m in diagnoses]
    )
    for label, entries in (("Temperature (°C)", temperatures), ("Stage", stages)):
        if entries:
            fields = ("n_points", "aard_pct", "bias_pct", "max_rel_err_pct")
            lines += [""] + _table(
                ["Fit", label, "N", "AARD %", "Bias %", "Max err %"],
                [(name, value, *(m.get(key) for key in fields)) for name, value, m in entries],
            )
    if outliers:
        lines += ["", "### Outliers and largest residuals", ""] + _table(
            ["Fit", "Quantity", "Stage / T (°C)", "Exp", "Calc", "Residual", "Relative %"],
            [
                (
                    name,
                    r["quantity"],
                    r.get("stage", r.get("T_C")),
                    r["experimental"],
                    r["calculated"],
                    r["residual"],
                    r["rel_err_pct"],
                )
                for name, r in outliers
            ],
        )
    lines.extend(f"\n- {_table_cell(warning)}" for warning in dict.fromkeys(warnings))
    lines += ["", "## Comparison charts", ""]
    lines.extend(f"![{Path(name).stem.replace('_', ' ')}](./{name})" for name in svg_files or [])
    lines += ["", "## Experimental and calculated points", ""]
    fields = (
        "series",
        "stage",
        "T_C",
        "alpha",
        "wt_frac",
        "experimental",
        "calculated",
        "residual",
        "rel_err_pct",
    )
    lines += _table(
        [
            "Fit",
            "Series",
            "Stage",
            "T (°C)",
            "α",
            "Wt fraction",
            "Exp",
            "Calc",
            "Residual",
            "Relative %",
        ],
        [
            (row.get("fit", _kind(fit_result)), *(row.get(key) for key in fields))
            for row in _comparison_rows(fit_result)
        ],
    )
    kind = _kind(fit_result)
    comparisons = _comparison_names(_children(fit_result, kind)).values()
    lines += ["", "## Artifacts", ""]
    lines.extend(
        f"- {name}"
        for name in [
            "report.md",
            "fit_result.json",
            *comparisons,
            *(svg_files or []),
            "manifest.json",
        ]
    )
    return "\n".join(lines) + "\n"


def _charts(result, kind):
    uncertainty = result.get("uncertainty") or {}
    if _has_correlation(uncertainty):
        yield "param_correlation.svg", render_correlation_heatmap_svg(uncertainty)
    for series, points in _series(result, kind):
        if series.name == "vle":
            yield "vle_isotherms.svg", render_vle_isotherm_svg(result)
            yield (
                "vle_residuals.svg",
                render_residual_svg(points, series.x, series.exp, series.calc),
            )
        elif kind == "column":
            if series.name == "column_T":
                yield "column_profile.svg", render_column_profile_svg(result)
        else:
            curve = result.get("curve")
            yield (
                f"{series.name}_fit.svg",
                render_xy_fit_svg(
                    points,
                    series.x,
                    series.exp,
                    series.calc,
                    curve=curve,
                    curve_y_key="P_kPa" if series.name == "psat" else None,
                    xlabel=_X_LABELS[series.x],
                    ylabel=series.label,
                    title=series.label,
                    log_y=series.log,
                    color_key="T_C" if series.x == "alpha" else None,
                ),
            )
        parity_name = (
            f"column_parity_{series.name.removeprefix('column_')}"
            if kind == "column"
            else f"{series.name}_parity"
        )
        yield (
            f"{parity_name}.svg",
            render_parity_svg(
                points,
                series.exp,
                series.calc,
                log_scale=series.log,
                xlabel=f"Experimental {series.label}",
                ylabel=f"Calculated {series.label}",
            ),
        )


def _comparison_names(children):
    if len(children) > 1:
        return {name: f"{name}_comparison.csv" for name in children}
    return {next(iter(children), ""): "comparison.csv"}


def export_fitting_bundle(
    fit_result: dict[str, Any],
    output_dir: str | Path,
    *,
    title=None,
    raw_csv_map=None,
) -> dict[str, Any]:
    """Write a fit report, comparisons, and a SHA-256 manifest to an audit directory.

    Optional raw_csv_map values contain CSV text or bytes. Path values are read as bytes.
    """
    kind = _kind(fit_result)
    children = _children(fit_result, kind)
    comparisons = _comparison_names(children)
    files = {
        "fit_result.json": (json.dumps(fit_result, indent=2, ensure_ascii=False) + "\n").encode()
    }
    svg_names = []
    for name, result in (children or {"": fit_result}).items():
        if name and not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid fit name: {name!r}")
        csv_name = comparisons[name]
        files[csv_name] = render_fitting_comparison_csv(result).encode()
        for svg_name, svg in _charts(result, _kind(result)):
            if name and svg_name == "param_correlation.svg":
                svg_name = f"{name}_{svg_name}"
            elif kind == "solvent_import" and svg_name.startswith("vle_"):
                svg_name = name + svg_name[3:]
            files[svg_name] = svg.encode()
            svg_names.append(svg_name)
    raw_names = []
    for name, content in (raw_csv_map or {}).items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid raw CSV name: {name!r}")
        filename = f"raw_{name}.csv"
        if isinstance(content, Path):
            content = content.read_bytes()
        files[filename] = content.encode() if isinstance(content, str) else content
        raw_names.append(filename)
    report = render_fitting_report_markdown(fit_result, svg_files=svg_names, title=title)
    files["report.md"] = (report + "".join(f"- {name}\n" for name in raw_names)).encode()
    return _write_bundle(files, output_dir, kind)


def _write_bundle(files, output_dir, kind):
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chemsim_version": __version__,
        "fit_kind": kind,
        "files": [
            {
                "filename": name,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            for name, content in sorted(files.items())
        ],
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out_dir / name).write_bytes(content)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    names = sorted([*files, "manifest.json"])
    return {
        "output_dir": str(out_dir.resolve()),
        "files": names,
        "written_paths": [str(out_dir / name) for name in names],
        "manifest": manifest,
    }


def _has_correlation(uncertainty):
    return len((uncertainty.get("correlation_matrix") or {}).get("names", ())) >= 2


def render_correlation_heatmap_svg(uncertainty, *, title=None, width=480, height=440):
    """Render the fitted parameter correlations on a diverging scale."""
    if not _has_correlation(uncertainty):
        raise ValueError("At least two estimable parameters are required for a correlation heatmap.")
    matrix = uncertainty["correlation_matrix"]
    names = matrix["names"]
    title = title or "Parameter correlation"
    root = _svg(width, height, title)
    left, top = min(155, width * 0.33), 104
    cell = min(width - left - 12, height - top - 28) / len(names)
    for i, name in enumerate(names):
        x = left + (i + 0.5) * cell
        y = top + (i + 0.5) * cell
        _text(root, left - 6, y + 4, name, text_anchor="end", font_size=10)
        _text(root, x, top - 5, name, transform=f"rotate(-45 {x} {top - 5})", font_size=10)
        for j, value in enumerate(matrix["values"][i]):
            if value is None:
                fill, label = "#eeeeee", "–"
            else:
                target = (183, 27, 40) if value >= 0 else (31, 85, 161)
                rgb = tuple(round(255 + abs(value) * (v - 255)) for v in target)
                fill, label = "#{:02x}{:02x}{:02x}".format(*rgb), f"{value:.2f}"
            _element(root, "rect", x=left + j * cell, y=top + i * cell, width=cell,
                     height=cell, fill=fill, stroke="white")
            text_fill = "white" if value is not None and abs(value) > 0.7 else "#172033"
            _text(root, left + (j + 0.5) * cell, y + 4, label, text_anchor="middle",
                  style=f"font-size:{min(12, cell / 3)}px;fill:{text_fill}")
    _text(root, left, height - 10, "−1 blue    0 white    +1 red", font_size=11)
    return ET.tostring(root, encoding="unicode")


def render_model_comparison_svg(comparison_result, *, width=800, height=420):
    """Plot the selected criterion deltas and AARD alongside each model."""
    ranking = comparison_result["ranking"]
    criterion = comparison_result["criterion"]
    root = _svg(width, height, "VLE model comparison")
    if not ranking:
        _text(root, width / 2, height / 2, "No successful fits", text_anchor="middle")
    left = width * 0.25
    panel_width = (width - left) / 2
    row_height = (height - 90) / max(1, len(ranking))
    for i, row in enumerate(ranking):
        _text(root, left - 8, 76 + (i + 0.5) * row_height, row["label"], text_anchor="end", font_size=12)
    for j, (field, label) in enumerate((
        (f"delta_{criterion}", f"Δ{_criterion_label(criterion)}"), ("aard_pct", "AARD %"),
    )):
        x = left + j * panel_width
        maximum = max((row.get(field) or 0 for row in ranking), default=0) or 1
        _text(root, x, 60, label, font_weight="bold")
        for i, row in enumerate(ranking):
            y = 72 + (i + 0.5) * row_height
            value = row.get(field)
            bar = (panel_width - 76) * (value or 0) / maximum
            _element(root, "rect", x=x, y=y - 10, width=max(0, bar), height=20,
                     fill="#137d70" if i == 0 else "#93a7c1")
            _text(root, x + bar + 5, y + 4, _table_cell(value), font_size=12)
    return ET.tostring(root, encoding="unicode")


def _criterion_label(criterion):
    return "AICc" if criterion == "aicc" else criterion.upper()


def _best_fit(result):
    return result.get("models", {}).get(result.get("best_model_id"), {}).get("fit_result")


def render_model_comparison_markdown(comparison_result, *, svg_files=None, title=None):
    """Render model ranks and uncertainty for the selected fit."""
    criterion = comparison_result["criterion"]
    weight_criterion = comparison_result["weight_criterion"]
    lines = [f"# {title or 'VLE model comparison'}", "",
             f"Ranking by {_criterion_label(criterion)}. Akaike weights use {_criterion_label(weight_criterion)}.", ""]
    fields = ["rank", "label", "n_params", "aard_pct", "r2_log", "aic", "aicc", "delta_aicc"]
    headers = ["Rank", "Model", "k", "AARD %", "R² log", "AIC", "AICc", "ΔAICc"]
    if criterion != "aicc":
        fields.append(f"delta_{criterion}")
        headers.append(f"Δ{_criterion_label(criterion)}")
    lines += _table(
        [*headers, "Weight", "BIC"],
        [tuple(row.get(key) for key in (*fields, "akaike_weight", "bic"))
         for row in comparison_result["ranking"]],
    )
    lines.extend(f"\n- {_table_cell(warning)}" for warning in comparison_result["warnings"])
    best = _best_fit(comparison_result)
    if best and best.get("uncertainty"):
        lines += ["", "## Best model parameter uncertainty", "", *_uncertainty_lines(best["uncertainty"])]
    lines += ["", *(f"![{Path(name).stem.replace('_', ' ')}](./{name})" for name in svg_files or ())]
    return "\n".join(lines) + "\n"


def export_model_comparison_bundle(comparison_result, output_dir, *, title=None, raw_csv=None):
    """Write the model ranking, best-fit figures, and SHA-256 manifest."""
    charts = {"model_comparison.svg": render_model_comparison_svg(comparison_result)}
    best = _best_fit(comparison_result)
    if best:
        charts.update(
            (f"best_{name}", svg) for name, svg in _charts(best, _kind(best))
            if name in {"vle_isotherms.svg", "vle_parity.svg", "param_correlation.svg"}
        )
    files = {name: svg.encode() for name, svg in charts.items()}
    report = render_model_comparison_markdown(comparison_result, svg_files=charts, title=title)
    files["comparison_report.md"] = report.encode()
    files["model_comparison.json"] = (json.dumps(comparison_result, indent=2, ensure_ascii=False) + "\n").encode()
    csv_buffer = io.StringIO()
    fields = ["rank", "model_id", "label", "n_obs", "n_params", "dof", "aard_pct", "rmsle",
              "r2_log", "aic", "aicc", "bic", "delta_aic", "delta_aicc", "delta_bic", "akaike_weight"]
    writer = csv.DictWriter(csv_buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(comparison_result["ranking"])
    files["model_ranking.csv"] = csv_buffer.getvalue().encode()
    if raw_csv is not None:
        if isinstance(raw_csv, Path):
            raw_csv = raw_csv.read_bytes()
        files["raw_vle.csv"] = raw_csv.encode() if isinstance(raw_csv, str) else raw_csv
    return _write_bundle(files, output_dir, "vle_model_comparison")


def render_fitting_tui_summary(fit_result: dict[str, Any], *, max_rows=6) -> str:
    """Format diagnostics and a signed ASCII residual bar for the worst observations."""
    from rich.markup import escape

    diagnostics = summarize_fit_diagnostics(fit_result)
    lines = []
    for name, stats in (diagnostics["fits"] or {diagnostics["fit_kind"]: diagnostics}).items():
        metrics = stats["overall"]
        fields = (
            ("aard_pct", "AARD", "%"),
            ("bias_pct", "Bias", "%"),
            ("rmsle", "RMSLE", ""),
            ("rmse", "RMSE", ""),
            ("r2_log", "R2 log", ""),
            ("r2", "R2", ""),
            ("max_rel_err_pct", "Max error", "%"),
        )
        values = [f"N={metrics['n_points']}"]
        values.extend(
            f"{label}={_fmt(metrics[key])}{unit}" for key, label, unit in fields if key in metrics
        )
        lines.append(f"[bold]{escape(name)}[/bold]  " + "  ".join(values))
        for group in stats["by_temperature"]:
            lines.append(
                f"  {group['T_C']:g} °C  N={group['n_points']}  AARD={_fmt(group.get('aard_pct'))}%"
            )
        rows = stats["outliers"][: max(0, max_rows)]
        if rows:
            lines.append("  Experimental vs calculated")
        errors = [
            row["rel_err_pct"] if row["rel_err_pct"] is not None else row["residual"]
            for row in rows
        ]
        scales = {
            relative: max(
                (
                    abs(err)
                    for row, err in zip(rows, errors)
                    if (row["rel_err_pct"] is not None) == relative
                ),
                default=0,
            )
            or 1
            for relative in (True, False)
        }
        for row, error in zip(rows, errors):
            relative = row["rel_err_pct"] is not None
            size = math.ceil(abs(error) / scales[relative] * 4)
            left = "#" * size if error < 0 else ""
            right = "#" * size if error > 0 else ""
            bar = escape(f"[{left:>4}|{right:<4}]")
            unit = "%" if relative else ""
            location = " ".join(
                f"{label}={_fmt(row[key])}"
                for key, label in (("stage", "stage"), ("T_C", "T"), ("alpha", "α"))
                if key in row
            )
            lines.append(
                f"  {bar} {location}  {_fmt(row['experimental'])} vs {_fmt(row['calculated'])}"
                f"  {error:+.4g}{unit}"
            )
    return "\n".join(lines)
