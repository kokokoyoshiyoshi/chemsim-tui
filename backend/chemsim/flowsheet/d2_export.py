"""Lightweight D2 diagram (.d2 -> SVG/PNG) exporter for ChemSim flowsheets."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from chemsim.core.units import Pa_to_bar, W_to_MW
from chemsim.flowsheet.serialization import flowsheet_to_dict
from chemsim.flowsheet.solver import SimulationResult

_VALID_DIRECTIONS = {"right", "down", "left", "up"}

_UNIT_D2_STYLE: dict[str, tuple[str, str, str]] = {
    # unit_type: (shape, fill, stroke)
    "Absorber": ("cylinder", "#e0f2fe", "#0284c7"),
    "Column": ("cylinder", "#e0f2fe", "#0284c7"),
    "Stripper": ("cylinder", "#fee2e2", "#dc2626"),
    "HeatExchanger": ("hexagon", "#fef3c7", "#d97706"),
    "Heater": ("oval", "#dbeafe", "#2563eb"),
    "Pump": ("circle", "#dcfce7", "#16a34a"),
    "Compressor": ("circle", "#fce7f3", "#db2777"),
    "MultiStageCompressor": ("circle", "#fce7f3", "#be185d"),
    "Valve": ("diamond", "#ffedd5", "#ea580c"),
    "Flash": ("cylinder", "#f3e8ff", "#9333ea"),
    "DirectContactCooler": ("cylinder", "#e0f2fe", "#0369a1"),
    "WaterWash": ("cylinder", "#cffafe", "#0891b2"),
    "Reclaimer": ("cylinder", "#ffedd5", "#c2410c"),
    "Reactor": ("cylinder", "#fef3c7", "#b45309"),
    "Membrane": ("rectangle", "#ede9fe", "#7c3aed"),
    "Splitter": ("hexagon", "#fef9c3", "#ca8a04"),
    "Mixer": ("hexagon", "#fef9c3", "#ca8a04"),
    "SolventMakeup": ("package", "#ccfbf1", "#0d9488"),
    "Feed": ("parallelogram", "#e0f2fe", "#0369a1"),
    "Product": ("parallelogram", "#dcfce7", "#15803d"),
}


def _d2_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "u"
    if cleaned[0].isdigit():
        return f"u_{cleaned}"
    return cleaned


def _d2_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _as_flowsheet_dict(flowsheet: Any) -> dict[str, Any]:
    return flowsheet if isinstance(flowsheet, dict) else flowsheet_to_dict(flowsheet)


def _as_sim_dict(sim_result: SimulationResult | dict[str, Any] | None) -> dict[str, Any] | None:
    if sim_result is None:
        return None
    if isinstance(sim_result, dict):
        return sim_result
    return {
        "converged": bool(sim_result.converged),
        "iterations": int(sim_result.iterations),
        "max_rel_error": float(sim_result.max_rel_error),
        "tear_streams": list(sim_result.tear_streams),
        "kpis": dict(sim_result.kpis),
        "streams": {k: s.to_summary_dict() for k, s in sim_result.streams.items()},
        "unit_results": dict(sim_result.unit_results),
        "unit_warnings": dict(sim_result.unit_warnings),
    }


def _unit_label(unit: dict[str, Any], u_res: dict[str, Any] | None) -> str:
    name = str(unit.get("name", "Unit"))
    u_type = str(unit.get("unit_type", "Unit"))
    params = unit.get("params", {}) or {}
    res = u_res or {}

    is_rb = u_type in ("Absorber", "Stripper", "Column") and params.get("stage_model") == "rate_based"
    type_tag = f"{u_type} · RB" if is_rb else u_type
    lines = [name, f"({type_tag})"]

    if u_type in ("Absorber", "Stripper", "Column"):
        if res.get("co2_capture_rate") is not None:
            lines.append(f"Cap: {float(res['co2_capture_rate']) * 100.0:.1f}%")
        if res.get("has_reboiler") and res.get("Q_reb_W") is not None:
            lines.append(f"Q_reb: {W_to_MW(float(res['Q_reb_W'])):.2f} MW")
        if res.get("max_T_C") is not None:
            lines.append(f"T_max: {float(res['max_T_C']):.1f} °C")
        stage_duties = params.get("stage_duties")
        if isinstance(stage_duties, dict) and stage_duties:
            ic_kw = sum(float(v) for v in stage_duties.values()) * 1.0e-3
            lines.append(f"IC: {ic_kw:.0f} kW")
        hyd = res.get("hydraulics")
        if isinstance(hyd, dict):
            lines.append(
                f"Flood: {float(hyd.get('max_flooding_pct', 0.0)):.1f}% | "
                f"ΔP: {float(hyd.get('total_dP_kPa', 0.0)):.2f} kPa"
            )
    elif u_type == "HeatExchanger" and res.get("duty_MW") is not None:
        lines.append(f"Q: {float(res['duty_MW']):.2f} MW")
    elif u_type == "Heater" and res.get("duty_kW") is not None:
        lines.append(f"Q: {float(res['duty_kW']):.0f} kW")
    elif u_type in ("Pump", "Compressor", "MultiStageCompressor") and res.get("work_kW") is not None:
        lines.append(f"W: {float(res['work_kW']):.2f} kW")
    elif u_type == "Membrane" and res.get("co2_recovery_pct") is not None:
        lines.append(f"CO2 Rec: {float(res['co2_recovery_pct']):.1f}%")
    elif u_type in ("DirectContactCooler", "WaterWash", "Reclaimer", "Reactor") and res.get("duty_kW") is not None:
        lines.append(f"Q: {float(res['duty_kW']):.1f} kW")
    elif u_type == "Splitter" and isinstance(params.get("splits"), dict):
        splits_txt = "/".join(f"{float(v) * 100.0:.0f}%" for v in params["splits"].values())
        lines.append(f"Split: {splits_txt}")
    elif u_type in ("Feed", "Product") and res.get("T_C") is not None:
        lines.append(f"{float(res['T_C']):.1f} °C | {float(res.get('P_bar', 1.0)):.2f} bar")
    elif u_type == "Feed" and params.get("P") is not None:
        lines.append(f"{Pa_to_bar(float(params['P'])):.2f} bar")

    return "\n".join(lines)


def _edge_label(
    conn: dict[str, Any],
    stream_summary: dict[str, Any] | None,
    include_details: bool,
) -> str:
    s_name = str(conn.get("stream_name", ""))
    prefix = "↺ " if conn.get("is_tear") else ""
    if not include_details or not stream_summary:
        return f"{prefix}{s_name}".strip()

    parts = [f"{prefix}{s_name}".strip()]
    t_c = stream_summary.get("T_C")
    alpha = stream_summary.get("co2_loading")
    flow = stream_summary.get("total_molar_flow")
    if isinstance(t_c, (int, float)):
        parts.append(f"{float(t_c):.1f}°C")
    if isinstance(alpha, (int, float)):
        parts.append(f"α={float(alpha):.2f}")
    elif isinstance(flow, (int, float)):
        parts.append(f"{float(flow):.1f} mol/s")
    return " | ".join(parts)


def flowsheet_to_d2(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any] | None = None,
    *,
    direction: str = "right",
    include_summary: bool = True,
    include_stream_details: bool = True,
) -> str:
    """Convert a ChemSim Flowsheet (and optional SimulationResult) into D2 diagram source."""
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(f"Unsupported D2 direction '{direction}'. Valid: {sorted(_VALID_DIRECTIONS)}")

    fs_dict = _as_flowsheet_dict(flowsheet)
    sim_dict = _as_sim_dict(sim_result)

    units = fs_dict.get("units", [])
    conns = fs_dict.get("connections", [])
    unit_results = (sim_dict or {}).get("unit_results", {}) or {}
    streams = (sim_dict or {}).get("streams", {}) or {}

    fs_name = str(fs_dict.get("name", "ChemSim Flowsheet"))
    sys_id = str(fs_dict.get("chemical_system_id", "—"))
    thermo = str(fs_dict.get("property_package", "kent_eisenberg"))

    out: list[str] = [
        "# Generated by ChemSim D2 Exporter",
        f"direction: {direction}",
        "",
    ]

    if include_summary:
        kpis = (sim_dict or {}).get("kpis", {}) or {}
        md_lines = [
            f"### {fs_name}",
            f"- System: `{sys_id}` | Thermo: `{thermo}`",
            f"- Units: **{len(units)}** | Streams: **{len(conns)}**",
        ]
        if sim_dict is not None:
            conv = bool(sim_dict.get("converged", False))
            iters = sim_dict.get("iterations", 0)
            cap = kpis.get("co2_capture_rate_pct")
            srd = kpis.get("specific_reboiler_duty_GJ_per_tCO2")
            qreb = kpis.get("reboiler_duty_MW")
            ic_mw = kpis.get("intercooling_duty_MW")
            md_lines.append(f"- Status: **{'Converged' if conv else 'Not converged'}** ({iters} iter)")
            if isinstance(cap, (int, float)):
                md_lines.append(f"- CO2 Capture: **{float(cap):.2f}%**")
            if isinstance(srd, (int, float)):
                md_lines.append(f"- Specific Reboiler Duty: **{float(srd):.3f} GJ/tCO2**")
            if isinstance(qreb, (int, float)):
                md_lines.append(f"- Reboiler Duty: **{float(qreb):.3f} MW**")
            if isinstance(ic_mw, (int, float)) and abs(float(ic_mw)) > 1.0e-6:
                md_lines.append(f"- Intercooling Duty: **{float(ic_mw):.3f} MW**")

        out.append("summary: |md")
        for ml in md_lines:
            out.append(f"  {ml}")
        out.append("|")
        out.append("summary.style: {")
        out.append('  fill: "#f8fafc"')
        out.append('  stroke: "#64748b"')
        out.append("  border-radius: 8")
        out.append("}")
        out.append("")

    out.append(f'pfd: "{_d2_escape(fs_name)}" {{')
    out.append('  style.fill: "#ffffff"')
    out.append('  style.stroke: "#cbd5e1"')
    out.append("  style.border-radius: 10")
    out.append("")

    unit_ids: dict[str, str] = {}
    used_ids: set[str] = set()
    for u in units:
        u_name = str(u.get("name", "Unit"))
        u_type = str(u.get("unit_type", "Unit"))
        base_id = _d2_id(u_name)
        uid = base_id
        suffix = 2
        while uid in used_ids:
            uid = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(uid)
        unit_ids[u_name] = uid

        shape, fill, stroke = _UNIT_D2_STYLE.get(u_type, ("rectangle", "#f1f5f9", "#475569"))
        label = _d2_escape(_unit_label(u, unit_results.get(u_name)))
        out.append(f'  {uid}: "{label}" {{')
        out.append(f"    shape: {shape}")
        out.append(f'    style.fill: "{fill}"')
        out.append(f'    style.stroke: "{stroke}"')
        out.append("    style.stroke-width: 2")
        out.append("  }")

    if conns:
        out.append("")
    for conn in conns:
        f_unit = str(conn.get("from_unit", ""))
        t_unit = str(conn.get("to_unit", ""))
        if f_unit not in unit_ids or t_unit not in unit_ids:
            continue
        s_name = str(conn.get("stream_name", ""))
        lbl = _d2_escape(_edge_label(conn, streams.get(s_name), include_stream_details))
        if conn.get("is_tear"):
            out.append(f'  {unit_ids[f_unit]} -> {unit_ids[t_unit]}: "{lbl}" {{')
            out.append('    style.stroke: "#d97706"')
            out.append("    style.stroke-dash: 5")
            out.append("    style.stroke-width: 2")
            out.append("  }")
        else:
            out.append(f'  {unit_ids[f_unit]} -> {unit_ids[t_unit]}: "{lbl}"')

    out.append("}")
    out.append("")
    return "\n".join(out)


def is_d2_installed() -> bool:
    """Return True if the ``d2`` CLI binary is available on PATH."""
    return shutil.which("d2") is not None


def render_d2_file(
    d2_path: str | Path,
    output_image_path: str | Path,
    *,
    layout: str = "elk",
    theme: int = 0,
    sketch: bool = False,
) -> Path:
    """Invoke the ``d2`` CLI binary to render a ``.d2`` file to SVG or PNG."""
    d2_bin = shutil.which("d2")
    if d2_bin is None:
        raise FileNotFoundError(
            "D2 CLI binary ('d2') is not installed on PATH. "
            "Install it with: curl -fsSL https://d2lang.com/install.sh | sh -s --"
        )
    out_img = Path(output_image_path)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cmd = [d2_bin, "--layout", str(layout), "--theme", str(int(theme))]
    if sketch:
        cmd.append("--sketch")
    cmd.extend([str(d2_path), str(out_img)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"d2 render failed (exit {proc.returncode}): {proc.stderr.strip()}")
    return out_img


def export_d2(
    output_path: str | Path,
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any] | None = None,
    *,
    direction: str = "right",
    include_summary: bool = True,
    include_stream_details: bool = True,
    render_format: str | None = None,
    layout: str = "elk",
    theme: int = 0,
    sketch: bool = False,
) -> dict[str, Any]:
    """Export a flowsheet to ``.d2`` and optionally render SVG/PNG via the ``d2`` binary."""
    d2_source = flowsheet_to_d2(
        flowsheet,
        sim_result,
        direction=direction,
        include_summary=include_summary,
        include_stream_details=include_stream_details,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ext = out.suffix.lower()
    fmt = render_format.lower() if render_format else (ext.lstrip(".") if ext in (".svg", ".png") else None)

    if fmt in ("svg", "png"):
        d2_file = out.with_suffix(".d2")
        d2_file.write_text(d2_source, encoding="utf-8")
        img_file = out if ext == f".{fmt}" else out.with_suffix(f".{fmt}")
        rendered_path = render_d2_file(d2_file, img_file, layout=layout, theme=theme, sketch=sketch)
        return {
            "d2_path": str(d2_file),
            "rendered_path": str(rendered_path),
            "rendered": True,
            "d2_installed": True,
        }

    out.write_text(d2_source, encoding="utf-8")
    return {
        "d2_path": str(out),
        "rendered_path": None,
        "rendered": False,
        "d2_installed": is_d2_installed(),
    }


def render_d2_to_svg_string(
    d2_source: str,
    *,
    layout: str = "elk",
    theme: int = 0,
    sketch: bool = False,
) -> str | None:
    """Render D2 source text directly into an SVG string if ``d2`` binary is installed."""
    if not is_d2_installed():
        return None
    with tempfile.TemporaryDirectory() as tmp_dir:
        d2_p = Path(tmp_dir) / "diagram.d2"
        svg_p = Path(tmp_dir) / "diagram.svg"
        d2_p.write_text(d2_source, encoding="utf-8")
        render_d2_file(d2_p, svg_p, layout=layout, theme=theme, sketch=sketch)
        return svg_p.read_text(encoding="utf-8")
