"""Export ChemSim flowsheets and simulation results to Obsidian Canvas (.canvas, JSON Canvas 1.0)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chemsim.core.units import K_to_C, Pa_to_bar, W_to_MW, W_to_kW
from chemsim.flowsheet.serialization import flowsheet_to_dict
from chemsim.flowsheet.solver import SimulationResult

_VALID_SIDES = {"top", "right", "bottom", "left"}

_UNIT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "Absorber": (280, 255),
    "Stripper": (280, 255),
    "Column": (280, 255),
    "Feed": (240, 145),
    "Product": (240, 145),
    "HeatExchanger": (255, 175),
}
_DEFAULT_UNIT_DIMENSIONS: tuple[int, int] = (250, 165)

_UNIT_PRESET_COLORS: dict[str, str] = {
    "Absorber": "5",  # cyan
    "Column": "5",
    "Stripper": "1",  # red
    "HeatExchanger": "2",  # orange
    "Valve": "2",
    "Pump": "4",  # green
    "Compressor": "6",  # purple
    "MultiStageCompressor": "6",
    "DirectContactCooler": "5",
    "WaterWash": "5",
    "Reclaimer": "2",
    "Reactor": "3",
    "Membrane": "6",
    "Product": "4",
    "SolventMakeup": "4",
    "Feed": "5",
    "Splitter": "3",  # yellow
    "Mixer": "3",
    "Flash": "6",  # purple
}


def _slugify(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw.strip()).strip("-")
    return cleaned or "item"


def _as_flowsheet_dict(flowsheet: Any) -> dict[str, Any]:
    if isinstance(flowsheet, dict):
        return flowsheet
    return flowsheet_to_dict(flowsheet)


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
        "mass_balance": dict(sim_result.mass_balance),
        "energy_balance": dict(sim_result.energy_balance),
        "streams": {k: s.to_summary_dict() for k, s in sim_result.streams.items()},
        "unit_results": dict(sim_result.unit_results),
        "unit_warnings": dict(sim_result.unit_warnings),
    }


def _unit_color(unit_type: str, params: dict[str, Any]) -> str:
    if unit_type == "Heater":
        t_out = params.get("T_out")
        if isinstance(t_out, (int, float)) and float(t_out) < 350.0:
            return "5"  # cooler -> cyan
        return "1"  # heater -> red
    return _UNIT_PRESET_COLORS.get(unit_type, "5")


def _port_side(unit_type: str, port: str, direction: str) -> str:
    if unit_type in ("Absorber", "Stripper", "Column"):
        if port == "vapor_out":
            return "top"
        if port == "liquid_out":
            return "bottom"
        if port in ("liquid_feed", "liquid_feed_2", "vapor_feed"):
            return "left"
    if unit_type == "HeatExchanger":
        if port in ("cold_in", "hot_out"):
            return "left"
        if port in ("cold_out", "hot_in"):
            return "right"
    if unit_type == "Flash":
        if port == "vapor":
            return "top"
        if port == "liquid":
            return "bottom"
        return "left"
    side = "right" if direction == "out" else "left"
    return side if side in _VALID_SIDES else "right"


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.{digits}f}{suffix}"
    return "—"


def _format_unit_markdown(
    unit: dict[str, Any],
    unit_result: dict[str, Any] | None,
    warnings: list[str] | None,
) -> str:
    name = str(unit.get("name", "Unit"))
    u_type = str(unit.get("unit_type", "Unit"))
    params = unit.get("params", {}) or {}
    res = unit_result or {}

    subtitle = (
        f"*{u_type} · Rate-Based*"
        if u_type in ("Absorber", "Stripper", "Column") and params.get("stage_model") == "rate_based"
        else f"*{u_type}*"
    )
    lines: list[str] = [f"### {name}", subtitle, ""]

    if u_type in ("Absorber", "Stripper", "Column"):
        n_stages = params.get("n_stages", "—")
        p_top = params.get("P_top")
        p_bot = params.get("P_bot")
        if p_top is not None and p_bot is not None:
            lines.append(
                f"- Stages: **{n_stages}** | P: `{Pa_to_bar(float(p_top)):.2f}..{Pa_to_bar(float(p_bot)):.2f} bar`"
            )
        else:
            lines.append(f"- Stages: **{n_stages}**")

        internals = params.get("internals")
        if isinstance(internals, dict) and internals.get("spec_id"):
            d_m = internals.get("diameter_m")
            h_m = internals.get("height_m")
            size_txt = f" ({d_m}m × {h_m}m)" if d_m and h_m else ""
            lines.append(f"- Internals: `{internals['spec_id']}`{size_txt}")

        stage_duties = params.get("stage_duties")
        if isinstance(stage_duties, dict) and stage_duties:
            ic_kw = sum(float(v) for v in stage_duties.values()) * 1e-3
            stages_txt = ", ".join(f"Stg {k}" for k in sorted(stage_duties.keys()))
            lines.append(f"- Intercooling ({stages_txt}): `{ic_kw:.1f} kW`")

        if params.get("has_reboiler") and params.get("reboiler_duty") is not None:
            lines.append(f"- Reboiler spec: `{W_to_MW(float(params['reboiler_duty'])):.3f} MW`")
        if params.get("has_condenser") and params.get("condenser_temp") is not None:
            lines.append(f"- Condenser T: `{K_to_C(float(params['condenser_temp'])):.1f} °C`")

        if res:
            if res.get("co2_capture_rate") is not None:
                lines.append(f"- **Capture**: `{float(res['co2_capture_rate']) * 100.0:.2f}%`")
            if res.get("has_reboiler") and res.get("Q_reb_W") is not None:
                lines.append(f"- **Q_reb**: `{W_to_MW(float(res['Q_reb_W'])):.3f} MW`")
            if res.get("max_T_C") is not None:
                lines.append(f"- **T_max**: `{float(res['max_T_C']):.1f} °C`")
            hyd = res.get("hydraulics")
            if isinstance(hyd, dict):
                lines.append(
                    f"- **Hydraulics**: flood `{float(hyd.get('max_flooding_pct', 0.0)):.1f}%`, "
                    f"ΔP `{float(hyd.get('total_dP_kPa', 0.0)):.2f} kPa`"
                )

    elif u_type == "Feed":
        t_k = params.get("T")
        p_pa = params.get("P")
        flows = params.get("molar_flows", {}) or {}
        tot = sum(float(v) for v in flows.values())
        if t_k is not None and p_pa is not None:
            lines.append(f"- T: `{K_to_C(float(t_k)):.1f} °C` | P: `{Pa_to_bar(float(p_pa)):.2f} bar`")
        lines.append(f"- Total Flow: `{tot:.2f} mol/s`")
        top_comps = sorted(
            ((k, float(v)) for k, v in flows.items() if float(v) > 1e-6),
            key=lambda kv: kv[1],
            reverse=True,
        )[:3]
        if top_comps:
            lines.append("- " + ", ".join(f"{k}: {v:.1f}" for k, v in top_comps))

    elif u_type == "Product":
        if res.get("T_C") is not None and res.get("P_bar") is not None:
            lines.append(f"- T: `{float(res['T_C']):.1f} °C` | P: `{float(res['P_bar']):.2f} bar`")
        if res.get("total_molar_flow") is not None:
            lines.append(f"- Flow: `{float(res['total_molar_flow']):.2f} mol/s`")
        if res.get("co2_loading") is not None:
            lines.append(f"- α_CO2: `{float(res['co2_loading']):.3f}`")

    elif u_type == "HeatExchanger":
        if params.get("dT_min") is not None:
            lines.append(f"- Spec ΔT_min: `{float(params['dT_min']):.1f} K`")
        if res.get("duty_MW") is not None:
            lines.append(f"- **Duty**: `{float(res['duty_MW']):.3f} MW`")
        dt_hot = res.get("dT_hot_end_K")
        dt_cold = res.get("dT_cold_end_K")
        if isinstance(dt_hot, (int, float)) and isinstance(dt_cold, (int, float)):
            lines.append(f"- **ΔT_min**: `{min(float(dt_hot), float(dt_cold)):.1f} K`")

    elif u_type == "Heater":
        if params.get("T_out") is not None:
            lines.append(f"- T_out: `{K_to_C(float(params['T_out'])):.1f} °C`")
        if res.get("duty_kW") is not None:
            lines.append(f"- **Duty**: `{float(res['duty_kW']):.1f} kW`")

    elif u_type in ("Pump", "Compressor", "Valve"):
        if params.get("P_out") is not None:
            lines.append(f"- P_out: `{Pa_to_bar(float(params['P_out'])):.2f} bar`")
        if res.get("work_kW") is not None:
            lines.append(f"- **Work**: `{float(res['work_kW']):.2f} kW`")

    elif u_type == "Splitter":
        splits = params.get("splits", {}) or {}
        if splits:
            lines.append(
                "- Splits: " + ", ".join(f"{k}: `{float(v) * 100.0:.0f}%`" for k, v in splits.items())
            )

    elif u_type == "SolventMakeup":
        amine = params.get("amine_component", "Amine")
        target = params.get("target_amine_mol_s")
        wt = params.get("target_amine_wt_frac")
        if target is not None:
            lines.append(f"- Target {amine}: `{float(target):.2f} mol/s`")
        if wt is not None:
            lines.append(f"- Target wt%: `{float(wt) * 100.0:.1f} wt%`")

    elif u_type == "Flash":
        lines.append(f"- Spec: `{params.get('spec', 'adiabatic')}`")
        if res.get("T_C") is not None:
            lines.append(f"- T: `{float(res['T_C']):.1f} °C`")

    if warnings:
        lines.append(f"- ⚠ {warnings[0]}")

    return "\n".join(lines).strip()


def _format_summary_markdown(
    fs_dict: dict[str, Any],
    sim_dict: dict[str, Any] | None,
) -> str:
    name = str(fs_dict.get("name", "ChemSim Flowsheet"))
    sys_id = str(fs_dict.get("chemical_system_id", "—"))
    thermo = str(fs_dict.get("property_package", "kent_eisenberg"))
    units = fs_dict.get("units", [])
    conns = fs_dict.get("connections", [])

    lines = [
        f"## {name}",
        f"- System: `{sys_id}` | Thermo: `{thermo}` | Units: **{len(units)}** | Streams: **{len(conns)}**",
        "",
    ]

    if not sim_dict:
        lines.append("_Topology only (no simulation results attached)._")
        return "\n".join(lines)

    kpis = sim_dict.get("kpis", {}) or {}
    converged = bool(sim_dict.get("converged", False))
    iters = sim_dict.get("iterations", 0)
    status = f"Converged ({iters} iter)" if converged else f"Not converged (err={sim_dict.get('max_rel_error', 0):.2e})"
    tears = ", ".join(sim_dict.get("tear_streams", [])) or "None"

    lines.extend(
        [
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Status | {status} |",
            f"| CO₂ Capture | {_fmt_num(kpis.get('co2_capture_rate_pct'), 2, ' %')} |",
            f"| Specific Reboiler Duty | {_fmt_num(kpis.get('specific_reboiler_duty_GJ_per_tCO2'), 3, ' GJ/tCO₂')} |",
            f"| Reboiler Duty | {_fmt_num(kpis.get('reboiler_duty_MW'), 3, ' MW')} |",
        ]
    )
    ic_mw = kpis.get("intercooling_duty_MW")
    if isinstance(ic_mw, (int, float)) and abs(float(ic_mw)) > 1e-6:
        lines.append(f"| Intercooling Duty | {float(ic_mw):.3f} MW |")

    lines.extend(
        [
            f"| Lean / Rich Loading | {_fmt_num(kpis.get('lean_loading'), 3)} / {_fmt_num(kpis.get('rich_loading'), 3)} |",
            f"| Absorber Peak Temp | {_fmt_num(kpis.get('absorber_max_T_C'), 1, ' °C')} |",
            f"| Mass / Energy Rel Err | `{float(kpis.get('mass_balance_rel_error', 0.0)):.2e}` / `{float(kpis.get('energy_balance_rel_error', 0.0)):.2e}` |",
            f"| Tear Streams | `{tears}` |",
        ]
    )
    return "\n".join(lines)


def _format_stream_table_markdown(sim_dict: dict[str, Any]) -> str:
    streams = sim_dict.get("streams", {}) or {}
    lines = [
        "### Stream Summary",
        "",
        "| Stream | T (°C) | P (bar) | V frac | Flow (mol/s) | Mass (kg/s) | α_CO2 | pH |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_name in sorted(streams.keys()):
        st = streams[s_name]
        lines.append(
            f"| `{s_name}` | {_fmt_num(st.get('T_C'), 1)} | {_fmt_num(st.get('P_bar'), 2)} | "
            f"{_fmt_num(st.get('vapor_fraction'), 3)} | {_fmt_num(st.get('total_molar_flow'), 2)} | "
            f"{_fmt_num(st.get('mass_flow'), 3)} | {_fmt_num(st.get('co2_loading'), 3)} | "
            f"{_fmt_num(st.get('pH'), 2)} |"
        )
    return "\n".join(lines)


def _format_edge_label(conn: dict[str, Any], stream_summary: dict[str, Any] | None) -> str:
    s_name = str(conn.get("stream_name", ""))
    prefix = "↺ " if conn.get("is_tear") else ""
    if not stream_summary:
        return f"{prefix}{s_name}".strip()

    t_c = stream_summary.get("T_C")
    alpha = stream_summary.get("co2_loading")
    flow = stream_summary.get("total_molar_flow")
    parts = [f"{prefix}{s_name}".strip()]
    if isinstance(t_c, (int, float)):
        parts.append(f"{float(t_c):.1f}°C")
    if isinstance(alpha, (int, float)):
        parts.append(f"α={float(alpha):.2f}")
    elif isinstance(flow, (int, float)):
        parts.append(f"{float(flow):.1f} mol/s")
    return " · ".join(parts)


def flowsheet_to_obsidian_canvas(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any] | None = None,
    *,
    include_summary_card: bool = True,
    include_stream_table_card: bool = False,
    include_pfd_group: bool = True,
    x_scale: float = 2.6,
    y_scale: float = 2.1,
) -> dict[str, Any]:
    """Convert a ChemSim Flowsheet (and optional SimulationResult) into a JSON Canvas 1.0 dict."""
    fs_dict = _as_flowsheet_dict(flowsheet)
    sim_dict = _as_sim_dict(sim_result)

    units = fs_dict.get("units", [])
    conns = fs_dict.get("connections", [])
    unit_results = (sim_dict or {}).get("unit_results", {}) or {}
    unit_warnings = (sim_dict or {}).get("unit_warnings", {}) or {}
    streams = (sim_dict or {}).get("streams", {}) or {}

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    unit_node_ids: dict[str, str] = {}
    unit_types: dict[str, str] = {}
    used_ids: set[str] = set()

    min_x: int | None = None
    min_y: int | None = None
    max_x: int | None = None
    max_y: int | None = None

    unit_nodes: list[dict[str, Any]] = []
    for u in units:
        u_name = str(u.get("name", "Unit"))
        u_type = str(u.get("unit_type", "Unit"))
        pos = u.get("position", {}) or {}
        w, h = _UNIT_DIMENSIONS.get(u_type, _DEFAULT_UNIT_DIMENSIONS)
        x = int(round(float(pos.get("x", 0.0)) * x_scale))
        y = int(round(float(pos.get("y", 0.0)) * y_scale))

        base_id = f"unit-{_slugify(u_name)}"
        node_id = base_id
        suffix = 2
        while node_id in used_ids:
            node_id = f"{base_id}-{suffix}"
            suffix += 1
        used_ids.add(node_id)

        unit_node_ids[u_name] = node_id
        unit_types[u_name] = u_type

        text = _format_unit_markdown(u, unit_results.get(u_name), unit_warnings.get(u_name))
        node = {
            "id": node_id,
            "type": "text",
            "x": x,
            "y": y,
            "width": int(w),
            "height": int(h),
            "color": _unit_color(u_type, u.get("params", {}) or {}),
            "text": text,
        }
        unit_nodes.append(node)

        min_x = x if min_x is None else min(min_x, x)
        min_y = y if min_y is None else min(min_y, y)
        max_x = (x + w) if max_x is None else max(max_x, x + w)
        max_y = (y + h) if max_y is None else max(max_y, y + h)

    anchor_x = min_x if min_x is not None else 0
    anchor_top = min_y if min_y is not None else 0
    anchor_bottom = max_y if max_y is not None else 400
    span_x = (max_x - min_x) if (min_x is not None and max_x is not None) else 960

    if include_pfd_group and unit_nodes and min_x is not None and min_y is not None and max_x is not None and max_y is not None:
        used_ids.add("group-pfd")
        nodes.append(
            {
                "id": "group-pfd",
                "type": "group",
                "x": int(min_x - 70),
                "y": int(min_y - 70),
                "width": int((max_x - min_x) + 140),
                "height": int((max_y - min_y) + 130),
                "label": f"PFD — {fs_dict.get('name', 'ChemSim Flowsheet')}",
            }
        )

    if include_summary_card:
        used_ids.add("card-summary")
        sum_w = 640
        sum_h = 335 if sim_dict else 155
        sum_y = (anchor_top - 70 - sum_h - 60) if include_pfd_group else (anchor_top - sum_h - 60)
        sum_x = (anchor_x - 70) if include_pfd_group else anchor_x
        nodes.append(
            {
                "id": "card-summary",
                "type": "text",
                "x": int(sum_x),
                "y": int(sum_y),
                "width": int(sum_w),
                "height": int(sum_h),
                "color": "6",
                "text": _format_summary_markdown(fs_dict, sim_dict),
            }
        )

    nodes.extend(unit_nodes)

    if include_stream_table_card and streams:
        used_ids.add("card-streams")
        tbl_w = int(max(980, min(1480, span_x + (140 if include_pfd_group else 0))))
        tbl_h = int(max(220, 140 + 34 * len(streams)))
        tbl_x = (anchor_x - 70) if include_pfd_group else anchor_x
        tbl_y = (anchor_bottom + 60 + 60) if include_pfd_group else (anchor_bottom + 60)
        nodes.append(
            {
                "id": "card-streams",
                "type": "text",
                "x": int(tbl_x),
                "y": int(tbl_y),
                "width": tbl_w,
                "height": tbl_h,
                "text": _format_stream_table_markdown(sim_dict or {}),
            }
        )

    for idx, conn in enumerate(conns):
        from_unit = str(conn.get("from_unit", ""))
        to_unit = str(conn.get("to_unit", ""))
        if from_unit not in unit_node_ids or to_unit not in unit_node_ids:
            continue

        s_name = str(conn.get("stream_name", f"S{idx + 1}"))
        edge_id = f"edge-{idx + 1}-{_slugify(s_name)}"
        while edge_id in used_ids:
            edge_id = f"{edge_id}-{idx + 1}"
        used_ids.add(edge_id)

        edge: dict[str, Any] = {
            "id": edge_id,
            "fromNode": unit_node_ids[from_unit],
            "fromSide": _port_side(unit_types[from_unit], str(conn.get("from_port", "out")), "out"),
            "fromEnd": "none",
            "toNode": unit_node_ids[to_unit],
            "toSide": _port_side(unit_types[to_unit], str(conn.get("to_port", "in")), "in"),
            "toEnd": "arrow",
            "label": _format_edge_label(conn, streams.get(s_name)),
        }
        if conn.get("is_tear"):
            edge["color"] = "2"
        edges.append(edge)

    return {"nodes": nodes, "edges": edges}


def export_obsidian_canvas(
    output_path: str | Path,
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any] | None = None,
    *,
    include_summary_card: bool = True,
    include_stream_table_card: bool = False,
    include_pfd_group: bool = True,
    x_scale: float = 2.6,
    y_scale: float = 2.1,
) -> Path:
    """Serialize a flowsheet and optional simulation result directly to an Obsidian ``.canvas`` file."""
    canvas = flowsheet_to_obsidian_canvas(
        flowsheet,
        sim_result,
        include_summary_card=include_summary_card,
        include_stream_table_card=include_stream_table_card,
        include_pfd_group=include_pfd_group,
        x_scale=x_scale,
        y_scale=y_scale,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(canvas, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
