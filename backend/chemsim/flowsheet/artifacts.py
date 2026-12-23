"""Calculation artifact bundle exporter with explicit assumptions, reports, diagrams, and CSV/JSON."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chemsim import __version__
from chemsim.core.units import K_to_C, Pa_to_bar, W_to_kW, W_to_MW
from chemsim.databank import list_datapacks
from chemsim.flowsheet.analysis import serialize_simulation_result
from chemsim.flowsheet.d2_export import (
    flowsheet_to_d2,
    is_d2_installed,
    render_d2_to_svg_string,
)
from chemsim.flowsheet.obsidian_canvas import flowsheet_to_obsidian_canvas
from chemsim.flowsheet.serialization import flowsheet_to_dict
from chemsim.flowsheet.solver import SimulationResult
from chemsim.flowsheet.validation import (
    _metric_curve,
    _number,
    _profile_columns,
    _safe_column_names,
    render_column_hydraulics_svg,
    render_column_profiles_csv,
    render_column_stage_profiles_svg,
)
from chemsim.thermo import get_system


def _as_fs_dict(flowsheet: Any) -> dict[str, Any]:
    return flowsheet if isinstance(flowsheet, dict) else flowsheet_to_dict(flowsheet)


def _as_sim_dict(sim_result: SimulationResult | dict[str, Any], fs: Any) -> dict[str, Any]:
    if isinstance(sim_result, dict):
        return sim_result
    return serialize_simulation_result(sim_result, fs)


def _summarize_unit_spec(unit: dict[str, Any]) -> dict[str, Any]:
    u_type = str(unit.get("unit_type", "Unit"))
    p = dict(unit.get("params", {}) or {})
    summary: dict[str, Any] = {
        "name": str(unit.get("name", "")),
        "unit_type": u_type,
        "params": p,
        "key_assumptions": [],
    }
    notes: list[str] = summary["key_assumptions"]
    if unit.get("property_package"):
        summary["property_package"] = str(unit["property_package"])
        notes.append(f"property_package={unit['property_package']}")

    if u_type in ("Absorber", "Stripper", "Column"):
        sm = str(p.get("stage_model", "equilibrium"))
        n_st = p.get("n_stages")
        p_top = p.get("P_top")
        p_bot = p.get("P_bot")
        notes.append(f"model={sm}, n_stages={n_st}")
        if p_top is not None and p_bot is not None:
            notes.append(f"P={Pa_to_bar(float(p_top)):.2f}-{Pa_to_bar(float(p_bot)):.2f} bar")
        if sm == "rate_based" and isinstance(p.get("internals"), dict):
            it = p["internals"]
            notes.append(
                f"internals={it.get('spec_id', 'custom')}, "
                f"D={it.get('diameter_m', '?')} m, H={it.get('height_m', '?')} m"
            )
        elif isinstance(p.get("murphree_eff"), dict):
            eff_txt = ", ".join(f"{k}:{float(v):.2f}" for k, v in p["murphree_eff"].items())
            notes.append(f"E_MV=({eff_txt})")
        if p.get("has_reboiler"):
            spec = str(p.get("reboiler_spec", "duty"))
            if spec == "duty" and p.get("reboiler_duty") is not None:
                notes.append(f"reboiler_duty={W_to_MW(float(p['reboiler_duty'])):.3f} MW")
            elif spec == "bottoms_temp" and p.get("reboiler_temp") is not None:
                notes.append(f"reboiler_temp={K_to_C(float(p['reboiler_temp'])):.1f} C")
            elif spec == "lean_loading" and p.get("target_lean_loading") is not None:
                notes.append(f"target_lean_loading={float(p['target_lean_loading']):.3f}")
        if p.get("has_condenser") and p.get("condenser_temp") is not None:
            notes.append(f"condenser_T={K_to_C(float(p['condenser_temp'])):.1f} C")
        stage_duties = p.get("stage_duties")
        if isinstance(stage_duties, dict) and stage_duties:
            ic_kw = sum(float(v) for v in stage_duties.values()) * 1.0e-3
            notes.append(f"intercooling={ic_kw:.1f} kW")

    elif u_type == "HeatExchanger":
        spec = str(p.get("spec", "min_approach"))
        if spec == "min_approach" and p.get("dT_min") is not None:
            notes.append(f"dT_min={float(p['dT_min']):.1f} K")
        else:
            notes.append(f"spec={spec}")
        if p.get("dP_hot"):
            notes.append(f"dP_hot={Pa_to_bar(float(p['dP_hot'])):.2f} bar")
        if p.get("dP_cold"):
            notes.append(f"dP_cold={Pa_to_bar(float(p['dP_cold'])):.2f} bar")
        tube = p.get("tube_side")
        if isinstance(tube, dict) and isinstance(tube.get("geometry"), dict):
            geom = tube["geometry"]
            notes.append(
                f"tube side={tube.get('side')}, D={geom.get('inner_diameter_m')} m, "
                f"L/pass={geom.get('tube_length_m')} m, tubes/pass={geom.get('tubes_per_pass')}, "
                f"passes={geom.get('passes', 1)}, μ={tube.get('viscosity_Pa_s')} Pa·s, "
                f"roughness={geom.get('roughness_m', 0)} m, K={geom.get('minor_loss_coefficient', 0)}, "
                f"η={tube.get('pump_efficiency', 0.75)}, multiplier={tube.get('pressure_drop_multiplier', 1)}"
            )

    elif u_type == "Heater":
        spec = str(p.get("spec", "outlet_temp"))
        if p.get("T_out") is not None:
            notes.append(f"T_out={K_to_C(float(p['T_out'])):.1f} C")
        if p.get("P_out") is not None:
            notes.append(f"P_out={Pa_to_bar(float(p['P_out'])):.2f} bar")
        if spec == "duty" and p.get("duty") is not None:
            notes.append(f"duty={W_to_kW(float(p['duty'])):.1f} kW")

    elif u_type in ("Pump", "Compressor"):
        if p.get("P_out") is not None:
            notes.append(f"P_out={Pa_to_bar(float(p['P_out'])):.2f} bar")
        elif p.get("pressure_ratio") is not None:
            notes.append(f"pressure_ratio={float(p['pressure_ratio']):.2f}")
        if p.get("efficiency") is not None:
            notes.append(f"eta={float(p['efficiency']):.2f}")

    elif u_type == "MultiStageCompressor":
        if p.get("P_out") is not None:
            notes.append(f"P_out={Pa_to_bar(float(p['P_out'])):.1f} bar")
        if p.get("n_stages") is not None:
            notes.append(f"n_stages={int(p['n_stages'])}")
        if p.get("efficiency") is not None:
            notes.append(f"eta={float(p['efficiency']):.2f}")
        if p.get("T_intercool") is not None:
            notes.append(f"T_ic={K_to_C(float(p['T_intercool'])):.1f} C")

    elif u_type in ("DirectContactCooler", "WaterWash"):
        if p.get("T_out") is not None:
            notes.append(f"T_out={K_to_C(float(p['T_out'])):.1f} C")
        if u_type == "WaterWash" and p.get("amine_removal_eff") is not None:
            notes.append(f"amine_removal={float(p['amine_removal_eff']) * 100.0:.1f}%")

    elif u_type == "Reclaimer":
        if p.get("T_reclaim") is not None:
            notes.append(f"T_reclaim={K_to_C(float(p['T_reclaim'])):.1f} C")
        if p.get("recovery_frac") is not None:
            notes.append(f"recovery={float(p['recovery_frac']) * 100.0:.1f}%")

    elif u_type == "Membrane":
        if p.get("stage_cut") is not None:
            notes.append(f"stage_cut={float(p['stage_cut']):.2f}")
        if p.get("P_permeate") is not None:
            notes.append(f"P_perm={Pa_to_bar(float(p['P_permeate'])):.2f} bar")

    elif u_type == "Reactor":
        notes.append(f"mode={p.get('mode', 'isothermal')}")
        if p.get("key_component"):
            notes.append(f"key={p['key_component']} (conv={float(p.get('conversion', 0.0)) * 100.0:.1f}%)")

    elif u_type == "Flash":
        notes.append(f"spec={p.get('spec', 'adiabatic')}")
        if p.get("P") is not None:
            notes.append(f"P={Pa_to_bar(float(p['P'])):.2f} bar")
        if p.get("T") is not None:
            notes.append(f"T={K_to_C(float(p['T'])):.1f} C")

    elif u_type == "SolventMakeup":
        if isinstance(p.get("target_amine_flows"), dict) and p["target_amine_flows"]:
            flows_txt = ", ".join(
                f"{k}={float(v):.2f} mol/s" for k, v in p["target_amine_flows"].items()
            )
            notes.append(f"mixed_amines=({flows_txt})")
        elif p.get("target_amine_mol_s") is not None:
            notes.append(
                f"{p.get('amine_component', 'Amine')}={float(p['target_amine_mol_s']):.2f} mol/s"
            )
        if p.get("target_amine_wt_frac") is not None:
            notes.append(f"wt_frac={float(p['target_amine_wt_frac']) * 100.0:.1f} wt%")

    elif u_type == "Splitter" and isinstance(p.get("splits"), dict):
        notes.append(
            "splits=("
            + ", ".join(f"{k}:{float(v) * 100.0:.1f}%" for k, v in p["splits"].items())
            + ")"
        )

    elif u_type == "Valve" and p.get("P_out") is not None:
        notes.append(f"P_out={Pa_to_bar(float(p['P_out'])):.2f} bar")

    elif u_type == "Feed":
        if p.get("T") is not None:
            notes.append(f"T={K_to_C(float(p['T'])):.1f} C")
        if p.get("P") is not None:
            notes.append(f"P={Pa_to_bar(float(p['P'])):.2f} bar")

    return summary


def build_assumptions_snapshot(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any],
    *,
    extra_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured, machine-readable snapshot of all calculation assumptions and basis."""
    fs_dict = _as_fs_dict(flowsheet)
    sim_dict = _as_sim_dict(sim_result, flowsheet)

    sys_id = str(fs_dict.get("chemical_system_id", "MEA_CO2"))
    prop_pkg = str(
        sim_dict.get("property_package") or fs_dict.get("property_package") or "kent_eisenberg"
    )

    sys_info: dict[str, Any] = {"id": sys_id}
    try:
        sys_obj = get_system(sys_id)
        sys_info.update(
            {
                "name": sys_obj.name,
                "description": sys_obj.description,
                "components": list(sys_obj.components),
                "default_solvent_wt_frac": float(sys_obj.default_solvent_wt_frac),
                "equilibria_id": sys_obj.equilibria_id,
                "is_custom": bool(sys_obj.is_custom),
                "source": sys_obj.source,
                "amines": [
                    {
                        "component_name": a.component_name,
                        "valence": int(a.valence),
                        "is_diamine": bool(a.is_diamine),
                        "forms_carbamate": bool(a.forms_carbamate),
                        "has_kinetics": a.kinetics is not None,
                        "source": a.source,
                    }
                    for a in sys_obj.amines
                ],
                "has_enrtl_params": bool(sys_obj.enrtl_params),
                "enrtl_ion_pair_tau_count": len(
                    (sys_obj.enrtl_params or {}).get("tau_ion_pairs", {}) or {}
                ),
                "has_loaded_transport_corr": bool(sys_obj.transport_corr_params),
            }
        )
    except Exception:
        pass

    datapacks_info = list_datapacks()

    # Feed streams (from Feed units + solved stream summaries)
    streams_map = sim_dict.get("streams", {}) or {}
    feed_conditions: list[dict[str, Any]] = []
    for u in fs_dict.get("units", []):
        if u.get("unit_type") == "Feed":
            uname = str(u.get("name", ""))
            params = u.get("params", {}) or {}
            sname = str(params.get("stream_name", uname))
            for conn in fs_dict.get("connections", []):
                if conn.get("from_unit") == uname and conn.get("from_port") == "out":
                    sname = str(conn.get("stream_name", sname))
                    break
            solved_s = streams_map.get(sname)
            if solved_s:
                feed_conditions.append(
                    {
                        "unit": uname,
                        "stream_name": sname,
                        "T_C": solved_s.get("T_C"),
                        "P_bar": solved_s.get("P_bar"),
                        "total_mol_s": solved_s.get("total_molar_flow", solved_s.get("total_mol_s")),
                        "mass_flow_kg_s": solved_s.get("mass_flow", solved_s.get("mass_flow_kg_s")),
                        "molar_flows": solved_s.get("molar_flows"),
                        "mole_fractions": solved_s.get("mole_fractions"),
                    }
                )
            else:
                m_flows = dict(params.get("molar_flows", {}) or {})
                tot = sum(max(0.0, float(v)) for v in m_flows.values())
                feed_conditions.append(
                    {
                        "unit": uname,
                        "stream_name": sname,
                        "T_C": K_to_C(float(params["T"])) if params.get("T") is not None else None,
                        "P_bar": Pa_to_bar(float(params["P"])) if params.get("P") is not None else None,
                        "total_mol_s": tot,
                        "molar_flows": m_flows,
                        "mole_fractions": {
                            k: (float(v) / tot if tot > 0 else 0.0) for k, v in m_flows.items()
                        },
                    }
                )

    unit_specs = [_summarize_unit_spec(u) for u in fs_dict.get("units", [])]

    kpis = sim_dict.get("kpis", {}) or {}
    mass_bal = sim_dict.get("mass_balance", {}) or {}
    energy_bal = sim_dict.get("energy_balance", {}) or {}
    unit_warnings = sim_dict.get("unit_warnings", {}) or {}

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chemsim_version": __version__,
        "flowsheet_name": str(fs_dict.get("name", "ChemSim Flowsheet")),
        "property_package": prop_pkg,
        "chemical_system": sys_info,
        "active_datapacks": [
            {
                "id": dp.get("id"),
                "name": dp.get("name"),
                "version": dp.get("version"),
                "license": dp.get("license"),
                "is_literature_free": dp.get("is_literature_free"),
            }
            for dp in datapacks_info
        ],
        "feed_conditions": feed_conditions,
        "unit_specs": unit_specs,
        "solver_status": {
            "converged": bool(sim_dict.get("converged", False)),
            "iterations": int(sim_dict.get("iterations", 0)),
            "max_rel_error": sim_dict.get("max_rel_error"),
            "tear_streams": list(sim_dict.get("tear_streams", [])),
            "mass_balance_rel_error": mass_bal.get(
                "mass_rel_error", kpis.get("mass_balance_rel_error")
            ),
            "energy_balance_rel_error": energy_bal.get(
                "energy_rel_error", kpis.get("energy_balance_rel_error")
            ),
            "unit_warnings": {k: list(v) for k, v in unit_warnings.items() if v},
        },
        "context": dict(extra_context or {}),
    }


def _fmt(val: Any, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def _column_profile_report(sim_dict, artifact_files):
    columns = _profile_columns(sim_dict)
    if not columns:
        return []
    names = _safe_column_names(columns)
    lines = [
        "", "## 8. 塔内プロファイル（Column Stage Profiles）", "",
        "| 塔 | 段数 | 塔頂 T (°C) | 最高 T (°C) | 最高温度段 | 塔底 T (°C) | Lean α | Rich α | 最大 Flooding (%) | 平均 Ha | 平均 E | 総差圧 (Pa) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    embeds = []
    for name, profiles in columns.items():
        unit = sim_dict["unit_results"][name]
        hydraulic = unit.get("hydraulics") or {}
        temperatures = dict(_metric_curve(profiles, "T_C"))
        peak_stage = max(temperatures, key=temperatures.get, default=None)
        top_stage, bottom_stage = (_number(profiles[i].get("stage")) for i in (0, -1))
        values = [
            name.replace("|", r"\|"), str(len(profiles)), _fmt(temperatures.get(top_stage), 1),
            _fmt(temperatures.get(peak_stage), 1), _fmt(peak_stage, 0),
            _fmt(temperatures.get(bottom_stage), 1), _fmt(_number(unit.get("lean_loading")), 4),
            _fmt(_number(unit.get("rich_loading")), 4),
            _fmt(_number(hydraulic.get("max_flooding_pct")), 1),
            _fmt(_number(hydraulic.get("avg_Ha"))), _fmt(_number(hydraulic.get("avg_E_enhancement"))),
            _fmt(_number(hydraulic.get("total_dP_Pa")), 1),
        ]
        lines.append("| " + " | ".join(values) + " |")
        for suffix, label in (("profiles", "Profiles"), ("hydraulics", "Hydraulics")):
            filename = f"{names[name]}_{suffix}.svg"
            if filename in artifact_files:
                embeds.append(f"![{name} {label}](./{filename})")
    return lines + ["", *embeds]


def render_report_markdown(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any],
    assumptions: dict[str, Any] | None = None,
    *,
    title: str | None = None,
    artifact_files: list[str] | None = None,
    include_profiles: bool = True,
) -> str:
    """Render an audit-ready Markdown calculation report with explicit assumptions and results."""
    fs_dict = _as_fs_dict(flowsheet)
    sim_dict = _as_sim_dict(sim_result, flowsheet)
    asm = assumptions or build_assumptions_snapshot(fs_dict, sim_dict)

    heading = title or f"ChemSim 計算レポート: {asm['flowsheet_name']}"
    sys_info = asm.get("chemical_system", {})
    status = asm.get("solver_status", {})
    kpis = sim_dict.get("kpis", {}) or {}
    ctx = asm.get("context", {}) or {}

    lines: list[str] = [
        f"# {heading}",
        "",
        "## 1. 計算前提・モデル条件（Assumptions & Basis）",
        "",
        "| 項目 | 設定値 |",
        "| :--- | :--- |",
        f"| **生成日時 (UTC)** | `{asm['generated_at_utc']}` |",
        f"| **ChemSim バージョン** | `{asm['chemsim_version']}` |",
        f"| **フローシート名** | {asm['flowsheet_name']} |",
        f"| **化学系 (System ID)** | `{sys_info.get('id', '—')}` ({sys_info.get('name', '—')}) |",
        f"| **熱力学モデル** | `{asm['property_package']}` |",
        f"| **成分リスト** | `{', '.join(sys_info.get('components', []))}` |",
    ]

    amines = sys_info.get("amines", [])
    if amines:
        amine_desc = ", ".join(
            f"{a['component_name']} (valence={a['valence']}, carbamate={'Yes' if a['forms_carbamate'] else 'No'})"
            for a in amines
        )
        lines.append(f"| **アミン種・反応モデル** | {amine_desc} |")

    if asm.get("active_datapacks"):
        dp_desc = ", ".join(
            f"`{d['id']}` ({'OSS/literature-free' if d.get('is_literature_free') else 'reference'})"
            for d in asm["active_datapacks"]
        )
        lines.append(f"| **使用データパック** | {dp_desc} |")

    if sys_info.get("source"):
        lines.append(f"| **溶媒データ出典** | {sys_info['source']} |")
    if ctx.get("preset"):
        lines.append(f"| **ベースプリセット** | `{ctx['preset']}` |")
    if ctx.get("overrides"):
        lines.append(f"| **上書きパラメータ (Override)** | `{json.dumps(ctx['overrides'], ensure_ascii=False)}` |")

    # Section 2: Feed conditions
    lines.extend(["", "## 2. 境界条件・フィード仕様（Feed Streams）", ""])
    feeds = asm.get("feed_conditions", [])
    if feeds:
        lines.append("| ユニット | ストリーム | 温度 (°C) | 圧力 (bar) | 総モル流量 (mol/s) | 質量流量 (kg/s) | 主要モル分率 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
        for fd in feeds:
            mf = fd.get("mole_fractions", {}) or {}
            comp_txt = ", ".join(
                f"{c}: {float(v) * 100.0:.2f}%"
                for c, v in mf.items()
                if float(v) > 1.0e-4
            )
            lines.append(
                f"| `{fd['unit']}` | `{fd['stream_name']}` | {_fmt(fd.get('T_C'), 1)} | "
                f"{_fmt(fd.get('P_bar'), 2)} | {_fmt(fd.get('total_mol_s'), 2)} | "
                f"{_fmt(fd.get('mass_flow_kg_s'), 3)} | {comp_txt or '—'} |"
            )
    else:
        lines.append("_Feed ユニットが定義されていません。_")

    # Section 3: Unit operation assumptions
    lines.extend(["", "## 3. 機器設計・運転前提（Unit Operation Specifications）", ""])
    lines.append("| ユニット名 | 種別 | 主な仕様・前提条件 |")
    lines.append("| :--- | :--- | :--- |")
    for u in asm.get("unit_specs", []):
        if u["unit_type"] in ("Feed", "Product"):
            continue
        notes_txt = "; ".join(u.get("key_assumptions", [])) or "デフォルト設定"
        lines.append(f"| `{u['name']}` | {u['unit_type']} | {notes_txt} |")

    # Section 4: KPI Summary & Convergence
    lines.extend(["", "## 4. 計算結果・主要 KPI（Results & Closure）", ""])
    conv_badge = "収束 (CONVERGED)" if status.get("converged") else "未収束 (NOT CONVERGED)"
    lines.extend(
        [
            "| 指標 | 値 |",
            "| :--- | :---: |",
            f"| **収束状態** | **{conv_badge}** (iter={status.get('iterations', 0)}, tear=`{', '.join(status.get('tear_streams', [])) or 'none'}`) |",
            f"| **CO₂ 回収率** | **{_fmt(kpis.get('co2_capture_rate_pct'), 2, ' %')}** |",
            f"| **比リボイラー熱負荷 (SRD)** | **{_fmt(kpis.get('specific_reboiler_duty_GJ_per_tCO2'), 3, ' GJ/tCO₂')}** |",
            f"| **リボイラー熱負荷** | {_fmt(kpis.get('reboiler_duty_MW'), 3, ' MW')} |",
            f"| **コンデンサー熱負荷** | {_fmt(kpis.get('condenser_duty_MW'), 3, ' MW')} |",
            f"| **熱交換器 (HX) 熱負荷** | {_fmt(kpis.get('hx_duty_MW'), 3, ' MW')} |",
            f"| **段間冷却 (Intercooling)** | {_fmt(kpis.get('intercooling_duty_MW'), 3, ' MW')} |",
            f"| **ポンプ動力** | {_fmt(kpis.get('pump_work_kW'), 2, ' kW')} |",
            f"| **圧縮機動力 (LVC 等)** | {_fmt(kpis.get('compressor_work_kW'), 2, ' kW')} |",
            f"| **Lean / Rich ローディング** | {_fmt(kpis.get('lean_loading'), 4)} / {_fmt(kpis.get('rich_loading'), 4)} mol CO₂/mol amine |",
            f"| **吸収塔最高温度** | {_fmt(kpis.get('absorber_max_T_C'), 1, ' °C')} |",
            f"| **質量収支相対誤差** | `{status['mass_balance_rel_error']:.2e}` |"
            if status.get("mass_balance_rel_error") is not None
            else "| **質量収支相対誤差** | — |",
            f"| **エネルギー収支相対誤差** | `{status['energy_balance_rel_error']:.2e}` |"
            if status.get("energy_balance_rel_error") is not None
            else "| **エネルギー収支相対誤差** | — |",
        ]
    )

    for unit_name, result in (sim_dict.get("unit_results", {}) or {}).items():
        tube = result.get("tube_side") if isinstance(result, dict) else None
        if not isinstance(tube, dict):
            continue
        lines.extend([
            "",
            f"### 管側圧損・熱回収（`{unit_name}`）",
            "",
            "| 管側 | 熱回収量 [kW] | 必要面積 [m²] | 圧損 [kPa] | 追加ポンプ軸動力 [kW] |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| {tube['side']} | {result['duty_W'] * 1.0e-3:.3f} | "
            f"{result['area_required_m2']:.3f} | {tube['pressure_drop_Pa'] * 1.0e-3:.3f} | "
            f"{tube['additional_pump_shaft_power_W'] * 1.0e-3:.3f} |",
        ])

    # Section 5: Material & Energy Balance Closure Details
    mass_bal = sim_dict.get("mass_balance", {}) or {}
    energy_bal = sim_dict.get("energy_balance", {}) or {}
    if mass_bal or energy_bal:
        lines.extend(["", "## 5. マテリアルバランス・エネルギーバランス詳細（Material & Energy Balance）", ""])
        if mass_bal:
            m_in = mass_bal.get("mass_in_kg_s")
            m_out = mass_bal.get("mass_out_kg_s")
            m_err = mass_bal.get("mass_rel_error")
            m_ok = "PASS" if (m_err is not None and float(m_err) < 1.0e-4) else "WARN"
            lines.append(
                f"### 成分別マテリアルバランス（総質量 IN=`{_fmt(m_in, 4)}` kg/s, OUT=`{_fmt(m_out, 4)}` kg/s, 相対誤差=`{m_err:.2e}` [**{m_ok}**]）"
                if m_err is not None
                else "### 成分別マテリアルバランス"
            )
            lines.append("")
            moles_in = mass_bal.get("moles_in", {}) or {}
            moles_out = mass_bal.get("moles_out", {}) or {}
            comp_err = mass_bal.get("component_rel_error", {}) or {}
            if moles_in:
                lines.append("| 成分 | IN (mol/s) | OUT (mol/s) | 差 (IN-OUT) | 相対誤差 | 判定 |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
                for c in moles_in:
                    ni = float(moles_in.get(c, 0.0))
                    no = float(moles_out.get(c, 0.0))
                    ce = float(comp_err.get(c, 0.0))
                    c_ok = "PASS" if ce < 1.0e-4 else "WARN"
                    lines.append(f"| `{c}` | {ni:.4f} | {no:.4f} | {ni - no:+.2e} | `{ce:.2e}` | **{c_ok}** |")
                lines.append("")

        if energy_bal:
            h_in_mw = float(energy_bal.get("H_streams_in_W", 0.0)) * 1.0e-6
            h_out_mw = float(energy_bal.get("H_streams_out_W", 0.0)) * 1.0e-6
            q_net_mw = float(energy_bal.get("Q_net_W", 0.0)) * 1.0e-6
            w_net_mw = float(energy_bal.get("W_net_W", 0.0)) * 1.0e-6
            res_kw = float(energy_bal.get("energy_residual_W", 0.0)) * 1.0e-3
            e_err = float(energy_bal.get("energy_rel_error", 0.0))
            e_ok = "PASS" if e_err < 1.0e-3 else "WARN"
            lines.extend(
                [
                    f"### エネルギーバランス（相対誤差=`{e_err:.2e}` [**{e_ok}**]）",
                    "",
                    "| 項目 | 値 |",
                    "| :--- | :---: |",
                    f"| ストリーム入口エンタルピー $H_{{\\text{{in}}}}$ | `{h_in_mw:.4f} MW` |",
                    f"| 正味熱負荷 $Q_{{\\text{{net}}}}$ | `{q_net_mw:+.4f} MW` |",
                    f"| 正味軸仕事 $W_{{\\text{{net}}}}$ | `{w_net_mw:+.4f} MW` |",
                    f"| 総投入エネルギー $H_{{\\text{{in}}}} + Q_{{\\text{{net}}}} + W_{{\\text{{net}}}}$ | `{h_in_mw + q_net_mw + w_net_mw:.4f} MW` |",
                    f"| ストリーム出口エンタルピー $H_{{\\text{{out}}}}$ | `{h_out_mw:.4f} MW` |",
                    f"| 残差（$E_{{\\text{{in}}}} - H_{{\\text{{out}}}}$） | `{res_kw:+.3f} kW` |",
                ]
            )
            unit_res = sim_dict.get("unit_results", {}) or {}
            duty_rows = []
            for uname, ures in unit_res.items():
                if not isinstance(ures, dict):
                    continue
                q_w = ures.get("duty_W")
                w_w = ures.get("work_W")
                if (isinstance(q_w, (int, float)) and abs(q_w) > 1.0) or (
                    isinstance(w_w, (int, float)) and abs(w_w) > 1.0
                ):
                    duty_rows.append(
                        (
                            uname,
                            float(q_w) * 1.0e-3 if isinstance(q_w, (int, float)) else 0.0,
                            float(w_w) * 1.0e-3 if isinstance(w_w, (int, float)) else 0.0,
                        )
                    )
            if duty_rows:
                lines.extend(["", "| 機器名 | 熱負荷 Q (kW) | 軸仕事 W (kW) |", "| :--- | :---: | :---: |"])
                for uname, q_kw, w_kw in duty_rows:
                    lines.append(f"| `{uname}` | {q_kw:+.2f} | {w_kw:+.2f} |")

    # Warnings
    warnings_map = status.get("unit_warnings", {}) or {}
    if warnings_map:
        lines.extend(["", "## 6. 診断・警告（Warnings）", ""])
        for uname, wlist in warnings_map.items():
            for w in wlist:
                lines.append(f"- **`{uname}`**: {w}")

    # Stream table
    lines.extend(["", "## 7. 全ストリーム表（Stream Summary）", ""])
    streams = sim_dict.get("streams", {}) or {}
    if streams:
        lines.append("| ストリーム | T (°C) | P (bar) | モル流量 (mol/s) | 質量流量 (kg/s) | 気相率 | CO₂ ローディング |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sname, s in streams.items():
            lines.append(
                f"| `{sname}` | {_fmt(s.get('T_C'), 1)} | {_fmt(s.get('P_bar'), 2)} | "
                f"{_fmt(s.get('total_molar_flow', s.get('total_mol_s')), 2)} | {_fmt(s.get('mass_flow', s.get('mass_flow_kg_s')), 3)} | "
                f"{_fmt(s.get('vapor_fraction'), 3)} | {_fmt(s.get('co2_loading'), 4)} |"
            )

    if include_profiles:
        lines.extend(_column_profile_report(sim_dict, set(artifact_files or [])))

    if artifact_files:
        section = 9 if include_profiles and _profile_columns(sim_dict) else 8
        lines.extend(["", f"## {section}. 同梱アーティファクト（Bundled Artifacts）", ""])
        for fname in artifact_files:
            lines.append(f"- [`{fname}`](./{fname})")

    lines.append("")
    return "\n".join(lines)


def render_streams_csv(sim_result: SimulationResult | dict[str, Any], fs: Any = None) -> str:
    """Render all simulation streams into a flat UTF-8 CSV table."""
    sim_dict = _as_sim_dict(sim_result, fs)
    streams = sim_dict.get("streams", {}) or {}

    comp_set: list[str] = []
    for s in streams.values():
        for c in (s.get("molar_flows") or {}).keys():
            if c not in comp_set:
                comp_set.append(c)

    buf = io.StringIO()
    header = [
        "stream_name",
        "T_C",
        "P_bar",
        "total_mol_s",
        "mass_flow_kg_s",
        "vapor_fraction",
        "co2_loading",
        "enthalpy_kW",
    ] + [f"mol_s_{c}" for c in comp_set]
    writer = csv.writer(buf)
    writer.writerow(header)

    for sname, s in streams.items():
        mf = s.get("molar_flows") or {}
        row = [
            sname,
            s.get("T_C", ""),
            s.get("P_bar", ""),
            s.get("total_molar_flow", s.get("total_mol_s", "")),
            s.get("mass_flow", s.get("mass_flow_kg_s", "")),
            s.get("vapor_fraction", ""),
            s.get("co2_loading", ""),
            s.get("enthalpy_kW", ""),
        ] + [mf.get(c, 0.0) for c in comp_set]
        writer.writerow(row)

    return buf.getvalue()


def build_bundle_files(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any],
    *,
    title: str | None = None,
    include_d2: bool = True,
    include_canvas: bool = True,
    include_csv: bool = True,
    include_profiles: bool = True,
    extra_context: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Build all calculation artifacts in memory and return ``(files_by_name, manifest)``."""
    fs_dict = _as_fs_dict(flowsheet)
    sim_dict = _as_sim_dict(sim_result, flowsheet)
    assumptions = build_assumptions_snapshot(fs_dict, sim_dict, extra_context=extra_context)

    files: dict[str, bytes] = {}

    files["assumptions.json"] = (
        json.dumps(assumptions, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    files["flowsheet.json"] = (
        json.dumps(fs_dict, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    files["result.json"] = (
        json.dumps(sim_dict, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    if include_csv:
        files["streams.csv"] = render_streams_csv(sim_dict, flowsheet).encode("utf-8")

    if include_d2:
        d2_src = flowsheet_to_d2(fs_dict, sim_dict, include_summary=True, include_stream_details=True)
        files["flowsheet.d2"] = d2_src.encode("utf-8")
        if is_d2_installed():
            try:
                svg_txt = render_d2_to_svg_string(d2_src)
                files["flowsheet.svg"] = svg_txt.encode("utf-8")
            except Exception:
                pass

    if include_canvas:
        canvas_obj = flowsheet_to_obsidian_canvas(
            fs_dict,
            sim_dict,
            include_summary_card=True,
            include_stream_table_card=True,
            include_pfd_group=True,
        )
        files["flowsheet.canvas"] = (
            json.dumps(canvas_obj, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")

    if include_profiles:
        columns = _profile_columns(sim_dict)
        names = _safe_column_names(columns)
        for unit, profiles in columns.items():
            prefix = names[unit]
            files[f"{prefix}_profiles.csv"] = render_column_profiles_csv(profiles).encode()
            files[f"{prefix}_profiles.svg"] = render_column_stage_profiles_svg(unit, profiles).encode()
            hydraulics = sim_dict["unit_results"][unit].get("hydraulics")
            svg = render_column_hydraulics_svg(unit, profiles, hydraulics=hydraulics)
            if svg:
                files[f"{prefix}_hydraulics.svg"] = svg.encode()

    # Render report.md last so it lists every sibling artifact accurately
    artifact_list = ["report.md"] + sorted(files.keys()) + ["manifest.json"]
    report_md = render_report_markdown(
        fs_dict,
        sim_dict,
        assumptions,
        title=title,
        artifact_files=artifact_list,
        include_profiles=include_profiles,
    )
    files["report.md"] = report_md.encode("utf-8")

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": assumptions["generated_at_utc"],
        "chemsim_version": assumptions["chemsim_version"],
        "flowsheet_name": assumptions["flowsheet_name"],
        "chemical_system_id": assumptions["chemical_system"].get("id"),
        "property_package": assumptions["property_package"],
        "converged": assumptions["solver_status"]["converged"],
        "files": [
            {
                "filename": fname,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            for fname, content in sorted(files.items())
        ],
    }
    resolved_run_id = run_id or (sim_dict.get("run_id") if isinstance(sim_dict, dict) else None)
    if resolved_run_id:
        manifest["run_id"] = str(resolved_run_id)
    files["manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    return files, manifest


def export_calculation_bundle(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any],
    output_dir: str | Path,
    *,
    title: str | None = None,
    include_d2: bool = True,
    include_canvas: bool = True,
    include_csv: bool = True,
    include_profiles: bool = True,
    extra_context: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Write a complete, assumption-explicit calculation artifact bundle to ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, manifest = build_bundle_files(
        flowsheet,
        sim_result,
        title=title,
        include_d2=include_d2,
        include_canvas=include_canvas,
        include_csv=include_csv,
        include_profiles=include_profiles,
        extra_context=extra_context,
        run_id=run_id,
    )
    written: list[str] = []
    for fname, content in files.items():
        target = out_dir / fname
        target.write_bytes(content)
        written.append(str(target))

    return {
        "output_dir": str(out_dir.resolve()),
        "files": sorted(files.keys()),
        "written_paths": sorted(written),
        "manifest": manifest,
    }


def export_calculation_bundle_zip(
    flowsheet: Any,
    sim_result: SimulationResult | dict[str, Any],
    *,
    title: str | None = None,
    include_d2: bool = True,
    include_canvas: bool = True,
    include_csv: bool = True,
    include_profiles: bool = True,
    extra_context: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build an in-memory ZIP archive containing all calculation artifacts."""
    files, manifest = build_bundle_files(
        flowsheet,
        sim_result,
        title=title,
        include_d2=include_d2,
        include_canvas=include_canvas,
        include_csv=include_csv,
        include_profiles=include_profiles,
        extra_context=extra_context,
        run_id=run_id,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, content in sorted(files.items()):
            zf.writestr(fname, content)
    return buf.getvalue(), manifest
