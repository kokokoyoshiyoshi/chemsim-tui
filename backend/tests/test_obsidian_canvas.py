"""Tests for JSON Canvas 1.0 (Obsidian Canvas .canvas) export."""

from __future__ import annotations

import json

import pytest

from chemsim.databank import bootstrap_datapacks
from chemsim.flowsheet import (
    FlowsheetSolver,
    export_obsidian_canvas,
    flowsheet_to_dict,
    flowsheet_to_obsidian_canvas,
    get_preset,
    list_presets,
)

VALID_SIDES = {"top", "right", "bottom", "left"}
VALID_ENDS = {"none", "arrow"}


def _assert_valid_canvas_schema(canvas: dict) -> None:
    assert set(canvas.keys()) == {"nodes", "edges"}
    nodes = canvas["nodes"]
    edges = canvas["edges"]
    assert isinstance(nodes, list)
    assert isinstance(edges, list)

    seen_ids: set[str] = set()
    node_ids: set[str] = set()
    for node in nodes:
        nid = node["id"]
        assert isinstance(nid, str) and nid
        assert nid not in seen_ids
        seen_ids.add(nid)
        node_ids.add(nid)
        assert node["type"] in {"text", "group"}
        for coord in ("x", "y", "width", "height"):
            assert type(node[coord]) is int, f"Node {nid}.{coord} must be exact int"
        assert node["width"] > 0 and node["height"] > 0
        if node["type"] == "text":
            assert isinstance(node["text"], str) and node["text"]

    for edge in edges:
        eid = edge["id"]
        assert isinstance(eid, str) and eid
        assert eid not in seen_ids
        seen_ids.add(eid)
        assert edge["fromNode"] in node_ids
        assert edge["toNode"] in node_ids
        assert edge["fromSide"] in VALID_SIDES
        assert edge["toSide"] in VALID_SIDES
        assert edge["fromEnd"] in VALID_ENDS
        assert edge["toEnd"] in VALID_ENDS


def _assert_no_text_card_overlaps(canvas: dict) -> None:
    text_nodes = [n for n in canvas["nodes"] if n["type"] == "text"]
    for i in range(len(text_nodes)):
        a = text_nodes[i]
        for j in range(i + 1, len(text_nodes)):
            b = text_nodes[j]
            ox = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
            oy = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
            assert not (ox > 0 and oy > 0), f"Overlap between {a['id']} and {b['id']}: ({ox}, {oy})"


def test_obsidian_canvas_presets_schema_and_non_overlap():
    """All built-in presets must produce valid JSON Canvas 1.0 schemas with zero overlaps."""
    for preset_meta in list_presets():
        fs = get_preset(preset_meta["id"])
        canvas = flowsheet_to_obsidian_canvas(
            fs, include_summary_card=True, include_stream_table_card=False
        )
        _assert_valid_canvas_schema(canvas)
        _assert_no_text_card_overlaps(canvas)
        assert len(canvas["edges"]) == len(fs.connections)


def test_obsidian_canvas_with_simulation_results_and_file_export(tmp_path):
    """Verify KPIs, hydraulics, intercooling, tear edges, stream table, and .canvas file export."""
    available = {p["id"] for p in list_presets()}
    adv_id = "mea_advanced_capture" if "mea_advanced_capture" in available else "toy_advanced_capture"
    rb_id = "mea_rate_based_packed" if "mea_rate_based_packed" in available else "toy_rate_based_packed"

    fs_adv = get_preset(adv_id)
    res_adv = FlowsheetSolver(fs_adv, max_iter=50, tol=1.0e-6).solve()
    assert res_adv.converged

    out_file = tmp_path / "advanced_capture.canvas"
    written_path = export_obsidian_canvas(
        out_file,
        fs_adv,
        res_adv,
        include_summary_card=True,
        include_stream_table_card=True,
    )
    assert written_path == out_file
    canvas = json.loads(out_file.read_text(encoding="utf-8"))
    _assert_valid_canvas_schema(canvas)
    _assert_no_text_card_overlaps(canvas)

    nodes_by_id = {n["id"]: n for n in canvas["nodes"]}
    assert "group-pfd" in nodes_by_id
    assert "card-summary" in nodes_by_id
    assert "card-streams" in nodes_by_id
    assert "Intercooling Duty" in nodes_by_id["card-summary"]["text"]
    assert "Intercooling" in nodes_by_id["unit-Absorber"]["text"]
    assert "T_max" in nodes_by_id["unit-Absorber"]["text"]
    assert "Splitter" in nodes_by_id["unit-RichSplitter"]["text"]
    assert "ΔT_min" in nodes_by_id["unit-LeanRichHX"]["text"]

    tear_edges = [e for e in canvas["edges"] if e.get("color") == "2"]
    assert len(tear_edges) >= 1
    assert tear_edges[0]["label"].startswith("↺ ")

    # Verify rate-based packed hydraulics card embedding
    fs_rb = get_preset(rb_id)
    res_rb = FlowsheetSolver(fs_rb, max_iter=50, tol=1.0e-6).solve()
    assert res_rb.converged
    canvas_rb = flowsheet_to_obsidian_canvas(fs_rb, res_rb)
    _assert_valid_canvas_schema(canvas_rb)
    abs_text = next(n["text"] for n in canvas_rb["nodes"] if n["id"] == "unit-Absorber")
    assert "Rate-Based" in abs_text
    assert "Hydraulics" in abs_text
    assert "ΔP `0.00 kPa`" not in abs_text


def test_obsidian_canvas_pure_oss_mode(tmp_path, monkeypatch):
    """Canvas exporter must work cleanly in Pure-OSS mode (synthetic_demo)."""
    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(tmp_path / "oss_custom.json"))
    try:
        bootstrap_datapacks("synthetic_demo", force=True)
        fs = get_preset("toy_rate_based_packed")
        res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()
        assert res.converged
        canvas = flowsheet_to_obsidian_canvas(
            fs, res, include_summary_card=True, include_stream_table_card=True
        )
        _assert_valid_canvas_schema(canvas)
        _assert_no_text_card_overlaps(canvas)
        assert "TOY_STRUCTURED_250" in next(
            n["text"] for n in canvas["nodes"] if n["id"] == "unit-Absorber"
        )
    finally:
        bootstrap_datapacks(None, force=True)
