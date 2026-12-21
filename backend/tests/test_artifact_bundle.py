"""Tests for assumption-explicit calculation artifact bundle export (core & Obsidian)."""

from __future__ import annotations

import json

from chemsim.flowsheet import (
    FlowsheetSolver,
    export_calculation_bundle,
    get_preset,
)


def test_export_calculation_bundle_writes_complete_artifacts(tmp_path) -> None:
    fs = get_preset("toy_lvc_capture")
    res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-5).solve()
    assert res.converged

    out_dir = tmp_path / "lvc_bundle"
    info = export_calculation_bundle(
        fs,
        res,
        out_dir,
        title="Toy LVC Audit Run",
        extra_context={"preset": "toy_lvc_capture"},
    )

    expected = {
        "report.md",
        "assumptions.json",
        "flowsheet.json",
        "result.json",
        "streams.csv",
        "flowsheet.d2",
        "flowsheet.canvas",
        "manifest.json",
    }
    assert expected.issubset(set(info["files"]))
    for fname in expected:
        assert (out_dir / fname).is_file()

    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Toy LVC Audit Run" in report_txt
    assert "計算前提・モデル条件" in report_txt
    assert "TOY_AMINE_A_CO2" in report_txt
    assert "LVCCompressor" in report_txt
    assert "成分別マテリアルバランス" in report_txt
    assert "エネルギーバランス" in report_txt
    assert "streams.csv" in report_txt

    assumptions = json.loads((out_dir / "assumptions.json").read_text(encoding="utf-8"))
    assert assumptions["chemical_system"]["id"] == "TOY_AMINE_A_CO2"
    assert assumptions["property_package"] == "kent_eisenberg"
    assert assumptions["solver_status"]["converged"] is True
    assert len(assumptions["feed_conditions"]) >= 1
    assert any(u["name"] == "LVCCompressor" for u in assumptions["unit_specs"])

    csv_lines = (out_dir / "streams.csv").read_text(encoding="utf-8").strip().splitlines()
    assert csv_lines[0].startswith("stream_name,T_C,P_bar,")
    assert len(csv_lines) > 5

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["converged"] is True
    assert len(manifest["files"]) >= len(expected) - 1
