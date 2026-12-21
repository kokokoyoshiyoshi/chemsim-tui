"""Tests for lightweight D2 diagram (.d2 -> SVG/PNG) export and CLI/API integration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from chemsim.flowsheet import (
    FlowsheetSolver,
    export_d2,
    flowsheet_to_d2,
    flowsheet_to_dict,
    get_preset,
    list_presets,
)
from chemsim.flowsheet import d2_export as d2_mod


def test_flowsheet_to_d2_all_presets_syntax_and_content():
    """All presets must produce balanced D2 source with every unit and stream represented."""
    for preset_meta in list_presets():
        fs = get_preset(preset_meta["id"])
        d2_src = flowsheet_to_d2(fs, include_summary=True)
        assert "direction: right" in d2_src
        assert d2_src.count("{") == d2_src.count("}")
        for u_name in fs.units:
            assert u_name in d2_src
        for conn in fs.connections:
            assert conn.stream_name in d2_src
            if conn.is_tear:
                assert "stroke-dash: 5" in d2_src


def test_export_d2_with_simulation_and_mocked_renderer(tmp_path, monkeypatch):
    """Verify KPIs/hydraulics embedding, .d2 file export, and mocked d2 CLI SVG rendering."""
    fs = get_preset("toy_rate_based_packed")
    res = FlowsheetSolver(fs, max_iter=50, tol=1.0e-6).solve()
    assert res.converged

    # 1. Export .d2 source only
    d2_out = tmp_path / "toy_rb.d2"
    info = export_d2(d2_out, fs, res, direction="down")
    assert info["rendered"] is False
    text = d2_out.read_text(encoding="utf-8")
    assert "direction: down" in text
    assert "CO2 Capture:" in text
    assert "Flood:" in text

    # 2. Missing d2 binary raises helpful FileNotFoundError when SVG render is requested
    monkeypatch.setattr(d2_mod.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="d2lang.com"):
        export_d2(tmp_path / "out.svg", fs, res)

    # 3. Mocked d2 binary invokes expected flags and writes SVG
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_text("<svg>ok</svg>", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(d2_mod.shutil, "which", lambda _name: "/usr/local/bin/d2")
    monkeypatch.setattr(d2_mod.subprocess, "run", _fake_run)

    svg_out = tmp_path / "toy_rb.svg"
    r_info = export_d2(svg_out, fs, res, layout="elk", theme=200, sketch=True)
    assert r_info["rendered"] is True
    assert svg_out.read_text(encoding="utf-8") == "<svg>ok</svg>"
    assert captured_cmds[0][:6] == ["/usr/local/bin/d2", "--layout", "elk", "--theme", "200", "--sketch"]


def test_cli_export_d2(tmp_path):
    """Verify CLI `export-d2` subcommand."""
    repo_root = Path(__file__).resolve().parents[2]
    cli_path = repo_root / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"
    out_d2 = tmp_path / "toy_adv.d2"

    proc = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "export-d2",
            "--datapacks",
            "synthetic_demo",
            "--preset",
            "toy_advanced_capture",
            "--output",
            str(out_d2),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    src = out_d2.read_text(encoding="utf-8")
    assert "RichSplitter" in src
    assert "Intercooling Duty:" in src
