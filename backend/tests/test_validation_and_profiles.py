"""Closed-loop validation and column audit artifacts using the synthetic datapack."""

import csv
import hashlib
import io
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import pytest

from chemsim.flowsheet import (
    FlowsheetSolver,
    export_calculation_bundle,
    export_calculation_bundle_zip,
    export_validation_bundle,
    get_preset,
    render_column_hydraulics_svg,
    render_column_stage_profiles_svg,
    serialize_simulation_result,
    validate_simulation,
)

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / ".agents/skills/chemsim/scripts/chemsim_cli.py"
SVG = "{http://www.w3.org/2000/svg}"
PROFILE_CSV = "unit,stage,T_C\nAbsorber,2,45\nStripper,2,100\n"


@pytest.fixture(scope="module")
def closed_loop():
    fs = get_preset("toy_closed_loop")
    result = FlowsheetSolver(fs).solve()
    assert result.converged
    return fs, result, serialize_simulation_result(result, fs)


def _check_manifest(directory, metadata):
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest == metadata["manifest"]
    assert set(metadata["files"]) == {row["filename"] for row in manifest["files"]} | {"manifest.json"}
    for item in manifest["files"]:
        content = (directory / item["filename"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == item["sha256"]
        assert len(content) == item["size_bytes"]


def test_calculation_bundle_profiles(closed_loop, tmp_path):
    fs, sim, _ = closed_loop
    metadata = export_calculation_bundle(fs, sim, tmp_path, include_d2=False)
    _check_manifest(tmp_path, metadata)
    for unit in ("Absorber", "Stripper"):
        filename = f"column_{unit}_profiles.svg"
        root = ET.fromstring((tmp_path / filename).read_text())
        assert len(root.findall(f"{SVG}polyline")) == 3
        assert root.get("version") == "1.1"
        rows = list(csv.DictReader((tmp_path / f"column_{unit}_profiles.csv").read_text().splitlines()))
        assert len(rows) == len(sim.unit_results[unit]["profiles"])
        assert "flooding_pct" not in rows[0]
    report = (tmp_path / "report.md").read_text()
    assert "## 8. 塔内プロファイル（Column Stage Profiles）" in report
    assert "## 9. 同梱アーティファクト" in report
    assert "![Absorber Profiles](./column_Absorber_profiles.svg)" in report
    assert "| Absorber |" in report
    archive, manifest = export_calculation_bundle_zip(fs, sim, include_profiles=False, include_d2=False)
    with ZipFile(io.BytesIO(archive)) as zip_file:
        assert all(not name.startswith("column_") for name in zip_file.namelist())
        assert json.loads(zip_file.read("manifest.json")) == manifest
        assert "Column Stage Profiles" not in zip_file.read("report.md").decode()
    omitted_dir = tmp_path / "omitted"
    omitted = export_calculation_bundle(fs, sim, omitted_dir, include_profiles=False, include_d2=False)
    assert all(not name.startswith("column_") for name in omitted["files"])


def test_rate_based_hydraulics_bundle(tmp_path):
    fs = get_preset("toy_closed_loop")
    fs.units["Absorber"].params.update({
        "stage_model": "rate_based",
        "internals": {
            "type": "packing", "spec_id": "TOY_STRUCTURED_250", "diameter_m": 1.5, "height_m": 10.0,
        },
    })
    sim = FlowsheetSolver(fs).solve()
    export_calculation_bundle(fs, sim, tmp_path, include_d2=False)
    name = "column_Absorber_hydraulics.svg"
    root = ET.fromstring((tmp_path / name).read_text())
    text = " ".join(root.itertext())
    for label in ("Flooding rate", "80% warning", "100% danger", "(Ha)", "(E)", "Pa/m"):
        assert label in text
    assert len(root.findall(f"{SVG}polyline")) == 5
    assert name in (tmp_path / "report.md").read_text()
    csv_header = (tmp_path / "column_Absorber_profiles.csv").read_text().splitlines()[0]
    assert "flooding_pct,Ha,E_enhancement,dP_stage_Pa,dP_Pa_m,holdup,HETP_equiv_m" in csv_header
    assert render_column_hydraulics_svg("Single", [{"stage": 1, "flooding_pct": 40}]) == ""
    report_dir = tmp_path / "validation"
    validation = validate_simulation(sim, fs, kpi_exp=[{"metric": "1", "exp_value": 1}])
    metadata = export_validation_bundle(validation, sim, fs, report_dir)
    assert name in metadata["files"]
    _check_manifest(report_dir, metadata)


def test_kpi_csv_and_tolerances(closed_loop):
    fs, sim, saved = closed_loop
    kpis = saved["kpis"]
    stream = "CleanGas"
    temp = saved["streams"][stream]["T_C"]
    top_temp = saved["unit_results"]["Stripper"]["top_T_C"]
    kpi_csv = (
        "metric,exp_value,unit,abs_tol,rel_tol_pct,note\n"
        f"co2_capture_rate_pct,{kpis['co2_capture_rate_pct']},%,0,0,exact\n"
        f"specific_reboiler_duty_GJ_per_tCO2,{kpis['specific_reboiler_duty_GJ_per_tCO2']}\n"
        f"stream.{stream}.T_C,{temp-2},C,1,100\n"
        f"unit.Stripper.top_T_C + 1,{top_temp+1}\n"
        "missing_metric,0\n"
        "0,0\n"
        "0.00001,0\n"
    )
    result = validate_simulation(sim, fs, kpi_csv=kpi_csv)
    assert result == validate_simulation(saved, kpi_csv=kpi_csv)
    first, _, stream_row, _, unknown, zero_pass, zero_fail = result["kpi_comparisons"]
    assert first["note"] == "exact"
    assert stream_row["abs_err"] == pytest.approx(2)
    assert stream_row["rel_err_pct"] == pytest.approx(200 / abs(temp - 2))
    assert unknown["calc"] is None
    assert zero_pass["abs_tol"] == 1e-6
    assert zero_pass["rel_err_pct"] is None
    assert not zero_fail["passed"]
    assert result["summary"]["n_kpi_passed"] == 4
    assert not result["summary"]["all_passed"]
    assert any("missing_metric" in warning for warning in result["warnings"])


def test_profile_interpolation_and_aliases():
    profiles = [
        {"stage": 1, "T_C": 40, "y_CO2": 0.04, "co2_loading": 0.2, "y_H2O": 0.1},
        {"stage": 2, "T_C": 60, "y_CO2": 0.08, "co2_loading": 0.4, "y_H2O": 0.2},
        {"stage": 3, "T_C": 50, "y_CO2": 0.12, "co2_loading": 0.5, "y_H2O": 0.3},
    ]
    sim = {
        "converged": True,
        "unit_results": {"Absorber": {"profiles": profiles}, "Stripper": {"profiles": profiles}},
        "flowsheet": {"units": [{"name": "Stripper", "params": {"internals": {"height_m": 8}}}]},
    }
    result = validate_simulation(
        sim, height_from_bottom=True,
        profile_csv=(
            "unit,stage,z_frac,height_m,T_K,y_CO2_pct,loading,y_H2O_pct\n"
            ",1.5,,,323.15,6,0.3,15\n"
            "Absorber,,0.75,,326.15,10,0.45,25\n"
            "Stripper,,,6,323.15,6,0.3,15\n"
            "Stripper,99,,,330,,,\n"
        ),
    )
    summary = result["summary"]
    assert summary["all_passed"]
    assert summary["columns_validated"] == ["Absorber", "Stripper"]
    assert summary["n_profile_points"] == 3
    absorber, stripper = (result["column_validations"][unit] for unit in summary["columns_validated"])
    assert stripper["points"][0]["stage"] == pytest.approx(1.5)
    assert stripper["points"][0]["z_frac"] == pytest.approx(0.25)
    assert stripper["metrics"]["T_C"]["rmse"] == pytest.approx(0)
    assert absorber["metrics"]["T_C"] == pytest.approx(
        {"n": 2, "rmse": 2 ** 0.5, "mae": 1, "bias": 1, "max_abs_err": 2},
    )
    for metric in ("co2_loading", "y_CO2", "y_H2O"):
        assert absorber["metrics"][metric]["rmse"] == pytest.approx(0)
    assert "out of range" in result["warnings"][0]
    assert not validate_simulation({**sim, "converged": False})["summary"]["all_passed"]
    top = validate_simulation(
        sim, profile_exp=[{"height_m": 5, "T_C": 60}], default_column="Stripper",
        column_heights_m={"Stripper": 10},
    )
    assert top["column_validations"]["Stripper"]["points"][0]["T_err_C"] == 0


def test_validation_bundle_and_svg_guard(closed_loop, tmp_path):
    fs, sim, saved = closed_loop
    first = saved["unit_results"]["Absorber"]["profiles"][0]
    profile = f"stage,T_C,y_CO2,alpha\n1,{first['T_C']},{first['y_CO2']},{first['co2_loading']}\n"
    kpis = f"metric,exp_value\nco2_capture_rate_pct,{saved['kpis']['co2_capture_rate_pct']}\n"
    result = validate_simulation(sim, fs, kpi_csv=kpis, profile_csv=profile)
    assert result["summary"]["all_passed"]
    assert result["column_validations"]["Absorber"]["metrics"]["T_C"]["rmse"] == 0
    metadata = export_validation_bundle(
        result, sim, saved["flowsheet"], tmp_path, raw_csv_map={"profile": profile},
    )
    _check_manifest(tmp_path, metadata)
    assert {
        "validation_report.md", "validation_result.json", "kpi_comparison.csv",
        "profile_comparison.csv", "column_Absorber_validation.svg", "kpi_errors.svg",
        "assumptions.json", "raw_profile.csv", "manifest.json",
    } == set(metadata["files"])
    svg = ET.fromstring((tmp_path / "column_Absorber_validation.svg").read_text())
    assert svg.find(f"{SVG}polyline") is not None
    assert any(point.get("fill") == "#bb4c2a" for point in svg.findall(f"{SVG}circle"))
    assert (tmp_path / "raw_profile.csv").read_text() == profile
    assert "![kpi_errors.svg](./kpi_errors.svg)" in (tmp_path / "validation_report.md").read_text()
    invalid_svg = render_column_stage_profiles_svg(
        "column \x00", [{"stage": 1, "T_C": float("nan")}, {"stage": 2, "T_C": float("inf")}],
    )
    ET.fromstring(invalid_svg)
    assert "NaN" not in invalid_svg and "inf" not in invalid_svg


def _cli(*args):
    return subprocess.run(
        [sys.executable, str(CLI), str(args[0]), "--datapacks", "synthetic_demo", *map(str, args[1:])],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )


def test_validate_cli_live_and_cached(closed_loop, tmp_path):
    _, _, saved = closed_loop
    kpi_file, profile_file = (tmp_path / name for name in ("kpi.csv", "profile.csv"))
    kpi_file.write_text(f"metric,exp_value\nco2_capture_rate_pct,{saved['kpis']['co2_capture_rate_pct']}\n")
    profile_file.write_text(PROFILE_CSV)
    sim_file = tmp_path / "sim.json"
    _cli("simulate", "--preset", "toy_closed_loop", "--output", sim_file)
    results = []
    for method, inputs in (("live", ["--preset", "toy_closed_loop"]), ("cached", ["--sim-json", sim_file])):
        output, report_dir = tmp_path / f"{method}.json", tmp_path / method
        _cli("validate", *inputs, "--kpi-csv", kpi_file, "--profile-csv", profile_file,
             "--report-dir", report_dir, "--output", output)
        result = json.loads(output.read_text())
        _check_manifest(report_dir, result.pop("validation_bundle"))
        results.append(result)
    assert results[0] == results[1]
    assert results[0]["summary"]["all_passed"]
    assert results[0]["summary"]["n_profile_points"] == 2
    for name in ("validation_report.md", "validation_result.json", "column_Absorber_validation.svg"):
        assert (tmp_path / "live" / name).read_bytes() == (tmp_path / "cached" / name).read_bytes()
