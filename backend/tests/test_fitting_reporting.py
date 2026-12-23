"""Verify fitting artifacts against synthetic datasets and CLI entry points."""

import asyncio
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

from chemsim.databank import delete_custom_system
from chemsim.fitting import (
    convert_dft_or_pka,
    export_fitting_bundle,
    fit_absorption_heat,
    fit_column_murphree_efficiency,
    fit_loaded_density,
    fit_loaded_viscosity,
    fit_pure_component_bundle,
    fit_vle_enrtl,
    fit_vle_kent_eisenberg,
    get_fitting_samples,
    import_solvent_pipeline,
    render_column_profile_svg,
    render_fitting_comparison_csv,
    render_fitting_tui_summary,
    render_parity_svg,
    render_residual_svg,
    render_vle_isotherm_svg,
    render_xy_fit_svg,
    summarize_fit_diagnostics,
)
from chemsim.thermo import get_system

SVG = "{http://www.w3.org/2000/svg}"
CLI = Path(__file__).resolve().parents[2] / ".agents/skills/chemsim/scripts/chemsim_cli.py"


@pytest.fixture(scope="module")
def samples():
    return get_fitting_samples()


def _vle_args(sample):
    return {key: sample[key] for key in ("amine_name", "mw_g_mol", "forms_carbamate", "csv_text")}


def _svg(xml, markers):
    root = ET.fromstring(xml)
    circles = root.findall(f".//{SVG}circle")
    assert len(circles) == markers
    for circle in circles:
        assert all(math.isfinite(float(circle.attrib[k])) for k in ("cx", "cy"))
    for line in root.findall(f".//{SVG}polyline"):
        assert all(
            math.isfinite(float(v))
            for pair in line.attrib["points"].split()
            for v in pair.split(",")
        )
    return root


def _check_bundle(folder, charts):
    manifest = json.loads((folder / "manifest.json").read_text())
    payload = {entry["filename"]: entry for entry in manifest["files"]}
    assert payload.keys() == {path.name for path in folder.iterdir()} - {"manifest.json"}
    assert (
        manifest["schema_version"] and manifest["generated_at_utc"] and manifest["chemsim_version"]
    )
    for name, entry in payload.items():
        data = (folder / name).read_bytes()
        assert entry["size_bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    report = (folder / "report.md").read_text()
    for chart in charts:
        assert f"](./{chart})" in report
        ET.parse(folder / chart)
    assert "Experimental and calculated points" in report
    assert "fit_result.json" in payload


@pytest.mark.parametrize("fitter", [fit_vle_kent_eisenberg, fit_vle_enrtl])
def test_vle_bundle_samples(fitter, samples, tmp_path):
    args = _vle_args(samples["toy_vle_carbamate"])
    result = fitter(**args)
    charts = ["vle_isotherms.svg", "vle_parity.svg", "vle_residuals.svg"]
    export_fitting_bundle(result, tmp_path, raw_csv_map={"vle": args["csv_text"]})
    _check_bundle(tmp_path, charts)
    for file in charts:
        root = _svg((tmp_path / file).read_text(), len(result["parity_points"]))
        assert root.findall(f".//{SVG}polyline")
    assert (tmp_path / "raw_vle.csv").read_bytes() == args["csv_text"].encode()
    with (tmp_path / "comparison.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == result["n_points"]


def test_svg_missing_values_and_single_temperature():
    points = [
        {"T_C": 40, "alpha": 0.3, "P_exp_kPa": 5e-324, "P_calc_kPa": 1e-323},
        {"T_C": 40, "alpha": float("nan"), "P_exp_kPa": 0, "P_calc_kPa": float("inf")},
    ]
    xml = render_vle_isotherm_svg(
        {"parity_points": points, "fitted_isotherms": None}, title="a & <b>"
    )
    _svg(xml, 1)
    _svg(render_parity_svg(points, "P_exp_kPa", "P_calc_kPa"), 1)
    _svg(render_residual_svg(points, "alpha", "P_exp_kPa", "P_calc_kPa"), 1)
    _svg(render_vle_isotherm_svg({}), 0)
    _svg(render_xy_fit_svg([], "x", "exp", "calc"), 0)
    _svg(render_column_profile_svg({}), 0)
    _svg(render_parity_svg([{"e": 0, "c": 1}, {"e": -1, "c": 0}], "e", "c"), 2)


def test_diagnostics_rounding_bias_and_outlier():
    points = [{"T_C": 40.04, "alpha": i / 30, "P_exp_kPa": 10, "P_calc_kPa": 9} for i in range(10)]
    points.append({"T_C": 79.96, "alpha": 0.4, "P_exp_kPa": 10, "P_calc_kPa": 18})
    diag = summarize_fit_diagnostics({"parity_points": points})
    assert diag["fit_kind"] == "vle_ke"
    assert diag["overall"]["aard_pct"] == pytest.approx(180 / 11)
    assert diag["overall"]["bias_pct"] == pytest.approx(-20 / 11)
    cold, hot = diag["by_temperature"]
    assert cold == {
        "T_C": 40.0,
        "n_points": 10,
        "aard_pct": 10,
        "bias_pct": -10,
        "max_rel_err_pct": 10,
    }
    assert hot["T_C"] == 80.0
    assert diag["outliers"][0]["rel_err_pct"] == 80
    assert len(diag["outliers"]) == 1


def test_column_profile(samples, tmp_path):
    sample = samples["toy_pilot_absorber"]
    result = fit_column_murphree_efficiency(
        **{
            k: sample[k]
            for k in ("system_id", "n_stages", "P_top_bar", "P_bot_bar", "target_capture_pct")
        },
        stage_profile_csv=sample["csv_text"],
    )
    root = _svg(render_column_profile_svg(result), 2 * len(result["stage_comparison"]))
    marks = root.findall(f".//{SVG}circle")
    assert float(marks[0].attrib["cy"]) < float(marks[9].attrib["cy"])
    assert len(root.findall(f".//{SVG}polyline")) == 2
    export_fitting_bundle(result, tmp_path)
    _check_bundle(
        tmp_path, ["column_profile.svg", "column_parity_T.svg", "column_parity_y_CO2.svg"]
    )


def test_heat_pure_transport_and_dft(samples, tmp_path):
    heat = samples["toy_heat_of_absorption"]
    heat_result = fit_absorption_heat(**_vle_args(heat), system_id=heat["system_id"])
    pure = samples["toy_pure_props"]
    pure_result = fit_pure_component_bundle(
        name=pure["amine_name"],
        **{k: pure[k] for k in ("mw_g_mol", "formula", "psat_csv", "density_csv", "cp_csv")},
    )
    transport = [
        {
            "T_C": t,
            "alpha": a,
            "wt_frac": 0.3,
            "rho_kg_m3": 1010 - 0.6 * t + 120 * a,
            "mu_Pa_s": 0.001 * math.exp(600 / (t + 273.15) + a),
        }
        for t in (25, 40, 60)
        for a in (0.0, 0.4)
    ]
    for name, result in {
        "absorption_heat": heat_result,
        "loaded_density": fit_loaded_density(points=transport),
        "viscosity": fit_loaded_viscosity(points=transport),
        "dft_pka": convert_dft_or_pka(csv_text=samples["toy_dft_pka"]["csv_text"]),
        "pure": pure_result,
    }.items():
        folder = tmp_path / name
        export_fitting_bundle(result, folder)
        properties = ["psat", "density", "cp_liq"] if name == "pure" else [name]
        _check_bundle(
            folder, [f"{prop}_{chart}.svg" for prop in properties for chart in ("fit", "parity")]
        )
        rows = list(csv.DictReader(io.StringIO(render_fitting_comparison_csv(result))))
        assert rows and all(
            row["experimental"] and row["calculated"] and row["residual"] for row in rows
        )


def _import_spec(sample):
    return {k: sample[k] for k in ("amine_name", "mw_g_mol", "forms_carbamate")} | {
        "system_id": "TOY_REPORT_IMPORT_CO2",
        "amine_name": "ToyReportImport",
    }


def test_import_heat_and_tui_summary(samples, tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(tmp_path / "db.json"))
    vle = samples["toy_vle_carbamate"]
    spec = _import_spec(vle)
    try:
        result = import_solvent_pipeline(
            spec, vle_csv=vle["csv_text"], heat_csv=samples["toy_heat_of_absorption"]["csv_text"]
        )
        fits = result["fit_details"]
        assert fits["vle_ke"]["parity_points"]
        heat = fits["absorption_heat"]
        assert result["fit_reports"]["absorption_heat"] == heat["metrics"]
        amine = get_system(spec["system_id"]).amines[0]
        assert amine.dh_abs_carbamate == heat["dh_abs_carbamate_J_mol"]
        assert amine.dh_abs_bicarbonate == heat["dh_abs_bicarbonate_J_mol"]
        preview = render_fitting_tui_summary(result)
        assert all(text in preview for text in ("AARD", "R2", " vs ", "40 °C", "|"))
        assert "N/A" not in preview
    finally:
        if (tmp_path / "db.json").exists():
            delete_custom_system(spec["system_id"])


@pytest.mark.parametrize(
    "command,sample,charts,comparison",
    [
        ("fit-vle", "toy_vle_carbamate", ["vle_isotherms.svg"], "comparison.csv"),
        ("fit-enrtl", "toy_vle_carbamate", ["vle_isotherms.svg"], "comparison.csv"),
        ("fit-heat", "toy_heat_of_absorption", ["absorption_heat_fit.svg"], "comparison.csv"),
        ("fit-pure", "toy_pure_props", ["psat_fit.svg"], "psat_comparison.csv"),
        ("fit-column", "toy_pilot_absorber", ["column_profile.svg"], "comparison.csv"),
        (
            "import-solvent",
            "toy_vle_carbamate",
            ["vle_ke_isotherms.svg", "absorption_heat_fit.svg"],
            "vle_ke_comparison.csv",
        ),
    ],
)
def test_cli_report_dir(command, sample, charts, comparison, samples, tmp_path):
    output, bundle = tmp_path / "out.json", tmp_path / "bundle"
    args = [
        sys.executable,
        str(CLI),
        command,
        "--datapacks",
        "synthetic_demo",
        "--output",
        str(output),
        "--report-dir",
        str(bundle),
    ]
    if command == "import-solvent":
        spec, vle, heat = (tmp_path / name for name in ("spec.json", "vle.csv", "heat.csv"))
        spec.write_text(json.dumps(_import_spec(samples[sample])))
        vle.write_text(samples[sample]["csv_text"])
        heat.write_text(samples["toy_heat_of_absorption"]["csv_text"])
        args.extend(["--spec", str(spec), "--vle", str(vle), "--heat", str(heat), "--dry-run"])
    else:
        args.extend(["--sample", sample])
    proc = subprocess.run(args, capture_output=True, text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert str(bundle) in proc.stdout
    meta = json.loads(output.read_text())["report_bundle"]
    assert meta["output_dir"] == str(bundle)
    assert comparison in meta["files"]
    assert set(meta["files"]) == {path.name for path in bundle.iterdir()}
    _check_bundle(bundle, charts)


def test_tui_fit_and_export(tmp_path, monkeypatch):
    from textual.app import App
    from textual.widgets import Button, Checkbox

    from chemsim.flowsheet.textual_tui import FittingModal

    monkeypatch.chdir(tmp_path)

    async def scenario():
        app = App()
        async with app.run_test(size=(100, 42)) as pilot:
            modal = FittingModal()
            app.push_screen(modal)
            await pilot.pause()
            modal.query_one("#fit-register", Checkbox).value = False
            export = modal.query_one("#btn-fit-export", Button)
            assert export.disabled
            modal.query_one("#btn-fit-run", Button).focus()
            await pilot.press("enter")
            assert not export.disabled
            export.focus()
            await pilot.press("enter")
            (bundle,) = (tmp_path / "outputs").iterdir()
            _check_bundle(bundle, ["vle_ke_isotherms.svg"])

    asyncio.run(scenario())
