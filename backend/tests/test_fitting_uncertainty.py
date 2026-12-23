"""Regression statistics and VLE model selection using synthetic data only."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from chemsim.fitting import (
    compare_fit_results,
    compare_vle_models,
    compute_regression_statistics,
    convert_dft_or_pka,
    export_fitting_bundle,
    fit_absorption_heat,
    fit_enrtl_tau,
    fit_liquid_cp,
    fit_liquid_density,
    fit_loaded_density,
    fit_loaded_viscosity,
    fit_vapor_pressure,
    fit_vle_kent_eisenberg,
    get_fitting_samples,
    render_correlation_heatmap_svg,
    render_model_comparison_svg,
)
from chemsim.thermo import get_system

CLI = Path(__file__).resolve().parents[2] / ".agents/skills/chemsim/scripts/chemsim_cli.py"


def test_regression_statistics_match_analytical_linear_model():
    x = np.arange(8, dtype=float)
    design = np.column_stack([np.ones_like(x), x])
    y = 1.5 + 2 * x + np.array([0.3, -0.4, 0.1, -0.2, 0.17, 0.11, -0.31, 0.23])
    estimates = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = design @ estimates - y
    rss = residuals @ residuals
    covariance = rss / 6 * np.linalg.inv(design.T @ design)
    se = np.sqrt(covariance.diagonal())
    # Two-sided 95% Student t quantile with 6 residual degrees of freedom.
    margin = 2.446911851 * se
    stats = compute_regression_statistics(
        np.r_[residuals, 100.0],
        np.vstack([design, [1000, 1000]]),
        ["intercept", "slope"],
        estimates,
        n_obs=8,
        regularized=True,
        derived_transforms=[{"name": "at_2", "value": estimates @ [1, 2], "gradient": [1, 2]}],
    )
    for field, expected in zip(
        ("std_err", "ci_low", "ci_high"), (se, estimates - margin, estimates + margin)
    ):
        assert [row[field] for row in stats["parameters"]] == pytest.approx(expected, abs=1e-6)
    assert stats["correlation_matrix"]["values"] == pytest.approx(
        covariance / np.outer(se, se),
        abs=1e-6,
    )
    assert stats["derived_parameters"][0]["std_err"] == pytest.approx(
        math.sqrt(np.array([1, 2]) @ covariance @ [1, 2]),
    )
    likelihood_term = 8 * math.log(rss / 8)
    assert stats["aic"] == pytest.approx(likelihood_term + 6, abs=1e-6)
    assert stats["aicc"] == pytest.approx(likelihood_term + 12, abs=1e-6)
    assert stats["bic"] == pytest.approx(likelihood_term + 3 * math.log(8), abs=1e-6)
    assert stats["regularized"] and stats["rss"] == pytest.approx(rss)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_rank_deficient_and_small_datasets(n):
    stats = compute_regression_statistics(np.ones(n), np.ones((n, 2)), ["a", "b"], [1, 1])
    assert stats["rank_deficient"] and any("Rank-deficient" in w for w in stats["warnings"])
    if n <= 2:
        assert stats["residual_std"] is stats["correlation_matrix"] is stats["aicc"] is None
        assert stats["parameters"][0]["ci_low"] is None
        assert any("degrees of freedom" in w for w in stats["warnings"])
    else:
        assert stats["high_correlation_pairs"][0]["correlation"] == pytest.approx(1)


def test_no_fitted_parameters_and_zero_standard_error():
    fixed = compute_regression_statistics([1, 2, 3], np.empty((3, 0)), [], [])
    assert fixed["n_params"] == 0 and fixed["dof"] == 3 and fixed["aicc"] is not None
    assert fixed["correlation_matrix"] is None and not fixed["rank_deficient"]
    exact = compute_regression_statistics(np.zeros(5), np.eye(5, 2), ["a", "b"], [0, 1])
    assert exact["correlation_matrix"]["values"] == [[1.0, None], [None, 1.0]]
    assert exact["parameters"][0]["rel_se_pct"] is None
    assert math.isfinite(exact["aic"])


@pytest.fixture(scope="module")
def samples():
    return get_fitting_samples()


@pytest.fixture(scope="module")
def comparison(samples):
    vle = samples["toy_vle_carbamate"]
    return compare_vle_models(vle["amine_name"], vle["mw_g_mol"], csv_text=vle["csv_text"])


def test_all_fitters_integrate_uncertainty(samples, comparison):
    heat = samples["toy_heat_of_absorption"]
    heat_fit = fit_absorption_heat(
        **{
            key: heat[key]
            for key in ("amine_name", "mw_g_mol", "forms_carbamate", "csv_text", "system_id")
        }
    )
    pure = samples["toy_pure_props"]
    transport = [
        {
            "T_C": t,
            "alpha": a,
            "wt_frac": 0.3,
            "rho_kg_m3": 1010 - 0.6 * t + 120 * a,
            "mu_Pa_s": 0.001 * math.exp(600 / (t + 273.15) + a),
        }
        for t in (25, 40, 60)
        for a in (0.0, 0.2, 0.4)
    ]
    dft = convert_dft_or_pka(csv_text=samples["toy_dft_pka"]["csv_text"])
    ke = comparison["models"]["ke_carbamate"]["fit_result"]
    enrtl = comparison["models"]["enrtl_carbamate"]["fit_result"]
    tau = fit_enrtl_tau(
        get_system(heat["system_id"]),
        csv_text=samples["toy_vle_carbamate"]["csv_text"],
        fit_temp_slope=True,
        max_nfev=2,
    )
    for fit in (
        ke,
        enrtl,
        tau,
        heat_fit,
        dft,
        fit_vapor_pressure(csv_text=pure["psat_csv"]),
        fit_liquid_density(csv_text=pure["density_csv"]),
        fit_liquid_cp(pure["mw_g_mol"], csv_text=pure["cp_csv"]),
        fit_loaded_density(points=transport),
        fit_loaded_viscosity(points=transport),
    ):
        stats = fit["uncertainty"]
        assert stats["n_obs"] >= 2
        for parameter in stats["parameters"] + stats["derived_parameters"]:
            if parameter["std_err"] is not None:
                assert parameter["ci_low"] <= parameter["value"] <= parameter["ci_high"]
    for fit in ke, dft:
        derived = {row["name"]: row for row in fit["uncertainty"]["derived_parameters"]}
        for name in ("pKa_25C", "dH_deprot_kJ_mol"):
            assert derived[name]["ci_low"] <= fit[name] <= derived[name]["ci_high"]
    for fit in enrtl, tau:
        stats = fit["uncertainty"]
        assert stats["regularized"] and stats["n_obs"] == fit["n_points"]
        assert stats["rss"] == pytest.approx(fit["metrics"]["rmsle"] ** 2 * fit["n_points"])
    assert heat_fit["uncertainty"]["residual_std"] == pytest.approx(
        heat_fit["metrics"]["rmse_kJ_mol"]
        * 1000
        * math.sqrt(heat_fit["uncertainty"]["n_obs"] / heat_fit["uncertainty"]["dof"])
    )


def test_fixed_protonation_vle_counts_zero_parameters(samples):
    vle = samples["toy_vle_carbamate"]
    result = fit_vle_kent_eisenberg(
        vle["amine_name"],
        vle["mw_g_mol"],
        False,
        csv_text=vle["csv_text"],
        fixed_protonation_lnK=(-4, -5500, 0, 0),
    )
    assert result["uncertainty"]["n_params"] == 0


def test_model_ranking_and_weights(comparison):
    assert comparison["best_model_id"] == "ke_carbamate"
    assert set(comparison["models"]) == {
        "ke_carbamate",
        "ke_bicarbonate",
        "enrtl_carbamate",
        "enrtl_bicarbonate",
    }
    ranking = comparison["ranking"]
    carbamate = [row for row in ranking if row["model_id"].endswith("_carbamate")]
    bicarbonate = [row for row in ranking if row["model_id"].endswith("_bicarbonate")]
    assert carbamate and bicarbonate
    assert max(row["aicc"] for row in carbamate) < min(row["aicc"] for row in bicarbonate)
    assert min(row["akaike_weight"] for row in carbamate) > max(
        row["akaike_weight"] for row in bicarbonate
    )
    assert sum(row["akaike_weight"] for row in ranking) == pytest.approx(1.0)
    ranked_ids = {row["model_id"] for row in ranking}
    assert all(
        model.get("error") for key, model in comparison["models"].items() if key not in ranked_ids
    )


def test_model_fit_failure_leaves_other_candidate_ranked(monkeypatch, comparison):
    successful = comparison["models"]["ke_bicarbonate"]["fit_result"]

    def fit(_amine, _mw, forms_carbamate, **kwargs):
        if forms_carbamate:
            raise RuntimeError("Synthetic solver failure")
        return successful

    monkeypatch.setattr("chemsim.fitting.vle_fitter.fit_vle_kent_eisenberg", fit)
    result = compare_vle_models("toy", 60, include_enrtl=False)
    assert result["best_model_id"] == "ke_bicarbonate"
    assert result["models"]["ke_carbamate"]["error"] == "Synthetic solver failure"
    assert result["ranking"][0]["akaike_weight"] == 1.0


def test_aicc_fallback_and_bic_ranking():
    candidates = [
        {
            "model_id": "a",
            "label": "A",
            "fit_result": {
                "uncertainty": {
                    "n_obs": 4,
                    "n_params": 2,
                    "dof": 2,
                    "aic": 5,
                    "aicc": None,
                    "bic": 7,
                }
            },
        },
        {
            "model_id": "b",
            "label": "B",
            "fit_result": {
                "uncertainty": {
                    "n_obs": 8,
                    "n_params": 2,
                    "dof": 6,
                    "aic": 9,
                    "aicc": 15,
                    "bic": 6,
                }
            },
        },
    ]
    result = compare_fit_results(candidates)
    assert result["criterion"] == "aic"
    assert [row["delta_aic"] for row in result["ranking"]] == [0, 4]
    assert [row["delta_aicc"] for row in result["ranking"]] == [None, 0]
    assert any("n_obs" in warning for warning in result["warnings"])
    assert compare_fit_results(candidates, criterion="bic")["ranking"][0]["model_id"] == "b"


def _verify_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    assert {entry["filename"] for entry in manifest["files"]} == {
        path.name for path in folder.iterdir() if path.name != "manifest.json"
    }
    for entry in manifest["files"]:
        data = (folder / entry["filename"]).read_bytes()
        assert entry["size_bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()


def test_uncertainty_svg_and_fitting_bundle(comparison, tmp_path):
    fit = comparison["models"][comparison["best_model_id"]]["fit_result"]
    for svg in (
        render_correlation_heatmap_svg(fit["uncertainty"]),
        render_model_comparison_svg(comparison),
    ):
        assert ET.fromstring(svg).tag.endswith("svg")
    bundle = export_fitting_bundle(fit, tmp_path / "fit")
    assert "param_correlation.svg" in bundle["files"]
    assert (
        "## Parameter uncertainty & information criteria"
        in (tmp_path / "fit/report.md").read_text()
    )
    _verify_manifest(tmp_path / "fit")
    nested = export_fitting_bundle({"fit_details": {"vle": fit}}, tmp_path / "nested")
    assert "vle_param_correlation.svg" in nested["files"]


def test_compare_vle_cli_bundle(tmp_path):
    folder = tmp_path / "bundle"
    output = tmp_path / "out.json"
    run = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "compare-vle",
            "--datapacks",
            "synthetic_demo",
            "--sample",
            "toy_vle_carbamate",
            "--report-dir",
            str(folder),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr or run.stdout
    result = json.loads(output.read_text())
    assert result["best_model_id"] == "ke_carbamate"
    assert set(result["report_bundle"]["files"]) == {
        "comparison_report.md",
        "model_comparison.json",
        "model_ranking.csv",
        "model_comparison.svg",
        "best_vle_isotherms.svg",
        "best_vle_parity.svg",
        "best_param_correlation.svg",
        "raw_vle.csv",
        "manifest.json",
    }
    assert "Best model parameter uncertainty" in (folder / "comparison_report.md").read_text()
    best = result["models"][result["best_model_id"]]["fit_result"]
    parity_svg = ET.parse(folder / "best_vle_parity.svg")
    markers = parity_svg.findall(".//{http://www.w3.org/2000/svg}circle")
    assert len(markers) == len(best["parity_points"]) > 0
    _verify_manifest(folder)
