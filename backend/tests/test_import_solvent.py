"""Tests for one-command import-solvent CLI and pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from chemsim.fitting.solvent_importer import import_solvent_pipeline


def test_import_solvent_cli_end_to_end(tmp_path: Path) -> None:
    """chemsim_cli.py import-solvent validates, fits, registers, and outputs a report."""
    spec_path = tmp_path / "solvent.json"
    vle_path = tmp_path / "vle.csv"
    dens_path = tmp_path / "rho.csv"
    visc_path = tmp_path / "mu.csv"
    db_path = tmp_path / "custom_db.json"
    out_path = tmp_path / "report.json"

    spec_path.write_text(
        json.dumps(
            {
                "system_id": "SYN_IMP_CO2",
                "amine_name": "SYNIMP",
                "mw_g_mol": 75.0,
                "forms_carbamate": True,
                "default_wt_frac": 0.30,
                "source": "Synthetic Unit Test",
            }
        ),
        encoding="utf-8",
    )
    vle_path.write_text(
        "T_C,wt_frac,alpha,P_CO2_kPa\n"
        "40,0.30,0.20,0.12\n"
        "40,0.30,0.35,1.20\n"
        "40,0.30,0.48,9.50\n"
        "80,0.30,0.20,3.80\n"
        "80,0.30,0.35,28.0\n"
        "80,0.30,0.48,145.0\n",
        encoding="utf-8",
    )
    dens_path.write_text(
        "T_C,alpha,rho_kg_m3\n"
        "25,0.0,1010\n"
        "40,0.0,1001\n"
        "60,0.0,988\n"
        "25,0.4,1080\n"
        "40,0.4,1070\n"
        "60,0.4,1055\n",
        encoding="utf-8",
    )
    visc_path.write_text(
        "T_C,wt_frac,alpha,mu_mPa_s\n"
        "25,0.30,0.0,2.4\n"
        "40,0.30,0.0,1.6\n"
        "60,0.30,0.0,1.0\n"
        "25,0.30,0.4,4.5\n"
        "40,0.30,0.4,2.9\n"
        "60,0.30,0.4,1.7\n",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[2]
    cli = repo_root / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"
    cmd = [
        sys.executable,
        str(cli),
        "import-solvent",
        "--datapacks",
        "synthetic_demo",
        "--custom-db",
        str(db_path),
        "--spec",
        str(spec_path),
        "--vle",
        str(vle_path),
        "--density",
        str(dens_path),
        "--viscosity",
        str(visc_path),
        "--output",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "Imported & registered solvent 'SYN_IMP_CO2'" in proc.stdout

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["registered"] is True
    assert report["system_id"] == "SYN_IMP_CO2"
    assert "vle_ke" in report["fit_reports"]
    assert "loaded_density" in report["fit_reports"]
    assert "viscosity" in report["fit_reports"]
    assert report["fit_reports"]["loaded_density"]["rmse_kg_m3"] < 1.0
    assert report["fit_reports"]["viscosity"]["aard_pct"] < 5.0
    assert db_path.exists()
    db_json = json.loads(db_path.read_text(encoding="utf-8"))
    assert "SYN_IMP_CO2" in db_json.get("systems", {})


def test_import_solvent_dry_run_anomaly_warnings(tmp_path: Path, monkeypatch) -> None:
    """Dry-run detects anomalies (single temp, negative pressure) without writing DB."""
    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(tmp_path / "unused_db.json"))
    res = import_solvent_pipeline(
        {
            "amine_name": "SYNWARN",
            "mw_g_mol": 80.0,
            "forms_carbamate": False,
            "protonation_lnK_coeffs": [-4.0, -5500.0, 0.0, 0.0],
        },
        vle_csv="T_C,wt_frac,alpha,P_CO2_kPa\n40,0.30,0.2,-1.0\n40,0.30,0.3,2.0\n40,0.30,0.5,10.0\n",
        dry_run=True,
    )
    assert res["registered"] is False
    assert res["dry_run"] is True
    assert not (tmp_path / "unused_db.json").exists()
    assert any("Single-temperature" in w for w in res["warnings"])
    assert any("non-positive pressure" in w for w in res["warnings"])
