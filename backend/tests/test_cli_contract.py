"""Contract tests for the official `chemsim` CLI, `chemsim-tui`, JSON mode, exit codes, and Run Store."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_CLI = REPO_ROOT / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"


def _run_module(module: str, args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    import os

    env = dict(os.environ)
    env["CHEMSIM_DATAPACKS"] = "synthetic_demo"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_help_and_legacy_wrapper_parity():
    """`chemsim.cli`, `chemsim.tui_entry`, and legacy `chemsim_cli.py` all exit 0 on --help."""
    p1 = _run_module("chemsim.cli", ["--help"])
    assert p1.returncode == 0, p1.stderr
    assert "run-list" in p1.stdout
    assert "run-status" in p1.stdout

    p2 = _run_module("chemsim.tui_entry", ["--help"])
    assert p2.returncode == 0, p2.stderr
    assert "--run-id" in p2.stdout
    assert "--new" in p2.stdout

    p3 = subprocess.run(
        [sys.executable, str(LEGACY_CLI), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    assert "run-status" in p3.stdout


def test_cli_json_stdout_separation_and_run_store(tmp_path: Path):
    """`--json` emits strictly parseable JSON on stdout, diagnostics on stderr, and persists Run Store."""
    run_dir = tmp_path / "runs"
    p = _run_module(
        "chemsim.cli",
        [
            "simulate",
            "--preset",
            "toy_closed_loop",
            "--json",
            "--run-dir",
            str(run_dir),
        ],
    )
    assert p.returncode == 0, p.stderr
    payload = json.loads(p.stdout)
    assert payload["converged"] is True
    assert "run_id" in payload
    rid = payload["run_id"]
    assert "Success!" in p.stderr

    # Query via run-list and run-status
    p_list = _run_module("chemsim.cli", ["run-list", "--run-dir", str(run_dir), "--json"])
    assert p_list.returncode == 0, p_list.stderr
    listed = json.loads(p_list.stdout)
    assert listed["count"] >= 1
    assert any(r["run_id"] == rid for r in listed["runs"])

    p_stat = _run_module(
        "chemsim.cli",
        ["run-status", "--run-id", rid, "--run-dir", str(run_dir), "--json"],
    )
    assert p_stat.returncode == 0, p_stat.stderr
    stat = json.loads(p_stat.stdout)
    assert stat["run_id"] == rid
    assert stat["status"] == "succeeded"
    assert stat["exit_code"] == 0
    # ChemsimRunSummary compatibility fields
    summary = stat["summary"]
    assert summary["run_id"] == rid
    assert summary["converged"] is True
    assert summary["capture_rate"] is not None
    assert 0.0 < summary["capture_rate"] <= 1.0
    assert summary["reboiler_duty_mj_per_kg_co2"] is not None

    # Unknown run_id returns exit code 1 cleanly without raw traceback
    p_missing = _run_module(
        "chemsim.cli",
        ["run-status", "--run-id", "does-not-exist", "--run-dir", str(run_dir), "--json"],
    )
    assert p_missing.returncode == 1
    assert "Traceback" not in p_missing.stderr
    err_json = json.loads(p_missing.stderr)
    assert err_json["ok"] is False


def test_cli_exit_codes_error_vs_unconverged_and_non_tty_guard(tmp_path: Path):
    """Verify exit code 1 (invalid input/non-TTY, no traceback) and exit code 2 (unconverged/target fail with JSON preserved)."""
    run_dir = tmp_path / "runs"

    # 1. Invalid preset on chemsim-tui -> Exit 1, no raw traceback
    p_bad = _run_module("chemsim.tui_entry", ["--preset", "nonexistent_preset", "--export-canvas", str(tmp_path / "x.canvas")])
    assert p_bad.returncode == 1
    assert "Traceback" not in p_bad.stderr
    assert "Unknown preset" in p_bad.stderr

    # 2. Non-TTY interactive TUI launch -> Exit 1 with clean guidance
    p_tty = _run_module("chemsim.tui_entry", ["--new"])
    assert p_tty.returncode == 1
    assert "Traceback" not in p_tty.stderr
    assert "TTY" in p_tty.stderr

    p_cli_tty = _run_module("chemsim.cli", ["tui", "--new"])
    assert p_cli_tty.returncode == 1
    assert "Traceback" not in p_cli_tty.stderr
    assert "TTY" in p_cli_tty.stderr

    # 3. Unconverged simulation -> Exit 2 AND output JSON still written!
    unconv_out = tmp_path / "unconv.json"
    p_unconv = _run_module(
        "chemsim.cli",
        [
            "simulate",
            "--preset",
            "toy_closed_loop",
            "--max-iter",
            "1",
            "--no-auto-retry",
            "--output",
            str(unconv_out),
            "--run-dir",
            str(run_dir),
        ],
    )
    assert p_unconv.returncode == 2
    assert unconv_out.is_file()
    unconv_data = json.loads(unconv_out.read_text(encoding="utf-8"))
    assert unconv_data["converged"] is False

    # 4. Failing objectives target -> Exit 2 AND JSON stdout valid!
    p_obj_fail = _run_module(
        "chemsim.cli",
        [
            "objectives",
            "--preset",
            "toy_closed_loop",
            "--target-capture",
            "99.9",
            "--json",
            "--run-dir",
            str(run_dir),
        ],
    )
    assert p_obj_fail.returncode == 2
    obj_data = json.loads(p_obj_fail.stdout)
    assert obj_data["converged"] is True
    assert obj_data["all_passed"] is False


def test_cli_import_solvent_duplicate_guard_and_overwrite(tmp_path: Path):
    """Duplicate custom system registration fails without --overwrite and succeeds with --overwrite."""
    db_path = tmp_path / "custom_db.json"
    spec_path = tmp_path / "spec.json"
    vle_path = tmp_path / "vle.csv"
    run_dir = tmp_path / "runs"

    spec_path.write_text(
        json.dumps(
            {
                "system_id": "DUP_GUARD_CO2",
                "amine_name": "DUPAMINE",
                "mw_g_mol": 68.0,
                "forms_carbamate": True,
                "default_wt_frac": 0.30,
            }
        ),
        encoding="utf-8",
    )
    vle_path.write_text(
        "T_C,wt_frac,alpha,P_CO2_kPa\n"
        "40,0.30,0.20,0.15\n"
        "40,0.30,0.35,1.40\n"
        "40,0.30,0.48,11.0\n"
        "80,0.30,0.20,4.20\n"
        "80,0.30,0.35,31.0\n"
        "80,0.30,0.48,150.0\n",
        encoding="utf-8",
    )

    base_args = [
        "import-solvent",
        "--custom-db",
        str(db_path),
        "--spec",
        str(spec_path),
        "--vle",
        str(vle_path),
        "--json",
        "--run-dir",
        str(run_dir),
    ]
    p1 = _run_module("chemsim.cli", base_args)
    assert p1.returncode == 0, p1.stderr
    d1 = json.loads(p1.stdout)
    assert d1["status"] == "created"

    # Second run without --overwrite -> Exit 1 with already_exists
    p2 = _run_module("chemsim.cli", base_args)
    assert p2.returncode == 1
    err2 = json.loads(p2.stderr)
    assert err2["error"]["code"] == "already_exists"
    assert err2["error"]["field_id"] == "system_id"

    # Third run with --overwrite -> Exit 0 with status="updated"
    p3 = _run_module("chemsim.cli", [*base_args, "--overwrite"])
    assert p3.returncode == 0, p3.stderr
    d3 = json.loads(p3.stdout)
    assert d3["status"] == "updated"

    # Idempotent delete-system --if-exists
    p_del1 = _run_module("chemsim.cli", ["delete-system", "--custom-db", str(db_path), "--system-id", "DUP_GUARD_CO2", "--json"])
    assert p_del1.returncode == 0
    p_del2 = _run_module("chemsim.cli", ["delete-system", "--custom-db", str(db_path), "--system-id", "DUP_GUARD_CO2", "--if-exists", "--json"])
    assert p_del2.returncode == 0
    assert json.loads(p_del2.stdout)["status"] == "not_found"
