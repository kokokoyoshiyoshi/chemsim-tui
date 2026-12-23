"""Lightweight atomic JSON Run Store and starter templates for CLI/TUI linkage.

Provides file-system-backed execution tracking (no DB, no web server) with
``ChemsimRunSummary``-compatible summaries so CLI and TUI share ``run_id``
history and users can resume previous studies seamlessly.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chemsim.flowsheet.presets import get_preset, list_presets
from chemsim.flowsheet.serialization import flowsheet_to_dict
from chemsim.thermo.systems import list_systems

DEFAULT_RUN_SUBDIR = Path(".local") / "runs"


def resolve_run_dir(run_dir: str | Path | None = None) -> Path:
    """Resolve the active run directory (explicit arg -> CHEMSIM_RUN_DIR -> .local/runs)."""
    if run_dir is not None and str(run_dir).strip():
        return Path(run_dir)
    env_dir = os.environ.get("CHEMSIM_RUN_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.cwd() / DEFAULT_RUN_SUBDIR


def generate_run_id() -> str:
    """Generate a sortable UTC run ID: YYYYMMDDTHHMMSSZ-<hex8>."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{uuid.uuid4().hex[:8]}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def extract_chemsim_run_summary(
    run_id: str,
    result_payload: dict[str, Any] | None = None,
    *,
    bundle_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a summary dict matching 02_orchestrator ChemsimRunSummary fields."""
    res = result_payload or {}
    kpis = res.get("kpis") or {}
    if not kpis and isinstance(res.get("simulation"), dict):
        kpis = res["simulation"].get("kpis") or {}
    if not kpis and isinstance(res.get("simulation_kpis"), dict):
        kpis = res["simulation_kpis"] or {}

    converged = res.get("converged")
    if converged is None and isinstance(res.get("simulation"), dict):
        converged = res["simulation"].get("converged")

    cap_pct = kpis.get("co2_capture_rate_pct")
    capture_rate = (float(cap_pct) / 100.0) if cap_pct is not None else None

    srd_gj_t = kpis.get("specific_reboiler_duty_GJ_per_tCO2")
    # 1 GJ/tCO2 == 1 MJ/kgCO2 numerically
    reboiler_mj_kg = float(srd_gj_t) if srd_gj_t is not None else None

    return {
        "run_id": run_id,
        "converged": bool(converged) if converged is not None else None,
        "capture_rate": capture_rate,
        "reboiler_duty_mj_per_kg_co2": reboiler_mj_kg,
        "bundle_dir": str(bundle_dir) if bundle_dir is not None else None,
    }


def build_cli_repro_command(
    operation: str = "simulate",
    *,
    flowsheet_path: str | Path | None = None,
    preset: str | None = None,
    run_id: str | None = None,
    mode: str | None = None,
    bundle_dir: str | Path | None = None,
) -> str:
    """Build a reproducible `chemsim` CLI command string for TUI -> CLI handoff."""
    if operation == "run-status" and run_id:
        return f"chemsim run-status --run-id {shlex.quote(run_id)} --json"

    parts = ["chemsim", operation]
    if flowsheet_path:
        parts.extend(["--flowsheet", str(flowsheet_path)])
    elif preset:
        parts.extend(["--preset", str(preset)])
    if operation == "objectives" and mode:
        parts.extend(["--mode", str(mode)])
    if bundle_dir and operation == "simulate":
        parts.extend(["--bundle-dir", str(bundle_dir)])
    parts.append("--json")
    return " ".join(shlex.quote(p) for p in parts)


def create_run(
    operation: str,
    *,
    interface: str = "cli",
    request: dict[str, Any] | None = None,
    flowsheet: dict[str, Any] | None = None,
    flowsheet_path: str | Path | None = None,
    cli_command: str | None = None,
    run_dir: str | Path | None = None,
    run_id: str | None = None,
) -> tuple[str, Path]:
    """Create a new run directory with initial ``status.json`` and ``request.json``."""
    rid = run_id or generate_run_id()
    base = resolve_run_dir(run_dir)
    rdir = base / rid
    now = _utc_now_iso()

    fs_name = ""
    sys_id = ""
    if isinstance(flowsheet, dict):
        fs_name = str(flowsheet.get("name", ""))
        sys_id = str(flowsheet.get("chemical_system_id", ""))

    status_doc: dict[str, Any] = {
        "run_id": rid,
        "operation": str(operation),
        "interface": str(interface),
        "status": "running",
        "exit_code": None,
        "started_at": now,
        "updated_at": now,
        "elapsed_s": 0.0,
        "flowsheet_name": fs_name,
        "chemical_system_id": sys_id,
        "flowsheet_path": str(flowsheet_path) if flowsheet_path else None,
        "cli_command": cli_command,
        "progress": {"completed_evals": 0, "total_evals": None, "message": "started"},
        "summary": extract_chemsim_run_summary(rid),
        "error": None,
    }
    req_doc: dict[str, Any] = {
        "run_id": rid,
        "operation": str(operation),
        "interface": str(interface),
        "started_at": now,
        "request": copy.deepcopy(request) if request is not None else {},
    }
    if isinstance(flowsheet, dict):
        req_doc["flowsheet"] = copy.deepcopy(flowsheet)

    _atomic_write_json(rdir / "request.json", req_doc)
    _atomic_write_json(rdir / "status.json", status_doc)
    return rid, rdir


def update_run_progress(
    run_id: str,
    *,
    message: str,
    completed_evals: int | None = None,
    total_evals: int | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Update progress metadata in ``status.json`` atomically."""
    rdir = resolve_run_dir(run_dir) / run_id
    st_path = rdir / "status.json"
    if not st_path.is_file():
        return None
    doc = json.loads(st_path.read_text(encoding="utf-8"))
    now = _utc_now_iso()
    doc["updated_at"] = now
    try:
        t0 = datetime.fromisoformat(str(doc["started_at"]))
        t1 = datetime.fromisoformat(now)
        doc["elapsed_s"] = round(max(0.0, (t1 - t0).total_seconds()), 3)
    except Exception:
        pass
    prog = dict(doc.get("progress") or {})
    prog["message"] = str(message)
    if completed_evals is not None:
        prog["completed_evals"] = int(completed_evals)
    if total_evals is not None:
        prog["total_evals"] = int(total_evals)
    doc["progress"] = prog
    _atomic_write_json(st_path, doc)
    return doc


def finalize_run(
    run_id: str,
    *,
    status: str,
    exit_code: int,
    result_payload: dict[str, Any] | None = None,
    error: dict[str, Any] | str | None = None,
    bundle_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write ``result.json`` (if provided) and finalize ``status.json`` atomically."""
    rdir = resolve_run_dir(run_dir) / run_id
    st_path = rdir / "status.json"
    if st_path.is_file():
        doc = json.loads(st_path.read_text(encoding="utf-8"))
    else:
        doc = {
            "run_id": run_id,
            "operation": "unknown",
            "interface": "cli",
            "started_at": _utc_now_iso(),
        }

    now = _utc_now_iso()
    doc["status"] = str(status)
    doc["exit_code"] = int(exit_code)
    doc["updated_at"] = now
    try:
        t0 = datetime.fromisoformat(str(doc["started_at"]))
        t1 = datetime.fromisoformat(now)
        doc["elapsed_s"] = round(max(0.0, (t1 - t0).total_seconds()), 3)
    except Exception:
        doc["elapsed_s"] = 0.0

    if result_payload is not None:
        _atomic_write_json(rdir / "result.json", result_payload)
        doc["result_path"] = str(rdir / "result.json")
        doc["summary"] = extract_chemsim_run_summary(
            run_id, result_payload, bundle_dir=bundle_dir
        )
    elif bundle_dir is not None:
        summ = dict(doc.get("summary") or extract_chemsim_run_summary(run_id))
        summ["bundle_dir"] = str(bundle_dir)
        doc["summary"] = summ

    if error is not None:
        if isinstance(error, str):
            doc["error"] = {"code": "runtime_error", "field_id": None, "message": error}
        else:
            doc["error"] = dict(error)
    else:
        doc["error"] = None

    prog = dict(doc.get("progress") or {})
    prog["message"] = str(status)
    doc["progress"] = prog
    _atomic_write_json(st_path, doc)
    return doc


def list_runs(
    *,
    run_dir: str | Path | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recent run status entries sorted newest-first."""
    base = resolve_run_dir(run_dir)
    if not base.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        st_path = child / "status.json"
        if not st_path.is_file():
            continue
        try:
            doc = json.loads(st_path.read_text(encoding="utf-8"))
            doc.setdefault("run_id", child.name)
            doc["run_path"] = str(child)
            entries.append(doc)
        except Exception:
            continue
    entries.sort(key=lambda d: str(d.get("started_at") or d.get("run_id") or ""), reverse=True)
    return entries[: max(1, int(limit))]


def load_run_status(
    run_id: str,
    *,
    run_dir: str | Path | None = None,
    include_result: bool = False,
) -> dict[str, Any]:
    """Load ``status.json`` (and optionally ``result.json``) for a specific ``run_id``."""
    rdir = resolve_run_dir(run_dir) / run_id
    st_path = rdir / "status.json"
    if not st_path.is_file():
        raise KeyError(f"Run ID '{run_id}' not found in {resolve_run_dir(run_dir)}.")
    doc = json.loads(st_path.read_text(encoding="utf-8"))
    doc["run_path"] = str(rdir)
    if include_result:
        res_path = rdir / "result.json"
        doc["result"] = (
            json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else None
        )
    return doc


def load_run_flowsheet(
    run_id: str,
    *,
    run_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover the flowsheet dict associated with a previous ``run_id`` (result -> request)."""
    rdir = resolve_run_dir(run_dir) / run_id
    status_doc = load_run_status(run_id, run_dir=run_dir, include_result=False)

    res_path = rdir / "result.json"
    if res_path.is_file():
        try:
            res_doc = json.loads(res_path.read_text(encoding="utf-8"))
            for key in ("optimal_flowsheet", "flowsheet"):
                if isinstance(res_doc.get(key), dict) and "units" in res_doc[key]:
                    return copy.deepcopy(res_doc[key]), status_doc
            sim = res_doc.get("simulation")
            if isinstance(sim, dict) and isinstance(sim.get("flowsheet"), dict):
                return copy.deepcopy(sim["flowsheet"]), status_doc
        except Exception:
            pass

    req_path = rdir / "request.json"
    if req_path.is_file():
        req_doc = json.loads(req_path.read_text(encoding="utf-8"))
        if isinstance(req_doc.get("flowsheet"), dict) and "units" in req_doc["flowsheet"]:
            return copy.deepcopy(req_doc["flowsheet"]), status_doc

    fs_path = status_doc.get("flowsheet_path")
    if fs_path and Path(fs_path).is_file():
        loaded = json.loads(Path(fs_path).read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and "units" in loaded:
            return loaded, status_doc

    raise ValueError(f"Run '{run_id}' does not contain a recoverable flowsheet snapshot.")


def discover_recent_studies(
    *,
    run_dir: str | Path | None = None,
    search_roots: list[Path] | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Discover resumable previous studies from Run Store AND saved flowsheet JSON files."""
    items: list[dict[str, Any]] = []

    # 1) Recent runs in Run Store that hold a flowsheet snapshot
    for entry in list_runs(run_dir=run_dir, limit=limit):
        rid = str(entry.get("run_id", ""))
        rdir = Path(entry.get("run_path") or (resolve_run_dir(run_dir) / rid))
        has_fs = False
        for fname in ("result.json", "request.json"):
            fpath = rdir / fname
            if fpath.is_file():
                try:
                    raw = json.loads(fpath.read_text(encoding="utf-8"))
                    if (
                        isinstance(raw.get("flowsheet"), dict)
                        or isinstance(raw.get("optimal_flowsheet"), dict)
                        or (isinstance(raw.get("simulation"), dict) and isinstance(raw["simulation"].get("flowsheet"), dict))
                    ):
                        has_fs = True
                        break
                except Exception:
                    pass
        if not has_fs:
            continue
        fs_name = entry.get("flowsheet_name") or entry.get("operation") or rid
        status = str(entry.get("status", "unknown"))
        iface = str(entry.get("interface", "cli")).upper()
        started = str(entry.get("started_at", ""))[:19].replace("T", " ")
        items.append(
            {
                "kind": "run",
                "id": rid,
                "label": f"[{iface} Run] {fs_name} ({entry.get('operation')}, {status})  {started}",
                "run_id": rid,
                "run_dir": str(resolve_run_dir(run_dir)),
                "path": entry.get("flowsheet_path"),
                "updated_at": str(entry.get("updated_at") or entry.get("started_at") or ""),
            }
        )

    # 2) Saved flowsheet JSON files in cwd / outputs / .local (non-recursive + 1 level)
    roots = search_roots if search_roots is not None else [
        Path.cwd(),
        Path.cwd() / "outputs",
        Path.cwd() / ".local",
    ]
    seen_paths: set[Path] = set()
    file_candidates: list[tuple[float, Path, dict[str, Any]]] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            paths = list(root.glob("*.json")) + list(root.glob("*/*.json"))
        except OSError:
            continue
        for p in paths:
            rp = p.resolve()
            if rp in seen_paths or ".local/runs/" in rp.as_posix():
                continue
            seen_paths.add(rp)
            try:
                if rp.stat().st_size > 2_000_000:
                    continue
                data = json.loads(rp.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and isinstance(data.get("units"), list)
                    and isinstance(data.get("connections"), list)
                    and "chemical_system_id" in data
                ):
                    file_candidates.append((rp.stat().st_mtime, rp, data))
            except Exception:
                continue

    file_candidates.sort(key=lambda t: t[0], reverse=True)
    for mtime, rp, data in file_candidates[:limit]:
        ts_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
        rel = rp.name
        try:
            rel = str(rp.relative_to(Path.cwd()))
        except ValueError:
            rel = str(rp)
        fs_name = str(data.get("name") or rp.stem)
        n_u = len(data.get("units") or [])
        items.append(
            {
                "kind": "file",
                "id": str(rp),
                "label": f"[JSON] {fs_name} ({n_u} units) — {rel}  ({ts_str})",
                "path": str(rp),
                "updated_at": ts_str,
            }
        )

    return items[:limit]


def _default_system_id() -> str:
    systems = list_systems()
    return systems[0].id if systems else "TOY_AMINE_A_CO2"


def make_blank_flowsheet(
    *,
    name: str = "New Process Flowsheet",
    chemical_system_id: str | None = None,
    property_package: str = "kent_eisenberg",
) -> dict[str, Any]:
    """Create a valid empty flowsheet dictionary using an active chemical system."""
    sys_id = chemical_system_id or _default_system_id()
    return {
        "name": name.strip() or "New Process Flowsheet",
        "chemical_system_id": sys_id,
        "property_package": property_package,
        "units": [],
        "connections": [],
        "feed_streams": {},
        "tear_guesses": {},
    }


def list_starter_templates() -> list[dict[str, Any]]:
    """Return categorized templates: General process starters + Chemical absorption presets."""
    templates: list[dict[str, Any]] = [
        {
            "id": "__starter_generic_flash__",
            "category": "general",
            "category_label": "汎用プロセス (General Process)",
            "name": "Heater + Flash Separation (加熱・気液分離スターター)",
            "description": "Feed -> Heater -> Flash -> Vapor/Liquid Products (5 units, 最小構成)",
            "property_package": "kent_eisenberg",
        },
        {
            "id": "__starter_gas_compression__",
            "category": "general",
            "category_label": "汎用プロセス (General Process)",
            "name": "Gas Compression & Cooling (ガス圧縮・冷却スターター)",
            "description": "Feed -> Compressor -> Cooler -> Product (4 units, Peng-Robinson EOS)",
            "property_package": "peng_robinson",
        },
    ]
    for p in list_presets():
        templates.append(
            {
                "id": p["id"],
                "category": "absorption",
                "category_label": "化学吸収テンプレート (Chemical Absorption)",
                "name": p.get("name") or p["id"],
                "description": f"Preset '{p['id']}' (system={p.get('chemical_system_id', '-')})",
                "chemical_system_id": p.get("chemical_system_id", ""),
            }
        )
    return templates


def build_starter_template(template_id: str) -> dict[str, Any]:
    """Instantiate either a general starter template or a datapack preset."""
    sys_id = _default_system_id()
    if template_id == "__starter_generic_flash__":
        return {
            "name": "Heater + Flash Starter",
            "chemical_system_id": sys_id,
            "property_package": "kent_eisenberg",
            "units": [
                {
                    "name": "Feed_1",
                    "unit_type": "Feed",
                    "inlet_ports": [],
                    "outlet_ports": ["out"],
                    "params": {
                        "T": 313.15,
                        "P": 150000.0,
                        "molar_flows": {"H2O": 80.0, "CO2": 10.0, "N2": 10.0, "O2": 0.0},
                        "stream_name": "Feed_1_out",
                    },
                    "position": {"x": 80.0, "y": 160.0},
                },
                {
                    "name": "Heater_1",
                    "unit_type": "Heater",
                    "inlet_ports": ["in"],
                    "outlet_ports": ["out"],
                    "params": {"spec": "outlet_temp", "T_out": 373.15, "duty": 0.0, "dP": 5000.0},
                    "position": {"x": 260.0, "y": 160.0},
                },
                {
                    "name": "Flash_1",
                    "unit_type": "Flash",
                    "inlet_ports": ["in"],
                    "outlet_ports": ["vapor", "liquid"],
                    "params": {"spec": "adiabatic", "T": None, "P": 120000.0, "duty": 0.0},
                    "position": {"x": 440.0, "y": 160.0},
                },
                {
                    "name": "VaporProduct",
                    "unit_type": "Product",
                    "inlet_ports": ["in"],
                    "outlet_ports": [],
                    "params": {},
                    "position": {"x": 640.0, "y": 90.0},
                },
                {
                    "name": "LiquidProduct",
                    "unit_type": "Product",
                    "inlet_ports": ["in"],
                    "outlet_ports": [],
                    "params": {},
                    "position": {"x": 640.0, "y": 230.0},
                },
            ],
            "connections": [
                {"stream_name": "S1", "from_unit": "Feed_1", "from_port": "out", "to_unit": "Heater_1", "to_port": "in", "is_tear": False},
                {"stream_name": "S2", "from_unit": "Heater_1", "from_port": "out", "to_unit": "Flash_1", "to_port": "in", "is_tear": False},
                {"stream_name": "VaporOut", "from_unit": "Flash_1", "from_port": "vapor", "to_unit": "VaporProduct", "to_port": "in", "is_tear": False},
                {"stream_name": "LiquidOut", "from_unit": "Flash_1", "from_port": "liquid", "to_unit": "LiquidProduct", "to_port": "in", "is_tear": False},
            ],
            "feed_streams": {},
            "tear_guesses": {},
        }

    if template_id == "__starter_gas_compression__":
        return {
            "name": "Gas Compression Starter",
            "chemical_system_id": sys_id,
            "property_package": "peng_robinson",
            "units": [
                {
                    "name": "GasFeed",
                    "unit_type": "Feed",
                    "inlet_ports": [],
                    "outlet_ports": ["out"],
                    "params": {
                        "T": 313.15,
                        "P": 150000.0,
                        "molar_flows": {"H2O": 1.0, "CO2": 95.0, "N2": 4.0, "O2": 0.0},
                        "stream_name": "GasFeed_out",
                    },
                    "position": {"x": 80.0, "y": 160.0},
                },
                {
                    "name": "Comp_1",
                    "unit_type": "Compressor",
                    "inlet_ports": ["in"],
                    "outlet_ports": ["out"],
                    "params": {"P_out": 500000.0, "pressure_ratio": None, "efficiency": 0.78},
                    "position": {"x": 260.0, "y": 160.0},
                },
                {
                    "name": "AfterCooler",
                    "unit_type": "Heater",
                    "inlet_ports": ["in"],
                    "outlet_ports": ["out"],
                    "params": {"spec": "outlet_temp", "T_out": 313.15, "duty": 0.0, "dP": 10000.0},
                    "position": {"x": 440.0, "y": 160.0},
                },
                {
                    "name": "CompressedGas",
                    "unit_type": "Product",
                    "inlet_ports": ["in"],
                    "outlet_ports": [],
                    "params": {},
                    "position": {"x": 620.0, "y": 160.0},
                },
            ],
            "connections": [
                {"stream_name": "S1", "from_unit": "GasFeed", "from_port": "out", "to_unit": "Comp_1", "to_port": "in", "is_tear": False},
                {"stream_name": "S2", "from_unit": "Comp_1", "from_port": "out", "to_unit": "AfterCooler", "to_port": "in", "is_tear": False},
                {"stream_name": "S3", "from_unit": "AfterCooler", "from_port": "out", "to_unit": "CompressedGas", "to_port": "in", "is_tear": False},
            ],
            "feed_streams": {},
            "tear_guesses": {},
        }

    return flowsheet_to_dict(get_preset(template_id))
