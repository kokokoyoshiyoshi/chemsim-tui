"""Standalone CLI entrypoint for launching ChemSim TUI and Obsidian exports."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Sequence

from chemsim.databank import bootstrap_datapacks
from chemsim.flowsheet import (
    flowsheet_to_dict,
    get_preset,
    list_presets,
    load_run_flowsheet,
    make_blank_flowsheet,
)
from chemsim.flowsheet.tui import run_topology_tui
from chemsim.interface.operations import (
    OperationValidationError,
    execute_export_bundle,
    execute_export_canvas,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chemsim-tui",
        description=(
            "ChemSim Terminal UI (TUI) and Obsidian Canvas / Markdown exporter. "
            "Run with no source flag to open the Start Launcher (resume previous study, "
            "pick a template, or build from scratch)."
        ),
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--preset",
        default=None,
        help="Flowsheet preset ID to open directly (e.g. toy_closed_loop).",
    )
    src.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Load a flowsheet JSON file directly.",
    )
    src.add_argument(
        "--run-id",
        default=None,
        help="Resume the flowsheet from a previous CLI/TUI run ID.",
    )
    src.add_argument(
        "--new",
        action="store_true",
        help="Start directly with a blank flowsheet to build from scratch.",
    )
    parser.add_argument(
        "--datapacks",
        default=None,
        help="Comma-separated datapack IDs (e.g. synthetic_demo).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Default save path when saving edits from the TUI.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Directory for Run Store history (default: CHEMSIM_RUN_DIR or .local/runs).",
    )
    parser.add_argument(
        "--no-run-record",
        action="store_true",
        help="Do not persist a run_id record during export/simulation.",
    )
    parser.add_argument(
        "--export-canvas",
        type=Path,
        default=None,
        help="Export Obsidian Canvas (.canvas) without launching interactive TUI.",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Run simulation and export full Obsidian-ready bundle (report.md, .canvas, .d2, CSV, JSON).",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List available flowsheet presets and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON to stdout (for non-interactive flags).",
    )
    parser.add_argument(
        "--curses",
        action="store_true",
        help="Force stdlib curses fallback instead of Textual.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full Python traceback on error.",
    )
    return parser


def _emit_error(exc: Exception, *, as_json: bool, debug: bool) -> int:
    if debug or os.environ.get("CHEMSIM_DEBUG") == "1":
        traceback.print_exc(file=sys.stderr)
    if isinstance(exc, OperationValidationError):
        err_obj = exc.to_dict()
    else:
        err_obj = {"code": type(exc).__name__.lower(), "field_id": None, "message": str(exc)}
    if as_json:
        print(json.dumps({"ok": False, "error": err_obj}, ensure_ascii=False), file=sys.stderr)
    else:
        print(f"Error [chemsim-tui]: {err_obj['message']}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)
    debug = bool(args.debug)

    try:
        bootstrap_datapacks(args.datapacks, force=True)

        if args.list_presets:
            presets = list_presets()
            if as_json:
                print(json.dumps({"presets": presets}, indent=2, ensure_ascii=False))
            else:
                for p in presets:
                    print(f"{p['id']}\t{p.get('name', '')}")
            return 0

        explicit_source = any(
            (args.preset is not None, args.file is not None, args.run_id is not None, bool(args.new))
        )
        effective_preset: str | None = args.preset
        save_target: Path | None = args.save

        if args.file is not None:
            if not args.file.is_file():
                raise FileNotFoundError(f"Flowsheet file not found: {args.file}")
            fs_dict = json.loads(args.file.read_text(encoding="utf-8"))
            if save_target is None:
                save_target = args.file
        elif args.run_id is not None:
            fs_dict, st_doc = load_run_flowsheet(args.run_id, run_dir=args.run_dir)
            if save_target is None and st_doc.get("flowsheet_path"):
                save_target = Path(st_doc["flowsheet_path"])
        elif args.new:
            fs_dict = make_blank_flowsheet()
        elif args.preset is not None:
            fs_dict = flowsheet_to_dict(get_preset(args.preset))
        elif args.bundle_dir is not None or args.export_canvas is not None:
            # Backward-compatible default for non-interactive export commands
            effective_preset = "toy_closed_loop"
            fs_dict = flowsheet_to_dict(get_preset(effective_preset))
        else:
            # Interactive launch with no source flag -> Start Launcher screen!
            fs_dict = make_blank_flowsheet()

        if args.bundle_dir is not None:
            info, rc = execute_export_bundle(
                fs_dict,
                args.bundle_dir,
                interface="cli",
                record_run=not args.no_run_record,
                run_dir=args.run_dir,
                flowsheet_path=args.file,
                preset=effective_preset,
            )
            if as_json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Exported bundle to {args.bundle_dir} "
                    f"(converged={info['converged']}, files={len(info['files'])}"
                    f"{', run_id=' + info['run_id'] if info.get('run_id') else ''})"
                )
            return rc

        if args.export_canvas is not None:
            info, rc = execute_export_canvas(
                fs_dict,
                args.export_canvas,
                interface="cli",
                record_run=not args.no_run_record,
                run_dir=args.run_dir,
                flowsheet_path=args.file,
                preset=effective_preset,
            )
            if as_json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Exported Obsidian Canvas to {args.export_canvas} "
                    f"(converged={info['converged']}"
                    f"{', run_id=' + info['run_id'] if info.get('run_id') else ''})"
                )
            return rc

        run_topology_tui(
            fs_dict,
            save_path=save_target,
            prefer_textual=not args.curses,
            show_launcher=not explicit_source,
            run_dir=args.run_dir,
            require_tty=True,
        )
        return 0
    except Exception as exc:
        return _emit_error(exc, as_json=as_json, debug=debug)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
