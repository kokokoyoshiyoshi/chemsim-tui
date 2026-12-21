"""Standalone CLI entrypoint for launching ChemSim TUI and Obsidian exports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from chemsim.databank import bootstrap_datapacks
from chemsim.flowsheet import (
    FlowsheetSolver,
    export_calculation_bundle,
    export_obsidian_canvas,
    flowsheet_from_dict,
    flowsheet_to_dict,
    get_preset,
    list_presets,
)
from chemsim.flowsheet.tui import run_topology_tui


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chemsim-tui",
        description="ChemSim Terminal UI (TUI) and Obsidian Canvas / Markdown exporter.",
    )
    parser.add_argument(
        "--preset",
        default="toy_closed_loop",
        help="Flowsheet preset ID to open (default: toy_closed_loop).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Load a flowsheet JSON file instead of a preset.",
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
        "--curses",
        action="store_true",
        help="Force stdlib curses fallback instead of Textual.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    bootstrap_datapacks(args.datapacks, force=True)

    if args.list_presets:
        for p in list_presets():
            print(f"{p['id']}\t{p.get('name', '')}")
        return 0

    if args.file is not None:
        fs_dict = json.loads(args.file.read_text(encoding="utf-8"))
        fs = flowsheet_from_dict(fs_dict)
    else:
        fs = get_preset(args.preset)
        fs_dict = flowsheet_to_dict(fs)

    if args.bundle_dir is not None:
        res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-5).solve()
        info = export_calculation_bundle(fs, res, args.bundle_dir)
        print(f"Exported bundle to {args.bundle_dir} (converged={res.converged}, files={len(info['files'])})")
        return 0

    if args.export_canvas is not None:
        res = FlowsheetSolver(fs, max_iter=60, tol=1.0e-5).solve()
        export_obsidian_canvas(args.export_canvas, fs, res, include_stream_table_card=True)
        print(f"Exported Obsidian Canvas to {args.export_canvas} (converged={res.converged})")
        return 0

    run_topology_tui(fs_dict, save_path=args.save, prefer_textual=not args.curses)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
