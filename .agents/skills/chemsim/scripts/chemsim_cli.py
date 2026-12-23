#!/usr/bin/env python3
"""Backward-compatible wrapper delegating to the official ``chemsim.cli`` package CLI."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_chemsim_importable() -> None:
    try:
        import chemsim  # noqa: F401
    except ImportError:
        repo_root = Path(__file__).resolve().parents[4]
        backend_dir = repo_root / "backend"
        if backend_dir.is_dir() and str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))


_ensure_chemsim_importable()

from chemsim.cli import build_parser, main  # noqa: E402, F401

if __name__ == "__main__":
    raise SystemExit(main())
