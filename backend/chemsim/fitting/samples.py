"""Data-free fitting sample accessor backed by external datapacks."""

from __future__ import annotations

from typing import Any

from chemsim.databank.datapack import SAMPLE_REGISTRY, ensure_bootstrapped


def get_fitting_samples() -> dict[str, Any]:
    """Return all fitting sample datasets from the active loaded datapacks."""
    ensure_bootstrapped()
    return {k: dict(v) for k, v in SAMPLE_REGISTRY.items()}
