"""Data-free flowsheet preset loader backed by external datapacks."""

from __future__ import annotations

from chemsim.databank.datapack import PRESET_REGISTRY, ensure_bootstrapped
from chemsim.flowsheet.graph import Flowsheet
from chemsim.flowsheet.serialization import flowsheet_from_dict


def get_preset(preset_id: str) -> Flowsheet:
    """Instantiate a flowsheet preset from the active loaded datapacks."""
    ensure_bootstrapped()
    if preset_id not in PRESET_REGISTRY:
        raise KeyError(f"Unknown preset '{preset_id}'. Available: {list(PRESET_REGISTRY)}")
    return flowsheet_from_dict(PRESET_REGISTRY[preset_id])


def list_presets() -> list[dict[str, str]]:
    """Return metadata for all loaded flowsheet presets."""
    ensure_bootstrapped()
    items = []
    for pid, data in PRESET_REGISTRY.items():
        items.append(
            {
                "id": pid,
                "name": str(data.get("name", pid)),
                "chemical_system_id": str(data.get("chemical_system_id", "")),
            }
        )
    return items
