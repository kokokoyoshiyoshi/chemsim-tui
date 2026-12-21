"""Registry of loaded chemical absorption solvent systems (populated via datapacks)."""

from __future__ import annotations

from chemsim.core.components import ChemicalSystem

SYSTEM_REGISTRY: dict[str, ChemicalSystem] = {}


def register_system(system: ChemicalSystem) -> ChemicalSystem:
    """Register or update a chemical system in the active system registry."""
    SYSTEM_REGISTRY[system.id] = system
    return system


def unregister_system(system_id: str) -> None:
    """Remove a custom chemical system from the in-memory registry."""
    from chemsim.databank.datapack import DATAPACK_SYSTEM_IDS

    if system_id in DATAPACK_SYSTEM_IDS:
        raise ValueError(f"Cannot unregister protected datapack system '{system_id}'.")
    SYSTEM_REGISTRY.pop(system_id, None)


def get_system(system_id: str) -> ChemicalSystem:
    """Lookup a registered chemical system by ID."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    if system_id not in SYSTEM_REGISTRY:
        raise KeyError(
            f"Unknown chemical system '{system_id}'. Available: {list(SYSTEM_REGISTRY)}"
        )
    return SYSTEM_REGISTRY[system_id]


def list_systems() -> list[ChemicalSystem]:
    """Return all registered chemical systems in stable display order."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    return list(SYSTEM_REGISTRY.values())
