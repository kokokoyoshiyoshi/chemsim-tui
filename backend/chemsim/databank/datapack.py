"""External JSON datapack loader and registry orchestration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from chemsim.core.components import clear_components, register_component
from chemsim.thermo.chemistry import (
    AqueousEquilibria,
    clear_equilibria,
    register_equilibria,
)
from chemsim.units.internals import (
    clear_packings,
    clear_trays,
    packing_from_dict,
    register_packing,
    register_tray,
    tray_from_dict,
)

DATAPACKS_DIR = Path(__file__).resolve().parents[3] / "datapacks"
LOCAL_DATAPACKS_DIR = DATAPACKS_DIR / "local"

LOADED_DATAPACKS: list[dict[str, Any]] = []
DATAPACK_SYSTEM_IDS: set[str] = set()
PRESET_REGISTRY: dict[str, dict[str, Any]] = {}
SAMPLE_REGISTRY: dict[str, dict[str, Any]] = {}
_BOOTSTRAPPED: bool = False


def _reset_all_registries() -> None:
    from chemsim.thermo.systems import SYSTEM_REGISTRY

    clear_equilibria()
    clear_components()
    clear_packings()
    clear_trays()
    SYSTEM_REGISTRY.clear()
    DATAPACK_SYSTEM_IDS.clear()
    PRESET_REGISTRY.clear()
    SAMPLE_REGISTRY.clear()
    LOADED_DATAPACKS.clear()


def load_datapack_dict(
    pack: dict[str, Any],
    mark_protected: bool = True,
    persist_local: bool = False,
) -> dict[str, Any]:
    """Load an already-parsed datapack dictionary into active in-memory registries."""
    from chemsim.databank.store import component_from_dict, system_from_dict
    from chemsim.thermo.systems import register_system

    meta = dict(pack.get("meta", {}))
    pack_id = str(meta.get("id", "custom_pack"))

    for eq_data in pack.get("aqueous_equilibria", []):
        register_equilibria(AqueousEquilibria.from_dict(eq_data))

    comp_names: list[str] = []
    for c_data in pack.get("components", []):
        comp = component_from_dict(c_data)
        register_component(comp)
        comp_names.append(comp.name)

    sys_ids: list[str] = []
    for s_data in pack.get("systems", []):
        sys_obj = system_from_dict(s_data)
        register_system(sys_obj)
        sys_ids.append(sys_obj.id)
        if mark_protected:
            DATAPACK_SYSTEM_IDS.add(sys_obj.id)

    preset_ids: list[str] = []
    for pid, flowsheet_dict in (pack.get("presets", {}) or {}).items():
        PRESET_REGISTRY[str(pid)] = dict(flowsheet_dict)
        preset_ids.append(str(pid))

    for sid, sample_dict in (pack.get("fitting_samples", {}) or {}).items():
        SAMPLE_REGISTRY[str(sid)] = dict(sample_dict)

    packing_ids: list[str] = []
    for p_data in pack.get("packings", []) or []:
        p_spec = packing_from_dict(p_data)
        register_packing(p_spec)
        packing_ids.append(p_spec.id)

    tray_ids: list[str] = []
    for t_data in pack.get("trays", []) or []:
        t_spec = tray_from_dict(t_data)
        register_tray(t_spec)
        tray_ids.append(t_spec.id)

    summary = {
        "id": pack_id,
        "name": str(meta.get("name", pack_id)),
        "license": str(meta.get("license", "")),
        "is_literature_free": bool(meta.get("is_literature_free", False)),
        "description": str(meta.get("description", "")),
        "system_ids": sys_ids,
        "preset_ids": preset_ids,
        "component_names": comp_names,
        "packing_ids": packing_ids,
        "tray_ids": tray_ids,
    }
    # Replace existing metadata summary if re-importing same pack id
    LOADED_DATAPACKS[:] = [d for d in LOADED_DATAPACKS if d["id"] != pack_id]
    LOADED_DATAPACKS.append(summary)

    if persist_local:
        LOCAL_DATAPACKS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = LOCAL_DATAPACKS_DIR / f"{pack_id}.json"
        out_path.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def load_datapack_file(path: str | Path, mark_protected: bool = True) -> dict[str, Any]:
    """Read and load a datapack JSON file from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Datapack file not found: {p}")
    pack = json.loads(p.read_text(encoding="utf-8"))
    return load_datapack_dict(pack, mark_protected=mark_protected)


def _resolve_datapack_path(token: str) -> Path:
    p = Path(token)
    if p.exists():
        return p
    if not token.endswith(".json"):
        cand = DATAPACKS_DIR / f"{token}.json"
        if cand.exists():
            return cand
        cand_local = LOCAL_DATAPACKS_DIR / f"{token}.json"
        if cand_local.exists():
            return cand_local
    cand2 = DATAPACKS_DIR / token
    if cand2.exists():
        return cand2
    raise FileNotFoundError(f"Cannot resolve datapack '{token}' inside {DATAPACKS_DIR}")


def bootstrap_datapacks(spec: str | None = None, force: bool = False) -> list[dict[str, Any]]:
    """Initialize all registries from external datapacks and custom local store.

    Resolution rules:
    - If ``spec`` or ``CHEMSIM_DATAPACKS`` is provided (comma-separated pack names or paths),
      loads strictly those datapacks in order (e.g. ``CHEMSIM_DATAPACKS=synthetic_demo``).
    - Otherwise loads ``synthetic_demo.json`` followed by ``reference_literature.json``
      (if present on disk), plus any local custom packs and ``custom_databank.json``.
    """
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED and not force:
        return list(LOADED_DATAPACKS)

    from chemsim.databank.store import DEFAULT_STORE_PATH, get_store_path, load_custom_databank

    _reset_all_registries()

    env_spec = spec if spec is not None else os.environ.get("CHEMSIM_DATAPACKS")
    if env_spec is not None and env_spec.strip():
        tokens = [t.strip() for t in env_spec.split(",") if t.strip()]
        for tok in tokens:
            load_datapack_file(_resolve_datapack_path(tok), mark_protected=True)
    else:
        synth = DATAPACKS_DIR / "synthetic_demo.json"
        if synth.exists():
            load_datapack_file(synth, mark_protected=True)

        ref = DATAPACKS_DIR / "reference_literature.json"
        if ref.exists():
            load_datapack_file(ref, mark_protected=True)

        # Load any extra user-imported datapacks placed in datapacks/local/
        if LOCAL_DATAPACKS_DIR.exists():
            excluded_stores = {get_store_path().resolve(), DEFAULT_STORE_PATH.resolve()}
            for extra in sorted(LOCAL_DATAPACKS_DIR.glob("*.json")):
                if extra.resolve() in excluded_stores:
                    continue
                raw_extra = json.loads(extra.read_text(encoding="utf-8"))
                # Skip custom-databank store files (whose "components" is a dict, not a list)
                if isinstance(raw_extra, dict) and isinstance(raw_extra.get("components"), list):
                    load_datapack_dict(raw_extra, mark_protected=False)

    # Load user-fitted custom solvents (respecting CHEMSIM_CUSTOM_DB if set)
    load_custom_databank()
    _BOOTSTRAPPED = True
    return list(LOADED_DATAPACKS)


def ensure_bootstrapped() -> None:
    """Lazy one-time bootstrap hook called by registries on demand."""
    if not _BOOTSTRAPPED:
        bootstrap_datapacks()


def list_datapacks() -> list[dict[str, Any]]:
    """Return metadata summaries of all currently loaded datapacks."""
    ensure_bootstrapped()
    return list(LOADED_DATAPACKS)
