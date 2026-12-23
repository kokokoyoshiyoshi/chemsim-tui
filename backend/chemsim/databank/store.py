"""Persistent JSON store for user-fitted custom components and solvent systems."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from chemsim.core.components import (
    COMPONENT_DATABANK,
    AmineKinetics,
    AmineSpec,
    ChemicalSystem,
    Component,
    register_component,
)
from chemsim.databank.datapack import DATAPACKS_DIR, DATAPACK_SYSTEM_IDS

DEFAULT_STORE_PATH = DATAPACKS_DIR / "local" / "custom_databank.json"


def get_store_path(path: str | Path | None = None) -> Path:
    """Resolve the active JSON store path, respecting CHEMSIM_CUSTOM_DB env override."""
    if path is not None:
        return Path(path)
    env_path = os.environ.get("CHEMSIM_CUSTOM_DB")
    if env_path:
        return Path(env_path)
    return DEFAULT_STORE_PATH


def component_to_dict(comp: Component) -> dict[str, Any]:
    """Serialize a Component dataclass to JSON-safe dictionary."""
    out: dict[str, Any] = {
        "name": comp.name,
        "formula": comp.formula,
        "mw": float(comp.mw),
        "role": comp.role,
        "volatile": bool(comp.volatile),
        "cation_charge": int(comp.cation_charge),
        "apparent_co2_stoich": float(comp.apparent_co2_stoich),
        "cp_ig_coeffs": [float(x) for x in comp.cp_ig_coeffs],
        "cp_liq_coeffs": [float(x) for x in comp.cp_liq_coeffs],
        "dh_vap_ref": float(comp.dh_vap_ref),
        "psat_model": comp.psat_model,
        "psat_params": [float(x) for x in comp.psat_params],
        "density_model": comp.density_model,
        "density_params": [float(x) for x in comp.density_params],
        "henry_inert_params": (
            [float(x) for x in comp.henry_inert_params]
            if comp.henry_inert_params is not None
            else None
        ),
        "Tc": float(comp.Tc) if comp.Tc is not None else None,
        "Pc": float(comp.Pc) if comp.Pc is not None else None,
        "omega": float(comp.omega) if comp.omega is not None else None,
        "source": comp.source,
        "notes": comp.notes,
        "provenance": dict(comp.provenance) if comp.provenance else {},
        "is_custom": bool(comp.is_custom),
    }
    if comp.cation_name:
        out["cation_name"] = comp.cation_name
    if comp.cation_stoich > 0.0:
        out["cation_stoich"] = float(comp.cation_stoich)
    if comp.cation_valence > 0:
        out["cation_valence"] = int(comp.cation_valence)
    return out


def component_from_dict(data: dict[str, Any]) -> Component:
    """Deserialize a Component dataclass from dictionary."""
    cp_ig = tuple(float(x) for x in data.get("cp_ig_coeffs", (0.0, 0.0, 0.0, 0.0)))
    cp_liq = tuple(float(x) for x in data.get("cp_liq_coeffs", (0.0, 0.0)))
    henry_raw = data.get("henry_inert_params")
    return Component(
        name=str(data["name"]),
        formula=str(data.get("formula", data["name"])),
        mw=float(data["mw"]),
        role=data.get("role", "amine"),
        volatile=bool(data.get("volatile", True)),
        cation_charge=int(data.get("cation_charge", 0)),
        apparent_co2_stoich=float(data.get("apparent_co2_stoich", 0.0)),
        cation_name=str(data.get("cation_name", "")),
        cation_stoich=float(data.get("cation_stoich", 0.0)),
        cation_valence=int(data.get("cation_valence", 0)),
        cp_ig_coeffs=(cp_ig[0], cp_ig[1], cp_ig[2], cp_ig[3]),
        cp_liq_coeffs=(cp_liq[0], cp_liq[1]),
        dh_vap_ref=float(data.get("dh_vap_ref", 0.0)),
        psat_model=data.get("psat_model", "none"),
        psat_params=tuple(float(x) for x in data.get("psat_params", ())),
        density_model=data.get("density_model", "linear"),
        density_params=tuple(float(x) for x in data.get("density_params", (1000.0, -0.75))),
        henry_inert_params=(
            (float(henry_raw[0]), float(henry_raw[1])) if henry_raw is not None else None
        ),
        Tc=float(data["Tc"]) if data.get("Tc") is not None else None,
        Pc=float(data["Pc"]) if data.get("Pc") is not None else None,
        omega=float(data["omega"]) if data.get("omega") is not None else None,
        source=str(data.get("source", "")),
        notes=str(data.get("notes", "")),
        provenance=dict(data.get("provenance") or {}),
        is_custom=bool(data.get("is_custom", True)),
    )


def amine_spec_to_dict(spec: AmineSpec) -> dict[str, Any]:
    """Serialize an AmineSpec to JSON-safe dictionary."""
    out: dict[str, Any] = {
        "component_name": spec.component_name,
        "protonation_lnK_coeffs": [float(x) for x in spec.protonation_lnK_coeffs],
        "forms_carbamate": bool(spec.forms_carbamate),
        "carbamate_lnK_coeffs": (
            [float(x) for x in spec.carbamate_lnK_coeffs]
            if spec.carbamate_lnK_coeffs is not None
            else None
        ),
        "dh_abs_carbamate": float(spec.dh_abs_carbamate),
        "dh_abs_bicarbonate": float(spec.dh_abs_bicarbonate),
        "enrtl_true_K_coeffs": {
            k: [float(v) for v in vals] for k, vals in spec.enrtl_true_K_coeffs.items()
        },
        "kinetics": (
            {
                "k2_ref": float(spec.kinetics.k2_ref),
                "ea_J_mol": float(spec.kinetics.ea_J_mol),
                "T_ref_K": float(spec.kinetics.T_ref_K),
                "reaction_order_amine": float(spec.kinetics.reaction_order_amine),
            }
            if spec.kinetics is not None
            else None
        ),
        "source": spec.source,
        "notes": spec.notes,
    }
    if spec.is_diamine:
        out["valence"] = int(spec.valence)
        out["protonation2_lnK_coeffs"] = (
            [float(x) for x in spec.protonation2_lnK_coeffs]
            if spec.protonation2_lnK_coeffs is not None
            else None
        )
        out["zwitterion_lnK_coeffs"] = (
            [float(x) for x in spec.zwitterion_lnK_coeffs]
            if spec.zwitterion_lnK_coeffs is not None
            else None
        )
        out["dicarbamate_lnK_coeffs"] = (
            [float(x) for x in spec.dicarbamate_lnK_coeffs]
            if spec.dicarbamate_lnK_coeffs is not None
            else None
        )
        out["dh_abs_dicarbamate"] = (
            float(spec.dh_abs_dicarbamate) if spec.dh_abs_dicarbamate is not None else None
        )
    return out


def _opt_4tuple(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    vals = [float(x) for x in raw]
    while len(vals) < 4:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2], vals[3])


def amine_spec_from_dict(data: dict[str, Any]) -> AmineSpec:
    """Deserialize an AmineSpec from dictionary."""
    kp = _opt_4tuple(data["protonation_lnK_coeffs"])
    assert kp is not None
    kc = _opt_4tuple(data.get("carbamate_lnK_coeffs"))
    kp2 = _opt_4tuple(data.get("protonation2_lnK_coeffs"))
    kpz = _opt_4tuple(data.get("zwitterion_lnK_coeffs"))
    kc2 = _opt_4tuple(data.get("dicarbamate_lnK_coeffs"))
    enrtl_raw = data.get("enrtl_true_K_coeffs", {}) or {}
    enrtl = {
        str(k): (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
        for k, v in enrtl_raw.items()
    }
    kin_raw = data.get("kinetics")
    kinetics = (
        AmineKinetics(
            k2_ref=float(kin_raw["k2_ref"]),
            ea_J_mol=float(kin_raw["ea_J_mol"]),
            T_ref_K=float(kin_raw.get("T_ref_K", 298.15)),
            reaction_order_amine=float(kin_raw.get("reaction_order_amine", 1.0)),
        )
        if isinstance(kin_raw, dict)
        else None
    )
    dh_c2_raw = data.get("dh_abs_dicarbamate")
    return AmineSpec(
        component_name=str(data["component_name"]),
        protonation_lnK_coeffs=kp,
        forms_carbamate=bool(data["forms_carbamate"]),
        carbamate_lnK_coeffs=kc,
        dh_abs_carbamate=float(data.get("dh_abs_carbamate", 0.0)),
        dh_abs_bicarbonate=float(data.get("dh_abs_bicarbonate", -58000.0)),
        valence=int(data.get("valence", 2 if (kp2 or kpz or kc2) else 1)),
        protonation2_lnK_coeffs=kp2,
        zwitterion_lnK_coeffs=kpz,
        dicarbamate_lnK_coeffs=kc2,
        dh_abs_dicarbamate=float(dh_c2_raw) if dh_c2_raw is not None else None,
        enrtl_true_K_coeffs=enrtl,
        kinetics=kinetics,
        source=str(data.get("source", "")),
        notes=str(data.get("notes", "")),
    )


def system_to_dict(sys: ChemicalSystem) -> dict[str, Any]:
    """Serialize a ChemicalSystem to JSON-safe dictionary."""
    return {
        "id": sys.id,
        "name": sys.name,
        "description": sys.description,
        "components": list(sys.components),
        "amines": [amine_spec_to_dict(a) for a in sys.amines],
        "acid_gases": list(sys.acid_gases),
        "strong_electrolytes": list(sys.strong_electrolytes),
        "default_solvent_wt_frac": float(sys.default_solvent_wt_frac),
        "primary_amine": sys.primary_amine,
        "equilibria_id": sys.equilibria_id,
        "enrtl_params": dict(sys.enrtl_params),
        "source": sys.source,
        "notes": sys.notes,
        "is_custom": bool(sys.is_custom),
    }


def system_from_dict(data: dict[str, Any]) -> ChemicalSystem:
    """Deserialize a ChemicalSystem from dictionary."""
    return ChemicalSystem(
        id=str(data["id"]),
        name=str(data["name"]),
        description=str(data.get("description", "")),
        components=[str(c) for c in data["components"]],
        amines=[amine_spec_from_dict(a) for a in data.get("amines", [])],
        acid_gases=[str(a) for a in data.get("acid_gases", ["CO2"])],
        strong_electrolytes=[str(e) for e in data.get("strong_electrolytes", [])],
        default_solvent_wt_frac=float(data.get("default_solvent_wt_frac", 0.30)),
        primary_amine=data.get("primary_amine"),
        equilibria_id=str(data.get("equilibria_id", "default")),
        enrtl_params=dict(data.get("enrtl_params", {}) or {}),
        source=str(data.get("source", "")),
        notes=str(data.get("notes", "")),
        provenance=dict(data.get("provenance") or {}),
        is_custom=bool(data.get("is_custom", True)),
    )


def _read_raw_store(store_path: Path) -> dict[str, Any]:
    if not store_path.exists():
        return {"components": {}, "systems": {}}
    try:
        data = json.loads(store_path.read_text(encoding="utf-8"))
        return {
            "components": dict(data.get("components", {})),
            "systems": dict(data.get("systems", {})),
        }
    except Exception:
        return {"components": {}, "systems": {}}


def read_custom_store(path: str | Path | None = None) -> dict[str, Any]:
    """Read raw custom components/systems dict from the active JSON store."""
    return _read_raw_store(get_store_path(path))


def _write_raw_store(store_path: Path, data: dict[str, Any]) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_custom_databank(path: str | Path | None = None) -> dict[str, int]:
    """Load persisted custom components and systems into the in-memory registries."""
    from chemsim.thermo.systems import register_system

    store_path = get_store_path(path)
    raw = _read_raw_store(store_path)

    n_comp = 0
    for c_data in raw["components"].values():
        comp = component_from_dict(c_data)
        register_component(comp)
        n_comp += 1

    n_sys = 0
    for s_data in raw["systems"].values():
        sys_obj = system_from_dict(s_data)
        if sys_obj.id not in DATAPACK_SYSTEM_IDS:
            register_system(sys_obj)
            n_sys += 1

    return {"components_loaded": n_comp, "systems_loaded": n_sys}


def save_custom_component(
    comp: Component, path: str | Path | None = None
) -> Component:
    """Register a custom component in memory and persist it to disk."""
    register_component(comp)
    store_path = get_store_path(path)
    raw = _read_raw_store(store_path)
    raw["components"][comp.name] = component_to_dict(comp)
    _write_raw_store(store_path, raw)
    return comp


def save_custom_system(
    system: ChemicalSystem,
    components: list[Component] | None = None,
    path: str | Path | None = None,
) -> ChemicalSystem:
    """Register custom components + chemical system in memory and persist to disk."""
    from chemsim.thermo.systems import register_system

    if system.id in DATAPACK_SYSTEM_IDS:
        raise ValueError(f"Cannot overwrite protected datapack system '{system.id}'.")

    store_path = get_store_path(path)
    raw = _read_raw_store(store_path)

    if components:
        for comp in components:
            register_component(comp)
            raw["components"][comp.name] = component_to_dict(comp)

    for comp_name in system.components:
        if comp_name not in COMPONENT_DATABANK:
            raise KeyError(
                f"Component '{comp_name}' referenced by system '{system.id}' is not registered."
            )

    register_system(system)
    raw["systems"][system.id] = system_to_dict(system)
    _write_raw_store(store_path, raw)
    return system


def delete_custom_system(system_id: str, path: str | Path | None = None) -> None:
    """Delete a user-registered custom system from memory and persistent store."""
    from chemsim.thermo.systems import unregister_system

    if system_id in DATAPACK_SYSTEM_IDS:
        raise ValueError(f"Cannot delete protected datapack system '{system_id}'.")

    unregister_system(system_id)
    store_path = get_store_path(path)
    raw = _read_raw_store(store_path)
    if system_id in raw["systems"]:
        del raw["systems"][system_id]
        _write_raw_store(store_path, raw)
