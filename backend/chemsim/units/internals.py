"""Column internals (structured/random packings and sieve/valve trays) registry (data-free core)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal


class StageModel(ABC):
    """Pluggable stage mass/heat transfer model for Column unit operations."""

    @abstractmethod
    def phase_equilibrium_residual(
        self,
        stage_idx: int,
        comp_name: str,
        y_stage: float,
        y_below: float,
        p_eq: float,
        P_stage: float,
        is_condenser: bool,
        is_reboiler: bool,
    ) -> float:
        """Return vapor-phase departure residual y_stage - y_target."""


@dataclass(frozen=True)
class PackingSpec:
    """Geometric and hydraulic correlation parameters for structured or random packings."""

    id: str
    name: str
    packing_type: Literal["structured", "random"]
    specific_area: float  # a_p [m^2/m^3]
    void_fraction: float  # epsilon [-]
    corrugation_angle_deg: float = 45.0  # structured packing theta [deg]
    channel_side: float = 0.017  # characteristic dimension S or nominal d_p [m]
    packing_factor: float = 66.0  # F_p [1/m]
    c_e: float = 0.90  # surface-area / roughness multiplier [-]
    c_l: float = 1.0  # liquid mass-transfer multiplier [-]
    c_v: float = 0.054  # gas mass-transfer multiplier [-]
    c_h: float = 0.130  # dry pressure-drop / hydraulic multiplier [-]
    source: str = ""
    notes: str = ""


@dataclass(frozen=True)
class TraySpec:
    """Geometric and hydraulic correlation parameters for sieve or valve trays."""

    id: str
    name: str
    tray_type: Literal["sieve", "valve"]
    tray_spacing: float  # H_t [m]
    weir_height: float  # h_w [m]
    weir_length_ratio: float = 0.77  # L_w / D_c [-]
    open_area_fraction: float = 0.10  # A_h / A_a [-]
    active_area_fraction: float = 0.80  # A_a / A_t [-]
    hole_diameter: float = 0.005  # d_h [m]
    dry_dp_coeff: float = 0.80  # orifice discharge C_0 [-]
    source: str = ""
    notes: str = ""


PACKING_REGISTRY: dict[str, PackingSpec] = {}
TRAY_REGISTRY: dict[str, TraySpec] = {}


def packing_from_dict(data: dict[str, Any]) -> PackingSpec:
    """Deserialize a PackingSpec from dictionary."""
    return PackingSpec(
        id=str(data["id"]),
        name=str(data.get("name", data["id"])),
        packing_type=data.get("packing_type", "structured"),
        specific_area=float(data["specific_area"]),
        void_fraction=float(data["void_fraction"]),
        corrugation_angle_deg=float(data.get("corrugation_angle_deg", 45.0)),
        channel_side=float(data.get("channel_side", 0.017)),
        packing_factor=float(data.get("packing_factor", 66.0)),
        c_e=float(data.get("c_e", 0.90)),
        c_l=float(data.get("c_l", 1.0)),
        c_v=float(data.get("c_v", 0.054)),
        c_h=float(data.get("c_h", 0.130)),
        source=str(data.get("source", "")),
        notes=str(data.get("notes", "")),
    )


def packing_to_dict(spec: PackingSpec) -> dict[str, Any]:
    """Serialize a PackingSpec to JSON-safe dictionary."""
    return {
        "id": spec.id,
        "name": spec.name,
        "packing_type": spec.packing_type,
        "specific_area": float(spec.specific_area),
        "void_fraction": float(spec.void_fraction),
        "corrugation_angle_deg": float(spec.corrugation_angle_deg),
        "channel_side": float(spec.channel_side),
        "packing_factor": float(spec.packing_factor),
        "c_e": float(spec.c_e),
        "c_l": float(spec.c_l),
        "c_v": float(spec.c_v),
        "c_h": float(spec.c_h),
        "source": spec.source,
        "notes": spec.notes,
    }


def tray_from_dict(data: dict[str, Any]) -> TraySpec:
    """Deserialize a TraySpec from dictionary."""
    return TraySpec(
        id=str(data["id"]),
        name=str(data.get("name", data["id"])),
        tray_type=data.get("tray_type", "sieve"),
        tray_spacing=float(data["tray_spacing"]),
        weir_height=float(data["weir_height"]),
        weir_length_ratio=float(data.get("weir_length_ratio", 0.77)),
        open_area_fraction=float(data.get("open_area_fraction", 0.10)),
        active_area_fraction=float(data.get("active_area_fraction", 0.80)),
        hole_diameter=float(data.get("hole_diameter", 0.005)),
        dry_dp_coeff=float(data.get("dry_dp_coeff", 0.80)),
        source=str(data.get("source", "")),
        notes=str(data.get("notes", "")),
    )


def tray_to_dict(spec: TraySpec) -> dict[str, Any]:
    """Serialize a TraySpec to JSON-safe dictionary."""
    return {
        "id": spec.id,
        "name": spec.name,
        "tray_type": spec.tray_type,
        "tray_spacing": float(spec.tray_spacing),
        "weir_height": float(spec.weir_height),
        "weir_length_ratio": float(spec.weir_length_ratio),
        "open_area_fraction": float(spec.open_area_fraction),
        "active_area_fraction": float(spec.active_area_fraction),
        "hole_diameter": float(spec.hole_diameter),
        "dry_dp_coeff": float(spec.dry_dp_coeff),
        "source": spec.source,
        "notes": spec.notes,
    }


def register_packing(spec: PackingSpec) -> PackingSpec:
    """Register or update a packing specification."""
    PACKING_REGISTRY[spec.id] = spec
    return spec


def get_packing(packing_id: str) -> PackingSpec:
    """Retrieve a packing specification by ID, bootstrapping datapacks if needed."""
    if packing_id not in PACKING_REGISTRY:
        from chemsim.databank.datapack import ensure_bootstrapped

        ensure_bootstrapped()
    if packing_id not in PACKING_REGISTRY:
        raise KeyError(
            f"Unknown packing '{packing_id}'. Available: {sorted(PACKING_REGISTRY)}"
        )
    return PACKING_REGISTRY[packing_id]


def list_packings() -> list[PackingSpec]:
    """Return all loaded packing specifications."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    return list(PACKING_REGISTRY.values())


def clear_packings() -> None:
    """Clear all registered packings."""
    PACKING_REGISTRY.clear()


def register_tray(spec: TraySpec) -> TraySpec:
    """Register or update a tray specification."""
    TRAY_REGISTRY[spec.id] = spec
    return spec


def get_tray(tray_id: str) -> TraySpec:
    """Retrieve a tray specification by ID, bootstrapping datapacks if needed."""
    if tray_id not in TRAY_REGISTRY:
        from chemsim.databank.datapack import ensure_bootstrapped

        ensure_bootstrapped()
    if tray_id not in TRAY_REGISTRY:
        raise KeyError(f"Unknown tray '{tray_id}'. Available: {sorted(TRAY_REGISTRY)}")
    return TRAY_REGISTRY[tray_id]


def list_trays() -> list[TraySpec]:
    """Return all loaded tray specifications."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    return list(TRAY_REGISTRY.values())


def clear_trays() -> None:
    """Clear all registered trays."""
    TRAY_REGISTRY.clear()
