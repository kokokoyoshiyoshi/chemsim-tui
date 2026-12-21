"""Thermodynamic property packages and pure-component property correlations."""

from __future__ import annotations

from chemsim.core.components import ChemicalSystem
from chemsim.thermo.activity_models import NRTLPackage, UNIQUACPackage
from chemsim.thermo.base import FlashResult, PropertyPackage, SpeciationResult
from chemsim.thermo.cubic_eos import (
    CubicEOSPackage,
    PengRobinsonPackage,
    PRPenelouxPackage,
    PRSVPackage,
    RedlichKwongPackage,
    SRKPackage,
)
from chemsim.thermo.enrtl import ElectrolyteNRTLPackage
from chemsim.thermo.kent_eisenberg import KentEisenbergPackage
from chemsim.thermo.phase_hazards import (
    check_flowsheet_phase_hazards,
    check_stream_phase_hazards,
    ch4_hydrate_formation_temp_C,
    co2_hydrate_formation_temp_C,
    co2_sublimation_pressure_bar,
)
from chemsim.thermo.steam_table import SteamTablePackage, water_psat_iapws, water_tsat_iapws
from chemsim.thermo.systems import SYSTEM_REGISTRY, get_system, list_systems

AVAILABLE_PROPERTY_PACKAGES: tuple[str, ...] = (
    "kent_eisenberg",
    "enrtl",
    "peng_robinson",
    "pr_peneloux",
    "prsv",
    "srk",
    "rk",
    "nrtl",
    "uniquac",
    "steam",
)


def canonical_property_package_name(model: str) -> str:
    """Normalize a property package identifier to its canonical name."""
    key = model.strip().lower().replace("-", "_")
    if key in ("kent_eisenberg", "ke"):
        return "kent_eisenberg"
    if key in ("enrtl", "e_nrtl", "electrolyte_nrtl"):
        return "enrtl"
    if key in ("peng_robinson", "pr", "pr_eos"):
        return "peng_robinson"
    if key in ("pr_peneloux", "pr_vt", "peng_robinson_peneloux", "peng_robinson_vt"):
        return "pr_peneloux"
    if key in ("prsv", "prsv1", "peng_robinson_stryjek_vera"):
        return "prsv"
    if key in ("srk", "soave_redlich_kwong", "srk_eos"):
        return "srk"
    if key in ("rk", "redlich_kwong", "rk_eos"):
        return "rk"
    if key in ("nrtl",):
        return "nrtl"
    if key in ("uniquac",):
        return "uniquac"
    if key in ("steam", "steam_table", "iapws", "iapws97", "iapws_if97", "water"):
        return "steam"
    raise ValueError(
        f"Unknown property package '{model}'. Supported: {', '.join(AVAILABLE_PROPERTY_PACKAGES)}."
    )


def create_property_package(
    system: ChemicalSystem,
    model: str = "kent_eisenberg",
) -> PropertyPackage:
    """Instantiate a PropertyPackage by canonical name or alias."""
    canon = canonical_property_package_name(model)
    if canon == "kent_eisenberg":
        return KentEisenbergPackage(system)
    if canon == "enrtl":
        return ElectrolyteNRTLPackage(system)
    if canon == "peng_robinson":
        return PengRobinsonPackage(system)
    if canon == "pr_peneloux":
        return PRPenelouxPackage(system)
    if canon == "prsv":
        return PRSVPackage(system)
    if canon == "srk":
        return SRKPackage(system)
    if canon == "rk":
        return RedlichKwongPackage(system)
    if canon == "nrtl":
        return NRTLPackage(system)
    if canon == "uniquac":
        return UNIQUACPackage(system)
    if canon == "steam":
        return SteamTablePackage(system)
    raise ValueError(
        f"Unknown property package '{model}'. Supported: {', '.join(AVAILABLE_PROPERTY_PACKAGES)}."
    )


__all__ = [
    "AVAILABLE_PROPERTY_PACKAGES",
    "CubicEOSPackage",
    "ElectrolyteNRTLPackage",
    "FlashResult",
    "KentEisenbergPackage",
    "NRTLPackage",
    "PRPenelouxPackage",
    "PRSVPackage",
    "PengRobinsonPackage",
    "PropertyPackage",
    "RedlichKwongPackage",
    "SRKPackage",
    "SYSTEM_REGISTRY",
    "SpeciationResult",
    "SteamTablePackage",
    "UNIQUACPackage",
    "canonical_property_package_name",
    "ch4_hydrate_formation_temp_C",
    "check_flowsheet_phase_hazards",
    "check_stream_phase_hazards",
    "co2_hydrate_formation_temp_C",
    "co2_sublimation_pressure_bar",
    "create_property_package",
    "get_system",
    "list_systems",
    "water_psat_iapws",
    "water_tsat_iapws",
]
