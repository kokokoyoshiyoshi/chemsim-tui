"""Component, amine reaction spec, and chemical system data models (data-free core)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ComponentRole = Literal["solvent", "amine", "acid_gas", "inert", "strong_electrolyte"]


@dataclass(frozen=True)
class Component:
    """Pure chemical component properties and correlation parameters."""

    name: str
    formula: str
    mw: float  # kg/mol
    role: ComponentRole
    volatile: bool = True
    cation_charge: int = 0
    apparent_co2_stoich: float = 0.0
    # Optional strong-electrolyte cation metadata (data-driven alternative to hardcoded K2CO3/NaOH)
    cation_name: str = ""
    cation_stoich: float = 0.0
    cation_valence: int = 0
    # Ideal gas heat capacity: Cp_ig(T) = a + b*T + c*T^2 + d*T^3 [J/(mol*K)]
    cp_ig_coeffs: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # Liquid heat capacity: Cp_liq(T) = a + b*(T - T_REF) [J/(mol*K)]
    cp_liq_coeffs: tuple[float, float] = (0.0, 0.0)
    # Standard enthalpy of vaporization at T_REF = 298.15 K [J/mol]
    dh_vap_ref: float = 0.0
    # Vapor pressure model:
    #   'dippr101' -> exp(A + B/T + C*ln(T) + D*T^2) [Pa]
    #   'antoine'  -> exp(A + B/(T + C)) [Pa]
    psat_model: Literal["dippr101", "antoine", "none"] = "none"
    psat_params: tuple[float, ...] = ()
    # Liquid density model: 'kell' (t0, c1, c2, c3), 'linear' (rho_ref, d_rho_dT), 'molar_vol' (V_m [m^3/mol])
    density_model: Literal["kell", "linear", "molar_vol"] = "molar_vol"
    density_params: tuple[float, ...] = (4.0e-5,)
    # Henry's law constant for inert physical gases (mole-fraction scale [Pa]):
    # H(T) = H_298 * exp(E_T * (1/T_REF - 1/T))
    henry_inert_params: tuple[float, float] | None = None
    # Cubic EOS critical properties (optional; used by Peng-Robinson EOS)
    Tc: float | None = None  # Critical temperature [K]
    Pc: float | None = None  # Critical pressure [Pa]
    omega: float | None = None  # Pitzer acentric factor [-]
    # Provenance metadata
    source: str = ""
    notes: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    is_custom: bool = False


@dataclass(frozen=True)
class AmineKinetics:
    """Second-order CO2-amine reaction kinetics k2(T) = k2_ref * exp(-Ea/R * (1/T - 1/T_ref))."""

    k2_ref: float  # m^3 / (mol * s) at T_ref_K
    ea_J_mol: float  # J / mol
    T_ref_K: float = 298.15
    reaction_order_amine: float = 1.0


@dataclass(frozen=True)
class AmineSpec:
    """Thermodynamic equilibrium and heat-of-absorption metadata for an amine."""

    component_name: str
    # Apparent protonation dissociation K_p = [B][H+]/[BH+] [mol/L]
    # ln(K_p) = A + B/T + C*ln(T) + D*T
    protonation_lnK_coeffs: tuple[float, float, float, float]
    forms_carbamate: bool
    # Apparent carbamate hydrolysis K_c = [B][HCO3-]/[BCOO-] [mol/L]
    carbamate_lnK_coeffs: tuple[float, float, float, float] | None = None
    # Differential enthalpy of CO2 absorption from CO2(g) [J/mol CO2] (negative = exothermic)
    dh_abs_carbamate: float = 0.0
    dh_abs_bicarbonate: float = -58000.0
    # Optional diamine (polyamine) extensions (e.g. Piperazine: PZH2^2+, H+PZCOO-, PZ(COO-)2)
    valence: int = 1
    # 2nd protonation dissociation K_p2 = [BH+][H+]/[BH2^2+] [mol/L]
    protonation2_lnK_coeffs: tuple[float, float, float, float] | None = None
    # Zwitterionic protonated carbamate dissociation K_pz = [BCOO-][H+]/[H+BCOO-] [mol/L]
    zwitterion_lnK_coeffs: tuple[float, float, float, float] | None = None
    # Dicarbamate hydrolysis K_c2 = [BCOO-][HCO3-]/[B(COO-)2] [mol/L]
    dicarbamate_lnK_coeffs: tuple[float, float, float, float] | None = None
    # Optional 2nd carbamate differential heat of absorption [J/mol CO2] (defaults to dh_abs_carbamate)
    dh_abs_dicarbamate: float | None = None
    # Optional Phase 2 e-NRTL mole-fraction scale true equilibrium constants
    enrtl_true_K_coeffs: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict
    )
    kinetics: AmineKinetics | None = None
    source: str = ""
    notes: str = ""

    @property
    def is_diamine(self) -> bool:
        """Return True if this amine uses multi-site diamine speciation."""
        return (
            self.valence >= 2
            or self.protonation2_lnK_coeffs is not None
            or self.zwitterion_lnK_coeffs is not None
            or self.dicarbamate_lnK_coeffs is not None
        )


@dataclass(frozen=True)
class ChemicalSystem:
    """Data-driven definition of a chemical absorption solvent system."""

    id: str
    name: str
    description: str
    components: list[str]
    amines: list[AmineSpec]
    acid_gases: list[str]
    strong_electrolytes: list[str] = field(default_factory=list)
    default_solvent_wt_frac: float = 0.30
    primary_amine: str | None = None
    equilibria_id: str = "default"
    enrtl_params: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    notes: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    is_custom: bool = False


# Populated dynamically from external datapacks (see chemsim.databank.datapack)
COMPONENT_DATABANK: dict[str, Component] = {}


def get_component(name: str) -> Component:
    """Fetch component definition by name, ensuring datapacks are loaded."""
    if name not in COMPONENT_DATABANK:
        from chemsim.databank.datapack import ensure_bootstrapped

        ensure_bootstrapped()
    if name not in COMPONENT_DATABANK:
        raise KeyError(f"Unknown component '{name}'. Available: {list(COMPONENT_DATABANK)}")
    return COMPONENT_DATABANK[name]


def register_component(comp: Component) -> Component:
    """Register or update a component in the in-memory component databank."""
    COMPONENT_DATABANK[comp.name] = comp
    return comp


def clear_components() -> None:
    """Clear all components from the in-memory component databank."""
    COMPONENT_DATABANK.clear()


def resolve_electrolyte_cation(comp: Component) -> tuple[str, float, int]:
    """Return ``(cation_name, cation_stoich, cation_valence)`` for a strong electrolyte.

    Uses explicit metadata on ``comp`` when provided; otherwise falls back cleanly to
    legacy defaults for ``K2CO3``, ``NaOH``, or generic monovalent cations based on
    ``comp.cation_charge``.
    """
    if comp.cation_name:
        val = int(comp.cation_valence) if comp.cation_valence > 0 else 1
        stoich = (
            float(comp.cation_stoich)
            if comp.cation_stoich > 0.0
            else (float(comp.cation_charge) / val if comp.cation_charge > 0 else 1.0)
        )
        return comp.cation_name, stoich, val

    if comp.name == "K2CO3":
        return "K+", 2.0, 1
    if comp.name == "NaOH":
        return "Na+", 1.0, 1

    if comp.cation_charge > 0:
        val = int(comp.cation_valence) if comp.cation_valence > 0 else 1
        stoich = (
            float(comp.cation_stoich)
            if comp.cation_stoich > 0.0
            else float(comp.cation_charge) / val
        )
        return f"{comp.name}_cat+", stoich, val
    return "", 0.0, 0
