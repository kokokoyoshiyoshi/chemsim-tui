"""Aqueous electrolyte equilibrium & solubility correlation containers (data-free core)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EquilibriumCorrelation:
    """Temperature correlation ln(K) = A + B/T + C*ln(T) + D*T with optional unit scaling.

    Multiplying by ``scale_factor`` converts mole-fraction correlations consistently
    to mol/L (molarity) or Pa/(mol/L) for Henry's law constants.
    """

    A: float
    B: float
    C: float = 0.0
    D: float = 0.0
    scale_factor: float = 1.0

    def eval(self, T: float) -> float:
        """Evaluate the equilibrium or Henry constant at temperature T [K]."""
        T_safe = max(250.0, min(T, 600.0))
        ln_val = self.A + self.B / T_safe + self.C * math.log(T_safe) + self.D * T_safe
        return math.exp(max(-100.0, min(ln_val, 100.0))) * self.scale_factor

    def to_dict(self) -> dict[str, float]:
        """Serialize correlation coefficients."""
        return {
            "A": float(self.A),
            "B": float(self.B),
            "C": float(self.C),
            "D": float(self.D),
            "scale_factor": float(self.scale_factor),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EquilibriumCorrelation:
        """Deserialize correlation coefficients from dictionary."""
        return cls(
            A=float(data["A"]),
            B=float(data["B"]),
            C=float(data.get("C", 0.0)),
            D=float(data.get("D", 0.0)),
            scale_factor=float(data.get("scale_factor", 1.0)),
        )


@dataclass(frozen=True)
class AcidGasEquilibrium:
    """Data-driven aqueous dissociation, Henry solubility, and enthalpy spec for an acid gas.

    Models monoprotic (``K_a2=None``) and diprotic (``K_a2`` set) proton-dissociating
    acid gases such as H2S, SO2, HCl, HF, or HCN::

        HA(aq) <-> H+ + A-   (K_a1 [mol/L])
        A-     <-> H+ + A2-  (K_a2 [mol/L], optional)
    """

    component_name: str
    K_a1: EquilibriumCorrelation
    H: EquilibriumCorrelation
    anion1_name: str
    K_a2: EquilibriumCorrelation | None = None
    anion2_name: str | None = None
    dh_phys: float = -20000.0
    dh_1: float = -30000.0
    dh_2: float = -30000.0
    cp_aq: float = 80.0
    source: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize AcidGasEquilibrium to dictionary."""
        return {
            "component_name": self.component_name,
            "K_a1": self.K_a1.to_dict(),
            "K_a2": self.K_a2.to_dict() if self.K_a2 is not None else None,
            "H": self.H.to_dict(),
            "anion1_name": self.anion1_name,
            "anion2_name": self.anion2_name,
            "dh_phys": float(self.dh_phys),
            "dh_1": float(self.dh_1),
            "dh_2": float(self.dh_2),
            "cp_aq": float(self.cp_aq),
            "source": self.source,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> AcidGasEquilibrium:
        """Deserialize AcidGasEquilibrium from dictionary."""
        k2_raw = data.get("K_a2")
        an2_raw = data.get("anion2_name")
        return cls(
            component_name=str(data.get("component_name", name)),
            K_a1=EquilibriumCorrelation.from_dict(data["K_a1"]),
            K_a2=EquilibriumCorrelation.from_dict(k2_raw) if k2_raw is not None else None,
            H=EquilibriumCorrelation.from_dict(data["H"]),
            anion1_name=str(data["anion1_name"]),
            anion2_name=str(an2_raw) if an2_raw is not None else None,
            dh_phys=float(data.get("dh_phys", -20000.0)),
            dh_1=float(data.get("dh_1", -30000.0)),
            dh_2=float(data.get("dh_2", -30000.0)),
            cp_aq=float(data.get("cp_aq", 80.0)),
            source=str(data.get("source", "")),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class AqueousEquilibria:
    """Injected background aqueous dissociation, Henry solubility, and reaction enthalpy parameters."""

    id: str
    K_w: EquilibriumCorrelation
    K_CO2_1: EquilibriumCorrelation
    K_CO2_2: EquilibriumCorrelation
    H_CO2: EquilibriumCorrelation
    K_H2S_1: EquilibriumCorrelation
    K_H2S_2: EquilibriumCorrelation
    H_H2S: EquilibriumCorrelation
    dh_phys_co2: float
    dh_co3: float
    dh_default_bicarb: float
    cp_co2_aq: float
    dh_phys_h2s: float
    dh_hs: float
    dh_s2: float
    cp_h2s_aq: float
    acid_gases: dict[str, AcidGasEquilibrium] = field(default_factory=dict)
    source: str = ""
    notes: str = ""

    def get_acid_gas_map(self) -> dict[str, AcidGasEquilibrium]:
        """Return all non-CO2 dissociating acid gas specs, auto-including legacy H2S."""
        out: dict[str, AcidGasEquilibrium] = {}
        if "H2S" not in self.acid_gases:
            out["H2S"] = AcidGasEquilibrium(
                component_name="H2S",
                K_a1=self.K_H2S_1,
                K_a2=self.K_H2S_2,
                H=self.H_H2S,
                anion1_name="HS-",
                anion2_name="S2-",
                dh_phys=float(self.dh_phys_h2s),
                dh_1=float(self.dh_hs),
                dh_2=float(self.dh_s2),
                cp_aq=float(self.cp_h2s_aq),
                source=self.source,
                notes="Legacy H2S aqueous dissociation mapping",
            )
        for k, v in self.acid_gases.items():
            out[str(k)] = v
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize AqueousEquilibria to dictionary."""
        out: dict[str, Any] = {
            "id": self.id,
            "K_w": self.K_w.to_dict(),
            "K_CO2_1": self.K_CO2_1.to_dict(),
            "K_CO2_2": self.K_CO2_2.to_dict(),
            "H_CO2": self.H_CO2.to_dict(),
            "K_H2S_1": self.K_H2S_1.to_dict(),
            "K_H2S_2": self.K_H2S_2.to_dict(),
            "H_H2S": self.H_H2S.to_dict(),
            "dh_phys_co2": float(self.dh_phys_co2),
            "dh_co3": float(self.dh_co3),
            "dh_default_bicarb": float(self.dh_default_bicarb),
            "cp_co2_aq": float(self.cp_co2_aq),
            "dh_phys_h2s": float(self.dh_phys_h2s),
            "dh_hs": float(self.dh_hs),
            "dh_s2": float(self.dh_s2),
            "cp_h2s_aq": float(self.cp_h2s_aq),
            "source": self.source,
            "notes": self.notes,
        }
        if self.acid_gases:
            out["acid_gases"] = {k: v.to_dict() for k, v in self.acid_gases.items()}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AqueousEquilibria:
        """Deserialize AqueousEquilibria from dictionary."""
        raw_ag = data.get("acid_gases") or {}
        parsed_ag: dict[str, AcidGasEquilibrium] = {
            str(k): AcidGasEquilibrium.from_dict(str(k), v) for k, v in raw_ag.items()
        }
        return cls(
            id=str(data["id"]),
            K_w=EquilibriumCorrelation.from_dict(data["K_w"]),
            K_CO2_1=EquilibriumCorrelation.from_dict(data["K_CO2_1"]),
            K_CO2_2=EquilibriumCorrelation.from_dict(data["K_CO2_2"]),
            H_CO2=EquilibriumCorrelation.from_dict(data["H_CO2"]),
            K_H2S_1=EquilibriumCorrelation.from_dict(data["K_H2S_1"]),
            K_H2S_2=EquilibriumCorrelation.from_dict(data["K_H2S_2"]),
            H_H2S=EquilibriumCorrelation.from_dict(data["H_H2S"]),
            dh_phys_co2=float(data["dh_phys_co2"]),
            dh_co3=float(data["dh_co3"]),
            dh_default_bicarb=float(data["dh_default_bicarb"]),
            cp_co2_aq=float(data["cp_co2_aq"]),
            dh_phys_h2s=float(data["dh_phys_h2s"]),
            dh_hs=float(data["dh_hs"]),
            dh_s2=float(data["dh_s2"]),
            cp_h2s_aq=float(data["cp_h2s_aq"]),
            acid_gases=parsed_ag,
            source=str(data.get("source", "")),
            notes=str(data.get("notes", "")),
        )


EQUILIBRIA_REGISTRY: dict[str, AqueousEquilibria] = {}


def register_equilibria(eq: AqueousEquilibria) -> AqueousEquilibria:
    """Register an AqueousEquilibria parameter set in memory."""
    EQUILIBRIA_REGISTRY[eq.id] = eq
    return eq


def clear_equilibria() -> None:
    """Clear all registered AqueousEquilibria entries."""
    EQUILIBRIA_REGISTRY.clear()


def get_default_equilibria_id() -> str:
    """Return the active preferred AqueousEquilibria ID from loaded datapacks."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    if not EQUILIBRIA_REGISTRY:
        raise KeyError("No AqueousEquilibria loaded. Load a datapack first.")
    # Prefer later-loaded override (e.g. reference_literature over synthetic_demo)
    return list(EQUILIBRIA_REGISTRY.keys())[-1]


def get_equilibria(eq_id: str = "default") -> AqueousEquilibria:
    """Fetch an AqueousEquilibria parameter set by ID (or active default)."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    if eq_id == "default":
        eq_id = get_default_equilibria_id()
    if eq_id not in EQUILIBRIA_REGISTRY:
        raise KeyError(
            f"Unknown AqueousEquilibria '{eq_id}'. Loaded: {list(EQUILIBRIA_REGISTRY)}"
        )
    return EQUILIBRIA_REGISTRY[eq_id]


def list_equilibria() -> list[AqueousEquilibria]:
    """List all currently loaded AqueousEquilibria entries."""
    from chemsim.databank.datapack import ensure_bootstrapped

    ensure_bootstrapped()
    return list(EQUILIBRIA_REGISTRY.values())
