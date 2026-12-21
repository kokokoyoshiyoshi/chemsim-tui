"""Material stream data model and summary helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chemsim.core.components import COMPONENT_DATABANK
from chemsim.core.units import K_to_C, Pa_to_bar, W_to_kW


@dataclass
class MaterialStream:
    """Represents a material stream in the process flowsheet.

    All component molar flows represent apparent molecular components [mol/s].
    """

    name: str
    T: float  # K
    P: float  # Pa
    molar_flows: dict[str, float] = field(default_factory=dict)

    # Computed thermodynamic state
    vapor_fraction: float = 0.0
    vapor_flows: dict[str, float] = field(default_factory=dict)
    liquid_flows: dict[str, float] = field(default_factory=dict)
    enthalpy: float = 0.0  # W (J/s)
    molar_enthalpy: float = 0.0  # J/mol
    mass_flow: float = 0.0  # kg/s
    vol_flow_liq: float = 0.0  # m^3/s
    liquid_density: float = 1000.0  # kg/m^3

    # Electrolyte & absorption metrics
    speciation: dict[str, float] = field(default_factory=dict)  # mol/L in liquid
    pH: float | None = None
    co2_loading: float | None = None  # mol apparent CO2 / mol total amine
    amine_wt_frac: float | None = None  # CO2-free amine mass fraction in liquid

    # Real-gas / EOS & property package metadata
    property_package: str | None = None
    compressibility_factor: float | None = None  # Z factor of primary/vapor phase
    gas_density: float | None = None  # kg/m^3 of vapor/supercritical phase

    def total_molar_flow(self) -> float:
        """Total apparent molar flow [mol/s]."""
        return float(sum(max(0.0, v) for v in self.molar_flows.values()))

    def vapor_molar_flow(self) -> float:
        """Total vapor phase molar flow [mol/s]."""
        return float(sum(max(0.0, v) for v in self.vapor_flows.values()))

    def liquid_molar_flow(self) -> float:
        """Total apparent liquid phase molar flow [mol/s]."""
        return float(sum(max(0.0, v) for v in self.liquid_flows.values()))

    def mole_fractions(self, phase: str = "total") -> dict[str, float]:
        """Compute mole fractions for 'total', 'vapor', or 'liquid' phase."""
        if phase == "vapor":
            flows = self.vapor_flows
        elif phase == "liquid":
            flows = self.liquid_flows
        else:
            flows = self.molar_flows
        tot = sum(max(0.0, v) for v in flows.values())
        if tot <= 1.0e-18:
            return {k: 0.0 for k in flows}
        return {k: max(0.0, v) / tot for k, v in flows.items()}

    def compute_mass_flow(self) -> float:
        """Calculate total mass flow [kg/s] directly from component MWs."""
        total_kg_s = 0.0
        for comp_name, n_dot in self.molar_flows.items():
            comp = COMPONENT_DATABANK.get(comp_name)
            if comp is not None:
                total_kg_s += max(0.0, n_dot) * comp.mw
        return float(total_kg_s)

    def copy(self, new_name: str | None = None) -> MaterialStream:
        """Return a deep copy of this stream."""
        return MaterialStream(
            name=new_name if new_name is not None else self.name,
            T=float(self.T),
            P=float(self.P),
            molar_flows={k: float(v) for k, v in self.molar_flows.items()},
            vapor_fraction=float(self.vapor_fraction),
            vapor_flows={k: float(v) for k, v in self.vapor_flows.items()},
            liquid_flows={k: float(v) for k, v in self.liquid_flows.items()},
            enthalpy=float(self.enthalpy),
            molar_enthalpy=float(self.molar_enthalpy),
            mass_flow=float(self.mass_flow),
            vol_flow_liq=float(self.vol_flow_liq),
            liquid_density=float(self.liquid_density),
            speciation={k: float(v) for k, v in self.speciation.items()},
            pH=float(self.pH) if self.pH is not None else None,
            co2_loading=float(self.co2_loading) if self.co2_loading is not None else None,
            amine_wt_frac=float(self.amine_wt_frac) if self.amine_wt_frac is not None else None,
            property_package=self.property_package,
            compressibility_factor=(
                float(self.compressibility_factor)
                if self.compressibility_factor is not None
                else None
            ),
            gas_density=float(self.gas_density) if self.gas_density is not None else None,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize stream into an engineering summary dictionary for API/UI."""
        tot_mol = self.total_molar_flow()
        mass = self.mass_flow if self.mass_flow > 0.0 or tot_mol <= 1e-15 else self.compute_mass_flow()
        return {
            "name": self.name,
            "T_K": float(self.T),
            "T_C": float(K_to_C(self.T)),
            "P_Pa": float(self.P),
            "P_bar": float(Pa_to_bar(self.P)),
            "vapor_fraction": float(self.vapor_fraction),
            "total_molar_flow": float(tot_mol),
            "mass_flow": float(mass),
            "vol_flow_liq_m3_s": float(self.vol_flow_liq),
            "liquid_density": float(self.liquid_density),
            "enthalpy_W": float(self.enthalpy),
            "enthalpy_kW": float(W_to_kW(self.enthalpy)),
            "molar_enthalpy_J_mol": float(self.molar_enthalpy),
            "molar_flows": {k: float(v) for k, v in self.molar_flows.items()},
            "mole_fractions": self.mole_fractions("total"),
            "vapor_flows": {k: float(v) for k, v in self.vapor_flows.items()},
            "liquid_flows": {k: float(v) for k, v in self.liquid_flows.items()},
            "vapor_mole_fractions": self.mole_fractions("vapor"),
            "liquid_mole_fractions": self.mole_fractions("liquid"),
            "speciation": {k: float(v) for k, v in self.speciation.items()},
            "pH": float(self.pH) if self.pH is not None else None,
            "co2_loading": float(self.co2_loading) if self.co2_loading is not None else None,
            "amine_wt_frac": float(self.amine_wt_frac) if self.amine_wt_frac is not None else None,
            "property_package": self.property_package,
            "compressibility_factor": (
                float(self.compressibility_factor)
                if self.compressibility_factor is not None
                else None
            ),
            "gas_density": float(self.gas_density) if self.gas_density is not None else None,
        }
