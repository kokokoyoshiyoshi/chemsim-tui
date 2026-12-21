"""Abstract property package interface and shared thermodynamic result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from chemsim.core.components import ChemicalSystem
from chemsim.core.stream import MaterialStream


@dataclass
class SpeciationResult:
    """True liquid-phase ionic and molecular speciation at (T, n_liq)."""

    T: float  # K
    liquid_volume_L: float  # L
    liquid_density: float  # kg/m^3
    pH: float
    ionic_strength: float  # mol/L
    co2_loading: float | None  # mol apparent CO2 / mol total amine (if amines present)
    h2s_loading: float | None  # mol apparent H2S / mol total amine
    concentrations: dict[str, float] = field(default_factory=dict)  # mol/L
    true_mole_fractions: dict[str, float] = field(default_factory=dict)  # dimensionless
    activity_coefficients: dict[str, float] = field(default_factory=dict)  # dimensionless


@dataclass
class FlashResult:
    """Result of a vapor-liquid equilibrium flash calculation."""

    T: float  # K
    P: float  # Pa
    vapor_fraction: float  # 0..1
    vapor_flows: dict[str, float]
    liquid_flows: dict[str, float]
    enthalpy: float  # W
    liquid_enthalpy: float  # W
    vapor_enthalpy: float  # W
    speciation: SpeciationResult
    k_values: dict[str, float]
    converged: bool = True
    iterations: int = 0
    compressibility_factor: float | None = None
    gas_density: float | None = None


class PropertyPackage(ABC):
    """Pluggable thermodynamic property package interface.

    Phase 1 provides ``KentEisenbergPackage``.
    Phase 2 provides ``ElectrolyteNRTLPackage``.
    Phase 3 adds ``PengRobinsonPackage`` for real-gas / supercritical CO2 compression
    and liquefaction sections.
    """

    package_name: str = "generic"

    def __init__(self, system: ChemicalSystem) -> None:
        self.system = system

    @abstractmethod
    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        """Compute true aqueous speciation [mol/L] and pH for apparent liquid flows."""

    @abstractmethod
    def equilibrium_partial_pressures(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        """Return equilibrium vapor partial pressures P_eq_i [Pa] for each component."""

    @abstractmethod
    def liquid_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        """Total enthalpy [W] of apparent liquid flows at T [K] relative to IG at 298.15 K."""

    @abstractmethod
    def vapor_enthalpy(self, T: float, n_vap: dict[str, float]) -> float:
        """Total enthalpy [W] of vapor flows at T [K] relative to IG at 298.15 K."""

    @abstractmethod
    def flash_TP(self, T: float, P: float, n_tot: dict[str, float]) -> FlashResult:
        """Isothermal-isobaric two-phase VLE flash."""

    @abstractmethod
    def flash_PH(
        self, P: float, H_target: float, n_tot: dict[str, float], T_guess: float | None = None
    ) -> FlashResult:
        """Isobaric-isenthalpic two-phase VLE flash."""

    def k_values(
        self, T: float, P: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        """Compute apparent K_i = y_eq_i / x_app_i at (T, P, n_liq)."""
        peq = self.equilibrium_partial_pressures(T, n_liq, spec=spec)
        l_tot = sum(max(0.0, n_liq.get(c, 0.0)) for c in self.system.components)
        k_vals: dict[str, float] = {}
        for comp in self.system.components:
            n_i = max(0.0, n_liq.get(comp, 0.0))
            if l_tot <= 1.0e-18 or n_i <= 1.0e-18:
                k_vals[comp] = peq.get(comp, 0.0) / max(P, 1.0)
            else:
                x_i = n_i / l_tot
                k_vals[comp] = peq.get(comp, 0.0) / (max(P, 1.0) * x_i)
        return k_vals

    def update_stream(self, stream: MaterialStream) -> MaterialStream:
        """Flash stream at (stream.T, stream.P) and populate all computed properties."""
        res = self.flash_TP(stream.T, stream.P, stream.molar_flows)
        return self.apply_flash_to_stream(stream, res)

    def apply_flash_to_stream(
        self, stream: MaterialStream, res: FlashResult
    ) -> MaterialStream:
        """Populate a MaterialStream from a FlashResult."""
        from chemsim.core.components import get_component

        stream.T = float(res.T)
        stream.P = float(res.P)
        stream.vapor_fraction = float(res.vapor_fraction)
        stream.vapor_flows = dict(res.vapor_flows)
        stream.liquid_flows = dict(res.liquid_flows)
        stream.enthalpy = float(res.enthalpy)
        tot = stream.total_molar_flow()
        stream.molar_enthalpy = float(res.enthalpy / tot) if tot > 1.0e-18 else 0.0
        stream.mass_flow = stream.compute_mass_flow()
        stream.liquid_density = float(res.speciation.liquid_density)
        liq_mass = sum(
            max(0.0, res.liquid_flows.get(c, 0.0)) * get_component(c).mw
            for c in self.system.components
        )
        stream.vol_flow_liq = liq_mass / max(stream.liquid_density, 100.0)
        stream.speciation = dict(res.speciation.concentrations)
        stream.pH = res.speciation.pH if res.speciation.liquid_volume_L > 1.0e-16 else None
        stream.co2_loading = res.speciation.co2_loading

        # Compute CO2-free amine wt fraction in liquid phase
        amine_mass = sum(
            max(0.0, res.liquid_flows.get(a.component_name, 0.0))
            * get_component(a.component_name).mw
            for a in self.system.amines
        )
        water_mass = max(0.0, res.liquid_flows.get("H2O", 0.0)) * get_component("H2O").mw
        denom = amine_mass + water_mass
        stream.amine_wt_frac = (amine_mass / denom) if denom > 1.0e-18 else None
        stream.property_package = self.package_name
        stream.compressibility_factor = (
            float(res.compressibility_factor)
            if res.compressibility_factor is not None
            else None
        )
        stream.gas_density = (
            float(res.gas_density) if res.gas_density is not None else None
        )
        return stream
