"""Boundary Feed and Product unit blocks."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Feed(UnitOperation):
    """Boundary feed stream generator block."""

    unit_type = "Feed"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "T": 313.15,
            "P": 105000.0,
            "molar_flows": {"H2O": 6.0, "CO2": 12.0, "N2": 77.0, "O2": 5.0},
            "stream_name": f"{name}_out",
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return []

    @property
    def outlet_ports(self) -> list[str]:
        return ["out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        T = float(self.params.get("T", 313.15))
        P = float(self.params.get("P", 101325.0))
        raw_flows = self.params.get("molar_flows", {})
        flows = {c: max(0.0, float(raw_flows.get(c, 0.0))) for c in thermo.system.components}
        stream = MaterialStream(
            name=str(self.params.get("stream_name", f"{self.name}_out")),
            T=T,
            P=P,
            molar_flows=flows,
        )
        thermo.update_stream(stream)
        self.results = {
            "T_C": stream.T - 273.15,
            "P_bar": stream.P * 1.0e-5,
            "total_molar_flow": stream.total_molar_flow(),
            "mass_flow": stream.mass_flow,
            "enthalpy_W": stream.enthalpy,
            "vapor_fraction": stream.vapor_fraction,
        }
        return {"out": stream}


class Product(UnitOperation):
    """Boundary product sink block recording outlet stream metrics."""

    unit_type = "Product"

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return []

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            self.warnings.append("No inlet stream connected to Product block.")
            return {}
        self.results = {
            "T_C": s_in.T - 273.15,
            "P_bar": s_in.P * 1.0e-5,
            "total_molar_flow": s_in.total_molar_flow(),
            "mass_flow": s_in.mass_flow,
            "enthalpy_W": s_in.enthalpy,
            "vapor_fraction": s_in.vapor_fraction,
            "co2_loading": s_in.co2_loading,
        }
        return {}
