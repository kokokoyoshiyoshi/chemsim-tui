"""Isenthalpic throttling valve unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Valve(UnitOperation):
    """Adiabatic isenthalpic expansion / throttling valve."""

    unit_type = "Valve"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {"P_out": 101325.0, "dP": None}
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Valve '{self.name}' requires inlet stream 'in'.")

        if self.params.get("dP") is not None and self.params.get("P_out") is None:
            P_out = max(1000.0, s_in.P - abs(float(self.params["dP"])))
        else:
            P_out = max(1000.0, float(self.params.get("P_out", s_in.P)))

        if P_out > s_in.P:
            self.warnings.append(
                f"Valve P_out ({P_out*1e-5:.2f} bar) > P_in ({s_in.P*1e-5:.2f} bar)."
            )

        res = thermo.flash_PH(P_out, s_in.enthalpy, s_in.molar_flows, T_guess=s_in.T)
        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=dict(s_in.molar_flows))
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "P_out_bar": float(out.P * 1.0e-5),
            "T_out_C": float(out.T - 273.15),
            "vapor_fraction": float(out.vapor_fraction),
        }
        return {"out": out}
