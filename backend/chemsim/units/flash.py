"""Two-phase vapor-liquid flash drum separator."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Flash(UnitOperation):
    """Vapor-liquid equilibrium flash drum producing separate vapor and liquid streams."""

    unit_type = "Flash"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "spec": "adiabatic",  # "adiabatic" | "TP" | "PQ"
            "T": None,
            "P": None,
            "duty": 0.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["vapor", "liquid"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Flash '{self.name}' requires inlet stream 'in'.")

        P = float(self.params["P"]) if self.params.get("P") is not None else s_in.P
        spec = str(self.params.get("spec", "adiabatic"))
        if spec == "TP" and self.params.get("T") is not None:
            res = thermo.flash_TP(float(self.params["T"]), P, s_in.molar_flows)
        elif spec == "PQ":
            Q_spec = float(self.params.get("duty", 0.0))
            res = thermo.flash_PH(P, s_in.enthalpy + Q_spec, s_in.molar_flows, T_guess=s_in.T)
        else:
            res = thermo.flash_PH(P, s_in.enthalpy, s_in.molar_flows, T_guess=s_in.T)

        vap = MaterialStream(name=f"{self.name}_vapor", T=res.T, P=res.P, molar_flows=dict(res.vapor_flows))
        liq = MaterialStream(name=f"{self.name}_liquid", T=res.T, P=res.P, molar_flows=dict(res.liquid_flows))
        thermo.update_stream(vap)
        thermo.update_stream(liq)

        duty_w = (vap.enthalpy + liq.enthalpy) - s_in.enthalpy
        self.results = {
            "T_C": float(res.T - 273.15),
            "P_bar": float(res.P * 1.0e-5),
            "vapor_fraction": float(res.vapor_fraction),
            "duty_W": float(duty_w),
        }
        return {"vapor": vap, "liquid": liq}
