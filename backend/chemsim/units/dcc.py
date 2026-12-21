"""Direct Contact Cooler (DCC) for flue gas pretreatment cooling and dehumidification."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class DirectContactCooler(UnitOperation):
    """Direct-contact cooling and dehumidification tower for hot flue gas pretreatment.

    Cools incoming gas to ``T_out`` at ``P_out`` (or ``P_in - dP``), separating condensed
    water as ``condensate`` and delivering cooled, water-saturated flue gas on ``gas_out``.
    Energy balance closes strictly: ``H_gas_out + H_condensate = H_gas_in + duty_W``.
    """

    unit_type = "DirectContactCooler"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "T_out": C_to_K(40.0),
            "P_out": None,
            "dP": 2000.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["gas_in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["gas_out", "condensate"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("gas_in")
        if s_in is None:
            raise ValueError(f"DirectContactCooler '{self.name}' requires inlet stream 'gas_in'.")

        T_out = float(self.params.get("T_out", C_to_K(40.0)))
        if self.params.get("P_out") is not None:
            P_out = float(self.params["P_out"])
        else:
            P_out = max(10000.0, s_in.P - float(self.params.get("dP", 2000.0)))

        res = thermo.flash_TP(T_out, P_out, s_in.molar_flows)
        gas_out = MaterialStream(
            name=f"{self.name}_gas_out", T=res.T, P=res.P, molar_flows=dict(res.vapor_flows)
        )
        cond = MaterialStream(
            name=f"{self.name}_condensate", T=res.T, P=res.P, molar_flows=dict(res.liquid_flows)
        )
        thermo.update_stream(gas_out)
        thermo.update_stream(cond)

        duty_w = (gas_out.enthalpy + cond.enthalpy) - s_in.enthalpy
        self.results = {
            "T_in_C": float(K_to_C(s_in.T)),
            "T_out_C": float(K_to_C(res.T)),
            "P_out_bar": float(Pa_to_bar(res.P)),
            "duty_W": float(duty_w),
            "duty_kW": float(duty_w * 1.0e-3),
            "duty_MW": float(duty_w * 1.0e-6),
            "water_condensed_mol_s": float(cond.molar_flows.get("H2O", 0.0)),
            "water_condensed_kg_s": float(cond.mass_flow),
            "vapor_fraction": float(res.vapor_fraction),
        }
        return {"gas_out": gas_out, "condensate": cond}
