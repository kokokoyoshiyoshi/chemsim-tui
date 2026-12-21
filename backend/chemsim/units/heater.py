"""Heater / Cooler unit operation."""

from __future__ import annotations

from typing import Any

from scipy.optimize import brentq

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Heater(UnitOperation):
    """Single-stream heater or cooler supporting temperature, duty, or vapor-fraction specs."""

    unit_type = "Heater"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "spec": "outlet_temp",  # "outlet_temp" | "duty" | "vapor_fraction"
            "T_out": 313.15,
            "duty": 0.0,
            "vapor_fraction": 0.0,
            "P_out": None,
            "dP": 0.0,
        }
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
            raise ValueError(f"Heater '{self.name}' requires inlet stream 'in'.")

        p_out_spec = self.params.get("P_out")
        dP = float(self.params.get("dP", 0.0))
        P_out = float(p_out_spec) if p_out_spec is not None else max(1000.0, s_in.P - dP)

        spec = str(self.params.get("spec", "outlet_temp"))
        if spec == "outlet_temp":
            T_out = float(self.params["T_out"])
            res = thermo.flash_TP(T_out, P_out, s_in.molar_flows)
        elif spec == "duty":
            Q_spec = float(self.params.get("duty", 0.0))
            res = thermo.flash_PH(P_out, s_in.enthalpy + Q_spec, s_in.molar_flows, T_guess=s_in.T)
        elif spec == "vapor_fraction":
            vf_target = max(0.0, min(1.0, float(self.params.get("vapor_fraction", 0.0))))
            f_lo = thermo.flash_TP(260.0, P_out, s_in.molar_flows)
            f_hi = thermo.flash_TP(520.0, P_out, s_in.molar_flows)
            if vf_target <= f_lo.vapor_fraction:
                res = f_lo
            elif vf_target >= f_hi.vapor_fraction:
                res = f_hi
            else:
                T_root = brentq(
                    lambda t: thermo.flash_TP(t, P_out, s_in.molar_flows).vapor_fraction - vf_target,
                    260.0,
                    520.0,
                    xtol=1.0e-5,
                    maxiter=60,
                )
                res = thermo.flash_TP(float(T_root), P_out, s_in.molar_flows)
        else:
            raise ValueError(f"Unsupported Heater spec '{spec}' in '{self.name}'.")

        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=dict(s_in.molar_flows))
        thermo.apply_flash_to_stream(out, res)
        duty_w = out.enthalpy - s_in.enthalpy

        self.results = {
            "duty_W": float(duty_w),
            "duty_kW": float(duty_w * 1.0e-3),
            "T_in_C": float(s_in.T - 273.15),
            "T_out_C": float(out.T - 273.15),
            "P_out_bar": float(out.P * 1.0e-5),
            "vapor_fraction": float(out.vapor_fraction),
        }
        return {"out": out}
