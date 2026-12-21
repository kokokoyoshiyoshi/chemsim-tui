"""Incompressible liquid pump unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.thermo.pure_props import liquid_density
from chemsim.units.base import UnitOperation


class Pump(UnitOperation):
    """Centrifugal liquid pump raising stream pressure with isentropic efficiency."""

    unit_type = "Pump"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "P_out": None,
            "dP": None,
            "efficiency": 0.75,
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
            raise ValueError(f"Pump '{self.name}' requires inlet stream 'in'.")

        if self.params.get("P_out") is not None:
            P_out = float(self.params["P_out"])
        elif self.params.get("dP") is not None:
            P_out = s_in.P + float(self.params["dP"])
        else:
            P_out = s_in.P + 1.0e5

        eta = max(0.05, min(1.0, float(self.params.get("efficiency", 0.75))))
        dP = P_out - s_in.P

        if s_in.vapor_fraction > 0.05:
            self.warnings.append(
                f"Inlet vapor fraction is {s_in.vapor_fraction:.3f}; pump cavitation risk."
            )

        if dP < 0.0:
            self.warnings.append(
                f"Pump outlet pressure ({P_out*1e-5:.2f} bar) < inlet ({s_in.P*1e-5:.2f} bar); zero shaft work applied."
            )
            W_hyd = 0.0
            W_shaft = 0.0
        else:
            vol_flow = s_in.vol_flow_liq
            if vol_flow <= 1.0e-18 and s_in.mass_flow > 0.0:
                rho = liquid_density(s_in.T, s_in.molar_flows)
                vol_flow = s_in.mass_flow / max(rho, 100.0)
            W_hyd = vol_flow * dP
            W_shaft = W_hyd / eta

        H_out = s_in.enthalpy + W_shaft
        res = thermo.flash_PH(P_out, H_out, s_in.molar_flows, T_guess=s_in.T)
        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=dict(s_in.molar_flows))
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "work_W": float(W_shaft),
            "work_kW": float(W_shaft * 1.0e-3),
            "hydraulic_work_W": float(W_hyd),
            "dP_bar": float(dP * 1.0e-5),
            "P_out_bar": float(out.P * 1.0e-5),
            "T_out_C": float(out.T - 273.15),
        }
        return {"out": out}
