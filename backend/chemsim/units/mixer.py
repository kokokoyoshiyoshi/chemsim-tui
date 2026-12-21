"""Adiabatic stream mixer unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Mixer(UnitOperation):
    """Combines two or more material streams adiabatically at minimum or specified P."""

    unit_type = "Mixer"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {"P_out": None}
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in_1", "in_2", "in_3", "in_4"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        streams = [s for s in inlets.values() if s is not None]
        if not streams:
            raise ValueError(f"Mixer '{self.name}' requires at least one inlet stream.")

        p_spec = self.params.get("P_out")
        P_out = float(p_spec) if p_spec is not None else min(s.P for s in streams)

        n_tot: dict[str, float] = {c: 0.0 for c in thermo.system.components}
        H_tot = 0.0
        weighted_T = 0.0
        mol_sum = 0.0
        for s in streams:
            for c in thermo.system.components:
                n_tot[c] += max(0.0, s.molar_flows.get(c, 0.0))
            H_tot += s.enthalpy
            f_s = s.total_molar_flow()
            weighted_T += s.T * f_s
            mol_sum += f_s

        T_guess = (weighted_T / mol_sum) if mol_sum > 1.0e-18 else streams[0].T
        res = thermo.flash_PH(P_out, H_tot, n_tot, T_guess=T_guess)
        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=n_tot)
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "T_out_C": out.T - 273.15,
            "P_out_bar": out.P * 1.0e-5,
            "total_molar_flow": out.total_molar_flow(),
            "vapor_fraction": out.vapor_fraction,
        }
        return {"out": out}
