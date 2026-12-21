"""Stream flow splitter unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Splitter(UnitOperation):
    """Splits one inlet stream into multiple outlet streams by split fractions."""

    unit_type = "Splitter"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {"splits": {"out_1": 0.5, "out_2": 0.5}}
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        splits = self.params.get("splits", {"out_1": 0.5, "out_2": 0.5})
        return list(splits.keys())

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Splitter '{self.name}' requires inlet stream 'in'.")

        splits_raw: dict[str, float] = dict(self.params.get("splits", {"out_1": 0.5, "out_2": 0.5}))
        tot_split = sum(max(0.0, float(v)) for v in splits_raw.values())
        if tot_split <= 1.0e-12:
            raise ValueError(f"Splitter '{self.name}' split fractions must sum to > 0.")

        if abs(tot_split - 1.0) > 1.0e-6:
            self.warnings.append(
                f"Split fractions summed to {tot_split:.4f}; normalized to 1.0."
            )

        outlets: dict[str, MaterialStream] = {}
        for port, raw_frac in splits_raw.items():
            frac = max(0.0, float(raw_frac)) / tot_split
            out = s_in.copy(new_name=f"{self.name}_{port}")
            out.molar_flows = {k: v * frac for k, v in s_in.molar_flows.items()}
            out.vapor_flows = {k: v * frac for k, v in s_in.vapor_flows.items()}
            out.liquid_flows = {k: v * frac for k, v in s_in.liquid_flows.items()}
            out.enthalpy = s_in.enthalpy * frac
            out.mass_flow = s_in.mass_flow * frac
            out.vol_flow_liq = s_in.vol_flow_liq * frac
            outlets[port] = out

        self.results = {
            "splits_normalized": {
                p: max(0.0, float(v)) / tot_split for p, v in splits_raw.items()
            }
        }
        return outlets
