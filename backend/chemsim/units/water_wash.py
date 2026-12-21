"""Absorber overhead Water Wash section for volatile amine emission control."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class WaterWash(UnitOperation):
    """Overhead water-wash section scrubbing volatile amine vapor/mist from treated flue gas.

    Mixes incoming treated gas (``gas_in``) with optional fresh water (``makeup_water``) or
    internal wash circulation, cools/equilibrates at ``T_out`` and ``P_out``, and applies
    multi-stage scrubbing efficiency ``amine_removal_eff`` to capture residual amine into
    ``blowdown`` while releasing polished ``gas_out``.
    """

    unit_type = "WaterWash"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "T_out": C_to_K(40.0),
            "P_out": None,
            "dP": 1000.0,
            "amine_removal_eff": 0.95,
            "wash_water_mol_s": 0.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["gas_in", "makeup_water"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["gas_out", "blowdown"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_gas = inlets.get("gas_in")
        if s_gas is None:
            raise ValueError(f"WaterWash '{self.name}' requires inlet stream 'gas_in'.")
        s_mk = inlets.get("makeup_water")

        T_out = float(self.params.get("T_out", C_to_K(40.0)))
        if self.params.get("P_out") is not None:
            P_out = float(self.params["P_out"])
        else:
            P_out = max(10000.0, s_gas.P - float(self.params.get("dP", 1000.0)))

        eff = max(0.0, min(0.9999, float(self.params.get("amine_removal_eff", 0.95))))
        amine_names = {a.component_name for a in thermo.system.amines}

        # Combine gas_in + optional makeup_water (strict mass conservation across ports)
        total_flows = {c: max(0.0, float(s_gas.molar_flows.get(c, 0.0))) for c in thermo.system.components}
        H_in = float(s_gas.enthalpy)
        if s_mk is not None:
            for c in thermo.system.components:
                total_flows[c] += max(0.0, float(s_mk.molar_flows.get(c, 0.0)))
            H_in += float(s_mk.enthalpy)

        # Equilibrate at (T_out, P_out) to condense excess water and volatile amine
        res = thermo.flash_TP(T_out, P_out, total_flows)
        vap_flows = {c: max(0.0, float(res.vapor_flows.get(c, 0.0))) for c in thermo.system.components}
        liq_flows = {c: max(0.0, float(res.liquid_flows.get(c, 0.0))) for c in thermo.system.components}

        # Apply multi-stage water-wash scrubbing efficiency to any remaining vapor-phase amines
        amine_in_tot = sum(max(0.0, float(s_gas.molar_flows.get(a, 0.0))) for a in amine_names)
        for a_name in amine_names:
            rem_vap = vap_flows.get(a_name, 0.0)
            scrubbed = rem_vap * eff
            vap_flows[a_name] = rem_vap - scrubbed
            liq_flows[a_name] = liq_flows.get(a_name, 0.0) + scrubbed

        gas_out = MaterialStream(name=f"{self.name}_gas_out", T=T_out, P=P_out, molar_flows=vap_flows)
        blowdown = MaterialStream(name=f"{self.name}_blowdown", T=T_out, P=P_out, molar_flows=liq_flows)
        thermo.update_stream(gas_out)
        thermo.update_stream(blowdown)

        duty_w = (gas_out.enthalpy + blowdown.enthalpy) - H_in
        gas_tot = max(1.0e-12, gas_out.total_molar_flow())
        amine_out_tot = sum(max(0.0, vap_flows.get(a, 0.0)) for a in amine_names)
        amine_ppmv = (amine_out_tot / gas_tot) * 1.0e6
        actual_removal_pct = (
            (1.0 - amine_out_tot / amine_in_tot) * 100.0 if amine_in_tot > 1.0e-15 else 100.0
        )

        self.results = {
            "T_out_C": float(K_to_C(T_out)),
            "P_out_bar": float(Pa_to_bar(P_out)),
            "duty_W": float(duty_w),
            "duty_kW": float(duty_w * 1.0e-3),
            "amine_out_ppmv": float(amine_ppmv),
            "amine_removal_pct": float(actual_removal_pct),
            "blowdown_kg_s": float(blowdown.mass_flow),
        }
        return {"gas_out": gas_out, "blowdown": blowdown}
