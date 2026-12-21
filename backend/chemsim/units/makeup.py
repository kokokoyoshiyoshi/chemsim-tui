"""Closed-loop solvent & water makeup controller unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.components import get_component
from chemsim.core.stream import MaterialStream
from chemsim.core.units import T_REF
from chemsim.thermo.base import PropertyPackage
from chemsim.thermo.pure_props import h_ig, h_liq_pure
from chemsim.units.base import UnitOperation


class SolventMakeup(UnitOperation):
    """Balances water and amine inventory in a closed-loop absorption recycle.

    Preserves acid gases (CO2, H2S) and electrolytes in the incoming stream,
    adjusts amine flow to ``target_amine_mol_s`` and H2O flow to match
    ``target_amine_wt_frac`` (on an acid-gas-free basis), and logs the exact
    makeup stream composition and enthalpy for global mass/energy closure.
    """

    unit_type = "SolventMakeup"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "target_amine_mol_s": 45.0,
            "target_amine_wt_frac": 0.30,
            "amine_component": None,
            "target_amine_flows": None,
            "T_makeup": T_REF,
            "T_out": None,
            "isothermal": False,
            "P_out": None,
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
            raise ValueError(f"SolventMakeup '{self.name}' requires inlet stream 'in'.")

        amine_name = self.params.get("amine_component") or thermo.system.primary_amine
        if amine_name is None and thermo.system.amines:
            amine_name = thermo.system.amines[0].component_name
        if amine_name is None and thermo.system.strong_electrolytes:
            amine_name = thermo.system.strong_electrolytes[0]

        target_amine = max(0.0, float(self.params.get("target_amine_mol_s", 45.0)))
        wt_frac = max(1.0e-6, min(1.0 - 1.0e-6, float(self.params.get("target_amine_wt_frac", 0.30))))
        T_makeup = float(self.params.get("T_makeup", T_REF))
        P_out = float(self.params["P_out"]) if self.params.get("P_out") is not None else s_in.P

        n_out = {c: max(0.0, float(s_in.molar_flows.get(c, 0.0))) for c in thermo.system.components}

        target_flows = self.params.get("target_amine_flows")
        if isinstance(target_flows, dict) and target_flows:
            comp_h2o = get_component("H2O")
            amine_mass = 0.0
            for k, v in target_flows.items():
                if k in thermo.system.components:
                    flow_k = max(0.0, float(v))
                    n_out[k] = flow_k
                    amine_mass += flow_k * get_component(k).mw
            h2o_mass = amine_mass * (1.0 - wt_frac) / wt_frac
            n_out["H2O"] = h2o_mass / comp_h2o.mw
        elif amine_name is not None:
            comp_amine = get_component(amine_name)
            comp_h2o = get_component("H2O")
            n_out[amine_name] = target_amine
            amine_mass = target_amine * comp_amine.mw
            # wt_frac = amine_mass / (amine_mass + h2o_mass)
            h2o_mass = amine_mass * (1.0 - wt_frac) / wt_frac
            n_out["H2O"] = h2o_mass / comp_h2o.mw

        # Strip trace entrained non-condensable inerts if desired? Keep exact mass conservation:
        # delta_n = n_out - n_in represents exact external makeup (+) or purge (-)
        makeup_flows: dict[str, float] = {}
        makeup_enthalpy_w = 0.0
        makeup_mass_kg_s = 0.0
        for c in thermo.system.components:
            dn = n_out[c] - max(0.0, float(s_in.molar_flows.get(c, 0.0)))
            makeup_flows[c] = dn
            if abs(dn) > 1.0e-18:
                comp = get_component(c)
                makeup_mass_kg_s += dn * comp.mw
                if comp.role in ("solvent", "amine", "strong_electrolyte"):
                    makeup_enthalpy_w += dn * h_liq_pure(comp, T_makeup)
                else:
                    makeup_enthalpy_w += dn * h_ig(comp, T_makeup)

        isothermal = bool(self.params.get("isothermal", False))
        if isothermal and self.params.get("T_out") is not None:
            T_out = float(self.params["T_out"])
            res = thermo.flash_TP(T_out, P_out, n_out)
            duty_w = res.enthalpy - (s_in.enthalpy + makeup_enthalpy_w)
        else:
            H_mix = s_in.enthalpy + makeup_enthalpy_w
            res = thermo.flash_PH(P_out, H_mix, n_out, T_guess=s_in.T)
            duty_w = 0.0

        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=n_out)
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "makeup_flows": makeup_flows,
            "makeup_mass_flow": float(makeup_mass_kg_s),
            "makeup_enthalpy_W": float(makeup_enthalpy_w),
            "duty_W": float(duty_w),
            "T_out_C": float(out.T - 273.15),
            "P_out_bar": float(out.P * 1.0e-5),
            "amine_wt_frac": out.amine_wt_frac,
            "co2_loading": out.co2_loading,
        }
        return {"out": out}
