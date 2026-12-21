"""Stoichiometric conversion reactor supporting isothermal and adiabatic operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Reactor(UnitOperation):
    """Stoichiometric conversion reactor with user-defined reaction stoichiometry and heat of reaction.

    Parameters
    ----------
    stoichiometry : dict[str, float]
        Stoichiometric coefficients (negative for reactants, positive for products).
    key_component : str
        Reactant species defining fractional ``conversion`` in ``[0, 1]``.
    conversion : float
        Fractional conversion of ``key_component`` (clamped by limiting reactants).
    dh_rxn_J_mol : float
        Standard reaction enthalpy per mole of reaction extent [J/mol] (negative = exothermic).
    mode : str
        ``"isothermal"`` (hold ``T_out`` and report required ``duty_W``) or ``"adiabatic"``
        (``duty_W = 0``, solve outlet temperature via PH flash).
    """

    unit_type = "Reactor"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "stoichiometry": {},
            "key_component": "",
            "conversion": 0.0,
            "dh_rxn_J_mol": 0.0,
            "mode": "isothermal",  # "isothermal" | "adiabatic"
            "T_out": None,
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
            raise ValueError(f"Reactor '{self.name}' requires inlet stream 'in'.")

        stoich: dict[str, float] = {
            str(k): float(v) for k, v in (self.params.get("stoichiometry") or {}).items()
        }
        key_comp = str(self.params.get("key_component", "")).strip()
        conv = max(0.0, min(1.0, float(self.params.get("conversion", 0.0))))
        dh_rxn = float(self.params.get("dh_rxn_J_mol", 0.0))
        mode = str(self.params.get("mode", "isothermal")).strip().lower()

        if self.params.get("P_out") is not None:
            P_out = float(self.params["P_out"])
        else:
            P_out = max(10000.0, s_in.P - float(self.params.get("dP", 0.0)))

        # Compute maximum feasible reaction extent so no reactant goes negative
        xi_target = 0.0
        if key_comp and key_comp in stoich and stoich[key_comp] < 0.0 and conv > 0.0:
            n_key = max(0.0, float(s_in.molar_flows.get(key_comp, 0.0)))
            xi_target = conv * n_key / abs(stoich[key_comp])

        xi_max = xi_target
        for comp, nu in stoich.items():
            if nu < 0.0:
                n_avail = max(0.0, float(s_in.molar_flows.get(comp, 0.0)))
                xi_max = min(xi_max, n_avail / abs(nu))
        xi = max(0.0, xi_max)
        if xi < xi_target - 1.0e-12:
            self.warnings.append(
                f"Reaction extent limited by secondary reactant ({xi:.4g} vs target {xi_target:.4g} mol/s)."
            )

        out_flows = {
            c: max(0.0, float(s_in.molar_flows.get(c, 0.0)) + stoich.get(c, 0.0) * xi)
            for c in thermo.system.components
        }
        q_rxn_w = xi * dh_rxn  # positive = endothermic, negative = exothermic

        if mode == "adiabatic":
            H_target = s_in.enthalpy - q_rxn_w
            res = thermo.flash_PH(P_out, H_target, out_flows, T_guess=s_in.T)
            out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=out_flows)
            thermo.apply_flash_to_stream(out, res)
            duty_w = (out.enthalpy - s_in.enthalpy) + q_rxn_w
        else:
            T_out = float(self.params["T_out"]) if self.params.get("T_out") is not None else s_in.T
            out = MaterialStream(name=f"{self.name}_out", T=T_out, P=P_out, molar_flows=out_flows)
            thermo.update_stream(out)
            duty_w = (out.enthalpy - s_in.enthalpy) + q_rxn_w

        actual_conv = 0.0
        if key_comp and key_comp in stoich and stoich[key_comp] < 0.0:
            n_key_in = float(s_in.molar_flows.get(key_comp, 0.0))
            if n_key_in > 1.0e-15:
                actual_conv = (xi * abs(stoich[key_comp])) / n_key_in

        self.results = {
            "mode": mode,
            "extent_mol_s": float(xi),
            "actual_conversion": float(actual_conv),
            "reaction_heat_W": float(q_rxn_w),
            "duty_W": float(duty_w),
            "duty_kW": float(duty_w * 1.0e-3),
            "T_out_C": float(K_to_C(out.T)),
            "P_out_bar": float(Pa_to_bar(out.P)),
        }
        return {"out": out}
