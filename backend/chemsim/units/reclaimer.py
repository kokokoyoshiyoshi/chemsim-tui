"""Thermal solvent reclaimer for purging heat-stable salts and degraded amine sludge."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Reclaimer(UnitOperation):
    """Thermal amine reclaimer recovering volatile solvent/water/CO2 from a slipstream.

    Boils off ``recovery_frac`` of volatile components (H2O, CO2, amines) at ``T_reclaim``
    and ``P_out`` into ``vapor_out`` (returned to stripper) while discharging the remaining
    concentrated liquid/non-volatiles as ``sludge_out``.
    Exact mass & energy closure: ``H_vap + H_sludge = H_in + duty_W``.
    """

    unit_type = "Reclaimer"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "T_reclaim": C_to_K(145.0),
            "P_out": None,
            "recovery_frac": 0.92,
            "amine_recovery_frac": None,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["vapor_out", "sludge_out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Reclaimer '{self.name}' requires inlet stream 'in'.")

        T_rec = float(self.params.get("T_reclaim", C_to_K(145.0)))
        P_out = float(self.params["P_out"]) if self.params.get("P_out") is not None else s_in.P
        rec_frac = max(0.05, min(0.995, float(self.params.get("recovery_frac", 0.92))))
        am_rec_raw = self.params.get("amine_recovery_frac")
        am_rec = rec_frac if am_rec_raw is None else max(0.05, min(0.995, float(am_rec_raw)))

        amine_names = {a.component_name for a in thermo.system.amines}
        vap_flows: dict[str, float] = {}
        sludge_flows: dict[str, float] = {}

        for c in thermo.system.components:
            n_i = max(0.0, float(s_in.molar_flows.get(c, 0.0)))
            if c in amine_names:
                f_rec = am_rec
            elif c in ("H2O", "CO2", "H2S", "N2", "O2", "CH4"):
                f_rec = rec_frac
            else:
                f_rec = 0.0  # Non-volatile salts / degradation products stay in sludge
            vap_flows[c] = n_i * f_rec
            sludge_flows[c] = n_i * (1.0 - f_rec)

        vap_out = MaterialStream(name=f"{self.name}_vapor_out", T=T_rec, P=P_out, molar_flows=vap_flows)
        sludge_out = MaterialStream(
            name=f"{self.name}_sludge_out", T=T_rec, P=P_out, molar_flows=sludge_flows
        )
        thermo.update_stream(vap_out)
        thermo.update_stream(sludge_out)

        duty_w = (vap_out.enthalpy + sludge_out.enthalpy) - s_in.enthalpy
        self.results = {
            "T_reclaim_C": float(K_to_C(T_rec)),
            "P_out_bar": float(Pa_to_bar(P_out)),
            "duty_W": float(duty_w),
            "duty_kW": float(duty_w * 1.0e-3),
            "recovery_frac": float(rec_frac),
            "amine_recovery_frac": float(am_rec),
            "sludge_kg_s": float(sludge_out.mass_flow),
            "recovered_vapor_kg_s": float(vap_out.mass_flow),
        }
        return {"vapor_out": vap_out, "sludge_out": sludge_out}
