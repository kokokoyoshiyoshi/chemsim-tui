"""Multi-stage CO2 compression train with intercooling and condensate knockout."""

from __future__ import annotations

from typing import Any

from chemsim.core.components import get_component
from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation
from chemsim.units.compressor import Compressor


class MultiStageCompressor(UnitOperation):
    """Multi-stage gas compression train with interstage cooling and water knockout.

    Divides total compression ``P_in -> P_out`` into ``n_stages`` equal-pressure-ratio
    stages, cooling gas after each stage (except optionally the final stage) to
    ``T_intercool`` and knocking out condensed liquid water to ``condensate``.
    Exact energy balance: ``H_out + H_condensate = H_in + work_W + duty_W``.
    """

    unit_type = "MultiStageCompressor"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "P_out": 110.0e5,  # 110 bar supercritical CO2 transport default
            "n_stages": 4,
            "efficiency": 0.78,
            "T_intercool": C_to_K(38.0),
            "aftercool": True,
            "dP_intercool": 10000.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["out", "condensate"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"MultiStageCompressor '{self.name}' requires inlet stream 'in'.")

        P_out = float(self.params.get("P_out", 110.0e5))
        n_stages = max(1, int(self.params.get("n_stages", 4)))
        eta = max(0.10, min(1.0, float(self.params.get("efficiency", 0.78))))
        T_ic = float(self.params.get("T_intercool", C_to_K(38.0)))
        aftercool = bool(self.params.get("aftercool", True))
        dp_ic = max(0.0, float(self.params.get("dP_intercool", 10000.0)))

        P_in = max(s_in.P, 1000.0)
        r_total = max(1.0, P_out / P_in)
        r_stage = r_total ** (1.0 / n_stages)

        curr = s_in
        total_work_w = 0.0
        total_cool_w = 0.0
        cond_flows = {c: 0.0 for c in thermo.system.components}
        stage_profiles: list[dict[str, Any]] = []

        for st_idx in range(1, n_stages + 1):
            is_last = st_idx == n_stages
            p_target = P_out if is_last else min(P_out, curr.P * r_stage)
            if not is_last and dp_ic > 0.0:
                p_comp_out = p_target + dp_ic
            else:
                p_comp_out = p_target

            comp = Compressor(
                f"{self.name}_st{st_idx}",
                {"P_out": p_comp_out, "efficiency": eta},
            )
            s_comp = comp.solve({"in": curr}, thermo)["out"]
            w_st = float(comp.results["work_W"])
            total_work_w += w_st
            t_disch_c = float(K_to_C(s_comp.T))

            q_cool_st = 0.0
            if (not is_last) or aftercool:
                p_after_ic = max(10000.0, p_comp_out - (0.0 if is_last else dp_ic))
                fl = thermo.flash_TP(T_ic, p_after_ic, s_comp.molar_flows)
                if fl.vapor_fraction <= 1.0e-6:
                    # Single-phase dense/liquefied product (e.g. liquid CO2 aftercooler):
                    # keep full stream in main outlet rather than discarding to condensate.
                    s_out_ic = MaterialStream(
                        name=f"{self.name}_v{st_idx}",
                        T=fl.T,
                        P=fl.P,
                        molar_flows=dict(s_comp.molar_flows),
                    )
                    thermo.apply_flash_to_stream(s_out_ic, fl)
                    q_cool_st = s_out_ic.enthalpy - s_comp.enthalpy
                    total_cool_w += q_cool_st
                    curr = s_out_ic
                else:
                    s_vap = MaterialStream(
                        name=f"{self.name}_v{st_idx}", T=fl.T, P=fl.P, molar_flows=dict(fl.vapor_flows)
                    )
                    s_liq = MaterialStream(
                        name=f"{self.name}_l{st_idx}", T=fl.T, P=fl.P, molar_flows=dict(fl.liquid_flows)
                    )
                    thermo.update_stream(s_vap)
                    thermo.update_stream(s_liq)
                    q_cool_st = (s_vap.enthalpy + s_liq.enthalpy) - s_comp.enthalpy
                    total_cool_w += q_cool_st
                    for c in thermo.system.components:
                        cond_flows[c] += max(0.0, float(fl.liquid_flows.get(c, 0.0)))
                    curr = s_vap
            else:
                curr = s_comp

            stage_profiles.append(
                {
                    "stage": st_idx,
                    "P_out_bar": float(Pa_to_bar(curr.P)),
                    "T_discharge_C": t_disch_c,
                    "T_after_cool_C": float(K_to_C(curr.T)),
                    "work_kW": float(w_st * 1.0e-3),
                    "cooling_kW": float(q_cool_st * 1.0e-3),
                }
            )

        out_stream = MaterialStream(
            name=f"{self.name}_out", T=curr.T, P=curr.P, molar_flows=dict(curr.molar_flows)
        )
        cond_stream = MaterialStream(
            name=f"{self.name}_condensate", T=T_ic, P=P_in, molar_flows=cond_flows
        )
        thermo.update_stream(out_stream)
        thermo.update_stream(cond_stream)

        # Exact overall energy balance including condensate enthalpy reference
        duty_w = (out_stream.enthalpy + cond_stream.enthalpy) - (s_in.enthalpy + total_work_w)
        co2_kg_s = max(0.0, out_stream.molar_flows.get("CO2", 0.0)) * get_component("CO2").mw
        kwh_per_tco2 = (
            (total_work_w / 3.6e6) / (co2_kg_s / 1000.0) if co2_kg_s > 1.0e-9 else None
        )

        self.results = {
            "n_stages": n_stages,
            "pressure_ratio_total": float(r_total),
            "P_out_bar": float(Pa_to_bar(out_stream.P)),
            "T_out_C": float(K_to_C(out_stream.T)),
            "work_W": float(total_work_w),
            "work_kW": float(total_work_w * 1.0e-3),
            "duty_W": float(duty_w),
            "cooling_duty_kW": float(duty_w * 1.0e-3),
            "specific_work_kWh_per_tCO2": float(kwh_per_tco2) if kwh_per_tco2 is not None else None,
            "water_knockout_kg_s": float(cond_stream.mass_flow),
            "stage_profiles": stage_profiles,
        }
        return {"out": out_stream, "condensate": cond_stream}
