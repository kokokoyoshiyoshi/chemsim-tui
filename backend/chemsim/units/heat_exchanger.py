"""Two-stream counter-current heat exchanger unit operation."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from scipy.optimize import brentq

from chemsim.core.stream import MaterialStream
from chemsim.heat_exchanger import TubeSideGeometry, lmtd, rate_tube_side
from chemsim.thermo.base import FlashResult, PropertyPackage
from chemsim.units.base import UnitOperation


class HeatExchanger(UnitOperation):
    """Counter-current shell-and-tube / plate cross heat exchanger."""

    unit_type = "HeatExchanger"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "spec": "min_approach",  # "min_approach" | "hot_outlet_temp" | "cold_outlet_temp" | "duty" | "UA" | "area"
            "dT_min": 10.0,
            "T_hot_out": None,
            "T_cold_out": None,
            "duty": 0.0,
            "UA": None,  # Target UA [W/K] for spec="UA"
            "area": None,  # Heat transfer area [m^2] for spec="area"
            "U_clean": 1200.0,  # Clean overall heat transfer coeff [W/(m^2*K)]
            "fouling_hot": 0.0,  # Hot-side fouling resistance [(m^2*K)/W]
            "fouling_cold": 0.0,  # Cold-side fouling resistance [(m^2*K)/W]
            "n_zones": 10,  # Number of enthalpy zones for internal pinch & phase-change analysis
            "dP_hot": 0.0,
            "dP_cold": 0.0,
            "tube_side": None,  # Optional single-phase liquid pressure-drop model
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    def _effective_U(self) -> float:
        """Compute fouled overall heat transfer coefficient U_eff [W/(m^2*K)]."""
        u_clean = max(1.0, float(self.params.get("U_clean", 1200.0)))
        rf_h = max(0.0, float(self.params.get("fouling_hot", 0.0)))
        rf_c = max(0.0, float(self.params.get("fouling_cold", 0.0)))
        return 1.0 / (1.0 / u_clean + rf_h + rf_c)

    @staticmethod
    def _lmtd_pair(dt1: float, dt2: float) -> float:
        if dt1 <= 1.0e-6 or dt2 <= 1.0e-6:
            return 0.0
        return lmtd(dt1, dt2)

    def _analyze_zones(
        self,
        hot_in: MaterialStream,
        cold_in: MaterialStream,
        Q: float,
        P_hot_out: float,
        P_cold_out: float,
        thermo: PropertyPackage,
        n_zones: int,
    ) -> dict[str, Any]:
        """Divide heat transfer Q into counter-current enthalpy zones to detect internal pinch & phase change."""
        nz = max(1, int(n_zones))
        if abs(Q) <= 1.0e-6:
            dt = hot_in.T - cold_in.T
            return {
                "n_zones": nz,
                "zones": [],
                "UA_zoned_W_K": 0.0,
                "LMTD_zoned_K": max(0.0, dt),
                "min_internal_dT_K": float(dt),
                "internal_pinch_fraction": 0.0,
                "has_internal_cross": bool(dt < 0.0),
                "hot_phase_change": False,
                "cold_phase_change": False,
            }

        # Evaluate temperature and vapor fraction profiles at nz + 1 enthalpy stations
        # Station k = 0: cold inlet / hot outlet; station k = nz: cold outlet / hot inlet
        hot_T: list[float] = []
        cold_T: list[float] = []
        hot_V: list[float] = []
        cold_V: list[float] = []

        t_h_guess = hot_in.T - 10.0
        t_c_guess = cold_in.T
        for k in range(nz + 1):
            frac = k / float(nz)
            q_k = frac * Q
            p_h_k = P_hot_out + frac * (hot_in.P - P_hot_out)
            p_c_k = cold_in.P + frac * (P_cold_out - cold_in.P)

            if k == nz:
                hot_T.append(hot_in.T)
                hot_V.append(hot_in.vapor_fraction)
            else:
                hr = thermo.flash_PH(p_h_k, hot_in.enthalpy - (Q - q_k), hot_in.molar_flows, T_guess=t_h_guess)
                hot_T.append(hr.T)
                hot_V.append(hr.vapor_fraction)
                t_h_guess = hr.T

            if k == 0:
                cold_T.append(cold_in.T)
                cold_V.append(cold_in.vapor_fraction)
            else:
                cr = thermo.flash_PH(p_c_k, cold_in.enthalpy + q_k, cold_in.molar_flows, T_guess=t_c_guess)
                cold_T.append(cr.T)
                cold_V.append(cr.vapor_fraction)
                t_c_guess = cr.T

        dts = [hot_T[k] - cold_T[k] for k in range(nz + 1)]
        min_idx = int(min(range(nz + 1), key=lambda i: dts[i]))
        min_dt = float(dts[min_idx])
        has_cross = min_dt < -1.0e-4

        dq = Q / float(nz)
        zones: list[dict[str, Any]] = []
        ua_sum = 0.0
        for j in range(nz):
            dt1 = dts[j]
            dt2 = dts[j + 1]
            z_lmtd = self._lmtd_pair(dt1, dt2)
            z_ua = (abs(dq) / z_lmtd) if z_lmtd > 1.0e-6 else float("inf")
            if math.isfinite(z_ua):
                ua_sum += z_ua
            zones.append(
                {
                    "zone": j + 1,
                    "q_start_W": float(j * dq),
                    "q_end_W": float((j + 1) * dq),
                    "T_hot_low_C": float(hot_T[j] - 273.15),
                    "T_hot_high_C": float(hot_T[j + 1] - 273.15),
                    "T_cold_low_C": float(cold_T[j] - 273.15),
                    "T_cold_high_C": float(cold_T[j + 1] - 273.15),
                    "dT_low_K": float(dt1),
                    "dT_high_K": float(dt2),
                    "LMTD_K": float(z_lmtd),
                    "UA_W_K": float(z_ua) if math.isfinite(z_ua) else None,
                    "hot_V_avg": float(0.5 * (hot_V[j] + hot_V[j + 1])),
                    "cold_V_avg": float(0.5 * (cold_V[j] + cold_V[j + 1])),
                }
            )

        lmtd_eff = (abs(Q) / ua_sum) if (ua_sum > 1.0e-9 and not has_cross) else 0.0
        hot_pc = (max(hot_V) - min(hot_V)) > 0.02
        cold_pc = (max(cold_V) - min(cold_V)) > 0.02
        return {
            "n_zones": nz,
            "zones": zones,
            "UA_zoned_W_K": float(ua_sum) if not has_cross else 0.0,
            "LMTD_zoned_K": float(lmtd_eff),
            "min_internal_dT_K": min_dt,
            "internal_pinch_fraction": float(min_idx / float(nz)),
            "has_internal_cross": has_cross,
            "hot_phase_change": hot_pc,
            "cold_phase_change": cold_pc,
        }

    @property
    def inlet_ports(self) -> list[str]:
        return ["hot_in", "cold_in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["hot_out", "cold_out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        hot_in = inlets.get("hot_in")
        cold_in = inlets.get("cold_in")
        if hot_in is None or cold_in is None:
            raise ValueError(
                f"HeatExchanger '{self.name}' requires both 'hot_in' and 'cold_in' streams."
            )

        inlets_by_side = {"hot": hot_in, "cold": cold_in}
        drops = {side: float(self.params.get(f"dP_{side}", 0.0)) for side in inlets_by_side}
        tube_result = None
        tube_side = self.params.get("tube_side")
        if tube_side is not None:
            if not isinstance(tube_side, dict):
                raise ValueError("tube_side must be an object.")
            side = tube_side.get("side")
            if side not in ("hot", "cold"):
                raise ValueError("tube_side.side must be 'hot' or 'cold'.")
            if drops[side] != 0:
                raise ValueError(f"Set dP_{side} to zero when modeling that side's tube loss.")
            geometry = tube_side.get("geometry")
            viscosity = tube_side.get("viscosity_Pa_s")
            if not isinstance(geometry, dict) or viscosity is None:
                raise ValueError("tube_side requires geometry and viscosity_Pa_s.")
            tube_in = inlets_by_side[side]
            if tube_in.vapor_fraction > 1.0e-6:
                raise ValueError("Tube-side hydraulics require a liquid inlet.")
            hydraulic = rate_tube_side(
                TubeSideGeometry(**geometry),
                mass_flow_kg_s=tube_in.mass_flow,
                density_kg_m3=tube_in.liquid_density,
                viscosity_Pa_s=float(viscosity),
                pump_efficiency=float(tube_side.get("pump_efficiency", 0.75)),
                pressure_drop_multiplier=float(tube_side.get("pressure_drop_multiplier", 1.0)),
            )
            drops[side] = hydraulic.pressure_drop_Pa
            if tube_in.P - drops[side] < 1000.0:
                raise ValueError("Tube-side pressure drop leaves outlet pressure below 1000 Pa.")
            tube_result = {"side": side, **asdict(hydraulic)}

        P_hot_out = max(1000.0, hot_in.P - drops["hot"])
        P_cold_out = max(1000.0, cold_in.P - drops["cold"])

        spec = str(self.params.get("spec", "min_approach"))
        hot_res: FlashResult
        cold_res: FlashResult

        if spec == "min_approach":
            dT_min = max(0.1, float(self.params.get("dT_min", 10.0)))
            if hot_in.T - cold_in.T <= dT_min:
                self.warnings.append(
                    f"Hot inlet ({hot_in.T-273.15:.1f} C) - Cold inlet ({cold_in.T-273.15:.1f} C) "
                    f"<= dT_min ({dT_min:.1f} K); zero heat transferred."
                )
                Q = 0.0
                hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy, hot_in.molar_flows, T_guess=hot_in.T)
                cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy, cold_in.molar_flows, T_guess=cold_in.T)
            else:
                # Analytical pinch endpoints from monotonicity of outlet T(Q):
                # the minimum approach dT_min occurs at whichever stream reaches its pinch T first.
                cold_pinch_res = thermo.flash_TP(hot_in.T - dT_min, P_cold_out, cold_in.molar_flows)
                hot_pinch_res = thermo.flash_TP(cold_in.T + dT_min, P_hot_out, hot_in.molar_flows)
                q_hot_pinch = cold_pinch_res.enthalpy - cold_in.enthalpy
                q_cold_pinch = hot_in.enthalpy - hot_pinch_res.enthalpy
                q_min_pinch = min(q_hot_pinch, q_cold_pinch)

                use_brentq_fallback = False
                if q_min_pinch <= 1.0e-6:
                    Q = 0.0
                    hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy, hot_in.molar_flows, T_guess=hot_in.T)
                    cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy, cold_in.molar_flows, T_guess=cold_in.T)
                elif q_hot_pinch <= q_cold_pinch:
                    Q = float(q_hot_pinch)
                    cold_res = cold_pinch_res
                    hot_res = thermo.flash_PH(
                        P_hot_out,
                        hot_in.enthalpy - Q,
                        hot_in.molar_flows,
                        T_guess=cold_in.T + dT_min + 10.0,
                    )
                    if abs(min(hot_in.T - cold_res.T, hot_res.T - cold_in.T) - dT_min) > 0.05:
                        use_brentq_fallback = True
                else:
                    Q = float(q_cold_pinch)
                    hot_res = hot_pinch_res
                    cold_res = thermo.flash_PH(
                        P_cold_out,
                        cold_in.enthalpy + Q,
                        cold_in.molar_flows,
                        T_guess=hot_in.T - dT_min - 10.0,
                    )
                    if abs(min(hot_in.T - cold_res.T, hot_res.T - cold_in.T) - dT_min) > 0.05:
                        use_brentq_fallback = True

                if use_brentq_fallback:
                    q_upper = max(q_hot_pinch, q_cold_pinch, 0.0)
                    cache_hot: dict[float, FlashResult] = {}
                    cache_cold: dict[float, FlashResult] = {}

                    def min_app_err(q: float) -> float:
                        hr = thermo.flash_PH(P_hot_out, hot_in.enthalpy - q, hot_in.molar_flows, T_guess=hot_in.T - 20.0)
                        cr = thermo.flash_PH(P_cold_out, cold_in.enthalpy + q, cold_in.molar_flows, T_guess=cold_in.T + 20.0)
                        cache_hot[q] = hr
                        cache_cold[q] = cr
                        return min(hot_in.T - cr.T, hr.T - cold_in.T) - dT_min

                    f0 = min_app_err(0.0)
                    fu = min_app_err(q_upper)
                    if f0 <= 0.0:
                        Q = 0.0
                        hot_res = cache_hot[0.0]
                        cold_res = cache_cold[0.0]
                    elif fu >= 0.0:
                        Q = q_upper
                        hot_res = cache_hot[q_upper]
                        cold_res = cache_cold[q_upper]
                    else:
                        Q = float(brentq(min_app_err, 0.0, q_upper, xtol=1.0e-2, rtol=1.0e-7, maxiter=60))
                        hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy - Q, hot_in.molar_flows, T_guess=hot_in.T - 20.0)
                        cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy + Q, cold_in.molar_flows, T_guess=cold_in.T + 20.0)

        elif spec == "hot_outlet_temp":
            T_hot_target = float(self.params["T_hot_out"])
            hot_res = thermo.flash_TP(T_hot_target, P_hot_out, hot_in.molar_flows)
            Q = hot_in.enthalpy - hot_res.enthalpy
            cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy + Q, cold_in.molar_flows, T_guess=cold_in.T + 20.0)

        elif spec == "cold_outlet_temp":
            T_cold_target = float(self.params["T_cold_out"])
            cold_res = thermo.flash_TP(T_cold_target, P_cold_out, cold_in.molar_flows)
            Q = cold_res.enthalpy - cold_in.enthalpy
            hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy - Q, hot_in.molar_flows, T_guess=hot_in.T - 20.0)

        elif spec == "duty":
            Q = float(self.params.get("duty", 0.0))
            hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy - Q, hot_in.molar_flows, T_guess=hot_in.T - 20.0)
            cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy + Q, cold_in.molar_flows, T_guess=cold_in.T + 20.0)

        elif spec in ("UA", "area"):
            u_eff = self._effective_U()
            if spec == "area":
                area_spec = max(0.0, float(self.params.get("area") or 0.0))
                ua_target = u_eff * area_spec
            else:
                ua_target = max(0.0, float(self.params.get("UA") or 0.0))

            if ua_target <= 1.0e-6 or hot_in.T <= cold_in.T + 0.05:
                Q = 0.0
                hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy, hot_in.molar_flows, T_guess=hot_in.T)
                cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy, cold_in.molar_flows, T_guess=cold_in.T)
            else:
                # Upper bound Q_max where minimum endpoint approach reaches 0.05 K
                eps_dt = 0.05
                c_lim = thermo.flash_TP(max(cold_in.T, hot_in.T - eps_dt), P_cold_out, cold_in.molar_flows)
                h_lim = thermo.flash_TP(min(hot_in.T, cold_in.T + eps_dt), P_hot_out, hot_in.molar_flows)
                q_max = max(0.0, min(c_lim.enthalpy - cold_in.enthalpy, hot_in.enthalpy - h_lim.enthalpy))
                nz_rate = max(1, min(10, int(self.params.get("n_zones", 10))))

                def ua_residual(q_val: float) -> float:
                    if q_val <= 1.0e-6:
                        return -ua_target
                    z_info = self._analyze_zones(
                        hot_in, cold_in, q_val, P_hot_out, P_cold_out, thermo, nz_rate
                    )
                    if z_info["has_internal_cross"] or z_info["min_internal_dT_K"] <= 1.0e-3:
                        return 1.0e12
                    return float(z_info["UA_zoned_W_K"] - ua_target)

                if q_max <= 1.0e-6:
                    Q = 0.0
                else:
                    # Shrink q_hi slightly if internal pinch crosses inside q_max
                    q_hi = q_max * 0.995
                    f_hi = ua_residual(q_hi)
                    if f_hi <= 0.0:
                        Q = q_hi
                    else:
                        Q = float(brentq(ua_residual, 0.0, q_hi, xtol=1.0e-2, rtol=1.0e-6, maxiter=50))
                hot_res = thermo.flash_PH(P_hot_out, hot_in.enthalpy - Q, hot_in.molar_flows, T_guess=hot_in.T - 20.0)
                cold_res = thermo.flash_PH(P_cold_out, cold_in.enthalpy + Q, cold_in.molar_flows, T_guess=cold_in.T + 20.0)
        else:
            raise ValueError(f"Unsupported HeatExchanger spec '{spec}' in '{self.name}'.")

        hot_out = MaterialStream(name=f"{self.name}_hot_out", T=hot_res.T, P=hot_res.P, molar_flows=dict(hot_in.molar_flows))
        cold_out = MaterialStream(name=f"{self.name}_cold_out", T=cold_res.T, P=cold_res.P, molar_flows=dict(cold_in.molar_flows))
        thermo.apply_flash_to_stream(hot_out, hot_res)
        thermo.apply_flash_to_stream(cold_out, cold_res)
        if tube_result is not None:
            tube_out = hot_out if tube_result["side"] == "hot" else cold_out
            if tube_out.vapor_fraction > 1.0e-6:
                raise ValueError("Tube-side hydraulics require a liquid outlet.")

        dT_hot_end = hot_in.T - cold_out.T
        dT_cold_end = hot_out.T - cold_in.T
        if dT_hot_end < 0.0 or dT_cold_end < 0.0:
            self.warnings.append(
                f"Temperature cross detected: dT_hot_end={dT_hot_end:.2f} K, dT_cold_end={dT_cold_end:.2f} K."
            )

        lmtd = self._lmtd_pair(dT_hot_end, dT_cold_end)
        ua = (Q / max(lmtd, 1.0e-6)) if lmtd > 1.0e-6 else 0.0

        # Run zone analysis when n_zones > 1 or in rating/phase-change mode
        n_zones = max(1, int(self.params.get("n_zones", 10)))
        u_eff = self._effective_U()
        if n_zones > 1 and Q > 1.0e-3:
            zone_info = self._analyze_zones(
                hot_in, cold_in, Q, P_hot_out, P_cold_out, thermo, n_zones
            )
            if zone_info["has_internal_cross"] and not (dT_hot_end < 0.0 or dT_cold_end < 0.0):
                self.warnings.append(
                    f"Internal temperature pinch/cross detected (min_internal_dT={zone_info['min_internal_dT_K']:.2f} K "
                    f"at q_frac={zone_info['internal_pinch_fraction']:.2f})."
                )
            ua_eff = zone_info["UA_zoned_W_K"] if zone_info["UA_zoned_W_K"] > 0.0 else ua
        else:
            zone_info = None
            ua_eff = ua

        area_req = ua_eff / max(u_eff, 1.0) if ua_eff > 0.0 else 0.0

        self.results = {
            "spec": spec,
            "duty_W": float(Q),
            "duty_MW": float(Q * 1.0e-6),
            "LMTD_K": float(lmtd),
            "UA_W_K": float(ua),
            "UA_zoned_W_K": float(ua_eff),
            "LMTD_zoned_K": float(zone_info["LMTD_zoned_K"]) if zone_info else float(lmtd),
            "U_eff_W_m2K": float(u_eff),
            "area_required_m2": float(area_req),
            "dT_hot_end_K": float(dT_hot_end),
            "dT_cold_end_K": float(dT_cold_end),
            "min_internal_dT_K": (
                float(zone_info["min_internal_dT_K"])
                if zone_info
                else float(min(dT_hot_end, dT_cold_end))
            ),
            "has_internal_cross": bool(zone_info["has_internal_cross"]) if zone_info else bool(dT_hot_end < 0.0 or dT_cold_end < 0.0),
            "hot_phase_change": bool(zone_info["hot_phase_change"]) if zone_info else False,
            "cold_phase_change": bool(zone_info["cold_phase_change"]) if zone_info else False,
            "zones": zone_info["zones"] if zone_info else [],
            "T_hot_in_C": float(hot_in.T - 273.15),
            "T_hot_out_C": float(hot_out.T - 273.15),
            "T_cold_in_C": float(cold_in.T - 273.15),
            "T_cold_out_C": float(cold_out.T - 273.15),
            "cold_outlet_vapor_fraction": float(cold_out.vapor_fraction),
            "hot_outlet_vapor_fraction": float(hot_out.vapor_fraction),
        }
        if tube_result is not None:
            self.results["tube_side"] = tube_result
        return {"hot_out": hot_out, "cold_out": cold_out}
