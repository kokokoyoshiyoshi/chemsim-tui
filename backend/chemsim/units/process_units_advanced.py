"""Additional general process unit operations: Expander, PipeSegment, ThreePhaseFlash, Adsorber, ShortcutColumn."""

from __future__ import annotations

import math
from typing import Any

from scipy.optimize import brentq

from chemsim.core.stream import MaterialStream
from chemsim.core.units import K_to_C, Pa_to_bar, R_GAS
from chemsim.thermo.base import PropertyPackage
from chemsim.thermo.pure_props import cp_ig, h_ig
from chemsim.units.base import UnitOperation

_G_ACCEL = 9.80665


class Expander(UnitOperation):
    """Adiabatic gas/vapor expansion turbine recovering shaft work (work_W <= 0).

    Uses real-gas isentropic expansion via ``thermo.flash_PS`` when supported
    (e.g., Cubic EOS packages), otherwise ideal-gas isentropic expansion.
    Strictly closes energy balance: ``H_out = H_in + work_W`` (where ``work_W <= 0``).
    """

    unit_type = "Expander"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "P_out": None,
            "pressure_ratio": None,  # P_out / P_in (< 1)
            "efficiency": 0.80,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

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
            raise ValueError(f"Expander '{self.name}' requires inlet stream 'in'.")

        P_in = max(s_in.P, 1000.0)
        if self.params.get("P_out") is not None:
            P_out = max(1000.0, float(self.params["P_out"]))
        elif self.params.get("pressure_ratio") is not None:
            P_out = max(1000.0, P_in * float(self.params["pressure_ratio"]))
        else:
            P_out = max(1000.0, P_in * 0.5)

        eta = max(0.10, min(1.0, float(self.params.get("efficiency", 0.80))))
        r_p = P_out / P_in
        n_tot = s_in.total_molar_flow()

        if n_tot <= 1.0e-15 or r_p >= 1.0:
            if r_p > 1.0001:
                self.warnings.append(
                    f"Expander P_out ({Pa_to_bar(P_out):.2f} bar) > P_in ({Pa_to_bar(P_in):.2f} bar); zero work."
                )
            W_is = 0.0
            W_shaft = 0.0
            T_out_est = s_in.T
        else:
            # Ideal-gas estimate for initial guess
            cp_mix = sum(
                max(0.0, n_i) * cp_ig(c, s_in.T) for c, n_i in s_in.molar_flows.items()
            ) / n_tot
            cp_mix = max(cp_mix, 2.5 * R_GAS)
            gamma = cp_mix / max(cp_mix - R_GAS, 1.5 * R_GAS)
            T_s_est = max(150.0, s_in.T * (r_p ** ((gamma - 1.0) / gamma)))

            if hasattr(thermo, "flash_PS") and hasattr(thermo, "total_entropy"):
                S_in = thermo.total_entropy(s_in.T, P_in, s_in.molar_flows)
                fl_is = thermo.flash_PS(P_out, S_in, s_in.molar_flows, T_guess=T_s_est)
                W_is = min(0.0, float(fl_is.enthalpy - s_in.enthalpy))
                W_shaft = W_is * eta  # negative = work produced
                T_out_est = s_in.T + eta * (fl_is.T - s_in.T)
            else:
                W_is = min(
                    0.0,
                    sum(
                        max(0.0, n_i) * (h_ig(c, T_s_est) - h_ig(c, s_in.T))
                        for c, n_i in s_in.molar_flows.items()
                    ),
                )
                W_shaft = W_is * eta
                T_out_est = s_in.T + eta * (T_s_est - s_in.T)

        H_out = s_in.enthalpy + W_shaft
        res = thermo.flash_PH(P_out, H_out, s_in.molar_flows, T_guess=T_out_est)
        out = MaterialStream(name=f"{self.name}_out", T=res.T, P=res.P, molar_flows=dict(s_in.molar_flows))
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "work_W": float(W_shaft),  # negative = shaft power output
            "power_generated_kW": float(-W_shaft * 1.0e-3),
            "isentropic_work_W": float(W_is),
            "pressure_ratio": float(r_p),
            "P_in_bar": float(Pa_to_bar(P_in)),
            "P_out_bar": float(Pa_to_bar(out.P)),
            "T_in_C": float(K_to_C(s_in.T)),
            "T_out_C": float(K_to_C(out.T)),
            "vapor_fraction": float(out.vapor_fraction),
            "efficiency": float(eta),
        }
        return {"out": out}


class PipeSegment(UnitOperation):
    """Pipe hydraulics and heat-loss model (Darcy-Weisbach friction + elevation + ambient U*A)."""

    unit_type = "PipeSegment"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "length_m": 100.0,
            "diameter_m": 0.15,
            "roughness_m": 4.5e-5,  # commercial steel
            "elevation_m": 0.0,  # positive = uphill
            "T_ambient_K": 293.15,
            "U_ambient_W_m2K": 0.0,  # 0 = adiabatic pipe
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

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
            raise ValueError(f"PipeSegment '{self.name}' requires inlet stream 'in'.")

        L = max(0.0, float(self.params.get("length_m", 100.0)))
        D = max(1.0e-3, float(self.params.get("diameter_m", 0.15)))
        eps = max(0.0, float(self.params.get("roughness_m", 4.5e-5)))
        dz = float(self.params.get("elevation_m", 0.0))
        T_amb = float(self.params.get("T_ambient_K", 293.15))
        U_amb = max(0.0, float(self.params.get("U_ambient_W_m2K", 0.0)))

        area = 0.25 * math.pi * D * D
        mass_flow = s_in.mass_flow
        n_tot = s_in.total_molar_flow()

        if s_in.vapor_fraction >= 0.5:
            rho = (
                float(s_in.gas_density)
                if (s_in.gas_density is not None and s_in.gas_density > 1.0e-3)
                else max(0.1, mass_flow / max(n_tot * R_GAS * s_in.T / max(s_in.P, 1000.0), 1.0e-9))
            )
            mu = 1.8e-5  # Pa*s typical gas viscosity
        else:
            rho = max(100.0, float(s_in.liquid_density))
            mu = 8.0e-4  # Pa*s typical liquid viscosity

        v_dot = mass_flow / max(rho, 1.0e-6)
        vel = v_dot / area
        re = rho * vel * D / max(mu, 1.0e-9)

        if re <= 1.0e-3:
            f_d = 0.0
        elif re < 2300.0:
            f_d = 64.0 / re
        else:
            # Explicit Haaland correlation for Darcy friction factor
            inv_sqrt_f = -1.8 * math.log10(((eps / D) / 3.7) ** 1.11 + 6.9 / re)
            f_d = 1.0 / (inv_sqrt_f * inv_sqrt_f)

        dp_fric = f_d * (L / D) * 0.5 * rho * vel * vel
        dp_grav = rho * _G_ACCEL * dz
        dp_total = dp_fric + dp_grav
        P_out = max(1000.0, s_in.P - dp_total)
        if s_in.P - dp_total < 1000.0:
            self.warnings.append("Pipe pressure drop exceeded inlet pressure; clamped P_out to 0.01 bar.")

        # Ambient heat transfer (positive duty_W = heat entering pipe, negative = heat loss)
        q_amb = 0.0
        if U_amb > 0.0 and L > 0.0 and n_tot > 1.0e-12:
            a_ext = math.pi * D * L
            # Estimate heat capacity rate C_dot [W/K] for exponential NTU damping
            dt_probe = 2.0
            h_probe = thermo.flash_TP(s_in.T + dt_probe, s_in.P, s_in.molar_flows).enthalpy
            c_dot = max(10.0, abs(h_probe - s_in.enthalpy) / dt_probe)
            ntu = U_amb * a_ext / c_dot
            eff = 1.0 - math.exp(-min(ntu, 50.0))
            q_amb = eff * c_dot * (T_amb - s_in.T)

        fl = thermo.flash_PH(P_out, s_in.enthalpy + q_amb, s_in.molar_flows, T_guess=s_in.T)
        out = MaterialStream(name=f"{self.name}_out", T=fl.T, P=fl.P, molar_flows=dict(s_in.molar_flows))
        thermo.apply_flash_to_stream(out, fl)
        duty_w = out.enthalpy - s_in.enthalpy

        self.results = {
            "length_m": float(L),
            "diameter_m": float(D),
            "velocity_m_s": float(vel),
            "reynolds_number": float(re),
            "friction_factor": float(f_d),
            "dP_friction_bar": float(Pa_to_bar(dp_fric)),
            "dP_elevation_bar": float(Pa_to_bar(dp_grav)),
            "dP_total_bar": float(Pa_to_bar(dp_total)),
            "P_out_bar": float(Pa_to_bar(out.P)),
            "T_out_C": float(K_to_C(out.T)),
            "duty_W": float(duty_w),
            "heat_loss_kW": float(-duty_w * 1.0e-3),
        }
        return {"out": out}


class ThreePhaseFlash(UnitOperation):
    """Three-phase Vapor-Liquid-Liquid (VLLE) separator / decanter.

    Separates inlet stream into ``vapor``, ``liquid_1`` (aqueous / heavy phase),
    and ``liquid_2`` (organic / hydrocarbon light phase) with exact mass & energy closure.
    """

    unit_type = "ThreePhaseFlash"
    _DEFAULT_ORGANICS = {"CH4", "C2H4", "C2H6", "C3H6", "C3H8", "nC4H10", "C6H6", "C7H8", "C8H10", "C10H8"}

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "spec": "TP",  # "TP" | "adiabatic" | "PQ"
            "T": None,
            "P": None,
            "duty": 0.0,
            "organic_components": None,  # Optional explicit list of organic-phase species
            "water_in_organic_frac": 0.002,  # Mole fraction of water carried into organic phase
            "organic_in_water_frac": 0.0005,  # Mole fraction of organics dissolved in aqueous phase
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["vapor", "liquid_1", "liquid_2"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"ThreePhaseFlash '{self.name}' requires inlet stream 'in'.")

        P = float(self.params["P"]) if self.params.get("P") is not None else s_in.P
        spec = str(self.params.get("spec", "TP"))
        if spec == "TP" and self.params.get("T") is not None:
            res = thermo.flash_TP(float(self.params["T"]), P, s_in.molar_flows)
        elif spec == "PQ":
            q_spec = float(self.params.get("duty", 0.0))
            res = thermo.flash_PH(P, s_in.enthalpy + q_spec, s_in.molar_flows, T_guess=s_in.T)
        else:
            res = thermo.flash_PH(P, s_in.enthalpy, s_in.molar_flows, T_guess=s_in.T)

        comps = list(thermo.system.components)
        org_set = set(self.params.get("organic_components") or self._DEFAULT_ORGANICS)
        w_in_org = max(0.0, min(0.2, float(self.params.get("water_in_organic_frac", 0.002))))
        o_in_aq = max(0.0, min(0.2, float(self.params.get("organic_in_water_frac", 0.0005))))

        liq_tot = dict(res.liquid_flows)
        n_aq_base = sum(max(0.0, float(liq_tot.get(c, 0.0))) for c in comps if c not in org_set)
        n_org_base = sum(max(0.0, float(liq_tot.get(c, 0.0))) for c in comps if c in org_set)

        l1_flows = {c: 0.0 for c in comps}
        l2_flows = {c: 0.0 for c in comps}
        has_two_liquids = n_aq_base > 1.0e-9 and n_org_base > 1.0e-9

        if has_two_liquids:
            for c in comps:
                n_c = max(0.0, float(liq_tot.get(c, 0.0)))
                if c in org_set:
                    l1_flows[c] = n_c * o_in_aq
                    l2_flows[c] = n_c * (1.0 - o_in_aq)
                else:
                    l1_flows[c] = n_c * (1.0 - w_in_org)
                    l2_flows[c] = n_c * w_in_org
        else:
            if n_org_base > n_aq_base:
                l2_flows = {c: max(0.0, float(liq_tot.get(c, 0.0))) for c in comps}
            else:
                l1_flows = {c: max(0.0, float(liq_tot.get(c, 0.0))) for c in comps}

        vap = MaterialStream(name=f"{self.name}_vapor", T=res.T, P=res.P, molar_flows=dict(res.vapor_flows))
        liq1 = MaterialStream(name=f"{self.name}_liquid_1", T=res.T, P=res.P, molar_flows=l1_flows)
        liq2 = MaterialStream(name=f"{self.name}_liquid_2", T=res.T, P=res.P, molar_flows=l2_flows)
        thermo.update_stream(vap)
        thermo.update_stream(liq1)
        thermo.update_stream(liq2)

        duty_w = (vap.enthalpy + liq1.enthalpy + liq2.enthalpy) - s_in.enthalpy
        f_tot = max(s_in.total_molar_flow(), 1.0e-15)
        self.results = {
            "T_out_C": float(K_to_C(res.T)),
            "P_out_bar": float(Pa_to_bar(res.P)),
            "has_two_liquid_phases": bool(has_two_liquids),
            "vapor_fraction": float(vap.total_molar_flow() / f_tot),
            "liquid_1_fraction": float(liq1.total_molar_flow() / f_tot),
            "liquid_2_fraction": float(liq2.total_molar_flow() / f_tot),
            "duty_W": float(duty_w),
        }
        return {"vapor": vap, "liquid_1": liq1, "liquid_2": liq2}


class Adsorber(UnitOperation):
    """PSA / TSA cyclic adsorption unit separating feed into raffinate and desorbate streams."""

    unit_type = "Adsorber"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "mode": "tsa",  # "tsa" | "psa"
            "adsorbed_component": "CO2",
            "capture_fraction": 0.90,
            "co_adsorption_fraction": 0.02,
            "T_desorb": 393.15,
            "P_desorb": 101325.0,
            "dP_bed": 5000.0,
            "dh_ads_J_mol": -35000.0,  # exothermic adsorption (negative)
            "working_capacity_mol_kg": 2.5,
            "cycle_time_s": 1800.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["raffinate", "desorbate"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Adsorber '{self.name}' requires inlet stream 'in'.")

        target = str(self.params.get("adsorbed_component", "CO2"))
        cap_f = max(0.0, min(0.999, float(self.params.get("capture_fraction", 0.90))))
        co_f = max(0.0, min(0.5, float(self.params.get("co_adsorption_fraction", 0.02))))
        T_des = float(self.params.get("T_desorb", 393.15))
        P_des = max(1000.0, float(self.params.get("P_desorb", 101325.0)))
        P_raff = max(1000.0, s_in.P - float(self.params.get("dP_bed", 5000.0)))
        dh_ads = float(self.params.get("dh_ads_J_mol", -35000.0))
        q_cap = max(0.1, float(self.params.get("working_capacity_mol_kg", 2.5)))
        t_cyc = max(10.0, float(self.params.get("cycle_time_s", 1800.0)))

        raff_flows = {}
        des_flows = {}
        for c in thermo.system.components:
            n_c = max(0.0, float(s_in.molar_flows.get(c, 0.0)))
            f_ads = cap_f if c == target else co_f
            des_flows[c] = n_c * f_ads
            raff_flows[c] = n_c * (1.0 - f_ads)

        raff = MaterialStream(name=f"{self.name}_raffinate", T=s_in.T, P=P_raff, molar_flows=raff_flows)
        des = MaterialStream(name=f"{self.name}_desorbate", T=T_des, P=P_des, molar_flows=des_flows)
        thermo.update_stream(raff)
        thermo.update_stream(des)

        n_ads_target = des_flows.get(target, 0.0)
        # Regeneration heat includes desorption enthalpy + sensible heating to T_des
        q_desorb_req = abs(dh_ads) * n_ads_target
        duty_w = (raff.enthalpy + des.enthalpy) - s_in.enthalpy
        adsorbent_mass_kg = (n_ads_target * t_cyc) / q_cap
        des_tot = max(des.total_molar_flow(), 1.0e-15)

        self.results = {
            "mode": str(self.params.get("mode", "tsa")),
            "adsorbed_component": target,
            "capture_fraction": float(cap_f),
            "desorbate_purity": float(n_ads_target / des_tot),
            "adsorbent_mass_kg": float(adsorbent_mass_kg),
            "desorption_heat_kW": float(q_desorb_req * 1.0e-3),
            "duty_W": float(duty_w),
            "T_desorb_C": float(K_to_C(des.T)),
            "P_desorb_bar": float(Pa_to_bar(des.P)),
        }
        return {"raffinate": raff, "desorbate": des}


class ShortcutColumn(UnitOperation):
    """DSTWU Shortcut Distillation Column (Fenske-Underwood-Gilliland-Kirkbride)."""

    unit_type = "ShortcutColumn"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "light_key": "CH3OH",
            "heavy_key": "H2O",
            "lk_recovery": 0.98,  # fraction of LK recovered in distillate
            "hk_recovery": 0.02,  # fraction of HK going to distillate
            "R_over_Rmin": 1.2,
            "P_cond": 101325.0,
            "P_reb": 110000.0,
            "feed_q": None,  # Thermal quality (1 = sat liquid, 0 = sat vapor); inferred if None
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

    @property
    def inlet_ports(self) -> list[str]:
        return ["feed"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["distillate", "bottoms"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("feed")
        if s_in is None:
            raise ValueError(f"ShortcutColumn '{self.name}' requires inlet stream 'feed'.")

        lk = str(self.params["light_key"])
        hk = str(self.params["heavy_key"])
        r_lk = max(0.5, min(0.9999, float(self.params.get("lk_recovery", 0.98))))
        r_hk = max(1.0e-4, min(0.5, float(self.params.get("hk_recovery", 0.02))))
        r_mult = max(1.01, float(self.params.get("R_over_Rmin", 1.2)))
        P_cond = max(1000.0, float(self.params.get("P_cond", s_in.P)))
        P_reb = max(1000.0, float(self.params.get("P_reb", P_cond)))

        comps = list(thermo.system.components)
        P_avg = 0.5 * (P_cond + P_reb)
        # Evaluate representative K-values at feed T and column average P
        fl_ref = thermo.flash_TP(s_in.T, P_avg, s_in.molar_flows)
        k_map = fl_ref.k_values
        k_hk = max(float(k_map.get(hk, 1.0)), 1.0e-12)
        k_lk = max(float(k_map.get(lk, 2.0)), k_hk * 1.05)
        alphas = {c: max(float(k_map.get(c, k_hk)) / k_hk, 1.0e-6) for c in comps}
        alpha_lk = max(alphas.get(lk, k_lk / k_hk), 1.05)

        # 1. Fenske minimum stages N_min
        n_min = math.log((r_lk / (1.0 - r_lk)) * ((1.0 - r_hk) / r_hk)) / math.log(alpha_lk)
        n_min = max(1.0, n_min)

        # Component splits via Fenske distribution
        d_flows: dict[str, float] = {}
        b_flows: dict[str, float] = {}
        ratio_hk = r_hk / (1.0 - r_hk)
        for c in comps:
            f_c = max(0.0, float(s_in.molar_flows.get(c, 0.0)))
            if c == lk:
                d_flows[c] = f_c * r_lk
                b_flows[c] = f_c * (1.0 - r_lk)
            elif c == hk:
                d_flows[c] = f_c * r_hk
                b_flows[c] = f_c * (1.0 - r_hk)
            else:
                # Fenske split: d_i / b_i = (d_hk / b_hk) * alpha_i^N_min
                ratio_i = ratio_hk * (alphas[c] ** n_min)
                frac_d = ratio_i / (1.0 + ratio_i)
                d_flows[c] = f_c * frac_d
                b_flows[c] = f_c * (1.0 - frac_d)

        D_tot = max(sum(d_flows.values()), 1.0e-15)
        B_tot = max(sum(b_flows.values()), 1.0e-15)
        F_tot = max(s_in.total_molar_flow(), 1.0e-15)
        z_f = {c: max(0.0, float(s_in.molar_flows.get(c, 0.0))) / F_tot for c in comps}
        x_d = {c: d_flows[c] / D_tot for c in comps}
        x_b = {c: b_flows[c] / B_tot for c in comps}

        # 2. Underwood minimum reflux ratio R_min
        q = float(self.params["feed_q"]) if self.params.get("feed_q") is not None else (1.0 - s_in.vapor_fraction)
        q = max(-0.5, min(1.5, q))

        def underwood_eq(theta: float) -> float:
            return sum((alphas[c] * z_f[c]) / (alphas[c] - theta) for c in comps if z_f[c] > 1.0e-12) - (1.0 - q)

        theta_lo = 1.0 + 1.0e-5
        theta_hi = alpha_lk - 1.0e-5
        if underwood_eq(theta_lo) * underwood_eq(theta_hi) <= 0.0:
            theta = float(brentq(underwood_eq, theta_lo, theta_hi, xtol=1.0e-8))
        else:
            theta = 0.5 * (1.0 + alpha_lk)

        r_min = sum((alphas[c] * x_d[c]) / (alphas[c] - theta) for c in comps if x_d[c] > 1.0e-12) - 1.0
        r_min = max(0.1, float(r_min))
        R_act = r_mult * r_min

        # 3. Gilliland correlation (Molokanov formula) for actual stages N
        X = (R_act - r_min) / (R_act + 1.0)
        Y = 1.0 - math.exp(((1.0 + 54.4 * X) / (11.0 + 117.2 * X)) * ((X - 1.0) / math.sqrt(max(X, 1.0e-9))))
        n_stages = max(n_min + 1.0, (n_min + Y) / max(1.0 - Y, 1.0e-6))

        # 4. Kirkbride equation for optimal feed stage
        z_hk = max(z_f.get(hk, 1.0e-6), 1.0e-6)
        z_lk = max(z_f.get(lk, 1.0e-6), 1.0e-6)
        xb_lk = max(x_b.get(lk, 1.0e-6), 1.0e-6)
        xd_hk = max(x_d.get(hk, 1.0e-6), 1.0e-6)
        ratio_nr_ns = ((B_tot / D_tot) * (z_hk / z_lk) * ((xb_lk / xd_hk) ** 2)) ** 0.206
        feed_stage = max(1, min(int(round(n_stages)), int(round(n_stages * ratio_nr_ns / (1.0 + ratio_nr_ns)))))

        # Estimate bubble-point temperatures for distillate & bottoms
        def _bubble_T(flows: dict[str, float], P_val: float, t_guess: float) -> float:
            def f_v(T_v: float) -> float:
                return thermo.flash_TP(T_v, P_val, flows).vapor_fraction - 0.01
            t_lo, t_hi = 200.0, 700.0
            if f_v(t_lo) * f_v(t_hi) <= 0.0:
                return float(brentq(f_v, t_lo, t_hi, xtol=1.0e-3, maxiter=50))
            return t_guess

        T_dist = _bubble_T(d_flows, P_cond, s_in.T)
        T_bot = _bubble_T(b_flows, P_reb, s_in.T + 20.0)

        dist = MaterialStream(name=f"{self.name}_distillate", T=T_dist, P=P_cond, molar_flows=d_flows)
        bot = MaterialStream(name=f"{self.name}_bottoms", T=T_bot, P=P_reb, molar_flows=b_flows)
        thermo.update_stream(dist)
        thermo.update_stream(bot)

        # Condenser duty (condensing overhead vapor V = (R + 1)*D) & reboiler duty by overall balance
        v_top_flows = {c: d_flows[c] * (R_act + 1.0) for c in comps}
        h_v_top = thermo.vapor_enthalpy(T_dist, v_top_flows)
        h_l_top = thermo.liquid_enthalpy(T_dist, v_top_flows)
        q_cond_w = -(max(0.0, h_v_top - h_l_top))
        duty_net_w = (dist.enthalpy + bot.enthalpy) - s_in.enthalpy
        q_reb_w = duty_net_w - q_cond_w

        self.results = {
            "light_key": lk,
            "heavy_key": hk,
            "alpha_lk_hk": float(alpha_lk),
            "N_min": float(n_min),
            "R_min": float(r_min),
            "R_actual": float(R_act),
            "N_stages": float(n_stages),
            "feed_stage": int(feed_stage),
            "T_distillate_C": float(K_to_C(dist.T)),
            "T_bottoms_C": float(K_to_C(bot.T)),
            "Q_cond_W": float(q_cond_w),
            "Q_reb_W": float(q_reb_w),
            "duty_W": float(duty_net_w),
        }
        return {"distillate": dist, "bottoms": bot}
