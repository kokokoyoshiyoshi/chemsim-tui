"""Advanced chemical reactor models: EquilibriumReactor (REquil), GibbsReactor (RGibbs), and KineticReactor (CSTR/PFR)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

from chemsim.core.components import get_component
from chemsim.core.stream import MaterialStream
from chemsim.core.units import K_to_C, P_REF, Pa_to_bar, R_GAS, T_REF
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation

# Standard formation properties at 298.15 K (ideal gas): (dHf_298 [J/mol], dGf_298 [J/mol])
# Source: NIST / JANAF standard thermodynamic tables
DEFAULT_FORMATION_PROPS: dict[str, tuple[float, float]] = {
    "CO2": (-393509.0, -394359.0),
    "CO": (-110525.0, -137169.0),
    "H2O": (-241818.0, -228572.0),
    "H2": (0.0, 0.0),
    "O2": (0.0, 0.0),
    "N2": (0.0, 0.0),
    "Ar": (0.0, 0.0),
    "He": (0.0, 0.0),
    "CH4": (-74810.0, -50720.0),
    "C2H6": (-84680.0, -32820.0),
    "C2H4": (52260.0, 68150.0),
    "C3H8": (-103850.0, -23490.0),
    "H2S": (-20630.0, -33560.0),
    "SO2": (-296830.0, -300194.0),
    "NH3": (-46110.0, -16450.0),
    "CH3OH": (-200660.0, -161960.0),
    "NO": (90250.0, 86550.0),
    "NO2": (33180.0, 51310.0),
    "COS": (-142090.0, -169300.0),
}

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _parse_formula_elements(formula: str) -> dict[str, int]:
    """Parse a simple chemical formula like 'CH3OH' or 'CO2' into element counts."""
    counts: dict[str, int] = {}
    for elem, num in _FORMULA_TOKEN_RE.findall(formula):
        counts[elem] = counts.get(elem, 0) + (int(num) if num else 1)
    return counts


class EquilibriumReactor(UnitOperation):
    """Chemical equilibrium reactor (REquil) solving K_eq(T) = prod_i (a_i ^ nu_i).

    Supports both ``"isothermal"`` and ``"adiabatic"`` modes.
    """

    unit_type = "EquilibriumReactor"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "stoichiometry": {},  # e.g. {"CO": -1, "H2O": -1, "CO2": 1, "H2": 1}
            "K_eq": None,  # Fixed equilibrium constant (overrides lnK_coeffs if set)
            "lnK_coeffs": [0.0, 0.0, 0.0, 0.0],  # ln(K_eq) = A + B/T + C*ln(T) + D*T
            "basis": "mole_fraction",  # "mole_fraction" | "partial_pressure_bar"
            "dh_rxn_J_mol": 0.0,
            "mode": "isothermal",  # "isothermal" | "adiabatic"
            "T_out": None,
            "P_out": None,
            "dP": 0.0,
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

    def _eval_ln_keq(self, T: float) -> float:
        if self.params.get("K_eq") is not None:
            return math.log(max(float(self.params["K_eq"]), 1.0e-30))
        coeffs = list(self.params.get("lnK_coeffs") or [0.0, 0.0, 0.0, 0.0])
        A, B, C, D = (coeffs + [0.0, 0.0, 0.0, 0.0])[:4]
        T_s = max(150.0, float(T))
        return float(A + B / T_s + C * math.log(T_s) + D * T_s)

    def _solve_extent_at_T(
        self,
        n_in: dict[str, float],
        stoich: dict[str, float],
        T: float,
        P_bar: float,
        basis: str,
    ) -> float:
        # Determine feasible bounds (xi_min, xi_max) keeping all species > 0
        xi_min = -1.0e12
        xi_max = 1.0e12
        for comp, nu in stoich.items():
            n0 = max(0.0, float(n_in.get(comp, 0.0)))
            if nu < 0.0:
                xi_max = min(xi_max, n0 / (-nu))
            elif nu > 0.0:
                xi_min = max(xi_min, -n0 / nu)
        if xi_max <= xi_min + 1.0e-15:
            return 0.0

        ln_k = self._eval_ln_keq(T)
        n_tot0 = sum(max(0.0, float(v)) for v in n_in.values())
        sum_nu = sum(stoich.values())
        eps = 1.0e-12 * max(1.0, xi_max - xi_min)

        def residual(xi: float) -> float:
            n_tot = max(1.0e-15, n_tot0 + sum_nu * xi)
            ln_q = 0.0
            for comp, nu in stoich.items():
                n_i = max(1.0e-30, float(n_in.get(comp, 0.0)) + nu * xi)
                y_i = n_i / n_tot
                a_i = y_i * P_bar if basis == "partial_pressure_bar" else y_i
                ln_q += nu * math.log(max(a_i, 1.0e-30))
            return ln_q - ln_k

        lo = xi_min + eps
        hi = xi_max - eps
        f_lo = residual(lo)
        f_hi = residual(hi)
        if f_lo * f_hi <= 0.0:
            return float(brentq(residual, lo, hi, xtol=1.0e-10, rtol=1.0e-9, maxiter=100))
        return lo if abs(f_lo) < abs(f_hi) else hi

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"EquilibriumReactor '{self.name}' requires inlet stream 'in'.")

        stoich = {str(k): float(v) for k, v in (self.params.get("stoichiometry") or {}).items()}
        basis = str(self.params.get("basis", "mole_fraction")).strip().lower()
        dh_rxn = float(self.params.get("dh_rxn_J_mol", 0.0))
        mode = str(self.params.get("mode", "isothermal")).strip().lower()
        P_out = (
            float(self.params["P_out"])
            if self.params.get("P_out") is not None
            else max(1000.0, s_in.P - float(self.params.get("dP", 0.0)))
        )
        P_bar = Pa_to_bar(P_out)

        if mode == "adiabatic":
            def energy_res(T_val: float) -> float:
                xi_t = self._solve_extent_at_T(s_in.molar_flows, stoich, T_val, P_bar, basis)
                flows_t = {
                    c: max(0.0, float(s_in.molar_flows.get(c, 0.0)) + stoich.get(c, 0.0) * xi_t)
                    for c in thermo.system.components
                }
                fl_t = thermo.flash_TP(T_val, P_out, flows_t)
                return float((fl_t.enthalpy - s_in.enthalpy) + xi_t * dh_rxn)

            T_lo = max(200.0, s_in.T - 300.0)
            T_hi = min(1400.0, s_in.T + 400.0)
            f_lo, f_hi = energy_res(T_lo), energy_res(T_hi)
            if f_lo * f_hi <= 0.0:
                T_sol = float(brentq(energy_res, T_lo, T_hi, xtol=1.0e-5, maxiter=60))
            else:
                T_sol = s_in.T
            xi = self._solve_extent_at_T(s_in.molar_flows, stoich, T_sol, P_bar, basis)
        else:
            T_sol = float(self.params["T_out"]) if self.params.get("T_out") is not None else s_in.T
            xi = self._solve_extent_at_T(s_in.molar_flows, stoich, T_sol, P_bar, basis)

        out_flows = {
            c: max(0.0, float(s_in.molar_flows.get(c, 0.0)) + stoich.get(c, 0.0) * xi)
            for c in thermo.system.components
        }
        out = MaterialStream(name=f"{self.name}_out", T=T_sol, P=P_out, molar_flows=out_flows)
        thermo.update_stream(out)
        q_rxn_w = xi * dh_rxn
        duty_w = (out.enthalpy - s_in.enthalpy) + q_rxn_w

        self.results = {
            "mode": mode,
            "extent_mol_s": float(xi),
            "K_eq": float(math.exp(max(-50.0, min(50.0, self._eval_ln_keq(T_sol))))),
            "reaction_heat_W": float(q_rxn_w),
            "duty_W": float(duty_w),
            "T_out_C": float(K_to_C(out.T)),
            "P_out_bar": float(Pa_to_bar(out.P)),
        }
        return {"out": out}


class GibbsReactor(UnitOperation):
    """Gibbs free energy minimization reactor (RGibbs) under strict elemental mass balance.

    Automatically derives elemental stoichiometry from ``Component.formula`` and minimizes
    total ideal-gas / standard Gibbs energy ``G(T, P, n)``.
    """

    unit_type = "GibbsReactor"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "T_out": None,
            "P_out": None,
            "dP": 0.0,
            "active_species": None,  # Optional subset of system components allowed to react
            "formation_overrides": {},  # comp -> [dHf_298, dGf_298] [J/mol]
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

    def _dGf_and_dHf(self, comp_name: str, T: float) -> tuple[float, float]:
        overrides = self.params.get("formation_overrides") or {}
        if comp_name in overrides:
            dhf, dgf298 = float(overrides[comp_name][0]), float(overrides[comp_name][1])
        elif comp_name in DEFAULT_FORMATION_PROPS:
            dhf, dgf298 = DEFAULT_FORMATION_PROPS[comp_name]
        else:
            dhf, dgf298 = 0.0, 0.0
        # Gibbs-Helmholtz temperature scaling: dG(T)/T = dG(298)/298 + dH_f*(1/T - 1/298)
        dgf_T = T * (dgf298 / T_REF + dhf * (1.0 / T - 1.0 / T_REF))
        return float(dgf_T), float(dhf)

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"GibbsReactor '{self.name}' requires inlet stream 'in'.")

        T_out = float(self.params["T_out"]) if self.params.get("T_out") is not None else s_in.T
        P_out = (
            float(self.params["P_out"])
            if self.params.get("P_out") is not None
            else max(1000.0, s_in.P - float(self.params.get("dP", 0.0)))
        )
        P_ratio = max(1.0e-6, P_out / P_REF)

        all_comps = list(thermo.system.components)
        active = list(self.params.get("active_species") or all_comps)
        active = [c for c in active if c in all_comps]

        # Build elemental balance matrix A @ n = b over active species
        elem_maps = {c: _parse_formula_elements(get_component(c).formula) for c in active}
        elements = sorted({e for m in elem_maps.values() for e in m})
        n_sp = len(active)
        n_el = len(elements)

        A = np.zeros((n_el, n_sp), dtype=float)
        for j, c in enumerate(active):
            for i, el in enumerate(elements):
                A[i, j] = float(elem_maps[c].get(el, 0))

        n0 = np.array([max(0.0, float(s_in.molar_flows.get(c, 0.0))) for c in active], dtype=float)
        b_elem = A @ n0
        scale = max(float(np.sum(n0)), 1.0)
        n0_s = np.maximum(n0 / scale, 1.0e-6)
        b_s = b_elem / scale

        dgf_over_rt = np.array(
            [self._dGf_and_dHf(c, T_out)[0] / (R_GAS * T_out) for c in active], dtype=float
        )
        dhf_vec = np.array([self._dGf_and_dHf(c, T_out)[1] for c in active], dtype=float)

        def obj(n_s: np.ndarray) -> float:
            n_pos = np.maximum(n_s, 1.0e-15)
            nt = float(np.sum(n_pos))
            y = n_pos / nt
            return float(np.sum(n_pos * (dgf_over_rt + np.log(np.maximum(y * P_ratio, 1.0e-30)))))

        def grad(n_s: np.ndarray) -> np.ndarray:
            n_pos = np.maximum(n_s, 1.0e-15)
            nt = float(np.sum(n_pos))
            y = n_pos / nt
            return dgf_over_rt + np.log(np.maximum(y * P_ratio, 1.0e-30))

        # Keep only linearly independent rows of A with positive elemental totals
        active_rows = [i for i in range(n_el) if b_s[i] > 1.0e-12]
        A_act = A[active_rows, :] if active_rows else np.zeros((0, n_sp))
        b_act = b_s[active_rows] if active_rows else np.zeros(0)

        constraints = (
            [{"type": "eq", "fun": lambda x: A_act @ x - b_act, "jac": lambda x: A_act}]
            if len(active_rows) > 0
            else []
        )
        bounds = [(1.0e-12, None) for _ in range(n_sp)]
        opt = minimize(
            obj,
            n0_s,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1.0e-11, "maxiter": 250},
        )
        n_sol = np.maximum(0.0, opt.x * scale) if opt.success else n0

        out_flows = dict(s_in.molar_flows)
        for j, c in enumerate(active):
            out_flows[c] = float(n_sol[j])

        out = MaterialStream(name=f"{self.name}_out", T=T_out, P=P_out, molar_flows=out_flows)
        thermo.update_stream(out)

        q_rxn_w = float(np.dot(n_sol - n0, dhf_vec))
        duty_w = (out.enthalpy - s_in.enthalpy) + q_rxn_w

        self.results = {
            "converged": bool(opt.success),
            "gibbs_min_RT": float(opt.fun * scale),
            "reaction_heat_W": float(q_rxn_w),
            "duty_W": float(duty_w),
            "T_out_C": float(K_to_C(out.T)),
            "P_out_bar": float(Pa_to_bar(out.P)),
        }
        return {"out": out}


class KineticReactor(UnitOperation):
    """Kinetic CSTR (RCSTR) and Plug-Flow Reactor (RPlug) with Arrhenius power-law kinetics.

    Rate law: ``r = A_preexp * exp(-Ea / (R*T)) * prod_j (C_j ^ order_j)`` [mol/(m^3*s)].
    """

    unit_type = "KineticReactor"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "reactor_type": "cstr",  # "cstr" | "pfr"
            "volume_m3": 5.0,
            "stoichiometry": {},
            "orders": {},  # e.g. {"CO": 1.0, "H2O": 1.0}
            "A_preexp": 1.0e3,
            "Ea_J_mol": 50000.0,
            "dh_rxn_J_mol": 0.0,
            "mode": "isothermal",  # "isothermal" | "adiabatic"
            "T_out": None,
            "P_out": None,
            "dP": 0.0,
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

    def _volumetric_flow_m3_s(
        self, flows: dict[str, float], T: float, P: float, s_in: MaterialStream
    ) -> float:
        n_tot = sum(max(0.0, float(v)) for v in flows.values())
        if n_tot <= 1.0e-15:
            return 1.0e-6
        if s_in.vapor_fraction >= 0.5:
            return max(1.0e-9, n_tot * R_GAS * T / max(P, 1.0e3))
        if s_in.vol_flow_liq > 1.0e-12:
            return float(s_in.vol_flow_liq)
        return max(1.0e-9, n_tot * 2.5e-5)

    def _rate(
        self,
        flows: dict[str, float],
        T: float,
        P: float,
        s_in: MaterialStream,
        orders: dict[str, float],
        A_pre: float,
        Ea: float,
    ) -> float:
        v_dot = self._volumetric_flow_m3_s(flows, T, P, s_in)
        k_t = A_pre * math.exp(-Ea / (R_GAS * max(150.0, T)))
        prod = 1.0
        for comp, alpha in orders.items():
            c_i = max(0.0, float(flows.get(comp, 0.0))) / v_dot
            if c_i <= 0.0 and alpha > 0.0:
                return 0.0
            prod *= c_i ** alpha
        return float(k_t * prod)

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"KineticReactor '{self.name}' requires inlet stream 'in'.")

        rtype = str(self.params.get("reactor_type", "cstr")).strip().lower()
        vol = max(1.0e-6, float(self.params.get("volume_m3", 5.0)))
        stoich = {str(k): float(v) for k, v in (self.params.get("stoichiometry") or {}).items()}
        orders = {str(k): float(v) for k, v in (self.params.get("orders") or {}).items()}
        A_pre = float(self.params.get("A_preexp", 1.0e3))
        Ea = float(self.params.get("Ea_J_mol", 50000.0))
        dh_rxn = float(self.params.get("dh_rxn_J_mol", 0.0))
        mode = str(self.params.get("mode", "isothermal")).strip().lower()
        P_out = (
            float(self.params["P_out"])
            if self.params.get("P_out") is not None
            else max(1000.0, s_in.P - float(self.params.get("dP", 0.0)))
        )
        T_iso = float(self.params["T_out"]) if self.params.get("T_out") is not None else s_in.T

        xi_max = 1.0e12
        for comp, nu in stoich.items():
            if nu < 0.0:
                xi_max = min(xi_max, max(0.0, float(s_in.molar_flows.get(comp, 0.0))) / (-nu))
        if xi_max >= 1.0e11:
            xi_max = 0.0

        def flows_at(xi: float) -> dict[str, float]:
            return {
                c: max(0.0, float(s_in.molar_flows.get(c, 0.0)) + stoich.get(c, 0.0) * xi)
                for c in thermo.system.components
            }

        def T_at(xi: float) -> float:
            if mode != "adiabatic":
                return T_iso
            fl = thermo.flash_PH(P_out, s_in.enthalpy - xi * dh_rxn, flows_at(xi), T_guess=s_in.T)
            return float(fl.T)

        if xi_max <= 1.0e-15:
            xi_sol = 0.0
        elif rtype == "cstr":
            def cstr_res(xi: float) -> float:
                T_val = T_at(xi)
                r_val = self._rate(flows_at(xi), T_val, P_out, s_in, orders, A_pre, Ea)
                return xi - r_val * vol

            f0 = cstr_res(0.0)
            fm = cstr_res(xi_max)
            if f0 * fm <= 0.0:
                xi_sol = float(brentq(cstr_res, 0.0, xi_max, xtol=1.0e-9, maxiter=80))
            else:
                xi_sol = xi_max if abs(fm) < abs(f0) else 0.0
        elif rtype == "pfr":
            def ode_rhs(_v: float, y: np.ndarray) -> np.ndarray:
                xi_c = max(0.0, min(xi_max, float(y[0])))
                if xi_c >= xi_max * (1.0 - 1.0e-12):
                    return np.array([0.0])
                T_val = T_at(xi_c)
                r_val = self._rate(flows_at(xi_c), T_val, P_out, s_in, orders, A_pre, Ea)
                return np.array([max(0.0, r_val)])

            sol = solve_ivp(ode_rhs, (0.0, vol), [0.0], method="RK45", rtol=1e-6, atol=1e-9)
            xi_sol = max(0.0, min(xi_max, float(sol.y[0, -1])))
        else:
            raise ValueError(f"Unsupported reactor_type '{rtype}'. Expected 'cstr' or 'pfr'.")

        out_flows = flows_at(xi_sol)
        q_rxn_w = xi_sol * dh_rxn
        if mode == "adiabatic":
            fl = thermo.flash_PH(P_out, s_in.enthalpy - q_rxn_w, out_flows, T_guess=s_in.T)
            out = MaterialStream(name=f"{self.name}_out", T=fl.T, P=fl.P, molar_flows=out_flows)
            thermo.apply_flash_to_stream(out, fl)
        else:
            out = MaterialStream(name=f"{self.name}_out", T=T_iso, P=P_out, molar_flows=out_flows)
            thermo.update_stream(out)

        duty_w = (out.enthalpy - s_in.enthalpy) + q_rxn_w
        self.results = {
            "reactor_type": rtype,
            "mode": mode,
            "volume_m3": float(vol),
            "extent_mol_s": float(xi_sol),
            "conversion": float(xi_sol / xi_max) if xi_max > 1.0e-15 else 0.0,
            "reaction_heat_W": float(q_rxn_w),
            "duty_W": float(duty_w),
            "T_out_C": float(K_to_C(out.T)),
            "P_out_bar": float(Pa_to_bar(out.P)),
        }
        return {"out": out}
