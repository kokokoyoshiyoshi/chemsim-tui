"""Non-electrolyte liquid activity-coefficient property packages: NRTL and UNIQUAC."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from chemsim.core.components import ChemicalSystem, Component, get_component
from chemsim.core.units import P_REF, R_GAS, T_REF
from chemsim.thermo.base import FlashResult, PropertyPackage, SpeciationResult
from chemsim.thermo.cubic_eos import _solve_rachford_rice
from chemsim.thermo.pure_props import (
    h_ig,
    h_liq_pure,
    henry_inert,
    liquid_density,
    psat,
)

# Default NRTL binary parameters: (comp_i, comp_j) -> (a_ij, b_ij [K], alpha_ij)
# tau_ij(T) = a_ij + b_ij / T
DEFAULT_NRTL_PARAMS: dict[tuple[str, str], tuple[float, float, float]] = {
    ("H2O", "CH3OH"): (0.0, 297.0, 0.30),
    ("CH3OH", "H2O"): (0.0, -56.0, 0.30),
    ("H2O", "MEA"): (0.0, -450.0, 0.30),
    ("MEA", "H2O"): (0.0, 120.0, 0.30),
    ("H2O", "C6H6"): (0.0, 1850.0, 0.20),
    ("C6H6", "H2O"): (0.0, 1450.0, 0.20),
    ("H2O", "C7H8"): (0.0, 2000.0, 0.20),
    ("C7H8", "H2O"): (0.0, 1600.0, 0.20),
    ("CH3OH", "C6H6"): (0.0, 620.0, 0.40),
    ("C6H6", "CH3OH"): (0.0, 480.0, 0.40),
}

# Default UNIQUAC structural parameters (r_i, q_i)
DEFAULT_UNIQUAC_RQ: dict[str, tuple[float, float]] = {
    "H2O": (0.9200, 1.400),
    "CH3OH": (1.4311, 1.432),
    "CO2": (1.2960, 1.261),
    "H2S": (1.1000, 1.150),
    "N2": (0.9340, 0.985),
    "O2": (0.8160, 0.900),
    "CH4": (1.1290, 1.124),
    "C2H6": (1.8022, 1.696),
    "C3H8": (2.4766, 2.236),
    "nC4H10": (3.1510, 2.776),
    "C6H6": (3.1878, 2.400),
    "C7H8": (3.9228, 2.968),
    "C8H10": (4.6578, 3.536),
    "MEA": (2.5735, 2.360),
    "DEA": (4.0600, 3.600),
    "MDEA": (4.7300, 4.140),
}

# Default UNIQUAC interaction energy parameters (comp_i, comp_j) -> u_ij_over_R [K]
# tau_ij(T) = exp(-u_ij_over_R / T)
DEFAULT_UNIQUAC_U: dict[tuple[str, str], float] = {
    ("H2O", "CH3OH"): 180.0,
    ("CH3OH", "H2O"): -75.0,
    ("H2O", "C6H6"): 950.0,
    ("C6H6", "H2O"): 1200.0,
    ("H2O", "C7H8"): 1050.0,
    ("C7H8", "H2O"): 1300.0,
    ("CH3OH", "C6H6"): -30.0,
    ("C6H6", "CH3OH"): 520.0,
}


class _ActivityCoefficientBase(PropertyPackage):
    """Shared modified-Raoult VLE, excess enthalpy, and TP/PH flash base for NRTL & UNIQUAC."""

    def __init__(self, system: ChemicalSystem) -> None:
        super().__init__(system)
        self._comp_objs: list[Component] = [get_component(c) for c in system.components]

    def activity_coefficients(self, T: float, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return liquid-phase activity coefficients gamma_i for active indices."""
        raise NotImplementedError

    def _molar_excess_enthalpy(self, T: float, x: np.ndarray, idx: np.ndarray) -> float:
        """Gibbs-Helmholtz excess enthalpy h^E = -R*T^2 * sum_i x_i * d(ln gamma_i)/dT [J/mol]."""
        if len(idx) <= 1:
            return 0.0
        dT = 0.25
        g_p = self.activity_coefficients(T + dT, x, idx)
        g_m = self.activity_coefficients(max(150.0, T - dT), x, idx)
        d_ln_g_dT = (np.log(np.maximum(g_p, 1.0e-30)) - np.log(np.maximum(g_m, 1.0e-30))) / (2.0 * dT)
        return float(-R_GAS * T * T * float(np.dot(x, d_ln_g_dT)))

    def _pure_effective_psat(self, comp: Component, T: float) -> float:
        """Return pure-component vapor pressure [Pa] for subcritical species, or Henry/Wilson for supercritical gases."""
        p_s = psat(comp, T)
        if p_s > 1.0:
            return float(p_s)
        # For subcritical condensable species without DIPPR/Antoine psat, use Wilson/Lee-Kesler vapor pressure
        if comp.Tc is not None and comp.Pc is not None and comp.omega is not None and T < comp.Tc:
            tr = max(0.2, T / comp.Tc)
            exp_arg = max(-40.0, min(40.0, 5.373 * (1.0 + comp.omega) * (1.0 - 1.0 / tr)))
            return float(comp.Pc * math.exp(exp_arg))
        if comp.henry_inert_params is not None:
            return float(henry_inert(comp, T))
        if comp.Tc is not None and comp.Pc is not None and comp.omega is not None:
            tr = max(0.2, T / comp.Tc)
            exp_arg = max(-40.0, min(40.0, 5.373 * (1.0 + comp.omega) * (1.0 - 1.0 / tr)))
            return float(comp.Pc * math.exp(exp_arg))
        return 1.0e9 if comp.volatile else 1.0e-6

    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return SpeciationResult(
                T=float(T),
                liquid_volume_L=0.0,
                liquid_density=1000.0,
                pH=7.0,
                ionic_strength=0.0,
                co2_loading=None,
                h2s_loading=None,
            )
        rho = liquid_density(T, n_liq)
        mass = sum(
            max(0.0, float(n_liq.get(c, 0.0))) * self._comp_objs[i].mw
            for i, c in enumerate(self.system.components)
        )
        vol_L = (mass / max(rho, 1.0)) * 1000.0
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array([float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float)
        x = n_arr / float(np.sum(n_arr))
        gammas = self.activity_coefficients(T, x, idx)
        act_map = {self.system.components[int(idx[k])]: float(gammas[k]) for k in range(len(idx))}
        return SpeciationResult(
            T=float(T),
            liquid_volume_L=float(vol_L),
            liquid_density=float(rho),
            pH=7.0,
            ionic_strength=0.0,
            co2_loading=None,
            h2s_loading=None,
            activity_coefficients=act_map,
        )

    def equilibrium_partial_pressures(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return {c: 0.0 for c in self.system.components}
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array([float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float)
        x = n_arr / l_tot
        gammas = self.activity_coefficients(T, x, idx)
        out = {c: 0.0 for c in self.system.components}
        for k, ci in enumerate(idx):
            comp = self._comp_objs[int(ci)]
            out[comp.name] = float(x[k] * gammas[k] * self._pure_effective_psat(comp, T))
        return out

    def liquid_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return 0.0
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array([float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float)
        x = n_arr / l_tot
        h_ideal = sum(float(n_arr[k]) * h_liq_pure(self._comp_objs[int(idx[k])], T) for k in range(len(idx)))
        h_exc = l_tot * self._molar_excess_enthalpy(T, x, idx)
        return float(h_ideal + h_exc)

    def vapor_enthalpy(self, T: float, n_vap: dict[str, float]) -> float:
        return float(
            sum(
                max(0.0, float(n_vap.get(c, 0.0))) * h_ig(self._comp_objs[i], T)
                for i, c in enumerate(self.system.components)
            )
        )

    def flash_TP(self, T: float, P: float, n_tot: dict[str, float]) -> FlashResult:
        T_s = max(150.0, min(1200.0, float(T)))
        P_s = max(100.0, float(P))
        comps = self.system.components
        active_idx = np.array(
            [i for i, c in enumerate(comps) if float(n_tot.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        if len(active_idx) == 0:
            zero = {c: 0.0 for c in comps}
            return FlashResult(
                T=T_s,
                P=P_s,
                vapor_fraction=0.0,
                vapor_flows=dict(zero),
                liquid_flows=dict(zero),
                enthalpy=0.0,
                liquid_enthalpy=0.0,
                vapor_enthalpy=0.0,
                speciation=self.speciate(T_s, zero),
                k_values={c: 1.0 for c in comps},
                converged=True,
                iterations=0,
            )

        n_act = np.array([float(n_tot.get(comps[i], 0.0)) for i in active_idx], dtype=float)
        F_tot = float(np.sum(n_act))
        z = n_act / F_tot
        psat_vec = np.array(
            [self._pure_effective_psat(self._comp_objs[int(ci)], T_s) for ci in active_idx],
            dtype=float,
        )

        # Initialize K with liquid activity at overall composition z
        gamma_z = self.activity_coefficients(T_s, z, active_idx)
        k_vals = np.clip(gamma_z * psat_vec / P_s, 1.0e-12, 1.0e12)

        v_frac = _solve_rachford_rice(z, k_vals)
        converged = True
        iters = 0
        x_eq = z.copy()
        y_eq = z.copy()

        if 1.0e-12 < v_frac < 1.0 - 1.0e-12:
            converged = False
            for it in range(1, 100):
                iters = it
                v_frac = _solve_rachford_rice(z, k_vals)
                if v_frac <= 1.0e-12 or v_frac >= 1.0 - 1.0e-12:
                    converged = True
                    break
                denom = 1.0 + v_frac * (k_vals - 1.0)
                x_eq = np.maximum(z / denom, 1.0e-30)
                x_eq /= float(np.sum(x_eq))
                gamma_x = self.activity_coefficients(T_s, x_eq, active_idx)
                k_new = np.clip(gamma_x * psat_vec / P_s, 1.0e-12, 1.0e12)
                err = float(np.max(np.abs(np.log(k_new / k_vals))))
                k_vals = 0.5 * k_vals + 0.5 * k_new if err > 1.0 else k_new
                if err < 1.0e-8:
                    converged = True
                    break
            v_frac = _solve_rachford_rice(z, k_vals)
            denom = 1.0 + v_frac * (k_vals - 1.0)
            x_eq = np.maximum(z / denom, 1.0e-30)
            x_eq /= float(np.sum(x_eq))
            y_eq = np.maximum(k_vals * x_eq, 1.0e-30)
            y_eq /= float(np.sum(y_eq))

        vap_flows = {c: 0.0 for c in comps}
        liq_flows = {c: 0.0 for c in comps}
        k_map = {c: 1.0 for c in comps}
        for k_i, ci in enumerate(active_idx):
            cname = comps[int(ci)]
            k_map[cname] = float(k_vals[k_i])
            if v_frac <= 1.0e-12:
                liq_flows[cname] = float(n_act[k_i])
            elif v_frac >= 1.0 - 1.0e-12:
                vap_flows[cname] = float(n_act[k_i])
            else:
                vap_flows[cname] = float(F_tot * v_frac * y_eq[k_i])
                liq_flows[cname] = float(F_tot * (1.0 - v_frac) * x_eq[k_i])

        v_frac_clean = 0.0 if v_frac <= 1.0e-12 else (1.0 if v_frac >= 1.0 - 1.0e-12 else float(v_frac))
        spec = self.speciate(T_s, liq_flows)
        h_l = self.liquid_enthalpy(T_s, liq_flows, spec=spec)
        h_v = self.vapor_enthalpy(T_s, vap_flows)

        return FlashResult(
            T=T_s,
            P=P_s,
            vapor_fraction=v_frac_clean,
            vapor_flows=vap_flows,
            liquid_flows=liq_flows,
            enthalpy=float(h_l + h_v),
            liquid_enthalpy=float(h_l),
            vapor_enthalpy=float(h_v),
            speciation=spec,
            k_values=k_map,
            converged=converged,
            iterations=iters,
        )

    def flash_PH(
        self,
        P: float,
        H_target: float,
        n_tot: dict[str, float],
        T_guess: float | None = None,
    ) -> FlashResult:
        F_tot = sum(max(0.0, float(n_tot.get(c, 0.0))) for c in self.system.components)
        if F_tot <= 1.0e-18:
            return self.flash_TP(T_guess or T_REF, P, n_tot)

        T0 = max(180.0, min(900.0, float(T_guess))) if T_guess is not None else 320.0
        T_min, T_max = 170.0, 1100.0

        def residual(T_val: float) -> float:
            return self.flash_TP(T_val, P, n_tot).enthalpy - H_target

        f0 = residual(T0)
        if abs(f0) <= max(1.0e-6, 1.0e-9 * abs(H_target)):
            return self.flash_TP(T0, P, n_tot)

        step = 15.0
        if f0 > 0.0:
            t_hi, f_hi = T0, f0
            t_lo = max(T_min, T0 - step)
            f_lo = residual(t_lo)
            while f_lo > 0.0 and t_lo > T_min:
                t_hi, f_hi = t_lo, f_lo
                step *= 2.0
                t_lo = max(T_min, t_lo - step)
                f_lo = residual(t_lo)
        else:
            t_lo, f_lo = T0, f0
            t_hi = min(T_max, T0 + step)
            f_hi = residual(t_hi)
            while f_hi < 0.0 and t_hi < T_max:
                t_lo, f_lo = t_hi, f_hi
                step *= 2.0
                t_hi = min(T_max, t_hi + step)
                f_hi = residual(t_hi)

        if f_lo * f_hi <= 0.0:
            T_sol = float(brentq(residual, t_lo, t_hi, xtol=1.0e-6, rtol=1.0e-8, maxiter=80))
            return self.flash_TP(T_sol, P, n_tot)
        T_sol = t_lo if abs(f_lo) < abs(f_hi) else t_hi
        res = self.flash_TP(T_sol, P, n_tot)
        res.converged = False
        return res


class NRTLPackage(_ActivityCoefficientBase):
    """Non-Random Two-Liquid (Renon & Prausnitz, 1968) activity-coefficient package."""

    package_name: str = "nrtl"

    def __init__(
        self,
        system: ChemicalSystem,
        nrtl_overrides: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    ) -> None:
        super().__init__(system)
        n = len(self._comp_objs)
        self._a = np.zeros((n, n), dtype=float)
        self._b = np.zeros((n, n), dtype=float)
        self._alpha = np.full((n, n), 0.30, dtype=float)
        np.fill_diagonal(self._alpha, 0.0)

        merged = dict(DEFAULT_NRTL_PARAMS)
        if nrtl_overrides:
            merged.update(nrtl_overrides)
        for i, ci in enumerate(system.components):
            for j, cj in enumerate(system.components):
                if i == j:
                    continue
                if (ci, cj) in merged:
                    a_ij, b_ij, al_ij = merged[(ci, cj)]
                    self._a[i, j] = float(a_ij)
                    self._b[i, j] = float(b_ij)
                    self._alpha[i, j] = float(al_ij)

    def activity_coefficients(self, T: float, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        T_s = max(150.0, float(T))
        tau = self._a[np.ix_(idx, idx)] + self._b[np.ix_(idx, idx)] / T_s
        alpha = self._alpha[np.ix_(idx, idx)]
        G = np.exp(-alpha * tau)

        # Standard NRTL equations:
        # ln gamma_i = (sum_j tau_ji G_ji x_j)/(sum_k G_ki x_k)
        #            + sum_j (x_j G_ij / sum_k G_kj x_k) * (tau_ij - (sum_m x_m tau_mj G_mj)/(sum_k G_kj x_k))
        S1 = G.T @ x  # S1[i] = sum_k G_ki x_k
        S2 = (tau * G).T @ x  # S2[i] = sum_j tau_ji G_ji x_j
        ratio = S2 / np.maximum(S1, 1.0e-30)
        # term2[i] = sum_j (x_j * G[i,j] / S1[j]) * (tau[i,j] - ratio[j])
        weighted = (x / np.maximum(S1, 1.0e-30))[None, :] * G * (tau - ratio[None, :])
        ln_gamma = ratio + np.sum(weighted, axis=1)
        return np.exp(np.clip(ln_gamma, -20.0, 20.0))


class UNIQUACPackage(_ActivityCoefficientBase):
    """UNIQUAC (Abrams & Prausnitz, 1975) activity-coefficient package."""

    package_name: str = "uniquac"
    z_coord: float = 10.0

    def __init__(
        self,
        system: ChemicalSystem,
        u_overrides: dict[tuple[str, str], float] | None = None,
        rq_overrides: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(system)
        n = len(self._comp_objs)
        r = np.zeros(n, dtype=float)
        q = np.zeros(n, dtype=float)
        for i, comp in enumerate(self._comp_objs):
            if rq_overrides and comp.name in rq_overrides:
                r[i], q[i] = rq_overrides[comp.name]
            elif comp.name in DEFAULT_UNIQUAC_RQ:
                r[i], q[i] = DEFAULT_UNIQUAC_RQ[comp.name]
            else:
                # Approximate van der Waals r, q from molecular weight
                mw_g = max(10.0, comp.mw * 1.0e3)
                r[i] = max(0.8, 0.055 * mw_g)
                q[i] = max(0.8, 0.048 * mw_g)
        self._r = r
        self._q = q
        self._l = 0.5 * self.z_coord * (r - q) - (r - 1.0)

        u_mat = np.zeros((n, n), dtype=float)
        merged = dict(DEFAULT_UNIQUAC_U)
        if u_overrides:
            merged.update(u_overrides)
        for i, ci in enumerate(system.components):
            for j, cj in enumerate(system.components):
                if i != j and (ci, cj) in merged:
                    u_mat[i, j] = float(merged[(ci, cj)])
        self._u_over_R = u_mat

    def activity_coefficients(self, T: float, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        T_s = max(150.0, float(T))
        r = self._r[idx]
        q = self._q[idx]
        l_vec = self._l[idx]
        tau = np.exp(-self._u_over_R[np.ix_(idx, idx)] / T_s)

        r_bar = max(float(np.dot(x, r)), 1.0e-12)
        q_bar = max(float(np.dot(x, q)), 1.0e-12)
        phi = x * r / r_bar
        theta = x * q / q_bar
        phi_over_x = r / r_bar
        theta_over_phi = (q / q_bar) / np.maximum(phi_over_x, 1.0e-15)

        ln_gamma_c = (
            np.log(np.maximum(phi_over_x, 1.0e-30))
            + 0.5 * self.z_coord * q * np.log(np.maximum(theta_over_phi, 1.0e-30))
            + l_vec
            - phi_over_x * float(np.dot(x, l_vec))
        )

        S = tau.T @ theta  # S[i] = sum_j theta_j tau_ji
        term2 = tau @ (theta / np.maximum(S, 1.0e-30))  # sum_j theta_j tau_ij / S_j
        ln_gamma_r = q * (1.0 - np.log(np.maximum(S, 1.0e-30)) - term2)
        return np.exp(np.clip(ln_gamma_c + ln_gamma_r, -20.0, 20.0))
