"""Generalized Kent-Eisenberg electrolyte thermodynamic property package."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from chemsim.core.components import (
    COMPONENT_DATABANK,
    AmineSpec,
    ChemicalSystem,
    get_component,
    resolve_electrolyte_cation,
)
from chemsim.core.units import T_REF
from chemsim.thermo._numba_kernels import (
    HAS_NUMBA,
    flash_tp_kent_numba,
    ke_stage_thermo_numba,
    solve_charge_balance_multi_numba,
    solve_charge_balance_numba,
    solve_rachford_rice_numba,
)
from chemsim.thermo.base import FlashResult, PropertyPackage, SpeciationResult
from chemsim.thermo.chemistry import (
    AcidGasEquilibrium,
    AqueousEquilibria,
    EquilibriumCorrelation,
    get_equilibria,
)
from chemsim.thermo.pure_props import (
    h_ig,
    h_liq_pure,
    henry_inert,
    liquid_density,
    psat,
    pure_liquid_density,
    pure_liquid_molar_volume,
)


def _eval_amine_K(coeffs: tuple[float, float, float, float], T: float) -> float:
    """Evaluate amine equilibrium constant K = exp(A + B/T + C*ln(T) + D*T)."""
    A, B, C, D = coeffs
    return EquilibriumCorrelation(A=A, B=B, C=C, D=D, scale_factor=1.0).eval(T)


class KentEisenbergPackage(PropertyPackage):
    """Generalized Kent-Eisenberg aqueous electrolyte VLE & enthalpy package.

    Supports single/mixed amines, simultaneous acid gas absorption (CO2 + H2S),
    and strong-electrolyte alkaline solvents using injected ``AqueousEquilibria``.
    """

    package_name: str = "kent_eisenberg"

    def __init__(
        self,
        system: ChemicalSystem,
        equilibria: AqueousEquilibria | None = None,
    ) -> None:
        super().__init__(system)
        self.equilibria: AqueousEquilibria = (
            equilibria if equilibria is not None else get_equilibria(system.equilibria_id)
        )
        self._amine_map: dict[str, AmineSpec] = {
            a.component_name: a for a in system.amines
        }
        eq_ag_map = self.equilibria.get_acid_gas_map()
        comp_set = set(system.components)
        self._generic_acid_gases: list[AcidGasEquilibrium] = [
            eq_ag_map[c]
            for c in system.acid_gases
            if c != "CO2" and c in eq_ag_map and c in comp_set
        ]
        self._generic_acid_map: dict[str, AcidGasEquilibrium] = {
            ag.component_name: ag for ag in self._generic_acid_gases
        }
        self._nb_static: tuple[Any, ...] | None = None
        self._nb_t_cache: dict[float, tuple[Any, ...]] = {}
        if HAS_NUMBA and type(self) is KentEisenbergPackage:
            self._init_numba_static()

    def _is_physical_inert(self, c_name: str, comp: Any) -> bool:
        """Return True if component is treated via physical Henry's law (non-dissociating)."""
        if comp.role == "inert":
            return True
        if comp.role == "acid_gas" and c_name != "CO2" and c_name not in self._generic_acid_map:
            return True
        return False

    def _init_numba_static(self) -> None:
        """Precompute component, acid-gas, and amine index/property arrays for LLVM kernels."""
        comps = self.system.components
        C = len(comps)
        comp_objs = [get_component(c) for c in comps]
        role_code = np.empty(C, dtype=np.int64)
        volatile = np.empty(C, dtype=np.int64)
        mw = np.empty(C, dtype=np.float64)
        cat_charge = np.zeros(C, dtype=np.float64)
        app_co2_stoich = np.zeros(C, dtype=np.float64)
        el_cation_mult = np.zeros(C, dtype=np.float64)
        idx_h2o = -1
        idx_co2 = -1
        strong_set = set(self.system.strong_electrolytes)

        for i, (c_name, comp) in enumerate(zip(comps, comp_objs)):
            volatile[i] = 1 if comp.volatile else 0
            mw[i] = float(comp.mw)
            if c_name == "H2O":
                role_code[i] = 0
                idx_h2o = i
            elif c_name == "CO2":
                role_code[i] = 1
                idx_co2 = i
            elif c_name in self._generic_acid_map:
                role_code[i] = 2
            elif comp.role == "amine":
                role_code[i] = 3
            elif self._is_physical_inert(c_name, comp):
                role_code[i] = 4
            elif comp.role == "strong_electrolyte" or c_name in strong_set:
                role_code[i] = 5
                cat_charge[i] = float(comp.cation_charge)
                app_co2_stoich[i] = float(comp.apparent_co2_stoich)
                _, cat_stoich, _ = resolve_electrolyte_cation(comp)
                el_cation_mult[i] = float(cat_stoich)
            else:
                role_code[i] = 6

        comp_idx_map = {c: i for i, c in enumerate(comps)}
        G = len(self._generic_acid_gases)
        ag_comp_idx = np.empty(G, dtype=np.int64)
        ag_dh_phys = np.empty(G, dtype=np.float64)
        ag_dh_1 = np.empty(G, dtype=np.float64)
        ag_dh_2 = np.empty(G, dtype=np.float64)
        ag_cp_aq = np.empty(G, dtype=np.float64)
        for g_i, ag in enumerate(self._generic_acid_gases):
            ag_comp_idx[g_i] = comp_idx_map[ag.component_name]
            ag_dh_phys[g_i] = float(ag.dh_phys)
            ag_dh_1[g_i] = float(ag.dh_1)
            ag_dh_2[g_i] = float(ag.dh_2)
            ag_cp_aq[g_i] = float(ag.cp_aq)

        amines = self.system.amines
        A = len(amines)
        am_comp_idx = np.empty(A, dtype=np.int64)
        am_forms_carb = np.empty(A, dtype=np.int64)
        am_dh_bicarb = np.empty(A, dtype=np.float64)
        am_dh_carb = np.empty(A, dtype=np.float64)
        am_dh_dicarb = np.empty(A, dtype=np.float64)
        for a_i, amine in enumerate(amines):
            am_comp_idx[a_i] = comp_idx_map[amine.component_name]
            am_forms_carb[a_i] = (
                1 if (amine.forms_carbamate and amine.carbamate_lnK_coeffs is not None) else 0
            )
            am_dh_bicarb[a_i] = float(amine.dh_abs_bicarbonate)
            am_dh_carb[a_i] = float(amine.dh_abs_carbamate)
            am_dh_dicarb[a_i] = float(
                amine.dh_abs_dicarbamate
                if amine.dh_abs_dicarbamate is not None
                else amine.dh_abs_carbamate
            )

        t_params = (self.system.enrtl_params or {}).get("transport_params") or {}
        if t_params.get("rho_model") == "loaded_poly" and "rho_ref_kg_m3" in t_params:
            rho_mode = 1
        elif "rho_loading_coeff" in t_params or "rho_loading_coeff2" in t_params:
            rho_mode = 2
        else:
            rho_mode = 0

        self._nb_static = (
            comp_objs,
            role_code,
            volatile,
            mw,
            cat_charge,
            app_co2_stoich,
            el_cation_mult,
            idx_h2o,
            idx_co2,
            ag_comp_idx,
            ag_dh_phys,
            ag_dh_1,
            ag_dh_2,
            ag_cp_aq,
            rho_mode,
            t_params,
            am_comp_idx,
            am_forms_carb,
            am_dh_bicarb,
            am_dh_carb,
            am_dh_dicarb,
        )

    def _get_numba_t_pack(self, T_safe: float) -> tuple[Any, ...]:
        """Return cached temperature-dependent arrays/scalars for LLVM kernels at T_safe."""
        cached = self._nb_t_cache.get(T_safe)
        if cached is not None:
            return cached

        assert self._nb_static is not None
        (
            comp_objs,
            role_code,
            volatile,
            _mw,
            _cat_charge,
            _app_co2_stoich,
            _el_cation_mult,
            _idx_h2o,
            _idx_co2,
            _ag_comp_idx,
            _ag_dh_phys,
            _ag_dh_1,
            _ag_dh_2,
            _ag_cp_aq,
            rho_mode,
            t_params,
            _am_comp_idx,
            _am_forms_carb,
            _am_dh_bicarb,
            _am_dh_carb,
            _am_dh_dicarb,
        ) = self._nb_static

        C = len(comp_objs)
        v_mol_liq = np.empty(C, dtype=np.float64)
        psat_arr = np.zeros(C, dtype=np.float64)
        henry_arr = np.zeros(C, dtype=np.float64)
        h_liq_pure_arr = np.zeros(C, dtype=np.float64)
        h_ig_arr = np.empty(C, dtype=np.float64)

        for i, comp in enumerate(comp_objs):
            v_mol_liq[i] = float(pure_liquid_molar_volume(comp, T_safe))
            h_ig_arr[i] = float(h_ig(comp, T_safe))
            rc = int(role_code[i])
            if rc == 4:
                henry_arr[i] = float(henry_inert(comp, T_safe))
                h_liq_pure_arr[i] = h_ig_arr[i]
            elif volatile[i] != 0:
                psat_arr[i] = float(psat(comp, T_safe))
            if rc == 0 or rc == 3 or rc == 5:
                h_liq_pure_arr[i] = float(h_liq_pure(comp, T_safe))

        rho_params = np.zeros(7, dtype=np.float64)
        if rho_mode == 1:
            rho_params[0] = float(t_params["rho_ref_kg_m3"])
            rho_params[1] = float(t_params.get("rho_dT", -0.65))
            rho_params[2] = float(t_params.get("rho_dT2", 0.0))
            rho_params[3] = float(t_params.get("rho_dalpha", 0.0))
            rho_params[4] = float(t_params.get("rho_dalpha2", 0.0))
            rho_params[5] = float(t_params.get("rho_dT_dalpha", 0.0))
            rho_params[6] = T_safe - T_REF
        else:
            rho_params[0] = (
                float(pure_liquid_density("H2O", T_safe))
                if "H2O" in COMPONENT_DATABANK
                else 1000.0
            )
            if rho_mode == 2:
                rho_params[1] = float(t_params.get("rho_loading_coeff", 0.0))
                rho_params[2] = float(t_params.get("rho_loading_coeff2", 0.0))

        amines = self.system.amines
        A = len(amines)
        am_kp = np.empty(A, dtype=np.float64)
        am_kp2 = np.empty(A, dtype=np.float64)
        am_kc = np.empty(A, dtype=np.float64)
        am_kpz = np.empty(A, dtype=np.float64)
        am_kc2 = np.empty(A, dtype=np.float64)
        for a_i, amine in enumerate(amines):
            am_kp[a_i] = float(_eval_amine_K(amine.protonation_lnK_coeffs, T_safe))
            am_kp2[a_i] = (
                float(_eval_amine_K(amine.protonation2_lnK_coeffs, T_safe))
                if amine.protonation2_lnK_coeffs is not None
                else -1.0
            )
            am_kc[a_i] = (
                float(_eval_amine_K(amine.carbamate_lnK_coeffs, T_safe))
                if (amine.forms_carbamate and amine.carbamate_lnK_coeffs is not None)
                else -1.0
            )
            am_kpz[a_i] = (
                float(_eval_amine_K(amine.zwitterion_lnK_coeffs, T_safe))
                if (amine.forms_carbamate and amine.zwitterion_lnK_coeffs is not None)
                else -1.0
            )
            am_kc2[a_i] = (
                float(_eval_amine_K(amine.dicarbamate_lnK_coeffs, T_safe))
                if (amine.forms_carbamate and amine.dicarbamate_lnK_coeffs is not None)
                else -1.0
            )

        G = len(self._generic_acid_gases)
        ag_ka1 = np.empty(G, dtype=np.float64)
        ag_ka2 = np.empty(G, dtype=np.float64)
        ag_H = np.empty(G, dtype=np.float64)
        for g_i, ag in enumerate(self._generic_acid_gases):
            ag_ka1[g_i] = float(ag.K_a1.eval(T_safe))
            ag_ka2[g_i] = float(ag.K_a2.eval(T_safe)) if ag.K_a2 is not None else 0.0
            ag_H[g_i] = float(ag.H.eval(T_safe))

        eq = self.equilibria
        pack = (
            v_mol_liq,
            psat_arr,
            henry_arr,
            h_liq_pure_arr,
            h_ig_arr,
            rho_params,
            am_kp,
            am_kp2,
            am_kc,
            am_kpz,
            am_kc2,
            float(eq.K_w.eval(T_safe)),
            float(eq.K_CO2_1.eval(T_safe)),
            float(eq.K_CO2_2.eval(T_safe)),
            float(eq.H_CO2.eval(T_safe)),
            ag_ka1,
            ag_ka2,
            ag_H,
            float(T_safe - T_REF),
        )
        if len(self._nb_t_cache) >= 128:
            self._nb_t_cache.clear()
        self._nb_t_cache[T_safe] = pack
        return pack

    def eval_stage_thermo_arrays(
        self,
        T: float,
        l_arr: np.ndarray,
        v_arr: np.ndarray,
        log_h_guess: float | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        """Fast array-based (peq_arr, h_l, h_v, log_h_root) evaluation via Numba."""
        T_safe = max(250.0, min(float(T), 550.0))
        assert self._nb_static is not None
        (
            _comp_objs,
            role_code,
            volatile,
            mw,
            cat_charge,
            app_co2_stoich,
            el_cation_mult,
            idx_h2o,
            idx_co2,
            ag_comp_idx,
            ag_dh_phys,
            ag_dh_1,
            ag_dh_2,
            ag_cp_aq,
            rho_mode,
            _t_params,
            am_comp_idx,
            am_forms_carb,
            am_dh_bicarb,
            am_dh_carb,
            am_dh_dicarb,
        ) = self._nb_static
        (
            v_mol_liq,
            psat_arr,
            henry_arr,
            h_liq_pure_arr,
            h_ig_arr,
            rho_params,
            am_kp,
            am_kp2,
            am_kc,
            am_kpz,
            am_kc2,
            Kw,
            K1,
            K2,
            H_CO2,
            ag_ka1,
            ag_ka2,
            ag_H,
            dT_ref,
        ) = self._get_numba_t_pack(T_safe)
        eq = self.equilibria
        peq, h_l, h_v, log_h_root = ke_stage_thermo_numba(
            np.ascontiguousarray(l_arr, dtype=np.float64),
            np.ascontiguousarray(v_arr, dtype=np.float64),
            role_code,
            volatile,
            mw,
            v_mol_liq,
            psat_arr,
            henry_arr,
            h_liq_pure_arr,
            h_ig_arr,
            cat_charge,
            app_co2_stoich,
            el_cation_mult,
            idx_h2o,
            idx_co2,
            ag_comp_idx,
            rho_mode,
            rho_params,
            am_comp_idx,
            am_forms_carb,
            am_kp,
            am_kp2,
            am_kc,
            am_kpz,
            am_kc2,
            am_dh_bicarb,
            am_dh_carb,
            am_dh_dicarb,
            Kw,
            K1,
            K2,
            H_CO2,
            ag_ka1,
            ag_ka2,
            ag_H,
            float(eq.dh_default_bicarb),
            float(eq.dh_phys_co2),
            float(eq.dh_co3),
            float(eq.cp_co2_aq),
            ag_dh_phys,
            ag_dh_1,
            ag_dh_2,
            ag_cp_aq,
            dT_ref,
            log_h_guess is not None,
            float(log_h_guess) if log_h_guess is not None else -7.0,
        )
        return peq, float(h_l), float(h_v), float(log_h_root)

    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        """Compute true aqueous speciation [mol/L] by solving charge neutrality."""
        return self._solve_speciation_equilibrium(T, n_liq)

    def _solve_speciation_equilibrium(
        self,
        T: float,
        n_liq: dict[str, float],
        activity_factors: dict[str, Any] | None = None,
        activity_coefficients: dict[str, float] | None = None,
        use_enrtl_true_K: bool = False,
        log_h_guess: float | None = None,
    ) -> SpeciationResult:
        """Core charge-neutrality speciation solver shared by Kent-Eisenberg and e-NRTL."""
        T_safe = max(250.0, min(T, 550.0))
        n_am_app = sum(max(0.0, n_liq.get(a.component_name, 0.0)) for a in self.system.amines)
        alpha_app = (max(0.0, n_liq.get("CO2", 0.0)) / n_am_app) if n_am_app > 1.0e-18 else 0.0
        t_params = (self.system.enrtl_params or {}).get("transport_params")
        rho = liquid_density(
            T_safe, n_liq, co2_loading=alpha_app, density_corr_params=t_params
        )
        mass_kg = 0.0
        for comp_name in self.system.components:
            n_i = max(0.0, n_liq.get(comp_name, 0.0))
            if n_i > 0.0:
                mass_kg += n_i * get_component(comp_name).mw

        n_h2o = max(0.0, n_liq.get("H2O", 0.0))
        if mass_kg <= 1.0e-18 or n_h2o <= 1.0e-18:
            return SpeciationResult(
                T=T_safe,
                liquid_volume_L=0.0,
                liquid_density=rho,
                pH=7.0,
                ionic_strength=0.0,
                co2_loading=None,
                h2s_loading=None,
                concentrations={},
                true_mole_fractions={},
                activity_coefficients=dict(activity_coefficients or {}),
            )

        V_L = 1000.0 * mass_kg / max(rho, 100.0)
        C_app: dict[str, float] = {
            c: max(0.0, n_liq.get(c, 0.0)) / V_L for c in self.system.components
        }

        # Strong electrolytes contribute fixed positive cations and apparent CO2 (e.g. K2CO3)
        C_cation_pos = 0.0
        C_co2_electrolyte = 0.0
        for el_name in self.system.strong_electrolytes:
            c_el = C_app.get(el_name, 0.0)
            if c_el > 0.0:
                comp = get_component(el_name)
                C_cation_pos += comp.cation_charge * c_el
                C_co2_electrolyte += comp.apparent_co2_stoich * c_el

        C_co2_tot = C_app.get("CO2", 0.0) + C_co2_electrolyte

        af = activity_factors or {}
        ag_k1_factors: dict[str, float] = af.get("ag_k1", {})
        ag_k2_factors: dict[str, float] = af.get("ag_k2", {})
        kp_factors: dict[str, float] = af.get("kp", {})
        kp2_factors: dict[str, float] = af.get("kp2", {})
        kc_factors: dict[str, float] = af.get("kc", {})
        kpz_factors: dict[str, float] = af.get("kpz", {})
        kc2_factors: dict[str, float] = af.get("kc2", {})

        # Generic non-CO2 dissociating acid gases: (spec, C_tot, ka1_eff, ka2_eff)
        ag_entries: list[tuple[AcidGasEquilibrium, float, float, float]] = []
        for ag in self._generic_acid_gases:
            c_tot_ag = C_app.get(ag.component_name, 0.0)
            f1_default = float(af.get("Kh1", 1.0)) if ag.component_name == "H2S" else 1.0
            f2_default = float(af.get("Kh2", 1.0)) if ag.component_name == "H2S" else 1.0
            ka1_eff = ag.K_a1.eval(T_safe) * float(ag_k1_factors.get(ag.component_name, f1_default))
            ka2_eff = (
                ag.K_a2.eval(T_safe) * float(ag_k2_factors.get(ag.component_name, f2_default))
                if ag.K_a2 is not None
                else 0.0
            )
            ag_entries.append((ag, c_tot_ag, ka1_eff, ka2_eff))

        # Tuple: (amine, m_j, kp, kp2, kc, kpz, kc2)
        active_amines: list[
            tuple[AmineSpec, float, float, float | None, float | None, float | None, float | None]
        ] = []
        C_amine_tot = 0.0
        for amine in self.system.amines:
            m_j = C_app.get(amine.component_name, 0.0)
            C_amine_tot += m_j
            if m_j > 1.0e-15:
                am = amine.component_name
                kp_coeffs = (
                    amine.enrtl_true_K_coeffs.get("protonation", amine.protonation_lnK_coeffs)
                    if use_enrtl_true_K
                    else amine.protonation_lnK_coeffs
                )
                kp = _eval_amine_K(kp_coeffs, T_safe) * float(kp_factors.get(am, 1.0))

                kp2_coeffs = (
                    amine.enrtl_true_K_coeffs.get("protonation2", amine.protonation2_lnK_coeffs)
                    if use_enrtl_true_K
                    else amine.protonation2_lnK_coeffs
                )
                kp2 = (
                    _eval_amine_K(kp2_coeffs, T_safe) * float(kp2_factors.get(am, 1.0))
                    if kp2_coeffs is not None
                    else None
                )

                kc_coeffs = (
                    amine.enrtl_true_K_coeffs.get("carbamate", amine.carbamate_lnK_coeffs)
                    if use_enrtl_true_K
                    else amine.carbamate_lnK_coeffs
                )
                kc = (
                    _eval_amine_K(kc_coeffs, T_safe) * float(kc_factors.get(am, 1.0))
                    if amine.forms_carbamate and kc_coeffs is not None
                    else None
                )

                kpz_coeffs = (
                    amine.enrtl_true_K_coeffs.get("zwitterion", amine.zwitterion_lnK_coeffs)
                    if use_enrtl_true_K
                    else amine.zwitterion_lnK_coeffs
                )
                kpz = (
                    _eval_amine_K(kpz_coeffs, T_safe) * float(kpz_factors.get(am, 1.0))
                    if kc is not None and kpz_coeffs is not None
                    else None
                )

                kc2_coeffs = (
                    amine.enrtl_true_K_coeffs.get("dicarbamate", amine.dicarbamate_lnK_coeffs)
                    if use_enrtl_true_K
                    else amine.dicarbamate_lnK_coeffs
                )
                kc2 = (
                    _eval_amine_K(kc2_coeffs, T_safe) * float(kc2_factors.get(am, 1.0))
                    if kc is not None and kc2_coeffs is not None
                    else None
                )

                active_amines.append((amine, m_j, kp, kp2, kc, kpz, kc2))

        carb_amines = [a for a in active_amines if a[0].forms_carbamate and a[4] is not None]
        non_carb_amines = [
            a for a in active_amines if not (a[0].forms_carbamate and a[4] is not None)
        ]
        has_diamine = any(
            (a[3] is not None or a[5] is not None or a[6] is not None) for a in active_amines
        )

        Kw = self.equilibria.K_w.eval(T_safe) * float(af.get("Kw", 1.0))
        K1 = self.equilibria.K_CO2_1.eval(T_safe) * float(af.get("K1", 1.0))
        K2 = self.equilibria.K_CO2_2.eval(T_safe) * float(af.get("K2", 1.0))

        def eval_at_logH(log_h: float) -> tuple[float, dict[str, float]]:
            h = 10.0**log_h
            inv_h = 1.0 / h
            inv_h2 = inv_h * inv_h
            oh = Kw * inv_h
            b1 = K1 * inv_h
            b2 = (K1 * K2) * inv_h2
            a_c = 1.0 + b1 + b2

            conc: dict[str, float] = {
                "H+": h,
                "OH-": oh,
            }
            ag_neg_charge = 0.0
            for ag, c_tot_ag, k1_eff, k2_eff in ag_entries:
                if c_tot_ag > 0.0:
                    k1_h = k1_eff * inv_h
                    k12_h2 = (k1_eff * k2_eff) * inv_h2
                    ag_aq = c_tot_ag / (1.0 + k1_h + k12_h2)
                    a1 = ag_aq * k1_h
                    a2 = ag_aq * k12_h2
                else:
                    ag_aq = a1 = a2 = 0.0
                conc[ag.component_name] = ag_aq
                conc[ag.anion1_name] = a1
                if ag.anion2_name is not None:
                    conc[ag.anion2_name] = a2
                ag_neg_charge += a1 + 2.0 * a2

            # Preserve legacy H2S keys for backwards compatibility with callers/tests
            conc.setdefault("H2S", 0.0)
            conc.setdefault("HS-", 0.0)
            conc.setdefault("S2-", 0.0)

            # Non-carbamate amines (e.g., MDEA, AMP, or non-carbamate diamines)
            for amine, m_j, kp, kp2, _, _, _ in non_carb_amines:
                r_p1 = h / kp
                r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                b_free = m_j / (1.0 + r_p1 + r_p2)
                conc[amine.component_name] = b_free
                conc[f"{amine.component_name}H+"] = b_free * r_p1
                if kp2 is not None:
                    conc[f"{amine.component_name}H2^2+"] = b_free * r_p2

            # CO2 & carbamate amines
            if C_co2_tot <= 0.0:
                co2_aq = hco3 = co3 = 0.0
                for amine, m_j, kp, kp2, _, kpz, kc2 in carb_amines:
                    r_p1 = h / kp
                    r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                    b_free = m_j / (1.0 + r_p1 + r_p2)
                    conc[amine.component_name] = b_free
                    conc[f"{amine.component_name}H+"] = b_free * r_p1
                    if kp2 is not None:
                        conc[f"{amine.component_name}H2^2+"] = b_free * r_p2
                    conc[f"{amine.component_name}COO-"] = 0.0
                    if kpz is not None:
                        conc[f"H+{amine.component_name}COO-"] = 0.0
                    if kc2 is not None:
                        conc[f"{amine.component_name}(COO-)2"] = 0.0
            elif len(carb_amines) == 0:
                co2_aq = C_co2_tot / a_c
                hco3 = co2_aq * b1
                co3 = co2_aq * b2
            elif len(carb_amines) == 1 and not has_diamine:
                amine, m_j, kp, _, kc, _, _ = carb_amines[0]
                assert kc is not None
                a_r = 1.0 + h / kp
                b_coef = b1 / kc
                qa = a_r * b_coef
                qb = a_r * a_c + b_coef * (C_co2_tot - m_j)
                qc = -m_j * a_c
                if qa <= 1.0e-30:
                    r_free = m_j / a_r
                else:
                    disc = max(0.0, qb * qb - 4.0 * qa * qc)
                    sqrt_disc = math.sqrt(disc)
                    if qb <= 0.0:
                        r_free = (-qb + sqrt_disc) / (2.0 * qa)
                    else:
                        r_free = (-2.0 * qc) / (qb + sqrt_disc)
                co2_aq = C_co2_tot / (a_c + b_coef * r_free)
                hco3 = co2_aq * b1
                co3 = co2_aq * b2
                conc[amine.component_name] = r_free
                conc[f"{amine.component_name}H+"] = r_free * (h / kp)
                conc[f"{amine.component_name}COO-"] = r_free * (hco3 / kc)
            else:
                # 2+ carbamate-forming amines or diamine(s): strictly monotonic 1D carbon balance
                def carbon_residual(c_val: float) -> float:
                    hco3_loc = c_val * b1
                    carb_sum = 0.0
                    for _, m_j, kp, kp2, kc, kpz, kc2 in carb_amines:
                        assert kc is not None
                        r_p1 = h / kp
                        r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                        r_c1 = hco3_loc / kc
                        r_pz = (r_c1 * h / kpz) if kpz is not None else 0.0
                        r_c2 = (r_c1 * hco3_loc / kc2) if kc2 is not None else 0.0
                        b_free = m_j / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
                        carb_sum += b_free * (r_c1 + r_pz + 2.0 * r_c2)
                    return c_val * a_c + carb_sum - C_co2_tot

                c_hi = C_co2_tot / a_c
                if carbon_residual(c_hi) <= 0.0:
                    co2_aq = c_hi
                else:
                    co2_aq = brentq(carbon_residual, 0.0, c_hi, xtol=1.0e-14, maxiter=100)
                hco3 = co2_aq * b1
                co3 = co2_aq * b2
                for amine, m_j, kp, kp2, kc, kpz, kc2 in carb_amines:
                    assert kc is not None
                    r_p1 = h / kp
                    r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                    r_c1 = hco3 / kc
                    r_pz = (r_c1 * h / kpz) if kpz is not None else 0.0
                    r_c2 = (r_c1 * hco3 / kc2) if kc2 is not None else 0.0
                    b_free = m_j / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
                    conc[amine.component_name] = b_free
                    conc[f"{amine.component_name}H+"] = b_free * r_p1
                    if kp2 is not None:
                        conc[f"{amine.component_name}H2^2+"] = b_free * r_p2
                    conc[f"{amine.component_name}COO-"] = b_free * r_c1
                    if kpz is not None:
                        conc[f"H+{amine.component_name}COO-"] = b_free * r_pz
                    if kc2 is not None:
                        conc[f"{amine.component_name}(COO-)2"] = b_free * r_c2

            conc["CO2"] = co2_aq
            conc["HCO3-"] = hco3
            conc["CO3^2-"] = co3

            pos_charge = h + C_cation_pos
            neg_charge = oh + hco3 + 2.0 * co3 + ag_neg_charge
            for amine, _, _, kp2, _, _, kc2 in active_amines:
                am = amine.component_name
                pos_charge += conc.get(f"{am}H+", 0.0)
                if kp2 is not None:
                    pos_charge += 2.0 * conc.get(f"{am}H2^2+", 0.0)
                neg_charge += conc.get(f"{am}COO-", 0.0)
                if kc2 is not None:
                    neg_charge += 2.0 * conc.get(f"{am}(COO-)2", 0.0)

            return pos_charge - neg_charge, conc

        n_carb = len(carb_amines)
        single_carb = carb_amines[0] if (n_carb == 1 and not has_diamine) else None

        if HAS_NUMBA and n_carb <= 1 and not has_diamine:
            ag_ka1_arr = np.array([e[2] for e in ag_entries], dtype=np.float64)
            ag_ka2_arr = np.array([e[3] for e in ag_entries], dtype=np.float64)
            ag_ctot_arr = np.array([e[1] for e in ag_entries], dtype=np.float64)
            nc_m_arr = np.array([m_j for _, m_j, _, _, _, _, _ in non_carb_amines], dtype=np.float64)
            nc_kp_arr = np.array([kp for _, _, kp, _, _, _, _ in non_carb_amines], dtype=np.float64)
            if single_carb is not None:
                _, c_m, c_kp, _, c_kc, _, _ = single_carb
                assert c_kc is not None
                has_carb = True
            else:
                c_m = 0.0
                c_kp = 1.0
                c_kc = 1.0
                has_carb = False
            log_h_root = float(
                solve_charge_balance_numba(
                    float(Kw),
                    float(K1),
                    float(K2),
                    float(C_co2_tot),
                    ag_ka1_arr,
                    ag_ka2_arr,
                    ag_ctot_arr,
                    float(C_cation_pos),
                    has_carb,
                    float(c_m),
                    float(c_kp),
                    float(c_kc),
                    nc_m_arr,
                    nc_kp_arr,
                    log_h_guess is not None,
                    float(log_h_guess) if log_h_guess is not None else -7.0,
                )
            )
            _, conc = eval_at_logH(log_h_root)
        elif HAS_NUMBA:
            ag_ka1_arr = np.array([e[2] for e in ag_entries], dtype=np.float64)
            ag_ka2_arr = np.array([e[3] for e in ag_entries], dtype=np.float64)
            ag_ctot_arr = np.array([e[1] for e in ag_entries], dtype=np.float64)
            c_m_arr = np.array([a[1] for a in carb_amines], dtype=np.float64)
            c_kp_arr = np.array([a[2] for a in carb_amines], dtype=np.float64)
            c_kp2_arr = np.array(
                [a[3] if a[3] is not None else -1.0 for a in carb_amines], dtype=np.float64
            )
            c_kc_arr = np.array(
                [a[4] if a[4] is not None else -1.0 for a in carb_amines], dtype=np.float64
            )
            c_kpz_arr = np.array(
                [a[5] if a[5] is not None else -1.0 for a in carb_amines], dtype=np.float64
            )
            c_kc2_arr = np.array(
                [a[6] if a[6] is not None else -1.0 for a in carb_amines], dtype=np.float64
            )
            nc_m_arr = np.array([a[1] for a in non_carb_amines], dtype=np.float64)
            nc_kp_arr = np.array([a[2] for a in non_carb_amines], dtype=np.float64)
            nc_kp2_arr = np.array(
                [a[3] if a[3] is not None else -1.0 for a in non_carb_amines], dtype=np.float64
            )
            log_h_root = float(
                solve_charge_balance_multi_numba(
                    float(Kw),
                    float(K1),
                    float(K2),
                    float(C_co2_tot),
                    ag_ka1_arr,
                    ag_ka2_arr,
                    ag_ctot_arr,
                    float(C_cation_pos),
                    c_m_arr,
                    c_kp_arr,
                    c_kp2_arr,
                    c_kc_arr,
                    c_kpz_arr,
                    c_kc2_arr,
                    nc_m_arr,
                    nc_kp_arr,
                    nc_kp2_arr,
                    log_h_guess is not None,
                    float(log_h_guess) if log_h_guess is not None else -7.0,
                )
            )
            _, conc = eval_at_logH(log_h_root)
        else:
            def charge_residual_only(log_h: float) -> float:
                """Fast scalar charge balance residual without allocating species dicts."""
                h = 10.0**log_h
                inv_h = 1.0 / h
                inv_h2 = inv_h * inv_h
                oh = Kw * inv_h
                b1 = K1 * inv_h
                b2 = (K1 * K2) * inv_h2
                a_c = 1.0 + b1 + b2

                pos_charge = h + C_cation_pos
                neg_charge = oh

                for _, c_tot_ag, k1_eff, k2_eff in ag_entries:
                    if c_tot_ag > 0.0:
                        k1_h = k1_eff * inv_h
                        k12_h2 = (k1_eff * k2_eff) * inv_h2
                        ag_aq = c_tot_ag / (1.0 + k1_h + k12_h2)
                        neg_charge += ag_aq * (k1_h + 2.0 * k12_h2)

                for _, m_j, kp, kp2, _, _, _ in non_carb_amines:
                    r_p1 = h / kp
                    r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                    b_free = m_j / (1.0 + r_p1 + r_p2)
                    pos_charge += b_free * (r_p1 + 2.0 * r_p2)

                if C_co2_tot <= 0.0:
                    for _, m_j, kp, kp2, _, _, _ in carb_amines:
                        r_p1 = h / kp
                        r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                        b_free = m_j / (1.0 + r_p1 + r_p2)
                        pos_charge += b_free * (r_p1 + 2.0 * r_p2)
                elif n_carb == 0:
                    co2_aq = C_co2_tot / a_c
                    neg_charge += co2_aq * (b1 + 2.0 * b2)
                elif single_carb is not None:
                    _, m_j, kp, _, kc, _, _ = single_carb
                    assert kc is not None
                    hk = h / kp
                    a_r = 1.0 + hk
                    b_coef = b1 / kc
                    qa = a_r * b_coef
                    qb = a_r * a_c + b_coef * (C_co2_tot - m_j)
                    qc = -m_j * a_c
                    if qa <= 1.0e-30:
                        r_free = m_j / a_r
                    else:
                        disc = qb * qb - 4.0 * qa * qc
                        sqrt_disc = math.sqrt(disc) if disc > 0.0 else 0.0
                        if qb <= 0.0:
                            r_free = (-qb + sqrt_disc) / (2.0 * qa)
                        else:
                            r_free = (-2.0 * qc) / (qb + sqrt_disc)
                    co2_aq = C_co2_tot / (a_c + b_coef * r_free)
                    hco3 = co2_aq * b1
                    co3 = co2_aq * b2
                    pos_charge += r_free * hk
                    neg_charge += hco3 + 2.0 * co3 + r_free * (hco3 / kc)
                else:
                    def carbon_residual(c_val: float) -> float:
                        hco3_loc = c_val * b1
                        carb_sum = 0.0
                        for _, m_j, kp, kp2, kc, kpz, kc2 in carb_amines:
                            assert kc is not None
                            r_p1 = h / kp
                            r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                            r_c1 = hco3_loc / kc
                            r_pz = (r_c1 * h / kpz) if kpz is not None else 0.0
                            r_c2 = (r_c1 * hco3_loc / kc2) if kc2 is not None else 0.0
                            b_free = m_j / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
                            carb_sum += b_free * (r_c1 + r_pz + 2.0 * r_c2)
                        return c_val * a_c + carb_sum - C_co2_tot

                    c_hi = C_co2_tot / a_c
                    if carbon_residual(c_hi) <= 0.0:
                        co2_aq = c_hi
                    else:
                        co2_aq = brentq(carbon_residual, 0.0, c_hi, xtol=1.0e-14, maxiter=100)
                    hco3 = co2_aq * b1
                    co3 = co2_aq * b2
                    neg_charge += hco3 + 2.0 * co3
                    for _, m_j, kp, kp2, kc, kpz, kc2 in carb_amines:
                        assert kc is not None
                        r_p1 = h / kp
                        r_p2 = (r_p1 * h / kp2) if kp2 is not None else 0.0
                        r_c1 = hco3 / kc
                        r_pz = (r_c1 * h / kpz) if kpz is not None else 0.0
                        r_c2 = (r_c1 * hco3 / kc2) if kc2 is not None else 0.0
                        b_free = m_j / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
                        pos_charge += b_free * (r_p1 + 2.0 * r_p2)
                        neg_charge += b_free * (r_c1 + 2.0 * r_c2)

                return pos_charge - neg_charge

            # Bracket strictly monotonic charge balance F(log10[H+]) = 0
            lo, hi = -16.0, 1.0
            f_lo = f_hi = 0.0
            bracketed = False
            if log_h_guess is not None and -20.0 <= log_h_guess <= 4.0:
                lo_g = max(-22.0, log_h_guess - 0.5)
                hi_g = min(5.0, log_h_guess + 0.5)
                fl = charge_residual_only(lo_g)
                fh = charge_residual_only(hi_g)
                if fl * fh <= 0.0:
                    lo, hi, f_lo, f_hi = lo_g, hi_g, fl, fh
                    bracketed = True
            if not bracketed:
                f_lo = charge_residual_only(lo)
                f_hi = charge_residual_only(hi)
                if f_lo * f_hi > 0.0:
                    lo, hi = -22.0, 5.0
                    f_lo = charge_residual_only(lo)
                    f_hi = charge_residual_only(hi)
                bracketed = f_lo * f_hi <= 0.0

            if bracketed:
                a, b, fa, fb = lo, hi, f_lo, f_hi
                if abs(fa) <= 1.0e-15:
                    log_h_root = a
                elif abs(fb) <= 1.0e-15:
                    log_h_root = b
                else:
                    side = 0
                    log_h_root = 0.5 * (a + b)
                    for _ in range(80):
                        if b - a <= 1.0e-12:
                            log_h_root = 0.5 * (a + b)
                            break
                        denom = fb - fa
                        if abs(denom) > 1.0e-30:
                            c_val = (a * fb - b * fa) / denom
                            margin = 0.05 * (b - a)
                            if not (a + margin < c_val < b - margin):
                                c_val = 0.5 * (a + b)
                        else:
                            c_val = 0.5 * (a + b)
                        fc = charge_residual_only(c_val)
                        if abs(fc) <= 1.0e-14:
                            log_h_root = c_val
                            break
                        if (fa < 0.0 and fc < 0.0) or (fa > 0.0 and fc > 0.0):
                            a, fa = c_val, fc
                            if side == -1:
                                fb *= 0.5
                            side = -1
                        else:
                            b, fb = c_val, fc
                            if side == 1:
                                fa *= 0.5
                            side = 1
                    else:
                        log_h_root = 0.5 * (a + b)
            else:
                log_h_root = -7.0
            _, conc = eval_at_logH(log_h_root)

        # Record strong electrolyte cations and true free water concentration
        cation_ionic_contrib = 0.0
        for el_name in self.system.strong_electrolytes:
            c_el = C_app.get(el_name, 0.0)
            if c_el > 0.0:
                cat_name, cat_stoich, cat_val = resolve_electrolyte_cation(get_component(el_name))
                if cat_name and cat_stoich > 0.0:
                    c_cat = cat_stoich * c_el
                    conc[cat_name] = conc.get(cat_name, 0.0) + c_cat
                    cation_ionic_contrib += c_cat * float(cat_val * cat_val)

        c_h2o_free = max(
            1.0e-12,
            C_app.get("H2O", 0.0)
            - conc.get("HCO3-", 0.0)
            - conc.get("CO3^2-", 0.0)
            - conc.get("OH-", 0.0),
        )
        conc["H2O"] = c_h2o_free

        # Include dissolved physical inert / non-dissociating gas concentrations
        for comp_name in self.system.components:
            comp = get_component(comp_name)
            if self._is_physical_inert(comp_name, comp) and C_app.get(comp_name, 0.0) > 0.0:
                conc[comp_name] = C_app[comp_name]

        c_true_tot = sum(max(0.0, v) for v in conc.values())
        true_mole_fractions = (
            {k: max(0.0, v) / c_true_tot for k, v in conc.items()}
            if c_true_tot > 1.0e-18
            else {}
        )

        # Ionic strength I = 0.5 * sum(c_i * z_i^2)
        ag_ionic_contrib = sum(
            conc.get(ag.anion1_name, 0.0)
            + (4.0 * conc.get(ag.anion2_name, 0.0) if ag.anion2_name is not None else 0.0)
            for ag in self._generic_acid_gases
        )
        ionic_strength = 0.5 * (
            conc.get("H+", 0.0)
            + conc.get("OH-", 0.0)
            + conc.get("HCO3-", 0.0)
            + 4.0 * conc.get("CO3^2-", 0.0)
            + ag_ionic_contrib
            + cation_ionic_contrib
            + sum(
                conc.get(f"{a.component_name}H+", 0.0)
                + 4.0 * conc.get(f"{a.component_name}H2^2+", 0.0)
                + conc.get(f"{a.component_name}COO-", 0.0)
                + 4.0 * conc.get(f"{a.component_name}(COO-)2", 0.0)
                for a, *_ in active_amines
            )
        )

        co2_loading = (
            C_app.get("CO2", 0.0) / C_amine_tot if C_amine_tot > 1.0e-15 else None
        )
        h2s_loading = (
            C_app.get("H2S", 0.0) / C_amine_tot
            if C_amine_tot > 1.0e-15 and "H2S" in self.system.acid_gases
            else None
        )

        return SpeciationResult(
            T=T_safe,
            liquid_volume_L=V_L,
            liquid_density=rho,
            pH=-float(log_h_root),
            ionic_strength=float(ionic_strength),
            co2_loading=float(co2_loading) if co2_loading is not None else None,
            h2s_loading=float(h2s_loading) if h2s_loading is not None else None,
            concentrations=conc,
            true_mole_fractions=true_mole_fractions,
            activity_coefficients=dict(activity_coefficients or {}),
        )

    def equilibrium_partial_pressures(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        """Compute equilibrium partial pressures [Pa] over the liquid phase."""
        T_safe = max(250.0, min(T, 550.0))
        if spec is None:
            spec = self.speciate(T_safe, n_liq)

        l_app_tot = sum(max(0.0, n_liq.get(c, 0.0)) for c in self.system.components)
        peq: dict[str, float] = {c: 0.0 for c in self.system.components}

        if spec.liquid_volume_L <= 1.0e-18:
            # Non-aqueous fallback: use pure-component vapor pressures / Henry constants
            for c_name in self.system.components:
                n_i = max(0.0, n_liq.get(c_name, 0.0))
                if l_app_tot <= 1.0e-18 or n_i <= 0.0:
                    continue
                comp = get_component(c_name)
                x_i = n_i / l_app_tot
                if self._is_physical_inert(c_name, comp):
                    peq[c_name] = x_i * henry_inert(comp, T_safe)
                elif comp.volatile:
                    peq[c_name] = x_i * psat(comp, T_safe)
            return peq

        for c_name in self.system.components:
            comp = get_component(c_name)
            if c_name == "CO2":
                peq["CO2"] = self.equilibria.H_CO2.eval(T_safe) * spec.concentrations.get("CO2", 0.0)
            elif c_name in self._generic_acid_map:
                ag = self._generic_acid_map[c_name]
                peq[c_name] = ag.H.eval(T_safe) * spec.concentrations.get(c_name, 0.0)
            elif c_name == "H2O":
                peq["H2O"] = spec.true_mole_fractions.get("H2O", 0.0) * psat(comp, T_safe)
            elif comp.role == "amine":
                peq[c_name] = spec.true_mole_fractions.get(c_name, 0.0) * psat(comp, T_safe)
            elif self._is_physical_inert(c_name, comp):
                x_app = max(0.0, n_liq.get(c_name, 0.0)) / max(l_app_tot, 1.0e-18)
                peq[c_name] = x_app * henry_inert(comp, T_safe)
            else:
                peq[c_name] = 0.0

        return peq

    def liquid_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        """Total enthalpy [W] of apparent liquid flows at T [K] (IG ref at 298.15 K)."""
        total_n = sum(max(0.0, n_liq.get(c, 0.0)) for c in self.system.components)
        if total_n <= 1.0e-18:
            return 0.0

        if spec is None:
            spec = self.speciate(T, n_liq)

        H_total = 0.0
        # 1. Solvent, amines, strong electrolytes: pure liquid enthalpy baseline
        for c_name in self.system.components:
            n_i = max(0.0, n_liq.get(c_name, 0.0))
            if n_i <= 0.0:
                continue
            comp = get_component(c_name)
            if comp.role in ("solvent", "amine", "strong_electrolyte"):
                H_total += n_i * h_liq_pure(comp, T)
            elif self._is_physical_inert(c_name, comp):
                H_total += n_i * h_ig(comp, T)

        # 2. Acid gas dissolution & chemical reaction enthalpy via true speciation
        if spec.liquid_volume_L > 1.0e-18:
            V_L = spec.liquid_volume_L
            conc = spec.concentrations

            # Weighted bicarbonate heat of absorption across active amines
            amine_moles = {
                a.component_name: max(0.0, n_liq.get(a.component_name, 0.0))
                for a in self.system.amines
            }
            tot_amine = sum(amine_moles.values())
            if tot_amine > 1.0e-15:
                dh_bicarb = (
                    sum(
                        amine_moles[a.component_name] * a.dh_abs_bicarbonate
                        for a in self.system.amines
                    )
                    / tot_amine
                )
            else:
                dh_bicarb = self.equilibria.dh_default_bicarb

            n_co2_aq = conc.get("CO2", 0.0) * V_L
            n_hco3 = conc.get("HCO3-", 0.0) * V_L
            n_co3 = conc.get("CO3^2-", 0.0) * V_L
            n_co2_app = max(0.0, n_liq.get("CO2", 0.0))

            H_total += (
                n_co2_aq * self.equilibria.dh_phys_co2
                + n_hco3 * dh_bicarb
                + n_co3 * self.equilibria.dh_co3
            )
            for amine in self.system.amines:
                if amine.forms_carbamate:
                    am = amine.component_name
                    n_carb = (
                        conc.get(f"{am}COO-", 0.0) + conc.get(f"H+{am}COO-", 0.0)
                    ) * V_L
                    H_total += n_carb * amine.dh_abs_carbamate
                    n_dicarb = conc.get(f"{am}(COO-)2", 0.0) * V_L
                    if n_dicarb > 0.0:
                        dh_c2 = (
                            amine.dh_abs_dicarbamate
                            if amine.dh_abs_dicarbamate is not None
                            else amine.dh_abs_carbamate
                        )
                        H_total += n_dicarb * (amine.dh_abs_carbamate + dh_c2)
            H_total += n_co2_app * self.equilibria.cp_co2_aq * (T - T_REF)

            # Generic non-CO2 acid gas reaction & dissolution enthalpy
            for ag in self._generic_acid_gases:
                n_ag_app = max(0.0, n_liq.get(ag.component_name, 0.0))
                if n_ag_app > 0.0:
                    n_ag_aq = conc.get(ag.component_name, 0.0) * V_L
                    n_a1 = conc.get(ag.anion1_name, 0.0) * V_L
                    n_a2 = (
                        conc.get(ag.anion2_name, 0.0) * V_L
                        if ag.anion2_name is not None
                        else 0.0
                    )
                    H_total += (
                        n_ag_aq * ag.dh_phys
                        + n_a1 * ag.dh_1
                        + n_a2 * ag.dh_2
                        + n_ag_app * ag.cp_aq * (T - T_REF)
                    )
        else:
            # Non-aqueous liquid fallback
            for ag in self.system.acid_gases:
                n_ag = max(0.0, n_liq.get(ag, 0.0))
                if n_ag > 0.0:
                    H_total += n_ag * h_ig(ag, T)

        return float(H_total)

    def vapor_enthalpy(self, T: float, n_vap: dict[str, float]) -> float:
        """Total enthalpy [W] of vapor flows at T [K] (ideal gas mixture)."""
        H_vap = 0.0
        for c_name, n_i in n_vap.items():
            if n_i > 0.0:
                H_vap += n_i * h_ig(c_name, T)
        return float(H_vap)

    def flash_TP(
        self,
        T: float,
        P: float,
        n_tot: dict[str, float],
        *,
        K_init: dict[str, float] | None = None,
        beta_init: float = 0.5,
    ) -> FlashResult:
        """Isothermal-isobaric two-phase VLE flash via damped K-value iteration + Rachford-Rice."""
        T_safe = max(250.0, min(T, 550.0))
        P_safe = max(100.0, P)
        comps = self.system.components
        n_clean = {c: max(0.0, float(n_tot.get(c, 0.0))) for c in comps}
        F = sum(n_clean.values())

        if F <= 1.0e-18:
            zeros = {c: 0.0 for c in comps}
            spec = self.speciate(T_safe, zeros)
            return FlashResult(
                T=T_safe,
                P=P_safe,
                vapor_fraction=0.0,
                vapor_flows=dict(zeros),
                liquid_flows=dict(zeros),
                enthalpy=0.0,
                liquid_enthalpy=0.0,
                vapor_enthalpy=0.0,
                speciation=spec,
                k_values={c: 0.0 for c in comps},
                converged=True,
                iterations=0,
            )

        z = {c: n_clean[c] / F for c in comps}
        has_nonvol = any(
            not get_component(c).volatile and n_clean[c] > 1.0e-18 for c in comps
        )
        has_liq_former = any(
            get_component(c).role in ("solvent", "amine", "strong_electrolyte")
            and n_clean[c] > 1.0e-18
            for c in comps
        )

        # Fast path 1: pure gas (no water, amine, or electrolyte)
        if not has_liq_former:
            zeros = {c: 0.0 for c in comps}
            spec = self.speciate(T_safe, zeros)
            H_v = self.vapor_enthalpy(T_safe, n_clean)
            return FlashResult(
                T=T_safe,
                P=P_safe,
                vapor_fraction=1.0,
                vapor_flows=n_clean,
                liquid_flows=zeros,
                enthalpy=H_v,
                liquid_enthalpy=0.0,
                vapor_enthalpy=H_v,
                speciation=spec,
                k_values={c: 1.0e6 for c in comps},
                converged=True,
                iterations=0,
            )

        # Fast path 2: check subcooled pure liquid
        spec_all_liq = self.speciate(T_safe, n_clean)
        peq_all_liq = self.equilibrium_partial_pressures(T_safe, n_clean, spec=spec_all_liq)
        sum_peq = sum(peq_all_liq.values())
        if sum_peq <= P_safe * (1.0 - 1.0e-9):
            zeros = {c: 0.0 for c in comps}
            H_l = self.liquid_enthalpy(T_safe, n_clean, spec=spec_all_liq)
            k_vals = self.k_values(T_safe, P_safe, n_clean, spec=spec_all_liq)
            return FlashResult(
                T=T_safe,
                P=P_safe,
                vapor_fraction=0.0,
                vapor_flows=zeros,
                liquid_flows=n_clean,
                enthalpy=H_l,
                liquid_enthalpy=H_l,
                vapor_enthalpy=0.0,
                speciation=spec_all_liq,
                k_values=k_vals,
                converged=True,
                iterations=0,
            )

        # Initialize K_i from warm-start K_init if provided, else strip 95% of inerts
        if K_init is not None:
            K = {c: float(K_init.get(c, 1.0)) for c in comps}
        else:
            l_init = {
                c: (0.05 * n_clean[c] if self._is_physical_inert(c, get_component(c)) else n_clean[c])
                for c in comps
            }
            K = self.k_values(T_safe, P_safe, l_init)
        for c in comps:
            comp = get_component(c)
            if not comp.volatile:
                K[c] = 0.0
            elif self._is_physical_inert(c, comp):
                K[c] = max(10.0, henry_inert(comp, T_safe) / P_safe)
            else:
                K[c] = max(1.0e-12, min(K[c], 1.0e8))

        beta = max(0.0, min(1.0, float(beta_init)))
        converged = False
        iters = 0
        l_flows = dict(n_clean)
        v_flows = {c: 0.0 for c in comps}
        spec_curr = spec_all_liq
        spec_is_all_liq = True

        if HAS_NUMBA and type(self) is KentEisenbergPackage and self._nb_static is not None:
            (
                _comp_objs,
                role_code,
                volatile,
                mw,
                cat_charge,
                app_co2_stoich,
                el_cation_mult,
                idx_h2o,
                idx_co2,
                ag_comp_idx,
                _ag_dh_phys,
                _ag_dh_1,
                _ag_dh_2,
                _ag_cp_aq,
                rho_mode,
                _t_params,
                am_comp_idx,
                am_forms_carb,
                am_dh_bicarb,
                am_dh_carb,
                am_dh_dicarb,
            ) = self._nb_static
            (
                v_mol_liq,
                psat_arr,
                henry_arr,
                h_liq_pure_arr,
                h_ig_arr,
                rho_params,
                am_kp,
                am_kp2,
                am_kc,
                am_kpz,
                am_kc2,
                Kw,
                K1,
                K2,
                H_CO2,
                ag_ka1,
                ag_ka2,
                ag_H,
                _dT_ref,
            ) = self._get_numba_t_pack(T_safe)
            n_clean_arr = np.array([n_clean[c] for c in comps], dtype=np.float64)
            K_init_arr = np.array([K[c] for c in comps], dtype=np.float64)
            peq_all_liq_arr = np.array([peq_all_liq[c] for c in comps], dtype=np.float64)
            beta_out, l_arr_out, v_arr_out, K_arr_out, conv_out, iters_out, log_h_out = (
                flash_tp_kent_numba(
                    n_clean_arr,
                    float(F),
                    float(P_safe),
                    K_init_arr,
                    float(beta),
                    bool(has_nonvol),
                    float(sum_peq),
                    peq_all_liq_arr,
                    float(-spec_all_liq.pH),
                    role_code,
                    volatile,
                    mw,
                    v_mol_liq,
                    psat_arr,
                    henry_arr,
                    h_liq_pure_arr,
                    h_ig_arr,
                    cat_charge,
                    app_co2_stoich,
                    el_cation_mult,
                    idx_h2o,
                    idx_co2,
                    ag_comp_idx,
                    rho_mode,
                    rho_params,
                    am_comp_idx,
                    am_forms_carb,
                    am_kp,
                    am_kp2,
                    am_kc,
                    am_kpz,
                    am_kc2,
                    am_dh_bicarb,
                    am_dh_carb,
                    am_dh_dicarb,
                    Kw,
                    K1,
                    K2,
                    H_CO2,
                    ag_ka1,
                    ag_ka2,
                    ag_H,
                )
            )
            beta = float(beta_out)
            converged = bool(conv_out)
            iters = int(iters_out)
            K = {c: float(K_arr_out[i]) for i, c in enumerate(comps)}
            if beta <= 1.0e-12:
                beta = 0.0
                l_flows = dict(n_clean)
                v_flows = {c: 0.0 for c in comps}
                spec_curr = spec_all_liq
            elif beta >= 1.0 - 1.0e-12 and not has_nonvol:
                beta = 1.0
                v_flows = dict(n_clean)
                l_flows = {c: 0.0 for c in comps}
                spec_curr = self.speciate(T_safe, l_flows)
            else:
                l_flows = {c: float(l_arr_out[i]) for i, c in enumerate(comps)}
                v_flows = {c: float(v_arr_out[i]) for i, c in enumerate(comps)}
                spec_curr = self._solve_speciation_equilibrium(
                    T_safe, l_flows, log_h_guess=float(log_h_out)
                )

            H_l = self.liquid_enthalpy(T_safe, l_flows, spec=spec_curr)
            H_v = self.vapor_enthalpy(T_safe, v_flows)
            return FlashResult(
                T=T_safe,
                P=P_safe,
                vapor_fraction=float(beta),
                vapor_flows=v_flows,
                liquid_flows=l_flows,
                enthalpy=H_l + H_v,
                liquid_enthalpy=H_l,
                vapor_enthalpy=H_v,
                speciation=spec_curr,
                k_values=K,
                converged=converged,
                iterations=iters,
            )

        z_list = [z[c] for c in comps]
        z_arr_nb = np.array(z_list, dtype=np.float64) if HAS_NUMBA else None

        def solve_rachford_rice(k_dict: dict[str, float], b_guess: float) -> float:
            if HAS_NUMBA and z_arr_nb is not None:
                k_arr_nb = np.array([k_dict[c] for c in comps], dtype=np.float64)
                return float(solve_rachford_rice_numba(z_arr_nb, k_arr_nb, float(b_guess), has_nonvol))
            km1 = [k_dict[c] - 1.0 for c in comps]
            g0 = sum(zi * d for zi, d in zip(z_list, km1))
            if g0 <= 0.0:
                return 0.0
            hi_b = 1.0 - 1.0e-14 if has_nonvol else 1.0
            if not has_nonvol:
                g1 = 0.0
                for zi, d in zip(z_list, km1):
                    if zi <= 0.0:
                        continue
                    denom_1 = 1.0 + d
                    g1 += zi * d / (denom_1 if denom_1 > 1.0e-30 else 1.0e-30)
                if g1 >= 0.0:
                    return 1.0

            # Safeguarded analytical Newton on strictly decreasing g(beta)
            lo_b = 0.0
            b_val = min(hi_b - 1.0e-12, max(1.0e-12, b_guess))
            for _ in range(40):
                g_val = 0.0
                dg_val = 0.0
                for zi, d in zip(z_list, km1):
                    if zi <= 0.0:
                        continue
                    denom = 1.0 + b_val * d
                    if abs(denom) < 1.0e-30:
                        denom = 1.0e-30 if denom >= 0.0 else -1.0e-30
                    inv_d = 1.0 / denom
                    zd = zi * d * inv_d
                    g_val += zd
                    dg_val -= zd * d * inv_d
                if abs(g_val) <= 1.0e-13 or (hi_b - lo_b) <= 1.0e-12:
                    return b_val
                if g_val > 0.0:
                    lo_b = b_val
                else:
                    hi_b = b_val
                if dg_val < -1.0e-30:
                    b_next = b_val - g_val / dg_val
                    if lo_b < b_next < hi_b:
                        b_val = b_next
                        continue
                b_val = 0.5 * (lo_b + hi_b)
            return b_val

        prev_err = 1.0e9
        omega = 0.65

        for it in range(1, 151):
            iters = it
            beta_new = solve_rachford_rice(K, beta)

            if beta_new <= 1.0e-12:
                beta_new = 0.0
                l_flows = dict(n_clean)
                v_flows = {c: 0.0 for c in comps}
                spec_curr = spec_all_liq
                spec_is_all_liq = True
                if sum_peq <= P_safe * (1.0 + 1.0e-7):
                    beta = 0.0
                    converged = True
                    break
                l_eval = l_flows
            elif beta_new >= 1.0 - 1.0e-12 and not has_nonvol:
                beta_new = 1.0
                v_flows = dict(n_clean)
                l_flows = {c: 0.0 for c in comps}
                # Incipient dew-point liquid composition proportional to z_i / K_i
                dew_weights = {
                    c: z[c] / max(K[c], 1.0e-12) if get_component(c).volatile else 0.0
                    for c in comps
                }
                dw_sum = sum(dew_weights.values())
                if dw_sum <= 1.0e-18:
                    beta = 1.0
                    spec_curr = self.speciate(T_safe, l_flows)
                    spec_is_all_liq = False
                    converged = True
                    break
                l_eval = {c: (F * 1.0e-4) * dew_weights[c] / dw_sum for c in comps}
                spec_is_all_liq = False
            else:
                L_tot = F * (1.0 - beta_new)
                for c in comps:
                    if z[c] <= 0.0:
                        l_flows[c] = 0.0
                        v_flows[c] = 0.0
                        continue
                    denom = 1.0 + beta_new * (K[c] - 1.0)
                    x_c = z[c] / (denom if denom > 1.0e-30 else 1.0e-30)
                    l_flows[c] = max(0.0, min(F * z[c], L_tot * x_c))
                    v_flows[c] = max(0.0, F * z[c] - l_flows[c])
                l_eval = l_flows
                spec_is_all_liq = False

            if not spec_is_all_liq:
                spec_curr = self.speciate(T_safe, l_eval)
            K_new = self.k_values(T_safe, P_safe, l_eval, spec=spec_curr)

            # Evaluate convergence error
            if beta_new >= 1.0 - 1.0e-12 and not has_nonvol:
                # Re-check dew condition with updated K_new
                rr1_new = sum(z[c] * (K_new[c] - 1.0) / max(K_new[c], 1.0e-15) for c in comps)
                if rr1_new >= -1.0e-9 and abs(beta_new - beta) < 1.0e-9:
                    beta = 1.0
                    converged = True
                    break

            max_rel_k_err = 0.0
            for c in comps:
                comp = get_component(c)
                if not comp.volatile or self._is_physical_inert(c, comp):
                    continue
                if n_clean[c] <= 1.0e-16:
                    continue
                k_old_val = max(K[c], 1.0e-15)
                k_new_val = max(K_new[c], 1.0e-15)
                max_rel_k_err = max(max_rel_k_err, abs(k_new_val - k_old_val) / max(k_old_val, 1.0e-6))

            err = max(max_rel_k_err, abs(beta_new - beta))
            beta = beta_new
            if err < 1.0e-8 and it > 1:
                converged = True
                break

            if err > prev_err * 1.02:
                omega = max(0.2, omega * 0.65)
            elif err < prev_err * 0.5:
                omega = min(0.75, omega * 1.05)
            prev_err = err

            for c in comps:
                comp = get_component(c)
                if not comp.volatile:
                    K[c] = 0.0
                elif comp.role == "inert":
                    K[c] = max(10.0, henry_inert(comp, T_safe) / P_safe)
                else:
                    k_o = max(K[c], 1.0e-15)
                    k_n = max(K_new[c], 1.0e-15)
                    K[c] = math.exp((1.0 - omega) * math.log(k_o) + omega * math.log(k_n))

        if beta <= 1.0e-12:
            beta = 0.0
            l_flows = dict(n_clean)
            v_flows = {c: 0.0 for c in comps}
            spec_curr = spec_all_liq
        elif beta >= 1.0 - 1.0e-12 and not has_nonvol:
            beta = 1.0
            v_flows = dict(n_clean)
            l_flows = {c: 0.0 for c in comps}
            spec_curr = self.speciate(T_safe, l_flows)

        H_l = self.liquid_enthalpy(T_safe, l_flows, spec=spec_curr)
        H_v = self.vapor_enthalpy(T_safe, v_flows)
        return FlashResult(
            T=T_safe,
            P=P_safe,
            vapor_fraction=float(beta),
            vapor_flows=v_flows,
            liquid_flows=l_flows,
            enthalpy=H_l + H_v,
            liquid_enthalpy=H_l,
            vapor_enthalpy=H_v,
            speciation=spec_curr,
            k_values=K,
            converged=converged,
            iterations=iters,
        )

    def flash_PH(
        self, P: float, H_target: float, n_tot: dict[str, float], T_guess: float | None = None
    ) -> FlashResult:
        """Isobaric-isenthalpic two-phase VLE flash via warm-started Secant + bracketed fallback."""
        F = sum(max(0.0, n_tot.get(c, 0.0)) for c in self.system.components)
        if F <= 1.0e-18:
            T0 = T_guess if T_guess is not None else T_REF
            return self.flash_TP(T0, P, n_tot)

        t_center = T_guess if (T_guess is not None and 255.0 <= T_guess <= 545.0) else 330.0
        h_tol = max(1.0e-7 * abs(H_target), 1.0e-2)

        cache: dict[float, FlashResult] = {}
        last_res: list[FlashResult | None] = [None]
        lo_pt: list[tuple[float, float] | None] = [None]
        hi_pt: list[tuple[float, float] | None] = [None]

        def eval_H_err(T_val: float) -> float:
            if T_val in cache:
                return cache[T_val].enthalpy - H_target
            prev = last_res[0]
            use_warm = (
                prev is not None
                and prev.converged
                and 0.0 < prev.vapor_fraction < 0.99
            )
            res = self.flash_TP(
                T_val,
                P,
                n_tot,
                K_init=prev.k_values if use_warm else None,
                beta_init=prev.vapor_fraction if use_warm else 0.5,
            )
            cache[T_val] = res
            last_res[0] = res
            err = res.enthalpy - H_target
            if err <= 0.0:
                if lo_pt[0] is None or T_val > lo_pt[0][0]:
                    lo_pt[0] = (T_val, err)
            else:
                if hi_pt[0] is None or T_val < hi_pt[0][0]:
                    hi_pt[0] = (T_val, err)
            return err

        # Fast path: evaluate directly at T_guess first
        f0 = eval_H_err(t_center)
        if abs(f0) <= h_tol:
            return cache[t_center]

        # First Secant step using estimated mixture heat capacity (~75 J/(mol·K))
        cp_est = max(F * 75.0, 100.0)
        dT0 = max(-25.0, min(25.0, -f0 / cp_est))
        if abs(dT0) < 1.0e-4:
            dT0 = 0.5 if f0 < 0.0 else -0.5
        t1 = max(250.0, min(550.0, t_center + dT0))
        if abs(t1 - t_center) < 1.0e-5:
            t1 = max(250.0, min(550.0, t_center + (2.0 if f0 < 0.0 else -2.0)))
        f1 = eval_H_err(t1)
        if abs(f1) <= h_tol:
            return cache[t1]

        # Safeguarded Secant iterations (typically 2-4 evaluations total)
        ta, fa = t_center, f0
        tb, fb = t1, f1
        for _ in range(7):
            denom = fb - fa
            if abs(denom) <= 1.0e-12:
                break
            dT = -fb * (tb - ta) / denom
            dT = max(-40.0, min(40.0, dT))
            tc = max(250.0, min(550.0, tb + dT))
            if lo_pt[0] is not None and hi_pt[0] is not None:
                t_lo_b, t_hi_b = lo_pt[0][0], hi_pt[0][0]
                if not (t_lo_b < tc < t_hi_b):
                    tc = 0.5 * (t_lo_b + t_hi_b)
            if abs(tc - tb) < 1.0e-5:
                break
            fc = eval_H_err(tc)
            if abs(fc) <= h_tol:
                return cache[tc]
            ta, fa = tb, fb
            tb, fb = tc, fc

        # Guaranteed bracketed fallback via brentq if Secant did not finish
        if lo_pt[0] is None:
            t_probe = min(cache.keys())
            while lo_pt[0] is None and t_probe > 250.0:
                t_probe = max(250.0, t_probe - 40.0)
                eval_H_err(t_probe)
        if hi_pt[0] is None:
            t_probe = max(cache.keys())
            while hi_pt[0] is None and t_probe < 550.0:
                t_probe = min(550.0, t_probe + 40.0)
                eval_H_err(t_probe)

        if lo_pt[0] is not None and hi_pt[0] is not None:
            t_lo, f_lo_b = lo_pt[0]
            t_hi, f_hi_b = hi_pt[0]
            if t_lo < t_hi and f_lo_b * f_hi_b <= 0.0:
                T_root = brentq(eval_H_err, t_lo, t_hi, xtol=1.0e-5, rtol=1.0e-8, maxiter=80)
                t_key = float(T_root)
                return cache.get(t_key) or self.flash_TP(
                    t_key, P, n_tot, K_init=last_res[0].k_values if last_res[0] else None
                )

        best_t = min(cache.keys(), key=lambda t: abs(cache[t].enthalpy - H_target))
        return cache[best_t]
