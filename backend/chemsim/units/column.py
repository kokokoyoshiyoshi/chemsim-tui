"""Multi-stage chemical absorption/stripping column with Naphtali-Sandholm MESH solver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

from chemsim.core.components import get_component
from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, K_to_C
from chemsim.thermo.base import PropertyPackage
from chemsim.thermo.pure_props import henry_inert
from chemsim.units.base import UnitOperation
from chemsim.units.internals import StageModel
from chemsim.units.rate_based import RateBasedStageModel


class EquilibriumStageModel(StageModel):
    """Equilibrium stage model with per-component Murphree vapor efficiency E_MV."""

    def __init__(self, murphree_eff: dict[str, float] | None = None) -> None:
        self.murphree_eff: dict[str, float] = dict(murphree_eff or {})

    def efficiency_for(self, comp_name: str, is_condenser: bool, is_reboiler: bool) -> float:
        if is_condenser or is_reboiler:
            return 1.0
        eff = self.murphree_eff.get(comp_name, 1.0)
        return max(0.05, min(1.0, float(eff)))

    def phase_equilibrium_residual(
        self,
        stage_idx: int,
        comp_name: str,
        y_stage: float,
        y_below: float,
        p_eq: float,
        P_stage: float,
        is_condenser: bool,
        is_reboiler: bool,
    ) -> float:
        eff = self.efficiency_for(comp_name, is_condenser, is_reboiler)
        y_eq = p_eq / max(P_stage, 100.0)
        y_target = (1.0 - eff) * y_below + eff * y_eq
        return y_stage - y_target


class Column(UnitOperation):
    """Rigorous multi-stage MESH column supporting absorbers and strippers."""

    unit_type = "Column"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        stage_model: StageModel | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "n_stages": 10,
            "P_top": 101000.0,
            "P_bot": 105000.0,
            "has_condenser": False,
            "condenser_temp": 313.15,
            "has_reboiler": False,
            "reboiler_spec": "duty",  # "duty" | "bottoms_temp" | "lean_loading"
            "reboiler_duty": 1.85e6,
            "reboiler_temp": 393.15,
            "target_lean_loading": 0.24,
            "liquid_feed_stage": 0,
            "liquid_feed_2_stage": None,  # defaults to stage 1 (if condenser) else 0
            "vapor_feed_stage": None,  # defaults to n_stages - 1
            "stage_model": "equilibrium",  # "equilibrium" | "rate_based"
            "internals": None,
            "murphree_eff": {"CO2": 0.30, "H2S": 0.60, "SO2": 0.85, "H2O": 0.90, "MEA": 0.90},
            "stage_duties": {},
            "max_iter": 60,
            "tol": 1.0e-7,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)
        self._custom_stage_model = stage_model

    @property
    def inlet_ports(self) -> list[str]:
        return ["liquid_feed", "vapor_feed", "liquid_feed_2"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["vapor_out", "liquid_out"]

    def _get_stage_model(self) -> StageModel:
        if self._custom_stage_model is not None:
            return self._custom_stage_model
        sm_kind = str(self.params.get("stage_model", "equilibrium")).strip().lower()
        if sm_kind == "rate_based":
            return RateBasedStageModel(self.params.get("internals", {}))
        return EquilibriumStageModel(self.params.get("murphree_eff", {}))

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()

        comps = thermo.system.components
        C = len(comps)
        comp_idx = {c: i for i, c in enumerate(comps)}
        comp_objs = [get_component(c) for c in comps]

        N = max(2, int(self.params.get("n_stages", 10)))
        P_top = float(self.params.get("P_top", 101325.0))
        P_bot = float(self.params.get("P_bot", P_top))
        P_stage = np.linspace(P_top, P_bot, N)

        has_cond = bool(self.params.get("has_condenser", False))
        cond_T = float(self.params.get("condenser_temp", C_to_K(40.0)))
        has_reb = bool(self.params.get("has_reboiler", False))
        reb_spec = str(self.params.get("reboiler_spec", "duty"))
        reb_duty = float(self.params.get("reboiler_duty", 1.85e6))
        reb_temp = float(self.params.get("reboiler_temp", C_to_K(120.0)))
        target_lean_loading = float(self.params.get("target_lean_loading", 0.24))

        liq_feed = inlets.get("liquid_feed")
        liq_feed_2 = inlets.get("liquid_feed_2")
        vap_feed = inlets.get("vapor_feed")
        if liq_feed is None and liq_feed_2 is None and vap_feed is None:
            raise ValueError(f"Column '{self.name}' requires at least one feed stream.")

        default_liq_stage = 1 if (has_cond and N > 2) else 0
        j_liq = int(self.params.get("liquid_feed_stage", default_liq_stage))
        j_liq = max(0, min(N - 1, j_liq))

        liq2_raw = self.params.get("liquid_feed_2_stage")
        j_liq_2 = default_liq_stage if liq2_raw is None else max(0, min(N - 1, int(liq2_raw)))

        vap_stage_raw = self.params.get("vapor_feed_stage")
        j_vap = (N - 1) if vap_stage_raw is None else max(0, min(N - 1, int(vap_stage_raw)))

        # External vapor entering below bottom stage (absorber configuration)
        use_bottom_vapor_in = (vap_feed is not None) and (not has_reb) and (j_vap == N - 1)

        f_mat = np.zeros((N, C), dtype=float)
        H_feed = np.zeros(N, dtype=float)

        if liq_feed is not None:
            for i, c in enumerate(comps):
                f_mat[j_liq, i] += max(0.0, float(liq_feed.molar_flows.get(c, 0.0)))
            H_feed[j_liq] += float(liq_feed.enthalpy)

        if liq_feed_2 is not None:
            for i, c in enumerate(comps):
                f_mat[j_liq_2, i] += max(0.0, float(liq_feed_2.molar_flows.get(c, 0.0)))
            H_feed[j_liq_2] += float(liq_feed_2.enthalpy)

        v_bottom_in = np.zeros(C, dtype=float)
        H_bottom_in = 0.0
        if vap_feed is not None:
            if use_bottom_vapor_in:
                for i, c in enumerate(comps):
                    v_bottom_in[i] = max(0.0, float(vap_feed.molar_flows.get(c, 0.0)))
                H_bottom_in = float(vap_feed.enthalpy)
            else:
                for i, c in enumerate(comps):
                    f_mat[j_vap, i] += max(0.0, float(vap_feed.molar_flows.get(c, 0.0)))
                H_feed[j_vap] += float(vap_feed.enthalpy)

        V_bot_tot = float(np.sum(v_bottom_in))
        y_bottom_in = (v_bottom_in / V_bot_tot) if V_bot_tot > 1.0e-12 else np.zeros(C)

        # Stage intercooling / heating duties
        raw_duties = self.params.get("stage_duties", {}) or {}
        Q_stage = np.zeros(N, dtype=float)
        for k, val in raw_duties.items():
            idx = int(k)
            if 0 <= idx < N:
                Q_stage[idx] += float(val)
        if has_reb and reb_spec == "duty":
            Q_stage[N - 1] += reb_duty

        F_total = float(np.sum(f_mat) + V_bot_tot)
        F_scale = max(1.0, F_total * 0.25)
        H_scale = F_scale * 44000.0
        T_scale = 100.0

        stage_model = self._get_stage_model()
        eff_mat = np.ones((N, C), dtype=float)
        if isinstance(stage_model, EquilibriumStageModel):
            for j in range(N):
                is_c = has_cond and (j == 0)
                is_r = has_reb and (j == N - 1)
                for i, comp in enumerate(comp_objs):
                    eff_mat[j, i] = stage_model.efficiency_for(comp.name, is_c, is_r)
        else:
            init_eq = EquilibriumStageModel(
                self.params.get("murphree_eff", {"CO2": 0.35, "H2S": 0.60, "H2O": 0.90})
            )
            for j in range(N):
                is_c = has_cond and (j == 0)
                is_r = has_reb and (j == N - 1)
                for i, comp in enumerate(comp_objs):
                    eff_mat[j, i] = init_eq.efficiency_for(comp.name, is_c, is_r)

        amine_indices = [
            comp_idx[a.component_name]
            for a in thermo.system.amines
            if a.component_name in comp_idx
        ]
        co2_idx = comp_idx.get("CO2")

        # --- Smart Initial Guess ---
        B = 2 * C + 1
        X = np.zeros(N * B, dtype=float)

        liq_vec = np.zeros(C, dtype=float)
        if liq_feed is not None:
            liq_vec += np.array(
                [max(0.0, liq_feed.molar_flows.get(c, 0.0)) for c in comps], dtype=float
            )
        if liq_feed_2 is not None:
            liq_vec += np.array(
                [max(0.0, liq_feed_2.molar_flows.get(c, 0.0)) for c in comps], dtype=float
            )
        vap_vec = np.array(
            [max(0.0, vap_feed.molar_flows.get(c, 0.0)) for c in comps], dtype=float
        ) if vap_feed is not None else np.zeros(C)

        primary_liq = liq_feed if liq_feed is not None else liq_feed_2
        if liq_feed is not None and liq_feed_2 is not None:
            j_liq_top = min(j_liq, j_liq_2)
        elif liq_feed_2 is not None:
            j_liq_top = j_liq_2
        else:
            j_liq_top = j_liq

        if has_reb:
            # Stripper / Distillation initialization
            T_start = cond_T if has_cond else (primary_liq.T if primary_liq is not None else 370.0)
            T_end = reb_temp if reb_spec == "bottoms_temp" else C_to_K(119.0)
            T_init = np.linspace(T_start, T_end, N)
            if has_cond and N > 2:
                T_init[0] = cond_T
                T_init[1:] = np.linspace(max(cond_T + 35.0, C_to_K(94.0)), T_end, N - 1)

            L_base = np.maximum(liq_vec, 0.0)
            boilup_guess = (
                max(abs(reb_duty) / 44000.0, 0.05 * np.sum(L_base))
                if reb_spec == "duty"
                else 0.12 * max(np.sum(L_base), 10.0)
            )
            co2_feed = L_base[co2_idx] if co2_idx is not None else 0.0
            co2_strip = 0.55 * co2_feed
            h2o_idx = comp_idx.get("H2O")

            for j in range(N):
                off = j * B
                if has_cond and j == 0:
                    # Condenser stage: vapor out is mostly stripped CO2 + saturated H2O, liquid is reflux H2O
                    l0 = np.zeros(C)
                    v0 = np.zeros(C)
                    if h2o_idx is not None:
                        l0[h2o_idx] = 0.7 * boilup_guess
                        v0[h2o_idx] = 0.05 * co2_strip
                    if co2_idx is not None:
                        v0[co2_idx] = max(0.5, co2_strip)
                    X[off : off + C] = l0
                    X[off + C : off + 2 * C] = v0
                else:
                    frac_down = (j - j_liq_top) / max(1, N - 1 - j_liq_top)
                    frac_down = max(0.0, min(1.0, frac_down))
                    lj = L_base.copy()
                    if co2_idx is not None:
                        lj[co2_idx] = max(0.05 * co2_feed, co2_feed - frac_down * co2_strip)
                    vj = np.zeros(C)
                    if h2o_idx is not None:
                        vj[h2o_idx] = boilup_guess * (1.0 - 0.2 * frac_down)
                    if co2_idx is not None:
                        vj[co2_idx] = max(0.5, co2_strip * (1.0 - 0.5 * frac_down))
                    X[off : off + C] = lj
                    X[off + C : off + 2 * C] = vj
                X[off + 2 * C] = T_init[j]
        else:
            # Absorber initialization
            T_top_g = (primary_liq.T if primary_liq is not None else C_to_K(40.0)) + 4.0
            T_bot_g = (vap_feed.T if vap_feed is not None else C_to_K(40.0)) + 12.0
            T_init = np.linspace(T_top_g, T_bot_g, N)
            co2_in_gas = vap_vec[co2_idx] if co2_idx is not None else 0.0
            for j in range(N):
                off = j * B
                frac_down = j / max(1, N - 1)
                lj = liq_vec.copy()
                vj = vap_vec.copy()
                if co2_idx is not None:
                    captured = 0.85 * co2_in_gas
                    lj[co2_idx] += (0.1 + 0.9 * frac_down) * captured
                    vj[co2_idx] = max(0.01 * co2_in_gas, co2_in_gas - (1.0 - frac_down) * captured)
                X[off : off + C] = lj
                X[off + C : off + 2 * C] = vj
                X[off + 2 * C] = T_init[j]

        def unpack_stage(x_vec: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray, float]:
            off = j * B
            l_j = np.maximum(0.0, x_vec[off : off + C])
            v_j = np.maximum(0.0, x_vec[off + C : off + 2 * C])
            T_j = max(250.0, min(550.0, float(x_vec[off + 2 * C])))
            return l_j, v_j, T_j

        from chemsim.thermo._numba_kernels import (
            HAS_NUMBA,
            column_build_jacobian_ke_numba,
            column_compute_residuals_numba,
        )
        from chemsim.thermo.kent_eisenberg import KentEisenbergPackage

        use_ke_numba = (
            HAS_NUMBA
            and type(thermo) is KentEisenbergPackage
            and getattr(thermo, "_nb_static", None) is not None
        )
        use_res_numba = HAS_NUMBA and isinstance(
            stage_model, (EquilibriumStageModel, RateBasedStageModel)
        )
        use_jac_ke_numba = use_res_numba and use_ke_numba
        stage_log_h_guess = np.full(N, -7.0, dtype=np.float64)
        stage_has_log_h = [False] * N

        # Precompute Numba-friendly arrays for MESH residuals & Jacobian
        def _is_phys_inert(comp_obj: Any) -> bool:
            if hasattr(thermo, "_is_physical_inert"):
                return bool(thermo._is_physical_inert(comp_obj.name, comp_obj))
            return comp_obj.role == "inert"

        volatile_nb = np.array([1 if c.volatile else 0 for c in comp_objs], dtype=np.int64)
        is_inert_nb = np.array([1 if _is_phys_inert(c) else 0 for c in comp_objs], dtype=np.int64)
        henry_H298_nb = np.array(
            [float(c.henry_inert_params[0]) if c.henry_inert_params is not None else -1.0 for c in comp_objs],
            dtype=np.float64,
        )
        henry_ET_nb = np.array(
            [float(c.henry_inert_params[1]) if c.henry_inert_params is not None else 0.0 for c in comp_objs],
            dtype=np.float64,
        )
        all_stages_nb = np.arange(N, dtype=np.int64)
        reb_spec_code = 1 if reb_spec == "bottoms_temp" else (2 if reb_spec == "lean_loading" else 0)
        cond_T_nb = float(cond_T) if cond_T is not None else 313.15
        reb_temp_nb = float(reb_temp) if reb_temp is not None else 393.15
        co2_idx_nb = int(co2_idx) if co2_idx is not None else -1
        amine_idx_nb = np.array(amine_indices, dtype=np.int64)
        target_ll_nb = float(target_lean_loading) if target_lean_loading is not None else 0.0
        f_mat_nb = np.ascontiguousarray(f_mat, dtype=np.float64)
        P_stage_nb = np.ascontiguousarray(P_stage, dtype=np.float64)
        H_feed_nb = np.ascontiguousarray(H_feed, dtype=np.float64)
        Q_stage_nb = np.ascontiguousarray(Q_stage, dtype=np.float64)
        v_bot_nb = np.ascontiguousarray(v_bottom_in, dtype=np.float64)
        y_bot_nb = np.ascontiguousarray(y_bottom_in, dtype=np.float64)

        def eval_stage_thermo(
            l_j: np.ndarray, v_j: np.ndarray, T_j: float, stage_idx: int | None = None
        ) -> tuple[np.ndarray, float, float]:
            if use_ke_numba:
                guess = (
                    float(stage_log_h_guess[stage_idx])
                    if (stage_idx is not None and stage_has_log_h[stage_idx])
                    else None
                )
                peq_arr, h_l, h_v, log_h_root = thermo.eval_stage_thermo_arrays(
                    T_j, l_j, v_j, log_h_guess=guess
                )
                if stage_idx is not None:
                    stage_log_h_guess[stage_idx] = log_h_root
                    stage_has_log_h[stage_idx] = True
                return peq_arr, h_l, h_v
            l_dict = {comps[i]: float(l_j[i]) for i in range(C)}
            v_dict = {comps[i]: float(v_j[i]) for i in range(C)}
            spec = thermo.speciate(T_j, l_dict)
            peq = thermo.equilibrium_partial_pressures(T_j, l_dict, spec=spec)
            h_l = thermo.liquid_enthalpy(T_j, l_dict, spec=spec)
            h_v = thermo.vapor_enthalpy(T_j, v_dict)
            peq_arr = np.array([peq.get(c, 0.0) for c in comps], dtype=np.float64)
            return peq_arr, h_l, h_v

        def eval_all_stages(x_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            peq_mat = np.empty((N, C), dtype=np.float64)
            h_l_arr = np.zeros(N, dtype=np.float64)
            h_v_arr = np.zeros(N, dtype=np.float64)
            for j in range(N):
                l_j, v_j, T_j = unpack_stage(x_vec, j)
                peq, h_l, h_v = eval_stage_thermo(l_j, v_j, T_j, stage_idx=j)
                peq_mat[j] = peq
                h_l_arr[j] = h_l
                h_v_arr[j] = h_v
            R = compute_residuals(x_vec, peq_mat, h_l_arr, h_v_arr)
            return R, peq_mat, h_l_arr, h_v_arr

        def compute_stage_residual(
            j: int,
            l_j: np.ndarray,
            v_j: np.ndarray,
            T_j: float,
            l_above: np.ndarray,
            h_l_above: float,
            v_below: np.ndarray,
            h_v_below: float,
            y_below: np.ndarray,
            peq_j: np.ndarray,
            h_l_j: float,
            h_v_j: float,
        ) -> np.ndarray:
            r_j = np.zeros(B, dtype=float)
            L_j = float(np.sum(l_j))
            V_j = float(np.sum(v_j))
            V_j_safe = max(V_j, 1.0e-9)
            y_j = v_j / V_j_safe

            # 1. M equations (component mass balance)
            r_j[0:C] = (l_j + v_j - l_above - v_below - f_mat[j]) / F_scale

            # 2. E equations (phase equilibrium / Murphree efficiency / Henry inerts)
            is_cond = has_cond and (j == 0)
            is_reb = has_reb and (j == N - 1)
            Pj = float(P_stage[j])

            for i, comp in enumerate(comp_objs):
                if not comp.volatile:
                    r_j[C + i] = v_j[i] / F_scale
                elif _is_phys_inert(comp):
                    H_in = henry_inert(comp, T_j)
                    r_j[C + i] = (l_j[i] - L_j * (Pj * y_j[i] / H_in)) / F_scale
                else:
                    if isinstance(stage_model, (EquilibriumStageModel, RateBasedStageModel)):
                        eff = float(eff_mat[j, i])
                        y_target = (1.0 - eff) * float(y_below[i]) + eff * (
                            float(peq_j[i]) / Pj
                        )
                        r_j[C + i] = (v_j[i] - V_j * y_target) / F_scale
                    else:
                        dep = stage_model.phase_equilibrium_residual(
                            j,
                            comp.name,
                            float(y_j[i]),
                            float(y_below[i]),
                            float(peq_j[i]),
                            Pj,
                            is_cond,
                            is_reb,
                        )
                        r_j[C + i] = (V_j * dep) / F_scale

            # 3. H equation (energy balance or stage spec)
            if is_cond:
                r_j[2 * C] = (T_j - cond_T) / T_scale
            elif is_reb and reb_spec == "bottoms_temp":
                r_j[2 * C] = (T_j - reb_temp) / T_scale
            elif is_reb and reb_spec == "lean_loading" and co2_idx is not None and amine_indices:
                n_amine_bot = sum(l_j[idx] for idx in amine_indices)
                alpha_bot = l_j[co2_idx] / max(n_amine_bot, 1.0e-9)
                r_j[2 * C] = alpha_bot - target_lean_loading
            else:
                r_j[2 * C] = (
                    h_l_j + h_v_j - h_l_above - h_v_below - H_feed[j] - Q_stage[j]
                ) / H_scale

            return r_j

        def compute_residuals(
            x_vec: np.ndarray,
            peq_mat: np.ndarray,
            h_l_arr: np.ndarray,
            h_v_arr: np.ndarray,
            stages_subset: range | list[int] | None = None,
        ) -> np.ndarray:
            if use_res_numba:
                sub_arr = (
                    all_stages_nb
                    if stages_subset is None
                    else np.asarray(stages_subset, dtype=np.int64)
                )
                return column_compute_residuals_numba(
                    np.ascontiguousarray(x_vec, dtype=np.float64),
                    np.ascontiguousarray(peq_mat, dtype=np.float64),
                    np.ascontiguousarray(h_l_arr, dtype=np.float64),
                    np.ascontiguousarray(h_v_arr, dtype=np.float64),
                    sub_arr,
                    N,
                    C,
                    B,
                    f_mat_nb,
                    np.ascontiguousarray(eff_mat, dtype=np.float64),
                    P_stage_nb,
                    H_feed_nb,
                    Q_stage_nb,
                    v_bot_nb,
                    float(H_bottom_in),
                    y_bot_nb,
                    volatile_nb,
                    is_inert_nb,
                    henry_H298_nb,
                    henry_ET_nb,
                    float(F_scale),
                    float(T_scale),
                    float(H_scale),
                    bool(has_cond),
                    cond_T_nb,
                    bool(has_reb),
                    reb_spec_code,
                    reb_temp_nb,
                    co2_idx_nb,
                    amine_idx_nb,
                    target_ll_nb,
                )
            R = np.zeros(N * B, dtype=float)
            target_stages = range(N) if stages_subset is None else stages_subset
            for j in target_stages:
                l_j, v_j, T_j = unpack_stage(x_vec, j)
                if j == 0:
                    l_above = np.zeros(C)
                    h_l_above = 0.0
                else:
                    l_above, _, _ = unpack_stage(x_vec, j - 1)
                    h_l_above = float(h_l_arr[j - 1])

                if j == N - 1:
                    v_below = v_bottom_in
                    h_v_below = H_bottom_in
                    y_below = y_bottom_in
                else:
                    _, v_below, _ = unpack_stage(x_vec, j + 1)
                    h_v_below = float(h_v_arr[j + 1])
                    V_b = float(np.sum(v_below))
                    y_below = (v_below / V_b) if V_b > 1.0e-9 else np.zeros(C)

                r_j = compute_stage_residual(
                    j,
                    l_j,
                    v_j,
                    T_j,
                    l_above,
                    h_l_above,
                    v_below,
                    h_v_below,
                    y_below,
                    peq_mat[j],
                    float(h_l_arr[j]),
                    float(h_v_arr[j]),
                )
                R[j * B : (j + 1) * B] = r_j
            return R

        def build_jacobian(
            x_vec: np.ndarray,
            R_base: np.ndarray,
            peq_base: np.ndarray,
            hl_base: np.ndarray,
            hv_base: np.ndarray,
        ) -> sparse.csc_matrix:
            if use_jac_ke_numba:
                assert thermo._nb_static is not None
                (
                    _comp_objs,
                    role_code,
                    volatile_k,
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
                ) = thermo._nb_static
                A_cnt = am_comp_idx.shape[0]
                G_cnt = ag_comp_idx.shape[0]
                v_mol_0 = np.empty((N, C), dtype=np.float64)
                psat_0 = np.empty((N, C), dtype=np.float64)
                henry_0 = np.empty((N, C), dtype=np.float64)
                h_liq_0 = np.empty((N, C), dtype=np.float64)
                h_ig_0 = np.empty((N, C), dtype=np.float64)
                rho_p_0 = np.empty((N, 7), dtype=np.float64)
                am_kp_0 = np.empty((N, A_cnt), dtype=np.float64)
                am_kp2_0 = np.empty((N, A_cnt), dtype=np.float64)
                am_kc_0 = np.empty((N, A_cnt), dtype=np.float64)
                am_kpz_0 = np.empty((N, A_cnt), dtype=np.float64)
                am_kc2_0 = np.empty((N, A_cnt), dtype=np.float64)
                Kw_0 = np.empty(N, dtype=np.float64)
                K1_0 = np.empty(N, dtype=np.float64)
                K2_0 = np.empty(N, dtype=np.float64)
                H_CO2_0 = np.empty(N, dtype=np.float64)
                ag_ka1_0 = np.empty((N, G_cnt), dtype=np.float64)
                ag_ka2_0 = np.empty((N, G_cnt), dtype=np.float64)
                ag_H_0 = np.empty((N, G_cnt), dtype=np.float64)
                dT_ref_0 = np.empty(N, dtype=np.float64)

                v_mol_1 = np.empty((N, C), dtype=np.float64)
                psat_1 = np.empty((N, C), dtype=np.float64)
                henry_1 = np.empty((N, C), dtype=np.float64)
                h_liq_1 = np.empty((N, C), dtype=np.float64)
                h_ig_1 = np.empty((N, C), dtype=np.float64)
                rho_p_1 = np.empty((N, 7), dtype=np.float64)
                am_kp_1 = np.empty((N, A_cnt), dtype=np.float64)
                am_kp2_1 = np.empty((N, A_cnt), dtype=np.float64)
                am_kc_1 = np.empty((N, A_cnt), dtype=np.float64)
                am_kpz_1 = np.empty((N, A_cnt), dtype=np.float64)
                am_kc2_1 = np.empty((N, A_cnt), dtype=np.float64)
                Kw_1 = np.empty(N, dtype=np.float64)
                K1_1 = np.empty(N, dtype=np.float64)
                K2_1 = np.empty(N, dtype=np.float64)
                H_CO2_1 = np.empty(N, dtype=np.float64)
                ag_ka1_1 = np.empty((N, G_cnt), dtype=np.float64)
                ag_ka2_1 = np.empty((N, G_cnt), dtype=np.float64)
                ag_H_1 = np.empty((N, G_cnt), dtype=np.float64)
                dT_ref_1 = np.empty(N, dtype=np.float64)

                for j in range(N):
                    T0 = max(250.0, min(550.0, float(x_vec[j * B + 2 * C])))
                    T1 = max(250.0, min(550.0, float(x_vec[j * B + 2 * C] + 1.0e-4)))
                    p0 = thermo._get_numba_t_pack(T0)
                    p1 = thermo._get_numba_t_pack(T1)
                    v_mol_0[j], psat_0[j], henry_0[j], h_liq_0[j], h_ig_0[j], rho_p_0[j] = p0[0:6]
                    am_kp_0[j], am_kp2_0[j], am_kc_0[j], am_kpz_0[j], am_kc2_0[j] = p0[6:11]
                    Kw_0[j], K1_0[j], K2_0[j], H_CO2_0[j], ag_ka1_0[j], ag_ka2_0[j], ag_H_0[j], dT_ref_0[j] = p0[11:19]
                    v_mol_1[j], psat_1[j], henry_1[j], h_liq_1[j], h_ig_1[j], rho_p_1[j] = p1[0:6]
                    am_kp_1[j], am_kp2_1[j], am_kc_1[j], am_kpz_1[j], am_kc2_1[j] = p1[6:11]
                    Kw_1[j], K1_1[j], K2_1[j], H_CO2_1[j], ag_ka1_1[j], ag_ka2_1[j], ag_H_1[j], dT_ref_1[j] = p1[11:19]

                eq = thermo.equilibria
                r_arr, c_arr, v_arr = column_build_jacobian_ke_numba(
                    np.ascontiguousarray(x_vec, dtype=np.float64),
                    np.ascontiguousarray(R_base, dtype=np.float64),
                    np.ascontiguousarray(peq_base, dtype=np.float64),
                    np.ascontiguousarray(hl_base, dtype=np.float64),
                    np.ascontiguousarray(hv_base, dtype=np.float64),
                    stage_log_h_guess,
                    N,
                    C,
                    B,
                    f_mat_nb,
                    np.ascontiguousarray(eff_mat, dtype=np.float64),
                    P_stage_nb,
                    H_feed_nb,
                    Q_stage_nb,
                    v_bot_nb,
                    float(H_bottom_in),
                    y_bot_nb,
                    role_code,
                    volatile_k,
                    is_inert_nb,
                    henry_H298_nb,
                    henry_ET_nb,
                    mw,
                    cat_charge,
                    app_co2_stoich,
                    el_cation_mult,
                    idx_h2o,
                    idx_co2,
                    ag_comp_idx,
                    rho_mode,
                    am_comp_idx,
                    am_forms_carb,
                    am_dh_bicarb,
                    am_dh_carb,
                    am_dh_dicarb,
                    float(eq.dh_default_bicarb),
                    float(eq.dh_phys_co2),
                    float(eq.dh_co3),
                    float(eq.cp_co2_aq),
                    ag_dh_phys,
                    ag_dh_1,
                    ag_dh_2,
                    ag_cp_aq,
                    v_mol_0,
                    psat_0,
                    henry_0,
                    h_liq_0,
                    h_ig_0,
                    rho_p_0,
                    am_kp_0,
                    am_kp2_0,
                    am_kc_0,
                    am_kpz_0,
                    am_kc2_0,
                    Kw_0,
                    K1_0,
                    K2_0,
                    H_CO2_0,
                    ag_ka1_0,
                    ag_ka2_0,
                    ag_H_0,
                    dT_ref_0,
                    v_mol_1,
                    psat_1,
                    henry_1,
                    h_liq_1,
                    h_ig_1,
                    rho_p_1,
                    am_kp_1,
                    am_kp2_1,
                    am_kc_1,
                    am_kpz_1,
                    am_kc2_1,
                    Kw_1,
                    K1_1,
                    K2_1,
                    H_CO2_1,
                    ag_ka1_1,
                    ag_ka2_1,
                    ag_H_1,
                    dT_ref_1,
                    float(F_scale),
                    float(T_scale),
                    float(H_scale),
                    bool(has_cond),
                    cond_T_nb,
                    bool(has_reb),
                    reb_spec_code,
                    reb_temp_nb,
                    co2_idx_nb,
                    amine_idx_nb,
                    target_ll_nb,
                )
                return sparse.csc_matrix((v_arr, (r_arr, c_arr)), shape=(N * B, N * B))

            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []

            for color in range(3):
                perturbed_stages = [j for j in range(N) if j % 3 == color]
                if not perturbed_stages:
                    continue
                for k in range(B):
                    x_pert = x_vec.copy()
                    eps_by_stage: dict[int, float] = {}
                    for j in perturbed_stages:
                        idx = j * B + k
                        if k == 2 * C:
                            eps = 1.0e-4
                        else:
                            eps = max(1.0e-6 * F_scale, 1.0e-5 * abs(x_vec[idx]))
                        x_pert[idx] += eps
                        eps_by_stage[j] = eps

                    # Evaluate stage thermo ONLY on perturbed stages
                    peq_p = peq_base.copy()
                    hl_p = hl_base.copy()
                    hv_p = hv_base.copy()
                    affected_stages: set[int] = set()
                    is_vapor_pert = C <= k < 2 * C
                    for j in perturbed_stages:
                        l_j, v_j, T_j = unpack_stage(x_pert, j)
                        if is_vapor_pert:
                            if use_ke_numba:
                                T_safe_j = max(250.0, min(float(T_j), 550.0))
                                hv_p[j] = float(
                                    np.dot(v_j, thermo._get_numba_t_pack(T_safe_j)[4])
                                )
                            else:
                                hv_p[j] = thermo.vapor_enthalpy(
                                    T_j, {comps[i]: float(v_j[i]) for i in range(C)}
                                )
                        else:
                            peq, hl, hv = eval_stage_thermo(l_j, v_j, T_j, stage_idx=j)
                            peq_p[j] = peq
                            hl_p[j] = hl
                            hv_p[j] = hv
                        affected_stages.add(j)
                        if j > 0:
                            affected_stages.add(j - 1)
                        if j < N - 1:
                            affected_stages.add(j + 1)

                    R_pert = compute_residuals(
                        x_pert, peq_p, hl_p, hv_p, stages_subset=sorted(affected_stages)
                    )

                    # Each affected stage s has at most one perturbed neighbor in {s-1, s, s+1}
                    for s in affected_stages:
                        src_j = None
                        if (s - 1) % 3 == color and s - 1 >= 0:
                            src_j = s - 1
                        elif s % 3 == color:
                            src_j = s
                        elif (s + 1) % 3 == color and s + 1 < N:
                            src_j = s + 1
                        if src_j is None:
                            continue
                        eps = eps_by_stage[src_j]
                        col_idx = src_j * B + k
                        diff = (
                            R_pert[s * B : (s + 1) * B] - R_base[s * B : (s + 1) * B]
                        ) / eps
                        nz = np.nonzero(np.abs(diff) > 1.0e-15)[0]
                        for r_loc in nz:
                            rows.append(s * B + int(r_loc))
                            cols.append(col_idx)
                            vals.append(float(diff[r_loc]))

            return sparse.csc_matrix((vals, (rows, cols)), shape=(N * B, N * B))

        # --- Damped Newton-Raphson Solver Helper ---
        max_iter = int(self.params.get("max_iter", 60))
        tol = float(self.params.get("tol", 1.0e-7))

        def run_newton_mesh(x_init: np.ndarray, allow_last_warm: bool) -> tuple[
            np.ndarray, np.ndarray, list[dict[str, float]], np.ndarray, np.ndarray, bool, int, float
        ]:
            last_x = getattr(self, "_last_X", None) if allow_last_warm else None
            if last_x is not None and len(last_x) == len(x_init):
                R_w, peq_w, hl_w, hv_w = eval_all_stages(last_x)
                norm_w = float(np.linalg.norm(R_w, ord=2))
                if norm_w < 0.5:
                    x_loc = last_x.copy()
                    R_loc, peq_loc, hl_loc, hv_loc, norm_loc = R_w, peq_w, hl_w, hv_w, norm_w
                else:
                    x_loc = x_init.copy()
                    R_loc, peq_loc, hl_loc, hv_loc = eval_all_stages(x_loc)
                    norm_loc = float(np.linalg.norm(R_loc, ord=2))
                    if norm_w < norm_loc:
                        x_loc = last_x.copy()
                        R_loc, peq_loc, hl_loc, hv_loc, norm_loc = R_w, peq_w, hl_w, hv_w, norm_w
            else:
                x_loc = x_init.copy()
                R_loc, peq_loc, hl_loc, hv_loc = eval_all_stages(x_loc)
                norm_loc = float(np.linalg.norm(R_loc, ord=2))

            conv_loc = False
            it_loc = 0
            cached_lu = None
            reuse_count = 0

            for it in range(1, max_iter + 1):
                it_loc = it
                max_abs_R = float(np.max(np.abs(R_loc)))
                if max_abs_R < tol and norm_loc < tol * np.sqrt(len(R_loc)):
                    conv_loc = True
                    break

                prev_norm_step = norm_loc
                J = None
                used_cached = False
                if cached_lu is not None and reuse_count < 2:
                    try:
                        dx = cached_lu.solve(-R_loc)
                        if not np.all(np.isfinite(dx)):
                            raise ValueError("Non-finite Shamanskii step")
                        used_cached = True
                        reuse_count += 1
                    except Exception:
                        cached_lu = None
                        reuse_count = 0

                if not used_cached:
                    J = build_jacobian(x_loc, R_loc, peq_loc, hl_loc, hv_loc)
                    reuse_count = 0
                    try:
                        cached_lu = splu(J)
                        dx = cached_lu.solve(-R_loc)
                        if not np.all(np.isfinite(dx)):
                            raise ValueError("Non-finite Newton step")
                    except Exception:
                        cached_lu = None
                        JTJ = J.T @ J + 1.0e-4 * sparse.eye(N * B, format="csc")
                        dx = spsolve(JTJ, -(J.T @ R_loc))

                dT = dx[2 * C :: B]
                max_dT = float(np.max(np.abs(dT))) if len(dT) > 0 else 0.0
                alpha_max = 1.0
                if max_dT > 15.0:
                    alpha_max = min(alpha_max, 15.0 / max_dT)

                for idx in range(N * B):
                    if idx % B == 2 * C:
                        continue
                    if x_loc[idx] > 1.0e-5 * F_scale and dx[idx] < 0.0:
                        if x_loc[idx] + alpha_max * dx[idx] < 0.0:
                            alpha_max = min(alpha_max, 0.95 * x_loc[idx] / (-dx[idx]))

                alpha = max(1.0e-4, alpha_max)
                accepted = False
                best_X = x_loc
                best_state = (R_loc, peq_loc, hl_loc, hv_loc)
                best_norm = norm_loc

                for _ in range(12):
                    X_trial = x_loc + alpha * dx
                    for j in range(N):
                        off = j * B
                        X_trial[off : off + 2 * C] = np.maximum(0.0, X_trial[off : off + 2 * C])
                        X_trial[off + 2 * C] = max(250.0, min(550.0, X_trial[off + 2 * C]))

                    R_t, peq_t, hl_t, hv_t = eval_all_stages(X_trial)
                    norm_t = float(np.linalg.norm(R_t, ord=2))
                    if norm_t < best_norm:
                        best_X = X_trial
                        best_state = (R_t, peq_t, hl_t, hv_t)
                        best_norm = norm_t
                    if norm_t < norm_loc * (1.0 - 1.0e-4 * alpha):
                        x_loc = X_trial
                        R_loc, peq_loc, hl_loc, hv_loc = R_t, peq_t, hl_t, hv_t
                        norm_loc = norm_t
                        accepted = True
                        break
                    alpha *= 0.5

                if accepted and norm_loc < 0.25 * prev_norm_step and alpha >= 0.5:
                    pass  # Keep cached_lu eligible for up to 2 Shamanskii reuses
                else:
                    cached_lu = None
                    reuse_count = 0

                if not accepted:
                    if best_norm < norm_loc:
                        x_loc = best_X
                        R_loc, peq_loc, hl_loc, hv_loc = best_state
                        norm_loc = best_norm
                    else:
                        if J is None:
                            J = build_jacobian(x_loc, R_loc, peq_loc, hl_loc, hv_loc)
                        JTJ = J.T @ J + 1.0e-2 * sparse.eye(N * B, format="csc")
                        dx_lm = spsolve(JTJ, -(J.T @ R_loc))
                        for a_lm in (0.5, 0.1, 0.02):
                            X_trial = x_loc + a_lm * dx_lm
                            for j in range(N):
                                off = j * B
                                X_trial[off : off + 2 * C] = np.maximum(0.0, X_trial[off : off + 2 * C])
                                X_trial[off + 2 * C] = max(250.0, min(550.0, X_trial[off + 2 * C]))
                            R_t, peq_t, hl_t, hv_t = eval_all_stages(X_trial)
                            norm_t = float(np.linalg.norm(R_t, ord=2))
                            if norm_t < norm_loc:
                                x_loc, R_loc, peq_loc, hl_loc, hv_loc, norm_loc = (
                                    X_trial,
                                    R_t,
                                    peq_t,
                                    hl_t,
                                    hv_t,
                                    norm_t,
                                )
                                accepted = True
                                break
                        if not accepted:
                            break

            if not conv_loc and float(np.max(np.abs(R_loc))) < max(tol * 20.0, 1.0e-5):
                conv_loc = True
            return x_loc, R_loc, peq_loc, hl_loc, hv_loc, conv_loc, it_loc, norm_loc

        rate_infos: list[dict[str, Any]] | None = None
        outer_iters_done = 0

        if not isinstance(stage_model, RateBasedStageModel):
            X, R, peq_curr, hl_curr, hv_curr, converged, iters_done, norm_R = run_newton_mesh(
                X, allow_last_warm=True
            )
        else:
            last_eff = getattr(self, "_last_eff_mat", None)
            if last_eff is not None and last_eff.shape == eff_mat.shape:
                eff_mat[:] = last_eff
            n_active = max(1, N - (1 if has_cond else 0) - (1 if has_reb else 0))
            converged = False
            iters_done = 0
            for outer_it in range(6):
                outer_iters_done = outer_it + 1
                X, R, peq_curr, hl_curr, hv_curr, conv_in, it_in, norm_R = run_newton_mesh(
                    X, allow_last_warm=True
                )
                iters_done += it_in

                eff_calc = eff_mat.copy()
                infos_curr: list[dict[str, Any]] = []
                for j in range(N):
                    is_c = has_cond and (j == 0)
                    is_r = has_reb and (j == N - 1)
                    l_j, v_j, T_j = unpack_stage(X, j)
                    l_dict = {comps[i]: float(l_j[i]) for i in range(C)}
                    v_dict = {comps[i]: float(v_j[i]) for i in range(C)}
                    spec_j = thermo.speciate(T_j, l_dict)
                    info_j = stage_model.evaluate_stage(
                        j,
                        n_active,
                        l_dict,
                        v_dict,
                        T_j,
                        float(P_stage[j]),
                        spec_j,
                        thermo,
                        is_condenser=is_c,
                        is_reboiler=is_r,
                    )
                    infos_curr.append(info_j)
                    e_map = info_j["murphree_eff"]
                    for i, comp in enumerate(comp_objs):
                        if not is_c and not is_r and comp.volatile and not _is_phys_inert(comp):
                            eff_calc[j, i] = float(e_map.get(comp.name, 1.0))

                rate_infos = infos_curr
                max_dE = float(np.max(np.abs(eff_calc - eff_mat)))

                if stage_model.update_pressure_drop and not has_reb:
                    p_cum = P_top
                    for j in range(N):
                        P_stage[j] = p_cum
                        p_cum += float(infos_curr[j]["dP_stage_Pa"])

                if conv_in and max_dE < 1.0e-3:
                    converged = True
                    eff_mat[:] = eff_calc
                    self._last_eff_mat = eff_mat.copy()
                    break

                relax = 0.85 if outer_it == 0 else 0.80
                eff_mat[:] = relax * eff_calc + (1.0 - relax) * eff_mat
                converged = conv_in

        if not converged:
            max_abs_R = float(np.max(np.abs(R)))
            self.warnings.append(
                f"Column '{self.name}' reached max residual {max_abs_R:.2e} after {iters_done} iterations."
            )

        if converged:
            self._last_X = X.copy()
            if isinstance(stage_model, RateBasedStageModel):
                self._last_eff_mat = eff_mat.copy()

        # --- Extract converged stage profiles and outlet streams ---
        l0, v0, T0 = unpack_stage(X, 0)
        l_bot, v_bot, T_bot = unpack_stage(X, N - 1)

        v0_dict = {comps[i]: float(v0[i]) for i in range(C)}
        l_bot_dict = {comps[i]: float(l_bot[i]) for i in range(C)}

        res_v = thermo.flash_PH(float(P_stage[0]), float(hv_curr[0]), v0_dict, T_guess=T0)
        res_l = thermo.flash_PH(float(P_stage[N - 1]), float(hl_curr[N - 1]), l_bot_dict, T_guess=T_bot)

        vapor_out = MaterialStream(
            name=f"{self.name}_vapor_out",
            T=res_v.T,
            P=float(P_stage[0]),
            molar_flows=v0_dict,
        )
        liquid_out = MaterialStream(
            name=f"{self.name}_liquid_out",
            T=res_l.T,
            P=float(P_stage[N - 1]),
            molar_flows=l_bot_dict,
        )
        thermo.apply_flash_to_stream(vapor_out, res_v)
        thermo.apply_flash_to_stream(liquid_out, res_l)

        # Compute condenser and reboiler heat duties directly from stage enthalpy balances
        Q_cond = 0.0
        if has_cond:
            _, v1, _ = unpack_stage(X, 1)
            Q_cond = float(hl_curr[0] + hv_curr[0] - hv_curr[1] - H_feed[0])

        Q_reb = float(Q_stage[N - 1])
        if has_reb and reb_spec != "duty":
            l_above_bot, _, _ = unpack_stage(X, N - 2)
            Q_reb = float(hl_curr[N - 1] + hv_curr[N - 1] - hl_curr[N - 2] - H_feed[N - 1])

        profiles: list[dict[str, Any]] = []
        max_T_C = -1.0e9
        for j in range(N):
            l_j, v_j, T_j = unpack_stage(X, j)
            l_dict = {comps[i]: float(l_j[i]) for i in range(C)}
            spec_j = thermo.speciate(T_j, l_dict)
            L_j = float(np.sum(l_j))
            V_j = float(np.sum(v_j))
            y_co2 = float(v_j[co2_idx] / V_j) if (co2_idx is not None and V_j > 1e-12) else 0.0
            h2o_idx_loc = comp_idx.get("H2O")
            y_h2o = (
                float(v_j[h2o_idx_loc] / V_j)
                if (h2o_idx_loc is not None and V_j > 1e-12)
                else 0.0
            )
            T_c = float(K_to_C(T_j))
            max_T_C = max(max_T_C, T_c)
            row_prof: dict[str, Any] = {
                "stage": j + 1,
                "T_K": float(T_j),
                "T_C": T_c,
                "P_bar": float(P_stage[j] * 1.0e-5),
                "L_mol_s": L_j,
                "V_mol_s": V_j,
                "co2_loading": spec_j.co2_loading,
                "y_CO2": y_co2,
                "y_H2O": y_h2o,
                "pH": float(spec_j.pH),
            }
            if rate_infos is not None:
                r_j = rate_infos[j]
                row_prof.update(
                    {
                        "E_MV_CO2": float(r_j["murphree_eff"].get("CO2", 1.0)),
                        "dP_stage_Pa": float(r_j["dP_stage_Pa"]),
                        "dP_Pa_m": float(r_j["dP_Pa_m"]),
                        "flooding_pct": float(r_j["flooding_pct"]),
                        "Ha": float(r_j["Ha"]),
                        "E_enhancement": float(r_j["E_enhancement"]),
                        "k_G_m_s": float(r_j["k_G_m_s"]),
                        "k_L_m_s": float(r_j["k_L_m_s"]),
                        "a_e_m2_m3": float(r_j["a_e_m2_m3"]),
                        "holdup": float(r_j["holdup"]),
                        "HETP_equiv_m": r_j["HETP_equiv_m"],
                        "weeping": bool(r_j["weeping"]),
                        "gas_flow_kg_s": float(r_j.get("gas_flow_kg_s", 0.0)),
                        "flood_gas_flow_kg_s": r_j.get("flood_gas_flow_kg_s"),
                        "design_max_gas_flow_kg_s": r_j.get("design_max_gas_flow_kg_s"),
                        "weep_gas_flow_kg_s": r_j.get("weep_gas_flow_kg_s"),
                    }
                )
            profiles.append(row_prof)

        hydraulics: dict[str, Any] | None = None
        if isinstance(stage_model, RateBasedStageModel) and rate_infos is not None:
            active_pairs = [
                (j + 1, rate_infos[j])
                for j in range(N)
                if not ((has_cond and j == 0) or (has_reb and j == N - 1))
            ]
            active_infos = [r for _, r in active_pairs]
            total_dp_pa = float(sum(r["dP_stage_Pa"] for r in active_infos))
            if active_pairs:
                peak_stage, peak_info = max(active_pairs, key=lambda pair: float(pair[1]["flooding_pct"]))
                max_flood = float(peak_info["flooding_pct"])
                gas_at_peak = float(peak_info.get("gas_flow_kg_s", 0.0))
                flood_gas_kg_s = peak_info.get("flood_gas_flow_kg_s")
                design_max_gas_kg_s = peak_info.get("design_max_gas_flow_kg_s")
                min_gas_kg_s = float(min(float(r.get("gas_flow_kg_s", 0.0)) for r in active_infos))
                weep_vals = [
                    float(r["weep_gas_flow_kg_s"])
                    for r in active_infos
                    if r.get("weep_gas_flow_kg_s") is not None
                ]
                weep_gas_kg_s = float(max(weep_vals)) if weep_vals else None
            else:
                peak_stage = None
                max_flood = 0.0
                gas_at_peak = 0.0
                flood_gas_kg_s = None
                design_max_gas_kg_s = None
                min_gas_kg_s = 0.0
                weep_gas_kg_s = None

            turndown_ratio = (
                float(design_max_gas_kg_s / weep_gas_kg_s)
                if (design_max_gas_kg_s is not None and weep_gas_kg_s is not None and weep_gas_kg_s > 1.0e-9)
                else None
            )

            avg_emv = float(
                np.mean([r["murphree_eff"].get("CO2", 1.0) for r in active_infos])
            ) if active_infos else 1.0
            avg_ha = float(np.mean([r["Ha"] for r in active_infos])) if active_infos else 0.0
            avg_enh = (
                float(np.mean([r["E_enhancement"] for r in active_infos])) if active_infos else 1.0
            )
            hetps = [r["HETP_equiv_m"] for r in active_infos if r["HETP_equiv_m"] is not None]
            eff_hetp = float(np.mean(hetps)) if hetps else None
            weep_stages = [
                j + 1
                for j, r in enumerate(rate_infos)
                if r.get("weeping") and not ((has_cond and j == 0) or (has_reb and j == N - 1))
            ]

            danger_zones: list[str] = []
            if max_flood >= 100.0:
                hydraulic_status = "DANGER"
                danger_zones.append(
                    f"FLOODING DANGER ({max_flood:.1f}% at stage {peak_stage}): "
                    f"G={gas_at_peak:.3f} kg/s >= flood={flood_gas_kg_s:.3f} kg/s "
                    f"(safe <= {design_max_gas_kg_s:.3f} kg/s)"
                    if (flood_gas_kg_s is not None and design_max_gas_kg_s is not None)
                    else f"FLOODING DANGER ({max_flood:.1f}% at stage {peak_stage})"
                )
            elif max_flood >= 80.0:
                hydraulic_status = "WARNING"
                danger_zones.append(
                    f"HIGH FLOODING ({max_flood:.1f}% at stage {peak_stage}): "
                    f"G={gas_at_peak:.3f} kg/s > safe 80%={design_max_gas_kg_s:.3f} kg/s "
                    f"(flood={flood_gas_kg_s:.3f} kg/s)"
                    if (flood_gas_kg_s is not None and design_max_gas_kg_s is not None)
                    else f"HIGH FLOODING ({max_flood:.1f}% at stage {peak_stage})"
                )
            else:
                hydraulic_status = "OK"

            if weep_stages:
                if hydraulic_status == "OK":
                    hydraulic_status = "WARNING"
                danger_zones.append(
                    f"WEEPING at stages {weep_stages}: "
                    f"G_min={min_gas_kg_s:.3f} kg/s < weep_limit={weep_gas_kg_s:.3f} kg/s"
                    if weep_gas_kg_s is not None
                    else f"WEEPING at stages {weep_stages}"
                )

            hydraulics = {
                "internals_type": stage_model.internals_type,
                "spec_id": stage_model.spec_id,
                "diameter_m": stage_model.diameter_m,
                "height_m": stage_model.height_m if stage_model.internals_type == "packing" else None,
                "foaming_factor": stage_model.foaming_factor,
                "outer_iterations": outer_iters_done,
                "total_dP_Pa": total_dp_pa,
                "total_dP_kPa": total_dp_pa * 1.0e-3,
                "max_flooding_pct": max_flood,
                "peak_flood_stage": peak_stage,
                "gas_flow_at_peak_kg_s": gas_at_peak,
                "flood_gas_flow_kg_s": flood_gas_kg_s,
                "design_max_gas_flow_kg_s": design_max_gas_kg_s,
                "min_gas_flow_kg_s": min_gas_kg_s,
                "weep_gas_flow_kg_s": weep_gas_kg_s,
                "turndown_ratio": turndown_ratio,
                "hydraulic_status": hydraulic_status,
                "danger_zones": danger_zones,
                "avg_E_MV_CO2": avg_emv,
                "avg_Ha": avg_ha,
                "avg_E_enhancement": avg_enh,
                "effective_HETP_m": eff_hetp,
                "weeping_stages": weep_stages,
            }
            if max_flood > 80.0:
                self.warnings.append(
                    f"Column '{self.name}' peak flooding is {max_flood:.1f}% (> 80%); consider increasing diameter_m."
                )
            if weep_stages:
                self.warnings.append(
                    f"Column '{self.name}' tray weeping detected at stages {weep_stages}."
                )

        # Column-level CO2 KPIs
        co2_in_total = 0.0
        if co2_idx is not None:
            if liq_feed is not None:
                co2_in_total += max(0.0, liq_feed.molar_flows.get("CO2", 0.0))
            if liq_feed_2 is not None:
                co2_in_total += max(0.0, liq_feed_2.molar_flows.get("CO2", 0.0))
            if vap_feed is not None:
                co2_in_total += max(0.0, vap_feed.molar_flows.get("CO2", 0.0))

        co2_capture_rate = None
        if vap_feed is not None and not has_reb:
            co2_gas_in = max(0.0, vap_feed.molar_flows.get("CO2", 0.0))
            co2_gas_out = max(0.0, vapor_out.molar_flows.get("CO2", 0.0))
            if co2_gas_in > 1.0e-12:
                co2_capture_rate = max(0.0, min(1.0, (co2_gas_in - co2_gas_out) / co2_gas_in))

        interior_start = 1 if has_cond else 0
        interior_end = (N - 1) if has_reb else N
        Q_intercool = float(sum(Q_stage[interior_start:interior_end]))
        total_stage_duty = float(Q_cond + Q_reb + Q_intercool)

        rich_loading_val = liquid_out.co2_loading if not has_reb else None
        if has_reb:
            if liq_feed is not None and liq_feed_2 is not None:
                if co2_idx is not None and amine_indices:
                    tot_co2_liq = max(0.0, liq_feed.molar_flows.get("CO2", 0.0)) + max(
                        0.0, liq_feed_2.molar_flows.get("CO2", 0.0)
                    )
                    tot_am_liq = sum(
                        max(0.0, liq_feed.molar_flows.get(comps[idx], 0.0))
                        + max(0.0, liq_feed_2.molar_flows.get(comps[idx], 0.0))
                        for idx in amine_indices
                    )
                    rich_loading_val = (
                        (tot_co2_liq / tot_am_liq)
                        if tot_am_liq > 1.0e-12
                        else liq_feed.co2_loading
                    )
                else:
                    rich_loading_val = liq_feed.co2_loading
            elif liq_feed is not None:
                rich_loading_val = liq_feed.co2_loading
            elif liq_feed_2 is not None:
                rich_loading_val = liq_feed_2.co2_loading

        self.results = {
            "converged": converged,
            "iterations": iters_done,
            "residual_norm": norm_R,
            "max_residual": float(np.max(np.abs(R))),
            "n_stages": N,
            "has_condenser": has_cond,
            "has_reboiler": has_reb,
            "Q_cond_W": Q_cond,
            "Q_reb_W": Q_reb,
            "Q_intercool_W": Q_intercool,
            "duty_W": total_stage_duty,
            "max_T_C": max_T_C,
            "top_T_C": float(K_to_C(T0)),
            "bottom_T_C": float(K_to_C(T_bot)),
            "lean_loading": (
                primary_liq.co2_loading
                if (primary_liq is not None and not has_reb)
                else liquid_out.co2_loading
            ),
            "rich_loading": rich_loading_val,
            "co2_capture_rate": co2_capture_rate,
            "stage_model": "rate_based" if isinstance(stage_model, RateBasedStageModel) else "equilibrium",
            "hydraulics": hydraulics,
            "profiles": profiles,
        }
        return {"vapor_out": vapor_out, "liquid_out": liquid_out}


class Absorber(Column):
    """Convenience subclass for gas-liquid chemical absorption columns."""

    unit_type = "Absorber"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        stage_model: StageModel | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "n_stages": 10,
            "P_top": 101000.0,
            "P_bot": 105000.0,
            "has_condenser": False,
            "has_reboiler": False,
            "liquid_feed_stage": 0,
            "stage_model": "equilibrium",
            "internals": None,
            "murphree_eff": {"CO2": 0.30, "H2S": 0.60, "SO2": 0.85, "H2O": 0.90, "MEA": 0.90},
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, stage_model=stage_model)


class Stripper(Column):
    """Convenience subclass for thermally regenerated solvent stripping columns."""

    unit_type = "Stripper"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        stage_model: StageModel | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "n_stages": 8,
            "P_top": 180000.0,
            "P_bot": 190000.0,
            "has_condenser": True,
            "condenser_temp": C_to_K(40.0),
            "has_reboiler": True,
            "reboiler_spec": "duty",
            "reboiler_duty": 1.85e6,
            "reboiler_temp": C_to_K(120.0),
            "target_lean_loading": 0.24,
            "liquid_feed_stage": 1,
            "stage_model": "equilibrium",
            "internals": None,
            "murphree_eff": {"CO2": 0.70, "H2S": 0.80, "H2O": 0.95, "MEA": 0.95},
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, stage_model=stage_model)
