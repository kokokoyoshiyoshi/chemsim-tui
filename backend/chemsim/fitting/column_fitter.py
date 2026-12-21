"""Reverse-fit column Murphree efficiencies from external simulator or pilot plant outputs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares

from chemsim.core import MaterialStream, C_to_K, bar_to_Pa, get_component
from chemsim.fitting.parsers import normalize_points
from chemsim.thermo import KentEisenbergPackage, get_system, list_systems
from chemsim.units import Absorber


def fit_column_murphree_efficiency(
    system_id: str | None = None,
    n_stages: int = 10,
    P_top_bar: float = 1.01,
    P_bot_bar: float = 1.05,
    flue_gas: dict[str, Any] | None = None,
    lean_solvent: dict[str, Any] | None = None,
    target_capture_pct: float | None = None,
    stage_profile: list[dict[str, Any]] | None = None,
    stage_profile_csv: str | None = None,
    fit_h2o_eff: bool = False,
) -> dict[str, Any]:
    """Back-calculate Murphree vapor efficiencies E_MV matching target capture / stage profiles."""
    if system_id is None:
        systems = list_systems()
        if not systems:
            raise KeyError("No chemical systems loaded.")
        system_id = systems[0].id
    system = get_system(system_id)
    thermo = KentEisenbergPackage(system)

    fg_cfg = flue_gas or {
        "T_C": 40.0,
        "P_bar": P_bot_bar,
        "molar_flows": {"N2": 77.0, "CO2": 12.0, "H2O": 6.0, "O2": 5.0},
    }
    if lean_solvent is not None:
        ls_cfg = lean_solvent
    else:
        amine_name = system.primary_amine or (
            system.amines[0].component_name if system.amines else None
        )
        ls_flows_default: dict[str, float] = {"H2O": 356.0, "CO2": 10.8}
        if amine_name is not None:
            wt = system.default_solvent_wt_frac
            mw_am = get_component(amine_name).mw
            mw_w = get_component("H2O").mw
            n_am = 45.0
            n_w = n_am * mw_am * (1.0 - wt) / (wt * mw_w)
            forms_carb = any(
                a.component_name == amine_name and a.forms_carbamate
                for a in system.amines
            )
            ls_flows_default = {
                "H2O": n_w,
                amine_name: n_am,
                "CO2": (0.24 if forms_carb else 0.12) * n_am,
            }
        ls_cfg = {
            "T_C": 40.0,
            "P_bar": P_top_bar + 0.09,
            "molar_flows": ls_flows_default,
        }

    fg_flows = {c: float(fg_cfg.get("molar_flows", {}).get(c, 0.0)) for c in system.components}
    ls_flows = {c: float(ls_cfg.get("molar_flows", {}).get(c, 0.0)) for c in system.components}

    flue_stream = MaterialStream(
        name="FlueGas",
        T=C_to_K(float(fg_cfg.get("T_C", 40.0))),
        P=bar_to_Pa(float(fg_cfg.get("P_bar", P_bot_bar))),
        molar_flows=fg_flows,
    )
    lean_stream = MaterialStream(
        name="LeanSolvent",
        T=C_to_K(float(ls_cfg.get("T_C", 40.0))),
        P=bar_to_Pa(float(ls_cfg.get("P_bar", P_top_bar + 0.05))),
        molar_flows=ls_flows,
    )
    thermo.update_stream(flue_stream)
    thermo.update_stream(lean_stream)

    parsed_profile: list[dict[str, float]] = []
    if (stage_profile_csv and stage_profile_csv.strip()) or stage_profile:
        parsed_profile = normalize_points(stage_profile, stage_profile_csv)

    if target_capture_pct is None and not parsed_profile:
        raise ValueError("Provide target_capture_pct and/or stage_profile data to fit.")

    base_eff: dict[str, float] = {"CO2": 0.30, "H2S": 0.60, "H2O": 0.90}
    for a in system.amines:
        base_eff[a.component_name] = 0.90

    ab = Absorber(
        "FitAbsorber",
        {
            "n_stages": n_stages,
            "P_top": bar_to_Pa(P_top_bar),
            "P_bot": bar_to_Pa(P_bot_bar),
            "murphree_eff": dict(base_eff),
        },
    )

    def run_for_eff(eff_co2: float, eff_h2o: float = 0.90) -> dict[str, Any]:
        eff_map = dict(base_eff)
        eff_map["CO2"] = float(eff_co2)
        eff_map["H2O"] = float(eff_h2o)
        ab.params["murphree_eff"] = eff_map
        ab.solve({"liquid_feed": lean_stream, "vapor_feed": flue_stream}, thermo)
        return ab.results

    # Fast 1D root-find if only capture rate is specified
    if target_capture_pct is not None and not parsed_profile and not fit_h2o_eff:
        target_frac = target_capture_pct / 100.0
        res_lo = run_for_eff(0.05)
        res_hi = run_for_eff(1.0)
        cap_lo = float(res_lo.get("co2_capture_rate") or 0.0)
        cap_hi = float(res_hi.get("co2_capture_rate") or 0.0)
        if target_frac <= cap_lo:
            best_co2 = 0.05
        elif target_frac >= cap_hi:
            best_co2 = 1.0
        else:
            best_co2 = float(
                brentq(
                    lambda e: float(run_for_eff(e).get("co2_capture_rate") or 0.0) - target_frac,
                    0.05,
                    1.0,
                    xtol=1.0e-3,
                    maxiter=20,
                )
            )
        best_h2o = 0.90
    else:
        def residuals(x: np.ndarray) -> np.ndarray:
            e_co2 = float(x[0])
            e_h2o = float(x[1]) if fit_h2o_eff else 0.90
            res = run_for_eff(e_co2, e_h2o)
            errs: list[float] = []
            if target_capture_pct is not None:
                cap_pct = float((res.get("co2_capture_rate") or 0.0) * 100.0)
                errs.append((cap_pct - target_capture_pct) / 5.0)
            profiles = res.get("profiles", [])
            prof_by_stage = {int(p["stage"]): p for p in profiles}
            for row in parsed_profile:
                stg = int(round(row.get("stage", 0)))
                if stg in prof_by_stage:
                    p = prof_by_stage[stg]
                    if "T_C" in row:
                        errs.append((p["T_C"] - row["T_C"]) / 5.0)
                    if "y_CO2" in row:
                        errs.append((p["y_CO2"] - row["y_CO2"]) / 0.02)
            return np.array(errs if errs else [0.0], dtype=float)

        if fit_h2o_eff:
            sol = least_squares(
                residuals,
                x0=np.array([0.30, 0.90]),
                bounds=(np.array([0.05, 0.10]), np.array([1.0, 1.0])),
                diff_step=0.02,
                max_nfev=25,
            )
            best_co2, best_h2o = float(sol.x[0]), float(sol.x[1])
        else:
            sol = least_squares(
                residuals,
                x0=np.array([0.30]),
                bounds=(np.array([0.05]), np.array([1.0])),
                diff_step=0.02,
                max_nfev=20,
            )
            best_co2, best_h2o = float(sol.x[0]), 0.90

    final_res = run_for_eff(best_co2, best_h2o)
    pred_capture = float((final_res.get("co2_capture_rate") or 0.0) * 100.0)

    profiles = final_res.get("profiles", [])
    exp_by_stage = {int(round(r["stage"])): r for r in parsed_profile if "stage" in r}

    t_errs = []
    stage_comp = []
    for p in profiles:
        stg = int(p["stage"])
        exp_r = exp_by_stage.get(stg, {})
        t_exp = exp_r.get("T_C")
        if t_exp is not None:
            t_errs.append(p["T_C"] - t_exp)
        stage_comp.append(
            {
                "stage": stg,
                "T_calc_C": float(p["T_C"]),
                "T_exp_C": float(t_exp) if t_exp is not None else None,
                "y_CO2_calc": float(p["y_CO2"]),
                "y_CO2_exp": float(exp_r["y_CO2"]) if "y_CO2" in exp_r else None,
            }
        )

    rmse_t = float(np.sqrt(np.mean(np.square(t_errs)))) if t_errs else None
    fitted_eff = dict(base_eff)
    fitted_eff["CO2"] = best_co2
    fitted_eff["H2O"] = best_h2o

    return {
        "system_id": system_id,
        "murphree_eff": fitted_eff,
        "predicted_capture_pct": pred_capture,
        "target_capture_pct": target_capture_pct,
        "capture_err_pct": (pred_capture - target_capture_pct) if target_capture_pct is not None else None,
        "rmse_T_C": rmse_t,
        "stage_comparison": stage_comp,
    }
