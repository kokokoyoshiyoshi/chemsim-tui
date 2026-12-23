"""Nonlinear Kent-Eisenberg parameter fitter for experimental CO2-amine VLE data."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from chemsim.core.components import COMPONENT_DATABANK, AmineSpec, ChemicalSystem, Component, get_component
from chemsim.core.units import R_GAS, C_to_K
from chemsim.fitting.parsers import normalize_points
from chemsim.fitting.statistics import compute_regression_statistics
from chemsim.thermo.kent_eisenberg import KentEisenbergPackage


def fit_vle_kent_eisenberg(
    amine_name: str,
    mw_g_mol: float,
    forms_carbamate: bool,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    default_wt_frac: float = 0.30,
    density_params: tuple[float, float] = (1000.0, -0.75),
    fixed_protonation_lnK: tuple[float, float, float, float] | None = None,
    equilibria_id: str = "default",
) -> dict[str, Any]:
    """Fit Kent-Eisenberg protonation and carbamate equilibrium parameters to VLE data.

    Fits centered van 't Hoff parameters ``ln K = c0 + c1*(1/T - 1/T0)`` on log-pressure
    residuals ``ln(P_calc / P_exp)`` and returns uncentered ``(A, B, 0.0, 0.0)``
    compatible with ``AmineSpec``.
    """
    rows = normalize_points(
        points, csv_text, mw_g_mol=mw_g_mol, default_wt_frac=default_wt_frac
    )
    if len(rows) < 2:
        raise ValueError("At least 2 VLE data points are required for fitting.")

    valid_rows = []
    for r in rows:
        if "T_K" not in r or "alpha" not in r or "P_Pa" not in r:
            raise ValueError(
                "Each VLE row must include temperature (T_C/T_K), loading (alpha), and pressure (P_CO2_kPa/P_Pa)."
            )
        if r["P_Pa"] <= 0.0 or r["alpha"] <= 0.0:
            continue
        wt = float(r.get("wt_frac", default_wt_frac))
        if not (0.0 < wt < 1.0):
            raise ValueError(f"Invalid solvent wt_frac={wt}; expected strictly between 0 and 1.")
        valid_rows.append(
            {
                "T_K": float(r["T_K"]),
                "T_C": float(r["T_C"]),
                "wt_frac": wt,
                "alpha": float(r["alpha"]),
                "P_Pa": float(r["P_Pa"]),
                "P_kPa": float(r["P_kPa"]),
            }
        )

    if len(valid_rows) < 2:
        raise ValueError("Need at least 2 positive-pressure, positive-loading VLE points.")

    mw_kg_mol = mw_g_mol * 1.0e-3
    mw_h2o = get_component("H2O").mw

    temp_comp = Component(
        name=amine_name,
        formula=amine_name,
        mw=mw_kg_mol,
        role="amine",
        volatile=True,
        cp_ig_coeffs=(15.0, 0.40, -2.2e-4, 5.0e-8),
        cp_liq_coeffs=(200.0, 0.30),
        dh_vap_ref=62000.0,
        psat_model="dippr101",
        psat_params=(155.0, -14000.0, -18.5, 0.0),
        density_model="linear",
        density_params=density_params,
    )

    # Precompute apparent liquid molar flows (1 kg solvent basis) for each data point
    data_flows: list[dict[str, float]] = []
    for r in valid_rows:
        n_amine = r["wt_frac"] / mw_kg_mol
        n_h2o = (1.0 - r["wt_frac"]) / mw_h2o
        data_flows.append(
            {
                "H2O": n_h2o,
                amine_name: n_amine,
                "CO2": r["alpha"] * n_amine,
                "N2": 0.0,
                "O2": 0.0,
            }
        )

    T_arr = np.array([r["T_K"] for r in valid_rows], dtype=float)
    P_exp = np.array([r["P_Pa"] for r in valid_rows], dtype=float)
    T0 = float(np.mean(T_arr))
    T_span = float(np.max(T_arr) - np.min(T_arr))
    single_temp = T_span < 2.0

    warnings: list[str] = []
    if single_temp:
        warnings.append(
            "Single-temperature dataset (ΔT < 2 K): temperature slope B fixed at physical default; "
            "provide >= 2 temperatures for van 't Hoff enthalpy estimation."
        )

    def make_pkg(kp_coeffs: tuple[float, float, float, float], kc_coeffs: tuple[float, float, float, float] | None) -> KentEisenbergPackage:
        amine_spec = AmineSpec(
            component_name=amine_name,
            protonation_lnK_coeffs=kp_coeffs,
            forms_carbamate=forms_carbamate,
            carbamate_lnK_coeffs=kc_coeffs,
            dh_abs_carbamate=-80000.0 if forms_carbamate else 0.0,
            dh_abs_bicarbonate=-58000.0,
        )
        sys_tmp = ChemicalSystem(
            id=f"_FIT_{amine_name}",
            name=f"Fit {amine_name}",
            description="Temporary fitting system",
            components=["H2O", "CO2", amine_name, "N2", "O2"],
            amines=[amine_spec],
            acid_gases=["CO2"],
            default_solvent_wt_frac=default_wt_frac,
            primary_amine=amine_name,
            equilibria_id=equilibria_id,
        )
        pkg = KentEisenbergPackage(sys_tmp)
        return pkg

    # Temporarily register component inside databank during evaluation, restoring cleanly afterward
    prev_comp = COMPONENT_DATABANK.get(amine_name)
    COMPONENT_DATABANK[amine_name] = temp_comp

    try:
        DEFAULT_C1_P = -5500.0
        DEFAULT_C1_C = -2500.0

        def unpack_coeffs(theta: np.ndarray) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float] | None]:
            if fixed_protonation_lnK is not None:
                kp = fixed_protonation_lnK
                if not forms_carbamate:
                    return kp, None
                if single_temp:
                    c0_c = float(theta[0])
                    c1_c = DEFAULT_C1_C
                else:
                    c0_c, c1_c = float(theta[0]), float(theta[1])
                kc = (c0_c - c1_c / T0, c1_c, 0.0, 0.0)
                return kp, kc

            if single_temp:
                c0_p = float(theta[0])
                c1_p = DEFAULT_C1_P
                kp = (c0_p - c1_p / T0, c1_p, 0.0, 0.0)
                if not forms_carbamate:
                    return kp, None
                c0_c = float(theta[1])
                c1_c = DEFAULT_C1_C
                kc = (c0_c - c1_c / T0, c1_c, 0.0, 0.0)
                return kp, kc

            c0_p, c1_p = float(theta[0]), float(theta[1])
            kp = (c0_p - c1_p / T0, c1_p, 0.0, 0.0)
            if not forms_carbamate:
                return kp, None
            c0_c, c1_c = float(theta[2]), float(theta[3])
            kc = (c0_c - c1_c / T0, c1_c, 0.0, 0.0)
            return kp, kc

        def residual_vec(theta: np.ndarray) -> np.ndarray:
            kp, kc = unpack_coeffs(theta)
            pkg = make_pkg(kp, kc)
            res = np.empty(len(valid_rows), dtype=float)
            for idx, (r, fl) in enumerate(zip(valid_rows, data_flows)):
                p_calc = max(1.0e-6, pkg.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
                res[idx] = math.log(p_calc / r["P_Pa"])
            return res

        best_sol = None
        # Build multi-start initial guesses & bounds
        if fixed_protonation_lnK is not None:
            if not forms_carbamate:
                best_theta = np.array([], dtype=float)
                kp_fit, kc_fit = fixed_protonation_lnK, None
            else:
                if single_temp:
                    starts = [np.array([-2.0]), np.array([-4.5])]
                    bounds = (np.array([-12.0]), np.array([8.0]))
                else:
                    starts = [np.array([-2.0, -3000.0]), np.array([-4.0, -2000.0])]
                    bounds = (np.array([-12.0, -8000.0]), np.array([8.0, 2000.0]))
                for x0 in starts:
                    sol = least_squares(
                        residual_vec, x0, bounds=bounds, method="trf", loss="soft_l1", f_scale=0.3, max_nfev=120
                    )
                    if best_sol is None or sol.cost < best_sol.cost:
                        best_sol = sol
                best_theta = best_sol.x
                kp_fit, kc_fit = unpack_coeffs(best_theta)
        else:
            if single_temp:
                if forms_carbamate:
                    starts = [np.array([-21.5, -2.0]), np.array([-23.0, -4.0])]
                    bounds = (np.array([-32.0, -12.0]), np.array([-13.0, 8.0]))
                else:
                    starts = [np.array([-21.5]), np.array([-19.5])]
                    bounds = (np.array([-32.0]), np.array([-13.0]))
            else:
                if forms_carbamate:
                    starts = [
                        np.array([-21.5, -5500.0, -2.0, -3000.0]),
                        np.array([-20.5, -5000.0, -4.0, -2000.0]),
                    ]
                    bounds = (
                        np.array([-32.0, -9500.0, -12.0, -8000.0]),
                        np.array([-13.0, -1000.0, 8.0, 2000.0]),
                    )
                else:
                    starts = [
                        np.array([-21.5, -5500.0]),
                        np.array([-19.5, -4500.0]),
                    ]
                    bounds = (np.array([-32.0, -9500.0]), np.array([-13.0, -1000.0]))

            for x0 in starts:
                sol = least_squares(
                    residual_vec,
                    x0,
                    bounds=bounds,
                    method="trf",
                    loss="soft_l1",
                    f_scale=0.3,
                    max_nfev=150,
                )
                if best_sol is None or sol.cost < best_sol.cost:
                    best_sol = sol
            best_theta = best_sol.x
            kp_fit, kc_fit = unpack_coeffs(best_theta)

        # Evaluate fitted model predictions & statistics
        pkg_fit = make_pkg(kp_fit, kc_fit)
        parity_points = []
        p_calc_arr = np.empty(len(valid_rows), dtype=float)
        for idx, (r, fl) in enumerate(zip(valid_rows, data_flows)):
            p_calc = max(1.0e-6, pkg_fit.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
            p_calc_arr[idx] = p_calc
            rel_err_pct = 100.0 * abs(p_calc - r["P_Pa"]) / r["P_Pa"]
            parity_points.append(
                {
                    "T_C": r["T_C"],
                    "wt_frac": r["wt_frac"],
                    "alpha": r["alpha"],
                    "P_exp_kPa": r["P_kPa"],
                    "P_calc_kPa": p_calc * 1.0e-3,
                    "rel_err_pct": rel_err_pct,
                }
            )

        log_exp = np.log(P_exp)
        log_calc = np.log(p_calc_arr)
        log_diff = log_calc - log_exp
        rmsle = float(np.sqrt(np.mean(log_diff**2)))
        aard_pct = float(100.0 * np.mean(np.abs(p_calc_arr - P_exp) / P_exp))
        max_rel_err_pct = float(100.0 * np.max(np.abs(p_calc_arr - P_exp) / P_exp))
        ss_tot = float(np.sum((log_exp - np.mean(log_exp)) ** 2))
        r2_log = float(1.0 - np.sum(log_diff**2) / ss_tot) if ss_tot > 1e-12 else 1.0

        # Derived physical metrics: pKa(25 C), protonation enthalpy, and Clausius-Clapeyron dH_abs
        T_25 = C_to_K(25.0)
        ln_kp_25 = kp_fit[0] + kp_fit[1] / T_25
        pka_25 = float(-ln_kp_25 / math.log(10.0))
        dh_deprot_kj = float(-kp_fit[1] * R_GAS * 1.0e-3)

        # Estimate heat of absorption at alpha=0.30 via Clausius-Clapeyron between 40 C and 100 C
        n_am_ref = default_wt_frac / mw_kg_mol
        n_w_ref = (1.0 - default_wt_frac) / mw_h2o
        fl_ref = {"H2O": n_w_ref, amine_name: n_am_ref, "CO2": 0.30 * n_am_ref, "N2": 0.0, "O2": 0.0}
        t1, t2 = C_to_K(40.0), C_to_K(100.0)
        p1 = max(1.0e-6, pkg_fit.equilibrium_partial_pressures(t1, fl_ref)["CO2"])
        p2 = max(1.0e-6, pkg_fit.equilibrium_partial_pressures(t2, fl_ref)["CO2"])
        dh_abs_cc_j = float(R_GAS * math.log(p2 / p1) / (1.0 / t2 - 1.0 / t1))

        # Generate smooth fitted isotherms at each unique experimental temperature
        unique_temps = sorted({round(r["T_C"], 1) for r in valid_rows})
        alpha_min = max(1.0e-4, min(r["alpha"] for r in valid_rows) * 0.8)
        alpha_max = max(r["alpha"] for r in valid_rows) * 1.08
        alpha_grid = np.linspace(alpha_min, alpha_max, 25)
        fitted_isotherms = []
        for tc in unique_temps:
            rows_t = [r for r in valid_rows if abs(round(r["T_C"], 1) - tc) < 0.05]
            wt_avg = float(np.mean([r["wt_frac"] for r in rows_t]))
            n_am_t = wt_avg / mw_kg_mol
            n_w_t = (1.0 - wt_avg) / mw_h2o
            tk = C_to_K(tc)
            pts = []
            for a in alpha_grid:
                fl_a = {"H2O": n_w_t, amine_name: n_am_t, "CO2": float(a) * n_am_t, "N2": 0.0, "O2": 0.0}
                p_c = pkg_fit.equilibrium_partial_pressures(tk, fl_a)["CO2"] * 1.0e-3
                pts.append({"alpha": round(float(a), 4), "P_CO2_kPa": float(p_c)})
            fitted_isotherms.append({"T_C": tc, "wt_frac": wt_avg, "points": pts})

        names = []
        if fixed_protonation_lnK is None:
            names.extend(["c0_p"] if single_temp else ["c0_p", "c1_p"])
        if forms_carbamate:
            names.extend(["c0_c"] if single_temp else ["c0_c", "c1_c"])
        ln_kp_gradient = {"c0_p": 1.0, "c1_p": 1.0 / T_25 - 1.0 / T0}
        pka_gradient = [-ln_kp_gradient.get(name, 0.0) / math.log(10.0) for name in names]
        uncertainty = compute_regression_statistics(
            log_diff, best_sol.jac if best_sol is not None else np.empty((len(valid_rows), 0)),
            names, best_theta,
            derived_transforms=[
                {"name": "pKa_25C", "value": pka_25, "gradient": pka_gradient},
                {
                    "name": "dH_deprot_kJ_mol", "value": dh_deprot_kj,
                    "gradient": [-R_GAS * 1e-3 if name == "c1_p" else 0.0 for name in names],
                },
            ],
        )
        return {
            "uncertainty": uncertainty,
            "converged": best_sol is None or bool(best_sol.success),
            "amine_name": amine_name,
            "mw_g_mol": float(mw_g_mol),
            "forms_carbamate": bool(forms_carbamate),
            "n_points": len(valid_rows),
            "protonation_lnK_coeffs": [float(x) for x in kp_fit],
            "carbamate_lnK_coeffs": [float(x) for x in kc_fit] if kc_fit is not None else None,
            "estimated_dh_abs_kJ_mol": float(dh_abs_cc_j * 1.0e-3),
            "pKa_25C": pka_25,
            "dH_deprot_kJ_mol": dh_deprot_kj,
            "metrics": {
                "aard_pct": aard_pct,
                "rmsle": rmsle,
                "r2_log": r2_log,
                "max_rel_err_pct": max_rel_err_pct,
            },
            "warnings": warnings,
            "parity_points": parity_points,
            "fitted_isotherms": fitted_isotherms,
        }
    finally:
        if prev_comp is not None:
            COMPONENT_DATABANK[amine_name] = prev_comp
        else:
            COMPONENT_DATABANK.pop(amine_name, None)
