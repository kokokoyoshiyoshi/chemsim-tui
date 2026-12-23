"""Pure-component vapor pressure, liquid density, and Cp fitters."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares

from chemsim.core.units import R_GAS, T_REF, K_to_C
from chemsim.fitting.parsers import normalize_points
from chemsim.fitting.statistics import compute_regression_statistics


def fit_vapor_pressure(
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    """Fit DIPPR 101 vapor pressure ln(P [Pa]) = A + B/T + C*ln(T) from data."""
    rows = normalize_points(points, csv_text)
    valid = [
        {"T_K": float(r["T_K"]), "T_C": float(r["T_C"]), "P_Pa": float(r["P_Pa"]), "P_kPa": float(r["P_kPa"])}
        for r in rows
        if "T_K" in r and "P_Pa" in r and r["P_Pa"] > 0.0
    ]
    if len(valid) < 2:
        raise ValueError("At least 2 vapor pressure points (T, P) are required.")

    T_arr = np.array([r["T_K"] for r in valid], dtype=float)
    P_arr = np.array([r["P_Pa"] for r in valid], dtype=float)
    ln_P = np.log(P_arr)
    T_span = float(np.max(T_arr) - np.min(T_arr))

    if len(valid) >= 5 and T_span >= 35.0:
        # Regularized 3-parameter DIPPR 101 (A, B, C) around C = -12
        def res_3p(x: np.ndarray) -> np.ndarray:
            A, B, C = x
            pred = A + B / T_arr + C * np.log(T_arr)
            reg = 0.02 * (C + 12.0)
            return np.concatenate([pred - ln_P, [reg]])

        sol = least_squares(
            res_3p,
            x0=np.array([100.0, -11000.0, -12.0]),
            bounds=(np.array([-50.0, -35000.0, -35.0]), np.array([350.0, -1000.0, 0.0])),
        )
        A, B, C = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
        uncertainty = compute_regression_statistics(
            sol.fun, sol.jac, ["A", "B", "C"], sol.x, n_obs=len(valid), regularized=True,
        )
    else:
        # 2-parameter Antoine/Clausius-Clapeyron ln(P) = A + B/T
        X_mat = np.column_stack([np.ones_like(T_arr), 1.0 / T_arr])
        coef, *_ = np.linalg.lstsq(X_mat, ln_P, rcond=None)
        A, B, C = float(coef[0]), float(coef[1]), 0.0
        uncertainty = compute_regression_statistics(X_mat @ coef - ln_P, X_mat, ["A", "B"], coef)

    def eval_psat(tk: float) -> float:
        return math.exp(min(40.0, A + B / tk + C * math.log(tk)))

    P_pred = np.array([eval_psat(tk) for tk in T_arr])
    aard_pct = float(100.0 * np.mean(np.abs(P_pred - P_arr) / P_arr))
    ss_tot = float(np.sum((ln_P - np.mean(ln_P)) ** 2))
    r2_log = float(1.0 - np.sum((np.log(P_pred) - ln_P) ** 2) / ss_tot) if ss_tot > 1e-12 else 1.0

    # Derive dh_vap_ref at T_REF = 298.15 K from d(ln P)/dT = (-B/T^2 + C/T) -> dh_vap = R*T^2 * d(ln P)/dT
    dh_vap_ref = float(max(15000.0, R_GAS * (-B + C * T_REF)))

    # Estimate normal boiling point where Psat(Tb) = 101325 Pa
    tb_c = None
    try:
        f_lo = eval_psat(280.0) - 101325.0
        f_hi = eval_psat(680.0) - 101325.0
        if f_lo * f_hi <= 0.0:
            tb_k = brentq(lambda tk: eval_psat(tk) - 101325.0, 280.0, 680.0)
            tb_c = float(K_to_C(float(tb_k)))
    except Exception:
        tb_c = None

    curve_T = np.linspace(float(np.min(T_arr)), float(np.max(T_arr)), 24)
    curve = [
        {"T_C": float(K_to_C(tk)), "P_kPa": float(eval_psat(float(tk)) * 1.0e-3)}
        for tk in curve_T
    ]
    pts_out = [
        {
            "T_C": r["T_C"],
            "P_exp_kPa": r["P_kPa"],
            "P_calc_kPa": float(P_pred[i] * 1.0e-3),
        }
        for i, r in enumerate(valid)
    ]

    return {
        "uncertainty": uncertainty,
        "psat_model": "dippr101",
        "psat_params": [A, B, C, 0.0],
        "dh_vap_ref": dh_vap_ref,
        "normal_boiling_point_C": tb_c,
        "metrics": {"aard_pct": aard_pct, "r2_log": r2_log, "n_points": len(valid)},
        "points": pts_out,
        "curve": curve,
    }


def fit_liquid_density(
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    """Fit linear liquid density rho(T) = rho_ref + d_rho_dT * (T - 298.15)."""
    rows = normalize_points(points, csv_text)
    valid = [
        {"T_K": float(r["T_K"]), "T_C": float(r["T_C"]), "rho": float(r["rho_kg_m3"])}
        for r in rows
        if "T_K" in r and "rho_kg_m3" in r and r["rho_kg_m3"] > 100.0
    ]
    if len(valid) < 2:
        raise ValueError("At least 2 liquid density points (T, rho) are required.")

    T_arr = np.array([r["T_K"] for r in valid], dtype=float)
    rho_arr = np.array([r["rho"] for r in valid], dtype=float)
    dT = T_arr - T_REF

    if float(np.max(T_arr) - np.min(T_arr)) < 1.0:
        rho_ref = float(np.mean(rho_arr))
        d_rho_dt = -0.75
        X = np.ones((len(valid), 1))
        names, coef = ["rho_ref"], [rho_ref]
    else:
        X = np.column_stack([np.ones_like(dT), dT])
        coef, *_ = np.linalg.lstsq(X, rho_arr, rcond=None)
        rho_ref, d_rho_dt = float(coef[0]), float(coef[1])
        names = ["rho_ref", "d_rho_dT"]

    rho_pred = rho_ref + d_rho_dt * dT
    rmse = float(np.sqrt(np.mean((rho_pred - rho_arr) ** 2)))
    ss_tot = float(np.sum((rho_arr - np.mean(rho_arr)) ** 2))
    r2 = float(1.0 - np.sum((rho_pred - rho_arr) ** 2) / ss_tot) if ss_tot > 1e-12 else 1.0

    return {
        "uncertainty": compute_regression_statistics(rho_pred - rho_arr, X, names, coef),
        "density_model": "linear",
        "density_params": [rho_ref, d_rho_dt],
        "metrics": {"rmse_kg_m3": rmse, "r2": r2, "n_points": len(valid)},
        "points": [
            {"T_C": r["T_C"], "rho_exp": r["rho"], "rho_calc": float(rho_pred[i])}
            for i, r in enumerate(valid)
        ],
    }


def fit_liquid_cp(
    mw_g_mol: float,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    """Fit linear liquid heat capacity Cp(T) = a + b*(T - 298.15) [J/(mol*K)]."""
    rows = normalize_points(points, csv_text, mw_g_mol=mw_g_mol)
    valid = [
        {"T_K": float(r["T_K"]), "T_C": float(r["T_C"]), "cp": float(r["Cp_J_mol_K"])}
        for r in rows
        if "T_K" in r and "Cp_J_mol_K" in r and r["Cp_J_mol_K"] > 10.0
    ]
    if len(valid) < 2:
        raise ValueError("At least 2 liquid Cp points (T, Cp) are required.")

    T_arr = np.array([r["T_K"] for r in valid], dtype=float)
    cp_arr = np.array([r["cp"] for r in valid], dtype=float)
    dT = T_arr - T_REF

    if float(np.max(T_arr) - np.min(T_arr)) < 1.0:
        a, b = float(np.mean(cp_arr)), 0.25
        X = np.ones((len(valid), 1))
        names, coef = ["a"], [a]
    else:
        X = np.column_stack([np.ones_like(dT), dT])
        coef, *_ = np.linalg.lstsq(X, cp_arr, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        names = ["a", "b"]

    cp_pred = a + b * dT
    rmse = float(np.sqrt(np.mean((cp_pred - cp_arr) ** 2)))
    return {
        "uncertainty": compute_regression_statistics(cp_pred - cp_arr, X, names, coef),
        "cp_liq_coeffs": [a, b],
        "metrics": {"rmse_J_mol_K": rmse, "n_points": len(valid)},
        "points": [
            {"T_C": r["T_C"], "Cp_exp": r["cp"], "Cp_calc": float(cp_pred[i])}
            for i, r in enumerate(valid)
        ],
    }


def fit_pure_component_bundle(
    name: str,
    mw_g_mol: float,
    formula: str = "",
    psat_csv: str | None = None,
    density_csv: str | None = None,
    cp_csv: str | None = None,
) -> dict[str, Any]:
    """Fit any combination of vapor pressure, liquid density, and liquid Cp tables."""
    component_dict: dict[str, Any] = {
        "name": name,
        "formula": formula or name,
        "mw": float(mw_g_mol * 1.0e-3),
        "role": "amine",
        "volatile": True,
        "cp_ig_coeffs": [15.0, 0.40, -2.2e-4, 5.0e-8],
        "cp_liq_coeffs": [200.0, 0.30],
        "dh_vap_ref": 62000.0,
        "psat_model": "dippr101",
        "psat_params": [155.0, -14000.0, -18.5, 0.0],
        "density_model": "linear",
        "density_params": [1000.0, -0.75],
    }

    results: dict[str, Any] = {"name": name, "mw_g_mol": float(mw_g_mol)}
    if psat_csv and psat_csv.strip():
        psat_res = fit_vapor_pressure(csv_text=psat_csv)
        component_dict["psat_model"] = psat_res["psat_model"]
        component_dict["psat_params"] = psat_res["psat_params"]
        component_dict["dh_vap_ref"] = psat_res["dh_vap_ref"]
        results["psat"] = psat_res

    if density_csv and density_csv.strip():
        dens_res = fit_liquid_density(csv_text=density_csv)
        component_dict["density_model"] = dens_res["density_model"]
        component_dict["density_params"] = dens_res["density_params"]
        results["density"] = dens_res

    if cp_csv and cp_csv.strip():
        cp_res = fit_liquid_cp(mw_g_mol=mw_g_mol, csv_text=cp_csv)
        component_dict["cp_liq_coeffs"] = cp_res["cp_liq_coeffs"]
        results["cp_liq"] = cp_res

    results["component"] = component_dict
    return results


def fit_loaded_density(
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    """Fit CO2-loading-dependent aqueous amine density rho(T, alpha) [kg/m^3].

    Model:
        rho(T, alpha) = rho_ref + a_T*(T - T_REF) + a_T2*(T - T_REF)^2
                        + a_alpha*alpha + a_alpha2*alpha^2 + a_Ta*(T - T_REF)*alpha
    Higher-order terms are automatically omitted when the dataset has insufficient
    variation in T or alpha. Returns ``transport_params`` ready to merge into
    ``system.enrtl_params["transport_params"]``.
    """
    rows = normalize_points(points, csv_text)
    valid = [
        {
            "T_K": float(r["T_K"]),
            "T_C": float(r["T_C"]),
            "alpha": float(r.get("alpha", 0.0)),
            "rho": float(r["rho_kg_m3"]),
        }
        for r in rows
        if "T_K" in r and "rho_kg_m3" in r and r["rho_kg_m3"] > 100.0
    ]
    if len(valid) < 2:
        raise ValueError("At least 2 loaded density points (T, [alpha], rho) are required.")

    T_arr = np.array([r["T_K"] for r in valid], dtype=float)
    a_arr = np.array([r["alpha"] for r in valid], dtype=float)
    rho_arr = np.array([r["rho"] for r in valid], dtype=float)
    dT = T_arr - T_REF

    n_unique_T = len({round(float(t), 1) for t in T_arr})
    n_unique_a = len({round(float(a), 3) for a in a_arr})

    cols = [np.ones_like(dT)]
    col_names = ["rho_ref_kg_m3"]
    if n_unique_T >= 2:
        cols.append(dT)
        col_names.append("rho_dT")
    if n_unique_T >= 3 and len(valid) >= 5:
        cols.append(dT * dT)
        col_names.append("rho_dT2")
    if n_unique_a >= 2:
        cols.append(a_arr)
        col_names.append("rho_dalpha")
    if n_unique_a >= 3 and len(valid) >= 6:
        cols.append(a_arr * a_arr)
        col_names.append("rho_dalpha2")
    if n_unique_T >= 2 and n_unique_a >= 2 and len(valid) >= 6:
        cols.append(dT * a_arr)
        col_names.append("rho_dT_dalpha")

    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, rho_arr, rcond=None)
    rho_pred = X @ coef
    uncertainty = compute_regression_statistics(rho_pred - rho_arr, X, col_names, coef)

    params_map = {
        "rho_model": "loaded_poly",
        "rho_ref_kg_m3": 1000.0,
        "rho_dT": -0.65,
        "rho_dT2": 0.0,
        "rho_dalpha": 0.0,
        "rho_dalpha2": 0.0,
        "rho_dT_dalpha": 0.0,
    }
    for name, val in zip(col_names, coef):
        params_map[name] = float(val)

    err = rho_pred - rho_arr
    rmse = float(np.sqrt(np.mean(err**2)))
    max_err = float(np.max(np.abs(err)))
    aard_pct = float(100.0 * np.mean(np.abs(err) / rho_arr))
    ss_tot = float(np.sum((rho_arr - np.mean(rho_arr)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 1.0e-12 else 1.0

    return {
        "uncertainty": uncertainty,
        "transport_params": params_map,
        "metrics": {
            "rmse_kg_m3": rmse,
            "max_err_kg_m3": max_err,
            "aard_pct": aard_pct,
            "r2": r2,
            "n_points": len(valid),
        },
        "points": [
            {
                "T_C": r["T_C"],
                "alpha": r["alpha"],
                "rho_exp": r["rho"],
                "rho_calc": float(rho_pred[i]),
            }
            for i, r in enumerate(valid)
        ],
    }


def fit_loaded_viscosity(
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    default_wt_frac: float = 0.30,
) -> dict[str, Any]:
    """Fit CO2-loading-dependent aqueous amine viscosity mu(T, wt, alpha) [Pa*s].

    Model (matches ``chemsim.thermo.transport.liquid_viscosity``):
        ln(mu) = ln(mu_ref) + mu_B*(1/T - 1/T_REF) + c_wt*wt
                 + c_alpha*alpha + c_alpha2*alpha^2 + c_Ta*(1/T - 1/T_REF)*alpha
    Returns ``transport_params`` ready to merge into ``system.enrtl_params["transport_params"]``.
    """
    rows = normalize_points(points, csv_text, default_wt_frac=default_wt_frac)
    valid = [
        {
            "T_K": float(r["T_K"]),
            "T_C": float(r["T_C"]),
            "wt_frac": float(r.get("wt_frac", default_wt_frac)),
            "alpha": float(r.get("alpha", 0.0)),
            "mu_Pa_s": float(r["mu_Pa_s"]),
        }
        for r in rows
        if "T_K" in r and "mu_Pa_s" in r and r["mu_Pa_s"] > 1.0e-6
    ]
    if len(valid) < 2:
        raise ValueError("At least 2 viscosity points (T, [alpha], mu) are required.")

    T_arr = np.array([r["T_K"] for r in valid], dtype=float)
    wt_arr = np.array([r["wt_frac"] for r in valid], dtype=float)
    a_arr = np.array([r["alpha"] for r in valid], dtype=float)
    mu_arr = np.array([r["mu_Pa_s"] for r in valid], dtype=float)
    ln_mu = np.log(mu_arr)
    inv_dT = 1.0 / T_arr - 1.0 / T_REF

    n_unique_T = len({round(float(t), 1) for t in T_arr})
    n_unique_wt = len({round(float(w), 3) for w in wt_arr})
    n_unique_a = len({round(float(a), 3) for a in a_arr})

    cols = [np.ones_like(inv_dT)]
    col_names = ["ln_mu_ref"]
    if n_unique_T >= 2:
        cols.append(inv_dT)
        col_names.append("mu_B_K")
    if n_unique_wt >= 2:
        cols.append(wt_arr)
        col_names.append("mu_wt_coeff")
    if n_unique_a >= 2:
        cols.append(a_arr)
        col_names.append("mu_loading_coeff")
    if n_unique_a >= 3 and len(valid) >= 6:
        cols.append(a_arr * a_arr)
        col_names.append("mu_loading_coeff2")
    if n_unique_T >= 2 and n_unique_a >= 2 and len(valid) >= 6:
        cols.append(inv_dT * a_arr)
        col_names.append("mu_T_loading_coeff")

    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, ln_mu, rcond=None)
    ln_pred = X @ coef
    uncertainty = compute_regression_statistics(ln_pred - ln_mu, X, col_names, coef)
    mu_pred = np.exp(ln_pred)

    fitted = {name: float(val) for name, val in zip(col_names, coef)}
    transport_params = {
        "mu_ref_Pa_s": float(math.exp(fitted["ln_mu_ref"])),
        "mu_B_K": float(fitted.get("mu_B_K", 1800.0)),
        "mu_wt_coeff": float(fitted.get("mu_wt_coeff", 0.0)),
        "mu_loading_coeff": float(fitted.get("mu_loading_coeff", 0.0)),
        "mu_loading_coeff2": float(fitted.get("mu_loading_coeff2", 0.0)),
        "mu_T_loading_coeff": float(fitted.get("mu_T_loading_coeff", 0.0)),
    }

    aard_pct = float(100.0 * np.mean(np.abs(mu_pred - mu_arr) / mu_arr))
    ss_tot = float(np.sum((ln_mu - np.mean(ln_mu)) ** 2))
    r2_log = float(1.0 - np.sum((ln_pred - ln_mu) ** 2) / ss_tot) if ss_tot > 1.0e-12 else 1.0

    return {
        "uncertainty": uncertainty,
        "transport_params": transport_params,
        "metrics": {
            "aard_pct": aard_pct,
            "r2_log": r2_log,
            "n_points": len(valid),
        },
        "points": [
            {
                "T_C": r["T_C"],
                "wt_frac": r["wt_frac"],
                "alpha": r["alpha"],
                "mu_exp_mPa_s": r["mu_Pa_s"] * 1.0e3,
                "mu_calc_mPa_s": float(mu_pred[i] * 1.0e3),
            }
            for i, r in enumerate(valid)
        ],
    }
