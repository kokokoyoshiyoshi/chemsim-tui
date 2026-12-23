"""Electrolyte-NRTL VLE parameter fitter for aqueous CO2-amine experimental datasets."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from chemsim.core.components import COMPONENT_DATABANK, AmineSpec, ChemicalSystem, Component, get_component
from chemsim.core.units import C_to_K
from chemsim.fitting.parsers import normalize_points
from chemsim.fitting.statistics import compute_regression_statistics
from chemsim.thermo.chemistry import get_default_equilibria_id
from chemsim.thermo.enrtl import ElectrolyteNRTLPackage


def fit_vle_enrtl(
    amine_name: str,
    mw_g_mol: float,
    forms_carbamate: bool,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    default_wt_frac: float = 0.30,
    density_params: tuple[float, float] = (1000.0, -0.75),
    true_protonation_lnK: tuple[float, float, float, float] | None = None,
    equilibria_id: str | None = None,
) -> dict[str, Any]:
    """Fit Electrolyte-NRTL tau and true carbamate constants to experimental VLE data.

    When ``true_protonation_lnK`` is supplied (e.g. from infinite-dilution pKa(T) or DFT),
    it is held fixed at the true thermodynamic value while NRTL binary electrolyte
    interaction parameters ``tau[H2O|electrolyte]``, ``tau[electrolyte|H2O]``,
    ``tau[CO2|electrolyte]`` (and true carbamate equilibrium if ``forms_carbamate=True``)
    are regressed against experimental CO2 partial pressures.
    """
    rows = normalize_points(
        points, csv_text, mw_g_mol=mw_g_mol, default_wt_frac=default_wt_frac
    )
    if len(rows) < 2:
        raise ValueError("At least 2 VLE data points are required for e-NRTL fitting.")

    valid_rows = [
        {
            "T_K": float(r["T_K"]),
            "T_C": float(r["T_C"]),
            "wt_frac": float(r.get("wt_frac", default_wt_frac)),
            "alpha": float(r["alpha"]),
            "P_Pa": float(r["P_Pa"]),
            "P_kPa": float(r["P_kPa"]),
        }
        for r in rows
        if "T_K" in r and "alpha" in r and "P_Pa" in r and r["P_Pa"] > 0.0 and r["alpha"] > 0.0
    ]
    if len(valid_rows) < 2:
        raise ValueError("Need at least 2 positive-pressure, positive-loading VLE points.")

    eq_id = equilibria_id or get_default_equilibria_id()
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

    data_flows: list[dict[str, float]] = []
    for r in valid_rows:
        n_am = r["wt_frac"] / mw_kg_mol
        n_w = (1.0 - r["wt_frac"]) / mw_h2o
        data_flows.append(
            {
                "H2O": n_w,
                amine_name: n_am,
                "CO2": r["alpha"] * n_am,
                "N2": 0.0,
                "O2": 0.0,
            }
        )

    T_arr = np.array([r["T_K"] for r in valid_rows], dtype=float)
    P_exp = np.array([r["P_Pa"] for r in valid_rows], dtype=float)
    ln_P_exp = np.log(P_exp)
    T0_inv = float(np.mean(1.0 / T_arr))
    T_span = float(np.max(T_arr) - np.min(T_arr))
    fit_protonation = true_protonation_lnK is None

    prev_comp = COMPONENT_DATABANK.get(amine_name)
    COMPONENT_DATABANK[amine_name] = temp_comp

    try:
        def build_pkg_params(theta: np.ndarray) -> tuple[ElectrolyteNRTLPackage, dict[str, Any], dict[str, tuple[float, float, float, float]]]:
            # Unpack centered parameters:
            # 0: tau_we0 (at T0), 1: tau_we_Tslope (*1e-3), 2: tau_ew0, 3: tau_ew_Tslope (*1e-3), 4: tau_ce0
            idx = 0
            tau_we_0 = float(theta[idx])
            tau_we_s = float(theta[idx + 1]) * 1000.0
            tau_ew_0 = float(theta[idx + 2])
            tau_ew_s = float(theta[idx + 3]) * 1000.0
            tau_ce_0 = float(theta[idx + 4])
            idx += 5

            a_we = tau_we_0 - tau_we_s * T0_inv
            b_we = tau_we_s
            a_ew = tau_ew_0 - tau_ew_s * T0_inv
            b_ew = tau_ew_s

            if fit_protonation:
                ln_kp_0 = float(theta[idx])
                b_p = float(theta[idx + 1]) * 1000.0
                a_p = ln_kp_0 - b_p * T0_inv
                kp_tuple = (a_p, b_p, 0.0, 0.0)
                idx += 2
            else:
                assert true_protonation_lnK is not None
                kp_tuple = tuple(true_protonation_lnK)

            true_k: dict[str, tuple[float, float, float, float]] = {
                "protonation": (kp_tuple[0], kp_tuple[1], kp_tuple[2], kp_tuple[3])
            }
            if forms_carbamate:
                ln_kc_0 = float(theta[idx])
                b_c = float(theta[idx + 1]) * 1000.0
                a_c = ln_kc_0 - b_c * T0_inv
                true_k["carbamate"] = (a_c, b_c, 0.0, 0.0)

            enrtl_params: dict[str, Any] = {
                "alpha": 0.2,
                "rho_pdh": 14.9,
                "tau": {
                    "H2O|electrolyte": [a_we, b_we],
                    "electrolyte|H2O": [a_ew, b_ew],
                    "CO2|electrolyte": [tau_ce_0, 0.0],
                    "electrolyte|CO2": [0.0, 0.0],
                },
            }
            amine_spec = AmineSpec(
                component_name=amine_name,
                protonation_lnK_coeffs=true_k["protonation"],
                forms_carbamate=forms_carbamate,
                carbamate_lnK_coeffs=true_k.get("carbamate"),
                enrtl_true_K_coeffs=true_k,
            )
            sys_obj = ChemicalSystem(
                id=f"TEMP_ENRTL_{amine_name}",
                name=f"eNRTL Temp {amine_name}",
                description="",
                components=["H2O", "CO2", amine_name, "N2", "O2"],
                amines=[amine_spec],
                acid_gases=["CO2"],
                equilibria_id=eq_id,
                enrtl_params=enrtl_params,
            )
            return ElectrolyteNRTLPackage(sys_obj), enrtl_params, true_k

        # Parameter vector setup
        x0 = [6.0, 0.0, -3.5, 0.0, 0.0]
        lb = [-2.0, -4.0, -10.0, -4.0, -6.0]
        ub = [15.0, 4.0, 4.0, 4.0, 10.0]
        if fit_protonation:
            x0.extend([-21.0, -5.0])
            lb.extend([-28.0, -12.0])
            ub.extend([-14.0, -1.0])
        if forms_carbamate:
            x0.extend([-2.5, -3.0])
            lb.extend([-8.0, -10.0])
            ub.extend([4.0, 4.0])

        def residuals(theta: np.ndarray) -> np.ndarray:
            pkg, _, _ = build_pkg_params(theta)
            errs = []
            for idx_r, (r, fl) in enumerate(zip(valid_rows, data_flows)):
                p_c = max(1.0e-6, pkg.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
                errs.append(math.log(p_c) - ln_P_exp[idx_r])
            # Gentle regularization on temperature slopes of NRTL tau for well-posedness
            errs.append(0.05 * float(theta[1]))
            errs.append(0.05 * float(theta[3]))
            if fit_protonation and T_span < 12.0:
                errs.append(0.05 * (float(theta[6]) + 5.0))
            return np.array(errs, dtype=float)

        sol = least_squares(
            residuals,
            np.array(x0, dtype=float),
            bounds=(np.array(lb, dtype=float), np.array(ub, dtype=float)),
            method="trf",
            loss="soft_l1",
            f_scale=0.3,
            max_nfev=90,
        )
        pkg_fit, enrtl_params_fit, true_k_fit = build_pkg_params(sol.x)

        p_calc_arr = np.empty(len(valid_rows), dtype=float)
        parity_points = []
        for idx_r, (r, fl) in enumerate(zip(valid_rows, data_flows)):
            p_c = max(1.0e-6, pkg_fit.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
            p_calc_arr[idx_r] = p_c
            parity_points.append(
                {
                    "T_C": r["T_C"],
                    "wt_frac": r["wt_frac"],
                    "alpha": r["alpha"],
                    "P_exp_kPa": r["P_kPa"],
                    "P_calc_kPa": p_c * 1.0e-3,
                    "rel_err_pct": float(100.0 * abs(p_c - r["P_Pa"]) / r["P_Pa"]),
                }
            )

        log_diff = np.log(p_calc_arr) - ln_P_exp
        rmsle = float(np.sqrt(np.mean(log_diff**2)))
        aard_pct = float(100.0 * np.mean(np.abs(p_calc_arr - P_exp) / P_exp))
        max_rel_err_pct = float(100.0 * np.max(np.abs(p_calc_arr - P_exp) / P_exp))
        ss_tot = float(np.sum((ln_P_exp - np.mean(ln_P_exp)) ** 2))
        r2_log = float(1.0 - np.sum(log_diff**2) / ss_tot) if ss_tot > 1.0e-12 else 1.0

        kp_c = true_k_fit["protonation"]
        t25 = C_to_K(25.0)
        pka_25 = float(-(kp_c[0] + kp_c[1] / t25) / math.log(10.0))

        # Fitted isotherms at unique temperatures
        unique_temps = sorted({round(r["T_C"], 1) for r in valid_rows})
        a_min = max(1.0e-4, min(r["alpha"] for r in valid_rows) * 0.8)
        a_max = max(r["alpha"] for r in valid_rows) * 1.08
        alpha_grid = np.linspace(a_min, a_max, 21)
        fitted_isotherms = []
        for tc in unique_temps:
            rows_t = [r for r in valid_rows if abs(round(r["T_C"], 1) - tc) < 0.05]
            wt_avg = float(np.mean([r["wt_frac"] for r in rows_t]))
            n_am_t = wt_avg / mw_kg_mol
            n_w_t = (1.0 - wt_avg) / mw_h2o
            tk = C_to_K(tc)
            pts = []
            for a in alpha_grid:
                fl_a = {
                    "H2O": n_w_t,
                    amine_name: n_am_t,
                    "CO2": float(a) * n_am_t,
                    "N2": 0.0,
                    "O2": 0.0,
                }
                p_val = pkg_fit.equilibrium_partial_pressures(tk, fl_a)["CO2"] * 1.0e-3
                pts.append({"alpha": round(float(a), 4), "P_CO2_kPa": float(p_val)})
            fitted_isotherms.append({"T_C": tc, "wt_frac": wt_avg, "points": pts})

        names = ["tau_we_0", "tau_we_slope", "tau_ew_0", "tau_ew_slope", "tau_ce_0"]
        scales = [1.0, 1000.0, 1.0, 1000.0, 1.0]
        if fit_protonation:
            names.extend(["ln_kp_0", "b_p"])
            scales.extend([1.0, 1000.0])
        if forms_carbamate:
            names.extend(["ln_kc_0", "b_c"])
            scales.extend([1.0, 1000.0])
        return {
            "uncertainty": compute_regression_statistics(
                sol.fun, sol.jac / scales, names, sol.x * scales,
                n_obs=len(valid_rows), regularized=True,
            ),
            "converged": bool(sol.success),
            "amine_name": amine_name,
            "mw_g_mol": float(mw_g_mol),
            "forms_carbamate": bool(forms_carbamate),
            "n_points": len(valid_rows),
            "pKa_25C": pka_25,
            "enrtl_true_K_coeffs": {k: [float(x) for x in v] for k, v in true_k_fit.items()},
            "enrtl_params": enrtl_params_fit,
            "metrics": {
                "aard_pct": aard_pct,
                "rmsle": rmsle,
                "r2_log": r2_log,
                "max_rel_err_pct": max_rel_err_pct,
            },
            "parity_points": parity_points,
            "fitted_isotherms": fitted_isotherms,
        }
    finally:
        if prev_comp is not None:
            COMPONENT_DATABANK[amine_name] = prev_comp
        else:
            COMPONENT_DATABANK.pop(amine_name, None)


def default_ion_pairs_for_system(system: ChemicalSystem) -> list[tuple[str, str]]:
    """Infer primary cation-anion pairs for ion-pair-specific e-NRTL tau fitting."""
    pairs: list[tuple[str, str]] = []
    for amine in system.amines:
        cat = f"{amine.component_name}H+"
        if amine.forms_carbamate:
            pairs.append((cat, f"{amine.component_name}COO-"))
        else:
            pairs.append((cat, "HCO3-"))
    if not pairs:
        pairs.append(("H+", "HCO3-"))
    return pairs


def fit_enrtl_tau(
    system: ChemicalSystem,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    ion_pairs: list[tuple[str, str]] | None = None,
    amine_wt_fracs: dict[str, float] | None = None,
    fit_temp_slope: bool = False,
    fit_co2_electrolyte: bool = True,
    max_nfev: int = 80,
) -> dict[str, Any]:
    """Batch-fit ion-pair-specific e-NRTL tau parameters for single or blended amine systems.

    Supports ion-pair keys such as ``H2O|(AMPH+,HCO3-)`` / ``(AMPH+,HCO3-)|H2O`` and
    ``H2O|(PZH+,PZCOO-)`` / ``(PZH+,PZCOO-)|H2O`` alongside the existing generic
    ``H2O|electrolyte`` fallback.
    """
    from dataclasses import replace

    pairs = list(ion_pairs) if ion_pairs else default_ion_pairs_for_system(system)
    if not pairs:
        raise ValueError("At least one ion pair is required for fit_enrtl_tau.")

    amine_names = [a.component_name for a in system.amines]
    if not amine_names:
        raise ValueError(f"System '{system.id}' has no amines defined.")

    # Resolve reference amine mass split for blended solvents
    if amine_wt_fracs:
        total_ref_wt = sum(max(0.0, float(v)) for v in amine_wt_fracs.values())
        if total_ref_wt <= 1.0e-12:
            raise ValueError("amine_wt_fracs must sum to a positive mass fraction.")
        wt_split = {
            name: max(0.0, float(amine_wt_fracs.get(name, 0.0))) / total_ref_wt
            for name in amine_names
        }
        default_total_wt = total_ref_wt
    else:
        default_total_wt = float(system.default_solvent_wt_frac or 0.30)
        eq_share = 1.0 / len(amine_names)
        wt_split = {name: eq_share for name in amine_names}

    # Effective average amine MW for parser normalization when molarity is given
    mw_map = {name: get_component(name).mw for name in amine_names}
    mw_h2o = get_component("H2O").mw
    inv_mw_eff = sum(wt_split[name] / max(mw_map[name], 1.0e-6) for name in amine_names)
    mw_eff_g_mol = (1.0 / max(inv_mw_eff, 1.0e-6)) * 1000.0

    rows = normalize_points(
        points, csv_text, mw_g_mol=mw_eff_g_mol, default_wt_frac=default_total_wt
    )
    valid_rows = [
        {
            "T_K": float(r["T_K"]),
            "T_C": float(r["T_C"]),
            "wt_frac": float(r.get("wt_frac", default_total_wt)),
            "alpha": float(r["alpha"]),
            "P_Pa": float(r["P_Pa"]),
            "P_kPa": float(r["P_kPa"]),
        }
        for r in rows
        if "T_K" in r and "alpha" in r and "P_Pa" in r and r["P_Pa"] > 0.0 and r["alpha"] > 0.0
    ]
    if len(valid_rows) < 2:
        raise ValueError("Need at least 2 positive-pressure, positive-loading VLE points.")

    def _build_flows(wt_total: float, alpha: float) -> dict[str, float]:
        wt_clamped = max(1.0e-6, min(1.0 - 1.0e-6, float(wt_total)))
        fl: dict[str, float] = {
            "H2O": (1.0 - wt_clamped) / mw_h2o,
            "N2": 0.0,
            "O2": 0.0,
        }
        n_am_total = 0.0
        for name in amine_names:
            n_i = (wt_clamped * wt_split[name]) / mw_map[name]
            fl[name] = n_i
            n_am_total += n_i
        fl["CO2"] = float(alpha) * n_am_total
        return fl

    data_flows = [_build_flows(r["wt_frac"], r["alpha"]) for r in valid_rows]
    T_arr = np.array([r["T_K"] for r in valid_rows], dtype=float)
    P_exp = np.array([r["P_Pa"] for r in valid_rows], dtype=float)
    ln_P_exp = np.log(P_exp)
    T0_inv = float(np.mean(1.0 / T_arr))

    base_enrtl = dict(system.enrtl_params or {})
    base_tau = dict(base_enrtl.get("tau", {}) or {})

    # Pack initial guess & bounds per ion pair
    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    for cat, an in pairs:
        k_wm = f"H2O|({cat},{an})"
        k_mw = f"({cat},{an})|H2O"
        init_wm = base_tau.get(k_wm) or base_tau.get("H2O|electrolyte") or [6.5, 0.0]
        init_mw = base_tau.get(k_mw) or base_tau.get("electrolyte|H2O") or [-3.5, 0.0]
        t_wm_0 = float(init_wm[0]) + (float(init_wm[1]) * T0_inv if len(init_wm) > 1 else 0.0)
        t_mw_0 = float(init_mw[0]) + (float(init_mw[1]) * T0_inv if len(init_mw) > 1 else 0.0)
        x0.append(max(-1.5, min(14.5, t_wm_0)))
        lb.append(-2.0)
        ub.append(15.0)
        if fit_temp_slope:
            x0.append(0.0)
            lb.append(-4.0)
            ub.append(4.0)
        x0.append(max(-9.5, min(3.5, t_mw_0)))
        lb.append(-10.0)
        ub.append(4.0)
        if fit_temp_slope:
            x0.append(0.0)
            lb.append(-4.0)
            ub.append(4.0)

    if fit_co2_electrolyte:
        init_ce = base_tau.get("CO2|electrolyte") or [0.0, 0.0]
        t_ce_0 = float(init_ce[0]) + (float(init_ce[1]) * T0_inv if len(init_ce) > 1 else 0.0)
        x0.append(max(-5.5, min(9.5, t_ce_0)))
        lb.append(-6.0)
        ub.append(10.0)

    def _unpack_pkg(theta: np.ndarray) -> tuple[ElectrolyteNRTLPackage, dict[str, Any]]:
        tau_new = dict(base_tau)
        idx = 0
        for cat, an in pairs:
            k_wm = f"H2O|({cat},{an})"
            k_mw = f"({cat},{an})|H2O"
            t_wm_0 = float(theta[idx])
            idx += 1
            if fit_temp_slope:
                b_wm = float(theta[idx]) * 1000.0
                idx += 1
            else:
                b_wm = 0.0
            a_wm = t_wm_0 - b_wm * T0_inv

            t_mw_0 = float(theta[idx])
            idx += 1
            if fit_temp_slope:
                b_mw = float(theta[idx]) * 1000.0
                idx += 1
            else:
                b_mw = 0.0
            a_mw = t_mw_0 - b_mw * T0_inv

            tau_new[k_wm] = [a_wm, b_wm]
            tau_new[k_mw] = [a_mw, b_mw]

        if fit_co2_electrolyte:
            tau_new["CO2|electrolyte"] = [float(theta[idx]), 0.0]

        enrtl_new = dict(base_enrtl)
        enrtl_new.setdefault("alpha", 0.2)
        enrtl_new.setdefault("rho_pdh", 14.9)
        enrtl_new["tau"] = tau_new
        sys_tmp = replace(system, enrtl_params=enrtl_new)
        return ElectrolyteNRTLPackage(sys_tmp), enrtl_new

    def residuals(theta: np.ndarray) -> np.ndarray:
        pkg, _ = _unpack_pkg(theta)
        errs: list[float] = []
        for idx_r, (r, fl) in enumerate(zip(valid_rows, data_flows)):
            p_c = max(1.0e-6, pkg.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
            errs.append(math.log(p_c) - ln_P_exp[idx_r])
        # Mild regularization on temperature slopes when enabled
        if fit_temp_slope:
            for p_idx in range(len(pairs)):
                errs.append(0.05 * float(theta[4 * p_idx + 1]))
                errs.append(0.05 * float(theta[4 * p_idx + 3]))
        return np.array(errs, dtype=float)

    sol = least_squares(
        residuals,
        np.array(x0, dtype=float),
        bounds=(np.array(lb, dtype=float), np.array(ub, dtype=float)),
        method="trf",
        loss="soft_l1",
        f_scale=0.3,
        max_nfev=max_nfev,
    )
    pkg_fit, enrtl_params_fit = _unpack_pkg(sol.x)

    p_calc_arr = np.empty(len(valid_rows), dtype=float)
    parity_points = []
    for idx_r, (r, fl) in enumerate(zip(valid_rows, data_flows)):
        p_c = max(1.0e-6, pkg_fit.equilibrium_partial_pressures(r["T_K"], fl)["CO2"])
        p_calc_arr[idx_r] = p_c
        parity_points.append(
            {
                "T_C": r["T_C"],
                "wt_frac": r["wt_frac"],
                "alpha": r["alpha"],
                "P_exp_kPa": r["P_kPa"],
                "P_calc_kPa": p_c * 1.0e-3,
                "rel_err_pct": float(100.0 * abs(p_c - r["P_Pa"]) / r["P_Pa"]),
            }
        )

    log_diff = np.log(p_calc_arr) - ln_P_exp
    rmsle = float(np.sqrt(np.mean(log_diff**2)))
    aard_pct = float(100.0 * np.mean(np.abs(p_calc_arr - P_exp) / P_exp))
    max_rel_err_pct = float(100.0 * np.max(np.abs(p_calc_arr - P_exp) / P_exp))
    ss_tot = float(np.sum((ln_P_exp - np.mean(ln_P_exp)) ** 2))
    r2_log = float(1.0 - np.sum(log_diff**2) / ss_tot) if ss_tot > 1.0e-12 else 1.0

    names = []
    scales = []
    for cat, an in pairs:
        for direction in (f"H2O|({cat},{an})", f"({cat},{an})|H2O"):
            names.append(f"tau[{direction}]_0")
            scales.append(1.0)
            if fit_temp_slope:
                names.append(f"tau[{direction}]_slope")
                scales.append(1000.0)
    if fit_co2_electrolyte:
        names.append("tau_ce_0")
        scales.append(1.0)
    return {
        "uncertainty": compute_regression_statistics(
            sol.fun, sol.jac / scales, names, sol.x * scales,
            n_obs=len(valid_rows), regularized=fit_temp_slope,
        ),
        "system_id": system.id,
        "ion_pairs": [f"({c},{a})" for c, a in pairs],
        "n_points": len(valid_rows),
        "enrtl_params": enrtl_params_fit,
        "metrics": {
            "aard_pct": aard_pct,
            "rmsle": rmsle,
            "r2_log": r2_log,
            "max_rel_err_pct": max_rel_err_pct,
        },
        "parity_points": parity_points,
    }
