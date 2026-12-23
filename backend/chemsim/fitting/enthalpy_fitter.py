"""Calorimetric heat-of-absorption fitter for AmineSpec enthalpy parameters."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares

from chemsim.core.components import COMPONENT_DATABANK, AmineSpec, ChemicalSystem, Component, get_component
from chemsim.fitting.parsers import normalize_points
from chemsim.thermo.kent_eisenberg import KentEisenbergPackage
from chemsim.thermo.pure_props import h_ig
from chemsim.thermo.systems import get_system
from chemsim.fitting.statistics import compute_regression_statistics


def fit_absorption_heat(
    amine_name: str,
    mw_g_mol: float,
    forms_carbamate: bool,
    protonation_lnK_coeffs: tuple[float, float, float, float] | None = None,
    carbamate_lnK_coeffs: tuple[float, float, float, float] | None = None,
    system_id: str | None = None,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    default_wt_frac: float = 0.30,
    exothermic_positive: str = "auto",
    equilibria_id: str = "default",
) -> dict[str, Any]:
    """Fit differential CO2 absorption enthalpies (dh_abs_carbamate, dh_abs_bicarbonate).

    Because liquid speciation does not depend on reaction enthalpy parameters,
    speciation slopes are precomputed once per point and optimization completes in < 2 ms.
    """
    rows = normalize_points(
        points, csv_text, mw_g_mol=mw_g_mol, default_wt_frac=default_wt_frac
    )
    if len(rows) < 2:
        raise ValueError("At least 2 calorimetric heat-of-absorption data points are required.")

    # Resolve equilibrium constants either from explicit coeffs or an existing system
    if protonation_lnK_coeffs is None and system_id is not None:
        sys_ref = get_system(system_id)
        equilibria_id = sys_ref.equilibria_id
        match = next((a for a in sys_ref.amines if a.component_name == amine_name), None)
        if match is not None:
            protonation_lnK_coeffs = match.protonation_lnK_coeffs
            carbamate_lnK_coeffs = match.carbamate_lnK_coeffs
            forms_carbamate = match.forms_carbamate

    if protonation_lnK_coeffs is None:
        raise ValueError(
            "Provide protonation_lnK_coeffs or a valid system_id containing the amine."
        )
    if forms_carbamate and carbamate_lnK_coeffs is None:
        raise ValueError(
            "carbamate_lnK_coeffs is required when forms_carbamate=True."
        )

    raw_dh = []
    valid_rows = []
    for r in rows:
        if "T_K" not in r or "alpha" not in r or "dH_abs_kJ_mol" not in r:
            raise ValueError(
                "Each row must include temperature (T_C/T_K), loading (alpha), and dH_abs_kJ_mol."
            )
        raw_dh.append(float(r["dH_abs_kJ_mol"]))
        valid_rows.append(
            {
                "T_K": float(r["T_K"]),
                "T_C": float(r["T_C"]),
                "wt_frac": float(r.get("wt_frac", default_wt_frac)),
                "alpha": max(1.0e-3, float(r["alpha"])),
                "dH_raw_kJ": float(r["dH_abs_kJ_mol"]),
            }
        )

    sign_flipped = False
    mean_dh = float(np.mean(raw_dh))
    if exothermic_positive == "true" or (exothermic_positive == "auto" and mean_dh > 0.0):
        sign_flipped = True
        for r in valid_rows:
            r["dH_exp_J"] = -abs(r["dH_raw_kJ"]) * 1.0e3
    else:
        for r in valid_rows:
            r["dH_exp_J"] = r["dH_raw_kJ"] * 1.0e3

    mw_kg_mol = mw_g_mol * 1.0e-3
    mw_h2o = get_component("H2O").mw
    prev_comp = COMPONENT_DATABANK.get(amine_name)
    if amine_name not in COMPONENT_DATABANK:
        COMPONENT_DATABANK[amine_name] = Component(
            name=amine_name,
            formula=amine_name,
            mw=mw_kg_mol,
            role="amine",
            volatile=True,
            cp_liq_coeffs=(200.0, 0.30),
            dh_vap_ref=62000.0,
            density_model="linear",
            density_params=(1000.0, -0.75),
        )

    try:
        def make_pkg(dh_carb: float, dh_bicarb: float) -> KentEisenbergPackage:
            spec = AmineSpec(
                component_name=amine_name,
                protonation_lnK_coeffs=protonation_lnK_coeffs,
                forms_carbamate=forms_carbamate,
                carbamate_lnK_coeffs=carbamate_lnK_coeffs if forms_carbamate else None,
                dh_abs_carbamate=dh_carb,
                dh_abs_bicarbonate=dh_bicarb,
            )
            sys_tmp = ChemicalSystem(
                id=f"_FIT_H_{amine_name}",
                name=f"FitH {amine_name}",
                description="Temp enthalpy fit",
                components=["H2O", "CO2", amine_name, "N2", "O2"],
                amines=[spec],
                acid_gases=["CO2"],
                default_solvent_wt_frac=default_wt_frac,
                primary_amine=amine_name,
                equilibria_id=equilibria_id,
            )
            return KentEisenbergPackage(sys_tmp)

        # Precompute baseline differential enthalpy (dh_carb=0, dh_bicarb=0) and species slopes
        # Because H_L is strictly affine in (dh_carb, dh_bicarb), this makes optimization exact & instant!
        da = 5.0e-4
        pkg_zero = make_pkg(0.0, 0.0)
        slopes_carb = np.zeros(len(valid_rows), dtype=float)
        slopes_bicarb = np.zeros(len(valid_rows), dtype=float)
        offsets = np.zeros(len(valid_rows), dtype=float)
        dh_exp_arr = np.array([r["dH_exp_J"] for r in valid_rows], dtype=float)

        for idx, r in enumerate(valid_rows):
            n_am = r["wt_frac"] / mw_kg_mol
            n_w = (1.0 - r["wt_frac"]) / mw_h2o
            a_lo = max(1.0e-5, r["alpha"] - da)
            a_hi = r["alpha"] + da
            dn_co2 = (a_hi - a_lo) * n_am
            fl_lo = {"H2O": n_w, amine_name: n_am, "CO2": a_lo * n_am, "N2": 0.0, "O2": 0.0}
            fl_hi = {"H2O": n_w, amine_name: n_am, "CO2": a_hi * n_am, "N2": 0.0, "O2": 0.0}
            s_lo = pkg_zero.speciate(r["T_K"], fl_lo)
            s_hi = pkg_zero.speciate(r["T_K"], fl_hi)

            h0_lo = pkg_zero.liquid_enthalpy(r["T_K"], fl_lo, spec=s_lo)
            h0_hi = pkg_zero.liquid_enthalpy(r["T_K"], fl_hi, spec=s_hi)
            offsets[idx] = (h0_hi - h0_lo) / dn_co2 - h_ig("CO2", r["T_K"])

            dn_hco3 = (
                s_hi.concentrations.get("HCO3-", 0.0) * s_hi.liquid_volume_L
                - s_lo.concentrations.get("HCO3-", 0.0) * s_lo.liquid_volume_L
            )
            slopes_bicarb[idx] = dn_hco3 / dn_co2

            if forms_carbamate:
                dn_carb = (
                    s_hi.concentrations.get(f"{amine_name}COO-", 0.0) * s_hi.liquid_volume_L
                    - s_lo.concentrations.get(f"{amine_name}COO-", 0.0) * s_lo.liquid_volume_L
                )
                slopes_carb[idx] = dn_carb / dn_co2

        if forms_carbamate:
            sol = least_squares(
                lambda x: (offsets + slopes_carb * x[0] + slopes_bicarb * x[1] - dh_exp_arr) * 1.0e-3,
                x0=np.array([-82000.0, -58000.0]),
                bounds=(np.array([-130000.0, -100000.0]), np.array([-25000.0, -20000.0])),
            )
            dh_carb_fit = float(sol.x[0])
            dh_bicarb_fit = float(sol.x[1])
        else:
            sol = least_squares(
                lambda x: (offsets + slopes_bicarb * x[0] - dh_exp_arr) * 1.0e-3,
                x0=np.array([-58000.0]),
                bounds=(np.array([-110000.0]), np.array([-20000.0])),
            )
            dh_carb_fit = 0.0
            dh_bicarb_fit = float(sol.x[0])

        dh_pred_j = offsets + slopes_carb * dh_carb_fit + slopes_bicarb * dh_bicarb_fit
        rmse_kj = float(np.sqrt(np.mean(((dh_pred_j - dh_exp_arr) * 1.0e-3) ** 2)))
        aard_pct = float(100.0 * np.mean(np.abs(dh_pred_j - dh_exp_arr) / np.maximum(np.abs(dh_exp_arr), 1.0)))

        parity_points = []
        for idx, r in enumerate(valid_rows):
            parity_points.append(
                {
                    "T_C": r["T_C"],
                    "alpha": r["alpha"],
                    "dH_exp_kJ_mol": float(dh_exp_arr[idx] * 1.0e-3),
                    "dH_calc_kJ_mol": float(dh_pred_j[idx] * 1.0e-3),
                }
            )

        names = ["dh_abs_bicarbonate_J_mol"]
        if forms_carbamate:
            names.insert(0, "dh_abs_carbamate_J_mol")
        return {
            "uncertainty": compute_regression_statistics(
                dh_pred_j - dh_exp_arr, sol.jac * 1000.0, names, sol.x,
            ),
            "amine_name": amine_name,
            "dh_abs_carbamate_J_mol": dh_carb_fit,
            "dh_abs_bicarbonate_J_mol": dh_bicarb_fit,
            "sign_flipped_exothermic": sign_flipped,
            "metrics": {
                "rmse_kJ_mol": rmse_kj,
                "aard_pct": aard_pct,
                "n_points": len(valid_rows),
            },
            "points": parity_points,
        }
    finally:
        if prev_comp is not None:
            COMPONENT_DATABANK[amine_name] = prev_comp
        else:
            COMPONENT_DATABANK.pop(amine_name, None)
