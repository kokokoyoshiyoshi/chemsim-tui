"""Converter from quantum chemistry (DFT) energetics and pKa tables to ln K = A + B/T."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from chemsim.core.units import C_W0, R_GAS, C_to_K
from chemsim.fitting.parsers import normalize_points
from chemsim.fitting.statistics import compute_regression_statistics


def convert_dft_or_pka(
    T_C: float = 25.0,
    pKa: float | None = None,
    dG_kJ_mol: float | None = None,
    dH_kJ_mol: float | None = None,
    reaction_direction: str = "deprotonation",  # "deprotonation" (BH+ -> B + H+) | "protonation" (B + H+ -> BH+)
    basis: str = "molarity",  # "molarity" | "molality" | "mole_fraction"
    solvent_stoich_delta: int = 1,
    points: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
) -> dict[str, Any]:
    """Convert DFT free-energy/enthalpy or pKa(T) data into Kent-Eisenberg ln K_p = A + B/T.

    ChemSim defines amine protonation dissociation on a mol/L basis as:
        BH+ <-> B + H+,  K_p = [B][H+] / [BH+]
    so ln(K_p) = -ln(10) * pKa = A + B / T.
    """
    basis_shift = math.log(C_W0) * solvent_stoich_delta if basis == "mole_fraction" else 0.0
    sign = 1.0 if reaction_direction == "deprotonation" else -1.0

    # Multi-temperature table mode
    if (csv_text and csv_text.strip()) or points:
        rows = normalize_points(points, csv_text)
        if len(rows) < 2:
            raise ValueError("Multi-temperature table requires at least 2 rows.")

        T_list: list[float] = []
        lnK_list: list[float] = []
        pts_out: list[dict[str, float]] = []

        for r in rows:
            if "T_K" not in r:
                raise ValueError("Each row must include T_C or T_K.")
            tk = float(r["T_K"])
            if "pKa" in r:
                ln_k_raw = -math.log(10.0) * float(r["pKa"])
            elif "lnK" in r:
                ln_k_raw = sign * float(r["lnK"])
            elif "dG_kJ_mol" in r:
                ln_k_raw = -(sign * float(r["dG_kJ_mol"]) * 1.0e3) / (R_GAS * tk)
            else:
                raise ValueError("Table rows must provide pKa, lnK, or dG_kJ_mol.")
            ln_k = ln_k_raw + basis_shift
            T_list.append(tk)
            lnK_list.append(ln_k)
            pts_out.append({"T_C": float(r["T_C"]), "lnK_exp": ln_k, "pKa_exp": -ln_k / math.log(10.0)})

        T_arr = np.array(T_list, dtype=float)
        lnK_arr = np.array(lnK_list, dtype=float)
        X = np.column_stack([np.ones_like(T_arr), 1.0 / T_arr])
        coef, *_ = np.linalg.lstsq(X, lnK_arr, rcond=None)
        A, B = float(coef[0]), float(coef[1])

        pred = A + B / T_arr
        ss_tot = float(np.sum((lnK_arr - np.mean(lnK_arr)) ** 2))
        r2 = float(1.0 - np.sum((pred - lnK_arr) ** 2) / ss_tot) if ss_tot > 1e-12 else 1.0

        for idx, pt in enumerate(pts_out):
            pt["lnK_calc"] = float(pred[idx])
            pt["pKa_calc"] = float(-pred[idx] / math.log(10.0))

        t25 = C_to_K(25.0)
        lnK_25 = A + B / t25
        dh_kj = -B * R_GAS * 1.0e-3
        ds_j_mol_k = A * R_GAS

        return {
            "mode": "table",
            "uncertainty": compute_regression_statistics(
                pred - lnK_arr, X, ["A", "B"], coef,
                derived_transforms=[
                    {
                        "name": "pKa_25C", "value": -lnK_25 / math.log(10.0),
                        "gradient": [-1 / math.log(10.0), -1 / (t25 * math.log(10.0))],
                    },
                    {"name": "dH_deprot_kJ_mol", "value": dh_kj, "gradient": [0.0, -R_GAS * 1e-3]},
                ],
            ),
            "protonation_lnK_coeffs": [A, B, 0.0, 0.0],
            "pKa_25C": float(-lnK_25 / math.log(10.0)),
            "dH_deprot_kJ_mol": float(dh_kj),
            "dS_deprot_J_mol_K": float(ds_j_mol_k),
            "r2": r2,
            "points": pts_out,
        }

    # Single-temperature DFT / pKa mode
    tk = C_to_K(T_C)
    if pKa is not None:
        lnK_T = -math.log(10.0) * float(pKa) + basis_shift
    elif dG_kJ_mol is not None:
        lnK_T = -(sign * float(dG_kJ_mol) * 1.0e3) / (R_GAS * tk) + basis_shift
    else:
        raise ValueError("Provide either pKa, dG_kJ_mol, or a multi-temperature table.")

    dh_eff_kj = float(sign * dH_kJ_mol) if dH_kJ_mol is not None else 48.0
    B = -(dh_eff_kj * 1.0e3) / R_GAS
    A = lnK_T - B / tk

    t25 = C_to_K(25.0)
    lnK_25 = A + B / t25
    ds_j_mol_k = A * R_GAS

    curve_T = np.linspace(20.0, 120.0, 11)
    pts = [
        {
            "T_C": float(tc),
            "lnK_calc": float(A + B / C_to_K(float(tc))),
            "pKa_calc": float(-(A + B / C_to_K(float(tc))) / math.log(10.0)),
        }
        for tc in curve_T
    ]

    return {
        "mode": "single_point",
        "protonation_lnK_coeffs": [float(A), float(B), 0.0, 0.0],
        "pKa_25C": float(-lnK_25 / math.log(10.0)),
        "dH_deprot_kJ_mol": float(dh_eff_kj),
        "dS_deprot_J_mol_K": float(ds_j_mol_k),
        "r2": 1.0,
        "points": pts,
    }
