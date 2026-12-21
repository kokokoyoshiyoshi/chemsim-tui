"""Unit-aware CSV/TSV/whitespace table parser for experimental and simulation datasets."""

from __future__ import annotations

import csv
import io
import re
from typing import Any

from chemsim.core.units import C_to_K, K_to_C


def _clean_header(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def _detect_delimiter(lines: list[str]) -> str | None:
    sample = "\n".join(lines[:5])
    for delim in ("\t", ",", ";"):
        if delim in sample:
            return delim
    return None


def parse_table(
    text: str,
    mw_g_mol: float | None = None,
    default_wt_frac: float | None = None,
) -> list[dict[str, float]]:
    """Parse pasted CSV/TSV/whitespace table text into unit-normalized SI rows.

    Recognizes common column aliases for temperature (C/K), partial/vapor pressure
    (Pa/kPa/bar/mmHg/atm), amine concentration (wt_frac / wt%), CO2 loading,
    absorption heat (kJ/mol or J/mol), liquid density (kg/m3 or g/cm3),
    liquid Cp (J/(mol*K) or kJ/(kg*K)), pKa/lnK/dG, and column stage profiles.
    """
    raw_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(raw_lines) < 2:
        raise ValueError("Table must contain a header line and at least one numeric row.")

    delim = _detect_delimiter(raw_lines)
    if delim is not None:
        reader = csv.reader(io.StringIO("\n".join(raw_lines)), delimiter=delim)
        rows_raw = [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]
    else:
        rows_raw = [re.split(r"\s+", ln) for ln in raw_lines]

    if len(rows_raw) < 2:
        raise ValueError("No data rows found in table.")

    headers_raw = rows_raw[0]
    headers_norm = [_clean_header(h) for h in headers_raw]
    parsed_rows: list[dict[str, float]] = []

    for row_idx, cells in enumerate(rows_raw[1:], start=2):
        if len(cells) < len(headers_norm):
            cells = cells + [""] * (len(headers_norm) - len(cells))

        out: dict[str, float] = {}
        temp_unit_hint: str | None = None

        for h_raw, h_norm, cell in zip(headers_raw, headers_norm, cells):
            if cell == "":
                continue
            try:
                val = float(cell)
            except ValueError as exc:
                raise ValueError(
                    f"Row {row_idx}, column '{h_raw}': expected number, got '{cell}'."
                ) from exc

            # Temperature
            if h_norm in ("t_c", "temp_c", "temperature_c", "t_degc", "tc"):
                out["T_C"] = val
                out["T_K"] = C_to_K(val)
                temp_unit_hint = "C"
            elif h_norm in ("t_k", "temp_k", "temperature_k", "tk"):
                out["T_K"] = val
                out["T_C"] = K_to_C(val)
                temp_unit_hint = "K"
            elif h_norm in ("t", "temp", "temperature"):
                if val < 200.0 and temp_unit_hint != "K":
                    out["T_C"] = val
                    out["T_K"] = C_to_K(val)
                else:
                    out["T_K"] = val
                    out["T_C"] = K_to_C(val)

            # Pressures (P_CO2 / Psat)
            elif h_norm in ("p_co2_kpa", "pco2_kpa", "p_kpa", "psat_kpa", "p_sat_kpa", "p_co2", "pco2", "psat", "p_sat", "p"):
                out["P_kPa"] = val
                out["P_Pa"] = val * 1.0e3
            elif h_norm in ("p_co2_pa", "pco2_pa", "p_pa", "psat_pa", "p_sat_pa"):
                out["P_Pa"] = val
                out["P_kPa"] = val * 1.0e-3
            elif h_norm in ("p_co2_bar", "pco2_bar", "p_bar", "psat_bar", "p_sat_bar"):
                out["P_Pa"] = val * 1.0e5
                out["P_kPa"] = val * 100.0
            elif h_norm in ("p_co2_mmhg", "pco2_mmhg", "p_mmhg", "psat_mmhg", "p_sat_mmhg"):
                out["P_Pa"] = val * 133.3223684
                out["P_kPa"] = out["P_Pa"] * 1.0e-3
            elif h_norm in ("p_co2_atm", "pco2_atm", "p_atm", "psat_atm", "p_sat_atm"):
                out["P_Pa"] = val * 101325.0
                out["P_kPa"] = out["P_Pa"] * 1.0e-3

            # Solvent concentration (weight fraction)
            elif h_norm in ("wt_frac", "w_amine", "amine_wt_frac", "wt"):
                out["wt_frac"] = val / 100.0 if val > 1.0 else val
            elif h_norm in ("wt_pct", "amine_wt_pct", "wt_percent") or "%" in h_raw:
                out["wt_frac"] = val / 100.0 if val > 1.0 else val

            # CO2 loading
            elif h_norm in ("alpha", "loading", "co2_loading", "alpha_co2"):
                out["alpha"] = val

            # Absorption enthalpy
            elif h_norm in ("dh_abs_kj_mol", "dh_abs", "heat_of_absorption", "dh_abs_kj"):
                out["dH_abs_kJ_mol"] = val
            elif h_norm in ("dh_abs_j_mol", "dh_j_mol"):
                out["dH_abs_kJ_mol"] = val * 1.0e-3

            # Density
            elif h_norm in ("rho_kg_m3", "rho", "density"):
                out["rho_kg_m3"] = val * 1000.0 if val < 5.0 else val
            elif h_norm in ("rho_g_cm3", "rho_g_ml", "density_g_cm3"):
                out["rho_kg_m3"] = val * 1000.0

            # Dynamic viscosity (SI: Pa*s)
            elif h_norm in ("mu_pa_s", "viscosity_pa_s", "visc_pa_s"):
                out["mu_Pa_s"] = val
            elif h_norm in ("mu_mpa_s", "mu_cp", "viscosity_mpa_s", "viscosity_cp", "visc_mpa_s", "visc_cp"):
                out["mu_Pa_s"] = val * 1.0e-3
            elif h_norm in ("mu", "viscosity", "visc"):
                # Heuristic: values >= 0.2 are almost certainly mPa*s (cP); < 0.2 are Pa*s
                out["mu_Pa_s"] = val * 1.0e-3 if val >= 0.2 else val

            # Heat capacity
            elif h_norm in ("cp_j_mol_k", "cp_liq", "cp"):
                out["Cp_J_mol_K"] = val
            elif h_norm in ("cp_kj_kg_k", "cp_j_g_k", "cp_mass"):
                if mw_g_mol is None or mw_g_mol <= 0.0:
                    raise ValueError(
                        "mw_g_mol is required to convert mass heat capacity (kJ/kg/K) to molar Cp (J/mol/K)."
                    )
                out["Cp_J_mol_K"] = val * mw_g_mol

            # Equilibrium / DFT columns
            elif h_norm == "pka":
                out["pKa"] = val
            elif h_norm == "lnk":
                out["lnK"] = val
            elif h_norm == "log10k":
                out["lnK"] = val * 2.302585092994046
            elif h_norm in ("dg_kj_mol", "dg", "delta_g"):
                out["dG_kJ_mol"] = val
            elif h_norm in ("dh_kj_mol", "dh", "delta_h"):
                out["dH_kJ_mol"] = val

            # Column stage profiles
            elif h_norm == "stage":
                out["stage"] = val
            elif h_norm in ("y_co2", "yco2"):
                out["y_CO2"] = val / 100.0 if val > 1.0 else val
            elif h_norm in ("y_co2_pct", "yco2_pct"):
                out["y_CO2"] = val / 100.0
            elif h_norm in ("y_h2o", "yh2o"):
                out["y_H2O"] = val / 100.0 if val > 1.0 else val
            elif h_norm in ("y_h2o_pct", "yh2o_pct"):
                out["y_H2O"] = val / 100.0
            else:
                out[h_norm] = val

        if default_wt_frac is not None and "wt_frac" not in out:
            out["wt_frac"] = float(default_wt_frac)

        if out:
            parsed_rows.append(out)

    return parsed_rows


def normalize_points(
    points: list[dict[str, Any]] | None,
    csv_text: str | None,
    mw_g_mol: float | None = None,
    default_wt_frac: float | None = None,
) -> list[dict[str, float]]:
    """Normalize either structured point dicts or CSV/TSV text into parsed rows."""
    if csv_text and csv_text.strip():
        return parse_table(csv_text, mw_g_mol=mw_g_mol, default_wt_frac=default_wt_frac)
    if not points:
        raise ValueError("Provide either 'csv_text' or non-empty 'points'.")

    normalized: list[dict[str, float]] = []
    for raw in points:
        row: dict[str, float] = {}
        for k, v in raw.items():
            if v is not None:
                row[k] = float(v)
        if "T_C" in row and "T_K" not in row:
            row["T_K"] = C_to_K(row["T_C"])
        elif "T_K" in row and "T_C" not in row:
            row["T_C"] = K_to_C(row["T_K"])
        if "P_kPa" in row and "P_Pa" not in row:
            row["P_Pa"] = row["P_kPa"] * 1.0e3
        elif "P_Pa" in row and "P_kPa" not in row:
            row["P_kPa"] = row["P_Pa"] * 1.0e-3
        elif "P_CO2_kPa" in row and "P_Pa" not in row:
            row["P_kPa"] = row["P_CO2_kPa"]
            row["P_Pa"] = row["P_CO2_kPa"] * 1.0e3
        if "wt_frac" not in row and default_wt_frac is not None:
            row["wt_frac"] = float(default_wt_frac)
        elif "wt_frac" in row and row["wt_frac"] > 1.0:
            row["wt_frac"] = row["wt_frac"] / 100.0
        normalized.append(row)
    return normalized
