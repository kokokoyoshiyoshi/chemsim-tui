"""One-command solvent import pipeline: validate -> fit -> register -> error report."""

from __future__ import annotations

from typing import Any

from chemsim.core.components import COMPONENT_DATABANK, AmineSpec, ChemicalSystem, Component
from chemsim.databank.store import get_store_path, save_custom_system
from chemsim.fitting.enrtl_fitter import fit_enrtl_tau, fit_vle_enrtl
from chemsim.fitting.enthalpy_fitter import fit_absorption_heat
from chemsim.fitting.parsers import normalize_points
from chemsim.fitting.pure_props_fitter import (
    fit_liquid_cp,
    fit_liquid_density,
    fit_loaded_density,
    fit_loaded_viscosity,
    fit_vapor_pressure,
)
from chemsim.fitting.vle_fitter import fit_vle_kent_eisenberg
from chemsim.thermo.chemistry import get_default_equilibria_id


def _pad4(vals: list[float] | tuple[float, ...] | None) -> tuple[float, float, float, float] | None:
    if not vals:
        return None
    p = [float(x) for x in vals] + [0.0, 0.0, 0.0, 0.0]
    return (p[0], p[1], p[2], p[3])


def _check_dataset_anomalies(
    label: str,
    rows: list[dict[str, float]],
    *,
    require_p: bool = False,
    require_rho: bool = False,
    require_mu: bool = False,
) -> list[str]:
    """Run range and sanity checks on parsed SI rows and return human-readable warnings."""
    warnings: list[str] = []
    if not rows:
        warnings.append(f"[{label}] No numeric rows parsed.")
        return warnings

    temps_c = [r["T_C"] for r in rows if "T_C" in r]
    if temps_c:
        if min(temps_c) < -10.0 or max(temps_c) > 220.0:
            warnings.append(
                f"[{label}] Temperature range [{min(temps_c):.1f}, {max(temps_c):.1f}] C is unusual for aqueous amine capture."
            )
        if len({round(t, 1) for t in temps_c}) < 2:
            warnings.append(
                f"[{label}] Single-temperature dataset detected; temperature slopes cannot be uniquely identified."
            )

    if require_p:
        bad_p = sum(1 for r in rows if r.get("P_Pa", -1.0) <= 0.0)
        if bad_p:
            warnings.append(f"[{label}] {bad_p} row(s) had non-positive pressure and will be skipped.")
        alphas = [r["alpha"] for r in rows if "alpha" in r]
        if alphas:
            if min(alphas) <= 0.0:
                warnings.append(f"[{label}] Found non-positive CO2 loading (alpha <= 0).")
            if max(alphas) > 1.5:
                warnings.append(f"[{label}] Found unusually high CO2 loading (max alpha={max(alphas):.2f}).")

    if require_rho:
        rhos = [r["rho_kg_m3"] for r in rows if "rho_kg_m3" in r]
        if rhos and (min(rhos) < 600.0 or max(rhos) > 1600.0):
            warnings.append(
                f"[{label}] Liquid density range [{min(rhos):.1f}, {max(rhos):.1f}] kg/m3 is outside typical aqueous amine bounds."
            )

    if require_mu:
        mus = [r["mu_Pa_s"] for r in rows if "mu_Pa_s" in r]
        if mus and (min(mus) < 1.0e-4 or max(mus) > 0.2):
            warnings.append(
                f"[{label}] Viscosity range [{min(mus)*1e3:.3f}, {max(mus)*1e3:.3f}] mPa*s is outside typical bounds."
            )

    return warnings


def import_solvent_pipeline(
    spec: dict[str, Any],
    *,
    vle_csv: str | None = None,
    density_csv: str | None = None,
    viscosity_csv: str | None = None,
    psat_csv: str | None = None,
    cp_csv: str | None = None,
    heat_csv: str | None = None,
    fit_enrtl: bool = False,
    ion_pair_tau: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """End-to-end solvent import: anomaly check -> fit -> register -> error report."""
    amine_name = str(spec.get("amine_name") or spec.get("amine") or "").strip().upper()
    if not amine_name:
        raise ValueError("spec must specify 'amine_name'.")
    mw_g_mol = float(spec.get("mw_g_mol") or spec.get("mw") or 0.0)
    if mw_g_mol <= 0.0:
        raise ValueError("spec must specify positive 'mw_g_mol'.")

    forms_carbamate = bool(spec.get("forms_carbamate", True))
    default_wt_frac = float(spec.get("default_wt_frac", 0.30))
    sys_id = str(spec.get("system_id") or f"{amine_name}_CO2").strip().upper()
    formula = str(spec.get("formula") or amine_name)
    source = str(spec.get("source") or "")
    notes = str(spec.get("notes") or "")
    valence = int(spec.get("valence", 1))

    warnings: list[str] = []
    fit_reports: dict[str, Any] = {}
    fit_details: dict[str, Any] = {}
    transport_params: dict[str, Any] = dict(
        (spec.get("enrtl_params") or {}).get("transport_params", {})
    )

    # 1. Pure component properties (Psat, Cp, Density)
    psat_params = _pad4(spec.get("psat_params")) or (155.0, -14000.0, -18.5, 0.0)
    dh_vap_ref = float(spec.get("dh_vap_ref", 62000.0))
    dens_raw = spec.get("density_params")
    density_params = (
        (float(dens_raw[0]), float(dens_raw[1]))
        if isinstance(dens_raw, (list, tuple)) and len(dens_raw) >= 2
        else (1000.0, -0.75)
    )
    cp_raw = spec.get("cp_liq_coeffs")
    cp_liq_coeffs = (
        (float(cp_raw[0]), float(cp_raw[1]))
        if isinstance(cp_raw, (list, tuple)) and len(cp_raw) >= 2
        else (200.0, 0.30)
    )

    if psat_csv and psat_csv.strip():
        psat_rows = normalize_points(None, psat_csv)
        warnings.extend(_check_dataset_anomalies("psat", psat_rows, require_p=True))
        psat_res = fit_vapor_pressure(csv_text=psat_csv)
        psat_params = _pad4(psat_res["psat_params"]) or psat_params
        dh_vap_ref = float(psat_res["dh_vap_ref"])
        fit_reports["psat"] = psat_res["metrics"]
        fit_details["psat"] = psat_res

    if cp_csv and cp_csv.strip():
        cp_rows = normalize_points(None, cp_csv, mw_g_mol=mw_g_mol)
        warnings.extend(_check_dataset_anomalies("cp", cp_rows))
        cp_res = fit_liquid_cp(mw_g_mol=mw_g_mol, csv_text=cp_csv)
        cp_liq_coeffs = (float(cp_res["cp_liq_coeffs"][0]), float(cp_res["cp_liq_coeffs"][1]))
        fit_reports["cp_liq"] = cp_res["metrics"]
        fit_details["cp_liq"] = cp_res

    if density_csv and density_csv.strip():
        dens_rows = normalize_points(None, density_csv)
        warnings.extend(_check_dataset_anomalies("density", dens_rows, require_rho=True))
        has_alpha = any("alpha" in r for r in dens_rows) and (
            len({round(r.get("alpha", 0.0), 3) for r in dens_rows}) >= 2
        )
        if has_alpha:
            ld_res = fit_loaded_density(csv_text=density_csv)
            transport_params.update(ld_res["transport_params"])
            # Also update pure linear density from unloaded (alpha==0) subset if available
            unloaded = [r for r in dens_rows if r.get("alpha", 0.0) <= 1.0e-6]
            if len(unloaded) >= 2:
                pure_d = fit_liquid_density(points=unloaded)
                density_params = (
                    float(pure_d["density_params"][0]),
                    float(pure_d["density_params"][1]),
                )
            fit_reports["loaded_density"] = ld_res["metrics"]
            fit_details["loaded_density"] = ld_res
        else:
            d_res = fit_liquid_density(csv_text=density_csv)
            density_params = (
                float(d_res["density_params"][0]),
                float(d_res["density_params"][1]),
            )
            fit_reports["density"] = d_res["metrics"]
            fit_details["density"] = d_res

    if viscosity_csv and viscosity_csv.strip():
        mu_rows = normalize_points(None, viscosity_csv, default_wt_frac=default_wt_frac)
        warnings.extend(_check_dataset_anomalies("viscosity", mu_rows, require_mu=True))
        mu_res = fit_loaded_viscosity(csv_text=viscosity_csv, default_wt_frac=default_wt_frac)
        transport_params.update(mu_res["transport_params"])
        fit_reports["viscosity"] = mu_res["metrics"]
        fit_details["viscosity"] = mu_res

    # 2. VLE fitting (Kent-Eisenberg + optional e-NRTL)
    kp_tuple = _pad4(spec.get("protonation_lnK_coeffs"))
    kc_tuple = _pad4(spec.get("carbamate_lnK_coeffs")) if forms_carbamate else None
    enrtl_params: dict[str, Any] = dict(spec.get("enrtl_params") or {})
    enrtl_true_k: dict[str, tuple[float, float, float, float]] = {}
    for k, vals in (spec.get("enrtl_true_K_coeffs") or {}).items():
        padded = _pad4(vals)
        if padded is not None:
            enrtl_true_k[str(k)] = padded

    if vle_csv and vle_csv.strip():
        vle_rows = normalize_points(
            None, vle_csv, mw_g_mol=mw_g_mol, default_wt_frac=default_wt_frac
        )
        warnings.extend(_check_dataset_anomalies("vle", vle_rows, require_p=True))
        ke_res = fit_vle_kent_eisenberg(
            amine_name=amine_name,
            mw_g_mol=mw_g_mol,
            forms_carbamate=forms_carbamate,
            csv_text=vle_csv,
            default_wt_frac=default_wt_frac,
            density_params=density_params,
        )
        kp_tuple = _pad4(ke_res["protonation_lnK_coeffs"])
        if forms_carbamate and ke_res.get("carbamate_lnK_coeffs"):
            kc_tuple = _pad4(ke_res["carbamate_lnK_coeffs"])
        fit_reports["vle_ke"] = ke_res["metrics"]
        fit_details["vle_ke"] = ke_res
        if ke_res["metrics"]["aard_pct"] > 25.0:
            warnings.append(
                f"[vle_ke] High AARD ({ke_res['metrics']['aard_pct']:.1f}%); check data units or forms_carbamate setting."
            )

        if fit_enrtl:
            enrtl_res = fit_vle_enrtl(
                amine_name=amine_name,
                mw_g_mol=mw_g_mol,
                forms_carbamate=forms_carbamate,
                csv_text=vle_csv,
                default_wt_frac=default_wt_frac,
                density_params=density_params,
            )
            enrtl_params.update(enrtl_res["enrtl_params"])
            for k, vals in enrtl_res["enrtl_true_K_coeffs"].items():
                padded = _pad4(vals)
                if padded is not None:
                    enrtl_true_k[str(k)] = padded
            fit_reports["vle_enrtl"] = enrtl_res["metrics"]
            fit_details["vle_enrtl"] = enrtl_res

    if kp_tuple is None:
        raise ValueError(
            "Either vle_csv or spec['protonation_lnK_coeffs'] must be provided."
        )

    # 3. Absorption enthalpy fitting
    dh_carb = float(spec.get("dh_abs_carbamate", -80000.0)) if forms_carbamate else 0.0
    dh_bicarb = float(spec.get("dh_abs_bicarbonate", -58000.0))
    if heat_csv and heat_csv.strip():
        heat_res = fit_absorption_heat(
            amine_name=amine_name,
            mw_g_mol=mw_g_mol,
            forms_carbamate=forms_carbamate,
            protonation_lnK_coeffs=kp_tuple,
            carbamate_lnK_coeffs=kc_tuple,
            csv_text=heat_csv,
            default_wt_frac=default_wt_frac,
        )
        dh_carb = (
            float(heat_res.get("dh_abs_carbamate_J_mol", heat_res.get("dh_abs_carbamate", dh_carb)))
            if forms_carbamate else 0.0
        )
        dh_bicarb = float(heat_res.get("dh_abs_bicarbonate_J_mol", heat_res.get("dh_abs_bicarbonate", dh_bicarb)))
        fit_reports["absorption_heat"] = heat_res["metrics"]
        fit_details["absorption_heat"] = heat_res

    if transport_params:
        enrtl_params["transport_params"] = transport_params

    comp = Component(
        name=amine_name,
        formula=formula,
        mw=mw_g_mol * 1.0e-3,
        role="amine",
        volatile=True,
        cp_ig_coeffs=(15.0, 0.40, -2.2e-4, 5.0e-8),
        cp_liq_coeffs=cp_liq_coeffs,
        dh_vap_ref=dh_vap_ref,
        psat_model="dippr101",
        psat_params=psat_params,
        density_model="linear",
        density_params=density_params,
        source=source,
        notes=notes,
        is_custom=True,
    )
    amine_spec = AmineSpec(
        component_name=amine_name,
        protonation_lnK_coeffs=kp_tuple,
        forms_carbamate=forms_carbamate,
        carbamate_lnK_coeffs=kc_tuple,
        dh_abs_carbamate=dh_carb,
        dh_abs_bicarbonate=dh_bicarb,
        enrtl_true_K_coeffs=enrtl_true_k,
        valence=valence,
        protonation2_lnK_coeffs=_pad4(spec.get("protonation2_lnK_coeffs")),
        zwitterion_lnK_coeffs=_pad4(spec.get("zwitterion_lnK_coeffs")),
        dicarbamate_lnK_coeffs=_pad4(spec.get("dicarbamate_lnK_coeffs")),
        dh_abs_dicarbamate=float(spec.get("dh_abs_dicarbamate", 0.0)),
        source=source,
        notes=notes,
    )
    new_sys = ChemicalSystem(
        id=sys_id,
        name=str(spec.get("system_name") or f"CO2 / H2O / {amine_name} (+ N2, O2)"),
        description=str(
            spec.get("description")
            or f"Imported {'carbamate-forming' if forms_carbamate else 'bicarbonate-forming'} amine system ({amine_name})."
        ),
        components=["H2O", "CO2", amine_name, "N2", "O2"],
        amines=[amine_spec],
        acid_gases=["CO2"],
        strong_electrolytes=[],
        default_solvent_wt_frac=default_wt_frac,
        primary_amine=amine_name,
        equilibria_id=get_default_equilibria_id(),
        enrtl_params=enrtl_params,
        source=source,
        notes=notes,
        is_custom=True,
    )

    # Optional ion-pair tau refinement after system assembly
    if ion_pair_tau and vle_csv and vle_csv.strip():
        prev_c = COMPONENT_DATABANK.get(amine_name)
        COMPONENT_DATABANK[amine_name] = comp
        try:
            ip_res = fit_enrtl_tau(new_sys, csv_text=vle_csv)
            new_sys.enrtl_params = dict(ip_res["enrtl_params"])
            if transport_params:
                new_sys.enrtl_params["transport_params"] = transport_params
            fit_reports["vle_enrtl_ion_pair"] = ip_res["metrics"]
            fit_details["vle_enrtl_ion_pair"] = ip_res
        finally:
            if prev_c is not None:
                COMPONENT_DATABANK[amine_name] = prev_c
            else:
                COMPONENT_DATABANK.pop(amine_name, None)

    registered = False
    store_path = str(get_store_path())
    if not dry_run:
        comps_to_save = (
            []
            if (amine_name in COMPONENT_DATABANK and not COMPONENT_DATABANK[amine_name].is_custom)
            else [comp]
        )
        save_custom_system(new_sys, components=comps_to_save)
        registered = True

    return {
        "system_id": new_sys.id,
        "amine_name": amine_name,
        "registered": registered,
        "dry_run": dry_run,
        "store_path": store_path,
        "warnings": warnings,
        "fit_reports": fit_reports,
        "fit_details": fit_details,
        "enrtl_params": new_sys.enrtl_params,
    }
