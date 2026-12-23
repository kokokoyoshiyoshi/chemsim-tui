"""Local regression uncertainty and information-criterion model comparison."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import t

_CRITERIA = ("aic", "aicc", "bic")


def _validate_criterion(criterion):
    if criterion not in _CRITERIA:
        raise ValueError(f"Unknown information criterion: {criterion!r}")


def compute_regression_statistics(
    residuals,
    jacobian,
    param_names,
    param_values,
    *,
    n_obs=None,
    confidence=0.95,
    regularized=False,
    derived_transforms=None,
) -> dict[str, Any]:
    """Estimate local uncertainty and Gaussian criteria from least-squares data rows.

    A fit with a robust loss may supply the optimizer's loss-adjusted Jacobian.
    Its intervals are local approximations conditional on any fixed parameters.
    """
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim != 1:
        raise ValueError("Residuals must be a one-dimensional array.")
    jacobian = np.asarray(jacobian, dtype=float)
    values = np.asarray(param_values, dtype=float)
    names = list(param_names)
    k = len(names)
    n = len(residuals) if n_obs is None else n_obs
    if (
        jacobian.shape != (len(residuals), k)
        or values.shape != (k,)
        or not 0 <= n <= len(residuals)
        or not 0 < confidence < 1
    ):
        raise ValueError("Invalid regression dimensions, observation count, or confidence level.")
    data = residuals[:n]
    rss = float(data @ data)
    dof = n - k
    variance = rss / dof if dof > 0 else None
    warnings = []
    if variance is None:
        warnings.append("Insufficient residual degrees of freedom (n_obs <= n_params).")

    condition = None
    rank_deficient = False
    covariance = None
    if k:
        _, singular, vt = np.linalg.svd(jacobian[:n], full_matrices=False)
        keep = singular > 1e-12 * singular[0] if n else np.zeros(0, dtype=bool)
        rank_deficient = int(keep.sum()) < k
        if rank_deficient:
            warnings.append(
                "Rank-deficient Jacobian. Pseudoinverse intervals may understate uncertainty."
            )
        if n >= k and singular[-1] > 0:
            condition = float(singular[0] / singular[-1])
        if condition is not None and condition > 1e4:
            warnings.append("Possible multicollinearity (Jacobian condition number > 1e4).")
        if variance is not None:
            basis = vt[keep].T / singular[keep]
            covariance = variance * (basis @ basis.T)

    t_value = float(t.ppf(0.5 + confidence / 2, dof)) if dof > 0 else None

    def interval(name, value, se):
        margin = t_value * se if se is not None else None
        return {
            "name": name,
            "value": float(value),
            "std_err": se,
            "ci_low": float(value - margin) if margin is not None else None,
            "ci_high": float(value + margin) if margin is not None else None,
        }

    errors = (
        np.sqrt(np.maximum(0, covariance.diagonal())).tolist()
        if covariance is not None
        else [None] * k
    )
    parameters = []
    for name, value, se in zip(names, values, errors):
        row = interval(name, value, se)
        row["rel_se_pct"] = float(100 * se / abs(value)) if se is not None and value else None
        parameters.append(row)

    pairs = []
    correlation = None
    if covariance is not None:
        denom = np.outer(errors, errors)
        coefficients = np.divide(covariance, denom, out=np.zeros_like(covariance), where=denom > 0)
        matrix = np.clip(coefficients, -1, 1).astype(object)
        matrix[denom == 0] = None
        np.fill_diagonal(matrix, 1.0)
        correlation = {"names": names, "values": matrix.tolist()}
        for i, j in zip(*np.triu_indices(k, 1)):
            r = matrix[i, j]
            if r is not None and abs(r) > 0.95:
                pairs.append({"param1": names[i], "param2": names[j], "correlation": r})
                warnings.append(f"High parameter correlation: {names[i]} / {names[j]} (r={r:.3f}).")

    derived = []
    for transform in derived_transforms or ():
        gradient = np.asarray(transform["gradient"], dtype=float)
        if gradient.shape != (k,):
            raise ValueError("Derived gradient must have one entry per parameter.")
        se = math.sqrt(max(0, gradient @ covariance @ gradient)) if covariance is not None else None
        derived.append(interval(transform["name"], transform["value"], se))

    p_eff = k + 1
    likelihood_term = n * math.log(max(rss, 1e-30) / n) if n else None
    aic = likelihood_term + 2 * p_eff if n else None
    return {
        "n_obs": n,
        "n_params": k,
        "dof": dof,
        "confidence_level": confidence,
        "rss": rss,
        "residual_std": math.sqrt(variance) if variance is not None else None,
        "condition_number": condition,
        "rank_deficient": rank_deficient,
        "regularized": regularized,
        "aic": aic,
        "aicc": aic + 2 * p_eff * (p_eff + 1) / (n - p_eff - 1) if n > p_eff + 1 else None,
        "bic": likelihood_term + p_eff * math.log(n) if n else None,
        "parameters": parameters,
        "derived_parameters": derived,
        "correlation_matrix": correlation,
        "high_correlation_pairs": pairs,
        "warnings": warnings,
    }


def compare_fit_results(candidates, *, criterion="aicc") -> dict[str, Any]:
    """Rank fits and normalize weights using AICc or AIC deltas."""
    _validate_criterion(criterion)
    ranking = []
    for candidate in candidates:
        fit = candidate["fit_result"]
        stats = fit["uncertainty"]
        ranking.append(
            {
                "model_id": candidate["model_id"],
                "label": candidate["label"],
                **{key: stats[key] for key in ("n_obs", "n_params", "dof", *_CRITERIA)},
                **{key: fit.get("metrics", {}).get(key) for key in ("aard_pct", "rmsle", "r2_log")},
            }
        )
    warnings = []
    missing_aicc = any(row["aicc"] is None for row in ranking)
    used = "aic" if criterion == "aicc" and missing_aicc else criterion
    if used != criterion:
        warnings.append("AICc unavailable for at least one candidate. Ranking by AIC.")
    if len({row["n_obs"] for row in ranking}) > 1:
        warnings.append("Candidates differ in n_obs. Compare models on the same observations.")
    for key in _CRITERIA:
        minimum = min((row[key] for row in ranking if row[key] is not None), default=None)
        for row in ranking:
            row[f"delta_{key}"] = row[key] - minimum if row[key] is not None else None
    weight_criterion = "aic" if missing_aicc or criterion == "aic" else "aicc"
    ranking.sort(key=lambda row: (row[used] is None, row[used]))
    weights = [
        math.exp(-delta / 2) if (delta := row[f"delta_{weight_criterion}"]) is not None else 0.0
        for row in ranking
    ]
    total = sum(weights)
    for rank, (row, weight) in enumerate(zip(ranking, weights), start=1):
        row.update(rank=rank, akaike_weight=weight / total if total else None)
    return {
        "requested_criterion": criterion,
        "criterion": used,
        "weight_criterion": weight_criterion,
        "ranking": ranking,
        "warnings": warnings,
    }


def compare_vle_models(
    amine_name,
    mw_g_mol,
    *,
    points=None,
    csv_text=None,
    default_wt_frac=0.30,
    density_params=(1000.0, -0.75),
    include_enrtl=True,
    include_non_carbamate=True,
    criterion="aicc",
) -> dict[str, Any]:
    """Compare reaction mechanisms on a common CO2 log-pressure dataset."""
    from chemsim.fitting.enrtl_fitter import fit_vle_enrtl
    from chemsim.fitting.vle_fitter import fit_vle_kent_eisenberg

    _validate_criterion(criterion)
    fitters = [("ke", "KE", fit_vle_kent_eisenberg)]
    if include_enrtl:
        fitters.append(("enrtl", "e-NRTL", fit_vle_enrtl))
    models = {}
    candidates = []
    failures = []
    for prefix, label, fitter in fitters:
        for carbamate in (True, False) if include_non_carbamate else (True,):
            mechanism = "carbamate" if carbamate else "bicarbonate"
            model_id = f"{prefix}_{mechanism}"
            model = {"model_id": model_id, "label": f"{label} {mechanism}"}
            models[model_id] = model
            try:
                model["fit_result"] = fitter(
                    amine_name,
                    mw_g_mol,
                    carbamate,
                    points=points,
                    csv_text=csv_text,
                    default_wt_frac=default_wt_frac,
                    density_params=density_params,
                )
                if not model["fit_result"].get("converged", True):
                    raise RuntimeError("Optimizer did not converge.")
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                model["error"] = str(exc)
                failures.append(f"{model_id}: {exc}")
            else:
                candidates.append(model)
    result = compare_fit_results(candidates, criterion=criterion)
    result["warnings"].extend(failures)
    result["models"] = models
    result["best_model_id"] = result["ranking"][0]["model_id"] if result["ranking"] else None
    return result
