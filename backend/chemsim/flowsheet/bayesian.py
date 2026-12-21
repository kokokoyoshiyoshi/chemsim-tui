"""Pure NumPy/SciPy Gaussian Process Regression (Matérn 5/2 ARD), Constrained Bayesian Optimization,
ParEGO Multi-Objective Bayesian Optimization, and Nearest-Neighbor Warm-Start Cache.

Designed specifically for ChemSim flowsheet optimization with zero extra dependencies
beyond ``numpy`` and ``scipy``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import math
import multiprocessing
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr

from chemsim.flowsheet.analysis import (
    _apply_warm_tears_from_sim_dict,
    _kpis_summary,
    serialize_simulation_result,
    solve_design_spec,
)
from chemsim.flowsheet.objectives import safe_eval_metric_expr
from chemsim.flowsheet.parametric import _evaluate_constraints, parse_constraint_expr
from chemsim.flowsheet.pareto import (
    _apply_var_value,
    _coerce_param_value,
)
from chemsim.flowsheet.serialization import flowsheet_from_dict
from chemsim.flowsheet.solver import FlowsheetSolver


def _extract_obj_value(
    sim_dict: dict[str, Any] | None,
    metric: str,
    extra_vars: dict[str, float] | None = None,
) -> float | None:
    if sim_dict is None:
        return None
    if extra_vars and metric in extra_vars:
        v = float(extra_vars[metric])
        return v if math.isfinite(v) else None
    kpis = sim_dict.get("kpis") or {}
    if metric in kpis and kpis[metric] is not None:
        v = float(kpis[metric])
        return v if math.isfinite(v) else None
    try:
        v = float(safe_eval_metric_expr(metric, sim_dict, extra_vars=extra_vars))
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _is_dominated(vec_p: list[float], vec_q: list[float]) -> bool:
    """Return True if minimization vector ``vec_p`` is Pareto-dominated by ``vec_q``."""
    return all(q <= p + 1.0e-12 for p, q in zip(vec_p, vec_q)) and any(
        q < p - 1.0e-12 for p, q in zip(vec_p, vec_q)
    )


class NearestNeighborWarmStartCache:
    """Stores converged flowsheet tear states in normalized parameter space for warm-starting.

    Unlike grid sweeps (which rely on serpentine adjacency), Bayesian Optimization jumps
    across parameter space. This cache retrieves the closest previously converged point in
    Euclidean distance so FlowsheetSolver and nested Design Spec start near the solution.
    """

    def __init__(self) -> None:
        self._xs: list[np.ndarray] = []
        self._sims: list[dict[str, Any]] = []
        self._ds_vals: list[float | None] = []

    def __len__(self) -> int:
        return len(self._xs)

    def add(
        self,
        x_norm: np.ndarray,
        sim_dict: dict[str, Any],
        ds_val: float | None = None,
    ) -> None:
        if not sim_dict.get("converged"):
            return
        self._xs.append(np.asarray(x_norm, dtype=float).copy())
        self._sims.append(sim_dict)
        self._ds_vals.append(float(ds_val) if ds_val is not None else None)

    def nearest(self, x_norm: np.ndarray) -> tuple[dict[str, Any] | None, float | None]:
        if not self._xs:
            return None, None
        x_q = np.asarray(x_norm, dtype=float)
        dists = [float(np.linalg.norm(x_q - x_i)) for x_i in self._xs]
        idx = int(np.argmin(dists))
        return self._sims[idx], self._ds_vals[idx]


class GaussianProcessRegressor:
    """Lightweight Matérn 5/2 ARD Gaussian Process Regressor using NumPy + SciPy only.

    Expects inputs ``X`` scaled to ``[0, 1]^d`` and automatically standardizes targets ``y``.
    Hyperparameters (ARD lengthscales, signal variance, observation noise) are fitted by
    maximizing the log marginal likelihood with multi-start L-BFGS-B.
    """

    def __init__(self, n_restarts: int = 3, seed: int = 42) -> None:
        self.n_restarts = max(1, int(n_restarts))
        self.seed = int(seed)
        self._X: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._lengthscales: np.ndarray | None = None
        self._signal_var: float = 1.0
        self._noise_var: float = 1.0e-4
        self._L_factor: tuple[np.ndarray, bool] | None = None
        self._alpha: np.ndarray | None = None

    @staticmethod
    def _matern52_kernel(
        X1: np.ndarray,
        X2: np.ndarray,
        lengthscales: np.ndarray,
        signal_var: float,
    ) -> np.ndarray:
        scaled_1 = X1 / lengthscales
        scaled_2 = X2 / lengthscales
        diff = scaled_1[:, None, :] - scaled_2[None, :, :]
        sq_dist = np.sum(diff * diff, axis=-1)
        dist = np.sqrt(np.maximum(sq_dist, 0.0))
        sqrt5_r = math.sqrt(5.0) * dist
        return signal_var * (1.0 + sqrt5_r + (5.0 / 3.0) * sq_dist) * np.exp(-sqrt5_r)

    def _fit_cholesky(
        self,
        X: np.ndarray,
        y_std: np.ndarray,
        lengthscales: np.ndarray,
        signal_var: float,
        noise_var: float,
    ) -> tuple[tuple[np.ndarray, bool], np.ndarray, float] | None:
        n = X.shape[0]
        K = self._matern52_kernel(X, X, lengthscales, signal_var)
        eye = np.eye(n)
        for jitter in (1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2):
            try:
                K_reg = K + (noise_var + jitter) * eye
                L_fac = cho_factor(K_reg, lower=True, check_finite=False)
                alpha = cho_solve(L_fac, y_std, check_finite=False)
                log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L_fac[0]), 1.0e-30))))
                nll = 0.5 * float(y_std @ alpha) + 0.5 * log_det + 0.5 * n * math.log(2.0 * math.pi)
                if math.isfinite(nll):
                    return L_fac, alpha, nll
            except Exception:
                continue
        return None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianProcessRegressor":
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).ravel()
        n, d = X_arr.shape
        if n < 1:
            raise ValueError("GaussianProcessRegressor requires at least 1 training point.")

        self._X = X_arr.copy()
        self._y_mean = float(np.mean(y_arr))
        std = float(np.std(y_arr))
        self._y_std = std if std > 1.0e-12 else 1.0
        y_norm = (y_arr - self._y_mean) / self._y_std

        if n < 3 or std <= 1.0e-12:
            ls = np.full(d, 0.5, dtype=float)
            sv = 1.0
            nv = 1.0e-4
            res = self._fit_cholesky(X_arr, y_norm, ls, sv, nv)
            if res is None:
                raise RuntimeError("Failed to factorize GP kernel matrix.")
            self._lengthscales = ls
            self._signal_var = sv
            self._noise_var = nv
            self._L_factor, self._alpha, _ = res
            return self

        # Optimize log-hyperparameters: [log(l_1..l_d), log(signal_var), log(noise_var)]
        bounds = [(-3.0, 2.5)] * d + [(-4.0, 3.0), (-11.0, -0.5)]

        def neg_lml(theta: np.ndarray) -> float:
            ls = np.exp(theta[:d])
            sv = float(math.exp(theta[d]))
            nv = float(math.exp(theta[d + 1]))
            out = self._fit_cholesky(X_arr, y_norm, ls, sv, nv)
            return out[2] if out is not None else 1.0e12

        rng = np.random.default_rng(self.seed + n)
        starts = [np.array([math.log(0.5)] * d + [0.0, math.log(1.0e-3)], dtype=float)]
        for _ in range(self.n_restarts - 1):
            t_rand = np.array(
                [rng.uniform(-1.5, 1.0) for _ in range(d)]
                + [rng.uniform(-1.0, 1.0), rng.uniform(-8.0, -2.0)],
                dtype=float,
            )
            starts.append(t_rand)

        best_theta = starts[0]
        best_val = neg_lml(best_theta)
        for t0 in starts:
            try:
                opt = minimize(
                    neg_lml,
                    t0,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 40},
                )
                if math.isfinite(opt.fun) and opt.fun < best_val:
                    best_val = float(opt.fun)
                    best_theta = opt.x.copy()
            except Exception:
                continue

        ls = np.exp(best_theta[:d])
        sv = float(math.exp(best_theta[d]))
        nv = float(math.exp(best_theta[d + 1]))
        final = self._fit_cholesky(X_arr, y_norm, ls, sv, nv)
        if final is None:
            ls = np.full(d, 0.5, dtype=float)
            sv, nv = 1.0, 1.0e-3
            final = self._fit_cholesky(X_arr, y_norm, ls, sv, nv)
        assert final is not None

        self._lengthscales = ls
        self._signal_var = sv
        self._noise_var = nv
        self._L_factor, self._alpha, _ = final
        return self

    def predict(self, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            self._X is None
            or self._lengthscales is None
            or self._L_factor is None
            or self._alpha is None
        ):
            raise RuntimeError("GaussianProcessRegressor must be fitted before predict().")

        Xt = np.atleast_2d(np.asarray(X_test, dtype=float))
        K_s = self._matern52_kernel(Xt, self._X, self._lengthscales, self._signal_var)
        mean_norm = K_s @ self._alpha

        # Compute predictive variance via Cholesky solve: diag(K_s @ K^{-1} @ K_s^T)
        K_inv_KsT = cho_solve(self._L_factor, K_s.T, check_finite=False)
        var_norm = self._signal_var - np.sum(K_s * K_inv_KsT.T, axis=1)
        var_norm = np.maximum(var_norm, 1.0e-12)

        mean = mean_norm * self._y_std + self._y_mean
        std = np.sqrt(var_norm) * self._y_std
        return mean, std


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _expected_improvement_min(
    mean: np.ndarray,
    std: np.ndarray,
    best_y: float,
    xi: float = 0.01,
) -> np.ndarray:
    """Expected Improvement for minimization: E[max(0, best_y - xi - Y)]."""
    safe_std = np.maximum(std, 1.0e-12)
    imp = best_y - xi - mean
    z = imp / safe_std
    ei = imp * ndtr(z) + safe_std * _norm_pdf(z)
    return np.where(std > 1.0e-12, np.maximum(ei, 0.0), 0.0)


def _lhs_unit_cube(n_pts: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
    samples = np.zeros((n_pts, n_dim), dtype=float)
    for j in range(n_dim):
        perm = rng.permutation(n_pts)
        samples[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_pts)) / float(n_pts)
    return samples


def _normalize_constraints(constraints: list[Any] | None) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for c in constraints or []:
        if isinstance(c, str):
            norm.append(parse_constraint_expr(c))
        elif isinstance(c, dict):
            norm.append(dict(c))
    return norm


def _constraint_violation(val: float, op: str, limit: float) -> float:
    """Return signed violation g(x) where g(x) <= 0 means feasible."""
    if op in (">=", ">"):
        return limit - val
    if op in ("<=", "<"):
        return val - limit
    if op == "==":
        return abs(val - limit)
    return 0.0


def _evaluate_candidate_core(
    flowsheet_dict: dict[str, Any],
    variables: list[dict[str, Any]],
    x_norm: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    warm_sim: dict[str, Any] | None,
    warm_ds: float | None,
    *,
    design_spec: dict[str, Any] | None = None,
    custom_metrics: dict[str, str] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    acceleration: str = "auto",
) -> dict[str, Any]:
    """Process-safe core evaluator for a single normalized candidate vector."""
    x_real = bounds_lo + x_norm * (bounds_hi - bounds_lo)
    mutated = copy.deepcopy(flowsheet_dict)
    param_values: dict[str, float | int] = {}
    extra_vars: dict[str, float] = {}

    for j, v in enumerate(variables):
        u_name = str(v["unit_name"])
        p_path = str(v["param_path"])
        coerced = _coerce_param_value(p_path, float(x_real[j]))
        mutated = _apply_var_value(mutated, u_name, p_path, float(coerced))
        key = f"{u_name}.{p_path}"
        param_values[key] = coerced
        extra_vars[f"var_{j}"] = float(coerced)
        extra_vars[f"{u_name}__{p_path.replace('.', '_')}"] = float(coerced)

    if warm_sim is not None:
        mutated = _apply_warm_tears_from_sim_dict(mutated, warm_sim)

    sim_dict: dict[str, Any] | None = None
    converged = False
    ds_val: float | None = None
    solved_fs = mutated
    err_msg: str | None = None

    try:
        if design_spec:
            ds_min = design_spec.get("min_value")
            ds_max = design_spec.get("max_value")
            ds_res = solve_design_spec(
                mutated,
                unit_name=str(design_spec["unit_name"]),
                param_path=str(design_spec["param_path"]),
                min_value=float(ds_min) if ds_min is not None else None,
                max_value=float(ds_max) if ds_max is not None else None,
                target_metric=str(design_spec.get("target_metric", "co2_capture_rate_pct")),
                target_value=float(design_spec.get("target_value", 90.0)),
                target_tol=float(design_spec.get("target_tol", 0.10)),
                max_evals=int(design_spec.get("max_evals", 16)),
                max_iter=max_iter,
                tol=tol,
                initial_guess=warm_ds,
            )
            converged = bool(ds_res.get("converged", False))
            sim_dict = ds_res.get("best_simulation")
            ds_val = ds_res.get("optimal_value")
            if ds_res.get("updated_flowsheet"):
                solved_fs = ds_res["updated_flowsheet"]
        else:
            fs_obj = flowsheet_from_dict(mutated)
            res = FlowsheetSolver(
                fs_obj, max_iter=max_iter, tol=tol, acceleration=acceleration
            ).solve()
            if not res.converged and warm_sim is not None:
                # Fallback to cold start with Anderson acceleration if warm start diverged
                cold_d = copy.deepcopy(flowsheet_dict)
                for j, v in enumerate(variables):
                    cold_d = _apply_var_value(
                        cold_d,
                        str(v["unit_name"]),
                        str(v["param_path"]),
                        float(_coerce_param_value(str(v["param_path"]), float(x_real[j]))),
                    )
                fs_cold = flowsheet_from_dict(cold_d)
                res_cold = FlowsheetSolver(
                    fs_cold,
                    max_iter=max_iter,
                    tol=tol,
                    acceleration="anderson",
                ).solve()
                if res_cold.converged or res_cold.max_rel_error < res.max_rel_error:
                    res = res_cold
                    fs_obj = fs_cold
            converged = bool(res.converged)
            sim_dict = serialize_simulation_result(res, fs_obj)
    except Exception as exc:
        err_msg = str(exc)

    cm_vals: dict[str, float] = {}
    if sim_dict is not None and custom_metrics:
        for cname, expr in custom_metrics.items():
            try:
                cm_vals[cname] = float(
                    safe_eval_metric_expr(expr, sim_dict, extra_vars={**extra_vars, **cm_vals})
                )
            except Exception:
                pass

    all_extra = {**extra_vars, **cm_vals}
    if sim_dict is not None and constraints:
        feasible, constraint_checks, _ = _evaluate_constraints(
            sim_dict, constraints, all_extra
        )
    else:
        feasible = bool(sim_dict is not None)
        constraint_checks = []
    constraint_violations: list[float | None] = []
    for chk in constraint_checks:
        act = chk.get("actual")
        if act is None:
            constraint_violations.append(None)
        else:
            constraint_violations.append(
                _constraint_violation(float(act), str(chk["op"]), float(chk["target"]))
            )

    return {
        "x_norm": x_norm.copy(),
        "params": param_values,
        "converged": converged,
        "feasible": bool(converged and feasible),
        "design_spec_value": float(ds_val) if ds_val is not None else None,
        "kpis": dict(sim_dict.get("kpis", {})) if sim_dict else {},
        "custom_metrics": cm_vals,
        "constraint_checks": constraint_checks,
        "constraint_violations": constraint_violations,
        "error": err_msg,
        "_sim_dict": sim_dict,
        "_solved_fs": solved_fs,
        "_all_extra": all_extra,
    }


def _eval_candidate_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    return _evaluate_candidate_core(
        task["flowsheet_dict"],
        task["variables"],
        task["x_norm"],
        task["bounds_lo"],
        task["bounds_hi"],
        task["warm_sim"],
        task["warm_ds"],
        design_spec=task["design_spec"],
        custom_metrics=task["custom_metrics"],
        constraints=task["constraints"],
        max_iter=task["max_iter"],
        tol=task["tol"],
        acceleration=task["acceleration"],
    )


def _evaluate_candidates_batch(
    flowsheet_dict: dict[str, Any],
    variables: list[dict[str, Any]],
    x_batch: list[np.ndarray],
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    warm_cache: NearestNeighborWarmStartCache,
    *,
    design_spec: dict[str, Any] | None = None,
    custom_metrics: dict[str, str] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    acceleration: str = "auto",
    n_workers: int = 1,
) -> list[dict[str, Any]]:
    """Evaluate a batch of candidates in parallel (ProcessPoolExecutor) or sequentially."""
    workers = max(1, int(n_workers))
    if workers <= 1 or len(x_batch) <= 1:
        results: list[dict[str, Any]] = []
        for x_n in x_batch:
            w_sim, w_ds = warm_cache.nearest(x_n)
            ev = _evaluate_candidate_core(
                flowsheet_dict,
                variables,
                x_n,
                bounds_lo,
                bounds_hi,
                w_sim,
                w_ds,
                design_spec=design_spec,
                custom_metrics=custom_metrics,
                constraints=constraints,
                max_iter=max_iter,
                tol=tol,
                acceleration=acceleration,
            )
            if ev["converged"] and ev["_sim_dict"] is not None:
                warm_cache.add(x_n, ev["_sim_dict"], ev["design_spec_value"])
            results.append(ev)
        return results

    tasks: list[dict[str, Any]] = []
    for x_n in x_batch:
        w_sim, w_ds = warm_cache.nearest(x_n)
        tasks.append(
            {
                "flowsheet_dict": flowsheet_dict,
                "variables": variables,
                "x_norm": x_n.copy(),
                "bounds_lo": bounds_lo,
                "bounds_hi": bounds_hi,
                "warm_sim": w_sim,
                "warm_ds": w_ds,
                "design_spec": design_spec,
                "custom_metrics": custom_metrics,
                "constraints": constraints,
                "max_iter": max_iter,
                "tol": tol,
                "acceleration": acceleration,
            }
        )

    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), mp_context=ctx
        ) as pool:
            results = list(pool.map(_eval_candidate_worker, tasks))
    except Exception:
        # Fallback cleanly to sequential evaluation if process spawning is restricted
        results = [_eval_candidate_worker(t) for t in tasks]

    for x_n, ev in zip(x_batch, results):
        if ev["converged"] and ev["_sim_dict"] is not None:
            warm_cache.add(x_n, ev["_sim_dict"], ev["design_spec_value"])
    return results


def _select_next_candidate_cei(
    X_all: np.ndarray,
    y_min_vals: list[float | None],
    feasible_flags: list[bool],
    converged_flags: list[bool],
    constraint_viols: list[list[float | None]],
    n_constraints: int,
    n_dim: int,
    rng: np.random.Generator,
    seed: int,
    xi: float = 0.01,
) -> tuple[np.ndarray, float]:
    """Select next normalized point in [0, 1]^d maximizing Constrained Expected Improvement."""
    # Fit objective GP on all converged points with valid objective
    valid_idx = [i for i, y in enumerate(y_min_vals) if converged_flags[i] and y is not None]
    if len(valid_idx) < 2:
        # Not enough valid points yet: pick space-filling candidate farthest from existing points
        pool = rng.uniform(0.0, 1.0, size=(256, n_dim))
        if len(X_all) == 0:
            return pool[0], 0.0
        min_d = np.min(np.linalg.norm(pool[:, None, :] - X_all[None, :, :], axis=-1), axis=1)
        return pool[int(np.argmax(min_d))], 0.0

    X_obj = X_all[valid_idx]
    y_obj = np.array([float(y_min_vals[i]) for i in valid_idx], dtype=float)
    gp_obj = GaussianProcessRegressor(n_restarts=3, seed=seed).fit(X_obj, y_obj)

    # Best incumbent (prefer feasible points; fallback to least-infeasible / best valid)
    feas_valid = [i for i in valid_idx if feasible_flags[i]]
    if feas_valid:
        best_y = min(float(y_min_vals[i]) for i in feas_valid)
    else:
        best_y = float(np.min(y_obj))

    # Fit constraint GPs for each constraint g_j(x) <= 0
    con_gps: list[GaussianProcessRegressor | None] = []
    for c_idx in range(n_constraints):
        c_valid = [
            i
            for i in range(len(X_all))
            if converged_flags[i]
            and c_idx < len(constraint_viols[i])
            and constraint_viols[i][c_idx] is not None
        ]
        if len(c_valid) >= 2:
            Xc = X_all[c_valid]
            yc = np.array([float(constraint_viols[i][c_idx]) for i in c_valid], dtype=float)
            con_gps.append(GaussianProcessRegressor(n_restarts=2, seed=seed + 17 + c_idx).fit(Xc, yc))
        else:
            con_gps.append(None)

    # Fit convergence probability GP if any non-converged points exist
    conv_gp: GaussianProcessRegressor | None = None
    if any(not f for f in converged_flags) and any(converged_flags) and len(X_all) >= 3:
        y_conv = np.array([1.0 if f else 0.0 for f in converged_flags], dtype=float)
        conv_gp = GaussianProcessRegressor(n_restarts=2, seed=seed + 99).fit(X_all, y_conv)

    def acq_eval(X_cand: np.ndarray) -> np.ndarray:
        mu, sd = gp_obj.predict(X_cand)
        if feas_valid:
            base = _expected_improvement_min(mu, sd, best_y, xi=xi)
        else:
            # No feasible point yet: combine mild EI with strong feasibility search
            base = 0.25 * _expected_improvement_min(mu, sd, best_y, xi=xi) + 1.0

        prob_feas = np.ones(len(X_cand), dtype=float)
        for cgp in con_gps:
            if cgp is not None:
                c_mu, c_sd = cgp.predict(X_cand)
                prob_feas *= ndtr((0.0 - c_mu) / np.maximum(c_sd, 1.0e-12))

        if conv_gp is not None:
            p_mu, _ = conv_gp.predict(X_cand)
            prob_feas *= np.clip(p_mu, 0.05, 1.0)

        # Penalize candidates almost identical to already-evaluated points
        if len(X_all) > 0:
            min_d = np.min(np.linalg.norm(X_cand[:, None, :] - X_all[None, :, :], axis=-1), axis=1)
            dup_mask = np.where(min_d < 1.0e-3, 0.0, 1.0)
        else:
            dup_mask = np.ones(len(X_cand), dtype=float)

        return base * prob_feas * dup_mask

    # Multi-start candidate search: dense LHS + local perturbations around best points
    n_pool = min(2048, max(512, 256 * n_dim))
    pool = _lhs_unit_cube(n_pool, n_dim, rng)
    top_k_idx = np.argsort(y_obj)[: min(3, len(y_obj))]
    local_pts = []
    for ti in top_k_idx:
        center = X_obj[ti]
        noise = rng.normal(0.0, 0.08, size=(32, n_dim))
        local_pts.append(np.clip(center + noise, 0.0, 1.0))
    if local_pts:
        pool = np.vstack([pool, *local_pts])

    scores = acq_eval(pool)
    best_pool_idx = int(np.argmax(scores))
    best_x = pool[best_pool_idx].copy()
    best_score = float(scores[best_pool_idx])

    # Local L-BFGS-B polish on top 3 acquisition candidates
    top_acq_indices = np.argsort(scores)[-3:][::-1]
    unit_bounds = [(0.0, 1.0)] * n_dim
    for idx in top_acq_indices:
        x_start = pool[idx]
        try:
            res = minimize(
                lambda x: -float(acq_eval(np.atleast_2d(x))[0]),
                x_start,
                method="L-BFGS-B",
                bounds=unit_bounds,
                options={"maxiter": 25},
            )
            val = -float(res.fun)
            if math.isfinite(val) and val > best_score:
                best_score = val
                best_x = np.clip(res.x, 0.0, 1.0)
        except Exception:
            continue

    return best_x, best_score


def _select_batch_candidates_cei(
    X_all: np.ndarray,
    y_min_vals: list[float | None],
    feasible_flags: list[bool],
    converged_flags: list[bool],
    constraint_viols: list[list[float | None]],
    n_constraints: int,
    n_dim: int,
    batch_size: int,
    rng: np.random.Generator,
    seed: int,
    xi: float = 0.01,
) -> list[tuple[np.ndarray, float]]:
    """Select a diverse batch of ``batch_size`` candidates via Kriging Believer fantasy updates."""
    k_batch = max(1, int(batch_size))
    if k_batch == 1:
        x_next, score = _select_next_candidate_cei(
            X_all,
            y_min_vals,
            feasible_flags,
            converged_flags,
            constraint_viols,
            n_constraints,
            n_dim,
            rng,
            seed=seed,
            xi=xi,
        )
        return [(x_next, score)]

    X_work = X_all.copy()
    y_work = list(y_min_vals)
    feas_work = list(feasible_flags)
    conv_work = list(converged_flags)
    viols_work = [list(v) for v in constraint_viols]

    # Pre-fit GP on real converged points to generate Kriging Believer fantasy means
    valid_idx = [i for i, y in enumerate(y_min_vals) if converged_flags[i] and y is not None]
    gp_base: GaussianProcessRegressor | None = None
    if len(valid_idx) >= 2:
        gp_base = GaussianProcessRegressor(n_restarts=2, seed=seed).fit(
            X_all[valid_idx], np.array([float(y_min_vals[i]) for i in valid_idx], dtype=float)
        )

    selected: list[tuple[np.ndarray, float]] = []
    for b in range(k_batch):
        x_b, s_b = _select_next_candidate_cei(
            X_work,
            y_work,
            feas_work,
            conv_work,
            viols_work,
            n_constraints,
            n_dim,
            rng,
            seed=seed + 31 * b,
            xi=xi,
        )
        selected.append((x_b, s_b))
        if b + 1 < k_batch:
            # Kriging Believer: halluncinate GP mean at x_b so next pick explores elsewhere
            if gp_base is not None:
                mu_b, _ = gp_base.predict(np.atleast_2d(x_b))
                y_fant = float(mu_b[0])
            else:
                y_fant = float(np.mean([y for y in y_work if y is not None])) if any(y is not None for y in y_work) else 0.0
            X_work = np.vstack([X_work, x_b[None, :]])
            y_work.append(y_fant)
            feas_work.append(True)
            conv_work.append(True)
            viols_work.append([0.0] * n_constraints)

    return selected


def run_bayesian_optimization(
    flowsheet_dict: dict[str, Any],
    variables: list[dict[str, Any]],
    objective_metric: str = "specific_reboiler_duty_GJ_per_tCO2",
    objective_sense: str = "min",
    constraints: list[Any] | None = None,
    custom_metrics: dict[str, str] | None = None,
    design_spec: dict[str, Any] | None = None,
    n_init: int | None = None,
    n_iter: int = 12,
    seed: int = 42,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    acceleration: str = "auto",
    n_workers: int = 1,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Run constrained single-objective Bayesian Optimization (Matérn 5/2 ARD GPR + cEI).

    Supports parallel batch evaluation via ``ProcessPoolExecutor`` and Kriging Believer
    when ``n_workers > 1`` (or ``batch_size > 1``).
    """
    if not variables:
        raise ValueError("At least one decision variable is required for Bayesian Optimization.")

    sense = str(objective_sense or "min").strip().lower()
    if sense not in ("min", "max"):
        raise ValueError("objective_sense must be 'min' or 'max'.")

    n_dim = len(variables)
    bounds_lo = np.array([float(v["min_value"]) for v in variables], dtype=float)
    bounds_hi = np.array([float(v["max_value"]) for v in variables], dtype=float)
    for j in range(n_dim):
        if bounds_lo[j] > bounds_hi[j]:
            bounds_lo[j], bounds_hi[j] = bounds_hi[j], bounds_lo[j]
        elif bounds_lo[j] == bounds_hi[j]:
            raise ValueError(f"Variable {j} has identical min_value and max_value ({bounds_lo[j]}).")

    norm_constraints = _normalize_constraints(constraints)
    n_init_eff = max(2, int(n_init)) if n_init is not None else max(4, 2 * n_dim)
    n_iter_eff = max(0, int(n_iter))
    n_workers_eff = max(1, int(n_workers))
    batch_eff = max(1, int(batch_size)) if batch_size is not None else n_workers_eff
    rng = np.random.default_rng(seed)

    warm_cache = NearestNeighborWarmStartCache()
    init_X = _lhs_unit_cube(n_init_eff, n_dim, rng)
    # Sort initial LHS points along 1st dim for smoother initial warm-starting
    init_X = init_X[np.argsort(init_X[:, 0])]

    X_evals: list[np.ndarray] = []
    y_min_vals: list[float | None] = []
    raw_obj_vals: list[float | None] = []
    feasible_flags: list[bool] = []
    converged_flags: list[bool] = []
    constraint_viols: list[list[float | None]] = []
    history: list[dict[str, Any]] = []
    convergence_trace: list[dict[str, Any]] = []

    best_rec: dict[str, Any] | None = None
    best_sim_dict: dict[str, Any] | None = None
    best_fs_dict: dict[str, Any] | None = None
    best_y_min: float = float("inf")
    best_is_feas: bool = False

    def _ingest_eval(eval_idx: int, phase: str, ev: dict[str, Any], acq_val: float | None) -> None:
        nonlocal best_rec, best_sim_dict, best_fs_dict, best_y_min, best_is_feas
        obj_val = (
            _extract_obj_value(ev["_sim_dict"], objective_metric, ev["_all_extra"])
            if ev["_sim_dict"] is not None
            else None
        )
        y_min = (
            (obj_val if sense == "min" else -obj_val)
            if (obj_val is not None and math.isfinite(obj_val))
            else None
        )

        X_evals.append(ev["x_norm"].copy())
        y_min_vals.append(y_min)
        raw_obj_vals.append(obj_val)
        feasible_flags.append(bool(ev["feasible"]))
        converged_flags.append(bool(ev["converged"]))
        constraint_viols.append(ev["constraint_violations"])

        rec = {
            "eval": eval_idx,
            "phase": phase,
            "params": ev["params"],
            "converged": ev["converged"],
            "feasible": ev["feasible"],
            "objective_value": obj_val,
            "design_spec_value": ev["design_spec_value"],
            "acquisition_value": acq_val,
            "kpis": ev["kpis"],
            "custom_metrics": ev["custom_metrics"],
            "constraint_checks": ev["constraint_checks"],
            "error": ev["error"],
        }
        history.append(rec)

        # Update incumbent (prefer feasible > converged)
        is_better = False
        if ev["converged"] and y_min is not None:
            if ev["feasible"]:
                if (not best_is_feas) or (y_min < best_y_min):
                    is_better = True
            elif not best_is_feas and y_min < best_y_min:
                is_better = True

        if is_better:
            best_rec = rec
            best_sim_dict = ev["_sim_dict"]
            best_fs_dict = ev["_solved_fs"]
            best_y_min = float(y_min)
            best_is_feas = bool(ev["feasible"])

        convergence_trace.append(
            {
                "eval": eval_idx,
                "phase": phase,
                "best_objective": best_rec["objective_value"] if best_rec else None,
                "best_feasible": best_is_feas,
            }
        )

    # Phase 1: Space-filling LHS initialization (parallel if n_workers > 1)
    init_evs = _evaluate_candidates_batch(
        flowsheet_dict,
        variables,
        [init_X[i] for i in range(n_init_eff)],
        bounds_lo,
        bounds_hi,
        warm_cache,
        design_spec=design_spec,
        custom_metrics=custom_metrics,
        constraints=norm_constraints,
        max_iter=max_iter,
        tol=tol,
        acceleration=acceleration,
        n_workers=n_workers_eff,
    )
    for i, ev in enumerate(init_evs):
        _ingest_eval(i + 1, "init_lhs", ev, None)

    # Phase 2: Sequential or Batch-Parallel Bayesian Optimization (Constrained EI + Kriging Believer)
    done_bo = 0
    batch_round = 0
    while done_bo < n_iter_eff:
        batch_round += 1
        k_cur = min(batch_eff, n_iter_eff - done_bo)
        X_mat = np.vstack(X_evals)
        picks = _select_batch_candidates_cei(
            X_mat,
            y_min_vals,
            feasible_flags,
            converged_flags,
            constraint_viols,
            len(norm_constraints),
            n_dim,
            batch_size=k_cur,
            rng=rng,
            seed=seed + 100 * batch_round,
        )
        batch_evs = _evaluate_candidates_batch(
            flowsheet_dict,
            variables,
            [p[0] for p in picks],
            bounds_lo,
            bounds_hi,
            warm_cache,
            design_spec=design_spec,
            custom_metrics=custom_metrics,
            constraints=norm_constraints,
            max_iter=max_iter,
            tol=tol,
            acceleration=acceleration,
            n_workers=n_workers_eff,
        )
        phase_lbl = "bo_cei_batch" if k_cur > 1 else "bo_cei"
        for (_, acq_v), ev in zip(picks, batch_evs):
            done_bo += 1
            _ingest_eval(n_init_eff + done_bo, phase_lbl, ev, acq_v)

    n_conv = sum(1 for f in converged_flags if f)
    n_feas = sum(1 for f in feasible_flags if f)
    conv_ok = bool(best_rec is not None and best_rec["converged"] and (not norm_constraints or best_is_feas))

    if best_rec is not None:
        p_str = ", ".join(f"{k}={v:.4g}" for k, v in best_rec["params"].items())
        msg = (
            f"Bayesian Optimization {'converged' if conv_ok else 'finished (no fully feasible point)'}: "
            f"{objective_metric} = {best_rec['objective_value']:.4g} at ({p_str}) "
            f"[{len(history)} evals, {n_feas} feasible, workers={n_workers_eff}]."
        )
    else:
        msg = f"Bayesian Optimization failed: 0/{len(history)} evaluations converged."

    return {
        "method": "bayesian_optimization_gpr_cei",
        "converged": conv_ok,
        "message": msg,
        "objective_metric": objective_metric,
        "objective_sense": sense,
        "variables": variables,
        "constraints": norm_constraints,
        "n_evaluations": len(history),
        "n_init": n_init_eff,
        "n_iter": n_iter_eff,
        "n_workers": n_workers_eff,
        "batch_size": batch_eff,
        "n_converged": n_conv,
        "n_feasible": n_feas,
        "best_case": best_rec,
        "optimal_flowsheet": best_fs_dict or flowsheet_dict,
        "best_simulation": best_sim_dict,
        "history": history,
        "convergence_trace": convergence_trace,
    }


def run_multiobjective_bayesian_optimization(
    flowsheet_dict: dict[str, Any],
    variables: list[dict[str, Any]],
    objectives: list[dict[str, Any]],
    *,
    constraints: list[Any] | None = None,
    custom_metrics: dict[str, str] | None = None,
    design_spec: dict[str, Any] | None = None,
    n_init: int | None = None,
    n_iter: int = 14,
    seed: int = 42,
    rho: float = 0.05,
    max_iter: int = 50,
    tol: float = 1.0e-5,
    acceleration: str = "auto",
    n_workers: int = 1,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Run ParEGO (Augmented Tchebycheff + GPR cEI) multi-objective Bayesian Optimization.

    Supports batch-parallel evaluation via ``ProcessPoolExecutor`` using distinct simplex
    weight vectors per batch member so multiple Pareto front regions are explored in parallel.
    """
    if not variables:
        raise ValueError("At least one decision variable is required.")
    if len(objectives) < 2:
        raise ValueError("Multi-objective Bayesian Optimization requires at least 2 objectives.")

    n_dim = len(variables)
    n_obj = len(objectives)
    bounds_lo = np.array([float(v["min_value"]) for v in variables], dtype=float)
    bounds_hi = np.array([float(v["max_value"]) for v in variables], dtype=float)
    for j in range(n_dim):
        if bounds_lo[j] > bounds_hi[j]:
            bounds_lo[j], bounds_hi[j] = bounds_hi[j], bounds_lo[j]
        elif bounds_lo[j] == bounds_hi[j]:
            raise ValueError(f"Variable {j} has identical min_value and max_value ({bounds_lo[j]}).")

    norm_objectives: list[dict[str, str]] = []
    for o in objectives:
        s = str(o.get("sense", "min")).strip().lower()
        if s not in ("min", "max"):
            raise ValueError(f"Invalid objective sense '{s}'.")
        norm_objectives.append(
            {
                "metric": str(o["metric"]),
                "sense": s,
                "label": str(o.get("label") or o["metric"]),
            }
        )

    norm_constraints = _normalize_constraints(constraints)
    n_init_eff = max(4, int(n_init)) if n_init is not None else max(6, 2 * n_dim + 2)
    n_iter_eff = max(0, int(n_iter))
    n_workers_eff = max(1, int(n_workers))
    batch_eff = max(1, int(batch_size)) if batch_size is not None else n_workers_eff
    rng = np.random.default_rng(seed)

    warm_cache = NearestNeighborWarmStartCache()
    init_X = _lhs_unit_cube(n_init_eff, n_dim, rng)
    init_X = init_X[np.argsort(init_X[:, 0])]

    X_evals: list[np.ndarray] = []
    obj_vectors: list[list[float] | None] = []  # minimization-oriented raw vectors
    feasible_flags: list[bool] = []
    converged_flags: list[bool] = []
    constraint_viols: list[list[float | None]] = []
    all_points: list[dict[str, Any]] = []
    sim_by_idx: dict[int, dict[str, Any]] = {}
    fs_by_idx: dict[int, dict[str, Any]] = {}

    def _ingest_point(idx: int, phase: str, ev: dict[str, Any], weights: list[float] | None) -> None:
        obj_map: dict[str, float | None] = {}
        min_vec: list[float] = []
        valid_objs = True
        for o in norm_objectives:
            val = (
                _extract_obj_value(ev["_sim_dict"], o["metric"], ev["_all_extra"])
                if ev["_sim_dict"] is not None
                else None
            )
            obj_map[o["metric"]] = val
            if val is None or not math.isfinite(val):
                valid_objs = False
            else:
                min_vec.append(val if o["sense"] == "min" else -val)

        X_evals.append(ev["x_norm"].copy())
        obj_vectors.append(min_vec if (ev["converged"] and valid_objs) else None)
        feasible_flags.append(bool(ev["feasible"] and valid_objs))
        converged_flags.append(bool(ev["converged"] and valid_objs))
        constraint_viols.append(ev["constraint_violations"])

        pt = {
            "index": idx,
            "phase": phase,
            "params": ev["params"],
            "design_spec_value": ev["design_spec_value"],
            "converged": bool(ev["converged"] and valid_objs),
            "feasible": bool(ev["feasible"] and valid_objs),
            "objectives": obj_map,
            "custom_metrics": ev["custom_metrics"],
            "constraint_checks": ev["constraint_checks"],
            "kpis": ev["kpis"],
            "weights": weights,
            "is_pareto": False,
            "error": ev["error"],
            "_min_vec": min_vec if (ev["converged"] and valid_objs) else None,
        }
        all_points.append(pt)
        if ev["_sim_dict"] is not None:
            sim_by_idx[idx] = ev["_sim_dict"]
        fs_by_idx[idx] = ev["_solved_fs"]

    # Phase 1: Initial LHS (parallel if n_workers > 1)
    init_evs = _evaluate_candidates_batch(
        flowsheet_dict,
        variables,
        [init_X[i] for i in range(n_init_eff)],
        bounds_lo,
        bounds_hi,
        warm_cache,
        design_spec=design_spec,
        custom_metrics=custom_metrics,
        constraints=norm_constraints,
        max_iter=max_iter,
        tol=tol,
        acceleration=acceleration,
        n_workers=n_workers_eff,
    )
    for i, ev in enumerate(init_evs):
        _ingest_point(i + 1, "init_lhs", ev, None)

    # Phase 2: ParEGO batch iterations (distinct simplex weight per batch member)
    done_pg = 0
    batch_round = 0
    while done_pg < n_iter_eff:
        batch_round += 1
        k_cur = min(batch_eff, n_iter_eff - done_pg)

        valid_vecs = [v for v in obj_vectors if v is not None]
        if valid_vecs:
            arr_v = np.array(valid_vecs, dtype=float)
            v_min = np.min(arr_v, axis=0)
            v_span = np.maximum(np.max(arr_v, axis=0) - v_min, 1.0e-12)
        else:
            v_min = np.zeros(n_obj, dtype=float)
            v_span = np.ones(n_obj, dtype=float)

        X_work = np.vstack(X_evals)
        feas_work = list(feasible_flags)
        conv_work = list(converged_flags)
        viols_work = [list(v) for v in constraint_viols]

        batch_xs: list[np.ndarray] = []
        batch_ws: list[list[float]] = []

        for b in range(k_cur):
            step_k = done_pg + b
            if step_k < n_obj:
                w = np.full(n_obj, 0.05 / max(1, n_obj - 1), dtype=float)
                w[step_k] = 0.95
                w = w / np.sum(w)
            else:
                w = rng.dirichlet(np.ones(n_obj, dtype=float))

            scalar_y: list[float | None] = []
            for vec in obj_vectors:
                if vec is None:
                    scalar_y.append(None)
                else:
                    z = (np.array(vec, dtype=float) - v_min) / v_span
                    scalar_y.append(float(np.max(w * z) + rho * np.sum(w * z)))
            # Pad with neutral fantasy values for prior batch picks in this round
            if b > 0:
                valid_s = [s for s in scalar_y if s is not None]
                fill_s = float(np.median(valid_s)) if valid_s else 0.5
                scalar_y.extend([fill_s] * b)

            x_next, _ = _select_next_candidate_cei(
                X_work,
                scalar_y,
                feas_work,
                conv_work,
                viols_work,
                len(norm_constraints),
                n_dim,
                rng,
                seed=seed + 200 * batch_round + 29 * b,
            )
            batch_xs.append(x_next)
            batch_ws.append([round(float(wi), 4) for wi in w])

            if b + 1 < k_cur:
                X_work = np.vstack([X_work, x_next[None, :]])
                feas_work.append(True)
                conv_work.append(True)
                viols_work.append([0.0] * len(norm_constraints))

        batch_evs = _evaluate_candidates_batch(
            flowsheet_dict,
            variables,
            batch_xs,
            bounds_lo,
            bounds_hi,
            warm_cache,
            design_spec=design_spec,
            custom_metrics=custom_metrics,
            constraints=norm_constraints,
            max_iter=max_iter,
            tol=tol,
            acceleration=acceleration,
            n_workers=n_workers_eff,
        )
        phase_lbl = "parego_bo_batch" if k_cur > 1 else "parego_bo"
        for w_list, ev in zip(batch_ws, batch_evs):
            done_pg += 1
            _ingest_point(n_init_eff + done_pg, phase_lbl, ev, w_list)

    # Non-dominated Pareto sorting (prefer feasible points; fallback to converged)
    eligible = [p for p in all_points if p["feasible"] and p["_min_vec"] is not None]
    if not eligible:
        eligible = [p for p in all_points if p["converged"] and p["_min_vec"] is not None]

    pareto_front: list[dict[str, Any]] = []
    for p in eligible:
        if not any(
            q is not p and _is_dominated(p["_min_vec"], q["_min_vec"]) for q in eligible
        ):
            p["is_pareto"] = True
            pareto_front.append(p)

    pareto_front.sort(key=lambda p: p["_min_vec"][0])

    # Knee point: closest to Utopia in normalized objective space
    knee_point: dict[str, Any] | None = None
    if pareto_front:
        p_vecs = np.array([p["_min_vec"] for p in pareto_front], dtype=float)
        mins = np.min(p_vecs, axis=0)
        maxs = np.max(p_vecs, axis=0)
        spans = np.where(maxs - mins > 1.0e-12, maxs - mins, 1.0)
        normed = (p_vecs - mins) / spans
        dists = np.linalg.norm(normed, axis=1)
        knee_point = pareto_front[int(np.argmin(dists))]

    opt_fs = fs_by_idx[knee_point["index"]] if knee_point else flowsheet_dict
    best_sim = sim_by_idx.get(knee_point["index"]) if knee_point else None
    pareto_flowsheets = {
        int(p["index"]): fs_by_idx[int(p["index"])]
        for p in pareto_front
        if int(p["index"]) in fs_by_idx
    }

    for p in all_points:
        p.pop("_min_vec", None)

    n_conv = sum(1 for p in all_points if p["converged"])
    n_feas = sum(1 for p in all_points if p["feasible"])

    return {
        "method": "parego_multiobjective_bo",
        "sampling": "bo",
        "n_total": len(all_points),
        "n_candidates": len(all_points),
        "n_init": n_init_eff,
        "n_iter": n_iter_eff,
        "n_workers": n_workers_eff,
        "batch_size": batch_eff,
        "n_converged": n_conv,
        "n_feasible": n_feas,
        "n_pareto": len(pareto_front),
        "variables": variables,
        "objectives": norm_objectives,
        "constraints": norm_constraints,
        "all_points": all_points,
        "pareto_front": pareto_front,
        "pareto_flowsheets": pareto_flowsheets,
        "knee_point": knee_point,
        "optimal_flowsheet": opt_fs,
        "best_simulation": best_sim,
        "message": (
            f"ParEGO Multi-Objective BO completed: {len(pareto_front)} Pareto-optimal point(s) "
            f"from {len(all_points)} evaluations ({n_feas} feasible, workers={n_workers_eff})."
        ),
    }
