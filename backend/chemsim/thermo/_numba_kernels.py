"""Optional Numba-accelerated numerical kernels with automatic pure-Python fallback.

When ``numba`` is not installed (or ``CHEMSIM_DISABLE_NUMBA=1`` is set), ``HAS_NUMBA``
is ``False`` and the core ``chemsim.thermo`` modules run their pure Python/NumPy paths
with identical physics and zero external dependencies.
"""

from __future__ import annotations

import math
import os

import numpy as np

_DISABLE_ENV = os.environ.get("CHEMSIM_DISABLE_NUMBA", "").strip().lower() in ("1", "true", "yes")

try:
    if _DISABLE_ENV:
        raise ImportError("Disabled via CHEMSIM_DISABLE_NUMBA")
    from numba import njit  # type: ignore[import-not-found]

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*_args, **_kwargs):  # type: ignore[no-redef]
        def _decorator(fn):
            return fn

        return _decorator


@njit(cache=True)
def _g_lc_real(
    n_vec: np.ndarray,
    C_vec: np.ndarray,
    mol_idx: np.ndarray,
    cat_idx: np.ndarray,
    an_idx: np.ndarray,
    non_cat: np.ndarray,
    non_an: np.ndarray,
    G_m: np.ndarray,
    Gtau_m: np.ndarray,
    G_ca: np.ndarray,
    Gtau_ca: np.ndarray,
    G_ac: np.ndarray,
    Gtau_ac: np.ndarray,
    has_active_ions: bool,
) -> float:
    """Evaluate real-valued local-composition G^E_lc/(RT) with zero heap allocations."""
    S = n_vec.shape[0]
    w = np.empty(S, dtype=np.float64)
    for i in range(S):
        w[i] = n_vec[i] * C_vec[i]

    gtot = 0.0
    n_mol = mol_idx.shape[0]
    if n_mol > 0:
        for m in range(n_mol):
            num = 0.0
            den = 0.0
            for i in range(S):
                wi = w[i]
                num += wi * Gtau_m[i, m]
                den += wi * G_m[i, m]
            gtot += w[mol_idx[m]] * (num / den)

    if has_active_ions and cat_idx.shape[0] > 0 and an_idx.shape[0] > 0:
        n_cat = cat_idx.shape[0]
        n_an = an_idx.shape[0]
        n_nc = non_cat.shape[0]
        n_na = non_an.shape[0]

        sum_cat = 0.0
        for c in range(n_cat):
            sum_cat += w[cat_idx[c]]
        sum_an = 0.0
        for a in range(n_an):
            sum_an += w[an_idx[a]]

        ca_term = 0.0
        for a in range(n_an):
            num = 0.0
            den = 0.0
            for j in range(n_nc):
                wj = w[non_cat[j]]
                num += wj * Gtau_ca[j, a]
                den += wj * G_ca[j, a]
            ca_term += (w[an_idx[a]] / sum_an) * (num / den)
        gtot += sum_cat * ca_term

        ac_term = 0.0
        for c in range(n_cat):
            num = 0.0
            den = 0.0
            for j in range(n_na):
                wj = w[non_an[j]]
                num += wj * Gtau_ac[j, c]
                den += wj * G_ac[j, c]
            ac_term += (w[cat_idx[c]] / sum_cat) * (num / den)
        gtot += sum_an * ac_term

    return gtot


@njit(cache=True)
def _g_lc_complex_deriv(
    n_vec: np.ndarray,
    pert_idx: int,
    h: float,
    C_vec: np.ndarray,
    mol_idx: np.ndarray,
    cat_idx: np.ndarray,
    an_idx: np.ndarray,
    non_cat: np.ndarray,
    non_an: np.ndarray,
    G_m: np.ndarray,
    Gtau_m: np.ndarray,
    G_ca: np.ndarray,
    Gtau_ca: np.ndarray,
    G_ac: np.ndarray,
    Gtau_ac: np.ndarray,
    has_active_ions: bool,
) -> float:
    """Compute d(G^E_lc/(RT))/d(n_pert_idx) via exact scalar complex-step."""
    S = n_vec.shape[0]
    w = np.empty(S, dtype=np.complex128)
    for i in range(S):
        if i == pert_idx:
            w[i] = complex(n_vec[i], h) * C_vec[i]
        else:
            w[i] = complex(n_vec[i] * C_vec[i], 0.0)

    gtot = 0.0j
    n_mol = mol_idx.shape[0]
    if n_mol > 0:
        for m in range(n_mol):
            num = 0.0j
            den = 0.0j
            for i in range(S):
                wi = w[i]
                num += wi * Gtau_m[i, m]
                den += wi * G_m[i, m]
            gtot += w[mol_idx[m]] * (num / den)

    if has_active_ions and cat_idx.shape[0] > 0 and an_idx.shape[0] > 0:
        n_cat = cat_idx.shape[0]
        n_an = an_idx.shape[0]
        n_nc = non_cat.shape[0]
        n_na = non_an.shape[0]

        sum_cat = 0.0j
        for c in range(n_cat):
            sum_cat += w[cat_idx[c]]
        sum_an = 0.0j
        for a in range(n_an):
            sum_an += w[an_idx[a]]

        ca_term = 0.0j
        for a in range(n_an):
            num = 0.0j
            den = 0.0j
            for j in range(n_nc):
                wj = w[non_cat[j]]
                num += wj * Gtau_ca[j, a]
                den += wj * G_ca[j, a]
            ca_term += (w[an_idx[a]] / sum_an) * (num / den)
        gtot += sum_cat * ca_term

        ac_term = 0.0j
        for c in range(n_cat):
            num = 0.0j
            den = 0.0j
            for j in range(n_na):
                wj = w[non_an[j]]
                num += wj * Gtau_ac[j, c]
                den += wj * G_ac[j, c]
            ac_term += (w[cat_idx[c]] / sum_cat) * (num / den)
        gtot += sum_an * ac_term

    return gtot.imag / h


@njit(cache=True)
def enrtl_activity_numba(
    n_base: np.ndarray,
    charges: np.ndarray,
    C_vec: np.ndarray,
    mol_idx: np.ndarray,
    cat_idx: np.ndarray,
    an_idx: np.ndarray,
    non_cat: np.ndarray,
    non_an: np.ndarray,
    G_m: np.ndarray,
    Gtau_m: np.ndarray,
    G_ca: np.ndarray,
    Gtau_ca: np.ndarray,
    G_ac: np.ndarray,
    Gtau_ac: np.ndarray,
    ln_gamma_inf_lc: np.ndarray,
    a_phi: float,
    rho_p: float,
    has_active_ions: bool,
    compute_gamma: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compiled e-NRTL PDH + LC-NRTL activity coefficient & g^E/(RT) kernel."""
    S = n_base.shape[0]
    n_tot = 0.0
    for i in range(S):
        n_tot += n_base[i]

    I_x = 0.0
    inv_ntot = 1.0 / n_tot
    for i in range(S):
        zi = charges[i]
        if zi != 0:
            I_x += (n_base[i] * inv_ntot) * (zi * zi)
    I_x *= 0.5

    ln_gamma_pdh = np.zeros(S, dtype=np.float64)
    g_pdh_rt_total = 0.0
    if I_x > 1.0e-25:
        s_ix = math.sqrt(I_x)
        ix15 = I_x * s_ix
        denom_p = 1.0 + rho_p * s_ix
        log_term = math.log(denom_p)
        g_pdh_rt_total = n_tot * (-4.0 * a_phi * I_x / rho_p) * log_term
        if compute_gamma:
            for i in range(S):
                zi = charges[i]
                if zi == 0:
                    ln_gamma_pdh[i] = 2.0 * a_phi * ix15 / denom_p
                else:
                    z2 = float(zi * zi)
                    ln_gamma_pdh[i] = -a_phi * (
                        (2.0 * z2 / rho_p) * log_term + (z2 * s_ix - 2.0 * ix15) / denom_p
                    )

    g_lc_rt_total = _g_lc_real(
        n_base,
        C_vec,
        mol_idx,
        cat_idx,
        an_idx,
        non_cat,
        non_an,
        G_m,
        Gtau_m,
        G_ca,
        Gtau_ca,
        G_ac,
        Gtau_ac,
        has_active_ions,
    )

    gamma_sym = np.empty(S, dtype=np.float64)
    gamma_unsym = np.empty(S, dtype=np.float64)
    if not compute_gamma:
        return gamma_sym, gamma_unsym, g_pdh_rt_total + g_lc_rt_total

    h = 1.0e-30
    for i in range(S):
        ln_lc = _g_lc_complex_deriv(
            n_base,
            i,
            h,
            C_vec,
            mol_idx,
            cat_idx,
            an_idx,
            non_cat,
            non_an,
            G_m,
            Gtau_m,
            G_ca,
            Gtau_ca,
            G_ac,
            Gtau_ac,
            has_active_ions,
        )
        val_sym = ln_gamma_pdh[i] + ln_lc
        if val_sym < -12.0:
            val_sym = -12.0
        elif val_sym > 12.0:
            val_sym = 12.0
        val_uns = ln_gamma_pdh[i] + ln_lc - ln_gamma_inf_lc[i]
        if val_uns < -12.0:
            val_uns = -12.0
        elif val_uns > 12.0:
            val_uns = 12.0
        gamma_sym[i] = math.exp(val_sym)
        gamma_unsym[i] = math.exp(val_uns)

    return gamma_sym, gamma_unsym, g_pdh_rt_total + g_lc_rt_total


@njit(cache=True)
def _charge_residual_scalar(
    log_h: float,
    Kw: float,
    K1: float,
    K2: float,
    C_co2_tot: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_c_tot: np.ndarray,
    C_cation_pos: float,
    has_carb: bool,
    carb_m: float,
    carb_kp: float,
    carb_kc: float,
    nc_m: np.ndarray,
    nc_kp: np.ndarray,
) -> float:
    """Fast scalar charge-balance residual for 0 or 1 carbamate-forming amine."""
    h = 10.0**log_h
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    oh = Kw * inv_h
    b1 = K1 * inv_h
    b2 = (K1 * K2) * inv_h2
    a_c = 1.0 + b1 + b2

    pos_charge = h + C_cation_pos
    neg_charge = oh

    n_ag = ag_c_tot.shape[0]
    for g in range(n_ag):
        cg = ag_c_tot[g]
        if cg > 0.0:
            k1_h = ag_ka1[g] * inv_h
            k12_h2 = (ag_ka1[g] * ag_ka2[g]) * inv_h2
            ag_aq = cg / (1.0 + k1_h + k12_h2)
            neg_charge += ag_aq * (k1_h + 2.0 * k12_h2)

    n_nc = nc_m.shape[0]
    for i in range(n_nc):
        hk = h / nc_kp[i]
        pos_charge += nc_m[i] * hk / (1.0 + hk)

    if C_co2_tot <= 0.0:
        if has_carb:
            hk = h / carb_kp
            pos_charge += carb_m * hk / (1.0 + hk)
    elif not has_carb:
        co2_aq = C_co2_tot / a_c
        neg_charge += co2_aq * (b1 + 2.0 * b2)
    else:
        hk = h / carb_kp
        a_r = 1.0 + hk
        b_coef = b1 / carb_kc
        qa = a_r * b_coef
        qb = a_r * a_c + b_coef * (C_co2_tot - carb_m)
        qc = -carb_m * a_c
        if qa <= 1.0e-30:
            r_free = carb_m / a_r
        else:
            disc = qb * qb - 4.0 * qa * qc
            sqrt_disc = math.sqrt(disc) if disc > 0.0 else 0.0
            if qb <= 0.0:
                r_free = (-qb + sqrt_disc) / (2.0 * qa)
            else:
                r_free = (-2.0 * qc) / (qb + sqrt_disc)
        co2_aq = C_co2_tot / (a_c + b_coef * r_free)
        hco3 = co2_aq * b1
        co3 = co2_aq * b2
        pos_charge += r_free * hk
        neg_charge += hco3 + 2.0 * co3 + r_free * (hco3 / carb_kc)

    return pos_charge - neg_charge


@njit(cache=True)
def solve_charge_balance_numba(
    Kw: float,
    K1: float,
    K2: float,
    C_co2_tot: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_c_tot: np.ndarray,
    C_cation_pos: float,
    has_carb: bool,
    carb_m: float,
    carb_kp: float,
    carb_kc: float,
    nc_m: np.ndarray,
    nc_kp: np.ndarray,
    has_guess: bool,
    log_h_guess: float,
) -> float:
    """Solve monotonic charge neutrality F(log10[H+]) = 0 in native LLVM code."""
    lo = -16.0
    hi = 1.0
    f_lo = 0.0
    f_hi = 0.0
    bracketed = False

    if has_guess and -20.0 <= log_h_guess <= 4.0:
        lo_g = log_h_guess - 0.5
        if lo_g < -22.0:
            lo_g = -22.0
        hi_g = log_h_guess + 0.5
        if hi_g > 5.0:
            hi_g = 5.0
        fl = _charge_residual_scalar(
            lo_g, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
        )
        fh = _charge_residual_scalar(
            hi_g, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
        )
        if fl * fh <= 0.0:
            lo = lo_g
            hi = hi_g
            f_lo = fl
            f_hi = fh
            bracketed = True

    if not bracketed:
        f_lo = _charge_residual_scalar(
            lo, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
        )
        f_hi = _charge_residual_scalar(
            hi, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
        )
        if f_lo * f_hi > 0.0:
            lo = -22.0
            hi = 5.0
            f_lo = _charge_residual_scalar(
                lo, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
                has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
            )
            f_hi = _charge_residual_scalar(
                hi, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
                has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
            )
        bracketed = f_lo * f_hi <= 0.0

    if not bracketed:
        return -7.0

    a = lo
    b = hi
    fa = f_lo
    fb = f_hi
    if abs(fa) <= 1.0e-15:
        return a
    if abs(fb) <= 1.0e-15:
        return b

    side = 0
    for _ in range(80):
        if b - a <= 1.0e-12:
            return 0.5 * (a + b)
        denom = fb - fa
        if abs(denom) > 1.0e-30:
            c_val = (a * fb - b * fa) / denom
            margin = 0.05 * (b - a)
            if not (a + margin < c_val < b - margin):
                c_val = 0.5 * (a + b)
        else:
            c_val = 0.5 * (a + b)
        fc = _charge_residual_scalar(
            c_val, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, carb_m, carb_kp, carb_kc, nc_m, nc_kp,
        )
        if abs(fc) <= 1.0e-14:
            return c_val
        if (fa < 0.0 and fc < 0.0) or (fa > 0.0 and fc > 0.0):
            a = c_val
            fa = fc
            if side == -1:
                fb *= 0.5
            side = -1
        else:
            b = c_val
            fb = fc
            if side == 1:
                fa *= 0.5
            side = 1
    return 0.5 * (a + b)


@njit(cache=True)
def _charge_residual_multi_scalar(
    log_h: float,
    Kw: float,
    K1: float,
    K2: float,
    C_co2_tot: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_c_tot: np.ndarray,
    C_cation_pos: float,
    c_m: np.ndarray,
    c_kp: np.ndarray,
    c_kp2: np.ndarray,
    c_kc: np.ndarray,
    c_kpz: np.ndarray,
    c_kc2: np.ndarray,
    nc_m: np.ndarray,
    nc_kp: np.ndarray,
    nc_kp2: np.ndarray,
) -> float:
    """General multi-amine & diamine charge balance residual in native LLVM code."""
    h = 10.0**log_h
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    oh = Kw * inv_h
    b1 = K1 * inv_h
    b2 = (K1 * K2) * inv_h2
    a_c = 1.0 + b1 + b2

    pos_charge = h + C_cation_pos
    neg_charge = oh

    n_ag = ag_c_tot.shape[0]
    for g in range(n_ag):
        cg = ag_c_tot[g]
        if cg > 0.0:
            k1_h = ag_ka1[g] * inv_h
            k12_h2 = (ag_ka1[g] * ag_ka2[g]) * inv_h2
            ag_aq = cg / (1.0 + k1_h + k12_h2)
            neg_charge += ag_aq * (k1_h + 2.0 * k12_h2)

    n_nc = nc_m.shape[0]
    for i in range(n_nc):
        r_p1 = h / nc_kp[i]
        r_p2 = (r_p1 * h / nc_kp2[i]) if nc_kp2[i] > 0.0 else 0.0
        b_free = nc_m[i] / (1.0 + r_p1 + r_p2)
        pos_charge += b_free * (r_p1 + 2.0 * r_p2)

    n_c = c_m.shape[0]
    if C_co2_tot <= 0.0:
        for i in range(n_c):
            r_p1 = h / c_kp[i]
            r_p2 = (r_p1 * h / c_kp2[i]) if c_kp2[i] > 0.0 else 0.0
            b_free = c_m[i] / (1.0 + r_p1 + r_p2)
            pos_charge += b_free * (r_p1 + 2.0 * r_p2)
        return pos_charge - neg_charge

    if n_c == 0:
        co2_aq = C_co2_tot / a_c
        neg_charge += co2_aq * (b1 + 2.0 * b2)
        return pos_charge - neg_charge

    # Solve strictly monotonic carbon balance f(c_val) = 0 on [0, C_co2_tot / a_c]
    # via safeguarded Newton-bisection.
    c_lo = 0.0
    c_hi = C_co2_tot / a_c
    c_val = 0.5 * c_hi
    for _ in range(60):
        hco3_loc = c_val * b1
        f_val = c_val * a_c - C_co2_tot
        df_val = a_c
        for i in range(n_c):
            r_p1 = h / c_kp[i]
            r_p2 = (r_p1 * h / c_kp2[i]) if c_kp2[i] > 0.0 else 0.0
            inv_kc = 1.0 / c_kc[i]
            r_c1 = hco3_loc * inv_kc
            dr_c1 = b1 * inv_kc
            if c_kpz[i] > 0.0:
                fac_pz = h / c_kpz[i]
                r_pz = r_c1 * fac_pz
                dr_pz = dr_c1 * fac_pz
            else:
                r_pz = 0.0
                dr_pz = 0.0
            if c_kc2[i] > 0.0:
                inv_kc2 = 1.0 / c_kc2[i]
                r_c2 = r_c1 * hco3_loc * inv_kc2
                dr_c2 = 2.0 * dr_c1 * hco3_loc * inv_kc2
            else:
                r_c2 = 0.0
                dr_c2 = 0.0
            denom = 1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2
            num = r_c1 + r_pz + 2.0 * r_c2
            d_denom = dr_c1 + dr_pz + dr_c2
            d_num = dr_c1 + dr_pz + 2.0 * dr_c2
            inv_d = 1.0 / denom
            f_val += c_m[i] * num * inv_d
            df_val += c_m[i] * (d_num * denom - num * d_denom) * (inv_d * inv_d)

        if abs(f_val) <= 1.0e-13 * (1.0 + C_co2_tot):
            break
        if f_val < 0.0:
            c_lo = c_val
        else:
            c_hi = c_val
        if c_hi - c_lo <= 1.0e-14 * (1.0 + c_hi):
            c_val = 0.5 * (c_lo + c_hi)
            break
        if df_val > 1.0e-30:
            c_new = c_val - f_val / df_val
            if c_lo < c_new < c_hi:
                c_val = c_new
            else:
                c_val = 0.5 * (c_lo + c_hi)
        else:
            c_val = 0.5 * (c_lo + c_hi)

    hco3 = c_val * b1
    co3 = c_val * b2
    neg_charge += hco3 + 2.0 * co3
    for i in range(n_c):
        r_p1 = h / c_kp[i]
        r_p2 = (r_p1 * h / c_kp2[i]) if c_kp2[i] > 0.0 else 0.0
        r_c1 = hco3 / c_kc[i]
        r_pz = (r_c1 * h / c_kpz[i]) if c_kpz[i] > 0.0 else 0.0
        r_c2 = (r_c1 * hco3 / c_kc2[i]) if c_kc2[i] > 0.0 else 0.0
        b_free = c_m[i] / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
        pos_charge += b_free * (r_p1 + 2.0 * r_p2)
        neg_charge += b_free * (r_c1 + 2.0 * r_c2)

    return pos_charge - neg_charge


@njit(cache=True)
def solve_charge_balance_multi_numba(
    Kw: float,
    K1: float,
    K2: float,
    C_co2_tot: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_c_tot: np.ndarray,
    C_cation_pos: float,
    c_m: np.ndarray,
    c_kp: np.ndarray,
    c_kp2: np.ndarray,
    c_kc: np.ndarray,
    c_kpz: np.ndarray,
    c_kc2: np.ndarray,
    nc_m: np.ndarray,
    nc_kp: np.ndarray,
    nc_kp2: np.ndarray,
    has_guess: bool,
    log_h_guess: float,
) -> float:
    """Solve general multi-amine & diamine charge balance F(log10[H+]) = 0 in LLVM."""
    lo = -16.0
    hi = 1.0
    f_lo = 0.0
    f_hi = 0.0
    bracketed = False

    if has_guess and -20.0 <= log_h_guess <= 4.0:
        lo_g = log_h_guess - 0.5
        if lo_g < -22.0:
            lo_g = -22.0
        hi_g = log_h_guess + 0.5
        if hi_g > 5.0:
            hi_g = 5.0
        fl = _charge_residual_multi_scalar(
            lo_g, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
        )
        fh = _charge_residual_multi_scalar(
            hi_g, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
        )
        if fl * fh <= 0.0:
            lo = lo_g
            hi = hi_g
            f_lo = fl
            f_hi = fh
            bracketed = True

    if not bracketed:
        f_lo = _charge_residual_multi_scalar(
            lo, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
        )
        f_hi = _charge_residual_multi_scalar(
            hi, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
        )
        if f_lo * f_hi > 0.0:
            lo = -22.0
            hi = 5.0
            f_lo = _charge_residual_multi_scalar(
                lo, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
                c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
            )
            f_hi = _charge_residual_multi_scalar(
                hi, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
                c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
            )
        bracketed = f_lo * f_hi <= 0.0

    if not bracketed:
        return -7.0

    a = lo
    b = hi
    fa = f_lo
    fb = f_hi
    if abs(fa) <= 1.0e-15:
        return a
    if abs(fb) <= 1.0e-15:
        return b

    side = 0
    for _ in range(80):
        if b - a <= 1.0e-12:
            return 0.5 * (a + b)
        denom = fb - fa
        if abs(denom) > 1.0e-30:
            c_val = (a * fb - b * fa) / denom
            margin = 0.05 * (b - a)
            if not (a + margin < c_val < b - margin):
                c_val = 0.5 * (a + b)
        else:
            c_val = 0.5 * (a + b)
        fc = _charge_residual_multi_scalar(
            c_val, Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
        )
        if abs(fc) <= 1.0e-14:
            return c_val
        if (fa < 0.0 and fc < 0.0) or (fa > 0.0 and fc > 0.0):
            a = c_val
            fa = fc
            if side == -1:
                fb *= 0.5
            side = -1
        else:
            b = c_val
            fb = fc
            if side == 1:
                fa *= 0.5
            side = 1
    return 0.5 * (a + b)


@njit(cache=True)
def solve_rachford_rice_numba(
    z_arr: np.ndarray,
    k_arr: np.ndarray,
    b_guess: float,
    has_nonvol: bool,
) -> float:
    """Safeguarded analytical Newton solver for Rachford-Rice g(beta) = 0."""
    C = z_arr.shape[0]
    g0 = 0.0
    for i in range(C):
        g0 += z_arr[i] * (k_arr[i] - 1.0)
    if g0 <= 0.0:
        return 0.0

    hi_b = 1.0 - 1.0e-14 if has_nonvol else 1.0
    if not has_nonvol:
        g1 = 0.0
        for i in range(C):
            zi = z_arr[i]
            if zi <= 0.0:
                continue
            d = k_arr[i] - 1.0
            denom_1 = 1.0 + d
            if denom_1 < 1.0e-30:
                denom_1 = 1.0e-30
            g1 += zi * d / denom_1
        if g1 >= 0.0:
            return 1.0

    lo_b = 0.0
    b_val = b_guess
    if b_val < 1.0e-12:
        b_val = 1.0e-12
    if b_val > hi_b - 1.0e-12:
        b_val = hi_b - 1.0e-12

    for _ in range(40):
        g_val = 0.0
        dg_val = 0.0
        for i in range(C):
            zi = z_arr[i]
            if zi <= 0.0:
                continue
            d = k_arr[i] - 1.0
            denom = 1.0 + b_val * d
            if denom >= 0.0 and denom < 1.0e-30:
                denom = 1.0e-30
            elif denom < 0.0 and denom > -1.0e-30:
                denom = -1.0e-30
            inv_d = 1.0 / denom
            zd = zi * d * inv_d
            g_val += zd
            dg_val -= zd * d * inv_d
        if abs(g_val) <= 1.0e-13 or (hi_b - lo_b) <= 1.0e-12:
            return b_val
        if g_val > 0.0:
            lo_b = b_val
        else:
            hi_b = b_val
        if dg_val < -1.0e-30:
            b_next = b_val - g_val / dg_val
            if lo_b < b_next < hi_b:
                b_val = b_next
                continue
        b_val = 0.5 * (lo_b + hi_b)
    return b_val


@njit(cache=True)
def _ke_eval_peq_hliq_core(
    l_flows: np.ndarray,
    role_code: np.ndarray,
    volatile: np.ndarray,
    mw: np.ndarray,
    v_mol_liq: np.ndarray,
    psat_arr: np.ndarray,
    henry_arr: np.ndarray,
    h_liq_pure_arr: np.ndarray,
    h_ig_arr: np.ndarray,
    cat_charge: np.ndarray,
    app_co2_stoich: np.ndarray,
    el_cation_mult: np.ndarray,
    idx_h2o: int,
    idx_co2: int,
    ag_comp_idx: np.ndarray,
    rho_mode: int,
    rho_params: np.ndarray,
    am_comp_idx: np.ndarray,
    am_forms_carb: np.ndarray,
    am_kp: np.ndarray,
    am_kp2: np.ndarray,
    am_kc: np.ndarray,
    am_kpz: np.ndarray,
    am_kc2: np.ndarray,
    am_dh_bicarb: np.ndarray,
    am_dh_carb: np.ndarray,
    am_dh_dicarb: np.ndarray,
    Kw: float,
    K1: float,
    K2: float,
    H_CO2: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_H: np.ndarray,
    dh_default_bicarb: float,
    dh_phys_co2: float,
    dh_co3: float,
    cp_co2_aq: float,
    ag_dh_phys: np.ndarray,
    ag_dh_1: np.ndarray,
    ag_dh_2: np.ndarray,
    ag_cp_aq: np.ndarray,
    dT_ref: float,
    has_log_h_guess: bool,
    log_h_guess: float,
    compute_h_l: bool,
) -> tuple[np.ndarray, float, float, float]:
    """Evaluate Kent-Eisenberg speciation, equilibrium partial pressures, and optional liquid enthalpy."""
    C = l_flows.shape[0]
    A = am_comp_idx.shape[0]
    G = ag_comp_idx.shape[0]
    peq = np.zeros(C, dtype=np.float64)

    l_app_tot = 0.0
    mass_kg = 0.0
    total_vol = 0.0
    for i in range(C):
        ni = l_flows[i]
        if ni > 0.0:
            l_app_tot += ni
            mass_kg += ni * mw[i]
            total_vol += ni * v_mol_liq[i]

    n_am_app = 0.0
    for a in range(A):
        ni = l_flows[am_comp_idx[a]]
        if ni > 0.0:
            n_am_app += ni

    n_co2 = l_flows[idx_co2] if (idx_co2 >= 0 and l_flows[idx_co2] > 0.0) else 0.0
    n_h2o = l_flows[idx_h2o] if (idx_h2o >= 0 and l_flows[idx_h2o] > 0.0) else 0.0
    ag_n = np.zeros(G, dtype=np.float64)
    for g in range(G):
        ci = ag_comp_idx[g]
        if ci >= 0 and l_flows[ci] > 0.0:
            ag_n[g] = l_flows[ci]

    alpha_app = (n_co2 / n_am_app) if n_am_app > 1.0e-18 else 0.0
    alpha_clamped = alpha_app
    if alpha_clamped < 0.0:
        alpha_clamped = 0.0
    elif alpha_clamped > 1.5:
        alpha_clamped = 1.5

    if rho_mode == 1:
        dT = rho_params[6]
        rho_val = (
            rho_params[0]
            + rho_params[1] * dT
            + rho_params[2] * dT * dT
            + rho_params[3] * alpha_clamped
            + rho_params[4] * alpha_clamped * alpha_clamped
            + rho_params[5] * dT * alpha_clamped
        )
        if rho_val < 400.0:
            rho = 400.0
        elif rho_val > 1800.0:
            rho = 1800.0
        else:
            rho = rho_val
    else:
        if total_vol <= 1.0e-18 or mass_kg <= 1.0e-18:
            rho_ideal = rho_params[0]
        else:
            rho_ideal = mass_kg / total_vol
        if rho_mode == 2 and alpha_clamped > 0.0:
            factor = 1.0 + rho_params[1] * alpha_clamped + rho_params[2] * alpha_clamped * alpha_clamped
            if factor < 0.5:
                factor = 0.5
            elif factor > 1.8:
                factor = 1.8
            rho_val = rho_ideal * factor
            if rho_val < 400.0:
                rho = 400.0
            elif rho_val > 1800.0:
                rho = 1800.0
            else:
                rho = rho_val
        else:
            rho = rho_ideal

    if mass_kg <= 1.0e-18 or n_h2o <= 1.0e-18:
        # Non-aqueous fallback
        if l_app_tot > 1.0e-18:
            for i in range(C):
                ni = l_flows[i]
                if ni <= 0.0:
                    continue
                x_i = ni / l_app_tot
                if role_code[i] == 4:
                    peq[i] = x_i * henry_arr[i]
                elif volatile[i] != 0:
                    peq[i] = x_i * psat_arr[i]
        h_l = 0.0
        if compute_h_l and l_app_tot > 1.0e-18:
            for i in range(C):
                ni = l_flows[i]
                if ni <= 0.0:
                    continue
                rc = role_code[i]
                if rc == 0 or rc == 3 or rc == 5 or rc == 4:
                    h_l += ni * h_liq_pure_arr[i]
                elif rc == 1 or rc == 2:
                    h_l += ni * h_ig_arr[i]
        return peq, h_l, -7.0, 0.0

    rho_safe = rho if rho > 100.0 else 100.0
    V_L = 1000.0 * mass_kg / rho_safe
    inv_V = 1.0 / V_L

    C_cation_pos = 0.0
    C_co2_electrolyte = 0.0
    for i in range(C):
        if role_code[i] == 5:
            ni = l_flows[i]
            if ni > 0.0:
                c_el = ni * inv_V
                C_cation_pos += cat_charge[i] * c_el
                C_co2_electrolyte += app_co2_stoich[i] * c_el

    C_co2_tot = n_co2 * inv_V + C_co2_electrolyte
    ag_c_tot = np.zeros(G, dtype=np.float64)
    for g in range(G):
        ag_c_tot[g] = ag_n[g] * inv_V

    # Partition active amines into carbamate-forming vs non-carbamate
    n_carb = 0
    n_nc = 0
    has_diamine = False
    for a in range(A):
        ni = l_flows[am_comp_idx[a]]
        m_j = ni * inv_V if ni > 0.0 else 0.0
        if m_j > 1.0e-15:
            if am_kp2[a] > 0.0 or am_kpz[a] > 0.0 or am_kc2[a] > 0.0:
                has_diamine = True
            if am_forms_carb[a] != 0 and am_kc[a] > 0.0:
                n_carb += 1
            else:
                n_nc += 1

    c_m = np.empty(n_carb, dtype=np.float64)
    c_kp = np.empty(n_carb, dtype=np.float64)
    c_kp2 = np.empty(n_carb, dtype=np.float64)
    c_kc = np.empty(n_carb, dtype=np.float64)
    c_kpz = np.empty(n_carb, dtype=np.float64)
    c_kc2 = np.empty(n_carb, dtype=np.float64)
    c_aidx = np.empty(n_carb, dtype=np.int64)

    nc_m = np.empty(n_nc, dtype=np.float64)
    nc_kp = np.empty(n_nc, dtype=np.float64)
    nc_kp2 = np.empty(n_nc, dtype=np.float64)
    nc_aidx = np.empty(n_nc, dtype=np.int64)

    ic = 0
    inc = 0
    for a in range(A):
        ni = l_flows[am_comp_idx[a]]
        m_j = ni * inv_V if ni > 0.0 else 0.0
        if m_j > 1.0e-15:
            if am_forms_carb[a] != 0 and am_kc[a] > 0.0:
                c_m[ic] = m_j
                c_kp[ic] = am_kp[a]
                c_kp2[ic] = am_kp2[a]
                c_kc[ic] = am_kc[a]
                c_kpz[ic] = am_kpz[a]
                c_kc2[ic] = am_kc2[a]
                c_aidx[ic] = a
                ic += 1
            else:
                nc_m[inc] = m_j
                nc_kp[inc] = am_kp[a]
                nc_kp2[inc] = am_kp2[a]
                nc_aidx[inc] = a
                inc += 1

    if n_carb <= 1 and not has_diamine:
        if n_carb == 1:
            has_carb = True
            sc_m = c_m[0]
            sc_kp = c_kp[0]
            sc_kc = c_kc[0]
        else:
            has_carb = False
            sc_m = 0.0
            sc_kp = 1.0
            sc_kc = 1.0
        log_h_root = solve_charge_balance_numba(
            Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            has_carb, sc_m, sc_kp, sc_kc, nc_m, nc_kp,
            has_log_h_guess, log_h_guess,
        )
    else:
        log_h_root = solve_charge_balance_multi_numba(
            Kw, K1, K2, C_co2_tot, ag_ka1, ag_ka2, ag_c_tot, C_cation_pos,
            c_m, c_kp, c_kp2, c_kc, c_kpz, c_kc2, nc_m, nc_kp, nc_kp2,
            has_log_h_guess, log_h_guess,
        )

    # Reconstruct exact species concentrations at log_h_root
    h = 10.0**log_h_root
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    oh = Kw * inv_h
    b1 = K1 * inv_h
    b2 = (K1 * K2) * inv_h2
    a_c = 1.0 + b1 + b2

    ag_aq = np.zeros(G, dtype=np.float64)
    ag_a1 = np.zeros(G, dtype=np.float64)
    ag_a2 = np.zeros(G, dtype=np.float64)
    c_true_tot = h + oh
    for g in range(G):
        cg = ag_c_tot[g]
        if cg > 0.0:
            k1_h = ag_ka1[g] * inv_h
            k12_h2 = (ag_ka1[g] * ag_ka2[g]) * inv_h2
            aq = cg / (1.0 + k1_h + k12_h2)
            a1 = aq * k1_h
            a2 = aq * k12_h2
            ag_aq[g] = aq
            ag_a1[g] = a1
            ag_a2[g] = a2
            c_true_tot += aq + a1 + a2

    am_free = np.zeros(A, dtype=np.float64)
    am_carb_tot = np.zeros(A, dtype=np.float64)
    am_dicarb = np.zeros(A, dtype=np.float64)

    # Non-carbamate amines
    for k in range(n_nc):
        r_p1 = h / nc_kp[k]
        r_p2 = (r_p1 * h / nc_kp2[k]) if nc_kp2[k] > 0.0 else 0.0
        b_free = nc_m[k] / (1.0 + r_p1 + r_p2)
        am_free[nc_aidx[k]] = b_free
        c_true_tot += b_free * (1.0 + r_p1 + r_p2)

    # CO2 & carbamate amines
    if C_co2_tot <= 0.0:
        co2_aq = 0.0
        hco3 = 0.0
        co3 = 0.0
        for k in range(n_carb):
            r_p1 = h / c_kp[k]
            r_p2 = (r_p1 * h / c_kp2[k]) if c_kp2[k] > 0.0 else 0.0
            b_free = c_m[k] / (1.0 + r_p1 + r_p2)
            am_free[c_aidx[k]] = b_free
            c_true_tot += b_free * (1.0 + r_p1 + r_p2)
    elif n_carb == 0:
        co2_aq = C_co2_tot / a_c
        hco3 = co2_aq * b1
        co3 = co2_aq * b2
    elif n_carb == 1 and not has_diamine:
        a_r = 1.0 + h / c_kp[0]
        b_coef = b1 / c_kc[0]
        qa = a_r * b_coef
        qb = a_r * a_c + b_coef * (C_co2_tot - c_m[0])
        qc = -c_m[0] * a_c
        if qa <= 1.0e-30:
            r_free = c_m[0] / a_r
        else:
            disc = qb * qb - 4.0 * qa * qc
            if disc < 0.0:
                disc = 0.0
            sqrt_disc = math.sqrt(disc)
            if qb <= 0.0:
                r_free = (-qb + sqrt_disc) / (2.0 * qa)
            else:
                r_free = (-2.0 * qc) / (qb + sqrt_disc)
        co2_aq = C_co2_tot / (a_c + b_coef * r_free)
        hco3 = co2_aq * b1
        co3 = co2_aq * b2
        r_p1 = h / c_kp[0]
        r_c1 = hco3 / c_kc[0]
        a_i = c_aidx[0]
        am_free[a_i] = r_free
        am_carb_tot[a_i] = r_free * r_c1
        c_true_tot += r_free * (1.0 + r_p1 + r_c1)
    else:
        c_lo = 0.0
        c_hi = C_co2_tot / a_c
        for _ in range(80):
            if c_hi - c_lo <= 1.0e-14 * (1.0 + c_hi):
                break
            c_mid = 0.5 * (c_lo + c_hi)
            hco3_loc = c_mid * b1
            carb_sum = 0.0
            for k in range(n_carb):
                r_p1 = h / c_kp[k]
                r_p2 = (r_p1 * h / c_kp2[k]) if c_kp2[k] > 0.0 else 0.0
                r_c1 = hco3_loc / c_kc[k]
                r_pz = (r_c1 * h / c_kpz[k]) if c_kpz[k] > 0.0 else 0.0
                r_c2 = (r_c1 * hco3_loc / c_kc2[k]) if c_kc2[k] > 0.0 else 0.0
                b_free = c_m[k] / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
                carb_sum += b_free * (r_c1 + r_pz + 2.0 * r_c2)
            if c_mid * a_c + carb_sum > C_co2_tot:
                c_hi = c_mid
            else:
                c_lo = c_mid
        co2_aq = 0.5 * (c_lo + c_hi)
        hco3 = co2_aq * b1
        co3 = co2_aq * b2
        for k in range(n_carb):
            r_p1 = h / c_kp[k]
            r_p2 = (r_p1 * h / c_kp2[k]) if c_kp2[k] > 0.0 else 0.0
            r_c1 = hco3 / c_kc[k]
            r_pz = (r_c1 * h / c_kpz[k]) if c_kpz[k] > 0.0 else 0.0
            r_c2 = (r_c1 * hco3 / c_kc2[k]) if c_kc2[k] > 0.0 else 0.0
            b_free = c_m[k] / (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)
            a_i = c_aidx[k]
            am_free[a_i] = b_free
            am_carb_tot[a_i] = b_free * (r_c1 + r_pz)
            am_dicarb[a_i] = b_free * r_c2
            c_true_tot += b_free * (1.0 + r_p1 + r_p2 + r_c1 + r_pz + r_c2)

    c_true_tot += co2_aq + hco3 + co3

    # Strong electrolyte cations (K+, Na+)
    for i in range(C):
        if el_cation_mult[i] > 0.0 and l_flows[i] > 0.0:
            c_true_tot += el_cation_mult[i] * (l_flows[i] * inv_V)

    # Free water concentration
    c_h2o_free = n_h2o * inv_V - hco3 - co3 - oh
    if c_h2o_free < 1.0e-12:
        c_h2o_free = 1.0e-12
    c_true_tot += c_h2o_free

    # Dissolved inerts
    for i in range(C):
        if role_code[i] == 4 and l_flows[i] > 0.0:
            c_true_tot += l_flows[i] * inv_V

    inv_c_true = (1.0 / c_true_tot) if c_true_tot > 1.0e-18 else 0.0
    inv_l_app = (1.0 / l_app_tot) if l_app_tot > 1.0e-18 else 1.0e18

    # Equilibrium partial pressures
    for i in range(C):
        rc = role_code[i]
        if rc == 1:
            peq[i] = H_CO2 * co2_aq
        elif rc == 0:
            peq[i] = (c_h2o_free * inv_c_true) * psat_arr[i]
        elif rc == 4:
            ni = l_flows[i] if l_flows[i] > 0.0 else 0.0
            peq[i] = (ni * inv_l_app) * henry_arr[i]
        else:
            peq[i] = 0.0

    for g in range(G):
        ci = ag_comp_idx[g]
        peq[ci] = ag_H[g] * ag_aq[g]

    for a in range(A):
        ci = am_comp_idx[a]
        peq[ci] = (am_free[a] * inv_c_true) * psat_arr[ci]

    h_l = 0.0
    if compute_h_l and l_app_tot > 1.0e-18:
        for i in range(C):
            ni = l_flows[i]
            if ni > 0.0:
                rc = role_code[i]
                if rc == 0 or rc == 3 or rc == 5 or rc == 4:
                    h_l += ni * h_liq_pure_arr[i]

        if n_am_app > 1.0e-15:
            dh_bicarb_num = 0.0
            for a in range(A):
                ni = l_flows[am_comp_idx[a]]
                if ni > 0.0:
                    dh_bicarb_num += ni * am_dh_bicarb[a]
            dh_bicarb = dh_bicarb_num / n_am_app
        else:
            dh_bicarb = dh_default_bicarb

        h_l += (
            (co2_aq * V_L) * dh_phys_co2
            + (hco3 * V_L) * dh_bicarb
            + (co3 * V_L) * dh_co3
            + n_co2 * cp_co2_aq * dT_ref
        )
        for a in range(A):
            if am_forms_carb[a] != 0:
                h_l += (am_carb_tot[a] * V_L) * am_dh_carb[a]
                if am_dicarb[a] > 0.0:
                    h_l += (am_dicarb[a] * V_L) * (am_dh_carb[a] + am_dh_dicarb[a])

        for g in range(G):
            ng = ag_n[g]
            if ng > 0.0:
                h_l += (
                    (ag_aq[g] * V_L) * ag_dh_phys[g]
                    + (ag_a1[g] * V_L) * ag_dh_1[g]
                    + (ag_a2[g] * V_L) * ag_dh_2[g]
                    + ng * ag_cp_aq[g] * dT_ref
                )

    return peq, h_l, log_h_root, V_L


@njit(cache=True)
def ke_stage_thermo_numba(
    l_flows: np.ndarray,
    v_flows: np.ndarray,
    role_code: np.ndarray,
    volatile: np.ndarray,
    mw: np.ndarray,
    v_mol_liq: np.ndarray,
    psat_arr: np.ndarray,
    henry_arr: np.ndarray,
    h_liq_pure_arr: np.ndarray,
    h_ig_arr: np.ndarray,
    cat_charge: np.ndarray,
    app_co2_stoich: np.ndarray,
    el_cation_mult: np.ndarray,
    idx_h2o: int,
    idx_co2: int,
    ag_comp_idx: np.ndarray,
    rho_mode: int,
    rho_params: np.ndarray,
    am_comp_idx: np.ndarray,
    am_forms_carb: np.ndarray,
    am_kp: np.ndarray,
    am_kp2: np.ndarray,
    am_kc: np.ndarray,
    am_kpz: np.ndarray,
    am_kc2: np.ndarray,
    am_dh_bicarb: np.ndarray,
    am_dh_carb: np.ndarray,
    am_dh_dicarb: np.ndarray,
    Kw: float,
    K1: float,
    K2: float,
    H_CO2: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_H: np.ndarray,
    dh_default_bicarb: float,
    dh_phys_co2: float,
    dh_co3: float,
    cp_co2_aq: float,
    ag_dh_phys: np.ndarray,
    ag_dh_1: np.ndarray,
    ag_dh_2: np.ndarray,
    ag_cp_aq: np.ndarray,
    dT_ref: float,
    has_log_h_guess: bool,
    log_h_guess: float,
) -> tuple[np.ndarray, float, float, float]:
    """Single-call LLVM evaluation of (peq_arr, h_l, h_v, log_h_root) for a column stage."""
    peq, h_l, log_h_root, _ = _ke_eval_peq_hliq_core(
        l_flows,
        role_code, volatile, mw, v_mol_liq, psat_arr, henry_arr,
        h_liq_pure_arr, h_ig_arr, cat_charge, app_co2_stoich, el_cation_mult,
        idx_h2o, idx_co2, ag_comp_idx, rho_mode, rho_params,
        am_comp_idx, am_forms_carb, am_kp, am_kp2, am_kc, am_kpz, am_kc2,
        am_dh_bicarb, am_dh_carb, am_dh_dicarb,
        Kw, K1, K2, H_CO2, ag_ka1, ag_ka2, ag_H,
        dh_default_bicarb, dh_phys_co2, dh_co3, cp_co2_aq,
        ag_dh_phys, ag_dh_1, ag_dh_2, ag_cp_aq, dT_ref,
        has_log_h_guess, log_h_guess, True,
    )
    h_v = 0.0
    C = v_flows.shape[0]
    for i in range(C):
        if v_flows[i] > 0.0:
            h_v += v_flows[i] * h_ig_arr[i]
    return peq, h_l, h_v, log_h_root


@njit(cache=True)
def flash_tp_kent_numba(
    n_clean: np.ndarray,
    F: float,
    P_safe: float,
    K_init_arr: np.ndarray,
    beta_init: float,
    has_nonvol: bool,
    sum_peq_all_liq: float,
    peq_all_liq_arr: np.ndarray,
    log_h_all_liq: float,
    role_code: np.ndarray,
    volatile: np.ndarray,
    mw: np.ndarray,
    v_mol_liq: np.ndarray,
    psat_arr: np.ndarray,
    henry_arr: np.ndarray,
    h_liq_pure_arr: np.ndarray,
    h_ig_arr: np.ndarray,
    cat_charge: np.ndarray,
    app_co2_stoich: np.ndarray,
    el_cation_mult: np.ndarray,
    idx_h2o: int,
    idx_co2: int,
    ag_comp_idx: np.ndarray,
    rho_mode: int,
    rho_params: np.ndarray,
    am_comp_idx: np.ndarray,
    am_forms_carb: np.ndarray,
    am_kp: np.ndarray,
    am_kp2: np.ndarray,
    am_kc: np.ndarray,
    am_kpz: np.ndarray,
    am_kc2: np.ndarray,
    am_dh_bicarb: np.ndarray,
    am_dh_carb: np.ndarray,
    am_dh_dicarb: np.ndarray,
    Kw: float,
    K1: float,
    K2: float,
    H_CO2: float,
    ag_ka1: np.ndarray,
    ag_ka2: np.ndarray,
    ag_H: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, bool, int, float]:
    """Run the entire Kent-Eisenberg flash_TP damped K-value + Rachford-Rice loop in LLVM."""
    C = n_clean.shape[0]
    G = ag_comp_idx.shape[0]
    ag_zeros = np.zeros(G, dtype=np.float64)
    z = np.empty(C, dtype=np.float64)
    for i in range(C):
        z[i] = n_clean[i] / F

    K = K_init_arr.copy()
    K_new = np.empty(C, dtype=np.float64)
    l_flows = n_clean.copy()
    v_flows = np.zeros(C, dtype=np.float64)
    l_eval = np.empty(C, dtype=np.float64)
    dew_weights = np.empty(C, dtype=np.float64)

    beta = beta_init
    if beta < 0.0:
        beta = 0.0
    elif beta > 1.0:
        beta = 1.0

    converged = False
    iters = 0
    prev_err = 1.0e9
    omega = 0.65
    log_h_curr = log_h_all_liq
    P_div = P_safe if P_safe > 1.0 else 1.0

    for it in range(1, 151):
        iters = it
        beta_new = solve_rachford_rice_numba(z, K, beta, has_nonvol)
        spec_is_all_liq = False

        if beta_new <= 1.0e-12:
            beta_new = 0.0
            for i in range(C):
                l_flows[i] = n_clean[i]
                v_flows[i] = 0.0
                l_eval[i] = n_clean[i]
            spec_is_all_liq = True
            log_h_curr = log_h_all_liq
            if sum_peq_all_liq <= P_safe * (1.0 + 1.0e-7):
                beta = 0.0
                converged = True
                break
        elif beta_new >= 1.0 - 1.0e-12 and not has_nonvol:
            beta_new = 1.0
            dw_sum = 0.0
            for i in range(C):
                v_flows[i] = n_clean[i]
                l_flows[i] = 0.0
                if volatile[i] != 0:
                    ki = K[i] if K[i] > 1.0e-12 else 1.0e-12
                    dw = z[i] / ki
                else:
                    dw = 0.0
                dew_weights[i] = dw
                dw_sum += dw
            if dw_sum <= 1.0e-18:
                beta = 1.0
                converged = True
                break
            scale = (F * 1.0e-4) / dw_sum
            for i in range(C):
                l_eval[i] = scale * dew_weights[i]
        else:
            L_tot = F * (1.0 - beta_new)
            for i in range(C):
                if z[i] <= 0.0:
                    l_flows[i] = 0.0
                    v_flows[i] = 0.0
                    l_eval[i] = 0.0
                    continue
                denom = 1.0 + beta_new * (K[i] - 1.0)
                if denom < 1.0e-30:
                    denom = 1.0e-30
                x_c = z[i] / denom
                li = L_tot * x_c
                fi = F * z[i]
                if li < 0.0:
                    li = 0.0
                elif li > fi:
                    li = fi
                vi = fi - li
                if vi < 0.0:
                    vi = 0.0
                l_flows[i] = li
                v_flows[i] = vi
                l_eval[i] = li

        if spec_is_all_liq:
            peq_curr = peq_all_liq_arr
        else:
            peq_curr, _, log_h_curr, _ = _ke_eval_peq_hliq_core(
                l_eval,
                role_code, volatile, mw, v_mol_liq, psat_arr, henry_arr,
                h_liq_pure_arr, h_ig_arr, cat_charge, app_co2_stoich, el_cation_mult,
                idx_h2o, idx_co2, ag_comp_idx, rho_mode, rho_params,
                am_comp_idx, am_forms_carb, am_kp, am_kp2, am_kc, am_kpz, am_kc2,
                am_dh_bicarb, am_dh_carb, am_dh_dicarb,
                Kw, K1, K2, H_CO2, ag_ka1, ag_ka2, ag_H,
                0.0, 0.0, 0.0, 0.0, ag_zeros, ag_zeros, ag_zeros, ag_zeros, 0.0,
                True, log_h_curr, False,
            )

        l_eval_tot = 0.0
        for i in range(C):
            if l_eval[i] > 0.0:
                l_eval_tot += l_eval[i]

        for i in range(C):
            ni = l_eval[i] if l_eval[i] > 0.0 else 0.0
            if l_eval_tot <= 1.0e-18 or ni <= 1.0e-18:
                K_new[i] = peq_curr[i] / P_div
            else:
                K_new[i] = peq_curr[i] / (P_div * (ni / l_eval_tot))

        if beta_new >= 1.0 - 1.0e-12 and not has_nonvol:
            rr1_new = 0.0
            for i in range(C):
                kn = K_new[i] if K_new[i] > 1.0e-15 else 1.0e-15
                rr1_new += z[i] * (K_new[i] - 1.0) / kn
            if rr1_new >= -1.0e-9 and abs(beta_new - beta) < 1.0e-9:
                beta = 1.0
                converged = True
                break

        max_rel_k_err = 0.0
        for i in range(C):
            if volatile[i] == 0 or role_code[i] == 4:
                continue
            if n_clean[i] <= 1.0e-16:
                continue
            k_old_val = K[i] if K[i] > 1.0e-15 else 1.0e-15
            k_new_val = K_new[i] if K_new[i] > 1.0e-15 else 1.0e-15
            denom_k = k_old_val if k_old_val > 1.0e-6 else 1.0e-6
            rel = abs(k_new_val - k_old_val) / denom_k
            if rel > max_rel_k_err:
                max_rel_k_err = rel

        b_err = abs(beta_new - beta)
        err = max_rel_k_err if max_rel_k_err > b_err else b_err
        beta = beta_new
        if err < 1.0e-8 and it > 1:
            converged = True
            break

        if err > prev_err * 1.02:
            omega = omega * 0.65
            if omega < 0.2:
                omega = 0.2
        elif err < prev_err * 0.5:
            omega = omega * 1.05
            if omega > 0.75:
                omega = 0.75
        prev_err = err

        for i in range(C):
            if volatile[i] == 0:
                K[i] = 0.0
            elif role_code[i] == 4:
                ki_in = henry_arr[i] / P_safe
                K[i] = ki_in if ki_in > 10.0 else 10.0
            else:
                k_o = K[i] if K[i] > 1.0e-15 else 1.0e-15
                k_n = K_new[i] if K_new[i] > 1.0e-15 else 1.0e-15
                K[i] = math.exp((1.0 - omega) * math.log(k_o) + omega * math.log(k_n))

    return beta, l_flows, v_flows, K, converged, iters, log_h_curr


@njit(cache=True)
def _column_stage_residual_core(
    j: int,
    N: int,
    C: int,
    B: int,
    x_vec: np.ndarray,
    peq_mat: np.ndarray,
    h_l_arr: np.ndarray,
    h_v_arr: np.ndarray,
    f_mat: np.ndarray,
    eff_mat: np.ndarray,
    P_stage: np.ndarray,
    H_feed: np.ndarray,
    Q_stage: np.ndarray,
    v_bottom_in: np.ndarray,
    H_bottom_in: float,
    y_bottom_in: np.ndarray,
    volatile: np.ndarray,
    is_inert: np.ndarray,
    henry_H298: np.ndarray,
    henry_ET: np.ndarray,
    F_scale: float,
    T_scale: float,
    H_scale: float,
    has_cond: bool,
    cond_T: float,
    has_reb: bool,
    reb_spec_code: int,
    reb_temp: float,
    co2_idx: int,
    amine_indices: np.ndarray,
    target_lean_loading: float,
    out_r: np.ndarray,
    out_off: int,
) -> None:
    """Compute stage j MESH residual directly into out_r[out_off : out_off + B]."""
    off = j * B
    L_j = 0.0
    V_j = 0.0
    for i in range(C):
        li = x_vec[off + i]
        if li > 0.0:
            L_j += li
        vi = x_vec[off + C + i]
        if vi > 0.0:
            V_j += vi

    T_j = x_vec[off + 2 * C]
    if T_j < 250.0:
        T_j = 250.0
    elif T_j > 550.0:
        T_j = 550.0

    V_j_safe = V_j if V_j > 1.0e-9 else 1.0e-9
    inv_V_j = 1.0 / V_j_safe
    inv_F = 1.0 / F_scale

    # Neighbor flows & enthalpies
    if j == 0:
        h_l_above = 0.0
    else:
        h_l_above = h_l_arr[j - 1]
    above_off = (j - 1) * B

    if j == N - 1:
        h_v_below = H_bottom_in
        V_b = 0.0
    else:
        h_v_below = h_v_arr[j + 1]
        below_off = (j + 1) * B
        V_b = 0.0
        for i in range(C):
            vb = x_vec[below_off + C + i]
            if vb > 0.0:
                V_b += vb
    inv_V_b = (1.0 / V_b) if V_b > 1.0e-9 else 0.0

    Pj = P_stage[j]
    inv_Pj = 1.0 / Pj

    # 1. M equations & 2. E equations
    T_henry = T_j
    if T_henry < 250.0:
        T_henry = 250.0
    elif T_henry > 650.0:
        T_henry = 650.0
    inv_T_diff = (1.0 / 298.15) - (1.0 / T_henry)

    for i in range(C):
        li = x_vec[off + i]
        if li < 0.0:
            li = 0.0
        vi = x_vec[off + C + i]
        if vi < 0.0:
            vi = 0.0

        if j == 0:
            l_ab = 0.0
        else:
            l_ab = x_vec[above_off + i]
            if l_ab < 0.0:
                l_ab = 0.0

        if j == N - 1:
            v_bl = v_bottom_in[i]
            y_bl = y_bottom_in[i]
        else:
            v_bl = x_vec[below_off + C + i]
            if v_bl < 0.0:
                v_bl = 0.0
            y_bl = v_bl * inv_V_b

        out_r[out_off + i] = (li + vi - l_ab - v_bl - f_mat[j, i]) * inv_F

        if volatile[i] == 0:
            out_r[out_off + C + i] = vi * inv_F
        elif is_inert[i] != 0:
            if henry_H298[i] > 0.0:
                H_in = henry_H298[i] * math.exp(henry_ET[i] * inv_T_diff)
            else:
                H_in = 1.0e12
            y_ji = vi * inv_V_j
            out_r[out_off + C + i] = (li - L_j * (Pj * y_ji / H_in)) * inv_F
        else:
            eff = eff_mat[j, i]
            y_target = (1.0 - eff) * y_bl + eff * (peq_mat[j, i] * inv_Pj)
            out_r[out_off + C + i] = (vi - V_j * y_target) * inv_F

    # 3. H equation
    is_cond = has_cond and (j == 0)
    is_reb = has_reb and (j == N - 1)
    if is_cond:
        out_r[out_off + 2 * C] = (T_j - cond_T) / T_scale
    elif is_reb and reb_spec_code == 1:
        out_r[out_off + 2 * C] = (T_j - reb_temp) / T_scale
    elif is_reb and reb_spec_code == 2 and co2_idx >= 0 and amine_indices.shape[0] > 0:
        n_am = 0.0
        for a in range(amine_indices.shape[0]):
            ai = amine_indices[a]
            lai = x_vec[off + ai]
            if lai > 0.0:
                n_am += lai
        denom_am = n_am if n_am > 1.0e-9 else 1.0e-9
        l_co2 = x_vec[off + co2_idx]
        if l_co2 < 0.0:
            l_co2 = 0.0
        out_r[out_off + 2 * C] = (l_co2 / denom_am) - target_lean_loading
    else:
        out_r[out_off + 2 * C] = (
            h_l_arr[j] + h_v_arr[j] - h_l_above - h_v_below - H_feed[j] - Q_stage[j]
        ) / H_scale


@njit(cache=True)
def column_compute_residuals_numba(
    x_vec: np.ndarray,
    peq_mat: np.ndarray,
    h_l_arr: np.ndarray,
    h_v_arr: np.ndarray,
    stages_subset: np.ndarray,
    N: int,
    C: int,
    B: int,
    f_mat: np.ndarray,
    eff_mat: np.ndarray,
    P_stage: np.ndarray,
    H_feed: np.ndarray,
    Q_stage: np.ndarray,
    v_bottom_in: np.ndarray,
    H_bottom_in: float,
    y_bottom_in: np.ndarray,
    volatile: np.ndarray,
    is_inert: np.ndarray,
    henry_H298: np.ndarray,
    henry_ET: np.ndarray,
    F_scale: float,
    T_scale: float,
    H_scale: float,
    has_cond: bool,
    cond_T: float,
    has_reb: bool,
    reb_spec_code: int,
    reb_temp: float,
    co2_idx: int,
    amine_indices: np.ndarray,
    target_lean_loading: float,
) -> np.ndarray:
    """Evaluate MESH residuals for stages_subset in LLVM."""
    R = np.zeros(N * B, dtype=np.float64)
    for idx in range(stages_subset.shape[0]):
        j = stages_subset[idx]
        _column_stage_residual_core(
            j, N, C, B, x_vec, peq_mat, h_l_arr, h_v_arr,
            f_mat, eff_mat, P_stage, H_feed, Q_stage,
            v_bottom_in, H_bottom_in, y_bottom_in,
            volatile, is_inert, henry_H298, henry_ET,
            F_scale, T_scale, H_scale,
            has_cond, cond_T, has_reb, reb_spec_code, reb_temp,
            co2_idx, amine_indices, target_lean_loading,
            R, j * B,
        )
    return R


@njit(cache=True)
def column_build_jacobian_ke_numba(
    x_vec: np.ndarray,
    R_base: np.ndarray,
    peq_base: np.ndarray,
    hl_base: np.ndarray,
    hv_base: np.ndarray,
    stage_log_h: np.ndarray,
    N: int,
    C: int,
    B: int,
    f_mat: np.ndarray,
    eff_mat: np.ndarray,
    P_stage: np.ndarray,
    H_feed: np.ndarray,
    Q_stage: np.ndarray,
    v_bottom_in: np.ndarray,
    H_bottom_in: float,
    y_bottom_in: np.ndarray,
    role_code: np.ndarray,
    volatile: np.ndarray,
    is_inert: np.ndarray,
    henry_H298: np.ndarray,
    henry_ET: np.ndarray,
    mw: np.ndarray,
    cat_charge: np.ndarray,
    app_co2_stoich: np.ndarray,
    el_cation_mult: np.ndarray,
    idx_h2o: int,
    idx_co2: int,
    ag_comp_idx: np.ndarray,
    rho_mode: int,
    am_comp_idx: np.ndarray,
    am_forms_carb: np.ndarray,
    am_dh_bicarb: np.ndarray,
    am_dh_carb: np.ndarray,
    am_dh_dicarb: np.ndarray,
    dh_default_bicarb: float,
    dh_phys_co2: float,
    dh_co3: float,
    cp_co2_aq: float,
    ag_dh_phys: np.ndarray,
    ag_dh_1: np.ndarray,
    ag_dh_2: np.ndarray,
    ag_cp_aq: np.ndarray,
    # Base T_j stacked arrays (N, ...)
    v_mol_0: np.ndarray,
    psat_0: np.ndarray,
    henry_0: np.ndarray,
    h_liq_0: np.ndarray,
    h_ig_0: np.ndarray,
    rho_p_0: np.ndarray,
    am_kp_0: np.ndarray,
    am_kp2_0: np.ndarray,
    am_kc_0: np.ndarray,
    am_kpz_0: np.ndarray,
    am_kc2_0: np.ndarray,
    Kw_0: np.ndarray,
    K1_0: np.ndarray,
    K2_0: np.ndarray,
    H_CO2_0: np.ndarray,
    ag_ka1_0: np.ndarray,
    ag_ka2_0: np.ndarray,
    ag_H_0: np.ndarray,
    dT_ref_0: np.ndarray,
    # Perturbed T_j + eps stacked arrays (N, ...)
    v_mol_1: np.ndarray,
    psat_1: np.ndarray,
    henry_1: np.ndarray,
    h_liq_1: np.ndarray,
    h_ig_1: np.ndarray,
    rho_p_1: np.ndarray,
    am_kp_1: np.ndarray,
    am_kp2_1: np.ndarray,
    am_kc_1: np.ndarray,
    am_kpz_1: np.ndarray,
    am_kc2_1: np.ndarray,
    Kw_1: np.ndarray,
    K1_1: np.ndarray,
    K2_1: np.ndarray,
    H_CO2_1: np.ndarray,
    ag_ka1_1: np.ndarray,
    ag_ka2_1: np.ndarray,
    ag_H_1: np.ndarray,
    dT_ref_1: np.ndarray,
    F_scale: float,
    T_scale: float,
    H_scale: float,
    has_cond: bool,
    cond_T: float,
    has_reb: bool,
    reb_spec_code: int,
    reb_temp: float,
    co2_idx: int,
    amine_indices: np.ndarray,
    target_lean_loading: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the entire 3-color block-tridiagonal column Jacobian in a single LLVM call."""
    max_nnz = 3 * N * B * B
    rows = np.empty(max_nnz, dtype=np.int32)
    cols = np.empty(max_nnz, dtype=np.int32)
    vals = np.empty(max_nnz, dtype=np.float64)
    nnz = 0

    x_pert = x_vec.copy()
    peq_p = peq_base.copy()
    hl_p = hl_base.copy()
    hv_p = hv_base.copy()
    l_j = np.empty(C, dtype=np.float64)
    v_j = np.empty(C, dtype=np.float64)
    r_stage = np.empty(B, dtype=np.float64)
    eps_arr = np.empty(N, dtype=np.float64)
    affected = np.zeros(N, dtype=np.int8)

    for color in range(3):
        if color >= N:
            continue
        for k in range(B):
            is_vapor_pert = (k >= C) and (k < 2 * C)
            is_temp_pert = k == 2 * C

            # Mark perturbed stages & apply perturbation
            for s in range(N):
                affected[s] = 0
            for j in range(color, N, 3):
                idx = j * B + k
                if is_temp_pert:
                    eps = 1.0e-4
                else:
                    e1 = 1.0e-6 * F_scale
                    e2 = 1.0e-5 * abs(x_vec[idx])
                    eps = e1 if e1 > e2 else e2
                x_pert[idx] = x_vec[idx] + eps
                eps_arr[j] = eps

                off = j * B
                for i in range(C):
                    li = x_pert[off + i]
                    l_j[i] = li if li > 0.0 else 0.0
                    vi = x_pert[off + C + i]
                    v_j[i] = vi if vi > 0.0 else 0.0

                if is_vapor_pert:
                    hv_val = 0.0
                    for i in range(C):
                        if v_j[i] > 0.0:
                            hv_val += v_j[i] * h_ig_0[j, i]
                    hv_p[j] = hv_val
                elif is_temp_pert:
                    peq_j, hl_j, _, _ = _ke_eval_peq_hliq_core(
                        l_j,
                        role_code, volatile, mw,
                        v_mol_1[j], psat_1[j], henry_1[j], h_liq_1[j], h_ig_1[j],
                        cat_charge, app_co2_stoich, el_cation_mult,
                        idx_h2o, idx_co2, ag_comp_idx, rho_mode, rho_p_1[j],
                        am_comp_idx, am_forms_carb,
                        am_kp_1[j], am_kp2_1[j], am_kc_1[j], am_kpz_1[j], am_kc2_1[j],
                        am_dh_bicarb, am_dh_carb, am_dh_dicarb,
                        Kw_1[j], K1_1[j], K2_1[j], H_CO2_1[j],
                        ag_ka1_1[j], ag_ka2_1[j], ag_H_1[j],
                        dh_default_bicarb, dh_phys_co2, dh_co3, cp_co2_aq,
                        ag_dh_phys, ag_dh_1, ag_dh_2, ag_cp_aq, dT_ref_1[j],
                        True, stage_log_h[j], True,
                    )
                    for i in range(C):
                        peq_p[j, i] = peq_j[i]
                    hl_p[j] = hl_j
                    hv_val = 0.0
                    for i in range(C):
                        if v_j[i] > 0.0:
                            hv_val += v_j[i] * h_ig_1[j, i]
                    hv_p[j] = hv_val
                else:
                    peq_j, hl_j, _, _ = _ke_eval_peq_hliq_core(
                        l_j,
                        role_code, volatile, mw,
                        v_mol_0[j], psat_0[j], henry_0[j], h_liq_0[j], h_ig_0[j],
                        cat_charge, app_co2_stoich, el_cation_mult,
                        idx_h2o, idx_co2, ag_comp_idx, rho_mode, rho_p_0[j],
                        am_comp_idx, am_forms_carb,
                        am_kp_0[j], am_kp2_0[j], am_kc_0[j], am_kpz_0[j], am_kc2_0[j],
                        am_dh_bicarb, am_dh_carb, am_dh_dicarb,
                        Kw_0[j], K1_0[j], K2_0[j], H_CO2_0[j],
                        ag_ka1_0[j], ag_ka2_0[j], ag_H_0[j],
                        dh_default_bicarb, dh_phys_co2, dh_co3, cp_co2_aq,
                        ag_dh_phys, ag_dh_1, ag_dh_2, ag_cp_aq, dT_ref_0[j],
                        True, stage_log_h[j], True,
                    )
                    for i in range(C):
                        peq_p[j, i] = peq_j[i]
                    hl_p[j] = hl_j
                    hv_val = 0.0
                    for i in range(C):
                        if v_j[i] > 0.0:
                            hv_val += v_j[i] * h_ig_0[j, i]
                    hv_p[j] = hv_val

                affected[j] = 1
                if j > 0:
                    affected[j - 1] = 1
                if j < N - 1:
                    affected[j + 1] = 1

            # Evaluate residuals for affected stages and record Jacobian entries
            for s in range(N):
                if affected[s] == 0:
                    continue
                src_j = -1
                if s > 0 and (s - 1) % 3 == color:
                    src_j = s - 1
                elif s % 3 == color:
                    src_j = s
                elif s + 1 < N and (s + 1) % 3 == color:
                    src_j = s + 1
                if src_j < 0:
                    continue

                _column_stage_residual_core(
                    s, N, C, B, x_pert, peq_p, hl_p, hv_p,
                    f_mat, eff_mat, P_stage, H_feed, Q_stage,
                    v_bottom_in, H_bottom_in, y_bottom_in,
                    volatile, is_inert, henry_H298, henry_ET,
                    F_scale, T_scale, H_scale,
                    has_cond, cond_T, has_reb, reb_spec_code, reb_temp,
                    co2_idx, amine_indices, target_lean_loading,
                    r_stage, 0,
                )
                inv_eps = 1.0 / eps_arr[src_j]
                col_idx = src_j * B + k
                base_off = s * B
                for r_loc in range(B):
                    d_val = (r_stage[r_loc] - R_base[base_off + r_loc]) * inv_eps
                    if abs(d_val) > 1.0e-15:
                        rows[nnz] = base_off + r_loc
                        cols[nnz] = col_idx
                        vals[nnz] = d_val
                        nnz += 1

            # Restore perturbed entries in-place
            for j in range(color, N, 3):
                idx = j * B + k
                x_pert[idx] = x_vec[idx]
                for i in range(C):
                    peq_p[j, i] = peq_base[j, i]
                hl_p[j] = hl_base[j]
                hv_p[j] = hv_base[j]

    return rows[:nnz], cols[:nnz], vals[:nnz]
