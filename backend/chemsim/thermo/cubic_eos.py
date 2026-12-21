"""Generalized two-parameter Cubic Equations of State property packages.

Provides a unified, thermodynamically consistent cubic EOS engine supporting:
- ``PengRobinsonPackage`` (PR, 1976/1978)
- ``PRPenelouxPackage`` (PR with Peneloux volume translation for dense/liquid CO2)
- ``PRSVPackage`` (Peng-Robinson-Stryjek-Vera, 1986, improved polar/CO2 vapor pressure)
- ``SRKPackage`` (Soave-Redlich-Kwong, 1972)
- ``RedlichKwongPackage`` (RK, 1949)

All models share the generalized cubic form:
    P = R*T / (v - b) - a(T) / ((v + delta1*b) * (v + delta2*b))

Enthalpies are referenced to pure ideal gases at ``T_REF = 298.15 K`` (matching
``KentEisenbergPackage`` and ``ElectrolyteNRTLPackage``) so sections using
different property packages connect cleanly across flowsheet boundaries.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from chemsim.core.components import ChemicalSystem, Component, get_component
from chemsim.core.units import P_REF, R_GAS, T_REF
from chemsim.thermo.base import FlashResult, PropertyPackage, SpeciationResult
from chemsim.thermo.pure_props import h_ig, pure_liquid_density

_SQRT2 = math.sqrt(2.0)

# Standard critical properties (Tc [K], Pc [Pa], omega [-]) used as fallback
# when a Component in the active datapack does not explicitly specify Tc/Pc/omega.
DEFAULT_CRITICAL_PROPS: dict[str, tuple[float, float, float]] = {
    "CO2": (304.1282, 7.3773e6, 0.22394),
    "H2O": (647.096, 22.064e6, 0.3443),
    "N2": (126.192, 3.3958e6, 0.0372),
    "O2": (154.581, 5.0430e6, 0.0222),
    "Ar": (150.687, 4.8630e6, -0.0022),
    "CH4": (190.564, 4.5992e6, 0.01142),
    "H2S": (373.10, 9.0000e6, 0.1005),
    "CO": (132.86, 3.4935e6, 0.0497),
    "H2": (33.145, 1.2964e6, -0.219),
    "He": (5.1953, 0.22746e6, -0.382),
    "C2H4": (282.35, 5.0418e6, 0.0866),
    "C2H6": (305.322, 4.8722e6, 0.0995),
    "C3H6": (364.211, 4.5550e6, 0.1408),
    "C3H8": (369.89, 4.2512e6, 0.1521),
    "nC4H10": (425.125, 3.7960e6, 0.2002),
    "SO2": (430.64, 7.8840e6, 0.2557),
    "NH3": (405.40, 11.333e6, 0.2560),
    "N2O": (309.52, 7.2450e6, 0.1613),
    "NO": (180.15, 6.4800e6, 0.582),
    "NO2": (431.35, 10.1325e6, 0.834),
    "HCl": (324.69, 8.3100e6, 0.1315),
    "COS": (378.77, 6.3700e6, 0.0978),
    "CH3OH": (512.64, 8.0970e6, 0.5656),
    "CH3SH": (469.95, 7.2300e6, 0.158),
    "C6H6": (562.05, 4.8950e6, 0.2103),
    "C7H8": (591.75, 4.1263e6, 0.2640),
    "C8H10": (616.20, 3.5110e6, 0.324),
    "MEA": (671.40, 8.0300e6, 0.796),
    "DEA": (736.50, 4.9500e6, 0.960),
    "MDEA": (677.80, 3.8800e6, 0.850),
    "PZ": (638.00, 5.5300e6, 0.415),
    "AMP": (620.00, 4.6500e6, 0.720),
    "K2CO3": (1400.0, 20.0e6, 0.40),
    "NaOH": (1500.0, 25.0e6, 0.40),
}

# Symmetric default binary interaction parameters k_ij for PR / PRSV / SRK / RK.
DEFAULT_PR_KIJ: dict[tuple[str, str], float] = {
    ("CO2", "H2O"): 0.19,
    ("CO2", "N2"): -0.017,
    ("CO2", "O2"): 0.11,
    ("CO2", "Ar"): 0.10,
    ("CO2", "CH4"): 0.092,
    ("CO2", "H2S"): 0.097,
    ("CO2", "CO"): 0.0,
    ("CO2", "H2"): -0.16,
    ("CO2", "C2H6"): 0.13,
    ("CO2", "C3H8"): 0.125,
    ("CO2", "nC4H10"): 0.133,
    ("CO2", "SO2"): 0.046,
    ("H2O", "N2"): 0.50,
    ("H2O", "O2"): 0.50,
    ("H2O", "Ar"): 0.50,
    ("H2O", "CH4"): 0.45,
    ("H2O", "H2S"): 0.15,
    ("H2O", "CO"): 0.45,
    ("H2O", "H2"): 0.50,
    ("CH4", "N2"): 0.031,
    ("N2", "O2"): -0.012,
    ("CH4", "H2S"): 0.083,
}

# Stryjek & Vera (1986) pure-component kappa_1 parameters for PRSV.
DEFAULT_PRSV_KAPPA1: dict[str, float] = {
    "CO2": 0.04285,
    "H2O": -0.06635,
    "N2": 0.01996,
    "O2": 0.01512,
    "Ar": 0.03000,
    "CH4": -0.00159,
    "H2S": 0.01000,
    "CO": 0.00740,
    "C2H4": 0.05569,
    "C2H6": 0.02669,
    "C3H8": 0.03136,
    "nC4H10": 0.03443,
    "SO2": 0.03600,
    "NH3": 0.00100,
    "CH3OH": -0.16816,
    "C6H6": 0.07019,
    "C7H8": 0.03849,
}

# Peneloux-style molar volume translation c_i [m^3/mol] for Peng-Robinson EOS
# (v_corr = v_PR - c_i). Positive c_i increases predicted liquid/dense density
# (e.g., liquid CO2 at 15 C / 60 bar shifts from ~796 to ~835 kg/m^3 matching NIST).
DEFAULT_PR_VOLUME_SHIFT: dict[str, float] = {
    "CO2": 2.60e-6,
    "H2O": 3.45e-6,
    "N2": -4.23e-6,
    "O2": -3.10e-6,
    "Ar": -3.20e-6,
    "CH4": -5.20e-6,
    "H2S": -1.20e-6,
    "C2H6": -3.70e-6,
    "C3H8": -3.10e-6,
    "nC4H10": -2.20e-6,
    "SO2": 1.10e-6,
    "NH3": 2.80e-6,
    "CH3OH": 4.80e-6,
}


def _solve_cubic_real_roots(c2: float, c1: float, c0: float, lower_bound: float) -> list[float]:
    """Solve Z^3 + c2*Z^2 + c1*Z + c0 = 0 analytically and return real roots > lower_bound."""
    p = c1 - (c2 * c2) / 3.0
    q = (2.0 * c2 * c2 * c2) / 27.0 - (c2 * c1) / 3.0 + c0
    disc = 0.25 * q * q + (p * p * p) / 27.0
    shift = c2 / 3.0

    roots: list[float] = []
    if disc > 1.0e-18:
        sqrt_d = math.sqrt(disc)
        u = math.copysign(abs(-0.5 * q + sqrt_d) ** (1.0 / 3.0), -0.5 * q + sqrt_d)
        v = math.copysign(abs(-0.5 * q - sqrt_d) ** (1.0 / 3.0), -0.5 * q - sqrt_d)
        roots.append(u + v - shift)
    elif disc < -1.0e-18:
        r = math.sqrt(max(0.0, -(p * p * p) / 27.0))
        cos_arg = max(-1.0, min(1.0, -0.5 * q / max(r, 1.0e-30)))
        phi = math.acos(cos_arg)
        m = 2.0 * math.sqrt(max(0.0, -p / 3.0))
        roots.append(m * math.cos(phi / 3.0) - shift)
        roots.append(m * math.cos((phi + 2.0 * math.pi) / 3.0) - shift)
        roots.append(m * math.cos((phi + 4.0 * math.pi) / 3.0) - shift)
    else:
        if abs(q) < 1.0e-18:
            roots.append(-shift)
        else:
            u = math.copysign(abs(-0.5 * q) ** (1.0 / 3.0), -0.5 * q)
            roots.append(2.0 * u - shift)
            roots.append(-u - shift)

    valid: list[float] = []
    for z in roots:
        for _ in range(3):
            f = ((z + c2) * z + c1) * z + c0
            df = (3.0 * z + 2.0 * c2) * z + c1
            if abs(df) > 1.0e-16:
                z -= f / df
        if math.isfinite(z) and z > lower_bound + 1.0e-12:
            valid.append(z)

    valid.sort()
    if not valid:
        valid.append(lower_bound + 1.0e-6)
    return valid


def _s_ig_molar(comp: Component, T: float, P: float) -> float:
    """Pure ideal-gas molar entropy [J/(mol*K)] relative to (T_REF, P_REF)."""
    T_s = max(50.0, float(T))
    P_s = max(1.0, float(P))
    a, b, c2, d = comp.cp_ig_coeffs
    int_cp_over_t = (
        a * math.log(T_s / T_REF)
        + b * (T_s - T_REF)
        + 0.5 * c2 * (T_s * T_s - T_REF * T_REF)
        + (d / 3.0) * (T_s**3 - T_REF**3)
    )
    return int_cp_over_t - R_GAS * math.log(P_s / P_REF)


def _solve_rachford_rice(z: np.ndarray, k: np.ndarray) -> float:
    """Solve sum_i z_i * (K_i - 1) / (1 + V * (K_i - 1)) = 0 for V in (0, 1)."""
    km1 = k - 1.0
    g0 = float(np.sum(z * km1))
    if g0 <= 0.0:
        return 0.0
    g1 = float(np.sum(z * km1 / np.maximum(k, 1.0e-30)))
    if g1 >= 0.0:
        return 1.0

    k_max = float(np.max(k))
    k_min = float(np.min(k))
    v_lo = max(0.0, 1.0 / (1.0 - k_max) + 1.0e-12) if k_max > 1.0 else 0.0
    v_hi = min(1.0, 1.0 / (1.0 - k_min) - 1.0e-12) if k_min < 1.0 else 1.0
    v = 0.5 * (v_lo + v_hi)

    for _ in range(50):
        denom = 1.0 + v * km1
        f = float(np.sum(z * km1 / denom))
        if abs(f) < 1.0e-13:
            break
        if f > 0.0:
            v_lo = v
        else:
            v_hi = v
        df = -float(np.sum(z * km1 * km1 / (denom * denom)))
        if abs(df) > 1.0e-30:
            v_new = v - f / df
        else:
            v_new = 0.5 * (v_lo + v_hi)
        if v_new <= v_lo or v_new >= v_hi:
            v_new = 0.5 * (v_lo + v_hi)
        if abs(v_new - v) < 1.0e-13:
            v = v_new
            break
        v = v_new
    return float(max(0.0, min(1.0, v)))


class CubicEOSPackage(PropertyPackage):
    """Generalized two-parameter Cubic EOS PropertyPackage base class.

    Subclasses define ``package_name``, ``delta1``, ``delta2``, ``omega_a``,
    ``omega_b``, optional ``use_volume_translation``, and ``_pure_a_and_da``.
    """

    package_name: str = "cubic_eos"
    delta1: float = 1.0 + _SQRT2
    delta2: float = 1.0 - _SQRT2
    omega_a: float = 0.4572355289213822
    omega_b: float = 0.07779607390388846
    use_volume_translation: bool = False

    def __init__(
        self,
        system: ChemicalSystem,
        kij_overrides: dict[tuple[str, str], float] | None = None,
        volume_shift_overrides: dict[str, float] | None = None,
    ) -> None:
        super().__init__(system)
        self._comp_objs: list[Component] = [get_component(c) for c in system.components]
        self._comp_idx: dict[str, int] = {c: i for i, c in enumerate(system.components)}
        n = len(self._comp_objs)

        tc = np.zeros(n, dtype=float)
        pc = np.zeros(n, dtype=float)
        omega = np.zeros(n, dtype=float)
        mw = np.zeros(n, dtype=float)
        c_shift = np.zeros(n, dtype=float)

        for i, comp in enumerate(self._comp_objs):
            mw[i] = float(comp.mw)
            c_tc, c_pc, c_w = self._resolve_critical_props(comp)
            tc[i] = c_tc
            pc[i] = c_pc
            omega[i] = c_w
            if self.use_volume_translation:
                if volume_shift_overrides and comp.name in volume_shift_overrides:
                    c_shift[i] = float(volume_shift_overrides[comp.name])
                else:
                    c_shift[i] = float(DEFAULT_PR_VOLUME_SHIFT.get(comp.name, 0.0))

        self._Tc = tc
        self._Pc = pc
        self._omega = omega
        self._mw = mw
        self._c_shift = c_shift
        self._ac = self.omega_a * (R_GAS * R_GAS) * (tc * tc) / pc
        self._b = self.omega_b * R_GAS * tc / pc
        self._delta_sum = self.delta1 + self.delta2
        self._delta_prod = self.delta1 * self.delta2
        self._delta_diff = self.delta1 - self.delta2

        # Build symmetric k_ij matrix
        kij = np.zeros((n, n), dtype=float)
        overrides: dict[tuple[str, str], float] = {}
        for (c1, c2), val in DEFAULT_PR_KIJ.items():
            overrides[(min(c1, c2), max(c1, c2))] = float(val)
        if kij_overrides:
            for (c1, c2), val in kij_overrides.items():
                overrides[(min(c1, c2), max(c1, c2))] = float(val)
        for i in range(n):
            for j in range(i + 1, n):
                key = (
                    min(system.components[i], system.components[j]),
                    max(system.components[i], system.components[j]),
                )
                val = overrides.get(key, 0.0)
                kij[i, j] = val
                kij[j, i] = val
        self._kij = kij
        self._one_minus_kij = 1.0 - kij

    @staticmethod
    def _resolve_critical_props(comp: Component) -> tuple[float, float, float]:
        """Resolve (Tc [K], Pc [Pa], omega [-]) from Component, defaults, or safe fallback."""
        if comp.Tc is not None and comp.Pc is not None and comp.omega is not None:
            return (float(comp.Tc), float(comp.Pc), float(comp.omega))
        if comp.name in DEFAULT_CRITICAL_PROPS:
            tc_d, pc_d, w_d = DEFAULT_CRITICAL_PROPS[comp.name]
            return (
                float(comp.Tc) if comp.Tc is not None else tc_d,
                float(comp.Pc) if comp.Pc is not None else pc_d,
                float(comp.omega) if comp.omega is not None else w_d,
            )
        mw_g = max(2.0, comp.mw * 1.0e3)
        tc_est = max(250.0, min(900.0, 420.0 + 3.0 * mw_g))
        pc_est = max(1.5e6, min(10.0e6, 7.5e6 / max(1.0, (mw_g / 50.0) ** 0.45)))
        w_est = max(0.05, min(0.95, 0.15 + 0.005 * mw_g))
        return (
            float(comp.Tc) if comp.Tc is not None else tc_est,
            float(comp.Pc) if comp.Pc is not None else pc_est,
            float(comp.omega) if comp.omega is not None else w_est,
        )

    def _pure_a_and_da(self, T: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute pure-component a_i(T) and da_i/dT for active component indices."""
        raise NotImplementedError

    def _cubic_coeffs(self, A: float, B: float) -> tuple[float, float, float]:
        """Return (c2, c1, c0) for Z^3 + c2*Z^2 + c1*Z + c0 = 0."""
        ds = self._delta_sum
        dp = self._delta_prod
        c2 = (ds - 1.0) * B - 1.0
        c1 = A + (dp - ds) * B * B - ds * B
        c0 = -(A * B + dp * (B * B + B * B * B))
        return c2, c1, c0

    def _phase_props(
        self,
        T: float,
        P: float,
        x: np.ndarray,
        idx: np.ndarray,
        phase: str = "auto",
    ) -> tuple[float, np.ndarray, float, float, float]:
        """Compute (Z, ln_phi, h_dep [J/mol], s_dep [J/(mol*K)], v_molar [m^3/mol])."""
        T_s = max(50.0, float(T))
        P_s = max(100.0, float(P))
        RT = R_GAS * T_s

        a_i, da_i = self._pure_a_and_da(T_s, idx)
        b_i = self._b[idx]
        omk = self._one_minus_kij[np.ix_(idx, idx)]

        sqrt_a = np.sqrt(np.maximum(a_i, 1.0e-30))
        a_ij = np.outer(sqrt_a, sqrt_a) * omk
        ratio_da = da_i / np.maximum(sqrt_a, 1.0e-30)
        da_ij = 0.5 * (np.outer(ratio_da, sqrt_a) + np.outer(sqrt_a, ratio_da)) * omk

        a_mix = float(x @ a_ij @ x)
        da_mix = float(x @ da_ij @ x)
        b_mix = float(np.dot(x, b_i))

        A = a_mix * P_s / (RT * RT)
        B = b_mix * P_s / RT
        c2, c1, c0 = self._cubic_coeffs(A, B)
        roots = _solve_cubic_real_roots(c2, c1, c0, lower_bound=B)

        c_mix = float(np.dot(x, self._c_shift[idx])) if self.use_volume_translation else 0.0
        c_vec = self._c_shift[idx] if self.use_volume_translation else None
        d1 = self.delta1
        d2 = self.delta2
        dd = self._delta_diff

        def _eval_at_z(Z_eos: float) -> tuple[float, np.ndarray, float, float, float]:
            z_minus_b = max(Z_eos - B, 1.0e-15)
            num = Z_eos + d1 * B
            den = max(Z_eos + d2 * B, 1.0e-15)
            log_term = math.log(max(num / den, 1.0e-30))

            s_a = a_ij @ x
            if a_mix > 1.0e-30 and B > 1.0e-15:
                coeff = A / (dd * B)
                ln_phi = (
                    (b_i / b_mix) * (Z_eos - 1.0)
                    - math.log(z_minus_b)
                    - coeff * (2.0 * s_a / a_mix - b_i / b_mix) * log_term
                )
            else:
                ln_phi = np.zeros_like(x)

            if b_mix > 1.0e-15:
                h_dep = RT * (Z_eos - 1.0) + ((T_s * da_mix - a_mix) / (dd * b_mix)) * log_term
                s_dep = R_GAS * math.log(z_minus_b) + (da_mix / (dd * b_mix)) * log_term
            else:
                h_dep = 0.0
                s_dep = 0.0

            v_eos = Z_eos * RT / P_s
            if self.use_volume_translation and c_vec is not None:
                v_mol = max(1.0e-7, v_eos - c_mix)
                Z_out = P_s * v_mol / RT
                h_dep = h_dep - P_s * c_mix
                ln_phi = ln_phi - (P_s / RT) * c_vec
            else:
                v_mol = v_eos
                Z_out = Z_eos
            return float(Z_out), ln_phi, float(h_dep), float(s_dep), float(v_mol)

        if len(roots) == 1:
            return _eval_at_z(roots[0])
        if phase == "vapor":
            return _eval_at_z(roots[-1])
        if phase == "liquid":
            return _eval_at_z(roots[0])

        res_l = _eval_at_z(roots[0])
        res_v = _eval_at_z(roots[-1])
        g_l = float(np.dot(x, res_l[1]))
        g_v = float(np.dot(x, res_v[1]))
        return res_l if g_l < g_v else res_v

    def _is_liquid_like_single_phase(
        self, T: float, P: float, z: np.ndarray, idx: np.ndarray, Z: float
    ) -> bool:
        """Classify a single-phase state as liquid (True) vs vapor/supercritical (False)."""
        T_pc = float(np.dot(z, self._Tc[idx]))
        P_pc = float(np.dot(z, self._Pc[idx]))
        if T >= T_pc:
            return False
        a_i, _ = self._pure_a_and_da(T, idx)
        b_i = self._b[idx]
        sqrt_a = np.sqrt(np.maximum(a_i, 1.0e-30))
        a_ij = np.outer(sqrt_a, sqrt_a) * self._one_minus_kij[np.ix_(idx, idx)]
        a_mix = float(z @ a_ij @ z)
        b_mix = float(np.dot(z, b_i))
        RT = R_GAS * max(50.0, T)
        A = a_mix * P / (RT * RT)
        B = b_mix * P / RT
        c2, c1, c0 = self._cubic_coeffs(A, B)
        roots = _solve_cubic_real_roots(c2, c1, c0, B)
        if len(roots) >= 2:
            _, ln_phi_l, _, _, _ = self._phase_props(T, P, z, idx, phase="liquid")
            _, ln_phi_v, _, _, _ = self._phase_props(T, P, z, idx, phase="vapor")
            return float(np.dot(z, ln_phi_l)) < float(np.dot(z, ln_phi_v)) - 1.0e-9
        return bool(P >= P_pc or Z < 0.35)

    def _michelsen_tpd_check(
        self,
        T: float,
        P: float,
        z: np.ndarray,
        idx: np.ndarray,
        ln_phi_z: np.ndarray,
        k_wilson: np.ndarray,
    ) -> tuple[bool, np.ndarray]:
        """Run lightweight Michelsen tangent-plane-distance stability test."""
        ln_f_z = np.log(np.maximum(z, 1.0e-30)) + ln_phi_z
        best_tpd = 0.0
        best_k = k_wilson.copy()

        trials = [
            ("vapor", np.maximum(z * k_wilson, 1.0e-30)),
            ("liquid", np.maximum(z / np.maximum(k_wilson, 1.0e-30), 1.0e-30)),
        ]
        for trial_phase, w_init in trials:
            W = w_init.copy()
            for _ in range(35):
                s_w = float(np.sum(W))
                if s_w <= 1.0e-30 or not math.isfinite(s_w):
                    break
                x_tr = W / s_w
                _, ln_phi_tr, _, _, _ = self._phase_props(T, P, x_tr, idx, phase=trial_phase)
                ln_W_new = np.clip(ln_f_z - ln_phi_tr, -50.0, 50.0)
                W_new = np.exp(ln_W_new)
                if float(np.max(np.abs(W_new - W) / np.maximum(W, 1.0e-12))) < 1.0e-7:
                    W = W_new
                    break
                W = W_new

            s_w = float(np.sum(W))
            if s_w > 1.0 + 1.0e-5:
                x_tr = W / s_w
                if float(np.sum(np.abs(x_tr - z))) > 1.0e-5:
                    tpd = 1.0 - s_w
                    if tpd < best_tpd:
                        best_tpd = tpd
                        if trial_phase == "vapor":
                            best_k = np.clip(x_tr / np.maximum(z, 1.0e-30), 1.0e-12, 1.0e12)
                        else:
                            best_k = np.clip(z / np.maximum(x_tr, 1.0e-30), 1.0e-12, 1.0e12)

        return (best_tpd < -1.0e-5), best_k

    def _molar_ig_enthalpy(self, T: float, x: np.ndarray, idx: np.ndarray) -> float:
        return float(
            sum(float(x[k]) * h_ig(self._comp_objs[int(idx[k])], T) for k in range(len(idx)))
        )

    def _molar_ig_entropy(self, T: float, P: float, x: np.ndarray, idx: np.ndarray) -> float:
        s_val = 0.0
        for k in range(len(idx)):
            xk = float(x[k])
            if xk > 1.0e-30:
                s_val += xk * (
                    _s_ig_molar(self._comp_objs[int(idx[k])], T, P) - R_GAS * math.log(xk)
                )
        return float(s_val)

    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        """Non-electrolyte speciation placeholder for cubic EOS (reports liquid density)."""
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return SpeciationResult(
                T=float(T),
                liquid_volume_L=0.0,
                liquid_density=1000.0,
                pH=7.0,
                ionic_strength=0.0,
                co2_loading=None,
                h2s_loading=None,
            )

        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array(
            [float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float
        )
        x = n_arr / float(np.sum(n_arr))
        mw_mix = float(np.dot(x, self._mw[idx]))

        _, _, _, _, v_l = self._phase_props(T, max(P_REF, 1.0e5), x, idx, phase="liquid")
        rho = mw_mix / max(v_l, 1.0e-9)
        if rho < 100.0:
            mass = float(np.sum(n_arr * self._mw[idx]))
            vol = sum(
                float(n_arr[k])
                * self._mw[int(idx[k])]
                / max(pure_liquid_density(self._comp_objs[int(idx[k])], T), 100.0)
                for k in range(len(idx))
            )
            rho = mass / max(vol, 1.0e-12)
        mass_kg = float(np.sum(n_arr * self._mw[idx]))
        vol_L = (mass_kg / max(rho, 1.0)) * 1000.0
        return SpeciationResult(
            T=float(T),
            liquid_volume_L=float(vol_L),
            liquid_density=float(rho),
            pH=7.0,
            ionic_strength=0.0,
            co2_loading=None,
            h2s_loading=None,
        )

    def equilibrium_partial_pressures(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        """Return approximate equilibrium partial pressures P_eq_i = x_i * phi_i^L * P_ref."""
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return {c: 0.0 for c in self.system.components}
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array(
            [float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float
        )
        x = n_arr / float(np.sum(n_arr))
        _, ln_phi_l, _, _, _ = self._phase_props(T, P_REF, x, idx, phase="liquid")
        out = {c: 0.0 for c in self.system.components}
        for k, ci in enumerate(idx):
            out[self.system.components[int(ci)]] = float(
                x[k] * math.exp(min(ln_phi_l[k], 40.0)) * P_REF
            )
        return out

    def liquid_enthalpy(
        self,
        T: float,
        n_liq: dict[str, float],
        spec: SpeciationResult | None = None,
        P: float = P_REF,
    ) -> float:
        """Total liquid enthalpy [W] at (T, P) relative to ideal gas at 298.15 K."""
        l_tot = sum(max(0.0, float(n_liq.get(c, 0.0))) for c in self.system.components)
        if l_tot <= 1.0e-18:
            return 0.0
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_liq.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array(
            [float(n_liq.get(self.system.components[i], 0.0)) for i in idx], dtype=float
        )
        x = n_arr / l_tot
        _, _, h_dep, _, _ = self._phase_props(T, P, x, idx, phase="liquid")
        h_ig_mix = self._molar_ig_enthalpy(T, x, idx)
        return float(l_tot * (h_ig_mix + h_dep))

    def vapor_enthalpy(self, T: float, n_vap: dict[str, float], P: float = P_REF) -> float:
        """Total vapor enthalpy [W] at (T, P) relative to ideal gas at 298.15 K."""
        v_tot = sum(max(0.0, float(n_vap.get(c, 0.0))) for c in self.system.components)
        if v_tot <= 1.0e-18:
            return 0.0
        idx = np.array(
            [i for i, c in enumerate(self.system.components) if float(n_vap.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        n_arr = np.array(
            [float(n_vap.get(self.system.components[i], 0.0)) for i in idx], dtype=float
        )
        y = n_arr / v_tot
        _, _, h_dep, _, _ = self._phase_props(T, P, y, idx, phase="vapor")
        h_ig_mix = self._molar_ig_enthalpy(T, y, idx)
        return float(v_tot * (h_ig_mix + h_dep))

    def flash_TP(self, T: float, P: float, n_tot: dict[str, float]) -> FlashResult:
        """Isothermal-isobaric VLE flash using the cubic EOS."""
        T_s = max(100.0, min(1500.0, float(T)))
        P_s = max(100.0, float(P))
        comps = self.system.components

        active_idx = np.array(
            [i for i, c in enumerate(comps) if float(n_tot.get(c, 0.0)) > 1.0e-18],
            dtype=int,
        )
        if len(active_idx) == 0:
            zero = {c: 0.0 for c in comps}
            return FlashResult(
                T=T_s,
                P=P_s,
                vapor_fraction=0.0,
                vapor_flows=dict(zero),
                liquid_flows=dict(zero),
                enthalpy=0.0,
                liquid_enthalpy=0.0,
                vapor_enthalpy=0.0,
                speciation=SpeciationResult(
                    T=T_s,
                    liquid_volume_L=0.0,
                    liquid_density=1000.0,
                    pH=7.0,
                    ionic_strength=0.0,
                    co2_loading=None,
                    h2s_loading=None,
                ),
                k_values={c: 1.0 for c in comps},
                converged=True,
                iterations=0,
                compressibility_factor=1.0,
                gas_density=0.0,
            )

        n_act = np.array([float(n_tot.get(comps[i], 0.0)) for i in active_idx], dtype=float)
        F_tot = float(np.sum(n_act))
        z = n_act / F_tot
        mw_act = self._mw[active_idx]

        # Single-component fast & exact path
        if len(active_idx) == 1:
            Z_sel, _, h_dep, _, v_mol = self._phase_props(T_s, P_s, z, active_idx, phase="auto")
            is_liq = self._is_liquid_like_single_phase(T_s, P_s, z, active_idx, Z_sel)
            if is_liq:
                Z_sel, _, h_dep, _, v_mol = self._phase_props(
                    T_s, P_s, z, active_idx, phase="liquid"
                )
            else:
                Z_sel, _, h_dep, _, v_mol = self._phase_props(
                    T_s, P_s, z, active_idx, phase="vapor"
                )

            h_tot = F_tot * (self._molar_ig_enthalpy(T_s, z, active_idx) + h_dep)
            rho = float(mw_act[0]) / max(v_mol, 1.0e-12)
            vap_flows = {c: 0.0 for c in comps}
            liq_flows = {c: 0.0 for c in comps}
            cname = comps[int(active_idx[0])]
            if is_liq:
                liq_flows[cname] = F_tot
                v_frac = 0.0
                h_l, h_v = h_tot, 0.0
                liq_vol_L = (F_tot * float(mw_act[0]) / max(rho, 1.0)) * 1000.0
                liq_rho, gas_rho = rho, 0.0
            else:
                vap_flows[cname] = F_tot
                v_frac = 1.0
                h_l, h_v = 0.0, h_tot
                liq_vol_L = 0.0
                liq_rho, gas_rho = 1000.0, rho
            return FlashResult(
                T=T_s,
                P=P_s,
                vapor_fraction=v_frac,
                vapor_flows=vap_flows,
                liquid_flows=liq_flows,
                enthalpy=float(h_tot),
                liquid_enthalpy=float(h_l),
                vapor_enthalpy=float(h_v),
                speciation=SpeciationResult(
                    T=T_s,
                    liquid_volume_L=float(liq_vol_L),
                    liquid_density=float(liq_rho),
                    pH=7.0,
                    ionic_strength=0.0,
                    co2_loading=None,
                    h2s_loading=None,
                ),
                k_values={c: 1.0 for c in comps},
                converged=True,
                iterations=1,
                compressibility_factor=float(Z_sel),
                gas_density=float(gas_rho),
            )

        # Multi-component flash: Wilson initialization
        tc_act = self._Tc[active_idx]
        pc_act = self._Pc[active_idx]
        w_act = self._omega[active_idx]
        wilson_exp = np.clip(5.373 * (1.0 + w_act) * (1.0 - tc_act / T_s), -40.0, 40.0)
        k_vals = np.clip((pc_act / P_s) * np.exp(wilson_exp), 1.0e-12, 1.0e12)

        v_frac = _solve_rachford_rice(z, k_vals)
        run_two_phase = 1.0e-12 < v_frac < 1.0 - 1.0e-12

        if not run_two_phase:
            _, ln_phi_z, _, _, _ = self._phase_props(T_s, P_s, z, active_idx, phase="auto")
            unstable, k_tpd = self._michelsen_tpd_check(T_s, P_s, z, active_idx, ln_phi_z, k_vals)
            if unstable:
                k_vals = k_tpd
                v_frac = _solve_rachford_rice(z, k_vals)
                if v_frac <= 1.0e-12 or v_frac >= 1.0 - 1.0e-12:
                    v_frac = 0.5
                run_two_phase = True

        converged = True
        iters = 0
        is_two_phase = False
        x_eq = z.copy()
        y_eq = z.copy()

        if run_two_phase:
            max_ss = 120
            converged = False
            for it in range(1, max_ss + 1):
                iters = it
                v_frac = _solve_rachford_rice(z, k_vals)
                if v_frac <= 1.0e-12 or v_frac >= 1.0 - 1.0e-12:
                    is_two_phase = False
                    converged = True
                    break

                denom = 1.0 + v_frac * (k_vals - 1.0)
                x_eq = np.maximum(z / denom, 1.0e-30)
                x_eq /= float(np.sum(x_eq))
                y_eq = np.maximum(k_vals * x_eq, 1.0e-30)
                y_eq /= float(np.sum(y_eq))

                if float(np.sum(np.abs(x_eq - y_eq))) < 1.0e-7:
                    is_two_phase = False
                    converged = True
                    break

                _, ln_phi_l, _, _, _ = self._phase_props(
                    T_s, P_s, x_eq, active_idx, phase="liquid"
                )
                _, ln_phi_v, _, _, _ = self._phase_props(
                    T_s, P_s, y_eq, active_idx, phase="vapor"
                )
                ln_k_new = np.clip(ln_phi_l - ln_phi_v, -35.0, 35.0)
                k_new = np.exp(ln_k_new)

                err = float(np.max(np.abs(ln_k_new - np.log(np.maximum(k_vals, 1.0e-30)))))
                k_vals = k_new
                if err < 1.0e-8:
                    is_two_phase = True
                    converged = True
                    break
            else:
                v_frac = _solve_rachford_rice(z, k_vals)
                is_two_phase = (
                    1.0e-12 < v_frac < 1.0 - 1.0e-12
                    and float(np.sum(np.abs(x_eq - y_eq))) > 1.0e-5
                )

        vap_flows = {c: 0.0 for c in comps}
        liq_flows = {c: 0.0 for c in comps}
        k_map = {c: 1.0 for c in comps}
        for k_i, ci in enumerate(active_idx):
            k_map[comps[int(ci)]] = float(k_vals[k_i])

        if is_two_phase:
            V_tot = F_tot * v_frac
            L_tot = F_tot * (1.0 - v_frac)
            for k_i, ci in enumerate(active_idx):
                cname = comps[int(ci)]
                vap_flows[cname] = float(V_tot * y_eq[k_i])
                liq_flows[cname] = float(L_tot * x_eq[k_i])

            Z_v, _, h_dep_v, _, v_mol_v = self._phase_props(
                T_s, P_s, y_eq, active_idx, phase="vapor"
            )
            _, _, h_dep_l, _, v_mol_l = self._phase_props(
                T_s, P_s, x_eq, active_idx, phase="liquid"
            )
            h_v = V_tot * (self._molar_ig_enthalpy(T_s, y_eq, active_idx) + h_dep_v)
            h_l = L_tot * (self._molar_ig_enthalpy(T_s, x_eq, active_idx) + h_dep_l)
            h_tot = h_v + h_l

            mw_v = float(np.dot(y_eq, mw_act))
            mw_l = float(np.dot(x_eq, mw_act))
            rho_v = mw_v / max(v_mol_v, 1.0e-12)
            rho_l = mw_l / max(v_mol_l, 1.0e-12)
            liq_vol_L = (L_tot * mw_l / max(rho_l, 1.0)) * 1000.0

            return FlashResult(
                T=T_s,
                P=P_s,
                vapor_fraction=float(v_frac),
                vapor_flows=vap_flows,
                liquid_flows=liq_flows,
                enthalpy=float(h_tot),
                liquid_enthalpy=float(h_l),
                vapor_enthalpy=float(h_v),
                speciation=SpeciationResult(
                    T=T_s,
                    liquid_volume_L=float(liq_vol_L),
                    liquid_density=float(rho_l),
                    pH=7.0,
                    ionic_strength=0.0,
                    co2_loading=None,
                    h2s_loading=None,
                ),
                k_values=k_map,
                converged=converged,
                iterations=iters,
                compressibility_factor=float(Z_v),
                gas_density=float(rho_v),
            )

        # Single-phase state
        Z_sel, _, h_dep, _, v_mol = self._phase_props(T_s, P_s, z, active_idx, phase="auto")
        is_liq = self._is_liquid_like_single_phase(T_s, P_s, z, active_idx, Z_sel)
        if is_liq:
            Z_sel, _, h_dep, _, v_mol = self._phase_props(T_s, P_s, z, active_idx, phase="liquid")
        else:
            Z_sel, _, h_dep, _, v_mol = self._phase_props(T_s, P_s, z, active_idx, phase="vapor")

        h_tot = F_tot * (self._molar_ig_enthalpy(T_s, z, active_idx) + h_dep)
        mw_mix = float(np.dot(z, mw_act))
        rho = mw_mix / max(v_mol, 1.0e-12)

        if is_liq:
            for k_i, ci in enumerate(active_idx):
                liq_flows[comps[int(ci)]] = float(n_act[k_i])
            v_frac = 0.0
            h_l, h_v = h_tot, 0.0
            liq_vol_L = (F_tot * mw_mix / max(rho, 1.0)) * 1000.0
            liq_rho, gas_rho = rho, 0.0
        else:
            for k_i, ci in enumerate(active_idx):
                vap_flows[comps[int(ci)]] = float(n_act[k_i])
            v_frac = 1.0
            h_l, h_v = 0.0, h_tot
            liq_vol_L = 0.0
            liq_rho, gas_rho = 1000.0, rho

        return FlashResult(
            T=T_s,
            P=P_s,
            vapor_fraction=float(v_frac),
            vapor_flows=vap_flows,
            liquid_flows=liq_flows,
            enthalpy=float(h_tot),
            liquid_enthalpy=float(h_l),
            vapor_enthalpy=float(h_v),
            speciation=SpeciationResult(
                T=T_s,
                liquid_volume_L=float(liq_vol_L),
                liquid_density=float(liq_rho),
                pH=7.0,
                ionic_strength=0.0,
                co2_loading=None,
                h2s_loading=None,
            ),
            k_values=k_map,
            converged=converged,
            iterations=iters,
            compressibility_factor=float(Z_sel),
            gas_density=float(gas_rho),
        )

    def total_entropy(self, T: float, P: float, n_tot: dict[str, float]) -> float:
        """Compute total stream entropy [W/K] at (T, P) relative to (T_REF, P_REF) IG."""
        fl = self.flash_TP(T, P, n_tot)
        return self._entropy_from_flash(fl)

    def _entropy_from_flash(self, fl: FlashResult) -> float:
        comps = self.system.components
        S_tot = 0.0
        for phase, flows in (("vapor", fl.vapor_flows), ("liquid", fl.liquid_flows)):
            idx = np.array(
                [i for i, c in enumerate(comps) if float(flows.get(c, 0.0)) > 1.0e-18],
                dtype=int,
            )
            if len(idx) == 0:
                continue
            n_arr = np.array([float(flows.get(comps[i], 0.0)) for i in idx], dtype=float)
            tot = float(np.sum(n_arr))
            x = n_arr / tot
            _, _, _, s_dep, _ = self._phase_props(fl.T, fl.P, x, idx, phase=phase)
            s_ig = self._molar_ig_entropy(fl.T, fl.P, x, idx)
            S_tot += tot * (s_ig + s_dep)
        return float(S_tot)

    def _blend_saturated_two_phase(
        self,
        T_sat: float,
        P: float,
        n_tot: dict[str, float],
        fl_l: FlashResult,
        fl_v: FlashResult,
        v_frac: float,
    ) -> FlashResult:
        """Construct an exact saturated two-phase FlashResult for a pure component."""
        comps = self.system.components
        vap_flows = {c: float(v_frac * max(0.0, float(n_tot.get(c, 0.0)))) for c in comps}
        liq_flows = {
            c: float((1.0 - v_frac) * max(0.0, float(n_tot.get(c, 0.0)))) for c in comps
        }
        h_v = float(v_frac * fl_v.enthalpy)
        h_l = float((1.0 - v_frac) * fl_l.enthalpy)
        liq_vol_L = float((1.0 - v_frac) * fl_l.speciation.liquid_volume_L)
        return FlashResult(
            T=float(T_sat),
            P=float(P),
            vapor_fraction=float(v_frac),
            vapor_flows=vap_flows,
            liquid_flows=liq_flows,
            enthalpy=float(h_v + h_l),
            liquid_enthalpy=h_l,
            vapor_enthalpy=h_v,
            speciation=SpeciationResult(
                T=float(T_sat),
                liquid_volume_L=liq_vol_L,
                liquid_density=float(fl_l.speciation.liquid_density),
                pH=7.0,
                ionic_strength=0.0,
                co2_loading=None,
                h2s_loading=None,
            ),
            k_values={c: 1.0 for c in comps},
            converged=True,
            iterations=1,
            compressibility_factor=fl_v.compressibility_factor,
            gas_density=fl_v.gas_density,
        )

    def flash_PH(
        self,
        P: float,
        H_target: float,
        n_tot: dict[str, float],
        T_guess: float | None = None,
    ) -> FlashResult:
        """Isobaric-isenthalpic flash (supports Joule-Thomson throttling & phase change)."""
        F_tot = sum(max(0.0, float(n_tot.get(c, 0.0))) for c in self.system.components)
        if F_tot <= 1.0e-18:
            return self.flash_TP(T_guess or T_REF, P, n_tot)

        T0 = max(180.0, min(1000.0, float(T_guess))) if T_guess is not None else 313.15
        T_min, T_max = 150.0, 1400.0

        def residual(T_val: float) -> float:
            return self.flash_TP(T_val, P, n_tot).enthalpy - H_target

        f0 = residual(T0)
        if abs(f0) <= max(1.0e-6, 1.0e-9 * abs(H_target)):
            return self.flash_TP(T0, P, n_tot)

        step = 15.0
        if f0 > 0.0:
            t_hi, f_hi = T0, f0
            t_lo = max(T_min, T0 - step)
            f_lo = residual(t_lo)
            while f_lo > 0.0 and t_lo > T_min:
                t_hi, f_hi = t_lo, f_lo
                step *= 2.0
                t_lo = max(T_min, t_lo - step)
                f_lo = residual(t_lo)
        else:
            t_lo, f_lo = T0, f0
            t_hi = min(T_max, T0 + step)
            f_hi = residual(t_hi)
            while f_hi < 0.0 and t_hi < T_max:
                t_lo, f_lo = t_hi, f_hi
                step *= 2.0
                t_hi = min(T_max, t_hi + step)
                f_hi = residual(t_hi)

        if f_lo * f_hi <= 0.0:
            T_sol = float(brentq(residual, t_lo, t_hi, xtol=1.0e-6, rtol=1.0e-8, maxiter=80))
            res = self.flash_TP(T_sol, P, n_tot)
            if abs(res.enthalpy - H_target) > max(1.0e-3, 1.0e-5 * abs(H_target)):
                fl_l = self.flash_TP(max(T_min, T_sol - 1.0e-3), P, n_tot)
                fl_v = self.flash_TP(min(T_max, T_sol + 1.0e-3), P, n_tot)
                if (
                    fl_l.vapor_fraction < 0.01
                    and fl_v.vapor_fraction > 0.99
                    and fl_l.enthalpy <= H_target <= fl_v.enthalpy
                    and (fl_v.enthalpy - fl_l.enthalpy) > 1.0e-9
                ):
                    v_blend = max(
                        0.0, min(1.0, float((H_target - fl_l.enthalpy) / (fl_v.enthalpy - fl_l.enthalpy)))
                    )
                    return self._blend_saturated_two_phase(T_sol, P, n_tot, fl_l, fl_v, v_blend)
            return res

        T_sol = t_lo if abs(f_lo) < abs(f_hi) else t_hi
        res = self.flash_TP(T_sol, P, n_tot)
        res.converged = False
        return res

    def flash_PS(
        self,
        P: float,
        S_target: float,
        n_tot: dict[str, float],
        T_guess: float | None = None,
    ) -> FlashResult:
        """Isobaric-isentropic flash for real-gas compressors and expanders."""
        F_tot = sum(max(0.0, float(n_tot.get(c, 0.0))) for c in self.system.components)
        if F_tot <= 1.0e-18:
            return self.flash_TP(T_guess or T_REF, P, n_tot)

        T0 = max(180.0, min(1000.0, float(T_guess))) if T_guess is not None else 350.0
        T_min, T_max = 150.0, 1400.0

        def residual(T_val: float) -> float:
            return self.total_entropy(T_val, P, n_tot) - S_target

        f0 = residual(T0)
        if abs(f0) <= max(1.0e-8, 1.0e-9 * abs(S_target)):
            return self.flash_TP(T0, P, n_tot)

        step = 20.0
        if f0 > 0.0:
            t_hi, f_hi = T0, f0
            t_lo = max(T_min, T0 - step)
            f_lo = residual(t_lo)
            while f_lo > 0.0 and t_lo > T_min:
                t_hi, f_hi = t_lo, f_lo
                step *= 2.0
                t_lo = max(T_min, t_lo - step)
                f_lo = residual(t_lo)
        else:
            t_lo, f_lo = T0, f0
            t_hi = min(T_max, T0 + step)
            f_hi = residual(t_hi)
            while f_hi < 0.0 and t_hi < T_max:
                t_lo, f_lo = t_hi, f_hi
                step *= 2.0
                t_hi = min(T_max, t_hi + step)
                f_hi = residual(t_hi)

        if f_lo * f_hi <= 0.0:
            T_sol = float(brentq(residual, t_lo, t_hi, xtol=1.0e-6, rtol=1.0e-8, maxiter=80))
            res = self.flash_TP(T_sol, P, n_tot)
            s_res = self._entropy_from_flash(res)
            if abs(s_res - S_target) > max(1.0e-5, 1.0e-5 * abs(S_target)):
                fl_l = self.flash_TP(max(T_min, T_sol - 1.0e-3), P, n_tot)
                fl_v = self.flash_TP(min(T_max, T_sol + 1.0e-3), P, n_tot)
                s_l = self._entropy_from_flash(fl_l)
                s_v = self._entropy_from_flash(fl_v)
                if (
                    fl_l.vapor_fraction < 0.01
                    and fl_v.vapor_fraction > 0.99
                    and s_l <= S_target <= s_v
                    and (s_v - s_l) > 1.0e-9
                ):
                    v_blend = max(0.0, min(1.0, float((S_target - s_l) / (s_v - s_l))))
                    return self._blend_saturated_two_phase(T_sol, P, n_tot, fl_l, fl_v, v_blend)
            return res

        T_sol = t_lo if abs(f_lo) < abs(f_hi) else t_hi
        res = self.flash_TP(T_sol, P, n_tot)
        res.converged = False
        return res


def _pr_kappa(omega: float) -> float:
    """Robinson & Peng (1978) acentric factor correlation for PR kappa."""
    if omega > 0.491:
        return (
            0.379642
            + 1.48503 * omega
            - 0.164423 * omega * omega
            + 0.016666 * omega * omega * omega
        )
    return 0.37464 + 1.54226 * omega - 0.26992 * omega * omega


class PengRobinsonPackage(CubicEOSPackage):
    """Peng-Robinson (1976/1978) Cubic Equation of State."""

    package_name: str = "peng_robinson"
    delta1: float = 1.0 + _SQRT2
    delta2: float = 1.0 - _SQRT2
    omega_a: float = 0.4572355289213822
    omega_b: float = 0.07779607390388846
    use_volume_translation: bool = False

    def __init__(
        self,
        system: ChemicalSystem,
        kij_overrides: dict[tuple[str, str], float] | None = None,
        volume_shift_overrides: dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            system,
            kij_overrides=kij_overrides,
            volume_shift_overrides=volume_shift_overrides,
        )
        self._kappa = np.array([_pr_kappa(float(w)) for w in self._omega], dtype=float)

    def _pure_a_and_da(self, T: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_s = max(50.0, float(T))
        tc = self._Tc[idx]
        kappa = self._kappa[idx]
        sqrt_tr = np.sqrt(T_s / tc)
        sqrt_alpha = 1.0 + kappa * (1.0 - sqrt_tr)
        a_i = self._ac[idx] * (sqrt_alpha * sqrt_alpha)
        da_i = -self._ac[idx] * sqrt_alpha * kappa / np.sqrt(T_s * tc)
        return a_i, da_i


class PRPenelouxPackage(PengRobinsonPackage):
    """Peng-Robinson EOS with Peneloux volume translation for high-accuracy liquid/dense density."""

    package_name: str = "pr_peneloux"
    use_volume_translation: bool = True


class PRSVPackage(CubicEOSPackage):
    """Peng-Robinson-Stryjek-Vera (PRSV, 1986) Cubic Equation of State.

    Extends PR with pure-component ``kappa_1`` polar/vapor-pressure refinement,
    improving accuracy for CO2, H2O, methanol, and light hydrocarbons.
    """

    package_name: str = "prsv"
    delta1: float = 1.0 + _SQRT2
    delta2: float = 1.0 - _SQRT2
    omega_a: float = 0.4572355289213822
    omega_b: float = 0.07779607390388846
    use_volume_translation: bool = False

    def __init__(
        self,
        system: ChemicalSystem,
        kij_overrides: dict[tuple[str, str], float] | None = None,
        kappa1_overrides: dict[str, float] | None = None,
    ) -> None:
        super().__init__(system, kij_overrides=kij_overrides)
        w = self._omega
        self._kappa0 = (
            0.378893 + 1.4897153 * w - 0.17131848 * w * w + 0.0196554 * w * w * w
        )
        k1 = np.zeros(len(self._comp_objs), dtype=float)
        for i, comp in enumerate(self._comp_objs):
            if kappa1_overrides and comp.name in kappa1_overrides:
                k1[i] = float(kappa1_overrides[comp.name])
            else:
                k1[i] = float(DEFAULT_PRSV_KAPPA1.get(comp.name, 0.0))
        self._kappa1 = k1

    def _pure_a_and_da(self, T: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_s = max(50.0, float(T))
        tc = self._Tc[idx]
        tr = T_s / tc
        sqrt_tr = np.sqrt(tr)
        k0 = self._kappa0[idx]
        # Per Stryjek & Vera (1986), kappa_1 applies strictly in subcritical region Tr < 1
        k1 = np.where(tr < 1.0, self._kappa1[idx], 0.0)
        # (1 + sqrt(Tr)) * (1 - sqrt(Tr)) = 1 - Tr
        sqrt_alpha = 1.0 + k0 * (1.0 - sqrt_tr) + k1 * (1.0 - tr) * (0.7 - tr)
        d_sqrt_alpha_dtr = -0.5 * k0 / sqrt_tr + k1 * (2.0 * tr - 1.7)
        a_i = self._ac[idx] * (sqrt_alpha * sqrt_alpha)
        da_i = 2.0 * self._ac[idx] * sqrt_alpha * d_sqrt_alpha_dtr / tc
        return a_i, da_i


class SRKPackage(CubicEOSPackage):
    """Soave-Redlich-Kwong (SRK, 1972) Cubic Equation of State."""

    package_name: str = "srk"
    delta1: float = 1.0
    delta2: float = 0.0
    omega_a: float = 0.4274802335403414
    omega_b: float = 0.08664034996495773
    use_volume_translation: bool = False

    def __init__(
        self,
        system: ChemicalSystem,
        kij_overrides: dict[tuple[str, str], float] | None = None,
    ) -> None:
        super().__init__(system, kij_overrides=kij_overrides)
        w = self._omega
        self._kappa = 0.480 + 1.574 * w - 0.176 * w * w

    def _pure_a_and_da(self, T: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_s = max(50.0, float(T))
        tc = self._Tc[idx]
        kappa = self._kappa[idx]
        sqrt_tr = np.sqrt(T_s / tc)
        sqrt_alpha = 1.0 + kappa * (1.0 - sqrt_tr)
        a_i = self._ac[idx] * (sqrt_alpha * sqrt_alpha)
        da_i = -self._ac[idx] * sqrt_alpha * kappa / np.sqrt(T_s * tc)
        return a_i, da_i


class RedlichKwongPackage(CubicEOSPackage):
    """Classical Redlich-Kwong (RK, 1949) Cubic Equation of State."""

    package_name: str = "rk"
    delta1: float = 1.0
    delta2: float = 0.0
    omega_a: float = 0.4274802335403414
    omega_b: float = 0.08664034996495773
    use_volume_translation: bool = False

    def _pure_a_and_da(self, T: float, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_s = max(50.0, float(T))
        tc = self._Tc[idx]
        tr = T_s / tc
        alpha = 1.0 / np.sqrt(tr)
        a_i = self._ac[idx] * alpha
        da_i = -0.5 * a_i / T_s
        return a_i, da_i
