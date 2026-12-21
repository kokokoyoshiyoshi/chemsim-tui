"""Rigorous Electrolyte-NRTL (Chen-Evans PDH + short-range LC) thermodynamic package."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from chemsim.core.components import ChemicalSystem, get_component
from chemsim.core.units import R_GAS
from chemsim.thermo.base import SpeciationResult
from chemsim.thermo.chemistry import AqueousEquilibria
from chemsim.thermo.kent_eisenberg import KentEisenbergPackage
from chemsim.thermo._numba_kernels import HAS_NUMBA, enrtl_activity_numba
from chemsim.thermo.pure_props import henry_inert, psat, pure_liquid_density

# Universal SI physical constants (CODATA)
_AVOGADRO = 6.02214076e23
_ELEMENTARY_CHARGE = 1.602176634e-19
_VACUUM_PERMITTIVITY = 8.8541878128e-12
_BOLTZMANN = 1.380649e-23


_MONOATOMIC_MULTIVALENT_RE = re.compile(r"^[A-Z][a-z]?([23])([+-])$")


def _species_charge(name: str, strong_electrolytes: list[str]) -> int:
    """Return formal ionic charge for a true liquid-phase species (data-driven)."""
    if name.startswith("H+") and name.endswith("COO-"):
        return 0
    if name.endswith("^3+"):
        return 3
    if name.endswith("^2+"):
        return 2
    if name.endswith("^3-"):
        return -3
    if name.endswith("(COO-)2") or name.endswith("^2-"):
        return -2
    m = _MONOATOMIC_MULTIVALENT_RE.match(name)
    if m is not None:
        mag = int(m.group(1))
        return mag if m.group(2) == "+" else -mag
    if name.endswith("+"):
        return 1
    if name.endswith("-"):
        return -1
    return 0


class ElectrolyteNRTLPackage(KentEisenbergPackage):
    """Electrolyte Non-Random Two-Liquid (e-NRTL) aqueous electrolyte package.

    Combines:
    1. Long-range Pitzer-Debye-Huckel (PDH) electrostatic contribution on mole-fraction scale.
    2. Short-range asymmetric local-composition NRTL contribution (with like-ion repulsion
       and local electroneutrality) differentiated analytically via vectorized complex-step.
    3. Activity-coupled true aqueous speciation and Gibbs-Helmholtz excess enthalpy H^E.
    """

    package_name: str = "enrtl"

    def __init__(
        self,
        system: ChemicalSystem,
        equilibria: AqueousEquilibria | None = None,
    ) -> None:
        super().__init__(system, equilibria=equilibria)
        enrtl = system.enrtl_params or {}
        self.alpha: float = float(enrtl.get("alpha", 0.2))
        self.rho_pdh: float = float(enrtl.get("rho_pdh", 14.9))
        diel = enrtl.get("dielectric_water", [78.0, 30000.0, 298.15])
        self._diel_A: float = float(diel[0])
        self._diel_B: float = float(diel[1]) if len(diel) > 1 else 0.0
        self._diel_Tref: float = float(diel[2]) if len(diel) > 2 else 298.15
        raw_tau = enrtl.get("tau", {}) or {}
        self._tau_map: dict[str, tuple[float, float]] = {}
        self._has_ion_pair_tau: bool = False
        for k, v in raw_tau.items():
            key_str = str(k)
            if "(" in key_str and "," in key_str and ")" in key_str:
                self._has_ion_pair_tau = True
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                self._tau_map[key_str] = (float(v[0]), float(v[1]))
            elif isinstance(v, (int, float)):
                self._tau_map[key_str] = (float(v), 0.0)
        self._lc_cache: dict[tuple[float, tuple[str, ...]], tuple[Any, ...]] = {}
        self._ip_cache: dict[tuple[float, tuple[str, ...]], tuple[Any, ...]] = {}
        self._last_enrtl_state: tuple[float, float, dict[str, float], float] | None = None

    def _dielectric_water(self, T: float) -> float:
        eps = self._diel_A + self._diel_B * (1.0 / T - 1.0 / self._diel_Tref)
        return max(20.0, min(120.0, eps))

    def _a_phi_x(self, T: float) -> float:
        """Mole-fraction-scale Pitzer-Debye-Huckel parameter A_phi^x [-]."""
        comp_w = get_component("H2O")
        rho_w = pure_liquid_density(comp_w, T)
        eps_w = self._dielectric_water(T)
        bjerrum = (
            _ELEMENTARY_CHARGE**2
            / (4.0 * math.pi * _VACUUM_PERMITTIVITY * eps_w * _BOLTZMANN * T)
        )
        a_phi_molal = (1.0 / 3.0) * math.sqrt(2.0 * math.pi * _AVOGADRO * rho_w) * (bjerrum**1.5)
        return a_phi_molal / math.sqrt(max(comp_w.mw, 1.0e-6))

    def _eval_tau_pair(self, i_name: str, j_name: str, i_charge: int, j_charge: int, T: float) -> float:
        """Look up tau_ij(T) = a + b/T with generic electrolyte-pair fallback."""
        candidates = [f"{i_name}|{j_name}"]
        if i_charge == 0 and j_charge != 0:
            candidates.append(f"{i_name}|electrolyte")
        elif i_charge != 0 and j_charge == 0:
            candidates.append(f"electrolyte|{j_name}")
        elif i_charge != 0 and j_charge != 0 and i_charge * j_charge < 0:
            candidates.append("electrolyte|electrolyte")

        for key in candidates:
            if key in self._tau_map:
                a, b = self._tau_map[key]
                return a + b / T
        return 0.0

    def _eval_tau_mol_pair(self, mol_name: str, cat_name: str, an_name: str, T: float) -> float:
        """Look up molecule -> ion-pair tau_{m,(c,a)}(T) = a + b/T with fallbacks."""
        candidates = [
            f"{mol_name}|({cat_name},{an_name})",
            f"{mol_name}|{cat_name}",
            f"{mol_name}|{an_name}",
            f"{mol_name}|electrolyte",
        ]
        for key in candidates:
            if key in self._tau_map:
                a, b = self._tau_map[key]
                return a + b / T
        return 0.0

    def _eval_tau_pair_mol(self, cat_name: str, an_name: str, mol_name: str, T: float) -> float:
        """Look up ion-pair -> molecule tau_{(c,a),m}(T) = a + b/T with fallbacks."""
        candidates = [
            f"({cat_name},{an_name})|{mol_name}",
            f"{cat_name}|{mol_name}",
            f"{an_name}|{mol_name}",
            f"electrolyte|{mol_name}",
        ]
        for key in candidates:
            if key in self._tau_map:
                a, b = self._tau_map[key]
                return a + b / T
        return 0.0

    def _get_ion_pair_cache(
        self, T_safe: float, names: list[str], charges_list: list[int]
    ) -> tuple[Any, ...]:
        """Build and cache T-dependent ion-pair e-NRTL tensors for Chen-Evans LC evaluation."""
        key = (round(T_safe, 8), tuple(names))
        cached = self._ip_cache.get(key)
        if cached is not None:
            return cached

        charges = np.array(charges_list, dtype=int)
        C_vec = np.array([float(abs(z)) if z != 0 else 1.0 for z in charges_list], dtype=float)
        mol_idx = np.where(charges == 0)[0]
        cat_idx = np.where(charges > 0)[0]
        an_idx = np.where(charges < 0)[0]

        M = len(mol_idx)
        Nc = len(cat_idx)
        Na = len(an_idx)

        tau_mm = np.zeros((M, M), dtype=float)
        G_mm = np.ones((M, M), dtype=float)
        for im in range(M):
            for jm in range(M):
                if im == jm:
                    continue
                t_val = self._eval_tau_pair(names[mol_idx[im]], names[mol_idx[jm]], 0, 0, T_safe)
                tau_mm[im, jm] = t_val
                G_mm[im, jm] = math.exp(-self.alpha * t_val)

        tau_m_ca = np.zeros((M, Nc, Na), dtype=float)
        G_m_ca = np.ones((M, Nc, Na), dtype=float)
        tau_ca_m = np.zeros((Nc, Na, M), dtype=float)
        for im in range(M):
            m_name = names[mol_idx[im]]
            for ic in range(Nc):
                c_name = names[cat_idx[ic]]
                for ia in range(Na):
                    a_name = names[an_idx[ia]]
                    t_mca = self._eval_tau_mol_pair(m_name, c_name, a_name, T_safe)
                    tau_m_ca[im, ic, ia] = t_mca
                    G_m_ca[im, ic, ia] = math.exp(-self.alpha * t_mca)
                    tau_ca_m[ic, ia, im] = self._eval_tau_pair_mol(c_name, a_name, m_name, T_safe)

        Gtau_mm = G_mm * tau_mm
        Gtau_m_ca = G_m_ca * tau_m_ca

        # Infinite-dilution LC reference in pure water (composition-independent per species)
        ln_gamma_inf_lc = np.zeros(len(names), dtype=float)
        if "H2O" in names:
            h2o_pos = int(np.where(mol_idx == names.index("H2O"))[0][0])
            for im in range(M):
                sp_idx = int(mol_idx[im])
                if names[sp_idx] == "H2O":
                    continue
                t_wi = tau_mm[h2o_pos, im]
                t_iw = tau_mm[im, h2o_pos]
                ln_gamma_inf_lc[sp_idx] = C_vec[sp_idx] * (t_wi + G_mm[im, h2o_pos] * t_iw)
            for ic in range(Nc):
                sp_idx = int(cat_idx[ic])
                c_name = names[sp_idx]
                explicit_an = [
                    ia
                    for ia in range(Na)
                    if (
                        f"H2O|({c_name},{names[an_idx[ia]]})" in self._tau_map
                        or f"({c_name},{names[an_idx[ia]]})|H2O" in self._tau_map
                    )
                ]
                use_an = explicit_an if explicit_an else list(range(Na))
                if use_an:
                    vals = [
                        tau_m_ca[h2o_pos, ic, ia]
                        + math.exp(-self.alpha * tau_ca_m[ic, ia, h2o_pos])
                        * tau_ca_m[ic, ia, h2o_pos]
                        for ia in use_an
                    ]
                    ln_gamma_inf_lc[sp_idx] = C_vec[sp_idx] * (sum(vals) / len(vals))
            for ia in range(Na):
                sp_idx = int(an_idx[ia])
                a_name = names[sp_idx]
                explicit_cat = [
                    ic
                    for ic in range(Nc)
                    if (
                        f"H2O|({names[cat_idx[ic]]},{a_name})" in self._tau_map
                        or f"({names[cat_idx[ic]]},{a_name})|H2O" in self._tau_map
                    )
                ]
                use_cat = explicit_cat if explicit_cat else list(range(Nc))
                if use_cat:
                    vals = [
                        tau_m_ca[h2o_pos, ic, ia]
                        + math.exp(-self.alpha * tau_ca_m[ic, ia, h2o_pos])
                        * tau_ca_m[ic, ia, h2o_pos]
                        for ic in use_cat
                    ]
                    ln_gamma_inf_lc[sp_idx] = C_vec[sp_idx] * (sum(vals) / len(vals))

        entry = (
            charges,
            C_vec,
            mol_idx,
            cat_idx,
            an_idx,
            G_mm,
            Gtau_mm,
            G_m_ca,
            Gtau_m_ca,
            tau_ca_m,
            ln_gamma_inf_lc,
            self._a_phi_x(T_safe),
        )
        if len(self._ip_cache) >= 64:
            self._ip_cache.clear()
        self._ip_cache[key] = entry
        return entry

    def _g_excess_lc_ion_pair(
        self,
        n_mat: np.ndarray,
        ip_cache: tuple[Any, ...],
        has_active_ions: bool,
    ) -> np.ndarray:
        """Evaluate Chen-Evans LC G^E/(RT) with ion-pair-specific tau_{m,(c,a)} / tau_{(c,a),m}."""
        (
            _,
            C_vec,
            mol_idx,
            cat_idx,
            an_idx,
            G_mm,
            Gtau_mm,
            G_m_ca,
            Gtau_m_ca,
            tau_ca_m,
            _,
            _,
        ) = ip_cache

        w = n_mat * C_vec  # (..., S)
        gtot = np.zeros(n_mat.shape[:-1], dtype=n_mat.dtype)
        w_m = w[..., mol_idx]  # (..., M)
        M = len(mol_idx)

        if not has_active_ions:
            if M > 0:
                num_m = w_m @ Gtau_mm
                den_m = w_m @ G_mm
                gtot = gtot + np.sum(w_m * (num_m / den_m), axis=-1)
            return gtot

        w_c = w[..., cat_idx]  # (..., Nc)
        w_a = w[..., an_idx]  # (..., Na)
        sum_c = np.sum(w_c, axis=-1, keepdims=True)  # (..., 1)
        sum_a = np.sum(w_a, axis=-1, keepdims=True)  # (..., 1)
        Y_c = w_c / sum_c  # (..., Nc)
        Y_a = w_a / sum_a  # (..., Na)

        # 1. Molecule-centered cells: ion-molecule tau uses Chen-Evans counter-ion mixing rule
        if M > 0:
            num_m = w_m @ Gtau_mm  # (..., M)
            den_m = w_m @ G_mm  # (..., M)

            # Cation contribution: tau_{c,m} = sum_{a'} Y_{a'} * tau_{(c,a'), m}
            tau_cm = np.einsum("...a,cam->...cm", Y_a, tau_ca_m)  # (..., Nc, M)
            G_cm = np.exp(-self.alpha * tau_cm)
            num_m = num_m + np.einsum("...c,...cm->...m", w_c, G_cm * tau_cm)
            den_m = den_m + np.einsum("...c,...cm->...m", w_c, G_cm)

            # Anion contribution: tau_{a,m} = sum_{c'} Y_{c'} * tau_{(c',a), m}
            tau_am = np.einsum("...c,cam->...am", Y_c, tau_ca_m)  # (..., Na, M)
            G_am = np.exp(-self.alpha * tau_am)
            num_m = num_m + np.einsum("...a,...am->...m", w_a, G_am * tau_am)
            den_m = den_m + np.einsum("...a,...am->...m", w_a, G_am)

            gtot = gtot + np.sum(w_m * (num_m / den_m), axis=-1)

        # 2. Cation-centered cells for each (c, a') pair
        # Molecule contribution: sum_m w_m * G_{m,(c,a')} * tau_{m,(c,a')}
        # Anion self-term (a'' == a'): G=1, tau=0 -> adds w_{a'} to denominator
        num_ca = np.einsum("...m,mca->...ca", w_m, Gtau_m_ca)  # (..., Nc, Na)
        den_ca = np.einsum("...m,mca->...ca", w_m, G_m_ca) + w_a[..., None, :]  # (..., Nc, Na)
        ca_cell = np.einsum("...c,...a,...ca->...", w_c, Y_a, num_ca / den_ca)
        gtot = gtot + ca_cell

        # 3. Anion-centered cells for each (c', a) pair
        # Cation self-term (c'' == c'): G=1, tau=0 -> adds w_{c'} to denominator
        num_ac = num_ca  # (..., Nc, Na)
        den_ac = np.einsum("...m,mca->...ca", w_m, G_m_ca) + w_c[..., :, None]  # (..., Nc, Na)
        ac_cell = np.einsum("...a,...c,...ca->...", w_a, Y_c, num_ac / den_ac)
        gtot = gtot + ac_cell

        return gtot

    def _build_lc_matrices(
        self, species_names: list[str], charges: list[int], T: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build NRTL tau and G matrices (with like-ion repulsion) for active species."""
        S = len(species_names)
        tau = np.zeros((S, S), dtype=float)
        G = np.ones((S, S), dtype=float)
        for i in range(S):
            for j in range(S):
                if i == j:
                    tau[i, j] = 0.0
                    G[i, j] = 1.0
                    continue
                if charges[i] != 0 and charges[j] != 0 and charges[i] * charges[j] > 0:
                    tau[i, j] = 0.0
                    G[i, j] = 0.0
                    continue
                t_ij = self._eval_tau_pair(species_names[i], species_names[j], charges[i], charges[j], T)
                tau[i, j] = t_ij
                G[i, j] = math.exp(-self.alpha * t_ij)
        C_vec = np.array([float(abs(z)) if z != 0 else 1.0 for z in charges], dtype=float)
        mol_idx = np.array([i for i, z in enumerate(charges) if z == 0], dtype=int)
        return tau, G, C_vec, mol_idx

    def _g_excess_lc_total(
        self,
        n_mat: np.ndarray,
        charges: np.ndarray,
        C_vec: np.ndarray,
        tau: np.ndarray,
        G: np.ndarray,
        mol_idx: np.ndarray,
        cat_idx: np.ndarray,
        an_idx: np.ndarray,
        has_active_ions: bool,
    ) -> np.ndarray:
        """Evaluate total local-composition excess Gibbs energy G^E_lc/(RT) [mol].

        Supports both real float64 and complex128 inputs of shape ``(..., S)``.
        """
        w = n_mat * C_vec  # (..., S)
        gtot = np.zeros(n_mat.shape[:-1], dtype=n_mat.dtype)

        # 1. Molecule cells: sum_m w_m * (sum_j w_j G_{j,m} tau_{j,m}) / (sum_k w_k G_{k,m})
        if len(mol_idx) > 0:
            G_tau = G * tau
            num_m = w @ G_tau[:, mol_idx]  # (..., M)
            den_m = w @ G[:, mol_idx]  # (..., M)
            gtot = gtot + np.sum(w[..., mol_idx] * (num_m / den_m), axis=-1)

        if has_active_ions:
            # Non-cation and non-anion index sets for ion-centered cells
            non_cat = np.where(charges <= 0)[0]
            non_an = np.where(charges >= 0)[0]

            w_cat = w[..., cat_idx]  # (..., Nc)
            w_an = w[..., an_idx]  # (..., Na)
            sum_cat = np.sum(w_cat, axis=-1, keepdims=True)  # (..., 1)
            sum_an = np.sum(w_an, axis=-1, keepdims=True)  # (..., 1)

            G_tau = G * tau
            # 2. Cation cells (for each anion neighbor a')
            # tau_{j, ca'} = tau_{j, a'}, G_{j, ca'} = G_{j, a'} for j not in cations
            w_nc = w[..., non_cat]
            num_ca = w_nc @ G_tau[np.ix_(non_cat, an_idx)]  # (..., Na)
            den_ca = w_nc @ G[np.ix_(non_cat, an_idx)]  # (..., Na)
            ca_term = np.sum((w_an / sum_an) * (num_ca / den_ca), axis=-1)
            gtot = gtot + np.sum(w_cat, axis=-1) * ca_term

            # 3. Anion cells (for each cation neighbor c')
            w_na = w[..., non_an]
            num_ac = w_na @ G_tau[np.ix_(non_an, cat_idx)]  # (..., Nc)
            den_ac = w_na @ G[np.ix_(non_an, cat_idx)]  # (..., Nc)
            ac_term = np.sum((w_cat / sum_cat) * (num_ac / den_ac), axis=-1)
            gtot = gtot + np.sum(w_an, axis=-1) * ac_term

        return gtot

    def _get_lc_cache(
        self, T_safe: float, names: list[str], charges_list: list[int]
    ) -> tuple[Any, ...]:
        """Retrieve or compute T-dependent LC-NRTL submatrices and infinite-dilution shift."""
        key = (round(T_safe, 8), tuple(names))
        cached = self._lc_cache.get(key)
        if cached is not None:
            return cached

        tau, G, C_vec, mol_idx = self._build_lc_matrices(names, charges_list, T_safe)
        G_tau = G * tau
        charges = np.array(charges_list, dtype=int)
        cat_idx = np.where(charges > 0)[0]
        an_idx = np.where(charges < 0)[0]
        non_cat = np.where(charges <= 0)[0]
        non_an = np.where(charges >= 0)[0]

        has_mol = len(mol_idx) > 0
        G_m = G[:, mol_idx] if has_mol else None
        Gtau_m = G_tau[:, mol_idx] if has_mol else None

        has_ions_struct = len(cat_idx) > 0 and len(an_idx) > 0
        if has_ions_struct:
            G_ca = G[np.ix_(non_cat, an_idx)]
            Gtau_ca = G_tau[np.ix_(non_cat, an_idx)]
            G_ac = G[np.ix_(non_an, cat_idx)]
            Gtau_ac = G_tau[np.ix_(non_an, cat_idx)]
        else:
            G_ca = Gtau_ca = G_ac = Gtau_ac = None

        ln_gamma_inf_lc = np.zeros(len(names), dtype=float)
        if "H2O" in names:
            for idx, (sp_name, z) in enumerate(zip(names, charges_list)):
                if sp_name == "H2O":
                    continue
                t_wi = self._eval_tau_pair("H2O", sp_name, 0, z, T_safe)
                t_iw = self._eval_tau_pair(sp_name, "H2O", z, 0, T_safe)
                G_iw = math.exp(-self.alpha * t_iw)
                ln_gamma_inf_lc[idx] = C_vec[idx] * (t_wi + G_iw * t_iw)

        entry = (
            charges,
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
            ln_gamma_inf_lc,
            self._a_phi_x(T_safe),
        )
        if len(self._lc_cache) >= 64:
            self._lc_cache.clear()
        self._lc_cache[key] = entry
        return entry

    @staticmethod
    def _g_excess_lc_cached(
        n_mat: np.ndarray, lc_cache: tuple[Any, ...], has_active_ions: bool
    ) -> np.ndarray:
        """Evaluate local-composition G^E_lc/(RT) using pre-sliced T-cached matrices."""
        (
            _,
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
            _,
            _,
        ) = lc_cache
        w = n_mat * C_vec
        gtot = np.zeros(n_mat.shape[:-1], dtype=n_mat.dtype)
        if G_m is not None:
            num_m = w @ Gtau_m
            den_m = w @ G_m
            gtot = gtot + np.sum(w[..., mol_idx] * (num_m / den_m), axis=-1)
        if has_active_ions and G_ca is not None:
            w_cat = w[..., cat_idx]
            w_an = w[..., an_idx]
            sum_cat = np.sum(w_cat, axis=-1, keepdims=True)
            sum_an = np.sum(w_an, axis=-1, keepdims=True)
            w_nc = w[..., non_cat]
            ca_term = np.sum((w_an / sum_an) * ((w_nc @ Gtau_ca) / (w_nc @ G_ca)), axis=-1)
            gtot = gtot + np.sum(w_cat, axis=-1) * ca_term
            w_na = w[..., non_an]
            ac_term = np.sum((w_cat / sum_cat) * ((w_na @ Gtau_ac) / (w_na @ G_ac)), axis=-1)
            gtot = gtot + np.sum(w_an, axis=-1) * ac_term
        return gtot

    def compute_activity_and_g_excess(
        self, T: float, species_moles: dict[str, float], compute_gamma: bool = True
    ) -> tuple[dict[str, float], dict[str, float], float]:
        """Compute symmetric and unsymmetric activity coefficients and molar g^E/(RT).

        Returns:
            (gamma_sym, gamma_unsym, g_excess_over_RT_total)
        """
        T_safe = max(250.0, min(T, 550.0))
        active: list[tuple[str, float, int]] = []
        for name, val in species_moles.items():
            m_i = max(0.0, float(val))
            if m_i > 1.0e-30:
                z = _species_charge(name, self.system.strong_electrolytes)
                active.append((name, m_i, z))

        if not active:
            return {}, {}, 0.0

        names = [a[0] for a in active]
        n_base = np.array([a[1] for a in active], dtype=float)
        charges_list = [a[2] for a in active]
        n_tot = float(np.sum(n_base))
        x = n_base / n_tot
        S = len(names)

        if self._has_ion_pair_tau:
            ip_cache = self._get_ion_pair_cache(T_safe, names, charges_list)
            charges = ip_cache[0]
            cat_idx = ip_cache[3]
            an_idx = ip_cache[4]
            ln_gamma_inf_lc = ip_cache[10]
            a_phi = ip_cache[11]
            has_active_ions = bool(
                len(cat_idx) > 0
                and len(an_idx) > 0
                and float(np.sum(n_base[cat_idx])) > 1.0e-28
                and float(np.sum(n_base[an_idx])) > 1.0e-28
            )
            I_x = 0.5 * float(np.sum(x * (charges**2)))
            ln_gamma_pdh = np.zeros(S, dtype=float)
            g_pdh_rt_total = 0.0
            if I_x > 1.0e-25:
                rho_p = self.rho_pdh
                s_ix = math.sqrt(I_x)
                ix15 = I_x * s_ix
                denom_p = 1.0 + rho_p * s_ix
                log_term = math.log(denom_p)
                g_pdh_rt_total = n_tot * (-4.0 * a_phi * I_x / rho_p) * log_term
                if compute_gamma:
                    for idx, z in enumerate(charges_list):
                        if z == 0:
                            ln_gamma_pdh[idx] = 2.0 * a_phi * ix15 / denom_p
                        else:
                            z2 = float(z * z)
                            ln_gamma_pdh[idx] = -a_phi * (
                                (2.0 * z2 / rho_p) * log_term
                                + (z2 * s_ix - 2.0 * ix15) / denom_p
                            )
            g_lc_rt_total = float(
                np.real(self._g_excess_lc_ion_pair(n_base, ip_cache, has_active_ions))
            )
            if not compute_gamma:
                return {}, {}, g_pdh_rt_total + g_lc_rt_total
            h = 1.0e-30
            n_pert = np.broadcast_to(n_base.astype(np.complex128), (S, S)).copy()
            n_pert[np.arange(S), np.arange(S)] += 1j * h
            g_pert = self._g_excess_lc_ion_pair(n_pert, ip_cache, has_active_ions)
            ln_gamma_lc = np.imag(g_pert) / h
            gamma_sym_ip: dict[str, float] = {}
            gamma_unsym_ip: dict[str, float] = {}
            for idx, sp_name in enumerate(names):
                ln_g_sym = max(-12.0, min(12.0, float(ln_gamma_pdh[idx] + ln_gamma_lc[idx])))
                ln_g_uns = max(
                    -12.0,
                    min(12.0, float(ln_gamma_pdh[idx] + ln_gamma_lc[idx] - ln_gamma_inf_lc[idx])),
                )
                gamma_sym_ip[sp_name] = math.exp(ln_g_sym)
                gamma_unsym_ip[sp_name] = math.exp(ln_g_uns)
            return gamma_sym_ip, gamma_unsym_ip, g_pdh_rt_total + g_lc_rt_total

        lc_cache = self._get_lc_cache(T_safe, names, charges_list)
        (
            charges,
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
            ln_gamma_inf_lc,
            a_phi,
        ) = lc_cache

        has_active_ions = bool(
            len(cat_idx) > 0
            and len(an_idx) > 0
            and float(np.sum(n_base[cat_idx])) > 1.0e-28
            and float(np.sum(n_base[an_idx])) > 1.0e-28
        )

        if HAS_NUMBA:
            empty_2d = np.empty((0, 0), dtype=np.float64)
            g_sym_arr, g_uns_arr, g_ex_tot = enrtl_activity_numba(
                n_base,
                charges,
                C_vec,
                mol_idx,
                cat_idx,
                an_idx,
                non_cat,
                non_an,
                G_m if G_m is not None else empty_2d,
                Gtau_m if Gtau_m is not None else empty_2d,
                G_ca if G_ca is not None else empty_2d,
                Gtau_ca if Gtau_ca is not None else empty_2d,
                G_ac if G_ac is not None else empty_2d,
                Gtau_ac if Gtau_ac is not None else empty_2d,
                ln_gamma_inf_lc,
                float(a_phi),
                float(self.rho_pdh),
                has_active_ions,
                compute_gamma,
            )
            if not compute_gamma:
                return {}, {}, float(g_ex_tot)
            gamma_sym = {names[i]: float(g_sym_arr[i]) for i in range(S)}
            gamma_unsym = {names[i]: float(g_uns_arr[i]) for i in range(S)}
            return gamma_sym, gamma_unsym, float(g_ex_tot)

        # Pure-Python/NumPy fallback (zero optional dependencies)
        # 1. Long-range PDH contribution
        I_x = 0.5 * float(np.sum(x * (charges**2)))
        ln_gamma_pdh = np.zeros(S, dtype=float)
        g_pdh_rt_total = 0.0
        if I_x > 1.0e-25:
            rho_p = self.rho_pdh
            s_ix = math.sqrt(I_x)
            ix15 = I_x * s_ix
            denom_p = 1.0 + rho_p * s_ix
            log_term = math.log(denom_p)
            g_pdh_rt_total = n_tot * (-4.0 * a_phi * I_x / rho_p) * log_term
            if compute_gamma:
                for idx, z in enumerate(charges_list):
                    if z == 0:
                        ln_gamma_pdh[idx] = 2.0 * a_phi * ix15 / denom_p
                    else:
                        z2 = float(z * z)
                        ln_gamma_pdh[idx] = -a_phi * (
                            (2.0 * z2 / rho_p) * log_term + (z2 * s_ix - 2.0 * ix15) / denom_p
                        )

        # 2. Short-range LC-NRTL via vectorized complex-step differentiation
        g_lc_rt_total = float(np.real(self._g_excess_lc_cached(n_base, lc_cache, has_active_ions)))
        if not compute_gamma:
            return {}, {}, g_pdh_rt_total + g_lc_rt_total

        h = 1.0e-30
        n_pert = np.broadcast_to(n_base.astype(np.complex128), (S, S)).copy()
        n_pert[np.arange(S), np.arange(S)] += 1j * h
        g_pert = self._g_excess_lc_cached(n_pert, lc_cache, has_active_ions)
        ln_gamma_lc = np.imag(g_pert) / h

        gamma_sym: dict[str, float] = {}
        gamma_unsym: dict[str, float] = {}
        for idx, sp_name in enumerate(names):
            ln_g_sym = max(-12.0, min(12.0, float(ln_gamma_pdh[idx] + ln_gamma_lc[idx])))
            ln_g_uns = max(
                -12.0,
                min(12.0, float(ln_gamma_pdh[idx] + ln_gamma_lc[idx] - ln_gamma_inf_lc[idx])),
            )
            gamma_sym[sp_name] = math.exp(ln_g_sym)
            gamma_unsym[sp_name] = math.exp(ln_g_uns)

        return gamma_sym, gamma_unsym, g_pdh_rt_total + g_lc_rt_total

    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        """Compute activity-coupled aqueous speciation via damped outer iteration."""
        T_safe = max(250.0, min(T, 550.0))

        # Estimate loading for warm-start validity check
        n_am_tot = sum(max(0.0, n_liq.get(a.component_name, 0.0)) for a in self.system.amines)
        n_co2 = max(0.0, n_liq.get("CO2", 0.0))
        approx_loading = (n_co2 / n_am_tot) if n_am_tot > 1.0e-12 else -1.0
        warm_log_h: float | None = None
        if self._last_enrtl_state is not None:
            last_T, last_load, _, last_log_h = self._last_enrtl_state
            if abs(T_safe - last_T) < 15.0 and abs(approx_loading - last_load) < 0.08:
                warm_log_h = last_log_h

        # Initial ideal pass using e-NRTL true equilibrium constants
        spec = self._solve_speciation_equilibrium(
            T_safe, n_liq, use_enrtl_true_K=True, log_h_guess=warm_log_h
        )
        if spec.liquid_volume_L <= 1.0e-18:
            return spec

        V_L = spec.liquid_volume_L
        prev_x: dict[str, float] = {}
        prev_g: dict[str, float] = {}
        x_applied: dict[str, float] = {}
        omega = 0.85
        prev_diff = 1.0e9
        last_g_sym: dict[str, float] = {}
        last_g_uns: dict[str, float] = {}

        for _ in range(25):
            sp_moles = {k: v * V_L for k, v in spec.concentrations.items() if v > 0.0}
            gamma_sym, gamma_unsym, _ = self.compute_activity_and_g_excess(T_safe, sp_moles)
            last_g_sym = gamma_sym
            last_g_uns = gamma_unsym

            g_w = gamma_sym.get("H2O", 1.0)
            x_w = spec.true_mole_fractions.get("H2O", 1.0)

            g_h = gamma_unsym.get("H+", 1.0)
            g_oh = gamma_unsym.get("OH-", 1.0)
            g_co2 = gamma_unsym.get("CO2", 1.0)
            g_hco3 = gamma_unsym.get("HCO3-", 1.0)
            g_co3 = gamma_unsym.get("CO3^2-", 1.0)

            curr_ln_g = {k: math.log(max(v, 1.0e-12)) for k, v in gamma_unsym.items()}
            curr_ln_g["H2O"] = math.log(max(g_w, 1.0e-12))

            all_keys = set(curr_ln_g) | set(x_applied)
            if x_applied:
                max_diff = max(
                    abs(curr_ln_g.get(k, 0.0) - x_applied.get(k, 0.0)) for k in all_keys
                )
                if max_diff < 1.0e-7:
                    break
                if prev_x and max_diff <= prev_diff * 1.1:
                    next_x: dict[str, float] = {}
                    for k in all_keys:
                        gk = curr_ln_g.get(k, 0.0)
                        xk = x_applied.get(k, 0.0)
                        dx = xk - prev_x.get(k, 0.0)
                        if abs(dx) > 1.0e-10:
                            s = (gk - prev_g.get(k, 0.0)) / dx
                            q = 0.5 if s >= 0.9 else max(0.35, min(1.30, 1.0 / (1.0 - s)))
                        else:
                            q = omega
                        next_x[k] = xk + q * (gk - xk)
                else:
                    if max_diff > prev_diff * 1.1:
                        omega = max(0.35, omega * 0.6)
                    next_x = {
                        k: x_applied.get(k, 0.0)
                        + omega * (curr_ln_g.get(k, 0.0) - x_applied.get(k, 0.0))
                        for k in all_keys
                    }
                prev_diff = max_diff
                prev_x = dict(x_applied)
                prev_g = dict(curr_ln_g)
                x_applied = next_x
            else:
                x_applied = {k: omega * v for k, v in curr_ln_g.items()}
                prev_x = {k: 0.0 for k in all_keys}
                prev_g = dict(curr_ln_g)

            relaxed = {k: math.exp(max(-12.0, min(12.0, v))) for k, v in x_applied.items()}

            r_w = relaxed.get("H2O", g_w)
            r_aw = max(1.0e-6, x_w * r_w)
            r_h = relaxed.get("H+", g_h)
            r_oh = relaxed.get("OH-", g_oh)
            r_co2 = relaxed.get("CO2", g_co2)
            r_hco3 = relaxed.get("HCO3-", g_hco3)
            r_co3 = relaxed.get("CO3^2-", g_co3)

            ag_k1_factors: dict[str, float] = {}
            ag_k2_factors: dict[str, float] = {}
            for ag in self._generic_acid_gases:
                r_ag = relaxed.get(ag.component_name, gamma_unsym.get(ag.component_name, 1.0))
                r_a1 = relaxed.get(ag.anion1_name, gamma_unsym.get(ag.anion1_name, 1.0))
                ag_k1_factors[ag.component_name] = r_ag / max(r_h * r_a1, 1.0e-12)
                if ag.anion2_name is not None:
                    r_a2 = relaxed.get(ag.anion2_name, gamma_unsym.get(ag.anion2_name, 1.0))
                    ag_k2_factors[ag.component_name] = r_a1 / max(r_h * r_a2, 1.0e-12)

            kp_factors: dict[str, float] = {}
            kp2_factors: dict[str, float] = {}
            kc_factors: dict[str, float] = {}
            kpz_factors: dict[str, float] = {}
            kc2_factors: dict[str, float] = {}
            act_report: dict[str, float] = {
                k: float(v) for k, v in gamma_unsym.items() if k != "H2O"
            }
            act_report["H2O"] = float(g_w)

            for amine in self.system.amines:
                am = amine.component_name
                g_b_star = relaxed.get(am, 1.0)
                g_bh = relaxed.get(f"{am}H+", 1.0)
                g_bcoo = relaxed.get(f"{am}COO-", 1.0)
                kp_factors[am] = g_bh / max(g_b_star * r_h, 1.0e-12)
                kc_factors[am] = g_bcoo / max(g_b_star * r_hco3, 1.0e-12)
                if amine.is_diamine:
                    g_bh2 = relaxed.get(f"{am}H2^2+", 1.0)
                    g_hbcoo = relaxed.get(f"H+{am}COO-", 1.0)
                    g_bcoo2 = relaxed.get(f"{am}(COO-)2", 1.0)
                    kp2_factors[am] = g_bh2 / max(g_bh * r_h, 1.0e-12)
                    kpz_factors[am] = g_hbcoo / max(g_bcoo * r_h, 1.0e-12)
                    kc2_factors[am] = g_bcoo2 / max(g_bcoo * r_hco3, 1.0e-12)
                if am in gamma_sym:
                    act_report[am] = float(gamma_sym[am])
                    act_report[f"{am}*"] = float(gamma_unsym[am])

            activity_factors: dict[str, Any] = {
                "Kw": r_aw / max(r_h * r_oh, 1.0e-12),
                "K1": (r_co2 * r_aw) / max(r_h * r_hco3, 1.0e-12),
                "K2": r_hco3 / max(r_h * r_co3, 1.0e-12),
                "ag_k1": ag_k1_factors,
                "ag_k2": ag_k2_factors,
                "kp": kp_factors,
                "kp2": kp2_factors,
                "kc": kc_factors,
                "kpz": kpz_factors,
                "kc2": kc2_factors,
            }
            spec = self._solve_speciation_equilibrium(
                T_safe,
                n_liq,
                activity_factors=activity_factors,
                activity_coefficients=act_report,
                use_enrtl_true_K=True,
                log_h_guess=-spec.pH,
            )

        if x_applied:
            self._last_enrtl_state = (T_safe, approx_loading, dict(x_applied), -spec.pH)

        if not last_g_sym:
            sp_moles = {k: v * spec.liquid_volume_L for k, v in spec.concentrations.items() if v > 0.0}
            last_g_sym, last_g_uns, _ = self.compute_activity_and_g_excess(T_safe, sp_moles)
        act_final: dict[str, float] = {k: float(v) for k, v in last_g_uns.items() if k != "H2O"}
        if "H2O" in last_g_sym:
            act_final["H2O"] = float(last_g_sym["H2O"])
        for amine in self.system.amines:
            am = amine.component_name
            if am in last_g_sym:
                act_final[am] = float(last_g_sym[am])
                act_final[f"{am}*"] = float(last_g_uns[am])
        spec.activity_coefficients = act_final
        return spec

    def equilibrium_partial_pressures(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> dict[str, float]:
        """Compute activity-corrected equilibrium partial pressures [Pa]."""
        T_safe = max(250.0, min(T, 550.0))
        if spec is None:
            spec = self.speciate(T_safe, n_liq)

        if spec.liquid_volume_L <= 1.0e-18:
            return super().equilibrium_partial_pressures(T_safe, n_liq, spec=spec)

        l_app_tot = sum(max(0.0, n_liq.get(c, 0.0)) for c in self.system.components)
        act = spec.activity_coefficients
        peq: dict[str, float] = {c: 0.0 for c in self.system.components}

        for c_name in self.system.components:
            comp = get_component(c_name)
            if c_name == "CO2":
                peq["CO2"] = (
                    self.equilibria.H_CO2.eval(T_safe)
                    * spec.concentrations.get("CO2", 0.0)
                    * act.get("CO2", 1.0)
                )
            elif c_name in self._generic_acid_map:
                ag = self._generic_acid_map[c_name]
                peq[c_name] = (
                    ag.H.eval(T_safe)
                    * spec.concentrations.get(c_name, 0.0)
                    * act.get(c_name, 1.0)
                )
            elif c_name == "H2O":
                peq["H2O"] = (
                    spec.true_mole_fractions.get("H2O", 0.0)
                    * act.get("H2O", 1.0)
                    * psat(comp, T_safe)
                )
            elif comp.role == "amine":
                peq[c_name] = (
                    spec.true_mole_fractions.get(c_name, 0.0)
                    * act.get(c_name, 1.0)
                    * psat(comp, T_safe)
                )
            elif self._is_physical_inert(c_name, comp):
                x_app = max(0.0, n_liq.get(c_name, 0.0)) / max(l_app_tot, 1.0e-18)
                peq[c_name] = x_app * henry_inert(comp, T_safe)
            else:
                peq[c_name] = 0.0

        return peq

    def excess_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        """Compute Gibbs-Helmholtz excess enthalpy H^E = -R*T^2 * d(G^E/(R*T))/dT [W]."""
        T_safe = max(250.0, min(T, 550.0))
        if spec is None:
            spec = self.speciate(T_safe, n_liq)
        if spec.liquid_volume_L <= 1.0e-18:
            return 0.0

        sp_moles = {
            k: v * spec.liquid_volume_L for k, v in spec.concentrations.items() if v > 0.0
        }
        dT = 0.05
        _, _, ge_plus = self.compute_activity_and_g_excess(
            T_safe + dT, sp_moles, compute_gamma=False
        )
        _, _, ge_minus = self.compute_activity_and_g_excess(
            T_safe - dT, sp_moles, compute_gamma=False
        )
        d_ge_dT = (ge_plus - ge_minus) / (2.0 * dT)
        return float(-R_GAS * (T_safe**2) * d_ge_dT)

    def liquid_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        """Total apparent liquid enthalpy [W] including reaction enthalpy and H^E."""
        if spec is None:
            spec = self.speciate(T, n_liq)
        h_base = super().liquid_enthalpy(T, n_liq, spec=spec)
        h_excess = self.excess_enthalpy(T, n_liq, spec=spec)
        return float(h_base + h_excess)
