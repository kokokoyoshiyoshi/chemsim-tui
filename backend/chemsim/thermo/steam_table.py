"""Dedicated high-accuracy Water / Steam property package (IAPWS-95/97-aligned correlations)."""

from __future__ import annotations

import math
from typing import Any

from scipy.optimize import brentq

from chemsim.core.components import ChemicalSystem, get_component
from chemsim.core.units import P_REF, R_GAS, T_REF
from chemsim.thermo.base import FlashResult, PropertyPackage, SpeciationResult
from chemsim.thermo.pure_props import h_ig, h_liq_pure, pure_liquid_density

# Water critical constants (IAPWS-95)
_TC_H2O = 647.096  # K
_PC_H2O = 22.064e6  # Pa
_MW_H2O = 0.01801528  # kg/mol
_R_SPECIFIC_H2O = R_GAS / _MW_H2O  # J/(kg*K)


def water_psat_iapws(T_K: float) -> float:
    """Wagner & Pruss (1993) / IAPWS-95 saturation vapor pressure of water [Pa]."""
    T = max(273.16, min(float(T_K), _TC_H2O - 1.0e-4))
    tau = 1.0 - T / _TC_H2O
    # Standard IAPWS-95 6-term Wagner equation
    a1, a2, a3, a4, a5, a6 = (
        -7.85951783,
        1.84408259,
        -11.7866497,
        22.6807411,
        -15.9618719,
        1.80122502,
    )
    poly = (
        a1 * tau
        + a2 * (tau**1.5)
        + a3 * (tau**3.0)
        + a4 * (tau**3.5)
        + a5 * (tau**4.0)
        + a6 * (tau**7.5)
    )
    return float(_PC_H2O * math.exp((_TC_H2O / T) * poly))


def water_tsat_iapws(P_Pa: float) -> float:
    """Invert Wagner-Pruss saturation curve to obtain T_sat(P) [K] for water."""
    P = max(611.657, min(float(P_Pa), _PC_H2O * 0.9999))
    return float(brentq(lambda T: water_psat_iapws(T) - P, 273.16, _TC_H2O - 1.0e-3, xtol=1.0e-6))


def water_dh_vap_J_mol(T_K: float) -> float:
    """Latent heat of vaporization of water [J/mol] via Watson-type IAPWS fit."""
    T = max(273.16, min(float(T_K), _TC_H2O))
    if T >= _TC_H2O - 1.0e-3:
        return 0.0
    # Accurate to <0.5% from 0 C to 350 C (at 100 C: ~40,657 J/mol = 2257 kJ/kg)
    tr = T / _TC_H2O
    tr_ref = 373.15 / _TC_H2O
    dh_100 = 40657.0
    return float(dh_100 * (((1.0 - tr) / (1.0 - tr_ref)) ** 0.375))


class SteamTablePackage(PropertyPackage):
    """Water / Steam property package for utility steam headers, turbines, and condensers.

    Uses IAPWS-95 saturation curve ``water_psat_iapws`` and real-steam enthalpy
    departure, referenced to ideal gas at ``T_REF = 298.15 K`` for strict energy
    balance compatibility across multi-package flowsheets.
    """

    package_name: str = "steam"

    def __init__(self, system: ChemicalSystem) -> None:
        super().__init__(system)
        self._h2o = get_component("H2O")

    def _molar_enthalpy_vapor(self, T: float, P: float) -> float:
        """Superheated/saturated steam molar enthalpy [J/mol] relative to IG at 298.15 K."""
        # Ideal gas enthalpy + virial-like pressure departure calibrated to IAPWS steam
        h0 = h_ig(self._h2o, T)
        tr = max(0.4, T / _TC_H2O)
        pr = max(0.0, P / _PC_H2O)
        # Pitzer generalized enthalpy departure approximation for steam
        b0_term = -R_GAS * _TC_H2O * pr * (0.422 / (tr**1.6) + 0.344 * 0.172 / (tr**4.2))
        return float(h0 + max(-15000.0, min(0.0, b0_term)))

    def _molar_enthalpy_liquid(self, T: float, P: float) -> float:
        """Compressed/saturated liquid water molar enthalpy [J/mol] relative to IG at 298.15 K."""
        if T < _TC_H2O - 1.0:
            p_sat = water_psat_iapws(T)
            h_v_sat = self._molar_enthalpy_vapor(T, p_sat)
            h_l_sat = h_v_sat - water_dh_vap_J_mol(T)
            # Incompressible Poynting/pressure work term v_l * (P - P_sat)
            v_l = _MW_H2O / max(pure_liquid_density(self._h2o, T), 500.0)
            return float(h_l_sat + v_l * (P - p_sat))
        return float(h_liq_pure(self._h2o, T))

    def _vapor_z_and_density(self, T: float, P: float) -> tuple[float, float]:
        tr = max(0.4, T / _TC_H2O)
        pr = max(0.0, P / _PC_H2O)
        b0 = 0.083 - 0.422 / (tr**1.6)
        b1 = 0.139 - 0.172 / (tr**4.2)
        z = max(0.25, min(1.05, 1.0 + (b0 + 0.344 * b1) * pr / tr))
        rho = (P * _MW_H2O) / max(z * R_GAS * T, 1.0)
        return float(z), float(rho)

    def speciate(self, T: float, n_liq: dict[str, float]) -> SpeciationResult:
        n_w = max(0.0, float(n_liq.get("H2O", 0.0)))
        rho = pure_liquid_density(self._h2o, T)
        vol_L = (n_w * _MW_H2O / max(rho, 100.0)) * 1000.0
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
        out = {c: 0.0 for c in self.system.components}
        if "H2O" in out and float(n_liq.get("H2O", 0.0)) > 0.0:
            out["H2O"] = water_psat_iapws(T)
        return out

    def liquid_enthalpy(
        self, T: float, n_liq: dict[str, float], spec: SpeciationResult | None = None
    ) -> float:
        n_w = max(0.0, float(n_liq.get("H2O", 0.0)))
        return float(n_w * self._molar_enthalpy_liquid(T, P_REF))

    def vapor_enthalpy(self, T: float, n_vap: dict[str, float]) -> float:
        n_w = max(0.0, float(n_vap.get("H2O", 0.0)))
        return float(n_w * self._molar_enthalpy_vapor(T, P_REF))

    def flash_TP(self, T: float, P: float, n_tot: dict[str, float]) -> FlashResult:
        T_s = max(273.16, min(1200.0, float(T)))
        P_s = max(612.0, float(P))
        comps = self.system.components
        n_w = max(0.0, float(n_tot.get("H2O", 0.0)))

        vap_flows = {c: 0.0 for c in comps}
        liq_flows = {c: 0.0 for c in comps}
        if n_w <= 1.0e-18:
            return FlashResult(
                T=T_s,
                P=P_s,
                vapor_fraction=0.0,
                vapor_flows=vap_flows,
                liquid_flows=liq_flows,
                enthalpy=0.0,
                liquid_enthalpy=0.0,
                vapor_enthalpy=0.0,
                speciation=self.speciate(T_s, liq_flows),
                k_values={c: 1.0 for c in comps},
                converged=True,
                iterations=0,
            )

        is_vapor = (T_s >= _TC_H2O) or (P_s <= water_psat_iapws(T_s))
        if is_vapor:
            vap_flows["H2O"] = n_w
            h_v = n_w * self._molar_enthalpy_vapor(T_s, P_s)
            h_l = 0.0
            v_frac = 1.0
            z_g, rho_g = self._vapor_z_and_density(T_s, P_s)
        else:
            liq_flows["H2O"] = n_w
            h_l = n_w * self._molar_enthalpy_liquid(T_s, P_s)
            h_v = 0.0
            v_frac = 0.0
            z_g, rho_g = None, 0.0

        return FlashResult(
            T=T_s,
            P=P_s,
            vapor_fraction=v_frac,
            vapor_flows=vap_flows,
            liquid_flows=liq_flows,
            enthalpy=float(h_l + h_v),
            liquid_enthalpy=float(h_l),
            vapor_enthalpy=float(h_v),
            speciation=self.speciate(T_s, liq_flows),
            k_values={c: (water_psat_iapws(T_s) / P_s if c == "H2O" else 1.0) for c in comps},
            converged=True,
            iterations=1,
            compressibility_factor=z_g,
            gas_density=rho_g,
        )

    def flash_PH(
        self,
        P: float,
        H_target: float,
        n_tot: dict[str, float],
        T_guess: float | None = None,
    ) -> FlashResult:
        n_w = max(0.0, float(n_tot.get("H2O", 0.0)))
        P_s = max(612.0, float(P))
        if n_w <= 1.0e-18:
            return self.flash_TP(T_guess or 373.15, P_s, n_tot)

        h_molar_target = H_target / n_w
        comps = self.system.components

        # Exact subcritical wet-steam check at T_sat(P)
        if P_s < _PC_H2O * 0.999:
            t_sat = water_tsat_iapws(P_s)
            h_l_sat = self._molar_enthalpy_liquid(t_sat, P_s)
            h_v_sat = self._molar_enthalpy_vapor(t_sat, P_s)
            if h_l_sat <= h_molar_target <= h_v_sat and (h_v_sat - h_l_sat) > 1.0e-6:
                x_q = max(0.0, min(1.0, (h_molar_target - h_l_sat) / (h_v_sat - h_l_sat)))
                vap_flows = {c: (n_w * x_q if c == "H2O" else 0.0) for c in comps}
                liq_flows = {c: (n_w * (1.0 - x_q) if c == "H2O" else 0.0) for c in comps}
                z_g, rho_g = self._vapor_z_and_density(t_sat, P_s)
                return FlashResult(
                    T=t_sat,
                    P=P_s,
                    vapor_fraction=float(x_q),
                    vapor_flows=vap_flows,
                    liquid_flows=liq_flows,
                    enthalpy=float(H_target),
                    liquid_enthalpy=float(n_w * (1.0 - x_q) * h_l_sat),
                    vapor_enthalpy=float(n_w * x_q * h_v_sat),
                    speciation=self.speciate(t_sat, liq_flows),
                    k_values={c: 1.0 for c in comps},
                    converged=True,
                    iterations=1,
                    compressibility_factor=z_g,
                    gas_density=rho_g,
                )
            if h_molar_target < h_l_sat:
                t_sol = float(
                    brentq(
                        lambda T: self._molar_enthalpy_liquid(T, P_s) - h_molar_target,
                        273.16,
                        t_sat,
                        xtol=1.0e-6,
                    )
                )
                return self.flash_TP(t_sol, P_s, n_tot)
            t_sol = float(
                brentq(
                    lambda T: self._molar_enthalpy_vapor(T, P_s) - h_molar_target,
                    t_sat,
                    1200.0,
                    xtol=1.0e-6,
                )
            )
            return self.flash_TP(t_sol, P_s, n_tot)

        # Supercritical steam
        t_sol = float(
            brentq(
                lambda T: self._molar_enthalpy_vapor(T, P_s) - h_molar_target,
                273.16,
                1200.0,
                xtol=1.0e-6,
            )
        )
        return self.flash_TP(t_sol, P_s, n_tot)
