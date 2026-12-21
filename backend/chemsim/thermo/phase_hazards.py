"""Solid-phase hazard & flow assurance diagnostics: CO2 dry-ice, gas hydrates, ice, and salt precipitation."""

from __future__ import annotations

import math
from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import K_to_C, Pa_to_bar

# CO2 triple point (NIST)
_CO2_T_TRIPLE_K = 216.592  # -56.56 C
_CO2_P_TRIPLE_BAR = 5.1795  # bar


def co2_sublimation_pressure_bar(T_K: float) -> float:
    """Span-Wagner CO2 solid-vapor sublimation pressure [bar] for T <= 216.59 K."""
    T = max(130.0, min(float(T_K), _CO2_T_TRIPLE_K))
    theta = T / _CO2_T_TRIPLE_K
    a1, a2, a3 = -14.740846, 2.4327015, -5.3061778
    ln_pr = (1.0 / theta) * (a1 * (1.0 - theta) + a2 * ((1.0 - theta) ** 1.9) + a3 * ((1.0 - theta) ** 2.9))
    return float(_CO2_P_TRIPLE_BAR * math.exp(ln_pr))


def co2_hydrate_formation_temp_C(P_bar: float) -> float:
    """Approximate CO2 clathrate hydrate equilibrium temperature [C] vs pressure [bar].

    Below ~45 bar (Q2 quadruple point around 10 C, 45 bar), hydrate T rises with log(P);
    above 45 bar (liquid/supercritical CO2 + water), hydrate T plateaus near 10-12 C.
    """
    p = max(1.0, float(P_bar))
    if p < 12.5:
        return -10.0
    if p <= 45.0:
        # Smooth empirical fit: (12.5 bar -> 0 C), (45 bar -> 10.0 C)
        return float(10.0 * math.log(p / 12.5) / math.log(45.0 / 12.5))
    # Above Q2 (45 bar): slight positive slope (~0.015 C/bar)
    return float(10.0 + 0.015 * min(p - 45.0, 200.0))


def ch4_hydrate_formation_temp_C(P_bar: float) -> float:
    """Approximate CH4 clathrate hydrate equilibrium temperature [C] vs pressure [bar]."""
    p = max(1.0, float(P_bar))
    if p < 25.0:
        return -5.0
    # Smooth fit: 26 bar -> 0 C, 100 bar -> 13 C
    return float(9.6 * math.log(p / 26.0))


def check_stream_phase_hazards(stream: MaterialStream) -> list[dict[str, Any]]:
    """Diagnose solid formation / flow-assurance hazards on a single MaterialStream.

    Checks:
    1. CO2 dry-ice (solid CO2) formation below triple point or sublimation curve
    2. Water freezing (ice formation) below 0 C
    3. CO2 / CH4 gas hydrate formation under high-P, low-T wet gas conditions
    4. Electrolyte / carbonate salt precipitation risk (K2CO3 / high-loading cold amine)
    """
    hazards: list[dict[str, Any]] = []
    tot = stream.total_molar_flow()
    if tot <= 1.0e-12:
        return hazards

    T_K = float(stream.T)
    T_C = float(K_to_C(T_K))
    P_bar = float(Pa_to_bar(stream.P))
    z = stream.mole_fractions("total")
    z_co2 = float(z.get("CO2", 0.0))
    z_h2o = float(z.get("H2O", 0.0))
    z_ch4 = float(z.get("CH4", 0.0))
    z_k2co3 = float(z.get("K2CO3", 0.0))

    # 1. CO2 dry-ice check
    if z_co2 > 0.05 and T_K <= _CO2_T_TRIPLE_K + 2.0:
        p_co2 = P_bar * z_co2
        p_sub = co2_sublimation_pressure_bar(min(T_K, _CO2_T_TRIPLE_K))
        if T_K <= _CO2_T_TRIPLE_K and p_co2 >= p_sub * 0.95:
            hazards.append(
                {
                    "stream": stream.name,
                    "hazard_type": "co2_dry_ice",
                    "severity": "critical",
                    "T_C": T_C,
                    "P_bar": P_bar,
                    "threshold_T_C": float(K_to_C(_CO2_T_TRIPLE_K)),
                    "message": (
                        f"CO2 dry-ice risk: T={T_C:.1f} C <= triple point (-56.6 C) "
                        f"with P_CO2={p_co2:.2f} bar >= P_sub={p_sub:.2f} bar."
                    ),
                }
            )
        elif T_K <= _CO2_T_TRIPLE_K + 2.0:
            hazards.append(
                {
                    "stream": stream.name,
                    "hazard_type": "co2_dry_ice_margin",
                    "severity": "warning",
                    "T_C": T_C,
                    "P_bar": P_bar,
                    "threshold_T_C": float(K_to_C(_CO2_T_TRIPLE_K)),
                    "message": f"Near CO2 triple point margin (T={T_C:.1f} C, within 2 K of -56.6 C).",
                }
            )

    # 2. Water freezing (ice) check
    if z_h2o > 1.0e-4 and T_C <= 0.0:
        hazards.append(
            {
                "stream": stream.name,
                "hazard_type": "water_freezing",
                "severity": "critical",
                "T_C": T_C,
                "P_bar": P_bar,
                "threshold_T_C": 0.0,
                "message": f"Water freezing / ice risk: T={T_C:.1f} C <= 0 C with z_H2O={z_h2o:.4f}.",
            }
        )

    # 3. CO2 / CH4 gas hydrate check (requires free/significant moisture + elevated pressure)
    if z_h2o > 5.0e-4 and P_bar >= 12.5 and z_co2 > 0.10:
        t_hyd = co2_hydrate_formation_temp_C(P_bar)
        if T_C <= t_hyd:
            hazards.append(
                {
                    "stream": stream.name,
                    "hazard_type": "co2_hydrate",
                    "severity": "warning" if T_C > t_hyd - 3.0 else "critical",
                    "T_C": T_C,
                    "P_bar": P_bar,
                    "threshold_T_C": t_hyd,
                    "message": (
                        f"CO2 hydrate risk: T={T_C:.1f} C <= T_hydrate={t_hyd:.1f} C "
                        f"at P={P_bar:.1f} bar with z_H2O={z_h2o:.4f}."
                    ),
                }
            )

    if z_h2o > 5.0e-4 and P_bar >= 26.0 and z_ch4 > 0.10:
        t_hyd_ch4 = ch4_hydrate_formation_temp_C(P_bar)
        if T_C <= t_hyd_ch4:
            hazards.append(
                {
                    "stream": stream.name,
                    "hazard_type": "ch4_hydrate",
                    "severity": "warning" if T_C > t_hyd_ch4 - 3.0 else "critical",
                    "T_C": T_C,
                    "P_bar": P_bar,
                    "threshold_T_C": t_hyd_ch4,
                    "message": (
                        f"CH4 hydrate risk: T={T_C:.1f} C <= T_hydrate={t_hyd_ch4:.1f} C "
                        f"at P={P_bar:.1f} bar with z_H2O={z_h2o:.4f}."
                    ),
                }
            )

    # 4. Salt / bicarbonate precipitation risk (SLE heuristic for K2CO3 / cold rich amine)
    if z_k2co3 > 0.04 and T_C < 50.0 and (stream.co2_loading or 0.0) > 0.45:
        hazards.append(
            {
                "stream": stream.name,
                "hazard_type": "salt_precipitation",
                "severity": "warning",
                "T_C": T_C,
                "P_bar": P_bar,
                "threshold_T_C": 50.0,
                "message": (
                    f"KHCO3 salt precipitation risk in K2CO3 solution at T={T_C:.1f} C, "
                    f"loading={stream.co2_loading:.2f}."
                ),
            }
        )

    return hazards


def check_flowsheet_phase_hazards(streams: dict[str, MaterialStream]) -> dict[str, Any]:
    """Scan all streams in a simulation result and summarize solid / hydrate formation risks."""
    all_hazards: list[dict[str, Any]] = []
    for s in streams.values():
        all_hazards.extend(check_stream_phase_hazards(s))
    return {
        "has_hazards": bool(all_hazards),
        "critical_count": sum(1 for h in all_hazards if h["severity"] == "critical"),
        "warning_count": sum(1 for h in all_hazards if h["severity"] == "warning"),
        "hazards": all_hazards,
    }
