"""SI unit constants and conversion utilities.

All internal calculations in ChemSim strictly use SI units:
- Temperature: K
- Pressure: Pa
- Molar flow: mol/s
- Liquid concentration (inside Kent-Eisenberg): mol/L (= kmol/m^3)
- Enthalpy: J/mol (molar) or W = J/s (rate)
- Density: kg/m^3
"""

from __future__ import annotations

R_GAS: float = 8.31446261815324  # J / (mol * K)
T_REF: float = 298.15  # K (25.0 degC)
P_REF: float = 101325.0  # Pa (1 atm)
C_W0: float = 55.508  # mol H2O / L (1000 / 18.01528)
G_ACCEL: float = 9.80665  # m / s^2


def C_to_K(temp_c: float) -> float:
    """Convert temperature from Celsius to Kelvin."""
    return temp_c + 273.15


def K_to_C(temp_k: float) -> float:
    """Convert temperature from Kelvin to Celsius."""
    return temp_k - 273.15


def bar_to_Pa(p_bar: float) -> float:
    """Convert pressure from bar to Pascal."""
    return p_bar * 1.0e5


def Pa_to_bar(p_pa: float) -> float:
    """Convert pressure from Pascal to bar."""
    return p_pa * 1.0e-5


def kPa_to_Pa(p_kpa: float) -> float:
    """Convert pressure from kPa to Pascal."""
    return p_kpa * 1.0e3


def Pa_to_kPa(p_pa: float) -> float:
    """Convert pressure from Pascal to kPa."""
    return p_pa * 1.0e-3


def W_to_MW(power_w: float) -> float:
    """Convert power / heat duty from Watts to Megawatts."""
    return power_w * 1.0e-6


def MW_to_W(power_mw: float) -> float:
    """Convert power / heat duty from Megawatts to Watts."""
    return power_mw * 1.0e6


def W_to_kW(power_w: float) -> float:
    """Convert power / heat duty from Watts to Kilowatts."""
    return power_w * 1.0e-3


def GJ_per_tCO2(duty_w: float, co2_captured_kg_s: float) -> float:
    """Compute specific thermal energy in GJ per metric ton of captured CO2.

    Notes:
        1 W = 1 J/s; 1 t = 1000 kg.
        (J/s) / (kg/s) = J/kg = 1e3 J/t = 1e-6 GJ/t.
        Wait: 1 GJ = 1e9 J, 1 t = 1e3 kg -> (duty_w / 1e9) / (co2_kg_s / 1e3)
        = (duty_w / co2_kg_s) * 1e-6 GJ / tCO2.
    """
    if co2_captured_kg_s <= 1.0e-12:
        return 0.0
    return (duty_w / co2_captured_kg_s) * 1.0e-6
