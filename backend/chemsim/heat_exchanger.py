"""Preliminary thermal sizing and rating of single-phase heat exchangers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from chemsim.core.hydraulics import darcy_friction_factor

FlowArrangement = Literal["counterflow", "parallel"]


def _check(value: float, name: str, *, allow_zero: bool = False) -> None:
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}.")


@dataclass(frozen=True)
class SensibleStream:
    """Single-phase inlet at constant specific heat."""

    inlet_K: float
    mass_flow_kg_s: float
    cp_J_kgK: float

    def __post_init__(self) -> None:
        _check(self.inlet_K, "inlet_K")
        _check(self.mass_flow_kg_s, "mass_flow_kg_s")
        _check(self.cp_J_kgK, "cp_J_kgK")
        _check(self.capacity_rate_W_K, "capacity rate")

    @property
    def capacity_rate_W_K(self) -> float:
        return self.mass_flow_kg_s * self.cp_J_kgK


@dataclass(frozen=True)
class HeatExchangerResult:
    """Thermal performance for the given arrangement, on the specified area basis."""

    duty_W: float
    area_m2: float
    u_effective_W_m2K: float
    ua_W_K: float
    hot_outlet_K: float
    cold_outlet_K: float
    lmtd_K: float
    min_approach_K: float


@dataclass(frozen=True)
class TubeSideGeometry:
    """Equal-sized circular tubes with the same number of parallel tubes in each pass."""

    inner_diameter_m: float
    tube_length_m: float
    tubes_per_pass: int
    passes: int = 1
    roughness_m: float = 0.0
    minor_loss_coefficient: float = 0.0

    def __post_init__(self) -> None:
        _check(self.inner_diameter_m, "inner_diameter_m")
        _check(self.tube_length_m, "tube_length_m")
        _check(self.roughness_m, "roughness_m", allow_zero=True)
        _check(self.minor_loss_coefficient, "minor_loss_coefficient", allow_zero=True)
        if self.roughness_m >= self.inner_diameter_m:
            raise ValueError("roughness_m must be smaller than inner_diameter_m.")
        for name, count in (("tubes_per_pass", self.tubes_per_pass), ("passes", self.passes)):
            if type(count) is not int or count < 1:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class TubeSideResult:
    velocity_m_s: float
    reynolds_number: float
    friction_factor: float
    pressure_drop_Pa: float
    additional_pump_shaft_power_W: float


def rate_tube_side(
    geometry: TubeSideGeometry,
    *,
    mass_flow_kg_s: float,
    density_kg_m3: float,
    viscosity_Pa_s: float,
    pump_efficiency: float = 0.75,
    pressure_drop_multiplier: float = 1.0,
) -> TubeSideResult:
    """Pressure loss and shaft power to offset it for an incompressible tube-side liquid."""
    _check(mass_flow_kg_s, "mass_flow_kg_s", allow_zero=True)
    _check(density_kg_m3, "density_kg_m3")
    _check(viscosity_Pa_s, "viscosity_Pa_s")
    _check(pump_efficiency, "pump_efficiency")
    if pump_efficiency > 1:
        raise ValueError("pump_efficiency must be at most 1.")
    _check(pressure_drop_multiplier, "pressure_drop_multiplier")
    diameter = geometry.inner_diameter_m
    flow_area = geometry.tubes_per_pass * math.pi * (diameter / 2) ** 2
    volume_flow = mass_flow_kg_s / density_kg_m3
    velocity = volume_flow / flow_area
    reynolds = density_kg_m3 * velocity * diameter / viscosity_Pa_s
    friction = darcy_friction_factor(reynolds, geometry.roughness_m / diameter)
    length = geometry.tube_length_m * geometry.passes
    loss_coefficient = friction * length / diameter + geometry.minor_loss_coefficient
    drop = pressure_drop_multiplier * loss_coefficient * (density_kg_m3 * velocity**2 / 2)
    power = volume_flow * drop / pump_efficiency
    _check(power, "additional pump shaft power", allow_zero=True)
    return TubeSideResult(velocity, reynolds, friction, drop, power)


def lmtd(delta_1_K: float, delta_2_K: float) -> float:
    """Log-mean temperature difference in K, including the zero-approach limit."""
    _check(delta_1_K, "delta_1_K", allow_zero=True)
    _check(delta_2_K, "delta_2_K", allow_zero=True)
    low, high = sorted((delta_1_K, delta_2_K))
    if low == 0 or low == high:
        return low
    difference = high - low
    if difference <= low:
        return difference / math.log1p(difference / low)
    return difference / (math.log(high) - math.log(low))


def fouled_u(
    u_clean_W_m2K: float,
    *,
    fouling_hot_m2K_W: float = 0.0,
    fouling_cold_m2K_W: float = 0.0,
) -> float:
    """Add fouling resistances expressed on the same area basis as clean U."""
    _check(u_clean_W_m2K, "u_clean_W_m2K")
    _check(fouling_hot_m2K_W, "fouling_hot_m2K_W", allow_zero=True)
    _check(fouling_cold_m2K_W, "fouling_cold_m2K_W", allow_zero=True)
    resistance = 1.0 / u_clean_W_m2K + fouling_hot_m2K_W + fouling_cold_m2K_W
    u_effective = 1.0 / resistance
    _check(u_effective, "effective U")
    return u_effective


def _inlet_gap(hot: SensibleStream, cold: SensibleStream, flow: FlowArrangement) -> float:
    if flow not in ("counterflow", "parallel"):
        raise ValueError("flow must be 'counterflow' or 'parallel'.")
    if hot.inlet_K < cold.inlet_K:
        raise ValueError("Hot inlet temperature must be at least the cold inlet temperature.")
    return hot.inlet_K - cold.inlet_K


def _terminal_gaps(
    inlet_gap: float, hot_drop: float, cold_rise: float, flow: FlowArrangement
) -> tuple[float, float]:
    if flow == "parallel":
        return inlet_gap, inlet_gap - (hot_drop + cold_rise)
    return inlet_gap - cold_rise, inlet_gap - hot_drop


def size_heat_exchanger(
    hot: SensibleStream,
    cold: SensibleStream,
    *,
    duty_W: float,
    u_clean_W_m2K: float,
    fouling_hot_m2K_W: float = 0.0,
    fouling_cold_m2K_W: float = 0.0,
    flow: FlowArrangement = "counterflow",
) -> HeatExchangerResult:
    """Size the area for a target heat duty using the LMTD method."""
    _check(duty_W, "duty_W", allow_zero=True)
    gap = _inlet_gap(hot, cold, flow)
    u = fouled_u(
        u_clean_W_m2K,
        fouling_hot_m2K_W=fouling_hot_m2K_W,
        fouling_cold_m2K_W=fouling_cold_m2K_W,
    )
    hot_drop = duty_W / hot.capacity_rate_W_K
    cold_rise = duty_W / cold.capacity_rate_W_K
    gaps = _terminal_gaps(gap, hot_drop, cold_rise, flow)
    if duty_W > 0 and min(gaps) <= 0:
        raise ValueError("Target duty reaches or exceeds the thermal limit for this flow.")
    mean_gap = lmtd(*gaps)
    ua = duty_W / mean_gap if duty_W else 0.0
    area = ua / u
    _check(area, "required area", allow_zero=duty_W == 0)
    return HeatExchangerResult(
        duty_W, area, u, ua, hot.inlet_K - hot_drop, cold.inlet_K + cold_rise, mean_gap, min(gaps)
    )


def _effectiveness(ntu: float, capacity_ratio: float, flow: FlowArrangement) -> float:
    if flow == "parallel":
        factor = 1.0 + capacity_ratio
        return -math.expm1(-ntu * factor) / factor
    if capacity_ratio == 1.0:
        return 1.0 if math.isinf(ntu) else ntu / (1.0 + ntu)
    difference = 1.0 - capacity_ratio
    numerator = -math.expm1(-ntu * difference)
    return numerator / (difference + capacity_ratio * numerator)


def rate_heat_exchanger(
    hot: SensibleStream,
    cold: SensibleStream,
    *,
    area_m2: float,
    u_clean_W_m2K: float,
    fouling_hot_m2K_W: float = 0.0,
    fouling_cold_m2K_W: float = 0.0,
    flow: FlowArrangement = "counterflow",
) -> HeatExchangerResult:
    """Predict heat duty and outlet temperatures from area using effectiveness–NTU."""
    _check(area_m2, "area_m2", allow_zero=True)
    gap = _inlet_gap(hot, cold, flow)
    u = fouled_u(
        u_clean_W_m2K,
        fouling_hot_m2K_W=fouling_hot_m2K_W,
        fouling_cold_m2K_W=fouling_cold_m2K_W,
    )
    ua = u * area_m2
    _check(ua, "UA", allow_zero=area_m2 == 0)
    c_min, c_max = sorted((hot.capacity_rate_W_K, cold.capacity_rate_W_K))
    effectiveness = _effectiveness(ua / c_min, c_min / c_max, flow)
    duty = (effectiveness * gap) * c_min
    _check(duty, "calculated duty", allow_zero=True)
    hot_drop = duty / hot.capacity_rate_W_K
    cold_rise = duty / cold.capacity_rate_W_K
    gaps = _terminal_gaps(gap, hot_drop, cold_rise, flow)
    # At high NTU, a terminal approach can round to zero or just below.
    min_gap = max(0.0, min(gaps))
    mean_gap = duty / ua if ua > 0 else gap
    return HeatExchangerResult(
        duty, area_m2, u, ua, hot.inlet_K - hot_drop, cold.inlet_K + cold_rise, mean_gap, min_gap
    )
