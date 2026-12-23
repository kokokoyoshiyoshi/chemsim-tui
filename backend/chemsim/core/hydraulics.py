"""Shared Darcy friction factor for fully filled circular passages."""

import math


def darcy_friction_factor(reynolds: float, relative_roughness: float) -> float:
    if reynolds == 0.0:
        return 0.0
    if reynolds < 2300.0:
        return 64.0 / reynolds
    # Explicit Haaland approximation to the turbulent Darcy friction factor.
    inv_sqrt_f = -1.8 * math.log10((relative_roughness / 3.7) ** 1.11 + 6.9 / reynolds)
    return 1.0 / (inv_sqrt_f * inv_sqrt_f)
