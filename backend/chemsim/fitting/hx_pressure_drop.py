"""Fit a tube-side pressure-drop multiplier from a user-provided CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

from chemsim.heat_exchanger import TubeSideGeometry, rate_tube_side

_COLUMNS = ("mass_flow_kg_s", "density_kg_m3", "viscosity_Pa_s", "pressure_drop_Pa")


@dataclass(frozen=True)
class PressureDropFit:
    pressure_drop_multiplier: float
    sample_count: int
    baseline_rmse_Pa: float
    fitted_rmse_Pa: float


def fit_pressure_drop(geometry: TubeSideGeometry, measurements: TextIO) -> PressureDropFit:
    """Fit measured ΔP = multiplier × modeled ΔP by least squares in Pa."""
    rows = csv.DictReader(measurements, strict=True)
    if not rows.fieldnames or any(rows.fieldnames.count(name) != 1 for name in _COLUMNS):
        raise ValueError(f"CSV must contain one of each column: {', '.join(_COLUMNS)}.")
    model, observed = [], []
    for row in rows:
        try:
            flow, density, viscosity, drop = (float(row[name]) for name in _COLUMNS)
            if min(flow, drop) <= 0 or not math.isfinite(drop):
                raise ValueError("Mass flow and measured pressure drop must be positive and finite.")
            estimated = rate_tube_side(
                geometry, mass_flow_kg_s=flow, density_kg_m3=density, viscosity_Pa_s=viscosity
            ).pressure_drop_Pa
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"CSV line {rows.line_num} has invalid hydraulic measurements.") from exc
        model.append(estimated)
        observed.append(drop)

    count = len(model)
    if count < 2 or max(model) <= 0:
        raise ValueError("Provide at least two positive-flow measurements with modeled pressure loss.")
    scale = max(model)
    normalized = [predicted / scale for predicted in model]
    slope = math.fsum(x * y for x, y in zip(normalized, observed)) / math.fsum(x * x for x in normalized)
    multiplier = slope / scale
    baseline_rmse = math.hypot(*(x - y for x, y in zip(model, observed))) / math.sqrt(count)
    fitted_rmse = math.hypot(*(slope * x - y for x, y in zip(normalized, observed))) / math.sqrt(count)
    if multiplier <= 0 or not all(map(math.isfinite, (multiplier, baseline_rmse, fitted_rmse))):
        raise ValueError("Fit could not produce finite results.")
    return PressureDropFit(multiplier, count, baseline_rmse, fitted_rmse)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Local measurement CSV.")
    parser.add_argument("--geometry", required=True, type=Path, help="Tube-side geometry JSON.")
    parser.add_argument("--output", required=True, type=Path, help="New file for fit summary JSON.")
    args = parser.parse_args()
    try:
        geometry = TubeSideGeometry(**json.loads(args.geometry.read_text(encoding="utf-8")))
        with args.csv.open(encoding="utf-8-sig", newline="") as measurements:
            fit = fit_pressure_drop(geometry, measurements)
        summary = json.dumps(asdict(fit), indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(summary)
    except (OSError, ValueError, TypeError, csv.Error, OverflowError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Fit complete ({fit.sample_count} samples). Summary written to {args.output}.")


if __name__ == "__main__":
    main()
