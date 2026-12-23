import io
import json
import math
import subprocess
import sys
from dataclasses import asdict

import pytest

from chemsim.core import MaterialStream
from chemsim.fitting.hx_pressure_drop import fit_pressure_drop
from chemsim.flowsheet.artifacts import render_report_markdown
from chemsim.heat_exchanger import TubeSideGeometry, rate_tube_side
from chemsim.thermo import create_property_package, get_system
from chemsim.units import HeatExchanger


def test_laminar_loss_includes_all_passes_and_minor_losses():
    geometry = TubeSideGeometry(0.02, 5.0, 4, passes=2, minor_loss_coefficient=2)
    density, viscosity, velocity = 1000, 0.001, 0.05
    flow = density * velocity * 4 * math.pi * 0.01**2
    result = rate_tube_side(
        geometry, mass_flow_kg_s=flow, density_kg_m3=density, viscosity_Pa_s=viscosity
    )
    assert result.reynolds_number == pytest.approx(1000)
    assert result.pressure_drop_Pa == pytest.approx(42.5)
    assert result.additional_pump_shaft_power_W == pytest.approx(flow / density * 42.5 / 0.75)


def test_tube_loss_affects_outlet_pressure_but_is_separate_from_unit_work():
    geometry = TubeSideGeometry(0.02, 5.0, 30, passes=2)
    thermo = create_property_package(get_system("TOY_AMINE_A_CO2"), "kent_eisenberg")
    hot = MaterialStream("hot", 373.15, 400_000, {"H2O": 350, "ToyAmineA": 45, "CO2": 10})
    cold = MaterialStream("cold", 313.15, 400_000, {"H2O": 350, "ToyAmineA": 45, "CO2": 20})
    for stream in (hot, cold):
        thermo.update_stream(stream)
    hx = HeatExchanger("LeanRichHX", {
        "dP_cold": 500,
        "tube_side": {
            "side": "hot",
            "geometry": asdict(geometry),
            "viscosity_Pa_s": 0.002,
            "pressure_drop_multiplier": 1.3,
        },
    })
    out = hx.solve({"hot_in": hot, "cold_in": cold}, thermo)
    tube = hx.results["tube_side"]
    assert hot.P - out["hot_out"].P == pytest.approx(tube["pressure_drop_Pa"])
    assert cold.P - out["cold_out"].P == pytest.approx(500)
    assert tube["additional_pump_shaft_power_W"] > 0
    assert "work_W" not in hx.results
    report = render_report_markdown({"name": "HX"}, {"unit_results": {hx.name: hx.results}})
    assert "管側圧損・熱回収" in report
    assert f"{tube['pressure_drop_Pa'] / 1000:.3f}" in report
    hx.params["dP_hot"] = 100
    with pytest.raises(ValueError, match="dP_hot"):
        hx.solve({"hot_in": hot, "cold_in": cold}, thermo)


def test_fit_cli_loads_csv_and_writes_only_fit_summary(tmp_path):
    geometry = TubeSideGeometry(0.02, 5.0, 4, passes=2)
    geometry_file = tmp_path / "geometry.json"
    geometry_file.write_text(json.dumps(asdict(geometry)))
    csv_file = tmp_path / "measurement.csv"
    lines = ["mass_flow_kg_s,density_kg_m3,viscosity_Pa_s,pressure_drop_Pa"]
    for flow in (0.03, 0.4, 0.8):
        calculated = rate_tube_side(
            geometry, mass_flow_kg_s=flow, density_kg_m3=1000, viscosity_Pa_s=0.001
        )
        lines.append(f"{flow},1000,0.001,{calculated.pressure_drop_Pa * 1.35}")
    csv_file.write_text("\n".join(lines))
    output = tmp_path / "fit.json"
    command = [
        sys.executable, "-m", "chemsim.fitting.hx_pressure_drop", "--csv", str(csv_file),
        "--geometry", str(geometry_file), "--output", str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    fit = json.loads(output.read_text())
    assert set(fit) == {"pressure_drop_multiplier", "sample_count", "baseline_rmse_Pa", "fitted_rmse_Pa"}
    assert fit["pressure_drop_multiplier"] == pytest.approx(1.35)
    assert fit["sample_count"] == 3
    assert fit["fitted_rmse_Pa"] == pytest.approx(0, abs=1.0e-9)
    assert fit["baseline_rmse_Pa"] > 0
    assert subprocess.run(command, capture_output=True).returncode == 1
    assert json.loads(output.read_text()) == fit


def test_fit_rejects_nonfinite_measurement():
    csv_data = io.StringIO(
        "mass_flow_kg_s,density_kg_m3,viscosity_Pa_s,pressure_drop_Pa\n"
        "1,1000,0.001,inf\n"
    )
    with pytest.raises(ValueError, match="CSV line 2"):
        fit_pressure_drop(TubeSideGeometry(0.02, 5.0, 4), csv_data)
