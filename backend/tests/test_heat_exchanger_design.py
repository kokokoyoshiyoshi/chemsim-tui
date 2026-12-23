import math

import pytest

from chemsim.heat_exchanger import SensibleStream, fouled_u, lmtd, rate_heat_exchanger, size_heat_exchanger


def test_lmtd_uses_equal_and_zero_approach_limits():
    assert lmtd(20, 20) == 20
    assert lmtd(20, 0) == 0
    assert lmtd(80, 70) == pytest.approx(74.8887568942)
    assert lmtd(20, math.nextafter(20, math.inf)) == pytest.approx(20)
    with pytest.raises(ValueError):
        lmtd(20, -1)


@pytest.mark.parametrize("flow", ["counterflow", "parallel"])
@pytest.mark.parametrize("cold_flow", [1.0, 1.5])
def test_sized_area_recovers_target_duty_and_conserves_energy(flow, cold_flow):
    hot = SensibleStream(393.15, 1.0, 4000.0)
    cold = SensibleStream(293.15, cold_flow, 4000.0)
    design = size_heat_exchanger(hot, cold, duty_W=120_000, u_clean_W_m2K=800, flow=flow)
    rating = rate_heat_exchanger(hot, cold, area_m2=design.area_m2, u_clean_W_m2K=800, flow=flow)
    assert rating.duty_W == pytest.approx(120_000)
    assert rating.hot_outlet_K == pytest.approx(363.15)
    assert rating.cold_outlet_K == pytest.approx(293.15 + 30 / cold_flow)
    expected_gaps = (100 - 30 / cold_flow, 70) if flow == "counterflow" else (100, 70 - 30 / cold_flow)
    assert design.min_approach_K == pytest.approx(min(expected_gaps))
    assert rating.min_approach_K == pytest.approx(design.min_approach_K)
    assert rating.lmtd_K == pytest.approx(lmtd(*expected_gaps))


def test_fouling_increases_required_area_and_decreases_duty():
    hot = SensibleStream(393.15, 1.0, 4000.0)
    cold = SensibleStream(293.15, 1.5, 4000.0)
    fouling = {"fouling_hot_m2K_W": 0.0003, "fouling_cold_m2K_W": 0.00045}
    assert fouled_u(800, **fouling) == pytest.approx(500)
    clean = size_heat_exchanger(hot, cold, duty_W=120_000, u_clean_W_m2K=800)
    dirty = size_heat_exchanger(hot, cold, duty_W=120_000, u_clean_W_m2K=800, **fouling)
    assert dirty.area_m2 == pytest.approx(3.20475342299)
    assert dirty.area_m2 / clean.area_m2 == pytest.approx(800 / 500)
    rated = rate_heat_exchanger(hot, cold, area_m2=clean.area_m2, u_clean_W_m2K=800, **fouling)
    assert rated.duty_W < clean.duty_W


def test_thermal_limits_and_zero_load():
    hot = SensibleStream(400, 1, 1000)
    cold = SensibleStream(300, 1, 1000)
    for flow, limit in (("counterflow", 100_000), ("parallel", 50_000)):
        with pytest.raises(ValueError, match="thermal limit"):
            size_heat_exchanger(hot, cold, duty_W=limit, u_clean_W_m2K=100, flow=flow)
        zero = rate_heat_exchanger(hot, cold, area_m2=0, u_clean_W_m2K=100, flow=flow)
        assert (zero.duty_W, zero.hot_outlet_K, zero.cold_outlet_K) == (0, 400, 300)
    assert size_heat_exchanger(cold, cold, duty_W=0, u_clean_W_m2K=100).area_m2 == 0
    assert rate_heat_exchanger(cold, cold, area_m2=2, u_clean_W_m2K=100).duty_W == 0
    with pytest.raises(ValueError, match="Hot inlet"):
        rate_heat_exchanger(cold, hot, area_m2=2, u_clean_W_m2K=100)


@pytest.mark.parametrize("bad_value", [-1.0, math.inf, math.nan])
def test_invalid_numeric_inputs(bad_value):
    with pytest.raises(ValueError, match="mass_flow"):
        SensibleStream(300, bad_value, 1000)
    with pytest.raises(ValueError, match="fouling_hot"):
        fouled_u(800, fouling_hot_m2K_W=bad_value)
