"""Pinch Analysis (Problem Table Algorithm, Composite Curves, Grand Composite Curve)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from chemsim.flowsheet.graph import Flowsheet
from chemsim.flowsheet.solver import SimulationResult


@dataclass
class ThermalStream:
    """Process hot or cold thermal stream segment for Pinch Analysis."""

    name: str
    stream_type: str  # "hot" (needs cooling, T_in > T_out) | "cold" (needs heating, T_in < T_out)
    T_in_C: float
    T_out_C: float
    duty_kW: float  # Always positive magnitude [kW]
    source_unit: str = ""

    @property
    def cp_kW_K(self) -> float:
        dT = max(abs(self.T_in_C - self.T_out_C), 0.5)
        return float(self.duty_kW / dT)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cp_kW_K"] = self.cp_kW_K
        return d


def extract_thermal_streams(
    flowsheet: Flowsheet,
    sim_result: SimulationResult,
    include_process_hx: bool = True,
) -> tuple[list[ThermalStream], float, float]:
    """Extract hot and cold thermal streams plus current utility totals from a solved flowsheet.

    Returns ``(streams, current_hot_utility_kW, current_cold_utility_kW)``.
    """
    streams: list[ThermalStream] = []
    cur_hot_util_kw = 0.0
    cur_cold_util_kw = 0.0

    for uname, unit in flowsheet.units.items():
        u_type = unit.unit_type
        u_res = sim_result.unit_results.get(uname, {}) or {}

        if u_type == "HeatExchanger" and include_process_hx:
            q_kw = abs(float(u_res.get("duty_W", 0.0))) * 1.0e-3
            if q_kw > 1.0e-3:
                t_hi = float(u_res.get("T_hot_in_C", 100.0))
                t_ho = float(u_res.get("T_hot_out_C", 50.0))
                t_ci = float(u_res.get("T_cold_in_C", 40.0))
                t_co = float(u_res.get("T_cold_out_C", 90.0))
                if t_hi > t_ho + 1.0e-3:
                    streams.append(ThermalStream(f"{uname}_hot", "hot", t_hi, t_ho, q_kw, uname))
                if t_co > t_ci + 1.0e-3:
                    streams.append(ThermalStream(f"{uname}_cold", "cold", t_ci, t_co, q_kw, uname))

        elif u_type == "Heater":
            q_kw = float(u_res.get("duty_W", 0.0)) * 1.0e-3
            if abs(q_kw) > 1.0e-3:
                # Find inlet/outlet T
                s_in = next(
                    (
                        sim_result.streams.get(c.stream_name)
                        for c in flowsheet.connections
                        if c.to_unit == uname
                    ),
                    None,
                )
                s_out = next(
                    (
                        sim_result.streams.get(c.stream_name)
                        for c in flowsheet.connections
                        if c.from_unit == uname
                    ),
                    sim_result.streams.get(f"{uname}.out"),
                )
                t_in = (s_in.T - 273.15) if s_in is not None else 50.0
                t_out = (s_out.T - 273.15) if s_out is not None else (t_in + (10.0 if q_kw > 0 else -10.0))
                if q_kw > 0.0:
                    cur_hot_util_kw += q_kw
                    if t_out <= t_in + 0.1:
                        t_out = t_in + 1.0
                    streams.append(ThermalStream(uname, "cold", t_in, t_out, q_kw, uname))
                else:
                    cur_cold_util_kw += abs(q_kw)
                    if t_in <= t_out + 0.1:
                        t_in = t_out + 1.0
                    streams.append(ThermalStream(uname, "hot", t_in, t_out, abs(q_kw), uname))

        elif u_type in ("Absorber", "Stripper", "Column"):
            q_reb_kw = float(u_res.get("Q_reb_W", 0.0)) * 1.0e-3
            if q_reb_kw > 1.0e-3:
                cur_hot_util_kw += q_reb_kw
                t_bot = float(u_res.get("bottom_T_C") or 120.0)
                streams.append(
                    ThermalStream(f"{uname}_reboiler", "cold", t_bot - 0.5, t_bot + 0.5, q_reb_kw, uname)
                )

            q_cond_kw = float(u_res.get("Q_cond_W", 0.0)) * 1.0e-3
            if q_cond_kw < -1.0e-3:
                cur_cold_util_kw += abs(q_cond_kw)
                t_top = float(u_res.get("top_T_C") or 95.0)
                t_cond = float(unit.params.get("condenser_temp", 313.15)) - 273.15
                if t_top <= t_cond + 0.5:
                    t_top = t_cond + 2.0
                streams.append(
                    ThermalStream(f"{uname}_condenser", "hot", t_top, t_cond, abs(q_cond_kw), uname)
                )

            q_ic_kw = float(u_res.get("Q_intercool_W", 0.0)) * 1.0e-3
            if q_ic_kw < -1.0e-3:
                cur_cold_util_kw += abs(q_ic_kw)
                t_max = float(u_res.get("max_T_C") or 60.0)
                streams.append(
                    ThermalStream(f"{uname}_intercooler", "hot", t_max, max(30.0, t_max - 15.0), abs(q_ic_kw), uname)
                )

        elif u_type == "MultiStageCompressor":
            stages = u_res.get("stage_profiles") or []
            for st in stages:
                q_c = float(st.get("cooling_kW", 0.0))
                if q_c < -1.0e-3:
                    cur_cold_util_kw += abs(q_c)
                    t_d = float(st.get("T_discharge_C", 130.0))
                    t_ac = float(st.get("T_after_cool_C", 38.0))
                    if t_d <= t_ac + 0.5:
                        t_d = t_ac + 1.0
                    streams.append(
                        ThermalStream(
                            f"{uname}_st{st.get('stage', '?')}_ic",
                            "hot",
                            t_d,
                            t_ac,
                            abs(q_c),
                            uname,
                        )
                    )

        elif u_type in ("DirectContactCooler", "WaterWash", "Reclaimer", "Flash"):
            q_kw = float(u_res.get("duty_W", 0.0)) * 1.0e-3
            if abs(q_kw) > 1.0e-3:
                t_out = float(u_res.get("T_out_C", 40.0))
                if q_kw > 0.0:
                    cur_hot_util_kw += q_kw
                    streams.append(ThermalStream(uname, "cold", t_out - 5.0, t_out, q_kw, uname))
                else:
                    cur_cold_util_kw += abs(q_kw)
                    streams.append(ThermalStream(uname, "hot", t_out + 15.0, t_out, abs(q_kw), uname))

    return streams, float(cur_hot_util_kw), float(cur_cold_util_kw)


def _build_composite_curve(
    streams: list[ThermalStream], h_offset_kW: float = 0.0
) -> list[dict[str, float]]:
    """Build piecewise-linear composite curve points [{H_kW, T_C}] sorted by ascending T."""
    if not streams:
        return []
    temps = sorted(
        {
            round(t, 6)
            for s in streams
            for t in (min(s.T_in_C, s.T_out_C), max(s.T_in_C, s.T_out_C))
        }
    )
    pts: list[dict[str, float]] = [{"H_kW": float(h_offset_kW), "T_C": float(temps[0])}]
    h_cum = float(h_offset_kW)
    for i in range(len(temps) - 1):
        t_lo, t_hi = temps[i], temps[i + 1]
        t_mid = 0.5 * (t_lo + t_hi)
        cp_sum = sum(
            s.cp_kW_K
            for s in streams
            if min(s.T_in_C, s.T_out_C) <= t_mid <= max(s.T_in_C, s.T_out_C)
        )
        h_cum += cp_sum * (t_hi - t_lo)
        pts.append({"H_kW": float(h_cum), "T_C": float(t_hi)})
    return pts


def run_pinch_analysis(
    streams_or_flowsheet: list[ThermalStream] | list[dict[str, Any]] | Flowsheet,
    sim_result: SimulationResult | None = None,
    dT_min_K: float = 10.0,
    include_process_hx: bool = True,
) -> dict[str, Any]:
    """Execute Pinch Analysis (Problem Table Algorithm) and compute Composite & Grand Composite Curves."""
    dt_min = max(0.5, float(dT_min_K))
    half_dt = 0.5 * dt_min

    cur_hot_util_kw: float | None = None
    cur_cold_util_kw: float | None = None

    if isinstance(streams_or_flowsheet, Flowsheet):
        if sim_result is None:
            raise ValueError("sim_result is required when passing a Flowsheet to run_pinch_analysis.")
        streams, cur_hot_util_kw, cur_cold_util_kw = extract_thermal_streams(
            streams_or_flowsheet, sim_result, include_process_hx=include_process_hx
        )
    else:
        streams = [
            s if isinstance(s, ThermalStream) else ThermalStream(**s)
            for s in streams_or_flowsheet
        ]

    hot_streams = [s for s in streams if s.stream_type == "hot" and s.duty_kW > 1.0e-6]
    cold_streams = [s for s in streams if s.stream_type == "cold" and s.duty_kW > 1.0e-6]

    total_hot_kw = sum(s.duty_kW for s in hot_streams)
    total_cold_kw = sum(s.duty_kW for s in cold_streams)

    if not hot_streams and not cold_streams:
        return {
            "dT_min_K": dt_min,
            "Q_H_min_kW": 0.0,
            "Q_C_min_kW": 0.0,
            "max_heat_recovery_kW": 0.0,
            "pinch_shifted_T_C": None,
            "pinch_hot_T_C": None,
            "pinch_cold_T_C": None,
            "streams": [],
            "hot_composite_curve": [],
            "cold_composite_curve": [],
            "grand_composite_curve": [],
            "problem_table": [],
            "current_hot_utility_kW": cur_hot_util_kw,
            "current_cold_utility_kW": cur_cold_util_kw,
            "hot_utility_saving_potential_kW": 0.0 if cur_hot_util_kw is not None else None,
            "cold_utility_saving_potential_kW": 0.0 if cur_cold_util_kw is not None else None,
        }

    # Build shifted temperature intervals (descending)
    shifted_hot = [
        (s.T_in_C - half_dt, s.T_out_C - half_dt, s.cp_kW_K) for s in hot_streams
    ]
    shifted_cold = [
        (s.T_out_C + half_dt, s.T_in_C + half_dt, s.cp_kW_K) for s in cold_streams
    ]
    t_shifted = sorted(
        {
            round(t, 6)
            for seg in (shifted_hot + shifted_cold)
            for t in (seg[0], seg[1])
        },
        reverse=True,
    )

    intervals: list[dict[str, Any]] = []
    raw_cascade: list[float] = [0.0]
    for i in range(len(t_shifted) - 1):
        t_hi, t_lo = t_shifted[i], t_shifted[i + 1]
        t_mid = 0.5 * (t_hi + t_lo)
        cp_hot = sum(cp for hi, lo, cp in shifted_hot if lo <= t_mid <= hi)
        cp_cold = sum(cp for hi, lo, cp in shifted_cold if lo <= t_mid <= hi)
        dh = (cp_hot - cp_cold) * (t_hi - t_lo)
        raw_cascade.append(raw_cascade[-1] + dh)
        intervals.append(
            {
                "interval": i + 1,
                "T_shifted_high_C": float(t_hi),
                "T_shifted_low_C": float(t_lo),
                "sum_CP_hot_kW_K": float(cp_hot),
                "sum_CP_cold_kW_K": float(cp_cold),
                "dH_net_kW": float(dh),
            }
        )

    min_raw = min(raw_cascade)
    q_h_min = max(0.0, -min_raw)
    adj_cascade = [val + q_h_min for val in raw_cascade]
    q_c_min = max(0.0, adj_cascade[-1])
    max_recovery = max(0.0, total_hot_kw - q_c_min)

    # Identify pinch temperature (shifted temperature where adjusted cascade reaches 0)
    pinch_idx = int(min(range(len(adj_cascade)), key=lambda i: adj_cascade[i]))
    pinch_shifted_T = float(t_shifted[pinch_idx])
    pinch_hot_T = pinch_shifted_T + half_dt
    pinch_cold_T = pinch_shifted_T - half_dt

    for i, iv in enumerate(intervals):
        iv["cascade_in_kW"] = float(adj_cascade[i])
        iv["cascade_out_kW"] = float(adj_cascade[i + 1])

    gcc = [
        {"T_shifted_C": float(t_shifted[i]), "Q_net_kW": float(adj_cascade[i])}
        for i in range(len(t_shifted))
    ]
    hot_cc = _build_composite_curve(hot_streams, h_offset_kW=0.0)
    cold_cc = _build_composite_curve(cold_streams, h_offset_kW=q_c_min)

    hot_saving = (
        max(0.0, cur_hot_util_kw - q_h_min) if cur_hot_util_kw is not None else None
    )
    cold_saving = (
        max(0.0, cur_cold_util_kw - q_c_min) if cur_cold_util_kw is not None else None
    )

    return {
        "dT_min_K": float(dt_min),
        "total_hot_duty_kW": float(total_hot_kw),
        "total_cold_duty_kW": float(total_cold_kw),
        "Q_H_min_kW": float(q_h_min),
        "Q_C_min_kW": float(q_c_min),
        "max_heat_recovery_kW": float(max_recovery),
        "pinch_shifted_T_C": pinch_shifted_T,
        "pinch_hot_T_C": float(pinch_hot_T),
        "pinch_cold_T_C": float(pinch_cold_T),
        "streams": [s.to_dict() for s in streams],
        "hot_composite_curve": hot_cc,
        "cold_composite_curve": cold_cc,
        "grand_composite_curve": gcc,
        "problem_table": intervals,
        "current_hot_utility_kW": cur_hot_util_kw,
        "current_cold_utility_kW": cur_cold_util_kw,
        "hot_utility_saving_potential_kW": hot_saving,
        "cold_utility_saving_potential_kW": cold_saving,
    }
