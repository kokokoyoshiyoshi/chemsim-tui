"""Techno-Economic Analysis (TEA) engine: equipment sizing, CAPEX, OPEX, LCOC ($/tCO2), and NPV/IRR."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from scipy.optimize import brentq

from chemsim.core.components import get_component
from chemsim.core.units import R_GAS
from chemsim.economics.cost_databank import (
    DEFAULT_INSTALL_FACTORS,
    EquipmentCostRecord,
    extrapolate_equipment_cost,
    extrapolate_from_store,
    get_cepci,
    get_material_factor,
)
from chemsim.flowsheet.graph import Flowsheet
from chemsim.flowsheet.solver import SimulationResult

# Standard Turton-style baseline purchased equipment correlations (base CEPCI = 397.0, year 2001):
# log10(Cp0) = K1 + K2*log10(S) + K3*(log10(S))^2
# Tuple: (basis_metric, K1, K2, K3, S_min, S_max, default_material, bare_module_factor)
_DEFAULT_CORRELATIONS: dict[str, tuple[str, float, float, float, float, float, str, float]] = {
    "Absorber": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS316", 3.10),
    "Stripper": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS316", 3.10),
    "Column": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS316", 3.10),
    "HeatExchanger": ("area_m2", 4.3247, -0.3030, 0.1634, 10.0, 1000.0, "SS316", 3.29),
    "Heater": ("area_m2", 4.3247, -0.3030, 0.1634, 10.0, 1000.0, "SS316", 3.29),
    "Reboiler": ("area_m2", 4.4646, -0.5277, 0.3955, 10.0, 100.0, "SS316", 3.29),
    "Condenser": ("area_m2", 4.3247, -0.3030, 0.1634, 10.0, 1000.0, "SS316", 3.29),
    "Pump": ("power_kW", 3.3892, 0.0536, 0.1538, 1.0, 300.0, "SS316", 3.24),
    "Compressor": ("power_kW", 2.2897, 1.3604, -0.1027, 450.0, 3000.0, "CS", 2.75),
    "MultiStageCompressor": ("power_kW", 2.2897, 1.3604, -0.1027, 450.0, 3000.0, "CS", 2.75),
    "Flash": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "CS", 3.05),
    "DirectContactCooler": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS304", 3.05),
    "WaterWash": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS304", 3.05),
    "Reclaimer": ("shell_volume_m3", 3.5565, 0.3776, 0.0905, 0.1, 200.0, "SS316", 3.10),
    "Reactor": ("shell_volume_m3", 3.4974, 0.4485, 0.1074, 0.3, 520.0, "SS316", 3.20),
    "Membrane": ("area_m2", 2.7000, 0.8500, 0.0000, 1.0, 50000.0, "CS", 2.20),
}
_BASE_CEPCI_2001 = 397.0


@dataclass
class EconomicAssumptions:
    """Configurable financial, utility, and costing parameters for TEA."""

    target_year: int = 2024
    target_cepci: float | None = None
    operating_hours_per_year: float = 8000.0
    plant_lifetime_years: int = 25
    discount_rate: float = 0.08

    # Utility & consumable prices
    steam_price_USD_per_GJ: float = 6.00
    cooling_water_price_USD_per_GJ: float = 0.35
    electricity_price_USD_per_kWh: float = 0.07
    solvent_price_USD_per_kg: float = 2.50
    process_water_price_USD_per_m3: float = 0.50

    # Fixed OPEX factors
    maintenance_frac_of_capex: float = 0.03
    insurance_tax_frac_of_capex: float = 0.015
    labor_USD_per_year: float = 600_000.0

    # CAPEX build-up factors on Total Installed Cost (TIC = sum of Bare Module costs)
    contingency_frac: float = 0.15
    owner_cost_frac: float = 0.07
    working_capital_frac: float = 0.05

    # Heat transfer / sizing defaults
    hx_u_W_m2K: float = 1200.0
    heater_u_W_m2K: float = 800.0
    reboiler_u_W_m2K: float = 1000.0
    condenser_u_W_m2K: float = 800.0
    packing_cost_USD_per_m3: float = 1800.0

    # Cost model resolution: "custom_first" | "turton_only"
    cost_source: str = "custom_first"
    auto_fit_multiple_records: bool = True
    cost_store_path: str | None = None
    unit_material_overrides: dict[str, str] = field(default_factory=dict)
    unit_cost_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Optional revenue / carbon price for NPV & IRR evaluation
    co2_credit_USD_per_tCO2: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EconomicAssumptions:
        if not data:
            return cls()
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    r = float(discount_rate)
    n = max(1, int(lifetime_years))
    if abs(r) < 1.0e-12:
        return 1.0 / n
    pow_r = (1.0 + r) ** n
    return float(r * pow_r / (pow_r - 1.0))


def _lmtd(t_hot_in: float, t_hot_out: float, t_cold_in: float, t_cold_out: float) -> float:
    dt1 = max(5.0, t_hot_in - t_cold_out)
    dt2 = max(5.0, t_hot_out - t_cold_in)
    if abs(dt1 - dt2) < 1.0e-3:
        return 0.5 * (dt1 + dt2)
    return float((dt1 - dt2) / math.log(dt1 / dt2))


def _default_equipment_cost(
    equip_type: str,
    size: float,
    target_year: int,
    target_cepci: float,
    material_override: str | None = None,
    pressure_bar: float = 1.0,
) -> dict[str, Any]:
    """Evaluate Turton-style baseline equipment cost with automatic parallel-train splitting."""
    spec = _DEFAULT_CORRELATIONS.get(equip_type)
    if spec is None:
        return {
            "purchased_cost_USD": 0.0,
            "installed_cost_USD": 0.0,
            "n_parallel": 1,
            "material": material_override or "CS",
            "model_mode": "zero_non_equipment",
            "source": "N/A",
            "extrapolation_warning": None,
        }

    basis_metric, k1, k2, k3, s_min, s_max, default_mat, f_bm_base = spec
    s_val = max(1.0e-6, float(size))
    n_parallel = max(1, int(math.ceil(s_val / s_max))) if s_val > s_max else 1
    s_per_unit = s_val / n_parallel

    # Clamp to s_min for correlation evaluation, scale down gently via six-tenths if below s_min
    if s_per_unit < s_min:
        log_s = math.log10(s_min)
        cp0_min = 10.0 ** (k1 + k2 * log_s + k3 * log_s * log_s)
        cp0_2001 = cp0_min * ((s_per_unit / s_min) ** 0.60)
    else:
        log_s = math.log10(s_per_unit)
        cp0_2001 = 10.0 ** (k1 + k2 * log_s + k3 * log_s * log_s)

    cepci_ratio = target_cepci / _BASE_CEPCI_2001
    mat = str(material_override or default_mat).upper()
    fm = get_material_factor(mat)

    # Mild ASME-style pressure factor for elevated pressure vessels / exchangers (> 5 bar)
    p_gauge = max(0.0, float(pressure_bar) - 1.01325)
    if p_gauge > 5.0 and equip_type in ("Absorber", "Stripper", "Column", "Flash", "HeatExchanger", "Heater", "Reactor"):
        fp = min(3.5, 1.0 + 0.015 * (p_gauge - 5.0))
    else:
        fp = 1.0

    purchased_usd = n_parallel * cp0_2001 * cepci_ratio * fm * fp
    # Bare module factor scales installation relative to CS baseline
    f_bm = f_bm_base if fm <= 1.05 else (1.0 + (f_bm_base - 1.0) * 0.75)
    installed_usd = purchased_usd * f_bm

    return {
        "basis_metric": basis_metric,
        "purchased_cost_USD": float(purchased_usd),
        "installed_cost_USD": float(installed_usd),
        "n_parallel": int(n_parallel),
        "material": mat,
        "pressure_factor": float(fp),
        "model_mode": "turton_default",
        "source": "Turton-style generalized equipment correlation (CEPCI escalated)",
        "extrapolation_warning": (
            f"Split into {n_parallel} parallel trains (unit size {s_per_unit:.2f} vs max {s_max:.1f})."
            if n_parallel > 1
            else None
        ),
    }


def _find_connected_stream(
    flowsheet: Flowsheet, sim_result: SimulationResult, unit_name: str, port: str, direction: str
) -> Any | None:
    for c in flowsheet.connections:
        if direction == "in" and c.to_unit == unit_name and c.to_port == port:
            return sim_result.streams.get(c.stream_name)
        if direction == "out" and c.from_unit == unit_name and c.from_port == port:
            return sim_result.streams.get(c.stream_name)
    if direction == "in":
        return flowsheet.feed_streams.get(f"{unit_name}:{port}")
    return sim_result.streams.get(f"{unit_name}.{port}")


def _cost_single_item(
    item_name: str,
    equip_type: str,
    basis_metric: str,
    size: float,
    pressure_bar: float,
    assumptions: EconomicAssumptions,
    target_cepci: float,
) -> dict[str, Any]:
    """Cost a single sized equipment item using custom literature store first (if enabled) or default."""
    mat_override = assumptions.unit_material_overrides.get(item_name) or assumptions.unit_material_overrides.get(equip_type)

    # 1. Inline unit_cost_overrides
    if item_name in assumptions.unit_cost_overrides:
        rec = EquipmentCostRecord.from_dict(assumptions.unit_cost_overrides[item_name])
        ext = extrapolate_equipment_cost(
            rec,
            target_size=size,
            target_year=assumptions.target_year,
            target_cepci=target_cepci,
            target_material=mat_override,
            target_cost_basis="installed",
        )
        return {
            "name": item_name,
            "unit_type": equip_type,
            "basis_metric": basis_metric,
            "size": float(size),
            "purchased_cost_USD": ext["purchased_cost_USD"],
            "installed_cost_USD": ext["installed_cost_USD"],
            "material": ext["target_material"],
            "model_mode": f"inline_override:{rec.id}",
            "source": ext["source"],
            "size_ratio": ext["size_ratio"],
            "is_extrapolated": ext["is_extrapolated"],
            "extrapolation_warning": ext["extrapolation_warning"],
        }

    # 2. Persistent literature cost databank lookup & extrapolation
    if assumptions.cost_source != "turton_only":
        ext = extrapolate_from_store(
            unit_type=equip_type,
            basis_metric=basis_metric,
            target_size=size,
            target_year=assumptions.target_year,
            target_cepci=target_cepci,
            target_material=mat_override,
            target_cost_basis="installed",
            unit_name=item_name,
            auto_fit_multiple=assumptions.auto_fit_multiple_records,
            path=assumptions.cost_store_path,
        )
        if ext is not None:
            return {
                "name": item_name,
                "unit_type": equip_type,
                "basis_metric": basis_metric,
                "size": float(size),
                "purchased_cost_USD": ext["purchased_cost_USD"],
                "installed_cost_USD": ext["installed_cost_USD"],
                "material": ext["target_material"],
                "model_mode": f"{ext['model_mode']}:{ext['record_id']}",
                "source": ext["source"],
                "size_ratio": ext["size_ratio"],
                "is_extrapolated": ext["is_extrapolated"],
                "extrapolation_warning": ext["extrapolation_warning"],
            }

    # 3. Fallback to Turton-style baseline correlation
    base = _default_equipment_cost(
        equip_type=equip_type,
        size=size,
        target_year=assumptions.target_year,
        target_cepci=target_cepci,
        material_override=mat_override,
        pressure_bar=pressure_bar,
    )
    return {
        "name": item_name,
        "unit_type": equip_type,
        "basis_metric": basis_metric,
        "size": float(size),
        "purchased_cost_USD": base["purchased_cost_USD"],
        "installed_cost_USD": base["installed_cost_USD"],
        "material": base["material"],
        "model_mode": base["model_mode"],
        "source": base["source"],
        "size_ratio": None,
        "is_extrapolated": False,
        "extrapolation_warning": base["extrapolation_warning"],
    }


def evaluate_tea(
    flowsheet: Flowsheet,
    sim_result: SimulationResult,
    assumptions: EconomicAssumptions | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Techno-Economic Analysis (CAPEX, OPEX, LCOC $/tCO2, optional NPV/IRR)."""
    cfg = (
        assumptions
        if isinstance(assumptions, EconomicAssumptions)
        else EconomicAssumptions.from_dict(assumptions)
    )
    target_cepci = float(cfg.target_cepci) if cfg.target_cepci is not None else get_cepci(cfg.target_year)

    equipment_items: list[dict[str, Any]] = []
    steam_W = 0.0
    cooling_W = 0.0
    electricity_W = 0.0
    solvent_makeup_kg_s = 0.0
    water_makeup_kg_s = 0.0

    for uname, unit in flowsheet.units.items():
        u_type = unit.unit_type
        u_res = sim_result.unit_results.get(uname, {}) or {}
        params = unit.params or {}

        if u_type in ("Feed", "Product", "Mixer", "Splitter", "Valve"):
            continue

        if u_type in ("Absorber", "Stripper", "Column"):
            # Size column shell
            internals = params.get("internals") if isinstance(params.get("internals"), dict) else {}
            if internals.get("diameter_m") and internals.get("height_m"):
                diam = float(internals["diameter_m"])
                height = float(internals["height_m"])
            else:
                s_gas = _find_connected_stream(flowsheet, sim_result, uname, "vapor_feed", "in")
                if s_gas is None:
                    s_gas = _find_connected_stream(flowsheet, sim_result, uname, "vapor_out", "out")
                if s_gas is not None and s_gas.total_molar_flow() > 1e-9:
                    v_gas_m3_s = s_gas.total_molar_flow() * R_GAS * s_gas.T / max(s_gas.P, 1.0e4)
                else:
                    v_gas_m3_s = 2.0
                u_design = 1.5 if u_type == "Absorber" else 1.2
                diam = max(0.35, math.sqrt(4.0 * v_gas_m3_s / (math.pi * u_design)))
                n_st = int(params.get("n_stages", 10))
                height = max(3.0, n_st * 0.65 + 3.0)

            shell_vol_m3 = 0.25 * math.pi * diam * diam * height
            p_bar = float(params.get("P_bot", 105000.0)) * 1.0e-5
            item = _cost_single_item(
                uname, u_type, "shell_volume_m3", shell_vol_m3, p_bar, cfg, target_cepci
            )
            # Add packing cost when using Turton default (literature vessel records may already include internals)
            if item["model_mode"] == "turton_default":
                pack_vol = 0.25 * math.pi * diam * diam * max(1.0, height - 2.5)
                pack_cost = pack_vol * cfg.packing_cost_USD_per_m3
                item["purchased_cost_USD"] += pack_cost
                item["installed_cost_USD"] += pack_cost * 1.25
                item["packing_cost_USD"] = float(pack_cost)
            item["diameter_m"] = float(diam)
            item["height_m"] = float(height)
            equipment_items.append(item)

            # Reboiler & Condenser sub-equipment and thermal utilities
            q_reb = float(u_res.get("Q_reb_W", 0.0))
            if q_reb > 1.0:
                steam_W += q_reb
                a_reb = max(1.0, q_reb / (cfg.reboiler_u_W_m2K * 15.0))
                equipment_items.append(
                    _cost_single_item(f"{uname}_Reboiler", "Reboiler", "area_m2", a_reb, p_bar, cfg, target_cepci)
                )

            q_cond = float(u_res.get("Q_cond_W", 0.0))
            if q_cond < -1.0:
                cooling_W += abs(q_cond)
                a_cond = max(1.0, abs(q_cond) / (cfg.condenser_u_W_m2K * 20.0))
                equipment_items.append(
                    _cost_single_item(f"{uname}_Condenser", "Condenser", "area_m2", a_cond, p_bar, cfg, target_cepci)
                )

            q_ic = float(u_res.get("Q_intercool_W", 0.0))
            if q_ic < -1.0:
                cooling_W += abs(q_ic)
                a_ic = max(1.0, abs(q_ic) / (cfg.heater_u_W_m2K * 15.0))
                equipment_items.append(
                    _cost_single_item(f"{uname}_Intercooler", "Heater", "area_m2", a_ic, p_bar, cfg, target_cepci)
                )

        elif u_type == "HeatExchanger":
            q_hx = abs(float(u_res.get("duty_W", 0.0)))
            s_hi = _find_connected_stream(flowsheet, sim_result, uname, "hot_in", "in")
            s_ho = _find_connected_stream(flowsheet, sim_result, uname, "hot_out", "out")
            s_ci = _find_connected_stream(flowsheet, sim_result, uname, "cold_in", "in")
            s_co = _find_connected_stream(flowsheet, sim_result, uname, "cold_out", "out")
            if s_hi and s_ho and s_ci and s_co:
                dt_lm = _lmtd(s_hi.T, s_ho.T, s_ci.T, s_co.T)
                p_bar = max(s_hi.P, s_ci.P) * 1.0e-5
            else:
                dt_lm = max(5.0, float(params.get("dT_min", 10.0)))
                p_bar = 3.0
            area_m2 = max(1.0, q_hx / max(cfg.hx_u_W_m2K * dt_lm, 1.0))
            item = _cost_single_item(uname, "HeatExchanger", "area_m2", area_m2, p_bar, cfg, target_cepci)
            item["lmtd_K"] = float(dt_lm)
            equipment_items.append(item)

        elif u_type == "Heater":
            q_w = float(u_res.get("duty_W", 0.0))
            if q_w > 0.0:
                steam_W += q_w
            elif q_w < 0.0:
                cooling_W += abs(q_w)
            s_in = _find_connected_stream(flowsheet, sim_result, uname, "in", "in")
            p_bar = (s_in.P * 1.0e-5) if s_in is not None else 2.0
            area_m2 = max(1.0, abs(q_w) / max(cfg.heater_u_W_m2K * 20.0, 1.0))
            equipment_items.append(
                _cost_single_item(uname, "Heater", "area_m2", area_m2, p_bar, cfg, target_cepci)
            )

        elif u_type in ("Pump", "Compressor", "MultiStageCompressor"):
            w_w = max(0.0, float(u_res.get("work_W", 0.0)))
            electricity_W += w_w
            if u_type == "MultiStageCompressor":
                q_cool = float(u_res.get("duty_W", 0.0))
                if q_cool < 0.0:
                    cooling_W += abs(q_cool)
            p_bar = float(u_res.get("P_out_bar", 5.0))
            power_kw = max(0.5, w_w * 1.0e-3)
            equipment_items.append(
                _cost_single_item(uname, u_type, "power_kW", power_kw, p_bar, cfg, target_cepci)
            )

        elif u_type == "SolventMakeup":
            mk_flows = u_res.get("makeup_flows", {}) or {}
            for comp_name, dn in mk_flows.items():
                dn_pos = max(0.0, float(dn))
                if dn_pos <= 0.0:
                    continue
                mw = get_component(comp_name).mw
                if comp_name == "H2O":
                    water_makeup_kg_s += dn_pos * mw
                else:
                    solvent_makeup_kg_s += dn_pos * mw

        elif u_type in ("Flash", "DirectContactCooler", "WaterWash", "Reclaimer", "Reactor"):
            q_w = float(u_res.get("duty_W", 0.0))
            if q_w > 0.0:
                steam_W += q_w
            elif q_w < 0.0:
                cooling_W += abs(q_w)
            s_in = _find_connected_stream(flowsheet, sim_result, uname, "in", "in")
            if s_in is None:
                s_in = _find_connected_stream(flowsheet, sim_result, uname, "gas_in", "in")
            p_bar = (s_in.P * 1.0e-5) if s_in is not None else 1.5
            vol_m3 = 5.0
            if s_in is not None and s_in.total_molar_flow() > 1e-9:
                v_flow = s_in.vol_flow_liq if s_in.vapor_fraction < 0.5 else (
                    s_in.total_molar_flow() * R_GAS * s_in.T / max(s_in.P, 1.0e4)
                )
                tau_s = 300.0 if s_in.vapor_fraction < 0.5 else 3.0
                vol_m3 = max(0.5, v_flow * tau_s)
            equipment_items.append(
                _cost_single_item(uname, u_type, "shell_volume_m3", vol_m3, p_bar, cfg, target_cepci)
            )

        elif u_type == "Membrane":
            s_in = _find_connected_stream(flowsheet, sim_result, uname, "in", "in")
            area_m2 = max(10.0, (s_in.total_molar_flow() if s_in else 10.0) * 15.0)
            p_bar = (s_in.P * 1.0e-5) if s_in is not None else 10.0
            equipment_items.append(
                _cost_single_item(uname, "Membrane", "area_m2", area_m2, p_bar, cfg, target_cepci)
            )

    # CAPEX aggregation
    purchased_total = sum(float(it["purchased_cost_USD"]) for it in equipment_items)
    installed_total = sum(float(it["installed_cost_USD"]) for it in equipment_items)
    contingency_usd = installed_total * cfg.contingency_frac
    owner_usd = installed_total * cfg.owner_cost_frac
    fixed_capital = installed_total + contingency_usd + owner_usd
    working_capital = fixed_capital * cfg.working_capital_frac
    tcr_usd = fixed_capital + working_capital

    crf = _capital_recovery_factor(cfg.discount_rate, cfg.plant_lifetime_years)
    annualized_capex = tcr_usd * crf

    # OPEX aggregation
    op_sec_yr = cfg.operating_hours_per_year * 3600.0
    steam_gj_yr = steam_W * op_sec_yr * 1.0e-9
    cooling_gj_yr = cooling_W * op_sec_yr * 1.0e-9
    elec_kwh_yr = (electricity_W * 1.0e-3) * cfg.operating_hours_per_year
    solvent_kg_yr = solvent_makeup_kg_s * op_sec_yr
    water_m3_yr = (water_makeup_kg_s * op_sec_yr) / 1000.0

    steam_cost = steam_gj_yr * cfg.steam_price_USD_per_GJ
    cooling_cost = cooling_gj_yr * cfg.cooling_water_price_USD_per_GJ
    elec_cost = elec_kwh_yr * cfg.electricity_price_USD_per_kWh
    solvent_cost = solvent_kg_yr * cfg.solvent_price_USD_per_kg
    water_cost = water_m3_yr * cfg.process_water_price_USD_per_m3
    variable_opex = steam_cost + cooling_cost + elec_cost + solvent_cost + water_cost

    maintenance_cost = fixed_capital * cfg.maintenance_frac_of_capex
    insurance_cost = fixed_capital * cfg.insurance_tax_frac_of_capex
    fixed_opex = maintenance_cost + insurance_cost + cfg.labor_USD_per_year
    total_opex = variable_opex + fixed_opex
    tac_usd_yr = annualized_capex + total_opex

    # CO2 capture basis [tCO2 / yr]
    co2_kg_s = float(sim_result.kpis.get("co2_captured_kg_s") or 0.0)
    co2_tpy = co2_kg_s * op_sec_yr / 1000.0

    if co2_tpy > 1.0e-6:
        lcoc = tac_usd_yr / co2_tpy
        capex_per_t = annualized_capex / co2_tpy
        var_opex_per_t = variable_opex / co2_tpy
        fix_opex_per_t = fixed_opex / co2_tpy
    else:
        lcoc = None
        capex_per_t = None
        var_opex_per_t = None
        fix_opex_per_t = None

    # Optional NPV / IRR / Payback when CO2 credit price is specified
    cashflow: dict[str, Any] | None = None
    if cfg.co2_credit_USD_per_tCO2 is not None and co2_tpy > 1.0e-6:
        rev_yr = co2_tpy * float(cfg.co2_credit_USD_per_tCO2)
        net_cf = rev_yr - total_opex
        n_yr = max(1, int(cfg.plant_lifetime_years))

        def _npv(rate: float) -> float:
            if abs(rate) < 1.0e-12:
                return -tcr_usd + net_cf * n_yr
            pv_factor = (1.0 - (1.0 + rate) ** (-n_yr)) / rate
            return -tcr_usd + net_cf * pv_factor

        npv_usd = float(_npv(cfg.discount_rate))
        payback = float(tcr_usd / net_cf) if net_cf > 1.0e-6 else None
        irr_pct: float | None = None
        if net_cf > 0.0 and tcr_usd > 0.0:
            try:
                f_lo = _npv(-0.50)
                f_hi = _npv(5.00)
                if f_lo * f_hi <= 0.0:
                    irr_pct = float(brentq(_npv, -0.50, 5.00, xtol=1.0e-6) * 100.0)
            except Exception:
                irr_pct = None

        cashflow = {
            "co2_credit_USD_per_tCO2": float(cfg.co2_credit_USD_per_tCO2),
            "annual_revenue_USD_per_yr": float(rev_yr),
            "annual_net_cashflow_USD_per_yr": float(net_cf),
            "npv_USD": npv_usd,
            "npv_MUSD": float(npv_usd * 1.0e-6),
            "irr_pct": irr_pct,
            "simple_payback_years": payback,
        }

    extrapolation_warnings = [
        f"{it['name']}: {it['extrapolation_warning']}"
        for it in equipment_items
        if it.get("extrapolation_warning")
    ]

    return {
        "assumptions": {
            "target_year": int(cfg.target_year),
            "target_cepci": float(target_cepci),
            "operating_hours_per_year": float(cfg.operating_hours_per_year),
            "plant_lifetime_years": int(cfg.plant_lifetime_years),
            "discount_rate": float(cfg.discount_rate),
            "cost_source": cfg.cost_source,
        },
        "kpis": {
            "co2_captured_tpy": float(co2_tpy),
            "co2_capture_cost_USD_per_tCO2": float(lcoc) if lcoc is not None else None,
            "capex_USD_per_tCO2": float(capex_per_t) if capex_per_t is not None else None,
            "variable_opex_USD_per_tCO2": (
                float(var_opex_per_t) if var_opex_per_t is not None else None
            ),
            "fixed_opex_USD_per_tCO2": (
                float(fix_opex_per_t) if fix_opex_per_t is not None else None
            ),
            "total_capex_MUSD": float(tcr_usd * 1.0e-6),
            "total_annualized_cost_USD_per_yr": float(tac_usd_yr),
        },
        "capex": {
            "purchased_equipment_USD": float(purchased_total),
            "bare_module_installed_USD": float(installed_total),
            "contingency_USD": float(contingency_usd),
            "owner_cost_USD": float(owner_usd),
            "fixed_capital_USD": float(fixed_capital),
            "working_capital_USD": float(working_capital),
            "total_capital_requirement_USD": float(tcr_usd),
            "crf": float(crf),
            "annualized_capex_USD_per_yr": float(annualized_capex),
        },
        "opex": {
            "steam_GJ_per_yr": float(steam_gj_yr),
            "cooling_GJ_per_yr": float(cooling_gj_yr),
            "electricity_kWh_per_yr": float(elec_kwh_yr),
            "solvent_makeup_kg_per_yr": float(solvent_kg_yr),
            "water_makeup_m3_per_yr": float(water_m3_yr),
            "steam_USD_per_yr": float(steam_cost),
            "cooling_water_USD_per_yr": float(cooling_cost),
            "electricity_USD_per_yr": float(elec_cost),
            "solvent_makeup_USD_per_yr": float(solvent_cost),
            "water_makeup_USD_per_yr": float(water_cost),
            "variable_opex_USD_per_yr": float(variable_opex),
            "maintenance_USD_per_yr": float(maintenance_cost),
            "insurance_tax_USD_per_yr": float(insurance_cost),
            "labor_USD_per_yr": float(cfg.labor_USD_per_year),
            "fixed_opex_USD_per_yr": float(fixed_opex),
            "total_opex_USD_per_yr": float(total_opex),
        },
        "cashflow": cashflow,
        "equipment_breakdown": equipment_items,
        "extrapolation_warnings": extrapolation_warnings,
    }
