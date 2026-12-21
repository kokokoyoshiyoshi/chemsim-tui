"""Literature / vendor equipment cost databank, CEPCI escalation, power-law fitting, and extrapolation."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chemsim.databank.datapack import DATAPACKS_DIR

DEFAULT_COST_STORE_PATH = DATAPACKS_DIR / "local" / "custom_cost_databank.json"

# Historical Chemical Engineering Plant Cost Index (CEPCI) annual averages
CEPCI_TABLE: dict[int, float] = {
    1995: 381.1,
    1998: 389.5,
    2000: 394.1,
    2001: 394.3,
    2002: 395.6,
    2004: 444.2,
    2006: 499.6,
    2007: 525.4,
    2008: 575.4,
    2009: 521.9,
    2010: 550.8,
    2011: 585.7,
    2012: 584.6,
    2013: 567.3,
    2014: 576.1,
    2015: 556.8,
    2016: 541.7,
    2017: 567.5,
    2018: 603.1,
    2019: 607.5,
    2020: 596.2,
    2021: 708.0,
    2022: 816.0,
    2023: 797.9,
    2024: 800.0,
    2025: 810.0,
}

# Standard material-of-construction multipliers relative to Carbon Steel (CS = 1.0)
MATERIAL_FACTORS: dict[str, float] = {
    "CS": 1.00,
    "CARBON_STEEL": 1.00,
    "FRP": 1.20,
    "SS304": 1.70,
    "SS316": 2.10,
    "DUPLEX": 2.40,
    "MONEL": 3.00,
    "NI_ALLOY": 3.20,
    "HASTELLOY": 3.60,
    "TI": 4.50,
    "TITANIUM": 4.50,
}

# Standard six-tenths rule scaling exponents by unit type
DEFAULT_SCALING_EXPONENTS: dict[str, float] = {
    "Absorber": 0.65,
    "Stripper": 0.65,
    "Column": 0.65,
    "HeatExchanger": 0.65,
    "Heater": 0.65,
    "Pump": 0.68,
    "Compressor": 0.77,
    "MultiStageCompressor": 0.77,
    "Flash": 0.62,
    "DirectContactCooler": 0.64,
    "WaterWash": 0.64,
    "Reclaimer": 0.65,
    "Reactor": 0.65,
    "Membrane": 0.85,
    "Valve": 0.60,
}

# Default bare-module / installation multipliers (installed_cost / purchased_cost)
DEFAULT_INSTALL_FACTORS: dict[str, float] = {
    "Absorber": 3.10,
    "Stripper": 3.10,
    "Column": 3.10,
    "HeatExchanger": 3.29,
    "Heater": 3.29,
    "Pump": 3.24,
    "Compressor": 2.75,
    "MultiStageCompressor": 2.75,
    "Flash": 3.05,
    "DirectContactCooler": 3.05,
    "WaterWash": 3.05,
    "Reclaimer": 3.10,
    "Reactor": 3.20,
    "Membrane": 2.20,
    "Valve": 2.50,
}


def get_cepci(year: int) -> float:
    """Return CEPCI for ``year`` using linear interpolation across ``CEPCI_TABLE``."""
    y = int(year)
    if y in CEPCI_TABLE:
        return float(CEPCI_TABLE[y])
    years = sorted(CEPCI_TABLE.keys())
    if y < years[0]:
        return float(CEPCI_TABLE[years[0]])
    if y > years[-1]:
        # Mild 2%/yr projection beyond latest tabulated year
        return float(CEPCI_TABLE[years[-1]] * (1.02 ** (y - years[-1])))
    for i in range(len(years) - 1):
        y0, y1 = years[i], years[i + 1]
        if y0 <= y <= y1:
            frac = (y - y0) / float(y1 - y0)
            return float(CEPCI_TABLE[y0] + frac * (CEPCI_TABLE[y1] - CEPCI_TABLE[y0]))
    return float(CEPCI_TABLE[years[-1]])


def get_material_factor(material: str | None) -> float:
    """Return standard material multiplier relative to CS = 1.0."""
    if not material:
        return 1.0
    key = str(material).strip().upper().replace(" ", "_").replace("-", "_")
    return float(MATERIAL_FACTORS.get(key, 1.0))


def escalate_cost(
    cost_USD: float,
    from_year: int,
    to_year: int,
    from_cepci: float | None = None,
    to_cepci: float | None = None,
) -> float:
    """Escalate a cost from ``from_year`` to ``to_year`` using CEPCI ratio."""
    c_from = float(from_cepci) if from_cepci is not None else get_cepci(from_year)
    c_to = float(to_cepci) if to_cepci is not None else get_cepci(to_year)
    return float(cost_USD) * (c_to / max(c_from, 1.0))


@dataclass
class EquipmentCostRecord:
    """Stored literature or vendor equipment cost reference point / fitted correlation."""

    id: str
    unit_type: str  # e.g. "Absorber", "HeatExchanger", "MultiStageCompressor"
    basis_metric: str  # e.g. "shell_volume_m3", "area_m2", "power_kW", "co2_tpd"
    reference_size: float
    reference_cost_USD: float
    reference_year: int = 2024
    reference_cepci: float | None = None
    scaling_exponent: float | None = None
    cost_basis: str = "purchased"  # "purchased" | "bare_module" | "installed"
    material: str = "CS"
    install_factor: float | None = None
    unit_name: str | None = None  # optional exact unit name binding
    size_min: float | None = None
    size_max: float | None = None
    source: str = ""
    notes: str = ""
    fit_stats: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        self.unit_type = str(self.unit_type).strip()
        self.basis_metric = str(self.basis_metric).strip()
        self.reference_size = float(self.reference_size)
        self.reference_cost_USD = float(self.reference_cost_USD)
        self.reference_year = int(self.reference_year)
        if self.reference_cepci is None:
            self.reference_cepci = get_cepci(self.reference_year)
        else:
            self.reference_cepci = float(self.reference_cepci)
        if self.scaling_exponent is None:
            self.scaling_exponent = float(DEFAULT_SCALING_EXPONENTS.get(self.unit_type, 0.65))
        else:
            self.scaling_exponent = float(self.scaling_exponent)
        basis = str(self.cost_basis or "purchased").strip().lower()
        if basis not in ("purchased", "bare_module", "installed"):
            raise ValueError(
                f"Invalid cost_basis '{self.cost_basis}'. Expected 'purchased', 'bare_module', or 'installed'."
            )
        self.cost_basis = basis
        self.material = str(self.material or "CS").strip().upper()
        if self.install_factor is None:
            self.install_factor = float(DEFAULT_INSTALL_FACTORS.get(self.unit_type, 3.0))
        else:
            self.install_factor = float(self.install_factor)
        if self.reference_size <= 0.0:
            raise ValueError("reference_size must be positive.")
        if self.reference_cost_USD <= 0.0:
            raise ValueError("reference_cost_USD must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EquipmentCostRecord:
        return cls(
            id=str(data["id"]),
            unit_type=str(data["unit_type"]),
            basis_metric=str(data["basis_metric"]),
            reference_size=float(data["reference_size"]),
            reference_cost_USD=float(data["reference_cost_USD"]),
            reference_year=int(data.get("reference_year", 2024)),
            reference_cepci=(
                float(data["reference_cepci"]) if data.get("reference_cepci") is not None else None
            ),
            scaling_exponent=(
                float(data["scaling_exponent"])
                if data.get("scaling_exponent") is not None
                else None
            ),
            cost_basis=str(data.get("cost_basis", "purchased")),
            material=str(data.get("material", "CS")),
            install_factor=(
                float(data["install_factor"]) if data.get("install_factor") is not None else None
            ),
            unit_name=str(data["unit_name"]) if data.get("unit_name") else None,
            size_min=float(data["size_min"]) if data.get("size_min") is not None else None,
            size_max=float(data["size_max"]) if data.get("size_max") is not None else None,
            source=str(data.get("source", "")),
            notes=str(data.get("notes", "")),
            fit_stats=dict(data.get("fit_stats") or {}),
        )


def get_cost_store_path(path: str | Path | None = None) -> Path:
    """Resolve persistent JSON cost store path, respecting ``CHEMSIM_COST_DB`` env override."""
    if path is not None:
        return Path(path)
    env_p = os.environ.get("CHEMSIM_COST_DB")
    if env_p:
        return Path(env_p)
    return DEFAULT_COST_STORE_PATH


def load_cost_records(path: str | Path | None = None) -> list[EquipmentCostRecord]:
    """Load all stored equipment cost records from the JSON cost databank."""
    p = get_cost_store_path(path)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("records", []) if isinstance(raw, dict) else raw
    return [EquipmentCostRecord.from_dict(item) for item in items]


def _write_cost_records(records: list[EquipmentCostRecord], path: str | Path | None = None) -> Path:
    p = get_cost_store_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "records": [r.to_dict() for r in records],
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def save_cost_record(
    record: EquipmentCostRecord | dict[str, Any],
    path: str | Path | None = None,
) -> EquipmentCostRecord:
    """Insert or update (by ``id``) an equipment cost record in the persistent store."""
    rec = record if isinstance(record, EquipmentCostRecord) else EquipmentCostRecord.from_dict(record)
    records = load_cost_records(path)
    records = [r for r in records if r.id != rec.id]
    records.append(rec)
    _write_cost_records(records, path)
    return rec


def save_cost_records(
    new_records: list[EquipmentCostRecord | dict[str, Any]],
    path: str | Path | None = None,
) -> list[EquipmentCostRecord]:
    """Batch upsert multiple equipment cost records."""
    existing = {r.id: r for r in load_cost_records(path)}
    saved: list[EquipmentCostRecord] = []
    for item in new_records:
        rec = item if isinstance(item, EquipmentCostRecord) else EquipmentCostRecord.from_dict(item)
        existing[rec.id] = rec
        saved.append(rec)
    _write_cost_records(list(existing.values()), path)
    return saved


def delete_cost_record(record_id: str, path: str | Path | None = None) -> bool:
    """Delete an equipment cost record by ``id``. Returns True if deleted."""
    records = load_cost_records(path)
    kept = [r for r in records if r.id != record_id]
    if len(kept) == len(records):
        return False
    _write_cost_records(kept, path)
    return True


def import_cost_records_csv(
    csv_text: str,
    persist: bool = True,
    path: str | Path | None = None,
) -> list[EquipmentCostRecord]:
    """Parse literature/vendor equipment cost rows from CSV text and optionally persist them.

    Expected columns (case-insensitive, flexible aliases):
    ``id``, ``unit_type``, ``basis_metric``, ``reference_size`` (or ``size``),
    ``reference_cost_USD`` (or ``cost_USD`` / ``cost``), ``reference_year`` (or ``year``),
    and optional ``scaling_exponent``, ``cost_basis``, ``material``, ``install_factor``,
    ``unit_name``, ``size_min``, ``size_max``, ``source``, ``notes``.
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    parsed: list[EquipmentCostRecord] = []
    for idx, raw_row in enumerate(reader, start=1):
        row = {str(k).strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k}
        if not row or not any(row.values()):
            continue
        unit_type = row.get("unit_type") or row.get("equipment") or row.get("type")
        basis_metric = row.get("basis_metric") or row.get("metric") or row.get("basis")
        size_val = row.get("reference_size") or row.get("size")
        cost_val = row.get("reference_cost_usd") or row.get("cost_usd") or row.get("cost")
        if not (unit_type and basis_metric and size_val and cost_val):
            raise ValueError(
                f"CSV row {idx} missing required fields (unit_type, basis_metric, reference_size, reference_cost_USD)."
            )
        rec_id = row.get("id") or f"{unit_type.lower()}_{idx}"
        year_val = int(float(row.get("reference_year") or row.get("year") or 2024))
        rec = EquipmentCostRecord(
            id=rec_id,
            unit_type=unit_type,
            basis_metric=basis_metric,
            reference_size=float(size_val),
            reference_cost_USD=float(cost_val),
            reference_year=year_val,
            reference_cepci=float(row["reference_cepci"]) if row.get("reference_cepci") else None,
            scaling_exponent=(
                float(row["scaling_exponent"]) if row.get("scaling_exponent") else None
            ),
            cost_basis=row.get("cost_basis") or "purchased",
            material=row.get("material") or "CS",
            install_factor=float(row["install_factor"]) if row.get("install_factor") else None,
            unit_name=row.get("unit_name") or None,
            size_min=float(row["size_min"]) if row.get("size_min") else None,
            size_max=float(row["size_max"]) if row.get("size_max") else None,
            source=row.get("source") or "",
            notes=row.get("notes") or "",
        )
        parsed.append(rec)

    if persist and parsed:
        save_cost_records(parsed, path=path)
    return parsed


def extrapolate_equipment_cost(
    record: EquipmentCostRecord | dict[str, Any],
    target_size: float,
    target_year: int = 2024,
    target_cepci: float | None = None,
    target_material: str | None = None,
    target_cost_basis: str = "installed",
) -> dict[str, Any]:
    """Scale and escalate a stored literature cost record to ``(target_size, target_year, target_material)``.

    Applies:
        C_scaled = C_0 * (S / S_0)^n * (CEPCI_target / CEPCI_0) * (F_M_target / F_M_0)

    Converts transparently between ``purchased`` and ``bare_module`` / ``installed``
    bases using ``record.install_factor`` and emits explicit warnings when extrapolating
    far outside the reference size range.
    """
    rec = record if isinstance(record, EquipmentCostRecord) else EquipmentCostRecord.from_dict(record)
    s_target = max(1.0e-12, float(target_size))
    size_ratio = s_target / rec.reference_size
    n_exp = float(rec.scaling_exponent or 0.65)

    c_cepci_target = float(target_cepci) if target_cepci is not None else get_cepci(target_year)
    c_cepci_ref = float(rec.reference_cepci or get_cepci(rec.reference_year))
    cepci_ratio = c_cepci_target / max(c_cepci_ref, 1.0)

    fm_ref = get_material_factor(rec.material)
    fm_target = get_material_factor(target_material) if target_material else fm_ref
    mat_ratio = fm_target / max(fm_ref, 0.1)

    scaled_in_ref_basis = rec.reference_cost_USD * (size_ratio**n_exp) * cepci_ratio * mat_ratio
    inst_fac = float(rec.install_factor or DEFAULT_INSTALL_FACTORS.get(rec.unit_type, 3.0))

    if rec.cost_basis == "purchased":
        purchased_usd = scaled_in_ref_basis
        installed_usd = purchased_usd * inst_fac
    else:
        # "bare_module" or "installed"
        installed_usd = scaled_in_ref_basis
        purchased_usd = installed_usd / max(inst_fac, 1.0)

    basis_out = str(target_cost_basis or "installed").strip().lower()
    cost_out = purchased_usd if basis_out == "purchased" else installed_usd

    # Detect extrapolation beyond safe range
    warnings: list[str] = []
    is_extrapolated = False
    if rec.size_min is not None and s_target < rec.size_min:
        is_extrapolated = True
        warnings.append(
            f"Target size ({s_target:.4g}) is below fitted/reference minimum ({rec.size_min:.4g})."
        )
    if rec.size_max is not None and s_target > rec.size_max:
        is_extrapolated = True
        warnings.append(
            f"Target size ({s_target:.4g}) exceeds fitted/reference maximum ({rec.size_max:.4g})."
        )
    if rec.size_min is None and rec.size_max is None:
        if size_ratio < 0.2 or size_ratio > 5.0:
            is_extrapolated = True
            warnings.append(
                f"Large scale extrapolation (S/S0 = {size_ratio:.2f}x outside 0.2x..5x heuristic range)."
            )

    return {
        "record_id": rec.id,
        "unit_type": rec.unit_type,
        "basis_metric": rec.basis_metric,
        "target_size": float(s_target),
        "target_year": int(target_year),
        "target_cepci": float(c_cepci_target),
        "target_material": str(target_material or rec.material).upper(),
        "cost_basis": basis_out,
        "cost_USD": float(cost_out),
        "purchased_cost_USD": float(purchased_usd),
        "installed_cost_USD": float(installed_usd),
        "scaling_exponent": float(n_exp),
        "size_ratio": float(size_ratio),
        "cepci_ratio": float(cepci_ratio),
        "material_ratio": float(mat_ratio),
        "is_extrapolated": bool(is_extrapolated),
        "extrapolation_warning": "; ".join(warnings) if warnings else None,
        "source": rec.source,
    }


def fit_cost_correlation(
    data_points: list[EquipmentCostRecord | dict[str, Any]],
    unit_type: str,
    basis_metric: str,
    target_year: int = 2024,
    target_cepci: float | None = None,
    target_material: str = "CS",
    target_cost_basis: str = "purchased",
    record_id: str | None = None,
    unit_name: str | None = None,
    source: str = "Fitted from literature cost points",
    notes: str = "",
    persist: bool = False,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit a power-law cost correlation ``C = C0 * (S / S0)^n`` from multiple literature points.

    Each entry in ``data_points`` may be an ``EquipmentCostRecord`` or a dict with
    ``size`` (or ``reference_size``), ``cost_USD`` (or ``reference_cost_USD``),
    and optional ``year`` (``reference_year``), ``cepci``, ``material``, ``cost_basis``,
    ``install_factor``, ``source``.

    All points are normalized to ``(target_year, target_material, target_cost_basis)``
    before log-log OLS regression so mixed-year / mixed-material literature datasets
    can be combined cleanly.
    """
    if len(data_points) < 2:
        raise ValueError("At least 2 data points are required to fit a cost scaling correlation.")

    c_cepci_target = float(target_cepci) if target_cepci is not None else get_cepci(target_year)
    fm_target = get_material_factor(target_material)
    basis_target = str(target_cost_basis or "purchased").strip().lower()
    if basis_target not in ("purchased", "bare_module", "installed"):
        raise ValueError(f"Invalid target_cost_basis '{target_cost_basis}'.")

    sizes: list[float] = []
    norm_costs: list[float] = []
    point_sources: list[str] = []
    default_if = float(DEFAULT_INSTALL_FACTORS.get(unit_type, 3.0))

    for pt in data_points:
        d = pt.to_dict() if isinstance(pt, EquipmentCostRecord) else dict(pt)
        s_val = float(d.get("reference_size", d.get("size", 0.0)))
        c_raw = float(d.get("reference_cost_USD", d.get("cost_USD", d.get("cost", 0.0))))
        if s_val <= 0.0 or c_raw <= 0.0:
            raise ValueError("Every cost data point must have positive size and cost_USD.")
        y_val = int(d.get("reference_year", d.get("year", target_year)))
        c_cepci_pt = float(d["reference_cepci"]) if d.get("reference_cepci") is not None else get_cepci(y_val)
        fm_pt = get_material_factor(d.get("material", target_material))
        pt_basis = str(d.get("cost_basis", basis_target)).strip().lower()
        pt_if = float(d["install_factor"]) if d.get("install_factor") is not None else default_if

        # Normalize to target year, material, and cost basis
        c_norm = c_raw * (c_cepci_target / max(c_cepci_pt, 1.0)) * (fm_target / max(fm_pt, 0.1))
        if pt_basis == "purchased" and basis_target != "purchased":
            c_norm *= pt_if
        elif pt_basis != "purchased" and basis_target == "purchased":
            c_norm /= max(pt_if, 1.0)

        sizes.append(s_val)
        norm_costs.append(c_norm)
        if d.get("source"):
            point_sources.append(str(d["source"]))

    s_arr = np.array(sizes, dtype=float)
    c_arr = np.array(norm_costs, dtype=float)
    log_s = np.log(s_arr)
    log_c = np.log(c_arr)

    if float(np.std(log_s)) < 1.0e-12:
        raise ValueError("All data points have identical sizes; cannot regress scaling exponent.")

    # OLS in log-log space: log(C) = intercept + n * log(S)
    slope, intercept = np.polyfit(log_s, log_c, 1)
    n_fit = float(slope)
    pred_log_c = intercept + slope * log_s
    pred_c = np.exp(pred_log_c)

    ss_res = float(np.sum((log_c - pred_log_c) ** 2))
    ss_tot = float(np.sum((log_c - float(np.mean(log_c))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1.0e-15 else 1.0
    rel_errs = np.abs(pred_c - c_arr) / np.maximum(c_arr, 1.0e-12) * 100.0
    aard_pct = float(np.mean(rel_errs))
    max_err_pct = float(np.max(rel_errs))

    # Anchor reference point at geometric mean size for optimal conditioning
    s0 = float(math.exp(float(np.mean(log_s))))
    c0 = float(math.exp(intercept + slope * math.log(s0)))

    rec_id = record_id or f"fitted_{unit_type.lower()}_{basis_metric.lower()}"
    merged_source = source or "; ".join(sorted(set(point_sources)))
    fit_stats = {
        "n_points": len(sizes),
        "r2": r2,
        "aard_pct": aard_pct,
        "max_rel_error_pct": max_err_pct,
        "coeff_a": float(math.exp(intercept)),
    }
    fitted_record = EquipmentCostRecord(
        id=rec_id,
        unit_type=unit_type,
        basis_metric=basis_metric,
        reference_size=s0,
        reference_cost_USD=c0,
        reference_year=target_year,
        reference_cepci=c_cepci_target,
        scaling_exponent=n_fit,
        cost_basis=basis_target,
        material=target_material,
        install_factor=default_if,
        unit_name=unit_name,
        size_min=float(np.min(s_arr)),
        size_max=float(np.max(s_arr)),
        source=merged_source,
        notes=notes,
        fit_stats=fit_stats,
    )

    if persist:
        save_cost_record(fitted_record, path=path)

    return {
        "record": fitted_record.to_dict(),
        "scaling_exponent": n_fit,
        "reference_size": s0,
        "reference_cost_USD": c0,
        "r2": r2,
        "aard_pct": aard_pct,
        "max_rel_error_pct": max_err_pct,
        "persisted": bool(persist),
        "residuals": [
            {
                "size": float(s_arr[i]),
                "normalized_cost_USD": float(c_arr[i]),
                "predicted_cost_USD": float(pred_c[i]),
                "rel_error_pct": float(rel_errs[i]),
            }
            for i in range(len(sizes))
        ],
    }


def extrapolate_from_store(
    unit_type: str,
    basis_metric: str,
    target_size: float,
    target_year: int = 2024,
    target_cepci: float | None = None,
    target_material: str | None = None,
    target_cost_basis: str = "installed",
    unit_name: str | None = None,
    auto_fit_multiple: bool = True,
    path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Lookup stored literature cost records for ``(unit_type, basis_metric)`` and extrapolate.

    Resolution priority:
    1. Exact ``unit_name`` + ``basis_metric`` match
    2. Matching ``unit_type`` + ``basis_metric`` records:
       - If >= 2 raw points exist with distinct sizes and ``auto_fit_multiple=True``,
         automatically regresses a power-law correlation across all matching literature
         records and extrapolates from the fitted curve.
       - Otherwise extrapolates from the closest-size matching record.
    Returns ``None`` if no matching record exists in the store.
    """
    records = load_cost_records(path)
    if not records:
        return None

    # 1. Exact unit_name binding
    if unit_name:
        exact = [
            r
            for r in records
            if r.unit_name == unit_name and r.basis_metric == basis_metric
        ]
        if exact:
            best = min(exact, key=lambda r: abs(math.log(max(target_size, 1e-12) / r.reference_size)))
            out = extrapolate_equipment_cost(
                best,
                target_size=target_size,
                target_year=target_year,
                target_cepci=target_cepci,
                target_material=target_material,
                target_cost_basis=target_cost_basis,
            )
            out["model_mode"] = "custom_unit_binding"
            return out

    # 2. Matching unit_type + basis_metric
    matches = [
        r
        for r in records
        if r.unit_type == unit_type
        and r.basis_metric == basis_metric
        and not r.unit_name
    ]
    if not matches:
        return None

    # Prefer an already-fitted correlation record if present and user didn't add multiple raw points
    fitted_recs = [r for r in matches if r.fit_stats]
    raw_recs = [r for r in matches if not r.fit_stats]

    if auto_fit_multiple and len(raw_recs) >= 2:
        distinct_sizes = {round(r.reference_size, 9) for r in raw_recs}
        if len(distinct_sizes) >= 2:
            fit_res = fit_cost_correlation(
                raw_recs,
                unit_type=unit_type,
                basis_metric=basis_metric,
                target_year=target_year,
                target_cepci=target_cepci,
                target_material=target_material or raw_recs[0].material,
                target_cost_basis="purchased",
                record_id=f"auto_fit_{unit_type.lower()}_{basis_metric.lower()}",
                source="; ".join(sorted({r.source for r in raw_recs if r.source})) or "Multi-record literature fit",
                persist=False,
            )
            out = extrapolate_equipment_cost(
                fit_res["record"],
                target_size=target_size,
                target_year=target_year,
                target_cepci=target_cepci,
                target_material=target_material,
                target_cost_basis=target_cost_basis,
            )
            out["model_mode"] = "custom_auto_fit"
            out["fit_stats"] = {
                "n_points": len(raw_recs),
                "r2": fit_res["r2"],
                "aard_pct": fit_res["aard_pct"],
            }
            return out

    pool = fitted_recs if fitted_recs else matches
    best = min(pool, key=lambda r: abs(math.log(max(target_size, 1e-12) / r.reference_size)))
    out = extrapolate_equipment_cost(
        best,
        target_size=target_size,
        target_year=target_year,
        target_cepci=target_cepci,
        target_material=target_material,
        target_cost_basis=target_cost_basis,
    )
    out["model_mode"] = "custom_fitted_record" if best.fit_stats else "custom_single_record"
    return out
