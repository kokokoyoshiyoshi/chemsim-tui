"""Bidirectional JSON serialization for Flowsheet objects."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.flowsheet.graph import Connection, Flowsheet
from chemsim.units import UNIT_CLASSES


def _stream_to_dict(s: MaterialStream) -> dict[str, Any]:
    return {
        "name": s.name,
        "T": float(s.T),
        "P": float(s.P),
        "molar_flows": {k: float(v) for k, v in s.molar_flows.items()},
    }


def _stream_from_dict(d: dict[str, Any]) -> MaterialStream:
    return MaterialStream(
        name=str(d["name"]),
        T=float(d["T"]),
        P=float(d["P"]),
        molar_flows={k: float(v) for k, v in d.get("molar_flows", {}).items()},
    )


def flowsheet_to_dict(fs: Flowsheet) -> dict[str, Any]:
    """Serialize a Flowsheet to a JSON-compatible dictionary."""
    units_list = []
    for uname, unit in fs.units.items():
        pos = fs.layout.get(uname, {"x": 0.0, "y": 0.0})
        u_entry: dict[str, Any] = {
            "name": unit.name,
            "unit_type": unit.unit_type,
            "inlet_ports": list(unit.inlet_ports),
            "outlet_ports": list(unit.outlet_ports),
            "params": dict(unit.params),
            "position": {"x": float(pos.get("x", 0.0)), "y": float(pos.get("y", 0.0))},
        }
        if unit.property_package is not None:
            u_entry["property_package"] = unit.property_package
        units_list.append(u_entry)

    conns_list = [
        {
            "stream_name": c.stream_name,
            "from_unit": c.from_unit,
            "from_port": c.from_port,
            "to_unit": c.to_unit,
            "to_port": c.to_port,
            "is_tear": bool(c.is_tear),
        }
        for c in fs.connections
    ]

    out: dict[str, Any] = {
        "name": fs.name,
        "chemical_system_id": fs.chemical_system_id,
        "property_package": fs.property_package,
        "units": units_list,
        "connections": conns_list,
        "feed_streams": {k: _stream_to_dict(v) for k, v in fs.feed_streams.items()},
        "tear_guesses": {k: _stream_to_dict(v) for k, v in fs.tear_guesses.items()},
    }
    if fs.energy_connections:
        out["energy_connections"] = [
            {
                "stream_name": ec.stream_name,
                "from_unit": ec.from_unit,
                "to_unit": ec.to_unit,
                "kind": ec.kind,
                "scale": float(ec.scale),
                **({"source_key": ec.source_key} if ec.source_key else {}),
            }
            for ec in fs.energy_connections
        ]
    return out


def flowsheet_from_dict(data: dict[str, Any]) -> Flowsheet:
    """Reconstruct a Flowsheet instance from a serialized dictionary."""
    fs = Flowsheet(
        name=str(data.get("name", "Custom Flowsheet")),
        chemical_system_id=str(data.get("chemical_system_id", "MEA_CO2")),
        property_package=str(data.get("property_package", "kent_eisenberg")),
    )

    for u_data in data.get("units", []):
        u_type = str(u_data["unit_type"])
        if u_type not in UNIT_CLASSES:
            raise ValueError(f"Unknown unit_type '{u_type}'.")
        cls = UNIT_CLASSES[u_type]
        unit = cls(name=str(u_data["name"]), params=dict(u_data.get("params", {})))
        u_pkg = u_data.get("property_package")
        pos = u_data.get("position", {})
        fs.add_unit(
            unit,
            x=float(pos.get("x", 0.0)),
            y=float(pos.get("y", 0.0)),
            property_package=str(u_pkg) if u_pkg else None,
        )

    for c_data in data.get("connections", []):
        fs.connect(
            stream_name=str(c_data["stream_name"]),
            from_unit=str(c_data["from_unit"]),
            from_port=str(c_data["from_port"]),
            to_unit=str(c_data["to_unit"]),
            to_port=str(c_data["to_port"]),
            is_tear=bool(c_data.get("is_tear", False)),
        )

    for ec_data in data.get("energy_connections", []):
        fs.connect_energy(
            stream_name=str(ec_data["stream_name"]),
            from_unit=str(ec_data["from_unit"]),
            to_unit=str(ec_data["to_unit"]),
            kind=str(ec_data.get("kind", "heat")),
            scale=float(ec_data.get("scale", 1.0)),
            source_key=ec_data.get("source_key"),
        )

    for k, s_data in data.get("feed_streams", {}).items():
        fs.feed_streams[k] = _stream_from_dict(s_data)

    for k, g_data in data.get("tear_guesses", {}).items():
        fs.set_tear_guess(k, _stream_from_dict(g_data))

    return fs
