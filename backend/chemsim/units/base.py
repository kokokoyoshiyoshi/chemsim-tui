"""Base unit operation interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage


class UnitOperation(ABC):
    """Abstract base class for all flowsheet unit operations."""

    unit_type: str = "Unit"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        self.name = name
        self.params: dict[str, Any] = dict(params or {})
        # Allow optional property_package override via argument or params dict
        pkg_override = property_package
        if pkg_override is None and "property_package" in self.params:
            raw_pkg = self.params.pop("property_package")
            pkg_override = str(raw_pkg) if raw_pkg else None
        self.property_package: str | None = (
            str(pkg_override).strip() if pkg_override else None
        )
        self.results: dict[str, Any] = {}
        self.warnings: list[str] = []

    @property
    @abstractmethod
    def inlet_ports(self) -> list[str]:
        """Supported inlet port names."""

    @property
    @abstractmethod
    def outlet_ports(self) -> list[str]:
        """Supported outlet port names."""

    @abstractmethod
    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        """Execute the unit operation model given inlet streams and property package."""

    def reset_diagnostics(self) -> None:
        """Clear previous run results and warnings."""
        self.results = {}
        self.warnings = []

    def to_dict(self) -> dict[str, Any]:
        """Serialize unit metadata, parameters, and computed results."""
        data: dict[str, Any] = {
            "name": self.name,
            "unit_type": self.unit_type,
            "inlet_ports": list(self.inlet_ports),
            "outlet_ports": list(self.outlet_ports),
            "params": dict(self.params),
            "results": dict(self.results),
            "warnings": list(self.warnings),
        }
        if self.property_package is not None:
            data["property_package"] = self.property_package
        return data
