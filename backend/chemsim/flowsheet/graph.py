"""Flowsheet graph representation, Tarjan SCC detection, and tear-stream selection."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo import canonical_property_package_name
from chemsim.units.base import UnitOperation


@dataclass
class Connection:
    """Directed material stream connection between two unit operation ports."""

    stream_name: str
    from_unit: str
    from_port: str
    to_unit: str
    to_port: str
    is_tear: bool = False


@dataclass
class EnergyConnection:
    """Directed energy (heat duty or shaft work) stream linking two unit operations."""

    stream_name: str
    from_unit: str
    to_unit: str
    kind: str = "heat"  # "heat" | "work"
    scale: float = 1.0  # e.g., -1.0 to route cooling duty (-Q) as positive heating (+Q)
    source_key: str | None = None  # optional result key on from_unit (e.g. "duty_W", "Q_cond_W", "work_W")


@dataclass
class SCCBlock:
    """Execution block representing a single acyclic unit or a cyclic recycle loop."""

    units: list[str]
    is_cycle: bool
    tear_connections: list[Connection] = field(default_factory=list)
    ordered_units: list[str] = field(default_factory=list)


class Flowsheet:
    """Container for units, stream connections, boundary feeds, and diagram layout."""

    def __init__(
        self,
        name: str = "Flowsheet",
        chemical_system_id: str = "MEA_CO2",
        property_package: str = "kent_eisenberg",
    ) -> None:
        self.name = name
        self.chemical_system_id = chemical_system_id
        self.property_package = property_package
        self.units: dict[str, UnitOperation] = {}
        self.connections: list[Connection] = []
        self.energy_connections: list[EnergyConnection] = []
        self.feed_streams: dict[str, MaterialStream] = {}
        self.tear_guesses: dict[str, MaterialStream] = {}
        self.layout: dict[str, dict[str, float]] = {}

    def add_unit(
        self,
        unit: UnitOperation,
        x: float = 0.0,
        y: float = 0.0,
        property_package: str | None = None,
    ) -> UnitOperation:
        """Register a unit operation and its PFD canvas coordinates."""
        if property_package is not None:
            unit.property_package = canonical_property_package_name(property_package)
        elif unit.property_package is not None:
            unit.property_package = canonical_property_package_name(unit.property_package)
        self.units[unit.name] = unit
        self.layout[unit.name] = {"x": float(x), "y": float(y)}
        return unit

    def get_unit_property_package(self, unit_name: str) -> str:
        """Return canonical property package name active for ``unit_name``."""
        unit = self.units[unit_name]
        raw = unit.property_package if unit.property_package else self.property_package
        return canonical_property_package_name(raw)

    def set_unit_property_package(
        self, unit_name: str, property_package: str | None
    ) -> None:
        """Override (or clear with ``None``) the property package for a single unit."""
        if unit_name not in self.units:
            raise KeyError(f"Unknown unit '{unit_name}'.")
        self.units[unit_name].property_package = (
            canonical_property_package_name(property_package)
            if property_package is not None
            else None
        )

    def set_section_property_package(
        self, unit_names: Iterable[str], property_package: str | None
    ) -> None:
        """Assign a property package override to a group (section) of units."""
        for uname in unit_names:
            self.set_unit_property_package(uname, property_package)

    def connect(
        self,
        stream_name: str,
        from_unit: str,
        from_port: str,
        to_unit: str,
        to_port: str,
        is_tear: bool = False,
    ) -> Connection:
        """Create a directed stream connection between two unit operations."""
        conn = Connection(
            stream_name=stream_name,
            from_unit=from_unit,
            from_port=from_port,
            to_unit=to_unit,
            to_port=to_port,
            is_tear=is_tear,
        )
        self.connections.append(conn)
        return conn

    def connect_energy(
        self,
        stream_name: str,
        from_unit: str,
        to_unit: str,
        kind: str = "heat",
        scale: float = 1.0,
        source_key: str | None = None,
    ) -> EnergyConnection:
        """Create a directed energy/work stream connection between two unit operations."""
        k = str(kind or "heat").strip().lower()
        if k not in ("heat", "work"):
            raise ValueError(f"Unsupported energy stream kind '{kind}'. Use 'heat' or 'work'.")
        ec = EnergyConnection(
            stream_name=stream_name,
            from_unit=from_unit,
            to_unit=to_unit,
            kind=k,
            scale=float(scale),
            source_key=source_key,
        )
        self.energy_connections.append(ec)
        return ec

    def set_tear_guess(self, stream_name: str, guess: MaterialStream) -> None:
        """Provide an initial guess for a tear stream."""
        self.tear_guesses[stream_name] = guess

    def tarjan_sccs(self) -> list[list[str]]:
        """Compute Strongly Connected Components in source-to-sink topological order."""
        adj: dict[str, list[str]] = {u: [] for u in self.units}
        for c in self.connections:
            if c.from_unit in self.units and c.to_unit in self.units:
                adj[c.from_unit].append(c.to_unit)
        for ec in self.energy_connections:
            if ec.from_unit in self.units and ec.to_unit in self.units:
                adj[ec.from_unit].append(ec.to_unit)

        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        sccs_rev: list[list[str]] = []

        def strongconnect(node: str) -> None:
            nonlocal index_counter
            indices[node] = index_counter
            lowlink[node] = index_counter
            index_counter += 1
            stack.append(node)
            on_stack.add(node)

            for nbr in adj[node]:
                if nbr not in indices:
                    strongconnect(nbr)
                    lowlink[node] = min(lowlink[node], lowlink[nbr])
                elif nbr in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nbr])

            if lowlink[node] == indices[node]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == node:
                        break
                sccs_rev.append(comp)

        for u in self.units:
            if u not in indices:
                strongconnect(u)

        # Reverse Tarjan post-order to obtain source -> sink topological order
        return list(reversed(sccs_rev))

    def _topo_sort_subset(
        self, unit_names: list[str], active_conns: list[Connection]
    ) -> list[str] | None:
        """Return topological order of unit_names under active_conns, or None if cyclic."""
        unit_set = set(unit_names)
        in_deg: dict[str, int] = {u: 0 for u in unit_names}
        adj: dict[str, list[str]] = defaultdict(list)
        for c in active_conns:
            if c.from_unit in unit_set and c.to_unit in unit_set:
                adj[c.from_unit].append(c.to_unit)
                in_deg[c.to_unit] += 1

        q: deque[str] = deque(u for u in unit_names if in_deg[u] == 0)
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)

        return order if len(order) == len(unit_names) else None

    def _select_tear_edges(
        self, scc_units: list[str], internal_conns: list[Connection]
    ) -> tuple[list[Connection], list[str]]:
        """Select minimal tear connections to turn an SCC into an acyclic DAG."""
        # First honor user-flagged tear streams
        tears: list[Connection] = [c for c in internal_conns if c.is_tear]
        remaining = [c for c in internal_conns if not c.is_tear]
        order = self._topo_sort_subset(scc_units, remaining)
        if order is not None:
            return tears, order

        # Rank candidate edges: prefer breaking outer loop at Absorber/Column liquid_feed
        # and inner HX loop at HeatExchanger hot_in rather than starving Stripper feeds
        def edge_score(conn: Connection) -> int:
            u_to = self.units.get(conn.to_unit)
            u_from = self.units.get(conn.from_unit)
            score = 0
            if u_to is not None and u_to.unit_type in ("Absorber", "Column"):
                score += 12
            if u_to is not None and u_to.unit_type == "HeatExchanger" and conn.to_port == "hot_in":
                score += 10
            if u_to is not None and u_to.unit_type == "Stripper":
                score -= 10
            if conn.to_port == "liquid_feed":
                score += 5
            if u_from is not None and u_from.unit_type in ("Heater", "SolventMakeup"):
                score += 3
            return score

        # Greedily remove back-edges detected by DFS until acyclic
        candidates = sorted(remaining, key=edge_score, reverse=True)
        while True:
            order = self._topo_sort_subset(scc_units, remaining)
            if order is not None:
                return tears, order
            # Find an edge participating in a cycle (preferring highest-scored edge)
            removed = False
            for cand in candidates:
                if cand not in remaining:
                    continue
                trial = [c for c in remaining if c is not cand]
                if self._topo_sort_subset(scc_units, trial) is not None:
                    tears.append(cand)
                    remaining = trial
                    removed = True
                    break
            if not removed:
                # Remove highest-scored remaining edge and continue
                for cand in candidates:
                    if cand in remaining:
                        tears.append(cand)
                        remaining = [c for c in remaining if c is not cand]
                        break

    def build_execution_plan(self) -> list[SCCBlock]:
        """Decompose the flowsheet into topologically ordered SCC blocks."""
        sccs = self.tarjan_sccs()
        plan: list[SCCBlock] = []
        for scc in sccs:
            scc_set = set(scc)
            internal_conns = [
                c
                for c in self.connections
                if c.from_unit in scc_set and c.to_unit in scc_set
            ]
            has_self_loop = any(c.from_unit == c.to_unit for c in internal_conns)
            if len(scc) == 1 and not has_self_loop:
                plan.append(
                    SCCBlock(
                        units=list(scc),
                        is_cycle=False,
                        tear_connections=[],
                        ordered_units=list(scc),
                    )
                )
            else:
                tears, order = self._select_tear_edges(scc, internal_conns)
                plan.append(
                    SCCBlock(
                        units=list(scc),
                        is_cycle=True,
                        tear_connections=tears,
                        ordered_units=order,
                    )
                )
        return plan

    def to_dict(self) -> dict[str, Any]:
        """Serialize flowsheet topology and unit specs to plain dict."""
        from chemsim.flowsheet.serialization import flowsheet_to_dict

        return flowsheet_to_dict(self)
