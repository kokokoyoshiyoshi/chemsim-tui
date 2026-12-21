"""Sequential-Modular flowsheet solver with Wegstein and Anderson tear-stream acceleration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chemsim.core.components import get_component
from chemsim.core.stream import MaterialStream
from chemsim.core.units import C_to_K, GJ_per_tCO2, W_to_kW, W_to_MW, bar_to_Pa
from chemsim.flowsheet.graph import Connection, Flowsheet
from chemsim.thermo import (
    PropertyPackage,
    canonical_property_package_name,
    check_flowsheet_phase_hazards,
    create_property_package,
    get_system,
)


@dataclass
class SimulationResult:
    """Complete output of a flowsheet simulation run."""

    converged: bool
    iterations: int
    max_rel_error: float
    convergence_history: list[dict[str, Any]] = field(default_factory=list)
    streams: dict[str, MaterialStream] = field(default_factory=dict)
    unit_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    unit_warnings: dict[str, list[str]] = field(default_factory=dict)
    tear_streams: list[str] = field(default_factory=list)
    mass_balance: dict[str, Any] = field(default_factory=dict)
    energy_balance: dict[str, Any] = field(default_factory=dict)
    kpis: dict[str, Any] = field(default_factory=dict)
    unit_property_packages: dict[str, str] = field(default_factory=dict)
    energy_streams: dict[str, dict[str, Any]] = field(default_factory=dict)
    phase_hazards: dict[str, Any] = field(default_factory=dict)


class FlowsheetSolver:
    """Solves acyclic and cyclic chemical absorption flowsheets.

    Supports ``acceleration`` modes:
    - ``"auto"`` (default): Uses Anderson Acceleration for multi-tear blocks, and starts
      with bounded Wegstein for single-tear blocks with automatic fallback to Anderson
      Acceleration if Wegstein stagnates or oscillates.
    - ``"wegstein"``: Classic bounded Wegstein scalar acceleration.
    - ``"anderson"``: Scale-normalized Type-II Anderson Acceleration (DIIS).
    """

    def __init__(
        self,
        flowsheet: Flowsheet,
        max_iter: int = 50,
        tol: float = 1.0e-6,
        acceleration: str = "auto",
        anderson_m: int = 5,
        anderson_beta: float = 0.85,
    ) -> None:
        self.flowsheet = flowsheet
        self.max_iter = max_iter
        self.tol = tol
        acc = str(acceleration or "auto").strip().lower()
        if acc not in ("auto", "wegstein", "anderson"):
            raise ValueError(
                f"Unknown acceleration '{acceleration}'. Expected 'auto', 'wegstein', or 'anderson'."
            )
        self.acceleration = acc
        self.anderson_m = max(1, int(anderson_m))
        self.anderson_beta = max(0.1, min(1.0, float(anderson_beta)))
        self.system = get_system(flowsheet.chemical_system_id)
        default_pkg = canonical_property_package_name(flowsheet.property_package)
        self.thermo = create_property_package(self.system, default_pkg)
        self._thermo_cache: dict[str, PropertyPackage] = {default_pkg: self.thermo}
        # Tracks (unit_name, port_name) -> enthalpy jump [W] across property-package boundaries
        self._boundary_enthalpy_offsets: dict[tuple[str, str], float] = {}
        self._energy_streams: dict[str, dict[str, Any]] = {}

    def _get_thermo(self, package_name: str) -> PropertyPackage:
        """Return cached PropertyPackage instance for the given canonical package name."""
        canon = canonical_property_package_name(package_name)
        pkg = self._thermo_cache.get(canon)
        if pkg is None:
            pkg = create_property_package(self.system, canon)
            self._thermo_cache[canon] = pkg
        return pkg

    def _get_unit_thermo(self, unit_name: str) -> tuple[str, PropertyPackage]:
        """Return ``(canonical_package_name, PropertyPackage)`` for ``unit_name``."""
        pkg_name = self.flowsheet.get_unit_property_package(unit_name)
        return pkg_name, self._get_thermo(pkg_name)

    @staticmethod
    def _anderson_step(
        x_hist: list[np.ndarray],
        f_hist: list[np.ndarray],
        beta: float,
        reg: float = 1.0e-10,
    ) -> np.ndarray:
        """Compute scale-normalized Type-II Anderson Acceleration update."""
        x_k = x_hist[-1]
        f_k = f_hist[-1]
        m = len(x_hist) - 1
        if m <= 0:
            return x_k + beta * f_k

        # Scale vector so T [K], P [Pa], and molar flows [mol/s] have balanced weights
        scale = np.maximum(1.0, np.abs(x_k))
        dF_scaled = np.column_stack(
            [(f_hist[j + 1] - f_hist[j]) / scale for j in range(m)]
        )
        dF_raw = np.column_stack([f_hist[j + 1] - f_hist[j] for j in range(m)])
        dX = np.column_stack([x_hist[j + 1] - x_hist[j] for j in range(m)])
        fk_scaled = f_k / scale

        gram = dF_scaled.T @ dF_scaled
        diag_scale = max(float(np.max(np.diag(gram))), 1.0e-12)
        gram_reg = gram + (reg * diag_scale) * np.eye(m)
        rhs = dF_scaled.T @ fk_scaled
        try:
            gamma = np.linalg.solve(gram_reg, rhs)
        except np.linalg.LinAlgError:
            gamma, *_ = np.linalg.lstsq(dF_scaled, fk_scaled, rcond=None)

        # Guard against wild extrapolation coefficients
        if not np.all(np.isfinite(gamma)) or float(np.linalg.norm(gamma)) > 20.0:
            return x_k + min(beta, 0.5) * f_k

        x_bar = x_k - dX @ gamma
        f_bar = f_k - dF_raw @ gamma
        return x_bar + beta * f_bar

    def _vectorize_tears(
        self, tear_conns: list[Connection], stream_map: dict[str, MaterialStream]
    ) -> np.ndarray:
        comps = self.system.components
        parts: list[float] = []
        for tc in tear_conns:
            s = stream_map[tc.stream_name]
            parts.append(float(s.T))
            parts.append(float(s.P))
            for c in comps:
                parts.append(max(0.0, float(s.molar_flows.get(c, 0.0))))
        return np.array(parts, dtype=float)

    def _apply_vector_to_tears(
        self,
        vec: np.ndarray,
        tear_conns: list[Connection],
        stream_map: dict[str, MaterialStream],
    ) -> None:
        comps = self.system.components
        stride = 2 + len(comps)
        for idx, tc in enumerate(tear_conns):
            off = idx * stride
            T_val = max(250.0, min(550.0, float(vec[off])))
            P_val = max(1000.0, float(vec[off + 1]))
            flows = {c: max(0.0, float(vec[off + 2 + i])) for i, c in enumerate(comps)}
            s = MaterialStream(name=tc.stream_name, T=T_val, P=P_val, molar_flows=flows)
            _, tear_thermo = self._get_unit_thermo(tc.from_unit)
            tear_thermo.update_stream(s)
            stream_map[tc.stream_name] = s

    def _compute_rel_error(
        self,
        x_vec: np.ndarray,
        g_vec: np.ndarray,
        tear_conns: list[Connection],
    ) -> float:
        comps = self.system.components
        stride = 2 + len(comps)
        max_err = 0.0
        for idx in range(len(tear_conns)):
            off = idx * stride
            t_err = abs(g_vec[off] - x_vec[off]) / max(abs(x_vec[off]), 1.0)
            p_err = abs(g_vec[off + 1] - x_vec[off + 1]) / max(abs(x_vec[off + 1]), 1.0)
            max_err = max(max_err, t_err, p_err)
            tot_flow = float(np.sum(g_vec[off + 2 : off + stride]))
            floor = max(1.0e-3 * tot_flow, 1.0e-5)
            for i in range(len(comps)):
                val_g = g_vec[off + 2 + i]
                val_x = x_vec[off + 2 + i]
                denom = max(floor, abs(val_x), abs(val_g))
                max_err = max(max_err, abs(val_g - val_x) / denom)
        return float(max_err)

    def _execute_unit(
        self, unit_name: str, stream_map: dict[str, MaterialStream]
    ) -> None:
        unit = self.flowsheet.units[unit_name]
        unit_pkg, unit_thermo = self._get_unit_thermo(unit_name)
        raw_inlets: dict[str, MaterialStream] = {}
        for conn in self.flowsheet.connections:
            if conn.to_unit == unit_name and conn.stream_name in stream_map:
                raw_inlets[conn.to_port] = stream_map[conn.stream_name]

        # Also check direct boundary feeds keyed as "<unit_name>:<port>"
        for feed_key, f_stream in self.flowsheet.feed_streams.items():
            if ":" in feed_key:
                u_target, p_target = feed_key.split(":", 1)
                if u_target == unit_name:
                    raw_inlets[p_target] = f_stream

        # Allow SetBlock to reference an existing stream by name via params["ref_stream"]
        if unit.unit_type == "Set" and "ref" not in raw_inlets:
            ref_name = unit.params.get("ref_stream")
            if ref_name and str(ref_name) in stream_map:
                raw_inlets["ref"] = stream_map[str(ref_name)]

        # Resolve incoming Energy / Work streams before solving this unit
        incoming_ec = [ec for ec in self.flowsheet.energy_connections if ec.to_unit == unit_name]
        linked_heat_w = 0.0
        linked_work_w = 0.0
        has_heat_link = False
        has_work_link = False
        for ec in incoming_ec:
            src_unit = self.flowsheet.units.get(ec.from_unit)
            if src_unit is None:
                continue
            key = ec.source_key or ("duty_W" if ec.kind == "heat" else "work_W")
            raw_val = float(src_unit.results.get(key, 0.0))
            val = raw_val * float(ec.scale)
            self._energy_streams[ec.stream_name] = {
                "stream_name": ec.stream_name,
                "from_unit": ec.from_unit,
                "to_unit": ec.to_unit,
                "kind": ec.kind,
                "scale": float(ec.scale),
                "source_key": key,
                "power_W": float(val),
                "power_kW": float(val * 1.0e-3),
            }
            if ec.kind == "heat":
                linked_heat_w += val
                has_heat_link = True
            elif ec.kind == "work":
                linked_work_w += val
                has_work_link = True

        if has_heat_link:
            if unit.unit_type == "Heater":
                unit.params["spec"] = "duty"
                unit.params["duty"] = float(linked_heat_w)
            elif unit.unit_type == "Flash":
                unit.params["spec"] = "PQ"
                unit.params["duty"] = float(linked_heat_w)
            elif unit.unit_type in ("Stripper", "Column") and unit.params.get("has_reboiler"):
                unit.params["reboiler_spec"] = "duty"
                unit.params["reboiler_duty"] = max(0.0, float(linked_heat_w))

        # Re-flash inlet streams when crossing a property-package section boundary
        # (T, P, molar_flows are preserved; enthalpy reference jump is tracked for global balance).
        # Product sinks without an explicit override inherit their inlet stream's package untouched.
        inlets: dict[str, MaterialStream] = {}
        is_passthrough_product = unit.unit_type == "Product" and unit.property_package is None
        for port, s_in in raw_inlets.items():
            if (
                not is_passthrough_product
                and s_in.property_package
                and s_in.property_package != unit_pkg
            ):
                s_re = s_in.copy()
                unit_thermo.update_stream(s_re)
                self._boundary_enthalpy_offsets[(unit_name, port)] = float(
                    s_re.enthalpy - s_in.enthalpy
                )
                inlets[port] = s_re
            else:
                self._boundary_enthalpy_offsets.pop((unit_name, port), None)
                inlets[port] = s_in

        outlets = unit.solve(inlets, unit_thermo)
        if has_heat_link:
            unit.results["linked_heat_W"] = float(linked_heat_w)
        if has_work_link:
            unit.results["linked_work_W"] = float(linked_work_w)

        # Apply CalculatorBlock downstream unit parameter bindings if configured
        if unit.unit_type == "Calculator":
            computed = unit.results.get("computed", {}) or {}
            for binding in unit.params.get("set_unit_params") or []:
                t_unit_name = str(binding.get("unit", ""))
                t_param = str(binding.get("param", ""))
                t_var = str(binding.get("var", ""))
                if t_unit_name in self.flowsheet.units and t_var in computed and t_param:
                    self.flowsheet.units[t_unit_name].params[t_param] = float(computed[t_var])

        if is_passthrough_product and "in" in inlets and inlets["in"].property_package:
            unit.results["property_package"] = inlets["in"].property_package
        else:
            unit.results["property_package"] = unit_pkg
        for port, out_stream in outlets.items():
            if out_stream.property_package is None:
                out_stream.property_package = unit_pkg
            matched_conns = [
                c
                for c in self.flowsheet.connections
                if c.from_unit == unit_name and c.from_port == port
            ]
            if matched_conns:
                for c in matched_conns:
                    s_named = out_stream.copy(new_name=c.stream_name)
                    stream_map[c.stream_name] = s_named
            else:
                default_name = f"{unit_name}.{port}"
                s_named = out_stream.copy(new_name=default_name)
                stream_map[default_name] = s_named

    def solve(self) -> SimulationResult:
        """Run Sequential-Modular flowsheet simulation and compute global balances & KPIs."""
        stream_map: dict[str, MaterialStream] = {}
        self._boundary_enthalpy_offsets.clear()
        self._energy_streams.clear()

        # Initialize direct boundary feeds and tear guesses
        for key, stream in self.flowsheet.feed_streams.items():
            s_copy = stream.copy()
            self.thermo.update_stream(s_copy)
            stream_map[s_copy.name] = s_copy
            if key != s_copy.name:
                self.flowsheet.feed_streams[key] = s_copy

        for stream_name, guess in self.flowsheet.tear_guesses.items():
            g_copy = guess.copy(new_name=stream_name)
            self.thermo.update_stream(g_copy)
            stream_map[stream_name] = g_copy

        plan = self.flowsheet.build_execution_plan()
        all_converged = True
        total_iters = 0
        final_err = 0.0
        history: list[dict[str, Any]] = []
        tear_names: list[str] = []

        for block in plan:
            if not block.is_cycle:
                for uname in block.ordered_units:
                    self._execute_unit(uname, stream_map)
                continue

            tear_conns = block.tear_connections
            tear_names.extend(tc.stream_name for tc in tear_conns)

            # Ensure every tear stream has an initial guess
            seed_stream = next(
                (s for s in self.flowsheet.tear_guesses.values()), None
            )
            for tc in tear_conns:
                if tc.stream_name not in stream_map:
                    if seed_stream is not None:
                        default_flows = dict(seed_stream.molar_flows)
                    else:
                        default_flows = {c: 0.0 for c in self.system.components}
                        default_flows["H2O"] = 350.0
                        if self.system.primary_amine:
                            default_flows[self.system.primary_amine] = 45.0
                    is_hot = tc.to_port == "hot_in"
                    g = MaterialStream(
                        name=tc.stream_name,
                        T=C_to_K(118.0 if is_hot else 40.0),
                        P=bar_to_Pa(2.20 if is_hot else 1.10),
                        molar_flows=default_flows,
                    )
                    self.thermo.update_stream(g)
                    stream_map[tc.stream_name] = g

            x_curr = self._vectorize_tears(tear_conns, stream_map)
            x_prev: np.ndarray | None = None
            g_prev: np.ndarray | None = None
            prev_err = 1.0e9
            block_converged = False
            comps = self.system.components

            # Select active acceleration strategy for this recycle block
            use_anderson = (
                self.acceleration == "anderson"
                or (self.acceleration == "auto" and len(tear_conns) > 1)
            )
            and_x_hist: list[np.ndarray] = []
            and_f_hist: list[np.ndarray] = []
            slow_wegstein_count = 0

            for it in range(1, self.max_iter + 1):
                total_iters = it
                self._apply_vector_to_tears(x_curr, tear_conns, stream_map)

                for uname in block.ordered_units:
                    self._execute_unit(uname, stream_map)

                g_curr = self._vectorize_tears(tear_conns, stream_map)
                err = self._compute_rel_error(x_curr, g_curr, tear_conns)
                final_err = err

                primary_tear = stream_map[tear_conns[0].stream_name]
                history.append(
                    {
                        "iteration": it,
                        "max_rel_error": float(err),
                        "tear_T_C": float(primary_tear.T - 273.15),
                        "tear_co2_loading": primary_tear.co2_loading,
                        "method": "anderson" if use_anderson else "wegstein",
                    }
                )

                if err < self.tol:
                    # One final clean pass with converged g_curr so every unit & stream is synchronized
                    self._apply_vector_to_tears(g_curr, tear_conns, stream_map)
                    for uname in block.ordered_units:
                        self._execute_unit(uname, stream_map)
                    block_converged = True
                    break

                # Auto-switch from Wegstein to Anderson if convergence stalls or oscillates
                if self.acceleration == "auto" and not use_anderson and it >= 6:
                    if err > prev_err * 0.85:
                        slow_wegstein_count += 1
                    else:
                        slow_wegstein_count = 0
                    if slow_wegstein_count >= 3:
                        use_anderson = True
                        and_x_hist.clear()
                        and_f_hist.clear()

                if use_anderson:
                    f_curr = g_curr - x_curr
                    if and_x_hist and err > prev_err * 1.5:
                        # Error spike: reset Anderson window and take damped step
                        and_x_hist.clear()
                        and_f_hist.clear()
                        x_next = x_curr + 0.5 * f_curr
                    else:
                        and_x_hist.append(x_curr.copy())
                        and_f_hist.append(f_curr.copy())
                        if len(and_x_hist) > self.anderson_m + 1:
                            and_x_hist.pop(0)
                            and_f_hist.pop(0)
                        x_next = self._anderson_step(
                            and_x_hist, and_f_hist, beta=self.anderson_beta
                        )
                else:
                    # Bounded Wegstein acceleration
                    if x_prev is None or g_prev is None or err > prev_err * 1.25:
                        # Direct substitution (damped if error jumped)
                        alpha = 0.5 if (x_prev is not None and err > prev_err * 1.25) else 1.0
                        x_next = (1.0 - alpha) * x_curr + alpha * g_curr
                        if err > prev_err * 1.25:
                            x_prev = None
                            g_prev = None
                        else:
                            x_prev = x_curr.copy()
                            g_prev = g_curr.copy()
                    else:
                        x_next = np.empty_like(x_curr)
                        for m in range(len(x_curr)):
                            dx = x_curr[m] - x_prev[m]
                            if abs(dx) > 1.0e-12:
                                s = (g_curr[m] - g_prev[m]) / dx
                                if s >= 0.99:
                                    q = 0.5
                                else:
                                    q = max(0.2, min(1.8, 1.0 / (1.0 - s)))
                            else:
                                q = 1.0
                            x_next[m] = x_curr[m] + q * (g_curr[m] - x_curr[m])
                        x_prev = x_curr.copy()
                        g_prev = g_curr.copy()

                # Enforce physical bounds on tear vector
                stride = 2 + len(comps)
                for idx in range(len(tear_conns)):
                    off = idx * stride
                    x_next[off] = max(250.0, min(550.0, x_next[off]))
                    x_next[off + 1] = max(1000.0, x_next[off + 1])
                    x_next[off + 2 : off + stride] = np.maximum(
                        0.0, x_next[off + 2 : off + stride]
                    )

                prev_err = err
                x_curr = x_next

            if not block_converged:
                all_converged = False

        unit_results = {u.name: dict(u.results) for u in self.flowsheet.units.values()}
        unit_warnings = {
            u.name: list(u.warnings) for u in self.flowsheet.units.values() if u.warnings
        }
        unit_property_packages = {
            uname: self.flowsheet.get_unit_property_package(uname)
            for uname in self.flowsheet.units
        }

        mass_bal, energy_bal = self._compute_global_balances(stream_map)
        kpis = self._compute_kpis(stream_map, all_converged, total_iters, mass_bal, energy_bal)
        phase_hazards = check_flowsheet_phase_hazards(stream_map)

        return SimulationResult(
            converged=all_converged,
            iterations=total_iters,
            max_rel_error=float(final_err),
            convergence_history=history,
            streams=stream_map,
            unit_results=unit_results,
            unit_warnings=unit_warnings,
            tear_streams=tear_names,
            mass_balance=mass_bal,
            energy_balance=energy_bal,
            kpis=kpis,
            unit_property_packages=unit_property_packages,
            energy_streams=dict(self._energy_streams),
            phase_hazards=phase_hazards,
        )

    def _compute_global_balances(
        self, stream_map: dict[str, MaterialStream]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        comps = self.system.components
        moles_in: dict[str, float] = {c: 0.0 for c in comps}
        moles_out: dict[str, float] = {c: 0.0 for c in comps}
        H_in = 0.0
        H_out = 0.0
        Q_net = 0.0
        W_net = 0.0

        # Direct boundary feeds
        for f_stream in self.flowsheet.feed_streams.values():
            for c in comps:
                moles_in[c] += max(0.0, f_stream.molar_flows.get(c, 0.0))
            H_in += f_stream.enthalpy

        # Track connected unit outlets so open outlets are counted in outputs
        connected_out_ports = {(c.from_unit, c.from_port) for c in self.flowsheet.connections}

        for uname, unit in self.flowsheet.units.items():
            if unit.unit_type == "Feed":
                s_name = str(unit.params.get("stream_name", f"{uname}_out"))
                # Check if connection overrides stream name
                for conn in self.flowsheet.connections:
                    if conn.from_unit == uname and conn.from_port == "out":
                        s_name = conn.stream_name
                        break
                s = stream_map.get(s_name)
                if s is not None:
                    for c in comps:
                        moles_in[c] += max(0.0, s.molar_flows.get(c, 0.0))
                    H_in += s.enthalpy

            elif unit.unit_type == "Product":
                for conn in self.flowsheet.connections:
                    if conn.to_unit == uname:
                        s = stream_map.get(conn.stream_name)
                        if s is not None:
                            for c in comps:
                                moles_out[c] += max(0.0, s.molar_flows.get(c, 0.0))
                            H_out += s.enthalpy

            elif unit.unit_type in ("SolventMakeup", "Set", "Calculator"):
                mk_flows = unit.results.get("makeup_flows", {})
                for c in comps:
                    dn = float(mk_flows.get(c, 0.0))
                    if dn >= 0.0:
                        moles_in[c] += dn
                    else:
                        moles_out[c] += -dn
                mk_h = float(unit.results.get("makeup_enthalpy_W", 0.0))
                if mk_h >= 0.0:
                    H_in += mk_h
                else:
                    # Negative purge enthalpy leaves system (or reduces H_in cleanly)
                    H_in += mk_h
                Q_net += float(unit.results.get("duty_W", 0.0))

            elif unit.unit_type in ("Pump", "Compressor", "Expander"):
                W_net += float(unit.results.get("work_W", 0.0))

            elif unit.unit_type == "MultiStageCompressor":
                W_net += float(unit.results.get("work_W", 0.0))
                Q_net += float(unit.results.get("duty_W", 0.0))

            elif unit.unit_type in (
                "Heater",
                "Flash",
                "ThreePhaseFlash",
                "Column",
                "Absorber",
                "Stripper",
                "ShortcutColumn",
                "DirectContactCooler",
                "WaterWash",
                "Reclaimer",
                "Reactor",
                "EquilibriumReactor",
                "GibbsReactor",
                "KineticReactor",
                "PipeSegment",
                "Adsorber",
                "Membrane",
            ):
                Q_net += float(unit.results.get("duty_W", 0.0))
                if unit.unit_type in ("Reactor", "EquilibriumReactor", "GibbsReactor", "KineticReactor"):
                    Q_net -= float(unit.results.get("reaction_heat_W", 0.0))

            # Count any unconnected outlet ports (excluding Feed/Product)
            if unit.unit_type not in ("Feed", "Product"):
                for port in unit.outlet_ports:
                    if (uname, port) not in connected_out_ports:
                        s_open = stream_map.get(f"{uname}.{port}")
                        if s_open is not None:
                            for c in comps:
                                moles_out[c] += max(0.0, s_open.molar_flows.get(c, 0.0))
                            H_out += s_open.enthalpy

        mass_in = sum(moles_in[c] * get_component(c).mw for c in comps)
        mass_out = sum(moles_out[c] * get_component(c).mw for c in comps)
        mass_rel_err = abs(mass_in - mass_out) / max(mass_in, 1.0e-9)

        comp_rel_err = {
            c: abs(moles_in[c] - moles_out[c]) / max(moles_in[c], moles_out[c], 1.0e-6)
            for c in comps
        }

        boundary_offset_W = float(sum(self._boundary_enthalpy_offsets.values()))
        E_in_total = H_in + Q_net + W_net + boundary_offset_W
        E_out_total = H_out
        energy_diff = abs(E_in_total - E_out_total)
        energy_scale = max(abs(H_in), abs(H_out), abs(Q_net), 1.0e4)
        energy_rel_err = energy_diff / energy_scale

        return (
            {
                "mass_in_kg_s": float(mass_in),
                "mass_out_kg_s": float(mass_out),
                "mass_rel_error": float(mass_rel_err),
                "moles_in": moles_in,
                "moles_out": moles_out,
                "component_rel_error": comp_rel_err,
            },
            {
                "H_streams_in_W": float(H_in),
                "H_streams_out_W": float(H_out),
                "Q_net_W": float(Q_net),
                "W_net_W": float(W_net),
                "package_transition_enthalpy_W": boundary_offset_W,
                "energy_residual_W": float(E_in_total - E_out_total),
                "energy_rel_error": float(energy_rel_err),
            },
        )

    def _compute_kpis(
        self,
        stream_map: dict[str, MaterialStream],
        converged: bool,
        iterations: int,
        mass_bal: dict[str, Any],
        energy_bal: dict[str, Any],
    ) -> dict[str, Any]:
        absorber = next(
            (
                u
                for u in self.flowsheet.units.values()
                if u.unit_type == "Absorber"
                or (u.unit_type == "Column" and not u.params.get("has_reboiler", False))
            ),
            None,
        )
        stripper = next(
            (
                u
                for u in self.flowsheet.units.values()
                if u.unit_type == "Stripper"
                or (u.unit_type == "Column" and u.params.get("has_reboiler", False))
            ),
            None,
        )

        # Find gas in / gas out of absorber
        co2_capture_pct = None
        co2_captured_mol_s = 0.0
        co2_captured_kg_s = 0.0
        absorber_max_T_C = None
        lean_loading = None
        rich_loading = None

        if absorber is not None:
            absorber_max_T_C = absorber.results.get("max_T_C")
            cap = absorber.results.get("co2_capture_rate")
            if cap is not None:
                co2_capture_pct = float(cap * 100.0)
            lean_loading = absorber.results.get("lean_loading")
            rich_loading = absorber.results.get("rich_loading")

            gas_in = next(
                (
                    stream_map.get(c.stream_name)
                    for c in self.flowsheet.connections
                    if c.to_unit == absorber.name and c.to_port == "vapor_feed"
                ),
                self.flowsheet.feed_streams.get(f"{absorber.name}:vapor_feed"),
            )
            gas_out = next(
                (
                    stream_map.get(c.stream_name)
                    for c in self.flowsheet.connections
                    if c.from_unit == absorber.name and c.from_port == "vapor_out"
                ),
                stream_map.get(f"{absorber.name}.vapor_out"),
            )
            if gas_in is not None and gas_out is not None:
                co2_in = max(0.0, gas_in.molar_flows.get("CO2", 0.0))
                co2_out = max(0.0, gas_out.molar_flows.get("CO2", 0.0))
                co2_captured_mol_s = max(0.0, co2_in - co2_out)
                co2_captured_kg_s = co2_captured_mol_s * get_component("CO2").mw

        reboiler_duty_w = 0.0
        condenser_duty_w = 0.0
        stripper_bottom_T_C = None
        if stripper is not None:
            reboiler_duty_w = float(stripper.results.get("Q_reb_W", 0.0))
            condenser_duty_w = float(stripper.results.get("Q_cond_W", 0.0))
            stripper_bottom_T_C = stripper.results.get("bottom_T_C")

        srd_gj_t = (
            GJ_per_tCO2(reboiler_duty_w, co2_captured_kg_s)
            if (stripper is not None and co2_captured_kg_s > 1.0e-9)
            else None
        )

        cooler_duty_w = sum(
            float(u.results.get("duty_W", 0.0))
            for u in self.flowsheet.units.values()
            if u.unit_type == "Heater"
        )
        hx_duty_w = sum(
            float(u.results.get("duty_W", 0.0))
            for u in self.flowsheet.units.values()
            if u.unit_type == "HeatExchanger"
        )
        pump_work_w = sum(
            float(u.results.get("work_W", 0.0))
            for u in self.flowsheet.units.values()
            if u.unit_type == "Pump"
        )
        compressor_work_w = sum(
            float(u.results.get("work_W", 0.0))
            for u in self.flowsheet.units.values()
            if u.unit_type in ("Compressor", "MultiStageCompressor")
        )
        total_work_w = pump_work_w + compressor_work_w
        spec_comp_work_gj_t = (
            GJ_per_tCO2(compressor_work_w, co2_captured_kg_s)
            if (co2_captured_kg_s > 1.0e-9 and compressor_work_w > 0.0)
            else 0.0
        )
        intercool_duty_w = sum(
            float(u.results.get("Q_intercool_W", 0.0))
            for u in self.flowsheet.units.values()
            if u.unit_type in ("Column", "Absorber", "Stripper")
        )

        cyclic_cap = (
            (rich_loading - lean_loading)
            if (rich_loading is not None and lean_loading is not None)
            else None
        )

        return {
            "converged": converged,
            "iterations": iterations,
            "co2_capture_rate_pct": co2_capture_pct,
            "co2_captured_mol_s": float(co2_captured_mol_s),
            "co2_captured_kg_s": float(co2_captured_kg_s),
            "reboiler_duty_MW": float(W_to_MW(reboiler_duty_w)),
            "specific_reboiler_duty_GJ_per_tCO2": float(srd_gj_t) if srd_gj_t is not None else None,
            "condenser_duty_MW": float(W_to_MW(condenser_duty_w)),
            "cooler_duty_MW": float(W_to_MW(cooler_duty_w)),
            "hx_duty_MW": float(W_to_MW(hx_duty_w)),
            "intercooling_duty_MW": float(W_to_MW(intercool_duty_w)),
            "pump_work_kW": float(W_to_kW(pump_work_w)),
            "compressor_work_kW": float(W_to_kW(compressor_work_w)),
            "total_work_kW": float(W_to_kW(total_work_w)),
            "specific_compressor_work_GJ_per_tCO2": float(spec_comp_work_gj_t),
            "lean_loading": float(lean_loading) if lean_loading is not None else None,
            "rich_loading": float(rich_loading) if rich_loading is not None else None,
            "cyclic_capacity": float(cyclic_cap) if cyclic_cap is not None else None,
            "absorber_max_T_C": float(absorber_max_T_C) if absorber_max_T_C is not None else None,
            "stripper_bottom_T_C": float(stripper_bottom_T_C) if stripper_bottom_T_C is not None else None,
            "mass_balance_rel_error": float(mass_bal["mass_rel_error"]),
            "energy_balance_rel_error": float(energy_bal["energy_rel_error"]),
        }
