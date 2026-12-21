"""Lightweight zero-dependency TUI for inspecting and editing ChemSim flowsheet topology."""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.units import UNIT_CLASSES

_ANSI_RESET = "\x1b[0m"
_ANSI_BOLD = "\x1b[1m"
_ANSI_RED = "\x1b[31m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_YELLOW = "\x1b[33m"
_ANSI_BLUE = "\x1b[34m"
_ANSI_MAGENTA = "\x1b[35m"
_ANSI_CYAN = "\x1b[36m"
_ANSI_REV = "\x1b[7m"

_UNIT_ANSI: dict[str, str] = {
    "Absorber": _ANSI_CYAN,
    "Column": _ANSI_CYAN,
    "Stripper": _ANSI_RED,
    "HeatExchanger": _ANSI_YELLOW,
    "Valve": _ANSI_YELLOW,
    "Pump": _ANSI_GREEN,
    "Compressor": _ANSI_MAGENTA,
    "MultiStageCompressor": _ANSI_MAGENTA,
    "DirectContactCooler": _ANSI_CYAN,
    "WaterWash": _ANSI_CYAN,
    "Reclaimer": _ANSI_YELLOW,
    "Reactor": _ANSI_YELLOW,
    "Membrane": _ANSI_MAGENTA,
    "Product": _ANSI_GREEN,
    "SolventMakeup": _ANSI_GREEN,
    "Feed": _ANSI_BLUE,
    "Heater": _ANSI_CYAN,
    "Splitter": _ANSI_MAGENTA,
    "Mixer": _ANSI_MAGENTA,
    "Flash": _ANSI_MAGENTA,
}

AVAILABLE_UNIT_TYPES: tuple[str, ...] = tuple(UNIT_CLASSES.keys())


def _as_flowsheet_dict(flowsheet: Any) -> dict[str, Any]:
    if isinstance(flowsheet, dict):
        return flowsheet
    return flowsheet_to_dict(flowsheet)


def _next_unique_unit_name(fs_dict: dict[str, Any], unit_type: str) -> str:
    existing = {str(u.get("name", "")) for u in fs_dict.get("units", [])}
    idx = 1
    while f"{unit_type}_{idx}" in existing:
        idx += 1
    return f"{unit_type}_{idx}"


def _next_unique_stream_name(fs_dict: dict[str, Any]) -> str:
    existing = {str(c.get("stream_name", "")) for c in fs_dict.get("connections", [])}
    idx = len(existing) + 1
    while f"S{idx}" in existing:
        idx += 1
    return f"S{idx}"


def _unit_ports(unit_dict: dict[str, Any]) -> tuple[list[str], list[str]]:
    inlets = list(unit_dict.get("inlet_ports") or [])
    outlets = list(unit_dict.get("outlet_ports") or [])
    if inlets or outlets:
        return inlets, outlets
    u_type = str(unit_dict.get("unit_type", ""))
    cls = UNIT_CLASSES.get(u_type)
    if cls is None:
        return [], []
    inst = cls(name=str(unit_dict.get("name", u_type)), params=dict(unit_dict.get("params") or {}))
    return list(inst.inlet_ports), list(inst.outlet_ports)


def add_unit_to_flowsheet(
    fs_dict: dict[str, Any],
    unit_type: str,
    name: str | None = None,
    *,
    x: float | None = None,
    y: float | None = None,
) -> dict[str, Any]:
    """Add a new unit operation block to a flowsheet dictionary and return the unit dict."""
    if unit_type not in UNIT_CLASSES:
        raise ValueError(f"Unknown unit_type '{unit_type}'. Available: {list(UNIT_CLASSES.keys())}")

    units = fs_dict.setdefault("units", [])
    existing = {str(u.get("name", "")) for u in units}
    u_name = (name or "").strip() or _next_unique_unit_name(fs_dict, unit_type)
    if u_name in existing:
        raise ValueError(f"Unit '{u_name}' already exists in flowsheet.")

    cls = UNIT_CLASSES[unit_type]
    unit_obj = cls(name=u_name)

    if x is None or y is None:
        if units:
            max_x = max(float((u.get("position") or {}).get("x", 0.0)) for u in units)
            min_y = min(float((u.get("position") or {}).get("y", 0.0)) for u in units)
            auto_x = max_x + 160.0
            auto_y = min_y + float((len(units) % 4) * 90)
        else:
            auto_x, auto_y = 100.0, 180.0
        px = float(auto_x if x is None else x)
        py = float(auto_y if y is None else y)
    else:
        px, py = float(x), float(y)

    new_unit: dict[str, Any] = {
        "name": u_name,
        "unit_type": unit_obj.unit_type,
        "inlet_ports": list(unit_obj.inlet_ports),
        "outlet_ports": list(unit_obj.outlet_ports),
        "params": dict(unit_obj.params),
        "position": {"x": px, "y": py},
    }
    units.append(new_unit)
    return new_unit


def add_connection_to_flowsheet(
    fs_dict: dict[str, Any],
    from_unit: str,
    from_port: str,
    to_unit: str,
    to_port: str,
    *,
    stream_name: str | None = None,
    is_tear: bool = False,
) -> dict[str, Any]:
    """Connect an outlet port to an inlet port in a flowsheet dictionary."""
    units_by_name = {str(u.get("name", "")): u for u in fs_dict.get("units", [])}
    if from_unit not in units_by_name:
        raise KeyError(f"Source unit '{from_unit}' not found.")
    if to_unit not in units_by_name:
        raise KeyError(f"Target unit '{to_unit}' not found.")
    if from_unit == to_unit:
        raise ValueError(f"Cannot connect unit '{from_unit}' to itself.")

    _, src_outlets = _unit_ports(units_by_name[from_unit])
    dst_inlets, _ = _unit_ports(units_by_name[to_unit])
    if src_outlets and from_port not in src_outlets:
        raise ValueError(
            f"Port '{from_port}' is not a valid outlet of '{from_unit}'. Available: {src_outlets}"
        )
    if dst_inlets and to_port not in dst_inlets:
        raise ValueError(
            f"Port '{to_port}' is not a valid inlet of '{to_unit}'. Available: {dst_inlets}"
        )

    conns = fs_dict.setdefault("connections", [])
    existing_streams = {str(c.get("stream_name", "")) for c in conns}
    s_name = (stream_name or "").strip() or _next_unique_stream_name(fs_dict)
    if s_name in existing_streams:
        raise ValueError(f"Stream '{s_name}' already exists in flowsheet.")

    new_conn: dict[str, Any] = {
        "stream_name": s_name,
        "from_unit": from_unit,
        "from_port": from_port,
        "to_unit": to_unit,
        "to_port": to_port,
        "is_tear": bool(is_tear),
    }
    conns.append(new_conn)
    return new_conn


def remove_unit_from_flowsheet(fs_dict: dict[str, Any], unit_name: str) -> int:
    """Remove a unit and all incident connections; return count of removed connections."""
    units = fs_dict.get("units", [])
    before_u = len(units)
    fs_dict["units"] = [u for u in units if str(u.get("name", "")) != unit_name]
    if len(fs_dict["units"]) == before_u:
        raise KeyError(f"Unit '{unit_name}' not found.")

    conns = fs_dict.get("connections", [])
    kept = [
        c
        for c in conns
        if str(c.get("from_unit", "")) != unit_name and str(c.get("to_unit", "")) != unit_name
    ]
    removed_conns = len(conns) - len(kept)
    fs_dict["connections"] = kept
    return removed_conns


def remove_connection_from_flowsheet(fs_dict: dict[str, Any], stream_name: str) -> None:
    """Remove a stream connection by stream_name."""
    conns = fs_dict.get("connections", [])
    kept = [c for c in conns if str(c.get("stream_name", "")) != stream_name]
    if len(kept) == len(conns):
        raise KeyError(f"Stream '{stream_name}' not found.")
    fs_dict["connections"] = kept


def toggle_connection_tear(fs_dict: dict[str, Any], stream_name: str) -> bool:
    """Toggle the is_tear flag on a connection and return the new flag value."""
    for c in fs_dict.get("connections", []):
        if str(c.get("stream_name", "")) == stream_name:
            c["is_tear"] = not bool(c.get("is_tear", False))
            return bool(c["is_tear"])
    raise KeyError(f"Stream '{stream_name}' not found.")


def save_flowsheet_json(fs_dict: dict[str, Any], output_path: str | Path) -> Path:
    """Validate via flowsheet_from_dict and save a flowsheet dictionary to JSON."""
    fs_obj = flowsheet_from_dict(fs_dict)
    canonical = flowsheet_to_dict(fs_obj)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(canonical, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def inspect_topology_connections(flowsheet: Any) -> dict[str, Any]:
    """Analyze unit-to-unit connection status, tear streams, and topology warnings."""
    fs = _as_flowsheet_dict(flowsheet)
    units = list(fs.get("units", []))
    conns = list(fs.get("connections", []))

    units_by_name: dict[str, dict[str, Any]] = {str(u["name"]): u for u in units}
    incoming: dict[str, list[dict[str, Any]]] = {name: [] for name in units_by_name}
    outgoing: dict[str, list[dict[str, Any]]] = {name: [] for name in units_by_name}

    warnings: list[str] = []
    tear_streams: list[str] = []
    dangling_connections: list[str] = []

    for conn in conns:
        s_name = str(conn.get("stream_name", ""))
        f_unit = str(conn.get("from_unit", ""))
        t_unit = str(conn.get("to_unit", ""))
        if conn.get("is_tear"):
            tear_streams.append(s_name)

        valid = True
        if f_unit not in units_by_name:
            warnings.append(f"Stream '{s_name}' references missing source unit '{f_unit}'.")
            valid = False
        if t_unit not in units_by_name:
            warnings.append(f"Stream '{s_name}' references missing target unit '{t_unit}'.")
            valid = False
        if not valid:
            dangling_connections.append(s_name)
            continue

        outgoing[f_unit].append(conn)
        incoming[t_unit].append(conn)

    isolated_units: list[str] = []
    for name, u in units_by_name.items():
        u_type = str(u.get("unit_type", ""))
        n_in = len(incoming[name])
        n_out = len(outgoing[name])
        if n_in == 0 and n_out == 0:
            isolated_units.append(name)
            warnings.append(f"Unit '{name}' ({u_type}) has no connections.")
        elif u_type == "Feed" and n_out == 0:
            warnings.append(f"Feed '{name}' has no outgoing stream.")
        elif u_type == "Product" and n_in == 0:
            warnings.append(f"Product '{name}' has no incoming stream.")
        elif u_type not in ("Feed", "Product") and (n_in == 0 or n_out == 0):
            warnings.append(f"Unit '{name}' ({u_type}) has IN={n_in}, OUT={n_out}.")

    return {
        "name": str(fs.get("name", "ChemSim Flowsheet")),
        "chemical_system_id": str(fs.get("chemical_system_id", "—")),
        "property_package": str(fs.get("property_package", "kent_eisenberg")),
        "units": units,
        "connections": conns,
        "incoming": incoming,
        "outgoing": outgoing,
        "tear_streams": tear_streams,
        "isolated_units": isolated_units,
        "dangling_connections": dangling_connections,
        "warnings": warnings,
        "ok": len(warnings) == 0,
    }


def _place_nodes_on_grid(
    units: list[dict[str, Any]],
    map_w: int,
    map_h: int,
) -> dict[str, tuple[int, int, str]]:
    """Map unit (x, y) positions onto a collision-free character grid (col, row, label)."""
    if not units:
        return {}

    xs = [float((u.get("position") or {}).get("x", 0.0)) for u in units]
    ys = [float((u.get("position") or {}).get("y", 0.0)) for u in units]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)

    placed: dict[str, tuple[int, int, str]] = {}
    occupied: list[tuple[int, int, int]] = []

    for u in units:
        name = str(u.get("name", "Unit"))
        pos = u.get("position") or {}
        ux = float(pos.get("x", 0.0))
        uy = float(pos.get("y", 0.0))

        short_name = name if len(name) <= 13 else (name[:12] + "…")
        tag = f"[{short_name}]"
        tag_len = len(tag)

        usable_w = max(1, map_w - tag_len - 2)
        usable_h = max(1, map_h - 3)
        col = 1 + int(round(((ux - min_x) / span_x) * usable_w))
        row = 1 + int(round(((uy - min_y) / span_y) * usable_h))
        col = max(1, min(map_w - tag_len - 1, col))
        row = max(1, min(map_h - 2, row))

        def _collides(r: int, c0: int, c1: int) -> bool:
            return any(orow == r and not (c1 + 1 < oc0 or c0 > oc1 + 1) for orow, oc0, oc1 in occupied)

        if _collides(row, col, col + tag_len - 1):
            for dr in (1, -1, 2, -2, 3, -3):
                cand_r = row + dr
                if 1 <= cand_r <= map_h - 2 and not _collides(cand_r, col, col + tag_len - 1):
                    row = cand_r
                    break

        occupied.append((row, col, col + tag_len - 1))
        placed[name] = (col, row, tag)

    return placed


def _draw_2d_map(
    info: dict[str, Any],
    *,
    width: int,
    height: int = 16,
    color: bool = True,
    selected_unit: str | None = None,
    selected_stream: str | None = None,
) -> list[str]:
    """Render a compact 2D Unicode flowsheet topology map with connectors."""
    map_w = max(56, min(width, 112))
    map_h = max(10, height)
    grid: list[list[str]] = [[" " for _ in range(map_w)] for _ in range(map_h)]

    grid[0][0] = "┌"
    grid[0][map_w - 1] = "┐"
    grid[map_h - 1][0] = "└"
    grid[map_h - 1][map_w - 1] = "┘"
    for c in range(1, map_w - 1):
        grid[0][c] = "─"
        grid[map_h - 1][c] = "─"
    for r in range(1, map_h - 1):
        grid[r][0] = "│"
        grid[r][map_w - 1] = "│"

    title = " 2D Topology Map "
    if len(title) < map_w - 4:
        for i, ch in enumerate(title):
            grid[0][2 + i] = ch

    placed = _place_nodes_on_grid(info["units"], map_w, map_h)

    for conn in info["connections"]:
        f_u = str(conn.get("from_unit", ""))
        t_u = str(conn.get("to_unit", ""))
        if f_u not in placed or t_u not in placed:
            continue
        fc, fr, ftag = placed[f_u]
        tc, tr, ttag = placed[t_u]
        x0 = fc + len(ftag) // 2
        y0 = fr
        x1 = tc + len(ttag) // 2
        y1 = tr
        is_tear = bool(conn.get("is_tear"))
        h_ch = "·" if is_tear else "─"
        v_ch = "┆" if is_tear else "│"

        step_x = 1 if x1 >= x0 else -1
        for x in range(x0, x1, step_x):
            if 1 <= y0 < map_h - 1 and 1 <= x < map_w - 1 and grid[y0][x] == " ":
                grid[y0][x] = h_ch
        step_y = 1 if y1 >= y0 else -1
        for y in range(y0, y1, step_y):
            if 1 <= y < map_h - 1 and 1 <= x1 < map_w - 1 and grid[y][x1] == " ":
                grid[y][x1] = v_ch

    unit_types = {str(u["name"]): str(u.get("unit_type", "")) for u in info["units"]}
    highlight_units: set[str] = set()
    if selected_unit:
        highlight_units.add(selected_unit)
    if selected_stream:
        for conn in info["connections"]:
            if conn.get("stream_name") == selected_stream:
                highlight_units.add(str(conn.get("from_unit", "")))
                highlight_units.add(str(conn.get("to_unit", "")))

    row_tags: dict[int, list[tuple[int, int, str, str]]] = {}
    for u_name, (col, row, tag) in placed.items():
        for i, ch in enumerate(tag):
            if 1 <= col + i < map_w - 1:
                grid[row][col + i] = ch
        row_tags.setdefault(row, []).append((col, col + len(tag), u_name, tag))

    lines: list[str] = []
    for r in range(map_h):
        raw_line = "".join(grid[r])
        if not color or r not in row_tags:
            lines.append(raw_line)
            continue
        colored = raw_line
        for c0, c1, u_name, _tag in sorted(row_tags[r], key=lambda item: item[0], reverse=True):
            c_code = _UNIT_ANSI.get(unit_types.get(u_name, ""), _ANSI_CYAN)
            prefix = (_ANSI_BOLD + _ANSI_REV + c_code) if u_name in highlight_units else (_ANSI_BOLD + c_code)
            colored = colored[:c0] + prefix + colored[c0:c1] + _ANSI_RESET + colored[c1:]
        lines.append(colored)

    return lines


def render_topology_text(
    flowsheet: Any,
    *,
    width: int = 100,
    color: bool = True,
    selected_unit: str | None = None,
    selected_stream: str | None = None,
) -> str:
    """Render flowsheet connection status (2D map + connection table + diagnostics) as text."""
    info = inspect_topology_connections(flowsheet)
    eff_w = max(72, min(int(width), 124))

    def _c(text: str, code: str) -> str:
        return f"{code}{text}{_ANSI_RESET}" if color else text

    health_str = (
        _c("OK", _ANSI_BOLD + _ANSI_GREEN)
        if info["ok"]
        else _c(f"{len(info['warnings'])} WARNING(S)", _ANSI_BOLD + _ANSI_YELLOW)
    )
    sep = "═" * eff_w
    thin = "─" * eff_w

    out: list[str] = [
        sep,
        f" {_c(info['name'], _ANSI_BOLD + _ANSI_CYAN)}  [{health_str}]",
        (
            f" System: {info['chemical_system_id']} | Thermo: {info['property_package']} | "
            f"Units: {len(info['units'])} | Connections: {len(info['connections'])} | "
            f"Tears: {len(info['tear_streams'])}"
        ),
        sep,
    ]

    out.extend(
        _draw_2d_map(
            info,
            width=eff_w,
            height=15,
            color=color,
            selected_unit=selected_unit,
            selected_stream=selected_stream,
        )
    )
    out.append("")
    out.append(_c("Connections", _ANSI_BOLD))
    out.append(thin)
    out.append(f"{'Stream':<20} {'From (Unit:port)':<28} {'->':^4} {'To (Unit:port)':<28} {'Flags'}")
    out.append(thin)

    for conn in info["connections"]:
        s_name = str(conn.get("stream_name", ""))
        src = f"{conn.get('from_unit', '')}:{conn.get('from_port', '')}"
        dst = f"{conn.get('to_unit', '')}:{conn.get('to_port', '')}"
        flags = "[TEAR ↺]" if conn.get("is_tear") else ""
        if s_name in info["dangling_connections"]:
            flags = (flags + " [BROKEN]").strip()

        row = f"{s_name:<20} {src:<28} {'->':^4} {dst:<28} {flags}"
        if conn.get("is_tear"):
            row = _c(row, _ANSI_YELLOW)
        elif s_name in info["dangling_connections"]:
            row = _c(row, _ANSI_RED)
        out.append(row)

    out.append(thin)
    if info["warnings"]:
        out.append(_c("Diagnostics:", _ANSI_BOLD + _ANSI_YELLOW))
        for w in info["warnings"]:
            out.append(_c(f"  ! {w}", _ANSI_YELLOW))
    else:
        out.append(_c("Diagnostics: All units and streams are cleanly connected.", _ANSI_GREEN))
    return "\n".join(out)


def _safe_addstr(win: Any, y: int, x: int, text: str, attr: int = 0) -> None:
    """Write text within curses window boundaries without raising curses.error."""
    import curses

    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x >= max_x:
        return
    clipped = text[: max(0, max_x - x - 1)]
    if not clipped:
        return
    try:
        win.addstr(y, x, clipped, attr)
    except curses.error:
        pass


def _curses_select_popup(
    stdscr: Any,
    title: str,
    options: list[tuple[str, str]],
    initial_idx: int = 0,
    *,
    allow_cancel: bool = True,
) -> str | None:
    """Show a centered modal selection list driven by ↑/↓ (or ←/→) + Enter; None on cancel."""
    import curses

    if not options:
        return None
    items = list(options)
    if allow_cancel:
        items.append(("__cancel__", "Cancel"))
    idx = max(0, min(initial_idx, len(items) - 1))

    while True:
        max_y, max_x = stdscr.getmaxyx()
        box_w = min(max_x - 4, max(40, max(len(lbl) for _, lbl in items) + 6, len(title) + 6))
        vis_rows = min(len(items), max(4, max_y - 8))
        box_h = vis_rows + 4
        y0 = max(1, (max_y - box_h) // 2)
        x0 = max(1, (max_x - box_w) // 2)

        win = curses.newwin(box_h, box_w, y0, x0)
        win.keypad(True)
        win.box()
        _safe_addstr(win, 0, 2, f" {title} ", curses.A_BOLD)

        start = max(0, idx - vis_rows + 1)
        for i in range(vis_rows):
            item_i = start + i
            if item_i >= len(items):
                break
            _, label = items[item_i]
            attr = curses.A_REVERSE | curses.A_BOLD if item_i == idx else 0
            _safe_addstr(win, 1 + i, 2, label.ljust(box_w - 4), attr)

        _safe_addstr(win, box_h - 2, 2, "[↑/↓] Select  [Enter] OK  [Esc] Cancel", curses.A_DIM)
        win.refresh()

        ch = win.getch()
        if ch == 27:
            return None
        if ch in (10, 13, curses.KEY_ENTER):
            chosen = items[idx][0]
            return None if chosen == "__cancel__" else chosen
        if ch in (curses.KEY_UP, curses.KEY_LEFT):
            idx = (idx - 1) % len(items)
        elif ch in (curses.KEY_DOWN, curses.KEY_RIGHT):
            idx = (idx + 1) % len(items)


def _curses_prompt_text(
    stdscr: Any,
    prompt: str,
    default: str = "",
) -> str | None:
    """Prompt for a single line of text at the bottom; press Enter to accept default or Esc."""
    import curses

    buf = list(default)
    curses.curs_set(1)
    try:
        while True:
            max_y, max_x = stdscr.getmaxyx()
            y = max_y - 1
            text_line = f" {prompt} (Enter=OK, Esc=Cancel): {''.join(buf)}"
            _safe_addstr(stdscr, y, 0, " " * max(1, max_x - 1), curses.A_REVERSE)
            _safe_addstr(stdscr, y, 0, text_line, curses.A_REVERSE)
            cursor_x = min(max_x - 2, len(text_line))
            try:
                stdscr.move(y, cursor_x)
            except curses.error:
                pass
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == 27:
                return None
            if ch in (10, 13, curses.KEY_ENTER):
                return "".join(buf).strip()
            if ch in (curses.KEY_BACKSPACE, 127, 8):
                if buf:
                    buf.pop()
            elif ch == 21:  # Ctrl+U clears line
                buf.clear()
            elif 32 <= ch <= 126:
                buf.append(chr(ch))
    finally:
        curses.curs_set(0)


def _curses_confirm(stdscr: Any, prompt: str) -> bool:
    """Ask a No/Yes confirmation using ↑/↓/←/→ + Enter (works even with IME ON)."""
    choice = _curses_select_popup(
        stdscr,
        prompt,
        [("no", "No"), ("yes", "Yes")],
        initial_idx=0,
        allow_cancel=False,
    )
    return choice == "yes"


def _default_save_filename(fs_dict: dict[str, Any]) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(fs_dict.get("name", "flowsheet"))).strip("_").lower()
    return f"{slug or 'flowsheet'}_edited.json"


_MENU_ACTIONS: tuple[tuple[str, str], ...] = (
    ("add_unit", "+ Add Unit"),
    ("add_flow", "+ Add Flow"),
    ("toggle_tear", "Toggle Tear"),
    ("delete", "Delete"),
    ("toggle_map", "Map"),
    ("save", "Save"),
    ("quit", "Quit"),
)


def run_topology_tui(
    flowsheet: Any,
    *,
    save_path: str | Path | None = None,
    prefer_textual: bool = True,
) -> dict[str, Any]:
    """Launch an IME-friendly (Arrow + Enter + Mouse) topology TUI.

    Uses Rich + Textual when installed (``prefer_textual=True``), falling back cleanly
    to stdlib ``curses`` or static text when not attached to a TTY.
    """
    fs_dict = copy.deepcopy(_as_flowsheet_dict(flowsheet))

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        term_w = shutil.get_terminal_size((100, 30)).columns
        print(render_topology_text(fs_dict, width=term_w, color=False))
        return fs_dict

    if prefer_textual:
        try:
            from chemsim.flowsheet.textual_tui import run_textual_topology_tui

            return run_textual_topology_tui(fs_dict, save_path=save_path)
        except ImportError:
            pass

    import curses

    default_save = str(save_path) if save_path else _default_save_filename(fs_dict)

    def _main(stdscr: Any) -> None:
        curses.curs_set(0)
        stdscr.keypad(True)
        has_colors = curses.has_colors()
        if has_colors:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)

        focus = "menu" if not fs_dict.get("units") else "units"
        menu_idx = 0
        unit_idx = 0
        conn_idx = 0
        show_map = True
        dirty = False
        status_msg = "Use Arrow keys + Enter. Move ↑ to the top menu bar or press Enter on any item."
        status_is_err = False
        current_save = default_save

        def _do_add_unit() -> None:
            nonlocal unit_idx, focus, dirty, status_msg, status_is_err
            u_opts = [(ut, ut) for ut in AVAILABLE_UNIT_TYPES]
            chosen_type = _curses_select_popup(stdscr, "Add Unit — Select Type", u_opts)
            if chosen_type is None:
                status_msg = "Add unit cancelled."
                return
            default_name = _next_unique_unit_name(fs_dict, chosen_type)
            entered = _curses_prompt_text(stdscr, f"Unit name ({chosen_type})", default=default_name)
            if entered is None:
                status_msg = "Add unit cancelled."
                return
            try:
                created = add_unit_to_flowsheet(fs_dict, chosen_type, entered or default_name)
                unit_idx = len(fs_dict["units"]) - 1
                focus = "units"
                dirty = True
                status_msg = f"Added unit '{created['name']}' ({chosen_type})."
            except Exception as exc:
                status_msg = f"Error: {exc}"
                status_is_err = True

        def _do_add_flow(info: dict[str, Any], preferred_src: str | None = None) -> None:
            nonlocal conn_idx, focus, dirty, status_msg, status_is_err
            units = info["units"]
            src_candidates: list[tuple[str, str]] = []
            src_init = 0
            for u in units:
                _, outs = _unit_ports(u)
                if outs:
                    uname = str(u["name"])
                    if uname == preferred_src:
                        src_init = len(src_candidates)
                    src_candidates.append((uname, f"{uname} ({u.get('unit_type')})"))
            if not src_candidates:
                status_msg = "No unit with outlet ports available."
                status_is_err = True
                return
            src_unit = _curses_select_popup(stdscr, "Add Flow (1/4) — From Unit", src_candidates, src_init)
            if src_unit is None:
                status_msg = "Add flow cancelled."
                return

            src_u_dict = next(u for u in units if str(u["name"]) == src_unit)
            _, src_ports = _unit_ports(src_u_dict)
            if len(src_ports) == 1:
                src_port = src_ports[0]
            else:
                used_out = {c["from_port"] for c in info["outgoing"].get(src_unit, [])}
                p_opts = [(p, f"{p}{' (used)' if p in used_out else ''}") for p in src_ports]
                src_port = _curses_select_popup(stdscr, f"Add Flow (2/4) — {src_unit} Outlet", p_opts)
                if src_port is None:
                    status_msg = "Add flow cancelled."
                    return

            dst_candidates: list[tuple[str, str]] = []
            for u in units:
                uname = str(u["name"])
                if uname == src_unit:
                    continue
                ins, _ = _unit_ports(u)
                if ins:
                    dst_candidates.append((uname, f"{uname} ({u.get('unit_type')})"))
            if not dst_candidates:
                status_msg = "No target unit with inlet ports available."
                status_is_err = True
                return
            dst_unit = _curses_select_popup(stdscr, "Add Flow (3/4) — To Unit", dst_candidates)
            if dst_unit is None:
                status_msg = "Add flow cancelled."
                return

            dst_u_dict = next(u for u in units if str(u["name"]) == dst_unit)
            dst_ports, _ = _unit_ports(dst_u_dict)
            if len(dst_ports) == 1:
                dst_port = dst_ports[0]
            else:
                used_in = {c["to_port"] for c in info["incoming"].get(dst_unit, [])}
                p_opts = [(p, f"{p}{' (used)' if p in used_in else ''}") for p in dst_ports]
                dst_port = _curses_select_popup(stdscr, f"Add Flow (4/4) — {dst_unit} Inlet", p_opts)
                if dst_port is None:
                    status_msg = "Add flow cancelled."
                    return

            def_sname = _next_unique_stream_name(fs_dict)
            entered_s = _curses_prompt_text(stdscr, "Stream name", default=def_sname)
            if entered_s is None:
                status_msg = "Add flow cancelled."
                return
            is_tear = _curses_confirm(stdscr, f"Mark '{entered_s or def_sname}' as Tear stream?")
            try:
                created_c = add_connection_to_flowsheet(
                    fs_dict,
                    src_unit,
                    src_port,
                    dst_unit,
                    dst_port,
                    stream_name=entered_s or def_sname,
                    is_tear=is_tear,
                )
                conn_idx = len(fs_dict["connections"]) - 1
                focus = "connections"
                dirty = True
                status_msg = (
                    f"Connected '{created_c['stream_name']}': "
                    f"{src_unit}:{src_port} -> {dst_unit}:{dst_port}"
                )
            except Exception as exc:
                status_msg = f"Error: {exc}"
                status_is_err = True

        def _do_toggle_tear(sel_s_name: str | None) -> None:
            nonlocal dirty, status_msg
            if not sel_s_name:
                status_msg = "No stream selected."
                return
            new_state = toggle_connection_tear(fs_dict, sel_s_name)
            dirty = True
            status_msg = f"Stream '{sel_s_name}' tear = {new_state}."

        def _do_delete_unit(info: dict[str, Any], u_name: str | None) -> None:
            nonlocal dirty, status_msg
            if not u_name:
                status_msg = "No unit selected."
                return
            n_inc = len(info["incoming"].get(u_name, [])) + len(info["outgoing"].get(u_name, []))
            if _curses_confirm(stdscr, f"Delete unit '{u_name}' (+ {n_inc} stream(s))?"):
                rem = remove_unit_from_flowsheet(fs_dict, u_name)
                dirty = True
                status_msg = f"Deleted unit '{u_name}' and {rem} stream(s)."

        def _do_delete_stream(s_name: str | None) -> None:
            nonlocal dirty, status_msg
            if not s_name:
                status_msg = "No stream selected."
                return
            if _curses_confirm(stdscr, f"Delete stream '{s_name}'?"):
                remove_connection_from_flowsheet(fs_dict, s_name)
                dirty = True
                status_msg = f"Deleted stream '{s_name}'."

        def _do_save() -> None:
            nonlocal current_save, dirty, status_msg, status_is_err
            path_in = _curses_prompt_text(stdscr, "Save flowsheet JSON path", default=current_save)
            if path_in is None or not path_in:
                status_msg = "Save cancelled."
                return
            try:
                saved_p = save_flowsheet_json(fs_dict, path_in)
                current_save = str(saved_p)
                dirty = False
                status_msg = f"Saved flowsheet to {saved_p}"
            except Exception as exc:
                status_msg = f"Save failed: {exc}"
                status_is_err = True

        while True:
            info = inspect_topology_connections(fs_dict)
            units = info["units"]
            conns = info["connections"]
            unit_idx = max(0, min(unit_idx, len(units) - 1)) if units else 0
            conn_idx = max(0, min(conn_idx, len(conns) - 1)) if conns else 0

            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()

            c_cyan = curses.color_pair(1) if has_colors else 0
            c_green = curses.color_pair(2) if has_colors else 0
            c_yellow = curses.color_pair(3) if has_colors else 0
            c_red = curses.color_pair(4) if has_colors else 0

            status_txt = "OK" if info["ok"] else f"{len(info['warnings'])} WARN"
            dirty_mark = " *" if dirty else ""
            header = (
                f" ChemSim Topology TUI — {info['name']}{dirty_mark} | "
                f"{info['chemical_system_id']} ({info['property_package']}) | "
                f"U:{len(units)} C:{len(conns)} T:{len(info['tear_streams'])} [{status_txt}]"
            )
            _safe_addstr(stdscr, 0, 0, header, curses.A_BOLD | c_cyan)

            # Row 1: Cursor-selectable Action Menu Bar (Arrow + Enter, IME-proof)
            mx = 1
            for m_i, (_, m_label) in enumerate(_MENU_ACTIONS):
                btn = f"[ {m_label} ]"
                is_sel = focus == "menu" and m_i == menu_idx
                attr = (curses.A_REVERSE | curses.A_BOLD | c_cyan) if is_sel else c_cyan
                _safe_addstr(stdscr, 1, mx, btn, attr)
                mx += len(btn) + 1
            _safe_addstr(stdscr, 2, 0, "─" * max(1, max_x - 1))

            cur_y = 3
            sel_u_name = str(units[unit_idx]["name"]) if units else None
            sel_s_name = str(conns[conn_idx]["stream_name"]) if conns else None

            if show_map and max_y >= 25:
                map_h = min(12, max(9, max_y // 3))
                map_lines = _draw_2d_map(
                    info,
                    width=max_x - 2,
                    height=map_h,
                    color=False,
                    selected_unit=sel_u_name if focus == "units" else None,
                    selected_stream=sel_s_name if focus == "connections" else None,
                )
                for ml in map_lines:
                    _safe_addstr(stdscr, cur_y, 1, ml)
                    cur_y += 1
                cur_y += 1

            footer_rows = 6
            list_h = max(3, max_y - cur_y - footer_rows)
            left_w = max(26, min(36, max_x // 3))
            right_x = left_w + 2

            u_hdr = f" Units ({len(units)}) {'◀' if focus == 'units' else ''}"
            c_hdr = f" Connections ({len(conns)}) {'◀' if focus == 'connections' else ''}"
            _safe_addstr(
                stdscr, cur_y, 1, u_hdr, curses.A_BOLD | (c_cyan if focus == "units" else 0)
            )
            _safe_addstr(
                stdscr, cur_y, right_x, c_hdr, curses.A_BOLD | (c_cyan if focus == "connections" else 0)
            )
            cur_y += 1

            u_start = max(0, unit_idx - list_h + 1)
            c_start = max(0, conn_idx - list_h + 1)

            for i in range(list_h):
                row_y = cur_y + i
                if u_start + i < len(units):
                    u = units[u_start + i]
                    un = str(u["name"])
                    ut = str(u.get("unit_type", ""))
                    nin = len(info["incoming"].get(un, []))
                    nout = len(info["outgoing"].get(un, []))
                    line = f"{un:<15} {ut[:8]:<8} {nin}->{nout}"
                    attr = curses.A_REVERSE if (focus == "units" and u_start + i == unit_idx) else 0
                    if un in info["isolated_units"]:
                        attr |= c_red
                    _safe_addstr(stdscr, row_y, 1, line[: left_w - 1], attr)

                if c_start + i < len(conns):
                    cn = conns[c_start + i]
                    sn = str(cn.get("stream_name", ""))
                    src = f"{cn.get('from_unit')}:{cn.get('from_port')}"
                    dst = f"{cn.get('to_unit')}:{cn.get('to_port')}"
                    tag = " [TEAR ↺]" if cn.get("is_tear") else ""
                    line = f"{sn:<16} {src} -> {dst}{tag}"
                    attr = curses.A_REVERSE if (focus == "connections" and c_start + i == conn_idx) else 0
                    if cn.get("is_tear"):
                        attr |= c_yellow
                    _safe_addstr(stdscr, row_y, right_x, line, attr)

            det_y = max_y - footer_rows
            _safe_addstr(stdscr, det_y, 0, "─" * max(1, max_x - 1))
            if focus == "menu":
                _safe_addstr(
                    stdscr,
                    det_y + 1,
                    1,
                    f"Menu Action: {_MENU_ACTIONS[menu_idx][1]}  (Enter=Execute, ↓=Go to list)",
                    curses.A_BOLD | c_cyan,
                )
                _safe_addstr(stdscr, det_y + 2, 1, "  ←/→: Choose action   ↓: Select Units / Connections")
            elif focus == "units" and sel_u_name:
                ins = ", ".join(
                    f"{c['stream_name']}({c['from_unit']}->{c['to_port']})"
                    for c in info["incoming"].get(sel_u_name, [])
                ) or "none"
                outs = ", ".join(
                    f"{c['stream_name']}({c['from_port']}->{c['to_unit']})"
                    for c in info["outgoing"].get(sel_u_name, [])
                ) or "none"
                _safe_addstr(
                    stdscr,
                    det_y + 1,
                    1,
                    f"Selected Unit: {sel_u_name}  (Enter=Unit Menu, ↑ at top=Menu Bar)",
                    curses.A_BOLD | c_green,
                )
                _safe_addstr(stdscr, det_y + 2, 1, f"  IN : {ins}")
                _safe_addstr(stdscr, det_y + 3, 1, f"  OUT: {outs}")
            elif sel_s_name and conns:
                cn = conns[conn_idx]
                tear_s = "YES (Tear stream ↺)" if cn.get("is_tear") else "no"
                _safe_addstr(
                    stdscr,
                    det_y + 1,
                    1,
                    f"Selected Stream: {sel_s_name}  (Enter=Stream Menu, ↑ at top=Menu Bar)",
                    curses.A_BOLD | c_yellow,
                )
                _safe_addstr(
                    stdscr,
                    det_y + 2,
                    1,
                    f"  Route: {cn.get('from_unit')}:{cn.get('from_port')}  --->  {cn.get('to_unit')}:{cn.get('to_port')}",
                )
                _safe_addstr(stdscr, det_y + 3, 1, f"  Tear : {tear_s}")
            else:
                _safe_addstr(
                    stdscr,
                    det_y + 1,
                    1,
                    "Empty flowsheet. Press Enter on [+ Add Unit] in the top bar.",
                    c_yellow,
                )

            _safe_addstr(
                stdscr,
                max_y - 2,
                1,
                status_msg,
                c_red if status_is_err else c_green,
            )
            keys = " [←/→/↑/↓] Move  [Enter] Select / Menu  [Tab] Next Pane  [Esc] Quit "
            _safe_addstr(stdscr, max_y - 1, 0, keys, curses.A_REVERSE)
            stdscr.refresh()

            ch = stdscr.getch()
            status_is_err = False

            if ch == 27:
                if not dirty or _curses_confirm(stdscr, "Unsaved changes. Quit without saving?"):
                    break
                status_msg = "Quit cancelled. Select [Save] in the menu bar."
            elif ch in (9, ord("\t")):
                order = ("menu", "units", "connections")
                focus = order[(order.index(focus) + 1) % len(order)]
            elif ch == curses.KEY_LEFT:
                if focus == "menu":
                    menu_idx = (menu_idx - 1) % len(_MENU_ACTIONS)
                elif focus == "connections":
                    focus = "units"
            elif ch == curses.KEY_RIGHT:
                if focus == "menu":
                    menu_idx = (menu_idx + 1) % len(_MENU_ACTIONS)
                elif focus == "units":
                    focus = "connections"
            elif ch == curses.KEY_UP:
                if focus == "units":
                    if unit_idx == 0:
                        focus = "menu"
                    else:
                        unit_idx -= 1
                elif focus == "connections":
                    if conn_idx == 0:
                        focus = "menu"
                    else:
                        conn_idx -= 1
            elif ch == curses.KEY_DOWN:
                if focus == "menu":
                    focus = "units" if units or not conns else "connections"
                elif focus == "units" and units:
                    unit_idx = min(len(units) - 1, unit_idx + 1)
                elif focus == "connections" and conns:
                    conn_idx = min(len(conns) - 1, conn_idx + 1)
            elif ch in (10, 13, curses.KEY_ENTER):
                if focus == "menu":
                    action_id = _MENU_ACTIONS[menu_idx][0]
                    if action_id == "add_unit":
                        _do_add_unit()
                    elif action_id == "add_flow":
                        _do_add_flow(info, sel_u_name)
                    elif action_id == "toggle_tear":
                        if not conns:
                            status_msg = "No connections to toggle."
                        else:
                            s_opts = [
                                (
                                    str(c["stream_name"]),
                                    f"{c['stream_name']} ({c['from_unit']}->{c['to_unit']}){' [TEAR ↺]' if c.get('is_tear') else ''}",
                                )
                                for c in conns
                            ]
                            chosen_s = _curses_select_popup(
                                stdscr, "Toggle Tear — Select Stream", s_opts, conn_idx
                            )
                            if chosen_s:
                                _do_toggle_tear(chosen_s)
                    elif action_id == "delete":
                        del_kind = _curses_select_popup(
                            stdscr,
                            "Delete — What to delete?",
                            [("unit", "Delete a Unit"), ("stream", "Delete a Stream")],
                        )
                        if del_kind == "unit" and units:
                            u_opts = [(str(u["name"]), f"{u['name']} ({u.get('unit_type')})") for u in units]
                            chosen_u = _curses_select_popup(stdscr, "Delete Unit", u_opts, unit_idx)
                            if chosen_u:
                                _do_delete_unit(info, chosen_u)
                        elif del_kind == "stream" and conns:
                            s_opts = [
                                (str(c["stream_name"]), f"{c['stream_name']} ({c['from_unit']}->{c['to_unit']})")
                                for c in conns
                            ]
                            chosen_s = _curses_select_popup(stdscr, "Delete Stream", s_opts, conn_idx)
                            if chosen_s:
                                _do_delete_stream(chosen_s)
                    elif action_id == "toggle_map":
                        show_map = not show_map
                        status_msg = f"2D Topology Map {'ON' if show_map else 'OFF'}."
                    elif action_id == "save":
                        _do_save()
                    elif action_id == "quit":
                        if not dirty or _curses_confirm(stdscr, "Unsaved changes. Quit without saving?"):
                            break
                        status_msg = "Quit cancelled."
                elif focus == "units":
                    if not sel_u_name:
                        _do_add_unit()
                    else:
                        u_act = _curses_select_popup(
                            stdscr,
                            f"Unit: {sel_u_name}",
                            [
                                ("connect", f"+ Add Flow from {sel_u_name}"),
                                ("add_unit", "+ Add New Unit"),
                                ("delete", f"Delete {sel_u_name}"),
                                ("save", "Save Flowsheet JSON"),
                            ],
                        )
                        if u_act == "connect":
                            _do_add_flow(info, sel_u_name)
                        elif u_act == "add_unit":
                            _do_add_unit()
                        elif u_act == "delete":
                            _do_delete_unit(info, sel_u_name)
                        elif u_act == "save":
                            _do_save()
                elif focus == "connections":
                    if not sel_s_name:
                        _do_add_flow(info, sel_u_name)
                    else:
                        s_act = _curses_select_popup(
                            stdscr,
                            f"Stream: {sel_s_name}",
                            [
                                ("toggle_tear", "Toggle Tear [TEAR ↺]"),
                                ("add_flow", "+ Add New Flow"),
                                ("delete", f"Delete {sel_s_name}"),
                                ("save", "Save Flowsheet JSON"),
                            ],
                        )
                        if s_act == "toggle_tear":
                            _do_toggle_tear(sel_s_name)
                        elif s_act == "add_flow":
                            _do_add_flow(info, sel_u_name)
                        elif s_act == "delete":
                            _do_delete_stream(sel_s_name)
                        elif s_act == "save":
                            _do_save()

    curses.wrapper(_main)
    return fs_dict
