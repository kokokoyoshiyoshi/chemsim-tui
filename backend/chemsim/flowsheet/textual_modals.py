"""Interactive modals for Start Launcher, Flowsheet Settings, and Universal Unit Editing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from chemsim.flowsheet.run_store import (
    build_starter_template,
    discover_recent_studies,
    list_starter_templates,
    load_run_flowsheet,
)
from chemsim.thermo import AVAILABLE_PROPERTY_PACKAGES, get_system, list_systems

PROPERTY_PACKAGE_LABELS: dict[str, str] = {
    "kent_eisenberg": "kent_eisenberg — アミン化学吸収 (高速標準)",
    "enrtl": "enrtl — Electrolyte-NRTL (電解質精密モデル)",
    "peng_robinson": "peng_robinson — Peng-Robinson EOS (ガス・圧縮・CO2)",
    "pr_peneloux": "pr_peneloux — PR-Peneloux EOS (体積補正ガス/液)",
    "prsv": "prsv — PRSV EOS (極性・高圧ガス)",
    "srk": "srk — SRK EOS (ガス・軽質炭化水素)",
    "rk": "rk — Redlich-Kwong EOS (簡易ガス)",
    "nrtl": "nrtl — NRTL (非理想液相)",
    "uniquac": "uniquac — UNIQUAC (非理想液相)",
    "steam": "steam — Steam Table IAPWS-IF97 (水・蒸気)",
}

UNIT_TYPE_META: dict[str, tuple[str, str]] = {
    "Feed": ("境界", "原料・入口ストリーム (T, P, 組成を設定)"),
    "Product": ("境界", "製品・出口シンク"),
    "Heater": ("熱・圧", "加熱器 / 冷却器 (出口温度・熱負荷)"),
    "HeatExchanger": ("熱・圧", "2流体熱交換器 (dT_min / UA)"),
    "Pump": ("熱・圧", "液送ポンプ (吐出圧 / 差圧)"),
    "Compressor": ("熱・圧", "単段圧縮機 (吐出圧 / 圧力比)"),
    "MultiStageCompressor": ("熱・圧", "多段圧縮機 + 中間冷却 (CO2圧縮等)"),
    "Valve": ("熱・圧", "減圧弁 (等エンタルピー膨張)"),
    "Expander": ("熱・圧", "膨張タービン (動力回収)"),
    "PipeSegment": ("配管", "配管圧損・放熱モデル"),
    "Mixer": ("合流/分岐", "複数ストリーム合流ミキサー"),
    "Splitter": ("合流/分岐", "分岐スプリッター (分岐比)"),
    "Flash": ("分離", "気液分離ドラム (断熱 / T-P)"),
    "ThreePhaseFlash": ("分離", "気液液三相フラッシュ"),
    "ShortcutColumn": ("分離", "簡易蒸留塔 (Fenske-Underwood-Gilliland)"),
    "Membrane": ("分離", "膜分離モジュール"),
    "Adsorber": ("分離", "固体吸着塔 (TSA/PSA)"),
    "Absorber": ("化学吸収", "ガス吸収塔 (平衡段 / Rate-Based)"),
    "Stripper": ("化学吸収", "溶媒再生塔 (リボイラ・コンデンサ付)"),
    "Column": ("化学吸収", "汎用多段気液接触塔"),
    "SolventMakeup": ("化学吸収", "循環溶媒メイクアップ・濃度調整"),
    "DirectContactCooler": ("化学吸収", "直接接触冷却塔 (DCC)"),
    "WaterWash": ("化学吸収", "水洗塔 (アミン飛沫回収)"),
    "Reclaimer": ("化学吸収", "溶媒リクレーマー"),
    "Reactor": ("反応", "転化率反応器"),
    "EquilibriumReactor": ("反応", "化学平衡反応器"),
    "GibbsReactor": ("反応", "ギブス自由エネルギー最小化反応器"),
    "KineticReactor": ("反応", "反応速度論反応器 (CSTR/PFR)"),
    "Set": ("制御", "ストリーム物性連動ブロック"),
    "Calculator": ("制御", "カスタム数式計算ブロック"),
}


def format_unit_type_label(unit_type: str) -> str:
    cat, desc = UNIT_TYPE_META.get(unit_type, ("その他", unit_type))
    return f"[{cat}] {unit_type} — {desc}"


def summarize_unit_params(unit_dict: dict[str, Any]) -> str:
    """Return a concise single-line summary of a unit's key operating conditions."""
    u_type = str(unit_dict.get("unit_type", ""))
    p = unit_dict.get("params") or {}
    parts: list[str] = []
    if u_type == "Feed":
        if p.get("T") is not None:
            parts.append(f"T={float(p['T']) - 273.15:.1f}°C")
        if p.get("P") is not None:
            parts.append(f"P={float(p['P']) * 1e-5:.2f} bar")
        mf = p.get("molar_flows") or {}
        tot = sum(float(v) for v in mf.values())
        top_comps = ", ".join(
            f"{k}:{float(v):.1f}" for k, v in mf.items() if float(v) > 0
        )
        parts.append(f"F={tot:.1f} mol/s ({top_comps or 'empty'})")
    elif u_type == "Heater":
        parts.append(f"spec={p.get('spec', 'outlet_temp')}")
        if p.get("T_out") is not None:
            parts.append(f"T_out={float(p['T_out']) - 273.15:.1f}°C")
        if p.get("duty"):
            parts.append(f"Q={float(p['duty']) * 1e-3:.1f} kW")
        if p.get("dP"):
            parts.append(f"dP={float(p['dP']) * 1e-5:.2f} bar")
    elif u_type == "Flash":
        parts.append(f"spec={p.get('spec', 'adiabatic')}")
        if p.get("T") is not None:
            parts.append(f"T={float(p['T']) - 273.15:.1f}°C")
        if p.get("P") is not None:
            parts.append(f"P={float(p['P']) * 1e-5:.2f} bar")
    elif u_type in ("Pump", "Compressor", "Expander", "MultiStageCompressor"):
        if p.get("P_out") is not None:
            parts.append(f"P_out={float(p['P_out']) * 1e-5:.2f} bar")
        if p.get("dP") is not None:
            parts.append(f"dP={float(p['dP']) * 1e-5:.2f} bar")
        if p.get("pressure_ratio") is not None:
            parts.append(f"PR={float(p['pressure_ratio']):.2f}")
        if p.get("efficiency") is not None:
            parts.append(f"η={float(p['efficiency']):.2f}")
        if p.get("n_stages") is not None:
            parts.append(f"stages={p['n_stages']}")
    elif u_type == "Valve":
        if p.get("P_out") is not None:
            parts.append(f"P_out={float(p['P_out']) * 1e-5:.2f} bar")
        if p.get("dP") is not None:
            parts.append(f"dP={float(p['dP']) * 1e-5:.2f} bar")
    elif u_type == "HeatExchanger":
        parts.append(f"spec={p.get('spec', 'min_approach')}")
        if p.get("dT_min") is not None:
            parts.append(f"dT_min={float(p['dT_min']):.1f} K")
    elif u_type in ("Absorber", "Stripper", "Column"):
        parts.append(f"model={p.get('stage_model', 'equilibrium')}")
        parts.append(f"N={p.get('n_stages', 10)}")
        if p.get("P_top") is not None and p.get("P_bot") is not None:
            parts.append(f"P={float(p['P_top'])*1e-5:.2f}-{float(p['P_bot'])*1e-5:.2f} bar")
        if p.get("has_reboiler") and p.get("reboiler_duty") is not None:
            parts.append(f"Q_reb={float(p['reboiler_duty'])*1e-6:.2f} MW")
    elif u_type == "SolventMakeup":
        parts.append(f"amine={p.get('target_amine_mol_s', 45.0)} mol/s")
        parts.append(f"wt%={float(p.get('target_amine_wt_frac', 0.30))*100:.1f}%")
    elif u_type == "Splitter":
        splits = p.get("splits") or {}
        if splits:
            parts.append("splits=" + ",".join(f"{k}:{v}" for k, v in splits.items()))
    elif u_type == "Product":
        parts.append("Outlet boundary sink")
    else:
        shown = []
        for k, v in list(p.items())[:3]:
            if v is not None and not isinstance(v, (dict, list)):
                shown.append(f"{k}={v}")
        if shown:
            parts.extend(shown)

    if unit_dict.get("property_package"):
        parts.append(f"pkg={unit_dict['property_package']}")
    return " | ".join(parts) if parts else "(default parameters)"


def _modal_arrow_nav_local(screen: ModalScreen[Any], event: events.Key) -> bool:
    """Arrow-key navigation inside modals (kept self-contained to avoid circular imports)."""
    if event.key not in ("up", "down", "left", "right"):
        return False

    focused = screen.focused
    if isinstance(focused, Select) and getattr(focused, "expanded", False):
        return False
    if isinstance(focused, Input) and event.key in ("left", "right"):
        return False

    def _visible(w: Any) -> bool:
        cur = w
        while cur is not None and cur is not screen:
            if not getattr(cur, "display", True):
                return False
            cur = getattr(cur, "parent", None)
        return True

    focusables = [
        w
        for w in screen.query("Select, Input, Checkbox, Button, OptionList")
        if w.can_focus and not w.disabled and _visible(w)
    ]
    if not focusables:
        return False

    if isinstance(focused, OptionList) and event.key in ("up", "down"):
        if len(focusables) <= 1:
            return False
        opt_count = getattr(focused, "option_count", 0)
        hl = getattr(focused, "highlighted", None)
        at_top = opt_count == 0 or hl is None or hl <= 0
        at_bottom = opt_count == 0 or hl is None or hl >= opt_count - 1
        if event.key == "up" and not at_top:
            return False
        if event.key == "down" and not at_bottom:
            return False
        event.prevent_default()

    idx = focusables.index(focused) if focused in focusables else 0
    step = 1 if event.key in ("down", "right") else -1
    nxt = focusables[(idx + step) % len(focusables)]
    nxt.focus()
    try:
        nxt.scroll_visible(animate=False)
    except Exception:
        pass
    event.stop()
    return True


class StartLauncherModal(ModalScreen[dict[str, Any] | None]):
    """Start / Project Launcher: resume previous study, build from scratch, or pick a template."""

    DEFAULT_CSS = """
    StartLauncherModal {
        align: center middle;
    }
    #launcher-dialog {
        width: 86;
        max-width: 96%;
        height: 92%;
        max-height: 28;
        padding: 1 2;
        border: round $primary;
        background: $surface;
    }
    #launcher-title {
        text-style: bold;
        color: $accent;
        height: auto;
    }
    #launcher-subtitle {
        color: $text-muted;
        height: auto;
        margin-bottom: 1;
    }
    #launcher-list {
        height: 1fr;
        min-height: 5;
        margin-bottom: 1;
    }
    #launcher-error {
        height: auto;
        color: $error;
    }
    #launcher-buttons {
        height: auto;
        align-horizontal: right;
    }
    #launcher-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        run_dir: str | Path | None = None,
        has_active_flowsheet: bool = False,
        allow_cancel: bool = True,
    ) -> None:
        super().__init__()
        self._run_dir = run_dir
        self._has_active = has_active_flowsheet
        self._allow_cancel = allow_cancel
        self._entries: dict[str, dict[str, Any]] = {}

    def compose(self) -> ComposeResult:
        recent = discover_recent_studies(run_dir=self._run_dir, limit=8)
        templates = list_starter_templates()
        options: list[Option] = []

        # 1. Start from scratch (put prominently right at top alongside recent studies!)
        self._entries["__new_blank__"] = {"kind": "new_blank"}
        options.append(
            Option("✨ 一から新規構築する (New Blank Flowsheet — 化学系・物性モデルを選択)", id="__new_blank__")
        )

        # 2. Previous studies (CLI/TUI runs + saved JSON files)
        for idx, item in enumerate(recent):
            oid = f"recent_{idx}"
            self._entries[oid] = item
            options.append(Option(Text(f"🕒 再開: {item['label']}"), id=oid))

        self._entries["__open_path__"] = {"kind": "open_path"}
        options.append(Option(Text("📂 保存済みフローシート JSON をパス指定で開く..."), id="__open_path__"))

        # 3. General templates
        for tpl in templates:
            if tpl["category"] == "general":
                oid = f"tpl_{tpl['id']}"
                self._entries[oid] = {"kind": "template", "template_id": tpl["id"], "name": tpl["name"]}
                options.append(Option(Text(f"📐 [汎用テンプレ] {tpl['name']} — {tpl['description']}"), id=oid))

        # 4. Chemical absorption templates (explicitly labeled as templates!)
        for tpl in templates:
            if tpl["category"] == "absorption":
                oid = f"tpl_{tpl['id']}"
                self._entries[oid] = {"kind": "template", "template_id": tpl["id"], "name": tpl["name"]}
                options.append(Option(Text(f"🧪 [化学吸収テンプレ] {tpl['name']} ({tpl['id']})"), id=oid))

        if self._has_active:
            self._entries["__settings__"] = {"kind": "settings"}
            options.append(Option("⚙️ 現在のフローシート設定を編集 (名前・化学系・物性モデル)", id="__settings__"))

        with Vertical(id="launcher-dialog"):
            yield Static("ChemSim — 検討の開始・切替 (Start / Open Study)", id="launcher-title")
            yield Static(
                "前の検討（CLI/TUI 実行履歴・JSON）を再開するか、白紙からの新規構築・テンプレート（汎用 / 化学吸収）を選んで Enter。",
                id="launcher-subtitle",
            )
            yield OptionList(*options, id="launcher-list")
            yield Static("", id="launcher-error")
            with Horizontal(id="launcher-buttons"):
                if self._allow_cancel:
                    yield Button("Cancel", id="btn-launcher-cancel")
                yield Button("Open / Start", id="btn-launcher-ok", variant="primary")

    def on_mount(self) -> None:
        ol = self.query_one("#launcher-list", OptionList)
        ol.highlighted = 0
        ol.focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            if self._allow_cancel:
                self.dismiss(None)
        else:
            _modal_arrow_nav_local(self, event)

    @on(OptionList.OptionSelected, "#launcher-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self._activate(str(event.option.id or ""))

    @on(Button.Pressed, "#btn-launcher-ok")
    def _on_ok(self) -> None:
        ol = self.query_one("#launcher-list", OptionList)
        hl = ol.highlighted
        if hl is None:
            hl = 0
        opt = ol.get_option_at_index(hl)
        self._activate(str(opt.id or ""))

    @on(Button.Pressed, "#btn-launcher-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def _activate(self, oid: str) -> None:
        err = self.query_one("#launcher-error", Static)
        err.update("")
        entry = self._entries.get(oid)
        if not entry:
            return
        kind = entry.get("kind")
        try:
            if kind == "new_blank":
                self.dismiss({"action": "new_blank"})
            elif kind == "open_path":
                self.dismiss({"action": "open_path"})
            elif kind == "settings":
                self.dismiss({"action": "settings"})
            elif kind == "run":
                fs_dict, st_doc = load_run_flowsheet(entry["run_id"], run_dir=self._run_dir)
                self.dismiss(
                    {
                        "action": "load",
                        "flowsheet": fs_dict,
                        "save_path": st_doc.get("flowsheet_path"),
                        "source_label": f"Resumed run {entry['run_id']}",
                    }
                )
            elif kind == "file":
                p = Path(entry["path"])
                fs_dict = json.loads(p.read_text(encoding="utf-8"))
                self.dismiss(
                    {
                        "action": "load",
                        "flowsheet": fs_dict,
                        "save_path": str(p),
                        "source_label": f"Opened {p.name}",
                    }
                )
            elif kind == "template":
                fs_dict = build_starter_template(entry["template_id"])
                self.dismiss(
                    {
                        "action": "load",
                        "flowsheet": fs_dict,
                        "save_path": None,
                        "source_label": f"Loaded template '{entry['template_id']}'",
                    }
                )
        except Exception as exc:
            err.update(f"[red]Failed to open selection: {exc}[/red]")


class OpenFileModal(ModalScreen[dict[str, Any] | None]):
    """Modal to open any flowsheet JSON file by path."""

    DEFAULT_CSS = """
    OpenFileModal {
        align: center middle;
    }
    #open-dialog {
        width: 68;
        max-width: 94%;
        height: auto;
        padding: 1 2;
        border: round $primary;
        background: $surface;
    }
    #open-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #open-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, default_path: str = "") -> None:
        super().__init__()
        self._default_path = default_path

    def compose(self) -> ComposeResult:
        with Vertical(id="open-dialog"):
            yield Label("Open Flowsheet JSON File", classes="modal-title")
            yield Label("Path to flowsheet JSON (Enter to open):", classes="field-label")
            yield Input(value=self._default_path, placeholder="outputs/my_flowsheet.json", id="open-path-input")
            yield Static("", id="open-error")
            with Horizontal(id="open-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Open", id="btn-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#open-path-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav_local(self, event)

    @on(Input.Submitted, "#open-path-input")
    def _on_submit(self) -> None:
        self._load()

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        self._load()

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def _load(self) -> None:
        err = self.query_one("#open-error", Static)
        err.update("")
        raw = self.query_one("#open-path-input", Input).value.strip()
        if not raw:
            err.update("[red]Enter a file path.[/red]")
            return
        p = Path(raw)
        if not p.is_file():
            err.update(f"[red]File not found: {p}[/red]")
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "units" not in data:
                raise ValueError("JSON must be a ChemSim flowsheet object containing 'units'.")
            self.dismiss({"flowsheet": data, "save_path": str(p)})
        except Exception as exc:
            err.update(f"[red]Invalid flowsheet JSON: {exc}[/red]")


class FlowsheetSettingsModal(ModalScreen[dict[str, Any] | None]):
    """Modal for configuring flowsheet name, chemical system, and property package."""

    DEFAULT_CSS = """
    FlowsheetSettingsModal {
        align: center middle;
    }
    #fs-settings-dialog {
        width: 72;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #fs-settings-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #fs-settings-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        *,
        name: str = "New Process Flowsheet",
        chemical_system_id: str | None = None,
        property_package: str = "kent_eisenberg",
        title: str = "Flowsheet Settings (名前・化学系・物性モデル)",
        ok_label: str = "Apply",
    ) -> None:
        super().__init__()
        self._init_name = name
        self._init_sys = chemical_system_id
        self._init_pkg = property_package
        self._title = title
        self._ok_label = ok_label

    def compose(self) -> ComposeResult:
        systems = list_systems()
        sys_opts = [(f"{s.id} — {s.name}", s.id) for s in systems]
        if not sys_opts:
            sys_opts = [("TOY_AMINE_A_CO2", "TOY_AMINE_A_CO2")]
        sys_ids = [v for _, v in sys_opts]
        init_sys = self._init_sys if self._init_sys in sys_ids else sys_ids[0]

        pkg_opts = [
            (PROPERTY_PACKAGE_LABELS.get(pkg, pkg), pkg) for pkg in AVAILABLE_PROPERTY_PACKAGES
        ]
        init_pkg = self._init_pkg if self._init_pkg in AVAILABLE_PROPERTY_PACKAGES else "kent_eisenberg"

        with Vertical(id="fs-settings-dialog"):
            yield Label(self._title, classes="modal-title")
            yield Label("1. Flowsheet Name (検討名):", classes="field-label")
            yield Input(value=self._init_name, id="fs-name-input")
            yield Label("2. Chemical System (成分・化学系):", classes="field-label")
            yield Select(sys_opts, value=init_sys, allow_blank=False, id="fs-system-select")
            yield Label("3. Property Package (物性推算モデル):", classes="field-label")
            yield Select(pkg_opts, value=init_pkg, allow_blank=False, id="fs-thermo-select")
            yield Static(
                "[dim]Tip: ガス圧縮・炭化水素は peng_robinson、水・蒸気は steam、アミン吸収は kent_eisenberg/enrtl を選択[/dim]",
                id="fs-settings-tip",
            )
            with Horizontal(id="fs-settings-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button(self._ok_label, id="btn-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#fs-name-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav_local(self, event)

    @on(Input.Submitted, "#fs-name-input")
    def _on_submit(self) -> None:
        self._apply()

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        self._apply()

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def _apply(self) -> None:
        name = self.query_one("#fs-name-input", Input).value.strip() or "New Process Flowsheet"
        sys_id = str(self.query_one("#fs-system-select", Select).value)
        pkg = str(self.query_one("#fs-thermo-select", Select).value)
        self.dismiss({"name": name, "chemical_system_id": sys_id, "property_package": pkg})


class EditFeedModal(ModalScreen[dict[str, Any] | None]):
    """Human-friendly Feed stream editor (T [°C], P [bar], component molar flows, quick presets)."""

    DEFAULT_CSS = """
    EditFeedModal {
        align: center middle;
    }
    #feed-dialog {
        width: 74;
        max-width: 95%;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #feed-scroll {
        height: auto;
        max-height: 20;
    }
    #feed-tp-row {
        height: auto;
    }
    .feed-tp-col {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }
    #feed-preset-row {
        height: auto;
        margin-bottom: 1;
    }
    #feed-preset-select {
        width: 1fr;
    }
    #btn-feed-preset {
        margin-left: 1;
    }
    #feed-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #feed-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, unit_name: str, params: dict[str, Any], chemical_system_id: str) -> None:
        super().__init__()
        self._unit_name = unit_name
        self._params = copy.deepcopy(params or {})
        self._sys_id = chemical_system_id
        self._primary_amine: str | None = None
        comps: list[str] = []
        try:
            sys_obj = get_system(chemical_system_id)
            comps = list(sys_obj.components)
            self._primary_amine = sys_obj.primary_amine
        except Exception:
            comps = []
        raw_mf = self._params.get("molar_flows") or {}
        for k in raw_mf:
            if str(k) not in comps:
                comps.append(str(k))
        if not comps:
            comps = ["H2O", "CO2", "N2", "O2"]
        self._components = comps

    def compose(self) -> ComposeResult:
        t_c = float(self._params.get("T", 313.15)) - 273.15
        p_bar = float(self._params.get("P", 105000.0)) * 1.0e-5
        mf = self._params.get("molar_flows") or {}

        preset_opts = [
            ("排ガス標準 (Flue Gas: 40°C, 1.05 bar, CO2 12%)", "flue_gas"),
            ("30wt% アミン吸収液 (Lean Solvent: 40°C, 1.1 bar)", "lean_solvent"),
            ("純水 / 蒸気 (Water/Steam: 100°C, 1.5 bar)", "water"),
            ("高濃度 CO2 ガス (CO2 Gas: 40°C, 1.5 bar)", "co2_gas"),
        ]

        with Vertical(id="feed-dialog"):
            yield Label(f"Edit Feed Conditions: {self._unit_name}", classes="modal-title")
            with VerticalScroll(id="feed-scroll"):
                yield Label("Quick Preset (任意：代表的組成を一括入力):", classes="field-label")
                with Horizontal(id="feed-preset-row"):
                    yield Select(preset_opts, value="flue_gas", allow_blank=False, id="feed-preset-select")
                    yield Button("Fill Preset", id="btn-feed-preset")
                with Horizontal(id="feed-tp-row"):
                    with Vertical(classes="feed-tp-col"):
                        yield Label("Temperature T [°C]:", markup=False)
                        yield Input(value=f"{t_c:.2f}", id="feed-temp-c")
                    with Vertical(classes="feed-tp-col"):
                        yield Label("Pressure P [bar]:", markup=False)
                        yield Input(value=f"{p_bar:.3f}", id="feed-press-bar")
                yield Label("Component Molar Flows [mol/s]:", classes="field-label", markup=False)
                for idx, comp in enumerate(self._components):
                    val = float(mf.get(comp, 0.0))
                    yield Label(f"  {comp} [mol/s]:", markup=False)
                    yield Input(value=f"{val:g}", id=f"feed-comp-{idx}")
            yield Static("", id="feed-error")
            with Horizontal(id="feed-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Apply Feed", id="btn-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#feed-temp-c", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav_local(self, event)

    @on(Button.Pressed, "#btn-feed-preset")
    def _on_fill_preset(self) -> None:
        key = str(self.query_one("#feed-preset-select", Select).value)
        flows: dict[str, float] = {c: 0.0 for c in self._components}
        if key == "flue_gas":
            t_c, p_bar = 40.0, 1.05
            flows.update({"H2O": 6.0, "CO2": 12.0, "N2": 77.0, "O2": 5.0})
        elif key == "lean_solvent":
            t_c, p_bar = 40.0, 1.10
            amine = self._primary_amine or next((c for c in self._components if c not in ("H2O", "CO2", "N2", "O2")), "H2O")
            flows["H2O"] = 350.0
            flows[amine] = 45.0
            if "CO2" in flows:
                flows["CO2"] = 10.0  # lean loading ~0.22
        elif key == "water":
            t_c, p_bar = 100.0, 1.50
            flows["H2O"] = 100.0
        else:  # co2_gas
            t_c, p_bar = 40.0, 1.50
            flows.update({"CO2": 95.0, "H2O": 1.0, "N2": 4.0})

        self.query_one("#feed-temp-c", Input).value = f"{t_c:.2f}"
        self.query_one("#feed-press-bar", Input).value = f"{p_bar:.3f}"
        for idx, comp in enumerate(self._components):
            self.query_one(f"#feed-comp-{idx}", Input).value = f"{flows.get(comp, 0.0):g}"
        self.query_one("#feed-error", Static).update(f"[green]Filled '{key}' preset. Press Apply Feed to save.[/green]")

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        err = self.query_one("#feed-error", Static)
        err.update("")
        try:
            t_c = float(self.query_one("#feed-temp-c", Input).value.strip())
            if t_c <= -273.15:
                raise ValueError("Temperature must be > -273.15 °C.")
            p_bar = float(self.query_one("#feed-press-bar", Input).value.strip())
            if p_bar <= 0.0:
                raise ValueError("Pressure must be > 0 bar.")
            molar_flows: dict[str, float] = {}
            for idx, comp in enumerate(self._components):
                raw = self.query_one(f"#feed-comp-{idx}", Input).value.strip() or "0"
                val = float(raw)
                if val < 0.0:
                    raise ValueError(f"Flow for {comp} must be >= 0.")
                molar_flows[comp] = val
            if sum(molar_flows.values()) <= 0.0:
                raise ValueError("Total molar flow must be > 0 mol/s.")
        except ValueError as exc:
            err.update(f"[red]Invalid input: {exc}[/red]")
            return

        updated = copy.deepcopy(self._params)
        updated["T"] = t_c + 273.15
        updated["P"] = p_bar * 1.0e5
        updated["molar_flows"] = molar_flows
        self.dismiss(updated)


# Per-unit friendly parameter schema: (param_key, label, kind, choices)
# kind: "temp_C" (K <-> °C), "press_bar" (Pa <-> bar), "opt_press_bar", "opt_temp_C",
#       "duty_kW" (W <-> kW), "float", "opt_float", "int", "enum", "bool", "str"
_UNIT_PARAM_SCHEMAS: dict[str, list[tuple[str, str, str, tuple[str, ...]]]] = {
    "Heater": [
        ("spec", "Spec Mode", "enum", ("outlet_temp", "duty", "vapor_fraction")),
        ("T_out", "Outlet Temp T_out [°C]", "opt_temp_C", ()),
        ("duty", "Heat Duty [kW] (duty mode)", "duty_kW", ()),
        ("vapor_fraction", "Vapor Fraction [0-1] (vf mode)", "float", ()),
        ("dP", "Pressure Drop dP [bar]", "press_bar", ()),
        ("P_out", "Override Outlet Pressure P_out [bar] (blank=auto)", "opt_press_bar", ()),
    ],
    "Flash": [
        ("spec", "Flash Spec", "enum", ("adiabatic", "TP", "PV", "TV")),
        ("T", "Flash Temp T [°C] (blank=adiabatic)", "opt_temp_C", ()),
        ("P", "Flash Pressure P [bar] (blank=inlet P)", "opt_press_bar", ()),
        ("duty", "Heat Duty [kW]", "duty_kW", ()),
    ],
    "Pump": [
        ("P_out", "Outlet Pressure P_out [bar] (blank=use dP)", "opt_press_bar", ()),
        ("dP", "Pressure Rise dP [bar] (blank=use P_out)", "opt_press_bar", ()),
        ("efficiency", "Isentropic Efficiency [0-1]", "float", ()),
    ],
    "Compressor": [
        ("P_out", "Outlet Pressure P_out [bar] (blank=use ratio)", "opt_press_bar", ()),
        ("pressure_ratio", "Pressure Ratio (blank=use P_out)", "opt_float", ()),
        ("efficiency", "Isentropic Efficiency [0-1]", "float", ()),
    ],
    "MultiStageCompressor": [
        ("P_out", "Final Outlet Pressure P_out [bar]", "press_bar", ()),
        ("n_stages", "Number of Compression Stages", "int", ()),
        ("efficiency", "Stage Isentropic Efficiency [0-1]", "float", ()),
        ("T_intercool", "Intercooler Outlet Temp [°C]", "temp_C", ()),
        ("dP_intercool", "Intercooler dP [bar]", "press_bar", ()),
    ],
    "Valve": [
        ("P_out", "Outlet Pressure P_out [bar]", "opt_press_bar", ()),
        ("dP", "Pressure Drop dP [bar] (blank=use P_out)", "opt_press_bar", ()),
    ],
    "Expander": [
        ("P_out", "Outlet Pressure P_out [bar]", "opt_press_bar", ()),
        ("pressure_ratio", "Pressure Ratio (blank=use P_out)", "opt_float", ()),
        ("efficiency", "Isentropic Efficiency [0-1]", "float", ()),
    ],
    "HeatExchanger": [
        ("spec", "HX Spec Mode", "enum", ("min_approach", "hot_outlet_temp", "cold_outlet_temp", "duty", "UA")),
        ("dT_min", "Min Approach Temp dT_min [K]", "float", ()),
        ("T_hot_out", "Hot Outlet Temp [°C] (optional)", "opt_temp_C", ()),
        ("T_cold_out", "Cold Outlet Temp [°C] (optional)", "opt_temp_C", ()),
        ("dP_hot", "Hot-Side dP [bar]", "press_bar", ()),
        ("dP_cold", "Cold-Side dP [bar]", "press_bar", ()),
    ],
    "Mixer": [
        ("P_out", "Outlet Pressure P_out [bar] (blank=min inlet)", "opt_press_bar", ()),
    ],
    "DirectContactCooler": [
        ("T_out", "Outlet Gas Temp T_out [°C]", "temp_C", ()),
        ("dP", "Pressure Drop dP [bar]", "press_bar", ()),
    ],
    "WaterWash": [
        ("T_out", "Outlet Gas Temp T_out [°C]", "temp_C", ()),
        ("dP", "Pressure Drop dP [bar]", "press_bar", ()),
        ("amine_removal_eff", "Amine Removal Efficiency [0-1]", "float", ()),
    ],
    "PipeSegment": [
        ("length_m", "Pipe Length [m]", "float", ()),
        ("diameter_m", "Inner Diameter [m]", "float", ()),
        ("elevation_m", "Elevation Change [m]", "float", ()),
    ],
    "Membrane": [
        ("stage_cut", "Stage Cut [0-1]", "float", ()),
        ("P_permeate", "Permeate Pressure [bar] (optional)", "opt_press_bar", ()),
        ("dP_retentate", "Retentate dP [bar]", "press_bar", ()),
    ],
    "Adsorber": [
        ("mode", "Regeneration Mode", "enum", ("tsa", "psa")),
        ("adsorbed_component", "Adsorbed Component", "str", ()),
        ("capture_fraction", "Capture Fraction [0-1]", "float", ()),
        ("T_desorb", "Desorption Temp [°C]", "temp_C", ()),
    ],
    "ShortcutColumn": [
        ("light_key", "Light Key Component", "str", ()),
        ("heavy_key", "Heavy Key Component", "str", ()),
        ("lk_recovery", "Light Key Recovery [0-1]", "float", ()),
        ("hk_recovery", "Heavy Key Recovery [0-1]", "float", ()),
        ("R_over_Rmin", "Reflux Ratio R/Rmin", "float", ()),
        ("P_cond", "Condenser Pressure [bar]", "press_bar", ()),
        ("P_reb", "Reboiler Pressure [bar]", "press_bar", ()),
    ],
}


class EditUnitParamsModal(ModalScreen[dict[str, Any] | None]):
    """Universal parameter & property-package editor for any unit operation."""

    DEFAULT_CSS = """
    EditUnitParamsModal {
        align: center middle;
    }
    #u-params-dialog {
        width: 72;
        max-width: 95%;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #u-params-scroll {
        height: auto;
        max-height: 20;
    }
    #u-params-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #u-params-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, unit_dict: dict[str, Any]) -> None:
        super().__init__()
        self._unit_name = str(unit_dict.get("name", "Unit"))
        self._unit_type = str(unit_dict.get("unit_type", ""))
        self._params = copy.deepcopy(unit_dict.get("params") or {})
        self._unit_pkg = unit_dict.get("property_package")
        self._schema = self._build_schema()

    def _build_schema(self) -> list[tuple[str, str, str, tuple[str, ...]]]:
        if self._unit_type in _UNIT_PARAM_SCHEMAS:
            return list(_UNIT_PARAM_SCHEMAS[self._unit_type])
        if self._unit_type == "Splitter":
            splits = self._params.get("splits") or {"out_1": 0.5, "out_2": 0.5}
            return [(f"__split__{k}", f"Split Fraction for '{k}' [0-1]", "float", ()) for k in splits]
        # Generic fallback for scalar params
        rows: list[tuple[str, str, str, tuple[str, ...]]] = []
        for k, v in self._params.items():
            if isinstance(v, (dict, list)) or isinstance(v, bool):
                continue
            if v is None:
                rows.append((k, f"{k} (blank=None)", "opt_float", ()))
            elif isinstance(v, int):
                rows.append((k, k, "int", ()))
            elif isinstance(v, float):
                rows.append((k, k, "float", ()))
            elif isinstance(v, str):
                rows.append((k, k, "str", ()))
        return rows

    def _format_initial(self, key: str, kind: str) -> str:
        if key.startswith("__split__"):
            sk = key[len("__split__"):]
            val = (self._params.get("splits") or {}).get(sk, 0.5)
            return f"{float(val):g}"
        val = self._params.get(key)
        if val is None:
            return ""
        if kind in ("temp_C", "opt_temp_C"):
            return f"{float(val) - 273.15:.2f}"
        if kind in ("press_bar", "opt_press_bar"):
            return f"{float(val) * 1.0e-5:.3f}"
        if kind == "duty_kW":
            return f"{float(val) * 1.0e-3:.2f}"
        return f"{val:g}" if isinstance(val, float) else str(val)

    def compose(self) -> ComposeResult:
        pkg_opts: list[tuple[str, str]] = [("(inherit flowsheet default)", "__inherit__")] + [
            (PROPERTY_PACKAGE_LABELS.get(pkg, pkg), pkg) for pkg in AVAILABLE_PROPERTY_PACKAGES
        ]
        init_pkg = str(self._unit_pkg) if self._unit_pkg in AVAILABLE_PROPERTY_PACKAGES else "__inherit__"

        with Vertical(id="u-params-dialog"):
            yield Label(f"Edit Parameters: {self._unit_name} ({self._unit_type})", classes="modal-title")
            with VerticalScroll(id="u-params-scroll"):
                for idx, (key, label, kind, choices) in enumerate(self._schema):
                    yield Label(f"{label}:", classes="field-label", markup=False)
                    wid = f"uparam-{idx}"
                    if kind == "enum" and choices:
                        cur = str(self._params.get(key, choices[0]))
                        if cur not in choices:
                            cur = choices[0]
                        yield Select([(c, c) for c in choices], value=cur, allow_blank=False, id=wid)
                    else:
                        yield Input(value=self._format_initial(key, kind), id=wid)
                yield Label("Unit Property Package Override (任意):", classes="field-label")
                yield Select(pkg_opts, value=init_pkg, allow_blank=False, id="uparam-pkg-select")
            yield Static("", id="uparam-error")
            with Horizontal(id="u-params-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Apply", id="btn-ok", variant="primary")

    def on_mount(self) -> None:
        if self._schema:
            self.query_one("#uparam-0").focus()
        else:
            self.query_one("#uparam-pkg-select", Select).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav_local(self, event)

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        err = self.query_one("#uparam-error", Static)
        err.update("")
        updated = copy.deepcopy(self._params)
        try:
            for idx, (key, label, kind, choices) in enumerate(self._schema):
                wid = f"#uparam-{idx}"
                if kind == "enum":
                    updated[key] = str(self.query_one(wid, Select).value)
                    continue
                raw = self.query_one(wid, Input).value.strip()
                if key.startswith("__split__"):
                    sk = key[len("__split__"):]
                    val = float(raw)
                    if not (0.0 <= val <= 1.0):
                        raise ValueError(f"{label} must be in [0, 1].")
                    updated.setdefault("splits", {})[sk] = val
                    continue
                if kind == "str":
                    updated[key] = raw
                elif kind == "int":
                    updated[key] = int(raw)
                elif kind == "float":
                    updated[key] = float(raw)
                elif kind == "opt_float":
                    updated[key] = float(raw) if raw != "" else None
                elif kind == "temp_C":
                    t_c = float(raw)
                    if t_c <= -273.15:
                        raise ValueError(f"{label} must be > -273.15 °C.")
                    updated[key] = t_c + 273.15
                elif kind == "opt_temp_C":
                    if raw == "":
                        updated[key] = None
                    else:
                        t_c = float(raw)
                        if t_c <= -273.15:
                            raise ValueError(f"{label} must be > -273.15 °C.")
                        updated[key] = t_c + 273.15
                elif kind == "press_bar":
                    p_bar = float(raw)
                    if p_bar < 0.0:
                        raise ValueError(f"{label} must be >= 0 bar.")
                    updated[key] = p_bar * 1.0e5
                elif kind == "opt_press_bar":
                    if raw == "":
                        updated[key] = None
                    else:
                        p_bar = float(raw)
                        if p_bar < 0.0:
                            raise ValueError(f"{label} must be >= 0 bar.")
                        updated[key] = p_bar * 1.0e5
                elif kind == "duty_kW":
                    updated[key] = (float(raw) * 1.0e3) if raw != "" else 0.0
        except ValueError as exc:
            err.update(f"[red]Invalid parameter: {exc}[/red]")
            return

        pkg_val = str(self.query_one("#uparam-pkg-select", Select).value)
        self.dismiss(
            {
                "params": updated,
                "property_package": None if pkg_val == "__inherit__" else pkg_val,
            }
        )
