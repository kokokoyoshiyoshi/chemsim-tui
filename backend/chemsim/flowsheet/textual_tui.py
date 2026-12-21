"""Rich + Textual interactive TUI for inspecting and editing ChemSim flowsheet topology.

Designed to be 100% Japanese-IME friendly: every action is accessible via
Arrow keys + Enter (or Mouse click) without requiring single-letter shortcuts.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    OptionList,
    Select,
    Static,
)
from textual.widgets.option_list import Option

from chemsim.fitting import get_fitting_samples, import_solvent_pipeline
from chemsim.flowsheet.objectives import run_with_objectives
from chemsim.units.internals import list_packings, list_trays
from chemsim.flowsheet.tui import (
    AVAILABLE_UNIT_TYPES,
    _as_flowsheet_dict,
    _default_save_filename,
    _draw_2d_map,
    _next_unique_stream_name,
    _next_unique_unit_name,
    _unit_ports,
    add_connection_to_flowsheet,
    add_unit_to_flowsheet,
    inspect_topology_connections,
    remove_connection_from_flowsheet,
    remove_unit_from_flowsheet,
    save_flowsheet_json,
    toggle_connection_tear,
)


def _is_effectively_displayed(widget: Any, stop_at: Any) -> bool:
    """Return True if `widget` and all ancestors up to `stop_at` have display=True."""
    cur = widget
    while cur is not None and cur is not stop_at:
        if not getattr(cur, "display", True):
            return False
        cur = getattr(cur, "parent", None)
    return True


def _modal_arrow_nav(screen: ModalScreen[Any], event: events.Key) -> bool:
    """Enable 100% Arrow-key + Enter navigation inside any ModalScreen (no Tab/mouse needed)."""
    if event.key not in ("up", "down", "left", "right"):
        return False

    focused = screen.focused
    # Let expanded Select dropdowns consume Up/Down natively
    if isinstance(focused, Select) and getattr(focused, "expanded", False):
        return False
    # Let Input consume Left/Right for text cursor editing
    if isinstance(focused, Input) and event.key in ("left", "right"):
        return False

    focusables = [
        w
        for w in screen.query("Select, Input, Checkbox, Button, OptionList")
        if w.can_focus and not w.disabled and _is_effectively_displayed(w, screen)
    ]
    if not focusables:
        return False

    # OptionList consumes Up/Down inside the list, but at boundaries (first/last item)
    # allow escaping to sibling buttons/controls when other focusables exist.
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

    if focused in focusables:
        idx = focusables.index(focused)
    else:
        idx = 0

    step = 1 if event.key in ("down", "right") else -1
    nxt = focusables[(idx + step) % len(focusables)]
    nxt.focus()
    try:
        nxt.scroll_visible(animate=False)
    except Exception:
        pass
    event.stop()
    return True


STAGE_TUTORIALS: dict[str, dict[str, Any]] = {
    "add_unit": {
        "title": "📖 チュートリアル：機器（Unit）の追加",
        "steps": [
            "1. 「Unit Type」で Enter を押し、↑/↓ で機器種別を選んで Enter。",
            "2. ↓ で「Unit Name」へ移動し、必要なら名前を編集（そのままでも自動採番されます）。",
            "3. ↓ で「Add Unit」へ移動して Enter で追加完了！",
        ],
        "tips": [
            "吸収塔・再生塔: Absorber / Stripper（閉ループの中核）",
            "省エネ・周辺機器: Flash + Compressor（LVC）、DirectContactCooler、WaterWash、MultiStageCompressor（110 bar CO₂ 圧縮）",
            "追加後は必ず「+ Flow」でストリームを接続しないと ISOLATED 警告になります。",
        ],
    },
    "add_flow": {
        "title": "📖 チュートリアル：ストリーム接続（Add Flow）＆ Tear 設定",
        "steps": [
            "1. From Unit / From Outlet Port（出口）と To Unit / To Inlet Port（入口）を ↑/↓ + Enter で選択。",
            "2. 循環ループを閉じる最後の 1 本（例: LeanToAbsorber や LVCCompressedVapor）には「Mark as Tear Stream (↺)」にチェック。",
            "3. ↓ で「Connect」を選び Enter で接続完了！",
        ],
        "tips": [
            "閉ループでは最低 1 本を Tear Stream (↺) にすると Wegstein 法で安定収束します。",
            "後から接続一覧で Enter → Toggle Tear でもいつでも切替可能です。",
        ],
    },
    "edit_blend": {
        "title": "📖 チュートリアル：溶媒ブレンド・循環量設定（SolventMakeup）",
        "steps": [
            "1. 各アミンの目標循環流量 [mol/s] を入力（混合アミン例: AMP=30, PZ=15）。",
            "2. ↓ で「Total Amine Concentration [wt%]」を入力（MEA 標準 30%、CCGT 高効率 35%、CESAR1 約 40〜45%）。",
            "3. ↓ で「Apply」を選び Enter で反映！",
        ],
        "tips": [
            "循環流量を上げると CO₂ 回収率は上がりますが、顕熱ロスが増えて SRD が悪化する場合があります。",
            "最適 L/G を見つけるには、反映後に「Run/目標」で 90% 回収の SRD を比較してください。",
        ],
    },
    "objectives": {
        "title": "📖 チュートリアル：目標設定・計算実行（Objectives / Run）",
        "steps": [
            "1. Mode を選択（Enter → ↑/↓ → Enter）：",
            "   • Evaluate KPIs & Target Checks: 現状条件で 1 回計算し、回収率・SRD の PASS/FAIL を判定",
            "   • Design Spec: 指定変数（例: Stripper:reboiler_duty）を逆算して目標値（例: 90% 回収）に一致",
            "   • 1D Optimize: 指定変数で任意の KPI・式を最小化/最大化",
            "   • Bayesian Optimize / Multi-Objective Pareto BO (ParEGO): 多変数・制約付きベイズ最適化",
            "2. 目標回収率 [%]・上限 SRD [GJ/tCO2]・各モード設定を入力し「Run」で Enter。",
        ],
        "tips": [
            "計算はバックグラウンドで走るため UI は固まりません。",
            "カスタム KPI 例: cooling_MW=abs(unit.LeanCooler.duty_kW)/1000",
        ],
    },
    "objectives_result": {
        "title": "📖 チュートリアル：計算結果の見方と次の一手",
        "steps": [
            "1. 上部の CONVERGED と PASS/FAIL を確認（未収束時は Tear 位置や流量を見直し）。",
            "2. 見るべき 2 大指標: ① CO₂ 回収率（目標 >= 90%）と ② SRD（低いほど省エネ、MEA 基準 ~3.6、LVC/CESAR1 ~3.2 GJ/tCO2）。",
            "3. Design Spec / Optimize / BO の結果をフローシートへ反映したい場合は「Apply Solved Params」（ParEGO 時はリストで選んで「Apply Selected Solution」）で Enter。",
        ],
        "tips": [
            "「Export Report」から計算結果の Markdown レポートを保存できます。",
            "さらに複数条件を一括比較したい場合は CLI の `parametric --cases-csv` や `pareto` を活用できます。",
        ],
    },
    "save": {
        "title": "📖 チュートリアル：フローシート JSON の保存と再現",
        "steps": [
            "1. 保存先ファイルパスを確認・編集して「Save」で Enter。",
            "2. 保存した JSON は CLI の `--flowsheet <path>` でいつでも完全再現できます。",
        ],
        "tips": [
            "前提条件・ストリーム CSV・D2 図・Obsidian Canvas を一式出力したい場合：",
            "  chemsim_cli.py simulate --flowsheet <保存先> --output sim.json --bundle-dir out_bundle",
        ],
    },
    "topology_menu": {
        "title": "📖 チュートリアル：トポロジ画面の基本操作（矢印 + Enter のみ）",
        "steps": [
            "1. ↑/↓ で行移動、←/→ で Units 表 ↔ Connections 表 を切替。",
            "2. 先頭行で ↑ を押すと上部ツールバーへ移動し、←/→ で全 10 ボタンを選択できます。",
            "3. 任意の機器・ストリーム上で Enter を押すと操作メニュー（接続・ブレンド編集・Tear 切替・削除・保存）が開きます。",
        ],
        "tips": [
            "日本語 IME が ON のままでも英字ショートカット不要で全操作が完結します。",
            "狭い端末（80×24）では 2D マップが自動退避します。ツールバーの「Map」で手動 ON/OFF 可能です。",
        ],
    },
}


class StageTutorialModal(ModalScreen[None]):
    """Context-sensitive per-stage tutorial popup (100% Arrow + Enter friendly)."""

    DEFAULT_CSS = """
    StageTutorialModal {
        align: center middle;
    }
    #tut-dialog {
        width: 78;
        max-width: 94%;
        height: auto;
        max-height: 90%;
        overflow-y: auto;
        padding: 1 2;
        border: round $success;
        background: $surface;
    }
    #tut-title {
        text-style: bold;
        color: $success;
        margin-bottom: 1;
    }
    #tut-body {
        height: auto;
        max-height: 16;
        overflow-y: auto;
        padding: 1;
        border: solid $panel;
        background: $panel;
        margin-bottom: 1;
    }
    #tut-buttons {
        height: auto;
        align-horizontal: right;
    }
    #tut-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, topic_key: str) -> None:
        super().__init__()
        self._topic_key = topic_key if topic_key in STAGE_TUTORIALS else "topology_menu"

    def compose(self) -> ComposeResult:
        tut = STAGE_TUTORIALS[self._topic_key]
        lines = [
            "[bold cyan]▶ 手順（矢印 + Enter で操作）:[/bold cyan]",
            *[f"  {s}" for s in tut["steps"]],
            "",
            "[bold yellow]💡 ポイント・ヒント:[/bold yellow]",
            *[f"  • {t}" for t in tut["tips"]],
        ]
        with Vertical(id="tut-dialog"):
            yield Label(tut["title"], id="tut-title")
            yield Static("\n".join(lines), id="tut-body")
            with Horizontal(id="tut-buttons"):
                yield Button("全体5工程ガイド", id="btn-tut-full")
                yield Button("閉じる (Enter)", id="btn-tut-close", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#btn-tut-close", Button).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Button.Pressed, "#btn-tut-close")
    def _on_close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tut-full")
    def _on_full_guide(self) -> None:
        self.app.push_screen(WorkflowGuideModal())


class ConfirmModal(ModalScreen[bool]):
    """Arrow-key + Enter / Mouse confirmation modal (No / Yes)."""

    DEFAULT_CSS = """
    ConfirmModal {
        align: center middle;
    }
    #confirm-dialog {
        width: 56;
        max-width: 94%;
        height: auto;
        max-height: 90%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #confirm-msg {
        margin-bottom: 1;
        text-style: bold;
    }
    #confirm-buttons {
        height: auto;
        align-horizontal: right;
    }
    #confirm-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-dialog"):
            yield Label(self._message, id="confirm-msg")
            with Horizontal(id="confirm-buttons"):
                yield Button("No", id="btn-no")
                yield Button("Yes", id="btn-yes", variant="error")

    def on_mount(self) -> None:
        self.query_one("#btn-no", Button).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(False)
        elif event.key in ("left", "right"):
            no_btn = self.query_one("#btn-no", Button)
            yes_btn = self.query_one("#btn-yes", Button)
            (yes_btn if self.focused is no_btn else no_btn).focus()

    @on(Button.Pressed, "#btn-no")
    def _on_no(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-yes")
    def _on_yes(self) -> None:
        self.dismiss(True)


class ItemActionModal(ModalScreen[str | None]):
    """Context menu modal opened by pressing Enter on a Unit or Connection row."""

    DEFAULT_CSS = """
    ItemActionModal {
        align: center middle;
    }
    #action-dialog {
        width: 52;
        max-width: 94%;
        height: auto;
        max-height: 90%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #action-title {
        margin-bottom: 1;
        text-style: bold;
        color: $accent;
    }
    """

    def __init__(self, title: str, actions: list[tuple[str, str]]) -> None:
        super().__init__()
        self._title = title
        self._actions = actions

    def compose(self) -> ComposeResult:
        with Vertical(id="action-dialog"):
            yield Label(self._title, id="action-title")
            opts = [Option(label, id=act_id) for act_id, label in self._actions]
            opts.append(Option("Cancel", id="__cancel__"))
            yield OptionList(*opts, id="action-list")

    def on_mount(self) -> None:
        ol = self.query_one("#action-list", OptionList)
        ol.highlighted = 0
        ol.focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(OptionList.OptionSelected, "#action-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        chosen = event.option.id
        self.dismiss(None if chosen in (None, "__cancel__") else chosen)


class AddUnitModal(ModalScreen[tuple[str, str] | None]):
    """Modal for adding a new unit operation (Arrow + Enter or Mouse)."""

    DEFAULT_CSS = """
    AddUnitModal {
        align: center middle;
    }
    #add-unit-dialog {
        width: 58;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    .modal-title {
        margin-bottom: 1;
        text-style: bold;
        color: $accent;
    }
    .field-label {
        margin-top: 1;
    }
    #add-unit-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #add-unit-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, fs_dict: dict[str, Any]) -> None:
        super().__init__()
        self._fs_dict = fs_dict
        self._custom_edited = False

    def compose(self) -> ComposeResult:
        default_type = AVAILABLE_UNIT_TYPES[0]
        default_name = _next_unique_unit_name(self._fs_dict, default_type)
        with Vertical(id="add-unit-dialog"):
            yield Label("Add Unit Operation", classes="modal-title")
            yield Label("Unit Type (↑/↓ + Enter):", classes="field-label")
            yield Select(
                [(ut, ut) for ut in AVAILABLE_UNIT_TYPES],
                value=default_type,
                allow_blank=False,
                id="unit-type-select",
            )
            yield Label("Unit Name (Enter to confirm):", classes="field-label")
            yield Input(value=default_name, id="unit-name-input")
            with Horizontal(id="add-unit-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Add Unit", id="btn-ok", variant="primary")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        self.query_one("#unit-type-select", Select).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Select.Changed, "#unit-type-select")
    def _on_type_changed(self, event: Select.Changed) -> None:
        if event.value and isinstance(event.value, str) and not self._custom_edited:
            inp = self.query_one("#unit-name-input", Input)
            inp.value = _next_unique_unit_name(self._fs_dict, event.value)

    @on(Input.Submitted, "#unit-name-input")
    def _on_input_submit(self) -> None:
        self._submit()

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        self._submit()

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("add_unit"))

    def _submit(self) -> None:
        sel = self.query_one("#unit-type-select", Select)
        inp = self.query_one("#unit-name-input", Input)
        u_type = str(sel.value)
        u_name = inp.value.strip() or _next_unique_unit_name(self._fs_dict, u_type)
        self.dismiss((u_type, u_name))


class AddFlowModal(ModalScreen[dict[str, Any] | None]):
    """Modal for connecting a flow stream between two unit ports."""

    DEFAULT_CSS = """
    AddFlowModal {
        align: center middle;
    }
    #add-flow-dialog {
        width: 64;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    .modal-title {
        margin-bottom: 1;
        text-style: bold;
        color: $accent;
    }
    .field-label {
        margin-top: 1;
    }
    #add-flow-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #add-flow-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, fs_dict: dict[str, Any], preferred_src: str | None = None) -> None:
        super().__init__()
        self._fs_dict = fs_dict
        self._info = inspect_topology_connections(fs_dict)
        self._units = list(fs_dict.get("units", []))
        self._units_by_name = {str(u["name"]): u for u in self._units}

        self._src_units = [
            str(u["name"]) for u in self._units if _unit_ports(u)[1]
        ]
        self._dst_units = [
            str(u["name"]) for u in self._units if _unit_ports(u)[0]
        ]
        self._init_src = (
            preferred_src
            if preferred_src in self._src_units
            else (self._src_units[0] if self._src_units else "")
        )
        self._init_dst = next(
            (u for u in self._dst_units if u != self._init_src),
            self._dst_units[0] if self._dst_units else "",
        )

    def _port_options(self, unit_name: str, is_outlet: bool) -> list[tuple[str, str]]:
        u = self._units_by_name.get(unit_name)
        if not u:
            return []
        inlets, outlets = _unit_ports(u)
        ports = outlets if is_outlet else inlets
        used = (
            {c["from_port"] for c in self._info["outgoing"].get(unit_name, [])}
            if is_outlet
            else {c["to_port"] for c in self._info["incoming"].get(unit_name, [])}
        )
        return [(f"{p}{' (used)' if p in used else ''}", p) for p in ports]

    def compose(self) -> ComposeResult:
        src_port_opts = self._port_options(self._init_src, is_outlet=True)
        dst_port_opts = self._port_options(self._init_dst, is_outlet=False)
        def_stream = _next_unique_stream_name(self._fs_dict)

        with Vertical(id="add-flow-dialog"):
            yield Label("Connect Flow Stream", classes="modal-title")
            yield Label("From Unit:", classes="field-label")
            yield Select(
                [(f"{n} ({self._units_by_name[n].get('unit_type')})", n) for n in self._src_units],
                value=self._init_src,
                allow_blank=False,
                id="src-unit-select",
            )
            yield Label("From Outlet Port:", classes="field-label")
            yield Select(
                src_port_opts,
                value=src_port_opts[0][1] if src_port_opts else Select.BLANK,
                allow_blank=False,
                id="src-port-select",
            )
            yield Label("To Unit:", classes="field-label")
            yield Select(
                [(f"{n} ({self._units_by_name[n].get('unit_type')})", n) for n in self._dst_units],
                value=self._init_dst,
                allow_blank=False,
                id="dst-unit-select",
            )
            yield Label("To Inlet Port:", classes="field-label")
            yield Select(
                dst_port_opts,
                value=dst_port_opts[0][1] if dst_port_opts else Select.BLANK,
                allow_blank=False,
                id="dst-port-select",
            )
            yield Label("Stream Name (Enter to connect):", classes="field-label")
            yield Input(value=def_stream, id="stream-name-input")
            yield Checkbox("Mark as Tear Stream (↺)", value=False, id="tear-checkbox")
            with Horizontal(id="add-flow-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Connect", id="btn-ok", variant="primary")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        self.query_one("#src-unit-select", Select).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Select.Changed, "#src-unit-select")
    def _on_src_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value in self._units_by_name:
            opts = self._port_options(event.value, is_outlet=True)
            port_sel = self.query_one("#src-port-select", Select)
            port_sel.set_options(opts)
            if opts:
                port_sel.value = opts[0][1]

    @on(Select.Changed, "#dst-unit-select")
    def _on_dst_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value in self._units_by_name:
            opts = self._port_options(event.value, is_outlet=False)
            port_sel = self.query_one("#dst-port-select", Select)
            port_sel.set_options(opts)
            if opts:
                port_sel.value = opts[0][1]

    @on(Input.Submitted, "#stream-name-input")
    def _on_input_submit(self) -> None:
        self._submit()

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        self._submit()

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("add_flow"))

    def _submit(self) -> None:
        src_u = str(self.query_one("#src-unit-select", Select).value)
        src_p = str(self.query_one("#src-port-select", Select).value)
        dst_u = str(self.query_one("#dst-unit-select", Select).value)
        dst_p = str(self.query_one("#dst-port-select", Select).value)
        s_name = self.query_one("#stream-name-input", Input).value.strip()
        is_tear = bool(self.query_one("#tear-checkbox", Checkbox).value)
        self.dismiss(
            {
                "from_unit": src_u,
                "from_port": src_p,
                "to_unit": dst_u,
                "to_port": dst_p,
                "stream_name": s_name or _next_unique_stream_name(self._fs_dict),
                "is_tear": is_tear,
            }
        )


class SaveModal(ModalScreen[str | None]):
    """Modal for saving the flowsheet JSON to disk."""

    DEFAULT_CSS = """
    SaveModal {
        align: center middle;
    }
    #save-dialog {
        width: 64;
        height: auto;
        padding: 1 2;
        border: round $success;
        background: $surface;
    }
    .modal-title {
        margin-bottom: 1;
        text-style: bold;
        color: $success;
    }
    #save-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #save-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, default_path: str) -> None:
        super().__init__()
        self._default_path = default_path

    def compose(self) -> ComposeResult:
        with Vertical(id="save-dialog"):
            yield Label("Save Flowsheet JSON", classes="modal-title")
            yield Label("Output path (Enter to save):")
            yield Input(value=self._default_path, id="save-path-input")
            with Horizontal(id="save-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Save", id="btn-ok", variant="success")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        self.query_one("#save-path-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Input.Submitted, "#save-path-input")
    def _on_submit(self) -> None:
        self.dismiss(self.query_one("#save-path-input", Input).value.strip() or None)

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        self.dismiss(self.query_one("#save-path-input", Input).value.strip() or None)

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("save"))


class EditSolventBlendModal(ModalScreen[dict[str, Any] | None]):
    """Modal for editing SolventMakeup blended amine flows (target_amine_flows) and wt%."""

    DEFAULT_CSS = """
    EditSolventBlendModal {
        align: center middle;
    }
    #blend-dialog {
        width: 62;
        height: auto;
        max-height: 90%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #blend-title {
        margin-bottom: 1;
        text-style: bold;
        color: $accent;
    }
    .blend-label {
        margin-top: 1;
        color: $text;
    }
    #blend-err {
        color: $error;
        height: auto;
        margin-top: 1;
    }
    #blend-btns {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    #blend-btns Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        unit_name: str,
        amine_flows: dict[str, float],
        wt_frac: float,
    ) -> None:
        super().__init__()
        self._unit_name = unit_name
        self._amine_names = list(amine_flows.keys())
        self._amine_flows = dict(amine_flows)
        self._wt_frac = float(wt_frac)

    def compose(self) -> ComposeResult:
        with Vertical(id="blend-dialog"):
            yield Label(
                f"Edit Solvent Blend: {self._unit_name} (target_amine_flows)",
                id="blend-title",
            )
            for idx, am in enumerate(self._amine_names):
                yield Label(f"{am} target flow [mol/s]:", classes="blend-label")
                yield Input(
                    value=f"{self._amine_flows[am]:.2f}",
                    id=f"blend-flow-{idx}",
                )
            yield Label("Total Amine Concentration [wt%]:", classes="blend-label")
            yield Input(value=f"{self._wt_frac * 100.0:.1f}", id="blend-wt-input")
            yield Static("", id="blend-err")
            with Horizontal(id="blend-btns"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Apply", variant="primary", id="btn-apply")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        if self._amine_names:
            self.query_one("#blend-flow-0", Input).focus()
        else:
            self.query_one("#blend-wt-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    def _try_apply(self) -> None:
        try:
            flows: dict[str, float] = {}
            for idx, am in enumerate(self._amine_names):
                raw = self.query_one(f"#blend-flow-{idx}", Input).value.strip()
                val = float(raw)
                if val < 0.0:
                    raise ValueError(f"{am} flow must be >= 0.")
                flows[am] = val
            total = sum(flows.values())
            if total <= 0.0:
                raise ValueError("Total amine flow must be > 0 mol/s.")
            wt_pct = float(self.query_one("#blend-wt-input", Input).value.strip())
            if not (0.0 < wt_pct < 100.0):
                raise ValueError("Amine wt% must be strictly between 0 and 100.")
        except ValueError as exc:
            self.query_one("#blend-err", Static).update(f"Invalid input: {exc}")
            return

        payload: dict[str, Any] = {
            "target_amine_mol_s": round(total, 4),
            "target_amine_wt_frac": round(wt_pct / 100.0, 6),
        }
        if len(flows) > 1:
            payload["target_amine_flows"] = flows
        elif len(flows) == 1:
            # Keep single-amine mode clean unless already blended
            payload["target_amine_flows"] = flows
        self.dismiss(payload)

    @on(Button.Pressed, "#btn-apply")
    def _on_apply(self) -> None:
        self._try_apply()

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("edit_blend"))


class EditColumnModal(ModalScreen[dict[str, Any] | None]):
    """Modal for editing Absorber/Stripper stage_model (equilibrium/rate_based) and internals sizing."""

    DEFAULT_CSS = """
    EditColumnModal {
        align: center middle;
    }
    #col-dialog {
        width: 72;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #col-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    #col-dialog Label {
        margin-top: 1;
        color: $text-muted;
    }
    #col-error {
        margin-top: 1;
        color: $error;
    }
    #col-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    #col-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, unit_name: str, unit_type: str, params: dict[str, Any]) -> None:
        super().__init__()
        self._unit_name = unit_name
        self._unit_type = unit_type
        self._params = copy.deepcopy(params or {})
        self._packings = list_packings()
        self._trays = list_trays()

    def _spec_options(self, int_type: str) -> list[tuple[str, str]]:
        specs = self._trays if int_type == "tray" else self._packings
        if not specs:
            return [("Default", "mellapak_250y" if int_type == "packing" else "sieve_tray_std")]
        return [(f"{s.name} ({s.id})", s.id) for s in specs]

    def compose(self) -> ComposeResult:
        stage_model = str(self._params.get("stage_model", "equilibrium"))
        if stage_model not in ("equilibrium", "rate_based"):
            stage_model = "equilibrium"
        n_stages = int(self._params.get("n_stages", 10))
        internals = dict(self._params.get("internals") or {})
        int_type = str(internals.get("type", "packing"))
        if int_type not in ("packing", "tray"):
            int_type = "packing"
        spec_opts = self._spec_options(int_type)
        valid_ids = {v for _, v in spec_opts}
        spec_id = str(internals.get("spec_id") or "")
        if spec_id not in valid_ids:
            spec_id = spec_opts[0][1]
        diameter_m = float(internals.get("diameter_m", 1.2))
        height_m = float(internals.get("height_m", 8.0))
        foaming_factor = float(internals.get("foaming_factor", 1.0))

        with Vertical(id="col-dialog"):
            yield Static(
                f"Edit Column Specs: {self._unit_name} ({self._unit_type})",
                id="col-title",
            )
            yield Label("Stage Model (equilibrium = 固定効率 / rate_based = 塔サイズ・流量連動):")
            yield Select(
                [
                    ("Equilibrium (固定 Murphree 効率)", "equilibrium"),
                    ("Rate-Based (充填/棚段 水力・物質移動連動)", "rate_based"),
                ],
                value=stage_model,
                allow_blank=False,
                id="col-stage-model",
            )
            yield Label("Number of Stages (段数):")
            yield Input(value=str(n_stages), id="col-n-stages")
            yield Label("Internals Type (充填塔 packing / 棚段塔 tray):")
            yield Select(
                [("Packing (充填塔)", "packing"), ("Tray (棚段塔)", "tray")],
                value=int_type,
                allow_blank=False,
                id="col-int-type",
            )
            yield Label("Internals Spec (充填物 / 棚段仕様):")
            yield Select(spec_opts, value=spec_id, allow_blank=False, id="col-spec-id")
            yield Label("Column Diameter [m] (塔径):")
            yield Input(value=f"{diameter_m:g}", id="col-diameter")
            yield Label("Packed Height [m] (充填層高さ; packing のみ有効):")
            yield Input(value=f"{height_m:g}", id="col-height")
            yield Label("Foaming / System Factor (0.3-1.0; 非発泡=1.0, アミン推奨 0.75-0.85):")
            yield Input(value=f"{foaming_factor:g}", id="col-foaming")
            yield Static("", id="col-error")
            with Horizontal(id="col-buttons"):
                yield Button("Cancel", id="btn-col-cancel")
                yield Button("Apply", id="btn-col-apply", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#col-stage-model", Select).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Select.Changed, "#col-int-type")
    def _on_int_type_changed(self, event: Select.Changed) -> None:
        int_type = str(event.value)
        opts = self._spec_options(int_type)
        spec_sel = self.query_one("#col-spec-id", Select)
        spec_sel.set_options(opts)
        spec_sel.value = opts[0][1]

    @on(Button.Pressed, "#btn-col-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-col-apply")
    def _on_apply(self) -> None:
        err_box = self.query_one("#col-error", Static)
        try:
            n_stages = int(self.query_one("#col-n-stages", Input).value.strip())
            if n_stages < 2:
                raise ValueError("n_stages must be >= 2.")
            diameter_m = float(self.query_one("#col-diameter", Input).value.strip())
            if diameter_m <= 0.0:
                raise ValueError("diameter_m must be > 0 m.")
            height_m = float(self.query_one("#col-height", Input).value.strip())
            if height_m <= 0.0:
                raise ValueError("height_m must be > 0 m.")
            foaming_factor = float(self.query_one("#col-foaming", Input).value.strip())
            if not (0.0 < foaming_factor <= 1.0):
                raise ValueError("foaming_factor must be in (0, 1].")
        except Exception as exc:
            err_box.update(f"Invalid input: {exc}")
            return

        stage_model = str(self.query_one("#col-stage-model", Select).value)
        int_type = str(self.query_one("#col-int-type", Select).value)
        spec_id = str(self.query_one("#col-spec-id", Select).value)

        out: dict[str, Any] = {
            "stage_model": stage_model,
            "n_stages": n_stages,
            "internals": {
                "type": int_type,
                "spec_id": spec_id,
                "diameter_m": diameter_m,
                "height_m": height_m,
                "foaming_factor": foaming_factor,
            },
        }
        self.dismiss(out)


class ObjectivesModal(ModalScreen[dict[str, Any] | None]):
    """Modal for defining user objectives (CO2 capture, specific heat duty, custom formula) & running."""

    DEFAULT_CSS = """
    ObjectivesModal {
        align: center middle;
    }
    #obj-dialog {
        width: 72;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $warning;
        background: $surface;
    }
    .modal-title {
        margin-bottom: 1;
        text-style: bold;
        color: $warning;
    }
    .field-label {
        margin-top: 1;
    }
    #obj-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #obj-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, fs_dict: dict[str, Any]) -> None:
        super().__init__()
        self._fs_dict = fs_dict

    def _has_absorption_columns(self) -> bool:
        return any(
            u.get("unit_type") in ("Absorber", "Stripper")
            for u in self._fs_dict.get("units", [])
        )

    def _default_generic_var(self) -> tuple[str, str]:
        """Return a sensible default (unit_or_feed, param_path) for any flowsheet."""
        units = self._fs_dict.get("units", [])
        by_name = {str(u.get("name")): u for u in units}
        if "Stripper" in by_name:
            return "Stripper", "reboiler_duty"
        if "LeanRichHX" in by_name:
            return "LeanRichHX", "dT_min"
        for u in units:
            ut = str(u.get("unit_type", ""))
            nm = str(u.get("name", ""))
            if ut in ("Heater", "Cooler"):
                return nm, "T_out"
            if ut in ("Compressor", "Pump", "Valve", "Flash"):
                return nm, "P_out"
            if ut == "HeatExchanger":
                return nm, "dT_min"
        feeds = self._fs_dict.get("feed_streams") or {}
        if feeds:
            first_feed = next(iter(feeds.keys()))
            return str(first_feed), "T_C"
        return "Stripper", "reboiler_duty"

    def _default_bo_vars_text(self, include_reboiler: bool) -> str:
        units_by_name = {
            str(u.get("name")): u for u in self._fs_dict.get("units", [])
        }
        parts: list[str] = []
        if "SolventMakeup" in units_by_name:
            cur_flow = float(
                (units_by_name["SolventMakeup"].get("params") or {}).get(
                    "target_amine_mol_s", 45.0
                )
            )
            lo = round(max(1.0, cur_flow * 0.7), 2)
            hi = round(cur_flow * 1.35, 2)
            parts.append(f"SolventMakeup:target_amine_mol_s:{lo}:{hi}")
        if "LeanRichHX" in units_by_name:
            parts.append("LeanRichHX:dT_min:4:16")
        if include_reboiler and "Stripper" in units_by_name:
            cur_q = float(
                (units_by_name["Stripper"].get("params") or {}).get(
                    "reboiler_duty", 1.85e6
                )
            )
            lo_q = round(max(1.0e4, cur_q * 0.65), 1)
            hi_q = round(cur_q * 1.45, 1)
            parts.append(f"Stripper:reboiler_duty:{lo_q}:{hi_q}")
        if not parts:
            u_def, p_def = self._default_generic_var()
            if p_def == "T_C":
                parts.append(f"{u_def}:T_C:25:80")
            elif p_def == "T_out":
                parts.append(f"{u_def}:T_out:300:360")
            elif p_def == "P_out":
                parts.append(f"{u_def}:P_out:100000:500000")
            else:
                parts.append(f"{u_def}:{p_def}:4:20")
        return ", ".join(parts)

    def _sync_mode_sections(self, mode: str) -> None:
        self.query_one("#ds-config-box", Vertical).display = mode == "design_spec"
        self.query_one("#opt-config-box", Vertical).display = mode == "optimize"
        is_bo = mode in ("bayes_opt", "parego")
        self.query_one("#bo-config-box", Vertical).display = is_bo
        if not is_bo:
            return
        vars_inp = self.query_one("#obj-bo-vars-input", Input)
        obj_inp = self.query_one("#obj-bo-obj-input", Input)
        hold_cb = self.query_one("#obj-bo-hold-cap", Checkbox)
        is_abs = self._has_absorption_columns()
        if mode == "bayes_opt":
            vars_inp.value = self._default_bo_vars_text(include_reboiler=False)
            obj_inp.value = (
                "specific_reboiler_duty_GJ_per_tCO2:min"
                if is_abs
                else "total_work_kW:min"
            )
            hold_cb.value = is_abs
        else:
            vars_inp.value = self._default_bo_vars_text(include_reboiler=True)
            obj_inp.value = (
                "specific_reboiler_duty_GJ_per_tCO2:min, co2_capture_rate_pct:max"
                if is_abs
                else "total_work_kW:min, cooler_duty_MW:max"
            )
            hold_cb.value = False

    def compose(self) -> ComposeResult:
        import os

        default_workers = min(4, max(1, os.cpu_count() or 1))
        is_abs = self._has_absorption_columns()
        ds_u, ds_p = self._default_generic_var()
        opt_u, opt_p = ("LeanRichHX", "dT_min") if is_abs else (ds_u, ds_p)
        with Vertical(id="obj-dialog"):
            yield Label("Define Objectives & Run Simulation", classes="modal-title")
            yield Label("Mode (↑/↓ + Enter):", classes="field-label")
            yield Select(
                [
                    ("Evaluate KPIs & Target Checks", "evaluate"),
                    ("Design Spec (Auto-Solve Any Variable -> Any Target)", "design_spec"),
                    ("1D Optimize (Minimize/Maximize Any Metric or Formula)", "optimize"),
                    ("Bayesian Optimize (GPR Multi-Var: Custom Vars/Constraints)", "bayes_opt"),
                    ("Multi-Objective Pareto BO (ParEGO: Pick from Pareto Front)", "parego"),
                ],
                value="evaluate",
                allow_blank=False,
                id="obj-mode-select",
            )
            yield Label("Target CO2 Capture Rate [%] (blank to skip for generic flowsheets):", classes="field-label")
            yield Input(value="90.0" if is_abs else "", placeholder="blank to skip", id="obj-cap-input")
            yield Label("Max Specific Heat Duty / SRD [GJ/tCO2] (blank to skip):", classes="field-label")
            yield Input(value="3.8" if is_abs else "", placeholder="blank to skip", id="obj-srd-input")
            yield Label("Optional Custom KPI Formula (name=expr, e.g. cooling_MW=abs(unit.LeanCooler.duty_kW)/1000):", classes="field-label")
            yield Input(value="", placeholder="name=expr (optional)", id="obj-custom-input")
            with Vertical(id="ds-config-box"):
                yield Label(
                    "Design Spec Manipulated Variable ('Unit:param' or 'FeedStream:T_C'):",
                    classes="field-label",
                )
                yield Input(value=f"{ds_u}:{ds_p}", id="obj-ds-var-input")
                yield Label(
                    "Design Spec Target Metric (KPI, stream.<Name>.T_C, unit.<Name>.duty_kW, or formula):",
                    classes="field-label",
                )
                yield Input(
                    value="co2_capture_rate_pct" if is_abs else "",
                    placeholder="e.g. stream.CleanGas.T_C",
                    id="obj-ds-metric-input",
                )
                yield Label(
                    "Design Spec Target Value (blank = use Target CO2 Capture above):",
                    classes="field-label",
                )
                yield Input(value="", placeholder="numeric target", id="obj-ds-target-input")
            with Vertical(id="opt-config-box"):
                yield Label(
                    "1D Optimize Variable ('Unit:param' or 'FeedStream:T_C'):",
                    classes="field-label",
                )
                yield Input(value=f"{opt_u}:{opt_p}", id="obj-opt-var-input")
                yield Label(
                    "1D Objective ('metric_or_expr:min|max', e.g. abs(unit.LeanCooler.duty_kW):min):",
                    classes="field-label",
                )
                yield Input(
                    value="specific_reboiler_duty_GJ_per_tCO2:min" if is_abs else "total_work_kW:min",
                    id="obj-opt-obj-input",
                )
            with Vertical(id="bo-config-box"):
                yield Label(
                    "Decision Variables (comma-separated 'Unit:param:min:max' or 'FeedStream:T_C:min:max'):",
                    classes="field-label",
                )
                yield Input(
                    value=self._default_bo_vars_text(include_reboiler=False),
                    id="obj-bo-vars-input",
                )
                yield Label(
                    "Objective(s) ('metric_or_expr:min|max'; comma-separated >=2 for ParEGO):",
                    classes="field-label",
                )
                yield Input(
                    value="specific_reboiler_duty_GJ_per_tCO2:min" if is_abs else "total_work_kW:min",
                    id="obj-bo-obj-input",
                )
                yield Label(
                    "Extra Constraints (comma-separated, e.g. stream.CleanGas.T_C<=45, absorber_max_T_C<=75):",
                    classes="field-label",
                )
                yield Input(value="", placeholder="optional constraints", id="obj-bo-con-input")
                yield Checkbox(
                    "Hold Target CO2 Capture via inner Design Spec (Stripper.reboiler_duty)",
                    value=is_abs,
                    id="obj-bo-hold-cap",
                )
                yield Label("BO Iterations (after LHS init):", classes="field-label")
                yield Input(value="8", id="obj-bo-iter-input")
                yield Label("Parallel Workers (Batch Kriging Believer):", classes="field-label")
                yield Input(value=str(default_workers), id="obj-bo-workers-input")
            yield Static("", id="obj-error")
            with Horizontal(id="obj-buttons"):
                yield Button("Cancel", id="btn-cancel")
                yield Button("Run", id="btn-ok", variant="warning")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        self._sync_mode_sections(str(self.query_one("#obj-mode-select", Select).value))
        self.query_one("#obj-mode-select", Select).focus()

    @on(Select.Changed, "#obj-mode-select")
    def _on_mode_changed(self, event: Select.Changed) -> None:
        self._sync_mode_sections(str(event.value))

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("objectives"))

    @on(Button.Pressed, "#btn-ok")
    def _on_ok(self) -> None:
        err_lbl = self.query_one("#obj-error", Static)
        err_lbl.update("")
        mode = str(self.query_one("#obj-mode-select", Select).value)
        cap_raw = self.query_one("#obj-cap-input", Input).value.strip()
        srd_raw = self.query_one("#obj-srd-input", Input).value.strip()
        custom_raw = self.query_one("#obj-custom-input", Input).value.strip()

        try:
            targets: list[dict[str, Any]] = []
            cap_val = float(cap_raw) if cap_raw else 90.0
            if cap_raw:
                targets.append(
                    {
                        "label": f"CO2 Capture >= {cap_val:.1f}%",
                        "metric": "co2_capture_rate_pct",
                        "op": ">=",
                        "value": cap_val,
                    }
                )
            if srd_raw:
                srd_val = float(srd_raw)
                targets.append(
                    {
                        "label": f"Specific Heat Duty <= {srd_val:.2f} GJ/tCO2",
                        "metric": "specific_reboiler_duty_GJ_per_tCO2",
                        "op": "<=",
                        "value": srd_val,
                    }
                )
        except ValueError as exc:
            err_lbl.update(f"[red]Invalid numeric target: {exc}[/red]")
            return

        custom_metrics: dict[str, str] = {}
        if custom_raw and "=" in custom_raw:
            cname, cexpr = custom_raw.split("=", 1)
            if cname.strip() and cexpr.strip():
                custom_metrics[cname.strip()] = cexpr.strip()

        spec: dict[str, Any] = {
            "mode": mode,
            "targets": targets,
            "custom_metrics": custom_metrics,
        }
        if mode == "design_spec":
            try:
                raw_ds_var = self.query_one("#obj-ds-var-input", Input).value.strip()
                if ":" not in raw_ds_var:
                    raise ValueError("Design Spec variable must be 'Unit:param' or 'FeedStream:T_C'.")
                ds_u, ds_p = raw_ds_var.split(":", 1)
                ds_metric = self.query_one("#obj-ds-metric-input", Input).value.strip() or "co2_capture_rate_pct"
                raw_ds_t = self.query_one("#obj-ds-target-input", Input).value.strip()
                ds_target = float(raw_ds_t) if raw_ds_t else cap_val
            except ValueError as exc:
                err_lbl.update(f"[red]Invalid Design Spec config: {exc}[/red]")
                return
            spec["design_spec"] = {
                "unit_name": ds_u.strip(),
                "param_path": ds_p.strip(),
                "min_value": None,
                "max_value": None,
                "target_metric": ds_metric,
                "target_value": ds_target,
                "target_tol": 0.1,
                "max_evals": 20,
            }
        elif mode == "optimize":
            try:
                raw_opt_var = self.query_one("#obj-opt-var-input", Input).value.strip()
                if ":" not in raw_opt_var:
                    raise ValueError("Optimize variable must be 'Unit:param' or 'FeedStream:T_C'.")
                opt_u, opt_p = raw_opt_var.split(":", 1)
                raw_opt_obj = self.query_one("#obj-opt-obj-input", Input).value.strip()
                if ":" in raw_opt_obj:
                    opt_metric, opt_sense = raw_opt_obj.rsplit(":", 1)
                    opt_sense = opt_sense.strip().lower()
                else:
                    opt_metric, opt_sense = (raw_opt_obj or "specific_reboiler_duty_GJ_per_tCO2"), "min"
                if opt_sense not in ("min", "max"):
                    raise ValueError(f"Objective sense must be 'min' or 'max', got '{opt_sense}'.")
            except ValueError as exc:
                err_lbl.update(f"[red]Invalid Optimize config: {exc}[/red]")
                return
            spec["optimize"] = {
                "unit_name": opt_u.strip(),
                "param_path": opt_p.strip(),
                "min_value": None,
                "max_value": None,
                "objective_metric": opt_metric.strip(),
                "objective_sense": opt_sense,
                "max_evals": 12,
            }
        elif mode in ("bayes_opt", "parego"):
            try:
                raw_vars = self.query_one("#obj-bo-vars-input", Input).value.strip()
                bo_vars: list[dict[str, Any]] = []
                for chunk in [c.strip() for c in raw_vars.split(",") if c.strip()]:
                    parts = chunk.split(":")
                    if len(parts) < 4:
                        raise ValueError(f"Variable must be 'Unit:param:min:max', got '{chunk}'.")
                    bo_vars.append(
                        {
                            "unit_name": parts[0].strip(),
                            "param_path": parts[1].strip(),
                            "min_value": float(parts[2]),
                            "max_value": float(parts[3]),
                        }
                    )
                if not bo_vars:
                    raise ValueError("Specify at least one decision variable.")

                raw_objs = self.query_one("#obj-bo-obj-input", Input).value.strip()
                parsed_objs: list[dict[str, str]] = []
                for chunk in [c.strip() for c in raw_objs.split(",") if c.strip()]:
                    if ":" in chunk:
                        m_name, s_val = chunk.rsplit(":", 1)
                        sense_s = s_val.strip().lower()
                    else:
                        m_name, sense_s = chunk, "min"
                    if sense_s not in ("min", "max"):
                        raise ValueError(f"Objective sense must be 'min' or 'max', got '{sense_s}'.")
                    parsed_objs.append({"metric": m_name.strip(), "sense": sense_s, "label": m_name.strip()})

                if mode == "parego" and len(parsed_objs) < 2:
                    raise ValueError("ParEGO requires at least 2 comma-separated objectives.")
                if not parsed_objs:
                    parsed_objs = [{"metric": "specific_reboiler_duty_GJ_per_tCO2", "sense": "min", "label": "SRD"}]

                raw_cons = self.query_one("#obj-bo-con-input", Input).value.strip()
                extra_cons: list[Any] = [c.strip() for c in raw_cons.split(",") if c.strip()]
                hold_cap = bool(self.query_one("#obj-bo-hold-cap", Checkbox).value)
                bo_iter = max(0, int(self.query_one("#obj-bo-iter-input", Input).value.strip() or "8"))
                bo_workers = max(1, int(self.query_one("#obj-bo-workers-input", Input).value.strip() or "1"))
            except ValueError as exc:
                err_lbl.update(f"[red]Invalid BO config: {exc}[/red]")
                return

            units_by_name = {
                str(u.get("name")): u for u in self._fs_dict.get("units", [])
            }
            ds_cfg = (
                {
                    "unit_name": "Stripper",
                    "param_path": "reboiler_duty",
                    "min_value": None,
                    "max_value": None,
                    "target_metric": "co2_capture_rate_pct",
                    "target_value": cap_val,
                    "target_tol": 0.15,
                    "max_evals": 14,
                }
                if (hold_cap and "Stripper" in units_by_name)
                else None
            )

            # Build constraints: include extra constraints + user targets (skip capture >= when held by inner DS)
            all_cons: list[Any] = list(extra_cons)
            for t in targets:
                if ds_cfg is not None and t.get("metric") == "co2_capture_rate_pct":
                    continue
                if mode == "parego" and any(o["metric"] == t.get("metric") for o in parsed_objs):
                    continue
                all_cons.append(t)

            if mode == "bayes_opt":
                spec["bayes_opt"] = {
                    "variables": bo_vars,
                    "objective_metric": parsed_objs[0]["metric"],
                    "objective_sense": parsed_objs[0]["sense"],
                    "constraints": all_cons,
                    "design_spec": ds_cfg,
                    "n_init": max(4, 2 * len(bo_vars)),
                    "n_iter": bo_iter,
                    "n_workers": bo_workers,
                }
            else:
                spec["parego"] = {
                    "variables": bo_vars,
                    "objectives": parsed_objs,
                    "constraints": all_cons,
                    "design_spec": ds_cfg,
                    "n_init": max(6, 2 * len(bo_vars) + 2),
                    "n_iter": bo_iter,
                    "n_workers": bo_workers,
                }
        self.dismiss(spec)


def format_objectives_report_markdown(
    result: dict[str, Any],
    fs_dict: dict[str, Any] | None = None,
) -> str:
    """Format an objectives/optimization result and flowsheet summary as a Markdown report."""
    fs = fs_dict or result.get("optimal_flowsheet") or {}
    fs_name = str(fs.get("name") or "flowsheet")
    sys_id = str(fs.get("system_id") or fs.get("system") or "N/A")
    ev = result.get("evaluation", {}) or {}
    kpis = result.get("kpis", {}) or {}
    sim_payload = result.get("simulation", {}) or {}
    mb = sim_payload.get("mass_balance", {}) or {}
    eb = sim_payload.get("energy_balance", {}) or {}

    lines = [
        f"# ChemSim Simulation & Optimization Report: {fs_name}",
        "",
        "## Overview",
        f"- **Flowsheet**: `{fs_name}`",
        f"- **Chemical System**: `{sys_id}`",
        f"- **Mode**: `{result.get('mode', 'evaluate')}`",
        f"- **Converged**: {'YES' if result.get('converged') else 'NO'}",
        f"- **Objectives**: {'ALL PASS' if result.get('all_passed') else 'CHECK FAILED'}",
    ]
    solver_msg = (result.get("solver_details") or {}).get("message")
    if solver_msg:
        lines.append(f"- **Solver**: {solver_msg}")

    cap = kpis.get("co2_capture_rate_pct")
    srd = kpis.get("specific_reboiler_duty_GJ_per_tCO2")
    qreb = kpis.get("reboiler_duty_MW")
    lines.extend(
        [
            "",
            "## Key Performance Indicators (KPIs)",
            "| Metric | Value | Unit |",
            "| :--- | ---: | :--- |",
            f"| CO2 Capture Rate | {f'{cap:.2f}' if cap is not None else 'N/A'} | % |",
            f"| Specific Reboiler Duty (SRD) | {f'{srd:.3f}' if srd is not None else 'N/A'} | GJ/tCO2 |",
            f"| Reboiler Duty (Q_reb) | {f'{qreb:.3f}' if qreb is not None else 'N/A'} | MW |",
        ]
    )

    m_err = mb.get("mass_rel_error", kpis.get("mass_balance_rel_error"))
    e_err = eb.get("energy_rel_error", kpis.get("energy_balance_rel_error"))
    if m_err is not None or e_err is not None:
        lines.extend(["", "## Material & Energy Balance"])
        if m_err is not None:
            m_status = "PASS" if float(m_err) < 1.0e-4 else "WARN"
            lines.append(f"- **Mass Balance ({m_status})**: rel_err = `{float(m_err):.2e}`")
        if e_err is not None:
            e_status = "PASS" if float(e_err) < 1.0e-3 else "WARN"
            q_mw = float(eb.get("Q_net_W", 0.0)) * 1.0e-6
            w_kw = float(eb.get("W_net_W", 0.0)) * 1.0e-3
            lines.append(
                f"- **Energy Balance ({e_status})**: rel_err = `{float(e_err):.2e}` "
                f"(Q_net = {q_mw:+.3f} MW, W_net = {w_kw:+.1f} kW)"
            )

    if ev.get("targets"):
        lines.extend(
            [
                "",
                "## Target Checks",
                "| Status | Target | Actual |",
                "| :--- | :--- | ---: |",
            ]
        )
        for t in ev["targets"]:
            st = "PASS" if t.get("passed") else "FAIL"
            act_s = f"{t['actual']:.4g}" if t.get("actual") is not None else "N/A"
            lines.append(f"| {st} | {t.get('label', '')} | {act_s} |")

    # Column hydraulics & danger zones (rate-based columns)
    unit_results = sim_payload.get("unit_results", {}) or {}
    hyd_entries = [
        (u_name, u_res["hydraulics"])
        for u_name, u_res in unit_results.items()
        if isinstance(u_res, dict) and isinstance(u_res.get("hydraulics"), dict)
    ]
    if hyd_entries:
        lines.extend(["", "## Column Hydraulics & Operating Limits (Flooding / Weeping)"])
        for u_name, hyd in hyd_entries:
            st = str(hyd.get("hydraulic_status", "OK"))
            max_fl = float(hyd.get("max_flooding_pct", 0.0))
            pk_st = hyd.get("peak_flood_stage")
            g_pk = hyd.get("gas_flow_at_peak_kg_s")
            g_fl = hyd.get("flood_gas_flow_kg_s")
            g_safe = hyd.get("design_max_gas_flow_kg_s")
            g_wp = hyd.get("weep_gas_flow_kg_s")
            g_min = hyd.get("min_gas_flow_kg_s")
            dp_kpa = float(hyd.get("total_dP_kPa", 0.0))
            emv = float(hyd.get("avg_E_MV_CO2", 0.0))
            lines.append(
                f"- **{u_name}** [{st}] (`{hyd.get('internals_type')}` / `{hyd.get('spec_id')}`, "
                f"D={hyd.get('diameter_m')} m): "
                f"Peak Flood = {max_fl:.1f}% (stage {pk_st}), "
                f"ΔP = {dp_kpa:.2f} kPa, avg E_MV(CO2) = {emv:.3f}"
            )
            if g_fl is not None and g_safe is not None and g_pk is not None:
                lines.append(
                    f"  - Flooding limit: current G = {g_pk:.3f} kg/s | "
                    f"safe max (80%) = {g_safe:.3f} kg/s | flood (100%) = {g_fl:.3f} kg/s"
                )
            if g_wp is not None and g_min is not None:
                td = hyd.get("turndown_ratio")
                td_txt = f" | turndown = {td:.2f}x" if td is not None else ""
                lines.append(
                    f"  - Weeping limit: min G = {g_min:.3f} kg/s | "
                    f"weep limit = {g_wp:.3f} kg/s{td_txt}"
                )
            for dz in hyd.get("danger_zones") or []:
                lines.append(f"  - **ALERT**: {dz}")

    units = fs.get("units", [])
    conns = fs.get("connections", [])
    if units:
        lines.extend(["", f"## Flowsheet Topology ({len(units)} Units, {len(conns)} Connections)"])
        for u in units:
            lines.append(f"- `{u.get('name', '?')}` ({u.get('type', '?')})")

    lines.append("")
    return "\n".join(lines)


class ObjectivesResultModal(ModalScreen[bool]):
    """Modal displaying KPI evaluation results, PASS/FAIL targets, and optional Apply button."""

    DEFAULT_CSS = """
    ObjectivesResultModal {
        align: center middle;
    }
    #res-dialog {
        width: 74;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $success;
        background: $surface;
    }
    #res-body {
        margin-bottom: 1;
    }
    #res-buttons {
        height: auto;
        align-horizontal: right;
    }
    #res-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(
        self,
        result: dict[str, Any],
        fs_dict: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._result = result
        self._fs_dict = fs_dict

    def compose(self) -> ComposeResult:
        res = self._result
        ev = res.get("evaluation", {})
        kpis = res.get("kpis", {})
        lines = [
            f"[bold cyan]Mode:[/bold cyan] {res.get('mode')}  |  "
            f"[bold]Converged:[/bold] {'[green]YES[/green]' if res.get('converged') else '[red]NO[/red]'}  |  "
            f"[bold]Objectives:[/bold] {'[green]ALL PASS[/green]' if res.get('all_passed') else '[yellow]CHECK FAILED[/yellow]'}",
            "",
        ]
        if res.get("solver_details", {}).get("message"):
            lines.append(f"[bold]Solver:[/bold] {res['solver_details']['message']}")
            lines.append("")

        cap = kpis.get("co2_capture_rate_pct")
        srd = kpis.get("specific_reboiler_duty_GJ_per_tCO2")
        qreb = kpis.get("reboiler_duty_MW")
        lines.append(
            f"  CO2 Capture : {f'{cap:.2f} %' if cap is not None else 'N/A'}"
            f"   |   Specific Heat Duty : {f'{srd:.3f} GJ/tCO2' if srd is not None else 'N/A'}"
            f"   |   Q_reb : {f'{qreb:.3f} MW' if qreb is not None else 'N/A'}"
        )

        # Material & Energy Balance closure summary
        sim_payload = res.get("simulation", {}) or {}
        mb = sim_payload.get("mass_balance", {}) or {}
        eb = sim_payload.get("energy_balance", {}) or {}
        m_err = mb.get("mass_rel_error", kpis.get("mass_balance_rel_error"))
        e_err = eb.get("energy_rel_error", kpis.get("energy_balance_rel_error"))
        if m_err is not None or e_err is not None:
            lines.append("")
            lines.append("[bold]Material & Energy Balance (マテバラ・エネバラ):[/bold]")
            if m_err is not None:
                m_badge = "[bold green]PASS[/bold green]" if float(m_err) < 1.0e-4 else "[bold red]WARN[/bold red]"
                m_in = mb.get("mass_in_kg_s")
                m_out = mb.get("mass_out_kg_s")
                comp_errs = mb.get("component_rel_error", {}) or {}
                worst_c = (
                    max(comp_errs.items(), key=lambda kv: float(kv[1])) if comp_errs else None
                )
                io_txt = (
                    f"  (IN={m_in:.3f} / OUT={m_out:.3f} kg/s)"
                    if (m_in is not None and m_out is not None)
                    else ""
                )
                wc_txt = f"  worst={worst_c[0]}:{float(worst_c[1]):.1e}" if worst_c else ""
                lines.append(f"  {m_badge}  Mass Balance   rel_err={float(m_err):.2e}{io_txt}{wc_txt}")
            if e_err is not None:
                e_badge = "[bold green]PASS[/bold green]" if float(e_err) < 1.0e-3 else "[bold red]WARN[/bold red]"
                q_mw = float(eb.get("Q_net_W", 0.0)) * 1.0e-6
                w_kw = float(eb.get("W_net_W", 0.0)) * 1.0e-3
                res_kw = float(eb.get("energy_residual_W", 0.0)) * 1.0e-3
                lines.append(
                    f"  {e_badge}  Energy Balance rel_err={float(e_err):.2e}  "
                    f"(Q_net={q_mw:+.3f} MW, W_net={w_kw:+.1f} kW, res={res_kw:+.2f} kW)"
                )

        # Column hydraulics & danger zones (rate-based columns)
        unit_results = sim_payload.get("unit_results", {}) or {}
        hyd_entries = [
            (u_name, u_res["hydraulics"])
            for u_name, u_res in unit_results.items()
            if isinstance(u_res, dict) and isinstance(u_res.get("hydraulics"), dict)
        ]
        if hyd_entries:
            lines.append("")
            lines.append("[bold]Column Hydraulics & Danger Zones (フラッディング・ウィーピング予想流量):[/bold]")
            for u_name, hyd in hyd_entries:
                st = str(hyd.get("hydraulic_status", "OK"))
                if st == "DANGER":
                    st_badge = "[bold red]DANGER[/bold red]"
                elif st == "WARNING":
                    st_badge = "[bold yellow]WARNING[/bold yellow]"
                else:
                    st_badge = "[bold green]OK[/bold green]"
                max_fl = float(hyd.get("max_flooding_pct", 0.0))
                pk_st = hyd.get("peak_flood_stage")
                dp_kpa = float(hyd.get("total_dP_kPa", 0.0))
                emv = float(hyd.get("avg_E_MV_CO2", 0.0))
                lines.append(
                    f"  {st_badge}  [bold]{u_name}[/bold] ({hyd.get('internals_type')}:{hyd.get('spec_id')}, "
                    f"D={hyd.get('diameter_m')}m)  Flood={max_fl:.1f}%(st.{pk_st})  "
                    f"ΔP={dp_kpa:.2f}kPa  E_MV={emv:.3f}"
                )
                g_pk = hyd.get("gas_flow_at_peak_kg_s")
                g_fl = hyd.get("flood_gas_flow_kg_s")
                g_safe = hyd.get("design_max_gas_flow_kg_s")
                if g_fl is not None and g_safe is not None and g_pk is not None:
                    lines.append(
                        f"        Flood Flow: G={g_pk:.3f} kg/s  |  Safe(80%)<={g_safe:.3f} kg/s  |  Flood(100%)={g_fl:.3f} kg/s"
                    )
                g_wp = hyd.get("weep_gas_flow_kg_s")
                g_min = hyd.get("min_gas_flow_kg_s")
                if g_wp is not None and g_min is not None:
                    td = hyd.get("turndown_ratio")
                    td_txt = f"  |  Turndown={td:.2f}x" if td is not None else ""
                    lines.append(
                        f"        Weep  Flow: G_min={g_min:.3f} kg/s  |  WeepLimit={g_wp:.3f} kg/s{td_txt}"
                    )
                for dz in hyd.get("danger_zones") or []:
                    lines.append(f"        [bold red]! {dz}[/bold red]")

        if ev.get("custom_metrics"):
            lines.append("")
            lines.append("[bold]Custom Metrics:[/bold]")
            for k, v in ev["custom_metrics"].items():
                lines.append(f"  - {k} = {v:.4g}")
        if ev.get("custom_errors"):
            for k, err in ev["custom_errors"].items():
                lines.append(f"  [red]- {k}: ERROR ({err})[/red]")

        if ev.get("targets"):
            lines.append("")
            lines.append("[bold]Target Checks:[/bold]")
            for t in ev["targets"]:
                badge = "[bold green]PASS[/bold green]" if t["passed"] else "[bold red]FAIL[/bold red]"
                act_s = f"{t['actual']:.4g}" if t["actual"] is not None else "N/A"
                lines.append(f"  {badge}  {t['label']}  (actual = {act_s})")

        can_apply = res.get("mode") in ("design_spec", "optimize", "bayes_opt", "parego")
        sd = res.get("solver_details") or {}
        pareto_front = sd.get("pareto_front") or []
        knee_idx = sd.get("knee_index")
        self._pareto_flowsheets: dict[int, dict[str, Any]] = sd.get("pareto_flowsheets") or {}
        self._selected_pareto_idx: int | None = int(knee_idx) if knee_idx is not None else None

        with Vertical(id="res-dialog"):
            yield Static("\n".join(lines), id="res-body")
            if res.get("mode") == "parego" and pareto_front:
                yield Label(
                    "Pareto Front Solutions (↑/↓ to choose a solution, then Apply):",
                    classes="field-label",
                )
                opts: list[Option] = []
                for p in pareto_front:
                    p_idx = int(p["index"])
                    star = "★Knee " if p_idx == knee_idx else "      "
                    obj_str = " | ".join(
                        f"{k.split('_')[-1]}={v:.3g}"
                        for k, v in (p.get("objectives") or {}).items()
                        if v is not None
                    )
                    prm_str = ", ".join(
                        f"{k.split('.')[-1]}={v:.3g}"
                        for k, v in (p.get("params") or {}).items()
                    )
                    opts.append(Option(f"{star}[#{p_idx:02d}] {obj_str}  ({prm_str})", id=str(p_idx)))
                yield OptionList(*opts, id="pareto-list")
            yield Static("", id="res-export-status")
            with Horizontal(id="res-buttons"):
                if can_apply:
                    btn_lbl = "Apply Selected Solution" if (res.get("mode") == "parego" and pareto_front) else "Apply Solved Params"
                    yield Button(btn_lbl, id="btn-apply", variant="success")
                yield Button("Export Report", id="btn-export-report", variant="default")
                yield Button("Close", id="btn-close", variant="primary")
                yield Button("Tutorial", id="btn-tutorial")

    def on_mount(self) -> None:
        if self.query("#pareto-list"):
            ol = self.query_one("#pareto-list", OptionList)
            if self._selected_pareto_idx is not None:
                for i in range(ol.option_count):
                    if ol.get_option_at_index(i).id == str(self._selected_pareto_idx):
                        ol.highlighted = i
                        break
            ol.focus()
        else:
            self.query_one("#btn-close", Button).focus()

    @on(OptionList.OptionHighlighted, "#pareto-list")
    def _on_pareto_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id and event.option.id.isdigit():
            self._selected_pareto_idx = int(event.option.id)

    @on(OptionList.OptionSelected, "#pareto-list")
    def _on_pareto_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id and event.option.id.isdigit():
            self._selected_pareto_idx = int(event.option.id)

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(False)
        else:
            _modal_arrow_nav(self, event)

    @on(Button.Pressed, "#btn-close")
    def _on_close(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#btn-apply")
    def _on_apply(self) -> None:
        if self._selected_pareto_idx is not None and self._selected_pareto_idx in self._pareto_flowsheets:
            self.dismiss(self._pareto_flowsheets[self._selected_pareto_idx])
        else:
            self.dismiss(True)

    @on(Button.Pressed, "#btn-export-report")
    def _on_export_report(self) -> None:
        fs = self._fs_dict or self._result.get("optimal_flowsheet") or {}
        raw_name = str(fs.get("name") or "flowsheet").strip() or "flowsheet"
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw_name).strip("_") or "flowsheet"
        default_path = f"{safe_name}_report.md"

        def _on_save_path(path_str: str | None) -> None:
            if not path_str:
                return
            try:
                out_path = Path(path_str)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                md = format_objectives_report_markdown(self._result, self._fs_dict)
                out_path.write_text(md, encoding="utf-8")
                self.query_one("#res-export-status", Static).update(
                    f"[bold green]Report saved to {out_path}[/bold green]"
                )
            except Exception as exc:
                self.query_one("#res-export-status", Static).update(
                    f"[bold red]Export failed: {exc}[/bold red]"
                )

        self.app.push_screen(SaveModal(default_path), callback=_on_save_path)

    @on(Button.Pressed, "#btn-tutorial")
    def _on_tutorial(self) -> None:
        self.app.push_screen(StageTutorialModal("objectives_result"))


WORKFLOW_STAGE_GUIDES: list[dict[str, Any]] = [
    {
        "id": "intake",
        "label": "1.方針・素材",
        "title": "工程 1: 対象溶媒の方針決めと素材渡し（CSV 手打ち不要）",
        "human": [
            "再現したい溶媒名・濃度・温度範囲（例: 40-120 C）を決める",
            "社内実験 Excel や有料論文 PDF があれば AI に渡す（公開論文は溶媒名のみで OK）",
        ],
        "ai": [
            "オープンアクセス論文を検索・表を抽出",
            "単位統一（bar/mmHg->kPa, mol/L->wt%）と標準 CSV 整形を自動実行",
        ],
        "check": [
            "温度単位 (C/K) と圧力単位 (kPa/bar) が元データと合っているか",
            "アミン濃度（wt% または mol/L）が想定配合と一致しているか",
        ],
        "prompt": "この論文PDF（または〇〇溶媒の公開論文）からChemSim用のVLE・密度CSVを作って単位チェックまでお願いします。",
    },
    {
        "id": "vle",
        "label": "2.VLE/e-NRTL",
        "title": "工程 2: VLE・e-NRTL フィッティングと目視チェック",
        "human": [
            "カルバメート形成有無の選択が化学的に妥当か確認する",
            "AI が出した等温線グラフ・最大誤差・単位ズレを目視で OK/NG 判断する",
        ],
        "ai": [
            "fit-vle / fit-enrtl を実行し、MAE・最大誤差・外れ点をレポート化",
        ],
        "check": [
            "吸収温度（40 C 付近）と再生温度（120 C 付近）の両方で大きく外れていないか",
            "bar と kPa の取り違えによる 100 倍ズレが起きていないか",
        ],
        "prompt": "作ったVLE CSVでKent-Eisenbergとe-NRTLをフィットして、温度別の誤差とパリティ結果をまとめてください。",
    },
    {
        "id": "props",
        "label": "3.物性・吸収熱",
        "title": "工程 3: 吸収熱・純成分物性・DFT（任意: 精度向上）",
        "human": [
            "吸収熱・密度・蒸気圧・pKa データがあれば渡す（無ければスキップ指示のみ）",
        ],
        "ai": [
            "fit-heat / fit-pure / fit-dft を実行して物性係数を更新",
        ],
        "check": [
            "吸収熱 dH_abs や液密度が常識範囲から大きく外れていないか",
        ],
        "prompt": "密度実測表と吸収熱データもフィットして反映してください。無い物性はデフォルト近似でOKです。",
    },
    {
        "id": "register",
        "label": "4.溶媒登録",
        "title": "工程 4: カスタム溶媒登録（イオン種の手動登録は不要）",
        "human": [
            "System ID と出典メモ（DOI・実験番号）を確認して登録を承認する",
            "※イオン状態（AmH+, AmCOO-, HCO3- 等）は speciate() が自動生成するため登録不要",
        ],
        "ai": [
            "register-system でローカル DB へ保存し、40 C での pH・イオン種・密度を検証",
        ],
        "check": [
            "出典（DOI や実験日）が後から追跡できる形で記録されているか",
            "pH と主要イオン種バランスが化学的に妥当か",
        ],
        "prompt": "このパラメータでカスタム溶媒を登録し、40 C での pH・自動生成イオン種・密度を確認してください。",
    },
    {
        "id": "run",
        "label": "5.閉ループ計算",
        "title": "工程 5: 閉ループ計算・目標値探索（Objectives / Run）",
        "human": [
            "目標回収率（例: 90%）や比較したい基準溶媒を決め、SRD・最高温度を確認する",
            "TUI の [Objectives / Run] ボタンからユーザー定義の目的関数を実行・確認できる",
        ],
        "ai": [
            "Design Spec / L/G スイープ / fit-column を実行し、基準溶媒との KPI 比較表を作成",
        ],
        "check": [
            "収束（converged=True）かつ物質・エネルギー収支誤差が十分小さいか",
            "比再沸熱負荷 SRD (GJ/tCO2) と吸収塔最高温度が妥当か",
        ],
        "prompt": "登録した溶媒でCO2回収率90%の閉ループ計算を回し、基準溶媒とSRD・ローディング・最高温度を比較してください。",
    },
]


class FittingModal(ModalScreen[dict[str, Any] | None]):
    """Interactive modal for loading VLE/property data, running solvent fitting, and registering custom systems."""

    DEFAULT_CSS = """
    FittingModal {
        align: center middle;
    }
    #fit-dialog {
        width: 78;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #fit-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    #fit-dialog Label {
        margin-top: 1;
        color: $text-muted;
    }
    #fit-result {
        margin-top: 1;
        padding: 0 1;
        border: round $primary-background-lighten-2;
        height: auto;
        max-height: 12;
        overflow-y: auto;
    }
    #fit-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    #fit-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        all_samples = get_fitting_samples()
        self._vle_samples: dict[str, dict[str, Any]] = {
            k: v for k, v in all_samples.items() if v.get("kind") == "vle" and v.get("csv_text")
        }
        self._last_result: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        opts: list[tuple[str, str]] = [
            (f"{v.get('title', k)} ({k})", k) for k, v in self._vle_samples.items()
        ]
        opts.append(("Custom local CSV file path", "__custom__"))
        first_key = next(iter(self._vle_samples), "__custom__")
        first_s = self._vle_samples.get(first_key, {})

        with Vertical(id="fit-dialog"):
            yield Static("Data Import & VLE Fitting (物性データ取込・フィッティング)", id="fit-title")
            yield Label("1. Data Source (サンプルデータまたはローカルCSV):")
            yield Select(opts, value=first_key, allow_blank=False, id="fit-sample-select")
            yield Label("Custom VLE CSV Path (カスタム選択時、または上書き用):")
            yield Input(value="", placeholder="/path/to/vle_data.csv", id="fit-csv-path")
            yield Label("2. Solvent / System Parameters (溶媒名 / System ID / 分子量):")
            yield Input(
                value=str(first_s.get("amine_name", "MY_AMINE")),
                placeholder="Amine name (e.g. MEA, AMP)",
                id="fit-amine",
            )
            default_sys = f"{first_s.get('amine_name', 'MY_AMINE')}_FIT"
            yield Input(
                value=default_sys,
                placeholder="System ID (e.g. MEA_FIT)",
                id="fit-sys-id",
            )
            yield Input(
                value=str(first_s.get("mw_g_mol", 61.08)),
                placeholder="Molecular weight [g/mol]",
                id="fit-mw",
            )
            yield Checkbox(
                "Forms carbamate (1級/2級アミン: カルバメート形成あり)",
                value=bool(first_s.get("forms_carbamate", True)),
                id="fit-carbamate",
            )
            yield Checkbox(
                "Register to local custom DB (ローカルDBへ登録)",
                value=True,
                id="fit-register",
            )
            yield Static("Select a dataset and press [Run Fit] to fit VLE parameters.", id="fit-result")
            with Horizontal(id="fit-buttons"):
                yield Button("Cancel", id="btn-fit-cancel")
                yield Button("Run Fit", id="btn-fit-run", variant="warning")
                yield Button("Apply to Flowsheet", id="btn-fit-apply", variant="success", disabled=True)

    def on_mount(self) -> None:
        self.query_one("#fit-sample-select", Select).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        else:
            _modal_arrow_nav(self, event)

    @on(Select.Changed, "#fit-sample-select")
    def _on_sample_changed(self, event: Select.Changed) -> None:
        key = str(event.value)
        s = self._vle_samples.get(key)
        if not s:
            return
        amine = str(s.get("amine_name", "MY_AMINE"))
        self.query_one("#fit-amine", Input).value = amine
        self.query_one("#fit-sys-id", Input).value = f"{amine}_FIT"
        self.query_one("#fit-mw", Input).value = str(s.get("mw_g_mol", 61.08))
        self.query_one("#fit-carbamate", Checkbox).value = bool(s.get("forms_carbamate", True))

    @on(Button.Pressed, "#btn-fit-cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-fit-apply")
    def _on_apply(self) -> None:
        self.dismiss(self._last_result)

    @on(Button.Pressed, "#btn-fit-run")
    def _on_run_fit(self) -> None:
        sample_key = str(self.query_one("#fit-sample-select", Select).value)
        csv_path_str = self.query_one("#fit-csv-path", Input).value.strip()
        amine_name = self.query_one("#fit-amine", Input).value.strip()
        sys_id = self.query_one("#fit-sys-id", Input).value.strip()
        mw_str = self.query_one("#fit-mw", Input).value.strip()
        forms_carb = bool(self.query_one("#fit-carbamate", Checkbox).value)
        do_register = bool(self.query_one("#fit-register", Checkbox).value)
        res_box = self.query_one("#fit-result", Static)

        try:
            mw_val = float(mw_str)
        except ValueError:
            res_box.update("[bold red]Invalid molecular weight (must be numeric).[/bold red]")
            return

        vle_csv_text = ""
        source_note = ""
        if csv_path_str:
            p = Path(csv_path_str)
            if not p.is_file():
                res_box.update(f"[bold red]CSV file not found: {p}[/bold red]")
                return
            vle_csv_text = p.read_text(encoding="utf-8")
            source_note = f"local file: {p.name}"
        elif sample_key in self._vle_samples:
            s = self._vle_samples[sample_key]
            vle_csv_text = str(s.get("csv_text", ""))
            source_note = str(s.get("source") or sample_key)
        else:
            res_box.update("[bold red]Specify a CSV file path or select a built-in sample.[/bold red]")
            return

        spec = {
            "amine_name": amine_name,
            "system_id": sys_id or f"{amine_name}_FIT",
            "mw_g_mol": mw_val,
            "forms_carbamate": forms_carb,
            "default_wt_frac": float(self._vle_samples.get(sample_key, {}).get("default_wt_frac", 0.30)),
            "source": source_note,
        }

        try:
            out = import_solvent_pipeline(spec, vle_csv=vle_csv_text, dry_run=not do_register)
            self._last_result = out
            vle_rep = (out.get("fit_reports") or {}).get("vle_kent_eisenberg", {})
            n_pts = vle_rep.get("n_points", "N/A")
            mae = vle_rep.get("mae_log10_P")
            rmse = vle_rep.get("rmse_log10_P")
            lines = [
                f"[bold green]Fit Completed:[/bold green] system_id=[bold]{out['system_id']}[/bold] "
                f"(registered={'YES' if out['registered'] else 'NO (dry-run)'})",
                f"  VLE points: {n_pts}  |  MAE(log10 P): {f'{mae:.4f}' if mae is not None else 'N/A'}"
                f"  |  RMSE(log10 P): {f'{rmse:.4f}' if rmse is not None else 'N/A'}",
            ]
            if out.get("warnings"):
                lines.append("[yellow]Warnings:[/yellow] " + "; ".join(out["warnings"][:2]))
            res_box.update("\n".join(lines))
            apply_btn = self.query_one("#btn-fit-apply", Button)
            apply_btn.disabled = not bool(out.get("registered"))
            if not apply_btn.disabled:
                apply_btn.focus()
        except Exception as exc:
            res_box.update(f"[bold red]Fitting failed: {exc}[/bold red]")


class WorkflowGuideModal(ModalScreen[None]):
    """Per-stage Human vs AI instruction modal (Arrow keys + Enter / Mouse)."""

    DEFAULT_CSS = """
    WorkflowGuideModal {
        align: center middle;
    }
    #guide-dialog {
        width: 90;
        max-width: 94%;
        height: auto;
        max-height: 92%;
        overflow-y: auto;
        padding: 1 2;
        border: round $accent;
        background: $surface;
    }
    #guide-title {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }
    #guide-stage-bar {
        height: 3;
        overflow-x: auto;
        margin-bottom: 1;
    }
    #guide-stage-bar Button {
        margin: 0 1 0 0;
        min-width: 10;
    }
    #guide-body {
        height: auto;
        max-height: 16;
        overflow-y: auto;
        padding: 1;
        border: solid $panel;
        background: $panel;
        margin-bottom: 1;
    }
    #guide-footer {
        height: auto;
        align-horizontal: right;
    }
    """

    def __init__(self, initial_stage: int = 0) -> None:
        super().__init__()
        self._stage_idx = max(0, min(len(WORKFLOW_STAGE_GUIDES) - 1, initial_stage))

    def compose(self) -> ComposeResult:
        with Vertical(id="guide-dialog"):
            yield Label(
                "Human vs AI 工程別ガイド (←/→ で切替・Enter/クリックで選択・Escで閉じる)",
                id="guide-title",
            )
            with Horizontal(id="guide-stage-bar"):
                for idx, stage in enumerate(WORKFLOW_STAGE_GUIDES):
                    yield Button(
                        stage["label"],
                        id=f"btn-stage-{idx}",
                        variant="primary" if idx == self._stage_idx else "default",
                    )
            yield Static("", id="guide-body")
            with Horizontal(id="guide-footer"):
                yield Button("閉じる (Esc)", id="btn-guide-close", variant="primary")

    def on_mount(self) -> None:
        self._render_stage()
        self.query_one(f"#btn-stage-{self._stage_idx}", Button).focus()

    def _render_stage(self) -> None:
        st = WORKFLOW_STAGE_GUIDES[self._stage_idx]
        for idx in range(len(WORKFLOW_STAGE_GUIDES)):
            btn = self.query_one(f"#btn-stage-{idx}", Button)
            btn.variant = "primary" if idx == self._stage_idx else "default"

        lines = [
            f"[bold cyan]{st['title']}[/bold cyan]",
            "",
            "[bold green]🧑 人間に求めること（判断・素材渡し）:[/bold green]",
            *[f"  • {item}" for item in st["human"]],
            "",
            "[bold cyan]🤖 AI に任せること（自動作業）:[/bold cyan]",
            *[f"  • {item}" for item in st["ai"]],
            "",
            "[bold yellow]✅ 目視チェックポイント:[/bold yellow]",
            *[f"  • {item}" for item in st["check"]],
            "",
            f"[dim]💬 AI への指示例:[/dim] 「{st['prompt']}」",
        ]
        self.query_one("#guide-body", Static).update("\n".join(lines))

    def on_key(self, event: events.Key) -> None:
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.dismiss(None)
        elif event.key == "left":
            self._stage_idx = (self._stage_idx - 1) % len(WORKFLOW_STAGE_GUIDES)
            self._render_stage()
            btn = self.query_one(f"#btn-stage-{self._stage_idx}", Button)
            btn.focus()
            btn.scroll_visible(animate=False)
            event.stop()
        elif event.key == "right":
            self._stage_idx = (self._stage_idx + 1) % len(WORKFLOW_STAGE_GUIDES)
            self._render_stage()
            btn = self.query_one(f"#btn-stage-{self._stage_idx}", Button)
            btn.focus()
            btn.scroll_visible(animate=False)
            event.stop()
        elif event.key == "down":
            close_btn = self.query_one("#btn-guide-close", Button)
            close_btn.focus()
            close_btn.scroll_visible(animate=False)
            event.stop()
        elif event.key == "up":
            btn = self.query_one(f"#btn-stage-{self._stage_idx}", Button)
            btn.focus()
            btn.scroll_visible(animate=False)
            event.stop()

    @on(Button.Pressed)
    def _on_btn(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-guide-close":
            self.dismiss(None)
        elif bid.startswith("btn-stage-"):
            try:
                self._stage_idx = int(bid.split("-")[-1])
                self._render_stage()
            except ValueError:
                pass


class ChemSimTopologyApp(App[dict[str, Any]]):
    """IME-friendly Rich + Textual flowsheet topology inspector and editor."""

    TITLE = "ChemSim Topology TUI"
    CSS = """
    Screen {
        layout: vertical;
    }
    #summary-bar {
        height: 1;
        padding: 0 1;
        background: $panel;
        color: $text;
    }
    #action-bar {
        height: 3;
        padding: 0 1;
        overflow-x: auto;
        background: $surface;
        border-bottom: solid $primary-darken-2;
    }
    #action-bar Button {
        margin: 0 1 0 0;
        min-width: 8;
        height: 1;
        border: none;
        padding: 0 1;
    }
    #map-panel {
        height: 14;
        padding: 0 1;
        border-bottom: solid $panel;
        overflow-x: auto;
    }
    #map-panel.compact {
        height: 8;
    }
    #map-panel.hidden {
        display: none;
    }
    #tables-row {
        height: 1fr;
        min-height: 6;
    }
    #units-pane {
        width: 42%;
        border-right: solid $panel;
        padding: 0 1;
    }
    #conns-pane {
        width: 58%;
        padding: 0 1;
    }
    .pane-title {
        text-style: bold;
        color: $accent;
        height: 1;
    }
    .pane-title.active-pane {
        color: $success;
        text-style: bold underline;
    }
    DataTable {
        height: 1fr;
    }
    #detail-bar {
        height: 3;
        padding: 0 1;
        border-top: solid $panel;
        background: $panel;
        overflow-x: auto;
    }
    #status-bar {
        height: 1;
        padding: 0 1;
        background: $surface;
        color: $success;
    }
    #status-bar.error {
        color: $error;
    }
    """

    BINDINGS = [
        ("escape", "request_quit", "Quit"),
    ]

    _ACTION_BUTTON_IDS = (
        "btn-add-unit",
        "btn-add-flow",
        "btn-objectives",
        "btn-guide",
        "btn-fit",
        "btn-toggle-tear",
        "btn-delete",
        "btn-toggle-map",
        "btn-save",
        "btn-quit",
    )

    def __init__(
        self,
        flowsheet: Any,
        *,
        save_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.fs_dict: dict[str, Any] = copy.deepcopy(_as_flowsheet_dict(flowsheet))
        self.save_path: str = str(save_path) if save_path else _default_save_filename(self.fs_dict)
        self.dirty: bool = False
        self.show_map: bool = True
        self._user_toggled_map: bool = False
        self._selected_unit: str | None = None
        self._selected_stream: str | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("", id="summary-bar")
        with Horizontal(id="action-bar"):
            yield Button("+ Unit", id="btn-add-unit", variant="primary")
            yield Button("+ Flow", id="btn-add-flow", variant="primary")
            yield Button("Run/目標", id="btn-objectives", variant="warning")
            yield Button("Guide", id="btn-guide")
            yield Button("Fit/物性", id="btn-fit")
            yield Button("Tear", id="btn-toggle-tear")
            yield Button("Delete", id="btn-delete", variant="error")
            yield Button("Map", id="btn-toggle-map")
            yield Button("Save", id="btn-save", variant="success")
            yield Button("Quit", id="btn-quit")
        yield Static("", id="map-panel")
        with Horizontal(id="tables-row"):
            with Vertical(id="units-pane"):
                yield Label("▶ Units (Enter=Menu)", classes="pane-title active-pane", id="units-title")
                yield DataTable(id="units-table", cursor_type="row")
            with Vertical(id="conns-pane"):
                yield Label("  Connections (Enter=Menu)", classes="pane-title", id="conns-title")
                yield DataTable(id="conns-table", cursor_type="row")
        yield Static("", id="detail-bar")
        yield Static(
            "操作: ↑↓←→ 移動 | Enter 決定・メニュー | Esc 戻る/終了（日本語IMEのままOK）",
            id="status-bar",
        )
        yield Footer()

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_layout()
        self._refresh_map_and_detail()

    def _apply_responsive_layout(self) -> None:
        h = self.size.height or 30
        if not self._user_toggled_map:
            # Automatically hide map on very short terminals (<26 rows) so tables remain usable
            self.show_map = h >= 26
        map_widget = self.query_one("#map-panel", Static)
        map_widget.set_class(not self.show_map, "hidden")
        map_widget.set_class(self.show_map and h < 34, "compact")

    def _update_pane_focus_labels(self) -> None:
        focused = self.focused
        u_title = self.query_one("#units-title", Label)
        c_title = self.query_one("#conns-title", Label)
        is_u = isinstance(focused, DataTable) and focused.id == "units-table"
        is_c = isinstance(focused, DataTable) and focused.id == "conns-table"
        u_title.update(f"{'▶' if is_u else ' '} Units (Enter=Menu)")
        c_title.update(f"{'▶' if is_c else ' '} Connections (Enter=Menu)")
        u_title.set_class(is_u, "active-pane")
        c_title.set_class(is_c, "active-pane")

    def on_mount(self) -> None:
        u_tbl = self.query_one("#units-table", DataTable)
        u_tbl.add_columns("Unit", "Type", "IN", "OUT", "Status")
        c_tbl = self.query_one("#conns-table", DataTable)
        c_tbl.add_columns("Stream", "From (Unit:port)", "To (Unit:port)", "Flags")

        self._apply_responsive_layout()
        self._refresh_views()
        if self.fs_dict.get("units"):
            u_tbl.focus()
        else:
            self.query_one("#btn-add-unit", Button).focus()
        self._update_pane_focus_labels()

    def _set_status(self, message: str, *, is_error: bool = False) -> None:
        bar = self.query_one("#status-bar", Static)
        bar.update(message)
        bar.set_class(is_error, "error")

    def _refresh_views(self) -> None:
        info = inspect_topology_connections(self.fs_dict)
        units = info["units"]
        conns = info["connections"]

        dirty_mark = " *" if self.dirty else ""
        health = "[green]OK[/green]" if info["ok"] else f"[yellow]{len(info['warnings'])} WARN[/yellow]"
        self.query_one("#summary-bar", Static).update(
            f"[bold cyan]{info['name']}{dirty_mark}[/bold cyan]  |  "
            f"System: [bold]{info['chemical_system_id']}[/bold] ({info['property_package']})  |  "
            f"Units: {len(units)}  Connections: {len(conns)}  Tears: {len(info['tear_streams'])}  |  {health}"
        )

        # Units table
        u_tbl = self.query_one("#units-table", DataTable)
        prev_u_row = u_tbl.cursor_row if u_tbl.row_count > 0 else 0
        u_tbl.clear()
        for u in units:
            un = str(u["name"])
            ut = str(u.get("unit_type", ""))
            nin = len(info["incoming"].get(un, []))
            nout = len(info["outgoing"].get(un, []))
            st = Text("ISOLATED", style="bold red") if un in info["isolated_units"] else Text("OK", style="green")
            u_tbl.add_row(un, ut, str(nin), str(nout), st, key=un)
        if units:
            target_r = min(prev_u_row, len(units) - 1)
            u_tbl.move_cursor(row=target_r)
            self._selected_unit = str(units[target_r]["name"])
        else:
            self._selected_unit = None

        # Connections table
        c_tbl = self.query_one("#conns-table", DataTable)
        prev_c_row = c_tbl.cursor_row if c_tbl.row_count > 0 else 0
        c_tbl.clear()
        for c in conns:
            sn = str(c["stream_name"])
            src = f"{c.get('from_unit')}:{c.get('from_port')}"
            dst = f"{c.get('to_unit')}:{c.get('to_port')}"
            flags = Text("TEAR ↺", style="bold yellow") if c.get("is_tear") else Text("")
            if sn in info["dangling_connections"]:
                flags = Text("BROKEN", style="bold red")
            c_tbl.add_row(sn, src, dst, flags, key=sn)
        if conns:
            target_c = min(prev_c_row, len(conns) - 1)
            c_tbl.move_cursor(row=target_c)
            self._selected_stream = str(conns[target_c]["stream_name"])
        else:
            self._selected_stream = None

        self._refresh_map_and_detail(info)

    def _refresh_map_and_detail(self, info: dict[str, Any] | None = None) -> None:
        if info is None:
            info = inspect_topology_connections(self.fs_dict)
        map_w = max(56, min(110, (self.size.width or 100) - 4))
        map_h = 7 if (self.size.height or 30) < 34 else 13
        map_lines = _draw_2d_map(
            info,
            width=map_w,
            height=map_h,
            color=False,
            selected_unit=self._selected_unit,
            selected_stream=self._selected_stream,
        )
        map_widget = self.query_one("#map-panel", Static)
        map_widget.update("\n".join(map_lines))
        map_widget.set_class(not self.show_map, "hidden")

        det = self.query_one("#detail-bar", Static)
        if self.focused is self.query_one("#conns-table", DataTable) and self._selected_stream:
            cn = next((c for c in info["connections"] if c["stream_name"] == self._selected_stream), None)
            if cn:
                tear_s = "[yellow]YES (Tear ↺)[/yellow]" if cn.get("is_tear") else "No"
                det.update(
                    f"[bold yellow]Stream: {cn['stream_name']}[/bold yellow]   (Enter = Stream Menu)\n"
                    f"  Route: {cn['from_unit']}:{cn['from_port']}  --->  {cn['to_unit']}:{cn['to_port']}\n"
                    f"  Tear : {tear_s}"
                )
                return

        if self._selected_unit:
            ins = ", ".join(
                f"{c['stream_name']}({c['from_unit']}->{c['to_port']})"
                for c in info["incoming"].get(self._selected_unit, [])
            ) or "none"
            outs = ", ".join(
                f"{c['stream_name']}({c['from_port']}->{c['to_unit']})"
                for c in info["outgoing"].get(self._selected_unit, [])
            ) or "none"
            det.update(
                f"[bold green]Unit: {self._selected_unit}[/bold green]   (Enter = Unit Menu)\n"
                f"  IN : {ins}\n"
                f"  OUT: {outs}"
            )
        else:
            det.update("[yellow]Empty flowsheet — press Enter on '+ Add Unit' above to start.[/yellow]")

    def on_key(self, event: events.Key) -> None:
        focused = self.focused
        if isinstance(focused, Button) and focused.id in self._ACTION_BUTTON_IDS:
            idx = self._ACTION_BUTTON_IDS.index(focused.id)
            if event.key == "left":
                nxt = self._ACTION_BUTTON_IDS[(idx - 1) % len(self._ACTION_BUTTON_IDS)]
                btn = self.query_one(f"#{nxt}", Button)
                btn.focus()
                btn.scroll_visible(animate=False)
                self._update_pane_focus_labels()
                event.stop()
            elif event.key == "right":
                nxt = self._ACTION_BUTTON_IDS[(idx + 1) % len(self._ACTION_BUTTON_IDS)]
                btn = self.query_one(f"#{nxt}", Button)
                btn.focus()
                btn.scroll_visible(animate=False)
                self._update_pane_focus_labels()
                event.stop()
            elif event.key == "down":
                self.query_one("#units-table", DataTable).focus()
                self._update_pane_focus_labels()
                event.stop()
        elif isinstance(focused, DataTable):
            if event.key == "right" and focused.id == "units-table":
                self.query_one("#conns-table", DataTable).focus()
                self._update_pane_focus_labels()
                self._refresh_map_and_detail()
                event.stop()
            elif event.key == "left" and focused.id == "conns-table":
                self.query_one("#units-table", DataTable).focus()
                self._update_pane_focus_labels()
                self._refresh_map_and_detail()
                event.stop()
            elif event.key == "up" and (focused.cursor_row == 0 or focused.row_count == 0):
                target_btn = "#btn-add-flow" if focused.id == "conns-table" else "#btn-add-unit"
                btn = self.query_one(target_btn, Button)
                btn.focus()
                btn.scroll_visible(animate=False)
                self._update_pane_focus_labels()
                event.stop()

    @on(DataTable.RowHighlighted, "#units-table")
    def _on_unit_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._selected_unit = str(event.row_key.value) if event.row_key and event.row_key.value else None
        self._refresh_map_and_detail()

    @on(DataTable.RowHighlighted, "#conns-table")
    def _on_conn_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._selected_stream = str(event.row_key.value) if event.row_key and event.row_key.value else None
        self._refresh_map_and_detail()

    @on(DataTable.RowSelected, "#units-table")
    def _on_unit_selected(self, event: DataTable.RowSelected) -> None:
        u_name = str(event.row_key.value) if event.row_key and event.row_key.value else None
        if not u_name:
            return
        self._selected_unit = u_name
        unit_obj = next((u for u in self.fs_dict.get("units", []) if u.get("name") == u_name), None)
        actions: list[tuple[str, str]] = []
        if unit_obj and unit_obj.get("unit_type") in ("Absorber", "Stripper"):
            actions.append(("edit_column", "Edit Column Specs (塔サイズ・Rate-Based 編集)"))
        if unit_obj and unit_obj.get("unit_type") == "SolventMakeup":
            actions.append(("edit_blend", "Edit Solvent Blend / Amine Flows"))
        actions.extend(
            [
                ("connect", f"+ Add Flow from {u_name}"),
                ("add_unit", "+ Add New Unit"),
                ("delete", f"Delete {u_name}"),
                ("save", "Save Flowsheet JSON"),
                ("tutorial", "📖 Tutorial (操作ガイド)"),
            ]
        )
        self.push_screen(
            ItemActionModal(
                f"Unit: {u_name}",
                actions,
            ),
            callback=lambda act: self._handle_unit_action(u_name, act),
        )

    @on(DataTable.RowSelected, "#conns-table")
    def _on_conn_selected(self, event: DataTable.RowSelected) -> None:
        s_name = str(event.row_key.value) if event.row_key and event.row_key.value else None
        if not s_name:
            return
        self._selected_stream = s_name
        self.push_screen(
            ItemActionModal(
                f"Stream: {s_name}",
                [
                    ("toggle_tear", "Toggle Tear [TEAR ↺]"),
                    ("add_flow", "+ Add New Flow"),
                    ("delete", f"Delete {s_name}"),
                    ("save", "Save Flowsheet JSON"),
                    ("tutorial", "📖 Tutorial (操作ガイド)"),
                ],
            ),
            callback=lambda act: self._handle_conn_action(s_name, act),
        )

    def _handle_unit_action(self, u_name: str, action: str | None) -> None:
        if action == "edit_column":
            self._open_edit_column(u_name)
        elif action == "edit_blend":
            self._open_edit_solvent_blend(u_name)
        elif action == "connect":
            self._open_add_flow(preferred_src=u_name)
        elif action == "add_unit":
            self._open_add_unit()
        elif action == "delete":
            self._confirm_delete_unit(u_name)
        elif action == "save":
            self._open_save()
        elif action == "tutorial":
            self.push_screen(StageTutorialModal("topology_menu"))

    def _open_edit_column(self, u_name: str) -> None:
        unit_obj = next((u for u in self.fs_dict.get("units", []) if u.get("name") == u_name), None)
        if not unit_obj:
            return
        u_type = str(unit_obj.get("unit_type") or "Absorber")
        params = unit_obj.setdefault("params", {})

        def _on_apply(res: dict[str, Any] | None) -> None:
            if res is None:
                return
            params["stage_model"] = res["stage_model"]
            params["n_stages"] = res["n_stages"]
            if res["stage_model"] == "rate_based":
                params["internals"] = res["internals"]
            else:
                params.pop("internals", None)
            self.dirty = True
            self._refresh_views()
            if res["stage_model"] == "rate_based":
                it = res["internals"]
                self._set_status(
                    f"Updated '{u_name}' to rate_based ({it['type']}:{it['spec_id']}, "
                    f"D={it['diameter_m']}m, H={it['height_m']}m, N={res['n_stages']})."
                )
            else:
                self._set_status(
                    f"Updated '{u_name}' to equilibrium (N={res['n_stages']})."
                )

        self.push_screen(
            EditColumnModal(u_name, u_type, params),
            callback=_on_apply,
        )

    def _open_edit_solvent_blend(self, u_name: str) -> None:
        unit_obj = next((u for u in self.fs_dict.get("units", []) if u.get("name") == u_name), None)
        if not unit_obj:
            return
        params = unit_obj.setdefault("params", {})
        existing = params.get("target_amine_flows")
        sys_id = str(self.fs_dict.get("chemical_system_id", ""))
        amine_names: list[str] = []
        try:
            from chemsim.thermo.systems import get_system

            sys_obj = get_system(sys_id)
            amine_names = [a.component_name for a in sys_obj.amines]
        except Exception:
            amine_names = []
        if isinstance(existing, dict) and existing:
            for k in existing:
                if str(k) not in amine_names:
                    amine_names.append(str(k))
        if not amine_names:
            amine_names = [str(params.get("amine_component") or "AMINE")]

        total_fallback = float(params.get("target_amine_mol_s", 45.0))
        eq_share = total_fallback / max(1, len(amine_names))
        init_flows = {
            am: float(existing[am]) if (isinstance(existing, dict) and am in existing) else eq_share
            for am in amine_names
        }
        wt_frac = float(params.get("target_amine_wt_frac", 0.30))

        def _on_apply(res: dict[str, Any] | None) -> None:
            if not res:
                return
            params.update(res)
            self.dirty = True
            self._refresh_views()
            flows_str = ", ".join(
                f"{k}={v:.1f}" for k, v in (res.get("target_amine_flows") or {}).items()
            )
            self._set_status(
                f"Updated {u_name}: {flows_str} mol/s, wt%={res['target_amine_wt_frac']*100:.1f}%."
            )

        self.push_screen(EditSolventBlendModal(u_name, init_flows, wt_frac), callback=_on_apply)

    def _handle_conn_action(self, s_name: str, action: str | None) -> None:
        if action == "toggle_tear":
            state = toggle_connection_tear(self.fs_dict, s_name)
            self.dirty = True
            self._refresh_views()
            self._set_status(f"Stream '{s_name}' tear = {state}.")
        elif action == "add_flow":
            self._open_add_flow(preferred_src=self._selected_unit)
        elif action == "delete":
            self._confirm_delete_stream(s_name)
        elif action == "save":
            self._open_save()
        elif action == "tutorial":
            self.push_screen(StageTutorialModal("topology_menu"))

    @on(Button.Pressed, "#btn-fit")
    def _btn_fit(self) -> None:
        self._open_fitting()

    @on(Button.Pressed, "#btn-add-unit")
    def _btn_add_unit(self) -> None:
        self._open_add_unit()

    @on(Button.Pressed, "#btn-add-flow")
    def _btn_add_flow(self) -> None:
        self._open_add_flow(preferred_src=self._selected_unit)

    @on(Button.Pressed, "#btn-objectives")
    def _btn_objectives(self) -> None:
        self._open_objectives()

    @on(Button.Pressed, "#btn-toggle-tear")
    def _btn_toggle_tear(self) -> None:
        if not self._selected_stream:
            self._set_status("Select a stream in Connections first.", is_error=True)
            return
        state = toggle_connection_tear(self.fs_dict, self._selected_stream)
        self.dirty = True
        self._refresh_views()
        self._set_status(f"Stream '{self._selected_stream}' tear = {state}.")

    @on(Button.Pressed, "#btn-delete")
    def _btn_delete(self) -> None:
        if self.focused is self.query_one("#conns-table", DataTable) and self._selected_stream:
            self._confirm_delete_stream(self._selected_stream)
        elif self._selected_unit:
            self._confirm_delete_unit(self._selected_unit)
        elif self._selected_stream:
            self._confirm_delete_stream(self._selected_stream)
        else:
            self._set_status("Nothing selected to delete.", is_error=True)

    @on(Button.Pressed, "#btn-toggle-map")
    def _btn_toggle_map(self) -> None:
        self._user_toggled_map = True
        self.show_map = not self.show_map
        self._apply_responsive_layout()
        self._refresh_map_and_detail()
        self._set_status(f"2D Topology Map {'ON' if self.show_map else 'OFF'}.")

    @on(Button.Pressed, "#btn-save")
    def _btn_save(self) -> None:
        self._open_save()

    @on(Button.Pressed, "#btn-guide")
    def _btn_guide(self) -> None:
        self.push_screen(WorkflowGuideModal())
        self._set_status("Opened Human vs AI per-stage guide.")

    @on(Button.Pressed, "#btn-quit")
    def _btn_quit(self) -> None:
        self.action_request_quit()

    def _open_fitting(self) -> None:
        def _on_fit_result(res: dict[str, Any] | None) -> None:
            if not res or not res.get("system_id"):
                return
            new_sys_id = str(res["system_id"])
            self.fs_dict["system_id"] = new_sys_id
            if "chemical_system_id" in self.fs_dict:
                self.fs_dict["chemical_system_id"] = new_sys_id
            if "system" in self.fs_dict:
                self.fs_dict["system"] = new_sys_id
            self.dirty = True
            self._refresh_views()
            self._set_status(f"Applied fitted custom system '{new_sys_id}' to flowsheet.")

        self.push_screen(FittingModal(), callback=_on_fit_result)

    def _open_add_unit(self) -> None:
        def _on_result(res: tuple[str, str] | None) -> None:
            if res is None:
                return
            u_type, u_name = res
            try:
                created = add_unit_to_flowsheet(self.fs_dict, u_type, u_name)
                self.dirty = True
                self._selected_unit = created["name"]
                self._refresh_views()
                self._set_status(f"Added unit '{created['name']}' ({u_type}).")
            except Exception as exc:
                self._set_status(f"Error: {exc}", is_error=True)

        self.push_screen(AddUnitModal(self.fs_dict), callback=_on_result)

    def _open_add_flow(self, preferred_src: str | None = None) -> None:
        units = self.fs_dict.get("units", [])
        has_src = any(_unit_ports(u)[1] for u in units)
        has_dst = any(_unit_ports(u)[0] for u in units)
        if not (has_src and has_dst) or len(units) < 2:
            msg = "Add at least two connectable units first."
            self._set_status(msg, is_error=True)
            self.notify(msg, severity="warning")
            return

        def _on_result(res: dict[str, Any] | None) -> None:
            if res is None:
                return
            try:
                created = add_connection_to_flowsheet(
                    self.fs_dict,
                    res["from_unit"],
                    res["from_port"],
                    res["to_unit"],
                    res["to_port"],
                    stream_name=res["stream_name"],
                    is_tear=bool(res["is_tear"]),
                )
                self.dirty = True
                self._selected_stream = created["stream_name"]
                self._refresh_views()
                self._set_status(
                    f"Connected '{created['stream_name']}': "
                    f"{created['from_unit']}:{created['from_port']} -> "
                    f"{created['to_unit']}:{created['to_port']}"
                )
            except Exception as exc:
                self._set_status(f"Error: {exc}", is_error=True)

        self.push_screen(AddFlowModal(self.fs_dict, preferred_src=preferred_src), callback=_on_result)

    def _confirm_delete_unit(self, u_name: str) -> None:
        info = inspect_topology_connections(self.fs_dict)
        n_inc = len(info["incoming"].get(u_name, [])) + len(info["outgoing"].get(u_name, []))

        def _on_confirm(ok: bool | None) -> None:
            if not ok:
                return
            rem = remove_unit_from_flowsheet(self.fs_dict, u_name)
            self.dirty = True
            self._refresh_views()
            self._set_status(f"Deleted unit '{u_name}' and {rem} stream(s).")

        self.push_screen(
            ConfirmModal(f"Delete unit '{u_name}' and {n_inc} connected stream(s)?"),
            callback=_on_confirm,
        )

    def _confirm_delete_stream(self, s_name: str) -> None:
        def _on_confirm(ok: bool | None) -> None:
            if not ok:
                return
            remove_connection_from_flowsheet(self.fs_dict, s_name)
            self.dirty = True
            self._refresh_views()
            self._set_status(f"Deleted stream '{s_name}'.")

        self.push_screen(ConfirmModal(f"Delete stream '{s_name}'?"), callback=_on_confirm)

    def _open_save(self) -> None:
        def _on_path(path_str: str | None) -> None:
            if not path_str:
                return
            try:
                saved = save_flowsheet_json(self.fs_dict, path_str)
                self.save_path = str(saved)
                self.dirty = False
                self._refresh_views()
                self._set_status(f"Saved flowsheet to {saved}")
            except Exception as exc:
                self._set_status(f"Save failed: {exc}", is_error=True)

        self.push_screen(SaveModal(self.save_path), callback=_on_path)

    def _open_objectives(self) -> None:
        obj_btn = self.query_one("#btn-objectives", Button)
        if obj_btn.disabled:
            self._set_status("Calculation is already running in background...")
            return

        def _on_spec(spec: dict[str, Any] | None) -> None:
            if spec is None:
                return
            obj_btn.disabled = True
            obj_btn.label = "Running..."
            self._set_status(f"Running objectives ({spec.get('mode', 'evaluate')}) in background...")
            self._run_objectives_worker(copy.deepcopy(self.fs_dict), spec)

        self.push_screen(ObjectivesModal(self.fs_dict), callback=_on_spec)

    @work(thread=True, exclusive=True)
    def _run_objectives_worker(self, fs_snapshot: dict[str, Any], spec: dict[str, Any]) -> None:
        """Execute flowsheet objectives off the UI thread so the terminal never freezes."""
        try:
            res = run_with_objectives(fs_snapshot, spec)
            self.call_from_thread(self._on_objectives_finished, res, None)
        except Exception as exc:
            self.call_from_thread(self._on_objectives_finished, None, str(exc))

    def _on_objectives_finished(self, res: dict[str, Any] | None, error: str | None) -> None:
        obj_btn = self.query_one("#btn-objectives", Button)
        obj_btn.disabled = False
        obj_btn.label = "Run/目標"

        if error is not None or res is None:
            self._set_status(f"Objectives failed: {error}", is_error=True)
            return

        def _on_res_close(apply_opt: Any) -> None:
            if isinstance(apply_opt, dict):
                self.fs_dict = copy.deepcopy(apply_opt)
                self.dirty = True
                self._refresh_views()
                self._set_status("Applied selected Pareto solution to flowsheet.")
            elif apply_opt and isinstance(res.get("optimal_flowsheet"), dict):
                self.fs_dict = copy.deepcopy(res["optimal_flowsheet"])
                self.dirty = True
                self._refresh_views()
                self._set_status("Applied solved parameters from objectives run.")
            else:
                passed_txt = "ALL PASS" if res.get("all_passed") else "SOME FAILED"
                self._set_status(f"Objectives completed ({passed_txt}).")

        self.push_screen(ObjectivesResultModal(res, fs_dict=self.fs_dict), callback=_on_res_close)

    def action_request_quit(self) -> None:
        if not self.dirty:
            self.exit(self.fs_dict)
            return

        def _on_confirm(ok: bool | None) -> None:
            if ok:
                self.exit(self.fs_dict)

        self.push_screen(
            ConfirmModal("Unsaved changes exist. Quit without saving?"),
            callback=_on_confirm,
        )


def run_textual_topology_tui(
    flowsheet: Any,
    *,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the Rich + Textual interactive topology TUI and return the edited flowsheet dict."""
    app = ChemSimTopologyApp(flowsheet, save_path=save_path)
    result = app.run()
    return result if isinstance(result, dict) else app.fs_dict
