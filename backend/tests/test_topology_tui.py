"""Tests for the lightweight zero-dependency flowsheet connection TUI and topology editor."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from chemsim.flowsheet import (
    add_connection_to_flowsheet,
    add_unit_to_flowsheet,
    flowsheet_from_dict,
    get_preset,
    inspect_topology_connections,
    list_presets,
    remove_connection_from_flowsheet,
    remove_unit_from_flowsheet,
    render_topology_text,
    save_flowsheet_json,
    toggle_connection_tear,
)


def test_topology_inspection_and_static_render_all_presets():
    """All built-in presets should report clean connections and render every unit & stream."""
    for preset_meta in list_presets():
        fs = get_preset(preset_meta["id"])
        info = inspect_topology_connections(fs)
        assert info["ok"] is True, f"Unexpected warnings on {preset_meta['id']}: {info['warnings']}"
        assert info["isolated_units"] == []
        assert info["dangling_connections"] == []

        rendered = render_topology_text(fs, width=100, color=False)
        for u_name in fs.units:
            assert f"[{u_name}]" in rendered
        flow, streams = rendered.split("\nStreams\n")
        for number, conn in enumerate(fs.connections, start=1):
            assert f"[{conn.from_unit}] -- #{number} --> [{conn.to_unit}]" in flow
            assert (
                f"#{number} {conn.stream_name}  "
                f"{conn.from_unit}:{conn.from_port} -> {conn.to_unit}:{conn.to_port}"
            ) in streams
        if info["tear_streams"]:
            assert "[TEAR ↺]" in rendered


def test_topology_diagnostics_detects_isolated_and_dangling():
    """Broken flowsheets must report isolated units and dangling connections."""
    broken_fs = {
        "name": "Broken Test Flowsheet",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [
            {"name": "Feed1", "unit_type": "Feed", "position": {"x": 0, "y": 0}},
            {"name": "OrphanPump", "unit_type": "Pump", "position": {"x": 200, "y": 0}},
        ],
        "connections": [
            {
                "stream_name": "BadStream",
                "from_unit": "Feed1",
                "from_port": "out",
                "to_unit": "MissingUnit",
                "to_port": "in",
                "is_tear": False,
            }
        ],
    }
    info = inspect_topology_connections(broken_fs)
    assert info["ok"] is False
    assert "OrphanPump" in info["isolated_units"]
    assert "BadStream" in info["dangling_connections"]

    rendered = render_topology_text(broken_fs, width=96, color=False)
    assert "WARNING" in rendered
    assert "[BROKEN]" in rendered
    assert "OrphanPump" in rendered


def test_tui_add_remove_units_flows_and_save_roundtrip(tmp_path):
    """Building a flowsheet from scratch via TUI helpers must validate and save cleanly."""
    fs_dict = {
        "name": "Scratch TUI Flowsheet",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [],
        "connections": [],
        "feed_streams": {},
        "tear_guesses": {},
    }

    u_feed = add_unit_to_flowsheet(fs_dict, "Feed", "InletGas")
    u_pump = add_unit_to_flowsheet(fs_dict, "Pump")  # auto-named Pump_1
    u_prod = add_unit_to_flowsheet(fs_dict, "Product", "Outlet")

    assert u_feed["name"] == "InletGas"
    assert u_pump["name"] == "Pump_1"
    assert u_pump["inlet_ports"] == ["in"]
    assert u_pump["outlet_ports"] == ["out"]

    with pytest.raises(ValueError, match="already exists"):
        add_unit_to_flowsheet(fs_dict, "Pump", "Pump_1")
    with pytest.raises(ValueError, match="Unknown unit_type"):
        add_unit_to_flowsheet(fs_dict, "NotAUnit")

    c1 = add_connection_to_flowsheet(fs_dict, "InletGas", "out", "Pump_1", "in", stream_name="FeedStream")
    c2 = add_connection_to_flowsheet(fs_dict, "Pump_1", "out", "Outlet", "in")  # auto-named S2
    assert c1["stream_name"] == "FeedStream"
    assert c2["stream_name"] == "S2"

    # Validation checks
    with pytest.raises(ValueError, match="not a valid outlet"):
        add_connection_to_flowsheet(fs_dict, "InletGas", "bad_port", "Pump_1", "in")
    with pytest.raises(ValueError, match="to itself"):
        add_connection_to_flowsheet(fs_dict, "Pump_1", "out", "Pump_1", "in")

    # Toggle tear & verify
    assert toggle_connection_tear(fs_dict, "S2") is True
    assert toggle_connection_tear(fs_dict, "S2") is False

    info = inspect_topology_connections(fs_dict)
    assert info["ok"] is True

    # Save JSON and verify Flowsheet round-trip
    out_json = save_flowsheet_json(fs_dict, tmp_path / "tui_built.json")
    loaded_dict = json.loads(out_json.read_text(encoding="utf-8"))
    rebuilt = flowsheet_from_dict(loaded_dict)
    assert set(rebuilt.units.keys()) == {"InletGas", "Pump_1", "Outlet"}
    assert len(rebuilt.connections) == 2

    # Remove stream & unit
    remove_connection_from_flowsheet(fs_dict, "S2")
    assert len(fs_dict["connections"]) == 1
    removed_cnt = remove_unit_from_flowsheet(fs_dict, "Pump_1")
    assert removed_cnt == 1
    assert [u["name"] for u in fs_dict["units"]] == ["InletGas", "Outlet"]
    assert fs_dict["connections"] == []


def test_cli_tui_static_and_new_subcommands():
    """CLI `tui --static --no-color` must work for both presets and `--new` blank flowsheets."""
    repo_root = Path(__file__).resolve().parents[2]
    cli_path = repo_root / ".agents" / "skills" / "chemsim" / "scripts" / "chemsim_cli.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "tui",
            "--datapacks",
            "synthetic_demo",
            "--preset",
            "toy_advanced_capture",
            "--static",
            "--no-color",
            "--width",
            "100",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "\nFlow\n" in proc.stdout
    assert "\nStreams\n" in proc.stdout
    assert "RichSplitter" in proc.stdout
    assert "[TEAR ↺]" in proc.stdout
    assert "All units and streams are cleanly connected." in proc.stdout

    proc_new = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "tui",
            "--datapacks",
            "synthetic_demo",
            "--new",
            "--name",
            "Blank Demo",
            "--static",
            "--no-color",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_new.returncode == 0, proc_new.stderr
    assert "Blank Demo" in proc_new.stdout
    assert "Units: 0 | Connections: 0" in proc_new.stdout


def test_textual_tui_headless_add_unit_flow_and_save(tmp_path):
    """End-to-end Textual Pilot test: add units, connect flow, and save valid JSON."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from textual.widgets import Select

    from chemsim.flowsheet.textual_tui import ChemSimTopologyApp

    out_file = tmp_path / "textual_built.json"
    blank_fs = {
        "name": "Textual Pilot Flowsheet",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [],
        "connections": [],
        "feed_streams": {},
        "tear_guesses": {},
    }

    async def _scenario() -> None:
        app = ChemSimTopologyApp(blank_fs, save_path=out_file)
        async with app.run_test(size=(120, 38)) as pilot:
            # 1. Add Feed_1 via default AddUnitModal (Enter on #btn-add-unit)
            await pilot.click("#btn-add-unit")
            await pilot.pause()
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert [u["name"] for u in app.fs_dict["units"]] == ["Feed_1"]

            # 2. Add Product_1
            await pilot.click("#btn-add-unit")
            await pilot.pause()
            sel = app.screen.query_one("#unit-type-select", Select)
            sel.value = "Product"
            await pilot.pause()
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert [u["name"] for u in app.fs_dict["units"]] == ["Feed_1", "Product_1"]

            # 3. Connect Feed_1:out -> Product_1:in
            await pilot.click("#btn-add-flow")
            await pilot.pause()
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert len(app.fs_dict["connections"]) == 1
            c0 = app.fs_dict["connections"][0]
            assert (c0["from_unit"], c0["to_unit"]) == ("Feed_1", "Product_1")

            # 4. Toggle Map & Save JSON
            await pilot.click("#btn-toggle-map")
            await pilot.pause()
            assert app.show_map is False

            await pilot.click("#btn-save")
            await pilot.pause()
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert app.dirty is False

    asyncio.run(_scenario())

    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    rebuilt = flowsheet_from_dict(loaded)
    assert set(rebuilt.units.keys()) == {"Feed_1", "Product_1"}
    assert inspect_topology_connections(rebuilt)["ok"] is True


def test_textual_tui_workflow_guide_modal():
    """Verify the Human vs AI per-stage guide button opens, switches stages, and closes."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from chemsim.flowsheet.textual_tui import ChemSimTopologyApp, WorkflowGuideModal

    blank_fs = {
        "name": "Guide Modal Test",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [],
        "connections": [],
        "feed_streams": {},
        "tear_guesses": {},
    }

    async def _scenario() -> None:
        app = ChemSimTopologyApp(blank_fs)
        async with app.run_test(size=(120, 38)) as pilot:
            await pilot.click("#btn-guide")
            await pilot.pause()
            assert isinstance(app.screen, WorkflowGuideModal)
            assert app.screen._stage_idx == 0

            await pilot.press("right")
            await pilot.pause()
            assert app.screen._stage_idx == 1

            await pilot.click("#btn-stage-3")
            await pilot.pause()
            assert app.screen._stage_idx == 3

            await pilot.click("#btn-guide-close")
            await pilot.pause()
            assert not isinstance(app.screen, WorkflowGuideModal)

    asyncio.run(_scenario())


def test_textual_tui_edit_solvent_blend_modal():
    """Verify EditSolventBlendModal updates SolventMakeup target_amine_flows and wt%."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from textual.widgets import Input

    from chemsim.flowsheet.textual_tui import ChemSimTopologyApp, EditSolventBlendModal

    fs_dict = {
        "name": "Blend Edit Test",
        "chemical_system_id": "TOY_AMINE_A_CO2",
        "property_package": "kent_eisenberg",
        "units": [
            {
                "name": "SolventMakeup",
                "unit_type": "SolventMakeup",
                "inlet_ports": ["in"],
                "outlet_ports": ["out"],
                "params": {
                    "target_amine_mol_s": 45.0,
                    "target_amine_wt_frac": 0.40,
                    "target_amine_flows": {"AMINE_X": 30.0, "AMINE_Y": 15.0},
                },
                "position": {"x": 100.0, "y": 100.0},
            }
        ],
        "connections": [],
        "feed_streams": {},
        "tear_guesses": {},
    }

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs_dict)
        async with app.run_test(size=(120, 38)) as pilot:
            app._open_edit_solvent_blend("SolventMakeup")
            await pilot.pause()
            assert isinstance(app.screen, EditSolventBlendModal)

            # Update AMINE_X -> 28.0, AMINE_Y -> 17.0, wt% -> 38.0
            inputs = list(app.screen.query(Input))
            # Find inputs corresponding to AMINE_X and AMINE_Y
            for idx, am in enumerate(app.screen._amine_names):
                if am == "AMINE_X":
                    app.screen.query_one(f"#blend-flow-{idx}", Input).value = "28.0"
                elif am == "AMINE_Y":
                    app.screen.query_one(f"#blend-flow-{idx}", Input).value = "17.0"
            app.screen.query_one("#blend-wt-input", Input).value = "38.0"
            await pilot.click("#btn-apply")
            await pilot.pause()
            assert not isinstance(app.screen, EditSolventBlendModal)
            params = app.fs_dict["units"][0]["params"]
            assert params["target_amine_flows"]["AMINE_X"] == 28.0
            assert params["target_amine_flows"]["AMINE_Y"] == 17.0
            assert abs(params["target_amine_wt_frac"] - 0.38) < 1.0e-6

    asyncio.run(_scenario())


def test_textual_tui_responsive_sizes_and_arrow_enter_only_navigation():
    """Verify TUI never collapses at 80x24..160x48 and all modals/actions work with Arrow+Enter only."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from chemsim.flowsheet import get_preset
    from chemsim.flowsheet.textual_tui import AddUnitModal, ChemSimTopologyApp, WorkflowGuideModal

    fs = get_preset("toy_closed_loop")

    async def _scenario() -> None:
        for w, h in ((80, 24), (100, 30), (120, 40), (160, 48)):
            app = ChemSimTopologyApp(fs)
            async with app.run_test(size=(w, h)) as pilot:
                await pilot.pause()
                assert app.query_one("#units-table").size.height >= 6
                assert app.query_one("#conns-table").size.height >= 6

                if (w, h) == (80, 24):
                    # Map auto-hides on short 24-row terminal so tables remain usable
                    assert app.query_one("#map-panel").display is False

                    # Traverse all toolbar buttons with Right arrow only
                    await pilot.press("up")
                    assert app.focused.id == "btn-add-unit"
                    n_btns = len(app._ACTION_BUTTON_IDS)
                    seen = [app.focused.id]
                    for _ in range(n_btns - 1):
                        await pilot.press("right")
                        seen.append(app.focused.id)
                    assert len(set(seen)) == n_btns

                    # Wrap to +Unit, open AddUnitModal with Enter, navigate all fields with Down/Left/Enter
                    await pilot.press("right", "enter")
                    await pilot.pause()
                    assert isinstance(app.screen, AddUnitModal)
                    assert app.screen.focused.id == "unit-type-select"
                    await pilot.press("down")
                    assert app.screen.focused.id == "unit-name-input"
                    await pilot.press("down")
                    assert app.screen.focused.id == "btn-cancel"
                    await pilot.press("down")
                    assert app.screen.focused.id == "btn-ok"
                    # Step to Tutorial button with Right/Down, open StageTutorialModal with Enter, close with Enter!
                    await pilot.press("right")
                    assert app.screen.focused.id == "btn-tutorial"
                    await pilot.press("enter")
                    await pilot.pause()
                    from chemsim.flowsheet.textual_tui import StageTutorialModal

                    assert isinstance(app.screen, StageTutorialModal)
                    assert app.screen._topic_key == "add_unit"
                    await pilot.press("enter")  # Close tutorial back to AddUnitModal
                    await pilot.pause()
                    assert isinstance(app.screen, AddUnitModal)
                    await pilot.press("left", "left", "enter")  # Cancel AddUnitModal
                    await pilot.pause()
                    assert not isinstance(app.screen, AddUnitModal)

                    # Open Guide modal, switch stage with Right, move Down to Close, press Enter
                    await pilot.press("right", "right", "right", "enter")
                    await pilot.pause()
                    assert isinstance(app.screen, WorkflowGuideModal)
                    await pilot.press("right", "down", "enter")
                    await pilot.pause()
                    assert not isinstance(app.screen, WorkflowGuideModal)

    asyncio.run(_scenario())


def test_textual_flow_numbers_and_stream_details():
    """Keep arrow labels and editable stream rows in sync on narrow terminals."""
    pytest.importorskip("textual")
    import asyncio

    from textual.containers import VerticalScroll
    from textual.widgets import DataTable, Static

    from chemsim.flowsheet.textual_tui import ChemSimTopologyApp

    fs = get_preset("toy_advanced_capture")
    app = ChemSimTopologyApp(fs)

    async def _scenario() -> None:
        async with app.run_test(size=(60, 30)) as pilot:
            flow = app.query_one("#flow-lines", Static)
            panel = app.query_one("#map-panel", VerticalScroll)
            table = app.query_one("#conns-table", DataTable)
            assert panel.max_scroll_y > 0
            for i, conn in enumerate(fs.connections):
                assert f"[{conn.from_unit}] -- #{i + 1} --> [{conn.to_unit}]" in flow.render().plain
                number, name, *_ = table.get_row(conn.stream_name)
                assert (number, name.plain) == (str(i + 1), conn.stream_name)

            await pilot.press("right", "down")
            conn = fs.connections[1]
            detail = app.query_one("#detail-bar", Static).render().plain
            assert f"Stream #2 {conn.stream_name}" in detail
            assert f"From: {conn.from_unit}:{conn.from_port}" in detail
            assert f"To: {conn.to_unit}:{conn.to_port}" in detail

            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            assert not panel.display
            assert table.row_count == len(fs.connections)

    asyncio.run(_scenario())


def test_textual_tui_e2e_fitting_optimize_and_report_export(tmp_path, monkeypatch):
    """Verify full TUI workflow: data import & VLE fitting -> apply system -> optimize -> export report."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    monkeypatch.setenv("CHEMSIM_CUSTOM_DB", str(tmp_path / "custom_solvents.json"))

    from textual.widgets import Button, Input, Select

    from chemsim.flowsheet import get_preset
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        FittingModal,
        ObjectivesModal,
        ObjectivesResultModal,
        SaveModal,
    )

    fs = get_preset("toy_closed_loop")
    report_path = tmp_path / "e2e_report.md"

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs)
        orig_sys_id = app.fs_dict.get("system_id") or app.fs_dict.get("system") or "toy_amine_a"
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            # 1. Data import & VLE fitting via Fit/物性 modal
            app.query_one("#btn-fit", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, FittingModal)
            app.screen.query_one("#fit-sys-id", Input).value = "TUI_E2E_AMINE"
            app.screen.query_one("#btn-fit-run", Button).press()
            await pilot.pause()
            apply_fit_btn = app.screen.query_one("#btn-fit-apply", Button)
            assert apply_fit_btn.disabled is False
            apply_fit_btn.press()
            await pilot.pause()
            assert app.fs_dict["system_id"] == "TUI_E2E_AMINE"
            assert app.dirty is True

            # Reset to preset system for optimization test so toy_closed_loop runs with its calibrated params
            app.fs_dict["system_id"] = orig_sys_id
            app.dirty = False

            # 2. Run optimization via Run/目標 modal
            app.query_one("#btn-objectives", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, ObjectivesModal)
            app.screen.query_one("#obj-mode-select", Select).value = "optimize"
            await pilot.pause()
            app.screen.query_one("#btn-ok", Button).press()
            for _ in range(40):
                await pilot.pause(0.5)
                if isinstance(app.screen, ObjectivesResultModal):
                    break
            assert isinstance(app.screen, ObjectivesResultModal)

            # Verify button label stays consistent ("Run/目標")
            assert str(app.query_one("#btn-objectives", Button).label) == "Run/目標"

            # Verify improved solver message does not show confusing "scipy success=False"
            res_text = str(app.screen.query_one("#res-body").render())
            assert "scipy success=" not in res_text

            # 3. Export Markdown report from ObjectivesResultModal
            app.screen.query_one("#btn-export-report", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, SaveModal)
            app.screen.query_one("#save-path-input", Input).value = str(report_path)
            app.screen.query_one("#btn-ok", Button).press()
            await pilot.pause()
            assert report_path.exists()
            md = report_path.read_text(encoding="utf-8")
            assert "ChemSim Simulation & Optimization Report" in md
            assert "CO2 Capture Rate" in md
            assert "Material & Energy Balance" in md

            # 4. Apply optimized parameters to flowsheet
            app.screen.query_one("#btn-apply", Button).press()
            await pilot.pause()
            assert app.dirty is True

    asyncio.run(_scenario())


def test_textual_tui_edit_column_rate_based_and_hydraulics_danger_zones(tmp_path):
    """Verify editing columns to rate_based in TUI and displaying flooding/weeping predicted flows."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from textual.widgets import Button, Input, Select

    from chemsim.flowsheet import get_preset
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        EditColumnModal,
        ObjectivesResultModal,
        SaveModal,
    )

    fs = get_preset("toy_closed_loop")
    report_path = tmp_path / "rate_based_report.md"

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            # 1. Edit Absorber to undersized rate_based packing (triggers FLOODING DANGER)
            app._open_edit_column("Absorber")
            await pilot.pause()
            assert isinstance(app.screen, EditColumnModal)
            app.screen.query_one("#col-stage-model", Select).value = "rate_based"
            app.screen.query_one("#col-int-type", Select).value = "packing"
            await pilot.pause()
            app.screen.query_one("#col-diameter", Input).value = "0.55"
            app.screen.query_one("#col-height", Input).value = "8.0"
            app.screen.query_one("#btn-col-apply", Button).press()
            await pilot.pause()
            assert app.dirty is True

            # 2. Edit Stripper to oversized rate_based tray (triggers WEEPING WARNING)
            app._open_edit_column("Stripper")
            await pilot.pause()
            assert isinstance(app.screen, EditColumnModal)
            app.screen.query_one("#col-stage-model", Select).value = "rate_based"
            app.screen.query_one("#col-int-type", Select).value = "tray"
            await pilot.pause()
            app.screen.query_one("#col-diameter", Input).value = "2.2"
            app.screen.query_one("#btn-col-apply", Button).press()
            await pilot.pause()

            # 3. Run evaluate via Run/目標 and inspect hydraulics & danger zones
            app.query_one("#btn-objectives", Button).press()
            await pilot.pause()
            app.screen.query_one("#btn-ok", Button).press()
            for _ in range(40):
                await pilot.pause(0.5)
                if isinstance(app.screen, ObjectivesResultModal):
                    break
            assert isinstance(app.screen, ObjectivesResultModal)
            res_text = str(app.screen.query_one("#res-body").render())
            assert "FLOODING DANGER" in res_text
            assert "WEEPING" in res_text
            assert "Flood Flow:" in res_text
            assert "Weep  Flow:" in res_text

            # 4. Export Markdown report and verify hydraulics section
            app.screen.query_one("#btn-export-report", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, SaveModal)
            app.screen.query_one("#save-path-input", Input).value = str(report_path)
            app.screen.query_one("#btn-ok", Button).press()
            await pilot.pause()
            md = report_path.read_text(encoding="utf-8")
            assert "Column Hydraulics & Operating Limits" in md
            assert "Flooding limit:" in md
            assert "Weeping limit:" in md

    asyncio.run(_scenario())


def test_textual_tui_escape_closes_all_modals_without_quitting_app():
    """Regression test: pressing Esc in any ModalScreen dismisses only the modal and keeps the app running."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from chemsim.flowsheet import get_preset
    from chemsim.flowsheet.textual_tui import (
        AddFlowModal,
        AddUnitModal,
        ChemSimTopologyApp,
        ConfirmModal,
        EditColumnModal,
        EditFeedModal,
        EditSolventBlendModal,
        EditUnitParamsModal,
        FittingModal,
        FlowsheetSettingsModal,
        ItemActionModal,
        ObjectivesModal,
        ObjectivesResultModal,
        OpenFileModal,
        SaveModal,
        StageTutorialModal,
        StartLauncherModal,
        WorkflowGuideModal,
    )

    fs = get_preset("toy_closed_loop")

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs)
        assert app.dirty is False
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            modals = [
                StageTutorialModal("topology_menu"),
                ConfirmModal("Discard changes?"),
                ItemActionModal("Stream Menu", [("a", "Action A")]),
                AddUnitModal(app.fs_dict),
                AddFlowModal(app.fs_dict),
                SaveModal("out.json"),
                EditSolventBlendModal("SolventMakeup", {"MEA": 1.0}, 0.30),
                EditColumnModal("Absorber", "Absorber", {"stage_model": "equilibrium", "n_stages": 10}),
                ObjectivesModal(app.fs_dict),
                ObjectivesResultModal(
                    {"mode": "evaluate", "all_passed": True, "targets": [], "kpis": {}},
                    fs_dict=app.fs_dict,
                ),
                FittingModal(),
                WorkflowGuideModal(),
                StartLauncherModal(),
                OpenFileModal(),
                FlowsheetSettingsModal(),
                EditFeedModal("Feed_1", {}, "TOY_AMINE_A_CO2"),
                EditUnitParamsModal({"name": "Heater_1", "unit_type": "Heater", "params": {"T_out": 350.0}}),
            ]

            for modal in modals:
                modal_cls = type(modal)
                app.push_screen(modal)
                await pilot.pause()
                assert isinstance(app.screen, modal_cls), f"{modal_cls.__name__} failed to open"

                await pilot.press("escape")
                await pilot.pause()

                assert app.is_running, f"Esc in {modal_cls.__name__} unexpectedly quit the app"
                assert not isinstance(app.screen, modal_cls), f"Esc did not close {modal_cls.__name__}"

            # Esc on the main screen (with dirty=False) should still quit the app
            await pilot.press("escape")
            await pilot.pause()
            assert not app.is_running

    asyncio.run(_scenario())


def test_textual_tui_modal_arrow_nav_skips_hidden_and_exits_optionlist():
    """Arrow-only navigation must skip hidden containers in ObjectivesModal and exit OptionList boundaries."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    import asyncio

    from textual.widgets import Button, OptionList

    from chemsim.flowsheet import get_preset
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        ObjectivesModal,
        ObjectivesResultModal,
    )

    fs = get_preset("toy_closed_loop")

    async def _scenario() -> None:
        app = ChemSimTopologyApp(fs)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()

            # 1) ObjectivesModal in 'evaluate' mode must skip hidden ds/opt/bo inputs
            app.push_screen(ObjectivesModal(app.fs_dict))
            await pilot.pause()
            visited_ids: list[str | None] = []
            for _ in range(10):
                w = app.screen.focused
                visited_ids.append(getattr(w, "id", None))
                if isinstance(w, Button) and w.id == "btn-ok":
                    break
                await pilot.press("down")
                await pilot.pause()
            assert visited_ids == [
                "obj-mode-select",
                "obj-cap-input",
                "obj-srd-input",
                "obj-custom-input",
                "btn-cancel",
                "btn-ok",
            ]
            await pilot.press("escape")
            await pilot.pause()

            # 2) ObjectivesResultModal with Pareto OptionList must allow Down from last item to buttons
            pareto_res = {
                "mode": "parego",
                "converged": True,
                "all_passed": True,
                "targets": [],
                "kpis": {"co2_capture_rate_pct": 90.0, "specific_reboiler_duty_GJ_per_tCO2": 3.4},
                "solver_details": {
                    "knee_index": 0,
                    "pareto_front": [
                        {"index": 0, "objectives": {"srd": 3.4}, "params": {"dT_min": 8.0}},
                        {"index": 1, "objectives": {"srd": 3.5}, "params": {"dT_min": 10.0}},
                    ],
                },
            }
            app.push_screen(ObjectivesResultModal(pareto_res, fs_dict=app.fs_dict))
            await pilot.pause()
            ol = app.screen.query_one("#pareto-list", OptionList)
            assert app.screen.focused is ol
            await pilot.press("down")  # move to last item (index 1)
            await pilot.pause()
            assert ol.highlighted == 1
            await pilot.press("down")  # exit OptionList to Apply button
            await pilot.pause()
            assert isinstance(app.screen.focused, Button)
            assert app.screen.focused.id == "btn-apply"
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(_scenario())

