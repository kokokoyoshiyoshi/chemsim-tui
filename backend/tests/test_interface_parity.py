"""CLI <-> TUI interface parity tests (field coverage, same-input results, error parity, launcher & scratch UX)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from chemsim.flowsheet import flowsheet_to_dict, get_preset, load_run_status
from chemsim.interface.operations import (
    OPERATIONS,
    OperationValidationError,
    execute_objectives,
    execute_simulate,
    parse_and_validate_objectives_input,
)


def test_operation_field_parity_against_mounted_tui_modals():
    """Every non-omitted FieldSpec in OPERATIONS must match an actual mounted TUI widget ID 1-to-1."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        FittingModal,
        ObjectivesModal,
    )

    fs = get_preset("toy_closed_loop")

    async def _check() -> None:
        app = ChemSimTopologyApp(fs)
        async with app.run_test(size=(120, 38)) as pilot:
            # 1) ObjectivesModal parity
            app.push_screen(ObjectivesModal(app.fs_dict))
            await pilot.pause()
            for fspec in OPERATIONS["objectives"].fields:
                if fspec.tui_omitted_reason is not None:
                    assert fspec.tui_widget_id is None
                    continue
                assert fspec.tui_widget_id is not None, f"Missing tui_widget_id for {fspec.field_id}"
                matches = app.screen.query(f"#{fspec.tui_widget_id}")
                assert len(matches) == 1, f"Expected 1 widget #{fspec.tui_widget_id} for {fspec.field_id}, got {len(matches)}"
            await pilot.press("escape")
            await pilot.pause()

            # 2) FittingModal parity
            app.push_screen(FittingModal())
            await pilot.pause()
            for fspec in OPERATIONS["import_solvent"].fields:
                if fspec.tui_omitted_reason is not None:
                    assert fspec.tui_widget_id is None
                    continue
                assert fspec.tui_widget_id is not None, f"Missing tui_widget_id for {fspec.field_id}"
                matches = app.screen.query(f"#{fspec.tui_widget_id}")
                assert len(matches) == 1, f"Expected 1 widget #{fspec.tui_widget_id} for {fspec.field_id}, got {len(matches)}"
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(_check())


def test_cli_and_tui_objectives_result_and_error_parity(tmp_path: Path):
    """CLI and TUI must reject invalid custom_metrics identically and produce identical KPIs on valid input."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    from textual.widgets import Button, Input, Static

    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        ObjectivesModal,
        ObjectivesResultModal,
    )

    fs_dict = flowsheet_to_dict(get_preset("toy_closed_loop"))
    run_dir = tmp_path / "runs"

    # CLI validation rejects custom_metrics without '='
    with pytest.raises(OperationValidationError) as exc_info:
        parse_and_validate_objectives_input(fs_dict, mode="evaluate", custom_metrics_raw="bad_no_equals")
    assert exc_info.value.code == "invalid_formula"
    assert exc_info.value.field_id == "custom_metrics"

    # CLI execution reference
    cli_spec = parse_and_validate_objectives_input(
        fs_dict,
        mode="evaluate",
        target_capture="85.0",
        max_srd="4.5",
        custom_metrics_raw="cooler_MW=abs(unit.LeanCooler.duty_kW)/1000",
    )
    cli_res, cli_rc = execute_objectives(
        fs_dict, cli_spec, interface="cli", record_run=True, run_dir=run_dir
    )
    assert cli_rc == 0

    async def _run_tui() -> dict:
        app = ChemSimTopologyApp(fs_dict, run_dir=run_dir)
        async with app.run_test(size=(120, 38)) as pilot:
            await pilot.click("#btn-objectives")
            await pilot.pause()
            assert isinstance(app.screen, ObjectivesModal)

            # Invalid custom formula -> stays on modal, shows identical error message, focuses #obj-custom-input
            app.screen.query_one("#obj-custom-input", Input).value = "bad_no_equals"
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert isinstance(app.screen, ObjectivesModal)
            err_txt = str(app.screen.query_one("#obj-error", Static).render())
            assert "name=expr" in err_txt
            assert app.screen.focused.id == "obj-custom-input"

            # Fix inputs to match CLI and execute
            app.screen.query_one("#obj-cap-input", Input).value = "85.0"
            app.screen.query_one("#obj-srd-input", Input).value = "4.5"
            app.screen.query_one("#obj-custom-input", Input).value = "cooler_MW=abs(unit.LeanCooler.duty_kW)/1000"
            await pilot.pause()
            app.screen.query_one("#btn-ok", Button).press()
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert isinstance(app.screen, ObjectivesResultModal)
            assert app._last_run_id is not None
            return load_run_status(app._last_run_id, run_dir=run_dir, include_result=True)

    tui_run = asyncio.run(_run_tui())
    assert tui_run["interface"] == "tui"
    assert tui_run["status"] == "succeeded"
    tui_res = tui_run["result"]
    assert tui_res["all_passed"] == cli_res["all_passed"]
    assert tui_res["kpis"]["co2_capture_rate_pct"] == pytest.approx(
        cli_res["kpis"]["co2_capture_rate_pct"], rel=1e-4
    )
    assert tui_res["kpis"]["specific_reboiler_duty_GJ_per_tCO2"] == pytest.approx(
        cli_res["kpis"]["specific_reboiler_duty_GJ_per_tCO2"], rel=1e-4
    )
    assert tui_res["evaluation"]["custom_metrics"]["cooler_MW"] == pytest.approx(
        cli_res["evaluation"]["custom_metrics"]["cooler_MW"], rel=1e-4
    )


def test_tui_launcher_resumes_cli_run_and_builds_from_scratch(tmp_path: Path):
    """StartLauncherModal resumes a previous CLI run AND supports building a generic process from scratch."""
    pytest.importorskip("textual", reason="Optional [tui] textual not installed")
    from textual.widgets import Input, Select

    from chemsim.flowsheet.textual_tui import (
        ChemSimTopologyApp,
        EditFeedModal,
        EditUnitParamsModal,
        FlowsheetSettingsModal,
        ObjectivesResultModal,
        StartLauncherModal,
    )

    run_dir = tmp_path / "runs"
    # Seed a CLI run into Run Store
    _, _, sim_payload, rc = execute_simulate(
        flowsheet_to_dict(get_preset("toy_closed_loop")),
        interface="cli",
        record_run=True,
        run_dir=run_dir,
        preset="toy_closed_loop",
    )
    assert rc == 0

    async def _scenario() -> None:
        # 1) StartLauncherModal resumes the previous CLI run
        app_resume = ChemSimTopologyApp(show_launcher=True, run_dir=run_dir)
        async with app_resume.run_test(size=(120, 38)) as pilot:
            await pilot.pause()
            assert isinstance(app_resume.screen, StartLauncherModal)
            # Item 0 = New Blank, Item 1 = CLI Run!
            await pilot.press("down", "enter")
            await pilot.pause()
            assert not isinstance(app_resume.screen, StartLauncherModal)
            assert len(app_resume.fs_dict["units"]) >= 5

        # 2) Build a generic Feed -> Heater -> Flash -> Products process from scratch in TUI
        app_scratch = ChemSimTopologyApp(show_launcher=True, run_dir=run_dir)
        async with app_scratch.run_test(size=(120, 38)) as pilot:
            await pilot.pause()
            assert isinstance(app_scratch.screen, StartLauncherModal)
            await pilot.press("enter")  # New Blank
            await pilot.pause()
            assert isinstance(app_scratch.screen, FlowsheetSettingsModal)
            app_scratch.screen.query_one("#fs-name-input", Input).value = "Scratch Flash Test"
            await pilot.click("#btn-ok")
            await pilot.pause()
            assert app_scratch.fs_dict["units"] == []

            for u_type, u_name in [
                ("Feed", "Feed_1"),
                ("Heater", "Heater_1"),
                ("Flash", "Flash_1"),
                ("Product", "VapProd"),
                ("Product", "LiqProd"),
            ]:
                await pilot.click("#btn-add-unit")
                await pilot.pause()
                app_scratch.screen.query_one("#unit-type-select", Select).value = u_type
                await pilot.pause()
                app_scratch.screen.query_one("#unit-name-input", Input).value = u_name
                await pilot.click("#btn-ok")
                await pilot.pause()

            # Edit Feed via EditFeedModal
            app_scratch._open_edit_feed("Feed_1")
            await pilot.pause()
            assert isinstance(app_scratch.screen, EditFeedModal)
            app_scratch.screen.query_one("#feed-temp-c", Input).value = "40.0"
            app_scratch.screen.query_one("#feed-press-bar", Input).value = "1.5"
            for i, comp in enumerate(app_scratch.screen._components):
                val = {"H2O": "80", "CO2": "10", "N2": "10"}.get(comp, "0")
                app_scratch.screen.query_one(f"#feed-comp-{i}", Input).value = val
            await pilot.click("#btn-ok")
            await pilot.pause()

            # Edit Heater T_out via EditUnitParamsModal
            app_scratch._open_edit_unit_params("Heater_1")
            await pilot.pause()
            assert isinstance(app_scratch.screen, EditUnitParamsModal)
            app_scratch.screen.query_one("#uparam-1", Input).value = "105.0"
            await pilot.click("#btn-ok")
            await pilot.pause()

            # Connect streams verifying unused-port smart default
            for src_u, dst_u in [
                ("Feed_1", "Heater_1"),
                ("Heater_1", "Flash_1"),
                ("Flash_1", "VapProd"),
                ("Flash_1", "LiqProd"),
            ]:
                await pilot.click("#btn-add-flow")
                await pilot.pause()
                app_scratch.screen.query_one("#src-unit-select", Select).value = src_u
                await pilot.pause()
                app_scratch.screen.query_one("#dst-unit-select", Select).value = dst_u
                await pilot.pause()
                if src_u == "Flash_1" and dst_u == "LiqProd":
                    assert app_scratch.screen.query_one("#src-port-select", Select).value == "liquid"
                await pilot.click("#btn-ok")
                await pilot.pause()

            # Run & verify universal Stream Summary + Unit Duties appear!
            await pilot.click("#btn-objectives")
            await pilot.pause()
            await pilot.click("#btn-ok")
            await pilot.pause()
            await app_scratch.workers.wait_for_complete()
            await pilot.pause()
            assert isinstance(app_scratch.screen, ObjectivesResultModal)
            body = str(app_scratch.screen.query_one("#res-body").render())
            assert "Streams Summary" in body
            assert "Unit Duties & Work" in body
            assert "Run ID:" in body

    asyncio.run(_scenario())
