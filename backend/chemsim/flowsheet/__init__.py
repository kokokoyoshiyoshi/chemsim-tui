"""Flowsheet topology, tear-stream Wegstein solver, serialization, and presets."""

from chemsim.flowsheet.analysis import (
    extract_metric,
    get_unit_param,
    optimize_operating_point,
    run_sensitivity_sweep,
    serialize_simulation_result,
    set_unit_param,
    solve_design_spec,
    solve_multi_design_specs,
)
from chemsim.flowsheet.artifacts import (
    build_assumptions_snapshot,
    build_bundle_files,
    export_calculation_bundle,
    export_calculation_bundle_zip,
    render_report_markdown,
    render_streams_csv,
)
from chemsim.flowsheet.bayesian import (
    GaussianProcessRegressor,
    NearestNeighborWarmStartCache,
    run_bayesian_optimization,
    run_multiobjective_bayesian_optimization,
)
from chemsim.flowsheet.d2_export import (
    export_d2,
    flowsheet_to_d2,
    is_d2_installed,
    render_d2_file,
    render_d2_to_svg_string,
)
from chemsim.flowsheet.graph import Connection, EnergyConnection, Flowsheet, SCCBlock
from chemsim.flowsheet.pinch import (
    ThermalStream,
    extract_thermal_streams,
    run_pinch_analysis,
)
from chemsim.flowsheet.objectives import (
    evaluate_objectives,
    run_with_objectives,
    safe_eval_metric_expr,
)
from chemsim.flowsheet.obsidian_canvas import (
    export_obsidian_canvas,
    flowsheet_to_obsidian_canvas,
)
from chemsim.flowsheet.pareto import (
    extract_pareto_front,
    run_pareto_optimization,
)
from chemsim.flowsheet.parametric import (
    export_parametric_bundle,
    generate_parametric_csv_template,
    parse_constraint_expr,
    parse_parametric_csv,
    render_parametric_report_markdown,
    render_parametric_results_csv,
    run_parametric_study,
)
from chemsim.flowsheet.presets import get_preset, list_presets
from chemsim.flowsheet.serialization import flowsheet_from_dict, flowsheet_to_dict
from chemsim.flowsheet.solver import FlowsheetSolver, SimulationResult
from chemsim.flowsheet.tui import (
    add_connection_to_flowsheet,
    add_unit_to_flowsheet,
    inspect_topology_connections,
    remove_connection_from_flowsheet,
    remove_unit_from_flowsheet,
    render_topology_text,
    run_topology_tui,
    save_flowsheet_json,
    toggle_connection_tear,
)

__all__ = [
    "Connection",
    "EnergyConnection",
    "Flowsheet",
    "FlowsheetSolver",
    "GaussianProcessRegressor",
    "NearestNeighborWarmStartCache",
    "SCCBlock",
    "SimulationResult",
    "ThermalStream",
    "add_connection_to_flowsheet",
    "add_unit_to_flowsheet",
    "build_assumptions_snapshot",
    "build_bundle_files",
    "evaluate_objectives",
    "export_calculation_bundle",
    "export_calculation_bundle_zip",
    "export_d2",
    "export_obsidian_canvas",
    "export_parametric_bundle",
    "extract_metric",
    "extract_pareto_front",
    "extract_thermal_streams",
    "flowsheet_from_dict",
    "flowsheet_to_d2",
    "flowsheet_to_dict",
    "flowsheet_to_obsidian_canvas",
    "generate_parametric_csv_template",
    "get_preset",
    "get_unit_param",
    "inspect_topology_connections",
    "is_d2_installed",
    "list_presets",
    "run_pinch_analysis",
    "solve_multi_design_specs",
    "run_bayesian_optimization",
    "run_multiobjective_bayesian_optimization",
    "optimize_operating_point",
    "parse_constraint_expr",
    "parse_parametric_csv",
    "remove_connection_from_flowsheet",
    "remove_unit_from_flowsheet",
    "render_d2_file",
    "render_d2_to_svg_string",
    "render_parametric_report_markdown",
    "render_parametric_results_csv",
    "render_report_markdown",
    "render_streams_csv",
    "render_topology_text",
    "run_parametric_study",
    "run_pareto_optimization",
    "run_sensitivity_sweep",
    "run_topology_tui",
    "run_with_objectives",
    "safe_eval_metric_expr",
    "save_flowsheet_json",
    "serialize_simulation_result",
    "set_unit_param",
    "solve_design_spec",
    "toggle_connection_tear",
]
