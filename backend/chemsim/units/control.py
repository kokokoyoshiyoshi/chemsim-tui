"""In-flowsheet control and logic unit blocks: SetBlock and CalculatorBlock."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Any] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
    "round": round,
}


def safe_eval_calculator_expr(expr: str, context: dict[str, float]) -> float:
    """Safely evaluate a CalculatorBlock expression supporting arithmetic, comparisons, and if/else."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return float(node.value) if not isinstance(node.value, bool) else node.value
            raise ValueError(f"Unsupported constant in Calculator expression: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in context:
                return float(context[node.id])
            raise KeyError(f"Unknown variable '{node.id}' in Calculator expression '{expr}'.")
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BINOPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported operator {type(node.op).__name__} in '{expr}'.")
            return float(op_fn(float(_eval(node.left)), float(_eval(node.right))))
        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_UNARYOPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported unary operator {type(node.op).__name__} in '{expr}'.")
            val = _eval(node.operand)
            return op_fn(val) if isinstance(node.op, ast.Not) else float(op_fn(float(val)))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval(v)) for v in node.values)
            raise ValueError(f"Unsupported boolean operator in '{expr}'.")
        if isinstance(node, ast.Compare):
            left = float(_eval(node.left))
            for op, comp in zip(node.ops, node.comparators):
                cmp_fn = _SAFE_CMPOPS.get(type(op))
                if cmp_fn is None:
                    raise ValueError(f"Unsupported comparison in '{expr}'.")
                right = float(_eval(comp))
                if not cmp_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return float(_eval(node.body) if bool(_eval(node.test)) else _eval(node.orelse))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError(f"Unsupported function call in '{expr}'.")
            args = [float(_eval(a)) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported syntax node {type(node).__name__} in '{expr}'.")

    val = _eval(tree)
    return float(val)


class SetBlock(UnitOperation):
    """In-flowsheet Set block linking outlet T, P, or total molar flow to a reference stream.

    Linear law: ``target_prop = multiplier * ref_prop + offset``.

    Parameters
    ----------
    property : str
        ``"T"`` (temperature [K]), ``"P"`` (pressure [Pa]), or ``"flow_scale"`` (total molar flow [mol/s]).
    multiplier : float
        Proportional gain ``m`` (default ``1.0``).
    offset : float
        Additive offset ``b`` (default ``0.0``, in K, Pa, or mol/s).
    ref_stream : str | None
        Optional stream name on the flowsheet used when port ``"ref"`` is not wired.
    """

    unit_type = "Set"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "property": "T",  # "T" | "P" | "flow_scale"
            "multiplier": 1.0,
            "offset": 0.0,
            "ref_stream": None,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in", "ref"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"SetBlock '{self.name}' requires inlet stream 'in'.")
        s_ref = inlets.get("ref") or s_in

        prop = str(self.params.get("property", "T")).strip()
        m = float(self.params.get("multiplier", 1.0))
        b = float(self.params.get("offset", 0.0))

        T_out = float(s_in.T)
        P_out = float(s_in.P)
        flows_out = dict(s_in.molar_flows)
        makeup_flows: dict[str, float] = {}

        if prop == "T":
            T_out = max(150.0, min(1400.0, m * float(s_ref.T) + b))
        elif prop == "P":
            P_out = max(1000.0, m * float(s_ref.P) + b)
        elif prop == "flow_scale":
            f_ref = s_ref.total_molar_flow()
            f_in = s_in.total_molar_flow()
            f_target = max(0.0, m * f_ref + b)
            ratio = (f_target / f_in) if f_in > 1.0e-15 else 1.0
            flows_out = {c: max(0.0, float(v) * ratio) for c, v in s_in.molar_flows.items()}
            makeup_flows = {
                c: flows_out.get(c, 0.0) - float(s_in.molar_flows.get(c, 0.0))
                for c in thermo.system.components
            }
        else:
            raise ValueError(
                f"Unsupported SetBlock property '{prop}' in '{self.name}'. Use 'T', 'P', or 'flow_scale'."
            )

        out = MaterialStream(name=f"{self.name}_out", T=T_out, P=P_out, molar_flows=flows_out)
        thermo.update_stream(out)

        duty_w = out.enthalpy - s_in.enthalpy if not makeup_flows else 0.0
        makeup_h = out.enthalpy - s_in.enthalpy if makeup_flows else 0.0
        self.results = {
            "property": prop,
            "multiplier": m,
            "offset": b,
            "ref_stream_name": s_ref.name,
            "T_out_C": float(out.T - 273.15),
            "P_out_bar": float(out.P * 1.0e-5),
            "duty_W": float(duty_w),
            "makeup_flows": makeup_flows,
            "makeup_enthalpy_W": float(makeup_h),
        }
        return {"out": out}


class CalculatorBlock(UnitOperation):
    """In-flowsheet safe AST expression block computing custom variables and optional stream/param updates.

    Parameters
    ----------
    expressions : dict[str, str]
        Ordered mapping of ``var_name -> expression``. Evaluated sequentially so later
        expressions can reference earlier computed variables.
    constants : dict[str, float]
        Optional user-defined numeric constants injected into the expression context.
    apply_to_outlet : dict[str, str]
        Optional mapping from outlet property (``"T"``, ``"T_C"``, ``"P"``, ``"P_bar"``,
        ``"flow_scale"``) to a computed variable name.
    set_unit_params : list[dict[str, str]]
        Optional downstream parameter updates applied by ``FlowsheetSolver``:
        ``[{"unit": "LeanCooler", "param": "T_out", "var": "T_target_K"}]``.
    """

    unit_type = "Calculator"

    def __init__(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        property_package: str | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "expressions": {},
            "constants": {},
            "apply_to_outlet": {},
            "set_unit_params": [],
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults, property_package=property_package)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["out"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")

        ctx: dict[str, float] = {
            str(k): float(v) for k, v in (self.params.get("constants") or {}).items()
        }
        if s_in is not None:
            ctx.update(
                {
                    "T_in": float(s_in.T),
                    "T_in_C": float(s_in.T - 273.15),
                    "P_in": float(s_in.P),
                    "P_in_bar": float(s_in.P * 1.0e-5),
                    "total_molar_flow": float(s_in.total_molar_flow()),
                    "mass_flow": float(s_in.mass_flow),
                    "vapor_fraction": float(s_in.vapor_fraction),
                    "enthalpy_W": float(s_in.enthalpy),
                    "co2_loading": float(s_in.co2_loading or 0.0),
                }
            )
            for comp, val in s_in.molar_flows.items():
                ctx[f"comp_{comp}"] = float(val)

        computed: dict[str, float] = {}
        for var_name, expr in (self.params.get("expressions") or {}).items():
            val = safe_eval_calculator_expr(str(expr), ctx)
            computed[str(var_name)] = val
            ctx[str(var_name)] = val

        outlets: dict[str, MaterialStream] = {}
        duty_w = 0.0
        makeup_flows: dict[str, float] = {}
        makeup_h = 0.0

        if s_in is not None:
            T_out = float(s_in.T)
            P_out = float(s_in.P)
            flows_out = dict(s_in.molar_flows)
            apply_map = self.params.get("apply_to_outlet") or {}
            if "T" in apply_map and apply_map["T"] in ctx:
                T_out = max(150.0, min(1400.0, float(ctx[apply_map["T"]])))
            elif "T_C" in apply_map and apply_map["T_C"] in ctx:
                T_out = max(150.0, min(1400.0, float(ctx[apply_map["T_C"]]) + 273.15))
            if "P" in apply_map and apply_map["P"] in ctx:
                P_out = max(1000.0, float(ctx[apply_map["P"]]))
            elif "P_bar" in apply_map and apply_map["P_bar"] in ctx:
                P_out = max(1000.0, float(ctx[apply_map["P_bar"]]) * 1.0e5)
            if "flow_scale" in apply_map and apply_map["flow_scale"] in ctx:
                scale = max(0.0, float(ctx[apply_map["flow_scale"]]))
                flows_out = {c: max(0.0, float(v) * scale) for c, v in s_in.molar_flows.items()}
                makeup_flows = {
                    c: flows_out.get(c, 0.0) - float(s_in.molar_flows.get(c, 0.0))
                    for c in thermo.system.components
                }

            out = MaterialStream(name=f"{self.name}_out", T=T_out, P=P_out, molar_flows=flows_out)
            thermo.update_stream(out)
            outlets["out"] = out
            if makeup_flows:
                makeup_h = out.enthalpy - s_in.enthalpy
            else:
                duty_w = out.enthalpy - s_in.enthalpy

        self.results = {
            "computed": computed,
            "duty_W": float(duty_w),
            "makeup_flows": makeup_flows,
            "makeup_enthalpy_W": float(makeup_h),
        }
        return outlets
