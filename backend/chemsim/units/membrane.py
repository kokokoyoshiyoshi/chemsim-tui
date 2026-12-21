"""Gas-separation membrane module with component permeances and stage-cut control."""

from __future__ import annotations

from typing import Any

from scipy.optimize import brentq

from chemsim.core.stream import MaterialStream
from chemsim.core.units import K_to_C, Pa_to_bar
from chemsim.thermo.base import PropertyPackage
from chemsim.units.base import UnitOperation


class Membrane(UnitOperation):
    """Selective gas-separation membrane splitting feed into ``permeate`` and ``retentate``.

    Uses component relative permeances (``permeances`` dict, e.g. GPU) and a target molar
    ``stage_cut`` (``F_permeate / F_feed``) to solve smooth selectivity-weighted component
    split fractions ``f_i = (P_i * lam) / (1 + P_i * lam)`` matching ``sum(n_i * f_i) = stage_cut * F_feed``.
    """

    unit_type = "Membrane"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "permeances": {"CO2": 100.0, "H2O": 150.0, "H2S": 60.0, "O2": 5.0, "N2": 2.0, "CH4": 2.5},
            "stage_cut": 0.25,
            "P_permeate": None,
            "P_retentate": None,
            "dP_retentate": 5000.0,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

    @property
    def inlet_ports(self) -> list[str]:
        return ["in"]

    @property
    def outlet_ports(self) -> list[str]:
        return ["permeate", "retentate"]

    def solve(
        self, inlets: dict[str, MaterialStream], thermo: PropertyPackage
    ) -> dict[str, MaterialStream]:
        self.reset_diagnostics()
        s_in = inlets.get("in")
        if s_in is None:
            raise ValueError(f"Membrane '{self.name}' requires inlet stream 'in'.")

        perms_cfg = dict(self.params.get("permeances") or {})
        stage_cut = max(0.001, min(0.999, float(self.params.get("stage_cut", 0.25))))
        P_perm = (
            float(self.params["P_permeate"])
            if self.params.get("P_permeate") is not None
            else max(10000.0, s_in.P * 0.25)
        )
        P_ret = (
            float(self.params["P_retentate"])
            if self.params.get("P_retentate") is not None
            else max(10000.0, s_in.P - float(self.params.get("dP_retentate", 5000.0)))
        )

        n_in = {c: max(0.0, float(s_in.molar_flows.get(c, 0.0))) for c in thermo.system.components}
        n_tot = sum(n_in.values())
        alphas = {c: max(1.0e-6, float(perms_cfg.get(c, 1.0))) for c in thermo.system.components}

        perm_flows: dict[str, float] = {}
        ret_flows: dict[str, float] = {}

        if n_tot <= 1.0e-15:
            perm_flows = {c: 0.0 for c in thermo.system.components}
            ret_flows = {c: 0.0 for c in thermo.system.components}
        else:
            target_perm = stage_cut * n_tot

            def _residual(lam: float) -> float:
                return sum(n_in[c] * (alphas[c] * lam) / (1.0 + alphas[c] * lam) for c in n_in) - target_perm

            hi = 1.0
            while _residual(hi) < 0.0 and hi < 1.0e12:
                hi *= 10.0
            lam_opt = float(brentq(_residual, 0.0, hi, xtol=1.0e-12, rtol=1.0e-10))

            for c in thermo.system.components:
                frac = (alphas[c] * lam_opt) / (1.0 + alphas[c] * lam_opt)
                perm_flows[c] = n_in[c] * frac
                ret_flows[c] = n_in[c] * (1.0 - frac)

        perm = MaterialStream(name=f"{self.name}_permeate", T=s_in.T, P=P_perm, molar_flows=perm_flows)
        ret = MaterialStream(name=f"{self.name}_retentate", T=s_in.T, P=P_ret, molar_flows=ret_flows)
        thermo.update_stream(perm)
        thermo.update_stream(ret)

        duty_w = (perm.enthalpy + ret.enthalpy) - s_in.enthalpy
        co2_in = n_in.get("CO2", 0.0)
        co2_perm = perm_flows.get("CO2", 0.0)
        perm_tot = max(1.0e-15, sum(perm_flows.values()))
        co2_rec_pct = (co2_perm / co2_in * 100.0) if co2_in > 1.0e-15 else 0.0
        co2_pur_pct = (co2_perm / perm_tot * 100.0) if sum(perm_flows.values()) > 1.0e-15 else 0.0

        self.results = {
            "stage_cut": float(sum(perm_flows.values()) / max(n_tot, 1.0e-15)),
            "P_permeate_bar": float(Pa_to_bar(P_perm)),
            "P_retentate_bar": float(Pa_to_bar(P_ret)),
            "T_out_C": float(K_to_C(s_in.T)),
            "co2_recovery_pct": float(co2_rec_pct),
            "co2_permeate_purity_pct": float(co2_pur_pct),
            "duty_W": float(duty_w),
        }
        return {"permeate": perm, "retentate": ret}
