"""Gas/vapor centrifugal or positive-displacement compressor unit operation."""

from __future__ import annotations

from typing import Any

from chemsim.core.stream import MaterialStream
from chemsim.core.units import R_GAS
from chemsim.thermo.base import PropertyPackage
from chemsim.thermo.pure_props import cp_ig, h_ig
from chemsim.units.base import UnitOperation


class Compressor(UnitOperation):
    """Adiabatic vapor compressor raising stream pressure with isentropic efficiency.

    Used for Lean Vapor Compression (LVC), overhead CO2 compression, and heat-pump
    configurations. Energy balance closes strictly: ``H_out = H_in + W_shaft``.
    """

    unit_type = "Compressor"

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "P_out": None,
            "pressure_ratio": None,
            "efficiency": 0.75,
        }
        if params:
            defaults.update(params)
        super().__init__(name, defaults)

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
        if s_in is None:
            raise ValueError(f"Compressor '{self.name}' requires inlet stream 'in'.")

        if self.params.get("P_out") is not None:
            P_out = float(self.params["P_out"])
        elif self.params.get("pressure_ratio") is not None:
            P_out = s_in.P * float(self.params["pressure_ratio"])
        else:
            P_out = s_in.P * 1.8

        eta = max(0.10, min(1.0, float(self.params.get("efficiency", 0.75))))
        P_in = max(s_in.P, 100.0)
        r_p = P_out / P_in

        n_tot = s_in.total_molar_flow()
        if n_tot > 1.0e-12 and s_in.vapor_fraction < 0.98:
            self.warnings.append(
                f"Inlet vapor fraction is {s_in.vapor_fraction:.3f}; liquid droplet risk in compressor."
            )

        gamma = 1.3
        if n_tot <= 1.0e-15:
            W_is = 0.0
            W_shaft = 0.0
            T_out_est = s_in.T
        elif r_p <= 1.0:
            if r_p < 0.9999:
                self.warnings.append(
                    f"Compressor outlet pressure ({P_out*1e-5:.2f} bar) < inlet ({P_in*1e-5:.2f} bar); zero shaft work applied."
                )
            W_is = 0.0
            W_shaft = 0.0
            T_out_est = s_in.T
        else:
            # Evaluate mixture ideal-gas heat capacity ratio with midpoint refinement
            T_eval = s_in.T
            T_s_out = s_in.T
            for _ in range(2):
                cp_mix = sum(
                    max(0.0, n_i) * cp_ig(c, T_eval) for c, n_i in s_in.molar_flows.items()
                ) / n_tot
                cp_mix = max(cp_mix, 2.5 * R_GAS)
                cv_mix = max(cp_mix - R_GAS, 1.5 * R_GAS)
                gamma = cp_mix / cv_mix
                exponent = (gamma - 1.0) / gamma
                T_s_out = s_in.T * (r_p ** exponent)
                T_eval = 0.5 * (s_in.T + T_s_out)

            # Real-gas isentropic work when property package supports flash_PS (e.g., Peng-Robinson EOS)
            if hasattr(thermo, "flash_PS") and hasattr(thermo, "total_entropy"):
                S_in = thermo.total_entropy(s_in.T, P_in, s_in.molar_flows)
                fl_is = thermo.flash_PS(P_out, S_in, s_in.molar_flows, T_guess=T_s_out)
                W_is = max(0.0, float(fl_is.enthalpy - s_in.enthalpy))
                W_shaft = W_is / eta
                T_out_est = s_in.T + (fl_is.T - s_in.T) / eta
            else:
                # Exact ideal-gas isentropic enthalpy rise integrated via pure-component h_ig
                W_is = sum(
                    max(0.0, n_i) * (h_ig(c, T_s_out) - h_ig(c, s_in.T))
                    for c, n_i in s_in.molar_flows.items()
                )
                W_is = max(0.0, W_is)
                W_shaft = W_is / eta
                T_out_est = s_in.T + (T_s_out - s_in.T) / eta

        H_out = s_in.enthalpy + W_shaft
        res = thermo.flash_PH(P_out, H_out, s_in.molar_flows, T_guess=T_out_est)
        out = MaterialStream(
            name=f"{self.name}_out",
            T=res.T,
            P=res.P,
            molar_flows=dict(s_in.molar_flows),
        )
        thermo.apply_flash_to_stream(out, res)

        self.results = {
            "work_W": float(W_shaft),
            "work_kW": float(W_shaft * 1.0e-3),
            "isentropic_work_W": float(W_is),
            "pressure_ratio": float(r_p),
            "P_in_bar": float(P_in * 1.0e-5),
            "P_out_bar": float(out.P * 1.0e-5),
            "T_in_C": float(s_in.T - 273.15),
            "T_out_C": float(out.T - 273.15),
            "gamma": float(gamma),
            "efficiency": float(eta),
        }
        return {"out": out}
