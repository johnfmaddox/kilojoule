"""The steps of a pipe flow of a fluid that isn't Newtonian: the lines
of a ``%%kilojoule`` cell that find by hand what
:mod:`kilojoule.rheology` found, with the formula library's formulas
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from . import _tools

if TYPE_CHECKING:
    from .display._steps import Steps
    from .rheology import PipeFlow


def flow_steps(flow: PipeFlow) -> Steps:
    """The steps of a solved pipe flow

    :param flow: the flow
    :returns: the steps
    """
    from .display._steps import Steps
    from .rheology import PowerLaw

    fluid = flow.fluid
    given = {"D": flow.D, "L": flow.L, "rho": fluid.rho, "pi": math.pi}
    if isinstance(fluid, PowerLaw):
        given.update(K=fluid.K_stress, n=fluid.n)
        lines = ['"**A power-law fluid in a pipe.** Its shear stress goes as a power of the shear rate:"',
                 "#= formulas.power_law_fluid"]
        if flow._asked == "Q":
            given["Vdot"] = flow.Q
            lines.append("V = (Vdot/(pi*D**2/4)).to('m/s')")
        else:
            given.update(V=flow.V, Delta_p_given=flow._solution["dp"])
            how = ("the laminar solution below, solved for the velocity" if flow.laminar else
                   "Brent's method, since the friction factor depends on the velocity")
            lines += [f'"The mean velocity that has the pressure drop given was found by {how}:"',
                      _tools.results([("mean velocity", flow.V)])]
        lines += ['"Metzner and Reed\'s generalized Reynolds number is the one that puts the laminar friction factor of '
                  'any power-law fluid on the Newtonian line, 64 over it:"',
                  "Re_MR = kj.formulas.metzner_reed_reynolds_number(rho=rho, V=V, D=D, K=K, n=n)"]
        if flow.laminar:
            lines += ['"It is below 2100, so the flow is laminar, and the momentum balance with the power law has an '
                      'exact solution:"', "Delta_p = kj.formulas.power_law_pipe_pressure_drop(K=K, L=L, D=D, V=V, n=n).to('kPa')",
                      '"The shear stress at the wall balances the pressure drop:"', "tau_w = (D*Delta_p/(4*L)).to('Pa')",
                      '"The velocity across the pipe is flatter than a parabola where n is below 1:"',
                      "#= formulas.power_law_velocity_profile"]
        else:
            lines += ['"It is above 2100, so the flow is taken as turbulent. Dodge and Metzner\'s equation gives the '
                      'Fanning friction factor of a smooth pipe, which is a quarter of the Darcy one:"',
                      "f_F = kj.formulas.dodge_metzner_friction_factor(Re_MR=Re_MR, n=n)", "f = 4*f_F",
                      "Delta_p = kj.formulas.darcy_weisbach(f=f, L=L, D=D, rho=rho, u_m=V).to('kPa')",
                      "tau_w = (D*Delta_p/(4*L)).to('Pa')"]
        return Steps("\n".join(lines), given)
    given.update(tau_y=fluid.tau_y, mu_p=fluid.mu_p)
    lines = ['"**A Bingham plastic in a pipe.** It is sheared only where the shear stress is above its yield stress:"',
             "#= formulas.bingham_plastic",
             '"The shear stress in a pipe rises from nothing at the axis to its largest at the wall, so a core around '
             'the axis, the plug, moves as a solid. With the plug, the laminar flow rate is the Buckingham-Reiner '
             'equation\'s:"', "#= formulas.buckingham_reiner"]
    if flow._asked == "Q":
        given["Delta_p"] = flow.pressure_drop
        lines += ['"The pressure drop is in it four ways, so the one that gives the flow rate was found by Brent\'s '
                  'method:"', _tools.results([("pressure drop", flow.pressure_drop)]), '"With it, the flow rate comes back:"']
    else:
        given["Delta_p"] = flow.pressure_drop
    lines += ["tau_w = (D*Delta_p/(4*L)).to('Pa')",
              "Vdot = kj.formulas.buckingham_reiner(D=D, Delta_p=Delta_p, mu_p=mu_p, L=L, tau_y=tau_y, tau_w=tau_w).to('L/s')",
              '"The plug reaches to where the shear stress is the yield stress:"',
              "r_p = kj.formulas.bingham_plug_radius(tau_y=tau_y, L=L, Delta_p=Delta_p).to('mm')",
              '"The Reynolds number on the plastic viscosity, and the Hedstrom number, which compares the yield stress '
              'with the viscous stresses:"', "V = (Vdot/(pi*D**2/4)).to('m/s')", "Re_B = (rho*V*D/mu_p).to('')",
              "He = kj.formulas.hedstrom_number(rho=rho, D=D, tau_y=tau_y, mu_p=mu_p)",
              '"The flow is laminar up to the Reynolds number of Hanks\'s criterion, which this one is below:"',
              "x_c = kj.formulas.bingham_critical_yield_ratio(He=He)",
              "Re_c = kj.formulas.bingham_laminar_reynolds(He=He, x=x_c)"]
    return Steps("\n".join(lines), given)
