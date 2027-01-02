"""The steps of a wall's scales and of the velocity near it: the lines
of a ``%%kilojoule`` cell that find by hand what :mod:`kilojoule.wall`
found, with the formula library's formulas
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _tools

if TYPE_CHECKING:
    from .display._steps import Steps
    from .wall import Wall


def wall_steps(wall: Wall, y: Any = None) -> Steps:
    """The steps of a wall, and of the velocity at a distance from it

    :param wall: the wall
    :param y: a distance from the wall, to find the velocity at
    :returns: the steps
    """
    from .display._steps import Steps

    given = {"rho": wall._given["rho"], "mu": wall._given["mu"]}
    lines = ['"**The wall\'s scales.** Next to a wall, a turbulent flow\'s velocity depends on the wall\'s shear stress, the '
             'density and the viscosity alone."', "nu = (mu/rho).to('m^2/s')"]
    if wall.source == "plate":
        given.update(U=wall._flow["U"], x=wall._flow["x"])
        lines += ['"The shear stress on a flat plate, from the local friction coefficient of its turbulent boundary layer:"',
                  "Re_x = (U*x/nu).to('')",
                  "C_f = kj.formulas.flat_plate_turbulent_friction_local(Re_x=Re_x)", "tau_w = (C_f*rho*U**2/2).to('Pa')"]
    elif wall.source == "pipe":
        given.update(V=wall._flow["V"], D=wall._flow["D"])
        lines += ['"The shear stress on a smooth pipe\'s wall, from the friction factor:"',
                  "Re_D = kj.formulas.reynolds_number(V=V, D=D, nu=nu)",
                  "f = kj.formulas.churchill_friction_factor(Re_D=Re_D)", "tau_w = (f*rho*V**2/8).to('Pa')"]
    else:
        given["tau_w"] = wall.tau_w
        if wall.source == "profile":
            lines.append('"The shear stress on the pipe\'s wall is the one whose law-of-the-wall profile adds up to the '
                         'pipe\'s mean velocity."')
    lines += ['"The shear stress as a velocity is the friction velocity, and the kinematic viscosity over it is the viscous '
              'length, which distances from the wall are counted in:"',
              "u_tau = kj.formulas.friction_velocity(tau_w=tau_w, rho=rho).to('m/s')",
              "delta_nu = (nu/u_tau).to('um')",
              '"The viscous sublayer reaches to 5 of those lengths, and the logarithmic layer starts at about 30. A mesh '
              'that resolves the wall has its first cell center at about 1:"', "y_1 = delta_nu.to('mm')",
              "y_5 = (5*delta_nu).to('mm')", "y_30 = (30*delta_nu).to('mm')"]
    if y is not None:
        distance = _tools.with_units(y, "m", "the distance")
        given["y"] = distance
        layer = wall.layer(distance)
        lines += ['"**The velocity at a distance.** The distance in wall units:"',
                  "y_plus = kj.formulas.wall_coordinate(y=y, u_tau=u_tau, nu=nu)"]
        if layer == "viscous sublayer":
            lines += ['"It is in the viscous sublayer, where the shear stress is the wall\'s and viscous, so the velocity '
                      'rises in proportion to the distance:"', "u_plus = kj.formulas.viscous_sublayer(y_plus=y_plus)"]
        elif layer == "logarithmic layer":
            lines += ['"It is in the logarithmic layer, where the turbulent stresses carry the wall\'s shear stress:"',
                      "u_plus = kj.formulas.log_law_of_the_wall(y_plus=y_plus)"]
        else:
            given["u_plus"] = wall.u_plus(wall.y_plus(distance))
            lines += ['"It is in the buffer layer, where neither the sublayer\'s line nor the logarithmic law holds. '
                      'Spalding\'s formula covers all three layers; it gives the distance from the velocity, so the '
                      'velocity was found from it by Brent\'s method:"', "#= formulas.spalding_law_of_the_wall",
                      _tools.results([("velocity in wall units", given["u_plus"])])]
        lines += ["u = (u_plus*u_tau).to('m/s')"]
        if layer != "buffer layer":
            lines.append(f'"Spalding\'s formula, which `Wall.u` uses in every layer, gives {_tools.said(wall.u(distance))}."')
    return Steps("\n".join(lines), given)
