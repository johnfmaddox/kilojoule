"""The steps of :mod:`kilojoule.dynamics`'s tools: the lines of a
``%%kilojoule`` cell that find by hand what a tool found, with the
formula library's formulas
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from . import _tools

if TYPE_CHECKING:
    from .display._steps import Steps
    from .dynamics import Projectile

_LAUNCH = "v_0=v_0, theta=theta"


def projectile_steps(tool: Projectile) -> Steps:
    """The steps of a projectile's flight

    :param tool: the projectile
    :returns: the steps
    """
    from .display._steps import Steps

    asked = tool._given
    given = {"y_0": asked["y_0"], "g": asked["g"]}
    lines = ['"**A projectile.** Nothing acts on it but gravity, so its horizontal velocity stays what it was at '
             'launch, and vertically it has the constant acceleration g downward."']
    aimed = "R" in asked or "x_T" in asked
    if aimed:
        if "R" in asked:
            given["x_T"], given["y_T"] = asked["R"], _tools.quantity(0.0, "m", "the ground")
            where = "the place it lands, on the ground,"
        else:
            given["x_T"], given["y_T"] = asked["x_T"], asked["y_T"]
            where = "the point it must pass"
        lines += [f'"Its path, with the time left out, is a parabola, and {where} is a point of it:"',
                  "#= formulas.projectile_trajectory"]
    if "v_0" in asked:
        given["v_0"] = asked["v_0"]
    if "theta" in asked:
        given["theta"] = asked["theta"]
    if aimed and "theta" not in asked:
        chosen = tool.path
        lines += ['"There the launch angle is the only unknown. With u for its tangent, and 1 + u² for 1/cos², the '
                  'equation is a quadratic in u, A u² - x u + (A + y - y_0) = 0, where"',
                  "A = g*x_T**2/(2*v_0**2)",
                  '"Its two roots are a low path and a high one:"',
                  "u_low = (x_T - kj.sqrt(x_T**2 - 4*A*(A + y_T - y_0)))/(2*A)",
                  "u_high = (x_T + kj.sqrt(x_T**2 - 4*A*(A + y_T - y_0)))/(2*A)",
                  "theta_low = kj.arctan(u_low).to('deg')",
                  "theta_high = kj.arctan(u_high).to('deg')",
                  f'"The {chosen} path is the one asked for:"',
                  f"theta = theta_{chosen}"]
    elif aimed:
        lines += ['"There the launch speed is the only unknown:"',
                  "v_0 = kj.sqrt(g*x_T**2/(2*kj.cos(theta)**2*(x_T*kj.tan(theta) - (y_T - y_0))))"]
    lines += ['"The horizontal velocity, which it keeps:"', "v_x = v_0*kj.cos(theta)"]
    level = _tools.number(asked["y_0"], "m") == 0
    if level:
        lines += ['"It is launched from the ground, so it is back there after"',
                  f"t_f = kj.formulas.projectile_time_of_flight({_LAUNCH}, g=g)"]
    else:
        lines += ['"It lands when its height is the ground\'s, which is the later of the two times at which the '
                  'height\'s equation gives zero:"',
                  f"t_f = kj.formulas.projectile_height.evaluate('t', y=Quantity(0, 'm'), y_0=y_0, {_LAUNCH}, g=g)"]
    lines += ['"By then it has covered the distance"',
              f"R = kj.formulas.projectile_horizontal_position({_LAUNCH}, t=t_f)"]
    if _tools.number(tool.angle, "rad") > 0:
        lines += ['"Its vertical velocity is zero at the peak, which is above the launch by"',
                  f"h_rise = kj.formulas.projectile_peak_height({_LAUNCH}, g=g)"]
        if not level:
            lines += ['"and so above the ground by"', "h = y_0 + h_rise"]
    lines += ['"It lands with the vertical velocity"',
              f"v_yf = kj.formulas.projectile_vertical_velocity({_LAUNCH}, t=t_f, g=g)",
              '"and so with the speed and the direction"',
              "v_f = kj.formulas.speed_from_components(v_x=v_x, v_y=v_yf)",
              "theta_f = kj.formulas.velocity_direction(v_x=v_x, v_y=v_yf)"]
    return Steps("\n".join(lines), given)
