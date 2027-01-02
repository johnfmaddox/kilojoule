"""The steps of :mod:`kilojoule.dynamics`'s tools: the lines of a
``%%kilojoule`` cell that find by hand what a tool found, with the
formula library's formulas
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from . import _tools

if TYPE_CHECKING:
    from .display._steps import Steps
    from .dynamics import CurvePoint, Motion, MotionData, Path, Projectile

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


def motion_steps(tool: Motion) -> Steps:
    """The steps of a motion along a line: the other two of position,
    velocity and acceleration from the one given

    :param tool: the motion
    :returns: the steps
    """
    from ._showcalc import calculus
    from .display._steps import Steps

    t = tool._name
    given = {t: tool.time}
    lines = ['"**Motion along a line.** The velocity is the rate at which the position changes, and the acceleration '
             'is the rate at which the velocity changes:"',
             "#= formulas.particle_velocity", "#= formulas.particle_acceleration"]

    def rate(name, of, expression):
        if calculus.of_variables(expression):
            return [f"{name} = kj.d({of})/kj.d({t})"]
        return [f'"The {"position" if of == "s" else "velocity"} is constant, so its rate is zero."']

    def integral(name, of, start, word, whose):
        return [f'"The {word} is its value at the start plus what the {whose} adds up to since: its integral over '
                f'the time, less that integral\'s value at the start."',
                f"Delta_{name} = kj.Integral({of}, {t})",
                f"{name} = {start} + Delta_{name} - kj.at(Delta_{name}, {t}=t_0)"]

    if tool.given == "s":
        given["s"] = tool.s
        lines += ['"From the position:"', *rate("v", "s", tool.s), *rate("a", "v", tool.v)]
    elif tool.given == "v":
        given.update(v=tool.v, s_0=tool.s_0, t_0=tool.t_0)
        lines += ['"From the velocity, the acceleration is its rate:"', *rate("a", "v", tool.v),
                  *integral("s", "v", "s_0", "position", "velocity")]
    else:
        given.update(a=tool.a, v_0=tool.v_0, s_0=tool.s_0, t_0=tool.t_0)
        lines += [*integral("v", "a", "v_0", "velocity", "acceleration"),
                  *integral("s", "v", "s_0", "position", "velocity")]
    return Steps("\n".join(lines), given)


def state_steps(tool: Motion, at: Any = None) -> Steps:
    """The steps of a motion along a line whose acceleration or velocity
    is known as a function of its position or its velocity: the relation
    that leaves time out, and at a time, the integrals that the numerical
    solution has to satisfy

    :param tool: the motion
    :param at: a time to check the solution at
    :returns: the steps
    """
    import sympy

    from .display._steps import Steps

    x = str(tool._of.magnitude)
    what = f"{tool.given} = {sympy.latex(tool._what.magnitude)}\\ {tool._what.units:~L}".replace("\\", "\\\\")
    given = {x: tool._of, tool.given: tool._what, "s_0": tool.s_0, "t_0": tool.t_0}
    if tool.v_0 is not None:
        given["v_0"] = tool.v_0
    lines = [f'"**Motion along a line.** The {"acceleration" if tool.given == "a" else "velocity"} is known as a function '
             f'of the {tool.of}:"', f'"$${what}$$"']
    how = ('"The position and the velocity are found from it numerically: from the start, each short step of time changes '
           'the position by the velocity times the step and the velocity by the acceleration times the step, with steps '
           'short enough that their error is left out of the digits shown."')
    if tool.given == "v":
        lines += ['"The acceleration follows from it by the chain rule, a = (dv/ds)(ds/dt):"', f"a = v*kj.d(v)/kj.d({x})"]
    elif tool.of == "position":
        lines += ['"With time left out, the acceleration, the velocity and the position are related by"',
                  "#= formulas.acceleration_from_position"]
    else:
        lines += ["#= formulas.particle_acceleration"]
    lines.append(how)
    if at is None:
        return Steps("\n".join(lines), given)
    there = tool.at(at)
    given.update(t_1=there.t, s_1=there.s, v_1=there.v)
    lines += ['"At the time asked for it gives"',
              _tools.results([("time, $t_1$", there.t), ("position, $s_1$", there.s), ("velocity, $v_1$", there.v)])]
    if tool.given == "v":
        lines += ['"The time is the integral of ds/v from the start to there, which checks it:"',
                  f"t_check = t_0 + kj.Integral(1/v, ({x}, s_0, s_1))"]
    elif tool.of == "position":
        sign = "-" if _tools.number(there.v) < 0 else ""
        lines += ['"Integrating both sides of a ds = v dv from the start to there gives the velocity again, which checks it:"',
                  f"v_check = {sign}kj.sqrt(v_0**2 + 2*kj.Integral(a, ({x}, s_0, s_1)))"]
    else:
        lines += ['"The time is the integral of dv/a from the start to there, and the change in position that of v dv/a, '
                  'which check it:"',
                  f"t_check = t_0 + kj.Integral(1/a, ({x}, v_0, v_1))",
                  f"s_check = s_0 + kj.Integral({x}/a, ({x}, v_0, v_1))"]
    return Steps("\n".join(lines), given)


def curve_steps(point: CurvePoint) -> Steps:
    """The steps of a particle's acceleration at a place on a curve of
    known shape

    :param point: the particle there
    :returns: the steps
    """
    from .display._steps import Steps

    given = {"slope": point.slope, "bend": point.bend, "speed": point.speed, "a_t": point.a_t}
    lines = ['"**A particle on a curve of known shape.** The slope of the curve and the rate at which it changes, its first '
             'and second derivatives at this place, are"',
             _tools.results([("slope, dy/dx", point.slope), ("its rate of change, d²y/dx²", point.bend)])]
    if _tools.number(point.bend) == 0:
        lines += ['"The curve doesn\'t bend here, so its radius of curvature is infinite and nothing turns the velocity: the '
                  'acceleration is all along the path."', "a = abs(a_t)"]
    else:
        lines += ["rho = kj.formulas.path_radius_of_curvature(slope=slope, bend=bend)",
                  "a_n = kj.formulas.normal_acceleration(v=speed, rho=rho)",
                  "a = kj.formulas.acceleration_from_normal_and_tangential(a_t=a_t, a_n=a_n)"]
    return Steps("\n".join(lines), given)


def graph_steps(tool: Motion) -> Steps:
    """The steps of a motion given as a graph in straight pieces: each
    piece's slope, and the area under it

    :param tool: the motion
    :returns: the steps
    """
    from .display._steps import Steps

    times, corners = tool._corners
    count, given = len(times.magnitude), {}
    for i in range(count):
        given[f"t_{i + 1}"], given[f"{tool.given}_{i + 1}"] = times[i], corners[i]
    if tool.s_0 is not None:
        given["s_1"] = tool.s_0
    if tool.v_0 is not None:
        given["v_1"] = tool.v_0
    words = {"s": "position", "v": "velocity", "a": "acceleration"}
    how = {"s": "The velocity over each straight piece is its slope, and there is no acceleration but at the corners:",
           "v": "Over each straight piece the acceleration is its slope, and the change in position is the area under it, "
                "a trapezoid:",
           "a": "Over each straight piece the change in velocity is the area under it, a trapezoid. The position follows from "
                "integrating once more:"}[tool.given]
    lines = [f'"**Motion along a line.** The {words[tool.given]} is a graph of straight pieces. {how}"']
    for i in range(1, count):
        j = i + 1
        if not float(times[i].magnitude) > float(times[i - 1].magnitude):
            lines.append(f'"At the time of corners {i} and {j} the acceleration steps; the velocity and the position don\'t."')
            lines += [f"v_{j} = v_{i}", f"s_{j} = s_{i}"]
            continue
        pair = f"{i}{j}" if j < 10 else f"{i}_{j}"
        if tool.given == "s":
            lines.append(f"v_{pair} = (s_{j} - s_{i})/(t_{j} - t_{i})")
        elif tool.given == "v":
            lines += [f"a_{pair} = (v_{j} - v_{i})/(t_{j} - t_{i})", f"s_{j} = s_{i} + (v_{i} + v_{j})/2*(t_{j} - t_{i})"]
        else:
            lines += [f"v_{j} = v_{i} + (a_{i} + a_{j})/2*(t_{j} - t_{i})",
                      f"s_{j} = s_{i} + v_{i}*(t_{j} - t_{i}) + (2*a_{i} + a_{j})/6*(t_{j} - t_{i})**2"]
    return Steps("\n".join(lines), given)


def data_steps(tool: MotionData) -> Steps:
    """The steps of central differences, for the second measurement

    :param tool: the measurements and what they give
    :returns: the steps
    """
    from .display._steps import Steps

    given = {f"{name}_{i + 1}": getattr(tool, name)[i] for name in ("t", "s") for i in range(3)}
    lines = ['"**Motion from measurements.** The slopes of the straight lines from a measurement to the one before it and '
             'the one after it are the average velocities on its two sides:"',
             "v_12 = (s_2 - s_1)/(t_2 - t_1)", "v_23 = (s_3 - s_2)/(t_3 - t_2)",
             '"The velocity at the measurement is their average, each weighted by the other side\'s time, and the '
             'acceleration is their change over the time between the middles of the two sides. Both are exact for a motion '
             'at a constant acceleration:"',
             "v_2 = ((t_3 - t_2)*v_12 + (t_2 - t_1)*v_23)/(t_3 - t_1)", "a_2 = (v_23 - v_12)/((t_3 - t_1)/2)",
             '"Every other measurement but the first and the last is done the same way."']
    return Steps("\n".join(lines), given)


def path_steps(tool: Path, at: Any = None) -> Steps:
    """The steps of a motion along a curved path: the velocity and the
    acceleration from the position vector, and the acceleration's parts
    along the path and toward its center of curvature

    :param tool: the path
    :param at: a time to work the values out at too
    :returns: the steps
    """
    from ._showcalc import calculus
    from .display._steps import Steps

    t = tool._name
    given = {t: tool.time, "r": tool.r}
    lines = ['"**Motion along a curved path.** The velocity is the rate at which the position vector changes, and the '
             'acceleration is the rate at which the velocity changes:"',
             "#= formulas.particle_velocity_vector", f"v = kj.d(r)/kj.d({t})",
             "#= formulas.particle_acceleration_vector", f"a = kj.d(v)/kj.d({t})",
             '"The speed is the size of the velocity:"', "speed = kj.norm(v)"]
    moving = calculus.of_variables(tool.speed) or _tools.number(tool.speed.to_base_units()) != 0
    turning = calculus.of_variables(tool.a_n) or _tools.number(tool.a_n.to_base_units()) != 0
    if moving:
        lines += ['"Along the path the acceleration has a part that changes the speed: its part along the velocity."',
                  "a_t = kj.dot(v, a)/speed",
                  '"The rest of it turns the velocity, and points toward the center of curvature:"',
                  "a_n = kj.sqrt(kj.dot(a, a) - a_t**2)"]
        if turning:
            lines += ['"The normal part is the speed squared over the radius of curvature, which gives that radius:"',
                      "#= formulas.normal_acceleration", "rho = speed**2/a_n"]
        else:
            lines.append('"The normal part is zero: the path is straight."')
    if at is not None:
        given["t_1"] = at
        lines.append('"At the time asked for:"')
        names = ["v", "a", "speed"] + (["a_t", "a_n"] if moving else []) + (["rho"] if moving and turning else [])
        lines += [f"{name}_1 = kj.at({name}, {t}=t_1)" for name in names]
    return Steps("\n".join(lines), given)
