"""The steps of a flow field's results: the lines of a ``%%kilojoule``
cell that find by hand what :class:`kilojoule.flow.Field` found, with the
formula library's formulas, for :meth:`kilojoule.flow.Field.steps`

A stream function is found from a velocity the way it is on paper: the
velocity is checked to conserve mass, one component is integrated with
the other coordinate held, and what that leaves, a function of the other
coordinate alone, is found from the second component.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from ._showcalc import unknowns as _unknowns
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .flow import Field

#: what steps() can show of a field, in the order "all" shows them
PARTS = ("psi", "vorticity", "phi", "acceleration", "strain")


def _names(field):
    """The names the lines use: the two coordinates, and the velocity's
    two components"""
    first, second = (str(symbol) for symbol in field._symbols)
    parts = ("u", "v") if field.kind == "cartesian" else ("V_r", "V_theta")
    return first, second, parts[0], parts[1]


def _given(field):
    """The names the lines start from"""
    from . import _math

    first, second, a, b = _names(field)
    given = {first: field.variables[0], second: field.variables[1], a: field.V[0], b: field.V[1],
             _COORDINATES[field.kind]: field.coordinates}
    if field.time is not None:
        from ._showcalc import calculus

        given[str(calculus._variable_parts(field.time)[0])] = field.time
    given.update({name: getattr(_math, name) for name in ("pi", "sin", "cos", "ln", "sqrt")})
    return given


#: the name the coordinates have in the lines
_COORDINATES = {"cartesian": "xy", "polar": "polar"}


def _is_zero(field, value) -> bool:
    return field._is_zero(value)


def _depends_on(value, symbol) -> bool:
    return symbol in getattr(_unknowns._magnitude(value), "free_symbols", ())


def _velocity_lines(field):
    """The velocity's two components, as the lines begin"""
    first, second, a, b = _names(field)
    return [f'"The velocity, with its components along {first} and {"around the origin" if field.kind == "polar" else second}:"',
            f"V = kj.vector([{a}, {b}])"]


def _mass(field):
    """The check that the velocity has no divergence"""
    polar = "_polar" if field.kind == "polar" else ""
    return [f"#= formulas.continuity_incompressible{polar}", f"div_V = kj.div(V, {_COORDINATES[field.kind]})"]


def _potential(field, stream):
    """The lines that integrate the velocity to the stream function, or
    to the velocity potential"""
    first, second, a, b = _names(field)
    name = "psi" if stream else "phi"
    polar = field.kind == "polar"
    integrand, over, rest, then = field._integration_parts(stream)
    part = field._integral(integrand, over, "the integral")
    slope = field._tidy(rest(part))
    held, across = (first, second) if over == 1 else (second, first)     # the coordinate held, and the one integrated over
    if stream:
        what = f"{first}*{a}" if polar else a
        slope_line = f"f_prime = -{b} - kj.d({name}_1)/kj.d({held})"
        shown = [f"#= formulas.stream_function{'_polar' if polar else ''}",
                 f"#= {b} = -(partial(psi)/partial({held}))"]
    else:
        what = a
        slope_line = (f"f_prime = {first}*{b} - kj.d({name}_1)/kj.d({held})" if polar
                      else f"f_prime = {b} - kj.d({name}_1)/kj.d({held})")
        shown = [f"#= formulas.velocity_potential{'_polar' if polar else ''}",
                 f"#= {b} = (1/{first})*(partial(phi)/partial({held}))" if polar else f"#= {b} = partial(phi)/partial({held})"]
    lines = [*shown,
             f'"Integrating the first over {across}, with {held} held, gives it up to a function of {held} alone, f:"',
             f"{name}_1 = kj.Integral({what}, {across})"]
    if _depends_on(part, field._symbols[then]):
        lines += ['"The second then gives that function\'s slope:"', slope_line]
    else:
        # the derivative of a function of one coordinate with respect to the other is refused as a likely
        # mistake, so a part without the held coordinate is left out of the line
        lines += [f'"That has no {held} in it, so the second gives that function\'s slope as it stands:"',
                  slope_line.rsplit(" - ", 1)[0]]
    given = {}
    if _is_zero(field, slope):
        lines += ['"It is zero, so f is a constant, which is taken as zero: a stream function or a potential is '
                  'known up to a constant."', f"{name} = {name}_1"]
    else:
        zero = f"{held}_0"
        given[zero] = Quantity(0, field.variables[then].units)
        lines += [f'"It depends on {held} alone, as it must. Integrating it from {held} = 0:"',
                  f"f = kj.Integral(f_prime, ({held}, {zero}, {held}))", f"{name} = {name}_1 + f"]
    return lines, given


def _summed(field, stream):
    """The lines that add the potential flows' own functions"""
    name = "psi" if stream else "phi"
    which = "stream_function" if stream else "potential"
    lines, given, parts = [], {}, []
    shown = set()
    for index, element in enumerate(field._elements, 1):
        formula = {"uniform": "uniform_flow", "source": "source", "vortex": "vortex", "doublet": "doublet",
                   "corner": "corner_flow"}[element.kind]
        if formula not in shown:
            lines.append(f"#= formulas.{formula}_{which}")
            shown.add(formula)
        own = f"{name}_{index}"
        given[own] = element.psi if stream else element.phi
        parts.append(own)
    kinds = ", ".join(_ELEMENT_WORDS[element.kind] for element in field._elements)
    lines += [f'"Laplace\'s equation is linear, so the flows add. Here, in turn: {kinds}."',
              f"{name} = {' + '.join(parts)}"]
    return lines, given


_ELEMENT_WORDS = {"uniform": "a uniform stream", "source": "a source", "vortex": "a vortex", "doublet": "a doublet",
                  "corner": "a corner flow"}


def _psi(field):
    lines, given = ['"**The stream function**"'], {}
    if field._elements:
        more, given = _summed(field, True)
        return [*lines, '"Each of the potential flows this one is made of has a stream function:"', *more], given
    if field._given == "psi":
        first, second, a, b = _names(field)
        given["psi"] = field.psi
        if field.kind == "cartesian":
            derived = [f"{a} = kj.d(psi)/kj.d({second})", f"{b} = -kj.d(psi)/kj.d({first})"]
        else:
            derived = [f"{a} = kj.d(psi)/kj.d({second})/{first}", f"{b} = -kj.d(psi)/kj.d({first})"]
        return [*lines, '"The stream function is given, and its derivatives are the velocity\'s components:"', "psi",
                f"#= formulas.stream_function{'_polar' if field.kind == 'polar' else ''}", *derived], given
    lines += ['"A flow of constant density conserves mass where its velocity has no divergence:"', *_mass(field)]
    if not field.is_incompressible:
        return [*lines, '"It isn\'t zero, so this velocity field has no stream function: it doesn\'t conserve the '
                        'mass of a fluid of constant density."'], given
    more, given = _potential(field, True)
    return [*lines, '"It is zero, so a stream function exists, whose derivatives are the velocity\'s components:"',
            *more], given


def _vorticity(field):
    first, second, a, b = _names(field)
    lines = ['"**Vorticity**"']
    lines += [f"#= formulas.vorticity{'_polar' if field.kind == 'polar' else ''}",
              f"omega_z = kj.curl(V, {_COORDINATES[field.kind]})[2]"]
    if field.is_irrotational:
        lines.append('"The flow has no vorticity anywhere: it is irrotational, and has a velocity potential."')
    else:
        lines.append('"The flow has vorticity, so it has no velocity potential, and Bernoulli\'s equation holds only '
                     'along each of its streamlines."')
    return lines, {}


def _phi(field):
    lines, given = ['"**The velocity potential**"'], {}
    if field._elements:
        more, given = _summed(field, False)
        return [*lines, '"Each of the potential flows this one is made of has a velocity potential:"', *more], given
    if not field.is_irrotational:
        return [*lines, '"A velocity potential exists only for a flow without vorticity, and this one has some."'], given
    if field._given == "phi":
        given["phi"] = field.phi
        return [*lines, '"The velocity potential is given, and the velocity is its gradient:"', "phi",
                f"#= formulas.velocity_potential{'_polar' if field.kind == 'polar' else ''}"], given
    more, given = _potential(field, False)
    return [*lines, '"The flow has no vorticity, so a velocity potential exists, whose gradient is the velocity:"',
            *more], given


def _acceleration(field):
    first, second, a, b = _names(field)
    local = ""
    time = None
    if field.time is not None:
        from ._showcalc import calculus

        time = str(calculus._variable_parts(field.time)[0])
    lines = ['"**Acceleration**"']
    if field.kind == "cartesian":
        lines.append("#= formulas.material_acceleration")
        for name, part in (("a_x", a), ("a_y", b)):
            local = f"kj.d({part})/kj.d({time}) + " if time else ""
            lines.append(f"{name} = {local}{a}*kj.d({part})/kj.d({first}) + {b}*kj.d({part})/kj.d({second})")
    else:
        lines.append("#= formulas.material_acceleration_polar")
        for name, part, extra in (("a_r", a, f" - {b}**2/{first}"), ("a_theta", b, f" + {a}*{b}/{first}")):
            local = f"kj.d({part})/kj.d({time}) + " if time else ""
            lines.append(f"{name} = {local}{a}*kj.d({part})/kj.d({first}) + {b}/{first}*kj.d({part})/kj.d({second}){extra}")
    if time is None:
        lines.insert(1, '"The flow is steady, so a particle accelerates only by moving to where the velocity differs:"')
    return lines, {}


def _strain(field):
    first, second, a, b = _names(field)
    lines = ['"**Rates of strain**"', '"A fluid element stretches along each coordinate at the rates"']
    if field.kind == "cartesian":
        lines += [f"epsilon_xx = kj.d({a})/kj.d({first})", f"epsilon_yy = kj.d({b})/kj.d({second})",
                  '"and the right angle between its sides closes at the rate"', "#= formulas.shear_strain_rate",
                  f"gammadot_xy = kj.d({b})/kj.d({first}) + kj.d({a})/kj.d({second})"]
    else:
        lines += [f"epsilon_rr = kj.d({a})/kj.d({first})", f"epsilon_thetatheta = kj.d({b})/kj.d({second})/{first} + {a}/{first}",
                  '"and the right angle between its sides closes at the rate"',
                  f"gammadot_rtheta = kj.d({a})/kj.d({second})/{first} + kj.d({b})/kj.d({first}) - {b}/{first}"]
    return lines, {}


_MAKERS = {"psi": _psi, "vorticity": _vorticity, "phi": _phi, "acceleration": _acceleration, "strain": _strain}


def field_steps(field: Field, what: str = "all") -> Steps:
    """The steps of one of a field's results, or of all of them

    :param field: the flow
    :param what: one of :data:`PARTS`, or ``"all"``
    :returns: the steps
    :raises ValueError: for anything else
    """
    from .display._steps import Steps

    if what != "all" and what not in _MAKERS:
        raise ValueError(f"steps() shows one of {', '.join(PARTS)}, or 'all'; not {what!r}")
    given = _given(field)
    lines = _velocity_lines(field)
    for part in (PARTS if what == "all" else (what,)):
        more, extra = _MAKERS[part](field)
        lines += more
        given.update(extra)
    return Steps("\n".join(lines), given)


# ------------------------------------------------------------------- bodies


def body_steps(body: Field) -> Steps:
    """The steps of a half body's, an oval's or a cylinder's dimensions

    :param body: the flow, a :class:`kilojoule.flow.HalfBody`,
        :class:`kilojoule.flow.Oval` or :class:`kilojoule.flow.Cylinder`
    :returns: the steps
    """
    from .display._steps import Steps
    from .flow import Cylinder, HalfBody, Oval

    given = {"U": body.U}
    if isinstance(body, HalfBody):
        given.update(m=body.m, psi_1=body._elements[0].psi, psi_2=body._elements[1].psi)
        lines = ['"**A half body.** A uniform stream along x and a source at the origin add to the flow around it:"',
                 "#= formulas.uniform_flow_stream_function", "#= formulas.source_stream_function",
                 "psi = psi_1 + psi_2",
                 '"Ahead of the source its velocity, m/(2 pi r), is against the stream\'s. The two cancel at the '
                 'stagnation point, a distance b ahead of the source:"',
                 "b = kj.formulas.rankine_half_body_stagnation(m=m, U=U)",
                 '"The angle there is 180 degrees, so on the streamline through that point, the body\'s surface, the '
                 'stream function is half the source\'s strength:"',
                 "psi_s = m/2",
                 '"Setting the stream function to that value gives the surface:"',
                 "#= formulas.rankine_half_body_surface",
                 '"Far downstream the source\'s fluid moves at the stream\'s speed, which takes the width"',
                 f"w = (m/U).to('{body._length_units}')"]
    elif isinstance(body, Oval):
        given.update(m=body.m, a=body.a, **{f"psi_{k}": element.psi for k, element in enumerate(body._elements, 1)})
        lines = ['"**A Rankine oval.** A uniform stream along x, a source at x = -a and a sink of the same strength '
                 'at x = a add to the flow around it:"',
                 "#= formulas.uniform_flow_stream_function", "#= formulas.source_stream_function",
                 "psi = psi_1 + psi_2 + psi_3",
                 '"On the line through the source and the sink, the stream\'s velocity cancels theirs at a stagnation '
                 'point ahead of the source and at another behind the sink, each this far from the center:"',
                 "l = kj.formulas.rankine_oval_half_length(a=a, m=m, U=U)",
                 '"The streamline through them, on which the stream function is zero, is the oval. At its middle that '
                 'gives the half width, which is on both sides of its equation and so is solved for:"',
                 "h = kj.formulas.rankine_oval_half_width(a=a, m=m, U=U)",
                 "length = 2*l", "width = 2*h"]
    elif isinstance(body, Cylinder):
        turning = float(body.Gamma.to("m^2/s").magnitude) != 0
        given.update(R=body.R)
        lines = ['"**A cylinder.** A uniform stream along x and a doublet at the origin, its axis along the stream:"',
                 "#= formulas.uniform_flow_stream_function", "#= formulas.doublet_stream_function",
                 '"Their stream functions cancel on a circle of radius R when the doublet\'s strength is"',
                 "#= formulas.doublet_cylinder_radius", "K = (U*R**2).to('m^3/s')",
                 '"No fluid crosses that circle, so it can be taken for a solid cylinder."' if not turning else
                 '"No fluid crosses that circle, so it can be taken for a solid cylinder. A vortex at its center '
                 'circles it without crossing it either, and adds a circulation:"']
        if turning:
            given["Gamma"] = body.Gamma
            lines += ["#= formulas.vortex_stream_function"]
        lines += ['"Together:"', "#= formulas.cylinder_stream_function",
                  '"Its derivative with r, on the surface, is the velocity along the surface:"',
                  "#= formulas.cylinder_surface_velocity",
                  '"and Bernoulli\'s equation, which holds between any two points of a flow without vorticity, gives '
                  'the pressure there:"', "#= formulas.cylinder_pressure_coefficient"]
        if turning:
            limit = 4*math.pi*float(body.U.to("m/s").magnitude)*float(body.R.to("m").magnitude)
            if abs(float(body.Gamma.to("m^2/s").magnitude)) <= limit:
                lines += ['"The surface velocity is zero at the stagnation points, at this angle and at 180 degrees '
                          'less it:"', "theta_s = kj.formulas.cylinder_stagnation_angle(U=U, R=R, Gamma_c=Gamma)"]
            else:
                lines += ['"The circulation is beyond 4 pi U R, so the velocity is zero nowhere on the surface: the '
                          'one stagnation point is in the flow."']
            lines += ['"The pressure is then lower on the side where the circulation adds to the stream\'s speed. '
                      'Added up around the cylinder it gives no drag, and a lift for a unit of length of"',
                      "#= formulas.kutta_joukowski_lift"]
        else:
            lines += ['"The pressure is the same fore and aft and above and below, so it adds up to no force on the '
                      'cylinder: a potential flow has no drag."']
    else:
        raise TypeError("body_steps() takes a half body, an oval or a cylinder")
    return Steps("\n".join(lines), given)
