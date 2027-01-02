"""The steps of a :class:`kilojoule.beams.Beam`: the reactions from
equilibrium, the shear force and the bending moment in each stretch of
the beam, and the deflection from the elastic curve, as the lines of a
``%%kilojoule`` cell
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import _mechanics, _tools
from .units import Quantity

if TYPE_CHECKING:
    from .beams import Beam
    from .display._steps import Steps

_LETTERS = "ABCDEFGH"


def _polynomial(coefficients: np.ndarray, x_scale: float, value_scale: float, length: float) -> str:
    """A polynomial of x as LaTeX, its coefficients (highest power first,
    for x in meters) brought to the units shown: x in units of `x_scale`
    meters, the value in units of `value_scale`"""
    degree = len(coefficients) - 1
    scaled = [c*x_scale**(degree - k)/value_scale for k, c in enumerate(coefficients)]
    reach = length/x_scale
    sizes = [abs(c)*reach**(degree - k) for k, c in enumerate(scaled)]
    largest = max(sizes) if sizes else 0.0
    terms = []
    for k, (c, size) in reversed(list(enumerate(zip(scaled, sizes)))):          # lowest power first
        if largest == 0 or size < 1e-9*largest:
            continue
        power = degree - k
        number = f"{abs(c):.4g}"
        if "e" in number:
            mantissa, exponent = number.split("e")
            number = rf"{mantissa} \times 10^{{{int(exponent)}}}"
        body = number if power == 0 else (("" if number == "1" else number + r"\,") + ("x" if power == 1 else f"x^{power}"))
        terms.append((c < 0, body))
    if not terms:
        return "0"
    text = ("-" if terms[0][0] else "") + terms[0][1]
    for negative, body in terms[1:]:
        text += (" - " if negative else " + ") + body
    return text


def _table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |"*len(header)] + ["| " + " | ".join(row) + " |" for row in rows]
    return '"""\n' + "\n".join(lines).replace("\\", "\\\\") + '\n"""'


def _resultants(beam: Beam, given: dict, moment_about: str) -> tuple:
    """The lines that find each distributed load's resultant and where it
    acts, and the text of the sums of the downward forces and of their
    moments about a place"""
    force_units = beam._force_units
    lines, forces, moments = [], [], []
    for k, (F, x) in enumerate(beam._forces, 1):
        given[f"F_{k}"], given[f"x_F{k}"] = F, x
        forces.append(f"F_{k}")
        moments.append(f"F_{k}*(x_F{k} - {moment_about})")
    for k, (w, w_end, start, end) in enumerate(beam._loads, 1):
        given[f"w_{k}"], given[f"a_{k}"], given[f"b_{k}"] = w, start, end
        if _mechanics.number(w, "N/m") == _mechanics.number(w_end, "N/m"):
            lines += [f"W_{k} = (w_{k}*(b_{k} - a_{k})).to('{force_units}')", f"xbar_{k} = (a_{k} + b_{k})/2"]
        else:
            given[f"w_{k}e"] = w_end
            lines += [f"W_{k} = ((w_{k} + w_{k}e)/2*(b_{k} - a_{k})).to('{force_units}')",
                      f"xbar_{k} = a_{k} + (b_{k} - a_{k})*(w_{k} + 2*w_{k}e)/(3*(w_{k} + w_{k}e))"]
        forces.append(f"W_{k}")
        moments.append(f"W_{k}*(xbar_{k} - {moment_about})")
    for k, (M, x) in enumerate(beam._couples, 1):
        given[f"M_{k}"] = M
        moments.append(f"-M_{k}")
    total = " + ".join(forces) if forces else None
    turning = " + ".join(moments).replace("+ -", "- ") if moments else None
    return lines, total, turning


def beam_steps(beam: Beam) -> Steps:
    """The steps of a beam's solution

    :param beam: the beam
    :returns: the steps
    """
    from .display._steps import Steps

    given = {}
    model = beam._model(beam._given)
    units = beam._units
    force_units, length_units, moment_units = beam._force_units, beam._length_units, units["M"]
    supports = beam._supports
    names = [_LETTERS[k] for k in range(len(supports))]
    reactions = beam.reactions
    fixed = [(name, x) for name, (kind, x) in zip(names, supports) if kind == "fixed"]
    balanced = all(abs(_mechanics.number(w, "N/m") + _mechanics.number(w_end, "N/m")) > 0 for w, w_end, _a, _b in beam._loads)
    lines = []
    if beam.determinate and balanced:
        for name, (_kind, x) in zip(names, supports):
            given[f"x_{name}"] = x
        first = names[0]
        resultants, total, turning = _resultants(beam, given, f"x_{first}")
        if resultants:
            lines += ['"**Reactions.** Each distributed load acts on the whole beam as its resultant, the area of its '
                      'diagram, at that area\'s centroid:"'] + resultants
        else:
            lines.append('"**Reactions.**"')
        total, turning = total or f"0*R_{first}", turning
        if len(supports) == 1:
            lines += [f'"The forces on the beam balance, which gives the force of the support at {first}:"',
                      f"R_{first} = ({total}).to('{force_units}')" if total else f"R_{first} = Quantity(0, '{force_units}')",
                      f'"and so do the moments about {first}, counterclockwise positive, which gives the moment the '
                      'support holds the beam with:"',
                      f"M_{first} = ({turning or '0*R_' + first + '*x_' + first}).to('{moment_units}')"]
        else:
            second = names[1]
            lines += [f'"The moments about {first} balance, which gives the reaction at {second}:"',
                      f"R_{second} = (({turning or '0*x_' + first})/(x_{second} - x_{first})).to('{force_units}')",
                      f'"and the forces balance, which gives the reaction at {first}:"',
                      f"R_{first} = ({(total + ' - ') if total else '-'}R_{second}).to('{force_units}')"]
    else:
        count = len(supports) + len(fixed)
        why = ("**Reactions.** The supports hold the beam with " + str(count) + " unknown forces and moments, and "
               "equilibrium gives two equations: the beam is statically indeterminate. The other conditions are "
               "that the beam doesn't deflect at a support and doesn't turn at a built-in end. With the elastic "
               "curve written for unknown reactions, those conditions and the two of equilibrium are linear "
               "equations for all of them, solved together:") if not beam.determinate else "**Reactions**, from equilibrium:"
        rows = [(f"R_{name}, at {_tools.said(x)}", value) for name, (_kind, x), value in zip(names, supports, reactions)]
        rows += [(f"M_{name}, the moment of the built-in support", beam.fixing_moment(x)) for name, x in fixed]
        lines += [f'"{why}"', _tools.results(rows)]
    # the shear force and the bending moment, stretch by stretch
    x_scale = float(Quantity(1.0, length_units).to("m").magnitude)
    V_scale = float(Quantity(1.0, force_units).to("N").magnitude)
    M_scale = float(Quantity(1.0, moment_units).to("N*m").magnitude)
    unit_text = {"x": _tools.said(Quantity(1.0, length_units)).split(" ", 1)[-1],
                 "V": _tools.said(Quantity(1.0, force_units)).split(" ", 1)[-1],
                 "M": _tools.said(Quantity(1.0, moment_units)).split(" ", 1)[-1]}
    rows = []
    for stretch in model.stretches:
        a, b, _ = stretch
        span = f"{a/x_scale:.4g} to {b/x_scale:.4g}"
        rows.append([span, f"${_polynomial(model.in_x(stretch, -1), x_scale, V_scale, model.L)}$",
                     f"${_polynomial(model.in_x(stretch, 0), x_scale, M_scale, model.L)}$"])
    lines += ['"**Shear force and bending moment.** Cutting the beam at x and balancing the part to its left gives the '
              'shear force, the sum of the upward forces to the left, and the bending moment, the sum of their moments '
              'about the cut. Between one load or support and the next:"',
              _table([f"x ({unit_text['x']})", f"V ({unit_text['V']})", f"M ({unit_text['M']})"], rows),
              '"The bending moment is largest in size where the shear force passes through zero, or at a support or a '
              'load:"',
              _tools.results([("largest shear force", beam.V_max), ("where", beam.x_V_max),
                              ("largest bending moment", beam.M_max), ("where", beam.x_M_max)])]
    if beam.section is not None:
        given.update(M_max=beam.M_max, c=beam.section.c, I=beam.section.I_x)
        lines += ['"**Stress.** The largest bending stress is at the fiber farthest from the neutral axis, where the '
                  'moment is largest:"',
                  f"sigma_max = kj.formulas.maximum_bending_stress(M=M_max, c=c, I=I).to('{units['stress']}')"]
    if beam._E is not None and beam._I is not None:
        d_scale = float(Quantity(1.0, units["deflection"]).to("m").magnitude)
        conditions = "no deflection at each support" + (", and no slope at a built-in end" if fixed else "")
        rows = [[f"{a/x_scale:.4g} to {b/x_scale:.4g}", f"${_polynomial(model.in_x((a, b, p), 2), x_scale, d_scale, model.L)}$"]
                for a, b, p in model.stretches]
        lines += ['"**Deflection.** The curvature of the beam is the bending moment over its flexural rigidity, E I:"',
                  "#= kj.formulas.elastic_curve_equation",
                  f'"Integrating the moment twice gives the deflection, with two constants that the supports fix: {conditions}. '
                  'Between one load or support and the next, the deflection, positive upward, is"',
                  _table([f"x ({unit_text['x']})", f"v ({_tools.said(Quantity(1.0, units['deflection'])).split(' ', 1)[-1]})"], rows),
                  _tools.results([("largest deflection", beam.deflection_max), ("where", beam.x_deflection_max)])]
    return Steps("\n".join(lines), given)
