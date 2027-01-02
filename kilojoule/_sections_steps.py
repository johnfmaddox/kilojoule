"""The steps of a section's properties: the table a textbook sets up, part
by part, as the lines of a ``%%kilojoule`` cell with the formula
library's formulas
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import _tools
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .sections import Section


def _part(piece, k, units, given):
    """The lines that give part k's area and its own second moment of
    area, and the height of its centroid; its dimensions go in `given`"""

    def length(value):
        return Quantity(float(value), "m").to(units)

    x_min, x_max, y_min, y_max = piece.bounds()
    if piece.kind in ("circle", "half"):
        given["pi"] = math.pi                     # a cell has it from kilojoule.symbols; the steps' own names don't
    if piece.kind == "circle":
        given[f"d_{k}"] = length(2*piece.r)
        return ([f"A_{k} = pi*d_{k}**2/4", f"I_x{k} = kj.formulas.second_moment_of_area(shape='circle', d=d_{k}).to('{units}^4')"],
                piece.center[1], "a circle")
    if piece.kind == "half":
        given[f"r_{k}"] = length(piece.r)
        return ([f"A_{k} = pi*r_{k}**2/2", f"I_x{k} = kj.formulas.second_moment_of_area(shape='semicircle', r=r_{k}).to('{units}^4')"],
                piece.center[1] + 4*piece.r/(3*math.pi), "a half circle")
    points = piece.points
    xs, ys = np.unique(np.round(points[:, 0], 12)), np.unique(np.round(points[:, 1], 12))
    if len(points) == 4 and len(xs) == 2 and len(ys) == 2:
        given[f"b_{k}"], given[f"h_{k}"] = length(x_max - x_min), length(y_max - y_min)
        return ([f"A_{k} = b_{k}*h_{k}", f"I_x{k} = kj.formulas.second_moment_of_area(shape='rectangle', b=b_{k}, h=h_{k}).to('{units}^4')"],
                (y_min + y_max)/2, "a rectangle")
    if len(points) == 3 and len(ys) == 2:
        base = [p for p in points if abs(p[1] - points[:, 1].min()) < 1e-12 or abs(p[1] - points[:, 1].max()) < 1e-12]
        level = ys[0] if sum(abs(p[1] - ys[0]) < 1e-12 for p in points) == 2 else ys[1]
        ends = [p[0] for p in points if abs(p[1] - level) < 1e-12]
        given[f"b_{k}"], given[f"h_{k}"] = length(abs(ends[1] - ends[0])), length(y_max - y_min)
        centroid = points[:, 1].mean()
        del base
        return ([f"A_{k} = b_{k}*h_{k}/2", f"I_x{k} = kj.formulas.second_moment_of_area(shape='triangle', b=b_{k}, h=h_{k}).to('{units}^4')"],
                centroid, "a triangle")
    area, first, _sy, second, *_ = piece.moments()
    area, first, second = abs(area), abs(first), abs(second)
    given[f"A_{k}"] = Quantity(area, "m^2").to(f"{units}^2")
    given[f"I_x{k}"] = Quantity(second - first**2/area, "m^4").to(f"{units}^4")
    return ([_tools.results([(f"A_{k}, from its corners", given[f"A_{k}"]), (f"I_x{k}, about its own centroid", given[f"I_x{k}"])])],
            first/area, "a polygon")


def section_steps(section: Section) -> Steps:
    """The steps of a section's area, centroid and second moment of area
    about its horizontal centroidal axis

    :param section: the section
    :returns: the steps
    """
    from .display._steps import Steps

    units = section._units
    pieces = section._layout(section._numbers(section._given))
    bottom = min(piece.bounds()[2] for piece in pieces if piece.sign > 0)
    given, lines = {}, []
    kinds, signs = [], []
    single = len(pieces) == 1
    if single:
        part, height, kind = _part(pieces[0], 1, units, given)
        part = [line.replace("A_1", "A").replace("I_x1", "I_x").replace("_1", "") for line in part]
        given = {name[:-2] if name.endswith("_1") else name: value for name, value in given.items()}
        lines += [f'"**A section.** It is {kind}, whose second moment of area about the axis through its centroid is '
                  'one of the library\'s:"'] + part
    else:
        lines.append('"**A section in parts.** The section is cut into simple parts. Each has its own area, the height '
                     'of its own centroid above the bottom of the section, and its own second moment of area about the '
                     'axis through that centroid:"')
        for k, piece in enumerate(pieces, 1):
            part, height, kind = _part(piece, k, units, given)
            given[f"y_{k}"] = Quantity(float(height - bottom), "m").to(units)
            kinds.append(kind)
            signs.append(piece.sign)
            hole = ", taken away" if piece.sign < 0 else ""
            lines += [f'"Part {k}, {kind}{hole}, with its centroid at the height y_{k}:"'] + part

        def total(term):
            text = ""
            for k, sign in enumerate(signs, 1):
                text += (" - " if sign < 0 else " + " if text else "") + term.format(k=k)
            return text

        lines += ['"The area is the sum of the parts\', and the centroid is at the height where their first moments '
                  'balance:"',
                  f"A = {total('A_{k}')}", f"ybar = ({total('A_{k}*y_{k}')})/A",
                  '"Each part\'s second moment of area is moved from its own centroid to the section\'s by the parallel '
                  'axis theorem, and they add:"',
                  "I_x = (" + total("kj.formulas.parallel_axis_theorem(I_c=I_x{k}, A=A_{k}, d=y_{k} - ybar)") + f").to('{units}^4')"]
    given["c"] = section.c
    lines += ['"The fiber farthest from the centroidal axis is at the distance c, which gives the section modulus, and '
              'the area gives the radius of gyration:"', _tools.results([("c", section.c)]),
              f"S_x = kj.formulas.section_modulus(I=I_x, c=c).to('{units}^3')",
              f"r_x = kj.formulas.radius_of_gyration(I=I_x, A=A).to('{units}')"]
    return Steps("\n".join(lines), given)
