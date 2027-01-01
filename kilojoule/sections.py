"""Properties of a beam's or a column's section: ``kj.sections``

A section is a shape, or shapes added and taken away::

    tee = kj.sections.tee(b=Quantity(150, "mm"), h=Quantity(200, "mm"), t_w=Quantity(12, "mm"), t_f=Quantity(20, "mm"))
    tee.A, tee.centroid, tee.I_x, tee.S_x, tee.r_y, tee.Z_x
    tee.Q(Quantity(0, "mm"))              # the first moment of the area above the neutral axis
    tee.plot()

    plate = kj.sections.rectangle(Quantity(120, "mm"), Quantity(20, "mm"))
    built = kj.sections.I(...) + plate.at(y=Quantity(110, "mm"))          # a cover plate on a beam
    drilled = plate - kj.sections.circle(Quantity(10, "mm"))              # a hole through it

The shapes are :func:`rectangle`, :func:`circle`, :func:`tube`,
:func:`triangle`, :func:`semicircle`, :func:`polygon`, and the rolled and
built-up ones: :func:`I`, :func:`channel`, :func:`tee`, :func:`angle` and
:func:`box`. Each starts with its centroid at the origin, x across and y
up; ``.at(x=, y=)`` puts its centroid elsewhere before it is added to
another.

The second moments of area are about the axes through the whole
section's centroid. Every relation used is a formula of
:mod:`kilojoule.formulas` too; in a ``%%kilojoule`` cell a line that ends
in a section shows the steps of the table textbooks use, part by part;
and a dimension given with an uncertainty is followed into every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _mechanics, _tools
from .references import _sources
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps

__all__ = ["Section", "I", "angle", "box", "channel", "circle", "polygon", "rectangle", "semicircle", "tee", "triangle", "tube"]

# ---------------------------------------------------------------- geometry
# A section's numbers are worked out from simple pieces, each a polygon or
# a circle (whole, or its upper half) with a sign: +1 for material, -1 for
# a hole.


def _polygon_moments(points: np.ndarray) -> tuple:
    """Area, first moments and second moments about the origin of a polygon
    whose corners go counterclockwise: ``(A, Sx, Sy, Ixx, Iyy, Ixy)`` with
    Sx the integral of y and Ixx that of y squared"""
    x, y = points[:, 0], points[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x*y1 - x1*y
    area = cross.sum()/2
    return (area, ((y + y1)*cross).sum()/6, ((x + x1)*cross).sum()/6, ((y**2 + y*y1 + y1**2)*cross).sum()/12,
            ((x**2 + x*x1 + x1**2)*cross).sum()/12, ((x*y1 + 2*x*y + 2*x1*y1 + x1*y)*cross).sum()/24)


def _clip_above(points: np.ndarray, level: float) -> np.ndarray:
    """The part of a polygon at or above the height `level`"""
    out = []
    for p, q in zip(points, np.roll(points, -1, axis=0)):
        inside_p, inside_q = p[1] >= level, q[1] >= level
        if inside_p:
            out.append(p)
        if inside_p != inside_q:
            t = (level - p[1])/(q[1] - p[1])
            out.append(p + t*(q - p))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


class _Piece:
    """One simple piece of a section, in the section's coordinates"""

    def __init__(self, kind: str, sign: int, points: Any = None, center: tuple = (0.0, 0.0), r: float = 0.0) -> None:
        self.kind, self.sign, self.center, self.r = kind, sign, center, r
        self.points = None if points is None else np.asarray(points, float)
        if self.points is not None and _polygon_moments(self.points)[0] < 0:
            self.points = self.points[::-1]

    def moved(self, dx: float, dy: float, sign: int = 1) -> _Piece:
        return _Piece(self.kind, self.sign*sign, None if self.points is None else self.points + (dx, dy),
                      (self.center[0] + dx, self.center[1] + dy), self.r)

    def moments(self) -> tuple:
        """``(A, Sx, Sy, Ixx, Iyy, Ixy)`` about the origin, with the sign"""
        if self.kind == "polygon":
            return tuple(self.sign*value for value in _polygon_moments(self.points))
        cx, cy, r = *self.center, self.r
        if self.kind == "circle":
            area, ybar, own_x, own_y = math.pi*r**2, cy, math.pi*r**4/4, math.pi*r**4/4
        else:                                                  # the upper half of a circle
            area, ybar = math.pi*r**2/2, cy + 4*r/(3*math.pi)
            own_x, own_y = (math.pi/8 - 8/(9*math.pi))*r**4, math.pi*r**4/8
        return tuple(self.sign*value for value in (area, area*ybar, area*cx, own_x + area*ybar**2, own_y + area*cx**2,
                                                   area*cx*ybar))

    def bounds(self) -> tuple:
        """``(x_min, x_max, y_min, y_max)``"""
        if self.kind == "polygon":
            return (self.points[:, 0].min(), self.points[:, 0].max(), self.points[:, 1].min(), self.points[:, 1].max())
        cx, cy, r = *self.center, self.r
        return (cx - r, cx + r, cy - r if self.kind == "circle" else cy, cy + r)

    def above(self, level: float) -> tuple:
        """The area at or above the height `level` and its first moment
        about the x axis, ``(A, Sx)``, with the sign"""
        if self.kind == "polygon":
            clipped = _clip_above(self.points, level)
            if not len(clipped):
                return 0.0, 0.0
            area, first, *_ = _polygon_moments(clipped)
            return self.sign*area, self.sign*first
        cy, r = self.center[1], self.r
        low = level - cy if self.kind == "circle" else max(level - cy, 0.0)
        if low >= r:
            return 0.0, 0.0
        low = max(low, -r)
        area = r**2*math.acos(low/r) - low*math.sqrt(r**2 - low**2)
        first = 2/3*(r**2 - low**2)**1.5 + area*cy                 # about the x axis: the segment's own, moved
        return self.sign*area, self.sign*first

    def width(self, level: float) -> float:
        """The width of the piece at the height `level`, with the sign"""
        if self.kind == "polygon":
            crossings = []
            for p, q in zip(self.points, np.roll(self.points, -1, axis=0)):
                if (p[1] > level) != (q[1] > level):
                    crossings.append(p[0] + (level - p[1])/(q[1] - p[1])*(q[0] - p[0]))
            crossings.sort()
            return self.sign*sum(b - a for a, b in zip(crossings[::2], crossings[1::2]))
        cy, r = self.center[1], self.r
        low = level - cy
        if abs(low) >= r or (self.kind == "half" and low < 0):
            return 0.0
        return self.sign*2*math.sqrt(r**2 - low**2)

    def outline(self, count: int = 90) -> np.ndarray:
        if self.kind == "polygon":
            return self.points
        t = np.linspace(0, 2*math.pi if self.kind == "circle" else math.pi, count)
        return np.column_stack([self.center[0] + self.r*np.cos(t), self.center[1] + self.r*np.sin(t)])


def _rect(x0: float, y0: float, w: float, h: float) -> _Piece:
    return _Piece("polygon", 1, [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)])


def _centered(pieces: list) -> list:
    """The pieces, moved so that their centroid together is at the origin"""
    area, first_x, first_y = (sum(piece.moments()[k] for piece in pieces) for k in (0, 1, 2))
    return [piece.moved(-first_y/area, -first_x/area) for piece in pieces]


def _pieces(kind: str, d: dict) -> list:
    """The simple pieces of a shape with its centroid at the origin, from
    its dimensions as numbers"""
    if kind == "rectangle":
        return [_rect(-d["b"]/2, -d["h"]/2, d["b"], d["h"])]
    if kind == "circle":
        return [_Piece("circle", 1, r=d["d"]/2)]
    if kind == "tube":
        return [_Piece("circle", 1, r=d["d_o"]/2), _Piece("circle", -1, r=d["d_i"]/2)]
    if kind == "triangle":
        return [_Piece("polygon", 1, [(-d["b"]/2, -d["h"]/3), (d["b"]/2, -d["h"]/3), (d["apex"] - d["b"]/2, 2*d["h"]/3)])]
    if kind == "semicircle":
        return [_Piece("half", 1, center=(0.0, -4*d["r"]/(3*math.pi)), r=d["r"])]
    if kind == "polygon":
        return _centered([_Piece("polygon", 1, d["points"])])
    b, h = d["b"], d["h"]
    if kind == "box":
        t = d["t"]
        return [_rect(-b/2, -h/2, b, h), _rect(-b/2 + t, -h/2 + t, b - 2*t, h - 2*t).moved(0, 0, -1)]
    if kind == "angle":
        t = d["t"]
        return _centered([_rect(0, 0, b, t), _rect(0, t, t, h - t)])
    t_w, t_f = d["t_w"], d["t_f"]
    if kind == "I":
        return [_rect(-b/2, -h/2, b, t_f), _rect(-t_w/2, -h/2 + t_f, t_w, h - 2*t_f), _rect(-b/2, h/2 - t_f, b, t_f)]
    if kind == "channel":
        return _centered([_rect(0, 0, b, t_f), _rect(0, t_f, t_w, h - 2*t_f), _rect(0, h - t_f, b, t_f)])
    if kind == "tee":
        return _centered([_rect(-t_w/2, 0, t_w, h - t_f), _rect(-b/2, h - t_f, b, t_f)])
    raise ValueError(kind)


_LENGTHS = {"b": "the width", "h": "the height", "d": "the diameter", "d_o": "the outer diameter", "d_i": "the inner diameter",
            "r": "the radius", "t": "the wall's thickness", "t_w": "the web's thickness", "t_f": "the flange's thickness",
            "apex": "the apex's distance along the base"}


class Section(_mechanics.Tool):
    """A section: one shape, or shapes added and taken away::

        section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
        section.A, section.I_x, section.S_x      # 3080 mm², 2.0983×10⁷ mm⁴ and 2.0983×10⁵ mm³
        plate = kj.sections.rectangle(Quantity(100, "mm"), Quantity(12, "mm"))
        covered = section + plate.at(y=Quantity(106, "mm"))      # a cover plate welded on top
        drilled = covered - kj.sections.circle(Quantity(18, "mm")).at(y=Quantity(-60, "mm"))      # a hole through the web
        covered.I_x, drilled.I_x                 # 3.07×10⁷ mm⁴ and 2.8517×10⁷ mm⁴

    Sections come from the shape functions of this module,
    ``kj.sections.rectangle(...)`` and the others, and from adding and
    subtracting them.

    Its second moments of area and section moduli are about the axes
    through its own centroid, x across and y up.

    :param parts: the shapes it is made of: for each, its name, its
        dimensions, where its centroid is across and up, and 1, or -1 for
        a hole
    :param units: the units of length its results are given in
    """

    def __init__(self, parts: list, units: str) -> None:
        #: each part: the shape's name, its dimensions, where its centroid is, and +1 or -1 for a hole
        self._parts = list(parts)
        self._units = units
        self._given = {f"{k}.{name}": value for k, (kind, dims, x, y, sign) in enumerate(self._parts)
                       for name, value in {**{n: v for n, v in dims.items() if n != "points"}, "x": x, "y": y}.items()}
        self._solution = _tools.propagated(self._solve, self._given, what="the section")
        kinds = {kind for kind, *_ in self._parts}
        names = ["solids.second_moment_of_area"] if kinds - {"polygon"} else []
        if len(self._layout(self._numbers(self._given))) > 1:
            names.append("solids.parallel_axis_theorem")
        self._note(*names, "solids.section_modulus", "solids.radius_of_gyration")

    # ------------------------------------------------------------ building

    def at(self, x: Any = None, y: Any = None) -> Section:
        """This section with its centroid moved to another place, for
        adding it to others::

            web = kj.sections.rectangle(Quantity(20, "mm"), Quantity(120, "mm"))
            flange = kj.sections.rectangle(Quantity(100, "mm"), Quantity(20, "mm"))
            tee = web + flange.at(y=Quantity(70, "mm"))      # the flange on top of the web: its centroid 60 mm + 10 mm up
            tee.centroid      # (0 mm, 31.818 mm), from the middle of the web
            tee.I_x           # 8.2921×10⁶ mm⁴, about the axis through that centroid

        :param x: where its centroid goes across (default: where it is)
        :param y: where its centroid goes up (default: where it is)
        :returns: the section there
        """
        cx, cy = self.centroid
        dx = Quantity(0.0, self._units) if x is None else _mechanics.given(x, "m", "the position across") - cx
        dy = Quantity(0.0, self._units) if y is None else _mechanics.given(y, "m", "the position up") - cy
        return Section([(kind, dims, px + dx, py + dy, sign) for kind, dims, px, py, sign in self._parts], self._units)

    def __add__(self, other: Section) -> Section:
        if not isinstance(other, Section):
            return NotImplemented
        return Section(self._parts + other._parts, self._units)

    def __sub__(self, other: Section) -> Section:
        if not isinstance(other, Section):
            return NotImplemented
        return Section(self._parts + [(kind, dims, x, y, -sign) for kind, dims, x, y, sign in other._parts], self._units)

    # ------------------------------------------------------------- solving

    @staticmethod
    def _numbers(given: dict) -> dict:
        """The given lengths as numbers in meters, by part"""
        numbers = {}
        for key, value in given.items():
            part, name = key.split(".")
            numbers.setdefault(int(part), {})[name] = _mechanics.number(value, "m")
        return numbers

    def _layout(self, numbers: dict) -> list:
        """The simple pieces of the whole section, in meters"""
        pieces = []
        for k, (kind, dims, _x, _y, sign) in enumerate(self._parts):
            d = dict(numbers[k])
            if "points" in dims:
                d["points"] = dims["points"]
            pieces += [piece.moved(d["x"], d["y"], sign) for piece in _pieces(kind, d)]
        return pieces

    def _properties(self, numbers: dict) -> dict:
        pieces = self._layout(numbers)
        area, first_x, first_y, second_x, second_y, product = (sum(piece.moments()[k] for piece in pieces) for k in range(6))
        if not area > 0:
            raise ValueError("the holes take away all of the section: its area isn't positive")
        xbar, ybar = first_y/area, first_x/area
        I_x, I_y, I_xy = second_x - area*ybar**2, second_y - area*xbar**2, product - area*xbar*ybar
        I_xy = _mechanics.settled(I_xy, I_x + I_y + area*(xbar**2 + ybar**2))
        mean, radius = (I_x + I_y)/2, math.hypot((I_x - I_y)/2, I_xy)
        solid = [piece for piece in pieces if piece.sign > 0]
        x_min, x_max = min(p.bounds()[0] for p in solid), max(p.bounds()[1] for p in solid)
        y_min, y_max = min(p.bounds()[2] for p in solid), max(p.bounds()[3] for p in solid)
        low, high = y_min, y_max                                   # the axis with half the area on each side
        for _ in range(80):
            middle = (low + high)/2
            if sum(piece.above(middle)[0] for piece in pieces) > area/2:
                low = middle
            else:
                high = middle
        equal = (low + high)/2
        above_area, above_first = (sum(piece.above(equal)[k] for piece in pieces) for k in (0, 1))
        Z_x = 2*(above_first - above_area*equal) - area*(ybar - equal)
        across, up = max(abs(x_min), abs(x_max)), max(abs(y_min), abs(y_max))
        return {"A": area, "xbar": _mechanics.settled(xbar, across), "ybar": _mechanics.settled(ybar, up), "I_x": I_x, "I_y": I_y, "I_xy": I_xy, "J": I_x + I_y,
                "I_1": mean + radius, "I_2": mean - radius,
                "theta_p": 0.5*math.degrees(math.atan2(0.0 - I_xy, (I_x - I_y)/2)) if radius > 1e-12*mean else 0.0,
                "c_top": y_max - ybar, "c_bottom": ybar - y_min, "c_left": xbar - x_min, "c_right": x_max - xbar,
                "width": x_max - x_min, "height": y_max - y_min, "y_bottom": y_min, "x_left": x_min, "y_equal": equal,
                "Z_x": Z_x}

    _POWERS = {"A": 2, "I_x": 4, "I_y": 4, "I_xy": 4, "J": 4, "I_1": 4, "I_2": 4, "Z_x": 3}

    def _solve(self, given: dict) -> dict:
        found = self._properties(self._numbers(given))
        out = {}
        for name, value in found.items():
            if name == "theta_p":
                out[name] = _mechanics.result(value, "deg")
            else:
                power = self._POWERS.get(name, 1)
                out[name] = _mechanics.result(value, f"m^{power}", f"{self._units}^{power}" if power > 1 else self._units)
        return out

    def _derived(self, name: str, function: Any) -> Any:
        return _tools.propagated(lambda solution: function(solution), self._solution, what=name)

    # ------------------------------------------------------------- results

    A = property(lambda self: self._solution["A"], doc="The area")
    I_x = property(lambda self: self._solution["I_x"],
                   doc="The second moment of area about the horizontal axis through the centroid")
    I_y = property(lambda self: self._solution["I_y"],
                   doc="The second moment of area about the vertical axis through the centroid")
    I_xy = property(lambda self: self._solution["I_xy"], doc="The product of inertia about the axes through the centroid")
    J = property(lambda self: self._solution["J"],
                 doc="The polar second moment of area about the centroid, I_x + I_y. It is the torsion constant of a "
                     "round section only")
    I_1 = property(lambda self: self._solution["I_1"], doc="The larger principal second moment of area")
    I_2 = property(lambda self: self._solution["I_2"], doc="The smaller principal second moment of area")
    theta_p = property(lambda self: self._solution["theta_p"],
                       doc="The angle from the x axis, counterclockwise, to the principal axis of the larger second "
                           "moment of area")
    c_top = property(lambda self: self._solution["c_top"], doc="The distance from the centroid to the top fiber")
    c_bottom = property(lambda self: self._solution["c_bottom"], doc="The distance from the centroid to the bottom fiber")
    c_left = property(lambda self: self._solution["c_left"], doc="The distance from the centroid to the leftmost fiber")
    c_right = property(lambda self: self._solution["c_right"], doc="The distance from the centroid to the rightmost fiber")
    width = property(lambda self: self._solution["width"], doc="The section's whole width")
    height = property(lambda self: self._solution["height"], doc="The section's whole height")
    Z_x = property(lambda self: self._solution["Z_x"],
                   doc="The plastic section modulus for bending about the horizontal axis that halves the area")

    @property
    def centroid(self) -> tuple:
        """Where the centroid is, ``(x, y)``, in the coordinates the parts
        were placed in"""
        return self._solution["xbar"], self._solution["ybar"]

    @property
    def c(self) -> Any:
        """The distance from the centroid to the farther of the top and
        bottom fibers"""
        return self._derived("c", lambda s: max(s["c_top"], s["c_bottom"], key=lambda v: _tools.number(v, "m")))

    @property
    def S_top(self) -> Any:
        """The elastic section modulus for the top fiber, I_x/c_top"""
        return self._derived("S_top", lambda s: s["I_x"]/s["c_top"])

    @property
    def S_bottom(self) -> Any:
        """The elastic section modulus for the bottom fiber, I_x/c_bottom"""
        return self._derived("S_bottom", lambda s: s["I_x"]/s["c_bottom"])

    @property
    def S_x(self) -> Any:
        """The elastic section modulus for bending about the horizontal
        axis: the smaller of the top's and the bottom's, which sets the
        largest stress"""
        return self._derived("S_x", lambda s: s["I_x"]/max(s["c_top"], s["c_bottom"], key=lambda v: _tools.number(v, "m")))

    @property
    def S_y(self) -> Any:
        """The elastic section modulus for bending about the vertical axis"""
        return self._derived("S_y", lambda s: s["I_y"]/max(s["c_left"], s["c_right"], key=lambda v: _tools.number(v, "m")))

    @property
    def r_x(self) -> Any:
        """The radius of gyration about the horizontal axis"""
        return self._derived("r_x", lambda s: (s["I_x"]/s["A"])**0.5)

    @property
    def r_y(self) -> Any:
        """The radius of gyration about the vertical axis"""
        return self._derived("r_y", lambda s: (s["I_y"]/s["A"])**0.5)

    @property
    def r_min(self) -> Any:
        """The least radius of gyration, about the principal axis of the
        smaller second moment of area: the one a column buckles about"""
        return self._derived("r_min", lambda s: (s["I_2"]/s["A"])**0.5)

    @property
    def shape_factor(self) -> Any:
        """The plastic over the elastic section modulus: how much more
        moment the section carries fully yielded than at first yield"""
        return (self.Z_x/self.S_x).to("")

    def _level(self, y: Any, what: str) -> Any:
        y = _mechanics.given(y, "m", what)

        def check(solution, level):
            value = _mechanics.number(level, "m")
            if not -_mechanics.number(solution["c_bottom"], "m")*(1 + 1e-9) <= value <= _mechanics.number(solution["c_top"], "m")*(1 + 1e-9):
                raise ValueError(f"{what} is outside the section, which reaches from {_tools.said(-solution['c_bottom'])} "
                                 f"to {_tools.said(solution['c_top'])} from its centroid")
            return level

        with_check = check(self._solution, y)
        return with_check

    def Q(self, y: Any) -> Any:
        """The first moment, about the horizontal axis through the
        centroid, of the area beyond a cut: what the shear formula takes::

            section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
            y = Quantity(0, "mm")       # a cut at the neutral axis
            section.Q(y)                # 1.193×10⁵ mm³, the most it gets
            V = Quantity(40, "kN")      # the shear force on the section
            (V*section.Q(y)/(section.I_x*section.width_at(y))).to("MPa")      # 37.904 MPa, the shear stress at the cut
            section.Q(Quantity(90, "mm"))      # 95000 mm³ where the web meets the top flange: the flange's alone

        :param y: the height of the cut, from the centroid, positive up
        :returns: the first moment of the area above the cut, which is
            that of the area below it too, with the sign changed
        """
        y = self._level(y, "the height of the cut")

        def first(given, level):
            numbers = self._numbers(given)
            ybar = self._properties(numbers)["ybar"]
            cut = ybar + _mechanics.number(level, "m")
            area, moment = (sum(piece.above(cut)[k] for piece in self._layout(numbers)) for k in (0, 1))
            return Quantity(moment - area*ybar, "m^3").to(f"{self._units}^3")

        _tools.used("solids.first_moment_of_area")
        return _tools.propagated(first, self._given, y, what="the first moment of area")

    def width_at(self, y: Any) -> Any:
        """The width of the section's material at a height, the t of the
        shear formula::

            section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
            section.width_at(Quantity(0, "mm"))       # 6 mm, the web's thickness
            section.width_at(Quantity(95, "mm"))      # 100 mm, across the top flange

        :param y: the height, from the centroid, positive up
        :returns: the width there, with any hollow left out
        """
        y = self._level(y, "the height")

        def wide(given, level):
            numbers = self._numbers(given)
            cut = self._properties(numbers)["ybar"] + _mechanics.number(level, "m")
            return Quantity(sum(piece.width(cut) for piece in self._layout(numbers)), "m").to(self._units)

        return _tools.propagated(wide, self._given, y, what="the width")

    def about(self, y: Any) -> Any:
        """The second moment of area about a horizontal axis other than
        the centroid's, by the parallel axis theorem::

            section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
            section.I_x                             # 2.0983×10⁷ mm⁴, about the axis through the centroid
            section.about(Quantity(-100, "mm"))     # 5.1783×10⁷ mm⁴ about its bottom edge: 3080 mm² times (100 mm)² more

        :param y: the axis's height, from the centroid
        :returns: the second moment of area about it
        """
        y = _mechanics.given(y, "m", "the axis's height")
        _tools.used("solids.parallel_axis_theorem")
        return _tools.propagated(lambda s, d: (s["I_x"] + s["A"]*d**2).to(f"{self._units}^4"), self._solution, y,
                                 what="the second moment of area")

    # ------------------------------------------------------------- showing

    def plot(self, ax: Any = None) -> Any:
        """Draw the section with its centroid and the axes through it::

            section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
            section.plot()      # the I, its centroid C at mid-height, the two axes through it, and the 100 mm from
                                # there to the top and to the bottom fiber

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the axes
        """
        from . import _sections_plot

        _sources.record_software("Matplotlib", "plots")
        return _sections_plot.section(self, ax)

    def steps(self) -> Steps:
        """How the centroid and the second moment of area about the
        horizontal axis are reached, part by part, as the lines of a
        ``%%kilojoule`` cell::

            section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
            print(section.steps().source)     # the lines themselves, to copy
            section.steps()                   # at the end of a cell: the area and the own second moment of area of the
                                              # flanges and the web, then the centroid and I_x, 2.0983×10⁷ mm⁴

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from . import _sections_steps

        return _sections_steps.section_steps(self)

    def _rows(self) -> list:
        return [("area", _tools.shown(self.A)), ("centroid, from the origin", f"({_tools.shown(self.centroid[0])}, {_tools.shown(self.centroid[1])})"),
                ("I_x", _tools.shown(self.I_x)), ("I_y", _tools.shown(self.I_y)), ("S_x", _tools.shown(self.S_x)),
                ("Z_x", _tools.shown(self.Z_x)), ("r_x", _tools.shown(self.r_x)), ("r_y", _tools.shown(self.r_y))]

    def __repr__(self) -> str:
        names = [("" if sign > 0 else "- ") + kind for kind, _dims, _x, _y, sign in self._parts]
        return "Section(" + " + ".join(names).replace("+ - ", "- ") + f": A = {_tools.said(self.A)}, I_x = {_tools.said(self.I_x)})"


# ------------------------------------------------------------------ shapes


def _shape(kind: str, **dims: Any) -> Section:
    lengths = {name: _mechanics.given(value, "m", _LENGTHS[name]) for name, value in dims.items()}
    units = str(next(iter(lengths.values())).units)
    for name, value in lengths.items():
        if name != "apex" and not _mechanics.number(value, "m") > 0:
            raise ValueError(f"{_LENGTHS[name]} must be positive")
    zero = Quantity(0.0, units)
    return Section([(kind, lengths, zero, zero, 1)], units)


def _thinner(thin: Any, thick: Any, what: str) -> None:
    if not _mechanics.number(thin, "m") < _mechanics.number(thick, "m"):
        raise ValueError(what)


def rectangle(b: Any, h: Any) -> Section:
    """A solid rectangle::

        section = kj.sections.rectangle(Quantity(60, "mm"), Quantity(120, "mm"))      # 60 mm wide and 120 mm high
        section.A      # 7200 mm²
        section.I_x    # 8.64×10⁶ mm⁴, b h³/12
        section.S_x    # 1.44×10⁵ mm³, b h²/6

    :param b: its width, across
    :param h: its height
    :returns: the section
    """
    return _shape("rectangle", b=b, h=h)


def circle(d: Any) -> Section:
    """A solid circle::

        shaft = kj.sections.circle(Quantity(40, "mm"))
        shaft.A      # 1256.6 mm²
        shaft.J      # 2.5133×10⁵ mm⁴, π d⁴/32: what the twisting of a round shaft takes
        shaft.I_x    # 1.2566×10⁵ mm⁴, half of that, for its bending

    :param d: its diameter
    :returns: the section
    """
    return _shape("circle", d=d)


def tube(d_o: Any, d_i: Any = None, *, t: Any = None) -> Section:
    """A round tube::

        shaft = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))      # 60 mm outside and 50 mm inside
        shaft.A      # 863.94 mm²
        shaft.J      # 6.5875×10⁵ mm⁴
        same = kj.sections.tube(Quantity(60, "mm"), t=Quantity(5, "mm"))      # the same tube, from its wall's thickness
        same.J       # 6.5875×10⁵ mm⁴

    :param d_o: its outer diameter
    :param d_i: its inner diameter
    :param t: in place of the inner diameter, the wall's thickness
    :returns: the section
    """
    if (d_i is None) == (t is None):
        raise TypeError("give the inner diameter, d_i=, or the wall's thickness, t=")
    if d_i is None:
        d_i = _mechanics.given(d_o, "m", "the outer diameter") - 2*_mechanics.given(t, "m", "the wall's thickness")
    _thinner(_mechanics.given(d_i, "m", "the inner diameter"), _mechanics.given(d_o, "m", "the outer diameter"),
             "the inner diameter must be smaller than the outer one")
    return _shape("tube", d_o=d_o, d_i=d_i)


def triangle(b: Any, h: Any, apex: Any = None) -> Section:
    """A triangle with its base across::

        section = kj.sections.triangle(Quantity(90, "mm"), Quantity(120, "mm"))      # a base of 90 mm, 120 mm high
        section.c_bottom    # 40 mm: the centroid is a third of the height above the base
        section.I_x         # 4.32×10⁶ mm⁴, b h³/36
        right = kj.sections.triangle(Quantity(90, "mm"), Quantity(120, "mm"), apex=Quantity(0, "mm"))
        right.c_left        # 30 mm: with its top corner over the base's left end, a right triangle

    :param b: its base
    :param h: its height
    :param apex: how far along the base its top corner is, from the left
        end (default: half way, an isosceles triangle)
    :returns: the section
    """
    return _shape("triangle", b=b, h=h, apex=b/2 if apex is None else apex)


def semicircle(r: Any) -> Section:
    """A half circle with its straight edge down::

        section = kj.sections.semicircle(Quantity(50, "mm"))
        section.A           # 3927 mm²
        section.c_bottom    # 21.221 mm: the centroid's height above the straight edge, 4 r/(3 π)
        section.I_x         # 6.8598×10⁵ mm⁴, about the horizontal axis through the centroid

    :param r: its radius
    :returns: the section
    """
    return _shape("semicircle", r=r)


def polygon(points: Any) -> Section:
    """A section with straight sides, from its corners in order::

        corners = [(0, 0), (120, 0), (90, 60), (30, 60)]      # a trapezoid, in mm
        section = kj.sections.polygon([(Quantity(x, "mm"), Quantity(y, "mm")) for x, y in corners])
        section.A              # 5400 mm²
        section.centroid[1]    # 26.667 mm above the corner at (0, 0)
        section.I_x            # 1.56×10⁶ mm⁴

    :param points: the corners as ``(x, y)`` pairs of lengths, going
        round the section either way
    :returns: the section
    """
    corners = [(_mechanics.given(x, "m", "a corner's x"), _mechanics.given(y, "m", "a corner's y")) for x, y in points]
    if len(corners) < 3:
        raise ValueError("a polygon has three corners or more")
    units = str(corners[0][0].units)
    numbers = np.array([(_mechanics.number(x, "m"), _mechanics.number(y, "m")) for x, y in corners])
    area, first_x, first_y, *_ = _polygon_moments(numbers if _polygon_moments(numbers)[0] > 0 else numbers[::-1])
    return Section([("polygon", {"points": numbers}, Quantity(first_y/area, "m").to(units), Quantity(first_x/area, "m").to(units), 1)], units)


def I(b: Any, h: Any, t_w: Any, t_f: Any) -> Section:  # noqa: E743
    """An I-section with equal flanges, its web upright::

        section = kj.sections.I(b=Quantity(100, "mm"), h=Quantity(200, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
        section.A      # 3080 mm²
        section.I_x    # 2.0983×10⁷ mm⁴, about the strong axis
        section.I_y    # 1.6699×10⁶ mm⁴, about the weak one
        section.S_x    # 2.0983×10⁵ mm³

    :param b: the flanges' width
    :param h: the whole height
    :param t_w: the web's thickness
    :param t_f: each flange's thickness
    :returns: the section
    """
    section = _shape("I", b=b, h=h, t_w=t_w, t_f=t_f)
    _thinner(t_w, b, "the web must be thinner than the flanges are wide")
    _thinner(2*t_f, h, "the two flanges must be thinner together than the section is high")
    return section


def channel(b: Any, h: Any, t_w: Any, t_f: Any) -> Section:
    """A channel, its web upright at the left and its flanges to the right::

        section = kj.sections.channel(b=Quantity(75, "mm"), h=Quantity(150, "mm"), t_w=Quantity(6, "mm"), t_f=Quantity(10, "mm"))
        section.A         # 2280 mm²
        section.c_left    # 25.697 mm: the centroid, from the back of the web
        section.I_x       # 8.461×10⁶ mm⁴
        section.I_y       # 1.3163×10⁶ mm⁴

    :param b: the flanges' width, the web's thickness included
    :param h: the whole height
    :param t_w: the web's thickness
    :param t_f: each flange's thickness
    :returns: the section
    """
    section = _shape("channel", b=b, h=h, t_w=t_w, t_f=t_f)
    _thinner(t_w, b, "the web must be thinner than the flanges are wide")
    _thinner(2*t_f, h, "the two flanges must be thinner together than the section is high")
    return section


def tee(b: Any, h: Any, t_w: Any, t_f: Any) -> Section:
    """A tee, its flange on top::

        tee = kj.sections.tee(b=Quantity(150, "mm"), h=Quantity(200, "mm"), t_w=Quantity(12, "mm"), t_f=Quantity(20, "mm"))
        tee.A           # 5160 mm²
        tee.c_bottom    # 148.14 mm: the centroid's height above the foot of the stem
        tee.I_x         # 1.849×10⁷ mm⁴
        tee.S_x         # 1.2482×10⁵ mm³: I_x over those 148.14 mm, to the farther fiber

    :param b: the flange's width
    :param h: the whole height, flange included
    :param t_w: the stem's thickness
    :param t_f: the flange's thickness
    :returns: the section
    """
    section = _shape("tee", b=b, h=h, t_w=t_w, t_f=t_f)
    _thinner(t_w, b, "the stem must be thinner than the flange is wide")
    _thinner(t_f, h, "the flange must be thinner than the section is high")
    return section


def angle(b: Any, h: Any, t: Any) -> Section:
    """An angle, one leg across the bottom and the other up the left side::

        angle = kj.sections.angle(b=Quantity(100, "mm"), h=Quantity(150, "mm"), t=Quantity(10, "mm"))
        angle.A                         # 2400 mm²
        angle.c_left, angle.c_bottom    # 23.75 mm and 48.75 mm: the centroid, from the corner
        angle.I_1, angle.I_2            # 6.452×10⁶ mm⁴ and 1.1505×10⁶ mm⁴, about its principal axes
        angle.theta_p                   # 23.981 deg: how far those are turned from x and y

    :param b: the bottom leg's length
    :param h: the upright leg's length
    :param t: the legs' thickness
    :returns: the section
    """
    section = _shape("angle", b=b, h=h, t=t)
    _thinner(t, b, "the legs must be thinner than they are long")
    _thinner(t, h, "the legs must be thinner than they are long")
    return section


def box(b: Any, h: Any, t: Any) -> Section:
    """A rectangular tube with walls of one thickness::

        section = kj.sections.box(b=Quantity(100, "mm"), h=Quantity(150, "mm"), t=Quantity(5, "mm"))
        section.A      # 2400 mm²
        section.I_x    # 7.545×10⁶ mm⁴
        section.S_x    # 1.006×10⁵ mm³

    :param b: its width, outside
    :param h: its height, outside
    :param t: the walls' thickness
    :returns: the section
    """
    section = _shape("box", b=b, h=h, t=t)
    _thinner(2*t, b, "the two walls must be thinner together than the section is wide")
    _thinner(2*t, h, "the two walls must be thinner together than the section is high")
    return section
