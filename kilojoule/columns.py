"""Columns: ``kj.columns``

A :class:`Column` is a straight member in compression. It finds how
slender the column is, whether it buckles by Euler's formula or, being
shorter, by Johnson's, and the load that brings it down. ::

    pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
    column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
    column.slenderness, column.kind, column.P_cr
    column.allowable_load(2)                                 # with a factor of safety of 2
    column.stress(Quantity(20, "kN"), e=Quantity(10, "mm"))  # the load 10 mm off the axis
    column.plot()                                            # the buckled shape, and the column on its curve

Loads are compressive and positive. A column bends about the weakest axis
of its section, unless each axis is given its own length or ends, as for
a column braced in one direction; then both are checked.

The relations used are formulas of :mod:`kilojoule.formulas` too; in a
``%%kilojoule`` cell a line that ends in a column shows its steps; and a
value given with an uncertainty is followed into every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from . import _mechanics, _tools
from .references import _sources
from .units import Quantity

if TYPE_CHECKING:
    from . import sections, solid
    from .display._steps import Steps

__all__ = ["Column"]

#: the two ends of a column, in either order, as the library names them
_ENDS = {"pinned-pinned": "pinned-pinned", "fixed-fixed": "fixed-fixed", "fixed-pinned": "fixed-pinned",
         "pinned-fixed": "fixed-pinned", "fixed-free": "fixed-free", "free-fixed": "fixed-free"}


def _factor(ends: str, K: Any) -> tuple:
    """The library's name for a pair of ends, and the effective length
    factor: `K` if it's given, else the ideal one of those ends"""
    if ends not in _ENDS:
        raise ValueError(f"the ends of a column are one of {', '.join(repr(name) for name in dict.fromkeys(_ENDS.values()))}, not {ends!r}")
    ends = _ENDS[ends]
    if K is None:
        return ends, _tools.used("solids.effective_length_factor")[0](ends=ends)
    K = _mechanics.plain(K, "the effective length factor")
    if not _mechanics.number(K, "") > 0:
        raise ValueError("the effective length factor must be positive")
    return ends, K


class Column(_mechanics.Tool):
    """A straight column of uniform section, loaded in compression::

        pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
        column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
        column.slenderness, column.transition_slenderness      # 153.64 and 125.66
        column.kind                        # 'long': more slender than the transition, so Euler's formula holds
        column.P_cr, column.sigma_cr       # 72.24 kN and 83.617 MPa

    With a yield strength, a column less slender than the transition
    follows Johnson's formula. Without one, Euler's is used whatever the
    slenderness, which gives a short column more than it can carry.

    :param L: the column's length, between its ends or its braces
    :param section: its section, a :class:`kilojoule.sections.Section`
    :param A: in place of `section`, the area
    :param I: with `A`, the smallest second moment of area
    :param c: with `A`, the distance from the centroid to the fiber most
        compressed, which only a load off the axis needs
    :param material: a :class:`kilojoule.solid.Properties`, for `E` and `S_y`
    :param E: the modulus of elasticity, in place of the material's
    :param S_y: the yield strength, in place of the material's
    :param ends: how the ends are held: ``"pinned-pinned"``,
        ``"fixed-fixed"``, ``"fixed-pinned"`` or ``"fixed-free"``
    :param K: the effective length factor, in place of the ideal one of
        those ends, such as a design code's 0.65 for two fixed ends
    :param L_y: the length for bending about the section's y axis, where
        bracing makes it another; `L`, `ends` and `K` are then for
        bending about the x axis
    :param ends_y: how the ends are held for bending about the y axis
        (default: as `ends`)
    :param K_y: the effective length factor for bending about the y axis
    """

    def __init__(self, L: Any, *, section: sections.Section | None = None, A: Any = None, I: Any = None, c: Any = None,  # noqa: E741
                 material: solid.Properties | None = None, E: Any = None, S_y: Any = None, ends: str = "pinned-pinned", K: Any = None,
                 L_y: Any = None, ends_y: str | None = None, K_y: Any = None) -> None:
        self._L = self._positive(L, "m", "the column's length")
        if section is not None and not (A is None and I is None and c is None):
            raise TypeError("give the section, section=, or its area and second moment of area, A= and I=, and not both")
        if section is None and (A is None or I is None):
            raise TypeError("a column needs its section: section=, or its area and smallest second moment of area, A= and I=")
        if E is None and material is None:
            raise TypeError("a column needs its modulus of elasticity: E=, or material=")
        self.section, self.material = section, material
        self._E = self._positive(material.modulus_of_elasticity() if E is None else E, "Pa", "the modulus of elasticity")
        if S_y is None and material is not None:
            from .solid import MissingPropertyError

            try:
                S_y = material.yield_strength()
            except MissingPropertyError:                   # a wood has none
                S_y = None
        self._S_y = None if S_y is None else self._positive(S_y, "Pa", "the yield strength")
        ends, K = _factor(ends, K)
        #: for each axis the column may bend about: its length, its ends and its effective length factor
        self._cases = {"": (self._L, ends, K)}
        self._given = {"A": self._positive(A, "m^2", "the area") if section is None else section.A, "E": self._E}
        if self._S_y is not None:
            self._given["S_y"] = self._S_y
        if L_y is not None or ends_y is not None or K_y is not None:
            if section is None:
                raise TypeError("a column with its own length or ends for each axis needs its section: section=")
            if _mechanics.number(section.I_xy, "m^4") != 0:
                raise ValueError("the section's x and y axes aren't its principal axes, so bending about each can't be taken "
                                 "alone: give one length and one pair of ends")
            length = self._L if L_y is None else self._positive(L_y, "m", "the length for bending about the y axis")
            self._cases = {"x": (self._L, ends, K), "y": (length, *_factor(ends_y or ends, K if K_y is None and ends_y is None else K_y))}
        for axis, (length, _ends, factor) in self._cases.items():
            second, far = self._about(axis, I, c)
            self._given.update({f"L.{axis}": length, f"K.{axis}": factor, f"I.{axis}": second})
            if far is not None:
                self._given[f"c.{axis}"] = far
        #: the axis the column buckles about, and whether it is long enough for Euler's formula
        self._governing = max(self._cases, key=lambda axis: self._slender(self._given, axis))
        self._long = self._S_y is None or self._slender(self._given, self._governing) >= self._transition(self._given)
        self._solution = _tools.propagated(self._solve, self._given, what="the column")
        self._note("solids.radius_of_gyration", "solids.effective_length_factor", "solids.slenderness_ratio",
                   *(["solids.transition_slenderness"] if self._S_y is not None else []),
                   "solids.critical_buckling_stress" if self._long else "solids.johnson_column")

    @staticmethod
    def _positive(value: Any, units: str, what: str) -> Any:
        value = _mechanics.given(value, units, what)
        if not _mechanics.number(value, units) > 0:
            raise ValueError(f"{what} must be positive")
        return value

    def _about(self, axis: str, I: Any, c: Any) -> tuple:  # noqa: E741
        """The second moment of area about an axis, and the distance to
        the farthest fiber from it, where it's known"""
        s = self.section
        if s is None:
            return (self._positive(I, "m^4", "the second moment of area"),
                    None if c is None else self._positive(c, "m", "the distance to the fiber most compressed"))
        aligned = _mechanics.number(s.I_xy, "m^4") == 0
        if axis == "" and aligned:
            axis = "x" if _mechanics.number(s.I_x, "m^4") <= _mechanics.number(s.I_y, "m^4") else "y"
        if axis == "x":
            return s.I_x, s.c
        if axis == "y":
            return s.I_y, max(s.c_left, s.c_right, key=lambda value: _mechanics.number(value, "m"))
        return s.I_2, None

    # ------------------------------------------------------------- solving

    @staticmethod
    def _slender(given: dict, axis: str) -> float:
        number = _mechanics.number
        r = math.sqrt(number(given[f"I.{axis}"], "m^4")/number(given["A"], "m^2"))
        return number(given[f"K.{axis}"], "")*number(given[f"L.{axis}"], "m")/r

    @staticmethod
    def _transition(given: dict) -> float:
        return math.pi*math.sqrt(2*_mechanics.number(given["E"], "Pa")/_mechanics.number(given["S_y"], "Pa"))

    @property
    def _metric(self) -> bool:
        return str(self._L.units) not in ("ft", "foot", "in", "inch", "yd", "yard")

    @property
    def _units(self) -> dict:
        small = self.section._units if self.section is not None else "mm" if self._metric else "in"
        return {"r": small, "P": "kN" if self._metric else "kip", "stress": "MPa" if self._metric else "ksi"}

    def _solve(self, given: dict) -> dict:
        number, result, units = _mechanics.number, _mechanics.result, self._units
        axis = self._governing
        A, E = number(given["A"], "m^2"), number(given["E"], "Pa")
        ratio = self._slender(given, axis)
        euler = math.pi**2*E/ratio**2
        critical = euler
        out = {}
        if "S_y" in given:
            S_y = number(given["S_y"], "Pa")
            out["transition"] = result(self._transition(given))
            if not self._long:
                critical = S_y - (S_y*ratio/(2*math.pi))**2/E
            out["P_y"] = result(S_y*A, "N", units["P"])
        K, L = number(given[f"K.{axis}"], ""), number(given[f"L.{axis}"], "m")
        out.update(K=result(K), L_e=result(K*L, "m", str(self._L.units)), r=result(K*L/ratio, "m", units["r"]),
                   slenderness=result(ratio), sigma_cr=result(critical, "Pa", units["stress"]), P_cr=result(critical*A, "N", units["P"]),
                   P_E=result(euler*A, "N", units["P"]))
        return out

    # ------------------------------------------------------------- results

    K = property(lambda self: self._solution["K"], doc="The effective length factor")
    L_e = property(lambda self: self._solution["L_e"],
                   doc="The effective length, K L: the length of the pinned column that buckles at the same load")
    r = property(lambda self: self._solution["r"], doc="The section's radius of gyration about the axis the column buckles about")
    slenderness = property(lambda self: self._solution["slenderness"], doc="The slenderness ratio, K L/r")
    sigma_cr = property(lambda self: self._solution["sigma_cr"], doc="The average stress at the critical load")
    P_cr = property(lambda self: self._solution["P_cr"], doc="The critical load, which the column fails at")
    P_E = property(lambda self: self._solution["P_E"],
                   doc="Euler's load, which is the critical load of a long column and more than a shorter one carries")

    @property
    def axis(self) -> str:
        """The axis of the section the column bends about when it buckles:
        ``"x"`` or ``"y"`` where both are checked, else ``"weakest"``"""
        return self._governing or "weakest"

    def _yielding(self, what: str) -> None:
        if self._S_y is None:
            raise AttributeError(f"{what} needs the yield strength: give S_y= when the column is made")

    @property
    def transition_slenderness(self) -> Any:
        """The slenderness ratio above which Euler's formula holds, and
        below which Johnson's does"""
        self._yielding("the transition")
        return self._solution["transition"]

    @property
    def kind(self) -> str:
        """``"long"`` for a column more slender than the transition, which
        buckles while its stress is low, or ``"intermediate"``"""
        self._yielding("whether the column is long")
        return "long" if self._long else "intermediate"

    @property
    def P_y(self) -> Any:
        """The load that would bring a very short column to yield, S_y A"""
        self._yielding("the load at yield")
        return self._solution["P_y"]

    def allowable_load(self, n: Any) -> Any:
        """The load the column may carry with a factor of safety::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            column.allowable_load(2)      # 36.12 kN, half the critical load

        :param n: the factor of safety
        :returns: the critical load over the factor of safety
        """
        n = _mechanics.plain(n, "the factor of safety")
        if not _mechanics.number(n, "") > 0:
            raise ValueError("the factor of safety must be positive")
        return self.P_cr/n

    def safety_factor(self, P: Any) -> Any:
        """The factor of safety against buckling under a load::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            column.safety_factor(Quantity(20, "kN"))      # 3.612

        :param P: the load, compressive and positive
        :returns: the critical load over the load
        """
        return (self.P_cr/self._positive(P, "N", "the load")).to("")

    def _bent(self, given: dict, P: float, e: float, axis: str) -> float:
        """The largest stress under a load off the axis, in Pa"""
        number = _mechanics.number
        A, E, I, c = (number(given[name], units) for name, units in (("A", "m^2"), ("E", "Pa"), (f"I.{axis}", "m^4"), (f"c.{axis}", "m")))  # noqa: E741
        angle = self._slender(given, axis)/2*math.sqrt(P/(E*A))
        return P/A*(1 + e*c*A/I/math.cos(angle))

    def _axis(self, about: str | None) -> str:
        if about is None:
            axis = self._governing
        elif about in self._cases and about:
            axis = about
        else:
            raise ValueError("about= is 'x' or 'y', for a column with its own length or ends for each axis"
                             + ("" if "x" in self._cases else "; this one bends about its weakest axis"))
        if f"c.{axis}" not in self._given:
            raise AttributeError("a load off the axis needs the distance from the centroid to the fiber most compressed: "
                                 + ("give c= when the column is made" if self.section is None else
                                    "this section's principal axes are turned from x and y, so give A=, I= and c= in place of it"))
        return axis

    def stress(self, P: Any, e: Any, *, about: str | None = None) -> Any:
        """The largest compressive stress under a load off the axis, by
        the secant formula::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            column.stress(Quantity(20, "kN"), e=Quantity(0, "mm"))       # 23.15 MPa, the load over the area
            column.stress(Quantity(20, "kN"), e=Quantity(10, "mm"))      # 50.039 MPa: it bends too

        :param P: the load, compressive and positive
        :param e: how far the load is from the section's centroid, the
            same way at both ends, across the axis of bending
        :param about: ``"x"`` or ``"y"``, the axis the load bends the
            column about, where each has its own length (default: the one
            it buckles about)
        :returns: the stress at the fiber most compressed
        :raises ValueError: for a load at or above Euler's, which no
            bent shape of the column balances
        """
        axis = self._axis(about)
        P, e = self._positive(P, "N", "the load"), _mechanics.given(e, "m", "the distance of the load from the axis")
        _tools.used("solids.secant_formula")

        def find(given, load, distance):
            force, limit = _mechanics.number(load, "N"), self._euler(given, axis)
            if force >= limit:
                raise ValueError(f"the load must be below Euler's, {_tools.said(Quantity(limit, 'N'), self._units['P'])}: "
                                 f"the column buckles under {_tools.said(load)}")
            return _mechanics.result(self._bent(given, force, abs(_mechanics.number(distance, "m")), axis), "Pa", self._units["stress"])

        return _tools.propagated(find, self._given, P, e, what="the column's stress")

    def _euler(self, given: dict, axis: str) -> float:
        return math.pi**2*_mechanics.number(given["E"], "Pa")*_mechanics.number(given["A"], "m^2")/self._slender(given, axis)**2

    def yield_load(self, e: Any, *, about: str | None = None) -> Any:
        """The load off the axis that brings the largest stress to the
        yield strength, from the secant formula::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            column.yield_load(e=Quantity(10, "mm"))      # 51.272 kN, where it would buckle at 72.24 kN loaded on its axis

        A factor of safety belongs on this load and not on the stress,
        which grows faster than the load does.

        :param e: how far the load is from the section's centroid, the
            same way at both ends
        :param about: ``"x"`` or ``"y"``, as for :meth:`stress`
        :returns: the load
        """
        self._yielding("the load at yield")
        axis = self._axis(about)
        e = _mechanics.given(e, "m", "the distance of the load from the axis")
        _tools.used("solids.secant_formula")

        def find(given, distance):
            S_y, off = _mechanics.number(given["S_y"], "Pa"), abs(_mechanics.number(distance, "m"))
            low, high = 0.0, min(S_y*_mechanics.number(given["A"], "m^2"), self._euler(given, axis))
            for _ in range(100):                            # the stress grows with the load all the way
                middle = (low + high)/2
                if self._bent(given, middle, off, axis) < S_y:
                    low = middle
                else:
                    high = middle
            return _mechanics.result((low + high)/2, "N", self._units["P"])

        return _tools.propagated(find, self._given, e, what="the column's load at yield")

    # ------------------------------------------------------------- showing

    def plot(self, ax: Any = None) -> Any:
        """Draw the column with its ends and its buckled shape, and beside
        it the critical stress against the slenderness ratio, with the
        column's own place on the curve::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            column.plot()      # bowed between its pinned ends; a dot at 154 and 83.6 MPa, on Euler's curve

        :param ax: the two Matplotlib axes to draw on (default: a new
            figure)
        :returns: the axes
        """
        from . import _columns_plot

        _sources.record_software("Matplotlib", "plots")
        return _columns_plot.column(self, ax)

    def steps(self) -> Steps:
        """How the critical load is reached, as the lines of a
        ``%%kilojoule`` cell::

            pipe = kj.sections.tube(Quantity(60, "mm"), Quantity(50, "mm"))
            column = kj.columns.Column(Quantity(3, "m"), section=pipe, E=Quantity(200, "GPa"), S_y=Quantity(250, "MPa"))
            print(column.steps().source)     # the lines themselves, to copy
            column.steps()                   # at the end of a cell: the radius of gyration, the slenderness ratio and
                                             # the transition, then Euler's formula and the critical load

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from . import _columns_steps

        return _columns_steps.column_steps(self)

    def _rows(self) -> list:
        shown = _tools.shown
        rows = [("buckles about", f"the {self.axis} axis"), ("effective length", shown(self.L_e)), ("radius of gyration", shown(self.r)),
                ("slenderness ratio", shown(self.slenderness))]
        if self._S_y is not None:
            rows += [("transition slenderness ratio", shown(self.transition_slenderness)),
                     ("formula", "Euler" if self._long else "Johnson")]
        return rows + [("critical stress", shown(self.sigma_cr)), ("critical load", shown(self.P_cr))]

    def __repr__(self) -> str:
        return f"Column({_tools.said(self._L)}, {self._cases[self._governing][1]})"
