"""Beams: ``kj.beams``

A :class:`Beam` is a straight beam on any supports under any forces,
distributed loads and couples. It finds the reactions, the shear force
and the bending moment along it, and, with its stiffness, its slope and
its deflection, whether or not statics alone can find the reactions. ::

    beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(8.64e-6, "m^4"))
    beam.load(Quantity(5, "kN/m"))                           # over the whole beam
    beam.force(Quantity(10, "kN"), x=Quantity(1, "m"))
    beam.reactions, beam.M_max, beam.x_M_max, beam.deflection_max
    beam.M(Quantity(2, "m")), beam.deflection(Quantity(2, "m"))
    beam.plot()                                              # the loads, and the shear, moment and deflection diagrams

Positions are measured from the beam's left end. Forces and distributed
loads are positive downward, as weights are, and a couple is positive
counterclockwise. Reactions are positive upward, the bending moment is
positive where it bends the beam concave upward, and the deflection is
positive upward.

The relations used are formulas of :mod:`kilojoule.formulas` too; in a
``%%kilojoule`` cell a line that ends in a beam shows its steps; and a
value given with an uncertainty is followed into every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _mechanics, _once, _tools
from ._mechanics import settled
from .references import _sources
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from . import sections

__all__ = ["Beam", "cantilever", "simply_supported"]

_KINDS = ("pin", "roller", "fixed")
#: which derivative of the moment a result is: the shear force, the moment, E I times the slope, E I times the deflection
_LEVELS = {"V": -1, "M": 0, "slope": 1, "deflection": 2}


class _Model:
    """A beam in plain numbers, SI units, solved

    The bending moment is a sum of terms ``c <x - a>**m / m!``, each zero
    to the left of its own place ``a``: a force has m = 1, a uniform load
    m = 2, a load that grows evenly m = 3, and a couple m = 0. The shear
    force is its derivative and the slope and the deflection its
    integrals, with two constants. The reactions and the constants are the
    unknowns of one set of linear equations: the two of equilibrium, no
    deflection at each support and no slope at each built-in one.
    """

    def __init__(self, L: float, EI: float, supports: list, forces: list, loads: list, couples: list) -> None:
        self.L, self.EI, self.supports = L, EI, supports
        known = [(-F, x, 1) for F, x in forces] + [(-M, x, 0) for M, x in couples]
        for w1, w2, a, b in loads:
            k = (w2 - w1)/(b - a)
            known += [(-w1, a, 2), (-k, a, 3), (w2, b, 2), (k, b, 3)]
        unknown = [(1.0, x, 1) for _kind, x in supports] + [(-1.0, x, 0) for kind, x in supports if kind == "fixed"]
        n = len(unknown) + 2
        rows, right = [], []

        def row(x, level):
            """One equation: the result of `level` at x is zero"""
            coefficients = [sign*self._bracket(x, a, m + level) for sign, a, m in unknown]
            coefficients += [1.0 if level == 1 else x if level == 2 else 0.0, 1.0 if level == 2 else 0.0]
            rows.append(coefficients)
            right.append(-sum(c*self._bracket(x, a, m + level) for c, a, m in known))

        end = L*(1 + 1e-9) + 1e-12                       # just past the right end, where nothing is left to carry
        row(end, -1)
        row(end, 0)
        for kind, x in supports:
            row(x, 2)
            if kind == "fixed":
                row(x, 1)
        matrix = np.array(rows, float)
        scale = np.abs(matrix).max(axis=1, keepdims=True)
        scale[scale == 0] = 1.0
        if len(supports) == 0 or np.linalg.matrix_rank(matrix/scale, tol=1e-10) < n:
            raise ValueError("these supports don't hold the beam still: it needs a built-in end, or two supports or more")
        solution = np.linalg.solve(matrix/scale, np.array(right)/scale[:, 0])
        self.C1, self.C2 = solution[n - 2], solution[n - 1]
        self.terms = known + [(sign*value, a, m) for (sign, a, m), value in zip(unknown, solution[:n - 2])]
        #: the size of what is added to get each result
        self.sizes = {level: sum(abs(c)*self._bracket(L, a, m + level) for c, a, m in self.terms) for level in (-1, 0, 1, 2)}
        self.sizes[1] += abs(self.C1)
        self.sizes[2] += abs(self.C1)*L + abs(self.C2)
        self.reactions = settled(solution[:len(supports)], self.sizes[-1])
        self.fixing = dict(zip([x for kind, x in supports if kind == "fixed"],
                               settled(solution[len(supports):n - 2], self.sizes[0])))
        places = sorted({0.0, L, *(x for _k, x in supports), *(x for _F, x in forces), *(x for _M, x in couples),
                         *(p for _w1, _w2, a, b in loads for p in (a, b))})
        self.places = [p for k, p in enumerate(places) if k == 0 or p - places[k - 1] > 1e-12*L]
        #: each stretch between two places, with the polynomial of each result along it, in t from 0 to 1
        self.stretches = []
        nodes = (np.arange(6) + 0.5)/6
        for a, b in zip(self.places, self.places[1:]):
            inside = a + (b - a)*nodes
            self.stretches.append((a, b, {level: np.polyfit(nodes, self._value(inside, level), 5) for level in (-1, 0, 1, 2)}))

    @staticmethod
    def _bracket(x: Any, a: float, power: int) -> Any:
        """``<x - a>**power / power!``: zero to the left of a"""
        if power < 0:
            return np.zeros_like(np.asarray(x, float)) if np.ndim(x) else 0.0
        d = np.asarray(x, float) - a
        value = np.where(d >= 0, np.maximum(d, 0.0)**power, 0.0)/math.factorial(power)
        return value if np.ndim(x) else float(value)

    def _value(self, x: Any, level: int, before: float = math.inf) -> Any:
        total = sum(c*self._bracket(x, a, m + level) for c, a, m in self.terms if a < before)
        if level == 1:
            total = total + self.C1
        elif level == 2:
            total = total + self.C1*np.asarray(x, float) + self.C2
        return total

    def value(self, x: Any, level: int) -> Any:
        """A result at x: the shear force, the moment, the slope or the
        deflection (`level` -1, 0, 1 or 2). At a force or a couple, the
        value just to its right, and at the right end, past which there is
        no beam, the value just to its left"""
        end = self.L*(1 - 1e-12)
        found = np.where(np.asarray(x, float) < end, self._value(x, level), self._value(x, level, before=end))
        found = settled(found if np.ndim(x) else float(found), self.sizes[level])
        return found/self.EI if level >= 1 else found

    def largest(self, level: int) -> tuple:
        """Where a result is largest in size, and its value there"""
        best = (0.0, 0.0)
        for a, b, polynomials in self.stretches:
            polynomial = polynomials[level]
            candidates = [0.0, 1.0] + [root.real for root in np.roots(np.polyder(polynomial))
                                       if abs(root.imag) < 1e-9 and 0 < root.real < 1]
            for t in candidates:
                value = float(np.polyval(polynomial, t))
                if abs(value) > abs(best[1])*(1 + 1e-12):
                    best = (a + (b - a)*t, value)
        if settled(best[1], self.sizes[level]) == 0:
            best = (0.0, 0.0)
        return best[0], (best[1]/self.EI if level >= 1 else best[1])

    def curve(self, level: int, count: int = 41) -> tuple:
        """Points of a result's diagram, with both values at each jump"""
        xs, ys = [], []
        t = np.linspace(0, 1, count)
        for a, b, polynomials in self.stretches:
            xs.append(a + (b - a)*t)
            ys.append(np.polyval(polynomials[level], t)/(self.EI if level >= 1 else 1.0))
        return np.concatenate(xs), np.concatenate(ys)

    def in_x(self, stretch: tuple, level: int) -> np.ndarray:
        """A stretch's polynomial in x itself, highest power first"""
        a, b, polynomials = stretch
        inner = np.poly1d([1/(b - a), -a/(b - a)])
        return np.poly1d(polynomials[level])(inner).coeffs/(self.EI if level >= 1 else 1.0)


class Beam(_mechanics.Tool):
    """A straight beam of uniform section, with the supports and loads
    its methods add::

        beam = kj.beams.Beam(Quantity(6, "m"), E=Quantity(200, "GPa"), I=Quantity(8.64e-6, "m^4"))
        beam.pin(Quantity(0, "m")).roller(Quantity(4, "m"))            # an overhang past the roller
        beam.load(Quantity(5, "kN/m")).force(Quantity(8, "kN"), x=Quantity(6, "m"))
        beam.reactions, beam.M_max, beam.deflection(Quantity(6, "m"))

    The reactions, the shear force and the bending moment need no more
    than the supports and the loads. The slope and the deflection need
    the stiffness too: the modulus of elasticity with the second moment
    of area, or with a section.

    :param L: the beam's length
    :param E: the modulus of elasticity
    :param I: the second moment of area of the section about its neutral
        axis
    :param section: in place of `I`, a :class:`kilojoule.sections.Section`,
        which gives the stresses as well
    """

    def __init__(self, L: Any, *, E: Any = None, I: Any = None, section: sections.Section | None = None) -> None:  # noqa: E741
        self._L = _mechanics.given(L, "m", "the beam's length")
        if not _mechanics.number(self._L, "m") > 0:
            raise ValueError("the beam's length must be positive")
        if I is not None and section is not None:
            raise TypeError("give the second moment of area, I=, or a section, section=, and not both")
        self._E = None if E is None else _mechanics.given(E, "Pa", "the modulus of elasticity")
        self.section = section
        self._I = section.I_x if section is not None else None if I is None else _mechanics.given(I, "m^4", "the second moment of area")
        self._supports, self._forces, self._loads, self._couples = [], [], [], []
        self._note("solids.moment_shear_relation", "solids.shear_load_relation")

    # ------------------------------------------------------------ building

    def _place(self, x: Any, what: str) -> Any:
        x = _mechanics.given(x, "m", what)
        at, L = _mechanics.number(x, "m"), _mechanics.number(self._L, "m")
        if not -1e-12*L <= at <= L*(1 + 1e-12):
            raise ValueError(f"{what} must be on the beam, from 0 to {_tools.said(self._L)}: {_tools.said(x)} isn't")
        return x

    def _support(self, kind: str, x: Any) -> Beam:
        x = self._place(x, "a support's position")
        if any(abs(_mechanics.number(x, "m") - _mechanics.number(other, "m")) < 1e-12 for _k, other in self._supports):
            raise ValueError(f"the beam has a support at {_tools.said(x)} already")
        self._supports.append((kind, x))
        return self

    @_once.builds
    def pin(self, x: Any) -> Beam:
        """Put a pin under the beam: it holds the beam's height there and
        lets it turn::

            beam = kj.beams.Beam(Quantity(6, "m"))
            beam.pin(Quantity(0, "m")).roller(Quantity(4, "m"))      # the last 2 m overhang the roller
            beam.force(Quantity(8, "kN"), x=Quantity(6, "m"))
            beam.reactions      # -4 kN and 12 kN: the pin holds its end down, and the roller pushes up

        :param x: where, from the left end
        :returns: the beam, so that calls can follow one another
        """
        return self._support("pin", x)

    @_once.builds
    def roller(self, x: Any) -> Beam:
        """Put a roller under the beam. For loads across the beam it does
        what a pin does::

            beam = kj.beams.Beam(Quantity(8, "m"))
            beam.pin(Quantity(0, "m")).roller(Quantity(4, "m")).roller(Quantity(8, "m"))      # two spans of 4 m
            beam.load(Quantity(5, "kN/m"))
            beam.reactions      # 7.5 kN, 25 kN and 7.5 kN: the middle support takes five eighths of the load

        :param x: where, from the left end
        :returns: the beam
        """
        return self._support("roller", x)

    @_once.builds
    def fixed(self, x: Any) -> Beam:
        """Build the beam in: the support holds its height and its slope::

            beam = kj.beams.Beam(Quantity(4, "m"))
            beam.fixed(Quantity(0, "m")).roller(Quantity(4, "m"))      # built into a wall, and propped at its other end
            beam.load(Quantity(5, "kN/m"))
            beam.reactions                            # 12.5 kN at the wall and 7.5 kN at the prop
            beam.fixing_moment(Quantity(0, "m"))      # 10 kN⋅m, the moment the wall puts on the beam

        :param x: where, from the left end
        :returns: the beam
        """
        return self._support("fixed", x)

    @_once.builds
    def force(self, F: Any, x: Any) -> Beam:
        """Put a force on the beam::

            beam = kj.beams.simply_supported(Quantity(4, "m"))
            beam.force(Quantity(10, "kN"), x=Quantity(2, "m"))      # 10 kN downward at midspan
            beam.reactions      # 5 kN at each support
            beam.M_max          # 10 kN⋅m, under the force

        :param F: the force, positive downward
        :param x: where, from the left end
        :returns: the beam
        """
        self._forces.append((_mechanics.given(F, "N", "the force"), self._place(x, "the force's position")))
        return self

    @_once.builds
    def load(self, w: Any, start: Any = None, end: Any = None, *, w_end: Any = None) -> Beam:
        """Put a distributed load on the beam::

            beam = kj.beams.simply_supported(Quantity(6, "m"))
            beam.load(Quantity(4, "kN/m"))                                                     # over the whole beam
            beam.load(Quantity(10, "kN/m"), start=Quantity(2, "m"), end=Quantity(4, "m"))      # over its middle third
            beam.load(Quantity(0, "kN/m"), w_end=Quantity(6, "kN/m"))      # from nothing at the left end to 6 kN/m at the right
            beam.reactions      # 28 kN and 34 kN, which carry the 62 kN of the three loads

        :param w: the load for a unit of length, positive downward
        :param start: where it starts (default: the left end)
        :param end: where it ends (default: the right end)
        :param w_end: its value at its end, for a load that changes
            evenly from `w` at its start (default: the same, a uniform
            load)
        :returns: the beam
        """
        w = _mechanics.given(w, "N/m", "the distributed load")
        w_end = w if w_end is None else _mechanics.given(w_end, "N/m", "the distributed load at its end")
        start = Quantity(0.0, str(self._L.units)) if start is None else self._place(start, "the load's start")
        end = self._L if end is None else self._place(end, "the load's end")
        if not _mechanics.number(end, "m") > _mechanics.number(start, "m"):
            raise ValueError("the load must end to the right of where it starts")
        self._loads.append((w, w_end, start, end))
        return self

    @_once.builds
    def moment(self, M: Any, x: Any) -> Beam:
        """Put a couple on the beam::

            beam = kj.beams.simply_supported(Quantity(4, "m"))
            beam.moment(Quantity(12, "kN*m"), x=Quantity(2, "m"))      # counterclockwise, at midspan
            beam.reactions      # 3 kN and -3 kN: up at the pin and down at the roller, a couple that balances it
            beam.M(Quantity(1, "m")), beam.M(Quantity(3, "m"))      # 3 kN⋅m and -3 kN⋅m: the moment drops by 12 kN⋅m at the couple

        :param M: the couple, positive counterclockwise
        :param x: where, from the left end
        :returns: the beam
        """
        self._couples.append((_mechanics.given(M, "N*m", "the couple"), self._place(x, "the couple's position")))
        return self

    # ------------------------------------------------------------- solving

    @property
    def _given(self) -> dict:
        given = {"L": self._L}
        if self._E is not None and self._I is not None:
            given.update(E=self._E, I=self._I)
        for k, (_kind, x) in enumerate(self._supports):
            given[f"support.{k}.x"] = x
        for k, (F, x) in enumerate(self._forces):
            given.update({f"force.{k}.F": F, f"force.{k}.x": x})
        for k, (w, w_end, start, end) in enumerate(self._loads):
            given.update({f"load.{k}.w": w, f"load.{k}.w_end": w_end, f"load.{k}.start": start, f"load.{k}.end": end})
        for k, (M, x) in enumerate(self._couples):
            given.update({f"couple.{k}.M": M, f"couple.{k}.x": x})
        return given

    def _model(self, given: dict) -> _Model:
        number = _mechanics.number
        _sources.record_software("NumPy", "solving linear equations")
        EI = number(given["E"], "Pa")*number(given["I"], "m^4") if "E" in given else 1.0
        return _Model(number(given["L"], "m"), EI,
                      [(kind, number(given[f"support.{k}.x"], "m")) for k, (kind, _x) in enumerate(self._supports)],
                      [(number(given[f"force.{k}.F"], "N"), number(given[f"force.{k}.x"], "m")) for k in range(len(self._forces))],
                      [(number(given[f"load.{k}.w"], "N/m"), number(given[f"load.{k}.w_end"], "N/m"),
                        number(given[f"load.{k}.start"], "m"), number(given[f"load.{k}.end"], "m")) for k in range(len(self._loads))],
                      [(number(given[f"couple.{k}.M"], "N*m"), number(given[f"couple.{k}.x"], "m")) for k in range(len(self._couples))])

    @property
    def _length_units(self) -> str:
        return str(self._L.units)

    @property
    def _force_units(self) -> str:
        """The units forces are given back in: those of the first force,
        or what the first load or couple is made of"""
        if self._forces:
            return str(self._forces[0][0].units)
        length = Quantity(1.0, self._L.units)
        for load in self._loads:
            return self._reduced(Quantity(1.0, load[0].units)*length)
        for couple in self._couples:
            return self._reduced(Quantity(1.0, couple[0].units)/length)
        return "N"

    @staticmethod
    def _reduced(value: Any) -> str:
        """The force unit that one of `value`'s own units comes to: kN for 1 kN/m times 1 m"""
        for units in ("kN", "N", "lbf", "kip", "MN"):
            if abs(_mechanics.number(value, units) - 1) < 1e-9:
                return units
        return "N"

    @property
    def _metric(self) -> bool:
        return self._force_units not in ("lbf", "kip") and str(self._L.units) not in ("ft", "in", "yd")

    @property
    def _units(self) -> dict:
        force, length = self._force_units, self._length_units
        return {"V": force, "M": f"{force}*{length}", "slope": "rad", "deflection": "mm" if self._metric else "in",
                "stress": "MPa" if self._metric else "ksi"}

    _SI = {"V": "N", "M": "N*m", "slope": "rad", "deflection": "m"}

    def _stiff(self, what: str) -> None:
        if self._E is None or self._I is None:
            raise AttributeError(f"{what} needs the beam's stiffness: give E= with I= or with section= when the beam is made")

    def _at(self, x: Any, name: str) -> Any:
        x = _mechanics.given(x, "m", "the position")
        level = _LEVELS[name]

        def value(given, position):
            model = self._model(given)
            at = np.asarray(position.to("m").magnitude, float)
            if np.any(at < -1e-12*model.L) or np.any(at > model.L*(1 + 1e-12)):
                raise ValueError(f"the position must be on the beam, from 0 to {_tools.said(given['L'])}")
            found = model.value(at, level)
            return _mechanics.result(found, self._SI[name], self._units[name])

        return _tools.propagated(value, self._given, x, what=f"the beam's {name}")

    def _largest(self, name: str) -> list:
        level = _LEVELS[name]

        def find(given):
            x, value = self._model(given).largest(level)
            return [_mechanics.result(abs(value), self._SI[name], self._units[name]), _mechanics.result(x, "m", self._length_units)]

        return _tools.propagated(find, self._given, what=f"the beam's largest {name}")

    # ------------------------------------------------------------- results

    @property
    def determinate(self) -> bool:
        """Whether equilibrium alone finds the reactions: two unknowns"""
        return len(self._supports) + sum(kind == "fixed" for kind, _x in self._supports) == 2

    @property
    def reactions(self) -> tuple:
        """The force each support puts on the beam, positive upward, in
        the order the supports were added"""
        def find(given):
            return [_mechanics.result(value, "N", self._force_units) for value in self._model(given).reactions]

        return tuple(_tools.propagated(find, self._given, what="the beam's reactions"))

    def reaction(self, x: Any) -> Any:
        """The force the support at a place puts on the beam::

            beam = kj.beams.simply_supported(Quantity(4, "m"))
            beam.force(Quantity(10, "kN"), x=Quantity(1, "m"))
            beam.reaction(Quantity(0, "m"))      # 7.5 kN at the pin, the support nearer the force
            beam.reaction(Quantity(4, "m"))      # 2.5 kN at the roller

        :param x: where the support is
        :returns: the force, positive upward
        """
        return self.reactions[self._index(x)]

    def fixing_moment(self, x: Any) -> Any:
        """The moment a built-in support puts on the beam::

            beam = kj.beams.cantilever(Quantity(2, "m"))
            beam.force(Quantity(3, "kN"), x=Quantity(2, "m"))      # at the free end
            beam.fixing_moment(Quantity(0, "m"))      # 6 kN⋅m: the wall turns the beam counterclockwise, against the force

        :param x: where the support is
        :returns: the moment, positive counterclockwise
        """
        k = self._index(x)
        if self._supports[k][0] != "fixed":
            raise ValueError(f"the support at {_tools.said(self._supports[k][1])} is a {self._supports[k][0]}, which puts no moment on the beam")

        def find(given):
            model = self._model(given)
            return _mechanics.result(model.fixing[_mechanics.number(given[f"support.{k}.x"], "m")], "N*m", self._units["M"])

        return _tools.propagated(find, self._given, what="the fixing moment")

    def _index(self, x: Any) -> int:
        at = _mechanics.number(_mechanics.given(x, "m", "the support's position"), "m")
        for k, (_kind, place) in enumerate(self._supports):
            if abs(_mechanics.number(place, "m") - at) < 1e-9*_mechanics.number(self._L, "m"):
                return k
        raise ValueError(f"the beam has no support at {_tools.said(x)}; its supports are at "
                         + ", ".join(_tools.said(place) for _kind, place in self._supports))

    def V(self, x: Any) -> Any:
        """The shear force at a place, or at each of an array of places::

            beam = kj.beams.simply_supported(Quantity(4, "m"))
            beam.force(Quantity(10, "kN"), x=Quantity(1, "m"))
            beam.V(Quantity(0, "m"))      # 7.5 kN, from the left support to the force
            beam.V(Quantity(2, "m"))      # -2.5 kN, from the force on
            beam.V(Quantity([0, 1, 2, 3], "m"))      # 7.5, -2.5, -2.5 and -2.5 kN

        :param x: where, from the left end
        :returns: the shear force: the sum of the upward forces on the
            beam to the left of there. At a force, the value just to its
            right, and at the right end, just to its left
        """
        return self._at(x, "V")

    def M(self, x: Any) -> Any:
        """The bending moment at a place, or at each of an array of places::

            beam = kj.beams.simply_supported(Quantity(4, "m"))
            beam.load(Quantity(5, "kN/m"))
            beam.M(Quantity(2, "m"))      # 10 kN⋅m at midspan, where it is largest
            beam.M(Quantity([0, 1, 2, 3, 4], "m"))      # 0, 7.5, 10, 7.5 and 0 kN⋅m

        :param x: where, from the left end
        :returns: the bending moment, positive where it bends the beam
            concave upward. At a couple, the value just to its right, and
            at the right end, just to its left
        """
        return self._at(x, "M")

    def slope(self, x: Any) -> Any:
        """The slope of the deflected beam at a place::

            beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(864, "cm^4"))
            beam.force(Quantity(10, "kN"), x=Quantity(2, "m"))
            beam.slope(Quantity(0, "m"))      # -0.005787 rad: the left end turns clockwise as the beam sags
            beam.slope(Quantity(2, "m"))      # 0 rad under the force, where the beam is lowest

        :param x: where, from the left end
        :returns: the slope, positive counterclockwise
        """
        self._stiff("the slope")
        return self._at(x, "slope")

    def deflection(self, x: Any) -> Any:
        """The deflection of the beam at a place, or at each of an array
        of places::

            beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(864, "cm^4"))
            beam.force(Quantity(10, "kN"), x=Quantity(2, "m"))
            beam.deflection(Quantity(2, "m"))      # -7.716 mm: downward, under the force
            beam.deflection(Quantity([1, 2, 3], "m"))      # -5.3048, -7.716 and -5.3048 mm

        :param x: where, from the left end
        :returns: the deflection, positive upward
        """
        self._stiff("the deflection")
        return self._at(x, "deflection")

    V_max = property(lambda self: self._largest("V")[0], doc="The size of the largest shear force")
    x_V_max = property(lambda self: self._largest("V")[1], doc="Where the shear force is largest in size")
    M_max = property(lambda self: self._largest("M")[0], doc="The size of the largest bending moment")
    x_M_max = property(lambda self: self._largest("M")[1], doc="Where the bending moment is largest in size")

    @property
    def deflection_max(self) -> Any:
        """The size of the largest deflection"""
        self._stiff("the deflection")
        return self._largest("deflection")[0]

    @property
    def x_deflection_max(self) -> Any:
        """Where the deflection is largest in size"""
        self._stiff("the deflection")
        return self._largest("deflection")[1]

    @property
    def slope_max(self) -> Any:
        """The size of the largest slope"""
        self._stiff("the slope")
        return self._largest("slope")[0]

    def _sectioned(self, what: str) -> None:
        if self.section is None:
            raise AttributeError(f"{what} needs the beam's section: give section= when the beam is made")

    @property
    def sigma_max(self) -> Any:
        """The largest bending stress, at the fiber farthest from the
        neutral axis where the moment is largest"""
        self._sectioned("the bending stress")
        _tools.used("solids.maximum_bending_stress")
        return (self.M_max*self.section.c/self.section.I_x).to(self._units["stress"])

    @property
    def tau_max(self) -> Any:
        """The largest shear stress at the neutral axis, where the shear
        force is largest"""
        self._sectioned("the shear stress")
        _tools.used("solids.transverse_shear_stress")
        zero = Quantity(0.0, self.section._units)
        return (self.V_max*self.section.Q(zero)/(self.section.I_x*self.section.width_at(zero))).to(self._units["stress"])

    # ------------------------------------------------------------- showing

    def plot(self, ax: Any = None) -> Any:
        """Draw the beam with its loads, and under it the shear force, the
        bending moment and, when the stiffness is known, the deflection::

            beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(864, "cm^4"))
            beam.force(Quantity(10, "kN"), x=Quantity(2, "m"))
            beam.plot()      # the beam with its 5 kN reactions; the shear force, 5 kN then -5 kN; the moment, a
                             # triangle with its peak of 10 kN⋅m under the force; and the deflection, -7.716 mm there

        :param ax: the Matplotlib axes to draw on, one for each of the
            diagrams (default: a new figure)
        :returns: the axes
        """
        from . import _beams_plot

        _sources.record_software("Matplotlib", "plots")
        return _beams_plot.diagrams(self, ax)

    def _kj_steps_(self, stages: Any) -> str:
        held = len(self._supports) > 1 or any(support[0] == "fixed" for support in self._supports)
        loaded = self._forces or self._loads or self._couples
        return super()._kj_steps_(stages) if held and loaded else ""          # it's still being built

    def steps(self) -> Steps:
        """How the results are reached, as the lines of a ``%%kilojoule``
        cell::

            beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(864, "cm^4"))
            beam.force(Quantity(10, "kN"), x=Quantity(2, "m"))
            print(beam.steps().source)     # the lines themselves, to copy
            beam.steps()                   # at the end of a cell: the reactions from the balance of moments and of
                                           # forces, 5 kN each, then V and M in each half, and the deflection

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from . import _beams_steps

        return _beams_steps.beam_steps(self)

    def _rows(self) -> list:
        rows = [(f"reaction of the {kind} at {_tools.said(x)}", _tools.shown(value))
                for (kind, x), value in zip(self._supports, self.reactions)]
        rows += [(f"moment of the fixed support at {_tools.said(x)}", _tools.shown(self.fixing_moment(x)))
                 for kind, x in self._supports if kind == "fixed"]
        rows += [("largest shear force", f"{_tools.shown(self.V_max)} at {_tools.shown(self.x_V_max)}"),
                 ("largest bending moment", f"{_tools.shown(self.M_max)} at {_tools.shown(self.x_M_max)}")]
        if self._E is not None and self._I is not None:
            rows.append(("largest deflection", f"{_tools.shown(self.deflection_max)} at {_tools.shown(self.x_deflection_max)}"))
        if self.section is not None:
            rows.append(("largest bending stress", _tools.shown(self.sigma_max)))
        return rows

    def __repr__(self) -> str:
        supports = ", ".join(f"{kind} at {_tools.said(x)}" for kind, x in self._supports) or "no supports yet"
        loads = len(self._forces) + len(self._loads) + len(self._couples)
        return f"Beam({_tools.said(self._L)}: {supports}; {loads} load{'s' if loads != 1 else ''})"


def cantilever(L: Any, **stiffness: Any) -> Beam:
    """A beam built in at its left end and free at its right::

        arm = kj.beams.cantilever(Quantity(2, "m"), E=Quantity(70, "GPa"), I=Quantity(250, "cm^4"))
        arm.force(Quantity(3, "kN"), x=Quantity(2, "m"))      # at the free end
        arm.fixing_moment(Quantity(0, "m"))      # 6 kN⋅m, at the wall
        arm.deflection(Quantity(2, "m"))         # -45.714 mm: the free end goes down

    :param L: the beam's length
    :param **stiffness: ``E=`` with ``I=`` or ``section=``, as
        :class:`Beam` takes them
    :returns: the beam, to add loads to
    """
    beam = Beam(L, **stiffness)
    return beam.fixed(Quantity(0.0, beam._length_units))


def simply_supported(L: Any, **stiffness: Any) -> Beam:
    """A beam on a pin at its left end and a roller at its right::

        beam = kj.beams.simply_supported(Quantity(4, "m"), E=Quantity(200, "GPa"), I=Quantity(864, "cm^4"))
        beam.load(Quantity(5, "kN/m"))      # over the whole beam
        beam.reactions           # 10 kN at each end
        beam.M_max               # 10 kN⋅m, at midspan
        beam.deflection_max      # 9.6451 mm

    :param L: the beam's length
    :param **stiffness: ``E=`` with ``I=`` or ``section=``, as
        :class:`Beam` takes them
    :returns: the beam, to add loads to
    """
    beam = Beam(L, **stiffness)
    return beam.pin(Quantity(0.0, beam._length_units)).roller(beam._L)
