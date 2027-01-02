"""Radiation exchange in an enclosure of diffuse, gray surfaces:
``kj.radiation.Enclosure``

An :class:`Enclosure` is a set of named surfaces, each opaque, diffuse and
gray, isothermal and of uniform radiosity, which together see nothing
else. Each surface is given its area and either its temperature or its
net radiation rate (``q=0`` for a reradiating, insulated surface), and
its emissivity. Give the view factors a table or a formula gives; the
rest follow from reciprocity, ``A_i F_ij = A_j F_ji``, and the summation
rule, the factors from one surface adding to 1. A surface's factor to
itself is found that way too when it can be (the outer of two concentric
cylinders sees itself); when the rest can't be found without it, it's 0,
as a flat or convex surface's is, taken one surface at a time from the one
with the fewest unknown factors. Give it for a concave surface. ::

    oven = kj.radiation.Enclosure()
    oven.surface("heater", A=A_1, epsilon=0.8, T=Quantity(1200, "K"))
    oven.surface("load", A=A_2, epsilon=0.5, T=Quantity(500, "K"))
    oven.surface("walls", A=A_3, q=0)             # insulated: reradiating
    oven.view_factor("heater", "load", F_12)
    oven.view_factor("load", "heater", ...)       # or leave it to reciprocity
    oven.solve()
    oven.q["heater"], oven.T["walls"], oven.J["load"]

The radiosities solve the radiation network (Bergman's Eqs. 13.19 and
13.21, for every surface at once): a surface of known temperature has
``(E_b - J)/R_s`` leaving it through its surface resistance
``(1 - epsilon)/(epsilon A)``; every surface has the sum of
``(J_i - J_j) A_i F_ij`` over the others leaving it to them. An opening
is a black surface (``epsilon=1``) at the surroundings' temperature,
the size of the opening.

The results carry the uncertainty of the areas, the emissivities, the
temperatures, the net rates and the view factors that were given: the
enclosure is solved again with each of them raised and lowered by its
uncertainty.

:func:`view_factor` finds the view factor between two flat polygons
anywhere in space, for the geometries no table has: ::

    floor = kj.radiation.rectangle((0, 0, 0), (4, 0, 0), (0, 3, 0))
    window = [(0, 1, 1), (0, 2, 1), (0, 2, 2), (0, 1, 2)]
    kj.radiation.view_factor(floor, window)       # 0.0177
    kj.radiation.area(floor)                      # 12.0

It integrates around the two outlines (Sparrow's contour integral, the
integral along each straight side in closed form, as in Walton 2002), and
takes nothing to be in the way.
"""

from __future__ import annotations

import logging

import numpy as np

from . import _once, _tools
from ._uncertainty import _core as _uncertainty, _digits
from .formulas import _view_factors
from .references import _sources
from .units import Quantity
from typing import Any, Sequence

logger = logging.getLogger(__name__)

__all__ = ["Enclosure", "Surface", "area", "rectangle", "view_factor"]

SIGMA = 5.670374419e-8  # W/m^2/K^4


def _magnitude(value, units, what):
    """`value` as a float in `units`; a plain number is taken to be in them"""
    if hasattr(value, "to"):
        try:
            return float(value.to(units).magnitude)
        except Exception as error:
            raise ValueError(f"{what} must be in {units} or units that convert ({error})") from None
    return float(value)


#: the units of the results
_UNITS = {"T": "K", "q": "W", "J": "W/m^2", "F": "", "exchange": "W"}


def _numbers(name, A, epsilon, T, q):
    """What a surface was given, as numbers"""
    return (_magnitude(A, "m^2", f"the area of {name!r}"),
            None if epsilon is None else _magnitude(epsilon, "", f"the emissivity of {name!r}"),
            None if T is None else _temperature(T, f"the temperature of {name!r}"),
            None if q is None else _magnitude(q, "W", f"the net radiation rate of {name!r}"))


class Surface:
    """A surface of an :class:`Enclosure`: what :meth:`Enclosure.surface`
    gives back

    After the enclosure is solved, :attr:`T`, :attr:`q` and :attr:`J` are
    its temperature, the net radiation leaving it and its radiosity::

        room = kj.radiation.Enclosure()
        heater = room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))
        wall = room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
        insulated = room.surface("insulated", A=Quantity(2, "m^2"), q=0)
        room.view_factor("heater", "wall", 0.4)
        room.solve()
        heater.q            # 1723.6 W
        insulated.T         # 439.79 K

    :param enclosure: the enclosure it's in
    :param name: its name
    :param A: its area
    :param epsilon: its emissivity
    :param T: its temperature, if that's given
    :param q: the net radiation leaving it, if that's given
    """

    def __init__(self, enclosure: Enclosure, name: str, A: Quantity | float, epsilon: float | None,
                 T: Quantity | float | None, q: Quantity | float | None) -> None:
        self.enclosure = enclosure
        self.name = name
        self.A = A
        self.epsilon = epsilon
        self.T_given = T
        self.q_given = q
        self._given = {}

    @property
    def T(self) -> Quantity:
        """Its temperature: the one given, or the one found from its
        radiosity and its net rate
        """
        return self.enclosure.T[self.name]

    @property
    def q(self) -> Quantity:
        """The net radiation leaving it, in W; negative when it gains"""
        return self.enclosure.q[self.name]

    @property
    def J(self) -> Quantity:
        """Its radiosity, in W/m²"""
        return self.enclosure.J[self.name]

    def __repr__(self):
        given = (f"T={self.T_given:g} K" if self.T_given is not None else f"q={self.q_given:g} W")
        epsilon = "" if self.epsilon is None else f", epsilon={self.epsilon:g}"
        return f"Surface({self.name!r}, A={self.A:g} m², {given}{epsilon})"


class Enclosure:
    """Surfaces that exchange radiation with one another and with nothing
    else::

        room = kj.radiation.Enclosure()
        room.surface("heater", A=A_1, epsilon=0.9, T=T_1)
        room.surface("wall", A=A_2, epsilon=0.8, T=T_2)
        room.surface("insulated", A=A_3, q=0)
        room.view_factor("heater", "wall", 0.4)
        room.solve()
        room.q["heater"]

    The surfaces are diffuse and gray. ``surfaces`` has them, by name.
    """

    def __init__(self) -> None:
        self.surfaces = {}
        self._F = {}  # (i, j) -> view factor, as given
        self._F_given = {}  # the same with its uncertainty
        self._solution = None
        self._kept = None
        self._rules = None  # how the view factors follow from the ones given

    # ------------------------------------------------------------ building

    @_once.builds
    def surface(self, name: str, A: Quantity | float, epsilon: float | None = None, T: Quantity | float | None = None,
                q: Quantity | float | None = None) -> Surface:
        """Add a surface, with its temperature or its net radiation rate::

            room = kj.radiation.Enclosure()
            room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))    # held at 500 K
            room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
            room.surface("insulated", A=Quantity(2, "m^2"), q=0)        # reradiating: it needs no emissivity
            room.surfaces["wall"]           # Surface('wall', A=1 m², T=300 K, epsilon=0.8)

        :param name: its name
        :param A: its area
        :param epsilon: its emissivity; not needed with ``q=0``
        :param T: its temperature
        :param q: in place of `T`, the net radiation leaving it, in W; 0 for
            a reradiating surface
        :returns: the surface
        """
        if name in self.surfaces:
            raise ValueError(f"the enclosure already has a surface {name!r}")
        if (T is None) == (q is None):
            raise TypeError(f"surface {name!r}: give its temperature T or its net radiation rate q"
                            + ("" if T is None else ", not both"))
        given = {"A": A, "epsilon": epsilon, "T": T, "q": q}
        A = _magnitude(A, "m^2", f"the area of {name!r}")
        if A <= 0:
            raise ValueError(f"surface {name!r}: its area must be positive")
        if epsilon is not None:
            epsilon = _magnitude(epsilon, "", f"the emissivity of {name!r}")
            if not 0 < epsilon <= 1:
                raise ValueError(f"surface {name!r}: its emissivity must be above 0 and at most 1")
        T = None if T is None else _temperature(T, f"the temperature of {name!r}")
        q = None if q is None else _magnitude(q, "W", f"the net radiation rate of {name!r}")
        if epsilon is None and not (q is not None and q == 0):
            raise TypeError(f"surface {name!r}: give its emissivity (only a reradiating surface, q=0, needs none)")
        found = Surface(self, name, A, epsilon, T, q)
        found._given = given
        self.surfaces[name] = found
        self._solution = None
        return found

    @_once.builds
    def view_factor(self, i: str, j: str, F: float) -> Enclosure:
        """Set the view factor from one surface to another

        The ones you don't give are found from the ones you do, by reciprocity
        and by each surface's factors adding to 1::

            room = kj.radiation.Enclosure()
            room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))
            room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
            room.surface("insulated", A=Quantity(2, "m^2"), q=0)
            room.view_factor("heater", "wall", 0.4)
            room.F          # all nine: wall to heater 0.4 by reciprocity, heater to insulated 0.6 by summation

        :param i: the surface the radiation leaves, by name
        :param j: the surface it reaches, by name
        :param F: the view factor
        :returns: the enclosure
        """
        for name in (i, j):
            if name not in self.surfaces:
                raise KeyError(f"the enclosure has no surface {name!r}; it has {', '.join(self.surfaces) or 'none'}")
        given, F = F, _magnitude(F, "", f"the view factor from {i!r} to {j!r}")
        if not 0 <= F <= 1:
            raise ValueError(f"the view factor from {i!r} to {j!r} must be between 0 and 1, not {F:g}")
        self._F[(i, j)] = F
        self._F_given[(i, j)] = given
        self._solution = None
        return self

    # ------------------------------------------------------------ view factors

    @property
    def F(self) -> Quantity:
        """Every view factor, as an array in the order the surfaces were
        added: those given, and those found from them

        :raises ValueError: if some can't be found, or the ones given don't
            add up
        """
        if self._solution is not None:
            return self._results()["F"]
        F = self._view_factors()
        given = self._as_given()
        if not _uncertainty.tracking() or not _uncertainty.tracked_in(given):
            return Quantity(F, "")
        found = _tools.propagated(lambda given: Quantity(self._moved_factors(given), ""), given, what="the enclosure")
        return _uncertainty.attach(Quantity(F, ""), _uncertainty.spread_of(found))

    def _view_factors(self):
        """Every view factor, as numbers, once they've been checked"""
        names = list(self.surfaces)
        n = len(names)
        A = np.array([self.surfaces[name].A for name in names])
        F, _ = self._completed(A, self._F)
        if np.isnan(F).any():
            pairs = [f"{names[a]} → {names[b]}" for a in range(n) for b in range(n) if np.isnan(F[a, b])]
            raise ValueError("these view factors aren't given and don't follow from reciprocity and "
                             "summation: " + ", ".join(pairs))
        sums = F.sum(axis=1)
        for a in range(n):
            if not np.isclose(sums[a], 1, atol=1e-6):
                raise ValueError(f"the view factors from {names[a]!r} add to {_digits.as_text(sums[a], 6)}, not 1: "
                                 "an enclosure's surfaces see only one another")
        for a in range(n):
            for b in range(a + 1, n):
                if not np.isclose(A[a] * F[a, b], A[b] * F[b, a], rtol=1e-6, atol=1e-12):
                    raise ValueError(f"the view factors between {names[a]!r} and {names[b]!r} break "
                                     f"reciprocity: A F is {_digits.as_text(A[a] * F[a, b], 6)} one way, "
                                     f"{_digits.as_text(A[b] * F[b, a], 6)} the other")
        return F

    def _completed(self, A, given, flat=True):
        """``(F, rules)``: the view factors `given` with those that follow
        from them, and how each of those was found, in order

        :param A: the areas
        :param given: the view factors given, by the two surfaces' names
        :param flat: whether a surface whose factor to itself is all that's
            in the way is taken to see none of itself
        """
        index = {name: k for k, name in enumerate(self.surfaces)}
        n = len(index)
        F = np.full((n, n), np.nan)
        for (i, j), value in given.items():
            F[index[i], index[j]] = value
        rules = []
        while True:
            changed = True
            while changed:
                changed = False
                for a in range(n):
                    for b in range(n):
                        if np.isnan(F[a, b]) and not np.isnan(F[b, a]):
                            F[a, b] = A[b] * F[b, a] / A[a]
                            rules.append(("reciprocity", a, b))
                            changed = True
                for a in range(n):
                    missing = np.isnan(F[a])
                    if missing.sum() == 1:
                        F[a, missing] = 1 - np.nansum(F[a])
                        rules.append(("summation", a, int(np.flatnonzero(missing)[0])))
                        changed = True
            # stuck: the surface with the fewest unknowns that may see
            # itself sees none of itself, as a flat or convex surface
            open_rows = [k for k in range(n) if np.isnan(F[k, k])]
            if not flat or not open_rows or not np.isnan(F).any():
                return F, rules
            k = min(open_rows, key=lambda k: np.isnan(F[k]).sum())
            F[k, k] = 0.0
            rules.append(("flat", k, k))

    def _moved_factors(self, given):
        """Every view factor where the areas and the view factors are
        `given`: the ones found are found again by the same rules

        A view factor that was given and that follows from those given
        before it is found from them too: they can't all change by
        themselves and still add to 1.
        """
        if self._rules is None:
            A = np.array([surface.A for surface in self.surfaces.values()])
            first = {}
            index = {name: k for k, name in enumerate(self.surfaces)}
            for (i, j), value in self._F.items():
                if np.isnan(self._completed(A, first, flat=False)[0][index[i], index[j]]):
                    first[i, j] = value
            self._rules = [(index[i], index[j], list(self._F).index((i, j))) for i, j in first], self._completed(A, first)[1]
        chosen, rules = self._rules
        A = [_magnitude(surface["A"], "m^2", "an area") for surface in given["surfaces"]]
        F = np.full((len(A), len(A)), np.nan)
        for a, b, k in chosen:
            F[a, b] = _magnitude(given["F"][k], "", "a view factor")
        for rule, a, b in rules:
            F[a, b] = A[b]*F[b, a]/A[a] if rule == "reciprocity" else 0.0 if rule == "flat" else 1 - np.nansum(F[a])
        return F

    def _as_given(self):
        """Everything the solution depends on, as it was given"""
        self._rules = None
        return {"surfaces": [surface._given for surface in self.surfaces.values()], "F": list(self._F_given.values())}

    # ------------------------------------------------------------ solving

    def solve(self) -> Enclosure:
        """Find each surface's radiosity and net radiation rate, and the
        temperature of each surface that was given its rate::

            room = kj.radiation.Enclosure()
            room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))
            room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
            room.surface("insulated", A=Quantity(2, "m^2"), q=0)
            room.view_factor("heater", "wall", 0.4)
            room.solve()
            room.q["heater"]            # 1723.6 W leaves the heater
            room.T["insulated"]         # 439.79 K

        :returns: the enclosure
        """
        if len(self.surfaces) < 2:
            raise ValueError("an enclosure needs two surfaces or more")
        surfaces = list(self.surfaces.values())
        self._solution = self._network(surfaces, self._view_factors())
        self._kept = None
        _sources.record_software("NumPy", "solving equations")
        return self

    def _network(self, S, F):
        """The results, as numbers by what they are, for the surfaces `S`
        and the view factors `F`"""
        n = len(S)
        A = np.array([s.A for s in S])
        M = np.zeros((n, n))
        rhs = np.zeros(n)
        for a, s in enumerate(S):
            exchange = A[a] * F[a]  # (J_a - J_b) A_a F_ab to each b
            if s.T_given is not None and s.epsilon == 1:
                M[a, a] = 1.0
                rhs[a] = SIGMA * s.T_given**4
                continue
            M[a] += -exchange
            M[a, a] += exchange.sum()
            if s.T_given is not None:
                # (E_b - J)/R_s = sum of (J_a - J_b) A_a F_ab
                conductance = s.epsilon * A[a] / (1 - s.epsilon)
                M[a, a] += conductance
                rhs[a] = conductance * SIGMA * s.T_given**4
            else:
                rhs[a] = s.q_given
        if all(s.T_given is None for s in S):
            raise ValueError("give at least one surface's temperature: net rates alone don't fix the temperatures")
        try:
            J = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            raise ValueError("the radiation network has no single solution: a surface may see nothing") from None
        q = np.array([s.q_given if s.q_given is not None else A[a] * (F[a] * (J[a] - J)).sum()
                      for a, s in enumerate(S)])
        T = np.empty(n)
        for a, s in enumerate(S):
            if s.T_given is not None:
                T[a] = s.T_given
                continue
            E_b = J[a] if (s.epsilon is None or s.epsilon == 1) else J[a] + s.q_given * (1 - s.epsilon) / (s.epsilon * A[a])
            if E_b <= 0:
                raise ValueError(f"surface {s.name!r}: no temperature gives its net rate of {s.q_given:g} W")
            T[a] = (E_b / SIGMA) ** 0.25
        return {"T": T, "q": q, "J": J, "F": F, "exchange": A[:, np.newaxis]*F*(J[:, np.newaxis] - J)}

    def _again(self, given):
        """The results where the surfaces and the view factors are `given`"""
        surfaces = [Surface(self, name, *_numbers(name, **values)) for name, values in zip(self.surfaces, given["surfaces"])]
        if any(s.A <= 0 or s.epsilon is not None and not 0 < s.epsilon <= 1 for s in surfaces):
            raise ValueError("its uncertainty takes an area or an emissivity out of its range")
        found = self._network(surfaces, self._moved_factors(given))
        return {name: Quantity(value, _UNITS[name]) for name, value in found.items()}

    def _results(self):
        """The results, with the uncertainty of what was given: kept from the
        last time, unless the settings have changed"""
        if self._solution is None:
            self.solve()
        settings = _uncertainty.tracking(), _uncertainty.correlations(), _uncertainty.drawing()
        if self._kept is None or self._kept[0] != settings:
            results = {name: Quantity(value, _UNITS[name]) for name, value in self._solution.items()}
            given = self._as_given()
            if _uncertainty.tracking() and _uncertainty.tracked_in(given):
                found = _tools.propagated(self._again, given, what="the enclosure")
                # one that follows from the others can have been given to fewer digits than it's found again with
                results = {name: _uncertainty.attach(value, _uncertainty.spread_of(found[name]))
                           for name, value in results.items()}
            self._kept = settings, results
        return self._kept[1]

    def _by_name(self, name):
        return dict(zip(self.surfaces, self._results()[name]))

    @property
    def T(self) -> dict[str, Quantity]:
        """Each surface's temperature, by name"""
        return self._by_name("T")

    @property
    def q(self) -> dict[str, Quantity]:
        """The net radiation leaving each surface, in W, by name"""
        return self._by_name("q")

    @property
    def J(self) -> dict[str, Quantity]:
        """Each surface's radiosity, in W/m², by name"""
        return self._by_name("J")

    def exchange(self, i: str, j: str) -> Quantity:
        """The net radiation from one surface to another: A_i F_ij (J_i − J_j)

        Where the 1723.6 W that leaves a heater goes::

            room = kj.radiation.Enclosure()
            room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))
            room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
            room.surface("insulated", A=Quantity(2, "m^2"), q=0)
            room.view_factor("heater", "wall", 0.4)
            room.solve()
            room.exchange("heater", "wall")         # 984.91 W, straight to the wall
            room.exchange("heater", "insulated")    # 738.68 W, which the insulated surface passes on to the wall

        :param i: the surface it leaves, by name
        :param j: the surface it reaches, by name
        :returns: the net rate, in W
        """
        for name in (i, j):
            if name not in self.surfaces:
                raise KeyError(f"the enclosure has no surface {name!r}; it has {', '.join(self.surfaces) or 'none'}")
        names = list(self.surfaces)
        return self._results()["exchange"][names.index(i), names.index(j)]

    # ------------------------------------------------------------ showing

    def _rows(self):
        """Each surface's name, area, emissivity, temperature, net rate and
        radiosity, as they're shown"""
        def text(value, units, plain):
            exact = _uncertainty.spread_of(value) is None or not _uncertainty.tracking()
            return plain(_magnitude(value, units, "")) if exact else _tools.shown_number(value, units)
        T, q, J = self.T, self.q, self.J
        return [(name, text(s._given["A"], "m^2", lambda A: _digits.as_text(A, 4)),
                 "–" if s.epsilon is None else text(s._given["epsilon"], "", lambda epsilon: _digits.as_text(epsilon, 3)),
                 text(T[name], "K", lambda T: _digits.to_places(T, 2)),
                 text(q[name], "W", lambda q: _digits.as_text(q, 5)),
                 text(J[name], "W/m^2", lambda J: _digits.as_text(J, 5))) for name, s in self.surfaces.items()]

    def __repr__(self):
        return f"Enclosure({len(self.surfaces)} surfaces: {', '.join(self.surfaces)})"

    def table(self) -> str:
        """The surfaces and their solution, as text to print::

            room = kj.radiation.Enclosure()
            room.surface("heater", A=Quantity(1, "m^2"), epsilon=0.9, T=Quantity(500, "K"))
            room.surface("wall", A=Quantity(1, "m^2"), epsilon=0.8, T=Quantity(300, "K"))
            room.surface("insulated", A=Quantity(2, "m^2"), q=0)
            room.view_factor("heater", "wall", 0.4)
            room.solve()
            print(room.table())     # a row for each surface: its area, emissivity, temperature, net rate and radiosity

        :returns: the text, a line of headings and a line for each surface
        """
        rows = [("surface", "A (m²)", "ε", "T (K)", "q (W)", "J (W/m²)"), *self._rows()]
        widths = [max(least, *(len(row[column]) for row in rows)) for column, least in enumerate((12, 9, 6, 9, 11, 11))]
        return "\n".join(" ".join(f"{text:{'<' if column == 0 else '>'}{widths[column]}}" for column, text in enumerate(row))
                         for row in rows)

    def _repr_html_(self):
        if self._solution is None:
            return None
        rows = "".join(
            f"<tr>{''.join(f'<td>{text}</td>' for text in row)}</tr>" for row in self._rows())
        return ("<table><thead><tr><th>surface</th><th>A (m²)</th><th>ε</th><th>T (K)</th>"
                f"<th>q (W)</th><th>J (W/m²)</th></tr></thead><tbody>{rows}</tbody></table>")


# ------------------------------------------------------------- polygons

def _is_quantity(value):
    return hasattr(value, "to") and hasattr(value, "magnitude")


def _corners(polygon, which):
    """A polygon's corners as rows of x, y, z, and the units they're in
    (None for plain numbers)"""
    units = None
    if _is_quantity(polygon):
        units, points = polygon.units, np.asarray(polygon.magnitude, dtype=float)
    else:
        rows, with_units = [], set()
        for row in polygon:
            if _is_quantity(row):
                units = units or row.units
                rows.append(np.asarray(row.to(units).magnitude, dtype=float))
                with_units.add(True)
                continue
            values = []
            for value in row:
                if _is_quantity(value):
                    units = units or value.units
                    value = value.to(units).magnitude
                    with_units.add(True)
                else:
                    with_units.add(False)
                values.append(float(value))
            rows.append(values)
        if len(with_units) > 1:
            raise TypeError(f"polygon {which}: give every coordinate with units or none of them")
        try:
            points = np.array(rows, dtype=float)
        except ValueError:
            points = np.empty((0, 0))
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError(f"polygon {which}: give its corners in order, three or more, each as (x, y, z)")
    if units is not None:
        try:
            points = points*float(Quantity(1, units).to("m").magnitude)
        except Exception:
            raise ValueError(f"polygon {which}: its corners must be lengths, not {units}") from None
    return points, units


def rectangle(corner: Sequence | Quantity, side_1: Sequence | Quantity, side_2: Sequence | Quantity) -> Any:
    """The four corners of a rectangle, or of any parallelogram, from one
    corner and the two sides that leave it::

        wall = kj.radiation.rectangle((0, 0, 0), (0, 3, 0), (0, 0, 2.5))

    :param corner: a corner, as ``(x, y, z)``
    :param side_1: one side that leaves it, as ``(x, y, z)``
    :param side_2: the other side that leaves it
    :returns: the four corners in order, as :func:`view_factor` and
        :func:`area` take a polygon
    """
    found = _tools.propagated(_rectangle, corner, side_1, side_2, what="a rectangle")
    return found if _is_quantity(found) else [tuple(float(x) for x in point) for point in found]


def _rectangle(corner, side_1, side_2):
    """A rectangle's corners as rows of x, y, z: a quantity where it was
    given with units, and an array otherwise"""
    units = None
    if any(_is_quantity(v) for v in (corner, side_1, side_2)):
        units = next(v for v in (corner, side_1, side_2) if _is_quantity(v)).units
        try:
            corner, side_1, side_2 = (np.asarray(v.to(units).magnitude, dtype=float) for v in (corner, side_1, side_2))
        except AttributeError:
            raise TypeError("rectangle: give the corner and both sides with units, or none of them") from None
    elif any(_is_quantity(x) for v in (corner, side_1, side_2) for x in v):
        units = next(x for v in (corner, side_1, side_2) for x in v if _is_quantity(x)).units
        try:
            corner, side_1, side_2 = (np.array([float(x.to(units).magnitude) for x in v]) for v in (corner, side_1, side_2))
        except AttributeError:
            raise TypeError("rectangle: give every coordinate with units, or none of them") from None
    else:
        corner, side_1, side_2 = (np.asarray(v, dtype=float) for v in (corner, side_1, side_2))
    points = np.array([corner, corner + side_1, corner + side_1 + side_2, corner + side_2])
    return points if units is None else Quantity(points, units)


def area(polygon: Sequence | Quantity) -> Quantity | float:
    """The area of a flat polygon::

        floor = kj.radiation.rectangle((0, 0, 0), (4, 0, 0), (0, 3, 0))
        kj.radiation.area(floor)            # 12.0
        gable = Quantity([(0, 0, 3), (8, 0, 3), (4, 0, 5)], "m")       # a triangle, 8 m wide and 2 m high
        kj.radiation.area(gable)            # 8 m²

    :param polygon: its corners in order, each as ``(x, y, z)``: quantities of length, or plain numbers in one unit
    :returns: the area: in m² when the corners have units, and otherwise
        a number in the corners' unit squared
    :raises ValueError: when the corners aren't in one plane
    """
    points, _ = _corners(polygon, "")
    centered = points - points.mean(axis=0)
    vector = _view_factors._newell(centered)
    # a corner may be out of the plane by a millionth of the polygon's size, as for a view factor
    if np.abs(centered @ vector).max() > 1e-6*np.abs(centered).max()*np.linalg.norm(vector):
        raise ValueError("the polygon isn't flat: its corners aren't in one plane")
    _sources.record_software("NumPy", "linear algebra")
    return _tools.propagated(_area, polygon, what="an area")


def _area(polygon):
    points, units = _corners(polygon, "")
    A = float(np.linalg.norm(_view_factors._newell(points - points.mean(axis=0))))
    return A if units is None else Quantity(A, "m^2")


def view_factor(i: Sequence | Quantity, j: Sequence | Quantity) -> Quantity | float:
    """The view factor from one flat polygon to another: the fraction of
    the radiation leaving the first, diffusely, that reaches the second::

        floor = kj.radiation.rectangle((0, 0, 0), (4, 0, 0), (0, 3, 0))
        window = [(0, 1, 1), (0, 2, 1), (0, 2, 2), (0, 1, 2)]
        F = kj.radiation.view_factor(floor, window)

    The polygons can be anywhere: parallel, at an angle, touching along an
    edge, of different shapes.

    - Each polygon faces the side the other's center is on. A part of
      either that's behind the other's plane sees nothing of it and is left
      out, though the factor is still for the whole of the first.
    - Nothing is taken to be in the way. A third surface that blocks part
      of the view isn't accounted for.
    - Reciprocity holds: ``area(i)*view_factor(i, j)`` equals
      ``area(j)*view_factor(j, i)``.

    For rectangles in parallel or perpendicular planes, the formulas
    ``view_factor_3d`` and ``view_factor_rectangles`` give the same numbers
    in closed form.

    :param i: the polygon the radiation leaves: its corners in order,
        three or more, each as ``(x, y, z)``, with units of length or as
        plain numbers in one unit
    :param j: the polygon it reaches
    :returns: the view factor: a dimensionless quantity when the corners
        have units, with the uncertainty theirs give it, and otherwise a
        number
    """
    F = _polygons_factor({"i": i, "j": j})
    _sources.record_software("NumPy", "view factors")
    _sources.record_software("SciPy", "view factors")
    if _uncertainty.tracking() and _uncertainty.slow() and _uncertainty.tracked_in(i, j):
        # a corner moved by its uncertainty can take its polygon a little out of its plane
        return _tools.followed(lambda moved: _polygons_factor(moved, bent=True), {"i": i, "j": j}, what="a view factor")
    return F


def _polygons_factor(polygons, bent=False):
    points_i, units_i = _corners(polygons["i"], "i")
    points_j, units_j = _corners(polygons["j"], "j")
    if (units_i is None) != (units_j is None):
        raise TypeError("give both polygons' corners with units, or neither's")
    F, _, _ = _view_factors.polygons(points_i, points_j, bent)
    return F if units_i is None else Quantity(F, "")


def _temperature(value, what):
    if hasattr(value, "to"):
        try:
            T = float(value.to("K").magnitude)
        except Exception as error:
            raise ValueError(f"{what} must be a temperature ({error})") from None
    else:
        T = float(value)
    if T <= 0:
        raise ValueError(f"{what} must be above absolute zero")
    return T
