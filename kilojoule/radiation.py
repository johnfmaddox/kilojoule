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
"""

import logging

import numpy as np

from .units import Quantity

logger = logging.getLogger(__name__)

__all__ = ["Enclosure", "Surface"]

SIGMA = 5.670374419e-8  # W/m^2/K^4


def _magnitude(value, units, what):
    """`value` as a float in `units`; a plain number is taken to be in them"""
    if hasattr(value, "to"):
        try:
            return float(value.to(units).magnitude)
        except Exception as error:
            raise ValueError(f"{what} must be in {units} or units that convert ({error})") from None
    return float(value)


class Surface:
    """A surface of an :class:`Enclosure`: what :meth:`Enclosure.surface`
    returns. After a solve, :attr:`T`, :attr:`q` and :attr:`J` are its
    temperature, net radiation leaving it and radiosity."""

    def __init__(self, enclosure, name, A, epsilon, T, q):
        self.enclosure = enclosure
        self.name = name
        self.A = A
        self.epsilon = epsilon
        self.T_given = T
        self.q_given = q

    @property
    def T(self):
        """Its temperature: given, or found from its radiosity and net rate"""
        return self.enclosure.T[self.name]

    @property
    def q(self):
        """The net radiation leaving it (W); negative: it gains"""
        return self.enclosure.q[self.name]

    @property
    def J(self):
        """Its radiosity (W/m²)"""
        return self.enclosure.J[self.name]

    def __repr__(self):
        given = (f"T={self.T_given:g} K" if self.T_given is not None else f"q={self.q_given:g} W")
        epsilon = "" if self.epsilon is None else f", epsilon={self.epsilon:g}"
        return f"Surface({self.name!r}, A={self.A:g} m², {given}{epsilon})"


class Enclosure:
    """Surfaces exchanging radiation with one another and nothing else
    (see the module's notes)"""

    def __init__(self):
        self.surfaces = {}
        self._F = {}  # (i, j) -> view factor, as given
        self._solution = None

    # ------------------------------------------------------------ building

    def surface(self, name, A, epsilon=None, T=None, q=None):
        """Add a surface `name` of area `A` and emissivity `epsilon`, with
        its temperature `T` or its net radiation rate `q` (W, leaving it;
        ``q=0`` for a reradiating surface, whose emissivity isn't needed)"""
        if name in self.surfaces:
            raise ValueError(f"the enclosure already has a surface {name!r}")
        if (T is None) == (q is None):
            raise TypeError(f"surface {name!r}: give its temperature T or its net radiation rate q, not both")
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
        self.surfaces[name] = found
        self._solution = None
        return found

    def view_factor(self, i, j, F):
        """Set the view factor from surface `i` to surface `j`"""
        for name in (i, j):
            if name not in self.surfaces:
                raise KeyError(f"the enclosure has no surface {name!r}; it has {', '.join(self.surfaces) or 'none'}")
        F = _magnitude(F, "", f"the view factor from {i!r} to {j!r}")
        if not 0 <= F <= 1:
            raise ValueError(f"the view factor from {i!r} to {j!r} must be between 0 and 1, not {F:g}")
        self._F[(i, j)] = F
        self._solution = None
        return self

    # ------------------------------------------------------------ view factors

    @property
    def F(self):
        """The view factors, every one: a 2-D array in the order the
        surfaces were added, the ones not given found by reciprocity and
        summation

        :raises ValueError: if some can't be found, or the given ones
            don't add up
        """
        names = list(self.surfaces)
        n = len(names)
        index = {name: k for k, name in enumerate(names)}
        A = np.array([self.surfaces[name].A for name in names])
        F = np.full((n, n), np.nan)
        for (i, j), value in self._F.items():
            F[index[i], index[j]] = value
        while True:
            changed = True
            while changed:
                changed = False
                for a in range(n):
                    for b in range(n):
                        if np.isnan(F[a, b]) and not np.isnan(F[b, a]):
                            F[a, b] = A[b] * F[b, a] / A[a]
                            changed = True
                for a in range(n):
                    missing = np.isnan(F[a])
                    if missing.sum() == 1:
                        F[a, missing] = 1 - np.nansum(F[a])
                        changed = True
            # stuck: the surface with the fewest unknowns that may see
            # itself sees none of itself, as a flat or convex surface
            open_rows = [k for k in range(n) if np.isnan(F[k, k])]
            if not open_rows or not np.isnan(F).any():
                break
            k = min(open_rows, key=lambda k: np.isnan(F[k]).sum())
            F[k, k] = 0.0
        if np.isnan(F).any():
            pairs = [f"{names[a]} → {names[b]}" for a in range(n) for b in range(n) if np.isnan(F[a, b])]
            raise ValueError("these view factors aren't given and don't follow from reciprocity and "
                             "summation: " + ", ".join(pairs))
        sums = F.sum(axis=1)
        for a in range(n):
            if not np.isclose(sums[a], 1, atol=1e-6):
                raise ValueError(f"the view factors from {names[a]!r} add to {sums[a]:.6g}, not 1: "
                                 "an enclosure's surfaces see only one another")
        for a in range(n):
            for b in range(a + 1, n):
                if not np.isclose(A[a] * F[a, b], A[b] * F[b, a], rtol=1e-6, atol=1e-12):
                    raise ValueError(f"the view factors between {names[a]!r} and {names[b]!r} break "
                                     f"reciprocity: A F is {A[a] * F[a, b]:.6g} one way, "
                                     f"{A[b] * F[b, a]:.6g} the other")
        return F

    # ------------------------------------------------------------ solving

    def solve(self):
        """Find each surface's radiosity, net radiation rate and the
        temperature of each surface given its rate; returns the enclosure"""
        names = list(self.surfaces)
        n = len(names)
        if n < 2:
            raise ValueError("an enclosure needs two surfaces or more")
        F = self.F
        S = [self.surfaces[name] for name in names]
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
        self._solution = (names, T, q, J)
        return self

    def _solved(self):
        if self._solution is None:
            self.solve()
        return self._solution

    @property
    def T(self):
        """Each surface's temperature, by name"""
        names, T, _, _ = self._solved()
        return {name: Quantity(value, "K") for name, value in zip(names, T)}

    @property
    def q(self):
        """The net radiation leaving each surface (W), by name"""
        names, _, q, _ = self._solved()
        return {name: Quantity(value, "W") for name, value in zip(names, q)}

    @property
    def J(self):
        """Each surface's radiosity (W/m²), by name"""
        names, _, _, J = self._solved()
        return {name: Quantity(value, "W/m^2") for name, value in zip(names, J)}

    def exchange(self, i, j):
        """The net radiation from surface `i` to surface `j` (W):
        ``A_i F_ij (J_i - J_j)``"""
        names, _, _, J = self._solved()
        a, b = names.index(i), names.index(j)
        return Quantity(self.surfaces[i].A * self.F[a, b] * (J[a] - J[b]), "W")

    # ------------------------------------------------------------ showing

    def _rows(self):
        names, T, q, J = self._solved()
        return [(name, self.surfaces[name], T[k], q[k], J[k]) for k, name in enumerate(names)]

    def __repr__(self):
        return f"Enclosure({len(self.surfaces)} surfaces: {', '.join(self.surfaces)})"

    def table(self):
        """The surfaces and their solution, as text"""
        lines = [f"{'surface':<12} {'A (m²)':>9} {'ε':>6} {'T (K)':>9} {'q (W)':>11} {'J (W/m²)':>11}"]
        for name, s, T, q, J in self._rows():
            epsilon = "–" if s.epsilon is None else f"{s.epsilon:.3g}"
            lines.append(f"{name:<12} {s.A:>9.4g} {epsilon:>6} {T:>9.2f} {q:>11.5g} {J:>11.5g}")
        return "\n".join(lines)

    def _repr_html_(self):
        if self._solution is None:
            return None
        rows = "".join(
            f"<tr><td>{name}</td><td>{s.A:.4g}</td><td>{'–' if s.epsilon is None else f'{s.epsilon:.3g}'}</td>"
            f"<td>{T:.2f}</td><td>{q:.5g}</td><td>{J:.5g}</td></tr>"
            for name, s, T, q, J in self._rows())
        return ("<table><thead><tr><th>surface</th><th>A (m²)</th><th>ε</th><th>T (K)</th>"
                f"<th>q (W)</th><th>J (W/m²)</th></tr></thead><tbody>{rows}</tbody></table>")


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
