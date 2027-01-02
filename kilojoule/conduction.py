"""Two-dimensional conduction by finite differences: ``kj.conduction.Grid``

A :class:`Grid` is a rectangle of material divided into square elements
``dx`` on a side, with a node at each corner. Each element passes heat
along its four edges, ``k*(dx/2)/dx = k/2`` per unit depth on each, so a
node inside the material links to each neighbor with ``k`` and a node on
a surface to its neighbors along the surface with ``k/2``: the energy
balances of Bergman's Table 4.2, for every node at once
(``kj.formulas.finite_difference_node`` gives them one at a time). An
element's heat capacity and heat generation go a quarter to each corner.

Material can be removed (a flue, a notch), and an element's properties
changed, by region. A surface is any edge of an element with no element
on its other side; it's insulated unless given a temperature, convection
or a heat flux. ::

    grid = kj.conduction.Grid(width=W_o, height=W_o, dx=Quantity(50, 'mm'), k=k)
    grid.remove(lambda x, y: (abs(x - W_o/2) < W_i/2) & (abs(y - W_o/2) < W_i/2))
    flue = grid.fix(T_flue, "inside")
    outside = grid.fix(T_out, "outside")
    grid.solve()
    flue.heat_rate        # into the material, per unit depth (W/m)

Heat rates are per unit depth (W/m), positive into the material.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _once, styles
from ._tools import said
from ._uncertainty import _digits
from .references import _sources
from .units import Quantity
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

__all__ = ["Grid", "Boundary", "Transient"]

#: the names a surface's side can be given by
SIDES = ("left", "right", "bottom", "top", "outside", "inside")


def _si(value, units, what):
    """`value` as a float or array in `units`; a plain number is taken to
    be in them"""
    if hasattr(value, "to"):
        try:
            return np.asarray(value.to(units).magnitude, dtype=float)
        except Exception as error:
            raise ValueError(f"{what} must be in {units} or units that convert ({error})") from None
    return np.asarray(value, dtype=float)


def _kelvin(value, what):
    if hasattr(value, "to"):
        try:
            return float(value.to("K").magnitude)
        except Exception as error:
            raise ValueError(f"{what} must be a temperature ({error})") from None
    return float(value)


@dataclass
class Boundary:
    """A boundary condition on a :class:`Grid`: what :meth:`Grid.fix`,
    :meth:`Grid.convection` and :meth:`Grid.heat_flux` give back

    After the grid is solved, :attr:`heat_rate` is the heat the boundary
    passes into the material. A wall 20 cm thick, held at 100 °C on its
    left side and at 20 °C on its right::

        grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                  dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
        hot = grid.fix(Quantity(100, "degC"), "left")       # a Boundary
        cold = grid.fix(Quantity(20, "degC"), "right")
        grid.solve()
        hot.heat_rate       # 60 W/m, into the material
        cold.heat_rate      # -60 W/m: the same heat leaves on the right

    :ivar grid: the grid it's on
    :ivar kind: what it is: a fixed temperature, convection, or a heat
        flux
    :ivar where: the nodes or surfaces it's on, as it was given
    :ivar values: its values, such as the coefficient and the fluid's
        temperature
    """

    grid: "Grid" = field(repr=False)
    kind: str
    where: object
    values: dict

    @property
    def heat_rate(self) -> Quantity:
        """The heat this boundary passes into the material, per unit depth
        (W/m), at the latest solution; negative when it leaves
        """
        return self.grid.heat_rate(self)


@dataclass
class Transient:
    """Temperatures in time, as :meth:`Grid.transient` gives them

    A wall at 20 °C, with gas at 260 °C on its right side for two hours::

        grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                  dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"),
                                  rho=Quantity(2000, "kg/m^3"), c_p=Quantity(850, "J/kg/K"))
        grid.convection(Quantity(35, "W/m^2/K"), Quantity(260, "degC"), "right")
        result = grid.transient(Quantity(20, "degC"), dt=Quantity(1, "min"), t_end=Quantity(2, "hr"))
        result.t[-1]            # 7200 s, the last of the 121 times
        result.T.shape          # (121, 11, 21): at each time, 11 rows of nodes along y and 21 along x
        result.T[-1].max()      # 194.84 °C, the hottest node at the end

    :ivar t: the times
    :ivar T: the nodes' temperatures at each time: ``T[n][j, i]`` is the
        temperature at ``x[i]``, ``y[j]`` at time ``t[n]``
    :ivar grid: the grid
    """

    t: object
    T: object
    grid: "Grid" = field(repr=False)

    def __repr__(self):
        return (f"Transient({len(self.t)} times from {said(self.t[0])} to {said(self.t[-1])}, "
                f"{self.grid.nx + 1} x {self.grid.ny + 1} nodes)")

    def at(self, i: int, j: int) -> Quantity:
        """One node's temperature at every time

        The middle of the side that gas at 260 °C heats, on a wall that
        starts at 20 °C::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"),
                                      rho=Quantity(2000, "kg/m^3"), c_p=Quantity(850, "J/kg/K"))
            grid.convection(Quantity(35, "W/m^2/K"), Quantity(260, "degC"), "right")
            result = grid.transient(Quantity(20, "degC"), dt=Quantity(1, "min"), t_end=Quantity(2, "hr"))
            surface = result.at(20, 5)      # the node at x[20] = 20 cm, y[5] = 5 cm
            surface[60]                     # 174.62 °C after an hour, when result.t[60] is 3600 s
            surface[-1]                     # 194.84 °C after two

        :param i: the node's place along x: it's at ``x[i]``
        :param j: the node's place along y: it's at ``y[j]``
        :returns: its temperatures, one for each time
        """
        return self.T[:, j, i]


class Grid:
    """A rectangle of material divided into square elements, for
    conduction in two dimensions by finite differences::

        grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                  dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
        grid.fix(Quantity(100, "degC"), "left")
        grid.convection(h, T_inf, "right")
        T = grid.solve()

    :attr:`x` and :attr:`y` are the nodes' coordinates, in `dx`'s units.
    The temperatures, :attr:`T`, are an array with ``T[j, i]`` at ``x[i]``,
    ``y[j]``, as Matplotlib's ``contourf(x, y, T)`` takes it, and ``nan``
    where there's no material.

    :param width: the rectangle's size along x
    :param height: its size along y. Each is a whole number of `dx`
    :param dx: the elements' size, which is the spacing of the nodes
    :param k: the material's thermal conductivity
    :param rho: its density, for :meth:`transient`
    :param c_p: its specific heat, for :meth:`transient`
    :param origin: where the lower left corner is, ``(x, y)`` (default:
        0, 0)
    """

    def __init__(self, width: Quantity, height: Quantity, dx: Quantity, k: Quantity, rho: Quantity | None = None,
                 c_p: Quantity | None = None, origin: tuple[Quantity, Quantity] | None = None) -> None:
        self._length_units = str(dx.units) if hasattr(dx, "units") else "m"
        self.dx = _si(dx, "m", "dx").item()
        if not self.dx > 0:
            raise ValueError("dx must be positive")
        counts = []
        for name, size in (("width", width), ("height", height)):
            n = _si(size, "m", name).item() / self.dx
            if abs(n - round(n)) > 1e-6 * max(1, n) or round(n) < 1:
                raise ValueError(f"the {name} must be a whole number of dx: it's {n:g} of them")
            counts.append(int(round(n)))
        self.nx, self.ny = counts  # elements
        x0, y0 = (0, 0) if origin is None else (_si(origin[0], "m", "origin").item(),
                                                 _si(origin[1], "m", "origin").item())
        self._x = x0 + self.dx * np.arange(self.nx + 1)
        self._y = y0 + self.dx * np.arange(self.ny + 1)
        shape = (self.ny, self.nx)
        self._solid = np.ones(shape, bool)
        self._k = np.full(shape, _si(k, "W/m/K", "k").item())
        self._rho = np.full(shape, np.nan if rho is None else _si(rho, "kg/m^3", "rho").item())
        self._c_p = np.full(shape, np.nan if c_p is None else _si(c_p, "J/kg/K", "c_p").item())
        self._q_dot = np.zeros(shape)
        self._boundaries = []
        self._temperature_units = None
        self._T = None  # K, nodes (ny+1, nx+1)

    # ------------------------------------------------------------ geometry

    @property
    def x(self) -> Quantity:
        """The nodes' x coordinates, in the units `dx` was given in"""
        return Quantity(self._x, "m").to(self._length_units)

    @property
    def y(self) -> Quantity:
        """The nodes' y coordinates, in the units `dx` was given in"""
        return Quantity(self._y, "m").to(self._length_units)

    def _length(self, values):
        return Quantity(values, "m").to(self._length_units)

    def _elements(self, where):
        """`where` (a function of x and y) at the elements' centers"""
        xc = (self._x[:-1] + self._x[1:]) / 2
        yc = (self._y[:-1] + self._y[1:]) / 2
        X, Y = np.meshgrid(xc, yc)
        return self._selected(where, X, Y, (self.ny, self.nx))

    def _selected(self, where, X, Y, shape):
        if where is None:
            return np.ones(shape, bool)
        chosen = where(self._length(X), self._length(Y))
        chosen = getattr(chosen, "magnitude", chosen)
        return np.broadcast_to(np.asarray(chosen, bool), shape).copy()

    @_once.builds
    def remove(self, where: Callable) -> Grid:
        """Take elements away, for a flue or a notch: their edges become
        surfaces

        A bar with its upper right quarter cut away, held at 100 °C on its
        left side and at 20 °C on the surfaces the cut left::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.remove(lambda x, y: (x > Quantity(10, "cm")) & (y > Quantity(5, "cm")))
            grid.nodes.sum()            # 181 of the 231 nodes are left
            cut = grid.fix(Quantity(20, "degC"), "inside")
            grid.fix(Quantity(100, "degC"), "left")
            T = grid.solve()
            T[8, 15]                    # nan °C: no material there
            cut.heat_rate               # -111.44 W/m: the heat that leaves through the cut's surfaces

        :param where: a function of x and y that's true at the centers of
            the elements to take away
        :returns: the grid
        """
        self._solid &= ~self._elements(where)
        self._T = None
        return self

    @_once.builds
    def material(self, where: Callable, k: Quantity | None = None, rho: Quantity | None = None,
                 c_p: Quantity | None = None) -> Grid:
        """Give some elements other properties, for a second material

        A wall whose right half conducts a third as well as its left half::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.material(lambda x, y: x > Quantity(10, "cm"), k=Quantity(0.5, "W/m/K"))
            grid.fix(Quantity(100, "degC"), "left")
            grid.fix(Quantity(20, "degC"), "right")
            T = grid.solve()
            T[5, 10]                    # 80 °C where the two materials meet
            grid.heat_rate("left")      # 30 W/m; the first material all the way across passes 60 W/m

        :param where: a function of x and y that's true at the centers of
            those elements
        :param k: their thermal conductivity (default: unchanged)
        :param rho: their density (default: unchanged)
        :param c_p: their specific heat (default: unchanged)
        :returns: the grid
        """
        chosen = self._elements(where)
        if k is not None:
            self._k[chosen] = _si(k, "W/m/K", "k").item()
        if rho is not None:
            self._rho[chosen] = _si(rho, "kg/m^3", "rho").item()
        if c_p is not None:
            self._c_p[chosen] = _si(c_p, "J/kg/K", "c_p").item()
        self._T = None
        return self

    @_once.builds
    def generation(self, q_dot: Quantity, where: Callable | None = None) -> Grid:
        """Generate heat in some elements

        A wall that generates heat all through it, and is held at 20 °C on
        both sides::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.generation(Quantity(50, "kW/m^3"))
            sides = grid.fix(Quantity(20, "degC"), ["left", "right"])
            grid.solve()
            grid.T.max()            # 186.67 °C, halfway between the sides
            sides.heat_rate         # -1000 W/m: all the heat generated leaves through them

        :param q_dot: the heat generated per unit volume
        :param where: a function of x and y that's true at the centers of
            those elements (default: every element)
        :returns: the grid
        """
        self._q_dot[self._elements(where)] = _si(q_dot, "W/m^3", "q_dot").item()
        self._T = None
        return self

    @property
    def nodes(self) -> np.ndarray:
        """Which nodes are in the material: those at a corner of an element

        :returns: an array of true and false, shaped as :attr:`T` is
        """
        solid = np.zeros((self.ny + 1, self.nx + 1), bool)
        for dj in (0, 1):
            for di in (0, 1):
                solid[dj:dj + self.ny, di:di + self.nx] |= self._solid
        return solid

    def _edges(self):
        """The edges between nodes: ``(a, b, conductance, exposed, side)``
        arrays, ``a``, ``b`` flat node numbers, `conductance` per unit depth
        (W/m/K) from the elements on either side, `exposed` true for a
        surface (one element), `side` its name"""
        n_x = self.nx + 1
        a, b, g, exposed, side = [], [], [], [], []
        k = np.where(self._solid, self._k, 0.0)
        solid = self._solid
        # horizontal edges: node (j, i) to (j, i+1), elements below (j-1, i) and above (j, i)
        for j in range(self.ny + 1):
            for i in range(self.nx):
                below = solid[j - 1, i] if j > 0 else False
                above = solid[j, i] if j < self.ny else False
                if not (below or above):
                    continue
                a.append(j * n_x + i)
                b.append(j * n_x + i + 1)
                g.append(((k[j - 1, i] if below else 0) + (k[j, i] if above else 0)) / 2)
                exposed.append(below != above)
                side.append("bottom" if j == 0 else "top" if j == self.ny else "inside")
        # vertical edges: node (j, i) to (j+1, i), elements left (j, i-1) and right (j, i)
        for j in range(self.ny):
            for i in range(self.nx + 1):
                left = solid[j, i - 1] if i > 0 else False
                right = solid[j, i] if i < self.nx else False
                if not (left or right):
                    continue
                a.append(j * n_x + i)
                b.append((j + 1) * n_x + i)
                g.append(((k[j, i - 1] if left else 0) + (k[j, i] if right else 0)) / 2)
                exposed.append(left != right)
                side.append("left" if i == 0 else "right" if i == self.nx else "inside")
        return np.array(a, int), np.array(b, int), np.array(g), np.array(exposed, bool), np.array(side)

    def _node_mask(self, where):
        """The nodes `where` picks: a side's name (nodes on its surfaces), a
        list of them, or a function of x and y"""
        X, Y = np.meshgrid(self._x, self._y)
        shape = X.shape
        if callable(where):
            return self._selected(where, X, Y, shape) & self.nodes
        mask = np.zeros(shape, bool).ravel()
        a, b, _, exposed, side = self._edges()
        chosen = exposed & self._side_match(side, where)
        mask[a[chosen]] = True
        mask[b[chosen]] = True
        return mask.reshape(shape)

    def _edge_mask(self, where, a, b, exposed, side):
        """The surfaces (exposed edges) `where` picks: by side, or with both
        ends where a function of x and y holds"""
        if callable(where):
            X, Y = np.meshgrid(self._x, self._y)
            picked = self._selected(where, X, Y, X.shape).ravel()
            return exposed & picked[a] & picked[b]
        return exposed & self._side_match(side, where)

    @staticmethod
    def _side_match(side, where):
        names = [where] if isinstance(where, str) else list(where)
        for name in names:
            if name not in SIDES:
                raise ValueError(f"{name!r} isn't a side: give one of {', '.join(SIDES)}, "
                                 f"or a function of x and y")
        match = np.zeros(side.shape, bool)
        for name in names:
            if name == "outside":
                match |= side != "inside"
            else:
                match |= side == name
        return match

    # ---------------------------------------------------------- boundaries

    def _temperature(self, value, what):
        if self._temperature_units is None and hasattr(value, "units"):
            from .units import display_units

            self._temperature_units = display_units(value) or str(value.units)
        return _kelvin(value, what)

    @_once.builds
    def fix(self, T: Quantity, where: str | Sequence[str] | Callable) -> Boundary:
        """Hold some nodes at a temperature

        A slab held at 20 °C on all four sides, with a pipe at 80 °C
        through its middle. The sides are picked by name, and the nodes
        inside the pipe by a function::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            sides = grid.fix(Quantity(20, "degC"), "outside")
            x_0, y_0, r = Quantity(10, "cm"), Quantity(5, "cm"), Quantity(2.5, "cm")
            pipe = grid.fix(Quantity(80, "degC"), lambda x, y: (x - x_0)**2 + (y - y_0)**2 < r**2)
            grid.solve()
            pipe.heat_rate          # 534.04 W/m, from the pipe into the slab
            sides.heat_rate         # -534.04 W/m: it leaves through the sides

        :param T: the temperature
        :param where: the nodes: a side's name (``"left"``, ``"right"``, ``"bottom"``, ``"top"``;
            ``"outside"`` for all four; ``"inside"`` for the surfaces of what
            was removed), a list of them, or a function of x and y
        :returns: the boundary condition, whose ``heat_rate`` is the heat it
            passes in once the grid is solved
        """
        boundary = Boundary(self, "fixed", where, {"T": self._temperature(T, "T")})
        self._boundaries.append(boundary)
        self._T = None
        return boundary

    @_once.builds
    def convection(self, h: Quantity, T_inf: Quantity, where: str | Sequence[str] | Callable) -> Boundary:
        """Put convection to a fluid on some surfaces

        A wall held at 100 °C on its left side, with air at 20 °C on its
        right::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.fix(Quantity(100, "degC"), "left")
            air = grid.convection(Quantity(25, "W/m^2/K"), Quantity(20, "degC"), "right")
            grid.solve()
            grid.T[5, 20]       # 38.462 °C, on the side the air cools
            air.heat_rate       # -46.154 W/m: negative, since the heat leaves the wall

        :param h: the convection coefficient
        :param T_inf: the fluid's temperature
        :param where: the surfaces: a side's name, as :meth:`fix` takes it,
            or a function of x and y that's true at both ends of each
        :returns: the boundary condition
        """
        boundary = Boundary(self, "convection", where,
                            {"h": _si(h, "W/m^2/K", "h").item(), "T_inf": self._temperature(T_inf, "T_inf")})
        self._boundaries.append(boundary)
        self._T = None
        return boundary

    @_once.builds
    def heat_flux(self, q: Quantity, where: str | Sequence[str] | Callable) -> Boundary:
        """Put a heat flux into the material on some surfaces

        A heater that puts 600 W/m² into a wall's left side, with its right
        side held at 20 °C::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            heater = grid.heat_flux(Quantity(600, "W/m^2"), "left")
            grid.fix(Quantity(20, "degC"), "right")
            grid.solve()
            heater.heat_rate    # 60 W/m: the flux over the side's 10 cm
            grid.T[5, 0]        # 100 °C, the temperature the heated side comes to

        :param q: the heat flux, positive into the material
        :param where: the surfaces, as :meth:`convection` takes them
        :returns: the boundary condition
        """
        boundary = Boundary(self, "flux", where, {"q": _si(q, "W/m^2", "q").item()})
        self._boundaries.append(boundary)
        self._T = None
        return boundary

    # ----------------------------------------------------------- assembling

    def _assemble(self):
        """``(G, rhs, fixed, contributions)``: the conductance matrix and
        sources of every node (W/m/K, W/m), the fixed temperatures (K, nan
        for free nodes), and each boundary's terms for its heat rate"""
        from scipy import sparse

        n = (self.ny + 1) * (self.nx + 1)
        a, b, g, exposed, side = self._edges()
        diagonal = np.zeros(n)
        np.add.at(diagonal, a, g)
        np.add.at(diagonal, b, g)
        rhs = np.zeros(n)
        # generation: a quarter of each element's to each corner
        share = self._q_dot * self.dx**2 / 4
        corners = self._corner_numbers()
        for c in corners:
            np.add.at(rhs, c[self._solid], share[self._solid])
        fixed = np.full(n, np.nan)
        owner = np.full(n, -1)  # the fixed boundary a node is held by: the last given
        terms = {}
        for index, boundary in enumerate(self._boundaries):
            if boundary.kind == "fixed":
                mask = self._node_mask(boundary.where).ravel()
                fixed[mask] = boundary.values["T"]
                owner[mask] = index
                terms[id(boundary)] = ("fixed", owner, index)
                continue
            edges = self._edge_mask(boundary.where, a, b, exposed, side)
            ends = np.concatenate([a[edges], b[edges]])
            half = self.dx / 2
            if boundary.kind == "convection":
                hA = boundary.values["h"] * half
                np.add.at(diagonal, ends, hA)
                np.add.at(rhs, ends, hA * boundary.values["T_inf"])
                terms[id(boundary)] = ("convection", ends, hA, boundary.values["T_inf"])
            else:
                qA = boundary.values["q"] * half
                np.add.at(rhs, ends, qA)
                terms[id(boundary)] = ("flux", ends, qA)
        G = sparse.coo_matrix((np.concatenate([diagonal, -g, -g]),
                               (np.concatenate([np.arange(n), a, b]), np.concatenate([np.arange(n), b, a]))),
                              shape=(n, n)).tocsr()
        return G, rhs, fixed, terms

    def _corner_numbers(self):
        """The flat node numbers of each element's four corners, as four
        (ny, nx) arrays"""
        n_x = self.nx + 1
        J, I = np.meshgrid(np.arange(self.ny), np.arange(self.nx), indexing="ij")
        return [J * n_x + I, J * n_x + I + 1, (J + 1) * n_x + I, (J + 1) * n_x + I + 1]

    def _capacity(self):
        """Each node's heat capacity per unit depth (J/m/K)"""
        n = (self.ny + 1) * (self.nx + 1)
        share = self._rho * self._c_p * self.dx**2 / 4
        if np.isnan(share[self._solid]).any():
            raise ValueError("a transient solution needs rho and c_p: give them to Grid(...) or material(...)")
        capacity = np.zeros(n)
        for c in self._corner_numbers():
            np.add.at(capacity, c[self._solid], share[self._solid])
        return capacity

    def _free(self, fixed):
        return self.nodes.ravel() & np.isnan(fixed)

    @property
    def unknown_count(self) -> int:
        """How many nodes' temperatures are unknown: those in the material
        that aren't held at a temperature
        """
        _, _, fixed, _ = self._assemble()
        return int(self._free(fixed).sum())

    # -------------------------------------------------------------- solving

    def solve(self) -> Quantity:
        """Find the steady temperatures::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.fix(Quantity(100, "degC"), "left")
            grid.fix(Quantity(20, "degC"), "right")
            T = grid.solve()
            T.shape         # (11, 21): 11 rows of nodes along y, 21 along x
            T[5, 10]        # 60 °C at x[10] = 10 cm and y[5] = 5 cm, the middle

        :returns: the nodes' temperatures, which :attr:`T` has afterward
        """
        from scipy.sparse.linalg import spsolve

        G, rhs, fixed, _ = self._assemble()
        free = self._free(fixed)
        held = ~np.isnan(fixed)
        if not held.any() and not any(b.kind == "convection" for b in self._boundaries):
            raise ValueError("no temperature is given anywhere: fix one, or add convection")
        T = np.full(fixed.shape, np.nan)
        T[held] = fixed[held]
        if free.any():
            G_ff = G[free][:, free]
            b = rhs[free] - G[free][:, held] @ fixed[held]
            T[free] = spsolve(G_ff.tocsc(), b) if free.sum() > 1 else b / G_ff.toarray()[0, 0]
        T[~self.nodes.ravel()] = np.nan
        self._T = T
        _sources.record_software("NumPy", "solving equations")
        if free.sum() > 1:
            _sources.record_software("SciPy", "solving equations")
        logger.debug("solved %d nodes", free.sum())
        return self.T

    def _shaped(self, T):
        units = self._temperature_units or "K"
        return Quantity(np.asarray(T).reshape(T.shape[:-1] + (self.ny + 1, self.nx + 1)), "K").to(units)

    @property
    def T(self) -> Quantity:
        """The nodes' temperatures from the latest solution: ``T[j, i]`` is at
        ``x[i]``, ``y[j]``, in the units of the first temperature the grid was
        given
        """
        if self._T is None:
            raise ValueError("not solved yet: call solve()")
        return self._shaped(self._T)

    def heat_rate(self, where: Boundary | str | Sequence[str] | Callable) -> Quantity:
        """The heat passed into the material, per unit depth, at the latest
        solution

        For a boundary condition, and for the side one was given on::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            hot = grid.fix(Quantity(100, "degC"), "left")
            grid.convection(Quantity(25, "W/m^2/K"), Quantity(20, "degC"), "right")
            grid.solve()
            grid.heat_rate(hot)         # 46.154 W/m, into the wall on its left side
            grid.heat_rate("right")     # -46.154 W/m: the same heat leaves to the air on the right

        A side's name adds up what the boundary conditions given by side
        pass in on that side, whether each was given on it alone, in a
        list or as ``"outside"``. Where two sides of one fixed temperature
        meet, the node on the corner counts half for each, so the sides of
        a boundary condition add up to the whole of it.

        :param where: a boundary condition; a side's name or a list of
            them, as :meth:`fix` takes them, for the boundary conditions
            given on those sides; or the function of x and y a boundary
            condition was given with, for that one
        :returns: the heat rate, in W/m; negative when it leaves
        :raises ValueError: for a side no boundary condition was given on,
            and for a function none was given with
        """
        if self._T is None:
            raise ValueError("not solved yet: call solve()")
        G, rhs, fixed, terms = self._assemble()
        T = np.where(np.isnan(self._T), 0.0, self._T)
        named = None  # the sides to add up on; none for one boundary condition, all of it
        if isinstance(where, Boundary):
            boundaries = [where]
        elif callable(where):
            boundaries = [b for b in self._boundaries if b.where is where]
            if not boundaries:
                raise ValueError(f"no boundary was given on {where!r}")
        else:
            a, b, _, exposed, side = self._edges()
            self._side_match(side, where)  # a name that isn't a side's is an error
            named = _sides(where)
            boundaries = [one for one in self._boundaries if _sides(one.where) & named]
            bare = [name for name in ([where] if isinstance(where, str) else where)
                    if not any(_sides(one.where) & _sides(name) for one in boundaries)]
            if bare:
                raise ValueError(f"no boundary was given on {' or '.join(repr(name) for name in bare)}")
        balance = G @ T - rhs  # what each node needs from outside, conduction and sources counted
        total = 0.0
        for boundary in boundaries:
            term = terms[id(boundary)]
            if term[0] == "fixed":
                held = term[1] == term[2]
                if named is None:
                    total += balance[held].sum()
                else:  # a node's share: of the boundary's sides it is on, how many are named
                    own = _sides(boundary.where)
                    on, of = (self._side_count(sides, a, b, exposed, side)[held] for sides in (own & named, own))
                    total += (balance[held] * on / of).sum()
                continue
            ends = term[1]
            if named is not None:  # the surfaces on the named sides, each with its two ends
                edges = self._edge_mask(boundary.where, a, b, exposed, side)
                ends = ends[np.tile(np.isin(side[edges], sorted(named)), 2)]
            if term[0] == "convection":
                total += (term[2] * (term[3] - T[ends])).sum()
            else:
                total += term[2] * len(ends)
        return Quantity(total, "W/m")

    def _side_count(self, sides, a, b, exposed, side):
        """For each node, how many of `sides` it is on"""
        count = np.zeros((self.ny + 1) * (self.nx + 1))
        for name in sides:
            on = np.zeros(count.shape, bool)
            chosen = exposed & (side == name)
            on[a[chosen]] = on[b[chosen]] = True
            count += on
        return count

    # ------------------------------------------------------------ transient

    @property
    def dt_max(self) -> Quantity:
        """The longest time step the explicit method is stable with"""
        G, _, fixed, _ = self._assemble()
        free = self._free(fixed)
        capacity = self._capacity()
        return Quantity(float((capacity[free] / G.diagonal()[free]).min()), "s")

    def transient(self, T_initial: Quantity, dt: Quantity, t_end: Quantity, method: str = "implicit") -> Transient:
        """Find the temperatures in time, from a starting temperature

        The explicit method warns when `dt` is above :attr:`dt_max`, and goes
        on: its errors then grow. A block at 20 °C, with gas at 260 °C on
        its top and its right side for two hours::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"),
                                      rho=Quantity(2000, "kg/m^3"), c_p=Quantity(850, "J/kg/K"))
            grid.convection(Quantity(35, "W/m^2/K"), Quantity(260, "degC"), ["top", "right"])
            result = grid.transient(Quantity(20, "degC"), dt=Quantity(1, "min"), t_end=Quantity(2, "hr"))
            result.T[-1].max()      # 244.82 °C at the end, at the corner the gas heats on two sides
            grid.dt_max             # 22.973 s: the explicit method needs a step no longer than this
            result = grid.transient(Quantity(20, "degC"), dt=Quantity(20, "s"), t_end=Quantity(2, "hr"),
                                    method="explicit")
            result.T[-1].max()      # 244.97 °C with the explicit method and that shorter step

        :param T_initial: the starting temperature: one for every node, or
            an array of the nodes'
        :param dt: the time step
        :param t_end: the time to stop at
        :param method: ``"implicit"`` or ``"explicit"``
        :returns: the times and the temperatures at each
        """
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu

        G, rhs, fixed, _ = self._assemble()
        free = self._free(fixed)
        held = ~np.isnan(fixed)
        capacity = self._capacity()
        step = _si(dt, "s", "dt").item()
        end = _si(t_end, "s", "t_end").item()
        if hasattr(T_initial, "to"):
            if self._temperature_units is None:
                from .units import display_units

                self._temperature_units = display_units(T_initial) or str(T_initial.units)
            try:
                values = T_initial.to("K").magnitude
            except Exception as error:
                raise ValueError(f"T_initial must be a temperature ({error})") from None
        else:
            values = T_initial
        values = np.asarray(values, float)
        if values.ndim == 0:
            T = np.full(fixed.shape, float(values))
        elif values.shape == (self.ny + 1, self.nx + 1):
            T = values.ravel().copy()
        else:
            raise ValueError(f"T_initial is one temperature or one per node, shape {(self.ny + 1, self.nx + 1)}")
        T[held] = fixed[held]
        T[~self.nodes.ravel()] = np.nan
        steps = int(math.ceil(end / step - 1e-9))
        history = [T.copy()]
        G_ff = G[free][:, free]
        source = rhs[free] - G[free][:, held] @ fixed[held]
        C = capacity[free]
        if method == "explicit":
            limit = float((C / G_ff.diagonal()).min())
            if step > limit * (1 + 1e-9):
                warnings.warn(f"dt = {step:g} s is above the explicit method's limit, {_digits.as_text(limit, 4)} s: "
                              f"its errors will grow", RuntimeWarning, stacklevel=2)
            for _ in range(steps):
                T[free] = T[free] + step / C * (source - G_ff @ T[free])
                history.append(T.copy())
        elif method == "implicit":
            solver = splu((diags(C / step) + G_ff).tocsc())
            for _ in range(steps):
                T[free] = solver.solve(C / step * T[free] + source)
                history.append(T.copy())
        else:
            raise ValueError(f"method is 'explicit' or 'implicit', not {method!r}")
        self._T = T.copy()
        _sources.record_software("SciPy" if method == "implicit" else "NumPy", "solving differential equations")
        times = Quantity(step * np.arange(steps + 1), "s")
        return Transient(times, self._shaped(np.array(history)), self)

    # -------------------------------------------------------------- showing

    def plot(self, ax: Any = None, levels: int | Sequence[float] | None = None, nodes: bool = True,
             cmap: str | None = None, label: str = "Temperature") -> Any:
        """Plot the latest temperatures as filled contours, with the nodes as
        dots::

            grid = kj.conduction.Grid(width=Quantity(20, "cm"), height=Quantity(10, "cm"),
                                      dx=Quantity(1, "cm"), k=Quantity(1.5, "W/m/K"))
            grid.fix(Quantity(100, "degC"), "left")
            grid.convection(Quantity(25, "W/m^2/K"), Quantity(20, "degC"), ["top", "right"])
            grid.solve()
            ax = grid.plot(levels=8)        # x and y in cm, and a color bar for the temperature in °C
            ax.set_title("A wall cooled on two sides")      # the axes are Matplotlib's, to add to

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param levels: how many contour levels, or the levels themselves, as
            Matplotlib's ``contourf`` takes them
        :param nodes: ``False`` leaves the dots out
        :param cmap: the colors, a Matplotlib color map's name (default:
            ``"inferno"``, or ``"gray"`` with the ``display.no_color``
            setting)
        :param label: the label on the color bar
        :returns: the Matplotlib axes
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(4.8, 4))
        T = self.T
        x, y = self.x.magnitude, self.y.magnitude
        if cmap is None:
            cmap = "gray" if styles.no_color else "inferno"
        filled = ax.contourf(x, y, T.magnitude, levels=levels, cmap=cmap)
        if nodes:
            X, Y = np.meshgrid(x, y)
            inside = self.nodes
            ax.plot(X[inside], Y[inside], "k.", ms=2)
        ax.set_aspect("equal")
        units = f"{self.x.units:~P}"
        ax.set_xlabel(f"$x$ ({units})")
        ax.set_ylabel(f"$y$ ({units})")
        ax.figure.colorbar(filled, ax=ax, label=f"{label} ({T.units:~P})")
        _sources.record_software("Matplotlib", "plots")
        return ax

    def __repr__(self):
        return (f"Grid({self.nx} x {self.ny} elements of {said(self._length(self.dx))}, "
                f"{int(self.nodes.sum())} nodes, {len(self._boundaries)} boundaries)")


def _sides(where):
    """The sides `where` names, ``"outside"`` as the four it stands for;
    none for a function of x and y"""
    if callable(where):
        return set()
    names = [where] if isinstance(where, str) else where
    return {side for name in names for side in (SIDES[:4] if name == "outside" else (name,))}
