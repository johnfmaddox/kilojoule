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

import logging
import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from .units import Quantity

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
    """A boundary condition on a :class:`Grid`: what
    :meth:`Grid.fix`, :meth:`Grid.convection` and :meth:`Grid.heat_flux`
    return. After a solve, :attr:`heat_rate` is the heat it passes into
    the material per unit depth."""

    grid: "Grid" = field(repr=False)
    kind: str
    where: object
    values: dict

    @property
    def heat_rate(self):
        """The heat this boundary passes into the material, per unit depth
        (W/m), at the latest solution (negative: out of it)"""
        return self.grid.heat_rate(self)


@dataclass
class Transient:
    """A transient solution: times `t` and node temperatures `T`, one 2-D
    array per time (``T[n][j, i]`` at ``x[i]``, ``y[j]``)"""

    t: object
    T: object
    grid: "Grid" = field(repr=False)

    def at(self, i, j):
        """The temperature of node ``(i, j)`` (``x[i]``, ``y[j]``) at every time"""
        return self.T[:, j, i]


class Grid:
    """A rectangle of material, `width` by `height`, divided into square
    elements `dx` on a side, for two-dimensional conduction by finite
    differences (see the module's notes)

    :param width: the rectangle's size along x
    :param height: its size along y; each a whole number of `dx`
    :param dx: the elements' size, the spacing of the nodes (Δx = Δy)
    :param k: thermal conductivity
    :param rho: density, for :meth:`transient`
    :param c_p: specific heat, for :meth:`transient`
    :param origin: ``(x, y)`` of the lower left corner (default 0, 0)

    Coordinates :attr:`x` and :attr:`y` are in `dx`'s units. Temperatures
    :attr:`T` are a 2-D array, ``T[j, i]`` at ``x[i]``, ``y[j]`` (as
    ``contourf(x, y, T)`` takes it), ``nan`` where there's no material.
    """

    def __init__(self, width, height, dx, k, rho=None, c_p=None, origin=None):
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
    def x(self):
        """The nodes' x coordinates, in dx's units"""
        return Quantity(self._x, "m").to(self._length_units)

    @property
    def y(self):
        """The nodes' y coordinates, in dx's units"""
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

    def remove(self, where):
        """Take away the elements whose centers `where(x, y)` holds for
        (a flue, a notch): their edges become surfaces"""
        self._solid &= ~self._elements(where)
        self._T = None
        return self

    def material(self, where, k=None, rho=None, c_p=None):
        """Give the elements whose centers `where(x, y)` holds for other
        properties (a second material)"""
        chosen = self._elements(where)
        if k is not None:
            self._k[chosen] = _si(k, "W/m/K", "k").item()
        if rho is not None:
            self._rho[chosen] = _si(rho, "kg/m^3", "rho").item()
        if c_p is not None:
            self._c_p[chosen] = _si(c_p, "J/kg/K", "c_p").item()
        self._T = None
        return self

    def generation(self, q_dot, where=None):
        """Heat generated per unit volume, in the elements whose centers
        `where(x, y)` holds for (all, if not given)"""
        self._q_dot[self._elements(where)] = _si(q_dot, "W/m^3", "q_dot").item()
        self._T = None
        return self

    @property
    def nodes(self):
        """Which nodes are in the material: those at a corner of an element"""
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

    def fix(self, T, where):
        """Hold the nodes `where` picks at temperature `T`: a side's name
        (``"left"``, ``"right"``, ``"bottom"``, ``"top"``, ``"outside"`` for
        all four, ``"inside"`` for the surfaces of what was removed), a
        list of them, or a function of x and y

        :returns: a :class:`Boundary`; after a solve, its ``heat_rate``
        """
        boundary = Boundary(self, "fixed", where, {"T": self._temperature(T, "T")})
        self._boundaries.append(boundary)
        self._T = None
        return boundary

    def convection(self, h, T_inf, where):
        """Convection to a fluid at `T_inf` with coefficient `h` on the
        surfaces `where` picks (a side, or a function of x and y that holds
        at both ends of each)"""
        boundary = Boundary(self, "convection", where,
                            {"h": _si(h, "W/m^2/K", "h").item(), "T_inf": self._temperature(T_inf, "T_inf")})
        self._boundaries.append(boundary)
        self._T = None
        return boundary

    def heat_flux(self, q, where):
        """A heat flux `q` into the material on the surfaces `where` picks"""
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
    def unknown_count(self):
        """How many nodes' temperatures are unknown: in the material, not fixed"""
        _, _, fixed, _ = self._assemble()
        return int(self._free(fixed).sum())

    # -------------------------------------------------------------- solving

    def solve(self):
        """Solve for the steady temperatures: :attr:`T`, also returned"""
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
        logger.debug("solved %d nodes", free.sum())
        return self.T

    def _shaped(self, T):
        units = self._temperature_units or "K"
        return Quantity(np.asarray(T).reshape(T.shape[:-1] + (self.ny + 1, self.nx + 1)), "K").to(units)

    @property
    def T(self):
        """The node temperatures of the latest solve, ``T[j, i]`` at
        ``x[i]``, ``y[j]``, in the units of the first temperature given"""
        if self._T is None:
            raise ValueError("not solved yet: call solve()")
        return self._shaped(self._T)

    def heat_rate(self, where):
        """The heat passed into the material per unit depth (W/m) by a
        :class:`Boundary`, or by every boundary on the nodes and surfaces
        `where` picks (a side, or a function of x and y), at the latest
        solution; negative out of it"""
        if self._T is None:
            raise ValueError("not solved yet: call solve()")
        G, rhs, fixed, terms = self._assemble()
        T = np.where(np.isnan(self._T), 0.0, self._T)
        boundaries = ([where] if isinstance(where, Boundary)
                      else [b for b in self._boundaries if _same_where(b.where, where)] or None)
        if boundaries is None:
            raise ValueError(f"no boundary was given on {where!r}")
        balance = G @ T - rhs  # what each node needs from outside, conduction and sources counted
        total = 0.0
        for boundary in boundaries:
            term = terms[id(boundary)]
            if term[0] == "fixed":
                total += balance[term[1] == term[2]].sum()
            elif term[0] == "convection":
                _, ends, hA, T_inf = term
                total += (hA * (T_inf - T[ends])).sum()
            else:
                total += term[2] * len(term[1])
        return Quantity(total, "W/m")

    # ------------------------------------------------------------ transient

    @property
    def dt_max(self):
        """The longest stable time step of the explicit method: each free
        node's heat capacity over the sum of its conductances"""
        G, _, fixed, _ = self._assemble()
        free = self._free(fixed)
        capacity = self._capacity()
        return Quantity(float((capacity[free] / G.diagonal()[free]).min()), "s")

    def transient(self, T_initial, dt, t_end, method="implicit"):
        """Temperatures in time from `T_initial` (a temperature, or an
        array of the nodes'), by the ``"explicit"`` or ``"implicit"``
        method, in steps of `dt` to `t_end`

        The explicit method warns when `dt` is above :attr:`dt_max`, and
        goes on: its errors then grow.

        :returns: a :class:`Transient`, ``t`` and ``T`` (one array per time)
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
                warnings.warn(f"dt = {step:g} s is above the explicit method's limit, {limit:.4g} s: "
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
        times = Quantity(step * np.arange(steps + 1), "s")
        return Transient(times, self._shaped(np.array(history)), self)

    # -------------------------------------------------------------- showing

    def plot(self, ax=None, levels=None, nodes=True, cmap="inferno", label="Temperature"):
        """A filled contour plot of the latest temperatures, with the nodes
        as dots; returns the axes"""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(4.8, 4))
        T = self.T
        x, y = self.x.magnitude, self.y.magnitude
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
        return ax

    def __repr__(self):
        return (f"Grid({self.nx} x {self.ny} elements of {self._length(self.dx):~P}, "
                f"{int(self.nodes.sum())} nodes, {len(self._boundaries)} boundaries)")


def _same_where(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return a is b
