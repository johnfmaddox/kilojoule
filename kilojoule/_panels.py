"""The potential flow around a body of any shape, by the panel method:
:class:`kilojoule.flow.Panels`

**The method.** The body's outline is a polygon of N straight panels.
Each panel carries a source of even strength along it, a strength of its
own, and for a body that lifts every panel also carries a vortex of one
strength the same for all (Hess and Smith's method). A source of strength
σ on a panel gives, at a point from which the panel's ends are at the
distances r₁ and r₂ and subtend the angle β,

    ``σ/(2π) ln(r₁/r₂)`` along the panel and ``σ β/(2π)`` across it,

and a vortex of strength γ the same two turned a quarter turn. The
strengths are the solution of N + 1 linear equations: no flow crosses the
middle of each panel, and the speeds on the two panels that meet at the
trailing edge are equal, so that the flow leaves the edge smoothly (the
Kutta condition). The velocity anywhere is then the stream's plus every
panel's, and the pressure follows from Bernoulli's equation.

**How good it is.** The outline is a polygon and each strength a step, so
the answers improve with more panels: the lift of a 12 % thick airfoil
changes by under 1 % from 100 panels to 200. It is a potential flow: no
boundary layer, no separation, no stall.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from .units import Quantity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Panels", "naca4"]


def naca4(digits: str, n: int = 120, chord: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """The outline of a NACA four-digit airfoil, as points for
    :class:`Panels`::

        x, y = kj.flow.naca4("2412", chord=Quantity(1.5, "m"))

    The first digit is the largest camber in hundredths of the chord, the
    second where it is in tenths of the chord, and the last two the
    thickness in hundredths. The points go from the trailing edge over
    the upper surface to the leading edge and back along the lower one,
    closer together toward both edges, and the trailing edge is closed to
    a point.

    :param digits: the four digits, as text: ``"0012"``, ``"2412"``
    :param n: how many panels the points make, an even number
    :param chord: the chord's length, a quantity. Without one the points are
        fractions of the chord, numbers: the airfoil's shape
    :returns: the x and the y of the points, two arrays, with the first
        point again at the end; quantities if the chord is one
    """
    digits = str(digits)
    if len(digits) != 4 or not digits.isdigit():
        raise ValueError(f"a NACA four-digit airfoil is named by four digits, as in '2412'; not {digits!r}")
    n = int(n)
    if n < 8 or n % 2:
        raise ValueError("n is an even number of panels, 8 or more")
    camber, place, thick = int(digits[0])/100, int(digits[1])/10, int(digits[2:])/100
    if camber and not place:
        raise ValueError(f"{digits!r} has a camber and no place for it: the second digit is 1 to 9")
    along = (1 - np.cos(np.linspace(0.0, math.pi, n//2 + 1)))/2          # from 0 to 1, closer at the ends
    # the thickness, with the last coefficient that closes the trailing edge
    half = 5*thick*(0.2969*np.sqrt(along) - 0.1260*along - 0.3516*along**2 + 0.2843*along**3 - 0.1036*along**4)
    if camber:
        front = along < place
        line = np.where(front, camber/place**2*(2*place*along - along**2),
                        camber/(1 - place)**2*(1 - 2*place + 2*place*along - along**2))
        slope = np.where(front, 2*camber/place**2*(place - along), 2*camber/(1 - place)**2*(place - along))
    else:
        line, slope = np.zeros_like(along), np.zeros_like(along)
    angle = np.arctan(slope)
    upper = np.column_stack([along - half*np.sin(angle), line + half*np.cos(angle)])
    lower = np.column_stack([along + half*np.sin(angle), line - half*np.cos(angle)])
    points = np.vstack([upper[::-1], lower[1:]])                          # trailing edge, upper, leading edge, lower, trailing edge
    points[0] = points[-1] = (1.0, 0.0)
    if chord is None:
        return points[:, 0], points[:, 1]
    chord = _tools.with_units(chord, "m", "the chord")
    return Quantity(points[:, 0]*chord.magnitude, chord.units), Quantity(points[:, 1]*chord.magnitude, chord.units)


def _influence(points, nodes):
    """The velocity at each of `points` from each panel of the polygon
    `nodes`, for a unit strength: ``(source, vortex)``, each an array
    ``[point, panel, 2]`` of x and y components. A point on a panel's own
    line, within it, takes the side the panel's direction has on its
    right."""
    start, end = nodes[:-1], nodes[1:]
    span = end - start
    length = np.hypot(span[:, 0], span[:, 1])
    along = span/length[:, None]                                        # each panel's direction
    left = np.column_stack([-along[:, 1], along[:, 0]])
    offset = points[:, None, :] - start[None, :, :]
    xi = np.einsum("ijk,jk->ij", offset, along)                           # along the panel, from its first end
    eta = np.einsum("ijk,jk->ij", offset, left)                           # to its left
    on_it = (np.abs(eta) < 1e-12*length[None, :]) & (xi > 0) & (xi < length[None, :])
    eta = np.where(on_it, -1e-300, eta)
    r_1, r_2 = np.hypot(xi, eta), np.hypot(xi - length[None, :], eta)
    log = np.log(r_1/r_2)/(2*math.pi)
    angle = (np.arctan2(eta, xi - length[None, :]) - np.arctan2(eta, xi))/(2*math.pi)
    angle = np.where(angle > 0.5, angle - 1, np.where(angle < -0.5, angle + 1, angle))
    # a source: log along the panel, the angle across it; a vortex: the same turned a quarter turn
    source = log[:, :, None]*along[None, :, :] + angle[:, :, None]*left[None, :, :]
    vortex = -angle[:, :, None]*along[None, :, :] + log[:, :, None]*left[None, :, :]
    return source, vortex


def _solved(nodes, speed, attack, lifting):
    """The panel strengths and what follows from them, for a unit of
    depth, in numbers: lengths in the nodes' units, velocities in the
    speed's"""
    start, end = nodes[:-1], nodes[1:]
    span = end - start
    length = np.hypot(span[:, 0], span[:, 1])
    tangent = span/length[:, None]
    outward = np.column_stack([tangent[:, 1], -tangent[:, 0]])            # to the right of a counterclockwise outline
    middle = (start + end)/2
    count = len(middle)
    stream = speed*np.array([math.cos(attack), math.sin(attack)])
    source, vortex = _influence(middle, nodes)
    normal_source = np.einsum("ijk,ik->ij", source, outward)
    tangent_source = np.einsum("ijk,ik->ij", source, tangent)
    normal_vortex = np.einsum("ijk,ik->ij", vortex, outward).sum(axis=1)
    tangent_vortex = np.einsum("ijk,ik->ij", vortex, tangent).sum(axis=1)
    if lifting:
        matrix = np.zeros((count + 1, count + 1))
        known = np.zeros(count + 1)
        matrix[:count, :count], matrix[:count, count] = normal_source, normal_vortex
        known[:count] = -outward @ stream
        # the Kutta condition: the speeds along the first and the last panel, which meet at the trailing edge
        matrix[count, :count] = tangent_source[0] + tangent_source[-1]
        matrix[count, count] = tangent_vortex[0] + tangent_vortex[-1]
        known[count] = -(tangent[0] + tangent[-1]) @ stream
        strengths = np.linalg.solve(matrix, known)
        sigma, gamma = strengths[:count], float(strengths[count])
    else:
        sigma, gamma = np.linalg.solve(normal_source, -outward @ stream), 0.0
    along = tangent @ stream + tangent_source @ sigma + gamma*tangent_vortex
    pressure = 1 - (along/speed)**2
    chord = float(nodes[:, 0].max() - nodes[:, 0].min())
    circulation = float(along @ length)                                   # counterclockwise
    force = -(pressure*length) @ outward/chord                            # over the dynamic pressure times the chord
    lift = force[1]*math.cos(attack) - force[0]*math.sin(attack)
    drag = force[0]*math.cos(attack) + force[1]*math.sin(attack)
    quarter = np.array([nodes[:, 0].min() + chord/4, 0.0])
    arm = middle - quarter
    turning = float(((arm[:, 0]*outward[:, 1] - arm[:, 1]*outward[:, 0])*(-pressure*length)).sum())/chord**2
    return {"sigma": sigma, "gamma": gamma, "V_t": along, "C_p": pressure, "circulation": circulation,
            "C_l": -2*circulation/(speed*chord), "C_l_pressure": float(lift), "C_d_pressure": float(drag),
            "C_m": -turning, "chord": chord, "residual": float(np.abs(normal_source @ sigma + gamma*normal_vortex
                                                                         + outward @ stream).max()/speed)}


class Panels:
    """The potential flow of a uniform stream around a body of any shape,
    by the panel method::

        x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
        wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
        wing.C_l, wing.C_m, wing.circulation
        wing.plot()
        wing.plot_pressure()

    The body's outline is given by its corners. For a body that lifts,
    the first corner is its sharp trailing edge, where the flow is made
    to leave smoothly. A blunt body, a cylinder or an oval, has no such
    edge: give ``lifting=False`` and it has no circulation.

    :param x: the x of the outline's corners, in order around the body,
        an array with its units
    :param y: the y of the corners
    :param U: the stream's speed
    :param alpha: the angle of the stream above the x axis, the angle of
        attack of a body whose chord is along x (default: none)
    :param lifting: ``False`` for a body with no sharp trailing edge,
        which then has no circulation and no lift
    """

    def __init__(self, x: Any, y: Any, U: Any, alpha: Any = 0.0, *, lifting: bool = True) -> None:
        if not hasattr(x, "units") or not hasattr(y, "units"):
            raise TypeError("the outline's corners have units, so x and y are arrays with theirs, as in "
                            "Quantity(x, 'm') or, for an airfoil, kj.flow.naca4('2412', chord=Quantity(1, 'm'))")
        x, y = _tools.quantity(x, "m", "the corners' x"), _tools.quantity(y, "m", "the corners' y")
        units = x.units
        xs = np.asarray(x.magnitude, dtype=float).ravel()
        ys = np.asarray(y.to(units).magnitude, dtype=float).ravel()
        if xs.shape != ys.shape or len(xs) < 4:
            raise ValueError("the outline is four corners or more, with an x and a y for each")
        nodes = np.column_stack([xs, ys])
        if np.allclose(nodes[0], nodes[-1]):
            nodes = nodes[:-1]
        if len(nodes) < 6:
            raise ValueError("an outline of fewer than 6 panels is too coarse to stand for a body")
        doubled = 0.5*float(np.sum(nodes[:, 0]*np.roll(nodes[:, 1], -1) - np.roll(nodes[:, 0], -1)*nodes[:, 1]))
        if doubled == 0:
            raise ValueError("the outline encloses no area")
        if doubled < 0:          # clockwise: turned around, keeping the first corner first
            nodes = np.vstack([nodes[:1], nodes[:0:-1]])
        self._nodes = np.vstack([nodes, nodes[:1]])
        self._length_units = units
        self.lifting = bool(lifting)
        self.U = _tools.with_units(U, "m/s", "the stream's speed")
        self.alpha = _tools.with_units(alpha, "rad", "the stream's angle")
        if not _tools.number(self.U, "m/s") > 0:
            raise ValueError("the stream's speed must be positive")
        self._velocity_units = self.U.units
        self._solution = _tools.propagated(self._solve, self.U, self.alpha, what="the panel method")
        self._formulas = _tools.used("fluids.source_panel_velocity", "fluids.vortex_panel_velocity",
                                     "fluids.kutta_joukowski_lift", "fluids.circulation_lift_coefficient",
                                     "fluids.pressure_coefficient", "fluids.bernoulli")
        from .references import _sources

        _sources.record_software("NumPy", "solving linear equations")

    def _solve(self, U, alpha):
        """The solution for a stream of speed `U` at the angle `alpha`,
        as quantities"""
        found = _solved(self._nodes, _tools.number(U, self._velocity_units), _tools.number(alpha, "rad"), self.lifting)
        velocity, length = self._velocity_units, self._length_units
        return {
            "sigma": Quantity(found["sigma"], velocity), "gamma": Quantity(found["gamma"], velocity),
            "V_t": Quantity(found["V_t"], velocity), "C_p": Quantity(found["C_p"], ""),
            "circulation": Quantity(found["circulation"], velocity*length), "C_l": Quantity(found["C_l"], ""),
            "C_l_pressure": Quantity(found["C_l_pressure"], ""), "C_d_pressure": Quantity(found["C_d_pressure"], ""),
            "C_m": Quantity(found["C_m"], ""), "chord": Quantity(found["chord"], length),
            "residual": found["residual"]}

    # -------------------------------------------------------------- results

    @property
    def n(self) -> int:
        """How many panels the outline has"""
        return len(self._nodes) - 1

    @property
    def chord(self) -> Quantity:
        """The body's length along x, which the coefficients are for"""
        return self._solution["chord"]

    @property
    def x(self) -> Quantity:
        """The x of each panel's middle, where its velocity and pressure
        are"""
        return Quantity((self._nodes[:-1, 0] + self._nodes[1:, 0])/2, self._length_units)

    @property
    def y(self) -> Quantity:
        """The y of each panel's middle"""
        return Quantity((self._nodes[:-1, 1] + self._nodes[1:, 1])/2, self._length_units)

    @property
    def V_t(self) -> Quantity:
        """The velocity along the surface at each panel's middle,
        positive counterclockwise around the body"""
        return self._solution["V_t"]

    @property
    def C_p(self) -> Quantity:
        """The pressure coefficient at each panel's middle, on the
        stream's dynamic pressure"""
        return self._solution["C_p"]

    @property
    def sigma(self) -> Quantity:
        """The source strength of each panel"""
        return self._solution["sigma"]

    @property
    def gamma(self) -> Quantity:
        """The vortex strength every panel carries, zero for a body that
        doesn't lift"""
        return self._solution["gamma"]

    @property
    def circulation(self) -> Quantity:
        """The circulation around the body, positive counterclockwise:
        the surface velocity added up around the outline"""
        return self._solution["circulation"].to("m^2/s")

    @property
    def C_l(self) -> Quantity:
        """The lift coefficient for a unit of span, on the chord: from
        the circulation, by the Kutta-Joukowski theorem"""
        return self._solution["C_l"]

    @property
    def C_l_pressure(self) -> Quantity:
        """The lift coefficient from the pressures added up over the
        panels: a check on :attr:`C_l`, which it nears as the panels grow
        in number"""
        return self._solution["C_l_pressure"]

    @property
    def C_d_pressure(self) -> Quantity:
        """The drag coefficient from the pressures added up over the
        panels. A potential flow has no drag, so this is the error of the
        sum"""
        return self._solution["C_d_pressure"]

    @property
    def C_m(self) -> Quantity:
        """The moment coefficient about the quarter-chord point, positive
        nose up, on the chord squared"""
        return self._solution["C_m"]

    def lift(self, rho: Any) -> Quantity:
        """The lift for a unit of span, at right angles to the stream::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            wing.lift(Quantity(1.2, "kg/m^3"))      # (708 ± 33) N/m in air

        :param rho: the fluid's density
        :returns: the lift for a unit of span
        """
        rho = _tools.with_units(rho, "kg/m^3", "the density")
        return (-rho*self.U*self.circulation).to("N/m")

    def velocity(self, x: Any, y: Any) -> Any:
        """The velocity at points of the flow: the stream's plus what
        every panel gives::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            u, v = wing.velocity(Quantity(25, "cm"), Quantity(20, "cm"))    # above the wing
            print(u, v)                                                     # 50.728 m/s 4.1193 m/s

        At a corner of the outline, where two panels meet, the velocity
        of this model has no value, and ``nan`` is given there.

        :param x: the points' x, a quantity
        :param y: the points' y
        :returns: its x and y components, two arrays of the points' shape
        """
        x, y = (_tools.with_units(value, self._length_units, f"the points' {name}") for name, value in (("x", x), ("y", y)))
        u, v = self._velocity_numbers(_in(x, self._length_units), _in(y, self._length_units))
        return Quantity(u, self._velocity_units), Quantity(v, self._velocity_units)

    def _velocity_numbers(self, xs, ys, solution=None):
        solution = self._solution if solution is None else solution
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        shape = np.broadcast(xs, ys).shape
        points = np.column_stack([np.broadcast_to(xs, shape).ravel(), np.broadcast_to(ys, shape).ravel()])
        speed, attack = _tools.number(self.U, self._velocity_units), _tools.number(self.alpha, "rad")
        sigma = np.asarray(solution["sigma"].magnitude, dtype=float)
        gamma = float(solution["gamma"].magnitude)
        total = np.empty((len(points), 2))
        # at a corner of the outline the two panels that meet there each give an infinite velocity, and their
        # sum has no limit: the point is left as nan, without numpy's warnings
        with np.errstate(divide="ignore", invalid="ignore"):
            for first in range(0, len(points), 4000):               # in pieces, to keep the arrays small
                source, vortex = _influence(points[first:first + 4000], self._nodes)
                total[first:first + 4000] = (np.einsum("ijk,j->ik", source, sigma) + gamma*vortex.sum(axis=1)
                                             + speed*np.array([math.cos(attack), math.sin(attack)]))
        total[~np.isfinite(total).all(axis=1)] = np.nan
        return total[:, 0].reshape(shape), total[:, 1].reshape(shape)

    def _inside(self, xs, ys):
        from matplotlib.path import Path

        shape = np.shape(xs)
        return Path(self._nodes).contains_points(np.column_stack([np.ravel(xs), np.ravel(ys)])).reshape(shape)

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    # -------------------------------------------------------------- showing

    def plot(self, x: tuple | None = None, y: tuple | None = None, *, streamlines: int = 25,
             color: str | None = None, ax: Any = None) -> Any:
        """Draw the flow around the body: its streamlines, with the same
        flow between each two, and the body::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            wing.plot()                                                 # the streamlines around the wing
            wing.plot(x=(-0.4, 1.4), y=(-0.5, 0.5), color="pressure")   # in a window, over the pressure coefficient

        Each streamline is followed from the window's edge with a
        Runge-Kutta method.

        :param x: the window's range of x, ``(low, high)`` (default: a
            chord ahead of the body to a chord behind it)
        :param y: the window's range of y
        :param streamlines: how many streamlines
        :param color: ``"speed"`` or ``"pressure"`` for filled contours of
            the speed or of the pressure coefficient behind them
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from matplotlib.patches import Polygon

        from . import _flow_plot, figures, styles
        from .flow import _followed
        from .references import _sources

        chord = float(self.chord.magnitude)
        low, high = self._nodes.min(axis=0), self._nodes.max(axis=0)
        x = (low[0] - 0.6*chord, high[0] + 0.6*chord) if x is None else tuple(_in(end, self._length_units) for end in x)
        tall = max(high[1] - low[1], 0.25*chord)
        y = ((low[1] + high[1])/2 - 1.6*tall - 0.25*chord, (low[1] + high[1])/2 + 1.6*tall + 0.25*chord) if y is None \
            else tuple(_in(end, self._length_units) for end in y)
        window = (tuple(float(end) for end in x), tuple(float(end) for end in y))
        (x_low, x_high), (y_low, y_high) = window
        ax = _flow_plot._axes(ax, 5.8, max(2.6, min(6.5, 5.8*(y_high - y_low)/(x_high - x_low) + 0.6)))
        plain = styles.no_color
        line_color = figures.INK if plain else figures.ROLE["flow"]

        def velocity(px, py):
            return self._velocity_numbers(px, py)

        if color is not None:
            if color not in ("speed", "pressure"):
                raise ValueError(f"color= is 'speed' or 'pressure', not {color!r}")
            grid_x, grid_y = np.meshgrid(np.linspace(x_low, x_high, 161), np.linspace(y_low, y_high, 121))
            u, v = velocity(grid_x, grid_y)
            speed = np.hypot(u, v)
            reference = _tools.number(self.U, self._velocity_units)
            values = speed if color == "speed" else 1 - (speed/reference)**2
            values = np.where(self._inside(grid_x, grid_y), np.nan, values)
            finite = values[np.isfinite(values)]
            lowest, highest = np.percentile(finite, [1, 99])
            filled = ax.contourf(grid_x, grid_y, np.clip(values, lowest, highest), levels=np.linspace(lowest, highest, 17),
                                 cmap="gray_r" if plain else "viridis", alpha=0.85, zorder=0)
            label = f"Speed ({self._velocity_units:~P})" if color == "speed" else "Pressure Coefficient"
            ax.figure.colorbar(filled, ax=ax, label=label, shrink=0.85)
        def at(px, py):
            u, v = velocity(np.array([float(px)]), np.array([float(py)]))
            return float(u[0]), float(v[0])

        seeds, _ = _flow_plot._seeds(velocity, window, int(streamlines))
        for index, seed in enumerate(seeds):
            xs, ys = _followed(at, seed, window, 1, closes=False)
            if len(xs) > 2:
                ax.plot(xs, ys, color=line_color, lw=figures.LW["flow"], zorder=2, solid_capstyle="round")
                _flow_plot._arrow(ax, xs, ys, at, line_color, _flow_plot._PLACES[index % 3])
        ax.add_patch(Polygon(self._nodes, closed=True, facecolor=_flow_plot._BODY, edgecolor=figures.INK,
                             lw=figures.LW["outline"], zorder=3))
        ax.set_xlim(x_low, x_high)
        ax.set_ylim(y_low, y_high)
        ax.set_aspect("equal")
        units = f"{self._length_units:~P}"
        ax.set_xlabel(f"$x$ ({units})")
        ax.set_ylabel(f"$y$ ({units})")
        _sources.record_software("SciPy", "solving differential equations")
        _sources.record_software("Matplotlib", "plots")
        return ax

    def plot_pressure(self, ax: Any = None) -> Any:
        """Plot the pressure coefficient along the body, with suction up
        as is usual for an airfoil: the upper surface's and the lower's,
        the lift being the area between them::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            wing.plot_pressure()        # a curve for the upper surface and one for the lower, against x/c

        Where the stream's speed or angle has an uncertainty, each curve
        has its band.

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from . import figures, styles
        from .references import _sources

        if ax is None:
            from ._flow_plot import _axes

            ax = _axes(None, 4.8, 3.4, grid=True)
        plain = styles.no_color
        low = float(self._nodes[:, 0].min())
        chord = float(self.chord.magnitude)
        middle = (self._nodes[:-1] + self._nodes[1:])/2
        along = Quantity((middle[:, 0] - low)/chord, "")
        nose = int(np.argmin(middle[:, 0]))
        pressure = np.asarray(self.C_p.magnitude, dtype=float)
        from . import _error_bars
        from ._uncertainty import _core

        spread = _core.spread_of(self.C_p)
        half = None if spread is None else np.broadcast_to(_error_bars._size(spread, pressure.shape), pressure.shape)
        for part, label, color, style in ((slice(0, nose + 1), "upper surface", figures.SERIES[0], "-"),
                                          (slice(nose, None), "lower surface", figures.SERIES[1], "--")):
            shade = figures.INK if plain else color
            where = np.asarray(along.magnitude)[part]
            if half is not None:
                ax.fill_between(where, pressure[part] - half[part], pressure[part] + half[part], facecolor=shade,
                                edgecolor="none", label="_uncertainty", **_error_bars.BAND)
            ax.plot(where, pressure[part], color=shade, ls=style, lw=figures.LW["data"], label=label)
        ax.invert_yaxis()
        ax.set_xlabel("Distance along the Chord, $x/c$")
        ax.set_ylabel("Pressure Coefficient, $C_p$")
        ax.legend(frameon=False)
        _sources.record_software("Matplotlib", "plots")
        return ax

    def steps(self) -> Steps:
        """What the panel method did, with the library's formulas for a
        panel's velocity, and how the lift follows from the circulation

        In a ``%%kilojoule`` cell, a line that ends in the solved body
        shows them, with the stages that line shows.

        For a NACA 2412 airfoil at an angle of attack of 4 degrees::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            print(wing.steps().source)      # the lines, to copy into a %%kilojoule cell
            wing.steps()                    # as a cell's last line: those lines, worked out and shown

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        unknowns = f"{self.n} source strengths" + (" and the one vortex strength" if self.lifting else "")
        lines = [
            f'"**The panel method.** The outline is a polygon of {self.n} straight panels. Each carries a source of '
            'even strength along it, a strength of its own'
            + (', and every panel carries a vortex of one strength, the same for all."' if self.lifting else '."'),
            '"At a point from which a panel\'s ends are at the distances r_1 and r_2, and subtend the angle beta, a '
            'panel\'s source gives the velocity"',
            "#= formulas.source_panel_velocity"]
        if self.lifting:
            lines += ['"and its vortex the same two components turned a quarter turn:"',
                      "#= formulas.vortex_panel_velocity"]
        lines += [
            f'"The {unknowns} solve {self.n + (1 if self.lifting else 0)} linear equations: no flow crosses the '
            'middle of each panel'
            + (', and the speeds on the two panels that meet at the trailing edge are equal, so that the flow leaves '
               'the edge smoothly (the Kutta condition)."' if self.lifting else '."'),
            f'"They were solved by LU factorization. The largest flow left across a panel is {float(getattr(self._solution["residual"], "magnitude", self._solution["residual"])):.1e} '
            'of the stream\'s speed."',
            '"The velocity along each panel is then the stream\'s plus every panel\'s, and Bernoulli\'s equation gives '
            'the pressure there:"',
            "#= formulas.pressure_coefficient"]
        given = {"U": self.U, "c": self.chord}
        if self.lifting:
            given.update(Gamma=self.circulation)
            lines += ['"The velocities along the panels, each times its panel\'s length, add up to the circulation '
                      'around the body, counterclockwise:"', _tools.results([("circulation", self.circulation)]),
                      '"By the Kutta-Joukowski theorem the lift for a unit of span is the density times the stream\'s '
                      'speed times the circulation, which over the dynamic pressure and the chord is"',
                      "#= formulas.kutta_joukowski_lift",
                      "C_l = kj.formulas.circulation_lift_coefficient(Gamma_c=Gamma, U=U, c=c)",
                      '"The pressures added up over the panels give nearly the same lift, a drag that would be zero '
                      'with panels without number, and the moment about the quarter-chord point, positive nose up:"',
                      _tools.results([("lift coefficient, from the pressures", self.C_l_pressure),
                                      ("drag coefficient, from the pressures", self.C_d_pressure),
                                      ("moment coefficient about the quarter chord", self.C_m)])]
        else:
            lines += ['"The body has no sharp edge to set a circulation, so it has no lift, and the pressures added up '
                      'over the panels give a drag that would be zero with panels without number:"',
                      _tools.results([("drag coefficient, from the pressures", self.C_d_pressure)])]
        return Steps("\n".join(lines), given)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        rows = [("panels", self.n), ("chord", _tools.shown(self.chord))]
        if self.lifting:
            rows += [("circulation", _tools.shown(self.circulation)), ("lift coefficient", _tools.shown(self.C_l)),
                     ("moment coefficient about the quarter chord", _tools.shown(self.C_m))]
        rows.append(("lowest pressure coefficient", f"{float(np.min(self.C_p.magnitude)):.4g}"))
        return rows

    def table(self) -> str:
        """The solution, as text to print::

            x, y = kj.flow.naca4("2412", n=160, chord=Quantity(1, "m"))
            wing = kj.flow.Panels(x, y, U=Quantity(40, "m/s"), alpha=Quantity(4, "deg"))
            print(wing.table())
            # Panels(160 panels, U=40 m/s, alpha=4 deg)
            # panels = 160
            # chord = 1 m
            # circulation = -14.748 m²/s
            # lift coefficient = 0.73738
            # moment coefficient about the quarter chord = -0.059799
            # lowest pressure coefficient = -1.442

        :returns: the text, a line for each result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        return f"Panels({self.n} panels, U={_tools.said(self.U)}, alpha={_tools.said(self.alpha, 'deg')})"


def _in(value, units):
    """Numbers in `units`: a quantity's, or plain numbers as they are"""
    if hasattr(value, "units"):
        return np.asarray(value.to(units).magnitude, dtype=float)
    return np.asarray(value, dtype=float)
