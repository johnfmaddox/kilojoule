"""The velocity next to a wall in turbulent flow: ``kj.wall``

A :class:`Wall` is a smooth wall with the shear stress the flow puts on
it. In wall units, the distance from it and the velocity there have one
relation for every such flow, the law of the wall. The wall gives the
velocity at a distance, the distance that is at a value of y⁺ (the
height of a first mesh cell, for one), and the layer a point is in::

    wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
    wall.u_tau, wall.y(1), wall.y(30)
    wall.u(Quantity(2, "mm")), wall.layer(Quantity(2, "mm"))
    wall.plot(y=Quantity([0.05, 2], "mm"))

A :class:`PipeProfile` is the velocity across a pipe in turbulent flow,
by the law of the wall and by the power law that stands in for it.

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. In a ``%%kilojoule`` cell a line that ends in
a wall shows its steps, and a value given with an uncertainty is
followed into every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from ._lazy import scipy
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["B", "KAPPA", "PipeProfile", "Wall"]

#: von Kármán's constant, in the logarithmic law
KAPPA = 0.41
#: the logarithmic law's other constant, for a smooth wall
B = 5.0
#: where the viscous sublayer is taken to end, and the logarithmic layer to begin, in wall units
SUBLAYER, LOG_LAYER = 5.0, 30.0


def _q(value: Any, units: str) -> Quantity:
    return Quantity(float(value), units) if np.ndim(value) == 0 else Quantity(np.asarray(value, dtype=float), units)


def _positive(value: Any, units: str, what: str) -> Quantity:
    found = _tools.with_units(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


def _spalding_y(u_plus: Any) -> Any:
    """y⁺ at a value of u⁺, by Spalding's formula"""
    ku = KAPPA*u_plus
    return u_plus + math.exp(-KAPPA*B)*(np.exp(ku) - 1 - ku - ku**2/2 - ku**3/6)


def _spalding_u(y_plus: float) -> float:
    """u⁺ at a value of y⁺: Spalding's formula, which gives y⁺ from u⁺,
    solved by Brent's method"""
    if y_plus <= 0:
        return 0.0
    # the velocity is below the sublayer's line and, with room to spare, below the logarithmic law plus 5
    high = min(y_plus, math.log(y_plus + 1)/KAPPA + B + 5)
    return scipy.optimize.brentq(lambda u: _spalding_y(u) - y_plus, 0.0, high, xtol=1e-14, rtol=1e-13)


def _friction(Re: float) -> float:
    """A smooth pipe's Darcy friction factor, by Churchill's equation"""
    from .pipes import _friction as churchill

    return churchill(Re, 0.0)


class Wall:
    """A smooth wall in a turbulent flow, by the shear stress on it::

        kj.wall.Wall(tau_w=Quantity(1.2, "Pa"), rho=rho, mu=mu)
        kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
        kj.wall.Wall.of_pipe(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)

    :param tau_w: the shear stress on the wall
    :param rho: the fluid's density
    :param mu: the fluid's dynamic viscosity
    """

    def __init__(self, tau_w: Any, rho: Any, mu: Any) -> None:
        self._given = {"tau_w": _positive(tau_w, "Pa", "the wall's shear stress"), "rho": _positive(rho, "kg/m^3", "the density"),
                       "mu": _positive(mu, "Pa*s", "the viscosity")}
        #: how the shear stress was found: ``None`` (given), ``"plate"``, ``"pipe"`` (from its friction factor) or
        #: ``"profile"`` (from a pipe's velocity profile), with what it was found from
        self.source, self._flow = None, {}
        self._formulas = _tools.used("fluids.friction_velocity", "fluids.wall_coordinate", "fluids.spalding_law_of_the_wall",
                                     "fluids.viscous_sublayer", "fluids.log_law_of_the_wall")

    @classmethod
    def of_plate(cls, *, U: Any, x: Any, rho: Any, mu: Any) -> Wall:
        """The wall of a flat plate in a turbulent boundary layer, a
        distance from its leading edge: the shear stress is from the
        local friction coefficient::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.tau_w          # (0.780 ± 0.030 ± 0.12_corr) Pa: the second ± is the friction correlation's
            wall.u_tau          # (0.8064 ± 0.0049 ± 0.061_corr) m/s

        :param U: the velocity of the stream outside the boundary layer
        :param x: the distance from the plate's leading edge
        :param rho: the fluid's density
        :param mu: the fluid's dynamic viscosity
        :returns: the wall there
        """
        given = {"U": _positive(U, "m/s", "the stream's velocity"), "x": _positive(x, "m", "the distance"),
                 "rho": _positive(rho, "kg/m^3", "the density"), "mu": _positive(mu, "Pa*s", "the viscosity")}

        def stress(given):
            U, x, rho, mu = (_tools.number(given[name], units) for name, units in (
                ("U", "m/s"), ("x", "m"), ("rho", "kg/m^3"), ("mu", "Pa*s")))
            factor = _tools.number(given.get("phi", 1.0), "")
            return _q(factor*0.0592*(rho*U*x/mu)**-0.2*rho*U*U/2, "Pa")

        from . import formulas

        reynolds = _tools.number(given["rho"]*given["U"]*given["x"]/given["mu"], "")
        scatter = formulas.get("fluids.flat_plate_turbulent_friction_local")._accuracy_factor(Re_x=Quantity(reynolds, ""))
        followed = dict(given)
        from ._uncertainty import _core

        if hasattr(scatter, "units") and _core.spread_of(scatter) is not None:
            followed["phi"] = scatter
        wall = cls(_tools.propagated(stress, followed, what="the wall's shear stress"), given["rho"], given["mu"])
        wall.source, wall._flow = "plate", {**given, "Re": _q(reynolds, "")}
        wall._formulas += _tools.used("fluids.flat_plate_turbulent_friction_local", "fluids.reynolds_number")
        return wall

    @classmethod
    def of_pipe(cls, *, V: Any, D: Any, rho: Any, mu: Any) -> Wall:
        """The wall of a smooth pipe in fully developed turbulent flow:
        the shear stress is from the friction factor::

            rho, mu = Quantity(998, "kg/m^3"), Quantity(1, "mPa*s")         # water
            wall = kj.wall.Wall.of_pipe(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)
            wall.tau_w                  # (7.7581 ± 1.2_corr) Pa: the ± is the friction correlation's
            wall.sublayer_thickness     # (0.056823 ± 0.0043_corr) mm

        :param V: the mean velocity
        :param D: the pipe's inner diameter
        :param rho: the fluid's density
        :param mu: the fluid's dynamic viscosity
        :returns: the pipe's wall
        """
        given = {"V": _positive(V, "m/s", "the mean velocity"), "D": _positive(D, "m", "the diameter"),
                 "rho": _positive(rho, "kg/m^3", "the density"), "mu": _positive(mu, "Pa*s", "the viscosity")}

        def stress(given):
            V, D, rho, mu = (_tools.number(given[name], units) for name, units in (
                ("V", "m/s"), ("D", "m"), ("rho", "kg/m^3"), ("mu", "Pa*s")))
            factor = _tools.number(given.get("phi", 1.0), "")
            return _q(factor*_friction(rho*V*D/mu)*rho*V*V/8, "Pa")

        from .pipes import _scatter

        reynolds = _tools.number(given["rho"]*given["V"]*given["D"]/given["mu"], "")
        scatter = _scatter(reynolds, 0.0)
        followed = dict(given) if scatter is None else {**given, "phi": scatter}
        wall = cls(_tools.propagated(stress, followed, what="the wall's shear stress"), given["rho"], given["mu"])
        wall.source, wall._flow = "pipe", {**given, "Re": _q(reynolds, "")}
        wall._formulas += _tools.used("fluids.churchill_friction_factor", "fluids.reynolds_number")
        return wall

    # ------------------------------------------------------------- numbers

    @staticmethod
    def _scales(given: dict) -> tuple[float, float]:
        """``(friction velocity, viscous length)`` in SI"""
        tau, rho, mu = (_tools.number(given[name], units) for name, units in (("tau_w", "Pa"), ("rho", "kg/m^3"), ("mu", "Pa*s")))
        u_tau = math.sqrt(tau/rho)
        return u_tau, mu/(rho*u_tau)

    def _found(self, function, what, **more):
        return _tools.propagated(function, {**self._given, **more}, what=what)

    @property
    def tau_w(self) -> Quantity:
        """The shear stress on the wall"""
        return self._given["tau_w"]

    @property
    def u_tau(self) -> Quantity:
        """The friction velocity, the wall's shear stress as a velocity:
        the scale of the velocities near the wall"""
        return self._found(lambda given: _q(self._scales(given)[0], "m/s"), "the friction velocity")

    @property
    def viscous_length(self) -> Quantity:
        """The distance from the wall that is 1 in wall units: the
        kinematic viscosity over the friction velocity"""
        return self._found(lambda given: _q(self._scales(given)[1]*1e6, "um"), "the viscous length")

    @property
    def sublayer_thickness(self) -> Quantity:
        """How thick the viscous sublayer is: the distance at which y⁺ is 5"""
        return self.y(SUBLAYER)

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the wall rests
        on, each with its source"""
        return list(dict.fromkeys(self._formulas))

    def y_plus(self, y: Any) -> Quantity:
        """A distance from the wall in wall units::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.y_plus(Quantity(2, "mm"))      # 107.5 ± 4.6 ± 8.1_corr

        :param y: the distance from the wall, one or an array
        :returns: y⁺ there
        """
        distance = _tools.with_units(y, "m", "the distance")

        def wall_units(given):
            return _q(np.asarray(given["y"].to("m").magnitude, dtype=float)/self._scales(given)[1], "")

        return self._found(wall_units, "y+", y=distance)

    def y(self, y_plus: Any) -> Quantity:
        """The distance from the wall at a value of y⁺: the height of a
        mesh's first cell center for a wall-resolved simulation (y⁺ of
        1), or the nearest a wall function's first point should be (30)::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.y(1)           # (0.01860 ± 0.00080 ± 0.0014_corr) mm
            wall.y(30)          # (0.558 ± 0.024 ± 0.042_corr) mm

        :param y_plus: the distance in wall units, one or an array
        :returns: the distance
        """
        target = np.asarray(y_plus.to("").magnitude if hasattr(y_plus, "units") else y_plus, dtype=float)
        if np.any(target < 0):
            raise ValueError("y+ can't be negative")
        return self._found(lambda given: _q(target*self._scales(given)[1]*1000, "mm"), "the distance")

    def u_plus(self, y_plus: Any) -> Quantity:
        """The velocity in wall units at a value of y⁺, by Spalding's
        formula, which holds from the wall out through the logarithmic
        layer::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.u_plus(100)            # 16.077
            wall.u_plus([1, 10, 100])   # [0.99984 8.2945 16.077]

        :param y_plus: the distance in wall units, one or an array
        :returns: u⁺ there
        """
        target = np.asarray(y_plus.to("").magnitude if hasattr(y_plus, "units") else y_plus, dtype=float)
        if np.any(target < 0):
            raise ValueError("y+ can't be negative")
        return _q(np.vectorize(_spalding_u)(target), "")

    def u(self, y: Any) -> Quantity:
        """The mean velocity at a distance from the wall::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.u(Quantity(2, "mm"))       # (13.119 ± 0.064 ± 1.1_corr) m/s, of the stream's 20 m/s

        :param y: the distance from the wall, one or an array
        :returns: the velocity there
        """
        distance = _tools.with_units(y, "m", "the distance")
        if np.any(np.asarray(distance.magnitude) < 0):
            raise ValueError("the distance from the wall can't be negative")

        def velocity(given):
            u_tau, length = self._scales(given)
            return _q(u_tau*np.vectorize(_spalding_u)(np.asarray(given["y"].to("m").magnitude, dtype=float)/length), "m/s")

        return self._found(velocity, "the velocity", y=distance)

    def layer(self, y: Any) -> str:
        """Which layer a distance from the wall is in: ``"viscous
        sublayer"`` (y⁺ to 5), ``"buffer layer"`` (to 30) or
        ``"logarithmic layer"``

        In air over a flat plate::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.layer(Quantity(0.05, "mm"))    # "viscous sublayer"
            wall.layer(Quantity(2, "mm"))       # "logarithmic layer"

        :param y: the distance from the wall
        :returns: the layer's name
        """
        value = _tools.number(self.y_plus(y), "")
        return "viscous sublayer" if value <= SUBLAYER else "buffer layer" if value < LOG_LAYER else "logarithmic layer"

    # ------------------------------------------------------------- showing

    def plot(self, y: Any = None, ax: Any = None) -> Any:
        """Plot the law of the wall, u⁺ against y⁺, with the sublayer's
        line and the logarithmic law, and distances marked on it::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            wall.plot(y=Quantity([0.05, 2], "mm"))      # with 0.05 mm and 2 mm from the wall marked

        :param y: distances from the wall to mark, a quantity or an array
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._wall_plot import law

        return law(self, y, ax)

    def steps(self, y: Any = None) -> Steps:
        """How the wall's scales are worked out, and with a distance the
        velocity there, as the lines of a ``%%kilojoule`` cell::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            print(wall.steps().source)          # the lines, to copy into a %%kilojoule cell
            wall.steps(Quantity(2, "mm"))       # as a cell's last line: the scales, then the velocity 2 mm out, shown

        :param y: a distance from the wall, to find the velocity at
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._wall_steps import wall_steps

        return wall_steps(self, y)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        return [("shear stress on the wall", _tools.shown(self.tau_w)), ("friction velocity", _tools.shown(self.u_tau)),
                ("viscous length", _tools.shown(self.viscous_length)), ("distance at y+ = 1", _tools.shown(self.y(1))),
                ("viscous sublayer, to y+ = 5", _tools.shown(self.y(SUBLAYER))),
                ("logarithmic layer, from y+ = 30", _tools.shown(self.y(LOG_LAYER)))]

    def table(self) -> str:
        """The wall's scales, as text to print::

            rho, mu = Quantity(1.2, "kg/m^3"), Quantity(18, "uPa*s")        # air
            wall = kj.wall.Wall.of_plate(U=Quantity(20, "m/s"), x=Quantity(1.5, "m"), rho=rho, mu=mu)
            print(wall.table())
            # Wall(tau_w=0.78042 Pa of a flat plate)
            # shear stress on the wall = 0.78042 Pa
            # friction velocity = 0.80644 m/s
            # viscous length = 18.6 μm
            # distance at y+ = 1 = 0.0186 mm
            # viscous sublayer, to y+ = 5 = 0.093001 mm
            # logarithmic layer, from y+ = 30 = 0.55801 mm

        :returns: the text, a line for each scale
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        where = {None: "", "plate": " of a flat plate", "pipe": " of a pipe", "profile": " of a pipe"}[self.source]
        return f"Wall(tau_w={_tools.said(self.tau_w)}{where})"


def _pipe_mean(R_plus: float) -> tuple[float, float]:
    """``(mean velocity, centerline velocity)`` in wall units of a pipe
    whose radius is `R_plus` wall units, with Spalding's profile from
    the wall to the axis: the profile gives y⁺ from u⁺, so the mean is an
    integral over u⁺"""
    center = _spalding_u(R_plus)
    u = np.linspace(0.0, center, 4001)
    ku = KAPPA*u
    slope = 1 + math.exp(-KAPPA*B)*KAPPA*(np.exp(ku) - 1 - ku - ku**2/2)           # dy+/du+
    return 2*float(np.trapezoid(u*(R_plus - _spalding_y(u))*slope, u))/R_plus**2, center


class PipeProfile:
    """The velocity across a smooth pipe in turbulent flow::

        profile = kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)
        profile.u(Quantity(1, "cm")), profile.U_max, profile.f
        profile.plot()

    By the law of the wall, with the distance from the wall in place of
    y, out to the axis: the friction velocity is the one whose profile
    adds up to the pipe's mean velocity, which is how the friction law
    of a smooth pipe is derived. And by the power law that stands in for
    it, the velocity as the distance from the wall to the power 1/n,
    with the same mean velocity.

    :param V: the mean velocity
    :param D: the pipe's inner diameter
    :param rho: the fluid's density
    :param mu: the fluid's dynamic viscosity
    :param n: the power law's exponent: 7 suits Reynolds numbers near
        100,000, and it rises slowly with the Reynolds number
    """

    def __init__(self, V: Any, D: Any, rho: Any, mu: Any, n: Any = 7) -> None:
        self.V, self.D = _positive(V, "m/s", "the mean velocity"), _positive(D, "m", "the diameter")
        self.n = _positive(n, "", "the power law's exponent")
        self._given = {"V": self.V, "D": self.D, "rho": _positive(rho, "kg/m^3", "the density"),
                       "mu": _positive(mu, "Pa*s", "the viscosity"), "n": self.n}
        self._solution = _tools.propagated(self._solve, self._given, what="the pipe's profile")
        if _tools.number(self._solution["Re"], "") < 4000:
            raise ValueError(f"the flow isn't turbulent: its Reynolds number is {_tools.number(self._solution['Re'], ''):.5g}, "
                             "and the law of the wall is a turbulent flow's")
        #: the pipe's wall, with the shear stress the profile gives it
        self.wall = Wall(self._solution["tau_w"], self._given["rho"], self._given["mu"])
        self.wall.source, self.wall._flow = "profile", {"V": self.V, "D": self.D, "Re": self._solution["Re"]}
        self._formulas = self.wall.formulas + _tools.used("fluids.turbulent_pipe_power_law", "fluids.power_law_mean_velocity")
        from .references import _sources

        _sources.record_software("SciPy", "solving equations")

    @staticmethod
    def _solve(given: dict) -> dict:
        V, D, rho, mu, n = (_tools.number(given[name], units) for name, units in (
            ("V", "m/s"), ("D", "m"), ("rho", "kg/m^3"), ("mu", "Pa*s"), ("n", "")))
        R, nu = D/2, mu/rho

        def short(u_tau):
            return u_tau*_pipe_mean(R*u_tau/nu)[0] - V

        u_tau = scipy.optimize.brentq(short, 1e-5*V, V, xtol=1e-15, rtol=1e-12)
        center = u_tau*_pipe_mean(R*u_tau/nu)[1]
        return {"Re": _q(V*D/nu, ""), "tau_w": _q(rho*u_tau**2, "Pa"), "u_tau": _q(u_tau, "m/s"), "U_max": _q(center, "m/s"),
                "f": _q(8*(u_tau/V)**2, ""), "U_max_power": _q(V*(n + 1)*(2*n + 1)/(2*n*n), "m/s")}

    @property
    def Re(self) -> Quantity:
        """The pipe's Reynolds number"""
        return self._solution["Re"]

    @property
    def u_tau(self) -> Quantity:
        """The friction velocity whose law-of-the-wall profile has the
        pipe's mean velocity"""
        return self._solution["u_tau"]

    @property
    def f(self) -> Quantity:
        """The Darcy friction factor that goes with that friction
        velocity: what the law of the wall gives a smooth pipe"""
        return self._solution["f"]

    @property
    def U_max(self) -> Quantity:
        """The velocity on the pipe's axis, by the law of the wall"""
        return self._solution["U_max"]

    @property
    def U_max_power(self) -> Quantity:
        """The velocity on the pipe's axis, by the power law"""
        return self._solution["U_max_power"]

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the profile
        rests on, each with its source"""
        return list(dict.fromkeys(self._formulas))

    def u(self, r: Any, law: str = "wall") -> Quantity:
        """The mean velocity at a radius::

            rho, mu = Quantity(998, "kg/m^3"), Quantity(1, "mPa*s")         # water
            profile = kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)
            profile.u(Quantity(4, "cm"))                # 1.9793 m/s, 1 cm from the wall
            profile.u(Quantity(4, "cm"), law="power")   # 1.946 m/s by the power law
            profile.u(Quantity([0, 2, 4], "cm"))        # [2.339 2.225 1.9793] m/s

        :param r: the distance from the pipe's axis, one or an array
        :param law: ``"wall"`` for the law of the wall, ``"power"`` for
            the power law
        :returns: the velocity there
        """
        if law not in ("wall", "power"):
            raise ValueError("law is 'wall' or 'power'")
        radius = _tools.with_units(r, "m", "the radius")
        R = _tools.number(self.D, "m")/2
        numbers = np.asarray(radius.to("m").magnitude, dtype=float)
        if np.any(numbers < 0) or np.any(numbers > R*(1 + 1e-12)):
            raise ValueError(f"the radius is from 0 to the pipe's, {R*1000:.5g} mm")

        def velocity(given):
            found = self._solve(given)
            R = _tools.number(given["D"], "m")/2
            away = np.maximum(R - np.asarray(given["r"].to("m").magnitude, dtype=float), 0.0)
            if law == "power":
                return _q(_tools.number(found["U_max_power"], "m/s")*(away/R)**(1/_tools.number(given["n"], "")), "m/s")
            u_tau = _tools.number(found["u_tau"], "m/s")
            length = _tools.number(given["mu"], "Pa*s")/(_tools.number(given["rho"], "kg/m^3")*u_tau)
            return _q(u_tau*np.vectorize(_spalding_u)(away/length), "m/s")

        return _tools.propagated(velocity, {**self._given, "r": radius}, what="the velocity")

    def plot(self, ax: Any = None) -> Any:
        """Plot the velocity across the pipe by both laws, beside the
        parabola of a laminar flow at the same flow rate::

            rho, mu = Quantity(998, "kg/m^3"), Quantity(1, "mPa*s")         # water
            profile = kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)
            profile.plot()

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._wall_plot import pipe

        return pipe(self, ax)

    def _rows(self):
        return [("Reynolds number", _tools.shown(self.Re)), ("friction velocity", _tools.shown(self.u_tau)),
                ("Darcy friction factor", _tools.shown(self.f)), ("velocity on the axis, law of the wall", _tools.shown(self.U_max)),
                ("velocity on the axis, power law", _tools.shown(self.U_max_power)),
                ("viscous sublayer", _tools.shown(self.wall.sublayer_thickness))]

    def table(self) -> str:
        """The profile's results, as text to print::

            rho, mu = Quantity(998, "kg/m^3"), Quantity(1, "mPa*s")         # water
            profile = kj.wall.PipeProfile(V=Quantity(2, "m/s"), D=Quantity(10, "cm"), rho=rho, mu=mu)
            print(profile.table())
            # PipeProfile(V=2 m/s, D=10 cm, n=7)
            # Reynolds number = 1.996×10⁵
            # friction velocity = 0.091522 m/s
            # Darcy friction factor = 0.016753
            # velocity on the axis, law of the wall = 2.339 m/s
            # velocity on the axis, power law = 2.449 m/s
            # viscous sublayer = 0.054741 mm

        :returns: the text, a line for each result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        return f"PipeProfile(V={_tools.said(self.V)}, D={_tools.said(self.D)}, n={_tools.said(self.n)})"
