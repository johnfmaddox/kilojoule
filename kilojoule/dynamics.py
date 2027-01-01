"""The motion of particles: ``kj.dynamics``

A :class:`Projectile` is a particle in flight under gravity alone. Give
what is known of the launch and of where it lands or what it must hit,
and it finds the rest, draws the path and shows the steps. ::

    shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
    shot.range, shot.time_of_flight, shot.peak_height
    shot.at(t=Quantity(1.2, "s")).velocity
    shot.plot()

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure. A solved tool names the ones it used (``shot.formulas``), in
a ``%%kilojoule`` cell a line that ends in one shows its steps, and a
value given with an uncertainty is followed into every result.

Angles are positive counterclockwise from the x axis, x is horizontal
and y is up.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from . import _tools
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Projectile"]

_NAN = float("nan")


def _given(value, units, what):
    """`value`, checked to be a quantity that converts to `units`"""
    if not hasattr(value, "units"):
        raise TypeError(f"{what} has units, so it's given as a quantity (in {units}, or anything that converts), "
                        f"not the number {value!r}")
    try:
        value.to(units)
    except Exception as error:
        raise ValueError(f"{what} must be in {units} or units that convert ({error})") from None
    return value


def _positive(value, units, what):
    found = _given(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


def _q(value, units):
    return Quantity(float(value), units)


def _gravity():
    from . import constants

    return Quantity(float(constants.gravity.to("m/s^2").magnitude), "m/s^2", exact=True)


class _Tool:
    """What the tools share: the solved values, with their uncertainty,
    and the ways a solved tool is shown"""

    _NOUN = "motion"

    def _run(self, **given):
        """Solve with these values, each result with its uncertainty"""
        self._given = {name: value for name, value in given.items() if value is not None}
        self._solution = _tools.propagated(self._solve, self._given, what=f"the {self._NOUN}")
        self._formulas = []

    def _solve(self, given):
        raise NotImplementedError

    def _note(self, *names):
        self._formulas = _tools.used(*dict.fromkeys(names))

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on"""
        return list(self._formulas)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        raise NotImplementedError

    def table(self) -> str:
        """The solution, as text to print"""
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"


# --------------------------------------------------------------- projectile


class Instant:
    """A projectile at one instant of its flight: where it is and how it
    moves

    :meth:`Projectile.at` makes one.

    :param values: its values by name: ``t``, ``x``, ``y``, ``v_x``,
        ``v_y``, ``speed`` and ``angle``
    :ivar t: the time since launch
    :ivar x: its horizontal distance from the launch point
    :ivar y: its height above the ground
    :ivar v_x: its horizontal velocity
    :ivar v_y: its vertical velocity, positive upward
    :ivar speed: its speed
    :ivar angle: the angle of its velocity above the horizontal, negative
        on the way down
    """

    def __init__(self, values: dict) -> None:
        self.t, self.x, self.y = values["t"], values["x"], values["y"]
        self.v_x, self.v_y = values["v_x"], values["v_y"]
        self.speed, self.angle = values["speed"], values["angle"]

    @property
    def position(self) -> Quantity:
        """Where it is, a vector from the point on the ground under the
        launch"""
        from ._tensors._matrix import vector

        return vector([self.x, self.y])

    @property
    def velocity(self) -> Quantity:
        """Its velocity, a vector"""
        from ._tensors._matrix import vector

        return vector([self.v_x, self.v_y])

    def __repr__(self):
        return (f"Instant(t={_tools.said(self.t)}, x={_tools.said(self.x)}, y={_tools.said(self.y)}, "
                f"speed={_tools.said(self.speed)})")


def _flight(v_0, theta, y_0, g):
    """The numbers of a flight from its launch: time of flight, range,
    peak and the velocity it lands with, in SI"""
    v_x, v_y0 = v_0*math.cos(theta), v_0*math.sin(theta)
    under = v_y0**2 + 2*g*y_0
    if under < 0:
        raise ValueError("the projectile never reaches the ground's level: it is launched from below it, too slowly")
    t_f = (v_y0 + math.sqrt(under))/g
    t_peak = max(v_y0, 0.0)/g
    v_yf = v_y0 - g*t_f
    return {"v_x": v_x, "v_y0": v_y0, "t_f": t_f, "R": v_x*t_f, "t_peak": t_peak, "x_peak": v_x*t_peak,
            "h": y_0 + max(v_y0, 0.0)**2/(2*g), "v_yf": v_yf, "speed_f": math.hypot(v_x, v_yf),
            "angle_f": math.atan2(v_yf, v_x)}


def _angles_through(v_0, x, rise, g):
    """The two launch angles, low and high, whose path passes a point a
    horizontal distance `x` away and `rise` above the launch; they are
    equal where the point is at the edge of what the speed reaches"""
    A = g*x**2/(2*v_0**2)
    under = x**2 - 4*A*(A + rise)
    if under < 0:
        farthest = v_0/g*math.sqrt(max(v_0**2 - 2*g*rise, 0.0))
        raise ValueError(f"at {v_0:.5g} m/s the projectile can't reach a point {x:.5g} m away and {rise + 0.0:.5g} m "
                         f"above its launch: the farthest it gets at that height is {farthest:.5g} m")
    root = math.sqrt(under)
    return math.atan((x - root)/(2*A)), math.atan((x + root)/(2*A))


def _speed_through(theta, x, rise, g):
    """The launch speed whose path at this angle passes the point"""
    below = 2*math.cos(theta)**2*(x*math.tan(theta) - rise)
    if not below > 0:
        raise ValueError("at this launch angle no speed reaches the point: the angle is at or below the line of sight "
                         "to it")
    return math.sqrt(g*x**2/below)


class Projectile(_Tool):
    """A particle in flight under gravity alone, from its launch to the
    ground::

        shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
        shot.range, shot.time_of_flight, shot.peak_height, shot.impact_speed

        lob = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), range=Quantity(30, "m"), path="high")
        lob.angle, lob.angles

    Give the launch speed and angle; or one of them with where the
    projectile lands (`range`) or a point its path passes (`target`), and
    the other is found. A speed reaches a point by two paths, a low one
    and a high one: `path` says which, and ``angles`` has both.

    The ground is level, at y = 0, and the projectile is launched from
    x = 0 at the height `y_0`.

    :param v_0: the launch speed
    :param angle: the launch angle above the horizontal; negative for a
        launch downward
    :param y_0: the height it is launched from, above the ground it lands
        on
    :param g: the gravitational acceleration (default: standard gravity,
        9.80665 m/s²)
    :param range: in place of `v_0` or `angle`, the horizontal distance to
        where it lands
    :param target: in place of `v_0` or `angle`, a point its path passes:
        ``(x, y)``, a horizontal distance from the launch and a height
        above the ground
    :param path: ``"low"`` or ``"high"``: which of the two angles that
        reach a point, when the angle is what's found
    :raises TypeError: for a value with units given as a plain number, or
        for too few or too many values
    :raises ValueError: for a point the launch can't reach
    """

    _NOUN = "projectile"

    def __init__(self, *, v_0: Any = None, angle: Any = None, y_0: Any = None, g: Any = None, range: Any = None,
                 target: Any = None, path: str = "low") -> None:
        if path not in ("low", "high"):
            raise ValueError(f"path is 'low' or 'high', not {path!r}")
        if range is not None and target is not None:
            raise TypeError("give where it lands, range=, or a point of its path, target=, not both")
        aim = range is not None or target is not None
        if (v_0 is None) + (angle is None) != (1 if aim else 0):
            raise TypeError("give the launch speed and the launch angle, v_0= and angle=; or one of them with range= "
                            "or target=, and the other is found")
        if target is not None:
            if not isinstance(target, (tuple, list)) or len(target) != 2:
                raise TypeError("target= is a point, (x, y): a horizontal distance from the launch and a height "
                                "above the ground")
            target = (_positive(target[0], "m", "the target's distance"), _given(target[1], "m", "the target's height"))
        self.path = path
        self._run(
            v_0=None if v_0 is None else _positive(v_0, "m/s", "the launch speed"),
            theta=None if angle is None else _given(angle, "rad", "the launch angle"),
            y_0=Quantity(0, "m") if y_0 is None else _given(y_0, "m", "the launch height"),
            g=_gravity() if g is None else _positive(g, "m/s^2", "the gravitational acceleration"),
            R=None if range is None else _positive(range, "m", "the range"),
            x_T=None if target is None else target[0], y_T=None if target is None else target[1])
        names = ["dynamics.projectile_height", "dynamics.projectile_horizontal_position",
                 "dynamics.projectile_vertical_velocity", "dynamics.speed_from_components",
                 "dynamics.projectile_peak_height"]
        if aim:
            names.insert(0, "dynamics.projectile_trajectory")
        self._note(*names)

    def _solve(self, given):
        value = {name: _tools.number(given[name], units) if name in given else _NAN
                 for name, units in (("v_0", "m/s"), ("theta", "rad"), ("y_0", "m"), ("g", "m/s^2"), ("R", "m"),
                                     ("x_T", "m"), ("y_T", "m"))}
        v_0, theta, y_0, g = value["v_0"], value["theta"], value["y_0"], value["g"]
        other = _NAN
        if not math.isnan(value["R"]) or not math.isnan(value["x_T"]):
            # the point the path passes: where it lands, on the ground, or the target
            x, rise = (value["R"], -y_0) if not math.isnan(value["R"]) else (value["x_T"], value["y_T"] - y_0)
            if math.isnan(theta):
                low, high = _angles_through(v_0, x, rise, g)
                theta, other = (low, high) if self.path == "low" else (high, low)
            else:
                v_0 = _speed_through(theta, x, rise, g)
        if not -math.pi/2 < theta < math.pi/2:
            raise ValueError("the launch angle is between -90 and 90 degrees from the horizontal")
        flight = _flight(v_0, theta, y_0, g)
        return {"v_0": _q(v_0, "m/s"), "theta": _q(math.degrees(theta), "deg"),
                "theta_other": _q(math.degrees(other), "deg"), "y_0": _q(y_0, "m"), "g": _q(g, "m/s^2"),
                "t_f": _q(flight["t_f"], "s"), "R": _q(flight["R"], "m"), "h": _q(flight["h"], "m"),
                "t_peak": _q(flight["t_peak"], "s"), "x_peak": _q(flight["x_peak"], "m"),
                "v_x": _q(flight["v_x"], "m/s"), "v_y0": _q(flight["v_y0"], "m/s"),
                "v_yf": _q(flight["v_yf"], "m/s"), "speed_f": _q(flight["speed_f"], "m/s"),
                "angle_f": _q(math.degrees(flight["angle_f"]), "deg")}

    # -- what it was given or found

    @property
    def v_0(self) -> Quantity:
        """The launch speed"""
        return self._solution["v_0"]

    @property
    def angle(self) -> Quantity:
        """The launch angle above the horizontal"""
        return self._solution["theta"]

    @property
    def angles(self) -> tuple[Quantity, ...]:
        """The launch angles that reach the point given, the low path's
        and then the high path's; the one angle, if it was given"""
        if math.isnan(_tools.number(self._solution["theta_other"], "deg")):
            return (self.angle,)
        both = (self._solution["theta"], self._solution["theta_other"])
        return both if self.path == "low" else both[::-1]

    @property
    def y_0(self) -> Quantity:
        """The height it is launched from"""
        return self._solution["y_0"]

    @property
    def g(self) -> Quantity:
        """The gravitational acceleration"""
        return self._solution["g"]

    # -- the flight

    @property
    def time_of_flight(self) -> Quantity:
        """The time from launch to landing"""
        return self._solution["t_f"]

    @property
    def range(self) -> Quantity:
        """The horizontal distance from the launch to where it lands"""
        return self._solution["R"]

    @property
    def peak_height(self) -> Quantity:
        """The greatest height it reaches, above the ground; the launch
        height for a launch downward"""
        return self._solution["h"]

    @property
    def peak(self) -> Instant:
        """The instant it is highest"""
        return self.at(t=self._solution["t_peak"])

    @property
    def impact(self) -> Instant:
        """The instant it lands"""
        return self.at(t=self.time_of_flight)

    @property
    def impact_speed(self) -> Quantity:
        """The speed it lands with"""
        return self._solution["speed_f"]

    @property
    def impact_angle(self) -> Quantity:
        """The angle of its velocity as it lands, above the horizontal:
        negative, since it is coming down"""
        return self._solution["angle_f"]

    def at(self, *, t: Any = None, x: Any = None) -> Instant:
        """The projectile at an instant of its flight

        :param t: the time since launch
        :param x: in place of the time, its horizontal distance from the
            launch
        :returns: where it is and how it moves then
        :raises TypeError: unless one of the two is given
        :raises ValueError: for an instant before the launch, or a
            distance it never covers
        """
        if (t is None) == (x is None):
            raise TypeError("give the time since launch, t=, or the horizontal distance, x=, one of them")
        given = dict(self._given)
        if t is not None:
            given["t"] = _given(t, "s", "the time")
        else:
            given["x"] = _given(x, "m", "the distance")
        return Instant(_tools.propagated(self._instant, given, what="the projectile"))

    def _instant(self, given):
        found = self._solve({name: value for name, value in given.items() if name not in ("t", "x")})
        v_x, v_y0, g = (_tools.number(found[name], units) for name, units in (("v_x", "m/s"), ("v_y0", "m/s"),
                                                                                 ("g", "m/s^2")))
        y_0 = _tools.number(found["y_0"], "m")
        if "t" in given:
            t = _tools.number(given["t"], "s")
        else:
            if not v_x > 0:
                raise ValueError("a projectile launched straight up or down covers no horizontal distance")
            t = _tools.number(given["x"], "m")/v_x
        if t < 0:
            raise ValueError("an instant of the flight is at or after the launch")
        v_y = v_y0 - g*t
        return {"t": _q(t, "s"), "x": _q(v_x*t, "m"), "y": _q(y_0 + v_y0*t - g*t**2/2, "m"),
                "v_x": _q(v_x, "m/s"), "v_y": _q(v_y, "m/s"), "speed": _q(math.hypot(v_x, v_y), "m/s"),
                "angle": _q(math.degrees(math.atan2(v_y, v_x)), "deg")}

    # -- shown

    def plot(self, ax: Any = None, *, vectors: bool = True) -> Any:
        """Draw the path from the launch to the ground, with the peak and
        the range marked

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param vectors: ``False`` leaves out the velocity at the launch,
            the peak and the landing
        :returns: the Matplotlib axes
        """
        from ._dynamics_plot import projectile

        return projectile(self, ax, vectors)

    def steps(self) -> Steps:
        """How the flight is worked out, as the lines of a
        ``%%kilojoule`` cell that find it by hand

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._dynamics_steps import projectile_steps

        return projectile_steps(self)

    def _rows(self):
        rows = [("launch speed", _tools.said(self.v_0)), ("launch angle", _tools.said(self.angle))]
        if len(self.angles) > 1:
            rows.append(("the other angle that reaches it", _tools.said(self.angles[1 if self.path == "low" else 0])))
        return rows + [("time of flight", _tools.said(self.time_of_flight)), ("range", _tools.said(self.range)),
                       ("peak height", _tools.said(self.peak_height)),
                       ("impact speed", _tools.said(self.impact_speed)),
                       ("impact angle", _tools.said(self.impact_angle))]

    def __repr__(self):
        return (f"Projectile(v_0={_tools.said(self.v_0)}, angle={_tools.said(self.angle)}, "
                f"y_0={_tools.said(self.y_0)})")
