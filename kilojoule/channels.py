"""Open channels: ``kj.channels``

A :class:`Channel` is a cross-section, a flow rate, a roughness and a
slope. It has the normal depth and the critical depth, the state of the
flow at any depth, the depths that share a specific energy and the ones
across a hydraulic jump, and the water surface where the depth changes
gradually along it::

    canal = kj.channels.Channel(kj.channels.Trapezoid(b=Quantity(3, "m"), z=2), Q=Quantity(20, "m^3/s"), n=0.015,
                                slope=0.001)
    canal.normal_depth, canal.critical_depth, canal.kind
    backwater = canal.profile(Quantity(2.5, "m"))      # the surface upstream of a dam that holds 2.5 m
    backwater.length, backwater.kind
    backwater.plot()

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. A result names the ones it used
(``.formulas``), in a ``%%kilojoule`` cell a line that ends in one shows
its steps, and a value given with an uncertainty is followed into every
result.
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from ._lazy import scipy
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Channel", "Circle", "Jump", "Profile", "Rectangle", "Section", "State", "Trapezoid", "Triangle"]

#: standard gravity, m/s²
G = 9.80665
#: how near the normal depth a profile that approaches it is taken to end, as a part of that depth
NEAR = 0.01


def _q(value: float, units: str) -> Quantity:
    return Quantity(float(value), units)


def _positive(value: Any, units: str, what: str) -> Quantity:
    found = _tools.with_units(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


# ------------------------------------------------------------------ sections


class Section:
    """The cross-section of a channel: its flow area, wetted perimeter
    and top width at a depth; :class:`Rectangle`, :class:`Trapezoid`,
    :class:`Triangle` and :class:`Circle` are the ones to make::

        section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)     # a 3 m bed, and sides that go out 2 m for each 1 m up
        section.area(Quantity(2, "m"))                # 14 m² of water where it is 2 m deep
        section.wetted_perimeter(Quantity(2, "m"))    # 11.944 m of bed and sides under it
        section.top_width(Quantity(2, "m"))           # 11 m across the surface

    Each of these takes the depth of the flow as a quantity, measured up
    from the section's lowest point.
    """

    #: what the section is called, and its formulas' option
    shape = ""
    #: the deepest the flow can be, m; none for an open section
    _deepest = math.inf

    def _given(self) -> dict:
        """Its dimensions by name, as quantities"""
        raise NotImplementedError

    def _numbers(self, given: dict | None = None) -> tuple:
        """Its dimensions as SI numbers: its own, or those `given`"""
        raise NotImplementedError

    @staticmethod
    def _geometry(y: float, *numbers: float) -> tuple[float, float, float, float]:
        """``(area, wetted perimeter, top width, first moment of the area
        about the surface)`` at the depth `y`, all in SI"""
        raise NotImplementedError

    def _at(self, y: Any) -> tuple[float, float, float, float]:
        depth = _tools.number(_positive(y, "m", "the depth"), "m")
        if depth > self._deepest:
            raise ValueError(f"the depth can't be more than the section's height, {self._deepest:g} m")
        return self._geometry(depth, *self._numbers())

    def _found(self, y: Any, units: str, pick: Any, what: str) -> Quantity:
        """One result at the depth `y`, which `pick` takes from what
        :meth:`_geometry` gives, with the uncertainty that the depth's and
        the section's own dimensions' give it"""
        depth = _positive(y, "m", "the depth")
        self._at(depth)                                 # refuses a depth above a closed section

        def result(given):
            return _q(pick(*self._geometry(_tools.number(given["y"], "m"), *self._numbers(given))), units)

        return _tools.propagated(result, {"y": depth, **self._given()}, what=what)

    def area(self, y: Any) -> Quantity:
        """The flow area at a depth::

            section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)
            section.area(Quantity(2, "m"))      # 14 m²: 2 m deep, 3 m wide at the bed and 11 m at the surface

        :param y: the depth of the flow
        :returns: the area
        """
        return self._found(y, "m^2", lambda area, perimeter, width, moment: area, "the flow area")

    def wetted_perimeter(self, y: Any) -> Quantity:
        """The length of the section's wall under water at a depth::

            section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)
            section.wetted_perimeter(Quantity(2, "m"))      # 11.944 m: the 3 m bed, and 4.4721 m up each side

        :param y: the depth of the flow
        :returns: the wetted perimeter
        """
        return self._found(y, "m", lambda area, perimeter, width, moment: perimeter, "the wetted perimeter")

    def top_width(self, y: Any) -> Quantity:
        """The width of the water surface at a depth::

            section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)
            section.top_width(Quantity(2, "m"))      # 11 m: the 3 m bed, and 4 m out on each side

        :param y: the depth of the flow
        :returns: the top width
        """
        return self._found(y, "m", lambda area, perimeter, width, moment: width, "the top width")

    def hydraulic_radius(self, y: Any) -> Quantity:
        """The flow area over the wetted perimeter at a depth::

            section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)
            section.hydraulic_radius(Quantity(2, "m"))      # 1.1721 m: 14 m² over 11.944 m

        :param y: the depth of the flow
        :returns: the hydraulic radius
        """
        return self._found(y, "m", lambda area, perimeter, width, moment: area/perimeter, "the hydraulic radius")

    def hydraulic_depth(self, y: Any) -> Quantity:
        """The flow area over the top width at a depth: the depth of a
        rectangular channel with the same area and surface::

            section = kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)
            section.hydraulic_depth(Quantity(2, "m"))      # 1.2727 m: 14 m² over 11 m

        :param y: the depth of the flow
        :returns: the hydraulic depth
        """
        return self._found(y, "m", lambda area, perimeter, width, moment: area/width, "the hydraulic depth")

    def __repr__(self):
        said = ", ".join(f"{name}={_tools.said(value)}" for name, value in self._given().items())
        return f"{type(self).__name__}({said})"


class Trapezoid(Section):
    """A channel with a flat bed and sloping sides::

        kj.channels.Trapezoid(b=Quantity(3, "m"), z=2)

    :param b: the width of the bed
    :param z: the sides' slope: how far a side goes out for a unit it
        rises, so 0 is a vertical wall
    """

    shape = "trapezoid"

    def __init__(self, b: Any, z: Any) -> None:
        self.b = _positive(b, "m", "the bed's width")
        self.z = _tools.with_units(z, "", "the side slope")
        if _tools.number(self.z, "") < 0:
            raise ValueError("the side slope can't be negative")

    def _given(self):
        return {"b": self.b, "z": self.z}

    def _numbers(self, given=None):
        given = given or self._given()
        return _tools.number(given["b"], "m"), _tools.number(given["z"], "")

    @staticmethod
    def _geometry(y, b, z):
        return (b + z*y)*y, b + 2*y*math.sqrt(1 + z*z), b + 2*z*y, b*y*y/2 + z*y**3/3


class Rectangle(Trapezoid):
    """A channel with a flat bed and vertical walls::

        kj.channels.Rectangle(b=Quantity(4, "m"))

    :param b: its width
    """

    shape = "rectangle"

    def __init__(self, b: Any) -> None:
        super().__init__(b, 0.0)

    def _given(self):
        return {"b": self.b}

    def _numbers(self, given=None):
        given = given or self._given()
        return _tools.number(given["b"], "m"), 0.0


class Triangle(Section):
    """A channel whose two sloping sides meet at the bottom::

        kj.channels.Triangle(z=1.5)

    :param z: the sides' slope: how far a side goes out for a unit it
        rises
    """

    shape = "triangle"

    def __init__(self, z: Any) -> None:
        self.z = _tools.with_units(z, "", "the side slope")
        if not _tools.number(self.z, "") > 0:
            raise ValueError("the side slope must be positive")

    def _given(self):
        return {"z": self.z}

    def _numbers(self, given=None):
        given = given or self._given()
        return (_tools.number(given["z"], ""),)

    @staticmethod
    def _geometry(y, z):
        return Trapezoid._geometry(y, 0.0, z)


class Circle(Section):
    """A round pipe that flows partly full::

        kj.channels.Circle(D=Quantity(1.2, "m"))

    :param D: its inner diameter
    """

    shape = "circle"

    def __init__(self, D: Any) -> None:
        self.D = _positive(D, "m", "the diameter")
        self._deepest = _tools.number(self.D, "m")

    def _given(self):
        return {"D": self.D}

    def _numbers(self, given=None):
        given = given or self._given()
        return (_tools.number(given["D"], "m"),)

    @staticmethod
    def _geometry(y, D):
        y = min(y, D)
        half = math.acos(max(-1.0, min(1.0, 1 - 2*y/D)))      # half the angle the surface subtends at the center
        area = D*D/8*(2*half - math.sin(2*half))
        moment = D**3/24*(3*math.sin(half) - math.sin(half)**3 - 3*half*math.cos(half))
        return area, D*half, D*math.sin(half), moment


# ------------------------------------------------------------- numbers' core


def _flow(y: float, Q: float, n: float, geometry: Any, numbers: tuple) -> dict:
    """The flow at the depth `y`, all in SI numbers"""
    A, P, T, moment = geometry(y, *numbers)
    R = A/P
    V = Q/A
    return {"y": y, "A": A, "P": P, "T": T, "R": R, "V": V, "Fr": V/math.sqrt(G*A/T) if T > 0 else 0.0,
            "E": y + V*V/(2*G), "S_f": (n*V/R**(2/3))**2, "M": Q*Q/(G*A) + moment}


def _limit(numbers: tuple, geometry: Any) -> float:
    """The deepest depth to look for a root at: just under a pipe's
    crown, or far above any open channel's flow"""
    return 0.999999*numbers[0] if geometry is Circle._geometry else 1e4


def _normal(Q: float, n: float, S: float, geometry: Any, numbers: tuple) -> float:
    """The normal depth, or NaN for a bed that doesn't fall"""
    if not S > 0:
        return math.nan

    def short(y):
        A, P, _, _ = geometry(y, *numbers)
        return A*(A/P)**(2/3)*math.sqrt(S)/n - Q

    top = _limit(numbers, geometry)
    if geometry is Circle._geometry:
        # a pipe carries the most at about 0.94 of its diameter: the normal depth is the lower of the two
        top = scipy.optimize.minimize_scalar(lambda y: -short(y), bounds=(0.5*numbers[0], top), method="bounded").x
        if short(top) < 0:
            raise ValueError("the pipe can't carry that flow with a free surface: it runs full, under pressure")
    return scipy.optimize.brentq(short, 1e-9, top, xtol=1e-14, rtol=1e-13)


def _critical(Q: float, geometry: Any, numbers: tuple) -> float:
    """The critical depth: where the Froude number is 1"""

    def over(y):
        A, _, T, _ = geometry(y, *numbers)
        return Q*Q*T/(G*A**3) - 1

    top = _limit(numbers, geometry)
    if over(top) > 0:
        raise ValueError("the pipe can't carry that flow with a free surface: it runs full, under pressure")
    return scipy.optimize.brentq(over, 1e-9, top, xtol=1e-14, rtol=1e-13)


def _other(y: float, key: str, Q: float, n: float, geometry: Any, numbers: tuple, y_c: float) -> float:
    """The other depth with the same specific energy (`key` ``"E"``) or
    the same momentum function (``"M"``) as the depth `y`: on the other
    side of the critical depth"""
    want = _flow(y, Q, n, geometry, numbers)[key]

    def off(depth):
        return _flow(depth, Q, n, geometry, numbers)[key] - want

    if abs(y - y_c) < 1e-12*y_c:
        return y_c
    if y < y_c:
        high = y_c*1.000001
        top = _limit(numbers, geometry)
        while off(high) < 0:
            if high >= top:
                raise ValueError("the depth on the other side of the critical depth is above the pipe's crown")
            high = min(2*high, top)
        return scipy.optimize.brentq(off, y_c, high, xtol=1e-14, rtol=1e-13)
    low = y_c
    while off(low) < 0:
        low /= 2
        if low < 1e-12:
            raise ValueError("no depth below the critical depth matches")
    return scipy.optimize.brentq(off, low, y_c, xtol=1e-14, rtol=1e-13)


def _zone(y: float, y_n: float, y_c: float, S: float) -> str:
    """The name of the profile through the depth `y`: its slope's letter
    and its zone's number"""
    if S > 0 and math.isfinite(y_n):
        letter = "C" if abs(y_n - y_c) <= 1e-6*y_c else "M" if y_n > y_c else "S"
    else:
        letter = "H" if S == 0 else "A"
    upper, lower = (max(y_n, y_c), min(y_n, y_c)) if letter in "MSC" else (math.inf, y_c)
    return f"{letter}{1 if y > upper else 3 if y < lower else 2}"


def _slope(y: float, Q: float, n: float, S: float, geometry: Any, numbers: tuple) -> float:
    """dy/dx at the depth `y`"""
    flow = _flow(y, Q, n, geometry, numbers)
    return (S - flow["S_f"])/(1 - flow["Fr"]**2)


def _distance(y_0: float, y_1: float, Q: float, n: float, S: float, geometry: Any, numbers: tuple) -> float:
    """The distance along the channel from the depth `y_0` to the depth
    `y_1`, positive downstream: the integral of dx/dy between them"""
    with warnings.catch_warnings():
        # next to the normal depth the integrand is as large as rounding lets it be, which the routine remarks on
        warnings.simplefilter("ignore", scipy.integrate.IntegrationWarning)
        found, _ = scipy.integrate.quad(lambda y: 1/_slope(y, Q, n, S, geometry, numbers), y_0, y_1, epsabs=0, epsrel=1e-9,
                                        limit=200)
    return found


# -------------------------------------------------------------------- results


class _Result:
    """What the results of a channel share: their values by name, the
    formulas they rest on, a table and steps"""

    _names: dict = {}

    def __init__(self, channel: Channel, values: dict, formulas: list) -> None:
        self.channel = channel
        self._values = values
        self._formulas = formulas

    def __getattr__(self, name):
        values = self.__dict__.get("_values", {})
        if name in values:
            return values[name]
        raise AttributeError(f"{type(self).__name__} has no {name!r}")

    def __dir__(self):
        return sorted({*super().__dir__(), *self._values})

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that it rests on,
        each with its source"""
        return list(self._formulas)

    def _rows(self):
        return [(label, _tools.shown(self._values[name]) if hasattr(self._values[name], "units") else str(self._values[name]))
                for name, label in self._names.items() if name in self._values]

    def table(self) -> str:
        """The results, as text to print::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            state = canal.at(Quantity(2, "m"))
            print(state.table())          # "State(y=2 m, subcritical)", then "depth = 2 m", "flow area = 8 m²", ...
            jump = canal.jump(Quantity(0.4, "m"))
            print(jump.table())           # "Jump(0.4 m to 1.9514 m, oscillating)", then "depth before = 0.4 m", ...
            backwater = canal.profile(Quantity(3, "m"))
            print(backwater.table())      # "Profile(M1, 3 m to 1.5355 m over 3886.7 m)", then "profile = M1", ...

        :returns: a line that names the result, then a line for each of its values
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)


class State(_Result):
    """The flow at one depth of a channel, from :meth:`Channel.at`:
    ``y``, ``A``, ``P`` (the wetted perimeter), ``B`` (the top width),
    ``R_h``, ``V``, ``Fr``, ``E`` (the specific energy), ``S_f`` (the
    friction slope), ``M`` (the momentum function) and ``regime``::

        canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                    slope=0.0008)
        state = canal.at(Quantity(2, "m"))      # where the water is 2 m deep
        state.V, state.Fr, state.regime         # 1.5 m/s, 0.3387 and "subcritical"
        state.E                                 # 2.1147 m: the depth and the velocity head

    :param channel: the channel it is of
    :param values: its values, by name
    :param formulas: the library's formulas it rests on
    """

    _names = {"y": "depth", "A": "flow area", "P": "wetted perimeter", "B": "top width", "R_h": "hydraulic radius",
              "V": "velocity", "Fr": "Froude number", "E": "specific energy", "S_f": "friction slope",
              "M": "momentum function", "regime": "regime"}

    def steps(self) -> Steps:
        """How the state is worked out, as the lines of a
        ``%%kilojoule`` cell::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            state = canal.at(Quantity(2, "m"))
            state.steps()                   # at the end of a cell: the area, the velocity, the Froude number, the specific
                                            # energy and the friction slope, each with its formula and its numbers
            print(state.steps().source)     # the lines themselves, to copy

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._channels_steps import state_steps

        return state_steps(self)

    def __repr__(self):
        return f"State(y={_tools.said(self._values['y'])}, {self._values['regime']})"


class Jump(_Result):
    """A hydraulic jump, from :meth:`Channel.jump`: ``y_1`` and ``y_2``
    (the depths before and after), ``Fr_1``, ``Fr_2``, ``V_1``, ``V_2``,
    ``head_loss``, ``power`` (what it dissipates, with a density) and
    ``kind`` (how strong it is)::

        canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                    slope=0.0008)
        jump = canal.jump(Quantity(0.4, "m"), rho=Quantity(998, "kg/m^3"))      # from a fast flow of water 0.4 m deep
        jump.y_2, jump.Fr_1, jump.kind      # (1.95 ± 0.18) m, 3.79 ± 0.83 and "oscillating"
        jump.head_loss, jump.power          # (1.20 ± 0.63) m and (140 ± 74) kW

    :param channel: the channel it is of
    :param values: its values, by name
    :param formulas: the library's formulas it rests on
    """

    _names = {"y_1": "depth before", "y_2": "depth after", "Fr_1": "Froude number before", "Fr_2": "Froude number after",
              "V_1": "velocity before", "V_2": "velocity after", "head_loss": "head lost", "power": "power dissipated",
              "kind": "kind"}

    def steps(self) -> Steps:
        """How the jump is worked out, as the lines of a
        ``%%kilojoule`` cell::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            jump = canal.jump(Quantity(0.4, "m"), rho=Quantity(998, "kg/m^3"))
            jump.steps()                   # at the end of a cell: the momentum function, the Froude number before, then
                                           # the depth after, the head lost and the power, each with its formula
            print(jump.steps().source)     # the lines themselves, to copy

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._channels_steps import jump_steps

        return jump_steps(self)

    def plot(self, ax: Any = None) -> Any:
        """Plot the channel's specific energy against depth, with the
        jump's two depths and the head lost between them::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            jump = canal.jump(Quantity(0.4, "m"))
            jump.plot()      # the curve, with 0.4 m marked 1, 1.95 m marked 2, and the 1.2 m of head lost between them

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._channels_plot import specific_energy

        return specific_energy(self.channel, [self._values["y_1"], self._values["y_2"]], ax, jump=True)

    def __repr__(self):
        return f"Jump({_tools.said(self._values['y_1'])} to {_tools.said(self._values['y_2'])}, {self._values['kind']})"


class Profile(_Result):
    """The water surface where the depth changes gradually, from
    :meth:`Channel.profile`: ``x`` and ``y`` (positions along the
    channel, positive downstream from where the depth was given, and
    the depth at each), ``length`` (how far it reaches), ``y_start``,
    ``y_end``, and ``kind``, its name: M1, S2 and so on::

        canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                    slope=0.0008)
        backwater = canal.profile(Quantity(3, "m"))      # the surface upstream of a dam that holds the water 3 m deep
        backwater.kind, backwater.length      # "M1" and -3886.7 m: it reaches 3886.7 m upstream
        backwater.y_end                       # 1.5355 m there, within 1 % of the normal depth
        backwater.x, backwater.y              # 81 positions along it, and the depth at each

    :param channel: the channel it is of
    :param values: its values, by name
    :param formulas: the library's formulas it rests on
    """

    _names = {"kind": "profile", "y_start": "depth at the start", "y_end": "depth at the end", "length": "length",
              "direction": "it runs"}

    def at(self, x: Any) -> Quantity:
        """The depth at a position along the profile::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            backwater = canal.profile(Quantity(3, "m"))      # upstream of a dam that holds the water 3 m deep
            backwater.at(Quantity(-1, "km"))                 # 2.3511 m: the depth 1 km upstream of the dam

        :param x: the position, positive downstream from where the depth
            was given
        :returns: the depth there, with the uncertainty of what the
            channel was given
        :raises ValueError: for a position the profile doesn't reach
        """
        where = _tools.with_units(x, "m", "the position")
        place = _tools.number(where, "m")
        end = _tools.number(self._values["length"], "m")
        if not min(0.0, end) - 1e-9*abs(end) <= place <= max(0.0, end) + 1e-9*abs(end):
            raise ValueError(f"the profile runs from 0 m to {end:.5g} m")
        if abs(place) <= 1e-12*abs(end):
            return self._values["y_start"]
        return self.channel.profile(self._values["y_start"], length=where, points=3).y_end

    def plot(self, ax: Any = None) -> Any:
        """Plot the water surface over the bed, with the normal and
        critical depths; with an uncertainty, the band the surface's
        end may be in::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            backwater = canal.profile(Quantity(3, "m"))
            backwater.plot()      # the surface from 3 m deep at the right to 3886.7 m upstream, over the sloping bed

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._channels_plot import profile

        return profile(self, ax)

    def steps(self, rows: int = 8) -> Steps:
        """The profile worked by hand, by the direct step method: the
        depth range divided into steps, and the length of each from the
        change of specific energy across it::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            backwater = canal.profile(Quantity(3, "m"))
            backwater.steps()                   # at the end of a cell: the first of 8 steps in full, then a table of them
                                                # all; they add up to -3547.9 m, within 8.7 % of the profile's -3886.7 m
            backwater.steps(20)                 # in 20 steps: -3728.7 m, within 4.1 %
            print(backwater.steps().source)     # the lines themselves, to copy

        :param rows: how many steps to divide it into
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._channels_steps import profile_steps

        return profile_steps(self, rows)

    def __repr__(self):
        return (f"Profile({self._values['kind']}, {_tools.said(self._values['y_start'])} to "
                f"{_tools.said(self._values['y_end'])} over {_tools.said(abs(self._values['length']))})")


# -------------------------------------------------------------------- channel

_KINDS = {"M": "mild", "S": "steep", "C": "critical", "H": "horizontal", "A": "adverse"}


class Channel:
    """An open channel that carries a flow::

        canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                    slope=0.0008)

    :param section: its cross-section: a :class:`Rectangle`,
        :class:`Trapezoid`, :class:`Triangle` or :class:`Circle`
    :param Q: the volume flow rate
    :param n: Manning's roughness coefficient, with lengths in meters:
        about 0.012 for finished concrete, 0.025 for an earth canal
    :param slope: the bed's slope, its drop for a unit of length; 0 for
        a horizontal bed, negative for one that rises
    """

    def __init__(self, section: Section, Q: Any, n: Any, slope: Any = 0.0) -> None:
        if not isinstance(section, Section):
            raise TypeError("a channel's section is a kj.channels.Rectangle, Trapezoid, Triangle or Circle")
        self.section = section
        self.Q = _positive(Q, "m^3/s", "the flow rate")
        self.n = _positive(n, "", "Manning's n")
        self.slope = _tools.with_units(slope, "", "the slope")
        self._depths = None

    # ------------------------------------------------------------- numbers

    def _given(self, **more):
        given = {"Q": self.Q, "n": self.n, "S": self.slope,
                 **{f"section_{name}": value for name, value in self.section._given().items()}}
        given.update({name: value for name, value in more.items() if value is not None})
        return given

    def _numbers(self, given):
        """``(Q, n, S, geometry, the section's numbers)`` from `given`"""
        section = {name.removeprefix("section_"): value for name, value in given.items() if name.startswith("section_")}
        return (_tools.number(given["Q"], "m^3/s"), _tools.number(given["n"], ""), _tools.number(given["S"], ""),
                type(self.section)._geometry, self.section._numbers(section))

    def _solve_depths(self, given):
        Q, n, S, geometry, numbers = self._numbers(given)
        y_c = _critical(Q, geometry, numbers)
        y_n = _normal(Q, n, S, geometry, numbers)
        critical = _flow(y_c, Q, n, geometry, numbers)
        found = {"y_c": _q(y_c, "m"), "y_n": _q(y_n, "m"), "S_c": _q(critical["S_f"], ""), "V_c": _q(critical["V"], "m/s"),
                 "E_min": _q(critical["E"], "m")}
        if math.isfinite(y_n):
            normal = _flow(y_n, Q, n, geometry, numbers)
            found.update(V_n=_q(normal["V"], "m/s"), Fr_n=_q(normal["Fr"], ""))
        return found

    def _found(self):
        if self._depths is None:
            self._depths = _tools.propagated(self._solve_depths, self._given(), what="the channel's depths")
            _tools.used("fluids.manning", "fluids.critical_flow", "fluids.hydraulic_radius")
            from .references import _sources

            _sources.record_software("SciPy", "solving equations")
        return self._depths

    # ------------------------------------------------------------- results

    @property
    def critical_depth(self) -> Quantity:
        """The depth at which the Froude number is 1, and the specific
        energy is the least the flow can have"""
        return self._found()["y_c"]

    @property
    def normal_depth(self) -> Quantity:
        """The depth of uniform flow, where the bed's slope supplies just
        the head that friction uses"""
        found = self._found()["y_n"]
        if math.isnan(float(found.magnitude)):
            raise ValueError("a channel whose bed doesn't fall has no normal depth: uniform flow needs a slope")
        return found

    @property
    def critical_slope(self) -> Quantity:
        """The slope at which the normal depth would be the critical
        depth"""
        return self._found()["S_c"]

    @property
    def minimum_specific_energy(self) -> Quantity:
        """The specific energy at the critical depth, the least this
        flow can have in this section"""
        return self._found()["E_min"]

    @property
    def kind(self) -> str:
        """What the slope is for this flow: ``"mild"`` (the normal depth
        is above the critical depth), ``"steep"`` (below it),
        ``"critical"``, ``"horizontal"`` or ``"adverse"``"""
        y_n, y_c = (_tools.number(self._found()[name], "m") for name in ("y_n", "y_c"))
        return _KINDS[_zone(y_c, y_n, y_c, _tools.number(self.slope, ""))[0]]

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the normal and
        critical depths rest on, each with its source"""
        self._found()
        from . import formulas

        return [formulas.get(name) for name in ("fluids.manning", "fluids.critical_flow", "fluids.hydraulic_radius")]

    def at(self, y: Any) -> State:
        """The flow at a depth::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            state = canal.at(Quantity(2, "m"))
            state.A, state.V            # 8 m² and 1.5 m/s
            state.Fr, state.regime      # 0.3387 and "subcritical"

        :param y: the depth
        :returns: the state there: its area, velocity, Froude number,
            specific energy and the rest
        """
        depth = _positive(y, "m", "the depth")

        def state(given):
            Q, n, _, geometry, numbers = self._numbers(given)
            flow = _flow(_tools.number(given["y"], "m"), Q, n, geometry, numbers)
            return {"A": _q(flow["A"], "m^2"), "P": _q(flow["P"], "m"), "B": _q(flow["T"], "m"), "R_h": _q(flow["R"], "m"),
                    "V": _q(flow["V"], "m/s"), "Fr": _q(flow["Fr"], ""), "E": _q(flow["E"], "m"), "S_f": _q(flow["S_f"], ""),
                    "M": _q(flow["M"], "m^3")}

        self.section._at(depth)
        values = {"y": depth, **_tools.propagated(state, self._given(y=depth), what="the flow at a depth")}
        froude = _tools.number(values["Fr"], "")
        values["regime"] = "critical" if abs(froude - 1) < 1e-9 else "subcritical" if froude < 1 else "supercritical"
        names = ["fluids.channel_flow_area", "fluids.channel_wetted_perimeter", "fluids.channel_top_width",
                 "fluids.hydraulic_radius", "fluids.hydraulic_depth", "fluids.froude_number", "fluids.specific_energy_section",
                 "fluids.friction_slope_manning"]
        return State(self, values, _tools.used(*names))

    def _paired(self, y, key, what):
        depth = _positive(y, "m", "the depth")

        def other(given):
            Q, n, _, geometry, numbers = self._numbers(given)
            return _q(_other(_tools.number(given["y"], "m"), key, Q, n, geometry, numbers, _critical(Q, geometry, numbers)), "m")

        self.section._at(depth)
        return _tools.propagated(other, self._given(y=depth), what=what)

    def alternate_depth(self, y: Any) -> Quantity:
        """The other depth with the same specific energy: the depth the
        flow takes past a gate or a smooth step that loses no head::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            canal.alternate_depth(Quantity(2, "m"))      # 0.53978 m: the depth past a gate with 2 m of water behind it

        :param y: a depth
        :returns: the depth on the other side of the critical depth
        """
        _tools.used("fluids.specific_energy_section")
        return self._paired(y, "E", "the alternate depth")

    def sequent_depth(self, y: Any) -> Quantity:
        """The other depth with the same momentum function: the depth on
        the other side of a hydraulic jump::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            canal.sequent_depth(Quantity(0.4, "m"))      # (1.95 ± 0.18) m: the depth after a jump from 0.4 m

        :param y: a depth
        :returns: the depth on the other side of the critical depth
        """
        _tools.used("fluids.momentum_function")
        return self._paired(y, "M", "the sequent depth")

    def jump(self, y_1: Any, rho: Any = None) -> Jump:
        """A hydraulic jump from a supercritical depth::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            jump = canal.jump(Quantity(0.4, "m"), rho=Quantity(998, "kg/m^3"))      # water, 0.4 m deep before it
            jump.y_2, jump.kind      # (1.95 ± 0.18) m after it, and "oscillating"
            jump.head_loss           # (1.20 ± 0.63) m
            jump.power               # (140 ± 74) kW, which the density is for
            # each ± follows from 0.4 m, a number taken as rounded to its last digit

        :param y_1: the depth before the jump, below the critical depth
        :param rho: the liquid's density, for the power dissipated
        :returns: the jump: its depths, Froude numbers and head loss
        :raises ValueError: for a depth that isn't supercritical
        """
        before = _positive(y_1, "m", "the depth before the jump")
        density = None if rho is None else _positive(rho, "kg/m^3", "the density")
        self.section._at(before)
        if _tools.number(before, "m") >= _tools.number(self.critical_depth, "m"):
            raise ValueError(f"a jump starts from a supercritical flow, below the critical depth "
                             f"({_tools.said(self.critical_depth)}): at {_tools.said(before)} the flow is subcritical")

        def jump(given):
            Q, n, _, geometry, numbers = self._numbers(given)
            y_a = _tools.number(given["y"], "m")
            y_b = _other(y_a, "M", Q, n, geometry, numbers, _critical(Q, geometry, numbers))
            a, b = _flow(y_a, Q, n, geometry, numbers), _flow(y_b, Q, n, geometry, numbers)
            found = {"y_2": _q(y_b, "m"), "Fr_1": _q(a["Fr"], ""), "Fr_2": _q(b["Fr"], ""), "V_1": _q(a["V"], "m/s"),
                     "V_2": _q(b["V"], "m/s"), "head_loss": _q(a["E"] - b["E"], "m"), "E_1": _q(a["E"], "m"),
                     "E_2": _q(b["E"], "m")}
            if "rho" in given:
                found["power"] = _q(_tools.number(given["rho"], "kg/m^3")*G*Q*(a["E"] - b["E"])/1000, "kW")
            return found

        values = {"y_1": before, **_tools.propagated(jump, self._given(y=before, rho=density), what="the hydraulic jump")}
        if density is not None:
            values["rho"] = density
        froude = _tools.number(values["Fr_1"], "")
        values["kind"] = ("undular" if froude < 1.7 else "weak" if froude < 2.5 else "oscillating" if froude < 4.5
                          else "steady" if froude < 9 else "strong")
        names = ["fluids.momentum_function", "fluids.froude_number", "fluids.specific_energy_section"]
        if isinstance(self.section, Rectangle):
            names += ["fluids.hydraulic_jump", "fluids.hydraulic_jump_head_loss"]
        return Jump(self, values, _tools.used(*names))

    def profile(self, y: Any, to: Any = None, length: Any = None, points: int = 81) -> Profile:
        """The water surface from a place where the depth is known::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            backwater = canal.profile(Quantity(3, "m"))      # upstream of a dam that holds the water 3 m deep
            backwater.kind, backwater.length                 # "M1" and -3886.7 m: negative is upstream
            canal.profile(Quantity(3, "m"), to=Quantity(2, "m")).length          # -1651.8 m: where the depth is 2 m
            canal.profile(Quantity(3, "m"), length=Quantity(-1, "km")).y_end     # 2.3511 m: the depth 1 km upstream

        The depth changes along the channel as the bed's slope less the
        friction slope, over 1 less the Froude number squared. The
        distance to another depth is that equation's inverse integrated
        over the depth, by adaptive quadrature; with a `length` given in
        place of a depth, the depth at its end is the one that distance
        reaches.

        Without `to` or `length`, the profile runs the way its flow is
        controlled (upstream from the depth given where the flow is
        subcritical, downstream where it is supercritical) to where it
        ends: within 1 % of the normal depth, which it only approaches,
        or at the critical depth.

        :param y: the depth where it starts
        :param to: the depth to follow it to
        :param length: in place of `to`, how far to follow it: positive
            downstream, negative upstream
        :param points: how many points to give along it
        :returns: the profile
        :raises ValueError: for a depth the profile can't reach
        """
        start = _positive(y, "m", "the depth")
        self.section._at(start)
        if to is not None and length is not None:
            raise TypeError("give the depth to follow the profile to, to=, or how far to follow it, length=, not both")
        end = None if to is None else _positive(to, "m", "the depth to reach")
        far = None if length is None else _tools.with_units(length, "m", "the length")
        y_n, y_c = (_tools.number(self._found()[name], "m") for name in ("y_n", "y_c"))
        S = _tools.number(self.slope, "")
        y_0 = _tools.number(start, "m")
        kind = _zone(y_0, y_n, y_c, S)
        for level, name in ((y_c, "critical"), (y_n, "normal")):
            if math.isfinite(level) and abs(y_0 - level) < 1e-9*level:
                raise ValueError(f"the depth given is the {name} depth: " + (
                    "the flow is uniform there, and the depth doesn't change" if name == "normal" else
                    "the depth changes too fast there for a gradual profile; start a little above or below it"))
        if end is None and far is None:
            end = _q(self._natural_end(y_0, y_n, y_c, kind), "m")
        if end is not None:
            y_1 = _tools.number(end, "m")
            self.section._at(end)
            if _zone(y_1, y_n, y_c, S) != kind and not any(abs(y_1 - level) < 1e-9*level for level in (y_c, y_n)
                                                           if math.isfinite(level)):
                raise ValueError(f"{'a' if kind[0] == 'C' else 'an'} {kind} profile stays between the depths that bound it: "
                                 f"it can't reach {_tools.said(end)} from {_tools.said(start)} (the normal depth is "
                                 f"{'none' if math.isnan(y_n) else f'{y_n:.5g} m'}, the critical depth {y_c:.5g} m)")
            if any(abs(y_1 - level) < 1e-9*level for level in (y_n,) if math.isfinite(level)):
                raise ValueError("a profile only approaches the normal depth: give a depth a little short of it")

        count = int(points)
        if count < 3:
            raise ValueError("a profile has three points or more")

        def surface(given):
            Q, n, S, geometry, numbers = self._numbers(given)
            y_a = _tools.number(given["y"], "m")
            if "to" in given:
                y_b = _tools.number(given["to"], "m")
            else:
                normal = _normal(Q, n, S, geometry, numbers)
                y_b = _depth_at(_tools.number(given["length"], "m"), y_a, Q, n, S, geometry, numbers, normal, _bounds(
                    y_a, normal, _critical(Q, geometry, numbers), numbers, geometry))
            # evenly spaced in depth, so closer together along the channel where the surface is steep
            depths = y_a + (y_b - y_a)*np.linspace(0, 1, count)
            xs = np.zeros(count)
            for i in range(1, count):
                xs[i] = xs[i - 1] + _distance(depths[i - 1], depths[i], Q, n, S, geometry, numbers)
            if "length" in given:
                # a profile that is at the normal depth before the length is out is uniform from there on
                asked = _tools.number(given["length"], "m")
                xs, depths = np.append(xs, asked), np.append(depths, y_b)
            return {"x": Quantity(xs, "m"), "y": Quantity(depths, "m"), "length": _q(xs[-1], "m"), "y_end": _q(y_b, "m")}

        values = _tools.propagated(surface, self._given(y=start, to=end, length=far), what="the water surface")
        values.update(y_start=start, kind=kind,
                      direction="downstream" if _tools.number(values["length"], "m") > 0 else "upstream")
        names = ["fluids.gradually_varied_flow", "fluids.friction_slope_manning", "fluids.froude_number", "fluids.direct_step",
                 "fluids.specific_energy_section", "fluids.manning", "fluids.critical_flow"]
        from .references import _sources

        _sources.record_software("SciPy", "integrating")
        return Profile(self, values, _tools.used(*names))

    def _natural_end(self, y_0, y_n, y_c, kind):
        """The depth a profile runs to when none is given: where its own
        direction of computation takes it"""
        letter, zone = kind[0], kind[1]
        if letter in "MS":
            subcritical = y_0 > y_c
            # upstream for a subcritical flow, downstream for a supercritical one: toward the depth that bounds it there
            if letter == "M":
                goal = y_n if subcritical else y_c
            else:
                goal = y_c if subcritical else y_n
            near = 1 + NEAR if y_0 > goal else 1 - NEAR
            return goal*near if goal == y_n else goal*(1 + 1e-6 if y_0 > goal else 1 - 1e-6)
        if zone == "3" or letter == "C":
            if letter == "C":
                raise ValueError("on a critical slope, give the depth to follow the profile to, to=, or a length=")
            return y_c*(1 - 1e-6)
        raise ValueError(f"an {kind} profile has no end of its own upstream: give the depth to follow it to, to=, or a "
                         "length=")

    def plot(self, depths: Any = None, ax: Any = None) -> Any:
        """Plot the specific energy against depth for this flow, with
        the critical depth and the normal depth marked::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            deep = Quantity(2, "m")
            shallow = canal.alternate_depth(deep)      # 0.53978 m, with the same specific energy, 2.1147 m
            canal.plot(depths=[deep, shallow])         # the curve, with the two depths marked 1 and 2

        :param depths: depths to mark on the curve, a quantity or a list
            of them
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._channels_plot import specific_energy

        if depths is None:
            marks = []
        elif not hasattr(depths, "units"):
            marks = [_tools.with_units(depth, "m", "a depth to mark") for depth in depths]
        elif np.ndim(depths.magnitude) == 0:
            marks = [depths]
        else:
            marks = [depths[index] for index in range(len(depths.magnitude))]
        return specific_energy(self, marks, ax)

    def plot_section(self, y: Any = None, ax: Any = None) -> Any:
        """Draw the cross-section with the water in it::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            canal.plot_section()                      # the 4 m rectangle with water to the normal depth, 1.52 m
            canal.plot_section(Quantity(2, "m"))      # with water 2 m deep: a flow area of 8 m², in the title

        :param y: the depth to draw (default: the normal depth, or the
            critical depth of a channel without one)
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._channels_plot import section

        return section(self, y, ax)

    def steps(self) -> Steps:
        """How the normal and critical depths are found, as the lines of
        a ``%%kilojoule`` cell::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            canal.steps()                   # at the end of a cell: Manning's equation and the normal depth, 1.5203 m, then
                                            # critical flow and the critical depth, 0.97179 m, each shown to give 12 m³/s
            print(canal.steps().source)     # the lines themselves, to copy

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._channels_steps import channel_steps

        self._found()
        return channel_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        found = self._found()
        rows = [("critical depth", _tools.shown(found["y_c"]))]
        if not math.isnan(float(found["y_n"].magnitude)):
            rows += [("normal depth", _tools.shown(found["y_n"])), ("velocity at the normal depth", _tools.shown(found["V_n"])),
                     ("Froude number at the normal depth", _tools.shown(found["Fr_n"]))]
        return [*rows, ("critical slope", _tools.shown(found["S_c"])), ("slope", self.kind)]

    def table(self) -> str:
        """The channel's depths, as text to print::

            canal = kj.channels.Channel(kj.channels.Rectangle(b=Quantity(4, "m")), Q=Quantity(12, "m^3/s"), n=0.013,
                                        slope=0.0008)
            print(canal.table())      # the channel, then "critical depth = 0.97179 m", "normal depth = 1.5203 m", ...

        :returns: a line that names the channel, then a line for each result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        return f"Channel({self.section!r}, Q={_tools.said(self.Q)}, n={_tools.said(self.n)}, slope={_tools.said(self.slope)})"


def _bounds(y_0: float, y_n: float, y_c: float, numbers: tuple, geometry: Any) -> tuple[float, float]:
    """The depths a profile through `y_0` stays between"""
    levels = sorted(level for level in (y_n, y_c) if math.isfinite(level))
    low = max([level for level in levels if level < y_0], default=0.0)
    high = min([level for level in levels if level > y_0], default=_limit(numbers, geometry))
    return low, high


def _depth_at(length: float, y_0: float, Q: float, n: float, S: float, geometry: Any, numbers: tuple, y_n: float,
              y_bounds: tuple[float, float]) -> float:
    """The depth a `length` along the channel from the depth `y_0`:
    the depth whose distance from `y_0` is the length. A profile that
    nears the normal depth `y_n` is at it, to ten figures, from some
    length on; one that reaches the critical depth ends there"""
    if length == 0:
        raise ValueError("the length to follow the profile over can't be zero")
    low, high = y_bounds
    rising = _slope(y_0, Q, n, S, geometry, numbers) > 0          # the depth rises downstream
    up = rising == (length > 0)                                   # so the depth at the end is above y_0
    edge = high if up else low
    if up and not edge < 1e3:
        edge = None                                               # an open section, with nothing above the flow

    def short(y):
        """Whether the depth `y` is nearer than the length asks for"""
        return (_distance(y_0, y, Q, n, S, geometry, numbers) - length)*math.copysign(1, length) < 0

    reach = y_0*(1.0001 if up else 0.9999)
    if edge is not None and (reach - edge)*(y_0 - edge) <= 0:
        reach = (y_0 + edge)/2
    while short(reach):
        if edge is None:
            reach = 2*reach - y_0
            continue
        if abs(edge - reach) < 1e-10*max(abs(edge), 1e-6):
            if math.isfinite(y_n) and abs(edge - y_n) < 1e-9*y_n:
                return reach
            raise ValueError(f"the profile ends before that length, where it reaches the depth that bounds it, {edge:.5g} m")
        reach += (edge - reach)*0.5
    low_end, high_end = sorted((y_0, reach))
    return scipy.optimize.brentq(lambda y: _distance(y_0, y, Q, n, S, geometry, numbers) - length, low_end, high_end,
                                 xtol=1e-13, rtol=1e-12)
