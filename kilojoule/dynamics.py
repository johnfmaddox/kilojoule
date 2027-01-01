"""The motion of particles: ``kj.dynamics``

A :class:`Motion` is a particle on a line whose position, velocity or
acceleration is known as a function of time, or of its own position or
velocity: it finds the other two, the instants at which the particle
stops, and how far it travels. ::

    t = kj.Variable("s", name="t")
    car = kj.dynamics.Motion(a=Quantity(6, "m/s^3")*t - Quantity(4, "m/s^2"), v_0=Quantity(2, "m/s"),
                             s_0=Quantity(0, "m"), time=t)
    car.v, car.s, car.stops(), car.distance(Quantity(0, "s"), Quantity(3, "s"))
    car.plot(until=Quantity(3, "s"))

A :class:`Path` is a particle on a curved path whose position vector is
known as a function of time: its velocity and acceleration as vectors,
their parts along the path and toward its center of curvature, the radius
of curvature, and their parts along and across the line from the origin. ::

    orbit = kj.dynamics.Path(kj.vector([R*kj.cos(omega*t), R*kj.sin(omega*t)]), time=t)
    orbit.v, orbit.speed, orbit.a_n, orbit.rho
    orbit.at(Quantity(2, "s")).a

A :class:`Curve` is a path whose shape is known, y as a function of x,
such as a road: the velocity and the acceleration of a particle at a place
on it, from its speed there. ::

    road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
    road.at(Quantity(0, "m"), speed=Quantity(25, "m/s"), a_t=Quantity(-2, "m/s^2")).a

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

__all__ = ["Curve", "Motion", "Path", "Projectile"]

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
        """The solution, as text to print::

            shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
            print(shot.table())

        One line for each, with its units.
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"


# ------------------------------------------------------------------- motion


def _expression(value):
    """A function that kiloJoule's calculus gave, as a quantity whose
    magnitude is its expression; any other value as it is"""
    from ._showcalc import calculus

    return value.quantity() if isinstance(value, calculus.SolvedFunction) else value


def _rate(value, time):
    """The derivative of an expression of the time; zero for a constant"""
    from ._showcalc import calculus

    if not calculus.of_variables(value):
        return Quantity(0.0, value.units/time.units, exact=True)
    return _expression(calculus.d(value)/calculus.d(time))


def _at(expression, time, name, value):
    """An expression of the time at one time, or at an array of them; a
    constant as it is"""
    from ._showcalc import calculus

    if isinstance(expression, calculus.SolvedFunction):
        return expression(value)  # integrated numerically
    if not hasattr(getattr(expression, "magnitude", None), "free_symbols"):
        return expression  # a number already
    # an expression with no time left in it (a derivative that came out constant) still goes
    # through: its uncertainty is an expression too, and becomes a number here
    if calculus._size(value):
        return calculus._at_arrays(expression, {name: (time, value)})
    return calculus._at_one(expression, name, time, value)


def _since(value, time, name, t_0):
    """The integral of an expression of the time from `t_0` on, as an
    expression of the time"""
    from ._showcalc import calculus

    whole = _expression(calculus.Integral(value, time))
    return whole - _at(whole, time, name, t_0)


def _integrated(given, what, of, symbol, s_0, v_0, time, t_0):
    """The position, the velocity and the acceleration, as functions of
    the time, of a particle whose acceleration or velocity is known as a
    function of where it is or of how fast it moves

    The equation of motion is integrated numerically from the start, by
    the integrator the solver uses. For each cause of uncertainty, in the
    start or in the function given, it's integrated again with that value
    raised and lowered, and half the difference is the change it makes.

    :param given: what is known, ``"a"`` or ``"v"``
    :param what: it, an expression of `symbol`
    :param of: the variable it is a function of, a position or a velocity
    :param symbol: that variable's symbol
    :param s_0: the position at the start
    :param v_0: the velocity at the start; ``None`` where `given` is the
        velocity
    :param time: the time, a variable
    :param t_0: the time it starts
    """
    import numpy as np
    import sympy

    from ._showcalc import calculus
    from ._uncertainty import _symbolic

    length, second = s_0.units, t_0.units
    units = {"s": length, "v": length/second, "a": length/second**2}
    # the variable's own units may be others: km for a position that is kept in m
    along = "s" if of.units.dimensionality == length.dimensionality else "v"
    into = float(Quantity(1.0, units[along]).to(of.units).magnitude)
    scale = float(Quantity(1.0, what.units).to(units[given]).magnitude)
    start = [_tools.number(s_0, f"{length:~}")]
    moved = [_symbolic.changes_of(s_0) or {}]
    if given == "a":
        start.append(_tools.number(v_0, f"{units['v']:~}"))
        moved.append(_symbolic.changes_of(v_0.to(units["v"])) or {})
    function = sympy.sympify(what.magnitude)
    function_changes = _symbolic.changes_of(what) or {}

    def solved(cause=None, way=0):
        """Its three functions of the time, with one cause's change added or taken away"""
        expression = function if cause is None else function + way*function_changes.get(cause, 0)
        known = sympy.lambdify(symbol, expression, "math")
        first = [value + way*changes.get(cause, 0.0) for value, changes in zip(start, moved)]
        if given == "a":
            state = 0 if along == "s" else 1
            motion = calculus._Integrated(lambda t, y: [y[1], scale*known(into*y[state])], _tools.number(t_0), first, 2)
            return (lambda x: motion.value(x, 0), lambda x: motion.value(x, 1),
                    lambda x: motion.value(x, 1, slope=True))
        motion = calculus._Integrated(lambda t, y: [scale*known(into*y[0])], _tools.number(t_0), first, 1)
        # a = v dv/ds
        rate = sympy.lambdify(symbol, expression*sympy.diff(expression, symbol), "math")
        acceleration = np.vectorize(lambda place: scale**2*into*rate(into*place), otypes=[float])
        return (lambda x: motion.value(x, 0), lambda x: motion.value(x, 0, slope=True),
                lambda x: acceleration(motion.value(x, 0)))

    causes = list(dict.fromkeys([*function_changes, *(cause for changes in moved for cause in changes)]))
    pairs = {}

    def changes(place):
        def work():
            found = {}
            for cause in causes:
                if cause not in pairs:
                    pairs[cause] = solved(cause, 1), solved(cause, -1)
                more, less = (functions[place] for functions in pairs[cause])
                found[cause] = calculus.SolvedFunction(
                    f"d{names[place]}", time, units[names[place]],
                    evaluate=lambda x, more=more, less=less: (more(x) - less(x))/2).expression
            return found
        return work

    names = ("s", "v", "a")
    nominal = solved()
    # solved functions, not expressions of them: each evaluates itself, with its uncertainty there
    return tuple(calculus.SolvedFunction(name, time, units[name], evaluate=evaluate, changes=changes(place),
                                         start=_tools.number(t_0))
                 for place, (name, evaluate) in enumerate(zip(names, nominal)))


def _central(given):
    """The velocity and the acceleration at each measurement but the first
    and the last, from the parabola through it and its two neighbors"""
    import numpy as np

    t, s = (np.asarray(given[name].magnitude, dtype=float) for name in ("t", "s"))
    before, after = np.diff(t)[:-1], np.diff(t)[1:]
    back, ahead = np.diff(s)[:-1]/before, np.diff(s)[1:]/after  # the slopes on each side
    rate = given["s"].units/given["t"].units
    return {"v": Quantity((after*back + before*ahead)/(before + after), rate),
            "a": Quantity(2*(ahead - back)/(before + after), rate/given["t"].units)}


class _Pieces:
    """A motion whose position, velocity or acceleration is a graph in
    straight pieces: each piece's three, as polynomials of the time since
    it began

    :param given: which of the three the graph is of
    :param times: its corners' times
    :param values: the value at each
    :param s_0: the position at the first corner
    :param v_0: the velocity there
    """

    def __init__(self, given, times, values, s_0, v_0):
        import numpy as np

        # a step is two corners at one time: no piece of its own
        pieces = [i for i in range(len(times) - 1) if times[i + 1] > times[i]]
        self.starts = np.array([times[i] for i in pieces])
        self.ends = np.array([times[i + 1] for i in pieces])
        self.s, self.v, self.a = [], [], []
        position, velocity = s_0, v_0
        for i in pieces:
            length = times[i + 1] - times[i]
            line = np.polynomial.Polynomial([values[i], (values[i + 1] - values[i])/length])
            if given == "s":
                s, v, a = line, line.deriv(), line.deriv(2)
            elif given == "v":
                s, v, a = line.integ(k=position), line, line.deriv()
            else:
                v = line.integ(k=velocity)
                s, a = v.integ(k=position), line
            position, velocity = float(s(length)), float(v(length))
            for kept, one in ((self.s, s), (self.v, v), (self.a, a)):
                kept.append(one)

    def value(self, which, x):
        """The position, velocity or acceleration at times `x`; at a
        corner, the piece that starts there"""
        import numpy as np

        x = np.asarray(x, dtype=float)
        flat = x.reshape(-1)
        slack = 1e-9*max(1.0, abs(self.starts[0]), abs(self.ends[-1]))
        if flat.size and (flat.min() < self.starts[0] - slack or flat.max() > self.ends[-1] + slack):
            raise ValueError(f"the graph goes from {self.starts[0]:g} to {self.ends[-1]:g}; it says nothing of other times")
        index = np.clip(np.searchsorted(self.starts, flat, side="right") - 1, 0, len(self.starts) - 1)
        pieces = getattr(self, which)
        return np.array([pieces[i](t - self.starts[i]) for i, t in zip(index, flat)]).reshape(x.shape)

    def stops(self):
        """The times at which the velocity is zero or changes sign; of a
        piece at rest, when it begins"""
        found, before = [], None
        for start, end, v in zip(self.starts, self.ends, self.v):
            size = max(abs(float(v(x))) for x in (0.0, (end - start)/2, end - start))
            if before is not None and before*float(v(0.0)) < 0:
                found.append(start)  # a position graph's corner, where it turns back at once
            if size == 0:
                found.append(start)
            else:
                trimmed = v.trim(1e-14*size)
                roots = trimmed.roots() if trimmed.degree() else []
                found += [start + float(r.real) for r in roots
                          if abs(r.imag) < 1e-12*(end - start) and -1e-12 <= r.real/(end - start) <= 1 + 1e-12]
            before = float(v(end - start))
        kept = []
        for t in sorted(found):
            if not kept or t - kept[-1] > 1e-9*max(1.0, abs(t)):
                kept.append(float(t))
        return kept


class MotionData:
    """A particle's velocity and acceleration from measurements of its
    position, by central differences

    :meth:`Motion.from_data` makes one. Each result is for the measured
    times but the first and the last, which have a neighbor on one side
    only::

        run = kj.dynamics.Motion.from_data(t=Quantity([0, 1, 2, 3], "s"), s=Quantity([0, 2, 8, 18], "m"))
        run.t_mid      # 1 and 2 s: the times but the first and the last
        run.v      # 4 and 8 m/s
        run.a      # 4 and 4 m/s²

    :param t: the measured times
    :param s: the position measured at each
    :param v: the velocity, at every time but the first and the last
    :param a: the acceleration there
    """

    def __init__(self, t: Quantity, s: Quantity, v: Quantity, a: Quantity) -> None:
        self.t, self.s, self.v, self.a = t, s, v, a

    @property
    def t_mid(self) -> Quantity:
        """The times that the velocity and the acceleration are for"""
        return self.t[1:-1]

    def steps(self) -> Steps:
        """How they are worked out, done for the second measurement::

            run = kj.dynamics.Motion.from_data(t=Quantity([0, 1, 2, 3], "s"), s=Quantity([0, 2, 8, 18], "m"))
            run.steps()

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._dynamics_steps import data_steps

        return data_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def __repr__(self):
        return f"MotionData({len(self.t)} measurements, {_tools.said(self.t[0])} to {_tools.said(self.t[-1])})"


class State:
    """A particle at one instant of a :class:`Motion`

    :meth:`Motion.at` makes one::

        t = kj.Variable("s", name="t")
        slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
        then = slider.at(Quantity(2, "s"))
        then.s      # 2 m
        then.v      # -3 m/s
        then.a      # 0 m/s²

    :param t: the time
    :param s: its position then
    :param v: its velocity
    :param a: its acceleration
    """

    def __init__(self, t: Quantity, s: Quantity, v: Quantity, a: Quantity) -> None:
        self.t, self.s, self.v, self.a = t, s, v, a

    def __repr__(self):
        return (f"State(t={_tools.said(self.t)}, s={_tools.said(self.s)}, v={_tools.said(self.v)}, "
                f"a={_tools.said(self.a)})")


class Motion:
    """A particle moving along a line, from its position, its velocity or
    its acceleration as a function of time, of position or of velocity::

        t = kj.Variable("s", name="t")
        car = kj.dynamics.Motion(a=Quantity(6, "m/s^3")*t - Quantity(4, "m/s^2"),
                                 v_0=Quantity(2, "m/s"), s_0=Quantity(0, "m"), time=t)
        car.v, car.s                    # functions of t
        car.at(Quantity(3, "s")).v
        car.stops(), car.distance(Quantity(0, "s"), Quantity(3, "s"))

    Give one of the three. From a position the others are its rates. From
    a velocity, the position needs where the particle starts, `s_0`; from
    an acceleration, the velocity needs `v_0` as well. A constant, such as
    a steady acceleration, is given as a quantity.

    Forces often give an acceleration that depends on where the particle
    is, as a spring's does, or on how fast it moves, as drag does. Say
    which with `position` or `velocity` in place of `time`::

        x = kj.Variable("m", name="x")
        mass = kj.dynamics.Motion(a=-Quantity(4, "1/s^2")*x, position=x,
                                  s_0=Quantity(200, "mm"), v_0=Quantity(0, "m/s"))

    Such a motion is integrated numerically from its start, and its
    position, velocity and acceleration are functions of time all the
    same.

    The same holds for a turn about a fixed axis, with an angle, an
    angular velocity and an angular acceleration in their places.

    :param s: the position, an expression of the time
    :param v: in place of the position, the velocity
    :param a: in place of the position, the acceleration
    :param s_0: the position at the start, for a motion given by its
        velocity or its acceleration
    :param v_0: the velocity at the start, for a motion given by its
        acceleration
    :param t_0: the time the motion starts (default: zero)
    :param time: the time, the ``kj.Variable`` the expression is written
        with. A constant needs none: its time is then ``t``, in seconds
    :param position: the position, the ``kj.Variable`` that an
        acceleration or a velocity is written with in place of the time
    :param velocity: the velocity, the ``kj.Variable`` that an
        acceleration is written with in place of the time
    :raises TypeError: unless one of `s`, `v` and `a` is given, with the
        starting values it needs; or for a value given as a plain number
    :raises ValueError: for units that don't go together, or an
        expression of something other than one variable
    """

    def __init__(self, *, s: Any = None, v: Any = None, a: Any = None, s_0: Any = None, v_0: Any = None,
                 t_0: Any = None, time: Any = None, position: Any = None, velocity: Any = None) -> None:
        from ._showcalc import calculus

        given = [name for name, value in (("s", s), ("v", v), ("a", a)) if value is not None]
        if len(given) != 1:
            raise TypeError("give the position, the velocity or the acceleration as a function of time: one of s=, "
                            "v= and a=")
        self.given = given[0]
        what = {"s": s, "v": v, "a": a}[self.given]
        if not hasattr(what, "units"):
            raise TypeError(f"{self.given}= is a quantity or an expression of the time with units, not {what!r}")
        what = _expression(what)
        free = getattr(getattr(what, "magnitude", None), "free_symbols", set()) or set()
        self.of = "position" if position is not None else "velocity" if velocity is not None else "time"
        """what the one given is a function of: ``"time"``, ``"position"`` or ``"velocity"``"""
        if self.of != "time":
            self._from_state(what, free, position, velocity, s_0, v_0, t_0, time)
            return
        if time is None:
            if free:
                raise TypeError(f"{self.given}= is an expression of {', '.join(sorted(map(str, free)))}: give the time "
                                "it is a function of too, time=t, the variable it was written with")
            time = calculus.Variable("s", name="t")  # a constant: any time will do
        elif not calculus.is_variable(time):
            raise TypeError("time= is the time as a variable, kj.Variable('s', name='t')")
        self.time = time
        symbol, time_units = calculus._variable_parts(time)
        self._symbol, self._name = symbol, str(symbol)
        if free - {symbol}:
            raise ValueError(f"{self.given}= is an expression of {', '.join(sorted(map(str, free - {symbol})))}, not of "
                             f"the time {self._name} alone")
        self.t_0 = Quantity(0.0, time_units, exact=True) if t_0 is None else _given(t_0, str(time_units), "the starting time")
        # the units the position has: the velocity's times the time's, and so on
        position = {"s": what.units, "v": what.units*time_units, "a": what.units*time_units**2}[self.given]
        need = {"s": (), "v": ("s_0",), "a": ("s_0", "v_0")}[self.given]
        starts = {"s_0": s_0, "v_0": v_0}
        for name in ("s_0", "v_0"):
            if name in need and starts[name] is None:
                raise TypeError(f"a motion given by its {'velocity' if self.given == 'v' else 'acceleration'} needs "
                                f"{' and '.join(n + '=' for n in need)}: where it starts"
                                + (" and how fast" if "v_0" in need else ""))
            if name not in need and starts[name] is not None:
                raise TypeError(f"{name}= isn't needed for a motion given by its "
                                f"{'position' if self.given == 's' else 'velocity'}: it follows from what is given")
        self.s_0 = None if s_0 is None else _given(s_0, f"{position:~}", "the starting position")
        self.v_0 = None if v_0 is None else _given(v_0, f"{position/time_units:~}", "the starting velocity")
        if self.given == "s":
            self._s = what
            self._v = _rate(self._s, time)
            self._a = _rate(self._v, time)
        elif self.given == "v":
            self._v = what
            self._a = _rate(self._v, time)
            self._s = self.s_0 + _since(self._v, time, self._name, self.t_0)
        else:
            self._a = what
            self._v = self.v_0 + _since(self._a, time, self._name, self.t_0)
            self._s = self.s_0 + _since(self._v, time, self._name, self.t_0)
        names = ["dynamics.particle_velocity", "dynamics.particle_acceleration"]
        if self.given == "a" and not calculus.of_variables(what):
            names += ["dynamics.constant_acceleration_velocity", "dynamics.constant_acceleration_position"]
        self._formulas = _tools.used(*names)

    def _from_state(self, what, free, position, velocity, s_0, v_0, t_0, time):
        """Set up a motion known as a function of its position or its velocity"""
        from ._showcalc import calculus

        if position is not None and velocity is not None:
            raise TypeError("an acceleration of both the position and the velocity isn't built: write its differential "
                            "equation in a %%kilojoule --solve cell")
        of = position if position is not None else velocity
        if not calculus.is_variable(of):
            units = "m" if position is not None else "m/s"
            raise TypeError(f"{self.of}= is the {self.of} as a variable, kj.Variable('{units}', name='x')")
        if self.given == "s" or (self.given == "v" and velocity is not None):
            raise TypeError(f"{self.given}= is a function of the time: {self.of}= goes with an acceleration"
                            + (" or a velocity" if position is not None else ""))
        symbol, _ = calculus._variable_parts(of)
        if free - {symbol}:
            raise ValueError(f"{self.given}= is an expression of {', '.join(sorted(map(str, free - {symbol})))}, not of "
                             f"the {self.of} {symbol} alone")
        need = ("s_0", "v_0") if self.given == "a" else ("s_0",)
        if any({"s_0": s_0, "v_0": v_0}[name] is None for name in need):
            raise TypeError(f"a motion given by its {'acceleration' if self.given == 'a' else 'velocity'} needs "
                            f"{' and '.join(n + '=' for n in need)}: where it starts" + (" and how fast" if "v_0" in need else ""))
        if "v_0" not in need and v_0 is not None:
            raise TypeError("v_0= isn't needed for a motion given by its velocity: it follows from what is given")
        if time is not None and not calculus.is_variable(time):
            raise TypeError("time= is the time as a variable, kj.Variable('s', name='t')")
        self.time = calculus.Variable("s", name="t") if time is None else time
        self._symbol, time_units = calculus._variable_parts(self.time)
        self._name = str(self._symbol)
        self.t_0 = Quantity(0.0, time_units, exact=True) if t_0 is None else _given(t_0, str(time_units), "the starting time")
        length = of.units if position is not None else of.units*time_units
        rate = length/time_units
        _given(Quantity(1.0, what.units), f"{rate/time_units if self.given == 'a' else rate:~}",
               f"the {'acceleration' if self.given == 'a' else 'velocity'}")
        self.s_0 = _given(s_0, f"{length:~}", "the starting position")
        self.v_0 = None if v_0 is None else _given(v_0, f"{rate:~}", "the starting velocity")
        self._what, self._of = what, of
        self._s, self._v, self._a = _integrated(self.given, what, of, symbol, self.s_0, self.v_0, self.time, self.t_0)
        names = ["dynamics.particle_velocity", "dynamics.particle_acceleration"]
        if position is not None:
            names.append("dynamics.acceleration_from_position")
        self._formulas = _tools.used(*names)

    @classmethod
    def from_graph(cls, *, t: Any, s: Any = None, v: Any = None, a: Any = None, s_0: Any = None, v_0: Any = None,
                   time: Any = None) -> Motion:
        """A motion given as a graph against time made of straight
        pieces, by its corners::

            trip = kj.dynamics.Motion.from_graph(
                t=Quantity([0, 10, 30, 45], "s"), v=Quantity([0, 15, 15, 0], "m/s"), s_0=Quantity(0, "m"))

        The slopes of the pieces and the areas under them give the other
        two exactly. A step in an acceleration is two corners at one
        time.

        :param t: the corners' times, in order
        :param s: the position at each
        :param v: in place of the position, the velocity at each
        :param a: in place of the position, the acceleration at each
        :param s_0: the position at the first corner, for a graph of the
            velocity or the acceleration
        :param v_0: the velocity there, for a graph of the acceleration
        :param time: the time, a ``kj.Variable``, for the functions it
            gives (default: ``t``, in the units of the corners' times)
        :returns: the motion
        """
        import numpy as np

        from ._showcalc import calculus
        from ._uncertainty import _symbolic

        given = [name for name, value in (("s", s), ("v", v), ("a", a)) if value is not None]
        if len(given) != 1:
            raise TypeError("give a graph of the position, the velocity or the acceleration: one of s=, v= and a=")
        self = cls.__new__(cls)
        self.given, self.of = given[0], "graph"
        what = {"s": s, "v": v, "a": a}[self.given]
        for name, value in (("t", t), (self.given, what)):
            if not hasattr(value, "units") or np.ndim(value.magnitude) != 1 or len(value.magnitude) < 2:
                raise TypeError(f"{name}= is the graph's corners, an array of two values or more with units: "
                                f"Quantity([0, 10, 30], \"{'s' if name == 't' else 'm/s'}\")")
        if len(t.magnitude) != len(what.magnitude):
            raise ValueError(f"the graph has {len(t.magnitude)} times and {len(what.magnitude)} values: a corner has one of each")
        words = {"s": "position", "v": "velocity", "a": "acceleration"}
        need = {"s": (), "v": ("s_0",), "a": ("s_0", "v_0")}[self.given]
        for name, value in (("s_0", s_0), ("v_0", v_0)):
            if (name in need) != (value is not None):
                raise TypeError(f"a graph of the {words[self.given]} " + (f"needs {' and '.join(n + '=' for n in need)}"
                                if name in need else f"gives {name} itself: leave {name}= out"))
        second = t.units
        _given(Quantity(1.0, second), "s", "t=")
        length = {"s": what.units, "v": what.units*second, "a": what.units*second**2}[self.given]
        length = (s_0.to(length) if s_0 is not None else Quantity(1.0, length)).units if self.given == "s" else s_0.units
        self.s_0 = None if s_0 is None else _given(s_0, f"{length:~}", "the starting position")
        self.v_0 = None if v_0 is None else _given(v_0, f"{length/second:~}", "the starting velocity")
        units = {"s": length, "v": length/second, "a": length/second**2}
        corners = _given(what, f"{units[self.given]:~}", f"{self.given}=").to(units[self.given])
        times = [float(x) for x in t.magnitude]
        if any(later < earlier for earlier, later in zip(times, times[1:])):
            raise ValueError("the corners' times go forward, each later than the one before")
        values = [float(x) for x in corners.magnitude]
        if self.given != "a" and any(t_1 == t_2 and x_1 != x_2
                                     for t_1, t_2, x_1, x_2 in zip(times, times[1:], values, values[1:])):
            raise ValueError(f"the {words[self.given]} can't step from one value to another at one time; only an acceleration can")
        start = [0.0 if x is None else _tools.number(x, f"{u:~}") for x, u in ((self.s_0, units["s"]), (self.v_0, units["v"]))]
        # how each number of the graph changes with each cause of its uncertainty
        moved = {"t": [_symbolic.changes_of(t[i]) or {} for i in range(len(times))],
                 "x": [_symbolic.changes_of(corners[i]) or {} for i in range(len(times))],
                 "0": [{} if x is None else _symbolic.changes_of(x.to(u)) or {}
                       for x, u in ((self.s_0, units["s"]), (self.v_0, units["v"]))]}

        def pieces(cause=None, way=0):
            def put(numbers, changes):
                return [number + way*change.get(cause, 0.0) for number, change in zip(numbers, changes)]
            return _Pieces(self.given, put(times, moved["t"]), put(values, moved["x"]), *put(start, moved["0"]))

        causes = list(dict.fromkeys(cause for group in moved.values() for changes in group for cause in changes))
        pairs = {}
        self._pieces = pieces()
        self.time = calculus.Variable(f"{second:~}", name="t") if time is None else time
        if not calculus.is_variable(self.time):
            raise TypeError("time= is the time as a variable, kj.Variable('s', name='t')")
        self._symbol, time_units = calculus._variable_parts(self.time)
        if time_units != second:
            raise ValueError(f"time= is in {time_units:~}, and the graph's times in {second:~}: use one")
        self._name = str(self._symbol)
        self.t_0 = t[0]
        self._corners = t, corners

        def function(name):
            def changes():
                found = {}
                for cause in causes:
                    if cause not in pairs:
                        pairs[cause] = pieces(cause, 1), pieces(cause, -1)
                    more, less = pairs[cause]
                    low, high = max(more.starts[0], less.starts[0]), min(more.ends[-1], less.ends[-1])
                    found[cause] = calculus.SolvedFunction(
                        f"d{name}", self.time, units[name], evaluate=lambda x, more=more, less=less, low=low, high=high:
                        (more.value(name, np.clip(x, low, high)) - less.value(name, np.clip(x, low, high)))/2).expression
                return found
            return calculus.SolvedFunction(name, self.time, units[name], evaluate=lambda x: self._pieces.value(name, x),
                                           changes=changes, start=times[0], how="integrated")

        self._s, self._v, self._a = (function(name) for name in ("s", "v", "a"))
        self._formulas = _tools.used("dynamics.particle_velocity", "dynamics.particle_acceleration")
        return self

    @classmethod
    def from_data(cls, *, t: Any, s: Any) -> MotionData:
        """The velocity and the acceleration from a position measured at
        a number of times, by central differences::

            run = kj.dynamics.Motion.from_data(t=Quantity([0, 0.1, 0.2, 0.3], "s"),
                                               s=Quantity([0, 5, 20, 45], "mm", uncertainty=0.5))
            run.v, run.a        # at the times run.t_mid

        A difference of two nearly equal positions is far less certain
        than either, and the acceleration is a difference of differences,
        so small errors in the positions are large ones in it: look at
        the uncertainties.

        :param t: the times, three or more, each later than the one before
        :param s: the position measured at each
        :returns: the measurements, with the velocity and the
            acceleration at all but the first and the last
        """
        import numpy as np

        for name, value, units in (("t", t, "s"), ("s", s, "m")):
            if not hasattr(value, "units") or np.ndim(value.magnitude) != 1 or len(value.magnitude) < 3:
                raise TypeError(f"{name}= is an array of three measurements or more with units: Quantity([0, 1, 2], \"{units}\")")
        if len(t.magnitude) != len(s.magnitude):
            raise ValueError(f"there are {len(t.magnitude)} times and {len(s.magnitude)} positions: one of each goes together")
        if not np.all(np.diff(np.asarray(t.magnitude, dtype=float)) > 0):
            raise ValueError("the times go forward, each later than the one before")
        found = _tools.propagated(_central, {"t": t, "s": s}, what="a motion from measurements")
        return MotionData(t, s, found["v"], found["a"])

    # -- the three, as functions of the time

    @property
    def s(self) -> Quantity:
        """The position, as an expression of the time"""
        return self._s

    @property
    def v(self) -> Quantity:
        """The velocity, as an expression of the time"""
        return self._v

    @property
    def a(self) -> Quantity:
        """The acceleration, as an expression of the time"""
        return self._a

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the motion
        rests on"""
        return list(self._formulas)

    def _value(self, expression, t):
        return _at(expression, self.time, self._name, t)

    def _time(self, t, what="the time"):
        return _given(t, f"{self.t_0.units:~}", what)

    def at(self, t: Any = None, *, s: Any = None, v: Any = None, until: Any = None) -> State:
        """The particle at an instant: at a time, or when it first has a
        position or a velocity::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.at(Quantity(2, "s")).v      # -3 m/s
            slider.at(s=Quantity(2, "m")).t      # 0.26795 s: when it is first 2 m away
            slider.at(v=Quantity(0, "m/s")).s      # 4 m: where it first stops

        :param t: the time
        :param s: in place of the time, the position it reaches
        :param v: in place of the time, the velocity it reaches
        :param until: with `s` or `v`, the last time to look at (default:
            as far as it takes, within reason)
        :returns: its position, velocity and acceleration then
        :raises ValueError: if it never has that position or velocity in
            the time looked at
        """
        if sum(value is not None for value in (t, s, v)) != 1:
            raise TypeError("give one of the time t, the position s= and the velocity v=")
        if t is not None:
            t = self._time(t)
            return State(t, self._value(self._s, t), self._value(self._v, t), self._value(self._a, t))
        name, target = ("s", s) if s is not None else ("v", v)
        t = self._when(name, target, until)
        found = State(t, self._value(self._s, t), self._value(self._v, t), self._value(self._a, t))
        # what was asked for is itself, not the rounding left by the search for its time
        target = target.to(getattr(found, name).units)
        setattr(found, name, target)
        if self.given == "a" and (name, self.of) in (("s", "position"), ("v", "velocity")):
            found.a = _at(self._what, self._of, str(self._of.magnitude), target).to(found.a.units)
        return found

    def _when(self, name, target, until):
        """The first time, from the start on, at which the position or the
        velocity is `target`, with its uncertainty"""
        import numpy as np
        from scipy.optimize import brentq

        from ._uncertainty import _symbolic

        word = {"s": "position", "v": "velocity"}[name]
        function, slope = (self._s, self._v) if name == "s" else (self._v, self._a)
        units = self.t_0.units
        target = _given(target, f"{self._value(function, self.t_0).units:~}", f"{name}=")
        size = _tools.number(target, f"{self._value(function, self.t_0).units:~}")
        start = _tools.number(self.t_0)

        def off(times):
            times = np.asarray(times, dtype=float)
            values = self._value(function, Quantity(times, units))
            return np.asarray(values.magnitude, dtype=float)*np.ones_like(times) - size

        first = float(off([start])[0])
        if first == 0.0:
            return self.t_0
        # how far to look: the time given, or from about how long it would take at the rate it starts with, on and on
        if until is None and self.of == "graph":
            until = Quantity(float(self._pieces.ends[-1]), units, exact=True)
        if until is not None:
            spans = [_tools.number(self._time(until, "until="), f"{units:~}") - start]
        else:
            rates = [abs(float(_tools.number(self._value(f, self.t_0)))) for f in (self._v, self._a)]
            guesses = ([abs(first)/rates[0]] if name == "s" and rates[0] else []) + \
                      ([math.sqrt(2*abs(first)/rates[1])] if name == "s" and rates[1] else []) + \
                      ([abs(first)/rates[1]] if name == "v" and rates[1] else [])
            span = min(guesses, default=1.0)
            spans = [span*2**k for k in range(1, 11)]
        before = 0.0
        for span in spans:
            times = start + np.linspace(before, span, 801)
            values = off(times)
            found = np.nonzero((values[:-1] != 0) & (values[:-1]*values[1:] <= 0))[0]
            # where it comes nearest without crossing, it may just touch, as at the place it turns back
            sizes = np.abs(values)
            near = np.nonzero((sizes[1:-1] <= sizes[:-2]) & (sizes[1:-1] <= sizes[2:])
                              & (values[:-2]*values[1:-1] > 0) & (values[1:-1]*values[2:] > 0))[0] + 1
            touch = None
            for i in near:
                if found.size and i > found[0]:
                    break
                from scipy.optimize import minimize_scalar

                least = minimize_scalar(lambda t: abs(float(off([t])[0])), bounds=(times[i - 1], times[i + 1]), method="bounded",
                                        options={"xatol": 1e-12*max(1.0, abs(times[i + 1]))})
                if least.fun <= 1e-9*max(abs(size), float(np.ptp(values))):
                    touch = float(least.x)
                    break
            if touch is not None:
                return Quantity(touch, units, exact=True)  # its time doesn't change evenly with anything
            if found.size:
                i = int(found[0])
                when = float(brentq(lambda t: float(off([t])[0]), times[i], times[i + 1], xtol=1e-13*max(1.0, abs(times[i + 1])),
                                    rtol=1e-14))
                break
            before = span
        else:
            raise ValueError(f"the {word} isn't {_tools.said(target)} at any time up to {_tools.said(Quantity(start + before, units))}"
                             + ("" if until is not None else "; give until= to look further"))
        t = Quantity(when, units, exact=True)
        rate = _tools.number(self._value(slope, t))
        if not rate:
            return t  # it only just gets there: its time then doesn't change evenly with anything
        # first order: where it would be late by a change in the target less the change in the function there
        there = _symbolic.changes_of(self._value(function, t)) or {}
        asked = _symbolic.changes_of(target.to(self._value(function, t).units)) or {}
        return _symbolic.attach(t, {cause: (asked.get(cause, 0.0) - there.get(cause, 0.0))/rate for cause in {**there, **asked}})

    def stops(self, until: Any = None) -> list[Quantity]:
        """The instants, from the start on, at which the velocity is
        zero: where the particle stops, and may turn back::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.stops()[0]      # 1 s
            slider.stops()[1]      # 3 s

        :param until: the last time to look at. A velocity that is a
            polynomial of the time needs none, and gives every such
            instant
        :returns: the times, earliest first; none for a particle that is
            always moving, or always at rest
        :raises ValueError: for a velocity that isn't a polynomial of
            the time, unless `until` says where to stop looking
        """
        import numpy as np
        import sympy

        from ._showcalc import calculus

        units = self.t_0.units
        start = _tools.number(self.t_0)
        if self.of == "graph":
            last = self._pieces.ends[-1] if until is None else _tools.number(self._time(until, "until="), f"{units:~}")
            return [Quantity(t, units, exact=True) for t in self._pieces.stops() if t <= last*(1 + 1e-12)]
        end = None if until is None else _tools.number(self._time(until, "until="), f"{units:~}")
        if self.of == "time" and not calculus.of_variables(self._v):
            return []
        expression = self._v.expression if self.of != "time" else sympy.sympify(self._v.magnitude)
        if expression.is_polynomial(self._symbol):
            # every zero of a polynomial, from its coefficients
            coefficients = [complex(sympy.N(c)) for c in sympy.Poly(expression, self._symbol).all_coeffs()]
            roots = np.roots(coefficients) if len(coefficients) > 1 else []
            found = sorted({round(float(root.real), 12) for root in roots
                            if abs(root.imag) < 1e-9*max(1.0, abs(root))})
        else:
            # any other velocity may be zero again and again: looked for up to a time
            if end is None:
                raise ValueError(("this motion is integrated numerically" if self.of != "time" else
                                  "this velocity isn't a polynomial of the time") + ", so its velocity may be zero any "
                                 "number of times; give until=, the last time to look at")
            from scipy.optimize import brentq

            speed = sympy.lambdify(self._symbol, expression, "numpy")
            times = np.linspace(start, end, 4001)
            values = np.asarray(speed(times), dtype=float)*np.ones_like(times)
            found = [float(t) for t, value in zip(times, values) if value == 0.0]
            for i in np.nonzero(values[:-1]*values[1:] < 0)[0]:
                found.append(float(brentq(speed, times[i], times[i + 1])))
            found = sorted(set(found))
        tolerance = 1e-12*max(1.0, abs(start))
        return [Quantity(t, units, exact=True) for t in found
                if t >= start - tolerance and (end is None or t <= end + tolerance)]

    def displacement(self, t_1: Any, t_2: Any) -> Quantity:
        """The change in position from one time to another::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.displacement(Quantity(0, "s"), Quantity(4, "s"))      # 4 m
            slider.displacement(Quantity(1, "s"), Quantity(3, "s"))      # -4 m: it has gone back

        :param t_1: the earlier time
        :param t_2: the later time
        :returns: the position at `t_2` less the position at `t_1`
        """
        return self._value(self._s, self._time(t_2)) - self._value(self._s, self._time(t_1))

    def distance(self, t_1: Any, t_2: Any) -> Quantity:
        """The distance travelled from one time to another: the length
        of the path, which counts both ways for a particle that turns
        back::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.distance(Quantity(0, "s"), Quantity(4, "s"))      # 12 m: 4 m out, 4 m back and 4 m out again

        :param t_1: the earlier time
        :param t_2: the later time
        :returns: the distance, positive
        """
        t_1, t_2 = self._time(t_1), self._time(t_2)
        first, last = _tools.number(t_1, f"{self.t_0.units:~}"), _tools.number(t_2, f"{self.t_0.units:~}")
        if last < first:
            raise ValueError("the distance is travelled from the earlier time to the later one")
        turns = [t for t in self.stops(until=t_2) if first < _tools.number(t, f"{self.t_0.units:~}") < last]
        marks = [t_1, *turns, t_2]
        total = None
        for before, after in zip(marks, marks[1:]):
            leg = abs(self._value(self._s, after) - self._value(self._s, before))
            total = leg if total is None else total + leg
        return total

    def average_velocity(self, t_1: Any, t_2: Any) -> Quantity:
        """The displacement over the time taken::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.average_velocity(Quantity(0, "s"), Quantity(4, "s"))      # 1 m/s

        :param t_1: the earlier time
        :param t_2: the later time
        :returns: the average velocity
        """
        return self.displacement(t_1, t_2)/(self._time(t_2) - self._time(t_1))

    def average_speed(self, t_1: Any, t_2: Any) -> Quantity:
        """The distance travelled over the time taken::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.average_speed(Quantity(0, "s"), Quantity(4, "s"))      # 3 m/s: 12 m in 4 s, though it ends 4 m away

        :param t_1: the earlier time
        :param t_2: the later time
        :returns: the average speed
        """
        return self.distance(t_1, t_2)/(self._time(t_2) - self._time(t_1))

    # -- shown

    def plot(self, until: Any = None, ax: Any = None) -> Any:
        """Draw the position, the velocity and the acceleration against
        time, one above another, with the instants the particle stops
        marked::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.plot(until=Quantity(4, "s"));

        :param until: the time to draw to, from the start; a motion from
            a graph is drawn to the graph's end without it
        :param ax: three Matplotlib axes to draw on, top to bottom
            (default: a new figure)
        :returns: the three axes
        """
        from ._dynamics_plot import motion

        if until is None and self.of != "graph":
            raise TypeError("give until=, the time to draw to")
        until = Quantity(float(self._pieces.ends[-1]), self.t_0.units) if until is None else self._time(until, "until=")
        return motion(self, until, ax)

    def steps(self, t: Any = None) -> Steps:
        """How the other two are reached from the one given, as the
        lines of a ``%%kilojoule`` cell that find them by hand::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            slider.steps()      # shown as a %%kilojoule cell shows them
            print(slider.steps().source)      # the lines themselves

        :param t: for a motion given by its position or its velocity, a
            time at which to check the numerical solution by the
            integrals that leave time out
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._dynamics_steps import graph_steps, motion_steps, state_steps

        if self.of == "graph":
            return graph_steps(self)
        if self.of != "time":
            return state_steps(self, None if t is None else self._time(t))
        return motion_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        if self.of != "time":
            start = self.at(self.t_0)
            return [(f"{word} at the start", _tools.said(value)) for word, value in
                    (("position", start.s), ("velocity", start.v), ("acceleration", start.a))]
        return [("position", str(self._s)), ("velocity", str(self._v)), ("acceleration", str(self._a))]

    def table(self) -> str:
        """The three, as text to print::

            t = kj.Variable("s", name="t")
            slider = kj.dynamics.Motion(s=Quantity(1, "m/s^3")*t**3 - Quantity(6, "m/s^2")*t**2 + Quantity(9, "m/s")*t, time=t)
            print(slider.table())

        One line for each, with its units.
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        words = {"s": "position", "v": "velocity", "a": "acceleration"}
        if self.of == "graph":
            return f"Motion(from a graph of its {words[self.given]}, {len(self._pieces.starts)} straight pieces)"
        of = self._name if self.of == "time" else f"its {self.of}"
        return f"Motion(from its {words[self.given]}, a function of {of})"


# --------------------------------------------------------------------- path


def _simplified(value):
    """An expression with its magnitude simplified, so that the speed
    around a circle is a number and not a sum of a sine's and a cosine's
    squares; as it is if that takes too long or fails"""
    from ._showcalc import calculus

    if not calculus.of_variables(value):
        return value
    import sympy

    from ._uncertainty import _symbolic

    try:
        magnitude = sympy.simplify(value.magnitude)
    except Exception:
        return value
    return _symbolic.attach(Quantity(magnitude, value.units), _symbolic.changes_of(value))


class PathPoint:
    """A particle at one instant of a :class:`Path`

    :meth:`Path.at` makes one::

        t = kj.Variable("s", name="t")
        hook = kj.dynamics.Path(kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2]), time=t)
        then = hook.at(Quantity(1, "s"))
        then.speed      # 2.8284 m/s
        then.a_t      # 1.4142 m/s²
        then.a_n      # 1.4142 m/s²
        then.rho      # 5.6569 m

    :param values: its values by name
    :ivar t: the time
    :ivar r: its position, a vector
    :ivar v: its velocity, a vector
    :ivar a: its acceleration, a vector
    :ivar speed: its speed
    :ivar a_t: the part of its acceleration along the path, positive
        while it speeds up
    :ivar a_n: the part toward the center of curvature
    :ivar rho: the radius of curvature of the path there
    :ivar v_r: the part of its velocity along the line from the origin
    :ivar v_theta: the part across that line, positive counterclockwise
    :ivar a_r: the part of its acceleration along the line from the
        origin
    :ivar a_theta: the part across it
    """

    def __init__(self, values: dict) -> None:
        self.__dict__.update(values)

    def __repr__(self):
        return f"PathPoint(t={_tools.said(self.t)}, speed={_tools.said(self.speed)})"


class Path:
    """A particle on a curved path, from its position vector as a
    function of time::

        t = kj.Variable("s", name="t")
        r = kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2])
        hook = kj.dynamics.Path(r, time=t)
        hook.v, hook.a                  # vectors, functions of t
        hook.speed, hook.a_t, hook.a_n, hook.rho
        hook.at(Quantity(2, "s")).a_n

    The velocity and the acceleration are the position's rates. Along the
    path the acceleration has a part that changes the speed, ``a_t``, and
    a part that turns the velocity, ``a_n``, toward the center of
    curvature. Seen from the origin, in a plane, each of the velocity and
    the acceleration has a part along the line to the particle and a
    part across it.

    :param r: the position vector, two or three components in one unit,
        each an expression of the time or a constant
    :param time: the time, the ``kj.Variable`` the components are written
        with
    :raises TypeError: for a position that isn't a vector of two or three
        components with units, or a `time` that isn't a variable
    :raises ValueError: for components of anything but the time
    """

    def __init__(self, r: Any, *, time: Any) -> None:
        from ._showcalc import calculus
        from ._tensors import _matrix

        if isinstance(r, (list, tuple)):
            r = _matrix.vector(list(r))
        if isinstance(r, _matrix.MixedArray) or not hasattr(r, "units") or _matrix.shape(r) not in ((2,), (3,)):
            raise TypeError("the position is a vector of two or three components in one unit, "
                            "kj.vector([x, y]), each an expression of the time")
        if not calculus.is_variable(time):
            raise TypeError("time= is the time as a variable, kj.Variable('s', name='t')")
        self.time = time
        self._symbol, time_units = calculus._variable_parts(time)
        self._name = str(self._symbol)
        self._units = time_units
        self._x = [r[i] for i in range(_matrix.shape(r)[0])]
        for component in self._x:
            free = getattr(getattr(component, "magnitude", None), "free_symbols", set()) or set()
            if free - {self._symbol}:
                raise ValueError(f"the position is an expression of {', '.join(sorted(map(str, free - {self._symbol})))}, "
                                 f"not of the time {self._name} alone")
        self._v = [_rate(x, time) for x in self._x]
        self._a = [_rate(v, time) for v in self._v]
        self._formulas = _tools.used(
            "dynamics.particle_velocity_vector", "dynamics.particle_acceleration_vector",
            "dynamics.speed_from_components", "dynamics.tangential_acceleration", "dynamics.normal_acceleration",
            "dynamics.radial_velocity", "dynamics.transverse_velocity", "dynamics.radial_acceleration",
            "dynamics.transverse_acceleration")

    @classmethod
    def polar(cls, *, r: Any, theta: Any, time: Any) -> Path:
        """A path given by the particle's distance from the origin and
        the angle of the line to it, each a function of time::

            t = kj.Variable("s", name="t")
            arm = kj.dynamics.Path.polar(r=Quantity(1, "m") + Quantity(0.5, "m/s", exact=True)*t, theta=Quantity(2, "rad/s")*t, time=t)
            then = arm.at(Quantity(2, "s"))
            then.v_r      # 0.5 m/s
            then.v_theta      # 4 m/s
            then.a_theta      # 2 m/s²: the Coriolis term alone

        :param r: the distance from the origin
        :param theta: the angle of the line to the particle, from the x
            axis, counterclockwise
        :param time: the time, the ``kj.Variable`` they are written with
        :returns: the path
        """
        import numpy as np

        from ._tensors import _matrix

        if not hasattr(r, "units") or not hasattr(theta, "units"):
            raise TypeError("r= and theta= are a distance and an angle with units, each an expression of the time")
        return cls(_matrix.vector([r*np.cos(theta), r*np.sin(theta)]), time=time)

    # -- vectors

    def _vector(self, components):
        from ._tensors import _matrix

        return _matrix.vector(list(components))

    @property
    def r(self) -> Quantity:
        """The position vector, as expressions of the time"""
        return self._vector(self._x)

    @property
    def v(self) -> Quantity:
        """The velocity vector"""
        return self._vector(self._v)

    @property
    def a(self) -> Quantity:
        """The acceleration vector"""
        return self._vector(self._a)

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the results
        rest on"""
        return list(self._formulas)

    # -- along the path

    @staticmethod
    def _dot(a, b):
        total = a[0]*b[0]
        for p, q in zip(a[1:], b[1:]):
            total = total + p*q
        return total

    @property
    def speed(self) -> Quantity:
        """The speed, the size of the velocity"""
        import numpy as np

        return _simplified(np.sqrt(self._dot(self._v, self._v)))

    @property
    def a_t(self) -> Quantity:
        """The tangential acceleration: the rate of the speed, which is
        the acceleration's part along the velocity"""
        return _simplified(self._dot(self._v, self._a)/self.speed)

    def _turning(self):
        """The size of the velocity crossed with the acceleration"""
        import numpy as np

        v, a = self._v, self._a
        if len(v) == 2:
            return abs(v[0]*a[1] - v[1]*a[0])
        cross = [v[1]*a[2] - v[2]*a[1], v[2]*a[0] - v[0]*a[2], v[0]*a[1] - v[1]*a[0]]
        return np.sqrt(self._dot(cross, cross))

    @property
    def a_n(self) -> Quantity:
        """The normal acceleration, toward the center of curvature: the
        acceleration's part across the velocity, never negative"""
        return _simplified(self._turning()/self.speed)

    @property
    def rho(self) -> Quantity:
        """The radius of curvature of the path; infinite where it is
        straight"""
        return _simplified(self.speed**3/self._turning())

    # -- from the origin, in a plane

    def _planar(self, what):
        if len(self._x) != 2:
            raise AttributeError(f"{what} is for a path in a plane, along and across the line from the origin; this "
                                 "path has three components")

    @property
    def distance(self) -> Quantity:
        """The distance from the origin"""
        import numpy as np

        return _simplified(np.sqrt(self._dot(self._x, self._x)))

    @property
    def theta(self) -> Quantity:
        """The angle of the line from the origin to the particle, from
        the x axis, counterclockwise"""
        import numpy as np

        self._planar("theta")
        return np.arctan2(self._x[1], self._x[0])

    @property
    def v_r(self) -> Quantity:
        """The radial velocity: the rate of the distance from the origin"""
        self._planar("v_r")
        return _simplified(self._dot(self._x, self._v)/self.distance)

    @property
    def v_theta(self) -> Quantity:
        """The transverse velocity, across the line from the origin,
        positive counterclockwise"""
        self._planar("v_theta")
        return _simplified((self._x[0]*self._v[1] - self._x[1]*self._v[0])/self.distance)

    @property
    def a_r(self) -> Quantity:
        """The radial acceleration, along the line from the origin"""
        self._planar("a_r")
        return _simplified(self._dot(self._x, self._a)/self.distance)

    @property
    def a_theta(self) -> Quantity:
        """The transverse acceleration, across the line from the origin"""
        self._planar("a_theta")
        return _simplified((self._x[0]*self._a[1] - self._x[1]*self._a[0])/self.distance)

    # -- at a time

    def _time(self, t, what="the time"):
        return _given(t, f"{self._units:~}", what)

    def _value(self, expression, t):
        return _at(expression, self.time, self._name, t)

    def at(self, t: Any) -> PathPoint:
        """The particle at an instant::

            t = kj.Variable("s", name="t")
            hook = kj.dynamics.Path(kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2]), time=t)
            then = hook.at(Quantity(1, "s"))
            then.v      # 2 and 2 m/s
            then.a_n      # 1.4142 m/s²

        :param t: the time
        :returns: its position, velocity and acceleration then, with the
            parts of each
        """
        t = self._time(t)
        values = {"t": t,
                  "r": self._vector([self._value(x, t) for x in self._x]),
                  "v": self._vector([self._value(x, t) for x in self._v]),
                  "a": self._vector([self._value(x, t) for x in self._a])}
        for name in ("speed", "a_t", "a_n", "rho"):
            values[name] = self._value(getattr(self, name), t)
        if len(self._x) == 2:
            for name in ("v_r", "v_theta", "a_r", "a_theta"):
                values[name] = self._value(getattr(self, name), t)
        return PathPoint(values)

    def relative_to(self, other: Path) -> Path:
        """This particle's path as seen from another's, which moves
        without turning::

            t = kj.Variable("s", name="t")
            car = kj.dynamics.Path(kj.vector([Quantity(3, "m/s")*t, Quantity(0, "m")]), time=t)
            truck = kj.dynamics.Path(kj.vector([Quantity(1, "m"), Quantity(2, "m/s")*t]), time=t)
            truck.relative_to(car).at(Quantity(1, "s")).v      # -3 and 2 m/s

        :param other: the other particle's path, written with the same
            time
        :returns: the path of this one from that one: its position,
            velocity and acceleration are the differences
        """
        if not isinstance(other, Path) or other._symbol != self._symbol or len(other._x) != len(self._x):
            raise TypeError("the other path is a Path of as many components, written with the same time")
        return Path(self._vector([mine - theirs for mine, theirs in zip(self._x, other._x)]), time=self.time)

    # -- shown

    def plot(self, until: Any, ax: Any = None, *, at: Any = None, start: Any = None) -> Any:
        """Draw the path in its plane, with the velocity and the
        acceleration at some instants::

            t = kj.Variable("s", name="t")
            hook = kj.dynamics.Path(kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2]), time=t)
            hook.plot(until=Quantity(3, "s"), at=[Quantity(1, "s"), Quantity(2, "s")]);

        :param until: the time to draw to
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param at: the times to draw the velocity and the acceleration
            at: a list of quantities (default: three, evenly spaced);
            an empty list for none
        :param start: the time to draw from (default: zero)
        :returns: the Matplotlib axes
        """
        from ._dynamics_plot import path

        start = Quantity(0.0, self._units, exact=True) if start is None else self._time(start, "start=")
        return path(self, start, self._time(until, "until="), ax, at)

    def steps(self, t: Any = None) -> Steps:
        """How the velocity, the acceleration and their parts are
        reached from the position, as the lines of a ``%%kilojoule`` cell::

            t = kj.Variable("s", name="t")
            hook = kj.dynamics.Path(kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2]), time=t)
            hook.steps(Quantity(1, "s"))

        :param t: a time to work the values out at too
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._dynamics_steps import path_steps

        return path_steps(self, None if t is None else self._time(t))

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        return [("position", str(self.r)), ("velocity", str(self.v)), ("acceleration", str(self.a)),
                ("speed", str(self.speed))]

    def table(self) -> str:
        """The position, the velocity, the acceleration and the speed,
        as text to print::

            t = kj.Variable("s", name="t")
            hook = kj.dynamics.Path(kj.vector([Quantity(2, "m/s")*t, Quantity(1, "m/s^2")*t**2]), time=t)
            print(hook.table())

        One line for each, with its units.
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        return f"Path({len(self._x)} components, a function of {self._name})"


# --------------------------------------------------------------- projectile


class CurvePoint:
    """A particle at a place on a :class:`Curve`

    :meth:`Curve.at` makes one::

        x = kj.Variable("m", name="x")
        road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
        bottom = road.at(Quantity(0, "m"), speed=Quantity(25, "m/s"), a_t=Quantity(-2, "m/s^2"))
        bottom.rho      # 120 m
        bottom.a_n      # 5.2083 m/s²
        bottom.a_size      # 5.5791 m/s²

    :param values: its values by name
    :ivar x: where it is along x
    :ivar y: its height there
    :ivar slope: the curve's slope, dy/dx
    :ivar angle: the angle of the curve there above the x axis
    :ivar rho: the curve's radius of curvature there, infinite where it
        doesn't bend
    :ivar speed: the particle's speed
    :ivar a_t: the part of its acceleration along its motion, positive
        while it speeds up
    :ivar a_n: the part toward the center of curvature
    :ivar v: its velocity, a vector
    :ivar a: its acceleration, a vector
    :ivar a_size: the size of its acceleration
    """

    def __init__(self, values: dict) -> None:
        self.__dict__.update(values)

    def steps(self) -> Steps:
        """How they follow from the curve's shape and the speed::

            x = kj.Variable("m", name="x")
            road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
            road.at(Quantity(60, "m"), speed=Quantity(25, "m/s")).steps()

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._dynamics_steps import curve_steps

        return curve_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def __repr__(self):
        return f"CurvePoint(x={_tools.said(self.x)}, rho={_tools.said(self.rho)}, a_n={_tools.said(self.a_n)})"


class Curve:
    """A path whose shape is known, its height y as a function of x::

        x = kj.Variable("m", name="x")
        road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
        place = road.at(Quantity(0, "m"), speed=Quantity(25, "m/s"), a_t=Quantity(-2, "m/s^2"))
        place.rho, place.a_n, place.a

    The shape gives the direction and the radius of curvature at every
    place. With the speed there and the rate at which it changes, that
    is enough for the velocity and the acceleration.

    :param y: the height, an expression of `x`
    :param x: the horizontal position, the ``kj.Variable`` it's written
        with
    :raises TypeError: for a `y` with no units, or an `x` that isn't a
        variable
    :raises ValueError: for an expression of anything but `x`, or a height
        that isn't in a unit of `x`'s kind
    """

    def __init__(self, y: Any, *, x: Any) -> None:
        from ._showcalc import calculus

        if not calculus.is_variable(x):
            raise TypeError("x= is the horizontal position as a variable, kj.Variable('m', name='x')")
        if not hasattr(y, "units"):
            raise TypeError("the height is an expression of x with units, such as x**2/Quantity(240, 'm')")
        y = _expression(y)
        self.x = x
        self._symbol, self._units = calculus._variable_parts(x)
        self._name = str(self._symbol)
        free = getattr(getattr(y, "magnitude", None), "free_symbols", set()) or set()
        if free - {self._symbol}:
            raise ValueError(f"the height is an expression of {', '.join(sorted(map(str, free - {self._symbol})))}, not of "
                             f"{self._name} alone")
        self.y = _given(y, f"{self._units:~}", "the height").to(self._units)
        self._slope = _rate(self.y, x)
        self._bend = _rate(self._slope, x)
        self._formulas = _tools.used("dynamics.path_radius_of_curvature", "dynamics.normal_acceleration",
                                     "dynamics.acceleration_from_normal_and_tangential")

    @property
    def slope(self) -> Quantity:
        """The slope dy/dx, as an expression of x"""
        return self._slope

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the results
        rest on"""
        return list(self._formulas)

    def at(self, x: Any, *, speed: Any, a_t: Any = None, backward: bool = False) -> CurvePoint:
        """A particle at a place on the curve::

            x = kj.Variable("m", name="x")
            road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
            place = road.at(Quantity(60, "m"), speed=Quantity(25, "m/s"))
            place.angle      # 26.565 deg
            place.rho      # 167.71 m
            place.a_n      # 3.7268 m/s²

        :param x: where it is along x
        :param speed: its speed there
        :param a_t: the rate at which its speed changes: positive while
            it speeds up (default: a steady speed)
        :param backward: whether it moves toward smaller x
        :returns: its velocity and acceleration, and the curve's
            direction and radius of curvature there
        """
        import numpy as np

        from ._tensors import _matrix

        x = _given(x, f"{self._units:~}", "the place x")
        speed = _given(speed, "m/s", "speed=")
        if _tools.number(speed) < 0:
            raise ValueError("a speed isn't negative; for a particle moving toward smaller x, backward=True")
        a_t = Quantity(0.0, (speed.units**2/self._units), exact=True) if a_t is None else _given(a_t, "m/s^2", "a_t=")
        y, slope, bend = (_at(f, self.x, self._name, x) for f in (self.y, self._slope, self._bend))
        slope = slope.to("")
        long = np.sqrt(1 + slope**2)
        straight = _tools.number(bend) == 0
        rho = Quantity(float("inf"), self._units, exact=True) if straight else long**3/abs(bend)
        a_n = Quantity(0.0, a_t.units, exact=True) if straight else (speed**2/rho).to(a_t.units)
        way = -1 if backward else 1
        side = -1 if _tools.number(bend) < 0 else 1  # the inside of the bend is above it, or below
        values = {"x": x, "y": y, "slope": slope, "angle": np.arctan(slope).to("deg"), "rho": rho, "speed": speed,
                  "a_t": a_t, "a_n": a_n, "bend": bend, "a_size": np.sqrt(a_t**2 + a_n**2),
                  "v": _matrix.vector([way*speed/long, way*speed*slope/long]),
                  "a": _matrix.vector([(way*a_t - side*a_n*slope)/long, (way*a_t*slope + side*a_n)/long])}
        return CurvePoint(values)

    def plot(self, x_1: Any, x_2: Any, points: Any = (), ax: Any = None) -> Any:
        """Draw the curve, with the velocity and the acceleration of a
        particle at places on it::

            x = kj.Variable("m", name="x")
            road = kj.dynamics.Curve(x**2/Quantity(240, "m"), x=x)
            place = road.at(Quantity(60, "m"), speed=Quantity(25, "m/s"))
            road.plot(Quantity(-80, "m"), Quantity(80, "m"), place);

        :param x_1: the x to draw from
        :param x_2: the x to draw to
        :param points: the places, each from :meth:`at`
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the axes
        """
        from ._dynamics_plot import curve

        return curve(self, _given(x_1, f"{self._units:~}", "x_1"), _given(x_2, f"{self._units:~}", "x_2"),
                     [points] if isinstance(points, CurvePoint) else list(points), ax)

    def __repr__(self):
        return f"Curve(y = {self.y})"


class Instant:
    """A projectile at one instant of its flight: where it is and how it
    moves

    :meth:`Projectile.at` makes one::

        shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
        then = shot.at(t=Quantity(1, "s"))
        then.x      # 17.321 m
        then.y      # 5.0967 m
        then.speed      # 17.322 m/s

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
        """The projectile at an instant of its flight::

            shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
            shot.at(t=Quantity(1, "s")).y      # 5.0967 m
            shot.at(x=Quantity(10, "m")).y      # 4.1391 m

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
        the range marked::

            shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
            shot.plot();

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param vectors: ``False`` leaves out the velocity at the launch,
            the peak and the landing
        :returns: the Matplotlib axes
        """
        from ._dynamics_plot import projectile

        return projectile(self, ax, vectors)

    def steps(self) -> Steps:
        """How the flight is worked out, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            shot = kj.dynamics.Projectile(v_0=Quantity(20, "m/s"), angle=Quantity(30, "deg"))
            shot.steps()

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
