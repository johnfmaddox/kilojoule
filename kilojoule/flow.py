"""Plane flow fields, and potential flows to build them from: ``kj.flow``

A :class:`Field` is the velocity of a flow in a plane, a function of x and
y (or of r and θ). Give it the velocity, a stream function or a velocity
potential, and it finds the others, with the vorticity, the acceleration,
the rates of strain, the stagnation points, the streamlines and the
pressure::

    x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
    xy = kj.Cartesian(x, y)
    flow = kj.flow.Field(kj.vector([U_0 + b*x, -b*y]), xy)
    flow.psi, flow.vorticity, flow.acceleration
    flow.plot(x=(0, 10), y=(-5, 5))

The potential flows add: a uniform stream, a source, a vortex, a doublet
and the flow in a corner are each a field, and their sum is the flow
around a body::

    flow = kj.flow.uniform(U) + kj.flow.source(m)
    flow.stagnation_points()

:class:`HalfBody`, :class:`Oval` and :class:`Cylinder` are three such sums
with their bodies' dimensions, and :class:`Panels` finds the flow around a
shape of your own, an airfoil's for one.

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure. A field names the ones it rests on (``flow.formulas``), and in
a ``%%kilojoule`` cell a line that ends in ``flow.steps("psi")`` shows how
a result is reached. A value given with an uncertainty is followed into
every result: a stagnation point, a streamline, a force.

An input that has units is given as a quantity, an angle, a position and a
time too; a plain number there is an error, except 0. Only a window's
ranges, as a plot's axes have, may be numbers in the coordinates' units.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from ._showcalc import calculus as _calculus
from ._showcalc import unknowns as _unknowns
from ._tensors import _fields, _matrix
from ._uncertainty import _core as _uncertainty
from ._uncertainty import _symbolic
from .units import Quantity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Cylinder", "Field", "HalfBody", "Oval", "Panels", "Pathline", "Streamline", "corner", "doublet",
           "naca4", "sink", "source", "uniform", "vortex"]

#: how long sympy may work on one integral, simplification or solution, in seconds
_TIME_LIMIT = 20.0

#: how long it may look for a shorter way to write a result
_SIMPLIFY_LIMIT = 6.0

#: the tolerances of the Runge-Kutta method that follows a streamline
_RTOL, _ATOL = 1e-8, 1e-10


# ----------------------------------------------------------------- algebra


def _used(*names):
    """The library's formulas by these names, each noted as used so that
    ``kj.Sources()`` lists its sources"""
    from . import formulas
    from .references import _sources

    found = []
    for name in names:
        formula = formulas.get(name)
        _sources.record_formula(formula)
        found.append(formula)
    return found


def _timed(work, what):
    """``work()``, which may keep sympy busy, within the time limit

    :raises ValueError: if it takes longer, or fails
    """
    from ._showcalc import solver

    outcome = solver._timed(lambda: {"result": work()}, _TIME_LIMIT)
    if outcome is None:
        raise ValueError(f"{what} took longer than {_TIME_LIMIT:.0f} s to work out in symbols")
    if "error" in outcome:
        raise ValueError(f"{what} couldn't be worked out in symbols: {outcome['error']}")
    return outcome["result"]


def _exact(expression):
    """`expression` with its decimal numbers as fractions, which sympy
    integrates and solves reliably"""
    import sympy

    return sympy.nsimplify(sympy.sympify(expression), rational=True)


def _decimal(expression):
    """`expression` with its fractions as decimal numbers again; powers
    keep theirs (``x**2``, ``sqrt(x)``)"""
    import sympy

    expression = sympy.sympify(expression)
    if expression.is_Rational:
        return expression if expression.is_Integer else sympy.Float(expression)
    if expression.is_Pow:
        exponent = expression.exp
        return sympy.Pow(_decimal(expression.base), exponent if exponent.is_Rational else _decimal(exponent))
    if expression.args:
        return expression.func(*(_decimal(part) for part in expression.args))
    return expression


def _angles(expression, symbols):
    """`expression` with ``atan(a/b)`` written as ``atan2(a, b)`` where b
    has a variable in it: the same slope everywhere, without the jump
    ``atan`` has where b changes sign"""
    import sympy

    def whole(angle):
        top, bottom = sympy.fraction(sympy.together(angle.args[0]))
        if bottom.free_symbols & symbols:
            return sympy.atan2(top, bottom)
        return angle

    return expression.replace(lambda part: isinstance(part, sympy.atan), whole)


class _Algebra:
    """Symbolic work on the fields of one coordinate system: with real
    stand-ins for the variables, and fractions for decimal numbers, while
    sympy works"""

    def __init__(self, symbols, positive=()):
        import sympy

        self.symbols = tuple(symbols)
        self.real = {symbol: sympy.Dummy(str(symbol), real=True, positive=True if symbol in positive else None)
                     for symbol in self.symbols}
        self.back = {stand_in: symbol for symbol, stand_in in self.real.items()}

    def enter(self, expression):
        import sympy

        return _exact(sympy.sympify(expression).xreplace(self.real))

    def leave(self, expression):
        return _decimal(expression.xreplace(self.back))

    def integrate(self, expression, symbol, what="an integral"):
        """The antiderivative of `expression` in `symbol`, the others held"""
        import sympy

        inside = self.enter(expression)

        def work():
            found = sympy.integrate(inside, self.real[symbol])
            if found.has(sympy.Integral):
                found = sympy.integrate(sympy.simplify(inside), self.real[symbol])
            if found.has(sympy.Integral):
                raise ValueError("sympy found no closed form")
            return found

        found = _timed(work, what)
        return self.leave(_angles(found, set(self.real.values())))

    def simplify(self, expression, what="a simplification"):
        import sympy

        inside = self.enter(expression)

        def work():
            # the forms a field is written in by hand; sympy.simplify tries far more, and can take minutes
            forms = [inside, sympy.factor_terms(inside), sympy.together(inside)]
            forms.append(sympy.factor_terms(sympy.cancel(forms[-1])))
            if inside.has(sympy.sin, sympy.cos):
                forms.append(sympy.trigsimp(forms[-1]))
                forms.append(sympy.trigsimp(sympy.expand(inside)))
            return min(forms, key=sympy.count_ops)

        from ._showcalc import solver

        outcome = solver._timed(lambda: {"result": work()}, _SIMPLIFY_LIMIT)
        return self.leave(outcome["result"]) if outcome and "result" in outcome else sympy.sympify(expression)

    def is_zero(self, expression) -> bool:
        """Whether `expression` is zero everywhere: by simplifying it, and
        failing that by its values at a few points"""
        import sympy

        expression = sympy.sympify(expression)
        if expression == 0:
            return True
        if not expression.free_symbols:
            return abs(complex(expression)) < 1e-12
        simple = expression
        free = sorted(simple.free_symbols, key=str)
        function = sympy.lambdify(free, simple, ["scipy", "numpy"])
        size = sympy.lambdify(free, sum((abs(term) for term in sympy.Add.make_args(sympy.expand(simple))), sympy.S.Zero),
                              ["scipy", "numpy"])
        random = np.random.default_rng(321)
        tried = 0
        for _ in range(40):
            point = random.uniform(0.3, 2.7, len(free))*random.choice([-1.0, 1.0], len(free))
            with np.errstate(all="ignore"):
                value, scale = complex(function(*point)), abs(complex(size(*point)))
            if not np.isfinite(value) or not np.isfinite(scale):
                continue
            if abs(value) > 1e-9*max(scale, 1e-300):
                return False
            tried += 1
            if tried == 12:
                return True
        return tried > 0


def _mapped(quantity, function, units=None):
    """`quantity` with `function`, a linear operation on a field, applied
    to its expression and to how it changes with each cause of its
    uncertainty"""
    import sympy

    found = _unknowns._with_units(function(sympy.sympify(_unknowns._magnitude(quantity))),
                                  units if units is not None else quantity.units)
    changes = _symbolic.changes_of(quantity)
    if changes:
        with _symbolic.guarded("a field"):
            _symbolic.attach(found, _symbolic.each(changes, lambda change: function(sympy.sympify(change))))
    return _fields.tidy(found)


def _said(value):
    """A quantity as short text"""
    if not hasattr(value, "units"):
        return f"{float(value):.5g}"
    number = getattr(value, "magnitude", value)
    try:
        return f"{float(number):.5g} {value.units:~P}".strip()
    except (TypeError, ValueError):
        return f"{number} {value.units:~P}".strip()


def _without_noise(value, scale, tolerance=1e-12):
    """`value` with a number that is rounding noise beside `scale` (in
    the value's own units) made exactly zero, each component of a vector
    by itself. What is zero by symmetry comes out of floating-point
    arithmetic as about 1e-16 of the numbers it was found from. An
    uncertainty is kept."""
    if _matrix.shape(value):
        return _fields._vector([_without_noise(value[index], scale, tolerance) for index, _ in _matrix.elements(value)])
    try:
        number = _tools.number(value)
    except (TypeError, ValueError):
        return value                                    # an expression: nothing to round
    if number == 0 or abs(number) > tolerance*scale:
        return value
    if not hasattr(value, "units"):
        return 0.0
    spread = _uncertainty.spread_of(value)
    if spread is None or float(np.max(np.abs(spread.size()))) <= tolerance*scale:
        return Quantity(0.0, value.units)               # its uncertainty is the same rounding
    return value - Quantity(number, value.units)


def _quietly(work):
    """``work()``, an integral worked out numerically, without SciPy's
    warning that it met rounding: an integral that is zero always does"""
    import warnings

    from scipy.integrate import IntegrationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        return work()


def _number(value, units=None):
    """A quantity's number in `units` (its own if none are given)"""
    if hasattr(value, "units"):
        value = value.to(units) if units is not None else value
        return float(value.magnitude)
    return float(value)


# --------------------------------------------------------------- coordinates

_DEFAULTS = {}


def _default_coordinates(units="m"):
    """Cartesian coordinates named x and y, in `units`: what the potential
    flows are functions of unless they're given others"""
    units = str(units)
    if units not in _DEFAULTS:
        _DEFAULTS[units] = _fields.Cartesian(_calculus.Variable(units, name="x"), _calculus.Variable(units, name="y"))
    return _DEFAULTS[units]


def _plane(coordinates, what="a flow field"):
    """`coordinates`, checked to be those of a plane: ``("cartesian" or
    "polar", the two variables)``"""
    if not isinstance(coordinates, _fields.Coordinates):
        raise TypeError(f"{what} takes its coordinates, as in kj.Cartesian(x, y) or kj.Cylindrical(r, theta); "
                        f"not {coordinates!r}")
    for variable in coordinates.variables:
        if _calculus.is_unnamed_variable(variable):
            raise TypeError("a variable made outside a %%kilojoule cell needs its name: "
                            "x = kj.Variable('m', name='x')")
    roles = tuple(coordinates.given)
    if isinstance(coordinates, _fields.Cartesian) and roles == ("x", "y"):
        return "cartesian", coordinates.variables
    if isinstance(coordinates, _fields.Cylindrical) and roles == ("r", "theta"):
        return "polar", coordinates.variables
    raise TypeError(f"{what} is a flow in a plane: its coordinates are kj.Cartesian(x, y) or "
                    f"kj.Cylindrical(r, theta); not {coordinates!r}")


# -------------------------------------------------------------------- field


class Field:
    """The velocity field of a flow in a plane

    Give one of the velocity, the stream function and the velocity
    potential, and the coordinates they're functions of::

        flow = kj.flow.Field(kj.vector([a*x, -a*y]), xy)        # a velocity
        flow = kj.flow.Field(psi=a*x*y, coordinates=xy)         # a stream function
        flow = kj.flow.Field(phi=a/2*(x**2 - y**2), coordinates=xy)

    In ``kj.Cylindrical(r, theta)`` the velocity's components are along r
    and θ. Fields of the same coordinates add, and a field times a number
    is a field.

    :param V: the velocity, a vector of two components: ``kj.vector([u, v])``
    :param coordinates: the coordinates: ``kj.Cartesian(x, y)`` or
        ``kj.Cylindrical(r, theta)``
    :param psi: in place of the velocity, a stream function
    :param phi: in place of the velocity, a velocity potential
    :param time: the variable for time, for a flow that changes with it
    """

    def __init__(self, V: Any = None, coordinates: Any = None, *, psi: Any = None, phi: Any = None,
                 time: Any = None) -> None:
        if isinstance(V, _fields.Coordinates) and coordinates is None:
            V, coordinates = None, V
        self.kind, self.variables = _plane(coordinates)
        self.coordinates = coordinates
        if sum(given is not None for given in (V, psi, phi)) != 1:
            raise TypeError("give one of the velocity V, the stream function psi= and the velocity potential phi=")
        if time is not None and not _calculus.is_variable(time):
            raise TypeError(f"time= takes the variable for time, as in t = kj.Variable('s'); not {time!r}")
        self.time = time
        self._symbols = tuple(_calculus._variable_parts(v)[0] for v in self.variables)
        self._algebra = _Algebra(self._symbols, positive=self._symbols[:1] if self.kind == "polar" else ())
        self._psi = self._phi = self._W = None
        self._given = "V" if V is not None else "psi" if psi is not None else "phi"
        self._elements = []
        self._formulas = []
        if psi is not None:
            self._psi = self._scalar(psi, "psi")
            V = self._velocity_of_psi(self._psi)
        elif phi is not None:
            self._phi = self._scalar(phi, "phi")
            V = _fields.grad(self._phi, coordinates)
        if _matrix.shape(V) != (2,):
            raise TypeError("the velocity is a vector of two components, as in kj.vector([u, v])")
        if isinstance(V, _matrix.MixedArray):
            raise TypeError("the velocity's two components must have the same units")
        self._V = V
        self._cache = {}

    @classmethod
    def _made(cls, coordinates, V, psi=None, phi=None, W=None, elements=(), time=None):
        """A field whose velocity, stream function and potential are all
        known already, as a potential flow's are"""
        field = Field.__new__(cls)
        field.kind, field.variables = _plane(coordinates)
        field.coordinates, field.time = coordinates, time
        field._symbols = tuple(_calculus._variable_parts(v)[0] for v in field.variables)
        field._algebra = _Algebra(field._symbols, positive=field._symbols[:1] if field.kind == "polar" else ())
        field._V, field._psi, field._phi, field._W = V, psi, phi, W
        field._given = "elements" if elements else "V"
        field._elements = list(elements)
        field._formulas = []
        field._cache = {}
        if elements:
            rate = Quantity(0.0, V.units/field.variables[0].units)
            field._cache.update(divergence=rate, vorticity=rate, incompressible=True, irrotational=True)
        return field

    # ------------------------------------------------------------ the parts

    def _scalar(self, value, name):
        if _matrix.shape(value) != ():
            raise TypeError(f"{name}= is one function of the coordinates, not a vector")
        if not hasattr(value, "units"):
            raise TypeError(f"{name}= takes a quantity, an expression of the coordinates with its units")
        return value

    def _d(self, value, place):
        """∂(value)/∂(the coordinate at `place`); by an angle, per radian"""
        index = self.coordinates.roles.index(tuple(self.coordinates.given)[place])
        return _fields._derivative(value, self.coordinates, index)

    def _velocity_of_psi(self, psi):
        if self.kind == "cartesian":
            return _fields._vector([self._d(psi, 1), -self._d(psi, 0)])
        r = self.variables[0]
        return _fields._vector([self._d(psi, 1)/r, -self._d(psi, 0)])

    @property
    def V(self) -> Any:
        """The velocity, a vector: (u, v), or (V_r, V_θ) in polar
        coordinates"""
        return self._V

    @property
    def u(self) -> Quantity:
        """The x component of the velocity"""
        return self._component(0, "u")

    @property
    def v(self) -> Quantity:
        """The y component of the velocity"""
        return self._component(1, "v")

    @property
    def V_r(self) -> Quantity:
        """The radial component of the velocity, in polar coordinates"""
        return self._component(0, "V_r")

    @property
    def V_theta(self) -> Quantity:
        """The component of the velocity around the origin, positive
        counterclockwise, in polar coordinates"""
        return self._component(1, "V_theta")

    def _component(self, place, name):
        polar = name.startswith("V_")
        if polar != (self.kind == "polar"):
            other = "polar()" if polar else "cartesian()"
            raise AttributeError(f"{name} is a component in {'polar' if polar else 'Cartesian'} coordinates: "
                                 f"this field is in {self.kind} ones. flow.{other} gives it in the others")
        return self._V[place]

    @property
    def speed(self) -> Quantity:
        """The magnitude of the velocity"""
        return self._kept("speed", lambda: (self._V[0]**2 + self._V[1]**2)**0.5)

    def _kept(self, name, work):
        if name not in self._cache:
            self._cache[name] = work()
        return self._cache[name]

    # ---------------------------------------------------------- kinematics

    @property
    def divergence(self) -> Quantity:
        """The divergence of the velocity, ∇·V: the rate at which a fluid
        element's volume grows, for a unit of its volume. Zero for a flow
        of constant density"""
        return self._kept("divergence", lambda: self._tidy(_fields.div(self._V, self.coordinates)))

    @property
    def vorticity(self) -> Quantity:
        """The vorticity, the component of ∇×V out of the plane: twice
        the rate at which a fluid element turns, positive counterclockwise"""
        return self._kept("vorticity", lambda: self._tidy(_fields.curl(self._V, self.coordinates)[2]))

    @property
    def rotation(self) -> Quantity:
        """The rate at which a fluid element turns, half the vorticity"""
        return self.vorticity/2

    def _tidy(self, value):
        """A field's expression simplified, and zero where it is zero
        everywhere"""
        magnitude = _unknowns._magnitude(value)
        if hasattr(magnitude, "free_symbols") and magnitude.free_symbols:
            if self._algebra.is_zero(magnitude):
                return Quantity(0.0, value.units)
            return _mapped(value, self._algebra.simplify)
        return _fields.tidy(value)

    @property
    def is_incompressible(self) -> bool:
        """Whether the velocity has no divergence anywhere, as a flow of
        constant density must: a stream function then exists"""
        return self._kept("incompressible", lambda: self._is_zero(self.divergence))

    @property
    def is_irrotational(self) -> bool:
        """Whether the vorticity is zero everywhere: a velocity potential
        then exists"""
        return self._kept("irrotational", lambda: self._is_zero(self.vorticity))

    def _is_zero(self, value) -> bool:
        return self._algebra.is_zero(_unknowns._magnitude(value))

    @property
    def psi(self) -> Quantity:
        """The stream function ψ: constant along each streamline, and its
        difference between two streamlines is the volume flow rate between
        them, for a unit of depth. Found from the velocity by integrating
        it, up to a constant

        :raises ValueError: for a flow whose divergence isn't zero, which
            has none
        """
        if self._psi is None:
            if not self.is_incompressible:
                raise ValueError("this flow has no stream function: its divergence, "
                                 f"{_said(self.divergence)}, isn't zero")
            self._psi = self._potential_of(stream=True)
        return self._psi

    @property
    def phi(self) -> Quantity:
        """The velocity potential φ, whose gradient is the velocity.
        Found from the velocity by integrating it, up to a constant

        :raises ValueError: for a flow with vorticity, which has none
        """
        if self._phi is None:
            if not self.is_irrotational:
                raise ValueError(f"this flow has no velocity potential: its vorticity, {_said(self.vorticity)}, "
                                 "isn't zero")
            self._phi = self._potential_of(stream=False)
        return self._phi

    def _integration_parts(self, stream):
        """What ψ (or φ) is integrated from: ``(first, over, second)``, the
        places of the coordinate each of two integrals is over, and what
        is integrated in the first"""
        a, b = self._V[0], self._V[1]
        r = self.variables[0]
        if self.kind == "cartesian":
            # ψ: u = ∂ψ/∂y, v = -∂ψ/∂x.  φ: u = ∂φ/∂x, v = ∂φ/∂y
            return (a, 1, lambda part: -b - self._d(part, 0), 0) if stream else (
                a, 0, lambda part: b - self._d(part, 1), 1)
        # ψ: V_r = (1/r) ∂ψ/∂θ, V_θ = -∂ψ/∂r.  φ: V_r = ∂φ/∂r, V_θ = (1/r) ∂φ/∂θ
        return (r*a, 1, lambda part: -b - self._d(part, 0), 0) if stream else (
            a, 0, lambda part: r*b - self._d(part, 1), 1)

    def _integral(self, value, place, what):
        """The antiderivative of field `value` over the coordinate at
        `place`, the other held; over an angle in degrees, of its radians"""
        variable, symbol = self.variables[place], self._symbols[place]
        units = variable.units
        angle = self.kind == "polar" and place == 1
        per = Quantity(1.0, units).to("rad").magnitude if angle else 1.0
        found = _mapped(value, lambda part: per*self._algebra.integrate(part, symbol, what),
                        value.units if angle else value.units*units)
        return found

    def _potential_of(self, stream):
        name = "the stream function" if stream else "the velocity potential"
        first, over, rest, then = self._integration_parts(stream)
        part = self._integral(first, over, name)
        slope = self._tidy(rest(part))
        left = getattr(_unknowns._magnitude(slope), "free_symbols", set()) & {self._symbols[over]}
        if left:
            raise ValueError(f"{name} couldn't be found: what is left after the first integral still depends on "
                             f"{self._symbols[over]}")
        if self._is_zero(slope):
            return self._tidy(part)
        if not hasattr(_unknowns._magnitude(slope), "free_symbols"):
            slope = Quantity(_unknowns._magnitude(slope) + 0*self._symbols[then], slope.units)
        return self._tidy(part + self._integral(slope, then, name))

    @property
    def acceleration(self) -> Any:
        """The acceleration of a fluid particle, the material derivative
        of the velocity: its change with time where the particle is, and
        its change as the particle moves to where the velocity differs"""
        return self._kept("acceleration", self._acceleration)

    def _acceleration(self):
        a, b = self._V[0], self._V[1]
        along = [a*self._d(c, 0) + (b*self._d(c, 1) if self.kind == "cartesian" else b/self.variables[0]*self._d(c, 1))
                 for c in (a, b)]
        if self.kind == "polar":
            r = self.variables[0]
            along = [along[0] - b**2/r, along[1] + a*b/r]
        if self.time is not None:
            along = [_calculus.derivative(c, self.time) + part for c, part in zip((a, b), along)]
        return _fields._vector([self._tidy(part) for part in along])

    @property
    def strain_rate(self) -> Any:
        """The rate of strain, a symmetric matrix: on its diagonal the
        rates at which a fluid element stretches along each coordinate,
        and off it half the rate at which the angle between its sides
        closes"""
        return self._kept("strain", self._strain_rate)

    def _strain_rate(self):
        a, b = self._V[0], self._V[1]
        if self.kind == "cartesian":
            along, across, shear = self._d(a, 0), self._d(b, 1), (self._d(a, 1) + self._d(b, 0))/2
        else:
            r = self.variables[0]
            along, across = self._d(a, 0), self._d(b, 1)/r + a/r
            shear = (self._d(a, 1)/r + self._d(b, 0) - b/r)/2
        along, across, shear = (self._tidy(part) for part in (along, across, shear))
        return _matrix.matrix([[along, shear], [shear, across]])

    @property
    def shear_strain_rate(self) -> Quantity:
        """The rate of shearing strain: how fast the right angle between
        two lines of the fluid along the coordinates closes, twice the
        off-diagonal rate of strain"""
        return 2*self.strain_rate[0, 1]

    # ---------------------------------------------------------- at a point

    def _point(self, point, what="a point"):
        """The values of the two coordinates in `point`, by name"""
        names = [str(symbol) for symbol in self._symbols]
        if self.time is not None:
            names.append(str(_calculus._variable_parts(self.time)[0]))
        wrong = [name for name in point if name not in names]
        if wrong:
            raise TypeError(f"{what} is given by {' and '.join(names[:2])}; not {', '.join(wrong)}")
        missing = [name for name in names[:2] if name not in point]
        if missing:
            raise TypeError(f"{what} needs a value of {' and '.join(missing)}")
        return {name: _tools.with_units(value, _calculus._variable_parts(self._variable(name))[1], f"{what}'s {name}")
                for name, value in point.items()}

    def _instant(self, t):
        """The time `t` of a flow that changes with it, as a quantity"""
        if t is None or self.time is None:
            return t
        return _tools.with_units(t, _calculus._variable_parts(self.time)[1], "the time t")

    def _variable(self, name):
        for variable, symbol in zip(self.variables, self._symbols):
            if str(symbol) == name:
                return variable
        return self.time

    def _at(self, value, point):
        """Field `value` at `point`, name -> value of a coordinate"""
        if _matrix.shape(value):
            return _fields._vector([self._at(value[index], point) for index, _ in _matrix.elements(value)]) if len(
                _matrix.shape(value)) == 1 else value
        if any(np.shape(getattr(at, "magnitude", at)) for at in point.values()):
            return _calculus._at_arrays(value, {name: (self._variable(name), at) for name, at in point.items()})
        for name, at in point.items():
            value = _calculus._at_one(value, name, self._variable(name), at)
        return value

    def at(self, value: Any = None, /, **point: Any) -> Any:
        """The flow at one point: its velocity, speed, vorticity and
        acceleration there, and its stream function and potential where
        it has them::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            there = flow.at(x=Quantity(2, "m"), y=Quantity(1, "m"))
            there.V, there.speed        # [6 -3] m/s and 6.7082 m/s
            print(there)                # every value there, each with its name

        With a field of this flow first, it gives that field there. This
        is how a pressure or a pressure coefficient is read at a point,
        whatever the names ``x`` and ``y`` hold in the notebook::

            flow = kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.source(Quantity(4, "m^2/s"))
            C_p = flow.pressure_coefficient(Quantity(10, "m/s"))
            flow.at(C_p, x=Quantity(0, "m"), y=Quantity(1, "m"))      # -0.0040528

        :param value: a field of this flow's coordinates, such as what
            :meth:`pressure` or :meth:`pressure_coefficient` gives;
            without one, every value of the flow
        :param **point: a value of each coordinate, by the variable's
            name: ``flow.at(x=Quantity(2, "m"), y=Quantity(1, "m"))``
        :returns: the values, each a quantity: ``.V``, ``.speed``,
            ``.vorticity``, ``.acceleration``, ``.psi``, ``.phi``; or
            `value` at the point
        """
        if value is not None:
            return self._at(value, self._point(point))
        return Point(self, self._point(point))

    # ------------------------------------------------------------ numbers

    def _numeric(self, value, t=None):
        """A function of arrays of the two coordinates' numbers (in the
        variables' units) that gives `value`'s numbers, in its units"""
        import sympy

        magnitude = sympy.sympify(_unknowns._magnitude(value))
        if self.time is not None:
            symbol, units = _calculus._variable_parts(self.time)
            if symbol in magnitude.free_symbols:
                if t is None:
                    raise TypeError(f"this flow changes with time: give the time, {symbol}=")
                magnitude = magnitude.subs(symbol, _number(t, units))
        function = sympy.lambdify(self._symbols, magnitude, ["scipy", "numpy"])

        def evaluate(a, b):
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            with np.errstate(all="ignore"):
                return np.broadcast_to(np.asarray(function(a, b), dtype=float), np.broadcast(a, b).shape)

        return evaluate

    def _cartesian_velocity(self, t=None):
        """``f(x, y) -> (u, v)`` in numbers, whatever the field's
        coordinates, with x and y in the length variable's units"""
        first, second = self._numeric(self._V[0], t), self._numeric(self._V[1], t)
        if self.kind == "cartesian":
            return lambda x, y: (first(x, y), second(x, y))
        per = Quantity(1.0, "rad").to(self.variables[1].units).magnitude

        def velocity(x, y):
            r, angle = np.hypot(x, y), np.arctan2(y, x)
            along, around = first(r, angle*per), second(r, angle*per)
            return along*np.cos(angle) - around*np.sin(angle), along*np.sin(angle) + around*np.cos(angle)

        return velocity

    def _numbers_in_plane(self, value, t=None):
        """``f(x, y) -> value``'s numbers, with x and y Cartesian whatever
        the field's coordinates"""
        function = self._numeric(value, t)
        if self.kind == "cartesian":
            return function
        per = Quantity(1.0, "rad").to(self.variables[1].units).magnitude
        return lambda x, y: function(np.hypot(x, y), np.arctan2(y, x)*per)

    @property
    def _length_units(self):
        return self.variables[0].units

    @property
    def _velocity_units(self):
        return self._V.units

    def _xy(self, point):
        """`point`'s two numbers as Cartesian x and y, in the length units"""
        first, second = (_number(point[str(symbol)], variable.units)
                         for symbol, variable in zip(self._symbols, self.variables))
        if self.kind == "cartesian":
            return first, second
        angle = Quantity(second, self.variables[1].units).to("rad").magnitude
        return first*math.cos(angle), first*math.sin(angle)

    def _xy_of(self, at):
        """A potential flow's position, two quantities, as Cartesian
        numbers in the length units"""
        return tuple(_number(value, self._length_units) for value in at)

    def _named(self, x, y):
        """Cartesian numbers `x` and `y` as a point by the coordinates' names"""
        if self.kind == "cartesian":
            values = (x, y)
        else:
            values = (math.hypot(x, y), Quantity(math.atan2(y, x), "rad").to(self.variables[1].units).magnitude)
        return {str(symbol): Quantity(value, variable.units)
                for symbol, variable, value in zip(self._symbols, self.variables, values)}

    def _changes_at(self, value, x, y, t=None):
        """How `value` changes with each cause of its uncertainty, at the
        Cartesian numbers `x` and `y` (arrays or numbers): cause -> numbers"""
        import sympy

        changes = _symbolic.changes_of(value) if _uncertainty.tracking() else None
        found = {}
        for cause, change in (changes or {}).items():
            holder = Quantity(sympy.sympify(change), value.units)
            numbers = self._numbers_in_plane(holder, t)(x, y)
            if np.any(numbers):
                found[cause] = numbers
        return found

    # --------------------------------------------------- stagnation points

    def stagnation_points(self, within: dict | None = None, t: Any = None) -> list[dict[str, Quantity]]:
        """Where the velocity is zero

        They're found in symbols where sympy can solve the two
        equations. Otherwise, and always with `within`, they're searched
        for with Newton's method from a grid of starting points in the
        window.

        A uniform stream and a source's flow cancel at one point, ahead
        of the source::

            flow = kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.source(Quantity(4, "m^2/s"))
            flow.stagnation_points()            # one point: x = -0.063662 m, y = 0 m
            flow.stagnation_points(within={"x": (-1, 1), "y": (-1, 1)})     # the same point, by searching a window

        :param within: the window to search, a range for each coordinate
            by its name: ``{"x": (-2, 2), "y": (-2, 2)}``, in the
            coordinates' units or as quantities
        :param t: the time, for a flow that changes with it
        :returns: the points, each a value for each coordinate by name;
            a value follows the uncertainty of what the flow was made
            from
        """
        t = self._instant(t)
        if within is None:
            points = self._stagnation_in_symbols(t)
            if points is None:
                raise ValueError("the stagnation points couldn't be found in symbols: give a window to search, "
                                 "within={'x': (low, high), 'y': (low, high)}")
        else:
            points = self._stagnation_in_window(within, t)
        return [self._with_moves(point, t) for point in points]

    def _stagnation_in_symbols(self, t):
        import sympy

        from ._showcalc import solver

        algebra = self._algebra
        sides = []
        for part in (self._V[0], self._V[1]):
            magnitude = sympy.sympify(_unknowns._magnitude(part))
            if self.time is not None and t is not None:
                symbol, units = _calculus._variable_parts(self.time)
                magnitude = magnitude.subs(symbol, _number(t, units))
            sides.append(sympy.numer(sympy.together(algebra.enter(magnitude))))
        unknowns = [algebra.real[symbol] for symbol in self._symbols]

        outcome = solver._timed(lambda: {"result": sympy.solve(sides, unknowns, dict=True)}, _TIME_LIMIT)
        if not outcome or "result" not in outcome:
            return None
        velocity = self._cartesian_velocity(t)
        found = []
        for solution in outcome["result"]:
            if set(solution) != set(unknowns):
                continue    # a line of them, not a point
            try:
                first, second = (complex(sympy.N(solution[unknown])) for unknown in unknowns)
            except (TypeError, ValueError):
                continue
            if abs(first.imag) > 1e-9*max(1.0, abs(first)) or abs(second.imag) > 1e-9*max(1.0, abs(second)):
                continue
            first, second = first.real, second.real
            if self.kind == "polar":
                if first <= 0:
                    continue
                angle = Quantity(second, self.variables[1].units).to("rad").magnitude
                point = (first*math.cos(angle), first*math.sin(angle))
            else:
                point = (first, second)
            with np.errstate(all="ignore"):
                if not np.all(np.isfinite(velocity(*point))):
                    continue    # where the velocity has no value: a source, a vortex
            if not any(math.hypot(point[0] - other[0], point[1] - other[1]) < 1e-9*(1 + math.hypot(*point))
                       for other in found):
                found.append(point)
        return sorted(found)

    def _window(self, within):
        """A window as Cartesian ``((x_low, x_high), (y_low, y_high))`` in
        the length units; a polar one, of r and θ, as the square around it"""
        names = [str(symbol) for symbol in self._symbols]
        if self.kind == "polar" and set(within) == {"x", "y"}:
            names = ["x", "y"]
        elif set(within) != set(names):
            raise TypeError(f"a window gives a range of {names[0]} and of {names[1]}: "
                            f"{{'{names[0]}': (low, high), '{names[1]}': (low, high)}}")
        ranges = []
        for name in names:
            low, high = within[name]
            units = self._length_units if name in ("x", "y") else self._variable(name).units
            low, high = _number(low, units), _number(high, units)
            if not low < high:
                raise ValueError(f"the range of {name} goes from its low end to its high one: ({low}, {high})")
            ranges.append((low, high))
        if names == ["x", "y"]:
            return tuple(ranges)
        reach = ranges[0][1]
        return ((-reach, reach), (-reach, reach))

    def _stagnation_in_window(self, within, t):
        from scipy import optimize

        from .references import _sources

        (x_low, x_high), (y_low, y_high) = self._window(within)
        velocity = self._cartesian_velocity(t)
        scale = max(x_high - x_low, y_high - y_low)

        def residual(point):
            u, v = velocity(point[0], point[1])
            return [float(u), float(v)]

        found = []
        for x in np.linspace(x_low, x_high, 13)[1:-1]:
            for y in np.linspace(y_low, y_high, 13)[1:-1]:
                with np.errstate(all="ignore"):
                    start = residual((x, y))
                    if not np.all(np.isfinite(start)):
                        continue
                    try:
                        solution = optimize.root(residual, (x, y), method="hybr", tol=1e-13)
                    except Exception:
                        continue
                px, py = solution.x
                if not solution.success or not (x_low <= px <= x_high and y_low <= py <= y_high):
                    continue
                speed = math.hypot(*residual((px, py)))
                nearby = math.hypot(*residual((px + 1e-3*scale, py + 0.7e-3*scale)))
                if not np.isfinite(speed) or speed > 1e-8*max(nearby, 1e-300):
                    continue
                # a point on an axis is found a rounding error off it
                px, py = (0.0 if abs(p) < 1e-12*scale else float(p) for p in (px, py))
                if not any(math.hypot(px - ox, py - oy) < 1e-6*scale for ox, oy in found):
                    found.append((px, py))
        _sources.record_software("SciPy", "solving equations")
        return sorted(found)

    def _jacobian(self, x, y, t=None):
        """The velocity's gradient at Cartesian (x, y), by central
        differences: [[∂u/∂x, ∂u/∂y], [∂v/∂x, ∂v/∂y]]"""
        velocity = self._cartesian_velocity(t)
        step = 1e-6*max(1.0, abs(x), abs(y))
        east, west = velocity(x + step, y), velocity(x - step, y)
        north, south = velocity(x, y + step), velocity(x, y - step)
        return np.array([[(east[0] - west[0])/(2*step), (north[0] - south[0])/(2*step)],
                         [(east[1] - west[1])/(2*step), (north[1] - south[1])/(2*step)]], dtype=float)

    def _with_moves(self, point, t=None):
        """A stagnation point, Cartesian numbers, as quantities by the
        coordinates' names, with how far each cause of the flow's
        uncertainty moves it: where V + δV is zero, J δp = -δV"""
        x, y = point
        named = self._named(x, y)
        if not _uncertainty.tracking():
            return named
        gradient = self._jacobian(x, y, t)
        if abs(np.linalg.det(gradient)) < 1e-14*max(np.abs(gradient).max(), 1e-300)**2:
            return named
        moves = [{}, {}]
        velocity_changes = [self._changes_at(self._cartesian(part), x, y, t) for part in (0, 1)]
        for cause in dict.fromkeys([*velocity_changes[0], *velocity_changes[1]]):
            change = np.array([float(velocity_changes[0].get(cause, 0.0)), float(velocity_changes[1].get(cause, 0.0))])
            dx, dy = -np.linalg.solve(gradient, change)
            if self.kind == "polar":
                r = math.hypot(x, y)
                per = Quantity(1.0, "rad").to(self.variables[1].units).magnitude
                dx, dy = (x*dx + y*dy)/r, (x*dy - y*dx)/r**2*per
            moves[0][cause], moves[1][cause] = float(dx), float(dy)
        for (name, value), move in zip(named.items(), moves):
            _uncertainty.attach(value, _symbolic.as_spread(move))
        return named

    def _cartesian(self, part):
        """The velocity's Cartesian component `part` (0 or 1) as a field
        of this field's coordinates"""
        if self.kind == "cartesian":
            return self._V[part]
        angle = self.variables[1].to("rad") if hasattr(self.variables[1], "to") else self.variables[1]
        cosine, sine = np.cos(angle), np.sin(angle)
        return self._V[0]*cosine - self._V[1]*sine if part == 0 else self._V[0]*sine + self._V[1]*cosine

    # ---------------------------------------------------------- streamlines

    def streamline(self, t: Any = None, **point: Any) -> Streamline:
        """The streamline through a point: the curve that has the
        velocity's direction everywhere, at one instant::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            line = flow.streamline(x=Quantity(2, "m"), y=Quantity(1, "m"))
            line.psi                    # 6 m²/s
            line.equation               # one branch, 2/x in meters: the curve y = 2/x

        :param t: the time, for a flow that changes with it
        :param **point: a value of each coordinate, by the variable's name
        :returns: the streamline: ``.psi`` is the stream function's value
            on it, ``.equation`` the curve where it can be solved for, and
            ``.points(x=(low, high), y=(low, high))`` follows it through a
            window
        """
        return Streamline(self, self._point(point, "a streamline's point"), t)

    def pathline(self, t: tuple, **point: Any) -> Pathline:
        """The path of the fluid particle that is at a point at one time,
        followed to another

        The particle's position is followed through the changing velocity
        with a Runge-Kutta method.

        In a stream whose cross velocity swings back and forth, the
        particle that starts at the origin::

            x, y, t = kj.Variable("m", name="x"), kj.Variable("m", name="y"), kj.Variable("s", name="t")
            V = kj.vector([Quantity(1, "m/s"), Quantity(1, "m/s")*sin(Quantity(2, "1/s")*t)])
            flow = kj.flow.Field(V, kj.Cartesian(x, y), time=t)
            path = flow.pathline((Quantity(0, "s"), Quantity(2, "s")), x=Quantity(0, "m"), y=Quantity(0, "m"))
            path.x, path.y              # its points, two arrays, to plot
            path.x[-1], path.y[-1]      # where it is at 2 s: 2 m and 0.82682 m

        :param t: when the particle is at the point and how long it is
            followed: ``(t_0, t_1)``, two quantities
        :param **point: where it is at t_0, a value of each coordinate
        :returns: the path: ``.x``, ``.y`` and ``.t`` are its points
        """
        return Pathline(self, self._point(point, "a pathline's point"), t)

    def streakline(self, t: tuple, n: int = 60, **point: Any) -> Pathline:
        """The line, at one instant, of the fluid that passed through a
        point earlier: what dye let out at the point shows

        Each of `n` particles let out at even times between ``t_0`` and
        ``t_1`` is followed to ``t_1`` with a Runge-Kutta method.

        Dye let out at the origin of a stream whose cross velocity swings
        back and forth, as it lies 2 s after it starts::

            x, y, t = kj.Variable("m", name="x"), kj.Variable("m", name="y"), kj.Variable("s", name="t")
            V = kj.vector([Quantity(1, "m/s"), Quantity(1, "m/s")*sin(Quantity(2, "1/s")*t)])
            flow = kj.flow.Field(V, kj.Cartesian(x, y), time=t)
            streak = flow.streakline((Quantity(0, "s"), Quantity(2, "s")), x=Quantity(0, "m"), y=Quantity(0, "m"))
            streak.x, streak.y              # its 60 points, two arrays, to plot
            streak.x[-1], streak.y[-1]      # the oldest dye, let out at 0 s: at 2 m and 0.82682 m

        :param t: from when the fluid is let out, and when the line is
            seen: ``(t_0, t_1)``, two quantities
        :param n: how many particles make the line
        :param **point: where they are let out, a value of each coordinate
        :returns: the line: ``.x`` and ``.y`` are its points, the newest
            first, and ``.t`` when each was let out
        """
        return Pathline(self, self._point(point, "a streakline's point"), t, streak=n)

    def flow_rate(self, start: dict, end: dict) -> Quantity:
        """The volume flow rate between two points, for a unit of depth:
        the difference of the stream function, positive for a flow that
        crosses from left to right of the line from `start` to `end`::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            on_wall = {"x": Quantity(2, "m"), "y": Quantity(0, "m")}
            above = {"x": Quantity(2, "m"), "y": Quantity(1, "m")}
            flow.flow_rate(on_wall, above)      # 6 m²/s, toward +x

        :param start: the first point, a value of each coordinate by name
        :param end: the second point
        :returns: ψ at `end` less ψ at `start`
        """
        self._formulas += _used("fluids.stream_function_flow_rate")
        psi = self.psi
        return self._at(psi, self._point(dict(end))) - self._at(psi, self._point(dict(start)))

    def circulation(self, center: dict | None = None, radius: Any = None, *,
                    points: Sequence[dict] | None = None) -> Quantity:
        """The circulation Γ around a closed curve, the integral of the
        velocity along it, counterclockwise: the vorticity inside it,
        added up

        Give a circle, or the corners of a polygon in counterclockwise
        order. The integral is worked out numerically along the curve.

        Fluid that turns as a solid body has the same vorticity
        everywhere, here 6 1/s::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            omega = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([-omega*y, omega*x]), kj.Cartesian(x, y))
            flow.circulation(radius=Quantity(1, "m"))       # 18.85 m²/s: 6 1/s times the circle's area
            square = [{"x": Quantity(a, "m"), "y": Quantity(b, "m")} for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]]
            flow.circulation(points=square)                 # 6 m²/s: 6 1/s times 1 m²

        :param center: the circle's center, a value of each coordinate
            (default: the origin)
        :param radius: the circle's radius
        :param points: in place of a circle, the corners of a polygon
        :returns: the circulation
        """
        self._formulas += _used("fluids.circulation")
        s = _calculus.Variable("", name="s")
        if points is not None:
            corners = [self._xy(self._point(dict(corner), "a corner")) for corner in points]
            if len(corners) < 3:
                raise ValueError("a polygon has three corners or more")
            total = None
            for (x_0, y_0), (x_1, y_1) in zip(corners, corners[1:] + corners[:1]):
                side = self._along(lambda t, a=x_0, b=x_1: a + (b - a)*t, lambda t, a=y_0, b=y_1: a + (b - a)*t, s,
                                   (x_1 - x_0, y_1 - y_0))
                part = _quietly(lambda side=side: _calculus.Integral(side, (s, Quantity(0.0, ""), Quantity(1.0, ""))))
                total = part if total is None else total + part
            return total
        if radius is None:
            raise TypeError("give the circle's radius, or the corners of a polygon as points=[...]")
        x_c, y_c = self._xy(self._point(dict(center), "the circle's center")) if center else (0.0, 0.0)
        R = _number(_tools.with_units(radius, self._length_units, "the circle's radius"), self._length_units)
        if not R > 0:
            raise ValueError("the circle's radius must be positive")
        import sympy

        around = self._along(lambda t: x_c + R*sympy.cos(t), lambda t: y_c + R*sympy.sin(t), s,
                             (lambda t: -R*sympy.sin(t), lambda t: R*sympy.cos(t)))
        return _quietly(lambda: _calculus.Integral(around, (s, Quantity(0.0, ""), Quantity(2*math.pi, ""))))

    def _on_curve(self, value, x_of, y_of, s):
        """Field `value` along the curve x = x_of(s), y = y_of(s), numbers
        in the length units: an expression of the variable `s`"""
        import sympy

        parameter = _unknowns._magnitude(s)
        x, y = sympy.sympify(x_of(parameter)), sympy.sympify(y_of(parameter))
        if self.kind == "cartesian":
            places = dict(zip(self._symbols, (x, y)))
        else:
            per = Quantity(1.0, "rad").to(self.variables[1].units).magnitude
            places = dict(zip(self._symbols, (sympy.sqrt(x**2 + y**2), sympy.atan2(y, x)*per)))
        return _mapped(value, lambda part: part.subs(places, simultaneous=True))

    def _along(self, x_of, y_of, s, tangent):
        """V·ds/ds along a curve: the velocity's part along the curve
        times the curve's length for a unit of `s`"""
        parameter = _unknowns._magnitude(s)
        dx, dy = (part(parameter) if callable(part) else part for part in tangent)
        u, v = (self._on_curve(self._cartesian(part), x_of, y_of, s) for part in (0, 1))
        length = Quantity(1.0, self._length_units)
        return (u*dx + v*dy)*length

    # ------------------------------------------------------------- pressure

    def pressure(self, rho: Any, p_ref: Any = None, *, V_ref: Any = None, at: dict | None = None) -> Quantity:
        """The pressure field of a steady flow without friction, of
        constant density and with no gravity in its plane

        Where the flow has no vorticity, Bernoulli's equation holds
        between any two of its points, ``p + ρV²/2`` being the same
        everywhere. With vorticity it holds only along each streamline,
        and the pressure is found from Euler's equation instead, by
        integrating ``∇p = -ρa``, if a pressure exists that balances the
        acceleration.

        The pressure around a stagnation point in water, above the
        pressure at that point::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            p_gage = flow.pressure(Quantity(1000, "kg/m^3"), at={"x": Quantity(0, "m"), "y": Quantity(0, "m")})
            p_gage                                                  # -4500.0*x**2 - 4500.0*y**2 Pa
            flow.at(p_gage, x=Quantity(2, "m"), y=Quantity(1, "m"))   # -22500 Pa

        :param rho: the fluid's density
        :param p_ref: the pressure at the reference (default: zero, for a
            gage pressure above the reference's)
        :param V_ref: the speed where the pressure is `p_ref`, such as the
            free stream's, for a flow with no vorticity
        :param at: in place of `V_ref`, the point where the pressure is
            `p_ref`: a value of each coordinate by name
        :returns: the pressure, a field
        :raises ValueError: if no pressure field balances the acceleration
        """
        rho = _tools.with_units(rho, "kg/m^3", "the density")
        p_ref = Quantity(0.0, "Pa") if p_ref is None else _tools.with_units(p_ref, "Pa", "the reference pressure")
        if self.time is not None:
            raise ValueError("pressure() is for a steady flow, and this one changes with time")
        if (V_ref is None) == (at is None):
            raise TypeError("give the reference: the speed where the pressure is p_ref, V_ref=, or the point, at={...}")
        if self.is_irrotational:
            self._formulas += _used("fluids.bernoulli")
            if at is not None:
                point = self._point(dict(at), "the reference point")
                square = self._at(self._V[0], point)**2 + self._at(self._V[1], point)**2
            else:
                square = _tools.with_units(V_ref, "m/s", "the reference speed")**2
            return (p_ref + rho*(square - (self._V[0]**2 + self._V[1]**2))/2).to(p_ref.units)
        if at is None:
            raise ValueError("this flow has vorticity, so Bernoulli's equation holds only along a streamline: give "
                             "the point where the pressure is p_ref, at={...}")
        self._formulas += _used("fluids.euler_equation")
        a = self.acceleration
        wanted = [-rho*a[0], -rho*a[1]]          # ∂p/∂x and ∂p/∂y, or ∂p/∂r and (1/r) ∂p/∂θ
        if self.kind == "polar":
            wanted[1] = wanted[1]*self.variables[0]
        part = self._integral(wanted[0], 0, "the pressure")
        slope = self._tidy(wanted[1] - self._d(part, 1))
        if getattr(_unknowns._magnitude(slope), "free_symbols", set()) & {self._symbols[0]}:
            raise ValueError("no pressure field balances this flow's acceleration: the fluid would need a force "
                             "besides pressure (friction, or a body force) to move this way")
        pressure = part if self._is_zero(slope) else part + self._integral(
            slope if hasattr(_unknowns._magnitude(slope), "free_symbols") else
            Quantity(_unknowns._magnitude(slope) + 0*self._symbols[1], slope.units), 1, "the pressure")
        point = self._point(dict(at), "the reference point")
        return self._tidy((pressure - self._at(pressure, point) + p_ref).to(p_ref.units))

    def pressure_coefficient(self, V_ref: Any) -> Quantity:
        """The pressure coefficient of a flow with no vorticity, the
        pressure above the free stream's over the free stream's dynamic
        pressure: ``1 - (V/V_ref)²``

        Around a cylinder of radius 2 m, a stream and a doublet::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            xy = kj.Cartesian(x, y)
            U, R = Quantity(10, "m/s"), Quantity(2, "m")
            flow = kj.flow.uniform(U, coordinates=xy) + kj.flow.doublet(U*R**2, coordinates=xy)
            C_p = flow.pressure_coefficient(U)
            flow.at(C_p, x=Quantity(-2, "m"), y=Quantity(0, "m"))     # 1 at the front, where the flow stops
            flow.at(C_p, x=Quantity(0, "m"), y=Quantity(2, "m"))      # -3 on top, where the speed is twice the stream's

        :param V_ref: the free stream's speed
        :returns: the pressure coefficient, a field
        """
        if not self.is_irrotational:
            raise ValueError("1 - (V/V_ref)**2 is the pressure coefficient where Bernoulli's equation holds between "
                             "any two points: this flow has vorticity")
        self._formulas += _used("fluids.pressure_coefficient", "fluids.bernoulli")
        V_ref = _tools.with_units(V_ref, "m/s", "the free stream's speed")
        return (1 - (self._V[0]**2 + self._V[1]**2)/V_ref**2).to("")

    def force(self, rho: Any, radius: Any, center: dict | None = None) -> Any:
        """The force the flow puts on whatever is inside a circle, for a
        unit of depth: on a body, or on the sources and vortices that
        stand for one

        It is the momentum balance of the fluid inside the circle: the
        pressure on the circle and the momentum carried through it,
        integrated numerically around it. The flow is steady, without
        friction and without vorticity, so the pressure is Bernoulli's.

        A vortex in a stream of air is pushed across the stream, and not
        along it::

            flow = kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.vortex(Quantity(-25, "m^2/s"))
            flow.force(Quantity(1.2, "kg/m^3"), radius=Quantity(1, "m"))
            # [-5.5806e-15 300] N/m: no drag, to rounding, and a lift of 300 N/m

        :param rho: the fluid's density
        :param radius: the circle's radius: any circle that holds the body
            and nothing else gives the same force
        :param center: the circle's center, a value of each coordinate
            (default: the origin)
        :returns: the force for a unit of depth, a vector (F_x, F_y)
        """
        import sympy

        if not self.is_irrotational:
            raise ValueError("force() takes a flow with no vorticity, whose pressure Bernoulli's equation gives")
        self._formulas += _used("fluids.bernoulli", "fluids.control_volume_force")
        rho = _tools.with_units(rho, "kg/m^3", "the density")
        x_c, y_c = self._xy(self._point(dict(center), "the circle's center")) if center else (0.0, 0.0)
        R = _number(_tools.with_units(radius, self._length_units, "the circle's radius"), self._length_units)
        s = _calculus.Variable("", name="s")
        parameter = _unknowns._magnitude(s)
        u, v = (self._on_curve(self._cartesian(part), lambda t: x_c + R*sympy.cos(t), lambda t: y_c + R*sympy.sin(t), s)
                for part in (0, 1))
        n_x, n_y = sympy.cos(parameter), sympy.sin(parameter)
        length = Quantity(R, self._length_units)
        pressure = -rho*(u**2 + v**2)/2                # above a constant, which pushes evenly all around
        through = u*n_x + v*n_y
        ends = (s, Quantity(0.0, ""), Quantity(2*math.pi, ""))
        parts = [_quietly(lambda c=c, n=n: _calculus.Integral((-pressure*n - rho*c*through)*length, ends))
                 for c, n in ((u, n_x), (v, n_y))]
        # a component that is zero by symmetry is the integral's rounding beside the pressure's own size
        size = sympy.lambdify(parameter, _unknowns._magnitude(
            (Quantity(_tools.number(rho, "kg/m^3"), "kg/m^3")*(u**2 + v**2)*length).to("N/m")), "numpy")
        with np.errstate(all="ignore"):
            sizes = np.abs(np.asarray(size(np.linspace(0.0, 2*math.pi, 33)), dtype=float))
        scale = float(np.nanmax(sizes)) if np.isfinite(sizes).any() else 0.0
        return _fields._vector([_without_noise(part.to("N/m"), scale, 1e-9) for part in parts])

    # ------------------------------------------------------- other systems

    def polar(self, r: Any = None, theta: Any = None) -> Field:
        """The same flow in polar coordinates about the origin: its
        components along r and θ, as functions of r and θ::

            flow = kj.flow.source(Quantity(4, "m^2/s"))
            around = flow.polar()
            around.V_r, around.V_theta      # 0.636619772367582/r m/s and 0 m/s: straight out, at m/(2 pi r)

        :param r: the variable for r (default: one named r, in the
            lengths' units)
        :param theta: the variable for θ (default: one named theta, in
            radians)
        :returns: the field in ``kj.Cylindrical(r, theta)``
        """
        import sympy

        if self.kind == "polar":
            return self
        r = _calculus.Variable(str(self._length_units), name="r") if r is None else r
        theta = _calculus.Variable("rad", name="theta") if theta is None else theta
        coordinates = _fields.Cylindrical(r, theta)
        R, angle = (_calculus._variable_parts(variable)[0] for variable in (r, theta))
        in_radians = angle*Quantity(1.0, theta.units).to("rad").magnitude
        x, y = self._symbols
        scale = Quantity(1.0, r.units).to(self._length_units).magnitude
        algebra = _Algebra((R, angle), positive=(R,))

        def moved(part):
            part = part.replace(lambda piece: isinstance(piece, sympy.atan2) and piece.args == (y, x),
                                lambda piece: in_radians)
            part = part.subs({x: scale*R*sympy.cos(in_radians), y: scale*R*sympy.sin(in_radians)}, simultaneous=True)
            return algebra.simplify(sympy.expand_log(part, force=True))

        cosine, sine = sympy.cos(in_radians), sympy.sin(in_radians)
        u, v = self._V[0], self._V[1]
        along = _mapped(u, lambda part: moved(part)*cosine) + _mapped(v, lambda part: moved(part)*sine)
        around = _mapped(v, lambda part: moved(part)*cosine) - _mapped(u, lambda part: moved(part)*sine)
        tidy = lambda part: _mapped(part, algebra.simplify)   # noqa: E731
        field = Field._made(coordinates, _fields._vector([tidy(along), tidy(around)]),
                            psi=None if self._psi is None else _mapped(self._psi, moved),
                            phi=None if self._phi is None else _mapped(self._phi, moved),
                            elements=self._elements, time=self.time)
        field._W = self._W
        return field

    def cartesian(self, x: Any = None, y: Any = None) -> Field:
        """The same flow in Cartesian coordinates: its components along x
        and y, as functions of x and y::

            r, theta = kj.Variable("m", name="r"), kj.Variable("rad", name="theta")
            omega = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([Quantity(0, "m/s"), omega*r]), kj.Cylindrical(r, theta))
            flow.cartesian().V          # [-3*y 3*x] m/s: fluid that turns as a solid body

        :param x: the variable for x (default: one named x, in the
            lengths' units)
        :param y: the variable for y (default: one named y)
        :returns: the field in ``kj.Cartesian(x, y)``
        """
        import sympy

        if self.kind == "cartesian":
            return self
        units = str(self._length_units)
        defaults = _default_coordinates(units).variables
        x, y = defaults[0] if x is None else x, defaults[1] if y is None else y
        coordinates = _fields.Cartesian(x, y)
        X, Y = (_calculus._variable_parts(variable)[0] for variable in (x, y))
        R, angle = self._symbols
        per = Quantity(1.0, "rad").to(self.variables[1].units).magnitude
        scale = Quantity(1.0, x.units).to(self._length_units).magnitude
        algebra = _Algebra((X, Y))
        length = sympy.sqrt(X**2 + Y**2)
        radius = scale*length
        cosine, sine = X/length, Y/length
        in_radians = angle if per == 1 else angle/per

        def moved(part):
            # the angle's cosine and sine are x/r and y/r; an angle left by itself is the point's own
            part = sympy.expand_trig(part).subs({sympy.cos(in_radians): cosine, sympy.sin(in_radians): sine})
            part = part.subs({angle: sympy.atan2(Y, X)*per, R: radius}, simultaneous=True)
            return algebra.simplify(part)

        along, around = self._V[0], self._V[1]
        u = _mapped(along, lambda part: moved(part)*cosine) - _mapped(around, lambda part: moved(part)*sine)
        v = _mapped(along, lambda part: moved(part)*sine) + _mapped(around, lambda part: moved(part)*cosine)
        tidy = lambda part: _mapped(part, algebra.simplify)   # noqa: E731
        field = Field._made(coordinates, _fields._vector([tidy(u), tidy(v)]),
                            psi=None if self._psi is None else _mapped(self._psi, moved),
                            phi=None if self._phi is None else _mapped(self._phi, moved),
                            elements=self._elements, time=self.time)
        field._W = self._W
        return field

    # ----------------------------------------------------------- arithmetic

    def _same(self, other):
        if not isinstance(other, Field):
            return NotImplemented
        if self.kind != other.kind or self._symbols != other._symbols:
            raise TypeError("two flows add when they're functions of the same coordinates: these are of "
                            f"{self.coordinates!r} and {other.coordinates!r}")
        return other

    def __add__(self, other):
        other = self._same(other)
        if other is NotImplemented:
            return other
        both = lambda a, b: None if a is None or b is None else a + b   # noqa: E731
        with _uncertainty.untracked():
            W = both(self._W, other._W)
        # (component by component: a stream's constant velocity then keeps its uncertainty beside a source's)
        V = _fields._vector([self._V[0] + other._V[0], self._V[1] + other._V[1]])
        return Field._made(self.coordinates, V, psi=both(self._psi, other._psi),
                           phi=both(self._phi, other._phi), W=W,
                           elements=[*self._elements, *other._elements],
                           time=self.time if self.time is not None else other.time)

    def __sub__(self, other):
        other = self._same(other)
        return other if other is NotImplemented else self + (-1.0)*other

    def __mul__(self, factor):
        if isinstance(factor, Field) or _matrix.shape(factor):
            return NotImplemented
        if hasattr(factor, "units") and not factor.dimensionless:
            raise TypeError("a flow is multiplied by a number without units: its strength has the units")
        factor = factor.to("") if hasattr(factor, "units") else factor
        scaled = lambda a: None if a is None else factor*a   # noqa: E731
        with _uncertainty.untracked():
            W = scaled(self._W)
        return Field._made(self.coordinates, factor*self._V, psi=scaled(self._psi), phi=scaled(self._phi),
                           W=W, elements=[element.scaled(factor) for element in self._elements],
                           time=self.time)

    __rmul__ = __mul__

    def __neg__(self):
        return self*(-1.0)

    # -------------------------------------------------------------- showing

    @property
    def W(self) -> Quantity:
        """The complex potential W(z) = φ + iψ of a flow made of the
        potential flows, a function of the complex position z = x + iy

        :raises AttributeError: for any other field
        """
        if self._W is None:
            raise AttributeError("a complex potential is kept for a sum of the potential flows of kj.flow "
                                 "(uniform, source, vortex, doublet, corner)")
        return self._W

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the results
        asked for so far rest on, each with its source"""
        names = ["fluids.stream_function" if self.kind == "cartesian" else "fluids.stream_function_polar"]
        for element in self._elements:
            names += element.formulas
        found = {formula.qualified_id: formula for formula in [*_used(*dict.fromkeys(names)), *self._formulas]}
        return list(found.values())

    def plot(self, x: tuple | None = None, y: tuple | None = None, **options: Any) -> Any:
        """Draw the flow in a window: its streamlines, its stagnation
        points and the streamlines through them, and any of the velocity
        vectors and filled contours of a field::

            flow = kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.source(Quantity(4, "m^2/s"))
            flow.plot(x=(-0.4, 0.8), y=(-0.4, 0.4))     # the streamlines, and the half body they divide off
            flow.plot(x=(-0.4, 0.8), y=(-0.4, 0.4), streamlines=11, vectors=True, color="speed")

        :param x: the window's range of x, ``(low, high)``, in the
            lengths' units or as quantities
        :param y: the window's range of y
        :param **options: what to draw. ``streamlines=`` is how many
            streamlines, with the same flow between each two (21; 0 for
            none). ``vectors=True`` adds velocity vectors on a grid, or
            give how many across the window. ``color=`` is a field to
            show as filled contours: ``"speed"``, ``"vorticity"``,
            ``"psi"``, ``"phi"``, or a field of the flow's coordinates
            such as ``flow.pressure(rho, V_ref=U)``, with
            ``color_label=`` as the color bar's label for a field of
            your own. ``through=`` is a point, or a list of points, to
            draw the streamline through. ``body=False`` leaves what the
            dividing streamlines enclose unshaded, and
            ``stagnation=False`` leaves out the stagnation points and
            the streamlines through them. ``t=`` is the time, for a
            flow that changes with it, and ``ax=`` the Matplotlib axes
            to draw on.
        :returns: the Matplotlib axes
        """
        from ._flow_plot import plot

        return plot(self, x, y, **options)

    def steps(self, what: str = "all") -> Steps:
        """How the field's results are reached, as the lines of a
        ``%%kilojoule`` cell that find them by hand

        In a ``%%kilojoule`` cell, a line that ends in the field shows
        them all, with the stages that line shows.

        For the stream function of the flow toward a wall at a
        stagnation point::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            print(flow.steps("psi").source)     # the lines, to copy into a %%kilojoule cell
            flow.steps("psi")                   # as a cell's last line: those lines, worked out and shown

        :param what: ``"psi"`` (the stream function), ``"vorticity"``,
            ``"phi"`` (the velocity potential), ``"acceleration"`` or
            ``"strain"``; ``"all"`` for each in turn
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._flow_steps import field_steps

        return field_steps(self, what)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _describe(self):
        return f"{len(self._elements)} potential flows" if self._elements else "a velocity field"

    def __repr__(self):
        names = ", ".join(str(symbol) for symbol in self._symbols)
        return f"Field({self._describe()} of {names})"


class Point:
    """A flow at one point: what :meth:`Field.at` gives::

        flow = kj.flow.uniform(Quantity(10, "m/s")) + kj.flow.source(Quantity(4, "m^2/s"))
        there = flow.at(x=Quantity(0, "m"), y=Quantity(1, "m"))
        there.V                     # [10 0.63662] m/s
        there.speed, there.psi      # 10.02 m/s and 11 m²/s
        print(there)                # every value there, each with its name

    :param field: the flow
    :param point: a value of each coordinate, by the variable's name
    :ivar V: the velocity, a vector
    :ivar speed: its magnitude
    :ivar vorticity: the vorticity
    :ivar acceleration: the acceleration, a vector
    :ivar psi: the stream function, ``None`` for a flow that has none
    :ivar phi: the velocity potential, ``None`` for a flow that has none
    """

    def __init__(self, field: Field, point: dict) -> None:
        self.field, self.point = field, point
        self.V = field._at(field.V, point)
        self.speed = (self.V[0]**2 + self.V[1]**2)**0.5
        self.vorticity = field._at(field.vorticity, point)
        self.acceleration = field._at(field.acceleration, point)
        self.psi = field._at(field.psi, point) if field._psi is not None or field.is_incompressible else None
        self.phi = field._at(field.phi, point) if field._phi is not None or field.is_irrotational else None

    def _rows(self):
        names = ("u", "v") if self.field.kind == "cartesian" else ("V_r", "V_theta")
        rows = [(name, self.V[k]) for k, name in enumerate(names)]
        rows += [("speed", self.speed), ("vorticity", self.vorticity)]
        rows += [(f"a_{name[-1] if self.field.kind == 'cartesian' else name[2:]}", self.acceleration[k])
                 for k, name in enumerate(("x", "y") if self.field.kind == "cartesian" else names)]
        rows += [(name, value) for name, value in (("psi", self.psi), ("phi", self.phi)) if value is not None]
        return rows

    def __repr__(self):
        where = ", ".join(f"{name} = {_said(value)}" for name, value in self.point.items())
        return "\n".join([f"at {where}:"] + [f"  {name} = {_tools.shown(value)}" for name, value in self._rows()])


# ------------------------------------------------------------- streamlines


def _followed(velocity, start, window, direction, closes=True, limit=4000.0, avoid=()):
    """The streamline of `velocity` (``f(x, y) -> (u, v)``) from `start`,
    followed by arc length in `direction` (1 or -1) until it leaves
    `window`, slows to a stop, comes back to where it began, or reaches
    one of the points `avoid`, where a source or a vortex is"""
    from scipy import integrate

    (x_low, x_high), (y_low, y_high) = window
    size = max(x_high - x_low, y_high - y_low)
    u_0, v_0 = velocity(*start)
    reference = float(np.hypot(u_0, v_0))
    if not np.isfinite(reference) or reference == 0:
        return np.array([start[0]]), np.array([start[1]])

    def slope(_, point):
        u, v = velocity(point[0], point[1])
        speed = float(np.hypot(u, v))
        if not np.isfinite(speed) or speed == 0:
            return [0.0, 0.0]
        return [direction*float(u)/speed, direction*float(v)/speed]

    def outside(_, point):
        return min(point[0] - x_low, x_high - point[0], point[1] - y_low, y_high - point[1])

    def stopped(_, point):
        u, v = velocity(point[0], point[1])
        speed = float(np.hypot(u, v))
        return (speed if np.isfinite(speed) else 0.0) - 1e-7*reference

    def back(s, point):
        return math.hypot(point[0] - start[0], point[1] - start[1]) - 1e-3*size if s > 0.02*size else 1.0

    def arrived(_, point):
        return min((math.hypot(point[0] - x, point[1] - y) for x, y in avoid), default=1.0) - 4e-3*size

    outside.terminal = stopped.terminal = back.terminal = arrived.terminal = True
    outside.direction = stopped.direction = back.direction = arrived.direction = -1
    events = [outside, stopped, back] if closes else [outside, stopped]
    if avoid:
        events.append(arrived)
    solution = integrate.solve_ivp(slope, (0.0, limit*size/100), start, method="RK45", rtol=_RTOL, atol=_ATOL*size,
                                   max_step=size/150, events=events)
    x, y = solution.y
    if closes and len(solution.t_events) > 2 and solution.t_events[2].size:
        x, y = np.append(x, start[0]), np.append(y, start[1])
    return x, y


class Streamline:
    """The streamline through a point: what :meth:`Field.streamline` gives::

        x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
        a = Quantity(3, "1/s")
        flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
        line = flow.streamline(x=Quantity(2, "m"), y=Quantity(1, "m"))
        line.psi                    # 6 m²/s
        line.equation               # one branch, 2/x in meters: the curve y = 2/x
        xs, ys = line.points(x=(0, 4), y=(0, 4))    # its points in a window, to plot

    :param field: the flow
    :param point: a value of each coordinate, by the variable's name
    :param t: the time, for a flow that changes with it
    :ivar psi: the stream function's value on it, ``None`` for a flow
        that has no stream function
    """

    def __init__(self, field: Field, point: dict, t: Any = None) -> None:
        self.field, self.point, self.t = field, point, field._instant(t)
        self._start = field._xy(point)
        try:
            self.psi = field._at(field.psi, {**point, **self._time()})
        except ValueError:
            self.psi = None

    def _time(self):
        if self.field.time is None or self.t is None:
            return {}
        return {str(_calculus._variable_parts(self.field.time)[0]): self.t}

    def __repr__(self):
        where = ", ".join(f"{name} = {_said(value)}" for name, value in self.point.items())
        return f"<streamline through {where}>"

    @property
    def equation(self) -> list[Quantity]:
        """The streamline as one coordinate in terms of the other, y(x)
        or r(θ): the stream function set to its value at the point and
        solved for it. Every branch sympy finds is given, and an empty
        list where it finds none"""
        import sympy

        from ._showcalc import solver

        field = self.field
        if self.psi is None:
            return []
        place = 1 if field.kind == "cartesian" else 0
        algebra = field._algebra
        psi = sympy.sympify(_unknowns._magnitude(field.psi))
        if field.time is not None and self.t is not None:
            symbol, units = _calculus._variable_parts(field.time)
            psi = psi.subs(symbol, _number(self.t, units))
        level = _number(self.psi, field.psi.units)
        residual = algebra.enter(psi) - _exact(level)
        unknown = algebra.real[field._symbols[place]]
        outcome = solver._timed(lambda: {"result": sympy.solve(residual, unknown)}, _TIME_LIMIT)
        if not outcome or "result" not in outcome:
            return []
        found = []
        for branch in outcome["result"]:
            if branch.has(sympy.I) or branch.has(sympy.Piecewise):
                continue
            found.append(_unknowns._with_units(algebra.simplify(algebra.leave(branch)), field.variables[place].units))
        return found

    def points(self, x: tuple, y: tuple) -> tuple[Quantity, Quantity]:
        """The streamline's points in a window, in the direction of the
        flow

        The curve is followed from the point, both ways, with a
        Runge-Kutta method of order 5(4) that keeps its error under a
        relative tolerance of 1e-8, until it leaves the window, reaches
        a stagnation point or closes on itself. With a stream function
        whose values have an uncertainty, each point carries how far the
        streamline moves across the flow.

        In the flow toward a wall at a stagnation point, the streamline
        through one point::

            x, y = kj.Variable("m", name="x"), kj.Variable("m", name="y")
            a = Quantity(3, "1/s")
            flow = kj.flow.Field(kj.vector([a*x, -a*y]), kj.Cartesian(x, y))
            line = flow.streamline(x=Quantity(2, "m"), y=Quantity(1, "m"))
            xs, ys = line.points(x=(0, 4), y=(0, 4))
            xs[0], ys[0]                # where it comes into the window: 0.5 m and 4 m
            xs[-1], ys[-1]              # where it leaves: 4 m and 0.5 m

        :param x: the window's range of x, ``(low, high)``
        :param y: the window's range of y
        :returns: the x and y of its points, two arrays
        """
        from .references import _sources

        field = self.field
        window = field._window({"x": x, "y": y})
        velocity = field._cartesian_velocity(self.t)
        ahead = _followed(velocity, self._start, window, 1)
        closed = len(ahead[0]) > 2 and (ahead[0][-1], ahead[1][-1]) == self._start
        if closed:
            xs, ys = ahead
        else:
            behind = _followed(velocity, self._start, window, -1)
            xs = np.concatenate([behind[0][:0:-1], ahead[0]])
            ys = np.concatenate([behind[1][:0:-1], ahead[1]])
        _sources.record_software("SciPy", "solving differential equations")
        return _with_band(field, xs, ys, self._start, self.t)


def _with_band(field, xs, ys, anchor, t=None):
    """Points of a streamline as quantities, each with how far the
    streamline moves across the flow with each cause of the velocity's
    uncertainty, the point `anchor` held

    A change δV of the velocity changes the flow that passes between the
    anchor and a point of the line by the integral of δu dy - δv dx along
    it, and the line moves across the flow by that over the speed, to
    keep the same flow on each side. Where the flow is nearly at rest,
    by a stagnation point, that estimate has no meaning, and the band
    keeps the width it has where the flow moves again.
    """
    xs, ys = np.array(xs, dtype=float), np.array(ys, dtype=float)
    X, Y = Quantity(xs, field._length_units), Quantity(ys.copy(), field._length_units)
    if not _uncertainty.tracking() or len(xs) < 3:
        return X, Y
    try:
        if not field.is_incompressible:
            return X, Y
    except ValueError:
        return X, Y
    changes = [field._changes_at(field._cartesian(part), xs, ys, t) for part in (0, 1)]
    if not changes[0] and not changes[1]:
        return X, Y
    u, v = field._cartesian_velocity(t)(xs, ys)
    square = u**2 + v**2
    held = int(np.argmin(np.hypot(xs - anchor[0], ys - anchor[1])))
    moving = np.isfinite(square) & (square > 0.04*np.nanmedian(square))
    if np.count_nonzero(moving) < 2:
        return X, Y
    places = np.arange(len(xs))
    nothing = np.zeros(len(xs))
    moves_x, moves_y = {}, {}
    for cause in dict.fromkeys([*changes[0], *changes[1]]):
        du, dv = changes[0].get(cause, nothing), changes[1].get(cause, nothing)
        du, dv = np.where(np.isfinite(du), du, 0.0), np.where(np.isfinite(dv), dv, 0.0)
        between = (du[:-1] + du[1:])/2*np.diff(ys) - (dv[:-1] + dv[1:])/2*np.diff(xs)
        flow = np.concatenate([[0.0], np.cumsum(between)])
        flow -= flow[held]
        with np.errstate(all="ignore"):
            across = -flow/square
        across = np.interp(places, places[moving], across[moving])
        moves_x[cause], moves_y[cause] = -v*across, u*across
    _uncertainty.attach(X, _symbolic.as_spread(moves_x))
    _uncertainty.attach(Y, _symbolic.as_spread(moves_y))
    return X, Y


class Pathline:
    """The path of a fluid particle, or a streakline: what
    :meth:`Field.pathline` and :meth:`Field.streakline` give::

        x, y, t = kj.Variable("m", name="x"), kj.Variable("m", name="y"), kj.Variable("s", name="t")
        V = kj.vector([Quantity(1, "m/s"), Quantity(1, "m/s")*sin(Quantity(2, "1/s")*t)])
        flow = kj.flow.Field(V, kj.Cartesian(x, y), time=t)
        path = flow.pathline((Quantity(0, "s"), Quantity(2, "s")), x=Quantity(0, "m"), y=Quantity(0, "m"))
        path.x, path.y, path.t      # 241 points of the path, and the time at each
        path.x[-1], path.y[-1]      # where the particle is at 2 s: 2 m and 0.82682 m

    :param field: the flow
    :param point: where the particle starts, or where the dye is let out
    :param t: when it starts and when it ends, ``(t_0, t_1)``
    :param streak: for a streakline, how many particles make it
    :ivar x: the x of its points, an array
    :ivar y: the y of its points
    :ivar t: the time at each point of a path; for a streakline, when the
        fluid at each point was let out
    """

    def __init__(self, field: Field, point: dict, t: tuple, streak: int | None = None) -> None:
        from scipy import integrate

        from .references import _sources

        if field.time is None:
            units = "s"
        else:
            units = _calculus._variable_parts(field.time)[1]
        if not isinstance(t, tuple) or len(t) != 2:
            raise TypeError("t=(t_0, t_1) gives when it starts and when it ends")
        t_0, t_1 = (_number(_tools.with_units(value, units, what), units)
                    for value, what in zip(t, ("the start time t_0", "the end time t_1")))
        if not t_1 > t_0:
            raise ValueError("the end time must be after the start")
        start = field._xy(point)
        size = max(1.0, math.hypot(*start))
        per_time = (Quantity(1.0, field._velocity_units)*Quantity(1.0, units)).to(field._length_units).magnitude

        def slope(time, position):
            u, v = field._cartesian_velocity(time)(position[0], position[1])
            return [float(u)*per_time, float(v)*per_time]

        def followed(since, until, dense):
            return integrate.solve_ivp(slope, (since, until), start, method="RK45", rtol=_RTOL, atol=_ATOL*size,
                                       t_eval=dense)

        if streak is None:
            times = np.linspace(t_0, t_1, 241)
            solution = followed(t_0, t_1, times)
            xs, ys = solution.y
            times = solution.t
        else:
            times = np.linspace(t_1, t_0, int(streak))
            ends = [start if released == t_1 else followed(released, t_1, None).y[:, -1] for released in times]
            xs, ys = np.array(ends).T
        _sources.record_software("SciPy", "solving differential equations")
        self.field, self.point = field, point
        self.streak = streak is not None
        self.x, self.y = Quantity(np.array(xs), field._length_units), Quantity(np.array(ys), field._length_units)
        self.t = Quantity(np.array(times), units)

    def __repr__(self):
        return f"<{'streakline' if self.streak else 'pathline'} of {len(self.x.magnitude)} points>"


# --------------------------------------------------------- potential flows


class _Element:
    """One potential flow of a sum: what it is, where, and its strength,
    for the plot's marks and the steps' names"""

    def __init__(self, kind, strength, at, formulas, angle=None, power=None, reference=None):
        self.kind, self.strength, self.at, self.formulas = kind, strength, at, list(formulas)
        self.angle, self.power, self.reference = angle, power, reference
        self.psi = self.phi = None

    def scaled(self, factor):
        found = _Element(self.kind, self.strength*factor, self.at, self.formulas, self.angle, self.power,
                         self.reference)
        found.psi, found.phi = self.psi*factor, self.phi*factor
        return found


def _place(at, coordinates, what):
    """The position `at` of a potential flow, ``(x_0, y_0)``, as two
    quantities; the origin if none is given"""
    units = coordinates.variables[0].units
    if at is None:
        return Quantity(0, units), Quantity(0, units)
    if isinstance(at, dict):
        names = [str(_calculus._variable_parts(variable)[0]) for variable in coordinates.variables]
        if set(at) != set(names):
            raise TypeError(f"{what}'s position is given by {names[0]} and {names[1]}")
        at = tuple(at[name] for name in names)
    if not isinstance(at, (tuple, list)) or len(at) != 2:
        raise TypeError(f"{what}'s position is at=(x_0, y_0)")
    return tuple(_tools.with_units(value, units, f"{what}'s position") for value in at)


def _setting(coordinates, what):
    """The Cartesian coordinates a potential flow is a function of, and
    its variables"""
    coordinates = _default_coordinates() if coordinates is None else coordinates
    kind, variables = _plane(coordinates, what)
    if kind != "cartesian":
        raise TypeError(f"{what} is made in Cartesian coordinates, kj.Cartesian(x, y); flow.polar() then gives "
                        "it in polar ones")
    return coordinates, variables


def _complex_position(coordinates):
    """The complex position z = x + iy of a point of `coordinates`"""
    x, y = coordinates.variables
    return x + 1j*y


def _field(coordinates, phi, psi, W, element):
    """A potential flow from its potential and stream function"""
    V = _fields.grad(phi, coordinates)
    V = _fields._vector([_mapped(V[0], _simple), _mapped(V[1], _simple)])
    element.psi, element.phi = psi, phi
    return Field._made(coordinates, V, psi=psi, phi=phi, W=W, elements=[element])


def _simple(expression):
    """An elementary flow's velocity over one denominator, as it's
    written by hand"""
    import sympy

    forms = [expression, sympy.together(expression), sympy.factor_terms(sympy.together(expression))]
    return min(forms, key=sympy.count_ops)


def _logarithm(square, coordinates):
    """ln of a distance squared, over one unit of the coordinates squared:
    a potential is known up to a constant, so the unit is the reference"""
    one = Quantity(1, coordinates.variables[0].units)
    return np.log(square/one**2)


def uniform(U: Any, angle: Any = 0.0, coordinates: Any = None) -> Field:
    """A uniform stream: the same velocity everywhere::

        flow = kj.flow.uniform(Quantity(10, "m/s"), angle=Quantity(30, "deg"))
        flow.V                      # [8.6603 5] m/s
        flow.psi                    # -5.0*x + 8.66025403784439*y m²/s

    Its stream function is ``U (y cos α - x sin α)`` and its potential
    ``U (x cos α + y sin α)``.

    :param U: its speed
    :param angle: the angle α of its direction above the x axis, a
        quantity in degrees or radians (default: along x)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    coordinates, (x, y) = _setting(coordinates, "a uniform stream")
    U = _tools.with_units(U, "m/s", "the stream's speed")
    angle = _tools.with_units(angle, "rad", "the stream's angle")
    turned = _number(angle, "rad") != 0
    cosine, sine = (np.cos(angle), np.sin(angle)) if turned else (1.0, 0.0)
    psi = U*(y*cosine - x*sine) if turned else U*y
    phi = U*(x*cosine + y*sine) if turned else U*x
    with _uncertainty.untracked():
        W = U*(cosine - 1j*sine)*_complex_position(coordinates) if turned else U*_complex_position(coordinates)
    element = _Element("uniform", U, None, ["fluids.uniform_flow_stream_function", "fluids.uniform_flow_potential"],
                       angle=angle)
    return _field(coordinates, phi, psi, W, element)


def source(m: Any, at: Any = None, coordinates: Any = None) -> Field:
    """A line source: fluid leaves a point evenly in every direction of
    the plane, at the volume flow rate m for a unit of depth::

        flow = kj.flow.source(Quantity(4, "m^2/s"), at=(Quantity(1, "m"), Quantity(0, "m")))
        flow.at(x=Quantity(3, "m"), y=Quantity(0, "m")).V       # [0.31831 0] m/s, away from it: m/(2 pi r) at r = 2 m

    Its stream function is ``m θ/(2π)`` and its potential
    ``(m/2π) ln r``, with r and θ measured from the source, and θ
    between -π and π. A negative strength is a sink.

    :param m: its strength, the volume flow rate for a unit of depth
        (m²/s)
    :param at: where it is, ``(x_0, y_0)`` (default: the origin)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    coordinates, (x, y) = _setting(coordinates, "a source")
    m = _tools.with_units(m, "m^2/s", "a source's strength")
    x_0, y_0 = _place(at, coordinates, "a source")
    dx, dy = (x, y) if at is None else (x - x_0, y - y_0)
    psi = m/(2*math.pi)*np.arctan2(dy, dx)
    phi = m/(4*math.pi)*_logarithm(dx**2 + dy**2, coordinates)
    with _uncertainty.untracked():
        z = _complex_position(coordinates) if at is None else _complex_position(coordinates) - (x_0 + 1j*y_0)
        W = m/(2*math.pi)*np.log(z/Quantity(1, x.units))
    element = _Element("source", m, (x_0, y_0), ["fluids.source_stream_function", "fluids.source_potential",
                                                 "fluids.source_velocity"])
    return _field(coordinates, phi, psi, W, element)


def sink(m: Any, at: Any = None, coordinates: Any = None) -> Field:
    """A line sink: fluid arrives at a point evenly from every direction
    of the plane. A source of strength -m::

        flow = kj.flow.sink(Quantity(4, "m^2/s"))
        flow.at(x=Quantity(2, "m"), y=Quantity(0, "m")).V       # [-0.31831 0] m/s, toward the sink
        drain = flow + kj.flow.vortex(Quantity(10, "m^2/s"))    # with a vortex: the swirl over a drain

    :param m: its strength, the volume flow rate it takes for a unit of
        depth (m²/s)
    :param at: where it is, ``(x_0, y_0)`` (default: the origin)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    return source(-_tools.with_units(m, "m^2/s", "a sink's strength"), at, coordinates)


def vortex(Gamma: Any, at: Any = None, coordinates: Any = None) -> Field:
    """A free vortex: fluid circles a point at a speed that falls as
    1/r, with no vorticity anywhere but at the point::

        flow = kj.flow.vortex(Quantity(10, "m^2/s"))
        flow.at(x=Quantity(2, "m"), y=Quantity(0, "m")).V       # [0 0.79577] m/s, counterclockwise: Gamma/(2 pi r)
        flow.circulation(radius=Quantity(1, "m"))               # 10 m²/s, around any circle that holds it

    Its stream function is ``-(Γ/2π) ln r`` and its potential
    ``Γ θ/(2π)``, with r and θ measured from the vortex.

    :param Gamma: its circulation Γ, positive counterclockwise (m²/s)
    :param at: where it is, ``(x_0, y_0)`` (default: the origin)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    coordinates, (x, y) = _setting(coordinates, "a vortex")
    Gamma = _tools.with_units(Gamma, "m^2/s", "a vortex's circulation")
    x_0, y_0 = _place(at, coordinates, "a vortex")
    dx, dy = (x, y) if at is None else (x - x_0, y - y_0)
    psi = -Gamma/(4*math.pi)*_logarithm(dx**2 + dy**2, coordinates)
    phi = Gamma/(2*math.pi)*np.arctan2(dy, dx)
    with _uncertainty.untracked():
        z = _complex_position(coordinates) if at is None else _complex_position(coordinates) - (x_0 + 1j*y_0)
        W = -1j*Gamma/(2*math.pi)*np.log(z/Quantity(1, x.units))
    element = _Element("vortex", Gamma, (x_0, y_0), ["fluids.vortex_stream_function", "fluids.vortex_potential",
                                                     "fluids.vortex_velocity"])
    return _field(coordinates, phi, psi, W, element)


def doublet(K: Any, at: Any = None, angle: Any = 0.0, coordinates: Any = None) -> Field:
    """A doublet: a source and a sink of equal strength brought together,
    their strength growing as their distance shrinks::

        U, R = Quantity(10, "m/s"), Quantity(2, "m")
        flow = kj.flow.uniform(U) + kj.flow.doublet(U*R**2)     # the flow around a cylinder of radius 2 m
        flow.stagnation_points()                                # x = -2 m and x = 2 m, its front and its back
        flow.at(x=Quantity(0, "m"), y=Quantity(2, "m")).V       # [20 0] m/s on top: twice the stream's speed

    Its stream function is ``-K sin θ/r`` and its potential
    ``K cos θ/r``, with r and θ measured from the doublet and from its
    axis. With a uniform stream of speed U along its axis it is the flow
    around a cylinder of radius ``sqrt(K/U)``.

    :param K: its strength (m³/s)
    :param at: where it is, ``(x_0, y_0)`` (default: the origin)
    :param angle: the angle of its axis above the x axis, which is the
        direction of the stream it turns aside (default: along x)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    coordinates, (x, y) = _setting(coordinates, "a doublet")
    K = _tools.with_units(K, "m^3/s", "a doublet's strength")
    angle = _tools.with_units(angle, "rad", "the doublet's angle")
    x_0, y_0 = _place(at, coordinates, "a doublet")
    dx, dy = (x, y) if at is None else (x - x_0, y - y_0)
    if _number(angle, "rad") != 0:
        cosine, sine = np.cos(angle), np.sin(angle)
        dx, dy = dx*cosine + dy*sine, dy*cosine - dx*sine
        turn = cosine + 1j*sine
    else:
        turn = 1.0
    square = dx**2 + dy**2
    psi, phi = -K*dy/square, K*dx/square
    with _uncertainty.untracked():
        z = _complex_position(coordinates) if at is None else _complex_position(coordinates) - (x_0 + 1j*y_0)
        W = K*turn/z
    element = _Element("doublet", K, (x_0, y_0), ["fluids.doublet_stream_function", "fluids.doublet_potential"],
                       angle=angle)
    return _field(coordinates, phi, psi, W, element)


def corner(A: Any, n: float = 2, r_ref: Any = None, coordinates: Any = None) -> Field:
    """The flow in a corner: the potential flow between two walls that
    meet at the angle π/n, one of them along the x axis::

        flow = kj.flow.corner(Quantity(3, "m^2/s"), n=2)        # between walls at a right angle
        flow.psi                                                # 6*x*y m²/s
        flow.plot(x=(0, 2), y=(0, 2))

    Its stream function is ``A (r/r_ref)ⁿ sin nθ`` and its potential
    ``A (r/r_ref)ⁿ cos nθ``. With n = 2 it is the flow toward a wall at a
    stagnation point, ``ψ = 2 A x y/r_ref²``; with n below 1 it is the
    flow around the outside of a corner.

    :param A: its strength: the stream function's largest value at the
        reference distance (m²/s)
    :param n: π over the angle between the walls: 2 for a right angle,
        1 for a flat wall
    :param r_ref: the reference distance (default: one unit of the
        coordinates)
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    :returns: the flow, a field
    """
    import sympy

    coordinates, (x, y) = _setting(coordinates, "a corner flow")
    n = float(n)
    if not n >= 0.5:
        raise ValueError("n is π over the angle between the walls, which is at most 2π: n is 1/2 or more")
    A = _tools.with_units(A, "m^2/s", "a corner flow's strength")
    r_ref = Quantity(1, x.units) if r_ref is None else _tools.with_units(r_ref, str(x.units), "the reference distance")
    X, Y = (_calculus._variable_parts(variable)[0] for variable in (x, y))
    scale = _number(r_ref, x.units)
    if n == int(n):
        a, b = sympy.Dummy("a", real=True), sympy.Dummy("b", real=True)
        parts = sympy.expand((a + sympy.I*b)**int(n)).as_real_imag()
        real, imaginary = (part.subs({a: X, b: Y}) for part in parts)
    else:
        radius, angle = sympy.sqrt(X**2 + Y**2), sympy.atan2(Y, X)
        real, imaginary = radius**n*sympy.cos(n*angle), radius**n*sympy.sin(n*angle)
    shape = sympy.Integer(1)/sympy.nsimplify(scale)**sympy.nsimplify(n) if scale != 1 else 1
    psi, phi = A*Quantity(_decimal(imaginary*shape), ""), A*Quantity(_decimal(real*shape), "")
    with _uncertainty.untracked():
        z = _complex_position(coordinates)/r_ref
        W = A*z**(int(n) if n == int(n) else n)
    element = _Element("corner", A, None, ["fluids.corner_flow_stream_function", "fluids.corner_flow_potential"],
                       power=n, reference=r_ref)
    return _field(coordinates, phi, psi, W, element)


# ------------------------------------------------------------------- bodies


class _Body(Field):
    """A sum of potential flows that is the flow around a body: the field,
    with the body's dimensions"""

    def _take(self, flow):
        self.__dict__.update(flow.__dict__)

    def _noted(self, *names):
        """The library's formulas by these names, counted among the ones
        this flow's results rest on"""
        found = _used(*names)
        self._formulas += found
        return found

    def _rows(self):
        raise NotImplementedError

    def table(self) -> str:
        """The body's dimensions, as text to print::

            nose = kj.flow.HalfBody(U=Quantity(10, "m/s"), m=Quantity(4, "m^2/s"))
            print(nose.table())         # b = 0.063662 m, width far downstream = 0.4 m
            oval = kj.flow.Oval(U=Quantity(5, "m/s"), m=Quantity(8, "m^2/s"), a=Quantity(1, "m"))
            print(oval.table())         # length = 2.4571 m, width = 1.0912 m
            cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
            print(cylinder.table())     # radius = 2 m, doublet strength = 40 m³/s, circulation = -50 m²/s

        :returns: the text, a line for each dimension
        """
        return "\n".join([repr(self)] + [f"{name} = {_tools.shown(value)}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{_tools.shown(value)}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)


class HalfBody(_Body):
    """The flow around a half body: a uniform stream along x and a
    source at the origin::

        nose = kj.flow.HalfBody(U=Quantity(10, "m/s"), m=Quantity(4, "m^2/s"))
        nose.b, nose.width
        nose.plot(x=(-1, 3), y=(-1.5, 1.5))

    The streamline through the stagnation point, ahead of the source,
    divides the stream from the source's fluid and is the surface of a
    body that goes on downstream without end. It is every result of a
    :class:`Field` too.

    :param U: the stream's speed
    :param m: the source's strength, the volume flow rate from it for a
        unit of depth
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    """

    def __init__(self, U: Any, m: Any, coordinates: Any = None) -> None:
        self._take(uniform(U, coordinates=coordinates) + source(m, coordinates=coordinates))
        self.U, self.m = self._elements[0].strength, self._elements[1].strength
        if not _number(self.U, "m/s") > 0 or not _number(self.m, "m^2/s") > 0:
            raise ValueError("a half body takes a stream and a source, both of positive strength")

    @property
    def b(self) -> Quantity:
        """The distance from the source to the stagnation point, the
        body's nose"""
        formula, = self._noted("fluids.rankine_half_body_stagnation")
        return formula(m=self.m, U=self.U).to(self._length_units)

    @property
    def width(self) -> Quantity:
        """The body's full width far downstream: the source's flow
        moving at the stream's speed, 2π times :attr:`b`"""
        return (self.m/self.U).to(self._length_units)

    @property
    def stagnation_point(self) -> dict[str, Quantity]:
        """The stagnation point, a value of each coordinate by name"""
        names = [str(symbol) for symbol in self._symbols]
        return {names[0]: -self.b, names[1]: Quantity(0.0, self._length_units)}

    def surface(self, theta: Any) -> Quantity:
        """The distance from the source to the body's surface at an
        angle, measured from the downstream direction::

            nose = kj.flow.HalfBody(U=Quantity(10, "m/s"), m=Quantity(4, "m^2/s"))
            nose.surface(Quantity(90, "deg"))       # 0.1 m, straight above the source
            nose.surface(Quantity(45, "deg"))       # 0.21213 m

        At 180° it is the nose, the stagnation point a distance `b`
        ahead of the source. The body is the same below the centerline,
        so an angle below it gives what the angle above does.

        :param theta: the angle, a quantity in degrees or radians
        :returns: the distance
        :raises ValueError: for the downstream direction itself, along
            which the body has no end
        """
        theta = _tools.with_units(theta, "rad", "the angle")
        turn = Quantity(2*math.pi, "rad")
        theta = theta - round(_tools.number(theta, "rad")/(2*math.pi))*turn       # within half a turn of downstream
        if _tools.number(theta, "rad") < 0:
            theta = -theta
        at = _tools.number(theta, "rad")
        if at < 1e-12:
            raise ValueError("a half body has no end downstream: the downstream direction never meets its surface. "
                             "Far downstream its half width is m/(2 U), which .width doubles")
        if math.pi - at < 1e-12:
            return self.b.to(self._length_units)
        formula, = self._noted("fluids.rankine_half_body_surface")
        return formula(m=self.m, U=self.U, theta=theta).to(self._length_units)

    def steps(self, what: str = "body") -> Steps:
        """How the body's dimensions are reached, as the lines of a
        ``%%kilojoule`` cell that find them by hand::

            nose = kj.flow.HalfBody(U=Quantity(10, "m/s"), m=Quantity(4, "m^2/s"))
            print(nose.steps().source)      # the lines, to copy into a %%kilojoule cell
            nose.steps()                    # as a cell's last line: those lines, worked out and shown

        :param what: ``"body"``, or a result of the field, as
            :meth:`Field.steps` takes them
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._flow_steps import body_steps, field_steps

        return body_steps(self) if what == "body" else field_steps(self, what)

    def _rows(self):
        return [("stagnation point ahead of the source, b", self.b), ("width far downstream", self.width)]

    def __repr__(self):
        return f"HalfBody(U={_said(self.U)}, m={_said(self.m)})"


class Oval(_Body):
    """The flow around a Rankine oval: a uniform stream along x, a source
    at (-a, 0) and a sink of the same strength at (a, 0)::

        oval = kj.flow.Oval(U=Quantity(5, "m/s"), m=Quantity(8, "m^2/s"), a=Quantity(1, "m"))
        oval.length, oval.width

    All the source's fluid goes to the sink, and the streamline that
    encloses it is the surface of a closed body. It is every result of
    a :class:`Field` too.

    :param U: the stream's speed
    :param m: the strength of the source, and of the sink
    :param a: the distance of each from the origin
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    """

    def __init__(self, U: Any, m: Any, a: Any, coordinates: Any = None) -> None:
        coordinates = _default_coordinates() if coordinates is None else coordinates
        a = _tools.with_units(a, str(coordinates.variables[0].units), "the distance a")
        nothing = Quantity(0, a.units)
        self._take(uniform(U, coordinates=coordinates) + source(m, at=(-a, nothing), coordinates=coordinates)
                   + sink(m, at=(a, nothing), coordinates=coordinates))
        self.U, self.m, self.a = self._elements[0].strength, self._elements[1].strength, a
        if not _number(self.U, "m/s") > 0 or not _number(self.m, "m^2/s") > 0 or not _number(a) > 0:
            raise ValueError("an oval takes a stream, a strength and a distance that are all positive")

    @property
    def half_length(self) -> Quantity:
        """Half the oval's length: the distance from its center to each
        stagnation point"""
        formula, = self._noted("fluids.rankine_oval_half_length")
        return formula(a=self.a, m=self.m, U=self.U).to(self._length_units)

    @property
    def half_width(self) -> Quantity:
        """Half the oval's width at its middle, solved for from the
        stream function there"""
        formula, = self._noted("fluids.rankine_oval_half_width")
        return formula(a=self.a, m=self.m, U=self.U).to(self._length_units)

    @property
    def length(self) -> Quantity:
        """The oval's length, along the stream"""
        return 2*self.half_length

    @property
    def width(self) -> Quantity:
        """The oval's width, across the stream"""
        return 2*self.half_width

    def steps(self, what: str = "body") -> Steps:
        """How the oval's dimensions are reached, as the lines of a
        ``%%kilojoule`` cell that find them by hand::

            oval = kj.flow.Oval(U=Quantity(5, "m/s"), m=Quantity(8, "m^2/s"), a=Quantity(1, "m"))
            print(oval.steps().source)      # the lines, to copy into a %%kilojoule cell
            oval.steps()                    # as a cell's last line: those lines, worked out and shown

        :param what: ``"body"``, or a result of the field, as
            :meth:`Field.steps` takes them
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._flow_steps import body_steps, field_steps

        return body_steps(self) if what == "body" else field_steps(self, what)

    def _rows(self):
        return [("length", self.length), ("width", self.width)]

    def __repr__(self):
        return f"Oval(U={_said(self.U)}, m={_said(self.m)}, a={_said(self.a)})"


class Cylinder(_Body):
    """The potential flow around a circular cylinder at the origin, with
    a circulation around it or without: a uniform stream along x, a
    doublet and a vortex::

        cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
        cylinder.lift(rho), cylinder.stagnation_points()
        cylinder.surface_velocity(Quantity(90, "deg"))

    A real flow follows it over the front of a cylinder and separates
    from the back; it is the pattern lift is understood by. It is every
    result of a :class:`Field` too.

    :param U: the stream's speed
    :param R: the cylinder's radius
    :param Gamma: the circulation Γ around it, positive counterclockwise
        (default: none). A clockwise one, negative, lifts the cylinder
        toward +y
    :param coordinates: the coordinates it is a function of (default:
        ``kj.Cartesian(x, y)`` with x and y in meters)
    """

    def __init__(self, U: Any, R: Any, Gamma: Any = None, coordinates: Any = None) -> None:
        coordinates = _default_coordinates() if coordinates is None else coordinates
        U = _tools.with_units(U, "m/s", "the stream's speed")
        R = _tools.with_units(R, str(coordinates.variables[0].units), "the radius")
        if not _number(U, "m/s") > 0 or not _number(R) > 0:
            raise ValueError("a cylinder takes a stream's speed and a radius that are positive")
        flow = uniform(U, coordinates=coordinates) + doublet(U*R**2, coordinates=coordinates)
        self.Gamma = Quantity(0.0, "m^2/s") if Gamma is None else _tools.with_units(Gamma, "m^2/s", "the circulation")
        if Gamma is not None and _number(self.Gamma) != 0:
            flow = flow + vortex(self.Gamma, coordinates=coordinates)
            # the vortex's stream function is zero at one unit of length: on the cylinder instead, as the library's is
            shift = self.Gamma/(2*math.pi)*np.log((R/Quantity(1, R.units)).to(""))
            flow._psi = flow._psi + shift
        self._take(flow)
        self.U, self.R = U, R

    @property
    def K(self) -> Quantity:
        """The strength of the doublet that, with the stream, makes a
        cylinder of this radius"""
        self._noted("fluids.doublet_cylinder_radius")
        return (self.U*self.R**2).to("m^3/s")

    def surface_velocity(self, theta: Any) -> Quantity:
        """The velocity along the surface at an angle, positive
        counterclockwise::

            cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
            cylinder.surface_velocity(Quantity(90, "deg"))      # -23.979 m/s on top: clockwise, with the circulation
            cylinder.surface_velocity(Quantity(-90, "deg"))     # 16.021 m/s underneath, against it

        :param theta: the angle around the cylinder from the downstream
            direction, a quantity in degrees or radians
        :returns: the velocity
        """
        formula, = self._noted("fluids.cylinder_surface_velocity")
        found = formula(U=self.U, R=self.R, theta=_tools.with_units(theta, "rad", "the angle"), Gamma_c=self.Gamma)
        return _without_noise(found, _tools.number(self.U, str(found.units)))

    def surface_pressure_coefficient(self, theta: Any) -> Quantity:
        """The pressure coefficient on the surface at an angle, on the
        stream's dynamic pressure::

            cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
            cylinder.surface_pressure_coefficient(Quantity(90, "deg"))      # -4.7499 on top
            cylinder.surface_pressure_coefficient(Quantity(-90, "deg"))     # -1.5668 underneath: less suction there

        :param theta: the angle around the cylinder from the downstream
            direction, a quantity in degrees or radians
        :returns: the pressure coefficient
        """
        formula, = self._noted("fluids.cylinder_pressure_coefficient")
        found = formula(U=self.U, R=self.R, theta=_tools.with_units(theta, "rad", "the angle"), Gamma_c=self.Gamma)
        return _without_noise(found, 1.0)

    @property
    def stagnation_angle(self) -> Quantity:
        """The angle of one stagnation point on the surface, from the
        downstream direction; the other is at 180° less it

        :raises ValueError: for a circulation beyond 4πUR, with which the
            stagnation point has left the surface
        """
        formula, = self._noted("fluids.cylinder_stagnation_angle")
        limit = 4*math.pi*_number(self.U, "m/s")*_number(self.R, "m")
        if abs(_number(self.Gamma, "m^2/s")) > limit:
            raise ValueError(f"the circulation is beyond 4πUR = {limit:.5g} m²/s: the stagnation point has left the "
                             "cylinder's surface. stagnation_points(within={...}) finds it")
        return formula(U=self.U, R=self.R, Gamma_c=self.Gamma)

    def lift(self, rho: Any) -> Quantity:
        """The lift on the cylinder for a unit of its length, toward +y,
        by the Kutta-Joukowski theorem. A potential flow puts no drag on
        it::

            cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
            cylinder.lift(Quantity(1.2, "kg/m^3"))      # (600 ± 28) N/m in air

        :param rho: the fluid's density
        :returns: the lift for a unit of length
        """
        formula, = self._noted("fluids.kutta_joukowski_lift")
        return formula(rho=_tools.with_units(rho, "kg/m^3", "the density"), U=self.U, Gamma_c=self.Gamma).to("N/m")

    def steps(self, what: str = "body") -> Steps:
        """How the cylinder's flow is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            cylinder = kj.flow.Cylinder(U=Quantity(10, "m/s"), R=Quantity(2, "m"), Gamma=Quantity(-50, "m^2/s"))
            print(cylinder.steps().source)      # the lines, to copy into a %%kilojoule cell
            cylinder.steps()                    # as a cell's last line: those lines, worked out and shown

        :param what: ``"body"``, or a result of the field, as
            :meth:`Field.steps` takes them
        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._flow_steps import body_steps, field_steps

        return body_steps(self) if what == "body" else field_steps(self, what)

    def _rows(self):
        rows = [("radius", self.R), ("doublet strength", self.K)]
        if _number(self.Gamma) != 0:
            rows.append(("circulation", self.Gamma))
        return rows

    def __repr__(self):
        turning = f", Gamma={_said(self.Gamma)}" if _number(self.Gamma) != 0 else ""
        return f"Cylinder(U={_said(self.U)}, R={_said(self.R)}{turning})"


def __getattr__(name):
    """The panel method loads when it's first used"""
    if name in ("Panels", "naca4"):
        from . import _panels

        return getattr(_panels, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
