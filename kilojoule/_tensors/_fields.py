"""Vector calculus: the gradient, the
divergence, the curl and the Laplacian of a field, in Cartesian,
cylindrical or spherical coordinates::

    x, y = kj.Variable("m"), kj.Variable("m")
    xy = kj.Cartesian(x, y)
    T = T_0 + a*x**2 + b*x*y
    q = -k*kj.grad(T, xy)
    kj.div(q, xy)

A field is a quantity whose magnitude is an expression of the coordinates,
or an unknown function of them (``Unknown("K", of=(x, y))``). A vector
field is a vector (:func:`kilojoule._tensors._matrix.vector`) with a component for
each coordinate given. How they're shown on a ``%%kilojoule`` line is
:mod:`kilojoule._showcalc.nabla`'s.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from .._uncertainty import _symbolic
from . import _matrix

if TYPE_CHECKING:
    from ..units import Quantity


class Coordinates:
    """A coordinate system, with the independent variables of a problem

    `variables` are the ones given, in order, and `places` the places they
    take among the system's three (a Cylindrical(r, z=z) has no θ, and
    nothing depends on it).
    """

    #: the system's three coordinates, as named by a keyword
    roles = ()
    #: the roles that are angles
    angles = ()
    title = ""

    def __init__(self, *variables: Any, **named: Any) -> None:
        from .._showcalc import calculus

        name = type(self).__name__
        if len(variables) > len(self.roles):
            raise TypeError(f"kj.{name}(...) takes up to three variables: {', '.join(self.roles)}")
        given = dict(zip(self.roles, variables))
        for role, variable in named.items():
            if role not in self.roles:
                raise TypeError(f"kj.{name}(...) has no coordinate {role}: its coordinates are "
                                f"{', '.join(self.roles)}")
            if role in given:
                raise TypeError(f"kj.{name}(...): {role} is given twice")
            given[role] = variable
        if not given:
            raise TypeError(f"kj.{name}(...) takes its variables: {', '.join(self.roles)}")
        for role, variable in given.items():
            if not calculus.is_variable(variable):
                raise TypeError(f"kj.{name}(...): {role} is an independent variable, made with kj.Variable('m'); "
                                f"not {variable!r}")
            self._check(role, variable)
        found = [calculus._variable_parts(v)[0] for v in given.values()]
        if len(set(found)) < len(found):
            raise TypeError(f"kj.{name}(...) takes each variable once")
        self.given = {role: given[role] for role in self.roles if role in given}
        self._complete()

    def _check(self, role, variable):
        units = getattr(variable, "units", None)
        if role not in self.angles or units is None:
            return
        if not units.is_compatible_with("radian"):
            raise TypeError(f"kj.{type(self).__name__}(...): {role} is an angle, in 'rad' or 'deg'; not in {units:~P}. A field of r and z is "
                            "kj.Cylindrical(r, z=z)")

    def _complete(self):
        """Raise ``TypeError`` if a coordinate that's needed isn't given"""

    @property
    def variables(self) -> tuple:
        """The variables given, in order"""
        return tuple(self.given.values())

    @property
    def places(self) -> tuple:
        """The place of each variable given among the system's three"""
        return tuple(self.roles.index(role) for role in self.given)

    @property
    def symbols(self) -> tuple:
        """The symbols of the variables given"""
        from .._showcalc import calculus

        return tuple(calculus._variable_parts(v)[0] for v in self.variables)

    def __len__(self):
        return len(self.given)

    def __iter__(self):
        return iter(self.variables)

    def __getitem__(self, key):
        """``X[0]`` is the first variable, and ``X[j]``, ``j`` a
        ``kj.Index``, the coordinates in index notation"""
        from . import _index

        if not _index.has_index(key):
            return self.variables[key]
        if not isinstance(self, Cartesian):
            raise TypeError(f"index notation takes Cartesian coordinates: in {self.title} coordinates a derivative "
                            "of a component isn't a component of the derivative")
        name = (key[0] if isinstance(key, tuple) else key).name
        if isinstance(key, tuple) and len(key) > 1:
            raise IndexError("coordinates take one index, X[j]")
        return _index.Indexed(self._array(), (name,))

    def _array(self):
        items = np.empty(len(self), dtype=object)
        for k, variable in enumerate(self.variables):
            items[k] = variable
        return _matrix.collected(items)

    def scale(self, place: int) -> int:
        """The length per unit of the coordinate at `place` of the three:
        1, r, or r sin θ"""
        return 1

    def __repr__(self):
        return f"kj.{type(self).__name__}({', '.join(str(s) for s in self.symbols)})"


class Cartesian(Coordinates):
    """Cartesian coordinates: ``kj.Cartesian(x, y, z)``, or two or one of
    them for a field that depends on no other

    The heat flux in a plate, from its temperature::

        x, y = kj.Variable("m"), kj.Variable("m")
        xy = kj.Cartesian(x, y)
        T = Quantity(300, "K") + Quantity(50, "K/m^2")*x**2 + Quantity(20, "K/m^2")*x*y
        k = Quantity(15, "W/m/K")
        q = -k*kj.grad(T, xy)                               # a vector: the flux along x, and along y
        kj.at(q, x=Quantity(1, "m"), y=Quantity(2, "m"))    # [-2100 -300] W/m² at that point

    :param *variables: the independent variables, from ``kj.Variable()``,
        in the system's order
    :param **named: a variable by its coordinate's name, to leave out the
        ones before it
    """

    roles = ("x", "y", "z")
    title = "Cartesian"


class Cylindrical(Coordinates):
    """Cylindrical coordinates: ``kj.Cylindrical(r, theta, z)``

    For a field that depends on r alone, ``kj.Cylindrical(r)``; on r and
    z, ``kj.Cylindrical(r, z=z)``. The temperature in a rod that's heated
    evenly all through depends on r alone::

        r = kj.Variable("m")
        rod = kj.Cylindrical(r)
        T = Quantity(400, "K") - Quantity(20000, "K/m^2")*r**2
        kj.laplacian(T, rod)              # -80000 K/m², the same at every r

    :param *variables: the independent variables, from ``kj.Variable()``,
        in the system's order
    :param **named: a variable by its coordinate's name, to leave out the
        ones before it
    """

    roles = ("r", "theta", "z")
    angles = ("theta",)
    title = "cylindrical"

    def _complete(self):
        if "r" not in self.given:
            raise TypeError("kj.Cylindrical(...) needs its r")

    def scale(self, place: int) -> Quantity | float:
        return self.given["r"] if place == 1 else 1


class Spherical(Coordinates):
    """Spherical coordinates: ``kj.Spherical(r, theta, phi)``, with θ the
    angle from the z axis and φ the angle around it

    For a field that depends on r alone, ``kj.Spherical(r)``. The steady
    temperature in the wall of a hollow sphere, with no heating in it::

        r = kj.Variable("m")
        shell = kj.Spherical(r)
        T = Quantity(300, "K") + Quantity(20, "K*m")/r
        kj.laplacian(T, shell)            # 0 K/m²: this T satisfies the heat equation
        kj.grad(T, shell)                 # a vector of one component, -20/r² K/m

    :param *variables: the independent variables, from ``kj.Variable()``,
        in the system's order
    :param **named: a variable by its coordinate's name, to leave out the
        ones before it
    """

    roles = ("r", "theta", "phi")
    angles = ("theta", "phi")
    title = "spherical"

    def _complete(self):
        if "r" not in self.given:
            raise TypeError("kj.Spherical(...) needs its r")
        if "phi" in self.given and "theta" not in self.given:
            raise TypeError("kj.Spherical(...) with a phi needs its theta, the angle from the z axis")

    def scale(self, place: int) -> Quantity | float:
        if place == 0:
            return 1
        r = self.given["r"]
        if place == 1:
            return r
        return r*_sine(self.given["theta"])

    def sine(self) -> Quantity | float:
        """sin θ, or 1 with no θ"""
        return _sine(self.given["theta"]) if "theta" in self.given else 1


def _sine(angle):
    import sympy

    from ..units import Quantity

    magnitude = getattr(angle, "magnitude", angle)
    units = getattr(angle, "units", None)
    if units is not None and Quantity(1, units).to("rad").magnitude != 1:  # in degrees
        magnitude = magnitude*sympy.pi/180
    return Quantity(sympy.sin(magnitude), "")


# ---------------------------------------------------------------- derivatives


def _coordinates(coordinates, what) -> Coordinates:
    if isinstance(coordinates, Coordinates):
        return coordinates
    if coordinates is None:
        raise TypeError(f"kj.{what}(f, coordinates) takes the coordinates too, as in xy = kj.Cartesian(x, y) and "
                        f"kj.{what}(f, xy)")
    raise TypeError(f"kj.{what}(f, coordinates): the coordinates are kj.Cartesian(x, y, z), "
                    f"kj.Cylindrical(r, theta, z) or kj.Spherical(r, theta, phi); not {coordinates!r}")


def tidy(value: Quantity | float) -> Quantity | float:
    """A derivative's value with its expression simplified: a number if no
    variable is left in it. One with an unknown function in it stays as it
    is, for the solver."""
    import sympy

    from ..units import Quantity

    magnitude = getattr(value, "magnitude", value)
    if not isinstance(magnitude, sympy.Basic):
        return value
    if magnitude.is_number:
        found = float(magnitude)
    elif magnitude.has(sympy.core.function.AppliedUndef) or magnitude.has(sympy.Derivative):
        return value
    else:
        forms = [magnitude, sympy.expand(magnitude)]
        if magnitude.has(sympy.sin, sympy.cos, sympy.tan):
            forms.append(sympy.trigsimp(forms[-1]))
        elif forms[-1].has(sympy.Pow):
            forms.append(sympy.factor_terms(forms[-1]))
        found = min(forms, key=sympy.count_ops)
        if found.is_number:
            found = float(found)
    if not hasattr(value, "units"):
        return found
    return _symbolic.attach(Quantity(found, value.units), _symbolic.changes_of(value))


def _derivative(value, coordinates, place):
    """∂(value)/∂u, u the coordinate at `place` of the three; 0 if it
    isn't given, for nothing depends on it. By an angle, it's per radian,
    without the unit."""
    from .._showcalc import calculus
    from ..units import Quantity

    role = coordinates.roles[place]
    if role not in coordinates.given or _matrix._is_zero(value):
        return 0
    variable = coordinates.given[role]
    found = calculus.derivative(value, variable)
    units = getattr(variable, "units", None)
    if role in coordinates.angles and units is not None:
        per_radian = 1/Quantity(1, units).to("rad").magnitude
        found = found*Quantity(1 if per_radian == 1 else per_radian, units)
    return found


def _over(value, *lengths):
    for length in lengths:
        if not _matrix._is_zero(value) and not (isinstance(length, int) and length == 1):
            value = value/length
    return value


def _times(value, *lengths):
    for length in lengths:
        if not _matrix._is_zero(value) and not (isinstance(length, int) and length == 1):
            value = length*value
    return value


def _sum(terms):
    total = 0
    for term in terms:
        if not _matrix._is_zero(term):
            total = term if _matrix._is_zero(total) else _plus(total, term)
    return total


def _plus(a, b):
    """`a` + `b`, less the float noise of terms that cancel: 0.3*x -
    0.1*3*x is 0, not 5.6e-17*x"""
    import sympy

    from ..units import Quantity

    units = getattr(a, "units", None)
    if units is not None and hasattr(b, "units"):
        b = b.to(units)
    parts = [sympy.sympify(getattr(value, "magnitude", value)) for value in (a, b)]
    if any(part.has(sympy.core.function.AppliedUndef) or part.has(sympy.Derivative) for part in parts):
        return a + b
    first, second = (sympy.expand(part).as_coefficients_dict() for part in parts)
    total = sympy.S.Zero
    for term in dict.fromkeys((*first, *second)):
        x, y = first.get(term, 0), second.get(term, 0)
        found = x + y
        if getattr(found, "is_Float", False) and abs(found) <= 1e-12*max(abs(x), abs(y)):
            continue
        total += found*term
    if units is None:
        return total
    return _symbolic.attach(Quantity(total, units), _symbolic.plus([(1, _symbolic.changes_of(a)),
                                                                     (1, _symbolic.changes_of(b))]))


def _field(value, what):
    """`value`, a scalar field, as a quantity: a solved function's closed
    form"""
    from .._showcalc import calculus

    if isinstance(value, calculus.SolvedFunction):
        if not value.symbolic:
            raise TypeError(f"kj.{what}(...): {value.name} was solved numerically, so it has no expression: use "
                            f"kj.d({value.name})/kj.d({value.symbols[-1]})")
        return value.quantity()
    if isinstance(value, (list, tuple, str)) or value is None:
        raise TypeError(f"kj.{what}(...) takes a field, not {value!r}")
    return calculus.in_absolute(value)


def _components(value, coordinates, what) -> list:
    """The three components of vector field `value`, 0 for a coordinate
    that isn't given"""
    value = _field(value, what)
    size = _matrix.shape(value)
    if size == () and len(coordinates) == 1:
        return [value if place in coordinates.places else 0 for place in range(3)]  # its one component
    if len(size) != 1:
        kind = "a scalar" if size == () else "a matrix"
        raise TypeError(f"kj.{what}(...) takes a vector field, as in kj.vector([V_x, V_y]), and this is {kind}")
    if size[0] != len(coordinates):
        raise ValueError(f"kj.{what}(...): the vector has {size[0]} component{'s' if size[0] != 1 else ''} and "
                         f"{coordinates!r} {len(coordinates)} coordinate{'s' if len(coordinates) != 1 else ''}")
    found = [0, 0, 0]
    for k, place in enumerate(coordinates.places):
        found[place] = value[k]
    return found


def _vector(items):
    """A vector of `items`, a 0 among them in the others' units"""
    if all(_matrix._is_zero(item) for item in items):
        return _matrix.vector([0.0]*len(items))
    return _matrix.vector([tidy(item) for item in items])


# ---------------------------------------------------------------- operators


def grad(f: Any, coordinates: Coordinates | None = None) -> Any:
    """The gradient of a scalar field, ∇f: a vector with a component for
    each coordinate

    How fast the temperature in a plate changes along x and along y::

        x, y = kj.Variable("m"), kj.Variable("m")
        xy = kj.Cartesian(x, y)
        T = Quantity(300, "K") + Quantity(50, "K/m^2")*x**2 + Quantity(20, "K/m^2")*x*y
        dT = kj.grad(T, xy)                                 # the vector (100 x + 20 y, 20 x), in K/m
        kj.at(dT, x=Quantity(1, "m"), y=Quantity(2, "m"))   # [140 20] K/m at that point

    :param f: the field: an expression of the coordinates' variables
    :param coordinates: the coordinates the field is a function of:
        ``kj.Cartesian(x, y)``, ``kj.Cylindrical(...)`` or
        ``kj.Spherical(...)``
    :returns: the gradient, a vector
    :raises TypeError: without coordinates, or for a field that isn't a
        scalar
    """
    coordinates = _coordinates(coordinates, "grad")
    f = _field(f, "grad")
    if _matrix.shape(f) != ():
        raise TypeError("kj.grad(...) takes a scalar field. Write a vector's gradient in index notation, "
                        "kj.d(V[i])/kj.d(X[j]), which says which index is the derivative's")
    items = [_over(_derivative(f, coordinates, place), coordinates.scale(place)) for place in coordinates.places]
    zero = _zero(f, coordinates)
    return _vector([zero if _matrix._is_zero(item) else item for item in items])


def _div(parts, coordinates):
    """The divergence of a vector field with three components `parts`"""
    scales = [coordinates.scale(place) if place in coordinates.places else 1 for place in range(3)]
    if isinstance(coordinates, Cylindrical):
        r = coordinates.given["r"]
        terms = [_over(_derivative(_times(parts[0], r), coordinates, 0), r),
                 _over(_derivative(parts[1], coordinates, 1), r), _derivative(parts[2], coordinates, 2)]
    elif isinstance(coordinates, Spherical):
        r, sine = coordinates.given["r"], coordinates.sine()
        terms = [_over(_derivative(_times(parts[0], r**2), coordinates, 0), r**2),
                 _over(_derivative(_times(parts[1], sine), coordinates, 1), r, sine),
                 _over(_derivative(parts[2], coordinates, 2), r, sine)]
    else:
        terms = [_over(_derivative(part, coordinates, place), scales[place]) for place, part in enumerate(parts)]
    return _sum(terms)


def div(field: Any, coordinates: Coordinates | None = None) -> Any:
    """The divergence of a vector field, ∇·F: a scalar

    Of a tensor field, in Cartesian coordinates, it's the vector
    ∂σ_ji/∂x_j. A velocity field whose divergence is 0 is one an
    incompressible fluid can have::

        x, y = kj.Variable("m"), kj.Variable("m")
        xy = kj.Cartesian(x, y)
        a = Quantity(3, "1/s")
        V = kj.vector([a*x, -a*y])        # a flow that meets a wall at y = 0
        kj.div(V, xy)                     # 0 1/s

    :param field: the field: a vector, or a matrix for a tensor field
    :param coordinates: the coordinates the field is a function of:
        ``kj.Cartesian(x, y)``, ``kj.Cylindrical(...)`` or
        ``kj.Spherical(...)``
    :returns: the divergence
    :raises TypeError: without coordinates
    """
    coordinates = _coordinates(coordinates, "div")
    size = _matrix.shape(field)
    if len(size) == 2:
        if not isinstance(coordinates, Cartesian):
            raise TypeError("kj.div(...) of a tensor takes Cartesian coordinates")
        if size != (len(coordinates),)*2:
            raise ValueError(f"kj.div(...): the tensor is {size[0]} by {size[1]} and {coordinates!r} has "
                             f"{len(coordinates)} coordinates")
        return _vector([_div(_components(field[:, i], coordinates, "div"), coordinates) for i in range(size[1])])
    found = _div(_components(field, coordinates, "div"), coordinates)
    return tidy(_zero(field, coordinates) if _matrix._is_zero(found) else found)


def _zero(field, coordinates, order=1):
    """0 in the units of `field` over a length to the `order`"""
    from ..units import Quantity

    length = next((v for role, v in coordinates.given.items() if role not in coordinates.angles), None)
    units = getattr(field, "units", None)
    if units is None or getattr(length, "units", None) is None:
        return 0.0
    return Quantity(0.0, units/length.units**order)


def _curl(parts, coordinates):
    """The three components of the curl of a vector field with three"""
    def by(value, place):
        return _derivative(value, coordinates, place)

    a, b, c = parts
    if isinstance(coordinates, Cylindrical):
        r = coordinates.given["r"]
        return [_sum([_over(by(c, 1), r), _negative(by(b, 2))]), _sum([by(a, 2), _negative(by(c, 0))]),
                _sum([_over(by(_times(b, r), 0), r), _negative(_over(by(a, 1), r))])]
    if isinstance(coordinates, Spherical):
        r, sine = coordinates.given["r"], coordinates.sine()
        return [_sum([_over(by(_times(c, sine), 1), r, sine), _negative(_over(by(b, 2), r, sine))]),
                _sum([_over(by(a, 2), r, sine), _negative(_over(by(_times(c, r), 0), r))]),
                _sum([_over(by(_times(b, r), 0), r), _negative(_over(by(a, 1), r))])]
    return [_sum([by(c, 1), _negative(by(b, 2))]), _sum([by(a, 2), _negative(by(c, 0))]),
            _sum([by(b, 0), _negative(by(a, 1))])]


def _negative(value):
    return value if _matrix._is_zero(value) else -value


def curl(field: Any, coordinates: Coordinates | None = None) -> Any:
    """The curl of a vector field, ∇×F: a vector of three components,
    however many coordinates there are

    For a field in a plane, only the third component isn't 0. A fluid
    that turns as a solid body does has a curl of twice its rate of
    rotation::

        x, y = kj.Variable("m"), kj.Variable("m")
        xy = kj.Cartesian(x, y)
        omega = Quantity(3, "rad/s")
        V = kj.vector([-omega*y, omega*x])
        kj.curl(V, xy)                    # [0 0 6] rad/s

    :param field: the field, a vector
    :param coordinates: the coordinates the field is a function of:
        ``kj.Cartesian(x, y)``, ``kj.Cylindrical(...)`` or
        ``kj.Spherical(...)``
    :returns: the curl, a vector
    :raises TypeError: without coordinates
    """
    coordinates = _coordinates(coordinates, "curl")
    found = [tidy(item) for item in _curl(_components(field, coordinates, "curl"), coordinates)]
    zero = _zero(field, coordinates)
    return _vector([zero if _matrix._is_zero(item) else item for item in found])


def laplacian(f: Any, coordinates: Coordinates | None = None) -> Any:
    """The Laplacian of a field, ∇²f

    Of a scalar it's ∇·∇f. Of a vector it's ∇(∇·F) − ∇×(∇×F), which in
    Cartesian coordinates is the Laplacian of each component. The heat
    that must be generated in a plate for its temperature to stay as it
    is::

        x, y = kj.Variable("m"), kj.Variable("m")
        xy = kj.Cartesian(x, y)
        T = Quantity(300, "K") - Quantity(50, "K/m^2")*x**2
        k = Quantity(15, "W/m/K")
        qdot = -k*kj.laplacian(T, xy)     # 1500 W/m³

    :param f: the field: a scalar or a vector
    :param coordinates: the coordinates the field is a function of:
        ``kj.Cartesian(x, y)``, ``kj.Cylindrical(...)`` or
        ``kj.Spherical(...)``
    :returns: the Laplacian: a scalar for a scalar, a vector for a
        vector
    :raises TypeError: without coordinates
    """
    coordinates = _coordinates(coordinates, "laplacian")
    f = _field(f, "laplacian")
    size = _matrix.shape(f)
    if size == ():
        found = _laplacian(f, coordinates)
        return tidy(_zero(f, coordinates, 2) if _matrix._is_zero(found) else found)
    if len(size) != 1:
        raise TypeError("kj.laplacian(...) takes a scalar or a vector field, and this is a matrix")
    parts = _components(f, coordinates, "laplacian")
    if isinstance(coordinates, Cartesian):
        items = [_laplacian(parts[place], coordinates) for place in coordinates.places]
    else:
        inner = _div(parts, coordinates)
        outer = _curl(_curl(parts, coordinates), coordinates)
        items = [_sum([_over(_derivative(inner, coordinates, place), coordinates.scale(place)),
                       _negative(outer[place])]) for place in coordinates.places]
    zero = _zero(f, coordinates, 2)
    return _vector([zero if _matrix._is_zero(tidy(item)) else item for item in items])


def _laplacian(f, coordinates):
    parts = [0, 0, 0]
    for place in coordinates.places:
        parts[place] = _over(_derivative(f, coordinates, place), coordinates.scale(place))
    return _div(parts, coordinates)
