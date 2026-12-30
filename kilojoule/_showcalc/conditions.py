"""
    conditions
    ~~~~~~~~~~
    What a condition of a differential equation says, in a few words, for
    its row in the steps of the solution (:mod:`.steps`)::

        T(t_0) = T_0                        (initial condition: known temperature)
        dT/dx at x = x_0  = 0               (boundary condition at x = x_0: zero gradient)
        -k dT/dx at x = L = h (T(L) - T_inf)      (boundary condition at x = L: convection)
        T(t_1) = T_1       (condition at t = t_1: known temperature, which gives UA)

    The words come from the units and from the equation's form, and never
    say more than those show: a condition of a form that isn't recognized
    has the words for where it is, and no more. The line's own words
    (``#[condition="insulated face"]``) go in place of them all.

    Words are a tuple of pieces: text, a :class:`Tex` of LaTeX, or a sympy
    expression, or ``(x, point)`` for ``x = point``, which the steps write
    as they write their rows.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import sympy

__all__ = ["Condition", "Tex", "described", "own_words", "text_latex"]


class Tex(str):
    """LaTeX math among the words"""


@dataclass
class Condition:
    """A condition as it's written, before the general solution is put in"""

    lhs: sympy.Expr
    rhs: sympy.Expr
    dimension: Any = None
    """the dimensions of its sides, as pint has them, or ``None``"""
    words: str | None = None
    """the words its line gives it"""


@dataclass
class _Read:
    """What a condition ties: values of the functions at points"""

    residual: sympy.Expr
    """``lhs - rhs`` with a symbol for each of the values"""
    values: dict = field(default_factory=dict)
    """that symbol -> ``(function, order of the derivative, point)``"""
    others: list = field(default_factory=list)
    """the points of what isn't such a value: the derivative of a product"""

    @property
    def points(self) -> list:
        return list(dict.fromkeys([*(point for _, _, point in self.values.values()), *self.others]))


def own_words(text: str) -> tuple:
    """The words a line gives its condition, as pieces: `text`, with LaTeX
    between dollar signs"""
    pieces = re.split(r"(?<!\\)\$([^$]*)(?<!\\)\$", text)
    return tuple(Tex(piece) if i % 2 else piece.replace("\\$", "$") for i, piece in enumerate(pieces) if piece)


# what LaTeX or a notebook's math reads as its own in \text{}: written in math, beside the text
_OUTSIDE = {"%": "\\%", "_": "\\_", "&": "\\&", "#": "\\#", "$": "\\$", "{": "\\{", "}": "\\}",
            "\\": "\\backslash ", "~": "\\sim ", "^": "\\wedge "}


def text_latex(words: str) -> str:
    """`words` as upright text in math"""
    pieces = re.split(r"([%_&#${}\\~^])", words)
    return "".join(_OUTSIDE[piece] if i % 2 else f"\\text{{{piece}}}" for i, piece in enumerate(pieces) if piece)


@functools.cache
def _dimension(units):
    from ..units import ureg

    return ureg.Unit(units).dimensionality


def _named(name, *bases) -> bool:
    """Whether `name`, ``p_1`` or ``Qdot_in``, is one of `bases` but for
    its subscripts"""
    base = str(name).split("_")[0]
    return base in bases or base.removesuffix("dot") in bases


def _value_noun(dimension, name) -> str | None:
    """What a value of function `name` is called, by its dimensions, and by
    its name where they have more than one meaning"""
    for units, noun in (("m/s", "velocity"), ("kg", "mass"), ("mol", "amount"), ("mol/m^3", "concentration"),
                        ("V", "voltage"), ("A", "current"), ("C", "charge")):
        if dimension == _dimension(units):
            return noun
    if dimension == _dimension("K"):
        return "temperature difference" if _named(name, "theta", "Delta") else "temperature"
    for units, bases, noun in (("Pa", ("p", "P", "pressure"), "pressure"), ("Pa", ("tau",), "shear stress"),
                               ("Pa", ("sigma",), "stress"), ("W", ("q", "Q"), "heat rate"),
                               ("W/m^2", ("q", "Q"), "heat flux"), ("J", ("E", "U", "Q"), "energy"),
                               ("J", ("M",), "moment"), ("m", ("x", "y", "z", "s"), "position")):
        if dimension == _dimension(units) and _named(name, *bases):
            return noun
    return None


def _surface(coefficient, names) -> str:
    """What makes the flux at a surface ``coefficient (T - T_inf)``: a
    coefficient named h is convection's, and one named h_rad radiation's.
    By its form alone it could be conduction through another layer."""
    kinds = set()
    for symbol in coefficient.free_symbols:
        name = str(names.get(symbol, ""))
        subscripts = name.split("_")[1:]
        if _named(name, "h", "hbar") and not {"r", "c", "contact"} & set(subscripts):
            kinds.add("radiation" if any(part.startswith("rad") for part in subscripts) else "convection")
    return " and ".join(sorted(kinds)) or "surface energy balance"


def _derivative_noun(order, side, function, variable) -> str:
    """What a condition on a derivative is on

    :param side: the dimensions of the condition's sides, and `function`
        and `variable`, the function's and its variable's
    """
    if order > 1:
        return {2: "second derivative", 3: "third derivative"}.get(order, "derivative")
    if variable == _dimension("s"):
        if side is not None and side == function/variable:
            if function == _dimension("m"):
                return "velocity"
            if function == _dimension("m/s"):
                return "acceleration"
        return "rate of change"
    if variable != _dimension("m"):
        return "slope"
    if function == _dimension("K"):
        for units, noun in (("W/m^2", "heat flux"), ("W", "heat rate"), ("W/m", "heat rate per length"),
                            ("K/m", "temperature gradient")):
            if side == _dimension(units):
                return noun
    if function == _dimension("m/s") and side == _dimension("Pa"):
        return "shear stress"
    if function == _dimension("mol/m^3") and side == _dimension("mol/m^2/s"):
        return "molar flux"
    if function == _dimension("kg/m^3") and side == _dimension("kg/m^2/s"):
        return "mass flux"
    return "slope" if function == variable else "gradient"


def _read(condition, x) -> _Read | None:
    """The values condition `condition` ties, or ``None`` if a function in
    it isn't at a point, as in an integral"""
    import sympy
    from sympy.core.function import AppliedUndef

    found = _Read(sympy.sympify(condition.lhs) - sympy.sympify(condition.rhs))
    symbols = {}

    def value(function, order, point):
        key = (function, order, point)
        if key not in symbols:
            symbols[key] = sympy.Dummy()
            found.values[symbols[key]] = key
        return symbols[key]

    def at(subs):
        # kj.at(r*kj.d(T)/kj.d(r), r=R): each value of T or a derivative in it, at R
        if len(subs.variables) != 1:
            return subs
        variable, point = subs.variables[0], subs.point[0]

        def other():
            found.others.append(point)
            return sympy.Dummy()

        inside = subs.expr
        put_in = {}
        for derivative in inside.atoms(sympy.Derivative):
            of, counts = derivative.expr, derivative.variable_count
            if not isinstance(of, AppliedUndef) or of.args != (variable,) or [v for v, _ in counts] != [variable]:
                return other()
            put_in[derivative] = value(of.func, int(counts[0][1]), point)
        inside = inside.xreplace(put_in)
        for call in inside.atoms(AppliedUndef):
            if call.args != (variable,):
                return other()
            inside = inside.xreplace({call: value(call.func, 0, point)})
        return inside.xreplace({variable: point})

    residual = found.residual.replace(lambda e: isinstance(e, sympy.Subs), at)
    if residual.atoms(sympy.Subs, sympy.Derivative, sympy.Integral):
        return None
    for call in residual.atoms(AppliedUndef):
        if len(call.args) != 1 or call.args[0].has(x):
            return None
        residual = residual.xreplace({call: value(call.func, 0, call.args[0])})
    if residual.atoms(AppliedUndef) or not found.points:
        return None
    found.residual = residual
    return found


def _name_values(read, unknowns):
    """Put the value an unknown names, ``T(L) == T_s``, in its place in the
    other conditions there: ``-k dT/dx = h (T_s - T_inf)`` is convection"""
    import sympy

    single = [found for found in read if found is not None and len(found.values) == 1 and not found.others]
    names = {}
    for found in single:
        (symbol, key), = found.values.items()
        for unknown in unknowns:
            if key[1] == 0 and found.residual in (symbol - unknown, unknown - symbol):
                names[unknown] = key
    for found in single:
        for unknown, key in names.items():
            if unknown in found.residual.free_symbols and key not in found.values.values() and (
                    found.points == [key[2]]):
                value = sympy.Dummy()
                found.residual = found.residual.xreplace({unknown: value})
                found.values[value] = key


def _symbols(condition) -> set:
    import sympy

    return sympy.sympify(condition.lhs).free_symbols | sympy.sympify(condition.rhs).free_symbols


def _given(residual, symbol):
    """What linear ``residual == 0`` gives `symbol` as, else ``None``"""
    import sympy

    try:
        coefficients = sympy.Poly(sympy.expand(residual), symbol).all_coeffs()
    except sympy.PolynomialError:
        return None
    if len(coefficients) != 2 or any(c.has(symbol) for c in coefficients):
        return None
    return sympy.cancel(-coefficients[1]/coefficients[0])


def _kind(read, condition, functions, variable, unknowns, names) -> tuple | None:
    """What condition `condition`, `read`, sets at its point: ``(noun,
    how)``, `how` ``"zero"``, ``"known"``, ``"unknown"`` or ``""`` for a
    noun on its own; or ``None`` for a form that isn't recognized

    :param functions: sympy function -> ``(name, dimensions)``
    :param unknowns: the symbols of the unknowns that aren't functions
    :param names: symbol -> the name it stands for
    """
    values = list(read.values.items())
    if read.others or len({function for _, (function, _, _) in values}) > 1 or len(read.points) != 1:
        return None
    name, dimension = functions[values[0][1][0]]
    if len(values) == 1:
        (symbol, (_, order, _)), = values
        given = _given(read.residual, symbol)
        if given is None:
            return None
        how = "zero" if given == 0 else "unknown" if given.free_symbols & unknowns else "known"
        if order == 0:
            noun = _value_noun(dimension, name) or "value"
            return ("temperature difference" if how == "zero" and noun == "temperature" else noun), how
        noun = _derivative_noun(order, condition.dimension, dimension, variable)
        if how == "zero" and variable == _dimension("m") and order == 1 and noun != "slope":
            noun = "gradient"  # dT/dx = 0, however it's written
        return noun, how
    if variable != _dimension("m") or dimension not in (_dimension("K"), _dimension("mol/m^3"), _dimension("kg/m^3")):
        return None
    if sorted(order for _, (_, order, _) in values) != [0, 1]:
        return None
    here, slope = (next(s for s, (_, order, _) in values if order == wanted) for wanted in (0, 1))
    if _given(read.residual, slope) is None or slope in read.residual.diff(here).free_symbols:
        return None
    # -k dT/dx = h (T - T_inf): the flux is 0 where T is T_inf
    balanced = _given(read.residual.subs(slope, 0), here)
    if balanced is None:
        return None
    alone = balanced == 0 or balanced.is_Symbol
    noun = _surface(read.residual.diff(here), names) if alone else "surface energy balance"
    return (noun, "") if dimension == _dimension("K") or noun == "convection" else None


def _number(expression, numbers) -> float | None:
    """`expression` with its names' values put in, where that's a real number"""
    try:
        return float(expression.subs(numbers))
    except (TypeError, ValueError):
        return None


def described(conditions: list[Condition], functions: dict, x: sympy.Symbol, variable: Any, unknowns: set,
              names: dict, numbers: dict, equations: list, constants: int) -> list[tuple]:
    """The words for each of `conditions`

    :param functions: the differential equations' functions, sympy function
        -> ``(name, dimensions)``
    :param x: their variable's symbol
    :param variable: its dimensions, as pint has them
    :param unknowns: the symbols of the other unknowns found with them
    :param names: symbol -> the name it stands for, of the known names and
        the unknowns
    :param numbers: symbol -> value, of the same
    :param equations: the differential equations, each ``lhs - rhs``
    :param constants: how many constants the general solution has
    :returns: for each, its words' pieces
    """
    import sympy

    read = [_read(condition, x) for condition in conditions]
    points = list(dict.fromkeys(point for found in read if found is not None for point in found.points))
    places = {point: _number(point, numbers) for point in points}
    in_time = variable == _dimension("s")
    in_space = variable == _dimension("m") or (variable == _dimension("") and len(set(places.values())) > 1)
    first = min((place for place in places.values() if place is not None), default=None)

    def starts(found) -> bool:
        """Whether all of it is at the first of the points"""
        return found is not None and first is not None and all(places[point] == first for point in found.points)

    later = [found for found in read if not starts(found)]
    _name_values(read, unknowns)
    in_equations = set().union(*(equation.free_symbols for equation in equations)) if equations else set()

    def gives(index) -> sympy.Symbol | None:
        """The unknown that condition number `index` gives, where one of
        the conditions alone does"""
        found = read[index]
        others = set().union(*(_symbols(c) for i, c in enumerate(conditions) if i != index))
        mine = _symbols(conditions[index]) & unknowns
        alone = [s for s in mine if s not in in_equations and s not in others]
        named = [s for s in mine if s in (conditions[index].lhs, conditions[index].rhs)]
        if len(alone) == 1 or len(named) == 1:
            return (alone if len(alone) == 1 else named)[0]
        if (len(unknowns) == 1 and unknowns <= in_equations and not unknowns & others and len(later) == 1
                and found is later[0] and len(conditions) - 1 == constants):
            return next(iter(unknowns))  # the others give the constants
        return None

    words = []
    for index, (condition, found) in enumerate(zip(conditions, read)):
        if condition.words is not None:
            words.append(own_words(condition.words))
            continue
        gave = gives(index)
        if found is None:
            integral = any(sympy.sympify(side).has(sympy.Integral) for side in (condition.lhs, condition.rhs))
            pieces = ["integral condition" if integral else "condition"]
        elif in_time and starts(found):
            pieces = ["initial condition"]
        else:
            pieces = ["boundary condition at " if in_space else "condition at "]
            for i, point in enumerate(found.points):
                pieces += [" and "]*(i > 0) + [(x, point)]
        kind = _kind(found, condition, functions, variable, unknowns, names) if found is not None else None
        if kind is not None:
            noun, how = kind
            if how != "unknown":
                pieces.append(f": {how} {noun}" if how else f": {noun}")
            elif gave is not None:
                pieces.append(f": {noun}")
        if gave is not None:
            pieces += [", which gives ", gave]
        words.append(tuple(pieces))
    return words


