"""
    steps
    ~~~~~
    The symbolic steps of a solution with calculus in it: how a differential
    equation's solution, or an integral's value, is reached, written with
    the notebook's names::

        ∫ dT/(T - T_inf) = ∫ -UA/(m c_p) dt         (separating the variables)
        ∫ dT/(T - T_inf) = -UA/(m c_p) ∫ dt         (moving the constants out of the integral)
        ln(T - T_inf) = -UA t/(m c_p) + C            (integrating)
        T(t) = T_inf + C_1 exp(-UA t/(m c_p))        (general solution)
        T(t_0) = T_0                 (initial condition: known temperature, line 4)
        T_inf + C_1 exp(-UA t_0/(m c_p)) = T_0       (from the general solution)
        C_1 = (T_0 - T_inf) exp(UA t_0/(m c_p))      (solving for the constant)
        T(t) = T_inf + (T_0 - T_inf) exp(-UA (t - t_0)/(m c_p))   (putting the constant in)

    The solver itself works with numbers (:mod:`.solver`): an equation's
    residual has the known values in it. So the steps are worked out
    again here, from the equations as written. Each side is evaluated by
    the notebook's own code with a symbol for each known name, standing
    for its value in base SI units (so no conversion factor shows, and a
    formula reads the same in any coherent units), and sympy does the
    calculus. What's written is checked against the solver's result with
    the values put in: steps that don't give it aren't shown, and the
    report then says what it said before.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import itertools
import logging
import math
import numbers
import re
from dataclasses import dataclass, field, replace
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from .. import _complex
from .._uncertainty import _core as _uncertainty, _digits
from . import calculus as _calculus
from . import conditions as _conditions
from . import unknowns as _unknowns
from .width import PAGE, printed_width

if TYPE_CHECKING:
    from ..units import Quantity
    from .calculus import SolvedFunction
    from .solver import Block, Relation
    from .unknowns import Registry

logger = logging.getLogger(__name__)

__all__ = ["Derivation", "Form", "Line", "NotWritten", "OutOfTime", "equation_steps", "expressions_latex",
           "function_steps", "gathered", "integral_stages", "integral_steps", "written_lines"]


class NotWritten(Exception):
    """The steps can't be written with symbols"""


class OutOfTime(NotWritten):
    """The steps took longer than they may"""


@dataclass
class Row:
    """One step: ``lhs = rhs``, with a few words on what it is"""

    lhs: object
    rhs: object
    note: str | tuple = ""
    """the words, or, with math among them, their pieces as :mod:`.conditions` has them"""
    chain: tuple = ()
    """more right sides, each equal to the one before"""
    relation: object = None
    """for a condition as it's written, its relation, whose line the note
    names after :attr:`words`"""
    words: tuple = ()
    """what the condition is, in the pieces of :mod:`.conditions`"""
    bare: bool = False
    """whether a function is written without its variable: ``X`` for ``X(x)``"""


@dataclass
class Form:
    """A solved function with its known names as symbols"""

    expression: object
    """its closed form in base SI units, in the variable's symbol (the
    variable in base units too)"""
    names: dict
    """symbol -> the name it stands for"""
    values: dict
    """symbol -> the name's value, in base SI units"""


@dataclass
class Derivation:
    """The steps of one solution"""

    rows: list
    names: dict
    """symbol -> name, for each known name a row has"""
    variable: object = None
    """the independent variable's symbol, or a tuple of them"""
    functions: dict = field(default_factory=dict)
    """sympy function -> its name"""
    forms: dict = field(default_factory=dict)
    """function name -> its :class:`Form`"""
    values: dict = field(default_factory=dict)
    """symbol -> its value in base units, where the steps end in a value"""
    across: object = None
    """of several variables, the one that says which of a sum's terms are
    first"""
    left_out: bool = False
    """whether a formula too wide to read has no row"""


# ---------------------------------------------------------------- reading


def _in_base(value):
    """`value`, a quantity, in base SI units, a substance's mass in its
    kilograms: the registry's base unit for it is the gram (``g_water``),
    which would put a factor of 1000 into what's read with symbols"""
    from ..units import ureg

    base = value.to_base_units()
    units = base.units
    for name, power in dict(units._units).items():
        if name.startswith("gram_"):
            units = units*(ureg.Unit("kilo" + name)/ureg.Unit(name))**power
    return base if units == base.units else base.to(units)


def _base_units(units):
    from ..units import Quantity

    return _in_base(Quantity(1, units)).units


def _sides_in_base(lhs, rhs) -> tuple:
    """The magnitudes of an equation's sides in the same units, the left
    side's in base units (:func:`_in_base`); a bare 0 has the other side's"""
    from ..units import Quantity
    from . import solver

    lhs = lhs.quantity() if isinstance(lhs, _calculus.SolvedFunction) else lhs
    rhs = rhs.quantity() if isinstance(rhs, _calculus.SolvedFunction) else rhs
    if not hasattr(lhs, "units") and not hasattr(rhs, "units"):
        return lhs, rhs
    if solver._is_zero(rhs):
        return _in_base(lhs).magnitude, 0
    if solver._is_zero(lhs):
        return 0, _in_base(rhs).magnitude
    a = _in_base(lhs) if hasattr(lhs, "units") else Quantity(lhs, "")
    b = rhs if hasattr(rhs, "units") else Quantity(rhs, "")
    return a.magnitude, b.to(a.units).magnitude


def _one_number(value):
    """`value` as a float, or a complex number, if it's one number, else
    ``None``"""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Complex):
        return _complex.number(value)
    if getattr(value, "shape", None) == () and getattr(value, "dtype", None) is not None:
        try:
            return _complex.number(value)
        except (TypeError, ValueError):
            return None
    return None


class _Typed(str):
    """What a value typed into an equation, ``Quantity(88, "degC")``, goes
    by where a known name would be: it's written as the value with its
    units, since its number in base units, 361.15, is nowhere in the
    problem"""

    latex = ""
    """the value and its units, as LaTeX"""


class _Reading:
    """Equations' sides as sympy expressions with a symbol for each known
    name"""

    def __init__(self, namespace, known):
        self.namespace = namespace
        self.known = known
        self.symbols = {}   # name -> symbol
        self.names = {}     # symbol -> name
        self.values = {}    # symbol -> value in base units
        self.trials = {}    # what the block's own names are, while it's read
        self.unknowns = {}  # symbol -> name, the block's unknowns that aren't functions
        self.functions = {}  # sympy function -> name
        self.dimensions = {}  # id(relation) -> the dimensions of its sides

    def symbol(self, name, value):
        """The symbol of known `name`, whose value in base units is `value`"""
        import sympy

        name = str(name)
        if name not in self.symbols:
            sign = {"complex": True} if _complex.is_complex(value) else {"positive": True} if value > 0 else (
                {"negative": True} if value < 0 else {"real": True})
            # sympy writes a product's symbols in the order of their names: these are in the
            # order the notebook's names are first written, so m*c_p stays m*c_p
            # (with the name, so that two readings' symbols are never one)
            symbol = sympy.Symbol(f"k{len(self.symbols):03d}_{name}", **sign)
            self.symbols[name] = symbol
            self.names[symbol] = name
            self.values[symbol] = value
        return self.symbols[name]

    def typed(self, node, found):
        """`node` with a name in place of each value typed in it,
        ``Quantity(88, "degC")``, and those names' stand-ins, name ->
        quantity. A value that is 0 in base units stays a number, so what
        it's in reads as it's written by hand.

        :param found: the values of the names `node` reads
        """
        from ..display import numeric_to_string
        from ..units import Quantity

        reading, stand_ins = self, {}

        def is_quantity(function):
            attributes = []
            while isinstance(function, ast.Attribute):
                attributes.append(function.attr)
                function = function.value
            value = found.get(function.id) if isinstance(function, ast.Name) else None
            for name in reversed(attributes):
                value = getattr(value, name, None)
            return value is Quantity

        class Typed(ast.NodeTransformer):
            def visit_Call(self, call):
                parts = [*call.args, *(k.value for k in call.keywords)]
                if not parts or any(isinstance(n, (ast.Name, ast.Starred)) for p in parts for n in ast.walk(p)) or (
                        not is_quantity(call.func)):
                    return self.generic_visit(call)
                value = eval(compile(ast.Expression(call), "<steps>", "eval"), dict(found))  # noqa: S307  (the cell's own)
                if _one_number(value.magnitude) is None:
                    return call
                base = _in_base(value)
                number = _complex.number(base.magnitude)
                if number == 0:
                    return call
                known = _Typed(f"{value.magnitude!r} {value.units}")
                known.latex = numeric_to_string(value.exact()).strip()
                if known not in reading.symbols:
                    # (a short name for the symbol: the length of what's written picks between forms)
                    symbol = reading.symbol("".join(c for c in known if c.isalnum()), number)
                    reading.symbols[known] = reading.symbols.pop(reading.names[symbol])
                    reading.names[symbol] = known
                name = f"_typed_{len(stand_ins)}"
                stand_ins[name] = Quantity(reading.symbols[known], base.units)
                return ast.copy_location(ast.Name(name, ast.Load()), call)

        return Typed().visit(copy.deepcopy(node)), stand_ins

    def stand_in(self, name, value):
        """What known `name` is while a side is read: a symbol in base
        units for a number, a solved function's form; `value` itself for
        anything else (a module, a function, a table, an array)"""
        import sympy

        from ..units import Quantity

        if isinstance(value, _calculus.SolvedFunction):
            form = getattr(value, "form", None)
            if form is None:
                raise NotWritten(f"{name} has no closed form in symbols")
            expression = form.expression
            for symbol, known in form.names.items():
                if symbol not in form.values:
                    continue
                mine = self.symbols.setdefault(known, symbol)
                self.names[mine] = known
                self.values.setdefault(mine, form.values[symbol])
                if mine != symbol:
                    expression = expression.subs(symbol, mine)
            if value.units is None:
                return expression
            return Quantity(expression, _base_units(value.units))
        if _calculus.is_variable(value):
            symbol, units = _calculus._variable_parts(value)
            return value if units is None else _unknowns._with_units(symbol, str(_base_units(units)))
        if _unknowns.is_unknown(value):
            return value
        if isinstance(value, Quantity):
            number = _one_number(value.magnitude)
            if number is None:
                return value
            base = _in_base(value)
            return Quantity(self.symbol(name, _complex.number(base.magnitude)), base.units)
        if isinstance(value, (bool, numbers.Integral)):
            return value
        number = _one_number(value)
        if number is None:
            return value
        if number == math.pi:
            return sympy.pi
        return self.symbol(name, number)

    def bound(self, rel) -> tuple:
        """``(bindings, trials)``: what the names relation `rel` reads
        are while it's read"""
        from . import solver

        written = sorted((n for side in (rel.lhs, rel.rhs) if side is not None for n in ast.walk(side)
                          if isinstance(n, ast.Name)), key=lambda n: (side_order(n, rel), n.col_offset))
        order = list(dict.fromkeys(n.id for n in written))
        bindings = {name: self.stand_in(name, rel.bindings[name]) for name in order if name in rel.bindings}
        bindings.update((name, self.stand_in(name, value)) for name, value in rel.bindings.items()
                        if name not in bindings)
        trials = dict(self.trials)
        for name in rel.variables:
            if name in trials:
                continue
            value = solver._known_value(name, self.namespace, self.known)
            if value is solver._MISSING or not isinstance(name, str):
                raise NotWritten(f"{name} can't be a symbol")
            trials[name] = self.stand_in(name, value)
        for name in trials:
            bindings.pop(name, None)
        return bindings, trials

    def part(self, node, rel):
        """The value of `node`, a part of relation `rel`'s sides"""
        from . import solver

        bindings, trials = self.bound(rel)
        node, typed = self.typed(node, {**self.namespace, **rel.bindings})
        code = compile(ast.Expression(node), "<steps>", "eval")
        return solver.evaluate_codes([code], {**bindings, **typed}, self.namespace, self.known, trials, rel.vectors,
                                     rel.standing)[0]

    def sides(self, rel):
        """``(lhs, rhs)`` of relation `rel`, in base units"""
        import sympy

        from . import solver

        if rel.index is not None or rel.lhs is None or rel.rhs is None:
            raise NotWritten("not an equation of two sides")
        bindings, trials = self.bound(rel)
        both, typed = self.typed(ast.Tuple([rel.lhs, rel.rhs], ast.Load()), {**self.namespace, **rel.bindings})
        codes = [compile(ast.Expression(side), "<steps>", "eval") for side in both.elts]
        lhs, rhs = solver.evaluate_codes(codes, {**bindings, **typed}, self.namespace, self.known, trials, rel.vectors,
                                         rel.standing)
        self.dimensions[id(rel)] = next((side.dimensionality for side in (lhs, rhs)
                                         if hasattr(side, "dimensionality")), None)
        a, b = _sides_in_base(lhs, rhs)
        return _clean(sympy.sympify(a)), _clean(sympy.sympify(b))

    @contextlib.contextmanager
    def reading(self, names, registry):
        """While the block's sides are read: its functions `names` are
        functions of their variable in base units, and in base units
        themselves, as are its other unknowns. Gives ``(parts, symbol)``
        as :func:`.solver._function_parts` does; for functions of more than
        one variable, a tuple of their symbols."""
        from ..units import Quantity

        parts, swapped = [], []
        bases = None
        try:
            for name in names:
                value = registry.entries[name].value
                applied = _calculus.applied(value)
                if applied is None:
                    raise NotWritten("not a function")
                if bases is None:
                    bases = []
                    for variable in _calculus.function_variables(value):
                        symbol, units = _calculus._variable_parts(variable)
                        bases.append(variable if units is None else
                                     _unknowns._with_units(symbol, str(_base_units(units))))
                        self.trials[str(symbol)] = bases[-1]
                swapped.append((applied.func, applied.func.kilojoule_of))
                applied.func.kilojoule_of = bases[0] if len(bases) == 1 else tuple(bases)
                units = getattr(value, "units", None)
                self.trials[name] = applied if units is None else _calculus._function_quantity()(
                    applied, _base_units(units))
                self.functions[applied.func] = name
                parts.append((name, applied.func, applied))
            for name, entry in registry.entries.items():
                # (one solved earlier in this pass has a value: a known name)
                if name in self.trials or name in self.known or not isinstance(name, str):
                    continue
                magnitude = _unknowns._magnitude(entry.value)
                if getattr(magnitude, "is_Symbol", False):
                    units = getattr(entry.value, "units", None)
                    self.trials[name] = magnitude if units is None else Quantity(magnitude, _base_units(units))
                    self.unknowns[magnitude] = name
            symbols = parts[0][2].args if parts else (None,)
            yield parts, symbols[0] if len(symbols) == 1 else symbols
        finally:
            for function, of in swapped:
                function.kilojoule_of = of


def side_order(node: ast.Name, rel: Relation) -> int:
    """0 for a name on relation `rel`'s left side, 1 on its right"""
    return 0 if rel.lhs is not None and any(node is n for n in ast.walk(rel.lhs)) else 1


def _clean(expression):
    """`expression` with its floats that are whole numbers, or one over a
    whole number, written as those: ``1.0*T`` is ``T``"""
    import sympy

    replaced = {}
    for number in expression.atoms(sympy.Float):
        value = float(number)
        if value == round(value) and abs(value) < 1e15:
            replaced[number] = sympy.Integer(round(value))
        elif value and abs(1/value - round(1/value)) < 1e-12 and abs(1/value) <= 1000:
            replaced[number] = sympy.Rational(1, round(1/value))
    return expression.xreplace(replaced) if replaced else expression


# ---------------------------------------------------------------- the calculus


def _outer_derivatives(expression) -> set:
    """The derivatives in `expression` that aren't inside another"""
    import sympy

    found = set()

    def visit(node):
        if isinstance(node, sympy.Derivative):
            found.add(node)
            return
        for arg in node.args:
            visit(arg)

    visit(expression)
    return found


def _linear_in(expression, part):
    """``(a, b)`` with ``expression == a*part + b``, neither holding
    `part`; or ``None``"""
    import sympy

    dummy = sympy.Dummy("part")
    replaced = expression.xreplace({part: dummy})
    a = sympy.diff(replaced, dummy)
    b = replaced.subs(dummy, 0)
    if a == 0 or a.has(dummy) or b.has(dummy) or sympy.expand(replaced - a*dummy - b) != 0:
        return None
    return a, b


def _has_function(expression, function) -> bool:
    from sympy.core.function import AppliedUndef

    return any(call.func == function for call in expression.atoms(AppliedUndef))


@dataclass
class _InFront:
    """Integrals with their constants in front of them, added together:
    ``a ∫ dT + b ∫ T dT``"""

    terms: tuple
    """``(constant, integral)`` for each"""


_MOVED_OUT = "moving the constants out of the integral"


def _constants_in_front(integral):
    """`integral` with the constants of its integrand in front of it, an
    :class:`_InFront`; ``None`` if it has none to move

    A factor of the whole integrand goes in front of one integral,
    ``UA ∫ (T - T_inf) dt``. A sum whose terms share none is an integral
    for each term, ``a ∫ dT + b ∫ T dT``.
    """
    import sympy

    x = integral.limits[0][0]
    if integral.function == 0:
        return None

    def in_front(terms):
        return _InFront(tuple((constant, sympy.Integral(rest, *integral.limits)) for constant, rest in terms))

    constant, rest = integral.function.as_independent(x, as_Add=False)
    if constant not in (1, -1):
        return in_front([(constant, rest)])
    constants = {}  # what varies in each term -> its constant
    for term in sympy.Add.make_args(sympy.expand_mul(integral.function)):
        constant, rest = term.as_independent(x, as_Add=False)
        constants[rest] = constants.get(rest, 0) + constant
    constants = {rest: constant for rest, constant in constants.items() if constant != 0}
    if all(constant in (1, -1) for constant in constants.values()):
        return None
    shared = _shared_factor(constants.values())
    if len(constants) > 1 and shared not in (1, -1):
        if (constants.get(sympy.Integer(1), shared)/shared).could_extract_minus_sign():
            shared = -shared  # qdot/k ∫ (1 - x/L) dx, not -qdot/k ∫ (x/L - 1) dx
        return in_front([(shared, sympy.Add(*(constant/shared*rest for rest, constant in constants.items())))])
    return in_front([(constant, rest) for rest, constant in constants.items()])


def _shared_factor(constants):
    """The factor that each of `constants` has, 1 if none: ``qdot/k`` of
    ``qdot/k`` and ``-qdot/(k*L**2)``"""
    import sympy

    numbers, powers = [], []
    for constant in constants:
        number, rest = sympy.factor(constant).as_coeff_Mul()
        numbers.append(number)
        powers.append(dict(factor.as_base_exp() for factor in sympy.Mul.make_args(rest)))
    shared = sympy.Integer(1)
    for base in powers[0]:
        exponents = [found.get(base, sympy.Integer(0)) for found in powers]
        if not all(e.is_number for e in exponents):
            continue
        if all(e > 0 for e in exponents):
            shared *= base**min(exponents)
        elif all(e < 0 for e in exponents):
            shared *= base**max(exponents)
    if len({abs(number) for number in numbers}) == 1:
        shared *= abs(numbers[0])
    return -shared if all(number < 0 for number in numbers) else shared


def _definite(integral, antiderivative, result) -> Row:
    """The step that works out ``integral`` between limits: its constants
    in front of it, if it has any; `antiderivative` between the limits,
    with a factor that is in front still there; and `result`"""
    x, low, high = integral.limits[0]
    moved = _constants_in_front(integral)
    if moved is None:
        return Row(integral, _Bracket(antiderivative, low, high), chain=(result,))
    if len(moved.terms) > 1:
        return Row(integral, moved, chain=(_Bracket(antiderivative, low, high), result))
    constant = moved.terms[0][0]
    rest = _clean(_tidy(antiderivative/constant, x))
    return Row(integral, moved, chain=(_Bracket(rest, low, high, constant), result))


def _integrated(residual, y, x, rows):
    """The general solution of ``residual == 0`` by integrating it as it
    stands, a step for each integration added to `rows`: ``d/dr(r dT/dr)
    == -qdot*r/k`` twice. ``None`` if it isn't solved that way."""
    import sympy

    current, steps, count = residual, [], 0
    before = {}  # the number of a step -> the row to write before it
    while True:
        outers = _outer_derivatives(current)
        bare = current.xreplace({d: sympy.Dummy() for d in outers})
        if _has_function(bare, y.func):
            if outers:
                return None  # the function and its derivative: not by integrating alone
            parts = _linear_in(current, y)
            if parts is None or _has_function(parts[0], y.func) or _has_function(parts[1], y.func):
                return None
            general = sympy.expand(-parts[1]/parts[0])
            steps.append(Row(y, general))
            break
        if len(outers) != 1:
            return None
        derivative, = outers
        if len(derivative.variable_count) != 1 or derivative.variable_count[0][0] != x:
            return None
        parts = _linear_in(current, derivative)
        if parts is None:
            return None
        order = derivative.variable_count[0][1]
        inner = derivative.expr
        lower = sympy.Derivative(inner, (x, order - 1)) if order > 1 else inner
        integrand = sympy.cancel(-parts[1]/parts[0])
        antiderivative = sympy.integrate(integrand, x)
        if antiderivative.has(sympy.Integral):
            return None
        moved = _constants_in_front(sympy.Integral(sympy.expand(integrand), x))
        if moved is not None:
            before[len(steps)] = Row(lower, moved, _MOVED_OUT)
        count += 1
        right = sympy.expand(antiderivative) + sympy.Symbol(f"C{count}")
        if lower == y:
            steps.append(Row(y, right))
            break
        steps.append(Row(lower, right))
        current = lower - right
        if count > 6:
            return None
    if count == 0:
        return None
    for index, row in enumerate(steps):
        row.note = "general solution" if index == len(steps) - 1 else (
            "integrating" if count == 1 or index == 0 else "integrating again")
    if count == 1:
        steps[-1].note = "integrating: the general solution"
    for index, row in enumerate(steps):
        rows.extend([before[index], row] if index in before else [row])
    return steps[-1].rhs


def _separated(residual, y, x, rows):
    """Add the steps of separating the variables of first-order
    ``residual == 0`` to `rows`, if they separate"""
    import sympy

    derivative = sympy.Derivative(y, x)
    parts = _linear_in(residual.doit(), derivative)
    if parts is None:
        return
    value = sympy.Dummy(str(y.func), real=True)
    slope = sympy.cancel((-parts[1]/parts[0]).subs(y, value))
    separated = sympy.separatevars(slope, symbols=[x, value], dict=True)
    if not separated or value not in separated or separated[value].is_number:
        return
    f = separated["coeff"]*separated.get(x, 1)
    g = separated[value]
    if sympy.diff(g, value).could_extract_minus_sign():  # dT/(T - T_inf), not dT/(T_inf - T)
        f, g = -f, -g
    left, right = sympy.integrate(1/g, value), sympy.integrate(f, x)
    if left.has(sympy.Integral) or right.has(sympy.Integral):
        return
    back = {value: y}
    sides = sympy.Integral((1/g).subs(back), y), sympy.Integral(f, x)
    rows.append(Row(*sides, "separating the variables"))
    moved = [_constants_in_front(side) for side in sides]
    if any(moved):
        rows.append(Row(*(new or side for new, side in zip(moved, sides)), _MOVED_OUT))
    rows.append(Row(left.subs(back), right + sympy.Symbol("C"), "integrating"))


def _characteristic(residual, y, x, rows):
    """Add the characteristic equation of linear ``residual == 0`` with
    constant coefficients, and its roots, to `rows`, if it is one of
    second order"""
    import sympy

    expanded = sympy.expand(residual.doit())
    coefficients = {}
    rest = expanded
    for order in (2, 1):
        derivative = sympy.Derivative(y, (x, order))
        parts = _linear_in(rest, derivative)
        if parts is None:
            if rest.has(derivative):
                return
            continue
        coefficients[order], rest = parts
    if 2 not in coefficients or rest.atoms(sympy.Derivative):
        return
    parts = _linear_in(rest, y)
    if parts is not None:
        coefficients[0] = parts[0]
        rest = parts[1]
    if _has_function(rest, y.func) or any(c.has(x) or _has_function(c, y.func) for c in coefficients.values()):
        return
    root = sympy.Symbol("lambda")
    leading = coefficients[2]
    polynomial = sum(sympy.cancel(c/leading)*root**order for order, c in coefficients.items())
    roots = sympy.roots(sympy.Poly(polynomial, root))
    if not roots:
        return
    rows.append(Row(polynomial, sympy.Integer(0), "characteristic equation"))
    ordered = sorted(roots, key=sympy.default_sort_key)
    rows.append(Row(root, _Listed(tuple(sympy.simplify(r) for r in ordered)),
                    "its root, twice" if len(ordered) == 1 else "its roots"))


class _Listed(tuple):
    """Several values of one name, written with commas"""


class Pieces(tuple):
    """A side written piece by piece: :class:`.conditions.Tex` as it is,
    expressions, and pieces in turn"""


class Product(tuple):
    """Factors written in the order they're in, where sympy has its own:
    ``k/h * dT/dx``, not ``k*dT/dx/h``. A first factor of -1 is a minus
    sign."""


def _tidy(expression, x=None, exponentials=False):
    """`expression` in the shortest of a few forms

    :param x: the independent variable's symbol, if it has one
    :param exponentials: whether complex exponentials stay as they are, in
        a function that's a complex number, though their sum is a cosine"""
    import sympy

    def functions(e):
        return list(e.atoms(sympy.exp, sympy.log))

    def measure(e):
        return (_awkward(e), len(sympy.latex(e)), sympy.count_ops(e))

    # (again from the best form: factoring can bring exponentials together to be combined)
    best = _tidied_once(expression, x, functions, measure, exponentials)
    for _ in range(2):
        again = _tidied_once(best, x, functions, measure, exponentials)
        if measure(again) >= measure(best):
            break
        best = again
    return best


_NUMBERED = re.compile(r"^k\d+_")


def _width(expression) -> float:
    """About how wide `expression` is on one line, in letters"""
    import sympy

    # a known name's symbol is numbered, k001_T_inf, which isn't written
    names = {s: sympy.latex(sympy.Symbol(_NUMBERED.sub("", s.name))) for s in expression.atoms(sympy.Symbol)}
    return printed_width(sympy.latex(expression, mul_symbol="dot", symbol_names=names))


def _stands_alone(symbol, expression) -> bool:
    """Whether `expression` is `symbol` plus terms without it, as far as
    two sets of numbers tell: simplifying it can take minutes"""
    slope, symbols = expression.diff(symbol), sorted(expression.free_symbols, key=str)
    return all(abs(complex(slope.subs({s: first + 0.13*n for n, s in enumerate(symbols)}).evalf()) - 1) < 1e-9
               for first in (0.7, 1.1))


def _tidy_on_a_page(expression, x=None, apart=0, exponentials=False):
    """`expression` as :func:`_tidy` has it or, if that's wider than a
    page and it's narrower, as one fraction, with the terms of `apart`
    beside it: ``T_inf + (T_b - T_inf)*(...)/(...)``, not a sum of
    fractions that all have the same denominator

    :param apart: terms that don't belong in the fraction, such as a
        solution's without its constants
    """
    import sympy

    best = _tidy(expression, x, exponentials)
    if _width(best) <= PAGE:
        return best
    try:
        rest = expression - apart
        # a level that everything else is above, T_inf, is a term by itself too
        level = sympy.Add(*(s for s in sorted(rest.free_symbols, key=str) if _stands_alone(s, rest)))
        fraction = sympy.factor(rest - level)
        # (m*k - h)*e^(2*m*x) + (m*k + h)*e^(2*m*L), not four terms
        gathered = fraction.replace(
            lambda part: part.is_Add and part.has(sympy.exp),
            lambda part: sympy.collect(part, sorted(part.atoms(sympy.exp), key=str), sympy.factor))
        fraction = min((_signed(_exponents_factored(form, x), x) for form in (fraction, gathered)), key=_width)
    except Exception:
        logger.debug("%s couldn't be factored", expression, exc_info=True)
        return best
    return min(best, apart + level + fraction, key=_width)


def _can_be_read(expression) -> bool:
    """Whether `expression` isn't too wide to read: a sum goes on over a
    second line of a page, but a fraction or a product can't"""
    import sympy

    beside = 0.9*PAGE  # with the left side, T(x) =, before it
    return _width(expression) <= 2*PAGE and all(_width(term) <= beside for term in sympy.Add.make_args(expression))


def _tidied_once(expression, x, functions, measure, exponentials=False):
    import sympy

    def circular(e):
        return e.has(sympy.sin, sympy.cos, sympy.sinh, sympy.cosh)

    candidates = [expression]
    for work in (sympy.powsimp, lambda e: sympy.factor_terms(sympy.powsimp(e)),
                 lambda e: sympy.expand(sympy.powsimp(e)), sympy.simplify, sympy.together,
                 lambda e: sympy.collect(sympy.expand(sympy.powsimp(e)), functions(sympy.powsimp(e))),
                 lambda e: sympy.collect(sympy.expand(sympy.powsimp(e)), functions(sympy.powsimp(e)), sympy.factor)):
        try:
            candidates.append(work(expression))
        except Exception:
            continue
    if exponentials and not circular(expression):
        candidates = [c for c in candidates if not circular(c)]
    candidates = [_signed(_exponents_factored(_exponents_out_of_logs(c), x), x) for c in candidates]
    return min(candidates, key=measure)


def _term_group(term, x):
    """Where a sum's `term` is written: those with the variable first,
    then those with a constant of integration, then the rest; in each,
    those with a minus sign last"""
    constant = any(_is_constant(s) for s in term.free_symbols)
    has_x = x is not None and term.has(x)
    return (0 if has_x and not constant else 1 if has_x else 2 if constant else 3,
            bool(term.could_extract_minus_sign()))


def _signed(expression, x=None):
    """`expression` with each product's sign where it's written by hand:
    ``-UA*(T - T_inf)``, not ``UA*(-T + T_inf)``, and ``(T_0 - T_inf)*e``,
    not ``-(T_inf - T_0)*e``"""
    import sympy

    def leads_with_minus(total):
        return min(total.args, key=lambda term: _term_group(term, x)).could_extract_minus_sign()

    def signed(product):
        factors = list(product.args)
        for index, factor in enumerate(factors):
            if not factor.is_Add or len(factors) < 2:
                continue
            others = sympy.Mul(*(f for i, f in enumerate(factors) if i != index))
            here, turned = leads_with_minus(factor), leads_with_minus(-factor)
            if (here and not turned) or (here == turned and others.could_extract_minus_sign()
                                         and any(t.could_extract_minus_sign() for t in factor.args)):
                return sympy.Mul(-others, -factor)
        return product

    return expression.replace(lambda node: node.is_Mul, signed)


def _awkward(expression) -> bool:
    """Whether `expression` written as a fraction has a fraction above
    its bar, or a sum above it with a term that cancels with what's
    below: ``(2*k*T_s + qdot*L**2)/(2*k)``, which reads better as
    ``T_s + qdot*L**2/(2*k)``"""
    import sympy

    # a logarithm cancels only with itself (and sympy writes ln(a/b) as ln(a) - ln(b) to look)
    expression = expression.xreplace({log: sympy.Dummy() for log in expression.atoms(sympy.log)})
    for part in sympy.Add.make_args(expression):
        numerator, denominator = sympy.fraction(part)
        if denominator == 1:
            continue
        for factor in sympy.Mul.make_args(numerator):
            terms = sympy.Add.make_args(factor)
            if any(sympy.fraction(term)[1] != 1 for term in terms):
                return True
            if len(terms) > 1 and any(term.free_symbols & denominator.free_symbols and
                                      sympy.fraction(sympy.cancel(term/denominator))[1] != denominator
                                      for term in terms):
                return True
    return False


def _exponents_factored(expression, x=None):
    """`expression` with each exponential's argument over one
    denominator, its common factors taken out, and the variable's term
    first in what's left: ``exp(-UA*(t - t_0)/(m*c_p))``"""
    import sympy

    def factored(e):
        argument = sympy.factor(sympy.together(e.args[0]))
        if x is not None and argument.is_Mul:
            factors = list(argument.args)
            for index, factor in enumerate(factors):
                if factor.is_Add and factor.coeff(x).could_extract_minus_sign() and len(factors) > 1:
                    factors[index] = -factor
                    argument = sympy.Mul(-1, *factors)
                    break
        return sympy.exp(argument)

    return expression.replace(lambda e: isinstance(e, sympy.exp), factored)


def _exponents_out_of_logs(expression):
    """`expression` with the powers inside its logarithms in front of
    them, where the exponent isn't just a number: ``T_o*ln(r_i) -
    T_i*ln(r_o)``, not ``ln(r_i**T_o * r_o**(-T_i))``, and
    ``h*r_o*ln(r_o/r_i)``, not ``ln(r_i**(-h*r_o) * r_o**(h*r_o))``

    Simplifying puts them there, since one logarithm is shorter than two."""
    import sympy

    def apart(argument):
        """The logarithm of `argument`, as a sum if it has such powers"""
        rest, bases = sympy.Integer(1), {}  # an exponent -> what has it, or its negative as a divisor
        for factor in sympy.Mul.make_args(argument):
            base, exponent = factor.as_base_exp()
            if not (factor.is_Pow and exponent.free_symbols and exponent.is_extended_real
                    and base.is_extended_positive):
                rest *= factor
            elif exponent.could_extract_minus_sign():
                bases[-exponent] = bases.get(-exponent, 1)/base
            else:
                bases[exponent] = bases.get(exponent, 1)*base
        if not bases:
            return sympy.log(argument)
        return sympy.Add(sympy.log(rest), *(
            # -T_i*ln(r_o), not T_i*ln(1/r_o)
            -exponent*apart(1/base) if sympy.fraction(base)[0] == 1 else exponent*apart(base)
            for exponent, base in bases.items()))

    return expression.replace(lambda e: isinstance(e, sympy.log), lambda e: apart(e.args[0]))


def _numbers(expression, values, x=None, at=None, can_be_complex=False) -> float | complex:
    substitutions = dict(values)
    if x is not None:
        substitutions[x] = at
    found = complex(expression.subs(substitutions).evalf())
    if can_be_complex:
        return found
    if abs(found.imag) > 1e-9*max(abs(found.real), 1.0):
        raise ValueError("complex")
    return found.real


def _close(a, b, size=0.0) -> bool:
    """Whether two numbers are the same but for rounding

    :param size: the size of the numbers they were calculated from, for one
        that would be 0 without it: ``sinh(3 - 3)``"""
    return abs(a - b) <= max(1e-6*max(abs(a), abs(b)), 1e-12*size)


def _sample_points(conditions, x, values, unit) -> list:
    """Values of the variable to compare two solutions at: the
    conditions' points, between them, and a unit past the first"""
    import sympy
    from sympy.core.function import AppliedUndef

    points = []
    for lhs, rhs in conditions:
        expression = lhs - rhs
        found = [call.args[0] for call in expression.atoms(AppliedUndef) if len(call.args) == 1]
        found += [subs.point[0] for subs in expression.atoms(sympy.Subs)]
        for point in found:
            try:
                points.append(_numbers(point, values))
            except (TypeError, ValueError):
                continue
    points = sorted(set(points)) or [0.0]
    between = [(a + b)/2 for a, b in zip(points, points[1:])]
    return points + between + [points[0] + unit, points[0] + 0.37*unit]


def _dimensions(units):
    """The dimensions of `units`, none for ``None``"""
    from ..units import ureg

    return ureg.Unit("" if units is None else units).dimensionality


def _noted(rows, note) -> list:
    """`rows` with `note` on the first of them"""
    if rows:
        rows[0].note = note
    return rows


def function_steps(block: Block, namespace: dict[str, Any], registry: Registry, known: dict,
                   values: dict[str, Quantity | SolvedFunction], timed: Callable) -> Derivation:
    """The steps of solved `block`, a differential equation (or a system)
    with its conditions

    :param values: what the solver found, name -> solved function or value
    :param timed: ``timed(work)`` gives ``work()``'s result, a dict, or
        ``None`` past the time limit
    :returns: a :class:`Derivation`
    :raises OutOfTime: if they take longer than `timed` allows
    :raises NotWritten: if they can't be written with symbols
    """
    import sympy

    from ..units import Quantity
    from . import solver

    group = block.group[0]
    # unknowns fitted to measurements are names with values here, and the measurements aren't conditions:
    # the report has them
    fitted = {name: values[name] for name in getattr(block.fitted, "names", ())}
    relations = [rel for rel in block.relations if not rel.fit]
    reading = _Reading(namespace, {**known, **fitted})
    try:
        with reading.reading(group.names, registry) as (parts, x):
            sides = [reading.sides(rel) for rel in relations]
    except NotWritten:
        raise
    except Exception as error:
        raise NotWritten(f"a side couldn't be read with symbols: {error}") from None
    equations, conditions = sides[:len(group.odes)], sides[len(group.odes):]
    references = relations[len(group.odes):]
    applied = [call for _, _, call in parts]
    scalars = [s for s in reading.unknowns if any(s in (a - b).free_symbols for a, b in sides)]
    taken = set(reading.names.values()) | {str(s) for s in scalars}
    if any(f"C{i}" in taken for i in range(1, 9)) or "C" in taken or "lambda" in taken:
        raise NotWritten("a name the steps' constants would be mistaken for")
    solved = {name: values[name] for name, _, _ in parts}
    variable = solved[parts[0][0]].variable
    variable_units = getattr(variable, "units", None)
    unit = float(_in_base(Quantity(1, variable_units)).magnitude) if variable_units is not None else 1.0
    can_be_complex = any(solver._is_complex_function(name, registry) for name in group.names)
    # each function's, and their variable's by None
    dimensions = {name: _dimensions(getattr(value, "units", None)) for name, value in
                  [(None, variable), *((name, registry.entries[name].value) for name, _, _ in parts)]}

    def value_at(name, point):
        at = point/unit
        with _uncertainty.untracked():
            found = solved[name](Quantity(at, variable_units) if variable_units is not None else at)
        return _complex.number(_in_base(found).magnitude if hasattr(found, "to_base_units") else found)

    def work():
        rows = []
        # a function with no derivative, q = UA*(T - T_inf): its equation gives it, and
        # it's written out in the others
        flat = [call for name, _, call in parts if group.orders[name] == 0]
        differential = [(a, b) for a, b in equations if (a - b).atoms(sympy.Derivative)]
        given = {}
        if flat:
            plain = [a - b for a, b in equations if not (a - b).atoms(sympy.Derivative)]
            solutions = sympy.solve(plain, flat, dict=True)
            if len(solutions) != 1 or set(solutions[0]) != set(flat):
                return {"why": "a function with no derivative that its equation doesn't give"}
            given = solutions[0]
            differential = [(a.subs(given), b.subs(given)) for a, b in differential]
            rows.extend(Row(_signed(sympy.factor_terms(a), x), _signed(sympy.factor_terms(b), x), "substituting")
                        for a, b in differential)
        residuals = [a - b for a, b in differential]
        wanted_calls = [call for call in applied if call not in flat]
        orders = {call: group.orders[name] for name, _, call in parts}
        if len(wanted_calls) == 1 and len(residuals) == 1:
            call = wanted_calls[0]
            general = _integrated(residuals[0], call, x, rows)
            if general is None:
                if orders[call] == 1:
                    _separated(residuals[0], call, x, rows)
                else:
                    _characteristic(residuals[0], call, x, rows)
                found = sympy.dsolve(residuals[0].doit(), call)
                if isinstance(found, list):
                    if len(found) != 1:
                        return {"why": "more than one general solution"}
                    found = found[0]
                if found.lhs != call:
                    return {"why": "an implicit solution"}
                if can_be_complex:
                    found = solver.in_exponentials(found, x)
                general = found.rhs
                rows.append(Row(call, general, "general solution"))
            forms = {call: general}
        else:
            found = sympy.dsolve([r.doit() for r in residuals], wanted_calls)
            forms = {eq.lhs: eq.rhs for eq in found}
            if set(forms) != set(wanted_calls):
                return {"why": "an implicit solution"}
            rows.extend(Row(call, forms[call], "general solution" if i == 0 else "")
                        for i, call in enumerate(wanted_calls))
        for call in flat:
            forms[call] = given[call].subs({c: forms[c] for c in wanted_calls})
        constants = sorted(set().union(*(f.free_symbols for f in forms.values())) - {x} - set(reading.names)
                           - set(scalars), key=lambda s: (len(str(s)), str(s)))
        wanted = constants + scalars

        def put_in(expression, forms):
            for _, function, call in parts:
                form = forms[call]
                expression = expression.replace(function, lambda *args, form=form: form.subs(x, args[0]))
            return solver._points(expression).doit()

        def attempt(zero):
            """The rows after the general solution, with the names in
            `zero` (whose values are 0) written as 0"""
            mine = {call: _clean(form.subs(zero)) for call, form in forms.items()}
            found, shown = [], []
            for (lhs, rhs), reference, words in zip(conditions, references, described):
                a, b = put_in(lhs.subs(zero), mine), put_in(rhs.subs(zero), mine)
                if any(side.has(sympy.nan, sympy.zoo) for side in (a, b)):
                    return None
                found.append(a - b)
                shown.append(Row(lhs, rhs, relation=reference, words=words))
                shown.append(Row(_tidy(a, x, can_be_complex), _tidy(b, x, can_be_complex),
                                 "from the general solution"))
            solutions = sympy.solve(found, wanted, dict=True) if wanted else [{}]
            known_numbers = {s: v for s, v in reading.values.items() if s not in zero}
            points = _sample_points(conditions, x, reading.values, unit)
            for solution in solutions:
                if any(s not in solution for s in wanted):
                    continue
                # with the constants put in; an unknown found with them (UA) keeps its name
                found_constants = {c: solution[c] for c in constants}
                without = {c: 0 for c in constants}
                particular = {call: _tidy_on_a_page(form.subs(found_constants), x, form.subs(without), can_be_complex)
                              for call, form in mine.items()}
                numbers = dict(known_numbers)
                try:
                    numbers.update((s, _numbers(solution[s], known_numbers, can_be_complex=can_be_complex))
                                   for s in scalars)
                except (TypeError, ValueError):
                    continue
                try:
                    if not all(_close(numbers[s],
                                      _complex.number(_in_base(values[reading.unknowns[s]]).magnitude))
                               for s in scalars):
                        continue
                    compared = 0
                    for name, _, call in parts:
                        both = []
                        for point in points:
                            try:
                                mine_at = _numbers(particular[call], numbers, x, point, can_be_complex)
                                theirs = value_at(name, point)
                            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                                continue
                            if math.isfinite(abs(mine_at)) and math.isfinite(abs(theirs)):
                                both.append((mine_at, theirs))
                        largest = max((abs(theirs) for _, theirs in both), default=0.0)
                        if not all(_close(*pair, largest) for pair in both):
                            raise ValueError("not the solver's solution")
                        compared += len(both)
                    if compared < 2:
                        continue
                except (TypeError, ValueError):
                    continue
                more, left_out = list(shown), False

                def add(rows, note):
                    nonlocal more, left_out
                    kept = [row for row in rows if _can_be_read(row.rhs)]
                    left_out = left_out or len(kept) < len(rows)
                    more += _noted(kept, note)

                for these, noun in ((constants, "constant"), (scalars, "unknown")):
                    worked_out = [row for row in (Row(s, _tidy_on_a_page(solution[s], x, 0, can_be_complex))
                                                  for s in these)
                                  if not any(row.lhs == seen.lhs and row.rhs == seen.rhs for seen in shown)]
                    other = "other " if len(worked_out) < len(these) else ""  # a condition gave the rest
                    add(worked_out, f"solving for the {other}{noun}{'s'*(len(worked_out) > 1)}")
                if constants or zero:
                    add([Row(call, particular[call]) for call in wanted_calls],
                        f"putting the constant{'s'*(len(constants) > 1)} in" if constants else "")
                add([Row(call, particular[call]) for call in flat],
                    "putting the solution into its equation" if len(flat) == 1 else
                    "putting the solution into their equations")
                return more, particular, numbers, left_out
            return None

        try:
            as_written = [_conditions.Condition(lhs, rhs, reading.dimensions.get(id(rel)), rel.condition)
                          for (lhs, rhs), rel in zip(conditions, references)]
            found = {s: _in_base(values[reading.unknowns[s]]).magnitude for s in scalars}
            described = _conditions.described(
                as_written, {function: (name, dimensions[name]) for name, function, _ in parts}, x, dimensions[None],
                set(scalars), {**reading.names, **reading.unknowns}, {**reading.values, **found},
                [a - b for a, b in equations], len(constants))
        except Exception:
            # a fault in the words: the rows are shown without them
            logger.debug("the conditions couldn't be described", exc_info=True)
            described = [()]*len(conditions)

        # a name that is 0 and only in the conditions (a point, x_0 = 0) is written as 0: the
        # solution then reads as it's written by hand; if that fails, with the name
        in_equations = set().union(*(r.free_symbols for r in residuals))
        zero = {s: 0 for s, v in reading.values.items() if v == 0 and s not in in_equations}
        done = attempt(zero) if zero else None
        if done is None:
            done = attempt({})
        if done is None:
            return {"why": "the steps don't give the solver's solution"}
        more, particular, numbers, left_out = done
        return {"rows": rows + more, "particular": particular, "numbers": numbers, "left_out": left_out}

    outcome = timed(work)
    if outcome is None:
        raise OutOfTime("no steps within the time limit")
    if "error" in outcome or "why" in outcome:
        raise NotWritten(str(outcome.get("why") or outcome["error"]))
    names = dict(reading.names)
    names.update(reading.unknowns)
    forms = {name: Form(outcome["particular"][call], dict(names), dict(outcome["numbers"]))
             for name, _, call in parts}
    for form in forms.values():
        for symbol in reading.values:
            form.values.setdefault(symbol, reading.values[symbol])
    return Derivation(outcome["rows"], names, x, dict(reading.functions), forms, left_out=outcome["left_out"])


# ---------------------------------------------------------------- integrals


@dataclass
class _Bracket:
    """An antiderivative between its limits, ``c [F]_a^b``"""

    expression: object
    low: object
    high: object
    factor: object = 1
    """the constant in front, ``c``"""


def integral_steps(node: ast.Call, namespace: dict[str, Any], value: Quantity | SolvedFunction, timed: Callable,
                   bindings: dict[str, Any] | None = None) -> Derivation:
    """The steps of ``kj.Integral(f, (t, a, b))``, the call `node`, whose
    value is `value`: its constants in front of it, its antiderivative
    between the limits, and that worked out, in symbols

    :returns: a :class:`Derivation` whose one row has the integral on the
        left
    :raises OutOfTime: if they take longer than `timed` allows
    :raises NotWritten: if they can't be written with symbols
    """
    import sympy

    from . import solver

    if not (isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords
            and isinstance(node.args[1], ast.Tuple) and len(node.args[1].elts) == 3):
        raise NotWritten("not an integral between limits")
    reading = _Reading(namespace, {})
    read = [n.id for n in sorted((n for n in ast.walk(node) if isinstance(n, ast.Name)),
                                 key=lambda n: (n.lineno, n.col_offset))]
    found = dict(bindings or {})
    for name in dict.fromkeys(read):
        if name not in found and name in namespace:
            found[name] = namespace[name]
    variable_node = node.args[1].elts[0]
    variable = found.get(variable_node.id) if isinstance(variable_node, ast.Name) else None
    if not _calculus.is_variable(variable):
        raise NotWritten("its variable isn't one made with kj.Variable")
    x, units = _calculus._variable_parts(variable)
    base = variable if units is None else _unknowns._with_units(x, str(_base_units(units)))
    try:
        stand_ins = {name: reading.stand_in(name, found[name]) for name in dict.fromkeys(read) if name in found}
        stand_ins[variable_node.id] = base

        def evaluated(part):
            part, typed = reading.typed(part, {**namespace, **found})
            code = compile(ast.Expression(part), "<steps>", "eval")
            return solver.evaluate_codes([code], {**stand_ins, **typed}, namespace, {})[0]

        f, low, high = (evaluated(part) for part in (node.args[0], *node.args[1].elts[1:]))
        integrand = _clean(sympy.sympify(_base_magnitude(f)))
        a, b = (_clean(sympy.sympify(_base_magnitude(limit))) for limit in (low, high))
    except NotWritten:
        raise
    except Exception as error:
        raise NotWritten(f"it couldn't be read with symbols: {error}") from None
    if not integrand.free_symbols - {x} and not (a.free_symbols | b.free_symbols):
        raise NotWritten("nothing in it has a name")
    wanted = _complex.number(_in_base(value).magnitude if hasattr(value, "to_base_units") else value)

    def work():
        antiderivative = sympy.integrate(integrand, x)
        if antiderivative.has(sympy.Integral):
            return {"why": "no antiderivative"}
        antiderivative = _tidy(antiderivative)
        zero = _zero_limits(reading.values, [integrand], [a, b])
        result = _tidy(antiderivative.subs(x, b.subs(zero)) - antiderivative.subs(x, a.subs(zero)))
        if not _close(_numbers(result, reading.values, can_be_complex=_complex.is_complex(wanted)), wanted):
            return {"why": "the steps don't give its value"}
        return {"row": _definite(sympy.Integral(integrand, (x, a, b)), antiderivative, result)}

    outcome = timed(work)
    if outcome is None:
        raise OutOfTime("no steps within the time limit")
    if "error" in outcome or "why" in outcome:
        raise NotWritten(str(outcome.get("why") or outcome["error"]))
    found = Derivation([outcome["row"]], dict(reading.names), x)
    found.values = dict(reading.values)
    return found


def _base_magnitude(value):
    if isinstance(value, _calculus.SolvedFunction):
        value = value.quantity()
    return _in_base(value).magnitude if hasattr(value, "to_base_units") else value


# ---------------------------------------------------------------- writing


def _printer(derivation, name_latex, mul_symbol, ordinary):
    import sympy
    from sympy.core.function import AppliedUndef
    from sympy.printing.latex import LatexPrinter

    x = derivation.variable
    variables = x if isinstance(x, tuple) else (x,)
    names = {symbol: name.latex if isinstance(name, _Typed) else name_latex(name)
             for symbol, name in derivation.names.items()}
    values = {symbol for symbol, name in derivation.names.items() if isinstance(name, _Typed)}
    if x is not None:
        names.update((variable, name_latex(str(variable))) for variable in variables)
    across = x if derivation.across is None else derivation.across  # what a sum's terms are ordered by
    functions = {function: name_latex(name) for function, name in derivation.functions.items()}

    class Printer(LatexPrinter):
        def doprint(self, expr):
            return _complex.with_kilojoule_names(super().doprint(expr))

        whole = False  # whether a function of its variable is written with it, T(t)
        bare = False  # whether every function is written without its variables
        under_d = False  # whether it's a derivative's function, whose variables are plain from it
        within = None  # what's being written: a "sum", a "product", or None for a part on its own
        integrand = None  # a sum that is all of what's integrated

        def _printed(self, within, printing, *args, **options):
            before, self.within = self.within, within
            try:
                return printing(*args, **options)
            finally:
                self.within = before

        def _print_Symbol(self, expr, **options):
            text = super()._print_Symbol(expr, **options)
            # a typed value with its units: 5 W, in a product (5 W), and T + (-10 °C)
            if expr in values and (self.within == "product" or self.within == "sum" and text.startswith("-")):
                return f"\\left( {text} \\right)"
            return text

        def _print_Add(self, expr, order=None):
            return self._printed("sum", super()._print_Add, expr, order=order)

        def _print_Mul(self, expr):
            only_a_sign = expr.args[0] == -1 and len(expr.args) == 2 and expr.args[1] in values
            text = self._printed("sum" if only_a_sign else "product", super()._print_Mul, expr)
            for value in expr.atoms(sympy.Symbol) & values:  # the bar of a fraction is enough
                alone, wrapped = names[value], f"\\left( {names[value]} \\right)"
                text = text.replace(f"\\frac{{{wrapped}}}{{", f"\\frac{{{alone}}}{{")
                text = text.replace(f"}}{{{wrapped}}}", f"}}{{{alone}}}")
            return text

        def _print_Pow(self, expr):
            return self._printed("product", super()._print_Pow, expr)

        def _function_name(self, function):
            return functions.get(function) or name_latex(str(function))

        def _print_Function(self, expr, exp=None):
            if not isinstance(expr, AppliedUndef):
                return super()._print_Function(expr, exp)
            text = self._function_name(expr.func)
            alone = expr.args == variables or (self.bare or self.under_d) and all(a.is_Symbol for a in expr.args)
            if self.whole or not alone:
                text += "\\left( " + ", ".join(self._printed(None, self._print, a) for a in expr.args) + " \\right)"
            return text if exp is None else f"{{{text}}}^{{{exp}}}"

        def _as_ordered_terms(self, expr, order=None):
            terms = super()._as_ordered_terms(expr, order=order)
            if expr is self.integrand:  # L - x and a + b*T, as they're written by hand
                return sorted(terms, key=lambda term: bool(term.could_extract_minus_sign()))
            if isinstance(x, tuple):  # L² - x², and T_i - T_ss(x)
                return sorted(terms, key=lambda term: _term_group(term, across)[::-1])
            return sorted(terms, key=lambda term: _term_group(term, across))

        def _print_Derivative(self, expr):
            before, self.under_d = self.under_d, True
            try:
                return self._derivative(expr)
            finally:
                self.under_d = before

        def _derivative(self, expr):
            if len(expr.variable_count) != 1:
                return super()._print_Derivative(expr)
            variable, order = expr.variable_count[0]
            several = any(len(call.args) > 1 for call in expr.expr.atoms(AppliedUndef))
            d = "\\partial" if several else ordinary
            below = self._print(variable)
            top = d if order == 1 else f"{d}^{{ {order} }}"
            bottom = f"{d} {below}" if order == 1 else f"{{{d} {below}}}^{{{order}}}"
            if isinstance(expr.expr, AppliedUndef):
                return f"\\frac{{ {top} {self._print(expr.expr)} }}{{ {bottom} }}"
            return f"\\frac{{ {d} }}{{ {d} {below} }} \\left( {self._print(expr.expr)} \\right)" if order == 1 else (
                f"\\frac{{ {top} }}{{ {bottom} }} \\left( {self._print(expr.expr)} \\right)")

        def _print_Subs(self, expr):  # kj.at(kj.d(T)/kj.d(x), x=L)
            points = ",\\ ".join(f"{self._print(a)} = {self._print(b)}" for a, b in zip(expr.variables, expr.point))
            return f"\\left. {self._printed(None, self._print, expr.expr)} \\right|_{{ {points} }}"

        def _print_Integral(self, expr):
            if len(expr.limits) != 1:
                return super()._print_Integral(expr)
            limit = expr.limits[0]
            sign = "\\int"
            if len(limit) == 3:
                low, high = (self._printed(None, self._print, at) for at in limit[1:])
                sign += f"_{{ {low} }}^{{ {high} }}"
            function, minus, d = expr.function, "", ordinary
            if function.could_extract_minus_sign() and not function.is_Add:
                function, minus = -function, "- "
            of = self._print(limit[0])
            numerator, denominator = sympy.fraction(function, exact=True)  # e^(-t), not 1/e^t
            if function == 1:
                return f"{sign} \\,{d} {of}"
            if numerator == 1 and denominator != 1:
                return f"{minus}{sign} \\frac{{ {d} {of} }}{{ {self._print(denominator)} }}"
            if function.is_Add:
                self.integrand = function
                body = f"\\left( {self._print(function)} \\right)"
                self.integrand = None
            else:
                body = self._print(function)
            return f"{minus}{sign} {body} \\,{d} {of}"

    return Printer({"symbol_names": names, "mul_symbol": mul_symbol, **_complex.printer_settings()})


def _roots_combined(expression):
    """`expression` with a product's square roots under one sign:
    ``sqrt(h*P/(k*A_c))``, not ``sqrt(h)*sqrt(P)/(sqrt(k)*sqrt(A_c))``,
    and ``1/sqrt(alpha*t)`` for those that are all below the bar"""
    import sympy

    half = sympy.Rational(1, 2)

    def combined(product):
        roots = [f for f in product.args if f.is_Pow and f.exp in (half, -half) and not f.base.is_number]
        if len(roots) < 2:
            return product
        rest = [f for f in product.args if f not in roots]
        if all(f.exp == -half for f in roots):
            return sympy.Mul(*rest, 1/sympy.sqrt(sympy.Mul(*[f.base for f in roots])))
        return sympy.Mul(*rest, sympy.sqrt(sympy.Mul(*[f.base**(2*f.exp) for f in roots])))

    return expression.replace(lambda node: node.is_Mul, combined)


def _over_one(expression):
    """A sum whose terms are all over the same number, over it once:
    ``(T_10 + T_20)/2``, which sympy writes as ``T_10/2 + T_20/2``"""
    import sympy

    if not expression.is_Add:
        return expression
    coefficients = [term.as_coeff_Mul()[0] for term in expression.args]
    if not all(c.is_Rational for c in coefficients):
        return expression
    below = {c.q for c in coefficients}
    if len(below) != 1 or below == {1}:
        return expression
    q, = below
    return sympy.Mul(sympy.Rational(1, q), sympy.Add(*(term*q for term in expression.args)), evaluate=False)


def _is_constant(symbol) -> bool:
    """Whether `symbol` is a constant of integration, ``C1``, or ``C``"""
    name = str(symbol)
    return name == "C" or (name[:1] == "C" and name[1:].isdigit())


def _shown(expression, significant_figures):
    """`expression` with its floats rounded for reading"""
    import sympy

    floats = expression.atoms(sympy.Float)
    if not floats:
        return expression
    return expression.xreplace({f: _digits.sympy_float(f, significant_figures) for f in floats})


def _is_sum(part) -> bool:
    """Whether `part` needs parentheses as a factor"""
    if isinstance(part, Pieces):
        return any(piece in ("+", "-") for piece in part if isinstance(piece, _conditions.Tex))
    return getattr(part, "is_Add", False)


def _is_function(part) -> bool:
    from sympy.core.function import AppliedUndef

    return isinstance(part, AppliedUndef)


@dataclass
class Line:
    """A step as it's shown, ``left = right``, in LaTeX"""

    left: str
    right: str
    note: str = ""
    """a few words on what it is, in parentheses"""
    more: tuple = ()
    """more right sides, each equal to the one before"""
    named: bool = False
    """whether the left side is only what it gives: a constant, an unknown
    or a function, ``C_1`` or ``T(x)``"""


def written_lines(derivation: Derivation, name_latex: Callable, mul_symbol: str = "dot", d: str = "\\mathrm{d}",
                  significant_figures: int = 5, reference: Callable | None = None,
                  written: Callable | None = None) -> list[Line]:
    """The rows of `derivation` in LaTeX (:func:`gathered` lays them out)

    :param name_latex: a name's LaTeX, in its style
    :param mul_symbol: sympy's name for the multiplication sign
    :param d: the d of a differential
    :param reference: how a condition's relation is named, ``line 5``;
        its own way if not given
    :param written: a condition's two sides as the cell shows them, as
        LaTeX, from its relation, or ``None`` to write them as the steps are
    """
    import sympy

    # written with symbols that have no sign: sympy then keeps a root of a product whole
    plain = {symbol: sympy.Symbol(str(symbol)) for symbol in derivation.names if symbol.is_Symbol}
    derivation = replace(derivation, names={plain.get(s, s): name for s, name in derivation.names.items()})
    printer = _printer(derivation, name_latex, mul_symbol, d)
    times = {"dot": " \\cdot ", "times": " \\times "}.get(mul_symbol, " ")

    def text(part, whole=False, within=None):
        if isinstance(part, _Listed):
            return ",\\ ".join(text(item) for item in part)
        if isinstance(part, _conditions.Tex):
            return part
        if isinstance(part, Pieces):
            return " ".join(text(piece) for piece in part)
        if isinstance(part, Product):
            minus, factors = ("- ", part[1:]) if len(part) > 1 and part[0] == -1 else ("", part)
            of = [text(factor, within="product") for factor in factors]
            return minus + times.join(f"\\left( {factor} \\right)" if (len(factors) > 1 or minus) and _is_sum(whole)
                                      else factor for factor, whole in zip(of, factors))
        if isinstance(part, _Bracket):
            return in_front(part.factor, f"\\left[ {text(part.expression)} \\right]_{{ {text(part.low)} }}"
                                         f"^{{ {text(part.high)} }}")
        if isinstance(part, _InFront):
            # in the order of the sum they were, those with a constant of integration last
            products = [(constant*integral.function, constant, integral) for constant, integral in part.terms]
            ordered = sympy.Add(*(product for product, _, _ in products)).as_ordered_terms()
            products.sort(key=lambda term: (any(_is_constant(s) for s in term[1].free_symbols),
                                            ordered.index(term[0]) if term[0] in ordered else len(ordered)))
            written = " + ".join(in_front(constant, text(integral)) for _, constant, integral in products)
            return written.replace(" + - ", " - ")
        printer.whole, printer.within = whole, within
        try:
            return printer.doprint(_over_one(_roots_combined(_shown(part, significant_figures).xreplace(plain))))
        finally:
            printer.whole, printer.within = False, None

    def in_front(constant, of):
        """`of`, an integral or a bracket as LaTeX, with `constant` in
        front of it"""
        if constant == 1:
            return of
        sign = ""
        if constant.could_extract_minus_sign() and not constant.is_Add:
            sign, constant = "- ", -constant
        if constant == 1:
            return sign + of
        factor = text(constant, within="product")
        if constant.is_Add:
            factor = f"\\left( {factor} \\right)"
        return f"{sign}{factor} {of}"

    def words(row) -> tuple:
        """The words of a condition's row, and where it is"""
        pieces = list(row.words)
        if row.relation.line is None and row.relation.label is None:
            return tuple(pieces or ["condition"])  # an equation given to kj.solve as text: it has no line
        where = reference(row.relation) if reference is not None else row.relation.reference()
        if where.startswith("("):  # an equation's number, (3)
            return (*pieces, ", equation " if pieces else "equation ", _conditions.Tex(f"\\text{{{where}}}"))
        return (*pieces, f", {where}" if pieces else where)

    def note_latex(pieces) -> str:
        """Words, and math among them, in parentheses"""
        parts = []
        for math, run in itertools.groupby(
                ("(", *pieces, ")"), key=lambda piece: isinstance(piece, _conditions.Tex) or not isinstance(piece, str)):
            if not math:
                parts.append(_conditions.text_latex("".join(run)))
                continue
            for piece in run:
                sides = piece if isinstance(piece, tuple) else (piece,)
                parts.append(piece if isinstance(piece, _conditions.Tex) else " = ".join(text(side) for side in sides))
        return "".join(parts)

    lines = []
    for row in derivation.rows:
        sides = written(row.relation) if written is not None and row.relation is not None else None
        printer.bare = row.bare
        left, right = sides if sides is not None else (
            text(row.lhs, whole=_is_function(row.lhs) and not row.bare), text(row.rhs))
        note = ""
        if row.relation is not None:
            note = note_latex(words(row))
        elif isinstance(row.note, tuple):
            note = note_latex(row.note)
        elif row.note:
            note = f"\\text{{({row.note})}}"
        lines.append(Line(left, right, note, tuple(text(more) for more in row.chain),
                          _is_function(row.lhs) or isinstance(row.lhs, sympy.Symbol)))
    return lines


def _plain(latex) -> str:
    return re.sub(r"\s+", "", latex)


def gathered(lines: list[Line]) -> str:
    """`lines` as a LaTeX ``gather``: each step is an equation of its own,
    centered on the page, whatever the length of its left side

    Lines are only lined up at their equals signs, in an ``aligned``,
    where they go on from one another: more right sides of the same left
    side, or the other unknowns that one step gives, ``C_1`` and ``C_2``.
    """
    steps = []
    for line in lines:
        step = steps[-1] if steps else []
        lefts = [_plain(above.left) for above in step]
        if step and (_plain(line.left) == lefts[-1] or (line.named and step[-1].named and not line.note
                                                        and _plain(line.left) not in lefts)):
            step.append(line)
        else:
            steps.append([line])
    written = []
    for step in steps:
        rows = _on_a_page(step)
        if len(rows) == 1:
            written.append("  " + " ".join(filter(None, rows[0])))
        else:
            written.append("  \\begin{aligned}\n" + " \\\\\n".join(f"    {left}{' ' if left else ''}&{right}" for left, right in rows)
                           + "\n  \\end{aligned}")
    return "\\begin{gather}\n" + " \\\\\n".join(written) + "\n\\end{gather}"


def _on_a_page(lines) -> list[tuple]:
    """The rows of `lines`, one step's, each what's before the equals sign
    and what's from there on, with none wider than a page where that can
    be helped

    The widest left side sets the width of its column for every row. Where
    that leaves too little room for the right sides, a long one is written
    in the right column instead, with its right side after it. A left side
    that's the same as the one above it isn't written again. A note that
    has no room after its formula is on the row under it."""
    lefts = [line.left if not above or _plain(above.left) != _plain(line.left) else ""
             for above, line in zip([None, *lines], lines)]
    widths = [printed_width(left) for left in lefts]
    rights = [max(map(printed_width, (line.right, *line.more))) for line in lines]
    column, equals = max(widths, default=0.0), printed_width("=")
    long = set()
    if column + equals + max(rights, default=0.0) > PAGE:
        long = {index for index, width in enumerate(widths) if width > PAGE/4}
        column = max((width for index, width in enumerate(widths) if index not in long), default=0.0)
    rows = []
    for index, (line, left, width) in enumerate(zip(lines, lefts, widths)):
        end = column + equals + printed_width(line.right)
        if index not in long:
            rows.append((left, f"= {line.right}"))
        elif end + width <= PAGE:
            rows.append(("", f"{left} = {line.right}"))
            end += width
        else:
            rows += [("", left), ("", f"\\quad = {line.right}")]
        if line.note and end + printed_width(f"\\qquad {line.note}") <= PAGE:
            rows[-1] = (rows[-1][0], f"{rows[-1][1]} \\qquad {line.note}")
        elif line.note:
            rows.append(("", f"\\qquad {line.note}"))
        rows.extend(("", f"= {more}") for more in line.more)
    return rows


def expressions_latex(expressions: list, names: dict, name_latex: Callable, mul_symbol: str = "dot",
                      d: str = "\\mathrm{d}", significant_figures: int = 5) -> list:
    """Each of `expressions` as LaTeX, written as a step's side is

    :param names: symbol -> the name it stands for
    :param name_latex: a name's LaTeX, in its style
    """
    import sympy

    lines = written_lines(Derivation([Row(sympy.Integer(0), expression) for expression in expressions], names),
                          name_latex, mul_symbol, d, significant_figures)
    return [line.right for line in lines]


def _zero_limits(values, others, limits) -> dict:
    """The names that are 0 and only in the `limits` of integrals, not in
    the expressions `others`: written as 0 once a limit is put in, as by
    hand (``t_0 = 0``)"""
    elsewhere = set().union(*(e.free_symbols for e in others)) if others else set()
    in_limits = set().union(*(e.free_symbols for e in limits)) if limits else set()
    return {s: 0 for s in in_limits - elsewhere if values.get(s) == 0}


def _integral_calls(tree, value_of) -> list:
    """The ``kj.Integral(f, (t, a, b))`` calls in `tree`; `value_of`
    gives a node's value"""
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords
                and isinstance(node.args[1], ast.Tuple) and len(node.args[1].elts) == 3
                and isinstance(node.args[1].elts[0], ast.Name)):
            try:
                if value_of(node.func) is _calculus.Integral:
                    found.append(node)
            except Exception:
                continue
    return found


def equation_steps(block: Block, namespace: dict[str, Any], registry: Registry, known: dict[str, SolvedFunction],
                   values: dict[str, Quantity], timed: Callable) -> Derivation:
    """The steps of solved `block`, equations with an integral in them:
    each integral worked out in symbols, and the unknowns' solution from
    that, if sympy finds the one the solver did

    :param values: what the solver found, name -> value
    :raises OutOfTime: if they take longer than `timed` allows
    :raises NotWritten: if no step can be written with symbols
    """
    import sympy

    reading = _Reading(namespace, known)
    try:
        with reading.reading([], registry):
            integrals, sides = [], []
            for rel in block.relations:
                for node in _integral_calls(ast.Expression(ast.Tuple([rel.lhs, rel.rhs], ast.Load())),
                                            lambda n, rel=rel: eval(  # noqa: S307  (the cell's own name)
                                                compile(ast.Expression(n), "<steps>", "eval"),
                                                dict(namespace), dict(rel.bindings))):
                    variable = rel.bindings.get(node.args[1].elts[0].id)
                    if not _calculus.is_variable(variable):
                        raise NotWritten("an integral's variable isn't one made with kj.Variable")
                    f, low, high = (reading.part(part, rel) for part in (node.args[0], *node.args[1].elts[1:]))
                    integrals.append((_calculus._variable_parts(variable)[0],
                                      *(_clean(sympy.sympify(_base_magnitude(v))) for v in (f, low, high))))
                sides.append(reading.sides(rel))
    except NotWritten:
        raise
    except Exception as error:
        raise NotWritten(f"a side couldn't be read with symbols: {error}") from None
    if not integrals:
        raise NotWritten("no integral")
    unknowns = {s: name for s, name in reading.unknowns.items()
                if any(s in (a - b).free_symbols for a, b in sides)}
    numbers = dict(reading.values)
    try:
        numbers.update((s, float(_base_magnitude(values[name]))) for s, name in unknowns.items())
    except (KeyError, TypeError, ValueError):
        raise NotWritten("an unknown with no value") from None

    zero = _zero_limits(reading.values, [f for _, f, _, _ in integrals],
                        [limit for _, _, a, b in integrals for limit in (a, b)])

    def work():
        rows = []
        for x, integrand, a, b in integrals:
            antiderivative = sympy.integrate(integrand, x)
            if antiderivative.has(sympy.Integral):
                return {"why": "no antiderivative"}
            antiderivative = _tidy(antiderivative, x)
            result = _tidy(antiderivative.subs(x, b.subs(zero)) - antiderivative.subs(x, a.subs(zero)))
            whole = sympy.Integral(integrand, (x, a, b))
            if not _close(_numbers(result, numbers), _numbers(whole.subs(numbers), {})):
                return {"why": "the steps don't give an integral's value"}
            rows.append(_definite(whole, antiderivative, result))
        symbols = list(unknowns)
        if len(symbols) == len(sides) <= 2:
            residuals = [(a - b).subs(zero).doit() for a, b in sides]
            if not any(r.has(sympy.Integral) for r in residuals):
                for solution in sympy.solve(residuals, symbols, dict=True):
                    try:
                        if all(s in solution and _close(_numbers(solution[s], reading.values), numbers[s])
                               for s in symbols):
                            rows.extend(Row(s, _tidy(solution[s])) for s in symbols
                                        if solution[s].free_symbols)
                            break
                    except (TypeError, ValueError):
                        continue
        return {"rows": rows}

    outcome = timed(work)
    if outcome is None:
        raise OutOfTime("no steps within the time limit")
    if "error" in outcome or "why" in outcome:
        raise NotWritten(str(outcome.get("why") or outcome["error"]))
    names = dict(reading.names)
    names.update(unknowns)
    return Derivation(outcome["rows"], names, None)


def integral_stages(derivation: Derivation, name_latex: Callable, value_latex: Callable, mul_symbol: str = "dot",
                    d: str = "\\mathrm{d}", significant_figures: int = 5) -> tuple:
    """An integral's steps (:func:`integral_steps`) as LaTeX: a list of
    its forms in symbols (its constants in front of it, if it has any; its
    antiderivative between the limits; that worked out), and the last of
    them with the values of its names put in

    :param value_latex: a name's value as LaTeX
    """
    import sympy

    row = derivation.rows[0]
    result = row.chain[-1]
    in_symbols = [line.right for line in written_lines(
        Derivation([Row(sympy.Integer(0), side) for side in (row.rhs, *row.chain)], derivation.names,
                   derivation.variable), name_latex, mul_symbol, d, significant_figures)]
    # a value under an exponent, or below zero, in parentheses
    bases = {p.base for p in result.atoms(sympy.Pow) if p.base.is_Symbol and not (
        p.exp.is_Rational and abs(p.exp.p) == 1)}
    wrapped = {derivation.names[s] for s in derivation.names
               if s in bases or derivation.values.get(s, 0) < 0}

    def shown(name):
        text = value_latex(name).strip()
        return f"\\left( {text} \\right)" if name in wrapped else text

    with_values = written_lines(Derivation([Row(sympy.Integer(0), result)], derivation.names, derivation.variable),
                                shown, mul_symbol, d, significant_figures)[0].right
    return in_symbols, with_values
