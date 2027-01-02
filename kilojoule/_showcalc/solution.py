"""
    solution
    ~~~~~~~~
    A solved group of equations written out as a person would write its
    solution: each unknown alone on the left,
    equal to an expression of the names its equations read, then that
    expression with their values, then its value::

        T_2 = T_1 + h/c_p = 300 K + (100 kJ/kg)/(1.005 kJ/kg/K) = 399.5 K

    The solver itself works with numbers: an equation's residual has the
    known values put in, in base units (:mod:`.solver`). So the expression
    is worked out again here, from the equations as they were written,
    with every name a symbol and no units: sympy solves them for the
    unknowns, and the root that gives the values the solver found, with
    the known values put in, is the one written. The symbols are real and
    nothing more: told that a mass is positive, sympy splits a root into
    one for each factor, which isn't how the solution is written by hand.
    If the equations use
    something that can't be a symbol (a property lookup or a formula with
    an unknown in it, a matrix), or no root gives the solver's values,
    nothing is written (:class:`NotWritten`), and the report shows the
    values as it did.
"""

from __future__ import annotations

import ast
import numbers
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from .. import _complex
from ..units import is_absolute_temperature, is_offset_temperature

if TYPE_CHECKING:
    from .solver import Block, Variable

__all__ = ["NotWritten", "Written", "written"]


#: the most unknowns a group can have for its solution to be written
#: out: with more, each one's expression is too long to read
MOST = 3
#: the highest degree of an equation, in its unknowns, whose solution is written out
HIGHEST = 2


class NotWritten(Exception):
    """The solution can't be written with symbols"""


@dataclass
class Written:
    """A group's solution, written out"""

    rows: dict
    """unknown's name -> its solution's LaTeX stages before its value:
    with symbols, then with their values; fewer where they'd say the
    same, none for a solution that is only a number"""
    relations: list = field(default_factory=list)
    """the relations it's the solution of"""


#: what a call can be, by the function's name
def _functions():
    import sympy

    return {
        "sqrt": sympy.sqrt, "exp": sympy.exp, "log": sympy.log, "ln": sympy.log,
        "log10": lambda x: sympy.log(x, 10), "log2": lambda x: sympy.log(x, 2),
        "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
        "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan,
        "arcsin": sympy.asin, "arccos": sympy.acos, "arctan": sympy.atan,
        "sinh": sympy.sinh, "cosh": sympy.cosh, "tanh": sympy.tanh,
        "abs": sympy.Abs,
    }


#: the modules a function may be an attribute of: ``math.sqrt``, ``np.exp``
_MODULES = ("math", "numpy")


def _base(value) -> float | complex:
    """`value` as a number, a quantity in base units, as the solver's
    residuals have it"""
    if hasattr(value, "to_base_units"):
        value = value.to_base_units().magnitude
    if isinstance(value, bool) or not isinstance(value, numbers.Complex):
        raise NotWritten("a value that isn't a number")
    return _complex.number(value)


def _is_value(value) -> bool:
    """Whether `value` is a number, or a quantity that is one"""
    magnitude = getattr(value, "magnitude", value)
    return isinstance(magnitude, numbers.Complex) and not isinstance(magnitude, bool)


def _is_unit(value) -> bool:
    """Whether `value` is a unit (``kJ``), or the class a quantity is made
    with (``Quantity``)"""
    import pint

    return isinstance(value, pint.Unit) or (isinstance(value, type) and issubclass(value, pint.Quantity))


class _Writer:
    """The equations of a group as sympy expressions of symbols, one for
    each name"""

    def __init__(self, variables, namespace):
        import sympy

        self.namespace = namespace
        self.bindings = {}
        self.unknowns = {str(v.name): sympy.Symbol(f"kjunknown{i}", **{"complex" if v.complex else "real": True})
                         for i, v in enumerate(variables)}
        self.known = {}    # symbol -> (latex, value)
        #: the symbol of each temperature in °C or °F that a formula takes as an absolute one -> in "K" or "degR"
        self.absolute = {}
        self.written = set()  # the symbols of values written in the equations: 100*kJ/kg
        self._named = {}   # name -> symbol
        self._functions = _functions()

    # ------------------------------------------------------------ values

    def _lookup(self, name):
        if name in self.bindings:
            return self.bindings[name]
        if name in self.namespace:
            return self.namespace[name]
        import builtins

        if hasattr(builtins, name):
            return getattr(builtins, name)
        raise NotWritten(f"{name} has no value")

    def _evaluate(self, node):
        code = compile(ast.Expression(node), "<solution>", "eval")
        try:
            return eval(code, dict(self.namespace), dict(self.bindings))  # noqa: S307  (the cell's own expression)
        except Exception as error:
            raise NotWritten(f"{ast.unparse(node)} couldn't be evaluated: {error}") from None

    def _symbol(self, name, latex, value):
        """The symbol of known `name` (one for each), shown as `latex`"""
        import sympy

        if name not in self._named:
            if not _is_value(value):
                raise NotWritten(f"{name} isn't a number")
            kind = "complex" if _complex.is_complex(_base(value)) else "real"
            symbol = sympy.Symbol(f"kjknown{len(self._named)}", **{kind: True})
            self._named[name] = symbol
            self.known[symbol] = (latex, value)
        return self._named[name]

    # --------------------------------------------------------- the reading

    def _has_unknown(self, node) -> bool:
        for part in ast.walk(node):
            if isinstance(part, ast.Name) and part.id in self.unknowns:
                return True
            if isinstance(part, ast.Subscript) and self._entry(part) in self.unknowns:
                return True
        return False

    def _entry(self, node):
        """The registry's name for table entry `node`, ``T[2]``, or
        ``None`` if it isn't a name's entry"""
        if not isinstance(node.value, ast.Name):
            return None
        try:
            index = ast.literal_eval(node.slice)
        except (ValueError, TypeError, SyntaxError):
            try:
                index = self._evaluate(node.slice)
            except NotWritten:
                return None
        return f"{node.value.id}[{index!r}]"

    def _literal(self, node) -> bool:
        """Whether `node` is a value written with its units, ``100*kJ/kg``
        or ``Quantity(100, 'kJ/kg')``: numbers and units only"""
        units = False
        for part in ast.walk(node):
            if isinstance(part, ast.Name):
                try:
                    value = self._lookup(part.id)
                except NotWritten:
                    return False
                if not _is_unit(value):
                    return False
                units = True
            elif not isinstance(part, (ast.Constant, ast.BinOp, ast.UnaryOp, ast.Call, ast.operator, ast.unaryop,
                                       ast.expr_context, ast.keyword)):
                return False
        return units

    def _atom(self, node, numeric_to_string):
        """A part with no unknown that isn't a name: one symbol, shown as
        its value"""
        value = self._evaluate(node)
        symbol = self._symbol(ast.unparse(node), numeric_to_string(value).strip(), value)
        self.written.add(symbol)
        return symbol

    def _converted(self, node):
        """The name or table entry `node` converts to an absolute
        temperature, ``T_L`` of ``T_L.to('K')``, as a formula takes one in
        °C, or ``None``"""
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name() | ast.Subscript() as name, attr="to"),
                          args=[ast.Constant(value="K" | "degR")], keywords=[]):
                known = isinstance(name, ast.Name) or self._entry(name) is not None
                return name if known else None
        return None

    def values_in(self, expression) -> dict:
        """The value to show for each symbol of `expression`. With a
        temperature in °C that a formula takes as an absolute one, all of
        them are in °C where they're only added and subtracted,
        ``T_inf + q/(h A)``, and absolute where one is multiplied, divided
        or raised to a power, or met by one in K."""
        import sympy

        values = {symbol: value for symbol, (_, value) in self.known.items()}
        units = {self.absolute[symbol] for symbol in expression.free_symbols if symbol in self.absolute}
        if not units:
            return values
        typed = [symbol for symbol in expression.free_symbols if is_offset_temperature(values[symbol])]
        parts = list(sympy.preorder_traversal(expression))
        terms = [term for part in parts if part.is_Add for term in part.args]
        added = all(parts.count(s) == terms.count(s) + terms.count(-s) for s in typed)
        if added and not any(is_absolute_temperature(values[symbol]) for symbol in expression.free_symbols):
            return values
        absolute = "degR" if units == {"degR"} else "K"
        return {**values, **{symbol: values[symbol].to(absolute) for symbol in typed}}

    def expression(self, node, name_latex, numeric_to_string):
        """`node` as a sympy expression"""
        import sympy

        def read(node):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, complex):  # 2j
                    return sympy.nsimplify(node.value.imag)*sympy.I
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise NotWritten("a constant that isn't a number")
                return sympy.Integer(node.value) if isinstance(node.value, int) else sympy.Float(repr(node.value))
            if self._literal(node):
                return self._atom(node, numeric_to_string)
            if isinstance(node, ast.Name):
                if node.id in self.unknowns:
                    return self.unknowns[node.id]
                return self._symbol(node.id, name_latex(node.id), self._lookup(node.id))
            if isinstance(node, ast.Subscript):
                entry = self._entry(node)
                if entry in self.unknowns:
                    return self.unknowns[entry]
                if entry is None or self._has_unknown(node):
                    raise NotWritten("an index with an unknown")
                return self._symbol(entry, name_latex(entry), self._evaluate(node))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                operand = read(node.operand)
                return -operand if isinstance(node.op, ast.USub) else operand
            if isinstance(node, ast.BinOp):
                left, right = read(node.left), read(node.right)
                match node.op:
                    case ast.Add():
                        return left + right
                    case ast.Sub():
                        return left - right
                    case ast.Mult():
                        return left*right
                    case ast.Div():
                        return left/right
                    case ast.Pow():
                        return left**right
                raise NotWritten("an operator that isn't arithmetic")
            converted = self._converted(node)
            if converted is not None:
                name = converted.id if isinstance(converted, ast.Name) else self._entry(converted)
                if name in self.unknowns:
                    return self.unknowns[name]
                symbol = self._symbol(name, name_latex(name), self._evaluate(converted))
                if is_offset_temperature(self.known[symbol][1]):
                    self.absolute[symbol] = node.args[0].value
                return symbol
            if not self._has_unknown(node):
                return self._atom(node, numeric_to_string)  # a known call or attribute: its value
            if isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1:
                function = self._function(node.func)
                if function is not None:
                    return function(read(node.args[0]))
            raise NotWritten(f"{ast.unparse(node)} can't be a symbol")

        return read(node)

    def _function(self, func):
        """The sympy function of a call's `func`, or ``None``"""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module = getattr(self.namespace.get(func.value.id), "__name__", "")
            if module not in _MODULES:
                return None
            name = func.attr
        else:
            return None
        found = self._functions.get(name)
        if found is None:
            return None
        if isinstance(func, ast.Name):
            # the name must be the function it reads as, not the user's own
            try:
                value = self._lookup(name)
            except NotWritten:
                return None
            if getattr(value, "__name__", name) not in (name, "absolute", "log", "arcsin", "arccos", "arctan"):
                return None
        return found


def _tidy(expression):
    """`expression` as it would be written: ``T_L/(1 - eta)``, not
    ``-T_L/(eta - 1)``"""
    import sympy

    # the form with fewer operations: T_1 + h/c_p, not (h + c_p T_1)/c_p
    expanded = sympy.expand(expression)
    if sympy.count_ops(expanded) < sympy.count_ops(expression):
        expression = expanded
    numerator, denominator = sympy.fraction(expression)
    if denominator.is_Add and numerator.could_extract_minus_sign():
        below = sum(1 for term in denominator.args if term.could_extract_minus_sign())
        if len(denominator.args) - below < 1 + below:  # fewer minus signs with both turned over
            return sympy.Mul(-numerator, sympy.Pow(-denominator, -1))
    return expression


def _latex(expression, names, mul_symbol) -> str:
    """`expression` as LaTeX, a sum's subtracted terms after its others:
    ``T_i - Q/(h A)``, not ``-Q/(h A) + T_i``"""
    from sympy.printing.latex import LatexPrinter

    class Printer(LatexPrinter):
        def _as_ordered_terms(self, expr, order=None):
            return sorted(super()._as_ordered_terms(expr, order=order), key=lambda t: t.could_extract_minus_sign())

    settings = {"symbol_names": names, "mul_symbol": mul_symbol, **_complex.printer_settings()}
    return _complex.with_kilojoule_names(Printer(settings).doprint(expression))


def _root(exponent) -> bool:
    """Whether a power with `exponent` is drawn as a root, or under a
    fraction's bar: its base needs no parentheses"""
    return exponent.is_Rational and abs(exponent.p) == 1


def _degree(residual, symbols) -> int:
    """The degree of `residual` in the unknowns `symbols` once it's over one
    denominator. 0 if it isn't a polynomial in them (sympy decides then), and
    if only one of its terms has an unknown (``T**4 == c`` is a root to take)"""
    import sympy

    try:
        numerator = sympy.fraction(sympy.together(residual))[0]
        polynomial = sympy.Poly(numerator, *symbols)
    except (sympy.PolynomialError, sympy.GeneratorsNeeded, sympy.CoercionFailed):
        return 0
    if sum(1 for powers in polynomial.monoms() if any(powers)) < 2:
        return 0
    return polynomial.total_degree()


def _close(a, b) -> bool:
    return abs(a - b) <= 1e-6*max(abs(a), abs(b))


def written(block: Block, variables: list[Variable | None], namespace: dict[str, Any], name_latex: Callable,
            numeric_to_string: Callable, mul_symbol: str = "dot", timed: Callable | None = None) -> Written:
    """The solution of solved `block`, written out

    :param block: a solved :class:`~kilojoule._showcalc.solver.Block`
    :param variables: its :class:`~kilojoule._showcalc.solver.Variable`\\ s
    :param name_latex: a name's LaTeX, in its style
    :param numeric_to_string: a value's LaTeX
    :param mul_symbol: sympy's name for the multiplication sign
    :param timed: runs sympy's solve within the solver's time limit:
        ``timed(work)`` gives ``work()``'s result, or ``None`` past it
    :returns: a :class:`Written`
    :raises NotWritten: if it can't be written with symbols
    """
    import sympy

    relations = [rel.whole for rel in block.relations]
    if any(rel.parent is not None for rel in block.relations) or block.group is not None:
        raise NotWritten("a matrix equation, or an unknown function")
    if any(rel.lhs is None or rel.rhs is None or rel.op is not None for rel in relations):
        raise NotWritten("an equation without two sides")
    if any(v is None for v in variables) or len(relations) != len(variables):
        raise NotWritten("not one equation for each unknown")
    if len(variables) > MOST:
        raise NotWritten("too many unknowns to write each one's solution out")
    writer = _Writer(variables, namespace)
    residuals = []
    for rel in relations:
        writer.bindings = rel.bindings
        residuals.append(writer.expression(rel.lhs, name_latex, numeric_to_string)
                         - writer.expression(rel.rhs, name_latex, numeric_to_string))
    symbols = [writer.unknowns[str(v.name)] for v in variables]
    if any(_degree(residual, symbols) > HIGHEST for residual in residuals):
        # a cubic's or quartic's roots fill the page, and sympy can spend the
        # whole time limit on them (which then slows the solver's next group)
        raise NotWritten("an equation of too high a degree to write its solution out")

    def work():
        return {"solutions": sympy.solve(residuals, symbols, dict=True)}

    try:
        outcome = work() if timed is None else timed(work)
    except Exception as error:  # sympy raises many kinds
        raise NotWritten(f"sympy couldn't solve it: {error}") from None
    if outcome is None or "solutions" not in outcome:
        raise NotWritten("no symbolic solution in time")
    values = {symbol: _base(value) for symbol, (_, value) in writer.known.items()}
    wanted = [_base(block.values[v.name]) for v in variables]
    chosen = None
    for solution in outcome["solutions"]:
        if any(s not in solution for s in symbols):
            continue
        try:
            found = [complex(solution[s].subs(values).evalf()) for s in symbols]
        except (TypeError, ValueError):
            continue
        if all(_close(f, w) if v.complex else abs(f.imag) < 1e-9*max(abs(f.real), 1) and _close(f.real, w)
               for v, f, w in zip(variables, found, wanted)):
            chosen = solution
            break
    if chosen is None:
        raise NotWritten("no root gives the solver's values")

    from ..display import as_operand

    names = {symbol: latex for symbol, (latex, _) in writer.known.items()}
    rows = {}
    for variable, symbol in zip(variables, symbols):
        expression = _tidy(chosen[symbol])
        if expression.free_symbols - set(writer.known):
            raise NotWritten("an unknown is left in the solution")
        if not expression.free_symbols or expression in writer.written:
            rows[variable.name] = ()  # only a number, or a value the equation gives: its value says it
            continue
        if expression.is_Symbol:
            rows[variable.name] = (names[expression],)  # x = y: y's value is x's
            continue
        # a value under an exponent, or below zero, in parentheses
        bases = {p.base for p in expression.atoms(sympy.Pow) if p.base.is_Symbol and not _root(p.exp)}
        shown = {}
        for known, value in writer.values_in(expression).items():
            with as_operand():  # a value substituted: with its ± only where those have theirs
                text = numeric_to_string(value).strip()
            negative = not _complex.is_complex(values[known]) and values[known] < 0
            if known in bases or negative or text.startswith("-"):  # -5 °C, though 268 K
                text = f"\\left( {text} \\right)"
            shown[known] = text
        stages = [_latex(expression, names, mul_symbol),
                  _latex(expression, shown, mul_symbol)]
        # a value written in the equation (q == 100*kJ/kg) reads the same both ways
        rows[variable.name] = tuple(dict.fromkeys(stages))
    return Written(rows, relations)
