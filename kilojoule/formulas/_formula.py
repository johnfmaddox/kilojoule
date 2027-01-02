"""The :class:`Formula` object: one ready-made equation with what's known
about it

A formula is an equation written in kiloJoule's equation grammar, two
sides with an ``=`` between them, plus its metadata: where it comes from,
what it assumes, where it holds, and coefficients that depend on the
conditions (its cases). It can be shown, rearranged, evaluated for any of
its symbols, checked against its range, and copied out as plain Python.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import copy
import contextvars
import difflib
import functools
import io
import keyword
import logging
import math
import numbers
import os
import re
import sys
import textwrap
import tokenize
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from collections.abc import Iterator

from . import _accuracy, _charts, _figures, _texts
from .. import _broadcast, _math
from .. import _uncertainty as _package
from .._uncertainty import _core as _uncertainty, _digits, _symbolic as _expressions
from ..references import _libraries, _sources
from . import _compressible, _exchangers, _spreading, _transient, _tube_banks, _view_factors
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .._showcalc.calculus import SolvedFunction
    from ..display import Equation
    from ..references import Reference
    from ..units import Quantity
    from ._charts import Charts
    from ._figures import Figures

logger = logging.getLogger(__name__)

#: this many trials of an uncertainty or more are solved for together, not one at a time
_TOGETHER = 50

#: the formula file format this version reads
SCHEMA = 1

#: what a formula can be; metadata, not a subclass
KINDS = ("law", "definition", "correlation", "model")

#: functions an equation may call: name -> numpy (evaluate), sympy name
#: (rearrange) and math name (copied code)
FUNCTIONS = {
    "log": (np.log, "log", "log"),
    "ln": (np.log, "log", "log"),
    "log10": (np.log10, "log10", "log10"),
    "exp": (np.exp, "exp", "exp"),
    "sqrt": (np.sqrt, "sqrt", "sqrt"),
    "sin": (np.sin, "sin", "sin"),
    "cos": (np.cos, "cos", "cos"),
    "tan": (np.tan, "tan", "tan"),
    "arcsin": (np.arcsin, "asin", "asin"),
    "arccos": (np.arccos, "acos", "acos"),
    "arctan": (np.arctan, "atan", "atan"),
    "arcsinh": (np.arcsinh, "asinh", "asinh"),
    "arccosh": (np.arccosh, "acosh", "acosh"),
    "arctanh": (np.arctanh, "atanh", "atanh"),
    "sinh": (np.sinh, "sinh", "sinh"),
    "cosh": (np.cosh, "cosh", "cosh"),
    "tanh": (np.tanh, "tanh", "tanh"),
    "abs": (abs, "Abs", "abs"),
    # kiloJoule's own (from kilojoule.symbols import * gives them): sympy
    # and copied code reach them as SPECIAL_FUNCTIONS says
    "I_0": (_math.I_0, None, None),
    "I_1": (_math.I_1, None, None),
    "I_2": (_math.I_2, None, None),
    "K_0": (_math.K_0, None, None),
    "K_1": (_math.K_1, None, None),
    "J_0": (_math.J_0, None, None),
    "J_1": (_math.J_1, None, None),
    "Y_0": (_math.Y_0, None, None),
    "Y_1": (_math.Y_1, None, None),
    "erf": (_math.erf, "erf", "erf"),
    "erfc": (_math.erfc, "erfc", "erfc"),
    "erfinv": (_math.erfinv, None, None),
    "ierfc": (_math.ierfc, None, None),
    "Gamma": (_math.Gamma, None, None),
    "exp1": (_math.exp1, None, None),
    "blackbody_fraction": (_math.blackbody_fraction, None, None),
    # the exact series of transient conduction (kilojoule.formulas._transient): in
    # the grammar only, not star-exported
    **{name: (function, None, None) for name, function in _transient.FUNCTIONS.items()},
    "erfcx": (_transient.erfcx, None, None),
    # the series of thermal spreading resistance and the complete elliptic
    # integrals (kilojoule.formulas._spreading), likewise
    **{name: (function, None, None) for name, function in _spreading.FUNCTIONS.items()},
    "ellipk": (_spreading.ellipk, None, None),
    "ellipe": (_spreading.ellipe, None, None),
    # the sums of the view factors between rectangles (kilojoule.formulas._view_factors)
    **{name: (function, None, None) for name, function in _view_factors.FUNCTIONS.items()},
    # heat exchangers: the series of cross flow with neither fluid mixed, shells with any number of tube
    # passes, a regenerator, and a wall that conducts along its length (kilojoule.formulas._exchangers)
    **{name: (function, None, None) for name, function in _exchangers.FUNCTIONS.items()},
    # the shock on a cone, from the Taylor-Maccoll equation (kilojoule.formulas._compressible)
    **{name: (function, None, None) for name, function in _compressible.FUNCTIONS.items()},
    # the charts of a tube bank's pressure drop (kilojoule.formulas._tube_banks)
    **{name: (function, None, None) for name, function in _tube_banks.FUNCTIONS.items()},
}

#: the functions sympy and copied code don't spell as Python's math does:
#: name -> (sympy function, its order or None), or a function of the sympy
#: module that builds it, and the lines copied code imports it with
SPECIAL_FUNCTIONS = {
    "I_0": (("besseli", 0), "from scipy.special import i0 as I_0"),
    "I_1": (("besseli", 1), "from scipy.special import i1 as I_1"),
    "I_2": (("besseli", 2), "from scipy.special import iv\n\n\ndef I_2(x):\n    return iv(2, x)\n\n"),
    "K_0": (("besselk", 0), "from scipy.special import k0 as K_0"),
    "K_1": (("besselk", 1), "from scipy.special import k1 as K_1"),
    "J_0": (("besselj", 0), "from scipy.special import j0 as J_0"),
    "J_1": (("besselj", 1), "from scipy.special import j1 as J_1"),
    "Y_0": (("bessely", 0), "from scipy.special import y0 as Y_0"),
    "Y_1": (("bessely", 1), "from scipy.special import y1 as Y_1"),
    "erfinv": (("erfinv", None), "from scipy.special import erfinv"),
    "Gamma": (("gamma", None), "from scipy.special import gamma as Gamma"),
    "exp1": (("expint", 1), "from scipy.special import exp1"),
    # no sympy function: written out, exp(-x²)/√π - x erfc(x)
    "ierfc": (lambda sympy: lambda x: sympy.exp(-x**2)/sympy.sqrt(sympy.pi) - x*sympy.erfc(x),
              "from scipy.special import erfc as _erfc\nimport numpy as _np\n\n\n"
              "def ierfc(x):\n    return _np.exp(-x**2)/_np.sqrt(_np.pi) - x*_erfc(x)\n\n"),
    # no sympy function: one of its own that evaluates numerically, of λT
    # in μm·K, and copied code sums Planck's series
    "blackbody_fraction": (
        lambda sympy: _implemented("blackbody_fraction", _math.blackbody_fraction),
        "import numpy as _np\n\n\n"
        "def blackbody_fraction(lambda_T):\n"
        "    \"\"\"F(0 to lambda) of a blackbody, lambda_T in micrometer K\"\"\"\n"
        "    if lambda_T <= 0:\n"
        "        return 0.0\n"
        "    x = 14387.768775/lambda_T\n"
        "    n = _np.arange(1, 2001)\n"
        "    return 15/_np.pi**4*_np.sum(_np.exp(-n*x)/n*(x**3 + 3*x**2/n + 6*x/n**2 + 6/n**3))\n\n"),
    # no sympy function: each evaluates numerically, and copied code
    # sums the series as kilojoule.formulas._transient does
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _transient.CODE)
       for name, function in _transient.FUNCTIONS.items()},
    # exp(x**2) erfc(x), written out for sympy
    "erfcx": (lambda sympy: lambda x: sympy.exp(x**2)*sympy.erfc(x), "from scipy.special import erfcx"),
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _spreading.CODE)
       for name, function in _spreading.FUNCTIONS.items()},
    # both of the parameter m = k**2, as sympy's are
    "ellipk": (lambda sympy: sympy.elliptic_k, "from scipy.special import ellipk"),
    "ellipe": (lambda sympy: sympy.elliptic_e, "from scipy.special import ellipe"),
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _view_factors.CODE)
       for name, function in _view_factors.FUNCTIONS.items()},
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _exchangers.CODES[name])
       for name, function in _exchangers.FUNCTIONS.items()},
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _compressible.CODE)
       for name, function in _compressible.FUNCTIONS.items()},
    **{name: (lambda sympy, name=name, function=function: _implemented(name, function), _tube_banks.CODES[name])
       for name, function in _tube_banks.FUNCTIONS.items()},
}


def _implemented(name, function):
    """A sympy function `name` that sympy can't simplify but evaluates
    numerically as `function` does"""
    from sympy.utilities.lambdify import implemented_function

    return implemented_function(name, function)


#: names an equation may use without declaring them
BUILTIN_CONSTANTS = {"pi": math.pi}

#: keyword arguments of Equation(formula, ...) and of evaluate(): a
#: symbol or an option can't be named like one of them
RESERVED = frozenset({
    "show", "box", "emph", "hide", "label", "namespace", "tex_before", "tex_after",
    "tex_symbolic", "note", "bounds", "self", "condition", "equation", "solve",
})

#: the fields a formula file or Formula(...) takes
FIELDS = (
    "schema", "name", "kind", "description", "equation", "output", "display", "note",
    "instructions", "assumptions", "range", "references", "applies_to", "symbols", "constants",
    "intermediates", "options", "cases", "function_of", "examples", "aliases", "see_also", "figures",
    "charts", "uncertainty",
)
_SYMBOL_FIELDS = ("quantity", "description", "units", "latex", "positive", "default")
_REFERENCE_FIELDS = ("key", "where")
_EXAMPLE_FIELDS = ("given", "expect", "tolerance", "note")
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")

#: names a formula file may use for a field by mistake -> the field's name, for the message
RENAMED = {"valid": "range", "variants": "see_also", "facets": "applies_to"}


def unknown_fields(extra: set[str]) -> str:
    """The end of a message refusing the fields `extra`: the field's name
    for one in :data:`RENAMED`, and for any other, that the file may be
    for a newer kiloJoule. Schema 1 only gains fields, so a file that uses one
    added later is refused by an older kiloJoule, which can't tell it
    from a misspelling."""
    from .. import __version__

    extra = sorted(extra)
    hints = [f"{old} is now {RENAMED[old]}" for old in extra if old in RENAMED]
    if any(name not in RENAMED for name in extra):
        hints.append(f"if it was written for a newer kiloJoule than this one ({__version__}), "
                     "upgrade kiloJoule to read it")
    return "; " + "; ".join(hints)


class FormulaError(ValueError):
    """The error for a formula that isn't defined right: a field that's
    missing or of the wrong kind, an equation that can't be read, a symbol
    that isn't declared::

        kj.Formula("newton_cooling", name="Newton's law of cooling", kind="law",
                   equation="q = h*A_s*(T_s - T_inf)", output="q",
                   symbols={"q": {"units": "W"}, "h": {"units": "W/m^2/K"}, "A_s": {"units": "m^2"},
                            "T_s": {"units": "K"}})
        # FormulaError: formula 'newton_cooling': the equation uses T_inf, which isn't declared; list
        # each symbol under [symbols], a constant under [constants], or a coefficient in [[cases]]

    The message names the formula, or the file it's in, and says what to
    change.
    """


class FormulaRangeWarning(UserWarning):
    """The warning for a formula used outside the range its source states::

        Nu_D = kj.formulas.dittus_boelter(Re_D=5000, Pr=7, process="heating")
        # FormulaRangeWarning: Dittus–Boelter is used outside its range (Re_D >= 1e4): Re_D = 5000

    The value is still worked out. Setting
    ``kj.params["formulas.out_of_range"]`` to ``"ignore"`` turns the
    warning off, and ``"error"`` makes it a :class:`FormulaRangeError`.
    """


class FormulaRangeError(ValueError):
    """The error for a formula used outside its range, when the
    ``formulas.out_of_range`` setting is ``"error"``::

        kj.params["formulas.out_of_range"] = "error"
        kj.formulas.dittus_boelter(Re_D=5000, Pr=7, process="heating")
        # FormulaRangeError: Dittus–Boelter is used outside its range (Re_D >= 1e4): Re_D = 5000

    With the setting as it starts, ``"warn"``, the same call gives a
    value and a :class:`FormulaRangeWarning`.
    """


# ------------------------------------------------------------------ helpers


def _factored(expression):
    """A sympy sum with the symbol several of its terms share taken out,
    when that's shorter: ``eta*(b - a) + a`` for ``eta*b - eta*a + a``"""
    import sympy

    if not expression.is_Add:
        return expression
    forms = [sympy.collect(expression, x) for x in sorted(expression.free_symbols, key=str)]
    return min([expression, *forms], key=sympy.count_ops)


def _unknown_given(given):
    """Whether one of `given`'s values holds an unknown (``Unknown(...)``)"""
    from .._showcalc import unknowns

    return any(unknowns.is_unknown(v) for v in given.values() if not isinstance(v, (str, bool)))


def _quantity(value, units=None):
    """`value` as a Quantity: a number (in `units`, else dimensionless), a
    string such as ``"9.80665 m/s^2"``, or a quantity"""
    from ..units import Quantity

    if isinstance(value, str):
        return Quantity(value)
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        return value
    return Quantity(value, units or "")


def _is_quantity(value):
    return hasattr(value, "magnitude") and hasattr(value, "units")


def _units_text(units):
    """Readable units for a message: ``'dimensionless'`` for none"""
    return f"{units}" if units else "dimensionless"


def _units_markdown(units):
    """Units for a table of symbols, as math: ``$\\mathrm{W/m^{2}/K}$``, or a dash for none"""
    return f"${_texts.units_latex(str(units))}$" if units else "—"


def _did_you_mean(name, choices):
    close = difflib.get_close_matches(name, list(choices), n=1)
    return f" Did you mean {close[0]!r}?" if close else ""


def _plain_number(value):
    """A float that's a whole number as an int (``4e4`` -> ``40000``),
    for display and copied code"""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    return value


def _names(node):
    """The names an expression reads, without the functions it calls"""
    called = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in called}


_ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Load, ast.Call,
    ast.Compare, ast.BoolOp, ast.operator, ast.unaryop, ast.cmpop, ast.boolop,
)


def _parse(text, what, where, compare=False):
    """`text` parsed as an expression of names, numbers, arithmetic and
    :data:`FUNCTIONS` calls (a comparison chain if `compare`)

    :raises FormulaError: for anything else
    """
    if not isinstance(text, str) or not text.strip():
        raise FormulaError(f"{where}: {what} is a non-empty string, not {text!r}")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise FormulaError(f"{where}: {what} {text!r} isn't a Python expression: {error.msg}") from None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise FormulaError(
                f"{where}: {what} {text!r} uses {type(node).__name__}; a formula's expressions "
                "have names, numbers, arithmetic and the functions "
                f"{', '.join(FUNCTIONS)}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords:
                name = ast.unparse(node.func)
                raise FormulaError(
                    f"{where}: {what} {text!r} calls {name}(); a formula may call "
                    f"{', '.join(FUNCTIONS)}{_did_you_mean(name, FUNCTIONS)}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, numbers.Number):
            raise FormulaError(f"{where}: {what} {text!r} has {node.value!r}; only numbers")
    if compare and not _is_condition(tree.body):
        raise FormulaError(f"{where}: {what} {text!r} is a comparison, such as '0.6 <= Pr <= 160', "
                           "or comparisons joined with and ('40 <= Re_D < 1000 and Pr <= 10') "
                           "or with or ('Re_D <= 2300 or Re_D >= 4000'), not both")
    if not compare and isinstance(tree.body, (ast.Compare, ast.BoolOp)):
        raise FormulaError(f"{where}: {what} {text!r} is a comparison; an equation's sides aren't")
    return tree.body


def _is_condition(node):
    """A comparison, or comparisons joined with ``and`` or with ``or``"""
    if isinstance(node, ast.BoolOp):
        return all(isinstance(v, ast.Compare) for v in node.values)
    return isinstance(node, ast.Compare)


def _comparisons(node):
    """The comparisons a condition joins with ``and`` or ``or`` (itself,
    if one)"""
    return list(node.values) if isinstance(node, ast.BoolOp) else [node]


def _is_or(node):
    return isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)


def rename(text: str, mapping: dict[str, str]) -> str:
    """`text` with each name token in `mapping` replaced, everything else
    as written (spacing, numbers, comments)"""
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    out, last = [], 0
    for tok in tokens:
        if tok.type == tokenize.NAME and tok.string in mapping:
            start = offsets[tok.start[0] - 1] + tok.start[1]
            end = offsets[tok.end[0] - 1] + tok.end[1]
            out.append(text[last:start])
            out.append(mapping[tok.string])
            last = end
    out.append(text[last:])
    return "".join(out)


def _is_atom(text):
    """Whether `text` needs no brackets in place of a name: a name, a
    number, a subscript, an attribute or a call"""
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return False
    return isinstance(node, (ast.Name, ast.Constant, ast.Subscript, ast.Attribute, ast.Call))


def _skip_prefixes():
    """kiloJoule's own folder, so a warning points at the notebook's line"""
    return (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),)


# ------------------------------------------------------------------- parts


@dataclass(frozen=True)
class Symbol:
    """One symbol of a formula

    :param name: its name in the equation, e.g. ``"Re_D"``
    :param quantity: what it is, e.g. ``"Reynolds number"``
    :param description: more about it
    :param units: its units, e.g. ``"W/m^2/K"``; ``""`` for dimensionless
    :param latex: its LaTeX, when its name alone doesn't give it, e.g.
        ``r"\\mathrm{Re}_D"``
    :param positive: always positive, so rearranging can drop the other
        roots
    :param default: its value when a call doesn't give it, as written: a
        number in its units, or a string with units (``"0 m"``); ``None``
        if it has none, so a call must give it
    """

    name: str
    quantity: str = ""
    description: str = ""
    units: str = ""
    latex: str = ""
    positive: bool = False
    default: object = None

    @property
    def label(self) -> str:
        """What it is, for a message or a table: its quantity, else its
        description, else its name"""
        return self.quantity or self.description or self.name


@dataclass(frozen=True)
class Condition:
    """A comparison a formula's values must meet (its ``range``) or
    that picks a case: ``"0.6 <= Pr <= 160"``, or comparisons joined with
    ``and``, ``"40 <= Re_D < 1000 and Pr <= 10"``, or with ``or``,
    ``"Re_D <= 2300 or Re_D >= 4000"``. Numbers are in each symbol's
    declared units."""

    text: str
    node: ast.AST = field(compare=False, repr=False)
    names: frozenset = field(compare=False, repr=False)

    @classmethod
    def parse(cls, text: str, where: str) -> Condition:
        node = _parse(text, "a condition", where, compare=True)
        return cls(text.strip(), node, frozenset(_names(node)))

    def holds(self, magnitudes: dict[str, np.ndarray | float]) -> bool | None:
        """Whether it holds for `magnitudes` (name -> number in its
        declared units), or ``None`` if a name isn't given"""
        if not self.names <= magnitudes.keys():
            return None
        return bool(np.all(self.mask(magnitudes)))

    def mask(self, magnitudes: dict[str, np.ndarray | float]) -> Any:
        """Whether it holds, for each element where `magnitudes` has
        arrays, or ``None`` if a name isn't given"""
        if not self.names <= magnitudes.keys():
            return None
        namespace = {**_NUMPY, **{n: magnitudes[n] for n in self.names}}
        return eval(_elementwise_code(self.text, self.node), {"__builtins__": {}, "_np": np}, namespace)

    def bounds(self, name: str, known: dict[str, float] | None = None) -> tuple[float | None, float | None]:
        """``(low, high)`` this condition gives `name` when it's a chain
        of numbers and `name` alone (``0.4 <= Re_D < 4``), each ``None``
        where open; ``(None, None)`` otherwise, and for comparisons
        joined with ``or``, which leave a gap rather than bound it.
        `known` (name -> number) gives other symbols' values, such as
        defaults: ``Re_D <= Re_cr`` bounds ``Re_D`` once ``Re_cr`` is known"""
        low = high = None
        if _is_or(self.node):
            return low, high
        pairs = []
        for node in _comparisons(self.node):
            operands = [node.left, *node.comparators]
            pairs += [(op, operands[i], operands[i + 1]) for i, op in enumerate(node.ops)]
        for op, a, b in pairs:
            for value, symbol, flipped in ((a, b, False), (b, a, True)):
                if not (isinstance(symbol, ast.Name) and symbol.id == name):
                    continue
                number = _constant(value)
                if number is None and isinstance(value, ast.Name) and known and value.id in known:
                    number = known[value.id]
                if number is None:
                    continue
                less = isinstance(op, (ast.Lt, ast.LtE))
                greater = isinstance(op, (ast.Gt, ast.GtE))
                # number < name: a low bound; name < number: a high one
                if (less and not flipped) or (greater and flipped):
                    low = number if low is None else max(low, number)
                elif (greater and not flipped) or (less and flipped):
                    high = number if high is None else min(high, number)
        return low, high

    def latex(self, latex_names: dict[str, str] | None = None) -> str:
        """The condition as LaTeX, its numbers written plainly; comparisons
        joined with ``and`` separated by commas, with ``or`` by \\text{or}"""
        parts = []
        for comparison in _comparisons(self.node):
            text, powers = _powers_of_ten(comparison)
            parts.append(_render_latex(_tidy(text), {**(latex_names or {}), **powers}))
        return ("\\ \\text{or}\\ " if _is_or(self.node) else ",\\ ").join(parts)


@functools.cache
def _elementwise_code(text, node):
    """A condition's code, comparing arrays element by element: a chain
    (``a <= x < b``) and ``and``/``or`` don't take arrays, so they become
    numpy's logical functions; numbers behave as before"""

    class Elementwise(ast.NodeTransformer):
        @staticmethod
        def call(function, args):
            return ast.Call(func=ast.Attribute(value=ast.Name("_np", ast.Load()), attr=function, ctx=ast.Load()),
                            args=args, keywords=[])

        def visit_Compare(self, n):
            self.generic_visit(n)
            if len(n.ops) == 1:
                return n
            operands = [n.left, *n.comparators]
            pairs = [ast.Compare(left=operands[i], ops=[op], comparators=[operands[i + 1]])
                     for i, op in enumerate(n.ops)]
            return self.reduce("logical_and", pairs)

        def visit_BoolOp(self, n):
            self.generic_visit(n)
            return self.reduce("logical_and" if isinstance(n.op, ast.And) else "logical_or", n.values)

        def reduce(self, function, values):
            result = values[0]
            for value in values[1:]:
                result = self.call(function, [result, value])
            return result

    tree = ast.fix_missing_locations(Elementwise().visit(ast.Expression(copy.deepcopy(node))))
    return compile(tree, f"<condition {text}>", "eval")


def _powers_of_ten(node):
    """`node`'s text with each number of 1e4 or more, or below 1e-3, stood
    in for by a name, and those names' LaTeX (``4 \\times 10^{4}``), so a
    range reads ``10^{4} \\le Ra_L < 10^{7}``"""
    powers = {}

    class Swap(ast.NodeTransformer):
        def visit_Constant(self, n):
            value = n.value
            if (not isinstance(value, numbers.Real) or isinstance(value, bool) or not value
                    or 1e-3 <= abs(value) < 1e4):
                return n
            mantissa, exponent = f"{value:.6e}".split("e")
            mantissa = mantissa.rstrip("0").rstrip(".")
            power = f"10^{{{int(exponent)}}}"
            name = f"__kj_power_{len(powers)}"
            powers[name] = power if mantissa == "1" else f"{mantissa} \\times {power}"
            return ast.Name(id=name, ctx=ast.Load())

    return ast.unparse(Swap().visit(copy.deepcopy(node))), powers


def _constant(node):
    """A number an expression is (``4e4``, ``-1``), or ``None``"""
    if isinstance(node, ast.Constant) and isinstance(node.value, numbers.Number):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _constant(node.operand)
        return -inner if inner is not None else None
    return None


def _tidy(text):
    """`text` with whole floats written as integers (``4e4`` -> ``40000``)"""
    tree = ast.parse(text, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            node.value = _plain_number(node.value)
    return ast.unparse(tree)


@dataclass(frozen=True)
class Case:
    """Coefficients, or an equation of its own, that apply under one
    condition or choice of options

    :param params: the coefficients, name -> value
    :param condition: the :class:`Condition` it applies under, if any
    :param options: the options it applies for, name -> choice
    :param equation: its own equation, ``"lhs = rhs"``, in place of the
        formula's, if it has one
    :param intermediates: quantities its equation is written with, its own
        (or in place of the formula's), name -> ``(expression, parsed)``
    """

    params: dict
    condition: Condition = None
    options: dict = field(default_factory=dict)
    equation: str | None = None
    #: its own equation's sides as text and as parsed, ``()`` if it has none
    sides: tuple = field(default=(), compare=False, repr=False)
    nodes: tuple = field(default=(), compare=False, repr=False)
    intermediates: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def when(self) -> str:
        """When it applies, as written: ``"4000 <= Re_D < 4e4"`` or
        ``"process = cooling"``"""
        parts = [f"{k} = {v}" for k, v in self.options.items()]
        if self.condition is not None:
            parts.insert(0, self.condition.text)
        return ", ".join(parts)

    def describe(self) -> str:
        """``"4000 <= Re_D < 4e4: C = 0.193, m = 0.618"``, or with its
        own equation ``"Re_D <= 2300: f = 64/Re_D"``"""
        parts = [f"{self.sides[0]} = {self.sides[1]}"] if self.sides else []
        parts += [f"{k} = {_format_value(v)}" for k, v in self.params.items()]
        return f"{self.when}: {', '.join(parts)}"


def _format_value(value):
    """A value for a message or a table: ``"2500 W"``, ``"0.193"``"""
    if _is_quantity(value):
        units = f"{value.units:~P}"
        text = _format_value(value.magnitude)
        return f"{text} {units}" if units else text
    if isinstance(value, numbers.Number) and not isinstance(value, bool):
        number = _plain_number(value)
        return _digits.as_text(number, 6) if isinstance(number, float) else f"{number}"
    if isinstance(value, np.ndarray) and value.ndim > 0:
        # [5000, 50000], and past six numbers [1, 2, 3, ..., 98, 99, 100]
        flat = [_format_value(x.item()) for x in value.ravel()]
        if len(flat) > 6:
            flat = [*flat[:3], "...", *flat[-3:]]
        return "[" + ", ".join(flat) + "]"
    return str(value)


#: the formula set whose subsets are textbooks: their ``extends`` apply
#: only to a notebook that names the book (``params["formulas.textbooks"]``)
TEXTBOOKS = "textbooks"


def textbook_of(set_name: str) -> str | None:
    """The book a set belongs to, ``"bergman7"`` for ``textbooks.bergman7``
    (or a subset of it), or ``None`` if it isn't a textbook's"""
    parent, _, rest = (set_name or "").partition(".")
    return rest.split(".")[0] if parent == TEXTBOOKS and rest else None


@dataclass(frozen=True)
class Citation:
    """A formula's source: a :class:`~kilojoule.references.Reference` and
    where in it (``"Eq. (7.52)"``), and the set that added it"""

    key: str
    where: str = ""
    added_by: str = ""
    reference: object = None

    @property
    def short(self) -> str:
        """``"Hilpert (1933), Eq. (2)"``, or the key with a question mark
        when no reference has it"""
        text = self.reference.short if self.reference is not None else f"{self.key}?"
        if self.where:
            text += f", {self.where}"
        if self.added_by:
            text += f" ({self.added_by})"
        return text

    @property
    def parenthetical(self) -> str:
        """As it's cited inside brackets: ``"Hilpert, 1933, Eq. (2)"``"""
        text = self.reference.short if self.reference is not None else f"{self.key}?"
        text = re.sub(r" \(([^()]*)\)$", r", \1", text)
        return f"{text}, {self.where}" if self.where else text


@dataclass(frozen=True)
class Shown:
    """The text around a formula's equation where it's shown, as a report
    writes it: the name introduces the equation, a sentence after it says
    what its variables are, and its uncertainty is a footnote"""

    name: str
    """its name, as Markdown"""
    lead: str
    """its name and source, and its case where that has no values of its
    own to give, which introduce the equation: Markdown, with no
    punctuation at its end"""
    after: str
    """what follows the equation, as Markdown: ``where ... .``, its notes,
    and its cases table when no case is chosen; ``""`` for nothing"""
    footnote: str = ""
    """its uncertainty, as a footnote's text; ``""`` for none"""

    def text(self, mark: str = "") -> tuple[str, str]:
        """``(before, after)``: the lines to put before and after the
        equation, `mark` the footnote's mark"""
        return f"{self.lead}:{mark}", self.after


def _without_author(name, cited):
    """A formula's name without the authors it ends in, ``Flow boiling in
    a tube (Chen)``, when one of its sources, as `cited`, is theirs: the
    source after it says who, so the name needn't. The ending is left
    where it names someone the source doesn't, ``(Lienhard and Dhir)``
    before ``Lienhard, 1987``, or isn't a list of authors at all,
    ``(Stefan tube)``."""
    ending = re.search(r"\s*\(([^()]+)\)$", name)
    if ending is None:
        return name
    words = _NAME_WORD_RE.findall(ending.group(1))
    surnames = [word for word in words if word[0].isupper()]
    if not surnames or any(word.rstrip(".") not in ("and", "et", "al") for word in words if not word[0].isupper()):
        return name
    for source in cited:
        authors = _NAME_WORD_RE.findall(source.split(",")[0])
        others = "al." in authors or "al" in authors
        if authors and authors[0] == surnames[0] and (others or all(s in authors for s in surnames)):
            return name[:ending.start()]
    return name


#: a word of a list of authors: a surname, which can have a hyphen, or "and", "et", "al."
_NAME_WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*\.?")


def _value_latex(value):
    """A value for math: ``0.193``, or with its units upright,
    ``9.80665\\ \\mathrm{m/s^{2}}``"""
    if _is_quantity(value) and not value.dimensionless:
        return f"{_format_value(value.magnitude)}\\ {_texts.units_latex(f'{value.units:~C}')}"
    return _format_value(value)


def _listed(items):
    """The clauses of a sentence in a row, the last after "and": with
    commas, or with semicolons where a clause has a comma of its own"""
    items = list(items)
    if len(items) == 1:
        return items[0]
    plain = [re.sub(r"\$[^$]*\$", "", item) for item in items]
    mark = "; " if any("," in text for text in plain) else ", "
    if len(items) == 2 and mark == ", " and not any(" and " in text for text in plain):
        return " and ".join(items)
    return mark.join(items[:-1]) + f"{mark}and {items[-1]}"


_NUMPY = {name: entry[0] for name, entry in FUNCTIONS.items()}
_NUMPY.update(BUILTIN_CONSTANTS)


def _render_latex(text, latex_names=None):
    """An expression's symbolic LaTeX, with `latex_names` (name -> LaTeX)
    for names of its own, the outer brackets of a comparison dropped"""
    from .._showcalc import equations as _equations

    with _name_latex(latex_names or {}):
        symbolic = _equations.render([text], {}, None)[0][0]
    symbolic = symbolic.strip()
    if symbolic.startswith(r"\left(") and symbolic.endswith(r"\right)"):
        inner = symbolic[len(r"\left("):-len(r"\right)")]
        if _brackets_match(inner):
            symbolic = inner.strip()
    return symbolic


def _brackets_match(latex):
    """Whether each ``\\right)`` closes a ``\\left(`` before it: those of
    ``a \\right) b \\left( c`` don't, though there are as many of each"""
    depth = 0
    for bracket in re.findall(r"\\left\(|\\right\)", latex):
        depth += 1 if bracket == r"\left(" else -1
        if depth < 0:
            return False
    return depth == 0


class _name_latex:
    """Names' LaTeX for a formula's own symbols while it's rendered,
    unless the notebook gave the name its own (``set_latex``)"""

    def __init__(self, names):
        self.names = names
        self.added = []

    def __enter__(self):
        from .. import display

        for name, latex in self.names.items():
            if latex and name not in display.name_latex:
                display.name_latex[name] = latex
                self.added.append(name)
        return self

    def __exit__(self, *exc):
        from .. import display

        for name in self.added:
            display.name_latex.pop(name, None)
        return False


# ----------------------------------------------------------------- Formula


class Formula:
    """A ready-made equation, with its source, its assumptions, its range
    and its cases

    The library's formulas each come from a file. One can also be made in
    a notebook, with the same fields as arguments::

        f = kj.Formula("newton_cooling", name="Newton's law of cooling", kind="law",
                       equation="q = h*A_s*(T_s - T_inf)", output="q",
                       symbols={"q": {"units": "W"}, "h": {"units": "W/m^2/K"},
                                "A_s": {"units": "m^2"}, "T_s": {"units": "K"},
                                "T_inf": {"units": "K"}})
        f(h=..., A_s=..., T_s=..., T_inf=...)     # q
        f.evaluate("h", q=..., A_s=..., T_s=..., T_inf=...)
        f.solved_for("T_s")                        # a formula, rearranged
        f.show(q="qdot_conv", T_s="T[2]")          # with a notebook's names
        print(f.code())                            # plain Python to paste

    :param id: its ID, a Python name (a file's name without ``.toml``)
    :param name: its name as people write it, such as ``"Dittus–Boelter"``
    :param kind: ``"law"``, ``"definition"``, ``"correlation"`` or ``"model"``
    :param equation: the equation, ``"lhs = rhs"``, in Python on each side
    :param output: the symbol it's usually used for, if it has one
    :param display: the equation as shown when no symbols are given, if
        it differs (written as a ``#=`` line is)
    :param description: what it gives, in a sentence
    :param note: shown under it every time it's shown: what a user must
        not miss (where properties are evaluated, say)
    :param instructions: how to use it, and what to use instead when it
        doesn't apply
    :param assumptions: what it assumes, as short phrases
    :param range: the conditions it holds under, as comparisons
        (``"0.6 <= Pr <= 160"``), numbers in each symbol's declared units
    :param references: its sources: keys of
        :func:`kilojoule.references.get` or of its set, or tables with
        ``key`` and ``where``
    :param applies_to: what it applies to, for filtering: key -> value or
        list of values (``flow = "internal"``)
    :param symbols: its symbols, name -> table with ``quantity``,
        ``description``, ``units``, ``latex`` and ``positive``
    :param constants: constants it uses, name -> a number or a string with
        units (``"9.80665 m/s^2"``)
    :param intermediates: quantities its equation is written with, name ->
        their expression of its symbols (``m = "sqrt(h*P/(k*A_c))"``);
        each is one of its symbols too, for its units. A call computes
        them from the symbols, unless it gives one itself. A case can have
        its own.
    :param options: choices a user names when no value decides them,
        name -> list of choices (``process = ["heating", "cooling"]``)
    :param cases: coefficients that depend on the conditions: a list of
        tables, each with ``when`` (a condition, or a table of options)
        and the coefficients
    :param function_of: a symbol that a call can leave out, to get the
        output as a function of it (``"x"``: the temperature along a fin)
    :param examples: values to check it against: tables with ``given``,
        ``expect`` and optionally ``tolerance`` (relative, default 0.001)
    :param aliases: other names it's known by
    :param see_also: IDs of related formulas
    :param figures: images of it, schematics most often: tables with
        ``file`` (relative to the formula file, or for one made in a
        notebook to the working folder), and optionally ``caption``,
        ``alt`` and ``credit``
    :param charts: charts of it worked out from the equation, as a
        textbook plots one: tables with ``caption``, ``x`` and ``sweep``
    :param uncertainty: for a correlation, how far its output is from the
        measurements, which every value it gives is uncertain by: a
        percentage (``"20 %"``), or tables with ``within``, ``mean`` (the
        mean absolute deviation) or ``rms``, and optionally ``covers``
        (the percentage of the data within it), ``when``, ``source``,
        ``where`` and ``note``; ``{"unstated": "why"}`` when none is
        known, ``{"none": "why"}`` when it adds none
    :param schema: the version of the fields' layout it's written in
    :param set: the name of the set it belongs to
    :param source: the file it comes from, if it comes from one
    :raises FormulaError: if a field isn't valid
    """

    _kj_formula = True  # how display.Equation recognizes one

    def __init__(self, id: str, *, name: str, kind: str, equation: str | None = None, output: str | None = None,
                 display: str | None = None, description: str = "", note: str = "", instructions: str = "",
                 assumptions: Sequence[str] = (), range: Sequence[str] = (), references: Sequence = (),
                 applies_to: dict | None = None, symbols: dict | None = None, constants: dict | None = None,
                 intermediates: dict | None = None, options: dict | None = None, cases: Sequence[dict] = (),
                 function_of: str | None = None, examples: Sequence[dict] = (), aliases: Sequence[str] = (),
                 see_also: Sequence[str] = (), figures: Sequence[dict] = (), charts: Sequence[dict] = (),
                 uncertainty: str | float | dict | Sequence[dict] = (), schema: int = SCHEMA,
                 set: str = "session", source: str | Path | None = None) -> None:
        set_name, set = set, builtins.set  # the argument, then the builtin again
        where = str(source) if source else f"formula {id!r}"
        self.source_file = source
        if schema != SCHEMA:
            raise FormulaError(
                f"{where}: schema {schema!r}; this version of kiloJoule reads schema {SCHEMA}"
                + (" (a newer kiloJoule may read it)" if isinstance(schema, int) and schema > SCHEMA else ""))
        if not isinstance(id, str) or not _IDENTIFIER.match(id) or keyword.iskeyword(id):
            raise FormulaError(f"{where}: its ID {id!r} must be a Python name (letters, digits, _)")
        self.id = id
        self.set = set_name
        self.name = _text_field(name, "name", where, required=True)
        if kind not in KINDS:
            raise FormulaError(f"{where}: kind is one of {', '.join(KINDS)}, not {kind!r}")
        self.kind = kind
        self.description = _text_field(description, "description", where)
        self.note = _text_field(note, "note", where)
        self.instructions = _text_field(instructions, "instructions", where)
        self.assumptions = _list_field(assumptions, "assumptions", where)
        self.aliases = _list_field(aliases, "aliases", where)
        self.see_also = _list_field(see_also, "see_also", where)
        self.applies_to = _applies_to(applies_to or {}, where)
        self._references = _references(references, where)
        self._annotations = []  # (set name, fields, its references) from other sets' `extends`
        self._set_references = {}  # key -> Reference, from its set's set.toml
        base = Path(source).parent if source else Path.cwd()
        try:
            self._figures = _figures.parse(figures, base, where, inside=base if source else None)
        except _figures.FigureError as error:
            raise FormulaError(str(error)) from None

        # the equation
        self.intermediates = _intermediates(intermediates or {}, where)
        self.options = _options(options or {}, where)
        self.cases = _cases(cases, self.options, where)
        own = [c for c in self.cases if c.sides]
        if equation is None and own and len(own) < len(self.cases):
            raise FormulaError(f"{where}: a case without an equation of its own uses the "
                               "formula's, and it has none")
        if equation is None and display is None and not own:
            raise FormulaError(f"{where}: it needs an equation (or, shown only, a display), "
                               "unless each of its cases has an equation of its own")
        if equation is not None and own and len(own) == len(self.cases):
            raise FormulaError(f"{where}: each case has an equation of its own, so its equation "
                               "is never used; leave it out (a display shows a general form)")
        self.equation = equation
        self.display = _text_field(display, "display", where) or None
        self.sides, self._nodes = (), ()
        names = set()
        if equation is not None:
            self.sides, self._nodes = _equation_sides(equation, where)
            for node in self._nodes:
                names |= _names(node)
        if equation is None and display is not None:
            from .._showcalc import equations as _equations
            try:
                _equations.text_sides(display)
            except (SyntaxError, ValueError) as error:
                raise FormulaError(f"{where}: its display {display!r}: {error}") from None

        self.symbols = _symbols(symbols or {}, where)
        #: name -> its default, a quantity in its declared units, for the
        #: symbols that have one
        self.defaults = {n: _default(s, where) for n, s in self.symbols.items() if s.default is not None}
        self.constants = {}
        for cname, value in (constants or {}).items():
            _check_name(cname, "a constant", where)
            try:
                self.constants[cname] = _quantity(value)
            except Exception as error:
                raise FormulaError(f"{where}: constant {cname} = {value!r}: {error}") from None
        unknown = _figures.unknown_symbols(self._figures, {*self.symbols, *self.options})
        if unknown:
            number, name = unknown[0]
            raise FormulaError(f"{where}: figure {number} shows {name}, which isn't one of its symbols "
                               f"or options ({', '.join([*self.symbols, *self.options])})"
                               + _did_you_mean(name, [*self.symbols, *self.options]))
        #: every coefficient a case gives, in order
        self.params = tuple(dict.fromkeys(p for c in self.cases for p in c.params))
        self.range = tuple(Condition.parse(text, where) for text in _list_field(range, "range", where))

        # every name accounted for, each in one role
        roles = {}
        for role, group in (("symbol", self.symbols), ("constant", self.constants),
                            ("coefficient", self.params), ("option", self.options)):
            for n in group:
                if n in roles:
                    raise FormulaError(f"{where}: {n} is both a {roles[n]} and a {role}")
                roles[n] = role
        shared = {p for c in self.cases if not c.sides for p in c.params}
        equations = [(where, set(names), shared)] if self.sides else []
        for i, case in enumerate(self.cases, 1):
            if case.sides:
                case_names = set().union(*(_names(n) for n in case.nodes))
                equations.append((f"{where}, case {i}", case_names, set(case.params)))
                names |= case_names
        for place, used, coefficients in equations:
            for n in self.options:
                if n in used:
                    raise FormulaError(f"{place}: {n} is an option, so the equation can't use it; "
                                       "a case gives the coefficients for each choice")
            undeclared = sorted(used - self.symbols.keys() - self.constants.keys() - coefficients
                                - BUILTIN_CONSTANTS.keys())
            if undeclared:
                raise FormulaError(
                    f"{place}: the equation uses {', '.join(undeclared)}, which "
                    f"{"isn't" if len(undeclared) == 1 else "aren't"} declared; "
                    "list each symbol under [symbols], a constant under [constants], or a "
                    "coefficient in [[cases]]")
        condition_names = set().union(*(c.names for c in self.range)) if self.range else set()
        for case in self.cases:
            if case.condition is not None:
                condition_names |= case.condition.names
        names |= self._check_intermediates(where)
        if not self.computes and self.display:
            # shown only: its symbols are the names its display shows (outside any raw LaTeX)
            names |= set(re.findall(r"[A-Za-z_]\w*", re.sub(r"\$[^$]*\$", " ", self.display))) & self.symbols.keys()
        bad = sorted(condition_names - self.symbols.keys())
        if bad:
            raise FormulaError(f"{where}: a condition uses {', '.join(bad)}, which isn't a symbol")
        for condition in [*self.range, *(c.condition for c in self.cases if c.condition is not None)]:
            _same_units(condition, self.symbols, where)
        unused = sorted(self.symbols.keys() - names - condition_names)
        if unused:
            raise FormulaError(f"{where}: the symbol {', '.join(unused)} isn't in the equation "
                               "or a condition")
        unused = sorted(set(self.constants) - names)
        if unused:
            raise FormulaError(f"{where}: the constant {', '.join(unused)} isn't in the equation")
        #: the symbols its equation uses (or its cases' equations), in order
        #: of first use, an intermediate followed by the symbols it's
        #: worked out from
        self.equation_symbols = tuple(dict.fromkeys(
            n for case in (self.cases or [None]) for n in self._symbols_of(case)))
        #: symbols only a condition uses (``L`` and ``D`` in ``L/D >= 10``)
        self.condition_symbols = tuple(sorted(set(self.symbols) - set(self.equation_symbols)))

        if output is not None:
            if output not in self.equation_symbols:
                raise FormulaError(f"{where}: its output {output!r} isn't a symbol of the equation")
            if output in self.all_intermediates:
                raise FormulaError(f"{where}: its output {output!r} is an intermediate; an intermediate "
                                   "is what the equation is written with, worked out from the symbols")
            for i, case in enumerate(self.cases, 1):
                if case.sides and output not in self._symbols_of(case):
                    raise FormulaError(f"{where}, case {i}: its equation doesn't have the output {output!r}")
        self.output = output
        try:
            #: what its sources state of its accuracy, :class:`._accuracy.Accuracy` rows
            self.uncertainty = _accuracy.parse(uncertainty, kind, self.options, Condition.parse, where)
        except _accuracy.AccuracyError as error:
            raise FormulaError(str(error)) from None
        for row in self.uncertainty:
            if row.condition is not None:
                bad = sorted(row.condition.names - self.symbols.keys())
                if bad:
                    raise FormulaError(f"{where}: its uncertainty's condition uses {', '.join(bad)}, "
                                       "which isn't a symbol")
            if row.value is not None and output is None:
                raise FormulaError(f"{where}: an uncertainty is the output's, and it has no output")
        #: the symbol its uncertainty is of, and its name as a cause: one solved for another symbol
        #: keeps the original's
        self._uncertain = output
        self._accuracy_name = (f"{set_name}.{id}", self.name)
        if function_of is not None:
            if function_of not in self.equation_symbols or function_of == output \
                    or function_of in self.all_intermediates:
                raise FormulaError(f"{where}: function_of {function_of!r} is one of the symbols its "
                                   "equation uses, not its output or an intermediate")
        self.function_of = function_of
        self.examples = _examples(examples, where)
        try:
            self._charts = _charts.parse(charts, self, where)
        except _charts.ChartError as error:
            raise FormulaError(str(error)) from None

    # ------------------------------------------------------------- metadata

    @property
    def qualified_id(self) -> str:
        """``"heat_transfer.hilpert"``"""
        return f"{self.set}.{self.id}"

    @property
    def _shown_annotations(self):
        """What other sets' ``extends`` files add, but a textbook's only when
        it's the notebook's (``kj.setup(..., textbook="bergman7")``)"""
        from .._params import params

        chosen = params["formulas.textbooks"]
        return [a for a in self._annotations if textbook_of(a[0]) in (None, *chosen)]

    @property
    def citations(self) -> list[Citation]:
        """Its sources, each with where in the source it is

        :returns: its own sources first, then those other sets added; a
            textbook's only when it's the notebook's textbook
        """
        return self._citations([("", self._references, self._set_references)] + [
            (s, _references(f.get("references", ()), s), refs) for s, f, refs in self._shown_annotations])

    @property
    def textbook_citations(self) -> list[Citation]:
        """Where every textbook kiloJoule knows has it, whichever the
        notebook's: :class:`Citation` objects, ``added_by`` the book's set"""
        return self._citations([(s, _references(f.get("references", ()), s), refs)
                                for s, f, refs in self._annotations if textbook_of(s) is not None])

    def _citations(self, groups):
        found = []
        for added_by, entries, own in groups:
            for key, where in entries:
                found.append(Citation(key, where, added_by, own.get(key) or self._reference(key)))
        return found

    def _reference(self, key):
        """The source `key` names, from its set or kiloJoule's own list, or
        ``None``"""
        from .. import references as _refs

        found = self._set_references.get(key)
        if found is None:
            try:
                found = _refs.get(key)
            except KeyError:
                return None
        return found

    @property
    def references(self) -> list[Reference]:
        """Its sources, as kiloJoule's list of references has them"""
        return [c.reference for c in self.citations if c.reference is not None]

    @property
    def source(self) -> str:
        """Its sources in short: ``"Hilpert (1933); Knudsen and Katz (1958)"``"""
        return "; ".join(c.short for c in self.citations)

    @property
    def figures(self) -> Figures:
        """Its figures, then those other sets added: a cell's last line,
        they're shown with their captions"""
        added = [f for _, data, _ in self._shown_annotations for f in data.get("figures", ())]
        return _figures.Figures(replace(f, formula=self) for f in [*self._figures, *added])

    @property
    def charts(self) -> Charts:
        """Its charts, worked out from its equation: a cell's last line,
        they're drawn (``.charts.figure(1)`` is the first as a matplotlib
        figure)"""
        return _charts.Charts(self, self._charts)

    def plot(self, y: str | None = None, ax: Any = None, **given: Any) -> Any:
        """Plot one of its symbols against another::

            f.plot(h=(qty(1, "W/m^2/K"), qty(1000, "W/m^2/K")), k=k, t=t,
                   L=[qty(10, "mm"), qty(20, "mm")], profile="straight rectangular")

        Give one symbol as a range, ``(low, high)``, for the x axis, and the
        others as for a call. A symbol or an option given as a list makes a
        curve for each value.

        :param y: the symbol to plot (default: its output)
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param **given: the symbols' values and the options
        :returns: the Matplotlib figure
        """
        return _charts.plot(self, y, ax, **given)

    @property
    def notes(self) -> list[str]:
        """Its note, then notes other sets added"""
        return [n for n in [self.note] + [f.get("note", "") for _, f, _ in self._shown_annotations] if n]

    @property
    def all_instructions(self) -> list[str]:
        """Its instructions, then instructions other sets added"""
        return [n for n in [self.instructions] + [f.get("instructions", "") for _, f, _ in self._shown_annotations]
                if n]

    def related(self) -> list[Formula]:
        """The formulas it names as related, those the library has::

            kj.formulas.moody_friction_factor.related()
            # [<Formula fluids.haaland: Haaland>, <Formula fluids.swamee_jain: Swamee–Jain>]

        :returns: the formulas, in the order it names them
        """
        from ._sets import library

        found = []
        for name in self.see_also:
            try:
                found.append(library.related(self, name))
            except LookupError:
                pass  # validate() reports it
        return found

    def _latex_names(self):
        return {n: s.latex for n, s in self.symbols.items() if s.latex}

    def _text_markdown(self, text):
        """`text`, its name, its description or a note of its, as Markdown
        with the variables, expressions and units in it as math"""
        from ._sets import library

        symbols = {*self.symbols, *self.params, *self.constants, *self.all_intermediates}
        with _name_latex(self._latex_names()):
            return _texts.markdown(text, symbols, formulas=library.loaded_ids())

    # ------------------------------------------------------------ equations

    @property
    def computes(self) -> bool:
        """Whether it has an equation to compute with (not only a display)"""
        return bool(self.sides) or any(c.sides for c in self.cases)

    @property
    def per_case(self) -> bool:
        """Whether a case has an equation of its own"""
        return any(c.sides for c in self.cases)

    def equation_of(self, case: Case | None) -> tuple[tuple[str, str], tuple[ast.expr, ast.expr]]:
        """``(sides, nodes)`` of the equation `case` uses: its own, or the
        formula's (for ``None`` too)"""
        if case is not None and case.sides:
            return case.sides, case.nodes
        return self.sides, self._nodes

    def _symbols_of(self, case):
        """The symbols of the equation `case` uses, in order of first use:
        an intermediate, then the symbols it's worked out from"""
        _, nodes = self.equation_of(case)
        return tuple(self._expanded_names(nodes, case))

    # -------------------------------------------------------- intermediates

    @property
    def all_intermediates(self) -> tuple[str, ...]:
        """The names of its intermediates, its own and its cases'"""
        return tuple(dict.fromkeys([*self.intermediates, *(n for c in self.cases for n in c.intermediates)]))

    def _intermediates_of(self, case):
        """name -> ``(expression, parsed)``: the intermediates `case` uses,
        its own in place of the formula's (the formula's for ``None``)"""
        if case is None or not case.intermediates:
            return self.intermediates
        return {**self.intermediates, **case.intermediates}

    def _expanded_names(self, nodes, case):
        """The symbols `nodes` use, in order of first use, each
        intermediate followed by the symbols of its expression"""
        intermediates = self._intermediates_of(case)
        found = []

        def walk(names, inside):
            for n in names:
                if n in found or n not in self.symbols:
                    continue
                found.append(n)
                if n in intermediates and n not in inside:
                    walk(_ordered_names([intermediates[n][1]]), inside | {n})

        walk(_ordered_names(nodes), frozenset())
        return found

    def _missing(self, case, have):
        """The symbols the equation `case` uses that `have` (names) lacks:
        an intermediate it lacks needs the symbols it's worked out from"""
        intermediates = self._intermediates_of(case)
        missing = []

        def walk(names, inside):
            for n in names:
                if n in have or n in missing or n not in self.symbols:
                    continue
                if n in intermediates and n not in inside:
                    walk(_ordered_names([intermediates[n][1]]), inside | {n})
                else:
                    missing.append(n)

        walk(_ordered_names(self.equation_of(case)[1]), frozenset())
        return missing

    def _depends_on(self, case):
        """intermediate -> every name its value depends on, through other
        intermediates too"""
        intermediates = self._intermediates_of(case)
        found = {}

        def names(n, inside):
            if n in found:
                return found[n]
            direct = _names(intermediates[n][1])
            result = set(direct)
            for d in direct:
                if d in intermediates and d not in inside:
                    result |= names(d, inside | {n})
            found[n] = result
            return result

        for n in intermediates:
            names(n, frozenset({n}))
        return found

    def _written_out(self, sides, case, names):
        """`sides` (text) with each intermediate in `names` replaced by its
        expression, in brackets, until none is left"""
        intermediates = self._intermediates_of(case)
        mapping = {n: f"({intermediates[n][0]})" for n in names if n in intermediates}
        out = list(sides)
        for _ in range(len(mapping) + 1):
            new = [rename(side, mapping) for side in out]
            if new == out:
                break
            out = new
        return out

    def _with_target_written_out(self, sides, case, target):
        """`sides` with every intermediate whose value depends on `target`
        written out, so `target` appears in the equation itself"""
        depends = self._depends_on(case)
        return self._written_out(sides, case, [n for n, d in depends.items() if target in d and n != target])

    def _intermediate_order(self, case, names, leave_out=()):
        """The intermediates among `names` and those they use, each after
        the ones its expression uses: the order to work them out in"""
        intermediates = self._intermediates_of(case)
        order = []

        def visit(n, inside):
            if n in order or n in leave_out or n in inside:
                return
            for d in _ordered_names([intermediates[n][1]]):
                if d in intermediates:
                    visit(d, inside | {n})
            order.append(n)

        for n in names:
            if n in intermediates:
                visit(n, frozenset())
        return order

    def _check_intermediates(self, where):
        """Checks its intermediates' and its cases' intermediates; returns
        the names their expressions use"""
        used = set()
        groups = [(where, self.intermediates, set())]
        groups += [(f"{where}, case {i}", c.intermediates, set(c.params))
                   for i, c in enumerate(self.cases, 1) if c.intermediates]
        for place, table, coefficients in groups:
            for name, (text, node) in table.items():
                if name not in self.symbols:
                    raise FormulaError(f"{place}: the intermediate {name} isn't under [symbols]; declare "
                                       "it there too, for its units")
                names = _names(node)
                for n in names & set(self.options):
                    raise FormulaError(f"{place}: the intermediate {name} uses the option {n}; a case "
                                       "gives what depends on an option")
                undeclared = sorted(names - self.symbols.keys() - self.constants.keys() - set(self.params)
                                    - coefficients - BUILTIN_CONSTANTS.keys())
                if undeclared:
                    raise FormulaError(f"{place}: the intermediate {name} = {text!r} uses "
                                       f"{', '.join(undeclared)}, which "
                                       f"{"isn't" if len(undeclared) == 1 else "aren't"} declared")
                used |= names | {name}
        for case in self.cases or [None]:
            depends = self._depends_on(case)
            for name, names in depends.items():
                if name in names:
                    raise FormulaError(f"{where}: the intermediate {name} depends on itself")
        return used

    def _work_out(self, namespace, case, given):
        """`namespace` with the intermediates of `case` that `given`
        (names) doesn't have, worked out from what's there; one whose
        symbols aren't all there is left out (the equation doesn't need it)"""
        intermediates = self._intermediates_of(case)
        for name in self._intermediate_order(case, list(intermediates), given):
            text, node = intermediates[name]
            try:
                value = eval(_compiled(text, node), {"__builtins__": {}}, namespace)
            except NameError:
                continue
            units = self.symbols[name].units
            try:
                namespace[name] = _quantity(value).to(units)
            except Exception:
                raise FormulaError(
                    f"{self.name}: its intermediate {name} = {text} comes out in "
                    f"{_units_text(f'{_quantity(value).units:~P}')}, not {_units_text(units)}") from None
        return namespace

    # ------------------------------------------------------------ arguments

    def _split(self, given, target=None, allow_conditions=True):
        """`given` checked and split: ``(values, options)``, each value a
        quantity in its symbol's declared units

        :raises TypeError: for a name the formula doesn't have, a value
            of the wrong dimensions, or a dimensional plain number
        """
        values, options = {}, {}
        for name, value in given.items():
            if value is Ellipsis and (name in self.options or name in self.symbols):
                what = "a choice" if name in self.options else "its value"
                raise TypeError(f"{self.name}: {name} is ..., the template's placeholder: replace it "
                                f"with {what}")
            if name in self.options:
                choices = self.options[name]
                if value not in choices:
                    raise ValueError(f"{self.name}: {name} is one of "
                                     f"{', '.join(map(repr, choices))}, not {value!r}")
                options[name] = value
            elif name in self.symbols:
                if name == target:
                    raise TypeError(f"{self.name}: {name} is what's being found, so it isn't given")
                if not allow_conditions and name in self.condition_symbols:
                    continue
                values[name] = self._convert(name, value)
            else:
                accepted = list(self.symbols) + list(self.options)
                raise TypeError(
                    f"{self.name} has no symbol or option {name!r}; it takes "
                    f"{', '.join(accepted)}.{_did_you_mean(name, accepted)}")
        return self.with_defaults(values, target), options

    def with_defaults(self, values: dict[str, Quantity], target: str | None = None) -> dict[str, Quantity]:
        """`values` (name -> quantity) with each symbol's default added
        where it isn't given, except for `target`"""
        added = {n: v for n, v in self.defaults.items() if n not in values and n != target}
        return {**values, **added} if added else dict(values)

    def _convert(self, name, value):
        """`value` as a quantity in `name`'s declared units"""
        units = self.symbols[name].units
        if _is_quantity(value):
            try:
                return value.to(units)
            except Exception:
                raise TypeError(
                    f"{self.name}: {name} ({self.symbols[name].label}) is in "
                    f"{_units_text(units)}, so {_format_value(value)} doesn't convert to it") from None
        if isinstance(value, bool) or not isinstance(value, (numbers.Number, np.ndarray)):
            raise TypeError(f"{self.name}: {name} is a number or a quantity, not {type(value).__name__}")
        if units and not _quantity(1, units).dimensionless:
            raise TypeError(
                f"{self.name}: {name} ({self.symbols[name].label}) has units, so it's given as "
                f"a quantity (in {units}, or anything that converts), not the number {value!r}")
        return _quantity(value, units)

    def _condition_magnitudes(self, values):
        """name -> magnitude, as :meth:`_magnitudes`, with the formula's own
        intermediates (not a case's) that `values` give added, so a
        condition can test one: Table 5.2's cases split at Fo = alpha
        t/L_c^2 < 0.2"""
        magnitudes = self._magnitudes(values)
        if not self.intermediates or not any(
                each.condition is not None and each.condition.names & self.intermediates.keys()
                for each in (*self.cases, *self.uncertainty)):
            return magnitudes
        try:
            namespace = self._namespace(values, None)
        except Exception:
            return magnitudes
        worked = {n: namespace[n] for n in self.intermediates if n in namespace and n not in values}
        return {**self._magnitudes(worked), **magnitudes}

    @staticmethod
    def _magnitudes(values):
        """name -> magnitude in its declared units, for conditions"""
        return {n: np.asarray(v.magnitude) if isinstance(v.magnitude, np.ndarray) else v.magnitude
                for n, v in values.items()}

    # ---------------------------------------------------------------- cases

    def _candidates(self, values, options, need_options=True):
        """The cases that can apply to `values` and `options`

        :raises TypeError: if an option a case needs isn't given
        :raises ValueError: if no case applies
        """
        if not self.cases:
            return [None]
        options = self._implied_options(values, options)
        magnitudes = self._condition_magnitudes(values)
        found = []
        for case in self.cases:
            missing = [k for k in case.options if k not in options]
            if missing:
                if need_options:
                    k = missing[0]
                    raise TypeError(
                        f"{self.name}: say which {k} applies: {k}=" + " or ".join(
                            repr(c) for c in self.options[k]) + "; no value decides it")
                continue
            if any(options[k] != v for k, v in case.options.items()):
                continue
            if case.condition is not None and case.condition.holds(magnitudes) is False:
                continue
            found.append(case)
        if not found:
            shown = ", ".join(f"{n} = {_format_value(v)}" for n, v in values.items())
            raise ValueError(
                f"{shown or 'these values'}: no case of {self.name} applies. Its cases: "
                + "; ".join(c.when for c in self.cases))
        return found

    def _implied_options(self, values, options):
        """`options` with each one left out filled in when the values given
        decide it: exactly one of its choices has cases whose own symbols
        (those its other choices' cases don't use) are all given"""
        options = dict(options)
        for key, choices in self.options.items():
            if key in options:
                continue
            uses = {}
            for case in self.cases:
                if key in case.options:
                    uses.setdefault(case.options[key], set()).update(self._symbols_of(case))
            if len(uses) < 2:
                continue
            given = [choice for choice, names in uses.items()
                     if (own := names - set().union(*(n for c, n in uses.items() if c != choice)))
                     and own <= values.keys()]
            if len(given) == 1:
                options[key] = given[0]
        return options

    def case(self, **given: Any) -> Case:
        """The case that applies to some values and options::

            case = kj.formulas.hilpert.case(Re_D=20000)      # a cylinder in cross flow
            case.when         # '4000 <= Re_D < 4e4'
            case.params       # {'C': 0.193, 'm': 0.618}

        :param **given: the symbols' values and the options the cases depend
            on
        :returns: the case, with its coefficients
        :raises ValueError: if none applies, or a value it depends on isn't
            given
        """
        values, options = self._split(given)
        found = self._candidates(values, options)
        if found == [None]:
            raise ValueError(f"{self.name} has no cases")
        if len(found) > 1:
            needed = sorted(set().union(*(c.condition.names for c in found if c.condition)))
            raise ValueError(f"{self.name}: which case applies depends on {', '.join(needed)}")
        return found[0]

    # ----------------------------------------------------------- evaluating

    def __call__(self, **given):
        """The value of its output, from the other symbols' values; with
        every symbol given, a check that the sides agree

        :raises TypeError: if it has no output, or a symbol is missing
        """
        if self._all_given(given):
            return self.balance(**given)
        if self.output is None:
            raise TypeError(
                f"{self.name} has no single output: find a symbol with "
                f"evaluate(\"{self.equation_symbols[0]}\", ...), or give every symbol "
                f"({', '.join(self.equation_symbols)}) to check that the sides agree")
        return self.evaluate(self.output, **given)

    def _all_given(self, given):
        """Whether `given` has every symbol of the equation it decides
        (a symbol with a default counts as given, and an intermediate's
        symbols count for it)"""
        have = given.keys() | self.defaults.keys()
        if set(self.equation_symbols) <= have:
            return True
        if not self.per_case and not any(c.intermediates for c in self.cases):
            return not self._missing(None, have)
        try:
            found = self._candidates(*self._split(given))
        except (TypeError, ValueError):
            return False
        return all(not self._missing(c, have) for c in found)

    def evaluate(self, target: str, /, *, bounds: tuple | None = None,
                 **given: Any) -> Quantity | SolvedFunction | FunctionArray:
        """Find any symbol of the equation from the others' values::

            f.evaluate("h", q=..., A_s=..., T_s=..., T_inf=...)

        When the symbol is a side of the equation by itself, the result is
        the other side's value. Otherwise it's found numerically: each place
        the two sides cross within `bounds` is narrowed to a root, and a root
        in the formula's stated range is preferred.

        A value outside the formula's range warns; the
        ``formulas.out_of_range`` setting can make that an error, or turn it
        off.

        Values can be arrays. The result is then an array of the same shape,
        each element found from the others' elements, each in its own case:
        laminar and turbulent Reynolds numbers can be in one array.

        A symbol given as an independent variable, ``kj.Variable("m")``,
        makes the result a function of it: see :meth:`function`.

        :param target: the symbol to find
        :param bounds: where to look for it, ``(low, high)``: numbers in its
            units, or quantities (default: the range the formula's conditions
            give it, or else a wide one)
        :param **given: the other symbols' values, and the options
        :returns: the value, in the symbol's own units
        :raises TypeError: if a symbol is missing, or isn't one of the
            formula's
        :raises ValueError: if no case applies, or no root is found, or more
            than one
        """
        # a list of quantities, [qty(10, "mm"), qty(20, "mm")], is an array of them
        given = {name: _broadcast.as_array(value) for name, value in given.items()}
        if _uncertainty.tracking() and _uncertainty.tracked_in(*given.values()) and not _unknown_given(given) \
                and _variable_given(given) is None:
            # a formula's functions take plain numbers, and a symbol found numerically is a root: its
            # uncertainty is found by evaluating it with each value raised and lowered by its own
            with _uncertainty.untracked():
                value = self._evaluated(target, bounds, given)
            value = _uncertainty.through(lambda **values: self._evaluated(target, bounds, values), (), given, value,
                                         _quantity, elementwise=True, what=self.name)
        else:
            value = self._evaluated(target, bounds, given)
        return self._with_accuracy(target, bounds, given, value)

    def _with_accuracy(self, target, bounds, given, value):
        """`value`, what :meth:`evaluate` found, with the correlation's own
        uncertainty added to its inputs'

        The uncertainty is the output's. For another symbol, found from a
        value of the output, it's how much that symbol moves when the
        output does.
        """
        if not _accuracy.following() or not _is_quantity(value) or not _uncertainty.is_numeric(value.magnitude):
            return value
        values, options = self._split(given, target)
        plain = _uncertainty.without(value)
        applying = self._accuracy_of({**values, target: plain}, options)
        if not applying:
            return value
        magnitude = np.asarray(plain.magnitude, dtype=float)
        slope = magnitude
        if target != self._uncertain:
            if self._uncertain not in values:
                return value
            output, step = _uncertainty.without(values[self._uncertain]), 0.01
            # the output given is the correlation's value and its error: a value too high by the error
            # is what the correlation gives for the output less it
            with _uncertainty.untracked(), _uncertainty.quietly():
                moved = _uncertainty._change(
                    lambda sign: self._evaluated(target, bounds, {
                        **given, self._uncertain: _uncertainty.shifted(output, -sign*step*output.magnitude)}),
                    [plain], self.name)
            if moved is None:
                return value
            slope = moved[0]/step
        inputs = _uncertainty.spread_of(value)
        parts = [(1.0, spread) for spread in (
            inputs, *(_uncertainty.single(cause, slope*fraction) for cause, fraction in applying)) if spread is not None]
        bends = ()
        if inputs is not None and target == self._uncertain and _uncertainty.checking():
            # an input found from this same correlation changes with it: a Reynolds number solved for from a Nusselt number
            bends = [_uncertainty.covariance(inputs, _uncertainty.single(cause, fraction)) for cause, fraction in applying]
        return _uncertainty.attach(plain, _uncertainty.combined(parts, magnitude.shape or None, bends) if parts else None)

    def _accuracy_of(self, values, options):
        """``(cause, fraction of the output)`` for each part of its own
        uncertainty that applies to `values`, name -> quantity (one that's
        an unknown isn't known)"""
        if self.kind != "correlation" and not self.uncertainty:
            return []
        known = {name: value for name, value in values.items() if _uncertainty.is_numeric(value.magnitude)}
        return list(_accuracy.applying(self, self._implied_options(known, options), self._condition_magnitudes(known)))

    def _accuracy_rows(self, values, options):
        """The rows of its ``uncertainty`` that are for `values`, as
        :meth:`_accuracy_of` takes them"""
        known = {name: value for name, value in values.items() if _uncertainty.is_numeric(value.magnitude)}
        found = _accuracy.chosen(self.uncertainty, self._implied_options(known, options),
                                 self._condition_magnitudes(known))
        return tuple(self.uncertainty[number] for number, _ in found)

    def _accuracy_factor(self, **given):
        """1, with the correlation's own uncertainty: what its equation
        written out is multiplied by where the solver works with that
        rather than with a call"""
        if not _accuracy.following():
            return 1
        values, options = self._split(given, self._uncertain)
        shared = dict(self._accuracy_of(values, options))
        return _uncertainty.attach(_quantity(1, ""), _uncertainty.Spread(shared) if shared else None)

    def _evaluated(self, target, bounds, given):
        """:meth:`evaluate`, for values as it takes them, without their
        uncertainty"""
        if _unknown_given(given):
            return self._symbolic(target, given)
        variable = _variable_given(given)
        if variable is not None:
            return self.function(target, variable[0], given[variable[0]],
                                 **{k: v for k, v in given.items() if k != variable[0]})
        if (target == self.output and self.function_of and self.function_of not in given
                and self.function_of not in self.defaults and self._needs(self.function_of, given)):
            return self.function(target, self.function_of, **given)
        shape = self._array_shape(given)
        if shape is None:
            return self._evaluate(target, bounds, given)
        try:
            # all at once, where the elements share a case and the
            # equation gives the target directly
            return self._evaluate(target, bounds, given)
        except FormulaRangeError:
            raise
        except (TypeError, ValueError):
            pass  # cases differ between elements, or it's solved for numerically
        if _uncertainty.perturbing() and shape[0] >= _TOGETHER:
            try:
                return self._evaluate_near(target, bounds, given, shape)
            except Exception as error:
                logger.debug("%s: the trials are solved one at a time: %s", self.id, error)
        return self._evaluate_each(target, bounds, given, shape)

    def _needs(self, name, given):
        """Whether finding the output from `given` still takes the symbol
        `name`: not when an intermediate that's worked out from it is given
        in its place (the Fourier number, for the time)"""
        values, options = self._split(given, self.output)
        cases = self._candidates(values, options, need_options=False)
        return not cases or any(name in self._missing(c, values.keys() | {self.output}) for c in cases)

    def function(self, target: str, of: str, variable: Any = None, /, **given: Any) -> Any:
        """One of its symbols as a function of another, the rest given::

            q = kj.formulas.newton_cooling.function("q", "T_s", h=Quantity(25, "W/m^2/K"),
                                                    A_s=Quantity(2, "m^2"), T_inf=Quantity(20, "degC"))
            q(Quantity(80, "degC"))                 # 3000 W
            q(Quantity([40, 60, 80], "degC"))       # [1000 2000 3000] W

        Called with a value of `of`, or an array of them, the function gives
        `target` there. ``kj.d(f)/kj.d(x)`` and ``kj.Integral`` take it, and a
        ``%%kilojoule`` cell shows its formula. When some of the values given
        are arrays, there's a function for each of their elements.

        :param target: the symbol the function gives
        :param of: the symbol it's a function of
        :param variable: the independent variable, from ``kj.Variable()``
            (default: a new one, named for `of`, in its units)
        :param **given: the other symbols' values, and the options
        :returns: the function
        """
        from .._showcalc import calculus

        self._need_equation()
        for name in (target, of):
            if name not in self.equation_symbols:
                raise ValueError(f"{self.name}: {name!r} isn't a symbol of its equation "
                                 f"({', '.join(self.equation_symbols)})")
        if of == target:
            raise ValueError(f"{self.name}: {target} as a function of itself")
        if of in given:
            raise TypeError(f"{self.name}: {of} is what it's a function of, so it isn't given")
        if variable is None:
            units = self.symbols[of].units
            variable = calculus.Variable(units or None, name=of)
        shape = self._array_shape(given)
        if shape is not None:
            return FunctionArray(self, target, of, variable, given, shape)
        values, options = self._split(given, target)
        values.pop(of, None)
        found = self._candidates(values, options)
        if self.per_case:
            found = [c for c in found if target in self._symbols_of(c)]
            if not found:
                raise ValueError(f"{self.name}: {target} isn't in the equation of the case that applies")
        complete = [c for c in found if not self._missing(c, values.keys() | {target, of})]
        if not complete:
            missing = self._missing(found[0], values.keys() | {target, of})
            raise TypeError(f"{self.name}: {target} as a function of {of} needs {', '.join(missing)} too")
        _sources.record_formula(self)
        self._warn_range(values, options)
        units = _quantity(1, self.symbols[target].units).units
        shown = _shown_units(units, given)
        of_units = self.symbols[of].units

        def build(given):
            values, _ = self._split(given, target)
            values.pop(of, None)
            expression = None
            if len(complete) == 1:
                try:
                    expression = self._closed_form(target, of, variable, values, complete[0])
                except Exception as error:  # numerically, then
                    logger.debug("%s: no closed form of %s(%s): %s", self.id, target, of, error)
            if expression is not None:
                _sources.record_software("SymPy", "functions of a variable")
                return calculus.SolvedFunction(target, variable, units, shown, expression=expression)

            def numbers(points):
                at = _quantity(np.asarray(points, dtype=float), of_units)
                return self.evaluate(target, **given, **{of: at}).to(units).magnitude

            return calculus.SolvedFunction(target, variable, units, shown, evaluate=numbers)

        def changes():
            # how the function changes with each uncertain value given: it's made again with the value
            # raised and lowered (sequential perturbation), when its uncertainty is first asked for
            from .._uncertainty import _core

            found = {}
            with _core.untracked(), _core.quietly():
                for cause, moves in _core._by_cause(_core.tracked_in(given)):
                    def moved(sign):
                        new = {id(q): _core.shifted(q, sign*change) for q, change in moves}
                        return build({name: _core._replaced(value, new) for name, value in given.items()})

                    found[cause] = calculus.half_difference(moved(1), moved(-1)).expression
                for cause, change in self._function_accuracy(target, of, given, function, build).items():
                    found[cause] = found.get(cause, 0) + change
            return found

        found = function = build(given)
        if _uncertainty.slow():  # each uncertain value given takes making the function twice more
            found._changes = changes
        return found

    def _function_accuracy(self, target, of, given, function, build):
        """How `function`, ``target(of)``, changes with the correlation's
        own uncertainty, ``{cause: expression}``

        :param build: makes the function again from other values given
        """
        from .._showcalc import calculus

        if _uncertainty.correlations() == "off":
            return {}
        values, options = self._split(given, target)
        values.pop(of, None)
        applying = self._accuracy_of(values, options)
        if target == self._uncertain:
            return {cause: function.expression*fraction for cause, fraction in applying}
        if self._uncertain == of:  # the output is the variable: the function's slope times its own error
            return {cause: -function.derivative().expression*function.symbol*fraction for cause, fraction in applying}
        if self._uncertain not in values:
            return {}
        output, step = _uncertainty.without(values[self._uncertain]), 0.01
        above, below = (build({**given, self._uncertain: _uncertainty.shifted(output, -sign*step*output.magnitude)})
                        for sign in (1, -1))
        change = calculus.half_difference(above, below).expression
        return {cause: change*(fraction/step) for cause, fraction in applying}

    def _symbolic(self, target, given):
        """`target` as an expression of the unknowns (``Unknown(...)``)
        among `given`'s values, in its declared units: what a line of
        ``%%kilojoule --solve`` that calls a formula with an unknown
        computes, so the name it's assigned to has units and the solver
        can work with it

        :raises TypeError: if `target` isn't a side by itself, or which
            case applies depends on an unknown
        """
        import sympy

        from .._showcalc import unknowns

        _sources.record_formula(self)
        self._need_equation()
        values, options = self._split(given, target)
        try:
            candidates = self._candidates(values, options)
        except TypeError as error:
            if str(error).startswith(self.name):
                raise  # an option not given
            candidates = []  # a condition on an unknown's value
        if self.per_case:
            candidates = [c for c in candidates if target in self._symbols_of(c)]
        if len(candidates) != 1:
            raise TypeError(f"{self.name}: which case applies depends on an unknown's value; "
                            f"say which with its options, or find {target} numerically")
        case = candidates[0]
        missing = self._missing(case, values.keys() | {target})
        if missing:
            raise TypeError(f"{self.name}: finding {target} needs {', '.join(missing)} too")
        sides, nodes = self.equation_of(case)
        alone = next((i for i, n in enumerate(nodes) if isinstance(n, ast.Name) and n.id == target), None)
        if alone is None:
            raise TypeError(f"{self.name}: {target} isn't a side by itself, so it can't be written "
                            f"in terms of an unknown; it's found numerically when the unknown is")
        intermediates = self._intermediates_of(case)
        text = self._written_out([sides[1 - alone]], case, [n for n in intermediates if n not in values])[0]
        names = {n: sympy.Symbol(n, real=True) for n in [*self.symbols, *self.constants, *self.params]}
        expression = sympy.sympify(text, locals={**_SYMPY(), **names, "pi": sympy.pi}, rational=False)
        known = {**self.constants, **(case.params if case is not None else {}), **values}
        put = {}
        for name, value in known.items():
            if name not in names:
                continue
            magnitude = _quantity(value).to_base_units().magnitude if _is_quantity(value) else value
            if np.ndim(unknowns._magnitude(magnitude)) > 0 and not isinstance(magnitude, sympy.Basic):
                raise TypeError(f"{self.name}: an array and an unknown in one call; "
                                f"call it once for each element")
            put[names[name]] = magnitude
        expression = expression.subs(put)
        left = expression.free_symbols & set(names.values())
        if left:
            raise TypeError(f"{self.name}: {', '.join(map(str, left))} left in {target}")
        units = self.symbols[target].units
        base = _quantity(1, units).to_base_units().units
        found = _quantity(expression, base).to(units)
        if _accuracy.following() and target == self._uncertain:
            changes = {cause: found.magnitude*fraction for cause, fraction in self._accuracy_of(values, options)}
            _expressions.attach(found, {**(_expressions.changes_of(found) or {}), **changes})
        return found

    def _closed_form(self, target, of, variable, values, case):
        """`target` in `case` as a sympy expression of `variable`'s
        symbol, the other symbols' values put in: the variable's magnitude
        in its units in, `target`'s in its declared units out

        :raises ValueError: if sympy gives none (or more than one), or a
            unit is offset (°C), which a closed form can't scale
        """
        import sympy

        from .._showcalc import unknowns

        sides, nodes = self.equation_of(case)
        alone = next((i for i, n in enumerate(nodes) if isinstance(n, ast.Name) and n.id == target), None)
        if alone is not None:
            text = sides[1 - alone]
        else:
            texts = self._solved_texts(sides, target, case=case)
            if len(texts) != 1:
                raise ValueError(f"{len(texts)} forms of {target}")
            text = texts[0]
        # every intermediate not given written out: what's left is symbols
        intermediates = self._intermediates_of(case)
        text = self._written_out([text], case, [n for n in intermediates if n not in values])[0]
        names = {n: sympy.Symbol(n, real=True) for n in [*self.symbols, *self.constants, *self.params]}
        expression = sympy.sympify(text, locals={**_SYMPY(), **names, "pi": sympy.pi}, rational=False)

        def scale(units):
            """the magnitude of 1 `units` in base units, refusing an offset"""
            if _quantity(0, units).to_base_units().magnitude != 0:
                raise ValueError(f"{units} is an offset unit")
            return _quantity(1, units).to_base_units().magnitude

        known = {**self.constants, **(case.params if case is not None else {}), **values}
        put = {}
        for name, value in known.items():
            if name not in names:
                continue
            if _is_quantity(value):
                put[names[name]] = float(value.magnitude) * scale(value.units)
            else:
                put[names[name]] = float(value)
        symbol = unknowns._magnitude(variable)
        variable_units = getattr(variable, "units", None)
        put[names[of]] = symbol * scale(variable_units if variable_units is not None else "")
        expression = expression.subs(put) / scale(self.symbols[target].units)
        if expression.free_symbols - {symbol}:
            raise ValueError(f"{', '.join(map(str, expression.free_symbols - {symbol}))} left in it")
        return expression

    def _array_shape(self, given):
        """The shape the symbols' array values in `given` broadcast to,
        or ``None`` if none is an array

        :raises ValueError: if their shapes don't broadcast
        """
        shapes = {name: np.shape(value.magnitude if _is_quantity(value) else value)
                  for name, value in given.items()
                  if name in self.symbols and not isinstance(value, (str, bool))
                  and np.ndim(value.magnitude if _is_quantity(value) else value) > 0}
        if not shapes:
            return None
        try:
            return np.broadcast_shapes(*shapes.values())
        except ValueError:
            shown = ", ".join(f"{n} {s}" for n, s in shapes.items())
            raise ValueError(f"{self.name}: arrays of shapes that don't broadcast together: {shown}") from None

    def _evaluate_near(self, target, bounds, given, shape):
        """:meth:`evaluate` for many values close to each other, the
        trials of an uncertainty, of a symbol found numerically: solved for
        once, at their middle, and from there for all of them together by
        Newton's method. One that doesn't get there, or is in another case,
        is solved for on its own, and one given a value that isn't a number
        has none."""
        names = [name for name, value in given.items() if name in self.symbols and not isinstance(value, (str, bool))
                 and np.ndim(getattr(value, "magnitude", value)) > 0]
        if len(shape) > 1:  # an array's elements, each with its own trials
            found = np.empty(shape)
            units = self.symbols[target].units
            for index in np.ndindex(shape[1:]):
                one = dict(given)
                for name in names:
                    value = given[name]
                    trials = np.broadcast_to(getattr(value, "magnitude", value), shape)[(slice(None), *index)]
                    one[name] = _quantity(trials, value.units) if _is_quantity(value) else trials
                found[(slice(None), *index)] = self._evaluated(target, bounds, one).to(units).magnitude
            return _quantity(found, units)

        def some(pick):
            return {name: pick(value) if name in names else value for name, value in given.items()}

        def middle(value):
            if not _is_quantity(value):
                return float(np.nanmedian(value))
            return _quantity(float(np.nanmedian(value.magnitude)), value.units)

        around = some(middle)
        start = self._evaluate(target, bounds, around, warn=False)
        units = self.symbols[target].units
        there, options = self._split(around, target)
        case, = [c for c in self._candidates(there, options) if c is None or c.condition is None
                 or c.condition.holds(self._condition_magnitudes({**there, target: start})) is not False]
        values, _ = self._split(given, target)

        def off(x):
            trial = {**values, target: _quantity(x[:, 0], units)}
            difference = _quantity(self._side(0, trial, case)) - _quantity(self._side(1, trial, case))
            return np.broadcast_to(difference.to_base_units().magnitude, shape)[:, None]

        size = np.array([abs(start.magnitude) or 1.0])
        found = _uncertainty._monte_carlo.solved(off, np.full((shape[0], 1), start.magnitude), size)[:, 0]
        magnitudes = self._condition_magnitudes({**values, target: _quantity(found, units)})
        given_all = np.logical_and.reduce([np.isfinite(np.broadcast_to(getattr(given[name], "magnitude", given[name]), shape))
                                           for name in names])
        for i in np.flatnonzero(given_all):
            its = {name: m[i] if np.ndim(m) else m for name, m in magnitudes.items()}
            if np.isfinite(found[i]) and (case is None or case.condition is None or case.condition.holds(its) is not False):
                continue
            try:
                found[i] = self._evaluate(target, bounds, some(lambda value: value[i]), warn=False).magnitude
            except (TypeError, ValueError):
                found[i] = np.nan
        return _quantity(found, units)

    def _evaluate_each(self, target, bounds, given, shape):
        """:meth:`evaluate` for each element of `given`'s arrays, which
        broadcast to `shape`, put together in an array of that shape"""
        arrays = {}
        for name, value in given.items():
            if name not in self.symbols or isinstance(value, (str, bool)):
                continue
            magnitude = value.magnitude if _is_quantity(value) else value
            if np.ndim(magnitude) > 0:
                arrays[name] = (np.broadcast_to(np.asarray(magnitude), shape),
                                value.units if _is_quantity(value) else None)
        found = []
        for index in np.ndindex(shape):
            one = dict(given)
            for name, (magnitudes, units) in arrays.items():
                element = magnitudes[index].item()
                one[name] = element if units is None else _quantity(element, units)
            try:
                found.append(self._evaluate(target, bounds, one, warn=False).magnitude)
            except ValueError as error:
                where = index[0] if len(shape) == 1 else index
                shown = ", ".join(f"{n} = {_format_value(one[n])}" for n in arrays)
                raise type(error)(f"{error} (element {where}: {shown})") from None
        value = _quantity(np.array(found, dtype=float).reshape(shape), self.symbols[target].units)
        values, options = self._split(given, target)
        self._warn_range({**values, target: value}, options)
        return value

    def _evaluate(self, target, bounds, given, warn=True):
        """:meth:`evaluate` for values that are numbers, or arrays whose
        elements share a case; `warn` false leaves out the range warning"""
        _sources.record_formula(self)
        self._need_equation()
        if target not in self.equation_symbols:
            raise ValueError(f"{self.name}: {target!r} isn't a symbol of its equation "
                             f"({', '.join(self.equation_symbols)}).{_did_you_mean(target, self.equation_symbols)}")
        values, options = self._split(given, target)
        candidates = self._candidates(values, options)
        lacking = []  # (case, the symbols it needs that aren't given)
        if self.per_case:
            # only the equations of the cases that can apply need their
            # symbols; a case short of some is tried only if no other is
            candidates = [c for c in candidates if target in self._symbols_of(c)]
            if not candidates:
                raise ValueError(f"{self.name}: {target} isn't in the equation of the case that applies")
            for case in candidates:
                missing = self._missing(case, values.keys() | {target})
                if missing:
                    lacking.append((case, missing))
            short = {id(c) for c, _ in lacking}
            complete = [c for c in candidates if id(c) not in short]
            if not complete:
                missing = list(dict.fromkeys(n for _, m in lacking for n in m))
                raise TypeError(f"{self.name}: finding {target} needs {', '.join(missing)} too")
            candidates = complete
        else:
            missing = self._missing(candidates[0], values.keys() | {target})
            if missing:
                raise TypeError(f"{self.name}: finding {target} needs {', '.join(missing)} too")
        results = []
        for case in candidates:
            for root in self._solve(target, values, case, bounds):
                if case is not None and case.condition is not None:
                    trial = self._condition_magnitudes({**values, target: root})
                    if case.condition.holds(trial) is False:
                        continue
                results.append((root, case))
        if not results:
            if lacking:
                missing = list(dict.fromkeys(n for _, m in lacking for n in m))
                raise TypeError(f"{self.name}: no value of {target} satisfies the equation of a case "
                                f"it has every symbol for; the others need {', '.join(missing)} too")
            raise ValueError(f"{self.name}: no value of {target} satisfies the equation"
                             + (" in any of its cases" if self.cases else ""))
        if len(results) > 1:
            in_range = [r for r in results if not self._failures({**values, target: r[0]}, case=r[1])]
            if len(in_range) == 1:
                results = in_range
            else:
                shown = ", ".join(_format_value(r[0]) for r in results)
                raise ValueError(f"{self.name}: {target} could be {shown}; give bounds=(low, high)")
        value, case = results[0]
        self._record_libraries(target, case)
        if warn:
            self._warn_range({**values, target: value}, case=case)
        return value

    def _record_libraries(self, target, case):
        """Note the libraries that worked `target` out of `case`'s equation"""
        nodes = self.equation_of(case)[1]
        _libraries.note_functions(self._functions_of(case))
        if not any(isinstance(node, ast.Name) and node.id == target for node in nodes):
            _sources.record_software("SciPy", "solving equations")  # see _roots

    def _functions_of(self, case):
        """The functions `case`'s equation calls, in order of first use"""
        nodes = [*self.equation_of(case)[1], *(node for _, node in self._intermediates_of(case).values())]
        names = dict.fromkeys(n.func.id for node in nodes for n in ast.walk(node)
                              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name))
        return [FUNCTIONS[name][0] for name in names if name in FUNCTIONS]

    def balance(self, **given: Any) -> Balance:
        """Check whether the two sides agree for a value of every symbol::

            check = kj.formulas.ideal_gas_law.balance(p=Quantity(100, "kPa"), v=Quantity(0.861, "m^3/kg"),
                                                      R=Quantity(0.287, "kJ/kg/K"), T=Quantity(300, "K"))
            check           # Ideal gas law: 86.1 kJ/kg = 86.1 kJ/kg ✓
            bool(check)     # True: these are air's values

        :param **given: every symbol's value, and the options
        :returns: the two sides' values; it's true when they agree within the
            ``display.check_tolerance`` setting
        """
        _sources.record_formula(self)
        self._need_equation()
        values, options = self._split(given)
        case = self._candidates(values, options)[0]
        missing = self._missing(case, values.keys())
        if missing:
            raise TypeError(f"{self.name}: checking it needs {', '.join(missing)} too")
        lhs, rhs = (self._side(i, values, case) for i in (0, 1))
        _libraries.note_functions(self._functions_of(case))
        self._warn_range(values, case=case)
        return Balance(self, lhs, rhs)

    def check(self, **given: Any) -> RangeCheck:
        """Check some values against the formula's range::

            print(kj.formulas.dittus_boelter.check(Re_D=5000, Pr=7))
            # Dittus–Boelter:
            #   Re_D >= 1e4: NOT MET
            #   0.6 <= Pr <= 160: met
            #   L/D >= 10: not checked (a value it needs wasn't given)

        :param **given: the symbols' values, and the options
        :returns: each condition of the range, with whether it's met, isn't
            met, or wasn't checked because a value it needs wasn't given
        """
        values, options = self._split(given)
        magnitudes = self._magnitudes(self._range_values(values, options))
        return RangeCheck(self, [(c, c.holds(magnitudes)) for c in self.range])

    def _need_equation(self):
        if not self.computes:
            names = ", ".join(self.see_also) or "none listed"
            raise TypeError(f"{self.name} is only shown; see also: {names}")

    def _namespace(self, values, case):
        namespace = dict(_NUMPY)
        namespace.update(self.constants)
        if case is not None:
            namespace.update(case.params)
        namespace.update(values)
        if self.intermediates or (case is not None and case.intermediates):
            self._work_out(namespace, case, set(values))
        return namespace

    def _side(self, index, values, case):
        code = compile(ast.Expression(self.equation_of(case)[1][index]), f"<{self.id}>", "eval")
        return eval(code, {"__builtins__": {}}, self._namespace(values, case))

    def _solve(self, target, values, case, bounds):
        """The values of `target` that satisfy the equation in `case`"""
        units = self.symbols[target].units
        for index, node in enumerate(self.equation_of(case)[1]):
            if isinstance(node, ast.Name) and node.id == target:
                other = self._side(1 - index, values, case)
                try:
                    return [_quantity(other).to(units)]
                except Exception as error:
                    raise FormulaError(
                        f"{self.name}: its equation gives {target} in {_quantity(other).units:~P}, "
                        f"not {_units_text(units)} ({error})") from None
        return self._roots(target, values, case, bounds)

    def _roots(self, target, values, case, bounds):
        from .._lazy import scipy

        units = self.symbols[target].units

        def residual(x):
            trial = {**values, target: _quantity(x, units)}
            lhs, rhs = self._side(0, trial, case), self._side(1, trial, case)
            difference = _quantity(lhs) - _quantity(rhs)
            size = abs(_quantity(lhs).to_base_units().magnitude) + abs(_quantity(rhs).to_base_units().magnitude)
            return float(difference.to_base_units().magnitude), size

        if any(np.ndim(v.magnitude) > 0 for v in values.values()):
            # evaluate() finds each element on its own
            raise TypeError(f"{self.name}: {target} is found numerically one value at a time")

        def residuals(xs):
            """The residual at every trial value at once"""
            trial = {**values, target: _quantity(xs, units)}
            lhs, rhs = self._side(0, trial, case), self._side(1, trial, case)
            difference = (_quantity(lhs) - _quantity(rhs)).to_base_units().magnitude
            return np.broadcast_to(np.asarray(difference, dtype=float), xs.shape)

        low, high = self._bounds(target, bounds)
        grid = _grid(low, high, self.symbols[target].positive)
        samples = None
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                # the whole grid in one evaluation: an equation is numpy's arithmetic
                found = residuals(np.array(grid, dtype=float))
                samples = [(x, float(r)) for x, r in zip(grid, found) if np.isfinite(r)]
            except Exception as error:
                logger.debug("%s: residual one trial value at a time: %s", self.id, error)
            if samples is None:
                samples = []
                for x in grid:
                    try:
                        r, _ = residual(x)
                    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                        continue
                    if np.isfinite(r):
                        samples.append((x, r))
            roots = []
            for (xa, ra), (xb, rb) in zip(samples, samples[1:]):
                if ra == 0:
                    roots.append(xa)
                elif ra * rb < 0:
                    root = scipy.optimize.brentq(lambda x: residual(x)[0], xa, xb, xtol=1e-14, rtol=1e-12)
                    r, size = residual(root)
                    # not a pole: tiny next to the sides, or next to the samples
                    # around it (both sides can vanish at a root)
                    if abs(r) <= 1e-6 * max(size, 1e-300) or abs(r) <= 1e-6 * max(abs(ra), abs(rb)):
                        roots.append(root)
            if samples and samples[-1][1] == 0:
                roots.append(samples[-1][0])
        unique = []
        for root in roots:
            if not any(math.isclose(root, u, rel_tol=1e-9, abs_tol=1e-300) for u in unique):
                unique.append(root)
        return [_quantity(root, units) for root in unique]

    def _bounds(self, target, bounds):
        units = self.symbols[target].units
        if bounds is not None:
            low, high = (None if b is None else (b.to(units).magnitude if _is_quantity(b) else b)
                         for b in bounds)
            return low, high
        low = high = None
        known = self._magnitudes({n: v for n, v in self.defaults.items() if n != target})
        for condition in self.range:
            lo, hi = condition.bounds(target, known)
            low = lo if low is None or (lo is not None and lo > low) else low
            high = hi if high is None or (hi is not None and hi < high) else high
        return low, high

    # ---------------------------------------------------------------- range

    def _range_values(self, values, options=None, case=None):
        """`values` with the intermediates that the range tests, and that
        they give, added: the formula's own, and those of `case`, or of the
        only case that applies to them and `options`"""
        values = {n: v for n, v in values.items() if n in self.symbols}
        tested = set().union(*(c.names for c in self.range)) - values.keys()
        if not tested.intersection(self.all_intermediates):
            return values
        if case is None and not tested.intersection(self.all_intermediates) <= self.intermediates.keys():
            try:
                found = self._candidates(values, options or {})
            except (TypeError, ValueError):
                found = []  # an option that the cases need isn't given, or none applies
            case = found[0] if len(found) == 1 else None
        try:
            namespace = self._namespace(values, case)
        except (ArithmeticError, TypeError, ValueError):
            return values  # no value for them, such as a division by zero
        worked = {n: namespace[n] for n in self._intermediates_of(case) if n in tested and n in namespace}
        return values | {n: v for n, v in worked.items() if not np.iscomplexobj(v.magnitude)}

    def _range_about(self, name):
        """The conditions of its range that test `name`, or an intermediate
        whose value depends on it"""
        depending = {name}
        for case in self.cases or [None]:
            depending |= {n for n, uses in self._depends_on(case).items() if name in uses}
        return [c for c in self.range if c.names & depending]

    def _failures(self, values, options=None, case=None):
        magnitudes = self._magnitudes(self._range_values(values, options, case))
        return [c for c in self.range if c.holds(magnitudes) is False]

    def _warn_range(self, values, options=None, case=None):
        if _uncertainty.perturbing():
            return  # a value raised or lowered by its uncertainty, to find the result's: not the notebook's own
        values = self._range_values(values, options, case)
        failures = self._failures(values)
        if not failures:
            return
        from .._params import params

        mode = params["formulas.out_of_range"]
        if mode == "ignore":
            return
        shown = ", ".join(f"{n} = {_format_value(values[n])}" for c in failures for n in sorted(c.names)
                          if n in values)
        message = (f"{self.name} is used outside its range ({'; '.join(c.text for c in failures)}): "
                   f"{shown}")
        if mode == "error":
            raise FormulaRangeError(message)
        if _uncertainty.trying():
            return  # not the answer yet
        collected = _RANGE_NOTES.get()
        if collected is not None:
            # %%kilojoule puts it under the line (see range_notes)
            collected.append(RangeNote(self, tuple(failures), dict(values), message))
            return
        warnings.warn(message, FormulaRangeWarning, skip_file_prefixes=_skip_prefixes())

    # ----------------------------------------------------------- rearranging

    def solved_for(self, target: str) -> Formula | list[Formula]:
        """The formula rearranged for another of its symbols, with algebra::

            f = kj.formulas.newton_cooling.solved_for("T_s")
            f.equation                                    # 'T_s = T_inf + q/(A_s*h)'
            f(q=Quantity(3, "kW"), h=Quantity(25, "W/m^2/K"), A_s=Quantity(2, "m^2"),
              T_inf=Quantity(20, "degC")).to("degC")      # 80 °C

        The result has the same cases, range and sources.

        :param target: the symbol to solve for
        :returns: the rearranged formula; or a list of them, when there's
            more than one root
        :raises ValueError: if there's no closed form. :meth:`evaluate` still
            finds a value numerically
        """
        self._need_equation()
        if target not in self.equation_symbols:
            raise ValueError(f"{self.name}: {target!r} isn't a symbol of its equation "
                             f"({', '.join(self.equation_symbols)})")
        if not self.per_case:
            texts = self._solved_texts(self.sides, target, case=self.cases[0] if self.cases else None)
            formulas = [self._rearranged(target, text) for text in texts]
            _sources.record_software("SymPy", "rearranging formulas")
            return formulas[0] if len(formulas) == 1 else formulas
        # each equation rearranged: the formula's (if a case uses it) and
        # each case's own
        equation, cases = None, []
        for case in self.cases:
            if case.sides and target not in self._symbols_of(case):
                raise ValueError(f"{self.name}: {target} isn't in the equation for {case.when}")
            sides = case.sides or self.sides
            texts = self._solved_texts(sides, target, f" for {case.when}", case)
            if len(texts) > 1:
                raise ValueError(f"{self.name} has more than one form for {target} for {case.when}; "
                                 f"evaluate({target!r}, ...) finds its value numerically")
            if case.sides:
                cases.append(f"{target} = {texts[0]}")
            else:
                equation = texts[0]
                cases.append(None)
        _sources.record_software("SymPy", "rearranging formulas")
        return self._rearranged(target, equation, cases)

    def _solved_texts(self, sides, target, which="", case=None):
        """`sides` solved for `target` with sympy: the other side's text,
        one for each root. An intermediate `target` is in is written out
        first (`case`'s, or the formula's)."""
        import sympy

        sides = self._with_target_written_out(sides, case, target)

        symbols = {n: sympy.Symbol(n, positive=True) if self.symbols[n].positive else sympy.Symbol(n, real=True)
                   for n in self.symbols}
        others = {n: sympy.Symbol(n, real=True) for n in (*self.constants, *self.params)}
        # each decimal stands in for a symbol while sympy solves, so the
        # result keeps 0.023 as written rather than 23/1000 or 111.645...
        numbers_for = {}
        sides = [_decimals_as_names(side, numbers_for) for side in sides]
        placeholders = {n: sympy.Symbol(n, positive=True) for n in numbers_for}
        namespace = {**_SYMPY(), **symbols, **others, **placeholders, "pi": sympy.pi}
        lhs, rhs = (sympy.sympify(side, locals=namespace, rational=True) for side in sides)
        try:
            solutions = sympy.solve(sympy.Eq(lhs, rhs), symbols[target])
        except NotImplementedError:
            solutions = []
        if not solutions:
            raise ValueError(f"sympy found no closed form of {self.name} for {target}{which}; "
                             f"evaluate({target!r}, ...) finds its value numerically")
        return [rename(_python_text(_factored(s)), numbers_for) for s in solutions]

    def _rearranged(self, target, text, case_equations=None):
        """It as a formula for `target`: `text` its equation's other side,
        and `case_equations` each case's own equation (``None`` where it
        uses the formula's)"""
        fields = self._fields()
        fields.update(
            name=f"{self.name}, solved for {target}",
            equation=None if text is None else f"{target} = {text}", output=target,
            display=None, examples=())
        if case_equations is not None:
            for entry, equation in zip(fields["cases"], case_equations):
                if equation is not None:
                    entry["equation"] = equation
        # the target is found, not worked out; nor is it a function of itself
        fields["intermediates"].pop(target, None)
        for entry in fields["cases"]:
            entry.get("intermediates", {}).pop(target, None)
        if fields["function_of"] == target:
            fields["function_of"] = None
        fields["charts"] = ()
        formula = Formula(f"{self.id}_for_{target}", set=self.set, source=self.source_file, **fields)
        # what's found isn't given by its default, which a call would check it against
        formula.defaults.pop(target, None)
        formula._annotations = list(self._annotations)
        formula._set_references = self._set_references
        formula._uncertain = self._uncertain
        formula._accuracy_name = self._accuracy_name
        return formula

    def _fields(self):
        """Its fields as Formula(...) takes them"""
        return dict(
            name=self.name, kind=self.kind, equation=self.equation, output=self.output,
            display=self.display, description=self.description, note=self.note,
            instructions=self.instructions, assumptions=self.assumptions,
            range=[c.text for c in self.range],
            references=[{"key": k, "where": w} for k, w in self._references],
            applies_to=dict(self.applies_to),
            symbols={n: {k: getattr(s, k) for k in _SYMBOL_FIELDS} for n, s in self.symbols.items()},
            constants={n: f"{v.magnitude} {v.units}" for n, v in self.constants.items()},
            intermediates={n: text for n, (text, _) in self.intermediates.items()},
            options={n: list(c) for n, c in self.options.items()},
            cases=[_case_field(c) for c in self.cases], function_of=self.function_of,
            examples=[dict(e) for e in self.examples], aliases=self.aliases,
            see_also=self.see_also,
            figures=[_figures.field(f) for f in self._figures],
            charts=[_charts.field(c) for c in self._charts],
            uncertainty=[row.field() for row in self.uncertainty],
        )

    # --------------------------------------------------------------- showing

    def show(self, /, *, show: str | None = None, box: bool = False, emph: bool = False, hide: bool = False,
             label: str | None = None, note: bool = True, **symbols: Any) -> Equation:
        """Show the formula as an equation, with the notebook's own names::

            f.show(q="qdot_conv", T_s="T[2]", show="sn")

        :param show: the forms shown: ``"s"`` in symbols, ``"n"`` with the
            known values in place, or ``"sn"`` for both
        :param box: ``True`` boxes the last line
        :param emph: ``True`` puts the last line in the emphasis style
        :param hide: ``True`` doesn't show it
        :param label: a label, which numbers the equation
        :param note: ``False`` leaves out its note and its source
        :param **symbols: the notebook's expression for each of its symbols,
            as text (``Re_D="Re_D_air"``, ``h_i="h[1]"``), or a value; an
            option (``process="cooling"``) picks a case
        :returns: the equation, which is shown where it's made
        """
        from .. import display

        frame = sys._getframe(1)
        try:
            namespace = display._frame_namespace(frame)
        finally:
            del frame
        return display.Equation(self, show=show, box=box, emph=emph, hide=hide, label=label,
                                namespace=namespace, note=note, **symbols)

    def _equation_source(self, symbols, namespace, note=True):
        """What :class:`~kilojoule.display.Equation` renders for it:
        ``(text, namespace, latex names, note)``

        :param symbols: symbol -> a string (the notebook's expression) or
            a value; option -> choice
        :param namespace: where the notebook's names are read
        """
        values, options, text_for = {}, {}, {}
        for name, binding in symbols.items():
            if name in self.options:
                options.update(self._split({name: binding})[1])
            elif name not in self.symbols:
                self._split({name: binding})  # raises with the names it takes
            elif isinstance(binding, str):
                try:
                    ast.parse(binding.strip(), mode="eval")
                except SyntaxError:
                    raise SyntaxError(f"{self.name}: {name}={binding!r} isn't an expression") from None
                text_for[name] = binding.strip()
            else:
                values[name] = self._convert(name, binding)
        use_display = self.display and not symbols
        if not self.computes and not use_display:
            use_display = True
        mapping = {n: (t if _is_atom(t) else f"({t})") for n, t in text_for.items()}

        # the notebook's names an expression reads, and nothing else of the
        # notebook's: a symbol the formula keeps is its own, not a variable
        # the notebook happens to have
        kept = (set(self.symbols) - set(text_for)) | set(self.constants) | set(self.params)
        shown = {}
        for name, expression in text_for.items():
            for used in _names(ast.parse(expression, mode="eval")):
                if used in kept:
                    raise ValueError(
                        f"{self.name}: {name}={expression!r} uses {used}, which is also one of "
                        f"its own symbols; give {used} too, or use another name")
                if used in namespace:
                    shown[used] = namespace[used]
        shown.update(values)
        shown.update(self.constants)

        # a case, when the options and the values given decide it
        case = None
        if self.cases:
            known = dict(values)
            for name, expression in text_for.items():
                value = _simple_value(expression, namespace)
                if value is not None:
                    try:
                        known[name] = self._convert(name, value)
                    except TypeError:
                        pass
            try:
                found = self._candidates(known, options, need_options=False)
            except ValueError:
                found = []
            needs_choice = any(k not in options for c in self.cases for k in c.options)
            if len(found) == 1 and not (needs_choice and not options):
                case = found[0]
                shown.update(case.params)
        latex = {n: self.symbols[n].latex for n in self.symbols if n not in text_for and self.symbols[n].latex}
        if use_display:
            text = rename(self.display, mapping)
            names = _names_in(self.display) or list(self.symbols)  # (a display form in LaTeX names none)
        elif self.per_case and case is None:
            text = self._piecewise(mapping, latex)
            names = _ordered_names([n for c in self.cases for n in self.equation_of(c)[1]])
        else:
            sides, nodes = self.equation_of(case)
            text = rename(f"{sides[0]} = {sides[1]}", mapping)
            names = _ordered_names(nodes)
        if not note:
            return text, shown, latex, None
        # each symbol the equation is shown with: the notebook's name for it, or its own; one given
        # as a value or as a longer expression isn't a variable to say anything of
        defined = []
        for name in dict.fromkeys(n for n in names if n in self.symbols and n not in values):
            if name not in text_for:
                defined.append((_render_latex(name, latex), name))
            elif _is_atom(text_for[name]):
                defined.append((_render_latex(text_for[name]), name))
        # (with no case chosen it's shown in symbols, a default's among them)
        return text, shown, latex, self._shown(case, given=set(symbols), mapping=mapping, defined=defined,
                                               defaults=case is not None)

    def _piecewise(self, mapping=None, latex_names=None):
        """Its cases' equations, each with when it applies, as raw LaTeX
        (a ``$…$`` equation): ``\\begin{cases} … \\end{cases}``"""
        mapping = mapping or {}
        latex_names = self._latex_names() if latex_names is None else latex_names
        rows = []
        for case in self.cases:
            sides, _ = self.equation_of(case)
            equation = " = ".join(_render_latex(rename(side, mapping), latex_names) for side in sides)
            rows.append(f"{equation} & {self._when_latex(case, text=True)}")
        return "$\\begin{cases} " + " \\\\ ".join(rows) + " \\end{cases}$"

    def _when_latex(self, case, text=False):
        """When `case` applies: its condition as math and its options, as
        Markdown (``$Re_D \\le 2300$, process = heating``), or as LaTeX
        if `text` (the options in ``\\text{}``)"""
        latex = self._latex_names()
        options = [f"{k} = {v}" for k, v in case.options.items()]
        condition = [case.condition.latex(latex)] if case.condition is not None else []
        if text:
            from .._showcalc.render import _text_latex

            return ",\\ ".join(condition + [_text_latex(o) for o in options])
        return ", ".join([f"${c}$" for c in condition] + options)

    def _shown(self, case=None, given=None, mapping=None, where=True, accuracy=None, defined=None, defaults=True):
        """The text around its equation where it's shown, a :class:`Shown`:
        its name and source to introduce it; after it, a sentence that
        begins "where" and says what each variable is, the case used (with
        the defaults it used, when `given`, the names given, leaves them
        out) and what its intermediates are (unless not `where`: shown
        written out), then its notes, and with cases and none chosen the
        cases table; and a footnote with its uncertainty

        :param mapping: symbol -> the notebook's expression for it
        :param accuracy: the rows of its ``uncertainty`` that apply, if
            that's known
        :param defined: the variables the equation is shown with,
            ``(LaTeX, symbol)`` pairs in the order they're first used
            (default: its own symbols, those its equation has)
        :param defaults: whether to say which defaults it used
        """
        name = lead = self._text_markdown(self.name)
        if self.citations:
            cited = [c.parenthetical for c in self.citations]
            lead = _without_author(name, cited) + f" ({_texts.escaped('; '.join(cited))})"
        if defined is None:
            defined = self._own_variables(case)
        # a symbol the formula says nothing of has nothing to say here, and a name that says what
        # its output is needs no "Re is the Reynolds number" after it
        items = [f"${latex}$ is {self._quantity_markdown(symbol)}" for latex, symbol in defined
                 if self.symbols[symbol].label != symbol
                 and not (symbol == self.output and self.symbols[symbol].label.lower() == self.name.lower())]
        # each value is an item of its own, so that the list's only "and" is the one before its last item
        if where and (case is not None or not self.per_case):
            # an intermediate the call gives is the notebook's value, not worked out
            items += [f"${part}$" for part in self._where_parts(case, mapping, leave_out=given or ())]
        if defaults:
            items += [_texts.escaped(f"{used} (its default)") for used in self._defaults_used(case, given)]
        if case is not None:
            # a case's own equation, written out above with the notebook's names, isn't said again
            values = self._case_values(case, equation=where)
            if values:
                # (last, so that the case they're for ends the sentence)
                values[-1] += f" for {self._when_latex(case)}"
                items += [_texts.escaped(value) for value in values]
            else:
                # nothing to give a value of: the case goes with the name, "Moody friction factor, for Re < 2300:"
                lead += _texts.escaped(f", for {self._when_latex(case)}")
        sentences = [f"where {_listed(items)}."] if items else []
        if case is None and self.params:
            latex = self._latex_names()
            sentences.append(f"The table below gives {_listed([f'${_render_latex(n, latex)}$' for n in self.params])}.")
        sentences += [self._text_markdown(note).rstrip(".") + "." for note in self.notes]
        after = " ".join(sentences)
        if case is None and self._has_cases_table:
            after = "\n\n".join(filter(None, [after, self._cases_table()]))
        footnote = ""
        if _accuracy.following():
            footnote = _accuracy.footnote(self, self.uncertainty if accuracy is None else accuracy,
                                          case.options if case is not None else {})
        return Shown(name, lead, after, footnote)

    def _own_variables(self, case):
        """``(LaTeX, symbol)`` for each symbol of the equation `case` uses,
        in the order they're first used: of every case's equation, where
        they have their own and no case is chosen, and every symbol it has
        where it has no equation to compute with"""
        if self.per_case and case is None:
            nodes = [n for c in self.cases for n in self.equation_of(c)[1]]
        else:
            nodes = self.equation_of(case)[1]
        names = [n for n in _ordered_names(nodes) if n in self.symbols] if nodes else list(self.symbols)
        latex = self._latex_names()
        return [(_render_latex(name, latex), name) for name in dict.fromkeys(names)]

    def _quantity_markdown(self, name):
        """What a symbol is, as a sentence says it: ``the Reynolds number``,
        ``Chisholm's parameter``, or what it's worked out as, as math"""
        text = self.symbols[name].label
        first = text.split()[0] if text.split() else ""
        # "L/r" and "1 + H^2" are math, and so is a letter by itself, but for "a"
        plain = re.fullmatch(r"[A-Za-z][A-Za-z-]*", first) and (len(first) > 1 or first in ("a", "A"))
        article = "" if not plain or first.lower() in ("the", "a", "an", "its", "their") else "the "
        return article + self._text_markdown(text)

    def _case_latex(self, case):
        """A case as Markdown with math: ``$4000 \\le Re_D < 40000$: $C = 0.193$``"""
        return f"{self._when_latex(case)}: {', '.join(self._case_values(case))}"

    def _case_values(self, case, equation=True):
        r"""A case's own equation (unless not `equation`) and coefficients
        as math: ``["$C = 0.193$", "$m = 0.618$"]``"""
        latex = self._latex_names()
        values = [f"${_render_latex(k, latex)} = {_value_latex(v)}$" for k, v in case.params.items()]
        if case.sides and equation:
            values.insert(0, "$" + " = ".join(_render_latex(side, latex) for side in case.sides) + "$")
        return values

    @property
    def _has_cases_table(self):
        """Whether its cases have a table to show: coefficients, or
        intermediates of their own"""
        return bool(self.cases and (self.params or any(c.intermediates for c in self.cases)))

    def _where_parts(self, case, mapping=None, leave_out=(), own=False):
        """Its intermediates as LaTeX, ``m = \\sqrt{…}``, those the equation
        `case` uses (with ``None`` and cases of their own, every case's
        equation and the formula's intermediates), in order of first use

        :param mapping: symbol -> the notebook's expression for it
        :param leave_out: names not to list
        :param own: only `case`'s own intermediates
        """
        if case is None and self.per_case:
            nodes = [n for c in self.cases for n in self.equation_of(c)[1]] + list(self._nodes)
        else:
            nodes = self.equation_of(case)[1]
        intermediates = case.intermediates if own else self._intermediates_of(case)
        if not intermediates:
            return []
        mapping = mapping or {}
        latex = {n: s.latex for n, s in self.symbols.items() if n not in mapping and s.latex}
        names = [n for n in self._expanded_names(nodes, case) if n in intermediates and n not in leave_out]
        if own:
            names += [n for n in intermediates if n not in names and n not in leave_out]
        return [f"{_render_latex(rename(n, mapping), latex)} = "
                f"{_render_latex(rename(intermediates[n][0], mapping), latex)}" for n in names]

    def _where_markdown(self, case, mapping=None, leave_out=()):
        """``where $m = …$, $M = …$``, or ``""`` if it has none"""
        parts = self._where_parts(case, mapping, leave_out)
        return "where " + ", ".join(f"${p}$" for p in parts) if parts else ""

    def _cases_table(self):
        """Its cases as a Markdown table: when each applies, its
        coefficients, and the intermediates it has of its own"""
        latex_names = self._latex_names()
        where = any(c.intermediates for c in self.cases)
        header = ["When", *self.params]
        lines = ["| " + " | ".join(f"${_render_latex(h, latex_names)}$" if i else h
                                   for i, h in enumerate(header)) + (" | Where |" if where else " |"),
                 "|" + "---|" * (len(header) + where)]
        for case in self.cases:
            cells = [self._when_latex(case)]
            cells += [_format_value(case.params[p]) if p in case.params else "—" for p in self.params]
            if where:
                cells.append(", ".join(f"${p}$" for p in self._where_parts(case, own=True)) or "—")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _defaults_used(self, case, given):
        r"""``["$\mathrm{Re}_{cr} = 2300$"]``: the defaults the equation of
        `case` uses that `given` (names) leaves out; none where no case is
        chosen yet"""
        if given is None or not self.defaults or (case is None and (self.cases or not self.sides)):
            return []
        used = set(self._symbols_of(case))
        if case is not None and case.condition is not None:
            used |= case.condition.names
        names = [n for n in self.defaults if n in used and n not in given]
        latex = self._latex_names()
        return [f"${_render_latex(n, latex)} = {_value_latex(self.defaults[n])}$" for n in names]

    def markdown(self) -> str:
        """Everything about the formula, as Markdown: its general form, note,
        cases, figures, range, assumptions, symbols, instructions and sources,
        and a link to its docs::

            text = kj.formulas.reynolds_number.markdown()
            text.splitlines()[0]      # '**Reynolds number** · definition · `fluids.reynolds_number`'

        :returns: the Markdown, with the equation as LaTeX
        """
        head, tail = self._markdown_parts()
        figures = self.figures
        listed = ""
        if figures:
            heading = "**Figure** (`.figures` shows it)" if len(figures) == 1 else "**Figures** (`.figures` shows them)"
            listed = heading + ":\n\n" + figures.markdown() + "\n\n"
        if self._charts:
            heading = "**Chart** (`.charts` draws it)" if len(self._charts) == 1 else "**Charts** (`.charts` draws them)"
            listed += heading + ": " + "; ".join(self._text_markdown(c.caption) for c in self._charts) + "\n\n"
        return head + listed + tail

    def _ipython_display_(self):
        # its figures between the general form and the rest
        from IPython.display import Markdown, display

        head, tail = self._markdown_parts()
        display(Markdown(head))
        if self.figures:
            self.figures._ipython_display_()
        if self._charts:
            self.charts._ipython_display_()
        display(Markdown(tail))

    def _markdown_parts(self):
        """``(head, tail)``: the name, description, general form, notes and
        cases; then the rest"""
        from .. import display

        latex_names = self._latex_names()
        lines = [f"**{self._text_markdown(self.name)}** · {self.kind} · `{self.qualified_id}`", ""]
        if self.description:
            lines += [self._text_markdown(self.description), ""]
        equation = display.Equation(self, hide=True, namespace={}, note=False)
        lines += [equation.markdown(), ""]
        where = self._where_markdown(None)
        if where:
            lines += [where, ""]
        if self.function_of:
            lines += [self._function_of_markdown(), ""]
        for note in self.notes:
            lines += [self._text_markdown(note), ""]
        if self._has_cases_table:
            lines += [self._cases_table(), ""]
        head, lines = "\n".join(lines).rstrip() + "\n\n", []
        if self.range:
            lines += ["**Range:** " + "; ".join(f"${c.latex(latex_names)}$" for c in self.range), ""]
        lines += self._accuracy_markdown(latex_names)
        if self.assumptions:
            lines += ["**Assumes:** " + "; ".join(self._text_markdown(a) for a in self.assumptions), ""]
        rows = []
        figures = self.figures
        for n, s in self.symbols.items():
            what = " ".join(filter(None, [self._text_markdown(s.quantity or s.description),
                                          _figures.reference(figures.numbers(n))]))
            if n in self.defaults:
                what = "; ".join(filter(None, [what, f"default {_texts.escaped(_format_value(self.defaults[n]))}"]))
            what = "; ".join(filter(None, [what, self._intermediate_markdown(n)]))
            rows.append(f"| ${_render_latex(n, latex_names)}$ | {what} | {_units_markdown(s.units)} |")
        if rows:
            lines += ["| Symbol | | Units |", "|---|---|---|", *rows, ""]
        if self.options:
            for n, choices in self.options.items():
                shown = _figures.reference(figures.numbers(n))
                lines += [f"**Option** `{n}`: " + ", ".join(f"`{c!r}`" for c in choices)
                          + (f" {shown}" if shown else ""), ""]
        for text in self.all_instructions:
            lines += [self._text_markdown(text), ""]
        related = self.related()
        if related:
            lines += ["**See also:** " + ", ".join(
                (f"[{f._text_markdown(f.name)}]({f.docs_url})" if f.docs_url else f._text_markdown(f.name))
                + f" `{f.qualified_id}`" for f in related), ""]
        if self.citations:
            lines += ["**Source:** " + _texts.escaped(self.source), ""]
        url = self.docs_url
        hints = [f"[Docs]({url})"] if url else []
        if self.computes:
            hints.append("`.template()` gives a call to paste")
        if hints:
            lines += [" · ".join(hints), ""]
        return head, "\n".join(lines).rstrip() + "\n"

    def _accuracy_markdown(self, latex_names):
        """What's known of its accuracy: a line for each row of its
        ``uncertainty``"""
        rows = []
        for row in self.uncertainty:
            if row.measure == "unstated":
                text = f"no published figure was found: {self._text_markdown(row.why)}"
            elif row.measure == "none":
                text = f"none of its own: {self._text_markdown(row.why)}"
            else:
                same = row.measure == "within" and row.covers is None
                text = _texts.escaped(row.size if same else f"{row.size}, from {row.describe()}")
            where = [f"`{name} = {value!r}`" for name, value in row.options]
            if row.condition is not None:
                where.append(f"${row.condition.latex(latex_names)}$")
            text = text.rstrip(".")
            if where:
                text = f"for {' and '.join(where)}, {text}"
            if row.source:
                reference = self._reference(row.source)
                cited = row.source if reference is None else reference.short
                text += f" ({_texts.escaped(', '.join(filter(None, [cited, row.where])))})"
            if row.note:
                text += f". {self._text_markdown(row.note)}"
            rows.append(text.rstrip("."))
        if not rows:
            return []
        if len(rows) == 1:
            return [f"**Uncertainty:** {rows[0]}.", ""]
        return ["**Uncertainty:**", "", *(f"- {row}." for row in rows), ""]

    def _repr_markdown_(self):
        return self.markdown()

    def _intermediate_markdown(self, name):
        """What the symbol table says of an intermediate: ``worked out as
        $m = …$ unless given``, or ``""`` for any other symbol"""
        if name in self.intermediates:
            latex = self._latex_names()
            text, _ = self.intermediates[name]
            return (f"worked out as ${_render_latex(name, latex)} = {_render_latex(text, latex)}$ "
                    "unless given")
        if name in self.all_intermediates:
            return "worked out as each case says (the cases table) unless given"
        return ""

    def _function_of_markdown(self):
        """The line saying a call without its variable gives a function"""
        latex = self._latex_names()
        x, out = (f"${_render_latex(n, latex)}$" for n in (self.function_of, self.output))
        # (math and code only: no bare underscore to escape)
        return (f"Called without {x}, it gives {out} as a function of {x}: "
                f"`f = kj.formulas.{self.id}(...)`, then `f({self.function_of}_1)` "
                "at a value, or at an array of them.")

    @property
    def anchor(self) -> str:
        """The ID of its section on its set's docs page
        (``formula-fluids-moody-friction-factor``)"""
        return re.sub(r"[^a-z0-9]+", "-", f"formula-{self.set}-{self.id}".lower()).strip("-")

    @property
    def docs_url(self) -> str | None:
        """The web address of the formula's entry in its set's docs, or
        ``None`` if the set has no docs page
        """
        from ._sets import library

        formula_set = library.sets().get(self.set)
        if formula_set is None or formula_set.formulas.get(self.id) is not self:
            return None
        page = formula_set.page_url(formula_set.page_of(self))  # the page of the set's docs it's on
        return f"{page}#{self.anchor}" if page else None

    def info(self) -> None:
        """Print everything about the formula::

            kj.formulas.reynolds_number.info()
            # **Reynolds number** · definition · `fluids.reynolds_number`
            #
            # Reynolds number for flow past or through an object of characteristic length $D$
            # ... then its equation, its note, a table of its symbols and a link to its docs

        What's printed is the Markdown that :meth:`markdown` gives. In a
        notebook, a cell that ends with the formula shows the same, laid
        out.
        """
        print(self.markdown())

    def __repr__(self):
        return f"<Formula {self.qualified_id}: {self.name}>"

    # ------------------------------------------------------------------ code

    def code(self, target: str | None = None, names: dict[str, str] | None = None, style: str = "python",
             **options: Any) -> str:
        """Code to paste that computes the formula without kiloJoule::

            print(kj.formulas.newton_cooling.code())
            # four comment lines (what it is, its note, its units, its inputs), then:
            # q = h*A_s*(T_s - T_inf)
            print(kj.formulas.newton_cooling.code(target="T_s", names={"T_inf": "T_air"}))
            # the same comments, then:
            # T_s = T_air + q/(A_s*h)

        It has comments with the formula's source, range and notes, its cases
        as ``if`` and ``elif``, then the equation.

        :param target: the symbol to compute (default: its output). Another
            symbol needs a closed form, as :meth:`solved_for` gives
        :param names: the name to use in the code for each symbol
        :param style: ``"python"``; or ``"kilojoule"`` for a ``%%kilojoule``
            cell, with the general form on a ``#=`` line and the source as
            text
        :param **options: the options chosen (``process="cooling"``), written
            in place of the cases that depend on them
        :returns: the code, as text
        """
        from ._code import code

        return code(self, target=target, names=names or {}, style=style, options=options)

    def template(self, target: str | None = None, prefix: str = "kj.formulas", **options: Any) -> str:
        """A call to the formula to paste into a notebook, with a line for
        each argument::

            print(kj.formulas.newton_cooling.template())
            # # Newton's law of cooling
            # q = kj.formulas.newton_cooling(
            #     h=...,      # convection heat transfer coefficient (W/m^2/K)
            #     A_s=...,    # surface area (m^2)
            #     T_s=...,    # surface temperature (K)
            #     T_inf=...,  # fluid temperature (K)
            # )

        Each argument is a ``...`` to fill in, with what it is and its units
        in a comment. An option lists its choices. A symbol that has a
        default, or that only a range check uses, is commented out. A
        formula that is only shown gives the line of a ``%%kilojoule`` cell
        that shows it, ``#= kj.formulas.NAME``.

        :param target: the symbol to find (default: its output)
        :param prefix: how the notebook reaches the formulas
        :param **options: options to write in (``geometry="sphere"``); the
            symbols only the other choices use are left out
        :returns: the call, as text
        """
        from ._code import template

        return template(self, target=target, prefix=prefix, options=options)


# ------------------------------------------------------ functions of a symbol


def _shown_units(units, given):
    """The units an absolute temperature `units` (K) is shown in: those
    of a temperature `given` has in °C or °F (or marked to be shown in
    them), else ``None``"""
    from ..units import display_units

    if not _quantity(1, units).check("[temperature]"):
        return None
    for value in given.values():
        if not _is_quantity(value) or not value.check("[temperature]"):
            continue
        for name in ("degC", "degF"):
            if value.units == _quantity(1, name).units:
                return name
        shown = display_units(value)
        if shown:
            return shown
    return None


def _variable_given(given):
    """``(name, value)`` of the one value in `given` that's an independent
    variable, ``kj.Variable(...)``, or ``None``"""
    found = None
    for name, value in given.items():
        magnitude = getattr(value, "magnitude", value)
        sympy = sys.modules.get("sympy")  # a variable's symbol is sympy's, so it's loaded
        if sympy is None or not isinstance(magnitude, sympy.Basic):
            continue
        from .._showcalc import calculus

        if calculus.is_variable(value):
            if found is not None:
                raise TypeError(f"a function of one variable: {found[0]} and {name} are both variables")
            found = (name, value)
    return found


class FunctionArray:
    """A formula's output as a function of one of its symbols, for
    arguments some of which are arrays: one solved function for each of
    their elements

    Called with a value of the variable, or an array of them, it gives an
    array whose shape is the arguments' followed by the value's: three
    materials' temperatures at 100 points along a fin are a 3 × 100
    array. Indexing it, or looping over it, gives each element's function.
    """

    _kj_function_array = True

    def __init__(self, formula: Formula, target: str, of: str, variable: Quantity, given: dict[str, Quantity],
                 shape: tuple[int, ...]) -> None:
        self.formula = formula
        self.name = target
        self.of = of
        self.variable = variable
        self.shape = shape
        self.units = _quantity(1, formula.symbols[target].units).units
        arrays = {}
        for name, value in given.items():
            if name not in formula.symbols or isinstance(value, (str, bool)):
                continue
            magnitude = value.magnitude if _is_quantity(value) else value
            if np.ndim(magnitude) > 0:
                arrays[name] = (np.broadcast_to(np.asarray(magnitude), shape),
                                value.units if _is_quantity(value) else None)
        functions = np.empty(shape, dtype=object)
        for index in np.ndindex(shape):
            one = dict(given)
            for name, (magnitudes, units) in arrays.items():
                element = magnitudes[index].item()
                one[name] = element if units is None else _quantity(element, units)
            functions[index] = formula.function(target, of, variable, **one)
        self.functions = functions

    def __call__(self, *args, **point):
        found = [f(*args, **point) for f in self.functions.ravel()]
        magnitudes = [np.asarray(_quantity(v).to(self.units).magnitude, dtype=float) for v in found]
        stacked = np.stack(magnitudes).reshape(self.shape + magnitudes[0].shape)
        return _quantity(stacked, self.units)

    def __getitem__(self, index):
        return self.functions[index]

    def __iter__(self):
        return iter(self.functions)

    def __len__(self):
        return len(self.functions)

    def describe_latex(self, significant_figures: int = 5) -> str:
        """Each element's closed form, in brackets, as LaTeX"""
        shown = [f.describe_latex(significant_figures) for f in self.functions.ravel()]
        if len(shown) > 4:
            shown = [*shown[:2], "\\dots", shown[-1]]
        return "\\left[ " + ",\\ ".join(shown) + " \\right]"

    def __repr__(self):
        return (f"<{self.name}({self.of}) from {self.formula.name}, one function for each of "
                f"{int(np.prod(self.shape))} elements, shape {self.shape}>")


# ------------------------------------------------- range in a kiloJoule cell

_RANGE_NOTES = contextvars.ContextVar("kilojoule_formula_range_notes", default=None)


@contextlib.contextmanager
def range_notes() -> Iterator[list[RangeNote]]:
    """Collect the range warnings formulas give inside it, rather than
    warn: ``%%kilojoule`` shows each under the line that gave it
    (:attr:`RangeNote.markdown`), or warns after all if the line isn't
    shown (:meth:`RangeNote.warn`)

    Yields the list the :class:`RangeNote` objects go in. An ``"error"``
    setting still raises, and ``"ignore"`` collects nothing.
    """
    collected = []
    token = _RANGE_NOTES.set(collected)
    try:
        yield collected
    finally:
        _RANGE_NOTES.reset(token)


@dataclass(frozen=True)
class RangeNote:
    """A formula used outside its range, kept by :func:`range_notes`"""

    formula: object
    failures: tuple
    values: dict
    message: str

    @property
    def markdown(self) -> str:
        """``**Outside its range:** Dittus–Boelter holds for $Re_D ≥ 10000$; here $Re_D = 5000$.``"""
        latex = self.formula._latex_names()
        holds = "; ".join(f"${c.latex(latex)}$" for c in self.failures)
        names = [n for c in self.failures for n in sorted(c.names) if n in self.values]
        here = ", ".join(f"${_render_latex(n, latex)} = {_format_value(self.values[n])}$"
                         for n in dict.fromkeys(names))
        text = f"{self.formula.name} holds for {holds}"
        return "**Outside its range:** " + _texts.escaped(text + (f"; here {here}." if here else "."))

    def warn(self) -> None:
        """Warn, as outside ``%%kilojoule``"""
        warnings.warn(self.message, FormulaRangeWarning, skip_file_prefixes=_skip_prefixes())


# ------------------------------------------------------------ check results


class Balance:
    """Whether a formula's sides agree for every symbol's value: true
    when they do, within ``display.check_tolerance``

    It's shown with both sides in the right side's units; ``lhs`` and
    ``rhs`` keep the units the equation gives each.
    """

    def __init__(self, formula: Formula, lhs: Quantity, rhs: Quantity) -> None:
        from .. import display

        self.formula = formula
        self.lhs = _quantity(lhs)
        self.rhs = _quantity(rhs)
        self.residual = self.lhs - self.rhs.to(self.lhs.units)
        size = max(abs(self.lhs.magnitude), abs(self.rhs.to(self.lhs.units).magnitude))
        self.agree = bool(np.all(abs(self.residual.magnitude) <= display.check_tolerance * size))

    def __bool__(self):
        return self.agree

    def __repr__(self):
        lhs = self.lhs.to(self.rhs.units)  # one unit for both sides, so that they can be compared by eye
        mark = "✓" if self.agree else f"≠, residual {_format_value(lhs - self.rhs)}"
        return f"{self.formula.name}: {_format_value(lhs)} = {_format_value(self.rhs)} {mark}"


class RangeCheck:
    """A formula's conditions, each met (``True``), not met (``False``)
    or not checked (``None``) for the values given; true when none fails"""

    def __init__(self, formula: Formula, results: list[tuple[Condition, bool | None]]) -> None:
        self.formula = formula
        #: (Condition, True/False/None) pairs
        self.results = results

    @property
    def failed(self) -> list[Condition]:
        return [c for c, ok in self.results if ok is False]

    @property
    def unchecked(self) -> list[Condition]:
        return [c for c, ok in self.results if ok is None]

    def __bool__(self):
        return not self.failed

    def __repr__(self):
        if not self.results:
            return f"{self.formula.name}: its source states no range"
        marks = {True: "met", False: "NOT MET", None: "not checked (a value it needs wasn't given)"}
        lines = [f"{self.formula.name}:"] + [f"  {c.text}: {marks[ok]}" for c, ok in self.results]
        return "\n".join(lines)

    def _repr_markdown_(self):
        marks = {True: "✓", False: "✗", None: "not checked"}
        latex = self.formula._latex_names()
        rows = [f"| ${c.latex(latex)}$ | {marks[ok]} |" for c, ok in self.results]
        return f"**{self.formula.name}**\n\n| Condition | |\n|---|---|\n" + "\n".join(rows) + "\n"


# --------------------------------------------------------------- validation


def _text_field(value, name, where, required=False):
    if value is None or value == "":
        if required:
            raise FormulaError(f"{where}: it needs a {name}")
        return ""
    if not isinstance(value, str):
        raise FormulaError(f"{where}: {name} is a string, not {type(value).__name__}")
    return value.strip()


def _list_field(value, name, where):
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise FormulaError(f"{where}: {name} is a list of strings")
    return tuple(v.strip() for v in value)


def _check_name(name, what, where):
    if not isinstance(name, str) or not _IDENTIFIER.match(name) or keyword.iskeyword(name):
        raise FormulaError(f"{where}: {what} {name!r} isn't a Python name")
    if name in RESERVED or name in FUNCTIONS or name in BUILTIN_CONSTANTS:
        raise FormulaError(f"{where}: {what} can't be named {name!r}, which kiloJoule uses")


def _applies_to(applies_to, where):
    if not isinstance(applies_to, dict):
        raise FormulaError(f"{where}: applies_to is a table, key = value")
    found = {}
    for name, value in applies_to.items():
        values = (value,) if isinstance(value, str) else value
        if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
            raise FormulaError(f"{where}: applies_to {name} is a string or a list of strings")
        found[name] = tuple(values)
    return found


def _references(entries, where):
    found = []
    for entry in entries if isinstance(entries, (list, tuple)) else [entries]:
        if isinstance(entry, str):
            found.append((entry, ""))
        elif isinstance(entry, dict):
            extra = set(entry) - set(_REFERENCE_FIELDS)
            if "key" not in entry or extra:
                raise FormulaError(f"{where}: a reference is a key, or a table with key and where"
                                   + (unknown_fields(extra) if extra else ""))
            found.append((entry["key"], entry.get("where", "")))
        else:
            raise FormulaError(f"{where}: a reference is a key, or a table with key and where")
    return tuple(found)


def _symbols(symbols, where):
    if not isinstance(symbols, dict):
        raise FormulaError(f"{where}: symbols is a table, name = {{quantity = ..., units = ...}}")
    found = {}
    for name, spec in symbols.items():
        _check_name(name, "a symbol", where)
        spec = {} if spec is None else spec
        if isinstance(spec, str):
            spec = {"quantity": spec}
        if not isinstance(spec, dict):
            raise FormulaError(f"{where}: symbol {name} is a table of {', '.join(_SYMBOL_FIELDS)}")
        extra = set(spec) - set(_SYMBOL_FIELDS)
        if extra:
            raise FormulaError(f"{where}: symbol {name} has {', '.join(sorted(extra))}; it takes "
                               f"{', '.join(_SYMBOL_FIELDS)}" + unknown_fields(extra))
        units = spec.get("units", "")
        try:
            _quantity(1, units)
        except Exception as error:
            raise FormulaError(f"{where}: symbol {name}'s units {units!r}: {error}") from None
        found[name] = Symbol(name, **spec)
    return found


def _default(symbol, where):
    """A symbol's default as a quantity in its declared units: a number is
    in those units, a string has units of its own"""
    value = symbol.default
    if isinstance(value, bool) or not isinstance(value, (numbers.Number, str)):
        raise FormulaError(f"{where}: symbol {symbol.name}'s default is a number (in its units) "
                           f"or a string with units, not {value!r}")
    try:
        quantity = _quantity(value, symbol.units)
    except Exception as error:
        raise FormulaError(f"{where}: symbol {symbol.name}'s default {value!r}: {error}") from None
    try:
        return quantity.to(symbol.units)
    except Exception:
        raise FormulaError(f"{where}: symbol {symbol.name}'s default {value!r} doesn't convert to "
                           f"its units, {_units_text(symbol.units)}") from None


def _same_units(condition, symbols, where):
    """Refuses a comparison of two symbols declared in different units: a
    condition compares numbers in each symbol's declared units, so
    ``T_s <= T_max`` needs both in K (or both in °C)"""
    for node in _comparisons(condition.node):
        operands = [node.left, *node.comparators]
        for a, b in zip(operands, operands[1:]):
            if not (isinstance(a, ast.Name) and isinstance(b, ast.Name)):
                continue
            if a.id not in symbols or b.id not in symbols:
                continue
            ua, ub = symbols[a.id].units, symbols[b.id].units
            try:
                same = _quantity(1, ua).to(ub).magnitude == 1
            except Exception:
                same = False
            if not same:
                raise FormulaError(f"{where}: the condition {condition.text!r} compares {a.id} "
                                   f"({_units_text(ua)}) with {b.id} ({_units_text(ub)}); a "
                                   "condition compares numbers in each symbol's units, so "
                                   "declare both in the same units")


def _options(options, where):
    if not isinstance(options, dict):
        raise FormulaError(f"{where}: options is a table, name = [choices]")
    found = {}
    for name, choices in options.items():
        _check_name(name, "an option", where)
        if not isinstance(choices, (list, tuple)) or not choices or not all(isinstance(c, str) for c in choices):
            raise FormulaError(f"{where}: option {name} is a list of choices (strings)")
        found[name] = tuple(choices)
    return found


def _cases(cases, options, where):
    if not isinstance(cases, (list, tuple)):
        raise FormulaError(f"{where}: cases is a list of tables")
    found = []
    params = None
    for i, entry in enumerate(cases, 1):
        place = f"{where}, case {i}"
        if not isinstance(entry, dict) or "when" not in entry:
            raise FormulaError(f"{place}: a case is a table with when and its coefficients")
        entry = dict(entry)
        when = entry.pop("when")
        condition, chosen = None, {}
        if isinstance(when, str):
            condition = Condition.parse(when, place)
        elif isinstance(when, dict):
            when = dict(when)
            if "condition" in when:
                # options and a condition: {process = "heating", condition = "Ra_L < 1e7"}
                condition = Condition.parse(when.pop("condition"), place)
            for k, v in when.items():
                if k not in options:
                    raise FormulaError(f"{place}: when names {k}, which isn't one of its [options]")
                if v not in options[k]:
                    raise FormulaError(f"{place}: {k} is one of {', '.join(options[k])}, not {v!r}")
            chosen = dict(when)
        else:
            raise FormulaError(f"{place}: when is a condition (a string) or a table of options")
        equation, sides, nodes = entry.pop("equation", None), (), ()
        if equation is not None:
            sides, nodes = _equation_sides(equation, place)
        intermediates = _intermediates(entry.pop("intermediates", None) or {}, place)
        values = {}
        for k, v in entry.items():
            _check_name(k, "a coefficient", place)
            if isinstance(v, bool) or not isinstance(v, (numbers.Number, str)):
                raise FormulaError(f"{place}: coefficient {k} is a number or a string with units")
            try:
                values[k] = _quantity(v) if isinstance(v, str) else v
            except Exception as error:
                raise FormulaError(f"{place}: coefficient {k} = {v!r}: {error}") from None
        if equation is not None:
            # its own equation: its coefficients are its own, each used
            unused = sorted(set(values) - set().union(*(_names(n) for n in nodes)))
            if unused:
                raise FormulaError(f"{place}: the coefficient {', '.join(unused)} isn't in its equation")
        elif not values and not intermediates:
            raise FormulaError(f"{place}: it gives no coefficients (or an equation of its own)")
        elif params is None:
            params = list(values)
        elif sorted(values) != sorted(params):
            raise FormulaError(f"{place}: every case that uses the formula's equation gives the "
                               f"same coefficients ({', '.join(params)})")
        found.append(Case(values, condition, chosen, equation, sides, nodes, intermediates))
    return tuple(found)


def _intermediates(table, where):
    """An ``intermediates`` table, name -> expression, as name ->
    ``(expression, parsed)``"""
    if not isinstance(table, dict):
        raise FormulaError(f"{where}: intermediates is a table, name = \"expression\"")
    found = {}
    for name, text in table.items():
        _check_name(name, "an intermediate", where)
        found[name] = (text.strip() if isinstance(text, str) else text,
                       _parse(text, f"intermediate {name}", where))
    return found


def _case_field(case):
    """A case as a formula file writes it"""
    entry = {"when": _when_field(case)}
    if case.equation is not None:
        entry["equation"] = f"{case.sides[0]} = {case.sides[1]}"
    if case.intermediates:
        entry["intermediates"] = {n: text for n, (text, _) in case.intermediates.items()}
    entry.update({k: (f"{v.magnitude} {v.units}" if _is_quantity(v) else v) for k, v in case.params.items()})
    return entry


def _when_field(case):
    if case.condition is not None and case.options:
        return {**case.options, "condition": case.condition.text}
    if case.condition is not None:
        return case.condition.text
    return dict(case.options)


def _examples(examples, where):
    if not isinstance(examples, (list, tuple)):
        raise FormulaError(f"{where}: examples is a list of tables")
    for i, entry in enumerate(examples, 1):
        if not isinstance(entry, dict) or not {"given", "expect"} <= entry.keys():
            raise FormulaError(f"{where}, example {i}: an example has given and expect")
        extra = set(entry) - set(_EXAMPLE_FIELDS)
        if extra:
            raise FormulaError(f"{where}, example {i}: it has {', '.join(sorted(extra))}; an example "
                               f"takes {', '.join(_EXAMPLE_FIELDS)}" + unknown_fields(extra))
    return tuple(examples)


def _equation_sides(equation, where):
    from .._showcalc import equations as _equations

    if not isinstance(equation, str):
        raise FormulaError(f"{where}: equation is a string, 'lhs = rhs'")
    try:
        sides = _equations.text_sides(equation)
    except (SyntaxError, ValueError) as error:
        raise FormulaError(f"{where}: its equation {equation!r}: {error}") from None
    if len(sides) != 2:
        raise FormulaError(f"{where}: its equation {equation!r} has {len(sides)} sides; a formula has two")
    nodes = tuple(_parse(side, "a side of its equation", where) for side in sides)
    return tuple(s.strip() for s in sides), nodes


@functools.lru_cache(maxsize=1024)
def _compiled_text(text):
    return compile(ast.Expression(_parse(text, "an expression", "a formula")), f"<{text}>", "eval")


def _compiled(text, node):
    """An intermediate's expression, compiled once"""
    return _compiled_text(text)


def _names_in(text):
    """The names a display form uses, in order of first use; those of the
    sides that are Python"""
    from .._showcalc import equations as _equations

    nodes = []
    for side in _equations.text_sides(text):
        try:
            nodes.append(ast.parse(textwrap.dedent(side).strip(), mode="eval").body)
        except SyntaxError:
            pass
    return _ordered_names(nodes)


def _ordered_names(nodes):
    """Names in the order they're written"""
    called = {id(n.func) for node in nodes for n in ast.walk(node) if isinstance(n, ast.Call)}
    found = []
    for node in nodes:
        found += sorted((n for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in called),
                        key=lambda n: (n.lineno, n.col_offset))
    return [n.id for n in found]


def _grid(low, high, positive):
    """Trial values for a root: log-spaced, and negative too unless the
    symbol is positive or the range says it is"""
    lo = low if low is not None else None
    hi = high if high is not None else None
    if lo is not None and hi is not None and lo < hi and (lo <= 0 or hi / max(lo, 1e-300) < 10):
        return list(np.linspace(lo, hi, 401))
    start = lo if lo is not None and lo > 0 else 1e-12
    stop = hi if hi is not None and hi > 0 else 1e12
    positive = positive or (lo is not None and lo >= 0)
    side = list(np.geomspace(start, stop, 481)) if stop > start else []
    if positive:
        return side
    negative = [-x for x in reversed(np.geomspace(1e-12, 1e12, 481))]
    if hi is not None and hi <= 0:
        return [x for x in negative if x <= hi]
    return negative + [0.0] + side


def _simple_value(expression, namespace):
    """The value a notebook's expression has when it's a name or a table
    entry with a constant index (nothing that could run anything)"""
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None
    try:
        if isinstance(node, ast.Name):
            value = namespace.get(node.id)
        elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
              and isinstance(node.slice, ast.Constant)):
            value = namespace[node.value.id][node.slice.value]
        else:
            return None
    except Exception:
        return None
    if _is_quantity(value) or (isinstance(value, numbers.Number) and not isinstance(value, bool)):
        return value
    return None


def _SYMPY():
    import sympy

    namespace = {name: getattr(sympy, entry[1]) for name, entry in FUNCTIONS.items()
                 if entry[1] is not None and entry[1] != "log10"}
    namespace["log10"] = lambda x: sympy.log(x, 10)
    for name, (form, _) in SPECIAL_FUNCTIONS.items():
        if callable(form):
            namespace[name] = form(sympy)
        else:
            function, order = form
            namespace[name] = (getattr(sympy, function) if order is None
                               else functools.partial(getattr(sympy, function), order))
    return namespace


def _decimals_as_names(text, numbers_for):
    """`text` with each decimal (``0.023``) replaced by a name that
    `numbers_for` maps back to it as written"""
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    mapping = {}
    for tok in tokens:
        if tok.type == tokenize.NUMBER and re.search(r"[.eE]", tok.string):
            value = float(tok.string)
            if value.is_integer() and abs(value) < 1e15:
                continue
            name = f"_kj_c{len(numbers_for)}"
            numbers_for[name] = tok.string
            mapping[tok.string] = name
    out = text
    for number, name in sorted(mapping.items(), key=lambda item: -len(item[0])):
        out = re.sub(rf"(?<![\w.]){re.escape(number)}(?![\w.])", name, out)
    return out


def _python_text(expression):
    """A sympy expression as Python in a formula's grammar"""
    import sympy

    text = sympy.sstr(expression)
    for name, entry in FUNCTIONS.items():
        if entry[1] is not None and entry[1] != name and name not in ("ln", "log10"):
            text = re.sub(rf"\b{entry[1]}\(", f"{name}(", text)
    text = re.sub(r"\blog\(", "ln(", text)  # sympy's name for the natural logarithm
    for name, (form, _) in SPECIAL_FUNCTIONS.items():
        if callable(form):
            continue  # written out in functions the grammar has
        function, order = form
        pattern = rf"\b{function}\(" if order is None else rf"\b{function}\({order}, "
        text = re.sub(pattern, f"{name}(", text)
    return text
