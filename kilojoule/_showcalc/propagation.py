"""
    propagation
    ~~~~~~~~~~~
    How a calculated value's uncertainty comes from the uncertainties of
    the values on its line, written out after the result: the ``U`` of a
    calculation's show letters (``#[show=snruU]``)::

        u_q = sqrt( (dq/dk u_k)^2 + (dq/dT_1 u_T_1)^2 + ... )
            = sqrt( ((T_1 - T_2)/L u_k)^2 + (k/L u_T_1)^2 + ... )
            = sqrt( (74.0 K/m 0.01 W/m/K)^2 + (2.88 W/m^2/K 0.1 K)^2 + ... )
            = 0.9 W/m^2

    The inputs are the names and table entries the line reads that have an
    uncertainty. The line is worked out once more with each input's
    uncertainty marked as that input's alone, which gives each term (the
    result's change with that input, by the same rules every calculation
    follows) and anything uncertain that arises on the line itself (a
    property's source, a number typed in it). Two inputs that share a cause
    of uncertainty, such as two enthalpies from one equation of state,
    don't vary apart, and the formula has their covariance too.

    Where a correlation's uncertainty is written apart from that of
    everything else (``uncertainty.correlations``), each has a formula of
    its own. The two share no cause, so neither has a term in the other's.

    The partial derivatives in symbols come from the line read with a
    symbol for each name (:mod:`.steps`), and are left out when it can't be
    read that way (a property lookup) or they don't give the terms found.
"""

from __future__ import annotations

import ast
import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .._uncertainty import _core, _digits, _infer
from . import steps as _steps

__all__ = ["NotShown", "Propagation", "Term", "latex_rows", "propagation"]

#: how many terms a row has on each of its lines, for the three forms of
#: the formula: with partial derivatives as symbols, written out, and with
#: numbers
PER_LINE = (3, 3, 2)

_KINDS = {"typed": "a typed value", "given": "a given value"}


class NotShown(Exception):
    """The propagation can't be written out"""


@dataclass
class Term:
    """One term of the formula: an input of the line, or a cause of
    uncertainty that arises on the line itself"""

    source: str | None
    """the input as the line writes it, ``k`` or ``T[1]``; ``None`` for a
    cause that arises on the line"""
    label: str = ""
    """for a cause that arises on the line, what it is"""
    value: Any = None
    uncertainty: Any = None
    """the input's uncertainty, a quantity"""
    change: float = 0.0
    """the result's change with it, with its sign, in the units of the
    result's uncertainty"""
    partial: Any = None
    """the result's partial derivative with respect to it, a sympy
    expression of the line's names, if it could be worked out"""
    parts: dict = field(default_factory=dict)
    """cause -> its own change with that cause: what it shares with the
    other terms"""

    @property
    def size(self) -> float:
        """The input's uncertainty as a number; 1 for a cause that arises on
        the line, whose change is the result's"""
        return float(self.uncertainty.magnitude) if self.source is not None else 1.0

    @property
    def sensitivity(self) -> float:
        """The result's change for each unit of the input"""
        return self.change/self.size if self.source is not None else 1.0


@dataclass
class Propagation:
    """A result's uncertainty, by the terms it comes from"""

    terms: list
    covariances: list
    """``(k, l, value)`` for each two terms that share a cause: their
    numbers in `terms`, and the covariance as a number in the product of
    the two inputs' units"""
    result: Any
    """the result's uncertainty, a quantity"""
    names: dict = field(default_factory=dict)
    """symbol -> name, for the partial derivatives"""


def _inputs(node, value_of) -> list:
    """``(source, node, value)`` for each name or table entry `node` reads
    that has an uncertainty, in the order they're written, each once"""
    import numpy as np

    found = {}

    def visit(part):
        if isinstance(part, (ast.Name, ast.Subscript)) and isinstance(part.ctx, ast.Load):
            try:
                value = value_of(part)
            except Exception:
                value = None
            if _core.spread_of(value) is not None:
                if np.ndim(value.magnitude):
                    raise NotShown("an array")
                found.setdefault(ast.unparse(part), (part, value))
                return
            if isinstance(part, ast.Name):
                return
        for child in ast.iter_child_nodes(part):
            visit(child)

    visit(node)
    return [(source, part, value) for source, (part, value) in found.items()]


def _replaced(node, names):
    """`node` with each input (by its source text) read from the name
    `names` gives it"""

    class Replace(ast.NodeTransformer):
        def generic_visit(self, part):
            if isinstance(part, (ast.Name, ast.Subscript)) and isinstance(part.ctx, ast.Load):
                name = names.get(ast.unparse(part))
                if name is not None:
                    return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), part)
            return super().generic_visit(part)

    # the line's own nodes, where they are in the cell: a number typed on the line is read with
    # the digits it was typed with
    tree = ast.Expression(Replace().visit(copy.deepcopy(node)))
    return compile(ast.fix_missing_locations(tree), _infer.cell_filename(), "eval")


#: the two uncertainties of a value written apart
INPUTS, CORRELATION = "inputs", "correlation"


def parts_of(result: Any) -> tuple:
    """The uncertainties of `result` that each have a formula of their own:
    :data:`INPUTS` and :data:`CORRELATION` where they're written apart, or
    ``None`` for the whole"""
    spread = _core.spread_of(result)
    parts = None if spread is None or spread.own else _core.separate_parts(spread)
    if parts is None:
        return (None,)
    return tuple(part for part, size in ((INPUTS, parts[1]), (CORRELATION, parts[0])) if size > 0)


def _only(spread, part):
    """The causes of `part` in a spread, each with its change"""
    return {cause: change for cause, change in spread.shared.items()
            if part is None or (cause.kind == "correlation") == (part == CORRELATION)}


def _size(changes):
    return math.sqrt(math.fsum(float(change)**2 for change in changes.values()))


def propagation(node: ast.expr, namespace: dict[str, Any], result: Any, value_of: Callable,
                timed: Callable | None = None, part: str | None = None) -> Propagation:
    """How the uncertainty of `result`, the value of the expression `node`,
    comes from its inputs'

    :param namespace: the names `node` reads
    :param value_of: gives the value of a part of `node`
    :param timed: ``timed(work)`` gives ``work()``'s result, a dict, or
        ``None`` past a time limit: for the partial derivatives in symbols
    :param part: the uncertainty to follow, one of :func:`parts_of`
    :raises NotShown: if `result` has no uncertainty, or one found by
        Monte Carlo, isn't one number, or reads nothing uncertain by name
    """
    import numpy as np

    spread = _core.spread_of(result)
    if spread is None or np.ndim(result.magnitude) or spread.own:
        raise NotShown("no uncertainty, or an array's")
    if spread.draws is not None:
        raise NotShown("a Monte Carlo uncertainty, which has no formula")
    inputs = [(source, its, value) for source, its, value in _inputs(node, value_of)
              if _core.spread_of(value).own or _only(_core.spread_of(value), part)]
    if not inputs and not any(cause.kind == "correlation" for cause in _only(spread, part)):
        raise NotShown("nothing uncertain is read by name")
    names = {source: f"_kj_input_{i}" for i, (source, _, _) in enumerate(inputs)}
    code = _replaced(node, names)

    # each input's uncertainty marked as its own, whatever it comes from
    marks, marked, sizes = [], {}, {}
    for source, _, value in inputs:
        its = _core.spread_of(value)
        if its.own:
            raise NotShown("an input whose elements each have an uncertainty")
        cause = _core.Cause(kind="given", label=source)
        marks.append(cause)
        sizes[source] = _size(_only(its, part))
        marked[names[source]] = _core.attach(_core.without(value), _core.single(cause, sizes[source]))
    try:
        with _core.quietly():
            again = eval(code, {**namespace, **marked})  # noqa: S307  (the cell's own expression)
        found = _core.spread_of(again)
        # in the units the result's uncertainty has, which storing it may have changed
        scale = float((1*again.uncertainty.units).to(result.uncertainty.units).magnitude)
    except Exception as error:
        raise NotShown(f"the line couldn't be worked out again: {error}") from None
    if found is None:
        found = _core.Spread({})
    if found.own:
        raise NotShown("an array's uncertainty when worked out again")

    terms = []
    for (source, _, value), cause in zip(inputs, marks):
        change = float(found.shared.get(cause, 0.0))*scale
        if change:
            uncertainty = value.uncertainty.__class__(sizes[source], value.uncertainty.units)
            terms.append(Term(source, value=value, uncertainty=uncertainty, change=change,
                              parts={c: float(d) for c, d in _only(_core.spread_of(value), part).items()}))
    for cause, change in _only(found, part).items():
        if cause not in marks and float(change):
            terms.append(Term(None, label=cause.label or _KINDS.get(cause.kind, cause.kind),
                              change=float(change)*scale, parts={cause: float(change)*scale}))
    # a correlation's own, where the line shows its equation, which is worked out again without it
    known = {*found.shared, *(cause for _, _, value in inputs for cause in _core.spread_of(value).shared)}
    for cause, change in _only(spread, part).items():
        if cause.kind == "correlation" and cause not in known:
            terms.append(Term(None, label=cause.label or "correlation", change=float(change),
                              parts={cause: float(change)}))
    if not any(term.source is not None for term in terms) and not (
            terms and any(cause.kind == "correlation" for cause in _only(spread, part))):
        raise NotShown("no input changes the result")

    covariances = []
    for k, first in enumerate(terms):
        for l in range(k + 1, len(terms)):
            second = terms[l]
            shared = math.fsum(first.parts[c]*second.parts[c] for c in first.parts.keys() & second.parts.keys())
            if abs(shared) > 1e-9*abs(first.size*second.size):
                covariances.append((k, l, shared))
    total = math.fsum(term.change**2 for term in terms) + 2*math.fsum(
        terms[k].sensitivity*terms[l].sensitivity*value for k, l, value in covariances)
    size = _size(_only(spread, part))
    if total < 0 or not math.isclose(math.sqrt(total), size, rel_tol=0.05, abs_tol=1e-12*abs(size)):
        raise NotShown("the terms don't give the result's uncertainty")
    found = Propagation(terms, covariances, result.uncertainty.__class__(size, result.uncertainty.units))
    _add_partials(found, node, namespace, inputs, names, code, again, timed)
    return found


def _add_partials(found, node, namespace, inputs, names, code, again, timed):
    """Give each input's term its partial derivative in symbols, if the
    line can be read with a symbol for each name and the derivatives agree
    with the terms' numbers; else leave them all out"""
    import sympy

    reading = _steps._Reading(namespace, {})
    try:
        stand_ins = {}
        for part in sorted((n for n in ast.walk(node) if isinstance(n, ast.Name)),
                           key=lambda n: (n.lineno, n.col_offset)):
            if part.id in namespace and part.id not in stand_ins and part.id not in names:
                stand_ins[part.id] = reading.stand_in(part.id, namespace[part.id])
        symbols = {}
        for source, _, value in inputs:
            stand_in = reading.stand_in(source, _core.without(value))
            stand_ins[names[source]] = stand_in
            symbols[source] = getattr(stand_in, "magnitude", stand_in)
        with _core.untracked():
            read = eval(code, {**namespace, **stand_ins})  # noqa: S307  (the cell's own expression)
        expression = _whole(sympy.sympify(_steps._base_magnitude(read)))
        to_base = float(_steps._in_base(1*again.uncertainty.units).magnitude)
    except Exception:
        return
    if not isinstance(expression, sympy.Basic) or not all(getattr(s, "is_Symbol", False) for s in symbols.values()):
        return

    def work():
        partials = {}
        for term in found.terms:
            if term.source is None:
                continue
            partial = sympy.diff(expression, symbols[term.source])
            # the term's own number, in base units, is what the derivative has to give
            base = float(_steps._in_base(1*term.uncertainty.units).magnitude)
            scale = float((1*again.uncertainty.units).to(found.result.units).magnitude)
            wanted = term.sensitivity/scale*to_base/base
            # (a function's term is half the difference of raising and lowering the input by
            # its whole uncertainty, which isn't quite the slope at the value)
            if not math.isclose(_steps._numbers(partial, reading.values), wanted, rel_tol=0.02,
                                abs_tol=1e-12*abs(wanted)):
                return {}
            partials[term.source] = _as_written(_steps._tidy(partial), expression)
        return {"partials": partials}

    try:
        outcome = work() if timed is None else timed(work)
    except Exception:
        return
    if not outcome or "partials" not in outcome:
        return
    for term in found.terms:
        if term.source is not None:
            term.partial = outcome["partials"][term.source]
    found.names = dict(reading.names)


def _whole(expression):
    """`expression` with its floats that are whole numbers written as
    those: ``1.0*k`` is ``k``, and a number typed on the line, 0.1, stays"""
    import sympy

    whole = {number: sympy.Integer(round(float(number))) for number in expression.atoms(sympy.Float)
             if float(number) == round(float(number)) and abs(float(number)) < 1e15}
    return expression.xreplace(whole) if whole else expression


def _as_written(partial, expression):
    """`partial` with each sum of the line's own, ``T_1 - T_2``, kept as
    the line has it: ``-k*(T_1 - T_2)/L**2``, not ``k*(T_2 - T_1)/L**2``"""
    import sympy

    sums = expression.atoms(sympy.Add)

    def turned(product):
        factors = list(product.args)
        for index, factor in enumerate(factors):
            if factor.is_Add and factor not in sums and -factor in sums and len(factors) > 1:
                others = sympy.Mul(*(f for i, f in enumerate(factors) if i != index))
                return sympy.Mul(-others, -factor)
        return product

    return partial.replace(lambda part: part.is_Mul, turned)


# ---------------------------------------------------------------- writing


def _number(value: float, figures: int) -> str:
    """`value` with `figures` significant figures and no zeros after
    them, written out (213, 0.01) unless it's very large or small"""
    import numpy as np

    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    value = _digits.half_up(value, figures)
    exponent = math.floor(math.log10(abs(value)))
    if -5 < exponent < 6:
        return np.format_float_positional(value, precision=figures, unique=False, fractional=False, trim="-")
    mantissa = np.format_float_positional(value/10.0**exponent, precision=figures, unique=False, fractional=False,
                                          trim="-")
    return f"{mantissa}\\times 10^{{{exponent}}}"


def _with_units(number: str, units) -> str:
    text = f"{units:~L}"
    return f"{number}\\ {text}" if text else number


def _sum(terms) -> str:
    """`terms` added up, one that starts with a minus sign subtracted"""
    text = terms[0]
    for term in terms[1:]:
        text += f" - {term[1:].lstrip()}" if term.startswith("-") else f" + {term}"
    return text


def _root(terms, per_line, wrapped) -> str:
    """The root of the sum of `terms`: under a root sign, or over several
    lines in brackets raised to a half if any form is `wrapped`"""
    if not wrapped:
        return "\\sqrt{ " + _sum(terms) + " }"
    lines = [_sum(terms[i:i + per_line]) for i in range(0, len(terms), per_line)]
    text = lines[0]
    for line in lines[1:]:
        text += " \\\\\n    &\\qquad " + (f"- {line[1:].lstrip()}" if line.startswith("-") else f"+ {line}")
    return "\\Big[ " + text + " \\Big]^{1/2}"


def latex_rows(found: Propagation, target: str, name_latex: Callable, mul_symbol: str = "dot", figures: int = 3,
               uncertainty_figures: int = 2, result_figures: int = 2, label: str = "") -> list:
    """`found` as rows of a LaTeX ``align``: the formula with the partial
    derivatives named, with them written out (if they could be), with
    numbers, and the result's uncertainty

    :param target: the result's name, as LaTeX
    :param name_latex: a name's LaTeX
    :param mul_symbol: sympy's name for the multiplication sign
    :param figures: the significant figures of a sensitivity
    :param uncertainty_figures: those of an input's uncertainty
    :param result_figures: those of the result's, 1 or 2
    :param label: what's written after each name in a subscript,
        ``u_{h, corr}``, for a correlation's uncertainty written apart
    """
    import sympy

    times = {"dot": "\\cdot", "times": "\\times"}.get(mul_symbol, "\\,")
    inputs = [term for term in found.terms if term.source is not None]

    label = f",\\,\\mathrm{{{label}}}" if label else ""

    def u(name):
        return f"u_{{{name}{label}}}"

    def slope(term):
        return f"\\frac{{\\partial {target}}}{{\\partial {name_latex(term.source)}}}"

    def own(term):
        return f"u_{{{target},\\,\\text{{{term.label}}}}}"

    def name_of(term):
        return name_latex(term.source) if term.source is not None else f"\\text{{{term.label}}}"

    def units_of(term):
        return term.uncertainty.units if term.source is not None else found.result.units

    def sensitivity(term):
        return _with_units(_number(term.sensitivity, figures), found.result.units/term.uncertainty.units)

    def grouped(text):
        return f"\\left( {text} \\right)" if text.lstrip().startswith("-") else text

    # each partial derivative written out: its text, or only its sign where it's 1 or -1
    written = bool(inputs) and all(term.partial is not None for term in inputs)
    partials = {}
    if written:
        texts = _steps.expressions_latex([term.partial for term in inputs], found.names, name_latex, mul_symbol,
                                         significant_figures=figures)
        for term, text in zip(inputs, texts):
            if term.partial in (1, -1):
                partials[term.source] = (None, int(term.partial))
            else:
                partials[term.source] = (f"\\left( {text} \\right)" if term.partial.is_Add else text, 1)

    # the result's uncertainty as the ± writes it
    size = float(found.result.magnitude)
    exponent = math.floor(math.log10(size))
    exponent = exponent if not -5 < exponent < 5 else None
    number = _digits.written(size, result_figures, exponent)
    if exponent is not None:
        number += f"\\times 10^{{{exponent}}}"
    total = _with_units(number, found.result.units)
    if len(found.terms) == 1 and found.terms[0].source is None:
        # all of it arises on the line: a correlation's own
        return [f"{u(target)} &= {own(found.terms[0])} = {total}"]

    named, symbolic, numeric = [], [], []
    for term in found.terms:
        if term.source is None:
            named.append(f"{own(term)}^{{2}}")
            symbolic.append(f"{own(term)}^{{2}}")
            numeric.append("\\left( " + _with_units(_number(abs(term.change), uncertainty_figures), found.result.units)
                           + " \\right)^{2}")
            continue
        its = u(name_latex(term.source))
        named.append(f"\\left( {slope(term)}\\, {its} \\right)^{{2}}")
        if written:
            text, sign = partials[term.source]
            inside = f"{text} {times} {its}" if text is not None else ("-" if sign < 0 else "") + its
            symbolic.append(f"\\left( {inside} \\right)^{{2}}")
        its = _with_units(_number(term.size, uncertainty_figures), term.uncertainty.units)
        # (a sensitivity of exactly 1, as in a sum, isn't written)
        numeric.append(f"\\left( {its} \\right)^{{2}}" if sensitivity(term) == "1"
                       else f"\\left( {sensitivity(term)} {times} {its} \\right)^{{2}}")
    for k, l, value in found.covariances:
        pair = [found.terms[k], found.terms[l]]
        shared = f"u\\left( {name_of(pair[0])},\\, {name_of(pair[1])} \\right)"
        named.append("2\\, " + "\\, ".join([slope(term) for term in pair if term.source is not None] + [shared]))
        if written:
            factors, sign = [], 1
            for term in pair:
                if term.source is not None:
                    text, its_sign = partials[term.source]
                    sign *= its_sign
                    if text is not None:
                        factors.append(grouped(text))
            symbolic.append(("-" if sign < 0 else "") + f" {times} ".join(["2", *factors, shared]))
        factors = [grouped(sensitivity(term)) for term in pair if term.source is not None]
        factors.append(grouped(_with_units(_number(value, uncertainty_figures), units_of(pair[0])*units_of(pair[1]))))
        numeric.append(f" {times} ".join(["2", *factors]))

    forms = [(named, PER_LINE[0])] + ([(symbolic, PER_LINE[1])] if written else []) + [(numeric, PER_LINE[2])]
    wrapped = any(len(terms) > per_line for terms, per_line in forms)
    rows = [f"{u(target)} &= {_root(*forms[0], wrapped)}"]
    rows += [f"  &= {_root(terms, per_line, wrapped)}" for terms, per_line in forms[1:]]
    rows.append(f"  &= {total}")
    return rows
