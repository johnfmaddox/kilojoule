"""A formula written out as plain Python (:meth:`Formula.code`)

The code runs without kiloJoule: it uses only :mod:`math` (and
:mod:`scipy` for an equation that has to be solved numerically), and
works on numbers in each symbol's declared units, which its comments list.
"""

import ast

from ._formula import FUNCTIONS, BUILTIN_CONSTANTS, _plain_number, rename

#: a formula's function names as :mod:`math` spells them
_MATH = {name: entry[2] for name, entry in FUNCTIONS.items()}


def code(formula, target=None, names=None, style="python", options=None):
    """See :meth:`kilojoule.formulas.Formula.code`"""
    if style not in ("python", "showcalc"):
        raise ValueError(f"style is 'python' or 'showcalc', not {style!r}")
    formula._need_equation()
    names = dict(names or {})
    for symbol in names:
        if symbol not in formula.symbols:
            raise ValueError(f"{formula.name} has no symbol {symbol!r} to rename")
    _, chosen = formula._split(options or {})
    target = target or formula.output
    if target is None:
        raise ValueError(f"{formula.name} has no single output; say which symbol: code(target=...)")
    if target not in formula.equation_symbols:
        raise ValueError(f"{formula.name}: {target!r} isn't a symbol of its equation")

    mapping = {**_MATH, **names}
    name_of = lambda n: names.get(n, n)  # noqa: E731

    # what computes the target: a side by itself, a closed form, or a root
    explicit, residual = None, None
    for index, node in enumerate(formula._nodes):
        if isinstance(node, ast.Name) and node.id == target:
            explicit = formula.sides[1 - index]
    if explicit is None:
        uses = sum(1 for node in formula._nodes for n in ast.walk(node)
                   if isinstance(n, ast.Name) and n.id == target)
        solved = None
        if uses == 1:
            try:
                solved = formula.solved_for(target)
            except ValueError:
                solved = None
        if solved is not None and not isinstance(solved, list):
            explicit = solved.sides[1]
        else:
            residual = f"({formula.sides[0]}) - ({formula.sides[1]})"

    lines = []
    comment = "#"
    title = formula.name + (f": {formula.description}" if formula.description else "")
    if style == "showcalc":
        lines.append(repr(f"{formula.name}" + (f", from {formula.source}" if formula.citations else "")))
        lines.append("#= " + rename(f"{formula.sides[0]} = {formula.sides[1]}", names))
    lines.append(f"{comment} {title}")
    if formula.citations:
        lines.append(f"{comment} Source: {formula.source}")
    if formula.valid:
        lines.append(f"{comment} Valid: " + "; ".join(rename(c.text, names) for c in formula.valid))
    for note in formula.notes:
        lines.append(f"{comment} Note: {note}")
    units = [f"{name_of(n)} in {s.units}" for n, s in formula.symbols.items() if s.units
             and n in formula.equation_symbols]
    if units:
        lines.append(f"{comment} Units: " + ", ".join(units))
    inputs = [n for n in formula.equation_symbols if n != target]
    lines.append(f"{comment} Inputs: " + ", ".join(
        f"{name_of(n)} ({formula.symbols[n].label})" for n in inputs))

    body = []
    for name, value in formula.constants.items():
        body.append(f"{name} = {_plain_number(value.magnitude)!r}  # {value.units:~P}")
    body += _cases(formula, chosen, names)
    if explicit is not None:
        body.append(f"{name_of(target)} = {rename(explicit, mapping)}")
    else:
        low, high = formula._bounds(target, None)
        lo = repr(_plain_number(low)) if low is not None else "..."
        hi = repr(_plain_number(high)) if high is not None else "..."
        body += [
            "from scipy.optimize import brentq",
            "",
            "",
            f"def _residual({name_of(target)}):",
            f"    return {rename(residual, mapping)}",
            "",
            "",
            f"{name_of(target)} = brentq(_residual, {lo}, {hi})"
            + ("" if low is not None and high is not None else "  # give a range that holds the root"),
        ]

    used = set()
    for line in body:
        if not line.lstrip().startswith(("#", "from ")):
            used |= _all_names(line.split("  #")[0])
    math_names = sorted({_MATH[f] if f in _MATH else f for f in used}
                        & (set(_MATH.values()) | set(BUILTIN_CONSTANTS)) - {"abs"})
    head = [f"from math import {', '.join(math_names)}", ""] if math_names else []
    return "\n".join(lines + head + body) + "\n"


def _all_names(line):
    """Every name token in a line of code"""
    import io
    import tokenize

    try:
        return {t.string for t in tokenize.generate_tokens(io.StringIO(line + "\n").readline)
                if t.type == tokenize.NAME}
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set()


def _cases(formula, chosen, names):
    """The lines that set a formula's coefficients"""
    if not formula.cases:
        return []
    cases = [c for c in formula.cases if all(chosen.get(k, v) == v for k, v in c.options.items())]
    params = formula.params
    assign = lambda case: (  # noqa: E731
        f"{', '.join(params)} = {', '.join(repr(_number(case.params[p])) for p in params)}")
    if len(cases) == 1 and cases[0].condition is None:
        return [assign(cases[0])]
    lines = []
    for option in formula.options:
        if option not in chosen and any(option in c.options for c in cases):
            choices = " or ".join(repr(c) for c in formula.options[option])
            lines.append(f"{option} = ...  # {choices}")
    for i, case in enumerate(cases):
        tests = []
        if case.condition is not None:
            tests.append(rename(case.condition.text, names))
        tests += [f"{k} == {v!r}" for k, v in case.options.items() if k not in chosen]
        lines.append(f"{'if' if i == 0 else 'elif'} {' and '.join(tests) or 'True'}:")
        lines.append(f"    {assign(case)}")
    lines.append("else:")
    lines.append(f"    raise ValueError({f'no case of {formula.name} applies'!r})")
    return lines


def _number(value):
    if hasattr(value, "magnitude"):
        return _plain_number(value.magnitude)
    return _plain_number(value)
