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
    cases = [c for c in formula.cases if all(chosen.get(k, v) == v for k, v in c.options.items())]
    if len(cases) > 1 and any(c.condition is not None and target in c.condition.names for c in cases):
        raise ValueError(f"{formula.name}: which case applies depends on {target}, the symbol being "
                         f"found, so code can't choose it; evaluate({target!r}, ...) tries each case")
    if formula.per_case:
        for case in cases:
            if target not in formula._symbols_of(case):
                raise ValueError(f"{formula.name}: {target!r} isn't in the equation for {case.when}")

    lines = []
    comment = "#"
    title = formula.name + (f": {formula.description}" if formula.description else "")
    if style == "showcalc":
        lines.append(repr(f"{formula.name}" + (f", from {formula.source}" if formula.citations else "")))
        if formula.per_case and len(cases) > 1:
            lines.append("#= " + formula._piecewise({n: t for n, t in names.items()}))
        else:
            sides, _ = formula.equation_of(cases[0] if formula.per_case else None)
            lines.append("#= " + rename(f"{sides[0]} = {sides[1]}", names))
    lines.append(f"{comment} {title}")
    if formula.citations:
        lines.append(f"{comment} Source: {formula.source}")
    if formula.range:
        lines.append(f"{comment} Range: " + "; ".join(rename(c.text, names) for c in formula.range))
    for note in formula.notes:
        lines.append(f"{comment} Note: {note}")
    units = [f"{name_of(n)} in {s.units}" for n, s in formula.symbols.items() if s.units
             and n in formula.equation_symbols]
    if units:
        lines.append(f"{comment} Units: " + ", ".join(units))
    inputs = [n for n in formula.equation_symbols if n != target and n not in formula.defaults]
    lines.append(f"{comment} Inputs: " + ", ".join(
        f"{name_of(n)} ({formula.symbols[n].label})" for n in inputs))

    body = []
    for name, value in formula.constants.items():
        body.append(f"{name} = {_plain_number(value.magnitude)!r}  # {value.units:~P}")
    # symbols with a default, set to it: the equation's, and those a case's
    # condition tests
    tested = {n for c in cases if c.condition is not None for n in c.condition.names}
    for name, value in formula.defaults.items():
        if name != target and (name in formula.equation_symbols or name in tested):
            body.append(f"{name_of(name)} = {_plain_number(value.magnitude)!r}  "
                        f"# {formula.symbols[name].label}, its default; change it if needed")
    if formula.per_case:
        # each case computes the target from its own equation
        compute = lambda case: _computing(formula, case, target, mapping, name_of)  # noqa: E731
        body += _cases(formula, chosen, names, compute)
        root = any(_computing(formula, c, target, mapping, name_of)[1] for c in cases)
        imports = ["from scipy.optimize import brentq"] if root else []
    else:
        body += _cases(formula, chosen, names)
        computing, root = _computing(formula, None, target, mapping, name_of)
        if root:
            body += ["from scipy.optimize import brentq", "", ""] + computing[:2] + ["", ""] + computing[2:]
        else:
            body += computing
        imports = []

    used = set()
    for line in body:
        if not line.lstrip().startswith(("#", "from ")):
            used |= _all_names(line.split("  #")[0])
    math_names = sorted({_MATH[f] if f in _MATH else f for f in used}
                        & (set(_MATH.values()) | set(BUILTIN_CONSTANTS)) - {"abs"})
    imports = ([f"from math import {', '.join(math_names)}"] if math_names else []) + imports
    head = imports + [""] if imports else []
    return "\n".join(lines + head + body) + "\n"


def _computing(formula, case, target, mapping, name_of):
    """``(lines, root)``: the lines that compute `target` from the equation
    `case` uses (a side by itself, a closed form, or ``brentq`` on a
    residual), and whether they find a root"""
    sides, nodes = formula.equation_of(case)
    t = name_of(target)
    for index, node in enumerate(nodes):
        if isinstance(node, ast.Name) and node.id == target:
            return [f"{t} = {rename(sides[1 - index], mapping)}"], False
    uses = sum(1 for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name) and n.id == target)
    if uses == 1:
        try:
            texts = formula._solved_texts(sides, target)
        except ValueError:
            texts = []
        if len(texts) == 1:
            return [f"{t} = {rename(texts[0], mapping)}"], False
    low, high = formula._bounds(target, None)
    if case is not None and case.condition is not None:
        known = formula._magnitudes({n: v for n, v in formula.defaults.items() if n != target})
        lo, hi = case.condition.bounds(target, known)
        low = lo if low is None or (lo is not None and lo > low) else low
        high = hi if high is None or (hi is not None and hi < high) else high
    lo = repr(_plain_number(low)) if low is not None else "..."
    hi = repr(_plain_number(high)) if high is not None else "..."
    residual = f"({sides[0]}) - ({sides[1]})"
    return [
        f"def _residual({t}):",
        f"    return {rename(residual, mapping)}",
        f"{t} = brentq(_residual, {lo}, {hi})"
        + ("" if low is not None and high is not None else "  # give a range that holds the root"),
    ], True


def _all_names(line):
    """Every name token in a line of code"""
    import io
    import tokenize

    try:
        return {t.string for t in tokenize.generate_tokens(io.StringIO(line + "\n").readline)
                if t.type == tokenize.NAME}
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set()


def _cases(formula, chosen, names, compute=None):
    """The lines that set a formula's coefficients, and with `compute`
    (case -> ``(lines, root)``) compute its target in each case"""
    if not formula.cases:
        return []
    cases = [c for c in formula.cases if all(chosen.get(k, v) == v for k, v in c.options.items())]

    def lines_of(case):
        params = list(case.params) if compute else formula.params
        found = [f"{', '.join(params)} = {', '.join(repr(_number(case.params[p])) for p in params)}"] if params else []
        return found + (compute(case)[0] if compute else [])

    if len(cases) == 1 and cases[0].condition is None:
        return lines_of(cases[0])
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
        lines += [f"    {line}" for line in lines_of(case)]
    lines.append("else:")
    lines.append(f"    raise ValueError({f'no case of {formula.name} applies'!r})")
    return lines


def _number(value):
    if hasattr(value, "magnitude"):
        return _plain_number(value.magnitude)
    return _plain_number(value)
