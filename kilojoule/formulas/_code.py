"""A formula written out as plain Python (:meth:`Formula.code`)

The code runs without kiloJoule: it uses only :mod:`math` (and
:mod:`scipy` for an equation that has to be solved numerically), and
works on numbers in each symbol's declared units, which its comments list.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._formula import FUNCTIONS, BUILTIN_CONSTANTS, SPECIAL_FUNCTIONS, _format_value, _plain_number, rename

if TYPE_CHECKING:
    from ._formula import Formula

#: a formula's function names as :mod:`math` spells them (the others, such
#: as the Bessel functions, come from scipy: SPECIAL_FUNCTIONS)
_MATH = {name: entry[2] for name, entry in FUNCTIONS.items() if entry[2] is not None}


def code(formula: Formula, target: str | None = None, names: dict[str, str] | None = None, style: str = "python",
         options: dict[str, str] | None = None) -> str:
    """See :meth:`kilojoule.formulas.Formula.code`"""
    if style not in ("python", "kilojoule"):
        raise ValueError(f"style is 'python' or 'kilojoule', not {style!r}")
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
    if style == "kilojoule":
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
    inputs = [n for n in formula.equation_symbols if n != target and n not in formula.defaults
              and n not in formula.all_intermediates]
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
            # the intermediates, then the residual's function, then the root
            start = next(i for i, line in enumerate(computing) if line.startswith("def _residual"))
            body += computing[:start] + ["from scipy.optimize import brentq", "", ""] \
                + computing[start:start + 2] + ["", ""] + computing[start + 2:]
        else:
            body += computing
        imports = []

    used = set()
    for line in body:
        if not line.lstrip().startswith(("#", "from ")):
            used |= _all_names(line.split("  #")[0])
    math_names = sorted({_MATH[f] if f in _MATH else f for f in used}
                        & (set(_MATH.values()) | set(BUILTIN_CONSTANTS)) - {"abs"})
    # each once: functions can share their code (the transient series)
    special = list(dict.fromkeys(SPECIAL_FUNCTIONS[f][1] for f in sorted(used & set(SPECIAL_FUNCTIONS))))
    imports = ([f"from math import {', '.join(math_names)}"] if math_names else []) + special + imports
    head = imports + [""] if imports else []
    return "\n".join(lines + head + body) + "\n"


def _computing(formula, case, target, mapping, name_of):
    """``(lines, root)``: the lines that compute `target` from the equation
    `case` uses (a side by itself, a closed form, or ``brentq`` on a
    residual), after those working out its intermediates, and whether
    they find a root"""
    sides, nodes = formula.equation_of(case)
    # an intermediate the target is in is written out in the equation; the
    # others are worked out first, each a line
    sides = formula._with_target_written_out(sides, case, target)
    nodes = [ast.parse(side, mode="eval").body for side in sides]
    intermediates = formula._intermediates_of(case)
    names = [n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)]
    first = [f"{name_of(n)} = {rename(intermediates[n][0], mapping)}  # {formula.symbols[n].label}"
             for n in formula._intermediate_order(case, names, (target,))]
    lines, root = _computed(formula, case, target, mapping, name_of, sides, nodes)
    return first + lines, root


def _computed(formula, case, target, mapping, name_of, sides, nodes):
    t = name_of(target)
    for index, node in enumerate(nodes):
        if isinstance(node, ast.Name) and node.id == target:
            return [f"{t} = {rename(sides[1 - index], mapping)}"], False
    uses = sum(1 for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name) and n.id == target)
    if uses == 1:
        try:
            texts = formula._solved_texts(sides, target, case=case)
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


def shown_line(formula: Formula, prefix: str = "kj.formulas") -> str:
    """The line of a ``%%kilojoule`` cell that shows `formula`: what there
    is to paste for one that is only shown, with no equation to call"""
    return f"#= {prefix}.{formula.id}"


def template(formula: Formula, target: str | None = None, prefix: str = "kj.formulas",
             options: dict[str, str | int] | None = None) -> Code:
    """See :meth:`kilojoule.formulas.Formula.template`"""
    if not formula.computes:
        return Code(shown_line(formula, prefix) + "\n")
    call = call_parts(formula, target=target, prefix=prefix, options=options)
    width = max((len(a.text()) for a in call.arguments), default=0)
    lines = [*call.comments, f"{call.target} = {call.function}("]
    if call.finds:
        lines.append(f'    "{call.finds}",')
    lines += [f"    {a.text().ljust(width)}  # {a.comment}" for a in call.arguments]
    lines.append(")")
    return Code("\n".join(lines) + "\n")


@dataclass(frozen=True)
class Argument:
    """An argument of a call to paste

    :param name: the symbol or option
    :param comment: what it is, its units, and when it's needed
    :param value: its value as code, or ``None`` for a ``...`` placeholder
    :param choices: an option's choices, to pick one of
    :param optional: whether the call runs without it (it's commented out)
    """

    name: str
    comment: str
    value: str | None = None
    choices: tuple = ()
    optional: bool = False

    def text(self) -> str:
        """``Re_D=...,``, or ``# b=0.2,`` for an optional one"""
        return f"{'# ' if self.optional else ''}{self.name}={'...' if self.value is None else self.value},"


@dataclass(frozen=True)
class Call:
    """The parts of a call to paste: its comment lines, the name it
    assigns, the function it calls, the symbol ``evaluate`` finds (or
    ``None``) and its :class:`Argument` list"""

    comments: tuple
    target: str
    function: str
    finds: str
    arguments: tuple


def call_parts(formula: Formula, target: str | None = None, prefix: str = "kj.formulas",
               options: dict[str, str] | None = None) -> Call:
    """The :class:`Call` that computes `target`, with the `options` chosen
    written in and the symbols only other choices use left out"""
    formula._need_equation()
    if target is not None and target not in formula.equation_symbols:
        raise ValueError(f"{formula.name}: {target!r} isn't a symbol of its equation "
                         f"({', '.join(formula.equation_symbols)})")
    chosen = formula._split(options or {})[1]
    if set(options or {}) - set(chosen):
        raise TypeError(f"{formula.name}: a template takes a value for an option "
                        f"({', '.join(formula.options) or 'it has none'}), not for "
                        + ", ".join(sorted(set(options) - set(chosen))))
    evaluate = target is not None and target != formula.output or formula.output is None
    target = target or formula.output or formula.equation_symbols[0]
    cases = [c for c in formula.cases if all(chosen.get(k, v) == v for k, v in c.options.items())]
    if formula.cases and not cases:
        raise ValueError(f"{formula.name}: no case has "
                         + ", ".join(f"{k} = {v}" for k, v in chosen.items()))

    rows = []
    later = []  # intermediates, and what it's a function of: optional
    for name in formula.equation_symbols:
        if name == target or name in formula.defaults:
            continue
        # a symbol only some cases use, in their equations or their
        # intermediates (one a case's condition tests is needed to choose
        # the case, so every call that could be of that case gives it)
        picks = any(c.condition is not None and name in c.condition.names for c in cases)
        partial = not picks and (formula.per_case or any(c.intermediates for c in formula.cases))
        needing = [c for c in cases if name in formula._symbols_of(c)] if partial else cases
        if name in formula.all_intermediates:
            inputs = _inputs_of(formula, name, cases)
            if inputs or not chosen:
                later.append(Argument(name, _about(formula, name) + "; optional, in place of "
                                      + ", ".join(inputs), optional=True))
            continue
        if partial and chosen and not needing:
            continue
        if name == formula.function_of and not evaluate:
            later.append(Argument(name, _about(formula, name) + f"; leave it out for {target} as a "
                                  f"function of {name}", optional=True))
            continue
        comment = _about(formula, name)
        if partial and len(needing) < len(cases):
            comment += "; only when " + " or ".join(c.when for c in needing)
        rows.append(Argument(name, comment))
    for name, choices in formula.options.items():
        rows.append(Argument(name, " or ".join(f'"{c}"' for c in choices), choices=tuple(choices),
                             value=f'"{chosen[name]}"' if name in chosen else None))
    rows += later
    for name, value in formula.defaults.items():
        if name != target:
            rows.append(Argument(name, f"{_about(formula, name)}; optional, default {_format_value(value)}",
                                 value=_default_text(value), optional=True))
    for name in formula.condition_symbols:
        if name == target or name in formula.defaults:
            continue
        checks = [c.text for c in formula.range if name in c.names]
        rows.append(Argument(name, _about(formula, name)
                             + (f"; optional: checks {'; '.join(checks)}" if checks else "; optional"),
                             optional=True))

    comments = [f"# {formula.name}" + (f", from {formula.source}" if formula.citations else "")]
    if formula.output is None:
        comments.append(f"# finds any one of {', '.join(formula.equation_symbols)} from the others; "
                        "giving every symbol checks that the sides agree")
    return Call(tuple(comments), target, _reach(formula, prefix) + (".evaluate" if evaluate else ""),
                target if evaluate else None, tuple(rows))


class Code(str):
    """Text of code: a string, shown in a notebook as a Python block to copy"""

    def _repr_markdown_(self):
        return f"```python\n{self}```"


def _inputs_of(formula, name, cases=None):
    """The symbols an intermediate is worked out from (through others), in
    the first of `cases` (default: all of the formula's) that has it"""
    for case in cases or formula.cases or [None]:
        intermediates = formula._intermediates_of(case)
        if name in intermediates:
            found = formula._expanded_names([intermediates[name][1]], case)
            return [n for n in found if n not in formula.all_intermediates]
    return []


def _about(formula, name):
    """What a symbol is, and its units: ``"tube diameter (m)"``"""
    symbol = formula.symbols[name]
    return symbol.label + (f" ({symbol.units})" if symbol.units else "")


def _default_text(value):
    """A default as a notebook writes it: a number, or ``qty(…)`` with units"""
    number = _plain_number(value.magnitude)
    units = str(value.units) if not value.dimensionless else ""
    return f'qty({number!r}, "{units}")' if units else repr(number)


def _reach(formula, prefix):
    """``kj.formulas.hilpert``, or ``kj.formulas.heat_transfer.hilpert`` when
    another set has a formula with the same ID"""
    from ._sets import library

    try:
        sets = library.sets()
    except Exception:  # pragma: no cover - a library that can't load
        sets = {}
    shared = sum(formula.id in s.formulas for s in sets.values()) > 1
    return f"{prefix}.{formula.set}.{formula.id}" if shared else f"{prefix}.{formula.id}"
