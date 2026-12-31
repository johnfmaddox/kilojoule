"""Text with live values: template strings

A template string, ``t"…"`` (Python 3.14, PEP 750), evaluates its
``{…}`` expressions as an f-string does, but keeps the values apart
from the text, so kilojoule decides how each is shown::

    t"The exit temperature {T[2]=} is below the limit {T_max}."

renders as "The exit temperature $T_2 = 549.12\\ \\mathrm{K}$ is below
the limit $600\\ \\mathrm{K}$."

- ``{x}`` is the value, as ``%%kilojoule`` shows a result: a number or a
  quantity in math, a temperature in its display unit, an unknown as its
  highlighted symbol. Text (a ``str``) goes in as it is; anything else as
  its ``str()``.
- ``{x=}`` is the symbol and the value, :math:`x = 3.2`, the symbol
  rendered from the expression as a calculation's is. Text ending with
  the expression and ``=`` reads the same (``t"x={x}"``).
- A format spec is read by kilojoule: ``{p:.3}`` shows 3 significant
  figures and no uncertainty, ``{p:kPa}`` converts to kPa, ``{p:.3
  kPa}`` does both.
- ``!s`` and ``!r`` give Python's ``str()`` or ``repr()`` as plain text.
- ``\\eqref{{eq:…}}`` in the text is a reference (see
  :mod:`~kilojoule._showcalc.labels`), its braces doubled as in an
  f-string; ``rt"…"`` saves doubling the backslash. A multi-line one is
  indented like a docstring, as a ``%%kilojoule`` string is.
"""

from __future__ import annotations

import ast
import inspect
import numbers
import re
from string.templatelib import Interpolation, Template
from typing import Any

from . import unknowns
from .equations import EquationEvaluator
from .render import Renderer

_SPEC_RE = re.compile(r"^\s*(?:\.(?P<figures>\d+))?\s*(?P<units>.*?)\s*$")


def _is_number(value) -> bool:
    import numpy as np

    if isinstance(value, bool):
        return False
    return (
        isinstance(value, numbers.Number)
        or hasattr(value, "magnitude")
        or isinstance(value, np.ndarray)
        or unknowns.contains_unknown(value)
    )


def _value_latex(value, spec):
    """`value` as LaTeX, after the format `spec` (significant figures, a
    unit to convert to)

    :raises ValueError: for a spec kilojoule can't read
    """
    from .. import display, params

    match = _SPEC_RE.match(spec or "")
    figures, units = match["figures"], match["units"]
    if units:
        if not hasattr(value, "to"):
            raise ValueError(
                f"the format {spec!r} is read as the unit {units!r}, but the value has no units: {value!r}"
            )
        value = value.to(units)
    if figures:
        # a whole number is rounded too
        if isinstance(getattr(value, "magnitude", value), numbers.Integral):
            value = value * 1.0
        # the figures asked for needn't be the ones its uncertainty leaves, so the two aren't shown together
        with params.context(display={"significant_figures": int(figures), "uncertainty": "hide"}):
            return display.numeric_to_string(value).strip()
    if spec and spec.strip() and not (figures or units):
        raise ValueError(f"kilojoule reads a format as .N (significant figures) and a unit, not {spec!r}")
    return display.numeric_to_string(value).strip()


def _symbol_latex(expression, namespace) -> str:
    """The symbol of `expression` (``T[2]``), as a calculation shows it,
    read without running anything that could change anything"""
    try:
        node = ast.parse(expression.strip(), mode="eval").body
    except SyntaxError:
        return f"\\mathtt{{{expression}}}"
    evaluator = EquationEvaluator(namespace, [node])
    return Renderer(evaluator, expression.split("\n"), roles=False).render(node).symbolic.strip()


def _debug_prefix(text, expression):
    """`text` without the ``expression=`` that ends it (``{x=}``), and
    whether it had one"""
    match = re.search(re.escape(expression.strip()) + r"\s*=\s*$", text)
    if match is None:
        return text, False
    return text[: match.start()], True


def render(template: str | Template, namespace: dict[str, Any]) -> str:
    """The Markdown for `template`, a :class:`~string.templatelib.Template`

    :param namespace: where a ``{x=}`` symbol's names are looked up
    :raises ValueError: for a format spec kilojoule can't read
    """
    if not isinstance(template, Template):
        raise TypeError(f"render() takes a template string, t'…', not {type(template).__name__}")
    pieces = []  # text, with each value a placeholder until cleandoc has run
    values = []
    for part in template:
        if isinstance(part, str):
            pieces.append(part)
            continue
        part: Interpolation
        text = "".join(pieces)
        text, debug = _debug_prefix(text, part.expression)
        pieces = [text]
        value = part.value
        if part.conversion in ("s", "a") or (part.conversion == "r" and not debug):
            shown = {"s": str, "r": repr, "a": ascii}[part.conversion](value)
        elif _is_number(value):
            latex = _value_latex(value, part.format_spec)
            if debug:
                latex = f"{_symbol_latex(part.expression, namespace)} = {latex}"
            shown = f"${latex}$"
        else:
            if part.format_spec:
                value = format(value, part.format_spec)
            shown = str(value)
            if debug:
                shown = f"${_symbol_latex(part.expression, namespace)}$ = {shown}"
        pieces.append(f"\x00{len(values)}\x00")
        values.append(shown)
    text = inspect.cleandoc("".join(pieces))
    return re.sub("\x00(\\d+)\x00", lambda m: values[int(m.group(1))], text)
