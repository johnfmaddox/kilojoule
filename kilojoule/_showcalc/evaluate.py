"""Evaluate stage of ``%%kilojoule``: run statements and find the values of
the expressions the display shows.

Values come from compiling the expression's own AST node, never from
slicing source text. A statement's result always comes from running the
statement itself, so showing intermediate values can't change a result.
See :mod:`kilojoule._showcalc` for how the stages fit together.
"""

from __future__ import annotations

import ast
import copy
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import _once
from .._uncertainty import _infer
from . import formulas

if TYPE_CHECKING:
    from .unknowns import Session

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Outcome:
    """What evaluating an expression gave: a value, or the exception raised"""

    value: object = None
    error: BaseException | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class _AsLoad(ast.NodeTransformer):
    """Turn an assignment target (``T[2]``, ``x.y``, ``a, b``) into an
    expression that reads it"""

    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del)):
            node.ctx = ast.Load()
        return node


class Evaluator:
    """Evaluates expressions and runs statements in a namespace

    Each expression node is evaluated at most once: the first request
    evaluates it and later requests get the same :class:`Outcome`. The
    display asks for a value at the moment it needs it, so an expression
    on the right of ``=`` is read before the statement runs and the target
    on the left after.
    """

    def __init__(self, namespace: dict, lenient: Session | None = None) -> None:
        """
        :param lenient: a :class:`~kilojoule._showcalc.unknowns.Session`
            to give undefined names unknowns, or ``None`` for plain Python
        """
        self.namespace = namespace
        self.lenient = lenient
        self._outcomes = {}

    def _eval(self, code):
        _once.again()
        if self.lenient is None:
            return eval(code, self.namespace)
        return self.lenient.run(lambda local: eval(code, self.namespace, local), code)

    def _exec(self, source, first):
        code = _infer.compiled(source, first=first)  # named so that a typed number's digits can be read
        _once.again()
        if self.lenient is None:
            exec(code, self.namespace)
        else:
            self.lenient.run(lambda local: exec(code, self.namespace, local))

    def outcome(self, node: ast.expr) -> Outcome:
        """The value of expression `node` in the namespace, or the error"""
        if node in self._outcomes:
            return self._outcomes[node]
        expr = formulas.calculated(node, self.namespace)
        if not isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
            expr = _AsLoad().visit(copy.deepcopy(node))
        try:
            code = compile(ast.Expression(expr), _infer.cell_filename(), "eval")
            result = Outcome(value=formulas.in_its_units(node, self._eval(code)))
        except Exception as error:
            from .calculus import NotAFunctionError

            if isinstance(error, NotAFunctionError):
                # not a line that can't be worked out with symbols and is solved with numbers tried: with a
                # number for the unknown, its derivative is 0
                raise
            result = Outcome(error=error)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "evaluate %s -> %s",
                ast.unparse(node),
                f"{type(result.error).__name__}: {result.error}" if result.error else repr(result.value),
            )
        self._outcomes[node] = result
        return result

    def execute(self, source: str, first: int | None = None) -> BaseException | None:
        """Run a statement's source in the namespace

        :param first: the line of the cell it starts on, as its node counts it
        :returns: the exception it raised, or ``None``
        """
        try:
            self._exec(source, first)
        except Exception as error:
            logger.debug("execute %r -> %s: %s", source, type(error).__name__, error)
            return error
        logger.debug("execute %r", source)
        return None


_SYMBOLIC = None


def _symbolic_table() -> dict:
    """id(function) -> the same function taking an unknown as a symbol,
    for numpy's math functions and kiloJoule's special functions, under
    the names the formula library knows them by"""
    global _SYMBOLIC
    if _SYMBOLIC is None:
        import numpy as np

        from .. import _math
        from ..formulas import _formula

        table = {}
        for name, function in _formula._SYMPY().items():
            for original in (_formula.FUNCTIONS.get(name, (None,))[0], getattr(_math, name, None),
                             getattr(np, name, None)):
                if callable(original) and id(original) not in table:
                    table[id(original)] = (original, _taking_unknowns(original, function, name))
        _SYMBOLIC = table
    return _SYMBOLIC


def _taking_unknowns(original, symbolic, name):
    def call(*args, **kwargs):
        from . import unknowns

        if kwargs or not any(unknowns.is_unknown(a) for a in args):
            return original(*args, **kwargs)
        if name == "sqrt" and hasattr(args[0], "units"):
            return args[0] ** 0.5  # keeps the units: sqrt(A) in m
        # λT in μm·K, as the function takes a number; the rest dimensionless
        units = "micrometer*K" if name == "blackbody_fraction" else ""
        plain = [a.to(units).magnitude if hasattr(a, "units") and hasattr(a, "to") else a for a in args]
        return symbolic(*plain)

    call.__name__ = getattr(original, "__name__", name)
    call.__doc__ = getattr(original, "__doc__", None)
    call.kilojoule_calculates = True  # unknowns.only_calculates: no side effects
    return call


def symbolic_functions(namespace: dict) -> dict:
    """name -> function, for each of `namespace`'s math functions that has
    a version taking an unknown as a symbol: ``sinh(z/w)`` with ``z``
    unknown is an expression of ``z``, as arithmetic is. A formula's
    expansion uses them (:meth:`~kilojoule._showcalc.formulas.Expansion.bound`)."""
    table = _symbolic_table()
    overlay = {}
    for name, value in namespace.items():
        if callable(value):
            found = table.get(id(value))
            if found is not None and found[0] is value:
                overlay[name] = found[1]
    return overlay
