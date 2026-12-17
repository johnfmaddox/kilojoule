"""Evaluate stage of ``%%showcalc``: run statements and find the values of
the expressions the display shows.

Values come from compiling the expression's own AST node, never from
slicing source text. A statement's result always comes from running the
statement itself, so showing intermediate values can't change a result.
See :mod:`kilojoule._showcalc` for how the stages fit together.
"""

import ast
import copy
import logging
from dataclasses import dataclass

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

    def __init__(self, namespace: dict, lenient=None):
        """
        :param lenient: a :class:`~kilojoule._showcalc.unknowns.Session`
            to give undefined names unknowns, or ``None`` for plain Python
        """
        self.namespace = namespace
        self.lenient = lenient
        self._outcomes = {}

    def _eval(self, code):
        if self.lenient is None:
            return eval(code, self.namespace)
        return self.lenient.run(lambda local: eval(code, self.namespace, local), code)

    def _exec(self, source):
        if self.lenient is None:
            exec(source, self.namespace)
        else:
            self.lenient.run(lambda local: exec(source, self.namespace, local))

    def outcome(self, node: ast.expr) -> Outcome:
        """The value of expression `node` in the namespace, or the error"""
        if node in self._outcomes:
            return self._outcomes[node]
        expr = node
        if not isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
            expr = _AsLoad().visit(copy.deepcopy(node))
        try:
            code = compile(ast.Expression(expr), "<showcalc>", "eval")
            result = Outcome(value=self._eval(code))
        except Exception as error:
            result = Outcome(error=error)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "evaluate %s -> %s",
                ast.unparse(node),
                f"{type(result.error).__name__}: {result.error}" if result.error else repr(result.value),
            )
        self._outcomes[node] = result
        return result

    def execute(self, source: str) -> BaseException | None:
        """Run a statement's source in the namespace

        :returns: the exception it raised, or ``None``
        """
        try:
            self._exec(source)
        except Exception as error:
            logger.debug("execute %r -> %s: %s", source, type(error).__name__, error)
            return error
        logger.debug("execute %r", source)
        return None
