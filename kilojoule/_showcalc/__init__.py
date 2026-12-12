"""The ``%%showcalc`` pipeline, in three stages:

1. **Parse** (:mod:`.parse`): split a cell's source into statements, with
   the comments around them and the cell's rubric markers. Runs nothing.
2. **Evaluate** (:mod:`.evaluate`): run each statement, and find the
   values of the expressions the display shows.
3. **Render** (:mod:`.render`): turn an expression's AST and those values
   into LaTeX, symbolic and with numbers substituted.

For each assignment the stages interleave: the right side's values are
read and rendered before the statement runs, and the target's after.
:class:`kilojoule.display.FormatCalculation` and
:class:`kilojoule.display.Calculations` drive them.

Debugging output goes to the ``kilojoule._showcalc`` loggers;
``%%showcalc -v`` shows it for one cell (see :func:`debug_logging`).
"""

import contextlib
import logging
import sys

from .evaluate import Evaluator, Outcome
from .parse import Cell, Statement, parse_cell
from .render import Rendered, Renderer, assemble_equation

__all__ = [
    "Cell",
    "Evaluator",
    "Outcome",
    "Rendered",
    "Renderer",
    "Statement",
    "assemble_equation",
    "debug_logging",
    "parse_cell",
]

logger = logging.getLogger(__name__)


class _DebugHandler(logging.StreamHandler):
    """The handler :func:`debug_logging` adds"""


@contextlib.contextmanager
def debug_logging(enabled=True, stream=None):
    """Show this package's debug messages while the block runs

    :param enabled: if false, do nothing
    :param stream: where to write them (Default value = None, stdout, which
        a notebook shows under the cell)

    Inside a block that already shows them, this does nothing, so each
    message is written once.
    """
    if not enabled or any(isinstance(h, _DebugHandler) for h in logger.handlers):
        yield
        return
    handler = _DebugHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
