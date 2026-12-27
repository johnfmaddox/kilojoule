"""The ``%%kilojoule`` pipeline, in three stages:

1. **Parse** (:mod:`.parse`): split a cell's source into statements, with
   the comments around them and the cell's rubric markers. Runs nothing.
2. **Evaluate** (:mod:`.evaluate`): run each statement, and find the
   values of the expressions the display shows.
3. **Render** (:mod:`.render`): turn an expression's AST and those values
   into LaTeX, symbolic and with numbers substituted.

A ``#=`` line is an equation shown and never run: its sides are
rendered like a calculation's, with values read only where reading them
can't change anything (:mod:`.equations`).

For each assignment the stages interleave: the right side's values are
read and rendered before the statement runs, and the target's after.
:class:`kilojoule.display.FormatCalculation` and
:class:`kilojoule.display.Calculations` drive them.

A statement that holds others (an ``if`` or a ``for``) runs once, as
Python runs it, rewritten by :mod:`.flow` to call display hooks as it
goes: each branch that runs shows its condition, then its statements as
at the top level, and a loop shows its equations once, then a line per
pass (:func:`.render.loop_blocks`).

Debugging output goes to the ``kilojoule._showcalc`` loggers;
``%%kilojoule -v`` shows it, with kilojoule's other debug messages, for one
cell (see :func:`kilojoule._logging.debug_logging`).
"""

from .._logging import debug_logging
from .evaluate import Evaluator, Outcome
from .parse import Cell, CommentBlock, EquationPart, Statement, parse_cell
from .render import Rendered, Renderer, assemble_equation

__all__ = [
    "Cell",
    "CommentBlock",
    "EquationPart",
    "Evaluator",
    "Outcome",
    "Rendered",
    "Renderer",
    "Statement",
    "assemble_equation",
    "debug_logging",
    "parse_cell",
]
