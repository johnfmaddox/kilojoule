r"""kiloJoule magics module

This module provides magics classes for parsing python code as text and
formatting for display using \LaTeX. The primary use case is coverting
Jupyter notebook cells into MathJax output by showing a progression of
caculations from symbolic to final numeric solution in a multiline
equation.
"""

from argparse import ArgumentTypeError

from ._params import SOLVER_METHODS
from .display import Calculations
from .rubric._markers import normalize_passes

from IPython import get_ipython
from IPython.core.error import UsageError
from IPython.core.magic import Magics, magics_class, line_cell_magic, needs_local_scope
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring


def _refuse_repeat_flags(line):
    """``--repeat-for`` and ``--repeat-n`` (``-r``, ``-n``) were removed:
    say what replaces them, rather than that they're unknown"""
    # imported here: `python -m kilojoule.migrate` imports kilojoule,
    # and so this module, before it runs kilojoule.migrate
    from .migrate import repeat_flags

    try:
        repeats, _ = repeat_flags(f"%%showcalc {line}")
    except ValueError:
        return
    if repeats:
        flag, value, kind = repeats[0]
        loop = f"for {value.strip()}:" if kind == "for" else f"for _ in range({value.strip()}):"
        raise UsageError(
            f"%%showcalc {flag} was removed: write the loop in the cell instead, "
            f"`{loop}` with the code indented below it. "
            "python -m kilojoule.migrate NOTEBOOK.ipynb rewrites a notebook's cells."
        )


def _solve(text):
    """``--solve METHOD``: one of :data:`~kilojoule._params.SOLVER_METHODS`"""
    if text not in SOLVER_METHODS:
        raise ArgumentTypeError(
            f"--solve takes no value, or one of {', '.join(SOLVER_METHODS)}, not {text!r}")
    return text


def _passes(text):
    """``--passes``: a positive number or ``all``"""
    try:
        return normalize_passes(text)
    except ValueError as e:
        raise ArgumentTypeError(str(e)) from None

@magics_class
class ShowCalcMagics(Magics):
    """IPython magics class registering the `%showcalc`/`%%showcalc` magic
    (see :meth:`showcalc`), which formats a line or cell's assignments as
    LaTeX equation progressions via :class:`kilojoule.display.Calculations`.

    Registered automatically on import if running inside an IPython/Jupyter
    kernel (see the bottom of this module).
    """

    @magic_arguments()
    @argument(
        "-c",
        "--comments",
        default=False,
        action="store_true",
        help="Show comments in the output",
    )
    @argument(
        "-C",
        "--no-comments",
        dest="comments",
        action="store_false",
        help="Don't show comments in the output",
    )
    @argument(
        "-p",
        "--progression",
        default=True,
        action="store_true",
        help="Show intermediate steps",
    )
    @argument(
        "-P",
        "--no-progression",
        dest="progression",
        action="store_false",
        help="Don't show intermediate steps",
    )
    @argument(
        "-v",
        "--verbose",
        default=False,
        action="store_true",
        help="Show output for debugging",
    )
    @argument(
        "-V",
        "--not-verbose",
        dest="verbose",
        action="store_false",
        help="Don't show extra output for debugging",
    )
    @argument(
        "--passes",
        dest="passes",
        type=_passes,
        default=None,
        metavar="N",
        help=(
            "How many passes of a loop to show: a number, or 'all'. A longer "
            "loop shows the first ones, a vertical ellipsis and the last. Default: 5 "
            "for a for loop, and the last pass of a while loop"
        ),
    )
    @argument(
        "--strict",
        default=False,
        action="store_true",
        help=(
            "Stop at the first undefined name, as Python does. Without it, an "
            "undefined name is an unknown: lines that use it are shown with it "
            "highlighted, and the cell ends with a list of its unknowns"
        ),
    )
    @argument(
        "--solve",
        dest="solve",
        default=None,
        nargs="?",
        const=True,
        type=_solve,
        metavar="METHOD",
        help=(
            "Solve this cell's equations for its unknowns, whatever the solver.enabled "
            "setting says; with a METHOD (auto, symbolic or numeric), that way rather "
            "than the solver.method setting's. The solver isn't in this version yet: "
            "the flag gives a warning"
        ),
    )
    @argument(
        "--no-solve",
        dest="solve",
        default=None,
        action="store_false",
        help="Don't solve this cell's equations, whatever the solver.enabled setting says",
    )
    @argument(
        "--rubric",
        dest="rubric",
        default=None,
        metavar="LETTERS",
        help=(
            "How this cell's rubric-marked calculations (#[3] ...) appear in the "
            "rubric: any of s (symbolic), n (numbers substituted), r (result), "
            "e.g. '--rubric sr'. Default: the notebook-wide setting from "
            "kilojoule.rubric.set_rubric_display(), else match the cell's own display"
        ),
    )
    @needs_local_scope
    @line_cell_magic
    def showcalc(self, line=None, cell=None, local_ns=None):
        """`%showcalc`/`%%showcalc`: display the current line's (or cell's)
        assignment statements as LaTeX equation progressions

        As a line magic (`%showcalc <code>`), formats `<code>` directly. As
        a cell magic (`%%showcalc [flags]`), parses `line` for the
        `-c`/-C`, `-p`/`-P`, `-v`/`-V`, `--passes`, `--strict`,
        `--solve`/`--no-solve`, `--rubric` flags
        registered above and formats the cell body accordingly.

        A marker comment changes how one line of the cell is shown:
        ``#[hide]`` runs it without showing it, ``#[box]`` boxes the
        result, and ``#[show=sr]`` picks the stages shown (s symbolic, n
        numbers substituted, r result), whatever ``-p``/``-P`` says. They
        go at the end of the line or on the line above, and combine with a
        rubric marker: ``#[3 show=r box] Compressor power``. On a ``for``
        or ``while`` line, ``#[passes=8]`` or ``#[passes=all]`` sets how
        many passes of the loop are shown, as ``--passes`` does for the
        cell.

        :param line: for a line magic, the code to format; for a cell
            magic, the flag string (Default value = None)
        :param cell: cell body to format; `None` for a line magic (Default value = None)
        :param local_ns: calling cell's local namespace, injected by `@needs_local_scope` (Default value = None)
        """
        if cell is None:
            Calculations(execute=True, namespace=local_ns, input_string=line)
        else:
            _refuse_repeat_flags(line)
            args = parse_argstring(self.showcalc, line)
            Calculations(namespace=local_ns, input_string=cell, **vars(args))


ip = get_ipython()
if ip is not None:
    ip.register_magics(ShowCalcMagics)
