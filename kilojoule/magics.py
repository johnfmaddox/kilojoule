"""kiloJoule's cell magic: ``%%kilojoule``, or ``%%kj`` for short

A cell that starts with ``%%kilojoule`` is read by kiloJoule: each
calculation is shown as its equation, then with the numbers and units that
went into it, then its result. A name with no value yet is an unknown,
``==`` states an equation, and ``--solve`` solves the cell's equations.
``%kilojoule`` at the start of a line does the same for that line.

``%%showcalc`` was the magic's name until kiloJoule 0.7.0. It still works,
with a warning, and is removed in kiloJoule 1.0;
``python -m kilojoule.migrate --write`` renames it in a notebook's cells.
"""

import warnings

from argparse import ArgumentTypeError

from . import _magic
from ._params import SOLVER_METHODS
from .common import KilojouleDeprecationWarning
from .display import Calculations
from .rubric._markers import normalize_passes

from IPython import get_ipython
from IPython.core.error import UsageError
from IPython.core.magic import Magics, magics_class, line_cell_magic, needs_local_scope
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring


def _refuse_repeat_flags(line, name=_magic.NAME):
    """``--repeat-for`` and ``--repeat-n`` (``-r``, ``-n``) were removed:
    say what replaces them, rather than that they're unknown"""
    # imported here: `python -m kilojoule.migrate` imports kilojoule,
    # and so this module, before it runs kilojoule.migrate
    from .migrate import repeat_flags

    try:
        repeats, _ = repeat_flags(f"%%{name} {line}")
    except ValueError:
        return
    if repeats:
        flag, value, kind = repeats[0]
        loop = f"for {value.strip()}:" if kind == "for" else f"for _ in range({value.strip()}):"
        raise UsageError(
            f"%%{name} {flag} was removed: write the loop in the cell instead, "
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

#: the cell magic's flags, the same under each of its names
_ARGUMENTS = [
    argument(
        "-c",
        "--comments",
        default=False,
        action="store_true",
        help="Show comments in the output",
    ),
    argument(
        "-C",
        "--no-comments",
        dest="comments",
        action="store_false",
        help="Don't show comments in the output",
    ),
    argument(
        "-p",
        "--progression",
        default=True,
        action="store_true",
        help="Show intermediate steps",
    ),
    argument(
        "-P",
        "--no-progression",
        dest="progression",
        action="store_false",
        help="Don't show intermediate steps",
    ),
    argument(
        "-v",
        "--verbose",
        default=False,
        action="store_true",
        help="Show output for debugging",
    ),
    argument(
        "-V",
        "--not-verbose",
        dest="verbose",
        action="store_false",
        help="Don't show extra output for debugging",
    ),
    argument(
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
    ),
    argument(
        "--strict",
        default=False,
        action="store_true",
        help=(
            "Stop at the first undefined name, as Python does. Without it, an "
            "undefined name is an unknown: lines that use it are shown with it "
            "highlighted, and the cell ends with a list of its unknowns"
        ),
    ),
    argument(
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
            "than the solver.method setting's"
        ),
    ),
    argument(
        "--no-solve",
        dest="solve",
        default=None,
        action="store_false",
        help="Don't solve this cell's equations, whatever the solver.enabled setting says",
    ),
    argument(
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
    ),
]


def _flags(name):
    """A decorator that gives a magic the cell magic's flags, with `name`
    as the command its usage message shows"""

    def decorate(function):
        for flag in reversed(_ARGUMENTS):
            function = flag(function)
        return magic_arguments(name)(function)

    return decorate


@magics_class
class KilojouleMagics(Magics):
    """The ``%%kilojoule`` cell magic and ``%kilojoule`` line magic (see
    :meth:`kilojoule`), with ``kj`` as a short name for both and
    ``showcalc`` as their old one

    Registered when kiloJoule is imported in an IPython or Jupyter kernel
    (see the bottom of this module).
    """

    @_flags(_magic.NAME)
    @needs_local_scope
    @line_cell_magic
    def kilojoule(self, line=None, cell=None, local_ns=None):
        """``%%kilojoule`` (or ``%%kj``): show the cell's calculations, each
        as its equation, then with its numbers, then its result

        As a line magic (``%kilojoule <code>``), it shows `<code>`. As a
        cell magic (``%%kilojoule [flags]``), `line` holds the flags
        ``-c``/``-C``, ``-p``/``-P``, ``-v``/``-V``, ``--passes``,
        ``--strict``, ``--solve``/``--no-solve`` and ``--rubric``, and the
        cell's code is shown accordingly.

        A marker comment changes how one line of the cell is shown:
        ``#[hide]`` runs it without showing it, ``#[box]`` boxes the
        result, and ``#[show=sr]`` picks the stages shown (s symbolic, n
        numbers substituted, r result), whatever ``-p``/``-P`` says. They
        go at the end of the line or on the line above, and combine with a
        rubric marker: ``#[3 show=r box] Compressor power``. On a ``for``
        or ``while`` line, ``#[passes=8]`` or ``#[passes=all]`` sets how
        many passes of the loop are shown, as ``--passes`` does for the
        cell.

        :param line: for a line magic, the code to show; for a cell
            magic, the flags (Default value = None)
        :param cell: the cell's code; `None` for a line magic (Default value = None)
        :param local_ns: the calling cell's local namespace, from `@needs_local_scope` (Default value = None)
        """
        self._run(_magic.NAME, line, cell, local_ns)

    @_flags(_magic.SHORT)
    @needs_local_scope
    @line_cell_magic
    def kj(self, line=None, cell=None, local_ns=None):
        """``%%kj``: short for ``%%kilojoule``, as ``kj`` is for the package
        (``import kilojoule as kj``)"""
        self._run(_magic.SHORT, line, cell, local_ns)

    @_flags(_magic.OLD)
    @needs_local_scope
    @line_cell_magic
    def showcalc(self, line=None, cell=None, local_ns=None):
        """``%%showcalc``: the old name of ``%%kilojoule``. Deprecated, and
        removed in kiloJoule 1.0: it warns, then does what ``%%kilojoule``
        does"""
        percents = "%" if cell is None else "%%"
        warnings.warn_explicit(
            f"{percents}showcalc is now {percents}kilojoule (or {percents}kj for short): the old name "
            "is deprecated and will be removed in kiloJoule 1.0. "
            "`python -m kilojoule.migrate --write notebook.ipynb` renames it in a notebook's cells.",
            KilojouleDeprecationWarning,
            # the cell's first line, where the name is; a magic has no frame in the notebook to point at
            filename=f"{percents}showcalc", lineno=1, module="__main__",
        )
        self._run(_magic.OLD, line, cell, local_ns)

    def _run(self, name, line, cell, local_ns):
        """Show a line's or a cell's calculations, for the magic `name`"""
        if cell is None:
            Calculations(execute=True, namespace=local_ns, input_string=line)
        else:
            _refuse_repeat_flags(line, name)
            args = parse_argstring(getattr(self, name), line)
            Calculations(namespace=local_ns, input_string=cell, **vars(args))


#: the class's name until kiloJoule 0.7.0, which older notebooks import to
#: register the magic themselves; removed in kiloJoule 1.0
ShowCalcMagics = KilojouleMagics

ip = get_ipython()
if ip is not None:
    ip.register_magics(KilojouleMagics)
