"""kiloJoule's cell magic: ``%%kilojoule``, or ``%%kj`` for short

A cell that starts with ``%%kilojoule`` is read by kiloJoule: each
calculation is shown as its equation, then with the numbers and units that
went into it, then its result. A name with no value yet is an unknown,
``==`` states an equation, and ``--solve`` solves the cell's equations.
``%kilojoule`` at the start of a line does the same for that line.

``%%showcalc`` was the magic's name until kiloJoule 0.7.0. It still works,
with a warning, and is removed in kiloJoule 1.0;
``kilojoule migrate --write`` renames it in a notebook's cells.

Two of its flags are deprecated as well, and removed in kiloJoule 1.0.
``--comments`` (``-c``) shows the cell's comments as text: a string in the
cell does that. ``--passes N`` sets how many passes of every loop in the
cell are shown: a loop written in the cell says so itself, with
``#[passes=N]`` on its line. Both still work and warn, and
``kilojoule migrate --write`` rewrites the cells that use them.
"""

from __future__ import annotations

import contextlib
import warnings

from argparse import SUPPRESS, ArgumentTypeError
from typing import Any

from . import _errors, _magic, _warnings
from ._params import SOLVER_METHODS, params
from .common import KilojouleDeprecationWarning
from .display import Calculations
from ._markers import normalize_passes
from .references import _libraries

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
            "In a terminal, kilojoule migrate NOTEBOOK.ipynb rewrites a notebook's cells."
        )


def _solve(text):
    """``--solve METHOD``: one of :data:`~kilojoule._params.SOLVER_METHODS`"""
    if text not in SOLVER_METHODS:
        raise ArgumentTypeError(
            f"--solve takes no value, or one of {', '.join(SOLVER_METHODS)}, not {text!r}")
    return text


def _uncertainty(text):
    """``--uncertainty WORDS``: ``result,details``, ``off``, ``quick,relative``"""
    from ._markers import parse_uncertainty

    try:
        parse_uncertainty(text)
    except ValueError as error:
        raise ArgumentTypeError(str(error).replace("uncertainty= ", "--uncertainty ", 1)) from None
    return text


def _digit_style(text):
    """``--digit-style STYLE``: one of :data:`kilojoule.styles.DIGIT_STYLES`,
    and any colors after it"""
    from .styles import digit_style

    try:
        return digit_style(text)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from None


def _passes(text):
    """``--passes``: a positive number or ``all``"""
    try:
        return normalize_passes(text)
    except ValueError as e:
        raise ArgumentTypeError(str(e)) from None

#: the cell magic's flags, the same under each of its names. The
#: deprecated ones (see :func:`_warn_deprecated_flags`) aren't in its help
_ARGUMENTS = [
    argument(
        "-c",
        "--comments",
        default=None,
        action="store_true",
        help=SUPPRESS,  # deprecated: a string in the cell is shown as text
    ),
    argument(
        "-C",
        "--no-comments",
        dest="comments",
        default=None,
        action="store_false",
        help=SUPPRESS,  # deprecated: comments aren't shown without it either
    ),
    argument(
        "-p",
        "--progression",
        default=None,
        action="store_true",
        help="Show each calculation's numbers, whatever the display.numeric setting says",
    ),
    argument(
        "-P",
        "--no-progression",
        dest="progression",
        default=None,
        action="store_false",
        help="Don't show each calculation's numbers, whatever the display.numeric setting says: only its "
             "symbols and its result",
    ),
    argument(
        "-v",
        "--verbose",
        default=None,
        action="store_true",
        help="Show kiloJoule's debugging messages under this cell, whatever the display.verbose setting says",
    ),
    argument(
        "-V",
        "--no-verbose",
        dest="verbose",
        default=None,
        action="store_false",
        help="Don't show kiloJoule's debugging messages under this cell, whatever the display.verbose setting says",
    ),
    argument(
        "--not-verbose",
        dest="verbose",
        default=None,
        action="store_false",
        help=SUPPRESS,  # what --no-verbose was called
    ),
    argument(
        "--passes",
        dest="passes",
        type=_passes,
        default=None,
        metavar="N",
        help=SUPPRESS,  # deprecated: #[passes=N] on the loop's line
    ),
    argument(
        "--strict",
        default=None,
        action="store_true",
        help=(
            "Stop this cell at the first undefined name, as Python does, whatever the display.strict "
            "setting says"
        ),
    ),
    argument(
        "--no-strict",
        dest="strict",
        default=None,
        action="store_false",
        help=(
            "Take an undefined name in this cell as an unknown, whatever the display.strict setting says: "
            "lines that use it are shown with it highlighted, and the cell ends with a list of its unknowns"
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
        "--fit",
        dest="fit",
        default=None,
        action="store_true",
        help=(
            "Fit this cell's unknowns to the equations that hold a list of measured values, whatever the "
            "solver.fit setting says, as #[fit] on each of those lines does; the others hold exactly"
        ),
    ),
    argument(
        "--no-fit",
        dest="fit",
        default=None,
        action="store_false",
        help="Fit this cell's unknowns only to the lines marked #[fit], whatever the solver.fit setting says",
    ),
    argument(
        "--uncertainty",
        dest="uncertainty",
        default=None,
        nargs="?",
        const="on",
        type=_uncertainty,
        metavar="WORDS",
        help=(
            "Calculate this cell's uncertainties, whatever the uncertainty.track setting says; or, with "
            "WORDS separated by commas, any of: where they're shown, whatever the display.uncertainty setting "
            "says, hide or some of terms (the values substituted), result and details (how the result's is "
            "calculated); how they're written, whatever the display.uncertainty_form setting says, absolute or "
            "relative; and whether they're calculated, on (all of them), quick (all but the slow ones, such as "
            "a differential equation's, whatever the uncertainty.slow setting says) or off; or how, whatever the "
            "uncertainty.monte_carlo setting says, monte-carlo or first-order. "
            "e.g. '--uncertainty result,details'"
        ),
    ),
    argument(
        "--no-uncertainty",
        dest="uncertainty",
        default=None,
        action="store_const",
        const="off",
        help="Don't calculate uncertainties in this cell, whatever the uncertainty.track setting says: what "
             "it calculates is exact",
    ),
    argument(
        "--correlations",
        dest="correlations",
        default=None,
        choices=("separate", "combined", "off"),
        help="What a correlation's own uncertainty adds in this cell, whatever the uncertainty.correlations "
             "setting says: a second ±, a share of the one ±, or nothing",
    ),
    argument(
        "--check-uncertainty",
        dest="check_uncertainty",
        default=None,
        choices=("warn", "off"),
        help="What's done where an uncertainty this cell shows is a poor estimate, whatever the uncertainty.check "
             "setting says: warn, or nothing",
    ),
    argument(
        "--digit-style",
        dest="digit_style",
        default=None,
        type=_digit_style,
        metavar="STYLE",
        help="How this cell's uncertain digits and ± are styled, whatever the display.digit_style setting "
             "says: matched, correlation, plus-minus, fade, underline or plain, and up to two colors after "
             "commas, the inputs' then a correlation's, e.g. '--digit-style matched,gray,orange'",
    ),
    argument(
        "--show",
        dest="show",
        default=None,
        metavar="LETTERS",
        help=(
            "The stages this cell's calculations show, whatever the display.show setting says: "
            "any of s (symbolic), n (numbers substituted), r (result). A capital S shows the "
            "symbolic steps of a differential equation's solution or an integral, and a capital N "
            "unit conversions as factors. A u after n or r shows that stage's values with their "
            "uncertainty, and U how the result's uncertainty is calculated from its inputs', "
            "e.g. '--show SNruU'. A line's #[show=...] still says otherwise for that line"
        ),
    ),
    argument(
        "--symbolic",
        dest="symbolic_stage",
        default=None,
        choices=("hide", "line", "steps"),
        help="What this cell shows of the symbolic stage, whatever the display.symbolic setting says, in "
             "place of the letters' s: nothing, the line as written, or the steps of a differential equation's "
             "solution or an integral",
    ),
    argument(
        "--numeric",
        dest="numeric_stage",
        default=None,
        choices=("hide", "values", "factors"),
        help="What this cell shows of the numbers substituted, whatever the display.numeric setting says, "
             "in place of the letters' n: nothing, the values, or the values with unit conversions as factors",
    ),
    argument(
        "--result",
        dest="result_stage",
        default=None,
        choices=("hide", "show"),
        help="Whether this cell shows results, whatever the display.result setting says, in place of the "
             "letters' r",
    ),
    argument(
        "--rubric",
        dest="rubric",
        default=None,
        metavar="LETTERS",
        help=(
            "How this cell's rubric-marked calculations (#[3] ...) appear in the "
            "rubric, whatever the display.rubric setting says: any of s (symbolic), n (numbers "
            "substituted), r (result), e.g. '--rubric sr'"
        ),
    ),
    argument(
        "--traceback",
        default=None,
        action="store_true",
        help=(
            "Show an error in this cell with its full traceback, whatever the display.traceback setting "
            "says: every call it came through, in kiloJoule and the libraries it uses too"
        ),
    ),
    argument(
        "--no-traceback",
        dest="traceback",
        default=None,
        action="store_false",
        help=(
            "Show an error in this cell with only the notebook's own lines, whatever the display.traceback "
            "setting says: the one that raised it, and those of the notebook's own functions"
        ),
    ),
    argument(
        "--unit-vectors",
        dest="unit_vectors",
        default=None,
        action="store_true",
        help=(
            "Write the value of this cell's vectors of two or three elements with unit vectors, (3 i + 4 j) kN, "
            "whatever the display.vector_values setting says"
        ),
    ),
    argument(
        "--no-unit-vectors",
        dest="unit_vectors",
        default=None,
        action="store_false",
        help=(
            "Write the value of this cell's vectors as columns, whatever the display.vector_values setting says"
        ),
    ),
    argument(
        "--incompressible",
        default=None,
        action="store_true",
        help=(
            "Take the liquid in this cell's pumps (kj.devices) as incompressible, whatever the "
            "devices.incompressible setting says: the isentropic work is its specific volume times the pressure rise"
        ),
    ),
    argument(
        "--no-incompressible",
        dest="incompressible",
        default=None,
        action="store_false",
        help=(
            "Look up the isentropic outlet of this cell's pumps (kj.devices) from the liquid's properties, "
            "whatever the devices.incompressible setting says"
        ),
    ),
]


_MIGRATE = "`kilojoule migrate --write notebook.ipynb` rewrites a notebook's cells."


def _deprecated_flags(args, name=_magic.NAME):
    """What to say about the deprecated flags in the parsed `args` of the
    cell magic `name`: a message for each one given

    ``--comments`` showed the cell's comments as text, which a string in
    the cell does without a flag. ``--passes`` set the number of passes
    shown for every loop in the cell: a loop written in the cell says for
    itself how many of its passes are shown.
    """
    messages = []
    removed = "deprecated and will be removed in kiloJoule 1.0"
    if args.comments:
        messages.append(
            f"%%{name} --comments (-c) is {removed}: write the text as a string in the cell instead, "
            '"..." on a line of its own, or a triple-quoted string for several lines. '
            "A string is shown as Markdown, as the comments were. " + _MIGRATE
        )
    elif args.comments is not None:
        messages.append(
            f"%%{name} --no-comments (-C) is {removed}: take it out. Comments aren't shown "
            "without it either, and text the cell is to show is written as a string."
        )
    if args.passes is not None:
        messages.append(
            f"%%{name} --passes is {removed}. A `for` or `while` loop written in the cell is "
            "shown as each of its equations once, then a line for each pass, and says for itself "
            f"how many passes to show: write #[passes={args.passes}] at the end of the loop's "
            "`for` or `while` line. " + _MIGRATE
        )
    return messages


def _warn_deprecated_flags(args, name=_magic.NAME):
    """Warn about each deprecated flag in `args`
    (:func:`_deprecated_flags`), which still does what it did"""
    for message in _deprecated_flags(args, name):
        warnings.warn_explicit(
            message,
            KilojouleDeprecationWarning,
            # the cell's first line, where the flag is; a magic has no frame in the notebook to point at
            filename=f"%%{name}", lineno=1, module="__main__",
        )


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
    ``showcalc``, their name until 0.7.0, which is deprecated

    Registered when kiloJoule is imported in an IPython or Jupyter kernel
    (see the bottom of this module).
    """

    #: whether ``showcalc`` has warned in this session, which it does once
    _warned_of_old_name = False

    @_flags(_magic.NAME)
    @needs_local_scope
    @line_cell_magic
    def kilojoule(self, line: str | None = None, cell: str | None = None,
                  local_ns: dict[str, Any] | None = None) -> None:
        """``%%kilojoule`` (or ``%%kj``): show the cell's calculations, each
        as its equation, then with its numbers, then its result

        As a line magic (``%kilojoule <code>``), it shows `<code>`. As a
        cell magic (``%%kilojoule [flags]``), `line` holds the flags
        (``%%kilojoule?`` lists them), and the cell's code is shown
        accordingly. Each flag has a setting that says the same for every
        cell (``--strict`` and ``display.strict``), and wins over it. A
        string in the cell is shown as Markdown text; comments aren't
        shown.

        A marker comment changes how one line of the cell is shown:
        ``#[hide]`` runs it without showing it, ``#[box]`` boxes the
        result, and ``#[show=sr]`` picks the stages shown (s symbolic, n
        numbers substituted, r result), whatever ``-p``/``-P`` says. A
        keyword changes one stage alone: ``#[uncertainty=result]``. They
        go at the end of the line or on the line above, and combine with a
        rubric marker: ``#[3 show=r box] Compressor power``. On a ``for``
        or ``while`` line, ``#[passes=8]`` or ``#[passes=all]`` sets how
        many passes of the loop are shown.

        ``-c``/``--comments`` (comments shown as text), ``-C`` and
        ``--passes N`` (the number of passes for every loop in the cell)
        are deprecated and removed in kiloJoule 1.0. They still work, with
        a warning that says what to write instead.

        :param line: for a line magic, the code to show; for a cell
            magic, the flags (Default value = None)
        :param cell: the cell's code; `None` for a line magic (Default value = None)
        :param local_ns: the calling cell's local namespace, from `@needs_local_scope` (Default value = None)
        """
        self._run(_magic.NAME, line, cell, local_ns)

    @_flags(_magic.SHORT)
    @needs_local_scope
    @line_cell_magic
    def kj(self, line: str | None = None, cell: str | None = None, local_ns: dict[str, Any] | None = None) -> None:
        """``%%kj``: short for ``%%kilojoule``, as ``kj`` is for the package
        (``import kilojoule as kj``)"""
        self._run(_magic.SHORT, line, cell, local_ns)

    @_flags(_magic.OLD)
    @needs_local_scope
    @line_cell_magic
    def showcalc(self, line: str | None = None, cell: str | None = None,
                 local_ns: dict[str, Any] | None = None) -> None:
        """``%%showcalc``: the old name of ``%%kilojoule``. Deprecated, and
        removed in kiloJoule 1.0: it does what ``%%kilojoule`` does, and
        warns the first time it runs in a session"""
        if not self._warned_of_old_name:
            self._warned_of_old_name = True
            percents = "%" if cell is None else "%%"
            warnings.warn_explicit(
                f"{percents}showcalc is now {percents}kilojoule (or {percents}kj for short): the old name "
                "is deprecated and will be removed in kiloJoule 1.0. "
                "`kilojoule migrate --write notebook.ipynb` renames it in a notebook's cells. "
                "This is said once a session.",
                KilojouleDeprecationWarning,
                # the cell's first line, where the name is; a magic has no frame in the notebook to point at
                filename=f"{percents}showcalc", lineno=1, module="__main__",
            )
        self._run(_magic.OLD, line, cell, local_ns)

    def _run(self, name, line, cell, local_ns):
        """Show a line's or a cell's calculations, for the magic `name`"""
        if cell is None:
            with self._errors(name, line, None, params["display.traceback"]):
                Calculations(execute=True, namespace=local_ns, input_string=line)
        else:
            _refuse_repeat_flags(line, name)
            args = parse_argstring(getattr(self, name), line)
            _warn_deprecated_flags(args, name)
            options = vars(args)
            shown = {stage: options.pop(f"{stage}_stage") for stage in ("symbolic", "numeric", "result")}
            options["shown"] = {stage: word for stage, word in shown.items() if word is not None}
            options["comments"] = bool(args.comments)
            if args.progression and args.show is None and params["display.numeric"] == "hide":
                options["shown"].setdefault("numeric", "factors")
            options["progression"] = args.progression is not False
            full = options.pop("traceback")
            # the flags that change a setting while the cell runs
            incompressible = options.pop("incompressible")
            during = {} if incompressible is None else {"devices.incompressible": incompressible}
            unit_vectors = options.pop("unit_vectors")
            if unit_vectors is not None:
                during["display.vector_values"] = "unit vectors" if unit_vectors else "column"
            with self._errors(name, line, cell, params["display.traceback"] if full is None else full), \
                    params.context(during):
                Calculations(namespace=local_ns, input_string=cell, **options)

    @contextlib.contextmanager
    def _errors(self, name, line, cell, full):
        """An error raised in this block is shown as the notebook's own
        lines (:mod:`kilojoule._errors`), or with `full` as Python's
        traceback, and a warning once, at its line
        (:mod:`kilojoule._warnings`)"""
        try:
            with _warnings.shown_once(self.shell, cell):
                yield
        except (UsageError, SystemExit):
            raise  # IPython writes these in a line
        except BaseException as error:
            shown = _errors.prepare(error, self.shell, name, line, cell, full)
            if shown is not error:
                raise shown from None
            raise


#: the class's name until kiloJoule 0.7.0, which older notebooks import to
#: register the magic themselves; removed in kiloJoule 1.0
ShowCalcMagics = KilojouleMagics

ip = get_ipython()
if ip is not None:
    ip.register_magics(KilojouleMagics)
    _libraries.watch(ip)  # the libraries a notebook's ordinary cells use, for kj.Sources()
