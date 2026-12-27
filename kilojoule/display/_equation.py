"""An equation or a line of text shown on its own (:class:`Equation`,
:class:`Text`)"""

import sys
from IPython.display import Markdown

from .. import display as _package  # its settings are read where they're used, so a new value takes effect
from .._showcalc import equations as _equations
from .._showcalc import formulas as _formulas
from .._showcalc import labels as _labels
from .._showcalc import text as _text
from ..rubric import _markers as _rubric_markers
from . import IN_COLAB, _in_calculations, enable_mathjax_colab
from ._format import _with_rows

def _tex_arguments(**tex) -> dict:
    """:class:`Equation`'s ``tex_`` arguments that were given, by key

    :raises TypeError: for one that isn't a string
    :raises ValueError: for one that's empty
    """
    given = {}
    for key, value in tex.items():
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(f"tex_{key} takes LaTeX as a string, not {type(value).__name__}")
        if not value.strip():
            raise ValueError(f"tex_{key} is empty")
        given[key] = value
    return given


class Equation:
    """An equation that's shown, from any cell, and not run unless it's
    given to the solver

    A governing equation, a rearrangement or an intermediate form, written
    in Python with any expression on either side of each ``=``, as after
    ``#=`` in a ``%%kilojoule`` cell (roadmap feature 2)::

        Equation("Qdot - Wdot = mdot*(h[2] - h[1] + (Vel[2]**2 - Vel[1]**2)/2)")
        Equation("eta_th = Wdot_net/Qdot_in = 1 - Qdot_out/Qdot_in", show="sn")

    In a plain cell it's shown where it's created, and a cell ending with
    it doesn't show it twice. In a ``%%kilojoule`` cell it's shown in the
    cell's output, in its place, and markers apply to it as to a ``#=``
    line (``#[box]``, ``#[show=sn]``, ``#[3] label``). Outside IPython
    its Markdown is printed.

    The values are read when it's created, from the namespace it's
    created in, and reading them runs nothing that could change anything
    (see :mod:`kilojoule._showcalc.equations`): a name nothing defines is
    a symbol, and a call that might do more than calculate isn't
    evaluated (``??``).

    :param text: the equation, Python on each side of each ``=``; it can
        run over several lines inside brackets
    :param show: ``"s"`` (symbolic), ``"n"`` (known values substituted,
        everything else a symbol, highlighted as an unknown) or ``"sn"``;
        default ``display.equation_show``
    :param box: box the last line
    :param emph: put the last line in the ``emphasis`` style
        (:mod:`kilojoule.styles`), inside the box
    :param hide: don't show it (``display()`` or ``.display()`` still do)
    :param label: its label, ``"eq:first-law"``, which numbers it (see
        :mod:`kilojoule._showcalc.labels`)
    :param tex_before: raw LaTeX at the start of its first line, as
        ``#[tex.before="…"]`` gives
    :param tex_after: raw LaTeX at the end of its last line, outside a
        box, as ``#[tex.after="…"]`` gives
    :param tex_symbolic: raw LaTeX in place of the symbolic form of every
        side after the first, as ``#[tex.symbolic="…"]`` gives
    :param namespace: where to read values (default: where it's created)
    :param solve: keep it for the solver too: ``kj.solve()``, or a later
        ``%%kilojoule`` cell that solves, uses it with the others kept. By
        default it's only shown. (To solve it at once, give it to
        ``kj.solve(...)``.)
    :param note: for a formula, put its name, source and note under it
    :param symbols: for a formula, the notebook's expression for each of
        its symbols, as text (``Re_D="Re_D_air"``, ``h_i="h[1]"``), or a
        value; an option (``process="cooling"``) picks a case
    :raises SyntaxError: if a side isn't a Python expression
    :raises ValueError: if `label` isn't a label, or a ``tex_`` argument
        is empty
    :raises TypeError: if a ``tex_`` argument isn't a string

    `text` can be a formula (:mod:`kilojoule.formulas`) in place of the
    text: ``Equation(formulas.hilpert, Re_D="Re_D_water", show="sn")``
    shows it with the notebook's names, its note under it.
    """

    #: the stages it can show
    LETTERS = "sn"

    #: a line of Markdown under it (a formula's name, source and note)
    note = None

    def __init__(
        self,
        text: str,
        *,
        show=None,
        box=False,
        emph=False,
        hide=False,
        label=None,
        tex_before=None,
        tex_after=None,
        tex_symbolic=None,
        namespace=None,
        solve=False,
        note=True,
        **symbols,
    ):
        formula = text if getattr(text, "_kj_formula", False) else None
        if formula is None and symbols:
            raise TypeError(f"Equation() got an unexpected keyword argument {next(iter(symbols))!r}")
        if formula is None:
            sides = _equations.text_sides(text)
        stages = _equations.letters(show) if show is not None else None
        if label is not None:
            _rubric_markers.check_label(label)
        tex = _tex_arguments(before=tex_before, after=tex_after, symbolic=tex_symbolic)
        if namespace is None:
            frame = sys._getframe(1)
            try:
                namespace = _frame_namespace(frame)
            finally:
                del frame
        if formula is not None:
            text = self._render_formula(formula, symbols, namespace, stages, box, hide, note)
        else:
            self._render(sides, namespace, stages, box, hide)
        self.text = text
        self.emph = bool(emph)
        self.tex = tex
        if label is not None:
            self.label = label
            self.number = _labels.registry(namespace).number(label)
        if solve:
            from .. import _plain

            _plain.keep(self, sys._getframe(1))
        if not hide and not _in_calculations.get():
            self.display()

    def _render_formula(self, formula, symbols, namespace, stages, box, hide, note=True, transform=None, factors=None):
        """Render `formula` with the notebook's expressions or values for
        its `symbols`, its note under it if `note`

        :returns: its text, with those expressions
        """
        from ..formulas._formula import _name_latex

        text, namespace, latex, note_line = formula._equation_source(symbols, namespace, note)
        sides = _equations.text_sides(text)
        with _name_latex(latex):
            self._render(sides, namespace, stages, box, hide, transform, factors)
        self.formula = formula
        self.note = note_line
        return text

    @classmethod
    def _of_formula(cls, formula, symbols, namespace, transform=None, note=True, factors=None):
        """`formula` as an equation, not shown, with the notebook's
        expressions or values for its `symbols` (see :class:`Equation`)"""
        equation = cls.__new__(cls)
        equation.text = equation._render_formula(
            formula, symbols, namespace, None, False, False, note, transform, factors
        )
        return equation

    @classmethod
    def _of_line(cls, sides, namespace, transform=None, factors=None):
        """A ``#=`` line's equation, not shown: a formula for
        ``#= formulas.NAME(...)`` (:func:`~kilojoule._showcalc.formulas.display_form`),
        else its sides (:meth:`_of_sides`); `factors` as for :meth:`_render`"""
        form = _formulas.display_form(sides, namespace)
        if form is None:
            return cls._of_sides(sides, namespace, transform, factors)
        formula, symbols = form
        return cls._of_formula(formula, symbols, namespace, transform, factors=factors)

    @classmethod
    def _of_sides(cls, sides, namespace, transform=None, factors=None):
        """A ``#=`` line's equation, from its sides, not shown

        :param transform: called with each side's expression and the
            evaluator, returns the expression rendered (a loop's index
            values in its subscripts, say)
        """
        equation = cls.__new__(cls)
        equation.text = _rubric_markers.equation_text(sides)
        equation._render(sides, namespace, None, False, False, transform, factors)
        return equation

    def _render(self, sides, namespace, stages, box, hide, transform=None, factors=None):
        """Render `sides`; `factors` shows unit conversions in the
        substituted form as factors (roadmap feature 16), by default as
        ``display.conversion_factors`` says"""
        #: the relation between each side and the next: ``=``, or ``~=``
        #: for ≈ (roadmap D46)
        self.relations = _rubric_markers.relations_of(sides)
        self.sides = tuple(sides)
        factors = _package.conversion_factors if factors is None else factors
        self.symbolic, self.numeric, self.known = _equations.render(self.sides, namespace, transform, factors)
        #: the stages shown, ``s`` and ``n`` letters
        self.stages = _equations.stages_shown(stages)
        self.box = box
        self.emph = False
        self.hide = hide
        #: raw LaTeX by key (``before``, ``after``, ``symbolic``), from
        #: ``tex_`` arguments or ``tex.`` markers
        self.tex = {}
        self.label = None
        self.number = None  # its label's number, shown as \tag{n}
        self._shown_in = None  # the IPython execution count it was shown in

    @staticmethod
    def _stages_for(show):
        """The stages a marker's ``show=`` letters give it"""
        return _equations.stages_shown(show)

    def rows(self, stages=None) -> list:
        """The LaTeX rows for `stages` (default: the ones shown), each with
        ``&=`` after its first side, and its ``tex`` before and after;
        for a rubric item, say"""
        return _equations.decorate(self._plain_rows(stages), self.tex)

    def _symbolic_sides(self):
        """The symbolic form's sides, with ``tex["symbolic"]`` after the
        first if it's given"""
        if self.tex.get("symbolic"):
            return _equations.with_symbolic(self.symbolic, self.tex["symbolic"])
        return self.symbolic

    def _plain_rows(self, stages=None) -> list:
        """:meth:`rows` without ``tex["before"]`` and ``tex["after"]``"""
        return _equations.rows(
            self._symbolic_sides(), self.numeric, self.known, _equations.stages_shown(stages or self.stages),
            getattr(self, "relations", None),
        )

    def markdown(self, show=None, box=None, emph=None) -> str:
        """The Markdown block that shows it: its rows in
        ``display.math_latex_environment``, between ``display.math_delim_*``

        :param show: the stages (default: the ones shown)
        :param box: box the last row (default: as given when created)
        :param emph: put the last row in the ``emphasis`` style (default:
            as given when created)
        """
        stages = _equations.letters(show) if show is not None else None
        return self._block(self._plain_rows(stages), box, emph)

    def _block(self, rows, box, emph):
        """The Markdown block for `rows`, boxed and emphasized as given,
        else as it is, and numbered"""
        return self._tagged(_equations.block(
            rows, box=self.box if box is None else box, tex=self.tex,
            emph=self.emph if emph is None else emph))

    def _tagged(self, markdown):
        """`markdown` with its label's number, if it has a label, and its
        note under it"""
        if self.number is not None:
            markdown = _labels.tag(markdown, self.number, self.label)
        if self.note:
            markdown = f"{markdown}\n\n{self.note}"
        return markdown

    def display(self):
        """Show it, as a cell's output (outside IPython, print it)"""
        shell = _package.get_ipython()
        if shell is None:
            print(self.markdown())
            return
        if IN_COLAB:
            enable_mathjax_colab()
        _package.display(Markdown(self.markdown()))
        self._shown_in = shell.execution_count

    def _ipython_display_(self):
        # display(eq), or a cell ending with it: shown, unless the cell
        # just showed it when creating it
        shell = _package.get_ipython()
        if self._shown_in is None or shell is None or self._shown_in != shell.execution_count:
            self.display()

    def __str__(self):
        return self.markdown()

    def __repr__(self):
        return f"Equation({self.text!r})"


class _CheckedEquation(Equation):
    """A ``%%kilojoule`` statement ``lhs == rhs``: an equation that's
    evaluated, and checked when every value is known (roadmap D2)

    Its stages are a calculation's: ``s`` (symbolic), ``n`` (values
    substituted) and ``r``, the check: each side's value, then ✓, or the
    residual where they don't agree. A stage that repeats the one before
    is left out. With unknowns there's no check.
    """

    LETTERS = "snr"

    def __init__(self, text, symbolic, numeric, check, stages, box=False, emph=False, operators=None, expanded=()):
        self.text = text
        self.expanded = expanded
        """rows with the elements of an equation in index notation written
        out (``#[expand]``)"""
        self.operators = operators or ["="] * (len(symbolic) - 1)
        """the relation between each pair of sides, as LaTeX: ``=``, or a
        limit's ``\\le``"""
        self.sides = ()
        self.symbolic = symbolic
        self.numeric = numeric
        self.check = check
        """the check row, or ``None`` when a value isn't known"""
        self.known = check is not None
        self.stages = self._stages_for(stages)
        self.box = box
        self.emph = emph
        self.hide = False
        self.tex = {}
        self.label = None
        self.number = None
        self._shown_in = None

    @staticmethod
    def _stages_for(show):
        return _rubric_markers.normalize_display(show)

    def _plain_rows(self, stages=None) -> list:
        stages = self._stages_for(stages or self.stages)

        def row(sides):
            text = sides[0]
            for i, (op, side) in enumerate(zip(self.operators, sides[1:])):
                text += f" &{op} {side}" if i == 0 else f" {op} {side}"
            return text

        def squeezed(text):
            return text.replace(" ", "")

        symbolic, numeric = row(self._symbolic_sides()), row(self.numeric)
        forms = ["s"] if "s" in stages else []
        if "n" in stages and squeezed(numeric) != squeezed(symbolic):
            # left out if the check's values read the same
            values = None if self.check is None or "r" not in stages else self.check.split(r" \quad")[0].split(r" \qquad")[0]
            if values is None or squeezed(_equations.as_held(values)) != squeezed(numeric):
                forms.append("n")
        if "r" in stages and self.check is not None:
            forms.append("r")
        texts = {"s": symbolic, "n": numeric, "r": self.check}
        return [texts[f] for f in forms] or [symbolic]

    def markdown(self, show=None, box=None, emph=None) -> str:
        stages = self._stages_for(show) if show is not None else None
        return _with_rows(self._block(self._plain_rows(stages), box, emph), self.expanded)

    def __repr__(self):
        return f"<equation {self.text}>"


class Text:
    """Text with live values, from any cell: a template string
    (``t"…"``) rendered as ``%%kilojoule`` renders one (roadmap feature 7)::

        Text(t"The exit temperature {T[2]=} is below the limit {T_max}.")

    ``{x}`` is the value as a result is shown, ``{x=}`` the symbol and the
    value, and a format spec gives significant figures and a unit
    (``{p:.3 kPa}``); see :mod:`kilojoule._showcalc.text`. In a plain cell
    it's shown where it's created, once even when it ends the cell, as
    :class:`Equation` is; in a ``%%kilojoule`` cell it's part of the
    cell's output. Outside IPython its Markdown is printed. ``str()``
    gives the Markdown.

    :param template: a template string; plain text (a ``str``) is taken
        as Markdown, as it is
    :param hide: don't show it (``display()`` or ``.display()`` still do)
    :param namespace: where ``{x=}`` symbols' names are looked up
        (default: where it's created)
    :raises ValueError: for a format spec kilojoule can't read
    """

    def __init__(self, template, *, hide=False, namespace=None):
        if namespace is None:
            frame = sys._getframe(1)
            try:
                namespace = _frame_namespace(frame)
            finally:
                del frame
        if isinstance(template, str):
            self.markdown = template
        else:
            self.markdown = _text.render(template, namespace)
        self.markdown = _labels.references(self.markdown, _labels.registry(namespace))
        self.hide = hide
        self._shown_in = None
        if not hide and not _in_calculations.get():
            self.display()

    def display(self):
        """Show it, as a cell's output (outside IPython, print it)"""
        shell = _package.get_ipython()
        if shell is None:
            print(self.markdown)
            return
        if IN_COLAB:
            enable_mathjax_colab()
        _package.display(Markdown(self.markdown))
        self._shown_in = shell.execution_count

    def _ipython_display_(self):
        shell = _package.get_ipython()
        if self._shown_in is None or shell is None or self._shown_in != shell.execution_count:
            self.display()

    def __str__(self):
        return "" if self.hide and _in_calculations.get() else self.markdown

    def __repr__(self):
        return f"Text({self.markdown!r})"


def _frame_namespace(frame) -> dict:
    """The namespace a frame reads names from, for :class:`Equation`

    At a cell's top level that's the notebook's globals (the very dict,
    so its unknowns are found); a ``%%kilojoule`` statement's lenient
    local namespace gives the notebook's behind it; in a function, its
    locals in front of its globals (a copy).
    """
    local = frame.f_locals
    if local is frame.f_globals:
        return local
    behind = getattr(local, "kilojoule_namespace", None)
    if behind is not None:
        return behind
    return {**frame.f_globals, **dict(local)}
