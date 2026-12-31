"""The markers in a notebook's comments: what they can say, and reading them

They're part of how a ``%%kilojoule`` cell is written, so every
calculation reads them (:mod:`kilojoule.display`). So do the tools that
work on a whole notebook: :func:`kilojoule.rubric.export_rubric`,
:mod:`kilojoule.assignments` and :mod:`kilojoule.walkthrough`.

A marker is a bracket at the start of a comment -- ``#[3] label`` in code,
``<!--[3] label-->`` in Markdown. It makes a rubric item, sets how a
``%%kilojoule`` statement is displayed (``#[hide]``, ``#[box]``, ``#[emph]``,
``#[show=sr]``, ``#[note="a footnote"]``, ``#[tex.after="\\quad"]``), or both (``#[3 box]``), or
keeps a cell or statement in the student version (``#[student]``,
``#[student locked]``, :mod:`kilojoule.assignments`), or marks the line
that calculates one of a part's answers (``#[5 find]``, ``#[find]``), or says which step of a
walkthrough a line belongs to (``#[walkthrough=3]``, :mod:`kilojoule.walkthrough`). See ``docs/rubrics.md`` for the
full syntax; this module only knows how to read markers, not what to do
with them.

It also reads ``#=`` lines, the equations a ``%%kilojoule`` cell shows
and never runs (:func:`equation_lines`), because a marker can apply to
one as to a statement.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import io
import re
import tokenize
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import List, NamedTuple, Optional, Tuple

from . import styles
from .styles import COLORS

#: Letters accepted in a marker's (or ``%%kilojoule --rubric``'s) display
#: option, in the order the stages appear in a calculation: s = symbolic,
#: n = numbers substituted, r = result.
DISPLAY_LETTERS = "snr"

#: Notebook-wide default for how marked calculations appear in the rubric,
#: set with :func:`kilojoule.rubric.set_rubric_display`. ``None`` means each
#: cell matches its own display.
default_display = None

#: Rubric data from every ``%%kilojoule`` cell run in this kernel, keyed by
#: :func:`cell_hash` of the cell's source. Lets ``export_rubric()`` run in
#: the notebook use results the saved file doesn't have yet.
SESSION_RUNS = {}


def cell_hash(source: str) -> str:
    """Fingerprint of a ``%%kilojoule`` cell body (without its magic line),
    ignoring trailing whitespace, used to match saved rubric data to the
    cell source it came from"""
    lines = [line.rstrip() for line in str(source).replace("\r\n", "\n").split("\n")]
    return hashlib.sha1("\n".join(lines).strip("\n").encode("utf-8")).hexdigest()

_NUMBER_RE = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)$")
_POINT_WORDS = {"pt", "pts", "point", "points"}
_PART_RE = re.compile(r"^@\(?([A-Za-z0-9]{1,4})\)?$")

#: Display options a marker can set for a ``%%kilojoule`` statement, by
#: themselves (``#[hide]``) or after a rubric item's tokens (``#[3 box]``).
#: None of these words is a pint unit, so a unit comment such as
#: ``# [kPa]`` is never read as one (tests/test_rubric.py checks this).
_FLAGS = ("hide", "box", "emph", "plot", "table", "expand", "fit")
#: Words that keep a cell or statement in the student version
#: (:mod:`kilojoule.assignments`), and lock it there. They aren't display
#: options: ``%%kilojoule`` and the rubric ignore them. Not pint units either.
_KEEP_WORDS = ("student", "locked")
#: The word that marks the line calculating one of a part's answers: the
#: student version gets a scaffold for it (``Wdot_T = ...   # [MW]``) and
#: ``%%kilojoule`` saves its units. Not a display option, and not a pint unit.
_FIND = "find"
#: The word that keeps a rubric item out of automatic scoring: its points
#: are for the method, which a value can't show
_MANUAL = "manual"
# tol=5%: how far a value may be from the solution's and still be correct,
# for one read from a chart
_TOL_RE = re.compile(r"^tol=(?P<share>.*)$", re.I)
# walkthrough=3, walkthrough=3.1, walkthrough=3.b, walkthrough=off: the step of
# the walkthrough what's marked belongs to. Not a display option: %%kilojoule
# and the rubric ignore it.
_WALKTHROUGH_RE = re.compile(r"^walkthrough=(?P<place>.*)$", re.I)
_WALKTHROUGH_PLACE_RE = re.compile(r"^(?:off|\d+(?:\.(?:\d+|[a-z]))?)$")
#: The word that makes text part of what's said with a walkthrough's step,
#: its presenter's notes and captions, and not of what's shown
_SCRIPT = "script"
# vary=20..40, vary=5,10,15, vary=Air,Nitrogen (with step=5 for a range): the
# values a given takes in a problem's versions. Not a
# display option: %%kilojoule and the rubric ignore it.
_VARY_RE = re.compile(r"^vary=(?P<spec>.*)$", re.I)
_STEP_RE = re.compile(r"^step=(?P<step>.*)$", re.I)
# show=sr: the stages a calculation shows, as the rubric's display letters
_SHOW_RE = re.compile(r"^show=(?P<letters>.*)$", re.I)
# passes=8, passes=all: how many passes of a loop are shown
_PASSES_RE = re.compile(r"^passes=(?P<count>.*)$", re.I)
# pages=2: the work pages a part gets on its worksheet
_PAGES_RE = re.compile(r"^pages=(?P<count>.*)$", re.I)
# space=1/2: the share of a page a part gets, beside others
_SPACE_RE = re.compile(r"^space=(?P<share>.*)$", re.I)
# factors=off, factors=on: show unit conversions as factors
_FACTORS_RE = re.compile(r"^factors=(?P<choice>.*)$", re.I)
_FACTOR_CHOICES = {"on": True, "off": False}
# symbolic=steps, numeric=factors, result=hide: what a line shows of one stage, in words
_WORD_RE = re.compile(r"^(?P<stage>symbolic|numeric|result)=(?P<choice>.*)$", re.I)
#: the words for each stage: what the show letters say with no letter, a
#: lowercase one and a capital
SHOW_WORDS = {"symbolic": ("hide", "line", "steps"), "numeric": ("hide", "values", "factors"),
              "result": ("hide", "show")}
# uncertainty=result,details, uncertainty=relative, uncertainty=off: where the line's
# uncertainties are shown, how they're written, and whether they're calculated
_UNCERTAINTY_RE = re.compile(r"^uncertainty=(?P<choices>.*)$", re.I)
#: where: on the values substituted (the letters' ``nu``), on the result
#: (``ru``), and how the result's is calculated (``U``); or nowhere
UNCERTAINTY_PLACES = ("terms", "result", "details")
UNCERTAINTY_FORMS = ("absolute", "relative")
# uncertainty=off, uncertainty=quick, uncertainty=on: whether the line's
# uncertainties are calculated at all; uncertainty=monte-carlo,
# uncertainty=first-order: and how
UNCERTAINTY_LEVELS = ("on", "quick", "off", "monte-carlo", "first-order")
# sigfigs=4, sigfigs=auto: the significant figures of the line's values
_SIGFIGS_RE = re.compile(r"^sigfigs=(?P<count>.*)$", re.I)
# correlations=combined: what a correlation's own uncertainty adds to the line's
_CORRELATIONS_RE = re.compile(r"^correlations=(?P<choice>.*)$", re.I)
CORRELATION_CHOICES = ("separate", "combined", "off")
# check_uncertainty=off: whether the line warns where its uncertainty is a poor estimate
_CHECK_RE = re.compile(r"^check_uncertainty=(?P<choice>.*)$", re.I)
CHECK_CHOICES = ("warn", "off")
# digit_style=matched, digit_style=matched,gray,#CC5F14: how the line's uncertain digits are styled
_DIGIT_STYLE_RE = re.compile(r"^digit_style=(?P<style>.*)$", re.I)
# solve=numeric: how the solver solves the equations solved with the line
#; the same methods as the solver.method setting
_SOLVE_RE = re.compile(r"^solve=(?P<method>.*)$", re.I)
SOLVE_METHODS = ("auto", "symbolic", "numeric")
# eq:first-law: an equation's label, referenced as \eqref{eq:first-law}
_LABEL_START_RE = re.compile(r"^eq:", re.I)
#: what a label can be: ``eq:`` then letters, digits, ``-``, ``.`` and
#: ``:`` (no ``_``, which the PDF export would read as a subscript)
LABEL_RE = re.compile(r"^eq:[A-Za-z0-9][A-Za-z0-9.:-]*$")
# tex.after="\quad\text{(cycle)}": raw LaTeX, in quotes, taken literally
_TEX_START_RE = re.compile(r"^tex\.", re.I)
_TEX_RE = re.compile(r"^tex\.(?P<key>[A-Za-z]+)=$", re.I)
#: the ``tex.`` options: LaTeX added at the start of the equation's first
#: line, at the end of its last, or in place of its symbolic form
TEX_KEYS = ("before", "after", "symbolic")
# note="Losses to the room are neglected.": a footnote to what the line shows, Markdown in quotes
_NOTE_START_RE = re.compile(r"^note=", re.I)
# condition="insulated face": what a differential equation's condition says, in the steps of its solution
_CONDITION_START_RE = re.compile(r"^condition=", re.I)
_QUOTES = "\"'"


def _is_option(token):
    low = token.lower()
    return (
        low in _FLAGS
        or _SHOW_RE.match(low) is not None
        or _PASSES_RE.match(low) is not None
        or _FACTORS_RE.match(low) is not None
        or _UNCERTAINTY_RE.match(low) is not None
        or _WORD_RE.match(low) is not None
        or _SIGFIGS_RE.match(low) is not None
        or _CORRELATIONS_RE.match(low) is not None
        or _CHECK_RE.match(low) is not None
        or _DIGIT_STYLE_RE.match(low) is not None
        or _SOLVE_RE.match(low) is not None
        or _LABEL_START_RE.match(low) is not None
        or _TEX_START_RE.match(low) is not None
        or _NOTE_START_RE.match(low) is not None
        or _CONDITION_START_RE.match(low) is not None
    )


_UNCERTAINTY_WORDS = "|".join(("hide", *UNCERTAINTY_PLACES, *UNCERTAINTY_FORMS, *UNCERTAINTY_LEVELS))
#: ``uncertainty=`` and the words that go with it, separated by commas
_UNCERTAINTY_LIST_RE = re.compile(rf"uncertainty=[^\s,\[\]]*(?:,(?:{_UNCERTAINTY_WORDS})(?=[\s,\]]))*", re.I)
#: ``digit_style=`` and the colors that go with it, separated by commas
_DIGIT_STYLE_LIST_RE = re.compile(
    rf"digit_style=[^\s,\[\]]*(?:,(?:{'|'.join(COLORS)}|#[^\s,\[\]]*)(?=[\s,\]]))*", re.I)


def _ends_token(c):
    """Whether `c` ends a token in a marker's brackets"""
    return c.isspace() or c in ",[]"


class _Malformed(Exception):
    """A marker's brackets that can't be split into tokens: a quoted value
    left open, or text right after one"""

    def __init__(self, tokens, name, message):
        super().__init__(message)
        self.tokens = tokens  # the tokens before it
        self.name = name  # the token it's in, up to its quote
        self.message = message


def _tokens(text):
    """``(tokens, rest)`` for a comment's text that starts with a bracket:
    the tokens inside it, and the text after it; ``None`` if `text`
    doesn't start with ``[`` or has no ``]`` to close it

    Tokens are separated by spaces or commas, except that commas belong to
    a ``vary=`` token (``vary=5,10,15``). A token ending in ``=`` and
    followed by a quote (``tex.after="…"``) has a quoted value, which runs
    to the same quote and is taken literally: spaces, commas, brackets and
    backslashes included; there are no escapes, so a value holding ``"`` is
    written in ``'…'``. Such a token is a pair ``(name, value)``, others
    are strings. Outside quotes a ``[`` means it isn't a marker (as in a
    comment ``# [a [b]]``).

    :raises _Malformed: if a quoted value isn't closed, or text follows
        its closing quote
    """
    start = len(text) - len(text.lstrip())
    if text[start : start + 1] != "[":
        return None
    tokens, i, n = [], start + 1, len(text)
    while i < n:
        c = text[i]
        if c.isspace() or c == ",":
            i += 1
            continue
        if c == "]":
            return tokens, text[i + 1 :]
        if c == "[":
            return None
        j = i
        # vary=5,10,15 keeps its commas: they separate its values; so do uncertainty=result,details
        # and digit_style=matched,gray,orange, up to a word that isn't one of their own (a comma
        # separates options too)
        vary = text[i : i + 5].lower() == "vary="
        listed = _UNCERTAINTY_LIST_RE.match(text, i) or _DIGIT_STYLE_LIST_RE.match(text, i)
        while j < n and not (_ends_token(text[j]) and not (
                text[j] == "," and (vary or (listed is not None and j < listed.end())))):
            if text[j] in _QUOTES and text[i:j].endswith("="):
                break
            j += 1
        name = text[i:j]
        if j < n and text[j] in _QUOTES and name.endswith("="):
            quote = text[j]
            close = text.find(quote, j + 1)
            if close < 0:
                raise _Malformed(tokens, name, f"the value after `{name}` has no closing `{quote}`")
            after = close + 1
            if after < n and not (_ends_token(text[after]) and text[after] != "["):
                raise _Malformed(
                    tokens, name, f"`{text[i:after]}` is followed by `{text[after]}`: end the value with its quote"
                )
            tokens.append((name, text[j + 1 : close]))
            i = after
        else:
            tokens.append(name)
            i = j
    return None


def check_label(label: str) -> str:
    """`label`, if it's an equation label (``eq:first-law``)

    :raises ValueError: if it isn't
    """
    if not isinstance(label, str) or not LABEL_RE.match(label):
        raise ValueError(
            f"{label!r} isn't an equation label: write eq: and then letters, digits, "
            "hyphens, dots or colons, as in eq:first-law"
        )
    return label


def normalize_passes(count: str | int) -> str | int:
    """A number of passes of a loop to show: a positive whole number, or
    ``"all"``

    :raises ValueError: for anything else
    """
    text = str(count).strip().lower()
    if text == "all":
        return "all"
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ValueError(f"{count!r} isn't a number of passes: give a whole number such as 8, or all")


@dataclass
class Marker:
    """One parsed rubric marker

    :ivar kind: ``"points"`` (``[3]``), ``"plain"`` (``[-]``, listed
        without points), ``"append"`` (``[+]``, added to the previous
        item), or ``None`` for a marker of display options only
        (``[hide]``), which makes no rubric item
    :ivar points: point value for ``"points"`` markers, else ``None``
    :ivar display: rubric display letters for this line (e.g. ``"sr"``),
        or ``None`` to use the cell's default
    :ivar part: part label from an ``@c`` option, or ``None``
    :ivar text: text after the bracket (an item label or a note), stripped
    :ivar hide: ``hide``: run the statement without displaying it
    :ivar box: ``box``: box the calculation's result
    :ivar emph: ``emph``: put what ``box`` would box in the ``emphasis``
        style (:mod:`kilojoule.styles`)
    :ivar expand: ``expand``: write out each element of a line in index
        notation, with its sums
    :ivar plot: ``plot``: on an optimizer's call (``maximize(...)``),
        plot the objective against a design variable
        (:mod:`kilojoule._showcalc.optimizer_views`)
    :ivar table: ``table``: on an optimizer's call, list the points it
        evaluated
    :ivar fit: ``fit``: the equation holds as nearly as it can, not
        exactly: the solver fits its unknowns to the equations marked,
        which are more than the unknowns
    :ivar show: ``show=sr``: the stages the calculation shows, as display
        letters, or ``None`` for the cell's
    :ivar words: ``symbolic=steps``, ``numeric=factors``, ``result=hide``,
        ``uncertainty=result,details``: what's shown of one stage, by
        keyword (:func:`with_words`)
    :ivar correlations: ``correlations=combined`` (or ``separate``,
        ``off``): what a correlation's own uncertainty adds to the line's,
        or ``None`` for the cell's
    :ivar check_uncertainty: ``check_uncertainty=off`` (or ``warn``):
        whether the line says that its uncertainty is a poor estimate, or
        ``None`` for the cell's
    :ivar digit_style: ``digit_style=plain``: how the line's uncertain
        digits and ± are styled (:data:`kilojoule.styles.DIGIT_STYLES`), or
        ``None`` for the cell's
    :ivar passes: ``passes=8`` or ``passes=all``: how many passes of a
        loop are shown, or ``None`` for the cell's
    :ivar label: ``eq:first-law``: the equation's label, which numbers
        it, or ``None``
    :ivar factors: ``factors=on`` or ``factors=off``: show unit
        conversions in the substituted form as factors, or ``None`` for
        the notebook's setting (the N of ``display.show``)
    :ivar solve: ``solve=numeric`` (or ``symbolic``, ``auto``): how the
        solver solves the equations solved with this line's, or ``None``
        for the cell's method
    :ivar tex: ``tex.before="…"``, ``tex.after="…"`` and
        ``tex.symbolic="…"``: raw LaTeX by key (:data:`TEX_KEYS`), as
        written
    :ivar note: ``note="…"``: a footnote to what the line shows, as
        Markdown, or ``None``
    :ivar condition: ``condition="…"``: what a condition of a
        differential equation says, for the steps of its solution, or
        ``None``
    :ivar student: ``student``: kept in the student version
        (:mod:`kilojoule.assignments`)
    :ivar locked: ``locked``, with ``student``: kept and read-only there
    :ivar find: ``find``: the statement calculates one of its part's
        answers, which the student version asks for
    :ivar pages: ``pages=2``, on a part heading: the work pages the part
        gets on the worksheet, or ``None`` for one
    :ivar space: ``space=1/2``, on a part heading: the share of a page
        the part gets, beside the parts after it, as a
        :class:`fractions.Fraction`, or ``None``
    :ivar manual: ``manual``, on a rubric item: never scored
        automatically
    :ivar tol: ``tol=5%``, on a rubric item: the share a value may differ
        from the solution's and still be correct (``0.05``), or ``None``
        for the stored significant figures
    :ivar vary: ``vary=20..40``, ``vary=5,10,15`` or ``vary=Air,Nitrogen``,
        on a given's line: the values it takes in the problem's versions, as written, or ``None``
    :ivar step: ``step=5``, with a ``vary=`` range: its step, as written
    :ivar walkthrough: ``walkthrough=3.1``: the walkthrough's step what's
        marked belongs to, ``"3"``, ``"3.1"``, ``"3.b"`` or ``"off"``, or
        ``None`` (:mod:`kilojoule.walkthrough`)
    :ivar script: ``script``: the text marked is said with its
        walkthrough's step, and not shown
    """

    kind: Optional[str]
    points: Optional[float] = None
    display: Optional[str] = None
    part: Optional[str] = None
    text: str = ""
    hide: bool = False
    box: bool = False
    emph: bool = False
    plot: bool = False
    table: bool = False
    expand: bool = False
    fit: bool = False
    show: Optional[str] = None
    details: Optional[str] = None
    words: dict = field(default_factory=dict)
    passes: Optional[int | str] = None
    label: Optional[str] = None
    factors: Optional[bool] = None
    uncertainty: Optional[tuple] = None
    uncertainty_form: Optional[str] = None
    uncertainty_level: Optional[str] = None
    sigfigs: Optional[int | str] = None
    correlations: Optional[str] = None
    check_uncertainty: Optional[str] = None
    digit_style: Optional[str] = None
    solve: Optional[str] = None
    tex: dict = field(default_factory=dict)
    note: Optional[str] = None
    condition: Optional[str] = None
    student: bool = False
    locked: bool = False
    find: bool = False
    pages: Optional[int] = None
    space: Optional[Fraction] = None
    manual: bool = False
    tol: Optional[float] = None
    vary: Optional[str] = None
    step: Optional[str] = None
    walkthrough: Optional[str] = None
    script: bool = False

    @property
    def has_options(self) -> bool:
        """Whether the marker sets any display option"""
        return (
            self.hide or self.box or self.emph or self.plot or self.table or self.expand or self.fit
            or self.show is not None
            or self.passes is not None or self.factors is not None or self.solve is not None
            or bool(self.words) or self.uncertainty_form is not None or self.sigfigs is not None
            or self.uncertainty_level is not None
            or self.correlations is not None or self.check_uncertainty is not None or self.digit_style is not None
            or self.label is not None or bool(self.tex) or self.note is not None
            or self.condition is not None
        )


class Shown(NamedTuple):
    """What a calculation shows: its stages, and how much of each"""

    stages: str
    """the stages, as lowercase letters in stage order (``"snr"``)"""
    details: str
    """what's shown in detail, of ``s`` (the symbolic steps), ``n`` (unit
    conversions as factors) and ``u`` (how the result's uncertainty is
    calculated)"""
    uncertainty: tuple
    """where the ± is: ``"terms"`` (the values substituted) and
    ``"result"``, either, both or neither"""


_SHOW_HELP = ("show letters are s (symbolic), n (numbers substituted) and r (result), e.g. 'sr'; a capital S "
              "shows the symbolic steps and a capital N unit conversions as factors; a u after n or r puts "
              "the uncertainty on that stage's values, and U shows how the result's uncertainty is "
              "calculated, as in 'SNruU'")


def parse_show(letters: str) -> Shown:
    """Read show letters, the stages a calculation shows and what of each

    - ``s``, ``n``, ``r``: the symbolic stage, the numbers substituted,
      the result.
    - A capital shows a stage with what's behind it: ``S`` the symbolic
      steps (a differential equation's solution, an integral's
      antiderivative), ``N`` each unit conversion as a factor.
    - ``u`` after ``n`` or ``r`` shows that stage's values with their
      uncertainty: ``nu`` the values substituted, ``ru`` the result.
    - ``U`` shows how the result's uncertainty is calculated from the
      uncertainties of the values on its line.

    :param letters: the letters, as in ``"SNruU"``
    :returns: the stages, what's in detail and where the ± is
    :raises ValueError: for anything else
    """
    text = str(letters).strip()
    stages, details, marked, previous = set(), set(), set(), None
    for letter in text:
        low = letter.lower()
        if letter == "u":
            if previous not in ("n", "r"):
                raise ValueError(f"show={letters!r}: a u follows the stage whose values it marks, nu or ru; "
                                 + _SHOW_HELP)
            marked.add(previous)
            previous = None
            continue
        if letter == "R":
            raise ValueError(f"show={letters!r}: write ru for the result with its uncertainty, and U for how "
                             "it's calculated; " + _SHOW_HELP)
        if low not in "snru" or (letter == "U" and "u" in details) or (low != "u" and low in stages):
            raise ValueError(f"show={letters!r}: {_SHOW_HELP}")
        if letter == "U":
            details.add("u")
            previous = None
            continue
        stages.add(low)
        if letter.isupper():
            details.add(low)
        previous = low
    if not stages:
        raise ValueError(f"show={letters!r}: {_SHOW_HELP}")
    return Shown("".join(c for c in DISPLAY_LETTERS if c in stages), "".join(c for c in "snu" if c in details),
                 tuple(place for c, place in (("n", "terms"), ("r", "result")) if c in marked))


def with_words(shown: Shown, words: dict) -> Shown:
    """`shown` with what `words` say of a stage in place of what it says

    The words are the letters' longer spelling, one keyword for each thing
    they control: ``symbolic``, ``numeric`` and ``result``
    (:data:`SHOW_WORDS`), and ``uncertainty``, a tuple of
    :data:`UNCERTAINTY_PLACES` (empty for ``hide``). A keyword that isn't
    given leaves its part as it is.

    :returns: what's shown. With every stage hidden, `stages` is empty
    """
    stages, details, uncertainty = set(shown.stages), set(shown.details), shown.uncertainty
    for stage, letter in (("symbolic", "s"), ("numeric", "n"), ("result", "r")):
        choice = words.get(stage)
        if choice is None:
            continue
        stages.discard(letter)
        details.discard(letter)
        if choice != "hide":
            stages.add(letter)
        if choice in ("steps", "factors"):
            details.add(letter)
    places = words.get("uncertainty")
    if places is not None:
        uncertainty = tuple(place for place in ("terms", "result") if place in places)
        details.discard("u")
        if "details" in places:
            details.add("u")
    return Shown("".join(c for c in DISPLAY_LETTERS if c in stages), "".join(c for c in "snu" if c in details),
                 uncertainty)


def show_words(shown: Shown) -> dict:
    """What `shown` is in words: ``{"symbolic": "steps", ...}``, with
    ``uncertainty`` as text (``"result,details"``, ``"hide"``)"""
    words = {}
    for (stage, choices), letter in zip(SHOW_WORDS.items(), DISPLAY_LETTERS):
        words[stage] = "hide" if letter not in shown.stages else choices[2 if letter in shown.details else 1]
    words["uncertainty"] = uncertainty_text((*shown.uncertainty, *(["details"] if "u" in shown.details else [])))
    return words


def uncertainty_text(places: tuple) -> str:
    """Where uncertainties are shown, as ``uncertainty=`` takes it"""
    return ",".join(place for place in UNCERTAINTY_PLACES if place in places) or "hide"


def parse_uncertainty(text: str) -> tuple[tuple | None, str | None, str | None]:
    """Read ``uncertainty=``'s value: words separated by commas

    - where uncertainties are shown: ``terms``, ``result`` and
      ``details``, any of them, or ``hide``;
    - how they're written: ``absolute`` or ``relative``;
    - whether they're calculated: ``on``, ``quick`` or ``off``.

    :returns: ``(places, form, level)``, ``None`` for each it doesn't say
    :raises ValueError: for another word, or two that contradict
    """
    words = [word.strip().lower() for word in str(text).split(",")]
    if not all(words) or not set(words) <= {"hide", *UNCERTAINTY_PLACES, *UNCERTAINTY_FORMS, *UNCERTAINTY_LEVELS}:
        raise ValueError("uncertainty= takes hide, or any of terms, result and details (where it's shown), absolute "
                         "or relative (how it's written), and on, quick, off, monte-carlo or first-order (whether "
                         "it's calculated, and how), as in "
                         "`uncertainty=result,details` or `uncertainty=off`")
    places = tuple(place for place in UNCERTAINTY_PLACES if place in words)
    forms = [word for word in words if word in UNCERTAINTY_FORMS]
    levels = [word for word in words if word in UNCERTAINTY_LEVELS]
    if len(words) != len(set(words)) or len(forms) > 1 or len(levels) > 1 or ("hide" in words and places):
        raise ValueError("uncertainty= has words that repeat or contradict each other: hide goes with none of terms, "
                         "result and details, and only one of absolute and relative, and of on, quick, off, "
                         "monte-carlo and first-order, "
                         "can be given")
    return (places if places or "hide" in words else None, forms[0] if forms else None,
            levels[0] if levels else None)


def canonical_show(letters: str) -> str:
    """Show letters as they're written out, in stage order: ``"ruNS"``
    isn't valid, ``"rSN"`` is ``"SNr"``

    :raises ValueError: if they aren't show letters (:func:`parse_show`)
    """
    return written_show(*parse_show(letters))


def written_show(stages: str, details: str | None = "", uncertainty: tuple | None = ()) -> str:
    """The show letters for what :func:`parse_show` gives: ``("snr", "sn",
    ("result",))`` -> ``"SNru"``"""
    details = details or ""
    text = ""
    for stage in stages:
        text += stage.upper() if stage in details else stage
        if {"n": "terms", "r": "result"}.get(stage) in (uncertainty or ()):
            text += "u"
    return text + ("U" if "u" in details else "")


def display_details(letters: str) -> str:
    """What show letters ask to show in detail (:func:`parse_show`):
    ``"SnrU"`` -> ``"su"``"""
    return parse_show(letters)[1]


def normalize_display(letters: str) -> str:
    """Validate display letters and put them in stage order (``"rs"`` ->
    ``"sr"``)

    :param letters: any combination of ``s``, ``n``, ``r`` (case-insensitive)
    :returns: the letters in ``"snr"`` order
    :raises ValueError: if empty or containing any other character
    """
    low = str(letters).strip().lower()
    if not low or not set(low) <= set(DISPLAY_LETTERS):
        raise ValueError(
            f"rubric display {letters!r} must be a combination of the letters "
            "s (symbolic), n (numbers substituted), and r (result), e.g. 'sr'"
        )
    return "".join(c for c in DISPLAY_LETTERS if c in low)


#: a statement value's marker: ``<!--[given D]-->`` in
#: Markdown, ``%[given D]`` in raw LaTeX
GIVEN_RE = re.compile(r"<!--\s*\[given\s+.+?\]\s*-->|(?<!\\)%[ \t]*\[given\s[^\n]*")


def strip_given(text: str) -> str:
    """`text` without its ``[given …]`` markers; a line left blank by
    removing one is dropped"""
    out = []
    for line in text.split("\n"):
        new = GIVEN_RE.sub("", line)
        if new != line:
            if not new.strip():
                continue
            new = new.rstrip()
        out.append(new)
    return "\n".join(out)


def parse_marker(text: str) -> Marker | None:
    """Parse a comment's text as a marker

    The grammar is deliberately strict so ordinary comments are never
    mistaken for markers -- in particular unit annotations such as
    ``# [kPa]``, ``# [1/s]``, or ``# []`` (dimensionless) are *not* markers.
    A comment whose first token is a marker's but a later one isn't
    (``# [3 bxo]``) isn't one either; :func:`marker_problem` says why.

    :param text: comment text without its ``#`` (or ``<!--``/``-->``)
    :returns: a :class:`Marker`, or ``None`` if `text` isn't a marker
    """
    return _parse(text)[0]


def marker_problem(text: str) -> str | None:
    """Why a comment that starts like a marker isn't one (``# [3 bxo]``:
    ``bxo`` isn't a marker option), or ``None`` if it is one or doesn't
    start like one

    :param text: comment text without its ``#`` (or ``<!--``/``-->``)
    """
    return _parse(text)[1]


def _parse(text):
    """``(marker, problem)`` for a comment's text: the :class:`Marker`, or
    ``None`` and, if the first token was a marker's, why it isn't one"""
    try:
        split = _tokens(text)
    except _Malformed as error:
        first = error.tokens[0] if error.tokens else error.name
        if isinstance(first, tuple):
            first = first[0]
        if _starts_marker(first):
            return None, error.message
        return None, None
    if split is None:
        return None, None
    tokens, after = split
    if not tokens:
        return None, None
    first, rest = tokens[0], tokens[1:]
    if isinstance(first, tuple):
        if not _is_option(first[0]):
            return None, None
        marker, rest = Marker(None), tokens
    elif first == "-":
        marker = Marker("plain")
    elif first == "+":
        marker = Marker("append")
    elif _NUMBER_RE.match(first):
        marker = Marker("points", points=float(first))
    elif (_is_option(first) or first.lower() in _KEEP_WORDS or first.lower() == _FIND
          or _PAGES_RE.match(first) is not None or _SPACE_RE.match(first) is not None
          or _VARY_RE.match(first) is not None or _WALKTHROUGH_RE.match(first) is not None
          or first.lower() == _SCRIPT):
        marker, rest = Marker(None), tokens
    else:
        return None, None
    for i, tok in enumerate(rest):
        if isinstance(tok, tuple):
            problem = _quoted_option(marker, *tok)
            if problem:
                return None, problem
            continue
        low = tok.lower()
        if marker.kind == "points" and i == 0 and low in _POINT_WORDS:
            continue  # [3 pts]
        if low in _FLAGS or low in _KEEP_WORDS or low == _FIND:
            if (low in _KEEP_WORDS or low == _FIND) and getattr(marker, low):
                return None, f"`{tok}` appears twice"
            setattr(marker, low, True)
            continue
        if low == _MANUAL and marker.kind is not None:
            if marker.manual:
                return None, f"`{tok}` appears twice"
            marker.manual = True
            continue
        tol = _TOL_RE.match(tok)
        if tol and marker.kind is not None:
            if marker.tol is not None:
                return None, f"`{tok}` repeats `tol=`, which can appear once"
            marker.tol = parse_tol(tol.group("share"))
            if marker.tol is None:
                return None, f"`{tok}` needs a percentage more than 0 and less than 100, as in `tol=5%`"
            continue
        if low == _SCRIPT:
            if marker.script:
                return None, f"`{tok}` appears twice"
            marker.script = True
            continue
        walkthrough = _WALKTHROUGH_RE.match(tok)
        if walkthrough:
            if marker.walkthrough is not None:
                return None, f"`{tok}` repeats `walkthrough=`, which can appear once"
            place = walkthrough.group("place").lower()
            if not _WALKTHROUGH_PLACE_RE.match(place):
                return None, (f"`{tok}` needs a step, as in `walkthrough=3`, `walkthrough=3.1` or `walkthrough=3.b`, "
                              "or `walkthrough=off`")
            marker.walkthrough = place
            continue
        vary = _VARY_RE.match(tok)
        if vary:
            if marker.vary is not None:
                return None, f"`{tok}` repeats `vary=`, which can appear once"
            if not vary.group("spec"):
                return None, f"`{tok}` needs values, as in `vary=20..40 step=5` or `vary=5,10,15`"
            marker.vary = vary.group("spec")
            continue
        step = _STEP_RE.match(tok)
        if step:
            if marker.step is not None:
                return None, f"`{tok}` repeats `step=`, which can appear once"
            marker.step = step.group("step")
            continue
        if _TEX_START_RE.match(tok):
            return None, (
                f"`{tok}` needs its LaTeX in quotes, as in `tex.after=\"\\quad\\text{{(cycle)}}\"`"
            )
        if _NOTE_START_RE.match(tok):
            return None, f"`{tok}` needs its text in quotes, as in `note=\"Losses are neglected.\"`"
        if _CONDITION_START_RE.match(tok):
            return None, f"`{tok}` needs its words in quotes, as in `condition=\"insulated face\"`"
        show = _SHOW_RE.match(tok)
        if show:
            if marker.show is not None:
                return None, f"`{tok}` repeats `show=`, which can appear once"
            try:
                marker.show, marker.details, marker.uncertainty = parse_show(show.group("letters"))
            except ValueError as error:
                return None, f"`{tok}`: {str(error).partition(': ')[2]}"
            continue
        if _LABEL_START_RE.match(tok):
            if marker.label is not None:
                return None, f"`{tok}` is a second label; an equation has one"
            if not LABEL_RE.match(tok):
                return None, (
                    f"`{tok}` isn't an equation label: write eq: and then letters, digits, "
                    "hyphens, dots or colons, as in `eq:first-law`"
                )
            marker.label = tok
            continue
        passes = _PASSES_RE.match(tok)
        if passes:
            if marker.passes is not None:
                return None, f"`{tok}` repeats `passes=`, which can appear once"
            try:
                marker.passes = normalize_passes(passes.group("count"))
            except ValueError:
                return None, f"`{tok}` needs a number of passes, as in `passes=8`, or `passes=all`"
            continue
        pages = _PAGES_RE.match(tok)
        if pages:
            if marker.pages is not None:
                return None, f"`{tok}` repeats `pages=`, which can appear once"
            count = pages.group("count")
            if not count.isdigit() or int(count) < 1:
                return None, f"`{tok}` needs a whole number of pages, as in `pages=2`"
            marker.pages = int(count)
            continue
        space = _SPACE_RE.match(tok)
        if space:
            if marker.space is not None:
                return None, f"`{tok}` repeats `space=`, which can appear once"
            share = parse_space(space.group("share"))
            if share is None:
                return None, f"`{tok}` needs a share of a page less than 1, as in `space=1/2` or `space=1/3`"
            marker.space = share
            continue
        factors = _FACTORS_RE.match(tok)
        if factors:
            if marker.factors is not None:
                return None, f"`{tok}` repeats `factors=`, which can appear once"
            choice = factors.group("choice").lower()
            if choice not in _FACTOR_CHOICES:
                return None, f"`{tok}` needs on or off, as in `factors=off`"
            marker.factors = _FACTOR_CHOICES[choice]
            continue
        word = _WORD_RE.match(tok)
        if word:
            stage, choice = word.group("stage").lower(), word.group("choice").lower()
            if stage in marker.words:
                return None, f"`{tok}` repeats `{stage}=`, which can appear once"
            if choice not in SHOW_WORDS[stage]:
                *most, last = SHOW_WORDS[stage]
                return None, f"`{tok}` needs {', '.join(most)} or {last}, as in `{stage}={last}`"
            marker.words[stage] = choice
            continue
        uncertainty = _UNCERTAINTY_RE.match(tok)
        if uncertainty:
            try:
                places, form, level = parse_uncertainty(uncertainty.group("choices"))
            except ValueError as error:
                return None, f"`{tok}`: {error}"
            if places is not None:
                if "uncertainty" in marker.words:
                    return None, (f"`{tok}` repeats `uncertainty={uncertainty_text(marker.words['uncertainty'])}`: "
                                  "join the words with commas, as in `uncertainty=result,details`")
                marker.words["uncertainty"] = places
            for name, value in (("uncertainty_form", form), ("uncertainty_level", level)):
                if value is not None:
                    if getattr(marker, name) is not None:
                        return None, f"`{tok}` repeats `uncertainty={getattr(marker, name)}`"
                    setattr(marker, name, value)
            continue
        sigfigs = _SIGFIGS_RE.match(tok)
        if sigfigs:
            if marker.sigfigs is not None:
                return None, f"`{tok}` repeats `sigfigs=`, which can appear once"
            count = sigfigs.group("count").lower()
            if count == "auto":
                marker.sigfigs = "auto"
            elif count.isdigit() and 1 <= int(count) <= 15:
                marker.sigfigs = int(count)
            else:
                return None, f"`{tok}` needs a number from 1 to 15 or auto, as in `sigfigs=4`"
            continue
        correlations = _CORRELATIONS_RE.match(tok)
        if correlations:
            if marker.correlations is not None:
                return None, f"`{tok}` repeats `correlations=`, which can appear once"
            choice = correlations.group("choice").lower()
            if choice not in CORRELATION_CHOICES:
                return None, f"`{tok}` needs separate, combined or off, as in `correlations=combined`"
            marker.correlations = choice
            continue
        check = _CHECK_RE.match(tok)
        if check:
            if marker.check_uncertainty is not None:
                return None, f"`{tok}` repeats `check_uncertainty=`, which can appear once"
            choice = check.group("choice").lower()
            if choice not in CHECK_CHOICES:
                return None, f"`{tok}` needs warn or off, as in `check_uncertainty=off`"
            marker.check_uncertainty = choice
            continue
        digit_style = _DIGIT_STYLE_RE.match(tok)
        if digit_style:
            if marker.digit_style is not None:
                return None, f"`{tok}` repeats `digit_style=`, which can appear once"
            try:
                marker.digit_style = styles.digit_style(digit_style.group("style"))
            except ValueError as error:
                return None, f"`{tok}`: {error}"
            continue
        solve = _SOLVE_RE.match(tok)
        if solve:
            if marker.solve is not None:
                return None, f"`{tok}` repeats `solve=`, which can appear once"
            method = solve.group("method").lower()
            if method not in SOLVE_METHODS:
                return None, f"`{tok}` needs auto, symbolic or numeric, as in `solve=numeric`"
            marker.solve = method
            continue
        if marker.kind is not None:
            if marker.display is None and set(low) <= set(DISPLAY_LETTERS):
                marker.display = normalize_display(low)
                continue
            part = _PART_RE.match(tok)
            if part and marker.part is None:
                marker.part = part.group(1)
                continue
        elif _NUMBER_RE.match(low) or set(low) <= set(DISPLAY_LETTERS) or _PART_RE.match(tok):
            return None, (
                f"`{tok}` is a rubric item's option, so the marker starts with the "
                "item's points, `-` or `+`, as in `[3 box]`"
            )
        return None, f"`{tok}` isn't a marker option"
    if marker.pages is not None and marker.space is not None:
        return None, "`pages=` and `space=` can't go together: a part gets pages, or a share of one"
    if marker.locked and not marker.student:
        return None, "`locked` goes with `student`, as in `[student locked]`"
    if marker.step is not None and (marker.vary is None or ".." not in marker.vary):
        return None, "`step=` goes with a `vary=` range, as in `vary=20..40 step=5`"
    marker.text = after.strip()
    return marker, None


def _starts_marker(token):
    """Whether a marker's first token makes the comment a marker (or a
    malformed one)"""
    return (
        token in ("-", "+") or _NUMBER_RE.match(token) is not None or _is_option(token)
        or token.lower() in _KEEP_WORDS or token.lower() == _FIND
        or _PAGES_RE.match(token) is not None or _SPACE_RE.match(token) is not None
        or _VARY_RE.match(token) is not None or _WALKTHROUGH_RE.match(token) is not None
        or token.lower() == _SCRIPT
    )


def parse_tol(text: str) -> Optional[float]:
    """``tol=``'s percentage (``5%``) as a share (``0.05``), or ``None``
    if it isn't a percentage between 0 and 100"""
    text = text.strip()
    if not text.endswith("%"):
        return None
    try:
        share = float(text[:-1]) / 100
    except ValueError:
        return None
    return share if 0 < share < 1 else None


def parse_space(text: str) -> Optional[Fraction]:
    """``space=``'s share of a page (``1/2``, ``0.5``) as a fraction more
    than 0 and less than 1 (to twelfths at most), or ``None`` if it
    isn't one"""
    try:
        share = Fraction(text.strip())
    except (ValueError, ZeroDivisionError):
        return None
    if not 0 < share < 1:
        return None
    return share.limit_denominator(12)


def _quoted_option(marker, name, value):
    """Set ``tex.key="value"``, ``note="value"`` or ``condition="value"`` on
    `marker`; why it can't be, or ``None``"""
    quote = "'" if '"' in value else '"'
    written = f"{name}{quote}{value}{quote}"
    if name.lower() in ("note=", "condition="):
        option = name.lower()[:-1]
        if getattr(marker, option) is not None:
            return f"`{written}` repeats `{option}=`, which can appear once"
        if not value.strip():
            return f"`{written}` has no text in its quotes"
        setattr(marker, option, value.strip())
        return None
    match = _TEX_RE.match(name)
    if match is None:
        return f"`{written}`: only `note=`, `condition=` and the `tex.` options take a value in quotes"
    key = match.group("key").lower()
    if key not in TEX_KEYS:
        return f"`{written}` isn't a marker option: the `tex.` options are " + ", ".join(
            f"`tex.{k}=`" for k in TEX_KEYS
        )
    if key in marker.tex:
        return f"`{written}` repeats `tex.{key}=`, which can appear once"
    if not value.strip():
        return f"`{written}` has no LaTeX in its quotes"
    marker.tex[key] = value
    return None


def is_marker_comment_line(line: str) -> bool:
    """Whether `line` is a Python comment line holding a rubric marker
    (so ``%%kilojoule --comments`` can leave it out of the text it shows)"""
    s = line.strip()
    return s.startswith("#") and parse_marker(s[1:]) is not None


@dataclass
class CodeMarker:
    """A marker found in a code cell

    :ivar marker: the parsed :class:`Marker`
    :ivar line: 1-based line of the marker's comment
    :ivar stmt: index into the cell's top-level statements of the statement
        the marker applies to, or ``None`` for a standalone marker or one
        on a ``#=`` line
    :ivar trailing: whether the marker ends a line of code or a ``#=``
        line (vs. its own line)
    :ivar equation: the first row of the ``#=`` line the marker applies
        to, or ``None``
    """

    marker: Marker
    line: int
    stmt: Optional[int]
    trailing: bool
    equation: Optional[int] = None


def neutralize_magics(source: str) -> str:
    """Turn IPython magic/shell lines (``%pip ...``, ``!ls``) into comments so
    the rest of a cell can be parsed as Python, keeping line numbers"""
    lines = source.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("%", "!")):
            lines[i] = "#" + line
    return "\n".join(lines)


def find_comments(source: str) -> list[tuple[int, str, bool]]:
    """Every comment in `source` as ``(row, text, own_line)``, found with
    :mod:`tokenize` so a ``#`` inside a string is never mistaken for one"""
    lines = source.split("\n")
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                own_line = lines[row - 1][:col].strip() == ""
                found.append((row, tok.string[1:], own_line))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # unparseable cell: fall back to whole-line comments only
        found = [
            (i + 1, line.strip()[1:], True)
            for i, line in enumerate(lines)
            if line.strip().startswith("#")
        ]
    return found


@dataclass(frozen=True)
class EquationRef:
    """A ``#=`` line as what a marker applies to, by its first row, in
    :func:`scan_options`' result (a statement is its index there)"""

    row: int


@dataclass(frozen=True)
class LoopRef:
    """A ``for`` or ``while`` loop inside a statement's body (a loop in a
    loop, or in an ``if``) as what a marker's display options apply to,
    by its first row, in :func:`scan_options`' result: ``#[passes=3]``
    or ``#[hide]`` on its line applies to that loop. A rubric marker
    there still makes an item of the whole top-level statement."""

    row: int


@dataclass(frozen=True)
class EquationLine:
    """A display-only equation: a ``#=`` comment on a line of its own, at
    the top level of a ``%%kilojoule`` cell or in the body of an ``if``
    or a loop

    :ivar row: its first row
    :ivar last_row: its last row: an equation with a bracket left open
        goes on to the next ``#=`` line
    :ivar sides: the code of each side, in order (``a = b = c`` has
        three), or ``()`` if it doesn't parse
    :ivar marker: the comment that ends it, without its ``#``
        (``[show=sn]``), or ``None``
    :ivar marker_row: the row that comment is on
    :ivar problem: why it isn't an equation, or ``None``
    :ivar placed: whether it's where an equation is shown, so a marker
        above it applies to it, even if it doesn't parse
    :ivar body: whether it's in the body of an ``if`` or a loop (where
        its indentation puts it, as for a statement), shown each time
        Python reaches it
    """

    row: int
    last_row: int
    sides: tuple = ()
    marker: Optional[str] = None
    marker_row: Optional[int] = None
    problem: Optional[str] = None
    placed: bool = True
    body: bool = False

    @property
    def text(self) -> str:
        """The equation as written, without ``#=`` or its marker"""
        return equation_text(self.sides)


#: raw LaTeX in an equation, shown as written: ``$…$`` on
#: one line
ATOM_RE = re.compile(r"\$([^$\n]+)\$")

#: the relations an equation's sides can have between them, and their
#: LaTeX: ``=``, and ``~=`` for ≈
RELATIONS = {"=": "=", "~=": "\\approx"}


class Sides(tuple):
    """An equation's sides, the code of each, with :attr:`relations`: the
    relation between each side and the next, ``=`` or ``~=``"""

    def __new__(cls, sides, relations=None):
        self = super().__new__(cls, sides)
        self.relations = tuple(relations) if relations is not None else ("=",) * max(len(self) - 1, 0)
        if len(self.relations) != max(len(self) - 1, 0):
            raise ValueError("an equation has one relation fewer than it has sides")
        return self


def relations_of(sides: Sides) -> tuple:
    """The relations between `sides` (:class:`Sides`, or any sequence of
    sides, all ``=``)"""
    return getattr(sides, "relations", None) or ("=",) * max(len(sides) - 1, 0)


def equation_text(sides: Sides) -> str:
    """`sides` joined by their relations, as written: ``a = b ~= c``"""
    text = sides[0] if sides else ""
    for relation, side in zip(relations_of(sides), sides[1:]):
        text += f" {relation} {side}"
    return text


def masked_atoms(text: str) -> str:
    """`text` with each ``$…$`` atom replaced by as many underscores, so
    :mod:`tokenize` reads it as a name and the positions stay the same"""
    return ATOM_RE.sub(lambda m: "_" * len(m.group(0)), text)


def atom_name(index: int) -> str:
    """The name a ``$…$`` atom is parsed as"""
    return f"__kj_atom{index}__"


def with_atom_names(text: str) -> tuple:
    """``(code, atoms)``: `text` with each ``$…$`` atom replaced by a name
    (:func:`atom_name`), and the atoms' LaTeX by name"""
    atoms = {}

    def name(match):
        key = atom_name(len(atoms))
        atoms[key] = match.group(1).strip()
        return f" {key} "

    return ATOM_RE.sub(name, text), atoms


def parse_side(side: str) -> ast.expr:
    """A side's expression, ``$…$`` atoms parsed as names
    (:func:`with_atom_names`)

    :raises SyntaxError: if it isn't an expression
    """
    return ast.parse(with_atom_names(side)[0].strip(), mode="eval").body


def _is_equation_comment(text):
    """Whether a comment (without its ``#``) is a ``#=`` line: ``=``, but
    not ``==`` (a ``#=====`` rule)"""
    return text.startswith("=") and not text.startswith("==")


class _Unclosed(Exception):
    """An equation with a bracket left open: it goes on to the next line"""


def split_equation(text: str) -> tuple[Sides, str | None, int | None]:
    """Split an equation's text at its top-level ``=`` and ``~=`` signs

    :mod:`tokenize` finds them, so ``f(x=1)``, ``==`` and ``<=`` are left
    alone, and a ``#`` in a string isn't a comment. ``$…$`` is raw LaTeX: an
    ``=`` or a ``#`` in it is part of it. Each side must be a Python
    expression, an atom counting as a name.

    :param text: the text after ``#=``, possibly over several lines
    :returns: ``(sides, marker, marker_line)``: the code of each side, as
        :class:`Sides` (with the relations between them), the comment that
        ends the text (without its ``#``) or ``None``, and the line of
        `text` it's on (counting from 0)
    :raises SyntaxError: if a side is empty or isn't an expression
    :raises _Unclosed: if a bracket is left open
    """
    lines = text.split("\n")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)

    def position(row, col):
        return offsets[row - 1] + col

    cuts, relations, depth, marker, marker_line, end = [], [], 0, None, None, len(text)
    previous = None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(masked_atoms(text)).readline):
            if tok.type == tokenize.OP:
                if tok.string in "([{":
                    depth += 1
                elif tok.string in ")]}":
                    depth -= 1
                elif tok.string == "=" and depth == 0:
                    if previous is not None and previous.string == "~" and previous.end == tok.start:
                        # `~=`, which Python hasn't got: approximately equal
                        cuts.append((position(*previous.start), position(*tok.end)))
                        relations.append("~=")
                    else:
                        cuts.append((position(*tok.start), position(*tok.end)))
                        relations.append("=")
            elif tok.type == tokenize.COMMENT and marker is None:
                marker, marker_line = tok.string[1:], tok.start[0] - 1
                end = position(*tok.start)
            previous = tok
    except tokenize.TokenError as error:
        if "multi-line" in str(error):
            raise _Unclosed() from None
        raise SyntaxError(str(error)) from None
    except IndentationError as error:
        raise SyntaxError(str(error)) from None
    bounds = [0] + [p for cut in cuts for p in cut] + [end]
    sides = Sides((text[bounds[i] : bounds[i + 1]].strip() for i in range(0, len(bounds), 2)), relations)
    for side in sides:
        if not side:
            raise SyntaxError("a side of the equation is empty")
        parse_side(side)
    return sides, marker, marker_line


def equation_lines(source: str) -> List[EquationLine]:
    """The ``#=`` lines of a code cell, in order

    A ``#=`` comment on a line of its own is an equation: at the top
    level of the cell, or in the body of an ``if``, ``for`` or ``while``
    statement, which its indentation decides as it would for a statement
    there, loops inside loops included. One ending a line of code, in any
    other statement's body (a ``def``, a ``with``), or indented as no statement there
    could be, isn't shown, and is listed with a problem. An equation
    with a bracket left open goes on to the next ``#=`` line.
    """
    return list(_equation_placement(source)[0])


def equation_tree(source: str) -> Optional[ast.Module]:
    """`source` parsed with a ``pass`` statement in place of each ``#=``
    line shown in a body, so the line's place among the body's
    statements is known (:attr:`EquationLine.body`); ``None`` if
    `source` doesn't parse"""
    rows = _equation_placement(source)[1]
    try:
        return ast.parse(_with_placeholders(source, rows))
    except SyntaxError:
        return None


def _indent(line) -> int:
    return len(line) - len(line.lstrip())


def _with_placeholders(source, rows):
    """`source` with each of `rows` (``#=`` lines) a ``pass`` statement at
    the comment's indentation"""
    lines = source.split("\n")
    for row in rows:
        line = lines[row - 1]
        lines[row - 1] = line[: _indent(line)] + "pass"
    return "\n".join(lines)


def _shown_in(chain) -> Optional[str]:
    """Why a ``#=`` line inside the statements `chain` (``(statement,
    field)`` pairs, outermost first) isn't shown, or ``None`` if it is:
    ``%%kilojoule`` shows the bodies of ``if`` statements and loops, loops
    inside loops included (see :func:`kilojoule._showcalc.flow.instrument`)"""
    for statement, field in chain:
        match statement:
            case ast.If() | ast.For() | ast.While():
                continue
            case _:
                kind = type(statement).__name__.lower().removesuffix("def")
                return (
                    f"it's in a `{kind}` statement; an equation is shown at the top level "
                    "or in the body of an `if`, `for` or `while` statement"
                )
    return None


def _chains(tree, rows) -> dict:
    """Row -> the ``(statement, field)`` chain holding the statement that
    starts on it, for each of `rows`"""
    found = {}

    def visit(statements, chain):
        for statement in statements:
            if statement.lineno in rows and isinstance(statement, ast.Pass):
                found[statement.lineno] = chain
            for field in ("body", "orelse", "finalbody"):
                visit(getattr(statement, field, []), chain + [(statement, field)])
            for handler in getattr(statement, "handlers", []):
                visit(handler.body, chain + [(statement, "handlers")])
            for case in getattr(statement, "cases", []):
                visit(case.body, chain + [(statement, "cases")])

    visit(tree.body, [])
    return found


@functools.lru_cache(maxsize=128)
def _equation_placement(source):
    """``(lines, rows)``: every ``#=`` line (:func:`equation_lines`), and
    the rows of those shown in a body, for :func:`equation_tree`"""
    tree, spans = _statement_spans(source)
    comments = {row: (text, own_line) for row, text, own_line in find_comments(source)}
    found, skip = [], set()
    for row in sorted(comments):
        text, own_line = comments[row]
        if row in skip or not _is_equation_comment(text):
            continue
        if not own_line:
            found.append(EquationLine(
                row, row, problem="a `#=` equation is shown only on a line of its own", placed=False,
            ))
            continue
        last, body = row, text[1:]
        while True:
            try:
                sides, marker, marker_line = split_equation(body)
            except _Unclosed:
                following = comments.get(last + 1)
                if following and following[1] and _is_equation_comment(following[0]):
                    last += 1
                    skip.add(last)
                    body += "\n" + following[0][1:]
                    continue
                found.append(EquationLine(row, last, problem="a bracket is left open"))
            except SyntaxError as error:
                found.append(EquationLine(row, last, problem=f"it isn't an equation kiloJoule can read ({error.msg})"))
            else:
                found.append(EquationLine(
                    row, last, sides, marker, None if marker is None else row + marker_line
                ))
            break
    # a line indented, or inside a statement, is in a body if Python would
    # put a statement written there in one
    lines = source.split("\n")
    nested = [
        e.row for e in found
        if e.placed and (_indent(lines[e.row - 1]) or _containing(spans, e.row) is not None)
    ]
    accepted, chains = _place(source, tree, nested)
    placed = []
    for line in found:
        if line.row not in nested:
            placed.append(line)
        elif line.row not in accepted and _containing(spans, line.row) is None:
            # indented after a statement with no body: the top level
            placed.append(line)
        elif line.row not in accepted:
            placed.append(replace(
                line, placed=False,
                problem=line.problem or "a statement can't be written there (check its indentation)",
            ))
        else:
            why = _shown_in(chains[line.row]) if line.row in chains else "it isn't in a statement's body"
            if why is None:
                placed.append(replace(line, body=True))
            else:
                placed.append(replace(line, placed=False, problem=line.problem or why))
    return tuple(placed), tuple(r for r in accepted if r in chains and _shown_in(chains[r]) is None)


def _place(source, tree, rows):
    """``(accepted, chains)``: the `rows` (``#=`` lines) a ``pass``
    statement can stand in for, keeping the cell's top-level statements
    as they are, and where each is (:func:`_chains`)"""
    if tree is None or not rows:
        return [], {}

    def fits(chosen):
        try:
            placed = ast.parse(_with_placeholders(source, chosen))
        except SyntaxError:
            return None
        if len(placed.body) != len(tree.body):
            return None
        return placed

    placed = fits(rows)
    accepted = list(rows)
    if placed is None:
        # one at a time: each line that fits with those before it
        accepted, placed = [], tree
        for row in rows:
            attempt = fits(accepted + [row])
            if attempt is not None:
                accepted.append(row)
                placed = attempt
    return accepted, _chains(placed, set(accepted))


def equation_problems(source: str) -> List[Tuple[int, str]]:
    """``(row, message)`` for each ``#=`` line that isn't shown, and each
    marker ending a ``#=`` line that starts like one but isn't one"""
    problems = []
    for line in equation_lines(source):
        if line.problem:
            problems.append((line.row, f"`#{_first_line(source, line.row)}` isn't shown: {line.problem}"))
        elif line.marker is not None:
            problem = marker_problem(line.marker)
            if problem:
                problems.append(
                    (line.marker_row, f"`#{line.marker.strip()}` is read as an ordinary comment: {problem}")
                )
    return problems


def _first_line(source, row):
    """The comment on `row`, without its ``#``, as written"""
    line = source.split("\n")[row - 1]
    return line[line.index("#") + 1 :].strip()


def _layout(source):
    """``(targets, comments)``: what markers can apply to, as ``(first,
    last, key)`` in row order, where `key` is a statement's index or an
    :class:`EquationRef`; and the comments markers are read from, as
    :func:`find_comments` gives them, with a ``#=`` line's ending marker
    in place of the line, as ending it"""
    tree, spans = _statement_spans(source)
    equations = equation_lines(source)
    targets = [(start, end, i) for i, (start, end) in enumerate(spans)]
    targets += [(e.row, e.last_row, EquationRef(e.row)) for e in equations if e.placed]
    targets += _inner_loops(tree)
    targets.sort(key=lambda t: t[0])
    rows = {r: e for e in equations if e.sides for r in range(e.row, e.last_row + 1)}
    comments = []
    for row, text, own_line in find_comments(source):
        equation = rows.get(row)
        if equation is None:
            comments.append((row, text, own_line))
        elif equation.marker is not None and row == equation.marker_row:
            comments.append((row, equation.marker, False))
    return targets, comments


def _inner_loops(tree) -> list:
    """``(first, last, LoopRef)`` for each ``for`` or ``while`` loop in
    the body of a top-level ``if``, ``for`` or ``while`` statement (at any
    depth, through those statements only), `first` to `last` being the
    rows of its header, up to the ``:``"""
    found = []

    def visit(statements):
        for statement in statements:
            if not isinstance(statement, (ast.If, ast.For, ast.While)):
                continue
            if isinstance(statement, (ast.For, ast.While)) and statement not in tree.body:
                header = statement.iter if isinstance(statement, ast.For) else statement.test
                found.append((statement.lineno, header.end_lineno, LoopRef(statement.lineno)))
            visit(statement.body)
            visit(statement.orelse)

    if tree is not None:
        visit(tree.body)
    return found


def _target_at(targets, row):
    """The key of the innermost target whose rows include `row` (a
    ``#=`` line in a statement's body, not the statement), or ``None``"""
    found = None
    for start, end, key in targets:
        if start <= row <= end:
            found = key
    return found


def _body_equation_below(targets, row, lines):
    """The :class:`EquationRef` of the ``#=`` line in a body directly
    below own-line marker `row`, with only comment lines between, or
    ``None``"""
    for start, _, key in targets:
        if start > row:
            between = range(row + 1, start)
            if isinstance(key, EquationRef) and all(lines[r - 1].strip().startswith("#") for r in between):
                return key
            return None
    return None


def _loop_below(targets, row, lines):
    """The :class:`LoopRef` of the loop in a body whose first line is
    directly below own-line marker `row`, with only comment lines
    between, or ``None``"""
    for start, _, key in targets:
        if start > row:
            between = range(row + 1, start)
            if isinstance(key, LoopRef) and all(lines[r - 1].strip().startswith("#") for r in between):
                return key
            return None
    return None


def _target_below(targets, row, lines, marker_rows=()):
    """The key of the first target below own-line marker `row`, if only
    non-blank lines that aren't in `marker_rows` come between, else
    ``None``"""
    nxt = next(((start, key) for start, _, key in targets if start > row), None)
    if nxt is None:
        return None
    start, key = nxt
    between = range(row + 1, start)
    if all(lines[r - 1].strip() and r not in marker_rows for r in between):
        return key
    return None


def _statement_spans(source):
    """``(tree, spans)``: the parsed module (``None`` if `source` doesn't
    parse) and each top-level statement's ``(first, last)`` line"""
    try:
        tree = ast.parse(source)
        return tree, [(s.lineno, s.end_lineno) for s in tree.body]
    except SyntaxError:
        return None, []


def _containing(spans, row):
    """Index of the statement whose lines include `row`, or ``None``"""
    for i, (start, end) in enumerate(spans):
        if start <= row <= end:
            return i
    return None


def scan_code(source: str) -> Tuple[Optional[ast.Module], List[CodeMarker]]:
    """Find the rubric markers in a code cell and what each applies to

    * A marker ending a line of code applies to that statement, and one
      ending a ``#=`` line to that equation.
    * A marker on its own line applies to the statement or ``#=`` line
      directly below it (plain comment lines in between are fine). It
      stands alone instead if a blank line or another marker line comes
      first, if that statement has its own marker, or if nothing follows
      it.
    * ``[+]`` on its own line never attaches forward: its text is added to
      the previous item.

    A marker of display options only (``#[hide]``) makes no rubric item, so
    it isn't listed and doesn't count as a marker line; see
    :func:`scan_options`.

    :param source: the cell's Python source (without a ``%%`` magic line)
    :returns: ``(tree, markers)`` -- the parsed module (``None`` if the
        source doesn't parse, in which case every marker is standalone) and
        the markers in source order
    """
    tree, spans = _statement_spans(source)
    targets, comments = _layout(source)
    lines = source.split("\n")

    trailing, own = [], []
    for row, text, own_line in comments:
        marker = parse_marker(text)
        if marker is None or marker.kind is None:
            continue
        if own_line:
            own.append((row, marker))
        else:
            key = _target_at(targets, row)
            if isinstance(key, LoopRef):
                # a loop in a body: the item is the whole statement's
                key = _containing(spans, row)
            trailing.append((row, marker, key))

    has_trailing = {key for _, _, key in trailing if key is not None}
    marker_rows = {row for row, _ in own}
    result = [(row, marker, key, True) for row, marker, key in trailing]
    for row, marker in own:
        key = None
        if marker.kind != "append":
            if _target_at(targets, row) is None:
                key = _target_below(targets, row, lines, marker_rows)
            else:
                # inside a statement: a #= line in its body below, or a
                # loop in it, whose item is the whole statement's
                key = _body_equation_below(targets, row, lines)
                if key is None and _loop_below(targets, row, lines) is not None:
                    key = _containing(spans, row)
            if key in has_trailing:
                key = None
        result.append((row, marker, key, False))
    markers = [
        CodeMarker(
            marker, row,
            key if isinstance(key, int) else None,
            is_trailing,
            key.row if isinstance(key, EquationRef) else None,
        )
        for row, marker, key, is_trailing in result
    ]
    markers.sort(key=lambda cm: cm.line)
    return tree, markers


@dataclass
class DisplayOptions:
    """How a ``%%kilojoule`` statement is displayed, from its markers'
    options (``#[hide]``, ``#[box]``, ``#[emph]``, ``#[show=sr]``,
    ``#[passes=8]``, ``#[solve=numeric]``, ``#[fit]``, ``#[eq:first-law]``, ``#[note="…"]``,
    ``#[condition="…"]``, ``#[tex.after="…"]``, and on an optimizer's call ``#[plot]`` and ``#[table]``)"""

    hide: bool = False
    box: bool = False
    emph: bool = False
    plot: bool = False
    table: bool = False
    expand: bool = False
    fit: bool = False
    """the solver fits its unknowns to the statement's equation, with the
    others marked: it holds as nearly as it can"""
    show: Optional[str] = None
    details: Optional[str] = None
    """what of `show` is in detail (its capitals), or None with no
    ``show=``"""
    words: dict = field(default_factory=dict)
    """what the statement's keywords say of a stage, whatever its letters
    or its cell's say (:func:`with_words`): ``{"symbolic": "steps",
    "uncertainty": ("result",)}``"""
    passes: Optional[int | str] = None
    label: Optional[str] = None
    label_row: Optional[int] = None
    """the row of the marker that gave the label"""
    factors: Optional[bool] = None
    """show unit conversions as factors, or None for the notebook's setting"""
    uncertainty: Optional[tuple] = None
    """where `show`'s letters put the ± (:class:`Shown`), or None with no
    ``show=``"""
    uncertainty_form: Optional[str] = None
    """``absolute`` or ``relative``, or None for the notebook's setting"""
    uncertainty_level: Optional[str] = None
    """whether the statement's uncertainties are calculated: ``on``,
    ``quick`` (all but the slow ones) or ``off``, or None for the cell's
    and the notebook's"""
    sigfigs: Optional[int | str] = None
    """the significant figures of the statement's values, a number or
    ``auto``, or None for the notebook's setting"""
    correlations: Optional[str] = None
    check_uncertainty: Optional[str] = None
    """what a correlation's own uncertainty adds to the statement's:
    ``separate``, ``combined`` or ``off``, or None for the cell's"""
    digit_style: Optional[str] = None
    """how the statement's uncertain digits are styled, or None for the
    cell's"""
    solve: Optional[str] = None
    """how the solver solves the equations solved with the statement's,
    or None for the cell's method"""
    tex: dict = field(default_factory=dict)
    """raw LaTeX by key, ``before``, ``after`` and ``symbolic``"""
    note: Optional[str] = None
    """a footnote to what the statement shows (:mod:`kilojoule._showcalc.notes`)"""
    note_row: Optional[int] = None
    """the row of the marker that gave the note"""
    condition: Optional[str] = None
    """what the statement's equation, a condition of a differential
    equation, says, for the steps of its solution"""
    find: bool = False
    """``find``: the statement calculates one of its part's answers"""
    script: bool = False
    """text that is said with a walkthrough's step (``script``): a
    notebook doesn't show it"""
    find_rows: tuple = ()
    """the rows of its ``find`` markers: in a loop's or an ``if``'s body,
    they say which assignment calculates the answer
    (:func:`found_assignments`)"""


_ASSIGNMENTS = (ast.Assign, ast.AugAssign, ast.AnnAssign)


def found_assignments(node: ast.stmt, rows: tuple[int, ...] = ()) -> list:
    """The assignments that calculate the answers of top-level statement
    `node`, marked ``find``: the statement itself, or for a loop or an
    ``if``, the assignment in its body on each of `rows` (its ``find``
    markers' rows), or below a marker on its own line"""
    if isinstance(node, _ASSIGNMENTS):
        return [node]
    inner = []

    def visit(parent):
        for child in ast.iter_child_nodes(parent):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue  # its names aren't the cell's
            if isinstance(child, _ASSIGNMENTS):
                inner.append(child)
            visit(child)

    visit(node)
    found = []
    for row in rows:
        on_row = [a for a in inner if a.lineno <= row <= a.end_lineno]
        below = [a for a in inner if a.lineno > row]
        pick = on_row[:1] or below[:1]
        if pick and pick[0] not in found:
            found.append(pick[0])
    return found


def flat_targets(node: ast.stmt) -> list:
    """The targets an assignment statement stores into, tuples unpacked"""
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    else:
        return []
    flat = []
    while targets:
        target = targets.pop(0)
        if isinstance(target, (ast.Tuple, ast.List)):
            targets[:0] = target.elts
        elif not isinstance(target, ast.Starred):
            flat.append(target)
    return flat


def comment_problems(source: str) -> List[Tuple[int, str]]:
    """``(row, message)`` for each comment in a code cell that starts like
    a marker but isn't one (``#[3 bxo]``), so it would silently be an
    ordinary comment"""
    problems = []
    for row, text, _ in find_comments(source):
        problem = marker_problem(text)
        if problem:
            problems.append((row, f"`#{text.strip()}` is read as an ordinary comment: {problem}"))
    return problems


def scan_options(source: str) -> Tuple[dict, List[Tuple[int, str]]]:
    """The display options each statement or ``#=`` line of a code cell
    gets from its markers

    A marker's options apply to what it is attached to. A rubric marker's
    (``#[3 box]``) follow :func:`scan_code`'s rules; a marker of options
    only applies to the statement or ``#=`` line it ends, or, on its own
    line, to the one below (other comment lines, markers included, may
    come between, but not a blank line). Options from several markers on
    one statement combine.

    A marker on the line of a loop inside a statement's body (or on its
    own line above it) applies to that loop (:class:`LoopRef`), a rubric
    marker's options included.

    :returns: ``(options, problems)`` -- top-level statement index,
        :class:`EquationRef` for a ``#=`` line or :class:`LoopRef` for a
        loop in a body, ->
        :class:`DisplayOptions`, and ``(row, message)`` for options that
        apply to nothing or contradict each other
    """
    targets, comments = _layout(source)
    lines = source.split("\n")
    rubric_target = {
        cm.line: cm.stmt if cm.equation is None else EquationRef(cm.equation)
        for cm in scan_code(source)[1]
    }
    options, problems = {}, []
    for row, text, own_line in comments:
        marker = parse_marker(text)
        if marker is None or not (marker.has_options or marker.find):
            continue
        at = _target_at(targets, row)
        if isinstance(at, LoopRef) and not own_line:
            # a loop in a body: its options are its own
            key = at
        elif own_line and at is not None and _loop_below(targets, row, lines) is not None:
            key = _loop_below(targets, row, lines)
        elif marker.kind is not None:
            key = rubric_target.get(row)
        else:
            key = at
            if own_line:
                below = _body_equation_below(targets, row, lines)
                if below is not None and key is not None:
                    key = below
                elif key is None:
                    key = _target_below(targets, row, lines)
        if key is None:
            what = "its display options apply" if marker.has_options else "`find` applies"
            problems.append((row, f"`#{text.strip()}`: {what} to no statement"))
            continue
        if marker.find and not isinstance(key, int):
            problems.append((row, f"`#{text.strip()}`: `find` marks a top-level statement that calculates an "
                                  "answer, not a `#=` line or a loop in a body"))
            if not marker.has_options:
                continue
        current = options.setdefault(key, DisplayOptions())
        current.find = current.find or (marker.find and isinstance(key, int))
        if marker.find and isinstance(key, int):
            current.find_rows += (row,)
        current.hide = current.hide or marker.hide
        current.box = current.box or marker.box
        current.emph = current.emph or marker.emph
        current.plot = current.plot or marker.plot
        current.table = current.table or marker.table
        current.expand = current.expand or marker.expand
        if marker.fit and not isinstance(key, int):
            problems.append((row, "`fit` marks a statement whose equation the solver uses, not a `#=` line or a "
                                  "loop in a body"))
        else:
            current.fit = current.fit or marker.fit
        if marker.show is not None:
            if current.show is not None and current.show != marker.show:
                problems.append((row, f"`show={written_show(marker.show, marker.details, marker.uncertainty)}` replaces "
                                      f"`show={written_show(current.show, current.details, current.uncertainty)}` "
                                      "from an earlier marker"))
            current.show, current.details, current.uncertainty = marker.show, marker.details, marker.uncertainty
        for name, value in marker.words.items():
            if current.words.get(name, value) != value:
                new, old = ((uncertainty_text(v) if name == "uncertainty" else v)
                            for v in (value, current.words[name]))
                problems.append((row, f"`{name}={new}` replaces `{name}={old}` from an earlier marker"))
            current.words[name] = value
        if marker.passes is not None:
            if current.passes is not None and current.passes != marker.passes:
                problems.append(
                    (row, f"`passes={marker.passes}` replaces `passes={current.passes}` from an earlier marker")
                )
            current.passes = marker.passes
        if marker.factors is not None:
            if current.factors is not None and current.factors != marker.factors:
                old, new = ("on" if v else "off" for v in (current.factors, marker.factors))
                problems.append((row, f"`factors={new}` replaces `factors={old}` from an earlier marker"))
            current.factors = marker.factors
        for name in ("uncertainty_form", "uncertainty_level", "sigfigs", "correlations", "check_uncertainty",
                     "digit_style"):
            new = getattr(marker, name)
            if new is not None:
                old = getattr(current, name)
                if old is not None and old != new:
                    option = "uncertainty" if name.startswith("uncertainty_") else name
                    problems.append((row, f"`{option}={new}` replaces `{option}={old}` from an earlier marker"))
                setattr(current, name, new)
        if marker.solve is not None:
            if not isinstance(key, int):
                problems.append((row, f"`solve={marker.solve}` marks a statement whose equation the solver "
                                      "uses, not a `#=` line or a loop in a body"))
            else:
                if current.solve is not None and current.solve != marker.solve:
                    problems.append((row, f"`solve={marker.solve}` replaces `solve={current.solve}` "
                                          "from an earlier marker"))
                current.solve = marker.solve
        if marker.label is not None:
            if current.label is not None and current.label != marker.label:
                problems.append((row, f"`{marker.label}` replaces `{current.label}` from an earlier marker"))
            current.label, current.label_row = marker.label, row
        if marker.note is not None:
            if current.note is not None and current.note != marker.note:
                problems.append((row, "`note=` replaces the one from an earlier marker"))
            current.note, current.note_row = marker.note, row
        if marker.condition is not None:
            if not isinstance(key, int):
                problems.append((row, "`condition=` marks a statement whose equation is a condition of a "
                                      "differential equation, not a `#=` line or a loop in a body"))
            else:
                if current.condition is not None and current.condition != marker.condition:
                    problems.append((row, "`condition=` replaces the one from an earlier marker"))
                current.condition = marker.condition
        for key_, value in marker.tex.items():
            if current.tex.get(key_, value) != value:
                problems.append((row, f"`tex.{key_}=` replaces the one from an earlier marker"))
            current.tex[key_] = value
    from .walkthrough import _marks as walkthrough

    marks = walkthrough.read_code(source)
    problems += marks.problems
    for text in marks.texts:
        if text.script and text.statement is not None:
            options.setdefault(text.statement, DisplayOptions()).script = True
    seen = {}
    for key, current in sorted(
        ((k, o) for k, o in options.items() if o.label is not None), key=lambda item: item[1].label_row
    ):
        if current.label in seen:
            problems.append((
                current.label_row,
                f"`{current.label}` labels an earlier equation in this cell too, so this one isn't numbered",
            ))
            current.label = None
        else:
            seen[current.label] = current.label_row
    return options, problems
