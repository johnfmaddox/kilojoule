"""Names, numbers and arrays as LaTeX: a variable's name as its symbol
(:func:`name_to_latex`), a value with its units (:func:`to_latex`,
:func:`numeric_to_string`) and which letters are upright"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import math
import numbers
import re
import numpy as np
from collections.abc import Iterator
from typing import Any, TYPE_CHECKING

from .. import _complex
from .. import display as _package  # its settings are read where they're used, so a new value takes effect
from .._showcalc import indices as _indices
from .._showcalc import nabla as _nabla
from .._showcalc import calculus as _calculus
from .._showcalc import unknowns as _unknowns
from .._showcalc.render import _code_latex
from .._tensors import _fields, _index, _matrix
from .. import nomenclature as _nomenclature
from ..common import get_caller_namespace
from ..organization import Column
from .. import styles as _styles
from .._uncertainty import _core as _uncertainty
from .._uncertainty import _digits
from ..units import ureg, Quantity, display_units, is_offset_temperature
from . import logger

if TYPE_CHECKING:
    import pint
    from .._showcalc.unknowns import Cell, Indexed
    from .._tensors._fields import Cartesian
    from .._tensors._matrix import MixedArray

# ------------------------------------------------------------ name as a symbol
#
# How name_to_latex writes a variable name, between the two rule tables. The
# name is split into parts at its underscores, and each part is looked up on
# its own: `c_p_air` -> `c_{p,air}`, `mdot_in` -> `\dot{m}_{in}`, `Delta_T`
# -> `\Delta{}T`, `T_prime_1` -> `T'_{1}`. sympy's own
# printer isn't used for this: it reads each name as sympy code first, so
# names such as `beta`, `E`, `Q` and `Delta_S` would come out as sympy's
# functions and objects.

_GREEK_LETTERS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "pi rho sigma tau upsilon phi chi psi omega "
    # capitals with their own glyph; Alpha, Beta, Eta, Nu, ... look like
    # Latin letters and stay as written, so Nu (Nusselt) stays Nu
    "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega "
    "varepsilon varkappa varphi varpi varrho varsigma vartheta"
).split()
# Parts written as a LaTeX command: Greek letters and infinity
_SYMBOL_PARTS = {letter: "\\" + letter for letter in _GREEK_LETTERS}
_SYMBOL_PARTS.update(lamda="\\lambda", Lamda="\\Lambda")  # `lambda` is a keyword
_SYMBOL_PARTS.update(inf="\\infty", infty="\\infty", infinity="\\infty")

# A part ending in one of these is the rest of the part with an accent or a
# prime: `mdot` -> `\dot{m}`, `hbar` -> `\overline{h}`. `\overline` spans the
# whole symbol, as in `\overline{Nu}`; `\bar` is sized for one letter.
# Longest first.
_ACCENT_SUFFIXES = {
    "ddot": "\\ddot{%s}",
    "dot": "\\dot{%s}",
    "bar": "\\overline{%s}",
    "prime": "{%s}'",
}

# A whole part that changes the part before it, the base or a subscript:
# `x_bar` -> `\overline{x}`, `T_prime_1` -> `T'_{1}`, `T_1_prime` -> `T_{1'}`
_MODIFIER_PARTS = {
    "ddot": "\\ddot{%s}",
    "dot": "\\dot{%s}",
    "bar": "\\overline{%s}",
    "prime": "%s'",
    "pprime": "%s''",
    "doubleprime": "%s''",
    "ppprime": "%s'''",
    "tripleprime": "%s'''",
}

# A whole part between two others, which it joins in place of a comma:
# `Q_1_to_2` -> `Q_{1\to{}2}`, `T_x_equals_0` -> `T_{x=0}`. The `{}` ends
# the command name, so `\to` can't run into the next letter.
_JOINING_PARTS = {"to": "\\to{}", "equals": "=", "equal": "="}

# Parts that are left out: `theta_dimensionless` -> `\theta`
_DROPPED_PARTS = {"dimensionless"}

# A first part that makes the name a difference, when a part that starts
# with a letter follows: `Delta_T` -> `\Delta{}T`. The `{}` ends the
# command name without adding a space. `Delta__x` is the escape, Δ with a
# subscript: `\Delta_{x}`. Lowercase `delta` is the letter, like any other
# Greek name: `delta_t` -> `\delta_{t}` (a boundary layer's thickness),
# and so is `delta__t`, its escape when it was a prefix too. The
# increment δx is written `delta(x)`.
_DIFFERENCES = {"Delta": "\\Delta{}"}

# Leading parts that stand for another name: `rel_hum_in` -> `\phi_{in}`
_ALIASES = {"rel_hum": "phi"}

# The patterns below are used with fullmatch, so each must match the whole
# text. `[^\W\d_]` is a word character that isn't a digit or `_`: a letter,
# in any alphabet.

# The first part of a name: letters, then digits that become its first
# subscript. Group 1 is the letters, group 2 the digits: CO2 -> `CO_{2}`,
# T1 -> `T_{1}`. H2O doesn't match (a letter after the digits) and stays.
_NAME_WITH_DIGITS_RE = re.compile(r"([^\W\d_]+)(\d+)")
# A number, kept as written (the 1 of T[1]): an optional minus sign,
# digits, an optional decimal part and an optional exponent. 1, -1, 2.5 and
# 1e-3 match; .5 doesn't.
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
# A string literal in single or double quotes, with no quote of the same
# kind inside it (escapes aren't handled): the '2s' of s['2s'].
_QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")


def _symbol_part(text):
    """One part of a name: a Greek letter or infinity as its command, a part
    with an accent suffix as the accented rest, anything else as written"""
    if text in _SYMBOL_PARTS:
        return _SYMBOL_PARTS[text]
    for suffix, accented in _ACCENT_SUFFIXES.items():
        if text.endswith(suffix) and len(text) > len(suffix):
            return accented % _symbol_part(text[: -len(suffix)])
    return text


def _join_parts(parts):
    """Subscript (or superscript) parts, as `(name, latex)` pairs, joined by
    commas, or by an arrow or equals sign where a joining part stands
    between two others"""
    text, glue = "", ""
    for i, (name, latex) in enumerate(parts):
        if name in _JOINING_PARTS and 0 < i < len(parts) - 1:
            glue = _JOINING_PARTS[name]
        else:
            text += glue + latex
            glue = ","
    return text


# stands for a base that the nomenclature gives LaTeX of its own
_OWN_BASE = "\x00"


def _symbol(name, named=True):
    r"""One name as a symbol. `_` starts a subscript part and `__` a
    superscript part; digits ending the first part are its first subscript
    (`CO2` -> `CO_{2}`). Parts are looked up in the tables above. A `molar`
    subscript puts a bar over a plain base, and a base ending in `o` gets a
    degree circle: `ho_f_molar` -> `\overline{h}^{\circ}_{f}`.

    A name that starts with a full name of the nomenclature
    (:mod:`kilojoule.nomenclature`) is written with its short name:
    `specific_enthalpy_in` as `h_in` is, `Delta_temperature` as `Delta_T`.
    Where the nomenclature gives LaTeX of its own, that is the base, and
    the parts after it are its subscripts as usual. A name that starts with
    a full name and is another quantity is written in words:
    `quality_factor`, `temperature_ratio_1`.

    :param named: look the name up in the nomenclature (Default value = True)
    """
    own_base = None
    words = _nomenclature.in_words(name) if named else None
    if words is not None:
        own_base = "\\mathrm{" + words[0].replace(" ", "\\ ") + "}"
        name = _OWN_BASE + words[1]
    found = _nomenclature.match(name) if named and words is None else None
    if found is not None:
        start, short, own_base = found
        if own_base is None:
            return _symbol(short + name[len(start):], named=False)
        name = _OWN_BASE + name[len(start):]
    for alias, replacement in _ALIASES.items():
        if name == alias or name.startswith(alias + "_"):
            name = replacement + name[len(alias):]
    first, _, rest = name.partition("_")
    if first in _DIFFERENCES or first == "delta":
        if rest.startswith("_"):
            # the escape: Delta__x -> Delta_x. delta__L, written when
            # delta_ was a prefix too, still means delta_L
            name = first + rest
        elif first in _DIFFERENCES and rest[:1].isalpha():
            return _DIFFERENCES[first] + _symbol(rest)

    # Split at underscores. The group in the pattern keeps each separator in
    # the result, so the pieces alternate: x__2_a -> ['x', '__', '2', '_', 'a'].
    # `__` is listed first so that a double underscore is one separator, not
    # two.
    pieces = re.split(r"(__|_)", name)
    raw = [(None, pieces[0])] + list(zip(pieces[1::2], pieces[2::2]))
    if m := _NAME_WITH_DIGITS_RE.fullmatch(raw[0][1]):
        raw[0:1] = [(None, m.group(1)), ("_", m.group(2))]
    parts = []  # [separator, name, latex], the base first
    for separator, part in raw:
        if parts and part in _MODIFIER_PARTS:
            parts[-1][2] = _MODIFIER_PARTS[part] % parts[-1][2]
        elif not parts or part not in _DROPPED_PARTS:
            parts.append([separator, part, _symbol_part(part)])
    if own_base is not None:
        parts[0][2] = parts[0][2].replace(_OWN_BASE, "{" + own_base + "}")

    (_, base, symbol), rest = parts[0], parts[1:]
    molar = next((p for p in rest if p[:2] == ["_", "molar"]), None)
    if molar and symbol == base and base.isascii() and base.isalpha():
        rest.remove(molar)
        if len(base) > 1 and base.endswith("o"):
            symbol = f"\\overline{{{base[:-1]}}}^{{\\circ}}"
        else:
            symbol = f"\\overline{{{base}}}"
    supers = [(part, latex) for separator, part, latex in rest if separator == "__"]
    subs = [(part, latex) for separator, part, latex in rest if separator == "_"]
    if supers:
        symbol += "^{%s}" % _join_parts(supers)
    if subs:
        symbol += "_{%s}" % _join_parts(subs)
    return symbol


def symbol_to_latex(name: str) -> str:
    r"""A variable name as a LaTeX symbol: `c_p_air` -> `c_{p,air}`,
    `Delta_T` -> `\Delta{}T`, `T_prime_1` -> `T'_{1}`. This is the step of
    :func:`name_to_latex` between the `set_latex` rule tables, without
    `adjust_italics`.

    :param name: a Python name
    :returns: the LaTeX string
    """
    return _symbol(name)


def set_latex(sub_dict: dict[str, str], pre: bool = False, post: bool = False) -> None:
    """Set the symbol a name is shown as::

        kj.set_latex({"eff": r"\\varepsilon", "COP_HP": r"\\mathrm{COP}_{HP}"})

    Each entry is a name as it's written in the code and the LaTeX to
    show for it, the same as ``kj.setup(names={...})`` takes. With `pre`
    or `post`, each entry is a pattern (a regular expression) and what
    replaces it, for a rule that covers many names.

    ``kj.setup()`` removes what was set here, so call this after it.

    :param sub_dict: what to show, by name; or, with `pre` or `post`, the
        replacement by pattern
    :param pre: apply the patterns to a name before it's turned into a
        symbol
    :param post: apply the patterns to the symbol's LaTeX
    """
    if pre:
        dest_dict = _package.pre_latex_substitutions
    elif post:
        dest_dict = _package.post_latex_substitutions
    else:
        dest_dict = _package.name_latex
    for key, value in sub_dict.items():
        dest_dict[key] = value


# A bare identifier with two or more unbraced subscripts (e.g. `eta_II_DL`),
# which LaTeX rejects outright with "! Double subscript." inside math mode
# (MathJax only shows the error inline in red, so it's easy to miss until
# a PDF export fails). Not preceded by a backslash or word character, so
# macros like `\dot_...` and the middle of longer words are left alone.
# The pattern: a letter and any letters or digits (`eta`), then two or more
# `_part` groups (`_II_DL`), and no word character after it, so the whole
# name is matched. Group 1 is the name.
_MULTI_SUBSCRIPT_NAME_RE = re.compile(r"(?<![\\\w])([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+){2,})(?!\w)")


def escape_multi_subscript_names(text: str) -> str:
    r"""Render every bare multi-subscript identifier in `text` (e.g.
    `eta_II_DL`) as literal code, `\mathtt{eta\_II\_DL}`, so it can't
    trigger LaTeX's "Double subscript" error. Identifiers with at most one
    underscore (e.g. `T_1`) are valid LaTeX and are left unchanged."""
    return _MULTI_SUBSCRIPT_NAME_RE.sub(
        lambda m: r"\mathtt{" + m.group(1).replace("_", r"\_") + "}", text
    )


def to_numeric(code: Any, namespace: dict[str, Any] | None = None, verbose: bool = False, line_indent: str = "",
               to_units: str | pint.Unit | None = None) -> str:
    """Evaluate a code string (or pass through a value) and format the result
    as a numeric string, for the "numeric" stage of a calculation progression

    :param code: source code to `eval`, or an already-evaluated value (e.g. a Quantity)
    :param namespace: namespace to evaluate `code` in (Default value = None, uses the caller's namespace)
    :param verbose: re-raise an evaluation error instead of showing ``??`` (Default value = False)
    :param line_indent: unused (Default value = "")
    :param to_units: convert the evaluated Quantity to these units before formatting (Default value = None)
    :returns: formatted numeric string (via :func:`numeric_to_string`), or the
        original `code` unchanged if evaluation raises `NameError`/`SyntaxError`,
        or `"??"` on any other evaluation error (unless `verbose`, which re-raises).
        In the unchanged-`code` case, multi-subscript names such as an
        undefined `eta_II_DL` are made LaTeX-safe via
        :func:`escape_multi_subscript_names`.
    """
    namespace = get_caller_namespace() if namespace is None else namespace
    if isinstance(code, str):
        try:
            numeric_num = eval(code, namespace)
            if isinstance(numeric_num, Column):
                # a name that's still a whole column (Wdot from the
                # import, not yet a value): shown as an undefined name is
                raise NameError(code)
            if to_units is not None:
                numeric_num = numeric_num.to(to_units)
            numeric = numeric_to_string(numeric_num)
        except (NameError, SyntaxError) as e:
            logger.debug("to_numeric(%r): %s, shown as code", code, type(e).__name__)
            numeric = escape_multi_subscript_names(code)
        except Exception as e:
            logger.debug("to_numeric(%r): %s: %s", code, type(e).__name__, e)
            if verbose:
                raise
            numeric = "??"
    else:
        if to_units is not None:
            code = code.to(to_units)
        numeric = numeric_to_string(code)
    return numeric


_EXPONENT = re.compile(r"(-?[0-9]\.?[0-9]*)e(-?)\+?0*([0-9]+)")


def times_ten(text: str) -> str:
    """``2.2802e+05`` written as pint writes a quantity's number in
    LaTeX: ``2.2802\\times 10^{5}``"""
    return _EXPONENT.sub(r"\1\\times 10^{\2\3}", text)


#: whether the value being written is one substituted into a calculation,
#: which is shown with its uncertainty only where the show letters have ``nu``
_operand = contextvars.ContextVar("kilojoule_operand", default=False)


@contextlib.contextmanager
def as_operand(operand: bool = True) -> Iterator[None]:
    """Write the values inside a ``with`` as ones substituted into a
    calculation (or, with ``False``, as results)"""
    token = _operand.set(operand)
    try:
        yield
    finally:
        _operand.reset(token)


@contextlib.contextmanager
def shown_as(uncertainty: str | None = None, form: str | None = None,
             figures: int | str | None = None) -> Iterator[None]:
    """Write the values inside a ``with`` as a line's show letters and its
    ``#[uncertainty=...]`` and ``#[sigfigs=...]`` markers say, whatever
    the notebook's settings

    :param uncertainty: where the ± is, a tuple of ``"terms"`` (the values
        substituted) and ``"result"``, empty for nowhere; a `form` alone
        shows a result's
    :param form: ``"absolute"`` or ``"relative"``
    :param figures: a number of significant figures, or ``"auto"``
    """
    said = {}
    if uncertainty is not None:
        said["uncertainty"] = uncertainty
    elif form is not None and not uncertainty_shown():
        said["uncertainty"] = ("result",)
    if form is not None:
        said["uncertainty_form"] = form
    if figures is not None:
        said["auto_figures"] = figures == "auto"
        said["significant_figures"] = _package.EXACT_FIGURES if figures == "auto" else figures
    # (only these are put back: a line can change a setting that nothing here says otherwise of)
    saved = {name: getattr(_package, name) for name in said}
    try:
        for name, value in said.items():
            setattr(_package, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(_package, name, value)


def uncertainty_shown() -> tuple:
    """Where values are shown with their uncertainty now, a tuple of
    ``"terms"`` and ``"result"``: by the line or cell being shown, else the
    ``display.show`` setting"""
    return _package.default_uncertainty() if _package.uncertainty is None else _package.uncertainty


def shows_uncertainty() -> bool:
    """Whether a value written now is shown with its uncertainty"""
    return ("terms" if _operand.get() else "result") in uncertainty_shown()


def _uncertain(value, parts, relative=True):
    """A number with an uncertainty, as LaTeX

    :param parts: its uncertainty (:class:`~kilojoule._uncertainty._digits.Parts`):
        a correlation's own is a ± of its own, after that of everything
        else, ``110 ± 3 ± 30`` with ``corr`` under the 30
    :param relative: whether it may be written as a percentage of the
        value
    :returns: ``(number, grouped, after)``: the number, with its ± if
        that's shown in the value's units; whether units after it need it
        in parentheses; and what goes after the units, a ± in percent.
        An interval that isn't even about the value is written by its
        ends, ``0.028 (0.028 to 0.046)``, in the value's units
    """
    whole = isinstance(value, int | np.integer)
    value = float(value)
    shown = shows_uncertainty() and math.isfinite(value)
    digits = _package.uncertainty_digits
    relative = relative and _package.uncertainty_form == "relative" and value != 0
    number = last = None
    if not _package.auto_figures:
        number = (f"{value:.0f}", None) if whole else _digits.figures_of(value, _package.significant_figures)
        if not relative:
            last = 0 if whole else _digits.last_of(value, _package.significant_figures)
    text = _digits.write(value, parts, digits, number, _package.EXACT_FIGURES, shown, last)
    number = "".join(_styles.apply(role, piece) if role else piece for role, piece in
                     zip((None, "correlation_digits", "uncertain_digits"), text.zones))
    power = "" if text.exponent is None else f"\\times 10^{{{text.exponent}}}"
    if not shown:
        return number + power, False, ""
    if text.ends:
        after = _between(text.ends)
        return f"\\left({number}{after}\\right){power}" if power else number + after, False, ""
    after = ""
    for role, size, error, label in (("uncertainty", parts.inputs, text.inputs, ""),
                                     ("correlation_uncertainty", parts.correlation, text.correlation,
                                      _package.correlation_label)):
        if error:
            error = f"{_digits.percent(value, size, digits)}\\,\\%" if relative else error
            if label:
                error = f"{{{error}}}_{{\\mathrm{{{label}}}}}" if relative else f"{error}_{{\\mathrm{{{label}}}}}"
            after += _plus_minus(error, role, after_units=relative)
    if relative or not after:
        return number + power, False, after
    if power:
        return f"\\left({number}{after}\\right){power}", False, ""
    return number + after, True, ""


def _between(ends):
    """`` (low to high)`` in the style of a ±, to follow a number"""
    return "\\ " + _styles.apply("uncertainty", f"({ends[0]}\\ \\mathrm{{to}}\\ {ends[1]})")


def _plus_minus(text, role="uncertainty", after_units=False):
    """`` ± text`` in the style of `role`, to follow a number (or its
    units). A ± that starts a group has no number on its left for TeX to
    space it from, and in a smaller size TeX leaves the spaces around it
    out, so a styled one has its spaces written: an operator's in the
    value's size, and thin ones in a smaller size."""
    style = _styles.style(role)
    if not style:
        return f" \\pm {text}"
    space = "\\," if style.size else "\\:"
    return ("\\ " if after_units else space) + style.apply(f"\\pm{space}{text}")


def _sizes(numeric):
    """The uncertainty of each element of `numeric`, in the units it's shown
    in, as it's written (:class:`~kilojoule._uncertainty._digits.Parts`),
    or ``None`` if it's exact or isn't followed"""
    spread = _uncertainty.spread_of(numeric)
    if spread is None or not (_package.auto_figures or shows_uncertainty()
                              or any(_styles.style(role) for role in ("uncertain_digits", "correlation_digits"))):
        return None
    return _uncertainty.written_parts(spread, np.shape(numeric.magnitude))


def _is_uncertain(parts):
    return parts is not None and (parts.inputs > 0 or parts.correlation > 0 or parts.ends is not None)


def _number_latex(number, size=None, relative=True):
    """One number of an array, as a quantity's number is shown:
    `significant_figures` significant figures, ``\\times 10^{n}`` for a
    power of ten, an integer whole; with an uncertainty `size`,
    rounded where that is, and with the ± where that's shown"""
    if _is_uncertain(size):
        text, _, after = _uncertain(number, size, relative)
        return text + after
    if _complex.is_complex(number):
        return complex_latex(number, grouped=False)
    try:
        text = f"{_digits.half_up(number, _package.significant_figures):.{_package.significant_figures}}"
    except (ValueError, TypeError):
        text = f"{number}"
    return times_ten(text)


def complex_latex(value: complex, grouped: bool = True) -> str:
    """A complex number as LaTeX, each part to `significant_figures`
    significant figures: ``\\left( 3 + 4i \\right)``

    :param grouped: whether a sum of two parts has parentheses around it
    """
    figures = _package.significant_figures
    return _complex.latex(value, lambda part: times_ten(f"{_digits.half_up(part, figures):.{figures}g}"), grouped)


def numeric_to_string(numeric: Any, absolute: bool = False) -> str:
    """Format a value for display: `significant_figures` significant
    figures (5 unless changed), with LaTeX units if it's a Quantity (or
    `str()` as a fallback)

    An absolute temperature that kiloJoule knows is one (from a table or
    a property object) is shown in its display unit, 303.15 K as 30 °C,
    unless `absolute`: a substituted step shows the value it calculates
    with.

    A value with an uncertainty is rounded where that is
    (``display.significant_figures`` is ``"auto"``), and with the
    uncertainty where the show letters say (``ru``, ``nu``): ``(2.50 ± 0.01) m``,
    or ``2.50 m ± 0.4 %`` in the relative form, the ± in the
    ``uncertainty`` style. The digits the uncertainty reaches are in the
    ``uncertain_digits`` style, and those only a correlation's does in the
    ``correlation_digits`` style. ``True``, ``False`` and
    ``None`` are upright, and a string is shown whole. An unknown (see
    :mod:`kilojoule._showcalc.unknowns`) is its symbol, highlighted, or an
    expression of unknowns with its units.

    Numbers are written the same way alone and in an array, with or
    without units: ``2.2802\\times 10^{5}``, never ``2.2802e+05``, and an
    array (numpy's, or a quantity's) as a row or matrix.

    :param numeric: value to format (a Quantity, or anything supporting the `.5` format spec)
    :returns: the formatted string
    """
    if isinstance(numeric, bool) or numeric is None:
        return f" \\mathrm{{{numeric}}} "
    if isinstance(numeric, _calculus.SolvedFunction) or getattr(numeric, "_kj_function_array", False):
        # a function of x (a formula's array of them too): its closed form
        return numeric.describe_latex(_package.significant_figures)
    if _unknowns.is_unknown(numeric):
        return _unknowns.value_latex(numeric, _package.significant_figures)
    if isinstance(numeric, str):
        # `.5` would cut a string to its first 5 characters
        return f" {numeric} "
    if isinstance(numeric, _matrix.MixedArray):
        return array_latex(numeric)
    if isinstance(numeric, _index.Indexed):
        return _indices.value_latex(numeric)
    if isinstance(numeric, _fields.Coordinates):
        return _nabla.value_latex(numeric)
    if _calculus.of_variables(numeric):
        # an expression of the independent variables: (5 x² + 300) K
        return _unknowns.value_latex(numeric, _package.significant_figures)
    if isinstance(numeric, _index.Kronecker | _index.LeviCivita):
        return f"\\text{{{numeric.title}}}"  # delta = kj.kronecker
    if type(numeric) in (tuple, list, dict, set, frozenset):
        # only these exact types: a named tuple or a dict subclass (scipy's
        # results, ...) shows its own text, with its field names
        return _collection_to_string(numeric, absolute)
    if not absolute and (shown := display_units(numeric)):
        numeric = numeric.to(shown)
    magnitude = getattr(numeric, "magnitude", numeric)
    if hasattr(magnitude, "std_dev"):
        # an uncertainties number, alone or as the magnitude of a quantity
        # (pint's Measurement, or a quantity calculated from one)
        try:
            text = f"{magnitude:.2uL}"
            units = f"{numeric.units:~L}" if magnitude is not numeric else ""
        except (ValueError, TypeError):
            return f" {numeric} "
        if not units:
            return f" {text} "
        if not text.startswith("\\left("):
            text = f"\\left({text}\\right)"
        return f"{text}\\ {units}"
    if (isinstance(magnitude, np.ndarray) and np.ndim(magnitude) == 1 and magnitude.dtype.kind in "iufc"
            and (_matrix.layout.get() or _matrix.is_marked(numeric))):
        return array_latex(numeric)
    if isinstance(magnitude, np.ndarray) and np.ndim(magnitude) and magnitude.dtype.kind in "iufc":
        # pint 0.26 formats each element of an array as the format spec
        # itself ((.5 & .5)), so the elements are formatted here, as a
        # scalar's number is
        from pint.delegates.formatter.latex import ndarray_to_latex

        if np.ndim(magnitude) > 2:
            # there's no way to write one on paper: its size
            sizes = " \\times ".join(str(size) for size in magnitude.shape)
            text = f"\\left[ {sizes}\\text{{ array}} \\right]"
        elif (sizes := _sizes(numeric)) is not None:
            # each element rounded by its own uncertainty, in the order pint writes them
            each = iter(sizes.flat)
            relative = not is_offset_temperature(numeric)
            text = ndarray_to_latex(magnitude, lambda number: _number_latex(number, next(each), relative))
        else:
            text = ndarray_to_latex(magnitude, _number_latex)
        units = f"{numeric.units:~L}" if isinstance(numeric, Quantity) else ""
        return f"{text}\\ {units}" if units else text
    if (isinstance(numeric, Quantity) and isinstance(magnitude, (float, int, np.floating, np.integer))
            and (sizes := _sizes(numeric)) is not None and _is_uncertain(sizes[()])):
        text, grouped, after = _uncertain(magnitude, sizes[()], relative=not is_offset_temperature(numeric))
        units = f"{numeric.units:~L}"
        if not units:
            return f"{text}{after}"
        if grouped:
            text = f"\\left({text}\\right)"
        return f"{text}\\ {units}{after}"
    if _complex.is_complex(magnitude) and not np.ndim(magnitude):
        units = f"{numeric.units:~L}" if isinstance(numeric, Quantity) else ""
        text = complex_latex(magnitude)
        return f"{text}\\ {units}" if units else f" {text} "
    if isinstance(magnitude, float) and math.isinf(magnitude):
        units = f"{numeric.units:~L}" if isinstance(numeric, Quantity) else ""
        text = "\\infty" if magnitude > 0 else "-\\infty"
        return f"{text}\\ {units}" if units else f" {text} "
    if isinstance(numeric, Quantity):
        try:
            rounded = copy.copy(numeric)
            rounded._magnitude = _digits.half_up(magnitude, _package.significant_figures)
            numeric = f"{rounded:.{_package.significant_figures}~L}"
        except (ValueError, TypeError):
            # an int: `.5` is for floats; pint warns about a spec without
            # a magnitude format
            try:
                numeric = f"{numeric:d~L}"
            except (ValueError, TypeError):
                numeric = f"{numeric:~L}"
        # pint puts `\ ` (a LaTeX space) between the number and the units.
        # A backslash left at the end, with no units after it, would escape
        # whatever follows in the equation, so remove it and any space
        # after it.
        numeric = re.sub(r"\\\s*$", "", numeric)
    else:
        try:
            rounded = _digits.half_up(numeric, _package.significant_figures)
            numeric = f" {times_ten(f'{rounded:.{_package.significant_figures}}')} "
        except (ValueError, TypeError):
            numeric = f" {numeric} "
    return numeric


#: the most elements of a vector shown as a column; a longer one is shown
#: as a row, transposed
_COLUMN = 10


def array_latex(value: Quantity | Cartesian | MixedArray | np.ndarray, indices: str = "") -> str:
    """A vector or a matrix as LaTeX: a vector as a column (a row on the
    left of a matrix product), with its units after it, or each element
    with its own if they differ. Unknown elements are their symbols.

    :param indices: LaTeX for a subscript, its indices in index notation
    """
    from .._showcalc import unknowns

    if not isinstance(value, _matrix.MixedArray) and (shown := display_units(value)) \
            and not unknowns.is_unknown(value):
        value = value.to(shown)
    array = value if isinstance(value, _matrix.MixedArray) else getattr(value, "magnitude", value)
    texts = {}
    sizes = None if isinstance(value, _matrix.MixedArray) or not isinstance(value, Quantity) else _sizes(value)
    for index, item in _matrix.elements(array):
        if unknowns.is_unknown(item):
            text = unknowns.value_latex(item, _package.significant_figures)
            magnitude = getattr(item, "magnitude", item)  # (a function's value at a point has no free symbol)
            if len(getattr(magnitude, "free_symbols", ())) == 1 and magnitude.is_Symbol:
                text = unknowns.value_latex(magnitude, _package.significant_figures)
        elif hasattr(item, "units"):
            text = numeric_to_string(item).strip()
        elif _calculus.of_variables(item):
            text = unknowns.value_latex(item, _package.significant_figures)
        elif isinstance(item, float | int | complex | np.number):
            text = _number_latex(item, None if sizes is None else sizes[index], not is_offset_temperature(value))
        else:  # a number from sympy, among unknowns
            text = _number_latex(_complex.number(item))
        texts[index] = text
    shape = _matrix.shape(value)
    transposed = ""
    if not indices and _in_unit_vectors(value, shape):
        return _unit_vector_latex(value, array, texts)
    if len(shape) == 1:
        across = _matrix.layout.get() == "row" or shape[0] > _COLUMN
        rows = (" & " if across else "\\\\ \n").join(texts[i] for i in range(shape[0]))
        if across and _matrix.layout.get() != "row":
            transposed = "^{\\mathsf{T}}"
    else:
        rows = "\\\\ \n".join(" & ".join(texts[i, j] for j in range(shape[1])) for i in range(shape[0]))
    text = f"\\begin{{pmatrix}}{rows}\\end{{pmatrix}}{transposed}"
    if indices:  # a list of components: which way it's laid out says nothing
        text = f"\\begin{{pmatrix}}{rows}\\end{{pmatrix}}_{{ {indices} }}"
    units = ""
    if isinstance(value, Quantity):
        shown = display_units(value) if unknowns.is_unknown(value) else None
        units = f"{ureg.Unit(shown) if shown else value.units:~L}"
    return f"{text}\\ {units}" if units else text


#: the unit vectors along x, y and z, in bold
UNIT_VECTORS = ("\\mathbf{i}", "\\mathbf{j}", "\\mathbf{k}")


def _in_unit_vectors(value, shape) -> bool:
    """Whether a vector of this `shape` is written with unit vectors: the
    ``vector_values`` setting says so, it has two or three elements in one
    unit, and the line has no matrix in it"""
    return (_package.vector_values == "unit vectors" and len(shape) == 1 and shape[0] in (2, 3)
            and not isinstance(value, _matrix.MixedArray)
            and _matrix.layout.get() != "row" and not _matrix.with_matrices.get())


def _is_zero(item) -> bool:
    """Whether an element is the number 0, which a sum of components leaves out"""
    number = getattr(item, "magnitude", item)
    if isinstance(number, bool) or getattr(number, "free_symbols", None):
        return False
    try:
        return complex(number) == 0
    except (TypeError, ValueError):
        return False


def unit_vector_sum(terms: list[tuple[str, bool, bool] | None]) -> str:
    """Components written as a sum along i, j and k

    :param terms: for each component, its LaTeX without a sign, whether it
        is negative, and whether it needs parentheses (a sum, or a value
        with its ±); or ``None`` for one that is left out
    :returns: the sum, in parentheses if it has more than one term
    """
    written = []
    for unit, term in zip(UNIT_VECTORS, terms):
        if term is None:
            continue
        text, negative, grouped = term
        if grouped:
            text = f"\\left( {text} \\right)"
        sign = ("-" if negative else "") if not written else (" - " if negative else " + ")
        written.append(f"{sign}{text}\\,{unit}")
    if not written:
        return "0"
    text = "".join(written)
    return f"\\left( {text} \\right)" if len(written) > 1 else text


def _unit_vector_latex(value, array, texts) -> str:
    """A vector of two or three elements as the sum of its components:
    ``(3 i + 4 j) kN``. A component of 0 is left out."""
    terms = []
    for index, item in _matrix.elements(array):
        text = texts[index].strip()
        number = getattr(item, "magnitude", item)
        if _is_zero(item) and "\\pm" not in text:
            terms.append(None)
            continue
        is_sum = bool(getattr(number, "is_Add", False))
        negative = text.startswith("-") and not is_sum
        if negative:
            text = text[1:].lstrip()
        terms.append((text, negative, is_sum or "\\pm" in text))
    text = unit_vector_sum(terms)
    units = ""
    if isinstance(value, Quantity):
        from .._showcalc import unknowns

        shown = display_units(value) if unknowns.is_unknown(value) else None
        units = f"{ureg.Unit(shown) if shown else value.units:~L}"
    return f"{text}\\ {units}" if units else text


def element_subscript(index: tuple[int, ...]) -> str:
    """The indices `index` of an array's element, a tuple, as a
    subscript, counted from `index_start`"""
    return ",".join(str(i + _package.index_start if isinstance(i, numbers.Integral) and i >= 0 else i) for i in index)


def matrix_symbol(latex: str, value: Any) -> str:
    """The symbol `latex` of a vector or matrix `value`, in bold or with
    an arrow if `vectors` says so; any other value's as it is, a list or
    a table of values among them"""
    if _package.vectors == "plain" or _matrix.plain_symbols.get() or not _matrix.is_array(value):
        return latex
    dimensions = len(_matrix.shape(value))
    if not (dimensions == 2 or (dimensions == 1 and (_matrix.is_marked(value) or _matrix.layout.get()))):
        return latex
    base, separator, subscript = latex.partition("_{")
    command = "\\vec" if _package.vectors == "arrow" and dimensions == 1 else "\\boldsymbol"
    return f"{command}{{{base.strip()}}}{separator}{subscript}"


def string_item_latex(text: str) -> str:
    """A string in a list, tuple or set, as it is shown as an index: its
    text, a word upright (``['N2', 'methane']`` reads N2, methane, as
    ``M['N2']`` reads M with subscript N2)"""
    return adjust_italics(to_latex(repr(text), check_italics=False))


def _collection_to_string(collection, absolute=False):
    """A tuple, list, dict or set as LaTeX, each item formatted by
    :func:`numeric_to_string`: a string item as an index's text, a string
    key in quotes, as written"""
    if isinstance(collection, dict):
        items = []
        for key, value in collection.items():
            key = _code_latex(repr(key)) if isinstance(key, str) else numeric_to_string(key).strip()
            items.append(f"{key}: {numeric_to_string(value, absolute).strip()}")
        return "\\left\\{ " + ", ".join(items) + " \\right\\}"
    items = [
        string_item_latex(item) if isinstance(item, str) else numeric_to_string(item, absolute).strip()
        for item in collection
    ]
    if isinstance(collection, tuple):
        # a tuple of one is (a,)
        return "\\left( " + ", ".join(items) + (", " if len(items) == 1 else " ") + "\\right)"
    if isinstance(collection, list):
        return "\\left[ " + ", ".join(items) + " \\right]"
    return "\\left\\{ " + ", ".join(items) + " \\right\\}"


def to_latex(code: str, namespace: dict[str, Any] | None = None, verbose: bool = False,
             check_italics: bool | None = None) -> str:
    """Render a variable name (or arbitrary expression string) as LaTeX

    Resolution order: if `code` evaluates to an object with a `.latex`
    attribute, use that directly; else check `variable_name_latex_subs` for
    an exact match; else dispatch to :func:`index_to_latex`/
    :func:`over_to_latex` for indexed (`x[...]`) or fraction-named
    (`x_over_y`) variables; otherwise apply `pre_latex_substitutions`,
    write the result as a symbol with :func:`symbol_to_latex`, then
    repeatedly apply `post_latex_substitutions` until the string stops
    changing (or `iter_max` iterations are reached). A quoted string (an
    index such as the ``'2s'`` in ``s['2s']``) is shown as its text, and
    anything that is neither a name nor a number as code.

    :param code: variable name or expression to render
    :param namespace: namespace to evaluate `code` in, to check for a `.latex` attribute (Default value = None, uses the caller's namespace)
    :param verbose: unused (Default value = False)
    :param check_italics: run the result through :func:`adjust_italics` to
        set multi-character sequences upright (Default value = None, uses the
        module-level `upright_multichar_names` setting)
    :returns: the LaTeX string
    """
    namespace = get_caller_namespace() if namespace is None else namespace
    try:
        obj = eval(code, namespace)
        if hasattr(obj, "latex"):
            return obj.latex
    except Exception as e:
        logger.debug("to_latex(%r): %s: %s", code, type(e).__name__, e)
    return name_to_latex(code, check_italics=check_italics)


_reported_patterns = set()


def name_to_latex(code: str | Cell | Indexed, check_italics: bool | None = None) -> str:
    """Render a variable name (or expression string) as LaTeX from its text
    alone: the part of :func:`to_latex` after the `.latex` attribute check

    :param code: variable name or expression to render
    :param check_italics: as for :func:`to_latex`
    :returns: the LaTeX string
    """
    iter_max = 5
    if check_italics is None:
        check_italics = _package.upright_multichar_names
    if code in _package.name_latex:
        return _package.name_latex[code]
    if code in _package.variable_name_latex_subs:
        return _package.variable_name_latex_subs[code]
    code = str(code)
    if _QUOTED_RE.fullmatch(code):
        # a quoted index, the '2s' of s['2s']: its text, as %%kilojoule shows it
        return "\\,".join(code[1:-1].split())
    if "[" in code:
        return index_to_latex(code, check_italics=check_italics)
    if "_over_" in code:
        return over_to_latex(code, check_italics=check_italics)
    else:
        written = code
        for k, v in _package.pre_latex_substitutions.items():
            code = re.sub(k, v, code)
        if code.isidentifier():
            code = symbol_to_latex(code)
        elif code == written and code and not _NUMBER_RE.fullmatch(code):
            # neither a name nor a number, and no set_latex rule made it LaTeX
            logger.debug("%r isn't a name, shown as code", code)
            return _code_latex(code)
        iter = 0
        while iter <= iter_max:
            pre_code = code
            for key, value in _package.post_latex_substitutions.items():
                try:
                    code = re.sub(key, value, code)
                except re.error as e:
                    if key not in _reported_patterns:
                        _reported_patterns.add(key)
                        logger.warning("LaTeX substitution %r is skipped: %s", key, e)
            if code == pre_code:
                break
            iter += 1
        if check_italics:
            code = adjust_italics(code)
        return code


def over_to_latex(code: str, check_italics: bool | None = None) -> str:
    """Format a variable name as a fraction if it has '_over_' in it's name"""
    num, denom = code.split("_over_")
    try:
        num_sym = to_latex(num, check_italics=check_italics)
    except Exception as e:
        num_sym = num
    try:
        denom_sym = to_latex(denom, check_italics=check_italics)
    except Exception as e:
        denom_sym = denom
    symbolic = f"{{ \\frac{{ {num_sym} }}{{ {denom_sym} }} }}"
    return symbolic


def subscript_base(symbol: str) -> str:
    r"""LaTeX for `symbol` as the base of an index subscript, e.g. the
    ``\dot{m}_{a}`` in ``mdot_a[10]``

    A base that has its own subscript gets an empty group appended:
    ``{\dot{m}_{a}{}}_{10}``. Without it, real LaTeX (unlike MathJax)
    stops with "! Double subscript." when the base is a math accent such as
    ``\dot`` -- TeX unwraps the braces around a lone accented atom, so the
    index lands on ``\dot{m}_{a}`` itself. Bases without a subscript are
    returned unchanged.
    """
    return symbol + "{}" if "_" in symbol else symbol


def _process_index(var, slc):
    """``(first, last)`` if `slc` is the index of a process column's
    entry from one state to another (``q[2, 3]``, ``q['2-3']``), else
    ``None``"""
    from ..organization import process_states, process_symbols

    if var.strip() not in process_symbols:
        return None
    text = slc.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
        pair = process_states(text)
    else:
        parts = [part.strip() for part in text.split(",")]
        pair = tuple(parts) if len(parts) == 2 and all(parts) else None
    if pair is None:
        return None
    return tuple(part.strip("'\"") for part in pair)


def _relative_index(var, slc):
    """``(point, reference)`` if `slc` is the index of one point as seen
    from another in a column of the dynamics preset, ``v['B', 'A']``;
    else ``None``"""
    import kilojoule

    states = getattr(kilojoule, "states", None)
    name = var.strip()
    column = (states.dict.own(name) or states.dict.get(name)) if states is not None else None
    if not getattr(column, "relative", False):
        return None
    # as written, 'B', 'A', or as the table keeps it, B/A
    parts = [part.strip() for part in slc.split("," if "," in slc else "/")]
    if len(parts) != 2 or not all(parts):
        return None
    return tuple(part.strip("'\"") for part in parts)


def _column_symbol(var):
    """The name a table entry written by its column's key is shown
    under: the nomenclature's symbol, where that isn't the key (``v`` for
    the velocity column ``Vel`` under the dynamics preset)"""
    import kilojoule

    name = var.strip()
    for table in (getattr(kilojoule, "states", None), getattr(kilojoule, "processes", None)):
        if table is None:
            continue
        column = table.dict.own(name)
        if column is not None and getattr(column, "full_name", None):
            symbol = column.symbol
            if symbol != name and table.dict.names.get(symbol) == name:
                return symbol
    return var


def _species_index(var, slc):
    """``(state, species LaTeX)`` if `slc` is the index of a state's
    species, ``y[2, 'CO2']``: two parts, the second a quoted substance; else ``None``"""
    from ..organization import as_species, species_latex

    parts = [part.strip() for part in slc.split(",")]
    if len(parts) != 2 or not all(parts):
        return None
    text = parts[1]
    if len(text) < 2 or text[0] != text[-1] or text[0] not in "'\"":
        return None
    species = as_species(text[1:-1])
    if species is None:
        return None
    return parts[0].strip("'\""), species_latex(species)


def process_subscript(first: str, last: str) -> str:
    r"""The subscript of a process from state `first` to `last`: 2\to{}3"""
    return f"{first}\\to{{}}{last}"


def index_to_latex(code: str, check_italics: bool | None = None) -> str:
    """Format a variable name with the index in the subscript; a process
    column's entry from one state to another, ``q[2, 3]``, as
    :math:`q_{2\\to 3}`"""
    var, slc = code.split("[", 1)
    if check_italics is None:
        check_italics = _package.upright_multichar_names
    var_sym = to_latex(_column_symbol(var), check_italics=check_italics)
    slc = slc[:-1]
    if (pair := _relative_index(var, slc)) is not None:
        # one point as seen from another: v_{B/A}
        point, reference = (adjust_italics(part, in_subscript=True) if check_italics else part
                            for part in pair)
        return f"{{ {subscript_base(var_sym)} }}_{{ {point}/{reference} }}"
    if (pair := _process_index(var, slc)) is not None:
        first, last = (adjust_italics(part, in_subscript=True) if check_italics else part
                       for part in pair)
        return f"{{ {subscript_base(var_sym)} }}_{{ {process_subscript(first, last)} }}"
    if (found := _species_index(var, slc)) is not None:
        # a state's species, shown species first, as y_{CO2,2}
        state, species = found
        if check_italics:
            state = adjust_italics(state, in_subscript=True)
        if var.endswith("_i") and len(var) > 2:
            # p_i[2, 'CO2'], the partial pressure: p_{CO2,2}, the i being the species
            var_sym = to_latex(var[:-2], check_italics=check_italics)
        return f"{{ {subscript_base(var_sym)} }}_{{ {species},{state} }}"
    try:
        # rendered on its own, so apply the subscript italics rules here
        slc_sym = to_latex(slc, check_italics=False)
        if check_italics:
            slc_sym = adjust_italics(slc_sym, in_subscript=True)
    except Exception as e:
        slc_sym = slc
    symbolic = f"{{ {subscript_base(var_sym)} }}_{{ {slc_sym} }}"
    return symbolic


# Matches, in order of preference:
#   1. a font/text command and its (unnested) argument, e.g. `\mathrm{kJ}`,
#      which is already set the way it should be and is passed through;
#   2. any other LaTeX command name, e.g. `\eta`, `\dot`, `\overline`, so the
#      letters of the command itself are never wrapped;
#   3. (captured) a run of letters/digits containing at least two letters,
#      e.g. `air`, `compressor`, `CO2`, `II` -- but not `p`, `1`, or `2s`.
#      `[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*` is how "at
#      least two letters" is written, and the lookbehind makes the run start
#      at the beginning of a word, not partway through one.
# Because the alternatives are tried in order at each position, `\eta` is
# taken as a command (2) before its letters could match as a word (3).
_UPRIGHT_SKIP_COMMANDS = (
    "mathrm|mathit|mathtt|mathbf|mathsf|mathcal|text|textrm|textit|operatorname"
)
_MULTICHAR_TOKEN_RE = re.compile(
    r"\\(?:" + _UPRIGHT_SKIP_COMMANDS + r")\{[^{}]*\}"
    r"|\\[A-Za-z]+"
    r"|(?<![A-Za-z0-9])([A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*)"
)


def _subscript_mask(code):
    """Return a list of booleans, one per character of `code`, that is True
    where the character is inside a subscript: a `{...}` group opened right
    after `_` (spaces allowed between), anything nested in one, or the single
    unbraced character right after `_`"""
    mask = [False] * len(code)
    stack = []  # one entry per open brace: is that group (in) a subscript?
    for i, ch in enumerate(code):
        if ch == "{":
            j = i - 1
            while j >= 0 and code[j] == " ":
                j -= 1
            stack.append((j >= 0 and code[j] == "_") or (bool(stack) and stack[-1]))
        elif ch == "}" and stack:
            stack.pop()
        mask[i] = bool(stack) and stack[-1]
    return mask


def adjust_italics(code: str, in_subscript: bool = False) -> str:
    r"""Wrap multi-character sequences in a LaTeX variable name in
    `\mathrm{}` so they render upright instead of as a product of italic
    single-letter variables, e.g. `c_{p,air}` -> `c_{p,\mathrm{air}}` and
    `\eta_{compressor}` -> `\eta_{\mathrm{compressor}}`

    Only sequences that did not become a symbol are affected: LaTeX commands
    (`\eta`, `\dot{m}`, `\Delta`, ...) and anything already inside a font
    command (`\mathrm{...}`, `\operatorname{...}`, ...) are left alone, as
    are single letters, letter+digit runs with only one letter (`p`, `1`,
    `2s`), and sequences in `italic_multichar_exceptions` (`fg`, `xy`, ...).
    Names in `dimensionless_group_names` stay italic outside a subscript
    (`Re_{L}`) but are set upright inside one (`x_{\mathrm{Co}}`).

    :param code: LaTeX string produced for a variable name
    :param in_subscript: treat all of `code` as subscript text, e.g. when it
        is a subscript rendered on its own (Default value = False)
    :returns: the LaTeX string with multi-character sequences set upright
    """
    mask = None if in_subscript else _subscript_mask(code)

    def _wrap(m):
        token = m.group(1)
        if token is None or token in _package.italic_multichar_exceptions:
            return m.group(0)
        if token in _package.dimensionless_group_names:
            start = m.start(1)
            subscripted = (
                in_subscript or mask[start] or (start > 0 and code[start - 1] == "_")
            )
            if not subscripted:
                return m.group(0)
        return r"\mathrm{" + token + "}"

    return _MULTICHAR_TOKEN_RE.sub(_wrap, code)
