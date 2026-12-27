r"""kiloJoule display module

This module provides classes for parsing python code as text and
formatting for display using \LaTeX. The primary use case is coverting
Jupyter notebook cells into MathJax output by showing a progression of
caculations from symbolic to final numeric solution in a multiline
equation. The \LaTeX code can be stored as a string for writing to a
file or copying to an external document.
"""

import ast
import collections.abc
import contextlib
import inspect
import logging
import numbers
import re
import sys
import uuid
from contextvars import ContextVar
from string.templatelib import Template
from dataclasses import dataclass, field, replace

import numpy as np
from IPython import get_ipython
from IPython.display import display, update_display, HTML, Math, Latex, Markdown

from ._showcalc import (
    CommentBlock,
    EquationPart,
    Evaluator,
    Rendered,
    Renderer,
    Statement,
    assemble_equation,
    debug_logging,
    parse_cell,
)
from ._showcalc import cancels as _cancels
from ._showcalc import conversions as _conversions
from ._showcalc import equations as _equations
from ._showcalc import formulas as _formulas
from . import _optimize
from ._showcalc import indices as _indices
from ._showcalc import nabla as _nabla
from ._showcalc import labels as _labels
from ._showcalc import text as _text
from ._showcalc import calculus as _calculus
from ._showcalc import solver as _solver
from ._showcalc import unknowns as _unknowns
from ._showcalc.flow import HOOK, breaks_out, instrument
from ._showcalc.parse import get_node_source, is_placeholder, unit_comment
from ._showcalc.render import (
    _code_latex,
    _text_latex,
    as_assignment,
    loop_blocks,
    loop_variables as _loop_variables,
    pass_row,
    since_text,
    with_index_values,
    without_conversion,
)
from ._tensors import _fields, _index, _matrix
from .common import get_caller_namespace
from .organization import Column, ProcessTable, QuantityTable
from .rubric import _answers as _rubric_answers
from .rubric import _markers as _rubric_markers
from .rubric._markers import flat_targets as _flat_targets
from .units import ureg, Quantity, Measurement, display_units, is_offset_temperature

logger = logging.getLogger(__name__)

# True while a %%kilojoule cell runs, so Summary() inside one returns its
# LaTeX for the cell's output instead of displaying it separately
_in_calculations = ContextVar("kilojoule_in_calculations", default=False)

IN_COLAB = "google.colab" in str(get_ipython())


def enable_mathjax_colab():
    """Load the MathJax script directly, needed for LaTeX rendering in Google
    Colab (which doesn't preconfigure MathJax the way classic Jupyter does)"""
    display(
        HTML(
            "<script src='https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.3/"
            "latest.js?config=default'></script>"
        )
    )


math_delim_begin = ""
math_delim_end = ""
math_latex_environment = r"align"
multiplication_symbol = r" \cdot "

# Rules added with set_latex(pre=True) and set_latex(post=True): regex
# patterns and re.sub templates (a literal backslash is written `\\`).
# name_to_latex applies the pre rules once each, in order, to the name before
# it's written as a symbol, and the post rules to the LaTeX after it, the
# whole table again until a pass changes nothing (at most 6 passes).
# kilojoule's own rules are in the symbol step below; kilojoule.fluids adds
# post rules (Density -> \rho, dudx -> du/dx, ...).
pre_latex_substitutions = {}
post_latex_substitutions = {}
# The tables' names from when sympy did the symbol step, kept for old code
pre_sympy_latex_substitutions = pre_latex_substitutions
post_sympy_latex_substitutions = post_latex_substitutions

# Names a notebook gives its own LaTeX, with set_latex({...}) or
# kilojoule.params["names.<name>"]: checked before anything else.
# kilojoule.params.reset() (and setup()) returns it to these defaults.
DEFAULT_NAME_LATEX = {
    "dTdx": r"{\frac{dT}{dx}}",
    "dTdy": r"{\frac{dT}{dy}}",
    "dTdz": r"{\frac{dT}{dz}}",
    "dTdr": r"{\frac{dT}{dr}}",
    "dTdtheta": r"{\frac{dT}{d\theta}}",
    "Nu_D_h": r"{Nu_{D_h}}",
    "Nu_bar_D_h": r"{\overline{Nu}_{D_h}}",
    "Re_D_h": r"{Re_{D_h}}",
    "effectiveness": r"{\varepsilon}",
}
name_latex = dict(DEFAULT_NAME_LATEX)

# significant figures of values in %%kilojoule output and Summary
# (kilojoule.params["display.significant_figures"])
significant_figures = 5

# Exact names of functions and constants and their LaTeX, checked after
# name_latex
variable_name_latex_subs = {
    "np.log": r"\ln ",
    "math.log": r"\ln ",
    "log": r"\ln ",
    "np.pi": r"\pi",
    "math.pi": r"\pi",
}

# ------------------------------------------------------------ name as a symbol
#
# How name_to_latex writes a variable name, between the two rule tables. The
# name is split into parts at its underscores, and each part is looked up on
# its own: `c_p_air` -> `c_{p,air}`, `mdot_in` -> `\dot{m}_{in}`, `Delta_T`
# -> `\Delta{}T`, `T_prime_1` -> `T'_{1}`. sympy's printer did a version of
# this until 2026-12, but sympy read each name as its own code first, so
# names such as `beta`, `E`, `Q` and `Delta_S` came out as sympy's functions
# and objects.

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


def _symbol(name):
    r"""One name as a symbol. `_` starts a subscript part and `__` a
    superscript part; digits ending the first part are its first subscript
    (`CO2` -> `CO_{2}`). Parts are looked up in the tables above. A `molar`
    subscript puts a bar over a plain base, and a base ending in `o` gets a
    degree circle: `ho_f_molar` -> `\overline{h}^{\circ}_{f}`."""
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


def symbol_to_latex(name):
    r"""A variable name as a LaTeX symbol: `c_p_air` -> `c_{p,air}`,
    `Delta_T` -> `\Delta{}T`, `T_prime_1` -> `T'_{1}`. This is the step of
    :func:`name_to_latex` between the `set_latex` rule tables, without
    `adjust_italics`.

    :param name: a Python name
    :returns: the LaTeX string
    """
    return _symbol(name)


def set_latex(sub_dict, pre=False, post=False):
    """Register additional LaTeX substitution rules, merged into one of the
    three module-level substitution dictionaries

    :param sub_dict: mapping of pattern -> replacement to add
    :param pre: add to `pre_latex_substitutions` (regex, applied to the
        name before it's written as a symbol by :func:`symbol_to_latex`)
        (Default value = False)
    :param post: add to `post_latex_substitutions` (regex, applied to
        the LaTeX string for the symbol) (Default value = False)

    If neither `pre` nor `post` is set, adds to `name_latex` (exact
    variable-name -> LaTeX string substitutions, checked before anything
    else), the same table as ``kilojoule.params["names"]``.

    ``kilojoule.params.reset()`` and ``setup()`` remove the rules added
    here, so a notebook sets them after its ``setup()`` line.
    """
    if pre:
        dest_dict = pre_latex_substitutions
    elif post:
        dest_dict = post_latex_substitutions
    else:
        dest_dict = name_latex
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


def escape_multi_subscript_names(text):
    r"""Render every bare multi-subscript identifier in `text` (e.g.
    `eta_II_DL`) as literal code, `\mathtt{eta\_II\_DL}`, so it can't
    trigger LaTeX's "Double subscript" error. Identifiers with at most one
    underscore (e.g. `T_1`) are valid LaTeX and are left unchanged."""
    return _MULTI_SUBSCRIPT_NAME_RE.sub(
        lambda m: r"\mathtt{" + m.group(1).replace("_", r"\_") + "}", text
    )


def to_numeric(code, namespace=None, verbose=False, line_indent="", to_units=None):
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


def times_ten(text):
    """``2.2802e+05`` written as pint writes a quantity's number in
    LaTeX: ``2.2802\\times 10^{5}``"""
    return _EXPONENT.sub(r"\1\\times 10^{\2\3}", text)


def _number_latex(number):
    """One number of an array, as a quantity's number is shown:
    `significant_figures` significant figures, ``\\times 10^{n}`` for a
    power of ten, an integer whole"""
    try:
        text = f"{number:.{significant_figures}}"
    except (ValueError, TypeError):
        text = f"{number}"
    return times_ten(text)


def numeric_to_string(numeric, absolute=False):
    """Format a value for display: `significant_figures` significant
    figures (5 unless changed), with LaTeX units if it's a Quantity (or
    `str()` as a fallback)

    An absolute temperature that kiloJoule knows is one (from a table or
    a property object) is shown in its display unit, 303.15 K as 30 °C,
    unless `absolute`: a substituted step shows the value it calculates
    with.

    A value with an uncertainty (from ``x.plus_minus(u)``, or a result
    calculated from one) is ``(value ± uncertainty)``, rounded to two
    significant figures of the uncertainty. ``True``, ``False`` and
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
        return numeric.describe_latex(significant_figures)
    if _unknowns.is_unknown(numeric):
        return _unknowns.value_latex(numeric, significant_figures)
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
        return _unknowns.value_latex(numeric, significant_figures)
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
    if (isinstance(magnitude, np.ndarray) and np.ndim(magnitude) == 1 and magnitude.dtype.kind in "iuf"
            and (_matrix.layout.get() or _matrix.is_marked(numeric))):
        return array_latex(numeric)
    if isinstance(magnitude, np.ndarray) and np.ndim(magnitude) and magnitude.dtype.kind in "iuf":
        # pint 0.26 formats each element of an array as the format spec
        # itself ((.5 & .5)), so the elements are formatted here, as a
        # scalar's number is
        from pint.delegates.formatter.latex import ndarray_to_latex

        if np.ndim(magnitude) > 2:
            # there's no way to write one on paper: its size
            sizes = " \\times ".join(str(size) for size in magnitude.shape)
            text = f"\\left[ {sizes}\\text{{ array}} \\right]"
        else:
            text = ndarray_to_latex(magnitude, _number_latex)
        units = f"{numeric.units:~L}" if isinstance(numeric, Quantity) else ""
        return f"{text}\\ {units}" if units else text
    if isinstance(numeric, Quantity):
        try:
            numeric = f"{numeric:.{significant_figures}~L}"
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
            numeric = f" {times_ten(f'{numeric:.{significant_figures}}')} "
        except (ValueError, TypeError):
            numeric = f" {numeric} "
    return numeric


#: the most elements of a vector shown as a column; a longer one is shown
#: as a row, transposed
_COLUMN = 10


def array_latex(value, indices=""):
    """A vector or a matrix as LaTeX: a vector as a column (a row on the
    left of a matrix product), with its units after it, or each element
    with its own if they differ. Unknown elements are their symbols.

    :param indices: LaTeX for a subscript, its indices in index notation
    """
    from ._showcalc import unknowns

    if not isinstance(value, _matrix.MixedArray) and (shown := display_units(value)) \
            and not unknowns.is_unknown(value):
        value = value.to(shown)
    array = value if isinstance(value, _matrix.MixedArray) else getattr(value, "magnitude", value)
    texts = {}
    for index, item in _matrix.elements(array):
        if unknowns.is_unknown(item):
            text = unknowns.value_latex(item, significant_figures)
            if len(getattr(item, "free_symbols", None) or getattr(item.magnitude, "free_symbols", ())) == 1 and (
                    getattr(item, "magnitude", item).is_Symbol):
                text = unknowns.value_latex(getattr(item, "magnitude", item), significant_figures)
        elif hasattr(item, "units"):
            text = numeric_to_string(item).strip()
        elif _calculus.of_variables(item):
            text = unknowns.value_latex(item, significant_figures)
        elif isinstance(item, float | int | np.number):
            text = _number_latex(item)
        else:  # a number from sympy, among unknowns
            text = _number_latex(float(item))
        texts[index] = text
    shape = _matrix.shape(value)
    transposed = ""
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


def element_subscript(index):
    """The indices `index` of an array's element, a tuple, as a
    subscript, counted from `index_start`"""
    return ",".join(str(i + index_start if isinstance(i, numbers.Integral) and i >= 0 else i) for i in index)


def matrix_symbol(latex, value):
    """The symbol `latex` of a vector or matrix `value`, in bold or with
    an arrow if `vectors` says so; any other value's as it is"""
    if vectors == "plain" or _matrix.plain_symbols.get():
        return latex
    dimensions = len(_matrix.shape(value))
    if not (dimensions == 2 or (dimensions == 1 and (_matrix.is_marked(value) or _matrix.layout.get()))):
        return latex
    base, separator, subscript = latex.partition("_{")
    command = "\\vec" if vectors == "arrow" and dimensions == 1 else "\\boldsymbol"
    return f"{command}{{{base.strip()}}}{separator}{subscript}"


def string_item_latex(text):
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


def to_latex(code, namespace=None, verbose=False, check_italics=None):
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


def name_to_latex(code, check_italics=None):
    """Render a variable name (or expression string) as LaTeX from its text
    alone: the part of :func:`to_latex` after the `.latex` attribute check

    :param code: variable name or expression to render
    :param check_italics: as for :func:`to_latex`
    :returns: the LaTeX string
    """
    iter_max = 5
    if check_italics is None:
        check_italics = upright_multichar_names
    if code in name_latex:
        return name_latex[code]
    if code in variable_name_latex_subs:
        return variable_name_latex_subs[code]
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
        for k, v in pre_latex_substitutions.items():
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
            for key, value in post_latex_substitutions.items():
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


def over_to_latex(code, check_italics=None):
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


def subscript_base(symbol):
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
    ``None`` (D57)"""
    from .organization import process_states, process_symbols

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


def _species_index(var, slc):
    """``(state, species LaTeX)`` if `slc` is the index of a state's
    species, ``y[2, 'CO2']``: two parts, the second a quoted substance
    (D63); else ``None``"""
    from .organization import as_species, species_latex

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


def process_subscript(first, last):
    r"""The subscript of a process from state `first` to `last`: 2\to{}3"""
    return f"{first}\\to{{}}{last}"


def index_to_latex(code, check_italics=None):
    """Format a variable name with the index in the subscript; a process
    column's entry from one state to another, ``q[2, 3]``, as
    :math:`q_{2\\to 3}`"""
    var, slc = code.split("[", 1)
    if check_italics is None:
        check_italics = upright_multichar_names
    var_sym = to_latex(var, check_italics=check_italics)
    slc = slc[:-1]
    if (pair := _process_index(var, slc)) is not None:
        first, last = (adjust_italics(part, in_subscript=True) if check_italics else part
                       for part in pair)
        return f"{{ {subscript_base(var_sym)} }}_{{ {process_subscript(first, last)} }}"
    if (found := _species_index(var, slc)) is not None:
        # a state's species, shown species first, as y_{CO2,2} (D63)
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

# Global switch for :func:`adjust_italics` in :func:`to_latex`. Set to False
# (e.g. `kilojoule.display.upright_multichar_names = False`) to restore the
# old all-italic rendering, e.g. `c_{p,air}` instead of `c_{p,\mathrm{air}}`.
upright_multichar_names = True

# Multi-character sequences that :func:`adjust_italics` leaves italic
# everywhere, because each letter is its own symbol rather than part of a
# word. Case-sensitive. Add your own with e.g.
# `kilojoule.display.italic_multichar_exceptions.add("ab")`.
italic_multichar_exceptions = {
    # phase-change differences: liquid-vapor (h_fg), solid-liquid (h_if),
    # solid-vapor (h_ig)
    "fg", "if", "ig",
    # tensor/stress components (tau_xy, sigma_xx, ...) and index notation
    "xx", "yy", "zz", "xy", "yx", "xz", "zx", "yz", "zy",
    "rr", "ij",
}

# Named dimensionless groups, conventionally set in italics (Re_L, Nu_D, ...).
# :func:`adjust_italics` leaves these italic only OUTSIDE a subscript; inside
# a subscript they're usually something else (a chemical element, x_Co, or a
# label) and are set upright like any other word. Case-sensitive.
dimensionless_group_names = {
    # -- heat and mass transfer
    "Bi",   # Biot
    "Br",   # Brinkman
    "Ec",   # Eckert
    "Fo",   # Fourier
    "Ge",   # Gebhart
    "Gr",   # Grashof
    "Gz",   # Graetz
    "Le",   # Lewis
    "Nu",   # Nusselt
    "Pe",   # Peclet (also cell Peclet number in CFD)
    "Pr",   # Prandtl
    "Ra",   # Rayleigh
    "Ri",   # Richardson
    "Sc",   # Schmidt
    "Sh",   # Sherwood
    "St",   # Stanton
    # -- thermodynamics, phase change, and combustion
    "Da",   # Damkohler
    "Ja",   # Jakob
    "Ka",   # Karlovitz
    "Ste",  # Stefan
    "Ze",   # Zeldovich
    # -- radiation
    "Bo",   # Boltzmann (also Bond, below)
    "Pl",   # Planck (conduction-radiation parameter)
    "Sk",   # Stark
    # -- fluid mechanics
    "Ar",   # Archimedes
    "Bn",   # Bingham
    "Ca",   # capillary / cavitation
    "De",   # Deborah
    "Dn",   # Dean
    "Ek",   # Ekman
    "Eo",   # Eotvos
    "Eu",   # Euler
    "Fr",   # Froude
    "Ga",   # Galilei
    "KC",   # Keulegan-Carpenter
    "Kn",   # Knudsen
    "Ma",   # Mach
    "Mo",   # Morton
    "Ne",   # Newton
    "Np",   # power number
    "Oh",   # Ohnesorge
    "Re",   # Reynolds
    "Ro",   # Rossby
    "Sr",   # Strouhal
    "Stk",  # Stokes
    "Su",   # Suratman
    "Ta",   # Taylor
    "We",   # Weber
    "Wi",   # Weissenberg
    "Wo",   # Womersley
    # -- CFD
    "Co",   # Courant
    "CFL",  # Courant-Friedrichs-Lewy
}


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


def adjust_italics(code, in_subscript=False):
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
        if token is None or token in italic_multichar_exceptions:
            return m.group(0)
        if token in dimensionless_group_names:
            start = m.start(1)
            subscripted = (
                in_subscript or mask[start] or (start > 0 and code[start - 1] == "_")
            )
            if not subscripted:
                return m.group(0)
        return r"\mathrm{" + token + "}"

    return _MULTICHAR_TOKEN_RE.sub(_wrap, code)


#: a limit's operator, as the solver keeps it
_LIMIT_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _tradeoff_goals(call, request) -> list:
    """A trade-off's goals in the order the call writes them, each with
    its expression from the call (``maximize=[eta_th, W_net]``,
    ``target=(dp, Quantity(50, 'kPa'))``) and its value from the
    request: the first is the one the ε-constraint method optimizes"""
    from ._showcalc.optimizer import Goal

    queues = {kind: list(values) for kind, values in request.goals.items()}
    goals = []
    for keyword in call.keywords:
        kind = keyword.arg
        if kind not in queues:
            continue
        given = keyword.value
        if kind == "target":
            single = isinstance(given, ast.Tuple) and len(given.elts) == 2 and not isinstance(
                given.elts[0], (ast.Tuple, ast.List))
            nodes = [given] if single else (given.elts if isinstance(given, (ast.List, ast.Tuple)) else None)
        else:
            nodes = given.elts if isinstance(given, (ast.List, ast.Tuple)) else [given]
        if nodes is None or len(nodes) != len(queues[kind]) or (
                kind == "target" and not all(isinstance(n, ast.Tuple) and len(n.elts) == 2 for n in nodes)):
            raise TypeError(f"tradeoff: write {kind}='s objectives in the call, as in "
                            + ("target=(dp, Quantity(50, 'kPa'))" if kind == "target" else f"{kind}=[a, b]")
                            + ", so that each can be worked out at each design")
        for item, value in zip(nodes, queues[kind]):
            if kind == "target":
                objective, aimed = value
                goals.append(Goal("target", item.elts[0], objective, aimed))
            else:
                goals.append(Goal(kind, item, value))
    return goals


def _difference_units_same(units) -> bool:
    """Whether a difference of values in `units` is in `units` too: not
    for °C or °F"""
    from ._showcalc.optimizer import _difference_units

    return units is None or _difference_units(units) == units


def _optimizer_latex(node, value) -> str:
    """The objective of ``maximize(...)``, as LaTeX: a name's, or the
    expression's with its unknowns' names"""
    if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
        return _solver.name_latex(ast.unparse(node))
    try:
        import sympy

        magnitude = _unknowns._magnitude(value)
        names = {s: _solver.name_latex(str(s)) for s in sympy.sympify(magnitude).free_symbols}
        return sympy.latex(magnitude, symbol_names=names)
    except Exception:
        return f"\\text{{{ast.unparse(node)}}}"


def _source_note(node, source):
    """Exception note pointing at a failing statement, numbered as cell
    lines (the ``%%kilojoule`` line is line 1)"""
    source = getattr(node, "kilojoule_source", source)  # with its canceled terms
    numbered = "\n".join(
        f"{node.lineno + i + 1}\t{line}" for i, line in enumerate(source.split("\n"))
    )
    return f"in this %%kilojoule statement:\n{numbered}"


def _typed_value(evaluator, node):
    """The value of `node` if it is a temperature written out in °C or °F
    (``Quantity(20, 'degC')``, ``20*ureg.degC``), else ``None``"""
    written = _unknowns.is_quantity_call(node, evaluator.namespace) or (
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult))
    if written:
        outcome = evaluator.outcome(node)
        if outcome.ok and is_offset_temperature(outcome.value):
            return outcome.value
    return None


def _same_temperature(typed, value) -> bool:
    """Whether `typed`, in °C (°F), is `value`, an absolute temperature
    shown in that unit"""
    if typed.units != ureg.Unit(display_units(value)):
        return False
    try:
        return bool(np.allclose(typed.to(value.units).magnitude, value.magnitude))
    except Exception:
        return False


class FormatCalculation:
    """Format a single assignment statement (one AST node) as a multi-line
    LaTeX equation progression: symbolic form, then (optionally) the
    substituted-numbers form, then the final numeric result.

    Runs the :mod:`kilojoule._showcalc` stages for one statement: the right
    side is evaluated and rendered, the statement runs, then the target is
    rendered with its new value.
    """

    def __init__(
        self,
        input_node=None,
        namespace=None,
        progression=None,
        verbose=False,
        execute=False,
        source_code=None,
        input_lines=None,
        show=None,
        box=False,
        emph=False,
        expand=False,
        raise_errors=True,
        lenient=None,
        tex=None,
        factors=None,
        solver_source=None,
        canceled=None,
        **kwargs,
    ):
        """
        :param input_node: the `ast.Assign` node to format; for ``x += y``,
            the assignment it is shown as (Default value = None)
        :param namespace: namespace used to evaluate/look up variables (Default value = None, uses the caller's namespace)
        :param progression: show the full symbolic -> substituted -> numeric
            progression rather than just the final numeric result (Default value = None)
        :param verbose: log debug messages while formatting (see
            :func:`kilojoule.debug_logging`) (Default value = False)
        :param execute: unused (the statement always runs) (Default value = False)
        :param source_code: source text of the statement; this is what runs (Default value = None)
        :param input_lines: the full cell's source, split into lines (Default value = None)
        :param show: the stages to show, a combination of the letters s
            (symbolic), n (numbers substituted) and r (result), from a
            ``#[show=sr]`` marker; overrides `progression` (Default value =
            None)
        :param box: box the last stage shown, from a ``#[box]`` marker
            (Default value = False)
        :param emph: put the last stage shown in the ``emphasis`` style
            (:mod:`kilojoule.styles`), from an ``#[emph]`` marker (Default
            value = False)
        :param tex: raw LaTeX from ``tex.`` markers, by key:
            ``symbolic`` replaces the right side's symbolic form, ``before``
            starts the first line and ``after`` ends the last, here and in
            `rubric_parts` (Default value = None)
        :param factors: show unit conversions in the substituted form as
            factors, from a ``#[factors=on]`` or ``#[factors=off]`` marker,
            or ``None`` for `conversion_factors` (Default value = None)
        :param raise_errors: if running the statement raises, display the
            equation so far and raise the error; with ``False``, keep it in
            `self.error` for the caller (Default value = True)
        :param lenient: the cell's
            :class:`~kilojoule._showcalc.unknowns.Session`, which gives an
            undefined name an unknown, or ``None`` to stop at it as Python
            does. A line whose right side uses an unknown makes its target
            an unknown (`self.unknown`), shown by default with its symbolic
            form only (`unknown_stages`). (Default value = None)
        :param solver_source: gives the right side as code for an
            unknown the line makes (the solver's), from its node, when
            that isn't ``ast.unparse`` (a formula expanded, see
            :mod:`kilojoule._showcalc.formulas`) (Default value = None)
        :param canceled: the right side with its canceled terms
            (:mod:`kilojoule._showcalc.cancels`), for the symbolic form;
            `input_node` doesn't have them (Default value = None)
        :param **kwargs: unused
        """
        self.canceled = canceled
        self.indexed = None
        """the target of a line in index notation, ``t[i]``"""
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.lenient = lenient
        self.unknown = False
        self.declaration = False
        """whether the line declares an unknown (``T_s = Unknown("K")``)"""
        self.skipped = False
        self.input_node = input_node
        self.progression = progression
        self.verbose = verbose
        self.iscomplex = False
        self.source = source_code
        self.input_lines = input_lines
        self.show = show
        self.box = box
        self.emph = emph
        self.expand = expand
        self.tex = dict(tex or {})
        self.factors = conversion_factors if factors is None else factors
        self.solver_source = solver_source or ast.unparse
        self.raise_errors = raise_errors
        self.error = None
        self.kwargs = kwargs
        with debug_logging(verbose):
            self._process_assignment_node()

    def display(self):
        """Render `self.output_string` as LaTeX in the notebook output"""
        if IN_COLAB:
            enable_mathjax_colab()
        display(Latex(self.output_string))

    def _result_text(self, outcome, numeric, rhs, typed=None):
        """The result: a known absolute temperature in its display unit,
        after its value in K (degR) if the substituted step calculates in
        K and is shown (``549.12 K = 275.97 °C``)

        :param rhs: the rendered right side
        :param typed: the right side's value, if it is a value written out
            (``Quantity(20, 'degC')``): one in the display unit is the
            result as written, rather than converted back from K
        """
        if outcome.ok and (isinstance(outcome.value, _calculus.SolvedFunction)
                           or getattr(outcome.value, "_kj_function_array", False)):
            return numeric_to_string(outcome.value)  # a function of t: its closed form (D106)
        if not (outcome.ok and display_units(outcome.value)):
            return numeric
        value = outcome.value
        if typed is not None and _same_temperature(typed, value):
            return rhs.numeric
        shown = numeric_to_string(value)
        stages = self.show or ("snr" if self.progression else "sr")
        if not (self._shows_absolute and "n" in stages) or np.ndim(value.magnitude):
            # an array isn't repeated in K
            return shown
        absolute = numeric_to_string(value, absolute=True)
        if absolute.replace(" ", "") == rhs.numeric.replace(" ", ""):
            return shown  # the substituted step already reads 250 K
        return f"{absolute} = {shown}"

    def _with_tex(self, rhs, renderer=None):
        """The rendered right side `rhs`, with a ``#[tex.symbolic="…"]``
        marker's LaTeX as its symbolic form, or its canceled terms struck
        through in it"""
        if self.tex.get("symbolic"):
            return Rendered(self.tex["symbolic"], rhs.numeric)
        if self.canceled is not None and renderer is not None:
            symbolic, compound = _cancels.symbolic(self.canceled, self.namespace, self.lenient, self.input_lines)
            renderer.iscomplex = renderer.iscomplex or compound
            return Rendered(symbolic, rhs.numeric)
        return rhs

    def _tex_parts(self) -> dict:
        """``before`` and ``after`` from ``tex.`` markers, for
        `rubric_parts` (none if there aren't any, so a rubric without
        them is saved as before)"""
        return {key: self.tex[key] for key in ("before", "after") if self.tex.get(key)}

    def _process_assignment_node(self):
        """Build `self.output_string` and `self.rubric_parts` for
        `self.input_node`

        If running the statement raises, the error gets a note giving the
        statement's cell lines, and is raised after the equation so far is
        displayed, or kept in `self.error` (see `raise_errors`).
        """
        node = self.input_node
        lenient = self.lenient
        evaluator = Evaluator(self.namespace, lenient)
        renderer = Renderer(evaluator, self.input_lines)
        written, run = node, self.source
        try:
            _indices.check(node.value, self.namespace)
            self.indexed = _indices.target(node, self.namespace)
        except (TypeError, ValueError) as error:
            error.add_note(_source_note(node, self.source))
            raise
        if self.indexed is not None:
            # t[i] = sigma[i, j]*n[j]: the line gives t (feature 25)
            node, run = _indices.as_name(node, self.indexed)
            self.input_node, self.factors = node, False
        if lenient is not None:
            lenient.begin(node.lineno + 1, written)
            if is_placeholder(node) and self._placeholder(evaluator, renderer):
                return
            missing = lenient.missing(node.value)
            if missing:
                for name in sorted(missing):
                    lenient.supply(name)
                # worked out with the unknowns as symbols, for the result,
                # only if that can't change anything (no list.append(...))
                calculates = _unknowns.only_calculates(node.value, self.namespace)
                self._unknown_assignment(evaluator, renderer, evaluator.outcome(node.value) if calculates else None)
                return
            outcome = evaluator.outcome(node.value)
            if (outcome.ok and _calculus.is_variable(outcome.value) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                # t = kj.Variable("min") (roadmap feature 4, D101)
                self._variable_assignment(evaluator, renderer)
                return
            if (outcome.ok and _unknowns.contains_unknown(outcome.value)) or (
                not outcome.ok and (lenient.supplied or lenient.families)
            ):
                # an unknown found as it ran: a function's body used one
                self._unknown_assignment(evaluator, renderer, outcome)
                return
            if outcome.ok:
                # cp[3] = 4.18 with no cp: a new column of states (D6)
                statement = ast.unparse(node)
                for target in node.targets:
                    self._add_column(evaluator, target, outcome.value, statement)
        self._check_indices(evaluator, written)
        # a conversion ending the right side (x.to('kPa')) shows in the
        # result, so the substituted form has the value before it
        value_node = without_conversion(node.value)
        if self.factors:
            # unit conversions shown as factors (feature 16)
            renderer.plan = _conversions.plan(evaluator, self.namespace)
            renderer.plan.add(value_node, renderer.plan.wanted_units(node.value, node.targets[0]))
        # a temperature on its own (T[2] = T[1]) reads the same in any unit
        rhs = self._with_tex(renderer.displayed(value_node, renderer.render(value_node)), renderer)
        if (isinstance(value_node, ast.Constant) and isinstance(value_node.value, str)
                and renderer.process_entry(node.targets[0]) is not None):
            # processes[1, 2, 'path'] = 'isentropic': the path as text (D59)
            text = _text_latex(value_node.value)
            rhs = Rendered(text, text)
        if self.expand and _nabla.uses(value_node, self.namespace):
            rhs = _written_out(renderer, value_node, rhs)
        self._shows_absolute = renderer.shows_absolute
        typed = _typed_value(evaluator, value_node)
        error = evaluator.execute(run)
        if error and lenient is not None and (lenient.supplied or lenient.families):
            # the target uses an undefined name that couldn't be a column
            # (no states table, a value that isn't a number)
            lenient.skip(lenient.supplied)
            self.skipped = True
            error = None
            # rendered as written: reading cp[3] would make it an unknown
            lhs = Renderer(Evaluator(self.namespace), self.input_lines).target(node.targets[0])
            self.output_string = assemble_equation(
                _unknowns.style(lhs.symbolic), "", rhs, "", self.progression, renderer.iscomplex,
                stages=self.show, box=self.box, tex=self.tex, emph=self.emph)
            self.rubric_parts = {"lhs": lhs.symbolic, "mid": "", "symbolic": rhs.symbolic,
                                 "numeric": rhs.numeric, "result": "", "complex": bool(renderer.iscomplex),
                                 **self._tex_parts()}
            return
        if lenient is not None and not error:
            # a table entry that has a value now isn't an unknown
            for target in node.targets:
                if isinstance(target, ast.Subscript) and (cell := self._target_cell(evaluator, target)) is not None:
                    # (an unknown of an equation: this line is one too, D31)
                    lenient.forget(cell)
        lhs = renderer.target(self.indexed or node.targets[0])
        if renderer.plan is not None and not error:
            # a conversion the plan couldn't foresee (a table column's)
            final = _conversions.final_factor(renderer.plan, value_node, evaluator.outcome(node.targets[0]).value)
            if final is not None:
                rhs = renderer.with_factor(value_node, rhs, final.latex(significant_figures))
        lhs_numeric = "??" if error else self._result_text(
            evaluator.outcome(node.targets[0]), lhs.numeric, rhs, typed)
        if not error and renderer.row and len(_matrix.shape(evaluator.outcome(node.targets[0]).value)) == 1:
            with _matrix.laid_out("row"):
                lhs_numeric = numeric_to_string(evaluator.outcome(node.targets[0]).value)
        if not error and self.indexed is not None:
            # (one of 3 or more dimensions is only its symbol: nothing to add)
            lhs_numeric = lhs.numeric if lhs.numeric != lhs.symbolic else ""
        mid_symbolic = "".join(renderer.target(t).symbolic + " = " for t in node.targets[1:])
        self.iscomplex = renderer.iscomplex
        self.output_string = assemble_equation(
            lhs.symbolic,
            mid_symbolic,
            rhs,
            lhs_numeric,
            self.progression,
            self.iscomplex,
            stages=self.show,
            box=self.box,
            tex=self.tex,
            emph=self.emph,
        )
        if self.expand and not error:
            self.output_string = _with_rows(self.output_string, self._expanded(evaluator, node.value, lhs.symbolic))
        # each stage separately, so a rubric can show any subset of them
        # (see kilojoule.rubric)
        self.rubric_parts = {
            "lhs": lhs.symbolic,
            "mid": mid_symbolic,
            "symbolic": rhs.symbolic,
            "numeric": rhs.numeric,
            "result": lhs_numeric,
            "complex": bool(self.iscomplex),
            **self._tex_parts(),
        }
        if error:
            error.add_note(_source_note(node, self.source))
            self.error = error
            if self.raise_errors:
                if IN_COLAB:
                    enable_mathjax_colab()
                display(Markdown(self.output_string))
                raise error

    def _expanded(self, evaluator, value_node, symbol) -> list:
        """The rows ``#[expand]`` adds: each element of the line's array
        (or its one value) with the sums written out, the numbers put in,
        and its value"""
        names, target = [], None
        if self.indexed is not None:
            names = _indices.order(self.indexed, self.namespace)
            target = self.namespace.get(self.indexed.value.id)
        rows = []
        stages = self.show or ("snr" if self.progression else "sr")
        for index, (symbolic, numeric) in _expansion(
                [value_node], names, self.namespace, self.lenient, evaluator, self.input_node.lineno + 1):
            left, result = symbol, None
            if self.indexed is not None:
                left = subscript_base(name_to_latex(self.indexed.value.id))
                left = f"{{{left}}}_{{ {element_subscript(index)} }}"
                if self.unknown:
                    left = _unknowns.styled(left, None)
                else:
                    result = target[index if len(index) > 1 else index[0]]
            elif not self.unknown:
                result = evaluator.outcome(value_node).value
            forms = [symbolic]
            if "n" in stages and not self.unknown:
                forms.append(numeric)
            if "r" in stages and not self.unknown:
                forms.append(numeric_to_string(result))
            kept = [f for k, f in enumerate(forms) if not k or f.replace(" ", "") != forms[k - 1].replace(" ", "")]
            row = f"{left} &= {kept[0].strip()}"
            if len(kept) == 3:  # the numbers on a line of their own
                row += f" \\\\\n    &= {kept[1].strip()} = {kept[2].strip()}"
            elif len(kept) == 2:
                row += f" = {kept[1].strip()}"
            rows.append(row)
        return rows

    def _check_indices(self, evaluator, node):
        """Raise ``TypeError`` for ``t = sigma[i, j]*n[j]``: the right side
        is an array with an index, which only ``t[i]`` says"""
        if self.indexed is not None or not _indices.uses(node.value, self.namespace):
            return
        value = evaluator.outcome(node.value).value
        if isinstance(value, _index.Indexed):
            names = ", ".join(dict.fromkeys(value.free))
            target = ast.unparse(node.targets[0])
            error = TypeError(f"the right side isn't summed over {names}: write {target}[{names}] = ... for the "
                              "whole array")
            error.add_note(_source_note(node, self.source))
            raise error

    def _variable_assignment(self, evaluator, renderer):
        """``t = kj.Variable("min")``: an independent variable, named
        after its target, shown as *variable* in its units"""
        node = self.input_node
        error = evaluator.execute(self.source)
        if error:
            error.add_note(_source_note(node, self.source))
            raise error
        text = _unknowns.declaration_latex(self.namespace[node.targets[0].id])
        lhs = renderer.target(node.targets[0]).symbolic
        self.output_string = assemble_equation(
            lhs, "", Rendered(text, text), "", self.progression, False,
            stages=self.show or unknown_stages, box=self.box, tex=self.tex, emph=self.emph)
        self.rubric_parts = {"lhs": lhs, "mid": "", "symbolic": text, "numeric": text, "result": "",
                             "complex": False, **self._tex_parts()}

    def _unknown_assignment(self, evaluator, renderer, outcome):
        """A line whose right side uses an unknown: it doesn't run, and
        each target becomes an unknown that depends on the unknowns it
        used, in the units of the right side's value if it has one, else
        in those its name gives. The unknown keeps the right side, for
        the solver. A table entry (``T[2]``) is an unknown in its column's
        units, and the table isn't changed.

        Shown by default with its symbolic form only (`unknown_stages`);
        a ``#[show=snr]`` marker adds the substituted form, with unknowns
        left as symbols, and the result, worked out with the unknowns as
        symbols where the arithmetic allows (not through a property
        lookup or ``np.sqrt``; a formula's math functions do take one).
        """
        node = self.input_node
        lenient = self.lenient
        self._check_indices(evaluator, node)
        value = outcome.value if outcome is not None and outcome.ok else None
        if self.indexed is not None and value is not None:
            value = _index.ordered(value, _indices.order(self.indexed, self.namespace)) if isinstance(
                value, _index.Indexed) else None
        depends = set(lenient.supplied)
        value_node = without_conversion(node.value)
        declaration = _unknowns.is_declaration(value)
        if declaration:
            # T_s = Unknown("degC")
            if _unknowns.is_vector(value) and isinstance(node.targets[0], ast.Name):
                value = _unknowns._named(node.targets[0].id, value)  # its elements, d_0 and d_1
            text = _unknowns.declaration_latex(value)
            rhs = Rendered(text, text)
        else:
            if self.factors:
                # unit conversions as factors (feature 16), in the units of
                # the result shown: the value's, or a conversion's ending it
                renderer.plan = _conversions.plan(evaluator, self.namespace)
                renderer.plan.add(value_node, renderer.plan.wanted_units(node.value))
            rhs = renderer.displayed(value_node, renderer.render(value_node))
            if self.expand and _nabla.uses(value_node, self.namespace):
                rhs = _written_out(renderer, value_node, rhs)
        rhs = self._with_tex(rhs, renderer)
        source = None if declaration else self.solver_source(node.value)
        if self.indexed is not None and value is None:
            source = None  # t[i] = tau[i, j]*n[j] with no tau: nothing says how many elements it has
        for target in node.targets:
            self._make_unknown(evaluator, target, outcome.value if declaration else value, depends, source)
        if self.indexed is not None:
            targets = [renderer.target(self.indexed).symbolic]
        else:
            targets = [_unknowns.styled(renderer.target(t).symbolic, value) for t in node.targets]
        lhs_symbolic = targets[0]
        mid_symbolic = "".join(t + " = " for t in targets[1:])
        result = ""
        if _unknowns.is_unknown(value) and not declaration:
            result = _unknowns.value_latex(value, significant_figures)
        self.unknown = True
        self.declaration = declaration
        self.iscomplex = renderer.iscomplex
        self.output_string = assemble_equation(
            lhs_symbolic,
            mid_symbolic,
            rhs,
            result,
            self.progression,
            self.iscomplex,
            stages=self.show or unknown_stages,
            box=self.box,
            tex=self.tex,
            emph=self.emph,
        )
        if self.expand and not declaration:
            self.output_string = _with_rows(self.output_string, self._expanded(evaluator, node.value, lhs_symbolic))
        self.rubric_parts = {
            "lhs": lhs_symbolic,
            "mid": mid_symbolic,
            "symbolic": rhs.symbolic,
            "numeric": rhs.numeric,
            "result": result,
            "complex": bool(self.iscomplex),
            **self._tex_parts(),
        }

    def _placeholder(self, evaluator, renderer) -> bool:
        """``x = ...``, a placeholder (roadmap D85): each target is an
        unknown nothing calculates, still to do, in the units of the
        line's unit comment (``# [MW]``) or else its column's or its
        name's; shown as the target equal to a highlighted ?

        :returns: ``False``, and nothing done, if a target isn't a name or
            a table entry (it runs as plain Python)
        """
        node = self.input_node
        lenient = self.lenient
        names = []
        for target in node.targets:
            match target:
                case ast.Name(id=name):
                    names.append(name)
                case ast.Subscript() if (cell := self._target_cell(evaluator, target)) is not None:
                    names.append(cell)
                case ast.Subscript(value=ast.Name(id=base)) if (
                    not lenient.defined(base) and (element := self._target_element(evaluator, target)) is not None
                ):
                    names.append(element)
                case _:
                    return False
        units = self._unit_comment(node)
        entries = [lenient.make_placeholder(name, units) for name in names]
        text = _unknowns.placeholder_latex(entries[0].value)
        rhs = self._with_tex(Rendered(text, text))
        targets = [_unknowns.styled(renderer.target(t).symbolic, e.value) for t, e in zip(node.targets, entries)]
        mid_symbolic = "".join(t + " = " for t in targets[1:])
        self.unknown = True
        self.declaration = True  # nothing to draw again once solved
        self.output_string = assemble_equation(
            targets[0], mid_symbolic, rhs, "", self.progression, False,
            stages=self.show or unknown_stages, box=self.box, tex=self.tex, emph=self.emph)
        self.rubric_parts = {"lhs": targets[0], "mid": mid_symbolic, "symbolic": rhs.symbolic,
                             "numeric": rhs.numeric, "result": "", "complex": False, **self._tex_parts()}
        return True

    def _unit_comment(self, node):
        """The units of a unit comment ending statement `node`'s last line
        (``# [MW]``; ``# []`` is dimensionless), or ``None`` if there's
        none or pint doesn't know them"""
        lines = self.input_lines or []
        if not 0 < node.end_lineno <= len(lines):
            return None
        comments = _rubric_markers.find_comments(lines[node.end_lineno - 1])
        if not comments or comments[-1][2]:
            return None
        units = unit_comment(comments[-1][1])
        if units is None:
            return None
        try:
            Quantity(1, units)
        except Exception:
            logger.warning("%%%%kilojoule cell, line %d: `# [%s]` isn't a unit kiloJoule knows, so the "
                           "placeholder takes its units from its name", node.lineno + 1, units)
            return None
        return units

    def _make_unknown(self, evaluator, target, value, depends, source):
        """Make assignment target `target` an unknown (see
        :meth:`_unknown_assignment`)

        :param source: the right side, as written, for `target`
        """
        lenient = self.lenient
        match target:
            case ast.Name(id=name):
                self._relate(self.indexed or target, lenient.make_unknown(name, value, depends, source), value,
                             depends, source)
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                values = value if isinstance(value, (tuple, list)) and len(value) == len(elements) else None
                for i, element in enumerate(elements):
                    part = None if source is None else f"({source})[{i}]"
                    self._make_unknown(evaluator, element, values[i] if values else None, depends, part)
            case ast.Subscript() if (cell := self._target_cell(evaluator, target)) is not None:
                # T[2] = ...: the entry is an unknown; the table isn't changed
                self._relate(target, lenient.make_unknown(cell, value, depends, source), value, depends, source)
            case ast.Subscript(value=ast.Name(id=base)) if (
                not lenient.defined(base) and (element := self._target_element(evaluator, target)) is not None
            ):
                # h[4] = ... with no h: the unknown h[4]
                self._relate(target, lenient.make_unknown(element, value, depends, source), value, depends, source)
            case _:
                # x.y = ...: not changed
                lenient.skip(depends)

    def _relate(self, target, entry, value, depends, source):
        """Keep the line as an equation for the solver (roadmap feature
        4): its target, now the unknown `entry`, equals its right side"""
        if source is None or entry is None or entry.kind != "depends":
            return
        self.lenient.relate(target, source, entry.name, value, depends)

    def _add_column(self, evaluator, target, value, statement):
        """Auto columns (roadmap D6): if assignment target `target` is an
        element of a name that isn't defined (``cp[3]``), add that name as
        a column of ``states`` for `value` to go in, with a note at the end
        of the cell; if `statement` added it on an earlier run, note it
        again. Plain Python raises ``NameError`` instead.

        :param value: what the right side gave, for `target`
        :param statement: the statement, unparsed
        """
        lenient = self.lenient
        match target:
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                values = value if isinstance(value, (tuple, list)) and len(value) == len(elements) else None
                for i, element in enumerate(elements):
                    self._add_column(evaluator, element, values[i] if values else None, statement)
            case ast.Subscript(value=ast.Name(id=base)) if not lenient.defined(base):
                if (element := self._target_element(evaluator, target)) is not None:
                    lenient.add_column(base, value, statement, element.index)
            case ast.Subscript(value=ast.Name(id=base)):
                lenient.added_before(base, statement)

    def _target_element(self, evaluator, target):
        """The element of an undefined name that assignment target
        `target` names (``h[4]``), an
        :class:`~kilojoule._showcalc.unknowns.Indexed`, or ``None`` if its
        index holds an unknown or isn't a constant, a name or a tuple"""
        if self.lenient.missing(target.slice):
            return None
        index = evaluator.outcome(target.slice)
        if not index.ok or _unknowns.contains_unknown(index.value):
            return None
        key = index.value
        if not all(isinstance(k, (str, int)) and not isinstance(k, bool)
                   for k in (key if isinstance(key, tuple) else (key,))):
            return None
        return _unknowns.Indexed(target.value.id, key)

    def _target_cell(self, evaluator, target):
        """The table entry assignment target `target` names (``T[2]``,
        ``states[2, 'T']``), a :class:`~kilojoule._showcalc.unknowns.Cell`,
        or ``None``

        Its table must be a name in the namespace, and its index must
        hold no unknown.
        """
        if not (isinstance(target.value, ast.Name) and target.value.id in self.namespace):
            return None
        if self.lenient.missing(target.slice):
            return None
        index = evaluator.outcome(target.slice)
        if not index.ok or _unknowns.contains_unknown(index.value):
            return None
        return _unknowns.table_cell(self.namespace[target.value.id], index.value, target.value.id)


def _written_out(renderer, node, rendered):
    """`rendered`, expression `node`, with a row after its symbolic form
    that writes its ∇ operators out (``#[expand]``)"""
    symbolic = f"{rendered.symbolic} \\\\\n    &= {_nabla.written_out(renderer, node)}"
    return Rendered(symbolic, symbolic if rendered.numeric.strip() == rendered.symbolic.strip() else rendered.numeric)


def _expansion(sides, names, namespace, lenient, evaluator, line) -> list:
    """For ``#[expand]``: each element of a line in index notation, its
    index and the LaTeX of each of its `sides`, the sums written out, then
    of each with its values put in; none, with a warning, if the line has
    no index notation or is too long"""
    def value(node):
        return evaluator.outcome(node).value

    if not any(_indices.uses(side, namespace) for side in sides):
        if not any(_nabla.uses(side, namespace) for side in sides):
            logger.warning("%%%%kilojoule cell, line %d: `expand` writes out a line in index notation, or with "
                           "kj.grad, kj.div, kj.curl or kj.laplacian, and this isn't one", line)
        return []
    try:
        found = _indices.written_out(sides, names, namespace, value)
    except ValueError as error:
        logger.warning("%%%%kilojoule cell, line %d: `expand` leaves the line as it is: %s", line, error)
        return []
    rows = []
    for index, codes in found:
        rendered = [Renderer(Evaluator(namespace, lenient), [code]).render(ast.parse(code, mode="eval").body)
                    for code in codes]
        rows.append((index, [r.symbolic for r in rendered] + [r.numeric for r in rendered]))
    return rows


def _with_rows(markdown, rows) -> str:
    """Math block `markdown` with `rows` added at its end"""
    end = markdown.rfind("\n\\end{")
    return markdown if end < 0 or not rows else (
        markdown[:end] + "".join(f"\\\\\n  {row}" for row in rows) + markdown[end:])


def _units_text(value):
    """The units of an answer's value as a unit comment writes them
    (``"MW"``, ``"degC"``, ``""`` for dimensionless), or ``None`` for a
    value that isn't a quantity"""
    if not isinstance(value, Quantity):
        return None
    shown = display_units(value)
    if shown:
        return str(shown)
    # ASCII, as a comment is typed: degC rather than °C, delta_degC rather than Δ°C
    text = f"{value.units:~C}"
    for symbol, name in (("°C", "degC"), ("°F", "degF"), ("°R", "degR")):
        text = text.replace("Δ" + symbol, "delta_" + name).replace(symbol, name)
    return text


#: the stages a line whose right side uses an unknown shows, unless its
#: ``#[show=...]`` marker says otherwise: s (symbolic), n (numbers
#: substituted, unknowns as symbols), r (the result, with unknowns as
#: symbols)
unknown_stages = "s"

#: the stages a ``#=`` line shows, unless its ``#[show=...]`` marker says
#: otherwise: s (symbolic), n (known values substituted, everything else
#: as a symbol); see :mod:`kilojoule._showcalc.equations`
equation_stages = "s"

#: the d of a differential on a ``#=`` line (``d(T)``): ``"upright"``
#: (ISO 80000-2) or ``"italic"``; see :mod:`kilojoule._showcalc.forms`
differential = "upright"

#: how a vector's and a matrix's symbol is written on a line that
#: calculates with them: ``"plain"``, ``"bold"``, or ``"arrow"`` (an arrow
#: over a vector, a matrix in bold)
vectors = "plain"

#: the first index shown for an element of an array, ``d[0]``: 0, as the
#: code has it, or 1
index_start = 0

#: how closely the sides of a ``%%kilojoule`` ``lhs == rhs`` statement must
#: agree to be checked (✓): the largest fraction of the largest term on
#: any side they may differ by (see :mod:`kilojoule._showcalc.equations`)
check_tolerance = 1e-6

#: show unit conversions in a calculation's substituted form as factors
#: equal to one, (1 kJ / 1 kPa·m³); a ``#[factors=off]`` or
#: ``#[factors=on]`` marker decides for one statement (roadmap feature 16;
#: see :mod:`kilojoule._showcalc.conversions`)
conversion_factors = True


@dataclass
class _Redraw:
    """A line shown with unknowns, kept to be drawn again once the
    solver gives them values"""

    index: int
    node: ast.stmt
    options: object
    markdown: str
    """what it shows: as first shown, until it's drawn again"""
    done: bool = False
    first: str = ""
    """what it showed first, with its unknowns"""
    result: object = None
    """what showing it first gave, for the rubric"""
    reads: dict = field(default_factory=dict)
    """the names it read that had values, and the values then: it's
    drawn again with them, though a later line gives a name another"""
    unknowns: frozenset = frozenset()
    """the unknowns it read"""
    by: object = None
    """the other cell whose solve drew it again
    (:class:`~kilojoule._showcalc.solver.CellRef`), if it was another"""
    drawn: dict = field(default_factory=dict)
    """the values of its unknowns and targets it was drawn again with:
    a later solve that gives them new ones draws it again"""
    solved: str = ""
    """it drawn with the values, where that goes after the solver's
    report and its place keeps its symbolic form (D216)"""


def _symbolic_only(options):
    """A statement's display `options` for its symbolic form alone,
    without a box or emphasis: how a solved line is left in its place
    when its solved form goes in the report (D219)"""
    from dataclasses import replace

    if options is None:
        return _rubric_markers.DisplayOptions(show="s")
    return replace(options, show="s", box=False, emph=False)


def _reads(node):
    """The part of statement `node` that reads values: an assignment's or
    an expression's value, else the statement"""
    return node.value if isinstance(node, (ast.Assign, ast.Expr)) else node


def _factors_option(options) -> bool:
    """Whether a statement with markers' `options` shows its unit
    conversions as factors: its ``factors=`` marker, else
    `conversion_factors`"""
    if options is not None and options.factors is not None:
        return options.factors
    return conversion_factors


# how many passes of a for loop %%kilojoule shows, unless told otherwise
DEFAULT_PASSES = 5


class Calculations:
    """Display every assignment statement in a cell (or arbitrary code
    string) as a LaTeX equation progression.

    The main entry point for the `%%kilojoule` Jupyter cell magic (see
    :mod:`kilojoule.magics`): parses the cell's source into statements,
    formats each assignment via :class:`FormatCalculation`, re-displays
    non-code lines (comments) as Markdown, and executes everything else
    (expressions, non-assignment statements) directly.
    """

    def __init__(
        self,
        namespace=None,
        input_string=None,
        comments=True,
        progression=True,
        return_latex=False,
        verbose=False,
        execute=False,
        symbolic=True,
        numeric=True,
        rubric=None,
        passes=None,
        strict=False,
        solve=None,
        solved_lines=None,
        **kwargs,
    ):
        """
        :param namespace: namespace to execute/evaluate statements in (Default value = None, uses the caller's namespace)
        :param input_string: source to process (Default value = None, uses the current cell's input history)
        :param comments: re-display `#`-prefixed lines as Markdown instead of code (Default value = True).
            The cell magic's ``--comments``, which is deprecated (roadmap
            D224): a string in the cell is shown as text without it.
        :param progression: show the full symbolic -> substituted -> numeric progression rather than just the final result (Default value = True)
        :param return_latex: currently unused (Default value = False)
        :param verbose: log debug messages while processing, shown under the
            cell (see :func:`kilojoule.debug_logging`) (Default value = False)
        :param execute: currently unused (statements are always executed) (Default value = False)
        :param symbolic: compute the symbolic form of each statement (Default value = True)
        :param numeric: compute the numeric form of each statement (Default value = True)
        :param rubric: how calculations with a rubric marker (``#[3]``, see
            :mod:`kilojoule.rubric`) appear in the rubric by default -- any
            of the letters s (symbolic), n (numbers substituted), r (result).
            A marker's own letters (``#[3 r]``) still win. (Default value =
            None: the notebook-wide setting from
            :func:`kilojoule.rubric.set_rubric_display` if there is one,
            else match the cell's display: a statement's ``show=`` letters
            (``#[show=sr]``), else ``"snr"`` with `progression` or ``"sr"``
            without)
        :param passes: how many passes of a ``for`` loop to show, a
            number or ``"all"``; a longer loop shows the first ones, a
            :math:`\\vdots` and the last. A loop's ``#[passes=8]`` marker
            still wins. (Default value = None: 5, and for a ``while`` loop
            1, its last pass.) The cell magic's ``--passes``, which is
            deprecated in favor of the marker (roadmap D224).
        :param strict: stop at the first undefined name, as Python does.
            Without it, an undefined name is an unknown: each line that
            uses it is shown with the unknowns highlighted, its target
            becomes an unknown too, and the cell ends with a list of them
            (see :mod:`kilojoule._showcalc.unknowns`). (Default value =
            False)
        :param solve: solve the cell's equations for its unknowns (roadmap
            feature 4): ``True`` or ``False``, ``None`` for the
            ``solver.enabled`` setting, or a method, ``"auto"`` (symbolic
            first, then numeric), ``"symbolic"`` or ``"numeric"``, to solve
            that way rather than the ``solver.method`` setting's. After
            each statement, the equations with unknowns that can be solved
            are, and the output says which and gives the values (see
            :mod:`kilojoule._showcalc.solver`). (Default value = None)
        :param **kwargs: passed through to :class:`FormatCalculation` for each statement
        :raises TypeError: for `repeat_for` or `repeat_n`, which were
            removed: a ``for`` loop in the cell does what they did
        """
        for name in ("repeat_for", "repeat_n"):
            if kwargs.get(name):
                raise TypeError(
                    f"`{name}` was removed: write a for loop in the cell instead "
                    "(in a terminal, kilojoule migrate NOTEBOOK.ipynb rewrites a notebook's cells)"
                )
            kwargs.pop(name, None)
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self._labels = _labels.registry(self.namespace)
        self.cell_string = input_string or self.namespace["_ih"][-1]
        self.input_lines = self.cell_string.split("\n")
        self.output = ""
        self.progression = progression
        self.comments = comments
        self.verbose = verbose
        self.kwargs = kwargs
        self.execute = execute
        self.symbolic = symbolic
        self.numeric = numeric
        self.cell_output = ""
        if rubric:
            self.rubric_display = _rubric_markers.normalize_display(rubric)
        else:
            # None: each item matches how its statement is displayed
            self.rubric_display = _rubric_markers.default_display
        # None: 5 for a for loop, 1 (the last) for a while loop
        self.passes = _rubric_markers.normalize_passes(passes) if passes else None
        self.strict = strict
        from ._params import SOLVED_LINES, SOLVER_METHODS, params

        if solve is not None and not isinstance(solve, bool) and solve not in SOLVER_METHODS:
            raise TypeError(
                f"solve must be True, False, None or one of {', '.join(map(repr, SOLVER_METHODS))}, "
                f"not {solve!r}")
        # whether the solver (roadmap feature 4) runs on this cell, and how
        self.solve = params["solver.enabled"] if solve is None else bool(solve)
        self.solve_method = solve if isinstance(solve, str) else params["solver.method"]
        # whether a solved line is drawn after the report, not in its place (D216)
        if solved_lines is not None and solved_lines not in SOLVED_LINES:
            raise TypeError(f"solved_lines must be one of {', '.join(map(repr, SOLVED_LINES))}, not {solved_lines!r}")
        self._in_report = (solved_lines or params["solver.solved_lines"]) == "in report"
        # the relations whose solutions the report has written out (D218); here, not where a cell's
        # parts are run, since a plain call (kj.solve) runs its equations its own way
        self._written_relations = []
        # --no-solve: the optimizer doesn't search either (roadmap feature 14)
        self._no_search = solve is False
        self._optimizing = False  # whether the cell calls maximize(...) or minimize(...)
        self.lenient = None  # the cell's unknowns, while it runs
        self._in_compound = False
        self._body_equations = {}  # row -> EquationPart, #= lines in bodies
        self._display_options = {}

        token = _in_calculations.set(True)
        try:
            with debug_logging(verbose):
                self.process_body()
        finally:
            _in_calculations.reset(token)

    def process_body(self):
        """Process `self.cell_string` top to bottom and display the accumulated
        result as a single Markdown block

        Parses the source (:func:`~kilojoule._showcalc.parse_cell`), and
        adds each statement's output from :meth:`process_node`, in order.
        With `self.comments`, the comment text before, between and after
        the statements is shown as Markdown in its place.

        Markers are never shown in the notebook, even with `self.comments`.
        Rubric markers (``#[3] label``, see :mod:`kilojoule.rubric`) define
        rubric items -- including each marked calculation's LaTeX stages
        -- stored in the displayed output's metadata, where
        :func:`kilojoule.rubric.export_rubric` reads them from the saved
        notebook. A marker's display options (``#[hide]``, ``#[box]``,
        ``#[show=sr]``) apply to its statement. A comment that starts like
        a marker but isn't one, or options that apply to no statement, are
        logged as warnings.

        If a statement raises, the output so far is displayed, including
        the failing statement's equation as far as it got, and the error
        is raised with a note giving the statement's cell lines.
        """
        self.cell_output = ""
        self.lenient = None if self.strict else _unknowns.Session(self.namespace)
        cell = parse_cell(self.cell_string)
        self.tree = cell.tree
        if self.lenient is not None:
            # the points call forms' variables take their units from (D111)
            self.lenient.tree = cell.tree
        # values its last run solved are unknowns again (D94, D95)
        self._cell = _solver.current_cell(cell.tree)
        registry = _unknowns.registry(self.namespace)
        # this cell's last output is replaced, not updated
        registry.outputs = [c for c in registry.outputs if not self._cell.reruns(c._cell)]
        self._cleared = []
        self._touched = []  # other cells' outputs to update
        if registry.relations or registry.solved or registry.given or registry.limits:
            self._cleared = _solver.forget_cell(registry, self.namespace, self._cell, given=self.solve)
            # other cells' lines drawn with values just cleared show
            # their unknowns again (D98)
            for other in registry.outputs:
                if other._undraw():
                    self._touch(other)
        for row, message in cell.marker_problems:
            # the cell's first line is the %%kilojoule line
            logger.warning("%%%%kilojoule cell, line %d: %s", row + 1, message)
        rubric_markers = cell.rubric_markers
        options = cell.display_options
        self._body_equations = cell.body_equations
        self._display_options = options
        self._number_labels(cell, options)
        if self.lenient is None:
            self._run_parts(cell, rubric_markers, options)
            return
        self.lenient.adopt()  # x = Unknown("m") in an ordinary cell
        try:
            self._run_parts(cell, rubric_markers, options)
        finally:
            self.lenient.give_back()

    def _run_parts(self, cell, rubric_markers, options):
        """Process the parts of the parsed `cell`, in order, and display
        the result (:meth:`process_body`)"""
        marked_stmts = {cm.stmt for cm in rubric_markers if cm.stmt is not None}
        # lines with design variables are drawn again once the optimizer
        # gives them values, as the solver's unknowns are
        self._optimizing = not self.strict and not self._no_search and any(
            isinstance(part, Statement) and self._optimization_call(part.node) is not None for part in cell.parts)
        captured = {}
        self._captured = captured
        self._redraws = {}
        self._finds = []
        self._find_targets = []  # (entry, target node): an answer the solver finds is read again
        self._marked_values = {}  # statement index -> what it assigned, for its rubric item (D136)
        try:
            for part in cell.parts:
                match part:
                    case Statement(index=index, node=node):
                        start = len(self.cell_output)
                        result = self.process_node(node, options.get(index))
                        if index in marked_stmts:
                            captured[index] = result
                        self._keep_for_redraw(index, node, options.get(index), result, start)
                        self._after_statement(options.get(index))
                        if options.get(index) is not None and options[index].find:
                            self._found(node, options[index].find_rows)
                        if index in marked_stmts:
                            self._marked_values[index] = self._assigned(node, result, options.get(index))
                        if isinstance(result, _Shown):
                            # #= lines in its bodies, for their markers
                            for row, equation in result.equations.items():
                                captured[_rubric_markers.EquationRef(row)] = equation
                    case EquationPart():
                        captured[part.ref] = self.process_equation(part, options.get(part.ref))
                    case CommentBlock(text=text) if self.comments:
                        self._add_markdown(_labels.references(text, self._labels))
        except Exception:
            # the output so far, ending with what the failing statement
            # showed (an equation's stages up to the error)
            if IN_COLAB:
                enable_mathjax_colab()
            self._template, self._complete = self.cell_output, False
            self._refresh_others()
            self._show()
            raise
        self._template, self._complete = self.cell_output, True
        self._rubric_args = (rubric_markers, captured, options)
        if IN_COLAB:
            enable_mathjax_colab()
        self._refresh_others()
        self._show()

    def _refresh_others(self):
        """Bring other cells' lines up to date with the values this cell
        left: put back those whose solved values are gone, and draw again
        those the solver gave values, or new ones (D98). With solved lines
        in the report (D216), the others' outputs keep their lines as
        first shown, and the ones this cell's values complete end this
        cell's output"""
        for other in _unknowns.registry(self.namespace).outputs:
            if other is not self and other._undraw():
                self._touch(other)
        solved = self._show_solved_lines(own=False)
        if solved:
            self._add_markdown(solved)
            self._template = self.cell_output

    def _show(self):
        """Display the cell's output. With lines the solver can draw
        again, it gets a display ID, so a later cell's solve can update it
        in place (D98). Then update the other cells' outputs this run
        changed."""
        self.cell_output = self._compose()
        kwargs = self._display_metadata()
        if self._redraws:
            self._display_id = uuid.uuid4().hex
            kwargs["display_id"] = self._display_id
            _unknowns.registry(self.namespace).outputs.append(self)
        display(Markdown(self.cell_output), **kwargs)
        for other in self._touched:
            other._update()

    def _update(self):
        """Show this cell's output again, where it was shown, with the
        lines drawn again since, or put back"""
        self.cell_output = self._compose()
        update_display(Markdown(self.cell_output), display_id=self._display_id, **self._display_metadata())

    def _display_metadata(self) -> dict:
        """The display's keyword arguments: the rubric items and the
        Find section's quantities, if any"""
        if not self._complete:
            return {}
        saved = {}
        rubric = self._rubric_payload(*self._rubric_args)
        if rubric:
            saved["rubric"] = rubric
        if self._finds:
            self._refresh_finds()
            saved["find"] = self._finds
        return {"metadata": {"kilojoule": saved}} if saved else {}

    def _compose(self) -> str:
        """The cell's output: its lines, each kept for drawing again in
        its place, then (unless a statement raised) the unknowns left, the
        lines another cell's solve drew again and the values cleared"""
        body = self._filled(self._template)
        if not self._complete:
            return body
        saved, self.cell_output = self.cell_output, body
        try:
            if self.lenient is not None:
                self._add_markdown(self.lenient.summary())
            self._add_markdown(self._drawn_note())
            if self._cleared:
                self._add_markdown(self._cleared_note())
            return self.cell_output
        finally:
            self.cell_output = saved

    def _touch(self, other):
        if not any(other is c for c in self._touched):
            self._touched.append(other)

    def _found(self, node, rows=()):
        """Keep the targets of a statement marked ``find`` (one of its
        part's answers), or of the assignments its markers mark in its
        body, and the units of their values once it's done, for the
        student version's scaffold (:mod:`kilojoule.assignments`)"""
        assignments = _rubric_markers.found_assignments(node, rows)
        if not assignments:
            logger.warning("%%%%kilojoule cell, line %d: `find` marks the line that calculates an answer, "
                           "and this one assigns nothing", node.lineno + 1)
            return
        flat = []
        for assignment in assignments:
            targets = list(assignment.targets) if isinstance(assignment, ast.Assign) else [assignment.target]
            while targets:
                target = targets.pop(0)
                if isinstance(target, (ast.Tuple, ast.List)):
                    targets[:0] = target.elts
                else:
                    flat.append((target, assignment.lineno))
        for target, lineno in flat:
            value = self._target_value(target)
            found = {"target": ast.unparse(target), "units": _units_text(value), "line": lineno + 1}
            record = _rubric_answers.value_record(value)
            if record is not None:
                found["value"] = record  # for the students' hash file (D137)
            self._finds.append(found)
            self._find_targets.append((found, target))

    def _refresh_finds(self):
        """Read again a ``find`` answer that was still unknown when its
        line ran: the solver's value, once solved (as :meth:`_item_values`
        does for rubric items)"""
        for found, target in getattr(self, "_find_targets", ()):
            if "value" in found:
                continue
            value = self._target_value(target)
            if value is _solver._MISSING or _unknowns.contains_unknown(value):
                continue
            record = _rubric_answers.value_record(value)
            if record is not None:
                found["value"] = record
                found["units"] = _units_text(value) or found.get("units", "")

    def _target_value(self, target):
        """An assignment target's value now (an unknown's, once solved),
        or ``_solver._MISSING``"""
        value = _solver._MISSING
        if isinstance(target, ast.Name):
            value = _solver.current(target.id, self.namespace)
            if value is _solver._MISSING:
                entry = _unknowns.registry(self.namespace).entries.get(target.id)
                value = entry.value if entry is not None else value
        else:
            outcome = Evaluator(self.namespace).outcome(target)
            if outcome.ok:
                value = outcome.value
        return value

    def _assigned(self, node, result, options):
        """What a marked statement assigned, for its rubric item (roadmap
        feature 23, D136): ``[(target node, value, find)]``, the values as
        the statement left them; ``None`` for one whose values aren't
        checked (a loop, a ``#=`` line, text)

        An assignment gives its targets; an ``if`` the assignments its
        branch ran; a ``Summary`` or ``Quantities`` of named quantities
        those quantities."""
        if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
            return None
        if isinstance(result, _Shown):
            assignments = result.assigned
        elif isinstance(node, _rubric_markers._ASSIGNMENTS) and isinstance(result, FormatCalculation):
            assignments = [node]
        elif isinstance(result, (Summary, Quantities)):
            names = result.names if isinstance(result, Quantities) else (
                result.quantities.names if result.quantities is not None else [])
            found = []
            for name in names:
                try:
                    target = ast.parse(name, mode="eval").body
                except SyntaxError:
                    continue
                found.append((target, self._target_value(target), False))
            return found or None
        else:
            return None
        finds = set()
        if options is not None and options.find:
            finds = {ast.unparse(t) for a in _rubric_markers.found_assignments(node, options.find_rows)
                     for t in _flat_targets(a)}
        found = []
        for assignment in assignments:
            for target in _flat_targets(assignment):
                find = ast.unparse(target) in finds
                if _indices.is_indexed(target, self.namespace) and isinstance(target.value, ast.Name):
                    target = target.value  # t[i] = ... gives t
                found.append((target, self._target_value(target), find))
        return found or None

    def _after_statement(self, options):
        """Keep the equations the statement made for the solver, with its
        label's number and the cell, and solve what can be solved now if
        the solver is on (roadmap feature 4), adding the report"""
        lenient = self.lenient
        if lenient is None:
            return
        registry = lenient.registry
        for entry in registry.entries.values():
            if entry.cell is None:
                entry.cell = self._cell  # the statement made it
        problems = []
        method = options.solve if options is not None else None
        if method is not None and not any(rel.given is None for rel in lenient.pending):
            # the cell's first line is the %%kilojoule line
            logger.warning("%%%%kilojoule cell, line %s: `solve=%s` applies to no equation the solver uses: "
                           "the line has no unknown", lenient.line, method)
        if lenient.pending:
            label = options.label if options is not None else None
            number = self._labels.get(label) if label else None
            for rel in lenient.pending:
                rel.cell, rel.label, rel.method = self._cell, number, method
                if rel.op is not None:
                    registry.limits.append(rel)  # a limit, for the optimizer
                elif rel.given is not None:
                    registry.given[rel.target] = rel
                else:
                    registry.relations.append(rel)
                if rel.problem is not None:
                    problems.append(rel)
            lenient.pending = []
        if not self.solve:
            return
        for rel in problems:
            self._add_markdown(f"**Not used by the solver:** {rel.reference()}: {rel.problem}.")
        try:
            blocks = _solver.solve(registry, self.namespace, self.solve_method, self._cell,
                                   add_column=lambda base, value, index: lenient.add_column(
                                       base, value, f"{base}[{index!r}] (solved)", index))
        except Exception as error:
            # a fault in the solver: shown, and the cell goes on
            logger.exception("the solver failed after line %s", lenient.line)
            self._add_markdown(f"**The solver failed** after line {lenient.line}: "
                               f"{type(error).__name__}: {error}")
            return
        if blocks:
            self._add_markdown(self._solver_report(blocks))
        if any(block.solved for block in blocks):
            self._add_markdown(self._show_solved_lines())

    # ------------------------------------------------- redrawing (feature 4)

    def _keep_for_redraw(self, index, node, options, result, start):
        """If the statement just shown has unknowns and the cell solves,
        put a placeholder where its output went, so that once the solver
        gives its unknowns values it can be drawn again as a full
        calculation (roadmap feature 4, D96)"""
        if not (self.solve or self._optimizing) or self.lenient is None or self._in_compound:
            return
        if isinstance(result, FormatCalculation):
            if not result.unknown or result.declaration or result.error:
                return
        elif not (isinstance(result, _CheckedEquation) and getattr(result, "unknown", False)):
            return
        registry = self.lenient.registry
        if any(_solver.is_function_variable(name, registry)
               and not _solver.called_only(node, name, _solver.function_variable_name(name, registry))
               for name in self.lenient.missing(_reads(node))):
            return  # a differential equation: its solution is in the report
        shown = self.cell_output[start:]
        token = f"\x00redraw{len(self._redraws)}\x00"
        self.cell_output = self.cell_output[:start] + (token + "\n\n" if shown else "")
        reads = _reads(node)
        names = {
            n.id for n in ast.walk(reads) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        shown = shown.rstrip("\n") if shown else ""
        self._redraws[token] = _Redraw(
            index, node, options, shown, first=shown, result=result,
            reads={n: self.namespace[n] for n in names if n in self.namespace},
            unknowns=frozenset(self.lenient.missing(reads)))

    def _show_solved_lines(self, own=True) -> str:
        """Draw the lines that values just found complete: this cell's
        and earlier cells'. In place (D96, D98), each where it was shown,
        the earlier cells' outputs updated. In the report (D216,
        ``solver.solved_lines``), each stays as first shown, and what's
        returned is the lines drawn with the values, earlier cells' first,
        to go after the report of what was solved.

        :param own: whether this cell's own lines are drawn too
        :returns: the solved lines as Markdown, for the report; empty in
            place
        """
        solved = []
        others = [o for o in _unknowns.registry(self.namespace).outputs if o is not self]
        written, self._written_relations = self._written_relations, []
        for output in others + [self] * own:
            mine = output is self
            drawn = output._redraw_ready(by=None if mine else self._cell, in_report=self._in_report)
            if drawn and not mine:
                self._touch(output)  # drawn again there, or its marks taken off
            # an equation whose solution the report wrote out isn't drawn again in it (D218)
            solved += [redraw.solved for redraw in drawn
                       if redraw.solved and not any(
                           rel.line == redraw.node.lineno + 1 and output._cell.same(rel.cell, rel.statement)
                           for rel in written)]
        return "\n\n".join(solved)

    def _redraw_ready(self, by=None, in_report=False) -> list:
        """Draw again each line kept for it whose unknowns all have values
        from the solver now: as the cell would have shown it had they been
        known, with the solved values in the ``solved`` style, and the
        other names' values as they were when it ran. Its assignment isn't
        kept: the values it would store are put back, so a solved value
        keeps where it came from.

        :param by: the cell whose solve gave the values, if it's another
            (D98)
        :param in_report: whether the line keeps its symbolic form in
            its place, its names in the styles they have now (D219), and
            what's drawn is kept for the report (D216)
        :returns: the lines drawn again
        """
        lenient = self.lenient
        drew = []
        for token, redraw in self._redraws.items():
            if not self._ready(redraw) or (redraw.done and not self._stale(redraw)):
                continue
            redraw.done, redraw.by = True, by
            saved = self._targets(redraw.node)
            # names a later line gave other values: as the line read them
            then = [(name, _solver.current(name, self.namespace)) for name, value in redraw.reads.items()
                    if self.namespace.get(name, _solver._MISSING) is not value]
            for name, _ in then:
                self.namespace[name] = redraw.reads[name]
            start = len(self.cell_output)
            self.lenient = None
            quiet = logging.getLogger(__name__).level
            logging.getLogger(__name__).setLevel(logging.ERROR)  # its markers were warned about already
            symbolic = None
            try:
                value = self.process_node(redraw.node, redraw.options)
                drawn = self.cell_output[start:]
                if in_report:
                    # in its place: its symbolic form alone, each name in the style it has now, so a
                    # name that was an unknown loses its mark, or has the mark of a value found (D219)
                    self.cell_output = self.cell_output[:start]
                    try:
                        self.process_node(redraw.node, _symbolic_only(redraw.options))
                        symbolic = self.cell_output[start:]
                    except Exception:
                        logger.debug("line %d's symbolic form couldn't be drawn again", redraw.node.lineno + 1,
                                     exc_info=True)
            except Exception:
                logger.debug("line %d couldn't be drawn again", redraw.node.lineno + 1, exc_info=True)
                continue
            finally:
                logging.getLogger(__name__).setLevel(quiet)
                self.lenient = lenient
                self.cell_output = self.cell_output[:start]
                for name, old in saved + then:
                    _solver.restore(name, old, self.namespace)
                redraw.drawn = self._values(redraw)  # not tried again with them
            if in_report:
                redraw.solved = drawn.rstrip("\n")
                redraw.markdown = redraw.first if symbolic is None else symbolic.rstrip("\n")
            else:
                redraw.markdown, redraw.solved = drawn.rstrip("\n"), ""
            drew.append(redraw)
            if redraw.index in self._captured:
                self._captured[redraw.index] = value
        return drew

    def _undraw(self) -> bool:
        """Show each line drawn again whose values have since been cleared
        as it was first shown, with its unknowns (D98)

        :returns: whether a line was put back
        """
        changed = False
        for redraw in self._redraws.values():
            if redraw.done and not self._ready(redraw):
                redraw.done, redraw.markdown, redraw.by, redraw.drawn = False, redraw.first, None, {}
                redraw.solved = ""
                if redraw.index in self._captured:
                    self._captured[redraw.index] = redraw.result
                changed = True
        return changed

    def _ready(self, redraw) -> bool:
        """Whether line `redraw` can be drawn again: each unknown it read,
        and each name or table entry it assigns, has the value the solver
        or an assignment to the unknown (D31) gave it, and every other name
        it reads has a value"""
        registry = _unknowns.registry(self.namespace)
        if set(self.lenient.missing(_reads(redraw.node))) - set(redraw.reads) - set(redraw.unknowns):
            return False
        names = list(redraw.unknowns) + [name for name, _ in self._targets(redraw.node)]
        return all(_solver.sourced(name, registry, self.namespace) for name in names)

    def _values(self, redraw) -> dict:
        """The values line `redraw`'s unknowns and targets have now"""
        names = list(redraw.unknowns) + [name for name, _ in self._targets(redraw.node)]
        return {name: _solver.current(name, self.namespace) for name in names}

    def _stale(self, redraw) -> bool:
        """Whether line `redraw` was drawn again with values the solver
        has since replaced"""
        return any(value is not redraw.drawn.get(name) for name, value in self._values(redraw).items())

    def _drawn_note(self) -> str:
        """The lines another cell's solve drew again, and which cell"""
        by = {}
        for redraw in self._redraws.values():
            if redraw.done and redraw.by is not None and not redraw.solved:
                by.setdefault(redraw.by, []).append(redraw.node.lineno + 1)
        parts = []
        for cell, rows in by.items():
            rows = sorted(rows)
            lines = ("line " if len(rows) == 1 else "lines ") + _solver._join([str(r) for r in rows])
            parts.append(f"**Drawn again** with values solved in {cell.text()}: {lines}")
        return "\n\n".join(parts)

    def _targets(self, node) -> list:
        """``(name, value)`` for each name or table entry assignment
        `node` stores into, with the value it has now"""
        if not isinstance(node, ast.Assign):
            return []
        evaluator = Evaluator(self.namespace)
        found = []

        def visit(target):
            match target:
                case ast.Name(id=name):
                    found.append((name, _solver.current(name, self.namespace)))
                case ast.Tuple(elts=elements) | ast.List(elts=elements):
                    for element in elements:
                        visit(element)
                case ast.Subscript(value=ast.Name(id=base)) if _indices.is_indexed(target, self.namespace):
                    found.append((base, _solver.current(base, self.namespace)))  # t[i] = ... gives t
                case ast.Subscript(value=ast.Name(id=base)) if base in self.namespace:
                    index = evaluator.outcome(target.slice)
                    cell = _unknowns.table_cell(self.namespace[base], index.value, base) if index.ok else None
                    if cell is not None:
                        found.append((cell, _solver.current(cell, self.namespace)))
                    else:
                        found.append((ast.unparse(target), _solver._MISSING))
                case _:
                    found.append((ast.unparse(target), _solver._MISSING))

        for target in node.targets:
            visit(target)
        return found

    def _filled(self, output) -> str:
        """`output` with each line kept for redrawing in its place, drawn
        again if it could be"""
        for token, redraw in self._redraws.items():
            output = output.replace(token, redraw.markdown)
        return output

    def _solver_report(self, blocks) -> str:
        """What the solver did after a statement, as Markdown: for each
        block, the equations (D32) and the values, or why not"""
        from . import styles

        parts = []
        for block in blocks:
            used = list(block.relations) + list(block.given) + list(block.checks)
            refs = _solver.references(used, self._cell)
            names = ", ".join(f"${_solver.name_latex(v)}$" for v in block.variables)
            if not block.solved:
                parts.append(f"**Not solved:** {refs} for {names}: {block.note}.")
                continue
            how = _solver.HOW[block.method]
            text = f"**Solved** {refs} for {names}, {how}"
            if block.note:
                text += f" ({block.note})"
            written = self._written(block) if self._in_report else None
            rows = []
            for name, value in block.values.items():
                shown = styles.apply('solved', matrix_symbol(_solver.name_latex(name), value))
                if isinstance(value, _calculus.SolvedFunction):
                    # T(t) = its closed form, or how it was solved
                    variable = _solver.name_latex(str(value.symbol))
                    rows.append(f"  {shown}\\left( {variable} \\right) &= {value.describe_latex(significant_figures)}")
                elif written is not None and name in written.rows:
                    # T_2 = T_1 + h/c_p, then with the values, then its value (D218)
                    stages = [*written.rows[name], numeric_to_string(value).strip()]
                    rows.append(f"  {shown} &= " + " \\\\\n    &= ".join(stages))
                else:
                    rows.append(f"  {shown} &= {numeric_to_string(value)}")
            parts.append(text + ":\n\n\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}")
        return "\n\n".join(parts)

    def _written(self, block):
        """Solved `block`'s solution written out with symbols
        (:mod:`kilojoule._showcalc.solution`), if it was solved
        symbolically and can be; else ``None``. Its equations are then
        kept as the ones the report needn't draw again (D218)."""
        from . import styles
        from ._showcalc import solution

        if block.method != "symbolic":
            return None

        def name_latex(name):
            role = _unknowns.known_role(self.namespace, _solver.current(name, self.namespace))
            return styles.apply(role, _solver.name_latex(name))

        symbol = {"\\cdot": "dot", "\\times": "times"}.get(multiplication_symbol.strip())
        try:
            found = solution.written(block, block.unknowns, self.namespace, name_latex, numeric_to_string,
                                     mul_symbol=symbol, timed=_solver._timed)
        except solution.NotWritten as why:
            logger.debug("the solution of %s isn't written out: %s", block.variables, why)
            return None
        except Exception:
            # a fault in writing it out: the report gives the values, and the cell goes on
            logger.debug("the solution of %s couldn't be written out", block.variables, exc_info=True)
            return None
        self._written_relations += found.relations
        return found

    def _cleared_note(self) -> str:
        """Values the cell cleared that other cells' equations helped
        solve: those cells need to run again"""
        registry = _unknowns.registry(self.namespace)
        lines = []
        for name, cells in self._cleared:
            if _solver.sourced(name, registry, self.namespace):
                continue  # solved again since
            where = ", ".join(c.text() for c in cells)
            lines.append(f"- ${_solver.name_latex(name)}$ was solved with equations from {where} too: "
                         f"run {'it' if len(cells) == 1 else 'them'} again to solve it")
        if not lines:
            return ""
        return "**Solved values cleared**\n\n" + "\n".join(lines)

    def _number_labels(self, cell, options):
        """Number the cell's labels (``#[eq:first-law]``) in the order they're
        written, before it runs, so a reference to an equation further down
        the cell finds its number: those of calculations, ``#=`` lines,
        ``==`` statements and ``Equation(...)`` statements that are shown,
        not in a loop (see :mod:`kilojoule._showcalc.labels`)"""
        in_loops = cell.loop_rows
        for key, option in sorted(
            ((k, o) for k, o in options.items() if o.label is not None and not o.hide),
            key=lambda item: item[1].label_row,
        ):
            if isinstance(key, _rubric_markers.EquationRef):
                if key.row not in in_loops:
                    self._labels.number(option.label)
                continue
            if isinstance(key, _rubric_markers.LoopRef):
                continue  # a loop in a body: not numbered (warned when it runs)
            node = cell.statements[key].node
            if isinstance(node, (ast.Assign, ast.AugAssign)) or (
                isinstance(node, ast.Expr)
                and (_equations.is_comparison(node.value) or _equations.is_limit(node.value)
                     or self._makes_equation(node.value))
            ):
                self._labels.number(option.label)

    def _add_markdown(self, text):
        """Add `text` to `self.cell_output` as a Markdown block of its own

        The blank lines around it are dropped, and a blank line ends it, so
        it never runs into the next block: two strings stay two
        paragraphs, and a heading after a state table (HTML) is still a
        heading. Text that is only whitespace adds nothing.
        """
        lines = text.split("\n")
        while lines and not lines[0].strip():
            del lines[0]
        while lines and not lines[-1].strip():
            del lines[-1]
        if lines:
            self.cell_output += "\n".join(lines) + "\n\n"

    def _item_values(self, stmt):
        """The values a marked statement assigned, as its rubric item
        records them (D136): ``[{"target", "find", "value"}]``; a value
        still unknown when the statement ran is read again (the solver's,
        once solved)"""
        found = []
        for target, value, find in (getattr(self, "_marked_values", {}).get(stmt) or ()):
            if value is _solver._MISSING or _unknowns.contains_unknown(value):
                value = self._target_value(target)
            record = _rubric_answers.value_record(value)
            if record is not None:
                found.append({"target": ast.unparse(target), "find": find, "value": record})
        return found

    def _rubric_payload(self, rubric_markers, captured, options=None):
        """Build the rubric items for this run of the cell (``None`` if the
        cell has no markers) and record them for :func:`export_rubric`

        :param rubric_markers: :class:`~kilojoule.rubric._markers.CodeMarker`
            list from :func:`~kilojoule.rubric._markers.scan_code`
        :param captured: statement index -> what :meth:`process_node`
            returned for it (a :class:`FormatCalculation`, or an
            expression's value)
        :param options: statement index ->
            :class:`~kilojoule.rubric._markers.DisplayOptions`; a
            statement's ``show=`` letters stand in for the cell's display
        :returns: a JSON-serializable dict, or ``None``
        """
        if not rubric_markers:
            return None
        options = options or {}
        items = []
        for cm in rubric_markers:
            mk = cm.marker
            shown = getattr(options.get(cm.stmt), "show", None)
            cell_display = shown or ("snr" if self.progression else "sr")
            item = {
                "kind": mk.kind,
                "points": mk.points,
                "part": mk.part,
                "label": mk.text,
                "display": mk.display or self.rubric_display or cell_display,
                "line": cm.line,
            }
            if mk.manual:
                item["manual"] = True
            if mk.tol is not None:
                item["tol"] = mk.tol
            values = self._item_values(cm.stmt)
            if values:
                item["values"] = values
            if cm.equation is not None or isinstance(captured.get(cm.stmt), Equation):
                # a #= line, or an Equation(...) statement
                ref = cm.stmt if cm.equation is None else _rubric_markers.EquationRef(cm.equation)
                equation = captured.get(ref)
                if equation is not None:
                    item["display"] = mk.display or self.rubric_display or equation.stages
                    item["math"] = " \\\\ ".join(equation.rows(item["display"]))
            elif cm.stmt is not None:
                value = captured.get(cm.stmt)
                if isinstance(value, FormatCalculation):
                    item["latex"] = value.rubric_parts
                elif isinstance(value, str):
                    item["text"] = value
                elif isinstance(value, _Shown):
                    # an if statement: its "Since" line, then its branch's
                    # calculations and strings
                    item["steps"] = value.steps
                elif isinstance(value, (Summary, Quantities)):
                    item["math"] = value.rubric_math()
                    if not item["math"]:
                        item["warning"] = f"line {cm.line}: the marked summary has no quantities to show"
                    elif getattr(value, "state_tables", None) and str(value.state_tables).strip():
                        item["warning"] = (
                            f"line {cm.line}: the rubric gets this summary's quantities "
                            "but not its state tables"
                        )
                else:
                    item["warning"] = (
                        f"line {cm.line}: the marked statement isn't a calculation, a "
                        "string, or a Summary, so only the marker's text is used"
                    )
            items.append(item)
        payload = {
            "version": 1,
            "source_sha1": _rubric_markers.cell_hash(self.cell_string),
            "items": items,
        }
        # the cell's latest run, kept for export_rubric() in this kernel session
        _rubric_markers.SESSION_RUNS[payload["source_sha1"]] = [payload]
        return payload

    def process_equation(self, equation, options=None):
        """Show a ``#=`` line, adding its block to `self.cell_output`

        Its sides are rendered as a calculation's are, but nothing runs
        (see :mod:`kilojoule._showcalc.equations`): the symbolic form, and
        with ``n`` (``#[show=sn]``, or ``display.equation_show``) the
        known values substituted.

        :param equation: the :class:`~kilojoule._showcalc.parse.EquationPart`
        :param options: its markers'
            :class:`~kilojoule.rubric._markers.DisplayOptions`: `hide`,
            `box` and `show` (``s`` and ``n``)
        :returns: the :class:`Equation`, for the rubric
        """
        line = equation.line
        row = line.row + 1  # the cell's first line is the %%kilojoule line
        if options is not None and options.passes:
            logger.warning("%%%%kilojoule cell, line %d: `passes=` applies only to a loop (`for` or `while`)", row)
        try:
            equation = Equation._of_line(line.sides, self.namespace, factors=_factors_option(options))
        except Exception as e:
            e.add_note(f"in this %%kilojoule line:\n{row}\t#= {_rubric_markers.equation_text(line.sides)}")
            raise
        return self._show_equation(equation, options, row)

    def _show_equation(self, equation, options, row):
        """Add `equation` (a ``#=`` line's, or an ``Equation(...)``
        statement's) to `self.cell_output`, as its markers' `options` say
        (:meth:`_apply_options`)"""
        self._apply_options(equation, options, row)
        if not equation.hide:
            self._add_markdown(equation.markdown())
        return equation

    def _apply_options(self, equation, options, row):
        """Apply a ``#=`` line's or an ``Equation(...)`` statement's
        markers' `options` to `equation`: their ``show=`` letters replace
        the equation's (an ``r`` is dropped, with a warning), their
        ``box``, ``emph`` and ``hide`` add to the equation's own, their label
        replaces its own and numbers it, and each of their ``tex.``
        options replaces the equation's of the same key

        :param row: the line in the cell, for a warning
        """
        if options is not None:
            if options.label:
                equation.label = options.label
                equation.number = self._labels.number(options.label)
            if options.show:
                if "r" in options.show and "r" not in equation.LETTERS:
                    logger.warning(
                        "%%%%kilojoule cell, line %d: an equation has no result, so `show=` takes only s and n", row
                    )
                if "n" in options.show and equation.sides and all(_equations.is_atom(s) for s in equation.sides):
                    logger.warning(
                        "%%%%kilojoule cell, line %d: a line of raw LaTeX ($…$) has no values to substitute, "
                        "so `show=n` shows it as written", row
                    )
                equation.stages = equation._stages_for(options.show)
            if options.box:
                equation.box = True
            if options.emph:
                equation.emph = True
            if options.hide:
                equation.hide = True
            if options.tex:
                equation.tex = {**equation.tex, **options.tex}
        return equation

    def process_node(self, node, options=None):
        """Process a single top-level statement, adding its output to
        `self.cell_output`

        Assignments are formatted as an equation progression via
        :class:`FormatCalculation`, an augmented one (``x += y``) as
        ``x = x + y`` (see :func:`~kilojoule._showcalc.render.as_assignment`);
        bare expressions are evaluated and their `str()` added (nothing for
        ``None``, as in IPython; a string written in the cell is indented
        like a docstring, see :func:`inspect.cleandoc`). An ``if``
        statement shows the branch that ran, introduced by its condition
        ("Since ...:"), and a ``for`` loop each assignment once and then
        a line per pass (see :meth:`_process_compound`). Anything else
        (imports, function defs, ``while`` loops, ...) is executed directly. An error raised
        gets a note giving the statement's cell lines.

        :param node: the `ast.stmt` node to process
        :param options: the statement's
            :class:`~kilojoule.rubric._markers.DisplayOptions`, from its
            markers: `hide` runs it without adding its output (it is still
            formatted, for the rubric), and `box` and `show` apply to an
            assignment's equation, and `passes` to a loop
        :returns: the :class:`FormatCalculation` for an assignment, the
            value of a bare expression, what an ``if`` or ``for`` showed, or ``None``
            for anything else
        """
        source_code = get_node_source(node, self.input_lines)
        hide = options is not None and options.hide
        displayed = options is not None and (options.box or options.emph or options.show)
        if displayed and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            # an expression's waits for its value: Equation(...) takes them
            self._warn_box_show(node)
        labeled = options is not None and options.label
        if labeled and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            self._warn_label(node.lineno + 1)
        texed = options is not None and options.tex
        if texed and not isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)):
            self._warn_tex(node.lineno + 1)
        if options is not None and (options.plot or options.table) and self._optimization_call(node) is None:
            logger.warning(
                "%%%%kilojoule cell, line %d: `plot` and `table` apply only to an optimizer's call "
                "(maximize, minimize, target or tradeoff)",
                node.lineno + 1,
            )
        if options is not None and options.passes and not isinstance(node, (ast.For, ast.While)):
            logger.warning(
                "%%%%kilojoule cell, line %d: `passes=` applies only to a loop (`for` or `while`)",
                node.lineno + 1,
            )
        match node:
            case ast.Assign() | ast.AugAssign() | ast.Expr():
                markdown, value = self._format_statement(node, source_code, options)
                if isinstance(value, Equation):
                    # Equation(...) or e = Equation(...): its markers apply
                    return self._show_equation(value, options, node.lineno + 1)
                if displayed and isinstance(node, ast.Expr):
                    self._warn_box_show(node)
                if texed and isinstance(node, ast.Expr):
                    self._warn_tex(node.lineno + 1)
                if labeled and isinstance(value, FormatCalculation) and not value.error:
                    markdown = _labels.tag(markdown, self._labels.number(options.label), options.label)
                elif labeled:
                    self._warn_label(node.lineno + 1)
                if not hide:
                    self._add_markdown(markdown)
                if isinstance(value, FormatCalculation) and value.error:
                    raise value.error
                return value
            case ast.If() | ast.For() | ast.While() if self._uses_unknowns(node):
                return None
            case ast.If() | ast.For() | ast.While():
                self._in_compound = True
                try:
                    return self._process_compound(node, source_code, options)
                except NameError as e:
                    self._skip_or_raise(node, e)
                finally:
                    self._in_compound = False
            case _:
                try:
                    exec(source_code, self.namespace)
                except NameError as e:
                    e.add_note(_source_note(node, source_code))
                    self._skip_or_raise(node, e)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise

    def _makes_equation(self, value) -> bool:
        """Whether expression `value` is a call of :class:`Equation`
        (``Equation(...)``, ``kj.Equation(...)``)"""
        if not (isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute))):
            return False
        try:
            return eval(compile(ast.Expression(value.func), "<kilojoule>", "eval"), self.namespace) is Equation
        except Exception:
            return False

    @staticmethod
    def _warn_label(row):
        logger.warning(
            "%%%%kilojoule cell, line %d: a label (`eq:...`) applies only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `a == b`, `Equation(...)`), not in a loop",
            row,
        )

    @staticmethod
    def _warn_tex(row):
        logger.warning(
            "%%%%kilojoule cell, line %d: `tex.` options apply only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `a == b`, `Equation(...)`)",
            row,
        )

    @staticmethod
    def _warn_box_show(node):
        logger.warning(
            "%%%%kilojoule cell, line %d: `box`, `emph` and `show=` apply only to a calculation (`x = ...`) "
            "or an equation (`#= ...`, `Equation(...)`)",
            node.lineno + 1,
        )

    def _uses_unknowns(self, node) -> bool:
        """In lenient mode, whether ``if`` or loop `node` reads an
        undefined name: it isn't run, and each name it would assign that
        isn't defined is an unknown"""
        lenient = self.lenient
        if lenient is None:
            return False
        node = _cancels.without(node, self.namespace)
        lenient.begin(node.lineno + 1, node)
        missing = lenient.missing(node, assigned_inside=True)
        if not missing:
            return False
        for name in sorted(missing):
            lenient.supply(name)
        self._unknown_targets(node, missing)
        lenient.skip(lenient.supplied)
        return True

    def _unknown_targets(self, node, depends):
        """Make each name `node` assigns that isn't defined an unknown"""
        lenient = self.lenient
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                if not lenient.defined(child.id) and child.id not in lenient.made:
                    lenient.make_unknown(child.id, None, depends)

    def _skip_or_raise(self, node, error):
        """A statement that isn't an assignment or an expression (an
        ``if``, a loop, a ``def``) raised `error`, a ``NameError``: raise
        it, or in lenient mode, if the name isn't defined, carry on

        The name is an unknown, and so is each name the statement would
        have assigned that isn't defined. It may have run in part (some
        passes of a loop): the list at the end of the cell says it wasn't
        run.
        """
        lenient = self.lenient
        name = getattr(error, "name", None)
        if lenient is None or not name or lenient.defined(name):
            raise error
        lenient.begin(node.lineno + 1, node)
        lenient.supply(name)
        self._unknown_targets(node, {name})
        lenient.skip(lenient.supplied)

    def _format_statement(self, node, source_code, options=None):
        """Run an assignment or expression statement and format it

        A formula it calls (:mod:`kilojoule.formulas`) is shown expanded
        where it can be (:mod:`kilojoule._showcalc.formulas`), with a
        line under it naming the formula, its source and case; a formula
        used outside its range has a note under the line rather than a
        warning (a warning if the line isn't shown).

        :returns: ``(markdown, value)``: its output (``""`` for none) and
            the :class:`FormatCalculation` for an assignment (whose `error`
            is set if running it raised) or the expression's value; for
            ``Equation(...)`` or ``e = Equation(...)``, the :class:`Equation`
        """
        from .formulas._formula import range_notes

        canceled = self._canceled(node, source_code)
        if canceled is None:
            expansion = _formulas.expand(node, self.namespace, self.input_lines)
        else:
            # it runs, and is shown but for its symbolic form, without them
            node, source_code = canceled.node, canceled.source
            expansion = _cancels.expand(canceled, self.namespace, self.input_lines)
        # in a loop or an if, a range warning stays a warning: a loop's
        # lines don't show the notes under a statement
        collect = contextlib.nullcontext([]) if self._in_compound else range_notes()
        with collect as outside, _matrix.line([node], self.namespace):
            if expansion is None:
                markdown, value = self._format_plain(node, source_code, options, canceled=canceled)
            else:
                with expansion.bound():
                    markdown, value = self._format_plain(node, source_code, options, expansion, canceled)
        shown_with = isinstance(value, (FormatCalculation, Equation))
        notes = (expansion.notes() if expansion is not None and shown_with else [])
        notes += [note.markdown for note in outside]
        if notes:
            markdown = self._with_notes(markdown, value, notes)
        if outside and (not markdown or (options is not None and options.hide)):
            for note in outside:
                note.warn()
        return markdown, value

    def _canceled(self, node, source_code):
        """Statement `node` with its canceled terms (``cancel(x)``) and
        without, a :class:`~kilojoule._showcalc.cancels.Statement`, or
        ``None`` if it cancels nothing"""
        try:
            return _cancels.read(node, source_code, self.namespace)
        except (TypeError, ValueError) as e:
            e.add_note(_source_note(node, source_code))
            raise

    @staticmethod
    def _with_notes(markdown, value, notes):
        """`markdown` with `notes` (Markdown lines) under it, and in the
        equation or calculation `value`, so it keeps them"""
        text = "\n\n".join(notes)
        if isinstance(value, Equation):
            value.note = f"{value.note}\n\n{text}" if value.note else text
            return "" if value.hide else value.markdown()
        if isinstance(value, FormatCalculation):
            value.output_string = f"{value.output_string.rstrip()}\n\n{text}\n"
            return value.output_string
        return f"{markdown}\n\n{text}" if markdown else markdown

    def _format_plain(self, node, source_code, options=None, expansion=None, canceled=None):
        """:meth:`_format_statement`, with the formula calls in `expansion`
        (an :class:`~kilojoule._showcalc.formulas.Expansion`) shown
        expanded, if given, and the terms `canceled` struck through"""
        lenient = None if self._in_compound else self.lenient
        call = self._optimization_call(node)
        if call is not None:
            # maximize(eta_th): runs with the cell's unknowns as symbols
            return self._optimization(node, call, source_code, lenient, options)
        if expansion is not None and expansion.bare is not None:
            # formulas.NAME(...) giving every symbol: an equation
            return self._formula_equation(node, source_code, lenient, options, expansion)
        if isinstance(node, ast.Expr) and (_equations.is_comparison(node.value)
                                           or _equations.is_limit(node.value)):
            # lhs == rhs: an equation, checked when its values are known;
            # x >= 0.88: a limit, checked the same way
            equation = self._comparison(node, source_code, lenient, options, expansion, canceled)
            return ("" if equation.hide else equation.markdown()), equation
        if isinstance(node, ast.Expr):
            if lenient is not None and isinstance(node.value, ast.TemplateStr):
                # t"...": an undefined name is an unknown, shown highlighted
                lenient.begin(node.lineno + 1, node)
                for name in sorted(lenient.missing(node.value)):
                    lenient.supply(name)
                outcome = Evaluator(self.namespace, lenient).outcome(node.value)
                if not outcome.ok:
                    outcome.error.add_note(_source_note(node, source_code))
                    raise outcome.error
                result = outcome.value
            elif lenient is not None:
                lenient.begin(node.lineno + 1, node)
                missing = lenient.missing(node.value)
                if missing:
                    # it uses an unknown: it isn't run
                    for name in sorted(missing):
                        lenient.supply(name)
                    lenient.skip(lenient.supplied)
                    return "", None
                outcome = Evaluator(self.namespace, lenient).outcome(node.value)
                if not outcome.ok and (lenient.supplied or lenient.families):
                    # it uses an unknown: it isn't run
                    lenient.skip(lenient.supplied)
                    return "", None
                if not outcome.ok:
                    outcome.error.add_note(_source_note(node, source_code))
                    raise outcome.error
                result = outcome.value
            else:
                try:
                    result = eval(source_code, self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
            if result is None:
                return "", result
            if isinstance(result, Template):
                # t"...": text with live values
                try:
                    markdown = _labels.references(_text.render(result, self.namespace), self._labels)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                return markdown, markdown
            if isinstance(result, Equation):
                return ("" if result.hide else result.markdown()), result
            if isinstance(result, Text):
                return ("" if result.hide else result.markdown), result.markdown
            if _unknowns.contains_unknown(result):
                return f"${numeric_to_string(result)}$", result
            if isinstance(result, str) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
                # \eqref{eq:...} in it: the label's number
                return _labels.references(inspect.cleandoc(result), self._labels), result
            return str(result), result
        match node:
            case ast.Assign() if _indices.names_index(node.value, self.namespace):
                # i, j = kj.Index("i j") and delta = kj.kronecker: names for
                # the notation, with nothing to show
                try:
                    exec(source_code, self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                return "", None
            case ast.Assign(targets=[target]) if self._makes_equation(node.value):
                # e = Equation("..."): shown as the equation, not a calculation
                try:
                    exec(source_code, self.namespace)
                except Exception as e:
                    e.add_note(_source_note(node, source_code))
                    raise
                equation = Evaluator(self.namespace).outcome(target).value
                return ("" if equation.hide else equation.markdown()), equation
        shown = node if expansion is None else expansion.node
        written = None
        if canceled is not None:
            written = canceled.written
            written = (as_assignment(written) if isinstance(written, ast.AugAssign) else written).value
        assignment = as_assignment(shown) if isinstance(shown, ast.AugAssign) else shown
        if hasattr(shown, "kilojoule_source"):
            assignment.kilojoule_source = shown.kilojoule_source
        formatted_calc = FormatCalculation(
            assignment,
            namespace=self.namespace,
            progression=self.progression,
            verbose=self.verbose,
            symbolic=self.symbolic,
            numeric=self.numeric,
            source_code=source_code,
            input_lines=self.input_lines if expansion is None else expansion.lines,
            solver_source=None if expansion is None or not expansion.expanded else expansion.source,
            show=options.show if options is not None else None,
            box=options is not None and options.box,
            emph=options is not None and options.emph,
            expand=options is not None and options.expand,
            tex=options.tex if options is not None else None,
            factors=options.factors if options is not None else None,
            canceled=written,
            raise_errors=False,
            lenient=lenient,
            **self.kwargs,
        )
        return formatted_calc.output_string, formatted_calc

    def _comparison(self, node, source_code, lenient, options=None, expansion=None, canceled=None):
        """A ``lhs == rhs`` statement (or a chain, ``a == b == c``) as a
        :class:`_CheckedEquation`

        Its sides are rendered as a calculation's right side is. When
        every value is known, a row with each side's value says whether
        they agree (:func:`~kilojoule._showcalc.equations.compare`). In
        lenient mode an undefined name is an unknown: the equation is
        shown with it highlighted, by default in its symbolic form only
        (`unknown_stages`), and isn't checked. Nothing is assigned.

        :param expansion: the statement with the formula calls in it
            expanded (:mod:`kilojoule._showcalc.formulas`): its sides
            are rendered, and the sides as written give the values; for
            a bare call giving every symbol, its sides are the formula's,
            and the values those the call gives
        :raises Exception: what evaluating a side raised, as Python would
            (an undefined name, in strict mode), with the statement's
            cell lines in a note
        """
        bare = expansion is not None and expansion.equation is not None
        compare = node.value
        if expansion is not None:
            compare = expansion.equation if bare else expansion.node.value
        shown = [compare.left, *compare.comparators]
        sides = shown if bare else [node.value.left, *node.value.comparators]
        evaluator = Evaluator(self.namespace, lenient)
        renderer = Renderer(evaluator, self.input_lines if expansion is None else expansion.lines)
        unknown = False
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            missing = lenient.missing(node.value)
            for name in sorted(missing):
                lenient.supply(name)
            unknown = bool(missing)
        if _factors_option(options):
            # each side's conversions as factors, in its own units (feature 16)
            renderer.plan = _conversions.plan(evaluator, self.namespace)
            for side in shown:
                renderer.plan.add(side, renderer.plan.value_units(side))
        rendered = [renderer.displayed(side, renderer.render(side)) for side in shown]
        if canceled is not None:
            compared = canceled.written.value
            lines = self.input_lines if expansion is None else expansion.lines
            rendered = [Rendered(_cancels.symbolic(side, self.namespace, lenient, lines)[0], r.numeric)
                        for side, r in zip([compared.left, *compared.comparators], rendered)]
        values = None
        if bare and not unknown:
            # the values the call gives (a Balance), in the formula's units
            outcome = evaluator.outcome(node.value)
            if outcome.ok:
                lhs, rhs = outcome.value.lhs, outcome.value.rhs
                try:
                    rhs = rhs.to(lhs.units)  # kJ/s -> kW
                except Exception:
                    pass
                values = [lhs, rhs]
            elif lenient is not None and (lenient.supplied or lenient.families):
                unknown = True
            else:
                outcome.error.add_note(_source_note(node, source_code))
                raise outcome.error
        elif not unknown or _unknowns.only_calculates(node.value, self.namespace):
            outcomes = [evaluator.outcome(side) for side in sides]
            failed = next((o for o in outcomes if not o.ok), None)
            if failed is not None and lenient is not None and (lenient.supplied or lenient.families):
                unknown = True  # a function's body used an unknown
            elif failed is not None:
                failed.error.add_note(_source_note(node, source_code))
                raise failed.error
            else:
                try:
                    for side in sides:
                        _indices.check(side, self.namespace)
                    values = _index.aligned([o.value for o in outcomes])
                except (TypeError, ValueError) as error:
                    if not unknown:
                        error.add_note(_source_note(node, source_code))
                        raise
                unknown = unknown or any(_unknowns.contains_unknown(v) for v in values or ())
        if (options is not None and options.expand and len(rendered) == 2
                and any(_nabla.uses(side, self.namespace) for side in shown)):
            # the operators written out, in a row after the first
            written = [_nabla.written_out(renderer, side) for side in shown]
            first, second = rendered
            text = f"{second.symbolic} \\\\\n  {written[0]} &= {written[1]}"
            rendered[1] = Rendered(text, text if first.numeric.strip() == first.symbolic.strip()
                                   and second.numeric.strip() == second.symbolic.strip() else second.numeric)
        limit = _equations.is_limit(compare)
        sides_values = [o.value for o in outcomes] if values is not None and not bare else []
        if unknown and lenient is not None and not limit and not bare:
            # lhs == rhs with unknowns: an equation for the solver
            written = [node.value.left, *node.value.comparators]
            for i, (a, b) in enumerate(zip(written, written[1:])):
                if not isinstance(node.value.ops[i], ast.Eq):
                    continue
                depends = lenient.missing(a) | lenient.missing(b)
                pair = (values[i], values[i + 1]) if values is not None else None
                lenient.relate(a, b, value=pair, depends=depends)
        elif unknown and lenient is not None and limit and not bare:
            # x[6] >= 0.88 with unknowns: a limit for the optimizer
            written = [node.value.left, *node.value.comparators]
            for i, (a, b) in enumerate(zip(written, written[1:])):
                depends = lenient.missing(a) | lenient.missing(b)
                if depends:
                    lenient.relate(a, b, depends=depends, op=_LIMIT_OPS[type(node.value.ops[i])])
        check = None
        if values is not None and not unknown:
            size = _equations.scale(evaluator, sides, values)
            if limit:
                relations = [_equations.check_limit(a, op, b, size, check_tolerance)
                             for a, op, b in zip(values, compare.ops, values[1:])]
                check = _equations.limit_row(values, compare.ops, relations, numeric_to_string)
            else:
                relations = [_equations.compare(a, b, size, check_tolerance) for a, b in zip(values, values[1:])]
                check = _equations.check_row(values, relations, numeric_to_string)
        stages = options.show if options is not None and options.show else None
        default = (unknown_stages or ("snr" if self.progression else "sr")) if unknown else (
            "snr" if self.progression else "sr")
        equation = _CheckedEquation(
            ast.unparse(node.value),
            [r.symbolic for r in rendered],
            [r.numeric for r in rendered],
            check,
            stages or default,
            box=options is not None and options.box,
            emph=options is not None and options.emph,
            expanded=self._expanded(node, sides, sides_values, evaluator, lenient)
            if options is not None and options.expand and not bare and not limit else (),
            operators=[_equations.LIMITS[type(op)] for op in compare.ops] if limit else None,
        )
        equation.unknown = unknown
        # whether it holds, if it was checked
        equation.holds = all(r.holds for r in relations) if check is not None else None
        return equation

    def _expanded(self, node, sides, values, evaluator, lenient) -> list:
        """The rows ``#[expand]`` adds to equation `node`: each element's,
        with its sums written out"""
        first = next((value for value in values if isinstance(value, _index.Indexed)), None)
        names = list(dict.fromkeys(first.free)) if first is not None else []
        return [" &= ".join(texts[:2]) for _, texts in _expansion(
            sides, names, self.namespace, lenient, evaluator, node.lineno + 1)]

    def _formula_equation(self, node, source_code, lenient, options, expansion):
        """A bare call of a formula giving every symbol
        (``formulas.steady_flow_energy(Qdot=..., ...)``): its sides,
        expanded, checked as a ``==`` statement is (:meth:`_comparison`)

        If it can't be expanded (which case applies depends on a value
        not known yet), it's shown as a ``#=`` line shows it, with the
        cell's names, and checked by the call when every value is known.
        """
        if expansion.equation is not None:
            equation = self._comparison(node, source_code, lenient, options, expansion)
            return ("" if equation.hide else equation.markdown()), equation
        formula, symbols = expansion.bare
        unknown = False
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            missing = lenient.missing(node.value)
            for name in sorted(missing):
                lenient.supply(name)
            unknown = bool(missing)
        if not unknown:
            # the call checks it, and raises what it would raise
            outcome = Evaluator(self.namespace, lenient).outcome(node.value)
            if not outcome.ok:
                outcome.error.add_note(_source_note(node, source_code))
                raise outcome.error
        equation = Equation._of_formula(formula, symbols, self.namespace, note=False)
        if options is not None and options.show:
            equation.stages = equation._stages_for(options.show)
        return ("" if equation.hide else equation.markdown()), equation

    def _optimization_call(self, node):
        """The call, if statement `node` is one of the optimizer's
        (``maximize(...)``, ``front = tradeoff(...)``; roadmap feature 14),
        else ``None``"""
        match node:
            case ast.Expr(value=ast.Call() as call) | ast.Assign(targets=[ast.Name()], value=ast.Call() as call):
                pass
            case _:
                return None
        outcome = Evaluator(self.namespace).outcome(call.func)
        return call if outcome.ok and _optimize.is_optimization(outcome.value) else None

    def _optimization(self, node, call, source_code, lenient, options=None):
        """Run one of the optimizer's calls with the cell's unknowns as
        symbols, as they are its objectives and design variables, and
        assign what it gives (``front = tradeoff(...)``)

        ``maximize(...)`` and ``minimize(...)`` search (roadmap feature
        14, :mod:`~kilojoule._showcalc.optimizer`): the result is written
        back as the solver's values are, and the cell's lines and earlier
        cells' are drawn again with it. The report is the statement's
        output, followed by the plot and the table its ``#[plot]`` and
        ``#[table]`` markers ask for (`options`). ``target`` and
        ``tradeoff`` aren't in this version yet: the call checks its
        arguments and warns, and shows nothing.
        """
        if lenient is not None:
            lenient.begin(node.lineno + 1, node)
            for name in sorted(lenient.missing(call)):
                lenient.supply(name)
        requests = []
        token = _optimize._REQUESTS.set(requests if lenient is not None else None)
        try:
            outcome = Evaluator(self.namespace, lenient).outcome(call)
        finally:
            _optimize._REQUESTS.reset(token)
        if not outcome.ok:
            outcome.error.add_note(_source_note(node, source_code))
            raise outcome.error
        if isinstance(node, ast.Assign):
            self.namespace[node.targets[0].id] = outcome.value
        shown = []
        value = outcome.value
        for request in requests:
            try:
                shown.append(self._search(node, call, request, lenient, options))
            except Exception as error:
                error.add_note(_source_note(node, source_code))
                raise
            if request.kind == "tradeoff":
                # front = tradeoff(...): the table of the front
                value = request.result
                if isinstance(node, ast.Assign):
                    self.namespace[node.targets[0].id] = value
        return "\n\n".join(m for m in shown if m), value

    def _search(self, node, call, request, lenient, options=None) -> str:
        """Search for `request`'s optimum (roadmap feature 14), write it
        back, draw the lines that used its values again, and give the
        report, as Markdown, with the plot and the table if `options`
        asks for them (``#[plot]``, ``#[table]``)"""
        from . import styles
        from ._showcalc import optimizer as _optimizer

        if self._no_search:
            return f"**Not optimized:** `%%kilojoule --no-solve` skips the search of `{ast.unparse(node)}`."
        if request.kind == "tradeoff":
            return self._tradeoff(node, call, request, lenient, options)
        verb = {"maximize": "Maximized", "minimize": "Minimized", "target": None}[request.kind]
        from ._params import params as _params

        method = request.method or _params["optimize.method"]
        search = _optimizer.Search(request.kind, call.args[0], request.objective, request.over, self.namespace,
                                   lenient.registry, lenient.missing, node.lineno + 1, ast.unparse(node),
                                   request.value, request.tol, method=method)
        result = search.run()
        request.search, request.outcome = search, result
        domains = [_optimizer.domain_latex(d, numeric_to_string, lambda t: styles.apply("design", t))
                   for d in search.designs]
        objective = _optimizer_latex(call.args[0], request.objective)
        if request.kind == "target":
            goal = f"{objective} = {numeric_to_string(request.value).strip()}"
            head = f"${goal}$ over " + _solver._join([f"${d}$" for d in domains])
        else:
            head = f"${objective}$ over " + _solver._join([f"${d}$" for d in domains])
        if search.limits:
            head += (", within the limit" + ("s" if len(search.limits) > 1 else "") + " on "
                     + _solver.references(search.limits, self._cell))
        view_notes, views = self._optimizer_views(search, result, objective, options)
        if result.best is None:
            text = f"**{'No design found for the target' if verb is None else 'Not optimized'}:** {head}: {result.note}."
            if view_notes:
                text += "\n\n" + "\n".join(f"- {n}" for n in view_notes)
            return text + views
        best = result.best
        add_column = None
        if lenient is not None:
            def add_column(base, value, index):
                return lenient.add_column(base, value, f"{base}[{index!r}] (solved)", index)
        written = request.written = search.write(best, self._cell, add_column)
        designs = [d.name for d in search.designs]
        met = request.kind == "target" and search.met(best)
        rows = [f"  {objective} &= {numeric_to_string(best.value)}" + (" \\quad \\checkmark" if met else "")]
        for name in designs + [n for n in written if n not in designs]:
            if isinstance(call.args[0], ast.Name) and str(name) == call.args[0].id:
                continue  # the objective, shown first
            role = "optimized" if name in designs else "solved"
            value = best.known[name]
            shown = _optimizer._value_latex(value, numeric_to_string)
            rows.append(f"  {styles.apply(role, _solver.name_latex(name))} &= {shown}")
        if verb is None:
            verb = "Met the target" if met else "Closest to the target"
        extra = (f", and {result.extra} more for the " + ("plot" if options.plot and not options.table else "table"
                                                           if not options.plot else "plot and the table")
                 if result.extra else "")
        from ._showcalc import optimizer_views as _views

        derivation = _views.derivation_markdown(search, best, objective, numeric_to_string,
                                                lambda t: styles.apply("design", t))
        text = (f"**{verb}** {head}: {result.method}; {result.evaluations} "
                f"point{'' if result.evaluations == 1 else 's'} evaluated{extra}.\n\n"
                + (derivation + "\n\n" if derivation else "")
                + "\\begin{align}\n" + " \\\\\n".join(rows) + "\n\\end{align}")
        if request.kind == "target" and not met:
            text += "\n\n" + self._target_miss(search, best, objective)
        notes = search.notes(result) + view_notes
        if notes:
            text += "\n\n" + "\n".join(f"- {n}" for n in notes)
        # the lines the optimum completes: in their places, or here (D216)
        solved = self._show_solved_lines()
        if solved:
            text += "\n\n" + solved
        text += views
        return text

    def _tradeoff(self, node, call, request, lenient, options) -> str:
        """A trade-off's search (roadmap feature 14, D29): the report and
        the front's table, as Markdown, with the plot and the table of
        every point if `options` asks for them. The
        :class:`~kilojoule._optimize.Front` goes to `request.result`.
        Nothing is written back: the design variables stay design
        variables, and the closing list says they were explored."""
        from . import _optimize
        from . import styles
        from ._showcalc import optimizer as _optimizer
        from ._showcalc import optimizer_views as _views

        goals = _tradeoff_goals(call, request)
        search = _optimizer.Search("tradeoff", None, None, request.over, self.namespace, lenient.registry,
                                   lenient.missing, node.lineno + 1, ast.unparse(node), goals=goals,
                                   points=request.points)
        result = search.run()
        request.search, request.outcome = search, result
        latexes = [_optimizer_latex(g.node, g.objective) for g in goals]
        domains = [_optimizer.domain_latex(d, numeric_to_string, lambda t: styles.apply("design", t))
                   for d in search.designs]
        named = []
        for goal, latex in zip(goals, latexes):
            how = {"maximize": "maximized", "minimize": "minimized"}.get(goal.kind)
            if how is None:
                how = f"closest to ${numeric_to_string(goal.value).strip()}$"
            named.append(f"${latex}$ ({how})")
        head = "between " + _solver._join(named) + " over " + _solver._join([f"${d}$" for d in domains])
        if search.limits:
            head += (", within the limit" + ("s" if len(search.limits) > 1 else "") + " on "
                     + _solver.references(search.limits, self._cell))
        for d in search.designs:
            lenient.explored[d.name] = node.lineno + 1
        over = _solver._join([str(d.name) for d in search.designs])
        texts = _solver._join([g.text for g in goals])
        if not result.front:
            request.result = _optimize.Front([], [])
            return f"**No trade-off found:** {head}: {result.note}."
        count = len(result.front)
        caption = f"The trade-off between {texts} over {over}: the {count} design" + (
            "" if count == 1 else "s") + " on its front"
        table, names, rows = _views.front_table(search, result, latexes, caption)
        request.result = _optimize.Front(names, rows, table)
        text = (f"**Trade-off** {head}: {result.method}; {result.evaluations} "
                f"point{'' if result.evaluations == 1 else 's'} evaluated, {count} on the front.\n\n{table}")
        notes = search.front_notes(result)
        parts = []
        if options is not None and options.plot:
            note = _views.front_plot_note(search)
            if note:
                notes.append(note)
            else:
                caption = f"The trade-off between {texts} over {over}: its front"
                parts.append(_views.front_figure_html(search, result, latexes, caption))
        if options is not None and options.table:
            count = search.evaluations
            caption = f"The trade-off between {texts} over {over}: " + (
                "the point evaluated" if count == 1 else f"the {count} points evaluated")
            parts.append(_views.table_markdown(search, result, latexes, caption, self._cell))
        if notes:
            text += "\n\n" + "\n".join(f"- {n}" for n in notes)
        return text + "".join(f"\n\n{part}" for part in parts)

    @staticmethod
    def _target_miss(search, best, objective) -> str:
        """How far a target is missed, and the nearest result on its other
        side, if the search found one: "$\\Delta p$ is $2.9\\ kPa$ (5.8 %)
        below the target; the nearest result above it is $61.2\\ kPa$, at
        $D = 0.75\\ in$." """
        from ._showcalc import optimizer as _optimizer

        miss = search.miss_quantity(best)
        side = "below" if best.miss < 0 else "above"
        size = numeric_to_string(abs(miss)).strip()
        text = f"${objective}$ is ${size}$"
        if search.target != 0 and _difference_units_same(search._units):
            # not of a temperature in °C or °F, whose zero is arbitrary
            text += f" ({abs(best.miss / search.target) * 100:.2g} %)"
        text += f" {side} the target"
        other = [p for p in search._cache.values() if p.miss is not None and p.feasible(search.tolerance)
                 and (p.miss > 0) != (best.miss > 0)]
        if other:
            near = min(other, key=lambda p: p.score)
            design = ", ".join(f"${_solver.name_latex(d.name)} = "
                               f"{_optimizer._value_latex(near.designs[d.name], numeric_to_string)}$"
                               for d in search.designs)
            text += (f"; the nearest result {'above' if side == 'below' else 'below'} it is "
                     f"${numeric_to_string(near.value).strip()}$, at {design}")
        return text + "."

    def _optimizer_views(self, search, result, objective, options) -> tuple:
        """The plot and the table that a call's ``#[plot]`` and
        ``#[table]`` ask for: ``(notes, markdown)``, the notes for the
        report's list (why there's no plot) and the figure and table to
        follow it"""
        from ._showcalc import optimizer_views as _views

        if options is None or not (options.plot or options.table) or not search.evaluations:
            return [], ""
        if "symbolically" in result.method:
            # a symbolic search evaluates only its candidates: the grid a
            # numeric one starts from draws the curve and fills the table
            before = search.evaluations
            search.fill_grid()
            result.extra = search.evaluations - before
        notes = []
        over = _solver._join([str(d.name) for d in search.designs])
        if search.kind == "target":
            goal = f"aiming it at {_views._value_text(search.value)}"
            doing = f"Aiming {search.text} at {_views._value_text(search.value)} over {over}"
        else:
            verb = {"maximize": "Maximizing", "minimize": "Minimizing"}[search.kind]
            goal, doing = f"{verb.lower()} it", f"{verb} {search.text} over {over}"
        parts = []
        if options.plot:
            axis, note = _views.plot_axis(search)
            if axis is None:
                notes.append(note)
            else:
                caption = f"{search.text} against {axis.name}: {goal} over {over}"
                parts.append(_views.figure_html(search, result, axis, objective, caption))
        if options.table:
            count = search.evaluations
            caption = f"{doing}: " + (
                "the point evaluated" if count == 1 else f"the {count} points evaluated")
            parts.append(_views.table_markdown(search, result, objective, caption, self._cell))
        return notes, "".join(f"\n\n{part}" for part in parts)

    def _process_compound(self, node, source_code, options=None):
        """Run an ``if`` statement or a ``for`` loop once, as Python runs
        it, and show what ran

        An ``if`` shows the branch that ran: its condition with the values
        it had ("Since $Re = 27483 \\ge 2300$:", see
        :func:`~kilojoule._showcalc.render.since_text`), then its
        assignments and expressions as at the top level. The branches that
        didn't run aren't shown; nor is the "Since" line of a branch that
        shows nothing.

        A ``for`` loop shows each assignment in its body once, with the
        values the loop variable takes, then a line per pass with the
        values substituted (see :func:`~kilojoule._showcalc.render.loop_blocks`).
        Up to `passes` passes are shown; past that, the first ones, a
        :math:`\\vdots` and the last. Anything else in the body (a string,
        an ``if``) is shown in its place in each pass shown.

        A loop directly in a loop's body is part of the same display: its
        equations among the first lines, with its variable's values after
        the first of them, and its passes' lines in each pass of the loop
        around it, with both loops' index values in the subscripts. Each
        loop is shortened on its own; a `passes` or `hide` marker on an
        inner loop's line applies to that loop. A loop in an ``if`` in a
        loop is shown as at the top level, in its place in the pass.

        A ``while`` loop is shown the same way, but by default only its
        last pass, with the number of passes ("after 12 passes"): how
        many it takes isn't known until it ends, and the last is the one
        that matters, as in an iteration that converges. A `passes` given
        for the statement or the cell shows the first ones as well.

        The statement is rewritten with calls to display hooks
        (:func:`~kilojoule._showcalc.flow.instrument`), which reach the
        hooks through a name added to the namespace while it runs. An
        error raised in a loop gets a note naming the pass.

        :param options: the statement's display options: `hide`, and
            `passes` for its loops (the cell's `passes` otherwise, and 1
            for a ``while`` loop if the cell gave none)
        :returns: a :class:`_Shown` with what it showed, for the rubric
        """
        hide = options is not None and options.hide
        if options is not None and options.passes:
            passes = while_passes = options.passes
        else:
            passes = self.passes or DEFAULT_PASSES
            while_passes = self.passes or 1
        for inner in ast.walk(node):
            # the loops in its bodies: their own markers' options
            if inner is node or not isinstance(inner, (ast.For, ast.While)):
                continue
            inner_options = self._display_options.get(_rubric_markers.LoopRef(inner.lineno))
            if inner_options is not None and (inner_options.box or inner_options.emph or inner_options.show):
                self._warn_box_show(inner)
            if inner_options is not None and inner_options.label:
                self._warn_label(inner.lineno + 1)
        module, sites = instrument(node, self._body_equations.keys())
        hooks = _Hooks(self, sites, passes, while_passes)
        missing = object()
        before = self.namespace.get(HOOK, missing)
        self.namespace[HOOK] = hooks
        try:
            exec(compile(module, "<kilojoule>", "exec"), self.namespace)
        except Exception as e:
            notes = getattr(e, "__notes__", [])
            if not any(note.startswith("in this %%kilojoule statement") for note in notes):
                e.add_note(_source_note(node, source_code))
            if hooks.interrupted:
                e.add_note(hooks.interrupted)
            raise
        finally:
            if before is missing:
                del self.namespace[HOOK]
            else:
                self.namespace[HOOK] = before
            if not hide:
                for markdown in hooks.shown.markdown:
                    self._add_markdown(markdown)
        return hooks.shown

    def _run_statement(self, node, source_code):
        """Run an assignment or expression without formatting it (in a
        pass of a loop that isn't shown)"""
        canceled = self._canceled(node, source_code)
        if canceled is not None:
            node, source_code = canceled.node, canceled.source
        try:
            if isinstance(node, ast.Expr):
                eval(source_code, self.namespace)
            else:
                exec(source_code, self.namespace)
        except Exception as e:
            e.add_note(_source_note(node, source_code))
            raise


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
            from . import _plain

            _plain.keep(self, sys._getframe(1))
        if not hide and not _in_calculations.get():
            self.display()

    def _render_formula(self, formula, symbols, namespace, stages, box, hide, note=True, transform=None, factors=None):
        """Render `formula` with the notebook's expressions or values for
        its `symbols`, its note under it if `note`

        :returns: its text, with those expressions
        """
        from .formulas._formula import _name_latex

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
        factors = conversion_factors if factors is None else factors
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
        shell = get_ipython()
        if shell is None:
            print(self.markdown())
            return
        if IN_COLAB:
            enable_mathjax_colab()
        display(Markdown(self.markdown()))
        self._shown_in = shell.execution_count

    def _ipython_display_(self):
        # display(eq), or a cell ending with it: shown, unless the cell
        # just showed it when creating it
        shell = get_ipython()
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
        shell = get_ipython()
        if shell is None:
            print(self.markdown)
            return
        if IN_COLAB:
            enable_mathjax_colab()
        display(Markdown(self.markdown))
        self._shown_in = shell.execution_count

    def _ipython_display_(self):
        shell = get_ipython()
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


@dataclass
class _Shown:
    """What a statement holding others showed: Markdown blocks for the
    notebook, and the same as rubric steps (``{"text": ...}``,
    ``{"latex": FormatCalculation.rubric_parts}`` or ``{"math": ...}``,
    the aligned lines of a loop)"""

    markdown: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    equations: dict = field(default_factory=dict)
    """row -> the :class:`Equation` of each ``#=`` line shown (its first
    pass's, in a loop), for a marker on it"""
    assigned: list = field(default_factory=list)
    """the assignments that ran outside any loop (an ``if``'s branch's),
    whose targets' values its rubric item records (D136)"""


class _Loop:
    """The passes of a ``for`` or ``while`` loop being shown

    Which passes are shown is decided as they start. If the loop's length
    is known (a list, a ``range``, ...) and no ``break`` can end it early,
    only those passes are formatted; the others just run. Otherwise every
    pass is formatted, and only the first ones and the latest are kept.

    A loop directly in the body of a loop being shown is *merged* into it:
    its equations go on the first lines of the outermost such loop (its
    `root`), and its passes' lines into the current pass of the loop
    around it. A loop anywhere else in a body (in an ``if`` in a loop) is
    shown as at the top level, in its place in the pass.

    :param iterable: a ``for`` loop's iterable, or ``None`` for a
        ``while`` loop
    :param parent: the running loop this one is in, or ``None``
    :param hidden: whether it runs without being shown (``#[hide]`` on
        its line)
    """

    def __init__(self, index, site, iterable, limit, renderer, parent=None, hidden=False):
        node = site.node
        self.index = index
        self.site = site
        self.parent = parent
        self.merged = parent is not None and site.header
        self.root = parent.root if self.merged else self
        #: the loops from the root to this one, by site index
        self.chain = (parent.chain if self.merged else []) + [index]
        # nothing of it is shown: hidden, in a loop that is, or in a pass
        # of a loop that isn't shown
        self.quiet = hidden or (parent is not None and (parent.quiet or not (self.merged or parent.rendering)))
        self.limit = None if limit == "all" else limit
        self.is_while = isinstance(node, ast.While)
        if self.is_while:
            self.names, self.count, range_text = [], None, ""
        else:
            self.names = list(dict.fromkeys(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)))
            known = isinstance(iterable, collections.abc.Sized) and not breaks_out(node)
            self.count = len(iterable) if known else None
            range_text = renderer.loop_range(node.target, node.iter)
        #: the variables of this loop and of the loops it is in, outermost first
        self.all_names = (parent.all_names if parent is not None else []) + self.names
        #: the variables of the loops around the root, whose values a
        #: standalone loop's first lines show in their subscripts
        self.outside_names = self.root.parent.all_names if self.root.parent is not None else []
        self.header = {}  # on the root: site index -> ("lhs &= symbolic", chain), or None
        self.ranges = {}  # on the root: loop site index -> its variable's values
        if range_text:
            self.root.ranges.setdefault(index, range_text)
        self.kept = []  # [(pass number, items)] formatted and shown
        self.pending = []  # [(branch, text)] for "Since" lines in this pass
        self.current = None
        self.rendering = False
        self.total = 0

    def start(self, number):
        """Pass `number` (from 0) begins"""
        self.total = number + 1
        self.pending = []
        limit, count = self.limit, self.count
        if self.quiet or (self.parent is not None and not self.parent.rendering):
            self.rendering = False
        elif limit is None or count is None:
            self.rendering = True
        else:
            self.rendering = count <= limit or number < limit - 1 or number == count - 1
        if limit is not None and count is None and number >= limit:
            # more passes than are shown: keep the first ones, and this
            # one as the latest
            self.kept = [(n, items) for n, items in self.kept if n < limit - 1]
        self.current = [] if self.rendering else None
        if self.rendering:
            self.kept.append((number, self.current))

    def add(self, kind, content, step, site):
        """An item of the current pass, after the "Since" lines of the
        branches it is in"""
        self.extend([(kind, content, step)], site)

    def extend(self, items, site):
        """Items of the current pass, after the "Since" lines of the
        branches `site` is in"""
        for branch, text in self.pending:
            if branch in site.branches:
                self.current.append(("block", text, {"text": text}))
        self.pending = []
        self.current.extend(items)

    def describe(self, namespace) -> str:
        """The current pass, for an error's note: ``in the pass where i =
        'N2'`` (``i = 'N2', j = 'O2'`` in a loop inside a loop), or ``in
        pass 3`` of a ``while`` loop"""
        chain, loop = [], self
        while loop is not None:
            chain.insert(0, loop)
            loop = loop.parent
        values = ", ".join(f"{name} = {namespace.get(name)!r}" for name in self.all_names)
        counted = next((loop for loop in reversed(chain) if loop.is_while), None)
        if counted is None:
            return f"in the pass where {values}"
        if not values:
            return f"in pass {counted.total}"
        return f"in pass {counted.total} of the `while` loop, where {values}"

    def _passes(self, complete) -> list:
        """The passes shown, each a list of items, with ``None`` where
        passes are left out; a ``while`` loop that ended without an error
        gives the number of passes on its last line"""
        if self.is_while and complete and self.kept:
            count = f"\\text{{after {self.total} pass{'' if self.total == 1 else 'es'}}}"
            items = self.kept[-1][1]
            rows = [k for k, (kind, _, _) in enumerate(items) if kind == "row"]
            if rows:
                kind, content, step = items[rows[-1]]
                items[rows[-1]] = (kind, f"{content} \\qquad {count}", step)
            else:
                text = f"after {self.total} pass{'' if self.total == 1 else 'es'}"
                items.append(("block", text, {"text": text}))
        passes, previous = [], -1
        for number, items in self.kept:
            if number != previous + 1:
                passes.append(None)  # passes left out before this one
            passes.append(items)
            previous = number
        if previous < self.total - 1:
            passes.append(None)  # passes ran after the last one shown (an error)
        return passes

    def items(self, complete=True) -> list:
        """A merged loop's passes as items of the current pass of the loop
        around it: their lines, a :math:`\\vdots` where passes are left
        out, and a ``gap`` after each pass if a pass has several lines"""
        passes = self._passes(complete)
        grouped = any(sum(kind == "row" for kind, _, _ in items) > 1 for items in passes if items)
        out = []
        for items in passes:
            if items is None:
                out.append(("row", "\\vdots &", None))
                continue
            out += items
            if grouped and items:
                out.append(("gap", None, None))
        return out

    def blocks(self, complete=True) -> list:
        """``[(markdown, step)]``: the loop's display, or nothing if no
        pass showed anything

        :param complete: whether the loop ended without an error; a
            ``while`` loop's last line then gives the number of passes
        """
        if not any(line is not None for line in self.header.values()) and not any(
            items for _, items in self.kept
        ):
            return []
        # each loop's values after the first line of its equations; the
        # first line overall has the outer loop's
        header, placed = [], set()
        for index in sorted(self.header):
            if self.header[index] is None:
                continue  # a #= line that's hidden, or shows no symbolic form
            line, chain = self.header[index]
            ranges = [self.ranges[i] for i in chain if i not in placed and i in self.ranges]
            placed.update(chain)
            header.append((line, ",\\quad ".join(ranges)))
        return loop_blocks(header, self._passes(complete))


class _Hooks:
    """The calls a statement rewritten by
    :func:`~kilojoule._showcalc.flow.instrument` makes as it runs

    A branch's "Since" line waits until the branch shows something, so a
    branch that shows nothing (``pass``) leaves no line behind.
    """

    def __init__(self, calculations, sites, passes, while_passes):
        self.calculations = calculations
        self.sites = sites
        self.passes_shown = passes
        self.while_passes_shown = while_passes
        self.shown = _Shown()
        self.pending = []  # [(branch, text)] for "Since" lines not yet shown
        self.loops = []  # the loops whose passes are running, innermost last
        self.interrupted = None  # the note naming the pass an error ended a loop in

    def _renderer(self):
        calc = self.calculations
        return Renderer(Evaluator(calc.namespace), calc.input_lines)

    def _loop_of(self, site):
        """The running loop `site` is directly in (or in an ``if`` in),
        or ``None``"""
        if self.loops and site.loop == self.loops[-1].index:
            return self.loops[-1]
        return None

    def _emit(self, site, markdown, step):
        """Output that isn't part of a loop's passes, after the "Since"
        lines of the branches `site` is in"""
        for branch, text in self.pending:
            if branch in site.branches:
                self.shown.markdown.append(text)
                self.shown.steps.append({"text": text})
        self.pending = []
        self.shown.markdown.append(markdown)
        if step:
            self.shown.steps.append(step)

    def since(self, index, holds):
        site = self.sites[index]
        loop = self._loop_of(site)
        if loop is not None and not loop.rendering:
            return
        renderer = self._renderer()
        test = site.node.test
        if loop is not None:
            test = with_index_values(test, set(loop.all_names), renderer.evaluator)
        text = since_text(renderer, test, holds)
        pending = loop.pending if loop is not None else self.pending
        # a branch this one isn't inside has ended
        pending[:] = [(b, t) for b, t in pending if b in site.branches]
        pending.append(((index, holds), text))

    def statement(self, index):
        site = self.sites[index]
        calc = self.calculations
        loop = self._loop_of(site)
        source_code = get_node_source(site.node, calc.input_lines)
        calculation = isinstance(site.node, (ast.Assign, ast.AugAssign))
        if loop is not None and not loop.rendering:
            first = site.header and calculation and index not in loop.root.header
            if loop.quiet or not first:
                calc._run_statement(site.node, source_code)
                return
        node = site.node
        if loop is not None:
            # subscripts show the index values of the loops whose passes
            # it's shown in: in an if in the loop, all of them, as the
            # pass's lines do; on the loop's first lines, those of the
            # loops around a loop shown in a pass
            names = loop.outside_names if site.header else loop.all_names
            if names:
                node = with_index_values(node, set(names), self._renderer().evaluator)
        token = _loop_variables.set(frozenset(loop.all_names)) if loop is not None else None
        try:
            markdown, value = calc._format_statement(node, source_code)
        finally:
            if token is not None:
                _loop_variables.reset(token)
        step = None
        if isinstance(value, FormatCalculation):
            step = {"latex": value.rubric_parts}
        elif isinstance(value, Equation) and markdown:
            step = {"math": " \\\\ ".join(value.rows())}
        elif isinstance(value, str) and markdown:
            step = {"text": value}
        if loop is None:
            if isinstance(value, FormatCalculation):
                self.shown.assigned.append(site.node)
            if markdown.strip():
                self._emit(site, markdown, step)
        elif site.header and isinstance(value, FormatCalculation):
            parts = value.rubric_parts
            loop.root.header.setdefault(index, (f"{parts['lhs']} &= {parts['mid']}{parts['symbolic']}", loop.chain))
            if loop.rendering:
                renderer = self._renderer()
                target = with_index_values(value.input_node.targets[0], set(loop.all_names), renderer.evaluator)
                lhs = renderer.target(target).symbolic
                row = pass_row(lhs, parts["symbolic"], parts["numeric"], parts["result"], calc.progression)
                loop.add("row", row, None, site)
        elif markdown.strip():
            loop.add("block", markdown, step, site)
        if isinstance(value, FormatCalculation) and value.error:
            raise value.error

    def equation(self, index):
        """A ``#=`` line in a body

        Outside a loop, and in an ``if`` in one, it's shown in its place,
        as at the top level (in a loop with the pass's index values in its
        subscripts). Directly in a loop's body its symbolic form goes on
        the loop's first lines once, as an assignment's equation does, and
        with ``n`` (``#[show=sn]``) each pass shown has a line with the
        values substituted.
        """
        site = self.sites[index]
        calc = self.calculations
        loop = self._loop_of(site)
        if loop is not None and loop.quiet:
            return
        first = loop is not None and site.header and index not in loop.root.header
        if loop is not None and not loop.rendering and not first:
            return
        row = site.node.lineno
        line = calc._body_equations[row].line
        options = calc._display_options.get(_rubric_markers.EquationRef(row))
        if loop is not None and options is not None and options.label:
            # shown more than once: not numbered
            if first:
                calc._warn_label(row + 1)
            options = replace(options, label=None)
        transform = None
        if loop is not None:
            names = set(loop.outside_names if site.header else loop.all_names)
            if names:
                transform = lambda node, evaluator: with_index_values(node, names, evaluator)  # noqa: E731
        factors = _factors_option(options)
        equation = calc._apply_options(
            Equation._of_line(line.sides, calc.namespace, transform, factors), options, row + 1
        )
        self.shown.equations.setdefault(row, equation)
        if equation.hide:
            if first:
                loop.root.header[index] = None
            return
        if loop is None or not site.header:
            markdown = equation.markdown()
            step = {"math": " \\\\ ".join(equation.rows())}
            if loop is None:
                self._emit(site, markdown, step)
            else:
                loop.add("block", markdown, step, site)
            return
        stages = equation.stages
        if first:
            general = equation._plain_rows("s")[0] if "s" in stages else None
            if general is not None and equation.emph:
                general = _equations.emphasized_row(general)
            if general is not None and equation.box:
                general = _equations.boxed_row(general)
            if general is not None:
                general = _equations.decorate([general], equation.tex)[0]
            loop.root.header[index] = None if general is None else (general, loop.chain)
        if loop.rendering and "n" in stages:
            names = set(loop.all_names)
            values = Equation._of_line(
                line.sides, calc.namespace, lambda node, evaluator: with_index_values(node, names, evaluator), factors
            )
            (substituted,) = values.rows("n")
            if equation.emph and "s" not in stages:
                substituted = _equations.emphasized_row(substituted)
            if equation.box and "s" not in stages:
                substituted = _equations.boxed_row(substituted)
            if "s" not in stages:
                # no first-lines form: each pass's line is the equation's
                substituted = _equations.decorate([substituted], equation.tex)[0]
            if "&=" not in substituted:
                substituted = f"{substituted} &"
            loop.add("row", substituted, None, site)

    def _start(self, index, iterable):
        """A loop shown from now on, with the passes and `hide` its own
        line's markers give it (one in a body), or the statement's"""
        site = self.sites[index]
        is_while = isinstance(site.node, ast.While)
        limit = self.while_passes_shown if is_while else self.passes_shown
        hidden = False
        if index > 0:
            # a loop inside the statement: its own markers
            options = self.calculations._display_options.get(_rubric_markers.LoopRef(site.node.lineno))
            if options is not None:
                limit = options.passes or limit
                hidden = options.hide
        parent = self.loops[-1] if self.loops and site.loop == self.loops[-1].index else None
        loop = _Loop(index, site, iterable, limit, self._renderer(), parent, hidden)
        self.loops.append(loop)
        return loop

    def passes(self, index, iterable):
        """The loop's iterable, marking the start of each pass"""
        loop = self._start(index, iterable)
        for number, item in enumerate(iterable):
            loop.start(number)
            yield item
        # all passes ran: show them now, before the loop's else runs
        self._finish(loop)

    def test(self, index, value):
        """A ``while`` loop's condition, `value`, marking the start of
        each pass while it holds"""
        loop = self.loops[-1] if self.loops else None
        if loop is None or loop.index != index:
            loop = self._start(index, None)
        if value:
            loop.start(loop.total)
        else:
            # the passes are over: show them now, before the loop's else runs
            self._finish(loop)
        return value

    def end(self, index):
        """After the loop, however it ended"""
        loop = self.loops[-1] if self.loops else None
        if loop is not None and loop.index == index:
            # a break or an error ended it
            error = sys.exception() is not None
            if error and self.interrupted is None:
                # the innermost loop names the pass
                self.interrupted = loop.describe(self.calculations.namespace)
            self._finish(loop, complete=not error)

    def _finish(self, loop, complete=True):
        self.loops.pop()
        if loop.quiet:
            return
        parent = loop.parent
        if loop.merged:
            items = loop.items(complete)
            if items and parent.rendering:
                parent.extend(items, loop.site)
            return
        for markdown, step in loop.blocks(complete):
            if parent is None:
                self._emit(loop.site, markdown, step)
            elif parent.rendering:
                parent.add("block", markdown, step, loop.site)


class QuantityTables:
    """Display every `QuantityTable` found in a namespace"""

    def __init__(self, namespace=None, show=False, **kwargs):
        """
        :param namespace: namespace to scan for `QuantityTable` instances (Default value = None, uses the caller's namespace)
        :param show: display each table immediately, rather than only building `self.output_string` (Default value = False)
        :param **kwargs:
        """
        import kilojoule

        self.namespace = get_caller_namespace() if namespace is None else namespace

        self.output_string = ""
        tables = [(k, v) for k, v in self.namespace.items()
                  if not k.startswith("_") and isinstance(v, QuantityTable)]
        # kj.states and kj.processes even when the namespace doesn't hold
        # them (D56: `import kilojoule as kj`, or a notebook that rebinds
        # `states`), sorted as if they were named so
        found = {id(v) for _, v in tables}
        for name, table in (("states", kilojoule.states), ("processes", kilojoule.processes)):
            if id(table) not in found:
                tables.append((name, table))
        # states before processes; a table with nothing in it isn't shown
        tables.sort(key=lambda item: (isinstance(item[1], ProcessTable), item[0]))
        for _, v in tables:
            if not len(v):
                continue
            self.output_string += v.display(show=show)

    def __str__(self):
        """Concatenated display output of every table found"""
        return self.output_string


class Quantities:
    """Display Quantities in namespace

    If a list of variables is provided, display the specified
    variables.  Otherwise display all variables with units.
    """

    def __init__(
        self,
        variables=None,
        n_col=3,
        style=None,
        namespace=None,
        show=False,
        verbose=False,
        **kwargs,
    ):
        """
        :param variables: names of the variables to display, and a
            column's ranges (``h[1:4]``) for its entries (Default value =
            None, displays every `Quantity`/`Measurement` found in `namespace`)
        :param n_col: number of `symbol = value` entries per row (Default value = 3)
        :param style: one of "box"/"boxed"/"sol"/"solution" to box each value, or `None` for no boxing (Default value = None)
        :param namespace: namespace to look variables up in (Default value = None, uses the caller's namespace)
        :param show: display the assembled LaTeX immediately (Default value = False)
        :param verbose: print debug information (Default value = False)
        :param **kwargs: passed through to :meth:`add_variable` for each variable
        """
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.verbose = verbose
        self.style = style
        self.n = 1
        self.n_col = n_col
        self.entries = []  # (symbol, value) LaTeX pairs, for the rubric
        self.names = []  # the variables named, whose values a rubric item records (D136)
        self.latex_string = f"{math_delim_begin}\\begin{{{math_latex_environment}}}{{ "
        if variables is not None:
            # a column's range, h[1:4], gives its entries' names (D37)
            from .organization import entry_names

            for variable in entry_names(variables, self.namespace):
                self.add_variable(variable, **kwargs)
                self.names.append(variable)
        else:
            for k, v in sorted(self.namespace.items()):
                if not k.startswith("_"):
                    try:
                        if isinstance(v, Quantity) or isinstance(v, Measurement):
                            self.add_variable(k, **kwargs)
                    except TypeError:
                        pass
        self.latex_string += f" }}\\end{{{math_latex_environment}}}{math_delim_end}"
        # Remove an empty last row: a row break `\\`, then an empty group
        # `{ }` (spaces allowed around and inside it), right before
        # `\end{align}`. It's left when the entries fill the last row
        # exactly. In the pattern, `\\\\` is the two backslashes of `\\`.
        self.latex_string = re.sub(
            r"\\\\\s*{\s*}\s*\\end{" + math_latex_environment + r"}",
            r"\\end{" + math_latex_environment + r"}",
            self.latex_string,
        )
        self.latex = Latex(self.latex_string)
        if show:
            if IN_COLAB:
                enable_mathjax_colab()
            display(self.latex)

    def add_variable(self, variable, **kwargs):
        """Append one `symbol = value` entry to `self.latex_string`, wrapping
        to a new row every `self.n_col` entries

        :param variable: name of the variable to look up and render
        :param **kwargs: currently unused
        """
        symbol = to_latex(
            variable, namespace=self.namespace, verbose=self.verbose, check_italics=True
        )
        value = to_numeric(variable, self.namespace)
        self.entries.append((symbol, value))
        boxed_styles = ["box", "boxed", "sol", "solution"]
        if self.style in boxed_styles:
            # the pair, whole, in a box from the alignment point, as
            # `_showcalc.equations.boxed_row` boxes an equation (KaTeX,
            # which draws a notebook's math in VS Code, hasn't mathtools'
            # `\Aboxed`); the empty cell keeps the columns of `n_col`
            self.latex_string += r" }&{ \boxed{ " + symbol + " = " + value + " }"
        else:
            self.latex_string += symbol + r" }&={ " + value
        if self.n < self.n_col:
            self.latex_string += r" }&{ "
            self.n += 1
        else:
            self.latex_string += r" }\\{ "
            self.n = 1

    def __str__(self):
        """The assembled LaTeX `align` block source"""
        return self.latex_string

    def rubric_math(self):
        """The entries as the body of an ``aligned`` block for a rubric, in
        the same `n_col` layout but without boxes

        :returns: rows of ``symbol &= value`` pairs, or ``""`` if empty
        """
        rows = []
        for start in range(0, len(self.entries), self.n_col):
            chunk = self.entries[start : start + self.n_col]
            rows.append(" & ".join(f"{symbol} &= {value}" for symbol, value in chunk))
        return " \\\\ ".join(rows)


class Summary:
    """Display all quantities and QuantityTables in namespace

    If a list of variables is provided, display only those variables,
    otherwise display all quantities defined in the namespace.
    """

    def __init__(
        self,
        variables=None,
        n_col=None,
        namespace=None,
        style=None,
        show=None,
        verbose=False,
        **kwargs,
    ):
        """
        :param variables: names of the variables to display (Default value = None, displays every `Quantity` plus every `QuantityTable` found in `namespace`)
        :param n_col: number of `symbol = value` entries per row, passed to :class:`Quantities` (Default value = None, 1 if `variables` given else 3)
        :param namespace: namespace to look variables/tables up in (Default value = None, uses the caller's namespace)
        :param style: one of "box"/"boxed"/"sol"/"solution" to box each value, or `None` for no boxing (Default value = None)
        :param show: display immediately (Default value = None, defaults to `False` if called from inside a :class:`Calculations` cell, else `True`)
        :param verbose: print debug information (Default value = False)
        :param **kwargs: passed through to :class:`Quantities`/:class:`QuantityTables` (only when `variables` is not given)
        """
        if show is None:
            show = not _in_calculations.get()
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.verbose = verbose
        if variables is not None:
            if n_col is None:
                n_col = 1
            self.quantities = Quantities(
                variables, n_col=n_col, namespace=self.namespace, style=style, show=show
            )
            self.state_tables = None
        else:
            if n_col is None:
                n_col = 3
            self.quantities = Quantities(
                namespace=self.namespace, n_col=n_col, show=show, **kwargs
            )
            self.state_tables = QuantityTables(
                namespace=self.namespace, show=show, **kwargs
            )

    def __str__(self):
        """Concatenated LaTeX/display output of the quantities and (if any) state tables"""
        output_string = ""
        if self.quantities:
            output_string += "\n" + str(self.quantities)
        if self.state_tables:
            output_string += "\n" + str(self.state_tables)
        return output_string

    def rubric_math(self):
        """The quantities as the body of an ``aligned`` block for a rubric
        (see :meth:`Quantities.rubric_math`); state tables aren't included"""
        return self.quantities.rubric_math() if self.quantities else ""
