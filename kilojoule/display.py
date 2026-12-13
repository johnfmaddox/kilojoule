r"""kiloJoule display module

This module provides classes for parsing python code as text and
formatting for display using \LaTeX. The primary use case is coverting
Jupyter notebook cells into MathJax output by showing a progression of
caculations from symbolic to final numeric solution in a multiline
equation. The \LaTeX code can be stored as a string for writing to a
file or copying to an external document.
"""

import ast
import inspect
import logging
import re
from contextvars import ContextVar

from IPython import get_ipython
from IPython.display import display, HTML, Math, Latex, Markdown

from ._showcalc import (
    CommentBlock,
    Evaluator,
    Renderer,
    Statement,
    assemble_equation,
    debug_logging,
    parse_cell,
)
from ._showcalc.parse import get_node_source
from ._showcalc.render import _code_latex, without_conversion
from .common import get_caller_namespace
from .organization import QuantityTable
from .rubric import _markers as _rubric_markers
from .units import ureg, Quantity, Measurement

logger = logging.getLogger(__name__)

# True while a %%showcalc cell runs, so Summary() inside one returns its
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

# Regex rules applied to a variable name before it is written as a symbol
# (see "name as a symbol" below). name_to_latex runs each pattern once, with
# re.sub, in the order listed, so a later rule sees the output of the earlier
# ones. The table keeps its name from when sympy did the symbol step.
pre_sympy_latex_substitutions = {
    # relative humidity: rel_hum, rel_hum[9], rel_hum_in -> phi, phi_9, phi_in.
    # The lookbehind requires that no name character comes before it
    # (x_rel_hum is left alone), and the lookahead that no letter or digit
    # comes after it (rel_humidity is left alone); `_` or `[` may follow.
    r"(?<![A-Za-z0-9_])rel_hum(?![A-Za-z0-9])": "phi",
    # A difference: Delta_T -> Delta*T, a product of two names, which the
    # symbol step writes as `\Delta T`. The lookahead `(?!_)` skips `Delta__`.
    # There is no boundary before `Delta`, so T_Delta_x is also split,
    # into `T_{\Delta},x`.
    "Delta_(?!_)": "Delta*",
    "delta_(?!_)": "delta*",
    # The escape: a double underscore makes Delta the base of a subscript,
    # Delta__x -> Delta_x -> `\Delta_{x}`. This must come after the two
    # rules above, which the lookahead made skip it.
    "Delta__": "Delta_",
    "delta__": "delta_",
    # A module prefix, for code shown as a name. The `.` is unescaped and
    # matches any character, which does no harm here.
    "math.log": "log",
    "np.pi": "pi",
    "math.pi": "pi",
    # Accent endings: attach the accent to the part before it, which the
    # symbol step then writes with the accent: x_bar -> xbar -> `\bar{x}`
    # (mdot needs no change). No boundary after the ending, so x_barrier
    # becomes xbarrier.
    "_bar": "bar",
    "_ddot": "ddot",
    "_dot": "dot",
    # Primes become placeholder parts: a subscript the symbol step leaves
    # alone. The post rules then put the prime in the right place:
    # T_prime_1 -> T_prmplchldr_1 -> `T_{prmplchldr 1}` -> `T'_{1}`.
    "_ppprime|_tripleprime": "_tripprmplchldr",
    "_pprime|_doubleprime": "_doubprmplchldr",
    "_prime": "_prmplchldr",
}

# Regex rules applied to the LaTeX from the symbol step, whose subscript parts
# are separated by spaces (`c_{p air}`). name_to_latex runs the whole table in
# order, then again, until a pass changes nothing (at most 6 passes). The
# replacements are re.sub templates, so a literal backslash is written `\\`.
post_sympy_latex_substitutions = {
    # `to` between subscript parts is an arrow: Q_1_to_2 -> `Q_{1 to 2}` ->
    # `Q_{1\to{}2}`. The `{}` ends the command name, so `\to` can't run
    # into the next letter. This comes before the space-to-comma rule.
    " to ": r"\\to{}",
    # The space after Δ in a difference (`\Delta T`, from Delta*T) becomes
    # `{}`, which ends the command name without a visible space and keeps
    # the next rule from turning it into a comma.
    r"\\Delta ": r"\\Delta{}",
    r"\\delta ": r"\\delta{}",
    # Any other space separates subscript parts and becomes a comma:
    # `c_{p air}` -> `c_{p,air}`. The lookbehinds and lookahead keep spaces
    # next to `(`, `\cdot`, `,`, `\to` and `\right`; sympy put those around
    # brackets and products. The symbol step makes none of them, but a
    # set_latex rule might.
    r"(?<!\()(?<!\\cdot)(?<!,)(?<!\\to) (?!\\right|\\cdot|,|\\to)": r",",
    # `hbar` is ħ in LaTeX, but here it means h with a bar (the average
    # heat transfer coefficient). The symbol step gives `\hbar`; the next
    # rule makes the bar an overline.
    r"\\hbar": r"\\bar{h}",
    # `\bar` is sized for one letter; `\overline` spans the whole symbol,
    # as in `\overline{Nu}`.
    r"\\bar{": r"\\overline{",
    # Infinity, as a whole word: T_infinity -> `T_{\infty}`. The lookbehind
    # skips a word that is already a command (`\infty`) or the end of a
    # longer word; the lookahead skips the start of a longer word.
    r"(?<![\\A-Za-z])(infty|infinity)(?![A-Za-z])": r"\\infty",
    # `inf` as a whole subscript part, the last one (`}` follows) or one
    # before others (`,` follows): T_inf -> `T_{\infty}`, T_inf_2 ->
    # `T_{\infty,2}`. T_inflow is left alone.
    r"(?<![\\A-Za-z])inf(?=,|})": r"\\infty",
    # A name that is just `inf`.
    r"^inf$": r"\\infty",
    # Primes, from the placeholder parts that the pre rules made. Two cases:
    # the placeholder is the only part or a later part (`_{prmplchldr}`, or
    # `,prmplchldr` after another part), so the prime replaces it where it
    # is: T_prime -> `T'`, T_1_prime -> `T_{1'}`; or it is the first of
    # several parts (`_{prmplchldr,`), so the prime moves in front of the
    # subscript: T_prime_1 -> `T'_{1}`. These rules come after the
    # space-to-comma rule, so the parts are already separated by commas.
    r"_\{tripprmplchldr\}|,tripprmplchldr": r"'''",
    r"_\{tripprmplchldr,": r"'''_{",
    r"_\{doubprmplchldr\}|,doubprmplchldr": r"''",
    r"_\{doubprmplchldr,": r"''_{",
    r"_\{prmplchldr\}|,prmplchldr": r"'",
    r"_\{prmplchldr,": r"'_{",
    # A `to` part between commas. The ` to ` rule above normally gets there
    # first; this covers a comma that came from somewhere else.
    r",to,": r"\\to{}",
    # An `equals` part is an equals sign: T_x_equals_0 -> `T_{x=0}`.
    r",equals,": r"=",
    r",equal,": r"=",
    # Drops the word wherever it appears, which can leave an empty
    # subscript: theta_dimensionless -> `\theta_{}`.
    r"dimensionless": "",
}

variable_name_latex_subs = {
    "np.log": r"\ln ",
    "math.log": r"\ln ",
    "log": r"\ln ",
}

# ------------------------------------------------------------ name as a symbol
#
# The step of name_to_latex between the two substitution tables: the name,
# after the pre-substitutions, written as a symbol, e.g. `c_p_air` ->
# `c_{p air}` and `mdot_in` -> `\dot{m}_{in}`. The post-substitutions then
# join the subscripts with commas, and so on. sympy's printer did this step
# until 2026-12 (hence the tables' names), but sympy read each name as its
# own code first, so names such as `beta`, `gamma`, `E`, `Q` and `Delta_S`
# came out as sympy's functions and objects.

_GREEK_LETTERS = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
    "pi rho sigma tau upsilon phi chi psi omega "
    # capitals with their own glyph; Alpha, Beta, Eta, Nu, ... look like
    # Latin letters and stay as written, so Nu (Nusselt) stays Nu
    "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega "
    "varepsilon varkappa varphi varpi varrho varsigma vartheta"
).split()
_SYMBOL_PARTS = {letter: "\\" + letter for letter in _GREEK_LETTERS}
_SYMBOL_PARTS.update(lamda="\\lambda", Lamda="\\Lambda", hbar="\\hbar")

# A part ending in one of these is the rest of the part with an accent:
# `mdot` -> `\dot{m}`. The pre-substitutions turn `_dot`, `_ddot` and `_bar`
# into these. Longest first.
_ACCENT_SUFFIXES = {
    "ddot": "\\ddot{%s}",
    "dot": "\\dot{%s}",
    "bar": "\\bar{%s}",
    "prime": "{%s}'",
}

# The patterns below are used with fullmatch, so each must match the whole
# text. `[^\W\d]` is a word character that isn't a digit: a letter (in any
# alphabet) or `_`. `[^\W\d_]` also excludes `_`, leaving only letters.

# The first part of a name: letters, then digits that become its first
# subscript. Group 1 is the letters, group 2 the digits: CO2 -> `CO_{2}`,
# T1 -> `T_{1}`. H2O doesn't match (a letter after the digits) and stays.
_NAME_WITH_DIGITS_RE = re.compile(r"([^\W\d_]+)(\d+)")
# Text the symbol step can write: one Python name (a letter or `_`, then
# letters, digits and `_`), or names joined by `*`, which the Delta_ pre
# rule makes (Delta*T).
_SYMBOLS_RE = re.compile(r"[^\W\d]\w*(?:\*[^\W\d]\w*)*")
# A number, kept as written (the 1 of T[1]): an optional minus sign,
# digits, an optional decimal part and an optional exponent. 1, -1, 2.5 and
# 1e-3 match; .5 doesn't.
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
# A string literal in single or double quotes, with no quote of the same
# kind inside it (escapes aren't handled): the '2s' of s['2s'].
_QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")


def _symbol_part(text):
    """One part of a name: a Greek letter as its command, a part with an
    accent suffix as the accented rest, anything else as written"""
    if text in _SYMBOL_PARTS:
        return _SYMBOL_PARTS[text]
    for suffix, accented in _ACCENT_SUFFIXES.items():
        if text.endswith(suffix) and len(text) > len(suffix):
            return accented % _symbol_part(text[: -len(suffix)])
    return text


def _symbol(name):
    r"""One name as a symbol. `_` starts a subscript, `__` a superscript,
    and digits ending the first part are a subscript (`CO2` -> `CO_{2}`).
    Subscripts are separated by spaces. A `molar` subscript puts a bar over
    a plain base, and a base ending in `o` gets a degree circle:
    `ho_f_molar` -> `\overline{h}^{\circ}_{f}`."""
    # The group in the pattern keeps each separator in the result, so the
    # pieces alternate: x__2_a -> ['x', '__', '2', '_', 'a']. `__` is listed
    # first so that a double underscore is one separator, not two.
    pieces = re.split(r"(__|_)", name)
    base, supers, subs = pieces[0], [], []
    for separator, piece in zip(pieces[1::2], pieces[2::2]):
        (supers if separator == "__" else subs).append(piece)
    if m := _NAME_WITH_DIGITS_RE.fullmatch(base):
        base = m.group(1)
        subs.insert(0, m.group(2))
    symbol = _symbol_part(base)
    if "molar" in subs and symbol == base and base.isascii() and base.isalpha():
        subs.remove("molar")
        if len(base) > 1 and base.endswith("o"):
            symbol = f"\\overline{{{base[:-1]}}}^{{\\circ}}"
        else:
            symbol = f"\\overline{{{base}}}"
    if supers:
        symbol += "^{%s}" % " ".join(_symbol_part(part) for part in supers)
    if subs:
        symbol += "_{%s}" % " ".join(_symbol_part(part) for part in subs)
    return symbol


def symbol_to_latex(text):
    r"""A name, or a product of names such as `Delta*T`, as LaTeX symbols in
    the order written: `c_p_air` -> `c_{p air}`, `Delta*T` -> `\Delta T`.
    This is the step of :func:`name_to_latex` between the substitution
    tables.

    :param text: a name, or names joined by `*`
    :returns: the LaTeX string
    """
    return " ".join(_symbol(factor) for factor in text.split("*"))


def set_latex(sub_dict, pre=False, post=False):
    """Register additional LaTeX substitution rules, merged into one of the
    three module-level substitution dictionaries

    :param sub_dict: mapping of pattern -> replacement to add
    :param pre: add to `pre_sympy_latex_substitutions` (regex, applied to the
        name before it's written as a symbol by :func:`symbol_to_latex`)
        (Default value = False)
    :param post: add to `post_sympy_latex_substitutions` (regex, applied to
        the LaTeX string for the symbol) (Default value = False)

    If neither `pre` nor `post` is set, adds to `variable_name_latex_subs`
    (exact variable-name -> LaTeX string substitutions, checked before
    anything else).
    """
    if pre:
        dest_dict = pre_sympy_latex_substitutions
    elif post:
        dest_dict = post_sympy_latex_substitutions
    else:
        dest_dict = variable_name_latex_subs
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


def numeric_to_string(numeric):
    """Format a value for display: 5 significant figures with LaTeX units if
    it's a Quantity, else 5 significant figures (or `str()` as a fallback)

    :param numeric: value to format (a Quantity, or anything supporting the `.5` format spec)
    :returns: the formatted string
    """
    if isinstance(numeric, Quantity):# or isinstance(numeric, Measurement):
        try:
            numeric = f"{numeric:.5~L}"
        except (ValueError, TypeError):
            numeric = f"{numeric:~L}"
        # pint puts `\ ` (a LaTeX space) between the number and the units.
        # A backslash left at the end, with no units after it, would escape
        # whatever follows in the equation, so remove it and any space
        # after it.
        numeric = re.sub(r"\\\s*$", "", numeric)
    else:
        try:
            numeric = f" {numeric:.5} "
        except (ValueError, TypeError):
            numeric = f" {numeric} "
    return numeric


def to_latex(code, namespace=None, verbose=False, check_italics=None):
    """Render a variable name (or arbitrary expression string) as LaTeX

    Resolution order: if `code` evaluates to an object with a `.latex`
    attribute, use that directly; else check `variable_name_latex_subs` for
    an exact match; else dispatch to :func:`index_to_latex`/
    :func:`over_to_latex` for indexed (`x[...]`) or fraction-named
    (`x_over_y`) variables; otherwise apply `pre_sympy_latex_substitutions`,
    write the result as a symbol with :func:`symbol_to_latex`, then
    repeatedly apply `post_sympy_latex_substitutions` until the string
    stops changing (or `iter_max` iterations are reached). A quoted string
    (an index such as the ``'2s'`` in ``s['2s']``) is shown as its text, and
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
    if code in variable_name_latex_subs.keys():
        return variable_name_latex_subs[code]
    code = str(code)
    if _QUOTED_RE.fullmatch(code):
        # a quoted index, the '2s' of s['2s']: its text, as %%showcalc shows it
        return "\\,".join(code[1:-1].split())
    if "[" in code:
        return index_to_latex(code, check_italics=check_italics)
    if "_over_" in code:
        return over_to_latex(code, check_italics=check_italics)
    else:
        for k, v in pre_sympy_latex_substitutions.items():
            code = re.sub(k, v, code)
        if _SYMBOLS_RE.fullmatch(code):
            code = symbol_to_latex(code)
        elif code and not _NUMBER_RE.fullmatch(code):
            logger.debug("%r isn't a name, shown as code", code)
            return _code_latex(code)
        iter = 0
        while iter <= iter_max:
            pre_code = code
            for key, value in post_sympy_latex_substitutions.items():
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


def index_to_latex(code, check_italics=None):
    """Format a variable name with the index in the subscript"""
    var, slc = code.split("[", 1)
    if check_italics is None:
        check_italics = upright_multichar_names
    var_sym = to_latex(var, check_italics=check_italics)
    slc = slc[:-1]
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


def _source_note(node, source):
    """Exception note pointing at a failing statement, numbered as cell
    lines (the ``%%showcalc`` line is line 1)"""
    numbered = "\n".join(
        f"{node.lineno + i + 1}\t{line}" for i, line in enumerate(source.split("\n"))
    )
    return f"in this %%showcalc statement:\n{numbered}"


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
        **kwargs,
    ):
        """
        :param input_node: the `ast.Assign` node to format (Default value = None)
        :param namespace: namespace used to evaluate/look up variables (Default value = None, uses the caller's namespace)
        :param progression: show the full symbolic -> substituted -> numeric
            progression rather than just the final numeric result (Default value = None)
        :param verbose: log debug messages while formatting (see
            :func:`kilojoule.debug_logging`) (Default value = False)
        :param execute: unused (the statement always runs) (Default value = False)
        :param source_code: source text of the statement; this is what runs (Default value = None)
        :param input_lines: the full cell's source, split into lines (Default value = None)
        :param **kwargs: unused
        """
        self.namespace = get_caller_namespace() if namespace is None else namespace
        self.input_node = input_node
        self.progression = progression
        self.verbose = verbose
        self.iscomplex = False
        self.source = source_code
        self.input_lines = input_lines
        self.kwargs = kwargs
        with debug_logging(verbose):
            self._process_assignment_node()

    def display(self):
        """Render `self.output_string` as LaTeX in the notebook output"""
        if IN_COLAB:
            enable_mathjax_colab()
        display(Latex(self.output_string))

    def _process_assignment_node(self):
        """Build `self.output_string` and `self.rubric_parts` for
        `self.input_node`

        If running the statement raises, displays the equation so far and
        re-raises, with a note giving the statement's cell lines.
        """
        node = self.input_node
        evaluator = Evaluator(self.namespace)
        renderer = Renderer(evaluator, self.input_lines)
        # a conversion ending the right side (x.to('kPa')) shows in the
        # result, so the substituted form has the value before it
        rhs = renderer.render(without_conversion(node.value))
        error = evaluator.execute(self.source)
        lhs = renderer.render(node.targets[0])
        lhs_numeric = "??" if error else lhs.numeric
        mid_symbolic = "".join(renderer.render(t).symbolic + " = " for t in node.targets[1:])
        self.iscomplex = renderer.iscomplex
        self.output_string = assemble_equation(
            lhs.symbolic, mid_symbolic, rhs, lhs_numeric, self.progression, self.iscomplex
        )
        # each stage separately, so a rubric can show any subset of them
        # (see kilojoule.rubric)
        self.rubric_parts = {
            "lhs": lhs.symbolic,
            "mid": mid_symbolic,
            "symbolic": rhs.symbolic,
            "numeric": rhs.numeric,
            "result": lhs_numeric,
            "complex": bool(self.iscomplex),
        }
        if error:
            if IN_COLAB:
                enable_mathjax_colab()
            display(Markdown(self.output_string))
            error.add_note(_source_note(node, self.source))
            raise error


class Calculations:
    """Display every assignment statement in a cell (or arbitrary code
    string) as a LaTeX equation progression.

    The main entry point for the `%%showcalc` Jupyter cell magic (see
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
        repeat_for=False,
        repeat_n=False,
        rubric=None,
        **kwargs,
    ):
        """
        :param namespace: namespace to execute/evaluate statements in (Default value = None, uses the caller's namespace)
        :param input_string: source to process (Default value = None, uses the current cell's input history)
        :param comments: re-display `#`-prefixed lines as Markdown instead of code (Default value = True)
        :param progression: show the full symbolic -> substituted -> numeric progression rather than just the final result (Default value = True)
        :param return_latex: currently unused (Default value = False)
        :param verbose: log debug messages while processing, shown under the
            cell (see :func:`kilojoule.debug_logging`) (Default value = False)
        :param execute: currently unused (statements are always executed) (Default value = False)
        :param symbolic: compute the symbolic form of each statement (Default value = True)
        :param numeric: compute the numeric form of each statement (Default value = True)
        :param repeat_for: a `"for <var> in <iterable>"` string; re-run the
            cell body once per value, setting `<var>` in the namespace each time (Default value = False)
        :param repeat_n: re-run the cell body this many times (Default value = False)
        :param rubric: how calculations with a rubric marker (``#[3]``, see
            :mod:`kilojoule.rubric`) appear in the rubric by default -- any
            of the letters s (symbolic), n (numbers substituted), r (result).
            A marker's own letters (``#[3 r]``) still win. (Default value =
            None: the notebook-wide setting from
            :func:`kilojoule.rubric.set_rubric_display` if there is one,
            else match this cell's display, ``"snr"`` with `progression` or
            ``"sr"`` without)
        :param **kwargs: passed through to :class:`FormatCalculation` for each statement
        """
        self.namespace = get_caller_namespace() if namespace is None else namespace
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
        elif _rubric_markers.default_display:
            self.rubric_display = _rubric_markers.default_display
        else:
            self.rubric_display = "snr" if progression else "sr"
        self._rubric_runs = []

        token = _in_calculations.set(True)
        try:
            with debug_logging(verbose):
                if repeat_for:
                    gen_var, gen_expr = repeat_for.split(" in ", 1)
                    gen_var = gen_var.strip()
                    gen_range = eval(gen_expr.strip(), self.namespace)
                    for gen_val in gen_range:
                        logger.debug("repeat: %s = %r", gen_var, gen_val)
                        self.namespace[gen_var] = gen_val
                        self.process_body()
                elif repeat_n:
                    for i in range(repeat_n):
                        self.process_body()
                else:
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

        Rubric markers (``#[3] label``, see :mod:`kilojoule.rubric`) are
        never shown in the notebook, even with `self.comments`. The items
        they define -- including each marked calculation's LaTeX stages --
        are stored in the displayed output's metadata, where
        :func:`kilojoule.rubric.export_rubric` reads them from the saved
        notebook.
        """
        self.cell_output = ""
        cell = parse_cell(self.cell_string)
        self.tree = cell.tree
        rubric_markers = cell.rubric_markers
        marked_stmts = {cm.stmt for cm in rubric_markers if cm.stmt is not None}
        captured = {}
        for part in cell.parts:
            match part:
                case Statement(index=index, node=node):
                    result = self.process_node(node)
                    if index in marked_stmts:
                        captured[index] = result
                case CommentBlock(text=text) if self.comments:
                    self._add_markdown(text)
        if IN_COLAB:
            enable_mathjax_colab()
        rubric = self._rubric_payload(rubric_markers, captured)
        if rubric:
            display(Markdown(self.cell_output), metadata={"kilojoule": {"rubric": rubric}})
        else:
            display(Markdown(self.cell_output))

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

    def _rubric_payload(self, rubric_markers, captured):
        """Build the rubric items for this run of the cell (``None`` if the
        cell has no markers) and record them for :func:`export_rubric`

        :param rubric_markers: :class:`~kilojoule.rubric._markers.CodeMarker`
            list from :func:`~kilojoule.rubric._markers.scan_code`
        :param captured: statement index -> what :meth:`process_node`
            returned for it (a :class:`FormatCalculation`, or an
            expression's value)
        :returns: a JSON-serializable dict, or ``None``
        """
        if not rubric_markers:
            return None
        items = []
        for cm in rubric_markers:
            mk = cm.marker
            item = {
                "kind": mk.kind,
                "points": mk.points,
                "part": mk.part,
                "label": mk.text,
                "display": mk.display or self.rubric_display,
                "line": cm.line,
            }
            if cm.stmt is not None:
                value = captured.get(cm.stmt)
                if isinstance(value, FormatCalculation):
                    item["latex"] = value.rubric_parts
                elif isinstance(value, str):
                    item["text"] = value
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
        # every run of this cell (several with --repeat-for/--repeat-n),
        # kept for export_rubric() in this kernel session
        self._rubric_runs.append(payload)
        _rubric_markers.SESSION_RUNS[payload["source_sha1"]] = list(self._rubric_runs)
        return payload

    def process_node(self, node):
        """Process a single top-level statement, adding its output to
        `self.cell_output`

        Assignments are formatted as an equation progression via
        :class:`FormatCalculation`; bare expressions are evaluated and their
        `str()` added (nothing for ``None``, as in IPython; a string written
        in the cell is indented like a docstring, see
        :func:`inspect.cleandoc`); anything else (imports, function defs,
        control flow, ...) is executed directly. If executing a
        non-assignment, non-expression statement raises, displays what's
        been accumulated so far and re-raises, with a note giving the
        statement's cell lines.

        :param node: the `ast.stmt` node to process
        :returns: the :class:`FormatCalculation` for an assignment, the
            value of a bare expression, or ``None`` for anything else
        """
        source_code = get_node_source(node, self.input_lines)
        match node:
            case ast.Assign():
                formatted_calc = FormatCalculation(
                    node,
                    namespace=self.namespace,
                    progression=self.progression,
                    verbose=self.verbose,
                    symbolic=self.symbolic,
                    numeric=self.numeric,
                    source_code=source_code,
                    input_lines=self.input_lines,
                    **self.kwargs,
                )
                self._add_markdown(formatted_calc.output_string)
                return formatted_calc
            case ast.Expr():
                result = eval(source_code, self.namespace)
                if isinstance(result, str) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
                    self._add_markdown(inspect.cleandoc(result))
                elif result is not None:
                    self._add_markdown(str(result))
                return result
            case _:
                try:
                    exec(source_code, self.namespace)
                except Exception as e:
                    if IN_COLAB:
                        enable_mathjax_colab()
                    display(Markdown(self.cell_output))
                    e.add_note(_source_note(node, source_code))
                    raise


class QuantityTables:
    """Display every `QuantityTable` found in a namespace"""

    def __init__(self, namespace=None, show=False, **kwargs):
        """
        :param namespace: namespace to scan for `QuantityTable` instances (Default value = None, uses the caller's namespace)
        :param show: display each table immediately, rather than only building `self.output_string` (Default value = False)
        :param **kwargs:
        """
        self.namespace = get_caller_namespace() if namespace is None else namespace

        self.output_string = ""
        for k, v in sorted(self.namespace.items()):
            if not k.startswith("_"):
                if isinstance(v, QuantityTable):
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
        :param variables: names of the variables to display (Default value = None, displays every `Quantity`/`Measurement` found in `namespace`)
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
        self.latex_string = f"{math_delim_begin}\\begin{{{math_latex_environment}}}{{ "
        if variables is not None:
            for variable in variables:
                self.add_variable(variable, **kwargs)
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
            self.latex_string += r"\Aboxed{ "
        self.latex_string += symbol + r" }&={ " + value
        if self.style in boxed_styles:
            self.latex_string += r" }"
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
        the same `n_col` layout but without boxes (``\\Aboxed`` needs
        mathtools, which the rubric template doesn't load)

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
