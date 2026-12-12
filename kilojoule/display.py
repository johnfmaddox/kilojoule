"""kiloJoule display module

This module provides classes for parsing python code as text and
formatting for display using \LaTeX. The primary use case is coverting
Jupyter notebook cells into MathJax output by showing a progression of
caculations from symbolic to final numeric solution in a multiline
equation. It makes use of sympy formula formatting and the \LaTeX code
can be stored as a string for writing to a file or copying to an
external document.
"""

from string import ascii_lowercase
from IPython import get_ipython
from IPython.display import display, HTML, Math, Latex, Markdown

from ._lazy import LazyModule
import regex as re
import inspect
from .organization import QuantityTable
from .common import get_caller_namespace
from .rubric import _markers as _rubric_markers
import ast

from rich import inspect

from .units import ureg, Quantity, Measurement

sympy = LazyModule("sympy")  # loads at the first variable name rendered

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
multiplication_symbol = " \cdot "

pre_sympy_latex_substitutions = {
    # relative humidity: rel_hum, rel_hum[9], rel_hum_in -> phi, phi_9, phi_in
    r"(?<![A-Za-z0-9_])rel_hum(?![A-Za-z0-9])": "phi",
    "Delta_(?!_)": "Delta*",
    "delta_(?!_)": "delta*",
    "Delta__": "Delta_",
    "delta__": "delta_",
    "math.log": "log",
    "np.pi": "pi",
    "math.pi": "pi",
    "Nu": "Nuplchldr",
    # sympify("Le"/"Ge"/"Ne") gives sympy's LessThan/GreaterThan/Unequality
    "Le": "Leplchldr",
    "Ge": "Geplchldr",
    "Ne": "Neplchldr",
    "_bar": "bar",
    "_ddot": "ddot",
    "_dot": "dot",
    "_ppprime|_tripleprime": "_tripprmplchldr",
    "_pprime|_doubleprime": "_doubprmplchldr",
    "_prime": "_prmplchldr",
}

post_sympy_latex_substitutions = {
    " to ": r"\\to{}",
    r"\\Delta ": r"\\Delta{}",
    r"\\delta ": r"\\delta{}",
    r"(?<!\(|\\cdot|,|\\to) (?!\\right|\\cdot|,|\\to)": r",",
    r"Nuplchldr": r"Nu",
    r"Leplchldr": r"Le",
    r"Geplchldr": r"Ge",
    r"Neplchldr": r"Ne",
    r"\\hbar": r"\\bar{h}",
    r"\\bar{": r"\\overline{",
    r"(?<![\\A-Za-z])(infty|infinity)(?![A-Za-z])": r"\\infty",
    r"(?<![\\A-Za-z])inf(?=,|})": r"\\infty",
    r"^inf$": r"\\infty",
    r"_\{tripprmplchldr\}|,tripprmplchldr": r"'''",
    r"_\{tripprmplchldr,": r"'''_\{",
    r"_\{doubprmplchldr\}|,doubprmplchldr": r"''",
    r"_\{doubprmplchldr,": r"''_{",
    r"_\{prmplchldr\}|,prmplchldr": r"'",
    r"_\{prmplchldr,": r"'_\{",
    r",to,": r"\\to{}",
    r",equals,": r"=",
    r",equal,": r"=",
    r"dimensionless": "",
    r"(^[A-Za-z]+)o_{(.*)molar(,{0,1})(.*)}": r"\\overline{\1}^{\\circ}_{\2\4}",
    r"(^[A-Za-z]+)_{(.*)molar(,{0,1})(.*)}": r"\\overline{\1}_{\2\4}",
}

variable_name_latex_subs = {
    "np.log": r"\ln ",
    "math.log": r"\ln ",
    "log": r"\ln ",
}


def set_latex(sub_dict, pre=False, post=False):
    """Register additional LaTeX substitution rules, merged into one of the
    three module-level substitution dictionaries

    :param sub_dict: mapping of pattern -> replacement to add
    :param pre: add to `pre_sympy_latex_substitutions` (regex, applied to the
        code string before it's passed to `sympy.sympify`) (Default value = False)
    :param post: add to `post_sympy_latex_substitutions` (regex, applied to
        the LaTeX string sympy produces) (Default value = False)

    If neither `pre` nor `post` is set, adds to `variable_name_latex_subs`
    (exact variable-name -> LaTeX string substitutions, checked before
    falling back to sympy).
    """
    if pre:
        dest_dict = pre_sympy_latex_substitutions
    elif post:
        dest_dict = post_sympy_latex_substitutions
    else:
        dest_dict = variable_name_latex_subs
    for key, value in sub_dict.items():
        dest_dict[key] = value


#     if post or pre:
#         print(f"{dest_dict}")


def _ast_to_string(ast_node, line_indent=""):
    """Pretty-print an AST node (recursively) for debugging, e.g. when
    `verbose=True`

    :param ast_node: an `ast.AST` node, list of nodes, or leaf value
    :param line_indent: current indentation prefix, extended for nested nodes (Default value = "")
    :returns: an indented, multi-line string representation of the node
    """
    next_line_indent = line_indent + "  "
    if isinstance(ast_node, ast.AST):
        return (
            ast_node.__class__.__name__
            + "("
            + ",".join(
                "\n"
                + next_line_indent
                + field_name
                + " = "
                + _ast_to_string(child_node, next_line_indent)
                for field_name, child_node in ast.iter_fields(ast_node)
            )
            + ")"
        )
    elif isinstance(ast_node, list):
        return (
            "["
            + ",".join(
                "\n" + next_line_indent + _ast_to_string(child_node, next_line_indent)
                for child_node in ast_node
            )
            + "]"
        )
    else:
        return repr(ast_node)


# A bare identifier with two or more unbraced subscripts (e.g. `eta_II_DL`),
# which LaTeX rejects outright with "! Double subscript." inside math mode
# (MathJax only shows the error inline in red, so it's easy to miss until
# a PDF export fails). Not preceded by a backslash or word character, so
# macros like `\dot_...` and the middle of longer words are left alone.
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
    :param verbose: print debug information, including on handled exceptions (Default value = False)
    :param line_indent: indentation prefix used in verbose debug output (Default value = "")
    :param to_units: convert the evaluated Quantity to these units before formatting (Default value = None)
    :returns: formatted numeric string (via :func:`numeric_to_string`), or the
        original `code` unchanged if evaluation raises `NameError`/`SyntaxError`,
        or `"??"` on any other evaluation error (unless `verbose`, which re-raises).
        In the unchanged-`code` case, multi-subscript names such as an
        undefined `eta_II_DL` are made LaTeX-safe via
        :func:`escape_multi_subscript_names`.
    """
    namespace = namespace or get_caller_namespace()
    if isinstance(code, str):
        if verbose:
            print(f"{line_indent}to_numeric: {code}")
        try:
            numeric_num = eval(code, namespace)
            if to_units is not None:
                numeric_num = numeric_num.to(to_units)
            numeric = numeric_to_string(numeric_num)
        except NameError:
            if verbose:
                print(f"Handling NameError")
            numeric = escape_multi_subscript_names(code)
        except SyntaxError:
            if verbose:
                print(f"Handling SyntaxError")
            numeric = escape_multi_subscript_names(code)
        except Exception as e:
            if verbose:
                print(f"{line_indent}Error in to_numeric: {e}")
                raise (e)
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
    run the result through `sympy.latex(sympy.sympify(...))`, then
    repeatedly apply `post_sympy_latex_substitutions` until the string
    stops changing (or `iter_max` iterations are reached).

    :param code: variable name or expression to render
    :param namespace: namespace to evaluate `code` in, to check for a `.latex` attribute (Default value = None, uses the caller's namespace)
    :param verbose: print debug information (Default value = False)
    :param check_italics: run the result through :func:`adjust_italics` to
        set multi-character sequences upright (Default value = None, uses the
        module-level `upright_multichar_names` setting)
    :returns: the LaTeX string
    """
    iter_max = 5
    if check_italics is None:
        check_italics = upright_multichar_names
    namespace = namespace or get_caller_namespace()
    try:
        #         print(f'<=== {code=} -> ... ===>')
        obj = eval(code, namespace)
        #         print(f'<=== {code=} -> {obj=} ===>')
        if hasattr(obj, "latex"):
            return obj.latex
    except Exception as e:
        if verbose: print(e)
    if code in variable_name_latex_subs.keys():
        return variable_name_latex_subs[code]
    # print(code)
    code = str(code)
    if "[" in code:
        return index_to_latex(code, check_italics=check_italics)
    if "_over_" in code:
        return over_to_latex(code, check_italics=check_italics)
    else:
        for k, v in pre_sympy_latex_substitutions.items():
            code = re.sub(k, v, code)
        try:
            code = sympy.latex(sympy.sympify(code))
        except Exception as e:
            pass
        iter = 0
        while iter <= iter_max:
            pre_code = code
            for key, value in post_sympy_latex_substitutions.items():
                try:
                    code = re.sub(key, value, code)
                except:
                    pass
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
# label) and are set upright like any other word. Case-sensitive. Names that
# sympy would parse as something other than a symbol (Ge, Le, Ne) also need a
# placeholder in `pre_sympy_latex_substitutions`.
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


def get_node_source(node: ast.AST, input_lines: list) -> str:
    """Extract original input string between starting and ending locations

    Returns the original source code that was parsed to produce the node
    and any text that follows the first # sybmol on the same line"""
    if isinstance(node, ast.Index):
        if hasattr(node.value, "value"):
            source = node.value.value
        elif hasattr(node.value, "id"):
            source = node.value.id
        trailing_comment = None
    else:
        # NOTE: lineno starts from 1 not 0, so you need to subtract 1 when indexing input lines
        if node.lineno == node.end_lineno:  # single line
            source = input_lines[node.lineno - 1][node.col_offset : node.end_col_offset]
        else:  # multi-line
            source = [input_lines[node.lineno - 1][node.col_offset :]]
            for line in range(node.lineno, node.end_lineno - 1):
                source.append(input_lines[line][node.col_offset :])
            source.append(
                input_lines[node.end_lineno - 1][node.col_offset : node.end_col_offset]
            )
            source = "\n".join(source)
        final_line = input_lines[node.end_lineno - 1]
        if len(final_line) > node.end_col_offset:
            trailing_source = final_line[node.end_col_offset :]
            trailing_comment = "#".join(trailing_source.split("#")[1:]).strip()
        else:
            trailing_comment = None
    return source, trailing_comment


def source_between_nodes(node1: ast.AST, node2: ast.AST, input_lines: list) -> str:
    """Extract original input string (including comments) between two nodes"""
    line_start = node1.end_lineno
    line_end = node2.lineno
    col_start = node1.end_col_offset
    col_end = node2.col_offset
    if line_start == line_end:  # single line
        line = input_lines[line_start - 1]
        line_len = len(line)
        if col_end > line_len:
            result = input_lines[line_start - 1][col_start:col_end]
    else:  # multi-line
        result = [input_lines[line_start - 1][col_start:]]
        for i in range(line_start, line_end - 1):
            result.append(input_lines[i])
        result.append(input_lines[line_end - 1][:col_end])
        result = "\n".join(result)
    return result


def source_before_node(node: ast.AST, input_lines: list) -> str:
    """Extract all text from original source code before the start of a node"""
    if node.lineno == 1:  # single line
        print(f"in source_before_node() -> single-line")
        result = input_lines[0][: node.col_offset]
    else:  # multi-line
        result = [input_lines[0]]
        for i in range(1, node.lineno - 1):
            result.append(input_lines[i])
        result.append(input_lines[node.lineno - 1][: node.col_offset])
        result = "\n".join(result)
    return result


def source_after_node(node: ast.AST, input_lines: list) -> str:
    """Extract all text from original source code after the end of a node"""
    if node.end_lineno == len(input_lines):  # single line
        result = input_lines[-1][node.end_col_offset]
    else:  # multi-line
        result = [input_lines[node.end_lineno][node.end_col_offset :]]
        for i in range(node.end_lineno, len(input_lines)):
            result.append(input_lines[i])
        result = "\n".join(result)
    return result


def strip_leading_hash(code: str) -> str:
    """Strip a leading `#` (and surrounding whitespace) from each line, so
    comment text can be re-displayed as Markdown

    :param code: source text, possibly containing `#`-prefixed comment lines
    :returns: the text with each line's leading `#` removed
    """
    stripped_lines = []
    for line in code.split("\n"):
        line = line.strip()
        if line.startswith("#"):
            line = line[1:]
        stripped_lines.append(line)
    return "\n".join(stripped_lines)


def _drop_rubric_marker_lines(code: str) -> str:
    """Remove comment lines holding a rubric marker (``#[3] label``), which
    belong only in the rubric, so ``%%showcalc --comments`` never shows them"""
    return "\n".join(
        line
        for line in code.split("\n")
        if not _rubric_markers.is_marker_comment_line(line)
    )


class FormatCalculation:
    """Format a single assignment statement (one AST node) as a multi-line
    LaTeX equation progression: symbolic form, then (optionally) the
    substituted-numbers form, then the final numeric result.

    Does the actual work for a single statement within a
    :class:`Calculations` cell -- walking the assignment's AST and building
    up LaTeX for each side via the recursive, node-type-dispatched
    :meth:`_process_node`.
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
        :param verbose: print debug information while walking the AST (Default value = False)
        :param execute: currently unused (the assignment is always executed via `_execute_code`) (Default value = False)
        :param source_code: original source text of the statement, used to recover
            exact spans via :func:`get_node_source` (Default value = None)
        :param input_lines: the full cell's source, split into lines, for the same purpose (Default value = None)
        :param **kwargs:
        """
        self.namespace = namespace or get_caller_namespace()
        self.input_node = input_node
        self.progression = progression
        self.verbose = verbose
        self.iscomplex = False
        self.source = source_code
        self.input_lines = input_lines
        self.kwargs = kwargs
        self._process_assignment_node()

    def display(self):
        """Render `self.output_string` as LaTeX in the notebook output"""
        if IN_COLAB:
            enable_mathjax_colab()
        display(Latex(self.output_string))

    def _execute_code(self, code, namespace=None):
        """Execute a code string in `namespace`, capturing (rather than
        raising) any exception

        :param code: source code to `exec`
        :param namespace: namespace to execute in (Default value = None, uses `self.namespace`)
        :returns: the raised exception, or `None` if execution succeeded
        """
        namespace = namespace or self.namespace
        try:
            exec(code, namespace)
            return None
        except Exception as e:
            return e

    def _process_assignment_node(self):
        """Build `self.output_string`, the full LaTeX equation progression for
        `self.input_node`

        Executes the statement (so the LHS has a value to format
        numerically), formats both sides via :meth:`_process_node`, and
        assembles a `math_latex_environment` block showing as much of the
        symbolic -> substituted -> numeric progression as differs at each
        stage (or just the final numeric result if `self.progression` is
        false). If executing the statement raised, displays what was
        formatted so far, prints the statement's source with line numbers,
        and re-raises.
        """
        node = self.input_node
        RHS_Symbolic = ""
        if self.verbose:
            print("\n*** Processing RHS ***")
        RHS = self._process_node(node.value, self.namespace, self.verbose)
        RHS_Symbolic = RHS["symbolic"]
        RHS_Numeric = RHS["numeric"]
        if self.verbose:
            print("\n*** Processing LHS ***")
        LHS_execution_error = self._execute_code(self.source)
        LHS = self._process_node(node.targets[0], self.namespace, self.verbose)
        LHS_Symbolic = LHS["symbolic"]
        if LHS_execution_error:
            LHS["numeric"] = "??"
        LHS_Numeric = LHS["numeric"]
        MID_Symbolic = ""
        if len(node.targets) > 1:
            for target in node.targets[1:]:
                targ = self._process_node(target)
                MID_Symbolic += targ["symbolic"] + " = "
        if self.verbose:
            print(
                f"LHS_Symbolic: {LHS_Symbolic}\nRHS_Symbolic: {RHS_Symbolic}\nRHS_Numeric: {RHS_Numeric}\nLHS_Numeric: {LHS_Numeric}"
            )
        result = f"{math_delim_begin}\\begin{{{math_latex_environment}}}\n  {LHS_Symbolic} &= {MID_Symbolic} {RHS_Symbolic} "
        RSymComp = RHS_Symbolic.replace(" ", "")
        RNumComp = RHS_Numeric.replace(" ", "")
        LNumComp = LHS_Numeric.replace(" ", "")
        if self.progression:
            if RSymComp != RNumComp != LNumComp:
                if self.iscomplex:
                    result += f"\\\\\n    &= {RHS_Numeric}\\\\\n    &= {LHS_Numeric}"
                else:
                    result += f" = {RHS_Numeric} = {LHS_Numeric}"
            elif RSymComp != RNumComp:
                result += f" = {RHS_Numeric} "
            elif RNumComp != LNumComp:
                result += f" = {LHS_Numeric} "
        else:
            result += f" = {LHS_Numeric}"
        result += f"\n\\end{{{math_latex_environment}}}{math_delim_end}\n"
        self.output_string = result
        # each stage separately, so a rubric can show any subset of them
        # (see kilojoule.rubric)
        self.rubric_parts = {
            "lhs": LHS_Symbolic,
            "mid": MID_Symbolic,
            "symbolic": RHS_Symbolic,
            "numeric": RHS_Numeric,
            "result": LHS_Numeric,
            "complex": bool(self.iscomplex),
        }
        if LHS_execution_error:
            if IN_COLAB:
                enable_mathjax_colab()
            display(Markdown(self.output_string))
            print(f"{LHS_execution_error}")
            for i, line in enumerate(self.source.split("\n")):
                print(f"{node.lineno+i+1}\t{line}")
            raise LHS_execution_error

    def _process_node(
        self,
        node,
        namespace=None,
        symbolic=True,
        numeric=True,
        verbose=None,
        level=1,
        to_units=None,
        **kwargs,
    ):
        """Recursively render one AST node's symbolic and numeric LaTeX forms

        Dispatches on `node`'s type (constant, name, subscript, binary/unary
        op, function call, attribute, list, list comprehension, ...),
        recursing into child nodes as needed and combining their `symbolic`/
        `numeric` results (e.g. wrapping a `BinOp` in `\\frac{}{}`,
        `\\left(...\\right)`, etc. as appropriate for its operator and
        operand precedence). Node types without specific handling fall
        through to evaluating their source text directly.

        :param node: the `ast.AST` node to render
        :param namespace: namespace for evaluating sub-expressions (Default value = None, uses `self.namespace`)
        :param symbolic: compute the symbolic form; if falsy, `output["symbolic"]` is left as `" "` (Default value = True)
        :param numeric: compute the numeric form; if falsy, `output["numeric"]` is left as `" "` (Default value = True)
        :param verbose: print debug information (Default value = None, uses `self.verbose`)
        :param level: recursion depth, used only to indent verbose debug output (Default value = 1)
        :param to_units: convert a Quantity result to these units before formatting numerically (Default value = None)
        :param **kwargs: internal flags used in recursive calls (`nested_attr`, `in_fn_call`, `join_symb`, `list_delim`)
        :returns: `{"symbolic": ..., "numeric": ..., "code": ..., "list": ..., "dict": ...}`
        """
        namespace = namespace or self.namespace
        verbose = verbose or self.verbose
        if symbolic:
            symbolic = " "
        if numeric:
            numeric = " "
        code, trailing_comment = get_node_source(node, input_lines=self.input_lines)
        lst = []
        dct = {}
        line_indent = "  " * level
        next_level = level + 1
        if self.verbose:
            print(_ast_to_string(node, line_indent=line_indent))
            print(f"{line_indent}{numeric=}")

        # Number or String
        if isinstance(node, ast.Constant):
            symbolic = f"{node.value}"
            if numeric:
                numeric = symbolic

        # Name (Simple variable)
        elif isinstance(node, ast.Name):
            if numeric:
                numeric = to_numeric(
                    code,
                    namespace=namespace,
                    verbose=self.verbose,
                    line_indent=line_indent,
                    to_units=to_units,
                )
            symbolic = to_latex(code, namespace=namespace, verbose=self.verbose)
            # symbolic = adjust_italics(code)


        # Subscript
        elif isinstance(node, ast.Subscript):
            val = self._process_node(node.value, level=next_level)
            slc = self._process_node(node.slice, level=next_level)
            subscript = slc["symbolic"]
            if self.verbose:
                print(f"{line_indent}  {subscript}")
            split_subscript = subscript.split()
            subscript_list = []
            for i in split_subscript:
                if "\\" not in i and len(i) > 1:
                    if upright_multichar_names:
                        i = adjust_italics(i, in_subscript=True)
                    subscript_list.append(f"{{{i}}}")
                else:
                    subscript_list.append(i)
            subscript = "\\,".join(subscript_list)
            # symbolic = f"{{{val['symbolic']}}}_{{ {slc['numeric']} }}"
            symbolic = f"{{{subscript_base(val['symbolic'])}}}_{{ {subscript} }}"
            if numeric:
                numeric = to_numeric(
                    code, namespace, verbose=self.verbose, line_indent=line_indent
                )

        # Index
        elif isinstance(node, ast.Index):
            if self.verbose:
                print(f"{line_indent}processing index: {code}")
            source = node
            result = self._process_node(node.value, level=next_level)
            # symbolic = f'\\mathrm{{{result["symbolic"]}}}'
            if isinstance(node.value, ast.Name):
                symbolic = f"{{{to_latex(result['numeric'])}}}"
            else:
                # symbolic = f"\\mathrm{{{to_latex(code)}}}"
                symbolic = f"{{{to_latex(code)}}}"
            if self.verbose:
                print(f"{line_indent}symbolic: {symbolic}")
            if numeric:
                numeric = to_numeric(
                    code, namespace, verbose=self.verbose, line_indent=line_indent
                )

        # Simple Math Operation
        elif isinstance(node, ast.BinOp):
            self.iscomplex = True
            left = self._process_node(node.left, level=next_level)
            right = self._process_node(node.right, level=next_level)

            # Addition
            if isinstance(node.op, ast.Add):
                code = f"{left['code']} + {right['code']}"
                symbolic = f"{left['symbolic']} + {right['symbolic']}"
                if numeric:
                    numeric = f"{left['numeric']} + {right['numeric']}"

            # Subtraction
            elif isinstance(node.op, ast.Sub):
                code = f"{left['code']} - ({right['code']})"
                if isinstance(node.right, ast.BinOp):
                    if isinstance(node.right.op, ast.Add) or isinstance(
                        node.right.op, ast.Sub
                    ):
                        right["symbolic"] = f" \\left( {right['symbolic']} \\right)"
                        right["numeric"] = f"\\left( {right['numeric']} \\right)"
                if right["numeric"].startswith("-"):
                    right["numeric"] = f"\\left( {right['numeric']} \\right)"
                symbolic = f" {left['symbolic']} - {right['symbolic']} "
                if numeric:
                    numeric = f" {left['numeric']} - {right['numeric']} "

            # Multiplication
            elif isinstance(node.op, ast.Mult):
                code = f"({left['code']})*({right['code']})"
                if isinstance(node.left, ast.BinOp):
                    if isinstance(node.left.op, ast.Add) or isinstance(
                        node.left.op, ast.Sub
                    ):
                        left["symbolic"] = f"\\left( {left['symbolic']} \\right)"
                        left["numeric"] = f"\\left( {left['numeric']} \\right)"
                if isinstance(node.right, ast.BinOp):
                    if isinstance(node.right.op, ast.Add) or isinstance(
                        node.right.op, ast.Sub
                    ):
                        right["symbolic"] = f"\\left( {right['symbolic']} \\right)"
                        right["numeric"] = f"\\left( {right['numeric']} \\right)"
                symbolic = (
                    f" {left['symbolic']} {multiplication_symbol} {right['symbolic']} "
                )
                if numeric:
                    numeric = f" {left['numeric']} {multiplication_symbol} {right['numeric']} "

            # Division
            elif isinstance(node.op, ast.Div):
                # code = f"({left['code']})/({right['code']})"
                symbolic = f"\\frac{{ {left['symbolic']} }}{{ {right['symbolic']} }}"
                if numeric:
                    numeric = f"\\frac{{ {left['numeric']} }}{{ {right['numeric']} }}"

            # Exponent
            elif isinstance(node.op, ast.Pow):
                # code = f"({left['code']})**({right['code']})"
                if isinstance(node.left, ast.BinOp):
                    left["symbolic"] = f"\\left({left['symbolic']}\\right)"
                    left["numeric"] = f"\\left({left['numeric']}\\right)"
                elif "\ " in left["numeric"] or "^" in left["numeric"]:
                    left["numeric"] = f"\\left({left['numeric']} \\right)"
                if isinstance(node.right, ast.BinOp):
                    if not isinstance(node.right.op, ast.Div):
                        right["symbolic"] = f"\\left({right['symbolic']}\\right)"
                        right["numeric"] = f"\\left({right['numeric']}\\right)"

                symbolic = f"{{{left['symbolic']}}}^{{{right['symbolic']}}}"
                if numeric:
                    numeric = f"{{{left['numeric']}}}^{{{right['numeric']}}}"

            else:
                print(f"BinOp not implemented for {node.op.__class__.__name__}")
                print(_ast_to_string(node))

        # Unary Operation
        elif isinstance(node, ast.UnaryOp):
            if self.verbose:
                print(f"{line_indent}Processing UnaryOp: {node.operand}")
            if isinstance(node.op, ast.USub):
                operand = self._process_node(node.operand, level=next_level)
                symbolic = f"-{operand['symbolic']}"
                # code = symbolic
                if numeric:
                    numeric = f"-\\left( {operand['numeric']} \\right)"
            else:
                print(
                    f"{line_indent}UnaryOp not implemented for {node.op.__class__.__name__}"
                )
                _ast_to_string(node, line_indent=line_indent)

        # Function call
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                attr = self._process_node(node.func, in_fn_call=True, level=next_level)
                fn_name_sym = attr["symbolic"]
                fn_name_code = attr["code"]
            else:
                fn_name_sym = fn_name_code = node.func.id
            fn_base_name = fn_name_code.split(".")[-1]
            # absolute value
            if fn_base_name == "abs":
                symbolic = " \\left| "
                if numeric:
                    numeric = symbolic
                symbolic_close = numeric_close = " \\right|"
            # square root
            elif fn_base_name == "sqrt":
                symbolic = numeric = "\\sqrt{"
                symbolic_close = numeric_close = "}"
            else:
                if not isinstance(node.func, ast.Attribute):
                    # If node.func was an ast.Attribute, fn_name_sym came
                    # from attr["symbolic"] above, which the Attribute
                    # branch below (see its own re.sub("_", r"\_", ...))
                    # already escaped -- escaping it again here would
                    # double the backslash on any underscore (e.g.
                    # `air.c_v(...)` -> `c\_v` -> `c\\_v`, which breaks
                    # the LaTeX compile).
                    fn_name_sym = re.sub("_", r"\_", fn_name_sym)
                symbolic = numeric = f"\\mathrm{{ {fn_name_sym} }}\\left( "
                symbolic_close = numeric_close = " \\right)"
            code = f"{fn_name_code}("
            arg_idx = 0
            for idx, arg in enumerate(node.args):
                if idx > 0:
                    code += ", "
                    symbolic += ", "
                    if numeric:
                        numeric += ", "
                if verbose:
                    print(f"{line_indent}Processing Arg: {arg}")
                parg = self._process_node(arg, level=next_level)
                if verbose:
                    inspect(parg)
                code += parg["code"]
                symbolic += parg["symbolic"]
                if numeric is not None:
                    numeric += parg["numeric"]
                arg_idx += 1
            for kw in node.keywords:
                val = self._process_node(kw.value, level=next_level)
                if arg_idx > 0:
                    code += ", "
                    symbolic += ", "
                    if numeric is not None:
                        numeric += ", "
                code += f"{kw.arg} = {val['code']}"
                kw_sym = re.sub("_", r"\_", kw.arg)
                symbolic += f"\\mathrm{{ {kw_sym} }} = {val['symbolic']}"
                if numeric is not None:
                    numeric += f"\\mathrm{{ {kw_sym} }} = {val['numeric']}"
                arg_idx += 1
            code += ")"
            symbolic += symbolic_close
            if numeric is not None:
                numeric += symbolic_close

            # Quantity
            if fn_base_name == "Quantity":
                if verbose:
                    print(
                        f"{line_indent}Processing Quantity: {code}\n{line_indent}  node.args={node.args}"
                    )
                symbolic = to_numeric(
                    code,
                    namespace=self.namespace,
                    verbose=self.verbose,
                    line_indent=line_indent,
                )
                numeric = symbolic
            # .plus_minus()
            elif fn_base_name == "plus_minus":
                #                 try:
                uncertainty = node.args[0].value
                relative = False
                for kw in node.keywords:
                    if kw.arg == "relative":
                        relative = kw.value.value
                if relative:
                    unc_str = f"{100*uncertainty}\\%"
                else:
                    unc_str = f"{uncertainty}"
                if verbose:
                    print(
                        f"{line_indent}Processing plus_minus: {code}\n{line_indent}  node.args={node.args}\n{line_indent}  node.keywords={node.keywords}"
                    )
                    for kw in node.keywords:
                        print(
                            f"{line_indent}kw.arg={kw.arg}; {self._process_node(kw.value, level=next_level)}"
                        )
                        print(f"{line_indent}{kw.value.value}")
                val = self._process_node(node.func.value, level=next_level)
                symbolic = val["symbolic"]
                code = val["code"]
                if numeric is not None:
                    numeric = val["numeric"]
                quantity = eval(code)
                symbolic = f"\\left( {quantity.magnitude} \\pm {unc_str} \\right)\\ {quantity.units:~L}"
                if numeric is not None:
                    numeric = symbolic
            # .to()
            elif fn_base_name == "to":
                if verbose:
                    print("<=== .to() ")
                    print(f"{node=}")
                    print(f"{parg=}")
                    inspect(node)
                    print(f".to() units -> {code}")
                    print(f".to() units -> {node}")
                val = self._process_node(
                    node.func.value, level=next_level, to_units=parg["symbolic"]
                )
                symbolic = val["symbolic"]
                code = val["code"]
                if numeric is not None:
                    numeric = val["numeric"]
                if verbose:
                    print(".to() ===>")
            # sum()
            if fn_base_name == "sum":
                symbolic = numeric = ""
                if isinstance(node.args[0], ast.ListComp):
                    listcomp = self._process_node(
                        node.args[0],
                        join_symb="+",
                        list_delim=["", ""],
                        level=next_level,
                    )
                    elt = self._process_node(node.args[0].elt, level=next_level)
                    for comprehension in node.args[0].generators:
                        symbolic += r"\sum"
                        # numeric += r"\sum"
                        target = self._process_node(
                            comprehension.target,
                            level=next_level,
                        )
                        comp_iter = self._process_node(
                            comprehension.iter, level=next_level
                        )
                        symbolic += f"_{{{target['symbolic']}={comp_iter['symbolic']}}}"
                        # numeric += f"_{{{target['numeric']}}}"
                    symbolic += f"{{ {elt['symbolic']} }}"
                    if numeric is not None:
                        numeric += f"{{ {listcomp['numeric']} }}"

        # Attribute
        elif isinstance(node, ast.Attribute):
            val = self._process_node(node.value, nested_attr=True, level=next_level)
            code = f"{val['code']}.{node.attr}"
            symbolic = code
            if numeric is not None:
                numeric = symbolic
            if "nested_attr" not in kwargs:
                *paren, attr = code.split(".")
                symbolic = f"\\underset{{ {'.'.join(paren)} }}{{ {attr} }}"
                symbolic = re.sub("_", r"\_", symbolic)
                if "in_fn_call" in kwargs:
                    if numeric is not None:
                        numeric = symbolic
                else:
                    if self.verbose:
                        print(f"code: {code}")
                    if numeric is not None:
                        numeric = to_numeric(
                            code,
                            namespace=self.namespace,
                            verbose=self.verbose,
                            line_indent=line_indent,
                        )

        # List
        elif isinstance(node, ast.List):
            lst = []
            for i in node.elts:
                if self.verbose:
                    print(f"{line_indent}{i}")
                lst.append(self._process_node(i, level=next_level))
                if self.verbose:
                    print(f"{line_indent}{lst[-1]}")
            if self.verbose:
                print(f"{line_indent}{lst}")
            code = "[" + ",".join([i["code"] for i in lst]) + "]"
            if len(lst) <= 3:
                symbolic = "[" + ",".join([i["symbolic"] for i in lst]) + "]"
                if numeric is not None:
                    numeric = "[" + ",".join([i["numeric"] for i in lst]) + "]"
            else:
                symbolic = f"[{lst[0]['symbolic']}, \ldots, {lst[-1]['symbolic']}]"
                if numeric is not None:
                    numeric = f"[{lst[0]['numeric']}, \ldots, {lst[-1]['numeric']}]"

        # List Comprehension
        elif isinstance(node, ast.ListComp):
            if "join_symb" in kwargs:
                join_symb = kwargs["join_symb"]
            else:
                join_symb = ", "
            if "list_delim" in kwargs:
                list_delim = kwargs["list_delim"]
            else:
                list_delim = ["\\left[", "\\right]"]
            lst = eval(get_node_source(node, self.input_lines)[0], self.namespace)
            elt = self._process_node(node.elt, level=next_level)
            symbolic = f"{{\\left[ {elt['symbolic']} \\right]}}"
            for comprehension in node.generators:
                target = self._process_node(comprehension.target, level=next_level)
                comp_iter = self._process_node(comprehension.iter, level=next_level)
                symbolic += f"_{{{target['symbolic']}={comp_iter['symbolic']}}}"
            if numeric is not None:
                if len(lst) <= 3:
                    numeric = (
                        list_delim[0]
                        + join_symb.join(
                            [
                                to_numeric(
                                    i,
                                    self.namespace,
                                    self.verbose,
                                    line_indent=line_indent,
                                )
                                for i in lst
                            ]
                        )
                        + list_delim[1]
                    )
                else:
                    numeric = f"[{to_numeric(lst[0],self.namespace, line_indent=line_indent)}{join_symb}\ldots{join_symb}{to_numeric(lst[-1],self.namespace, line_indent=line_indent)}]"

        # Not Implemented
        else:
            if self.verbose:
                print(f"{line_indent}not implemented for {node.__class__.__name__}")
                _ast_to_string(node, line_indent=line_indent)
            code = get_node_source(node, self.input_lines)[0]
            symbolic = code
            if numeric is not None:
                numeric = f"{eval(code, self.namespace)}"

        output = dict(symbolic=symbolic, numeric=numeric, code=code, list=lst, dict=dct)
        if self.verbose:
            print(f"{line_indent}{type(node)} output: {output}")
        return output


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
        :param verbose: print debug information while processing (Default value = False)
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
        self.namespace = namespace or get_caller_namespace()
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
        globals()["__inside_kj_display_Calculations__"] = True

        if repeat_for:
            gen_var, gen_expr = repeat_for.split(" in ", 1)
            gen_var = gen_var.strip()
            gen_range = eval(gen_expr.strip(), self.namespace)
            if verbose:
                print(f"{gen_range}")
            for gen_val in gen_range:
                if verbose:
                    print(f"{gen_var=}; {gen_val=}")
                self.namespace[gen_var] = gen_val
                self.process_body()
        elif repeat_n:
            for i in range(repeat_n):
                self.process_body()
        else:
            self.process_body()
        globals()["__inside_kj_display_Calculations__"] = False

    def process_body(self):
        """Process `self.cell_string` top to bottom and display the accumulated
        result as a single Markdown block

        Parses the source into an AST, and for each top-level statement
        interleaves any preceding comment text (via
        :func:`source_before_node`/:func:`source_between_nodes`, re-shown as
        Markdown if `self.comments`) with that statement's formatted output
        from :meth:`process_node`.

        Rubric markers (``#[3] label``, see :mod:`kilojoule.rubric`) are
        never shown in the notebook, even with `self.comments`. The items
        they define -- including each marked calculation's LaTeX stages --
        are stored in the displayed output's metadata, where
        :func:`kilojoule.rubric.export_rubric` reads them from the saved
        notebook.
        """
        self.cell_output = ""
        self.tree = ast.parse(self.cell_string)
        _, rubric_markers = _rubric_markers.scan_code(self.cell_string)
        marked_stmts = {cm.stmt for cm in rubric_markers if cm.stmt is not None}
        captured = {}
        for i, node in enumerate(self.tree.body):
            # print comments if enabled
            if self.comments:
                if i == 0:
                    leading_source = source_before_node(node, self.input_lines)
                else:
                    leading_source = source_between_nodes(
                        self.tree.body[i - 1], node, self.input_lines
                    )
                self.cell_output += strip_leading_hash(
                    _drop_rubric_marker_lines(leading_source)
                )
            result = self.process_node(node)
            if i in marked_stmts:
                captured[i] = result
        if self.comments and self.tree.body:
            trailing_source_code = source_after_node(
                self.tree.body[-1], self.input_lines
            )
            self.cell_output += strip_leading_hash(
                _drop_rubric_marker_lines(trailing_source_code)
            )
        if IN_COLAB:
            enable_mathjax_colab()
        rubric = self._rubric_payload(rubric_markers, captured)
        if rubric:
            display(Markdown(self.cell_output), metadata={"kilojoule": {"rubric": rubric}})
        else:
            display(Markdown(self.cell_output))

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
        """Process a single top-level statement, appending to `self.cell_output`

        Assignments are formatted as an equation progression via
        :class:`FormatCalculation`; bare expressions are evaluated and their
        `str()` appended; anything else (imports, function defs, control
        flow, ...) is executed directly. If executing a non-assignment,
        non-expression statement raises, displays what's been accumulated
        so far, prints the statement's source with line numbers, and
        re-raises.

        :param node: the `ast.stmt` node to process
        :returns: the :class:`FormatCalculation` for an assignment, the
            value of a bare expression, or ``None`` for anything else
        """
        source_code, trailing_comment = get_node_source(node, self.input_lines)
        if isinstance(node, ast.Assign):
            formatted_calc = FormatCalculation(
                node,
                namespace=self.namespace,
                progression=self.progression,
                verbose=self.verbose,
                symbolic=self.symbolic,
                numeric=self.numeric,
                source_code=source_code,
                trailing_comment=trailing_comment,
                input_lines=self.input_lines,
                **self.kwargs,
            )
            self.cell_output += formatted_calc.output_string + "\n"
            return formatted_calc
        elif isinstance(node, ast.Expr):
            result = eval(source_code, self.namespace)
            self.cell_output += str(result) + "\n"
            return result
        else:
            try:
                exec(source_code, self.namespace)
            except Exception as e:
                if IN_COLAB:
                    enable_mathjax_colab()
                display(Markdown(self.cell_output))
                print(f"{e}")
                split_lines = source_code.split("\n")
                for i, line in enumerate(split_lines):
                    print(f"{node.lineno+i+1}\t{line}")
                raise (e)


class QuantityTables:
    """Display every `QuantityTable` found in a namespace"""

    def __init__(self, namespace=None, show=False, **kwargs):
        """
        :param namespace: namespace to scan for `QuantityTable` instances (Default value = None, uses the caller's namespace)
        :param show: display each table immediately, rather than only building `self.output_string` (Default value = False)
        :param **kwargs:
        """
        self.namespace = namespace or get_caller_namespace()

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
        self.namespace = namespace or get_caller_namespace()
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
        # use regex to remove empty line from end of align environment if it exists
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
            if "__inside_kj_display_Calculations__" in globals():
                if globals()["__inside_kj_display_Calculations__"]:
                    show = False
                else:
                    show = True
            else:
                show = True
        self.namespace = namespace or get_caller_namespace()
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
