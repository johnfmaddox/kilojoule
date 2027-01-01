r"""kiloJoule display module

This module provides classes for parsing python code as text and
formatting for display using \LaTeX. The primary use case is coverting
Jupyter notebook cells into MathJax output by showing a progression of
caculations from symbolic to final numeric solution in a multiline
equation. The \LaTeX code can be stored as a string for writing to a
file or copying to an external document.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from IPython import get_ipython
from IPython.display import display, update_display, HTML, Math, Latex, Markdown

logger = logging.getLogger(__name__)

# True while a %%kilojoule cell runs, so Summary() inside one returns its
# LaTeX for the cell's output instead of displaying it separately
_in_calculations = ContextVar("kilojoule_in_calculations", default=False)

IN_COLAB = "google.colab" in str(get_ipython())


def enable_mathjax_colab() -> None:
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
# The tables' names in kiloJoule 0.6, kept for code that still uses them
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
# (kilojoule.params["display.significant_figures"]): a number, and whether
# a value with an uncertainty is rounded where that is instead
# ("auto")
EXACT_FIGURES = 5
significant_figures = EXACT_FIGURES
auto_figures = True

# where a value is shown with its uncertainty while a line or a cell that says so is shown
# (a tuple of "terms" and "result", empty for nowhere); None: where `show_letters` says, a u after n or r
uncertainty = None
# how an uncertainty is written, and to how many digits
# (kilojoule.params["display.uncertainty_form"], ["display.uncertainty_digits"])
uncertainty_form = "absolute"
uncertainty_digits = 2
# what's written under a correlation's uncertainty where it's a ± of its own (["display.correlation_label"])
correlation_label = "corr"

# Exact names of functions and constants and their LaTeX, checked after
# name_latex
variable_name_latex_subs = {
    "np.log": r"\ln ",
    "math.log": r"\ln ",
    "log": r"\ln ",
    "np.pi": r"\pi",
    "math.pi": r"\pi",
}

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


#: the stages a calculation shows, unless its ``#[show=...]`` marker or
#: its cell's ``--show`` says otherwise: s (symbolic), n (numbers
#: substituted), r (result). A capital shows the stage in detail: S with
#: the symbolic steps behind it (a differential equation's solution, an
#: integral's antiderivative), N with unit conversions as factors equal
#: to one, (1 kJ / 1 kPa·m³) (see :mod:`kilojoule._showcalc.conversions`).
#: A u after n or r shows that stage's values with their uncertainty, and
#: U how the result's uncertainty is calculated from its inputs'
#: (:func:`kilojoule._markers.parse_show`).
show_letters = "SNru"


def default_stages(progression: bool = True) -> str:
    """The stages a calculation shows by default, as lowercase letters:
    `show_letters`', without the substituted numbers if not `progression`"""
    letters = _show()[0]
    if not progression:
        letters = letters.replace("n", "") or letters
    return letters


def default_details() -> str:
    """What's shown in detail by default, of ``s`` (symbolic steps), ``n``
    (conversions as factors) and ``u`` (the uncertainty's calculation):
    `show_letters`' capitals"""
    return _show()[1]


def default_uncertainty() -> tuple:
    """Where a value is shown with its uncertainty by default, a tuple of
    ``"terms"`` (the values substituted) and ``"result"``, by
    `show_letters`' u"""
    return _show()[2]


def _show() -> tuple:
    from .._markers import parse_show

    return parse_show(show_letters)


def shows_factors(details: str | None = None) -> bool:
    """Whether unit conversions are shown as factors: where the numbers
    are shown in detail, by `details` (a line's or a cell's, as lowercase
    letters) or else by `show_letters`"""
    return "n" in (default_details() if details is None else details)


#: the stages a line whose right side uses an unknown shows, unless its
#: ``#[show=...]`` marker says otherwise: s (symbolic), n (numbers
#: substituted, unknowns as symbols), r (the result, with unknowns as
#: symbols)
unknown_stages = "s"

#: the stages a ``#=`` line shows, unless its ``#[show=...]`` marker says
#: otherwise: s (symbolic), n (known values substituted, everything else
#: as a symbol); see :mod:`kilojoule._showcalc.equations`
equation_stages = "s"

#: what has an equation number in VS Code and in a PDF: ``"calculation"``
#: (one for each block of lines, on its first), ``"line"`` or ``"labeled"``
#: (only an equation with a label); see :mod:`kilojoule._showcalc.labels`
equation_numbers = "calculation"

#: the marks of footnotes: ``"symbols"`` († ‡ § …), ``"letters"`` or
#: ``"numbers"``; see :mod:`kilojoule._showcalc.notes`
note_marks = "symbols"

#: the d of a differential on a ``#=`` line (``d(T)``): ``"upright"``
#: (ISO 80000-2) or ``"italic"``; see :mod:`kilojoule._showcalc.forms`
differential = "upright"

#: the letter of the imaginary unit, shown upright: ``"i"`` or ``"j"``, as
#: in electrical engineering, where i is a current
imaginary_unit = "i"

#: how an inverse trigonometric or hyperbolic function is written:
#: ``"power"`` (sin to the -1) or ``"arc"`` (arcsin)
inverse_functions = "power"

#: how a vector's and a matrix's symbol is written on a line that
#: calculates with them: ``"bold"``, ``"arrow"`` (an arrow over a vector, a
#: matrix in bold) or ``"plain"``. An element's symbol, d_0, is plain in any
vectors = "bold"

#: how the value of a vector of two or three elements is written:
#: ``"column"``, or ``"unit vectors"``, a sum of its components along i,
#: j and k
vector_values = "column"

#: the first index shown for an element of an array, ``d[0]``: 0, as the
#: code has it, or 1
index_start = 0

#: how closely the sides of a ``%%kilojoule`` ``lhs == rhs`` statement must
#: agree to be checked (✓): the largest fraction of the largest term on
#: any side they may differ by (see :mod:`kilojoule._showcalc.equations`)
check_tolerance = 1e-6

# how many passes of a for loop %%kilojoule shows, unless told otherwise
DEFAULT_PASSES = 5

# The code is in the modules beside this one; every name is still reached here.
from ._latex import (
    symbol_to_latex, set_latex, _MULTI_SUBSCRIPT_NAME_RE, escape_multi_subscript_names, to_numeric, times_ten,
    numeric_to_string, array_latex, element_subscript, matrix_symbol, string_item_latex, to_latex, name_to_latex,
    over_to_latex, subscript_base, process_subscript, index_to_latex, adjust_italics, as_operand,
    shows_uncertainty, shown_as, unit_vector_sum,
)
from ._format import FormatCalculation, _units_text
from ._calculations import Calculations
from ._equation import Equation, Text, _frame_namespace
from ._summary import QuantityTables, Quantities, Summary

__all__ = [
    "adjust_italics", "array_latex", "Calculations", "check_tolerance", "DEFAULT_NAME_LATEX",
    "DEFAULT_PASSES", "differential", "dimensionless_group_names", "element_subscript", "enable_mathjax_colab",
    "Equation", "equation_numbers", "equation_stages", "escape_multi_subscript_names", "FormatCalculation",
    "imaginary_unit", "index_start",
    "index_to_latex", "inverse_functions", "italic_multichar_exceptions", "math_delim_begin", "math_delim_end", "math_latex_environment",
    "matrix_symbol", "multiplication_symbol", "name_latex", "name_to_latex", "note_marks", "numeric_to_string", "over_to_latex",
    "post_latex_substitutions", "post_sympy_latex_substitutions", "pre_latex_substitutions",
    "pre_sympy_latex_substitutions", "process_subscript", "Quantities", "QuantityTables", "set_latex",
    "significant_figures", "string_item_latex", "subscript_base", "Summary", "symbol_to_latex", "Text", "times_ten",
    "to_latex", "to_numeric", "unknown_stages", "upright_multichar_names", "unit_vector_sum", "variable_name_latex_subs", "vector_values", "vectors",
]
