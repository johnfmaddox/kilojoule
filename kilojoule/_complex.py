"""Complex numbers: a potential flow's complex potential, a vibration's or
a thermal wave's amplitude

A value is real unless it's asked to be complex: an unknown is with
``Unknown(..., complex=True)``, an independent variable with
``kj.Variable(..., complex=True)``. What the rest of kiloJoule shares about
them is here: a number that may be either, the real and imaginary parts of
an expression in symbols, and how one is written.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import sympy

#: the part of a number's size that its real or imaginary part can be and
#: only be rounding: ``exp(1j*pi)`` is -1 + 1.2e-16i
NOISE = 1e-12


def is_complex(value: Any) -> bool:
    """Whether `value` is a complex number, or an array or a quantity of
    them, whatever its imaginary part is"""
    magnitude = getattr(value, "_magnitude", value)
    if isinstance(magnitude, np.ndarray):
        return magnitude.dtype.kind == "c"
    return isinstance(magnitude, complex | np.complexfloating)


def number(value: Any, part: float = 0.0) -> float | complex:
    """`value`, a number (sympy's too), as a float; as a complex number if
    it has an imaginary part of more than `part` of its size

    :raises TypeError: if it isn't one number
    """
    if isinstance(value, numbers.Real):
        return float(value)
    found = complex(value)
    return found.real if abs(found.imag) <= part * abs(found) else found


def settled(values: np.ndarray, size: Any = None, part: float = NOISE) -> np.ndarray:
    """`values`, an array of numbers, as real ones if every imaginary part
    is only rounding: no more than `part` of the largest value, or of `size`"""
    values = np.asarray(values)
    if values.dtype.kind != "c":
        return np.asarray(values, dtype=float)
    largest = np.max(np.abs(values), initial=0.0) if size is None else size
    return values.real if np.all(np.abs(values.imag) <= part * np.asarray(largest)) else values


# ------------------------------------------------- expressions in symbols


def assumptions(can_be_complex: bool) -> dict[str, bool]:
    """What sympy is told of a symbol, or an unknown function: that it's a
    complex number, if it can be one. It's then another symbol than a real
    one of the same name, which sympy keeps one of for the whole notebook."""
    return {"complex": True} if can_be_complex else {}


def said_complex(symbol: Any) -> bool:
    """Whether `symbol`, or unknown function `symbol`, was declared with
    ``complex=True``"""
    solved = getattr(symbol, "kilojoule_solved", None)
    if isinstance(symbol, type):  # a function: what it isn't told is its class's property
        return symbol.is_complex is True or bool(getattr(solved, "complex", False))
    return getattr(symbol, "is_complex", None) is True and symbol.is_real is None


def _with_real_symbols(expression) -> tuple:
    """`expression` with a real stand-in for each symbol, and each function
    of them, that wasn't declared complex; and what each stands for"""
    import sympy
    from sympy.core.function import AppliedUndef

    kept = {}

    def is_real(part):
        return not part.has(sympy.I) and not any(map(said_complex, part.free_symbols)) and not any(
            said_complex(applied.func) for applied in part.atoms(AppliedUndef))

    def replaced(part):
        if part.is_Symbol:
            if part.is_real is not None or said_complex(part):
                return part
        elif not isinstance(part, AppliedUndef | sympy.Derivative | sympy.Subs | sympy.Integral):
            return part.func(*map(replaced, part.args)) if part.args else part
        elif not is_real(part):
            return part
        if part not in kept:
            kept[part] = sympy.Dummy(str(part), real=True)
        return kept[part]

    found = replaced(sympy.sympify(expression))
    return found, {stand_in: part for part, stand_in in kept.items()}


def is_real(expression: Any) -> bool:
    """Whether `expression` is a real number wherever its symbols are what
    they were declared: ``z.real`` is, for a complex ``z``"""
    import sympy

    if not isinstance(expression, sympy.Basic):
        return not is_complex(expression) or number(expression, NOISE).__class__ is float
    found, _ = _with_real_symbols(expression)
    found = found.replace(lambda e: isinstance(e, (sympy.re, sympy.im, sympy.arg, sympy.Abs)),
                          lambda *args: sympy.Dummy(real=True))
    if not found.has(sympy.I) and all(s.is_real for s in found.free_symbols) and not found.atoms(
            sympy.core.function.AppliedUndef):
        return True
    if found.is_extended_real is not None:
        return found.is_extended_real
    # worked out from its parts: z*conjugate(z)
    found = found.xreplace({s: with_parts(s)[0] for s in found.free_symbols if not s.is_real})
    return not found.atoms(sympy.core.function.AppliedUndef) and sympy.expand(found.as_real_imag()[1]) == 0


def _part(work: Callable) -> Callable:
    """The function of an expression that `work` is of one with real symbols"""
    def part(expression):
        found, back = _with_real_symbols(expression)
        return work(found).xreplace(back)

    part.__doc__ = work.__doc__
    return part


@_part
def real_part(expression: sympy.Basic) -> sympy.Basic:
    """The real part of `expression`, its symbols real unless they were
    declared complex: ``U*(x + R**2*x/(x**2 + y**2))`` for a cylinder's
    complex potential at ``z = x + 1j*y``"""
    return expression.as_real_imag()[0]


@_part
def imaginary_part(expression: sympy.Basic) -> sympy.Basic:
    """The imaginary part of `expression`, as :func:`real_part`"""
    return expression.as_real_imag()[1]


@_part
def conjugate(expression: sympy.Basic) -> sympy.Basic:
    """The complex conjugate of `expression`, as :func:`real_part`"""
    return expression.conjugate()


@_part
def argument(expression: sympy.Basic) -> sympy.Basic:
    """The angle of `expression` in the complex plane, in radians, as
    :func:`real_part`"""
    import sympy

    across, up = expression.as_real_imag()
    return sympy.atan2(up, across)


def with_parts(symbol: sympy.Symbol) -> tuple[sympy.Basic, sympy.Symbol, sympy.Symbol]:
    """``(a + I*b, a, b)`` with two new real symbols, to stand for
    complex `symbol`"""
    import sympy

    across, up = (sympy.Dummy(f"{symbol}_{part}", real=True) for part in ("re", "im"))
    return across + sympy.I * up, across, up


def with_numbers_combined(expression: sympy.Basic) -> sympy.Basic:
    """`expression` with the numbers in each product as one, where any is
    complex: ``exp((1.0 + 1.0*I)*y)`` for ``exp(1.4142*sqrt(I)*y)``"""
    import sympy

    def combined(product):
        together = [f for f in product.args if f.is_number]
        if not any(f.has(sympy.I) and f != sympy.I for f in together):
            return product
        value = number(sympy.Mul(*together).evalf(), NOISE)
        real, imaginary = complex(value).real, complex(value).imag
        # a part that is only rounding is none
        parts = [part if abs(part) > NOISE * abs(value) else 0 for part in (real, imaginary)]
        return sympy.Mul(parts[0] + sympy.I * parts[1], *(f for f in product.args if not f.is_number))

    return expression.replace(lambda e: e.is_Mul, combined)


def real_form(expression: sympy.Basic) -> sympy.Basic:
    """`expression`, of a function that is a real number, without complex
    exponentials where they cancel: ``cos(2*t)`` for
    ``0.5*exp(2*I*t) + 0.5*exp(-2*I*t)``; as it is if they don't"""
    import sympy

    if not expression.has(sympy.I):
        return expression
    largest = max((abs(f) for f in expression.atoms(sympy.Float)), default=1)
    left = sympy.expand(imaginary_part(expression))
    left = left.xreplace({f: 0 for f in left.atoms(sympy.Float) if abs(f) <= NOISE * largest})
    return real_part(expression) if left == 0 else expression


# ------------------------------------------------------------- as LaTeX


def imaginary_unit() -> str:
    """The imaginary unit as LaTeX: the letter of the
    ``display.imaginary_unit`` setting, upright, so that it isn't taken
    for a variable named i or j"""
    from . import display

    return f"\\mathrm{{{display.imaginary_unit}}}"


def printer_settings() -> dict[str, Any]:
    """What every ``sympy.latex`` and LaTeX printer is given, so that it
    writes functions and the imaginary unit as the rest of kiloJoule does:
    ``ln``, not ``log``, and an inverse function as the
    ``display.inverse_functions`` setting says"""
    from . import display

    return {"ln_notation": True, "imaginary_unit": imaginary_unit(),
            "inv_trig_style": "full" if display.inverse_functions == "arc" else "power"}


def expression_latex(expression: sympy.Basic, **settings: Any) -> str:
    """``sympy.latex`` of `expression`, with functions, the imaginary unit
    and the parts of a complex number written as the rest of kiloJoule
    writes them (:func:`printer_settings`, :func:`with_kilojoule_names`)

    :param settings: ``sympy.latex``'s own
    """
    import sympy

    return with_kilojoule_names(sympy.latex(expression, **printer_settings(), **settings))


#: functions sympy names in another way than the rest of kiloJoule: the parts
#: of a complex number, the inverse hyperbolic functions by name, and the
#: angle of a point, which keeps numpy's name
_SYMPY_NAMES = {"re": "Re", "im": "Im", "arsinh": "arcsinh", "arcosh": "arccosh", "artanh": "arctanh",
                "atan_{2}": "arctan2"}


def with_kilojoule_names(text: str) -> str:
    """sympy's LaTeX `text` with functions named as the rest of kiloJoule
    names them: Re and Im, and arcsinh, not arsinh"""
    for name, ours in _SYMPY_NAMES.items():
        text = text.replace(f"\\operatorname{{{name}}}", f"\\operatorname{{{ours}}}")
    return text


def _times_i(text: str) -> str:
    """``4i``, and ``i`` for 1i, with an upright i"""
    return f"{text.removesuffix('1') if text in ('1', '-1') else text}{imaginary_unit()}"


def latex(value: complex, write: Callable[[float], str], grouped: bool = True) -> str:
    """A complex number as LaTeX: ``\\left( 3 + 4\\mathrm{i} \\right)``,
    ``4\\mathrm{i}``, or ``3`` for one whose imaginary part is only
    rounding

    :param write: writes one real number
    :param grouped: whether a sum has parentheses around it
    """
    value = complex(value)
    size = abs(value)
    if not np.isfinite(size):
        return f"{value}".replace("j", imaginary_unit()).strip("()")
    across, up = (0.0 if abs(part) <= NOISE * size else part for part in (value.real, value.imag))
    if not up:
        return write(across)
    if not across:
        return _times_i(write(up))
    text = f"{write(across)} {'-' if up < 0 else '+'} {_times_i(write(abs(up)))}"
    return f"\\left( {text} \\right)" if grouped else text
