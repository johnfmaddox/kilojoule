"""
    _math
    ~~~~~
    The math functions and constants that both star imports give
    (``from kilojoule import *`` and ``from kilojoule.symbols import *``).
    Private, so it isn't a third import path; ``pi`` and ``e`` are here, not
    in :mod:`kilojoule.constants`, which holds physical constants.

    numpy's trigonometric functions take angles as Quantities
    (``sin(Quantity(30, "deg"))`` is 0.5), so they are numpy's.
"""

from __future__ import annotations

import functools
from math import e

import numpy as np
from numpy import (
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    cos,
    cosh,
    exp,
    log,
    log10,
    pi,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
)

from kilojoule._lazy import scipy
from kilojoule.units import Quantity

ln = log


def sec(angle: Quantity | float) -> Quantity | float:
    """Secant, 1/cos(angle)

    The length of a rafter that covers a run of 4 m at a slope of 30°::

        theta = Quantity(30, "deg")
        L = Quantity(4, "m")*sec(theta)          # 4.6188 m

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the secant
    """
    return 1 / np.cos(angle)


def csc(angle: Quantity | float) -> Quantity | float:
    """Cosecant, 1/sin(angle)

    The length of a ramp that rises 2 m at 15° from level::

        theta = Quantity(15, "deg")
        L = Quantity(2, "m")*csc(theta)          # 7.7274 m

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the cosecant
    """
    return 1 / np.sin(angle)


def cot(angle: Quantity | float) -> Quantity | float:
    """Cotangent, 1/tan(angle)

    How far along the ground a ramp at 5° runs to rise 1 m::

        theta = Quantity(5, "deg")
        run = Quantity(1, "m")*cot(theta)        # 11.43 m

    :param angle: the angle, as a quantity in degrees or radians, or a
        number in radians
    :returns: the cotangent
    """
    return 1 / np.tan(angle)


# Special functions of a dimensionless argument: a number, an array or a
# dimensionless quantity (scipy.special loads at the first call). The
# formula library uses them by these names.
def _carried(function):
    """`function`, which takes its argument as a plain number, giving a
    result with the uncertainty the argument gives it, by sequential
    perturbation: a dimensionless quantity for a quantity, as ``sqrt``
    and ``exp`` give, and a plain number or array for one"""
    from ._uncertainty._core import propagate

    carried = propagate(function, elementwise=True)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        result = carried(*args, **kwargs)
        if not hasattr(result, "magnitude") and any(hasattr(a, "magnitude") for a in (*args, *kwargs.values())):
            return Quantity(result, "")  # an exact quantity's, which nothing was propagated for
        return result

    return wrapper


def _dimensionless(x):
    """`x` as a plain number or array: a quantity's magnitude, once it's
    converted to dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        return x.to("").magnitude
    return x


@_carried
def I_0(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Modified Bessel function of the first kind, order 0

    It gives the temperature across a thin disk that's heated at its rim
    and cooled by air on its faces. The center's temperature above the
    air's, as a fraction of the rim's::

        m = Quantity(20, "1/m")                  # sqrt(2 h/(k t)) for the disk
        r_o = Quantity(50, "mm")                 # the rim's radius
        1/I_0(m*r_o)                             # 0.7898: the units of m*r_o cancel

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(0, _dimensionless(x))


@_carried
def I_1(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Modified Bessel function of the first kind, order 1

    It gives the heat that flows into a thin disk heated at its rim and
    cooled by air on its faces, and so the disk's efficiency as a fin::

        m = Quantity(20, "1/m")                  # sqrt(2 h/(k t)) for the disk
        r_o = Quantity(50, "mm")                 # the rim's radius
        mr = (m*r_o).to("")                      # 1, a pure number
        eta_f = 2*I_1(mr)/(mr*I_0(mr))           # 0.89278

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(1, _dimensionless(x))


@_carried
def I_2(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Modified Bessel function of the first kind, order 2

    It's in the efficiency of a pin fin that tapers to a point::

        m = Quantity(25, "1/m")                  # sqrt(4 h/(k D)), D the diameter at the base
        L = Quantity(40, "mm")                   # the fin's length
        mL = (m*L).to("")                        # 1, a pure number
        eta_f = 2*I_2(2*mL)/(mL*I_1(2*mL))       # 0.86625

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.iv(2, _dimensionless(x))


@_carried
def K_0(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Modified Bessel function of the second kind, order 0

    It gives the temperature in a large thin plate around a hot tube that
    passes through it, with air on the plate's faces. The plate's
    temperature above the air's 50 mm from the tube's axis, as a fraction
    of what it is at the tube's wall::

        m = Quantity(20, "1/m")                  # sqrt(2 h/(k t)) for the plate
        r_1 = Quantity(10, "mm")                 # the tube's outside radius
        r = Quantity(50, "mm")
        K_0(m*r)/K_0(m*r_1)                      # 0.2402

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.kv(0, _dimensionless(x))


@_carried
def K_1(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Modified Bessel function of the second kind, order 1

    It gives the heat that flows from a hot tube into a large thin plate
    it passes through, with air on the plate's faces::

        m = Quantity(20, "1/m")                  # sqrt(2 h/(k t)) for the plate
        r_1 = Quantity(10, "mm")                 # the tube's outside radius
        k = Quantity(200, "W/m/K")               # the plate's conductivity
        t = Quantity(2, "mm")                    # its thickness
        theta_b = Quantity(60, "delta_degC")     # the tube's wall above the air
        q = (2*pi*k*t*m*r_1*theta_b*K_1(m*r_1)/K_0(m*r_1)).to("W")   # 82.182 W

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.kv(1, _dimensionless(x))


@_carried
def J_0(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Bessel function of the first kind, order 0

    It gives the temperature across a long cylinder as it cools in a
    fluid. Halfway out from the centerline, as a fraction of the
    centerline's temperature above the fluid's::

        zeta_1 = 1.2558                          # the first root for a Biot number of 1
        r = Quantity(20, "mm")
        r_o = Quantity(40, "mm")                 # the cylinder's radius
        J_0(zeta_1*r/r_o)                        # 0.9038

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.jv(0, _dimensionless(x))


@_carried
def J_1(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Bessel function of the first kind, order 1

    It gives the heat a long cylinder has lost as it cools in a fluid, as
    a fraction of all it can lose::

        zeta_1 = 1.2558                          # the first root for a Biot number of 1
        theta_o = 0.55                           # (T_o - T_inf)/(T_i - T_inf) at the centerline now
        Q_ratio = 1 - 2*theta_o*J_1(zeta_1)/zeta_1   # 0.5515

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.jv(1, _dimensionless(x))


@_carried
def Y_0(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Bessel function of the second kind, order 0

    It goes to minus infinity at 0, so it's in the temperature across the
    wall of a hollow cylinder, beside ``J_0``, and not in a solid one's.
    A shape across the wall that's 0 at the outer surface, 5 mm in from
    it::

        lam = Quantity(250, "1/m")
        r_o = Quantity(20, "mm")                 # the outer radius
        r = Quantity(15, "mm")
        J_0(lam*r)*Y_0(lam*r_o) - J_0(lam*r_o)*Y_0(lam*r)   # 0.1390

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.yv(0, _dimensionless(x))


@_carried
def Y_1(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """Bessel function of the second kind, order 1

    It's in the slope of a temperature across the wall of a hollow
    cylinder, beside ``J_1``, which the heat flux at a surface needs. The
    slope at the inner surface of a shape that's 0 at the outer one::

        lam = Quantity(250, "1/m")
        r_i = Quantity(10, "mm")                 # the inner radius
        r_o = Quantity(20, "mm")                 # the outer radius
        -lam*(J_1(lam*r_i)*Y_0(lam*r_o) - J_0(lam*r_o)*Y_1(lam*r_i))   # 31.862 1/m

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.yv(1, _dimensionless(x))


@_carried
def erf(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The error function

    It gives the temperature in a thick solid after its surface is
    suddenly held at a new temperature. Soil at 20 °C, 680 mm down, 60
    days after its surface drops to -15 °C::

        alpha = Quantity(0.138e-6, "m^2/s")      # the soil's thermal diffusivity
        t = Quantity(60, "day")
        x = Quantity(680, "mm")
        T_i = Quantity(20, "degC")
        T_s = Quantity(-15, "degC")
        T = T_s + (T_i - T_s)*erf(x/(2*sqrt(alpha*t)))   # (0.060 ± 0.028) °C

    The ± is there because ``0.138e-6`` is typed with a decimal point: it's
    taken as known to its last digit.

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.erf(_dimensionless(x))


@_carried
def erfc(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The complementary error function, 1 - erf(x)

    The temperature 20 mm inside a thick steel plate at 20 °C, 30 s after
    its surface is raised to 100 °C::

        alpha = Quantity(12, "mm^2/s")           # the steel's thermal diffusivity
        t = Quantity(30, "s")
        x = Quantity(20, "mm")
        T_i = Quantity(20, "degC")
        T_s = Quantity(100, "degC")
        T = T_i + (T_s - T_i)*erfc(x/(2*sqrt(alpha*t)))   # 56.485 °C

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.erfc(_dimensionless(x))


@_carried
def erfinv(y: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The inverse error function: the x for which erf(x) = y

    How deep soil at 20 °C has frozen 60 days after its surface drops to
    -15 °C::

        alpha = Quantity(0.138e-6, "m^2/s")      # the soil's thermal diffusivity
        t = Quantity(60, "day")
        T_i = Quantity(20, "degC")
        T_s = Quantity(-15, "degC")
        T = Quantity(0, "degC")                  # freezing
        x = (2*sqrt(alpha*t)*erfinv((T - T_s)/(T_i - T_s))).to("m")   # (0.6770 ± 0.0014) m

    :param y: the error function's value, between -1 and 1
    :returns: x, an array of them for an array
    """
    return scipy.special.erfinv(_dimensionless(y))


@_carried
def ierfc(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The integral of the complementary error function from x to
    infinity, exp(-x²)/√π - x erfc(x)

    It appears in the temperature of a semi-infinite solid with a
    constant heat flux at its surface. The rise 20 mm inside a thick
    steel plate, 60 s after a flux of 30 kW/m² is turned on::

        q_flux = Quantity(30, "kW/m^2")
        k = Quantity(50, "W/m/K")                # the steel's conductivity
        alpha = Quantity(12, "mm^2/s")           # and its thermal diffusivity
        t = Quantity(60, "s")
        x = Quantity(20, "mm")
        Delta_T = (2*q_flux*sqrt(alpha*t)/k*ierfc(x/(2*sqrt(alpha*t)))).to("delta_degC")   # 8.6329 Δ°C

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    x = _dimensionless(x)
    return np.exp(-np.square(x)) / np.sqrt(np.pi) - x * scipy.special.erfc(x)


@_carried
def Gamma(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The gamma function, Γ(x), which is (x - 1)! for a whole number x

    It's written with a capital: ``gamma`` is the ratio of specific
    heats. The mean wind speed at a site whose wind speeds follow a
    Weibull distribution::

        c = Quantity(8, "m/s")                   # the distribution's scale
        k = 2                                    # and its shape
        V_mean = c*Gamma(1 + 1/k)                # 7.0898 m/s

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.gamma(_dimensionless(x))


@_carried
def exp1(x: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The exponential integral E₁(x), the integral of exp(-t)/t from x
    to infinity

    It appears in the line-source solution for a well or a probe. The
    name is SciPy's: ``E_1`` would read as the energy of state 1. The
    rise in the ground's temperature at the wall of a borehole, 30 days
    after it starts to give off 50 W per meter of its length::

        q_line = Quantity(50, "W/m")
        k = Quantity(2, "W/m/K")                 # the ground's conductivity
        alpha = Quantity(1, "mm^2/s")            # and its thermal diffusivity
        r = Quantity(75, "mm")                   # the borehole's radius
        t = Quantity(30, "day")
        Delta_T = (q_line/(4*pi*k)*exp1(r**2/(4*alpha*t))).to("delta_degC")   # 13.812 Δ°C

    :param x: where to evaluate it: a number, or a quantity whose units
        cancel
    :returns: its value there, an array of them for an array
    """
    return scipy.special.exp1(_dimensionless(x))


#: hc/k, the second radiation constant, in μm·K (CODATA 2018)
_C_2 = 14387.768775


@_carried
def blackbody_fraction(lambda_T: Quantity | float | np.ndarray) -> Quantity | float | np.ndarray:
    """The fraction of a blackbody's emission at wavelengths shorter than
    λ, F(0→λ)

    It depends on the product λT alone, and is the value a textbook's
    table of blackbody radiation functions lists. The fraction in the
    band from λ₁ to λ₂ is
    ``blackbody_fraction(λ₂*T) - blackbody_fraction(λ₁*T)``. The part of
    the sun's emission that's visible light, from 400 nm to 700 nm, with
    the sun a blackbody at 5800 K::

        T = Quantity(5800, "K")
        F = blackbody_fraction(Quantity(700, "nm")*T) - blackbody_fraction(Quantity(400, "nm")*T)   # 0.3677

    :param lambda_T: the wavelength times the temperature: a quantity (a
        length times a temperature, in any units), or a number in μm·K
    :returns: the fraction, from 0 to 1; an array of them for an array
    """
    if hasattr(lambda_T, "magnitude") and hasattr(lambda_T, "to"):
        lambda_T = lambda_T.to("micrometer*K").magnitude
    lambda_T = np.asarray(lambda_T, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x = _C_2 / np.where(lambda_T > 0, lambda_T, np.nan)
        # x = hc/(kλT): the series in exp(-n x) where it converges fast,
        # the Bernoulli series of the rest of the integral where it's small
        n = np.arange(1, 41).reshape((-1,) + (1,) * x.ndim)
        long = 15 / np.pi**4 * np.sum(np.exp(-n * x) / n * (x**3 + 3 * x**2 / n + 6 * x / n**2 + 6 / n**3),
                                      axis=0)
        k = np.arange(0, 21).reshape((-1,) + (1,) * x.ndim)
        B = scipy.special.bernoulli(20).reshape(k.shape)
        rest = np.sum(B * x ** (k + 3) / (scipy.special.factorial(k) * (k + 3)), axis=0)
        short = 1 - 15 / np.pi**4 * rest
        F = np.where(x >= 1, long, short)
    F = np.where(lambda_T > 0, F, 0.0)
    return F.item() if F.ndim == 0 else F


__all__ = [
    "pi", "e",
    "sqrt", "exp", "log", "ln", "log10",
    "sin", "cos", "tan", "sec", "csc", "cot",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
    "I_0", "I_1", "I_2", "K_0", "K_1", "J_0", "J_1", "Y_0", "Y_1",
    "erf", "erfc", "erfinv", "ierfc", "Gamma", "exp1", "blackbody_fraction",
]
