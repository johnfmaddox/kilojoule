"""
    _compressible
    ~~~~~~~~~~~~~
    The relations of one-dimensional compressible flow of an ideal gas
    with constant specific heats, in plain numbers, for
    :mod:`kilojoule.compressible` and for the formula library's equations
    that have no closed form. Not star-exported: the names would clash
    with a notebook's own.

    Each is a function of a Mach number and the ratio of specific heats
    ``g``. Where a ratio has to be turned around to find the Mach number
    (from an area, a friction length, a heating, a shock's loss, a cone's
    angle) the root is bracketed on the branch asked for and found with
    Brent's method, so each call does a bounded amount of work.

    **A cone.** The flow behind the shock on a cone is not uniform: it
    is the same along each ray from the tip, and satisfies the
    Taylor-Maccoll equation, an ordinary differential equation in the
    ray's angle for the velocity along the ray. For a trial shock angle
    the oblique shock relations give the velocity just behind the shock,
    the equation is integrated inward with a Runge-Kutta method until the
    velocity across the rays is zero, which is the cone's surface, and
    the shock angle is varied until that surface is the cone.
"""

from __future__ import annotations

import math

import numpy as np

from typing import TYPE_CHECKING

from kilojoule._lazy import scipy

if TYPE_CHECKING:
    from ..units import Quantity

#: the largest Mach number a root is looked for at
MACH_MAX = 100.0


# ---------------------------------------------------------------- isentropic


def temperature_ratio(M: float, g: float) -> float:
    """T_0/T"""
    return 1 + (g - 1)/2*M**2


def pressure_ratio(M: float, g: float) -> float:
    """p_0/p"""
    return temperature_ratio(M, g)**(g/(g - 1))


def density_ratio(M: float, g: float) -> float:
    """rho_0/rho"""
    return temperature_ratio(M, g)**(1/(g - 1))


def area_ratio(M: float, g: float) -> float:
    """A/A*"""
    return 1/M*(2/(g + 1)*temperature_ratio(M, g))**((g + 1)/(2*(g - 1)))


def mach_from_pressure_ratio(ratio: float, g: float) -> float:
    """The Mach number at which p_0/p is `ratio`"""
    return math.sqrt(2/(g - 1)*(ratio**((g - 1)/g) - 1))


def mach_from_area(ratio: float, g: float, supersonic: bool) -> float:
    """The Mach number at which A/A* is `ratio`, on one branch"""
    if ratio < 1:
        raise ValueError(f"an area can't be smaller than the sonic throat's: A/A* = {ratio:.5g}")
    if ratio == 1:
        return 1.0
    low, high = (1.0, MACH_MAX) if supersonic else (1e-9, 1.0)
    return scipy.optimize.brentq(lambda M: area_ratio(M, g) - ratio, low, high, xtol=1e-14, rtol=1e-13)


def mass_flow_function(M: float, g: float) -> float:
    """m_dot sqrt(R T_0)/(A p_0)"""
    return math.sqrt(g)*M*temperature_ratio(M, g)**(-(g + 1)/(2*(g - 1)))


def mach_angle(M: float) -> float:
    """The Mach angle, in radians"""
    return math.asin(1/M)


# -------------------------------------------------------------- normal shock


def shock_mach(M: float, g: float) -> float:
    """The Mach number behind a normal shock"""
    return math.sqrt((M**2 + 2/(g - 1))/(2*g/(g - 1)*M**2 - 1))


def shock_pressure(M: float, g: float) -> float:
    """p_2/p_1 across a normal shock"""
    return 1 + 2*g/(g + 1)*(M**2 - 1)


def shock_density(M: float, g: float) -> float:
    """rho_2/rho_1 across a normal shock"""
    return (g + 1)*M**2/((g - 1)*M**2 + 2)


def shock_temperature(M: float, g: float) -> float:
    """T_2/T_1 across a normal shock"""
    return shock_pressure(M, g)/shock_density(M, g)


def shock_stagnation_pressure(M: float, g: float) -> float:
    """p_02/p_01 across a normal shock"""
    return ((g + 1)*M**2/2/(1 + (g - 1)*M**2/2))**(g/(g - 1))*shock_pressure(M, g)**(-1/(g - 1))


def mach_from_shock_loss(ratio: float, g: float) -> float:
    """The Mach number ahead of the normal shock across which p_02/p_01
    is `ratio`"""
    if not 0 < ratio <= 1:
        raise ValueError(f"a shock lowers the stagnation pressure: p_02/p_01 = {ratio:.5g}")
    if ratio == 1:
        return 1.0
    return scipy.optimize.brentq(lambda M: shock_stagnation_pressure(M, g) - ratio, 1.0, MACH_MAX, xtol=1e-14, rtol=1e-13)


def pitot_ratio(M: float, g: float) -> float:
    """p_02/p_1: the stagnation pressure a Pitot tube reads behind its own
    shock, over the static pressure of the supersonic stream"""
    return shock_stagnation_pressure(M, g)*pressure_ratio(M, g)


# ------------------------------------------------------------- oblique shock


def deflection(M: float, beta: float, g: float) -> float:
    """The flow's deflection through an oblique shock at the angle `beta`
    to it, in radians"""
    return math.atan(2/math.tan(beta)*(M**2*math.sin(beta)**2 - 1)/(M**2*(g + math.cos(2*beta)) + 2))


def strongest_turn_angle(M: float, g: float) -> float:
    """The shock angle at which the deflection is largest, in radians"""
    inside = (g + 1)*(1 + (g - 1)/2*M**2 + (g + 1)/16*M**4)
    return math.asin(math.sqrt(((g + 1)/4*M**2 - 1 + math.sqrt(inside))/(g*M**2)))


def max_deflection(M: float, g: float) -> float:
    """The largest deflection an attached oblique shock can give, in radians"""
    return deflection(M, strongest_turn_angle(M, g), g)


def shock_angle(M: float, theta: float, g: float, strong: bool = False) -> float:
    """The angle of the oblique shock that turns a flow by `theta`, in
    radians: the weak one, or the strong one. The solution of the cubic
    in tan(beta), in trigonometric form.

    :raises ValueError: if no attached shock turns the flow that much
    """
    if theta == 0:
        return math.pi/2 if strong else math.asin(1/M)
    if theta < 0:
        raise ValueError("a shock turns the flow into itself: the deflection is positive")
    limit = max_deflection(M, g)
    if theta > limit*(1 + 1e-12):
        raise ValueError(f"no attached shock turns a Mach {M:.5g} flow by {math.degrees(theta):.5g} degrees: the most "
                         f"is {math.degrees(limit):.5g} degrees, and beyond it the shock stands off the body")
    tangent = math.tan(theta)
    a, b = 1 + (g - 1)/2*M**2, 1 + (g + 1)/2*M**2
    size = math.sqrt(max((M**2 - 1)**2 - 3*a*b*tangent**2, 0.0))
    if size == 0:
        return strongest_turn_angle(M, g)
    cosine = ((M**2 - 1)**3 - 9*a*(a + (g + 1)/4*M**4)*tangent**2)/size**3
    angle = math.acos(max(-1.0, min(1.0, cosine)))
    return math.atan((M**2 - 1 + 2*size*math.cos((4*math.pi*(0 if strong else 1) + angle)/3))/(3*a*tangent))


def oblique_mach(M: float, beta: float, theta: float, g: float) -> float:
    """The Mach number behind an oblique shock"""
    return shock_mach(M*math.sin(beta), g)/math.sin(beta - theta)


# ------------------------------------------------------------ Prandtl-Meyer


def prandtl_meyer(M: float, g: float) -> float:
    """The Prandtl-Meyer angle, in radians"""
    k = math.sqrt((g + 1)/(g - 1))
    return k*math.atan(math.sqrt(M**2 - 1)/k) - math.atan(math.sqrt(M**2 - 1))


def prandtl_meyer_limit(g: float) -> float:
    """The Prandtl-Meyer angle of an expansion into a vacuum, in radians"""
    return math.pi/2*(math.sqrt((g + 1)/(g - 1)) - 1)


def mach_from_prandtl_meyer(nu: float, g: float) -> float:
    """The Mach number whose Prandtl-Meyer angle is `nu` (radians)

    :raises ValueError: for an angle beyond the expansion into a vacuum
    """
    if nu < 0:
        raise ValueError("a Prandtl-Meyer angle is positive")
    if nu == 0:
        return 1.0
    if nu >= prandtl_meyer_limit(g):
        raise ValueError(f"the flow can't turn that far: an expansion into a vacuum turns it "
                         f"{math.degrees(prandtl_meyer_limit(g)):.5g} degrees from Mach 1")
    high = 2.0
    while prandtl_meyer(high, g) < nu:
        high *= 2
    return scipy.optimize.brentq(lambda M: prandtl_meyer(M, g) - nu, 1.0, high, xtol=1e-14, rtol=1e-13)


# --------------------------------------------------------------------- Fanno


def fanno_length(M: float, g: float) -> float:
    """f L*/D: the friction length from Mach `M` to Mach 1"""
    return (1 - M**2)/(g*M**2) + (g + 1)/(2*g)*math.log((g + 1)*M**2/(2 + (g - 1)*M**2))


def fanno_length_limit(g: float) -> float:
    """f L*/D of a flow of endless Mach number: the longest duct a
    supersonic flow can enter without a shock"""
    return -1/g + (g + 1)/(2*g)*math.log((g + 1)/(g - 1))


def fanno_ratios(M: float, g: float) -> dict[str, float]:
    """A Fanno flow's values over their values at Mach 1: p, T, rho, V and p_0"""
    T = (g + 1)/(2 + (g - 1)*M**2)
    return {"p": math.sqrt(T)/M, "T": T, "rho": 1/(M*math.sqrt(T)), "V": M*math.sqrt(T),
            "p_0": 1/M*(1/T)**((g + 1)/(2*(g - 1)))}


def mach_from_fanno_length(length: float, g: float, supersonic: bool) -> float:
    """The Mach number from which the friction length to Mach 1 is `length`"""
    if length < 0:
        raise ValueError("a friction length is positive")
    if length == 0:
        return 1.0
    if supersonic:
        if length >= fanno_length_limit(g):
            raise ValueError("no supersonic flow has that friction length left before it chokes")
        return scipy.optimize.brentq(lambda M: fanno_length(M, g) - length, 1.0, 1e6, xtol=1e-14, rtol=1e-13)
    low = 1e-3
    while fanno_length(low, g) < length:
        low /= 10
    return scipy.optimize.brentq(lambda M: fanno_length(M, g) - length, low, 1.0, xtol=1e-16, rtol=1e-13)


# ------------------------------------------------------------------ Rayleigh


def rayleigh_ratios(M: float, g: float) -> dict[str, float]:
    """A Rayleigh flow's values over their values at Mach 1: p, T, rho, V,
    T_0 and p_0"""
    p = (1 + g)/(1 + g*M**2)
    return {"p": p, "T": (M*p)**2, "rho": 1/(M**2*p), "V": M**2*p,
            "T_0": (g + 1)*M**2*(2 + (g - 1)*M**2)/(1 + g*M**2)**2,
            "p_0": p*((2 + (g - 1)*M**2)/(g + 1))**(g/(g - 1))}


def rayleigh_stagnation_limit(g: float) -> float:
    """T_0/T_0* of a flow of endless Mach number: the least a supersonic
    flow's can be"""
    return (g + 1)*(g - 1)/g**2


def mach_from_rayleigh(ratio: float, g: float, supersonic: bool) -> float:
    """The Mach number at which T_0/T_0* is `ratio`, on one branch"""
    if not 0 < ratio <= 1:
        raise ValueError(f"T_0/T_0* is between 0 and 1: {ratio:.5g}")
    if ratio == 1:
        return 1.0

    def off(M):
        return rayleigh_ratios(M, g)["T_0"] - ratio

    if supersonic:
        if ratio <= rayleigh_stagnation_limit(g):
            raise ValueError("no supersonic flow has a stagnation temperature that far below the sonic one")
        return scipy.optimize.brentq(off, 1.0, 1e6, xtol=1e-14, rtol=1e-13)
    return scipy.optimize.brentq(off, 1e-12, 1.0, xtol=1e-16, rtol=1e-13)


# ---------------------------------------------------------------------- cone


def _cone_from_shock(M, beta, g):
    """The half-angle of the cone that the conical shock at the angle
    `beta` belongs to, and the Mach number on its surface: the
    Taylor-Maccoll equation integrated from the shock to where the
    velocity across the rays is zero"""
    theta = deflection(M, beta, g)
    M_2 = oblique_mach(M, beta, theta, g)
    speed = 1/math.sqrt(1 + 2/((g - 1)*M_2**2))                # over the largest speed the gas can reach
    along, across = speed*math.cos(beta - theta), -speed*math.sin(beta - theta)

    def slopes(angle, v):
        v_r, v_t = v
        half = (g - 1)/2*(1 - v_r**2 - v_t**2)
        return [v_t, (v_t**2*v_r - half*(2*v_r + v_t/math.tan(angle)))/(half - v_t**2)]

    def surface(angle, v):
        return v[1]

    surface.terminal, surface.direction = True, 1
    solution = scipy.integrate.solve_ivp(slopes, (beta, 1e-6), [along, across], events=surface, rtol=1e-10, atol=1e-12)
    if not solution.t_events[0].size:
        return 0.0, M_2
    v_r = float(solution.y_events[0][0][0])
    return float(solution.t_events[0][0]), math.sqrt(2/((g - 1)*(1/v_r**2 - 1)))


def cone_max_angle(M: float, g: float) -> tuple[float, float]:
    """The largest half-angle of a cone with an attached shock, and the
    shock angle that goes with it, both in radians"""
    found = scipy.optimize.minimize_scalar(lambda beta: -_cone_from_shock(M, beta, g)[0],
                                           bounds=(math.asin(1/M) + 1e-6, math.pi/2 - 1e-6), method="bounded",
                                           options={"xatol": 1e-10})
    return -found.fun, float(found.x)


def cone_shock(M: float, cone: float, g: float) -> tuple[float, float]:
    """The shock on a cone of half-angle `cone` (radians) at no angle of
    attack: ``(shock angle, Mach number on the surface)``, the weak
    solution

    :raises ValueError: if the cone is too blunt for an attached shock
    """
    if cone <= 0:
        raise ValueError("a cone's half-angle is positive")
    largest, at = cone_max_angle(M, g)
    if cone > largest:
        raise ValueError(f"no attached shock stands on a cone of {math.degrees(cone):.5g} degrees at Mach {M:.5g}: "
                         f"the most is {math.degrees(largest):.5g} degrees")
    beta = scipy.optimize.brentq(lambda angle: _cone_from_shock(M, angle, g)[0] - cone, math.asin(1/M) + 1e-9, at,
                                 xtol=1e-12, rtol=1e-12)
    return beta, _cone_from_shock(M, beta, g)[1]


# ------------------------------------------------------- the formula grammar


def _plain(x):
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


def _over_arrays(function, *arguments):
    values = np.broadcast_arrays(*(_plain(argument) for argument in arguments))

    def one(*numbers):
        try:
            return function(*map(float, numbers))
        except (ValueError, ZeroDivisionError, OverflowError):
            return float("nan")

    out = np.vectorize(one, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


def cone_shock_angle(Ma: Quantity | float | np.ndarray, theta_c: Quantity | float | np.ndarray, gamma: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Angle of the shock on a cone at no angle of attack, in radians,
    from the Mach number, the cone's half-angle in radians and the ratio
    of specific heats; ``nan`` where no attached shock exists"""
    return _over_arrays(lambda M, cone, g: cone_shock(M, cone, g)[0] if M > 1 else float("nan"), Ma, theta_c, gamma)


def cone_surface_mach(Ma: Quantity | float | np.ndarray, theta_c: Quantity | float | np.ndarray, gamma: Quantity | float | np.ndarray) -> float | np.ndarray:
    """Mach number on the surface of a cone at no angle of attack;
    ``nan`` where no attached shock exists"""
    return _over_arrays(lambda M, cone, g: cone_shock(M, cone, g)[1] if M > 1 else float("nan"), Ma, theta_c, gamma)


#: the functions, by the names the formula grammar knows them by
FUNCTIONS = {"cone_shock_angle": cone_shock_angle, "cone_surface_mach": cone_surface_mach}

#: the code a copied formula imports them from
CODE = "from kilojoule.formulas._compressible import cone_shock_angle, cone_surface_mach\n"
