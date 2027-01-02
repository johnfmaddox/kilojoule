"""
    _transient
    ~~~~~~~~~~
    The exact series solutions of one-dimensional transient conduction
    in a plane wall, a long cylinder and a sphere, initially at a uniform
    temperature and suddenly exposed to a fluid (Schneider 1955; Carslaw
    and Jaeger 1959; Bergman et al., Eqs. 5.42, 5.50, 5.51), for the
    formula library's equations to call. Not star-exported: the names
    would clash with a notebook's own (``plane_wall_theta``).

    Each function takes the Biot number (``inf`` for a surface held at
    the fluid's temperature), the Fourier number and, for a temperature,
    the position as a fraction of the half-thickness or radius, and sums
    as many terms as the Fourier number needs: until the next term is
    below about 1e-17 of the first, up to :data:`MAX_TERMS`. Arrays give
    arrays.
"""

from __future__ import annotations

import functools

import numpy as np

from kilojoule._lazy import scipy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..units import Quantity

#: the most terms a sum takes; Fo below about 1e-6 needs more for the
#: sum to converge at the surface, where the semi-infinite solid's
#: solution is as good
MAX_TERMS = 5000

#: a Biot number this large is taken as infinite
_INFINITE_BI = 1e12


def _plain(x):
    """`x` as a float array: a quantity's magnitude once dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


def _terms(Fo):
    """How many terms a sum at Fourier number `Fo` needs: until
    exp(-zeta_n**2 Fo) falls below 1e-17 (zeta_n about n pi)"""
    if Fo <= 0:
        return MAX_TERMS
    return int(min(MAX_TERMS, max(10, np.ceil(np.sqrt(40 / Fo) / np.pi) + 3)))


@functools.lru_cache(maxsize=512)
def eigenvalues(shape: str, Bi: float, count: int) -> np.ndarray:
    """The first `count` positive roots zeta_n of the eigenvalue equation
    of `shape` (``"wall"``, ``"cylinder"`` or ``"sphere"``) for Biot
    number `Bi`, as an array:

    - plane wall: zeta tan(zeta) = Bi (Eq. 5.42c)
    - cylinder: zeta J_1(zeta)/J_0(zeta) = Bi (Eq. 5.50c)
    - sphere: 1 - zeta cot(zeta) = Bi (Eq. 5.51c)

    Each root has a bracket of its own, so all are found at once by
    bisection."""
    n = np.arange(1, count + 1, dtype=float)
    if Bi >= _INFINITE_BI:
        if shape == "wall":
            return (n - 0.5) * np.pi
        if shape == "cylinder":
            return scipy.special.jn_zeros(0, count)
        return n * np.pi
    if shape == "wall":
        lower, upper = (n - 1) * np.pi, (n - 0.5) * np.pi

        def f(z):
            return z * np.sin(z) - Bi * np.cos(z)
    elif shape == "cylinder":
        zeros_1 = np.concatenate(([0.0], scipy.special.jn_zeros(1, count - 1))) if count > 1 else np.zeros(1)
        lower, upper = zeros_1, scipy.special.jn_zeros(0, count)

        def f(z):
            return z * scipy.special.j1(z) - Bi * scipy.special.j0(z)
    elif shape == "sphere":
        lower, upper = (n - 1) * np.pi, n * np.pi
        # the first bracket starts just above 0, where the root, about
        # sqrt(3 Bi) for a small Bi, is still to the right
        lower[0] = min(1e-3, np.sqrt(3 * Bi) / 10)

        def f(z):
            return (1 - Bi) * np.sin(z) - z * np.cos(z)
    else:
        raise ValueError(f"no eigenvalues for {shape!r}: 'wall', 'cylinder' or 'sphere'")
    f_lower = f(lower)
    for _ in range(64):
        middle = (lower + upper) / 2
        f_middle = f(middle)
        left = np.sign(f_middle) == np.sign(f_lower)
        lower = np.where(left, middle, lower)
        f_lower = np.where(left, f_middle, f_lower)
        upper = np.where(left, upper, middle)
    return (lower + upper) / 2


def coefficients(shape: str, zeta: np.ndarray) -> np.ndarray:
    """C_n of each eigenvalue in `zeta` (Eqs. 5.42b, 5.50b, 5.51b)"""
    if shape == "wall":
        return 4 * np.sin(zeta) / (2 * zeta + np.sin(2 * zeta))
    if shape == "cylinder":
        J_0, J_1 = scipy.special.j0(zeta), scipy.special.j1(zeta)
        return 2 / zeta * J_1 / (J_0**2 + J_1**2)
    return 4 * (np.sin(zeta) - zeta * np.cos(zeta)) / (2 * zeta - np.sin(2 * zeta))


def _profile(shape, z):
    """The spatial factor of each term: cos(zeta x*), J_0(zeta r*) or
    sin(zeta r*)/(zeta r*), with `z` = zeta times the position"""
    if shape == "wall":
        return np.cos(z)
    if shape == "cylinder":
        return scipy.special.j0(z)
    return np.sinc(z / np.pi)  # sin(z)/z, 1 at z = 0


def _energy(shape, zeta):
    """Each term's factor in Q/Q_o: the profile averaged over the volume"""
    if shape == "wall":
        return np.sin(zeta) / zeta
    if shape == "cylinder":
        return 2 * scipy.special.j1(zeta) / zeta
    return 3 * (np.sin(zeta) - zeta * np.cos(zeta)) / zeta**3


def _theta_one(shape, Bi, Fo, position):
    if Bi <= 0 or Fo <= 0:
        # no exchange with the fluid yet, or ever; the surface itself
        # jumps to the fluid's temperature at once when Bi is infinite
        return 0.0 if (Bi >= _INFINITE_BI and Fo <= 0 and abs(position) >= 1) else 1.0
    zeta = eigenvalues(shape, float(Bi), _terms(Fo))
    return float(np.sum(coefficients(shape, zeta) * np.exp(-zeta**2 * Fo) * _profile(shape, zeta * position)))


def _Q_one(shape, Bi, Fo):
    if Bi <= 0 or Fo <= 0:
        return 0.0
    zeta = eigenvalues(shape, float(Bi), _terms(Fo))
    return float(1 - np.sum(coefficients(shape, zeta) * _energy(shape, zeta) * np.exp(-zeta**2 * Fo)))


def erfcx(x: Quantity) -> float | np.ndarray:
    """The scaled complementary error function, exp(x**2) erfc(x), which
    stays finite where exp(x**2) alone overflows (x above about 26)"""
    x = _plain(x)
    out = scipy.special.erfcx(x)
    return out.item() if np.ndim(out) == 0 else out


def _broadcast(function, *args):
    values = np.broadcast_arrays(*[_plain(a) for a in args])
    out = np.vectorize(function, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


def plane_wall_theta(Bi: Quantity | float, Fo: Quantity | float,
                     x_star: Quantity | float | np.ndarray) -> float | np.ndarray:
    """(T - T_inf)/(T_i - T_inf) in a plane wall of thickness 2L, by the
    exact series (Eq. 5.42a): Bi = h L/k, Fo = alpha t/L**2, x_star = x/L
    measured from the midplane"""
    return _broadcast(lambda b, f, x: _theta_one("wall", b, f, x), Bi, Fo, x_star)


def cylinder_theta(Bi: Quantity | float, Fo: Quantity | float, r_star: Quantity | np.ndarray) -> float | np.ndarray:
    """(T - T_inf)/(T_i - T_inf) in a long cylinder, by the exact series
    (Eq. 5.50a): Bi = h r_o/k, Fo = alpha t/r_o**2, r_star = r/r_o"""
    return _broadcast(lambda b, f, r: _theta_one("cylinder", b, f, r), Bi, Fo, r_star)


def sphere_theta(Bi: Quantity | float, Fo: Quantity | float, r_star: Quantity | float) -> float:
    """(T - T_inf)/(T_i - T_inf) in a sphere, by the exact series (Eq.
    5.51a): Bi = h r_o/k, Fo = alpha t/r_o**2, r_star = r/r_o"""
    return _broadcast(lambda b, f, r: _theta_one("sphere", b, f, r), Bi, Fo, r_star)


def plane_wall_Q_ratio(Bi: Quantity | float, Fo: Quantity | float) -> float:
    """Q/Q_o of a plane wall by the exact series: the fraction of the
    energy it can exchange, rho c V (T_i - T_inf), exchanged by Fo"""
    return _broadcast(lambda b, f: _Q_one("wall", b, f), Bi, Fo)


def cylinder_Q_ratio(Bi: Quantity | float, Fo: Quantity | float) -> float:
    """Q/Q_o of a long cylinder by the exact series"""
    return _broadcast(lambda b, f: _Q_one("cylinder", b, f), Bi, Fo)


def sphere_Q_ratio(Bi: Quantity | float, Fo: Quantity | float) -> float:
    """Q/Q_o of a sphere by the exact series"""
    return _broadcast(lambda b, f: _Q_one("sphere", b, f), Bi, Fo)


#: code that copied formulas import their series from: the functions
#: above, standalone (numpy and scipy only)
CODE = '''import numpy as _np
from scipy import special as _special


def _eigenvalues(shape, Bi, count):
    n = _np.arange(1, count + 1, dtype=float)
    if Bi >= 1e12:
        return {"wall": (n - 0.5)*_np.pi, "cylinder": _special.jn_zeros(0, count), "sphere": n*_np.pi}[shape]
    if shape == "wall":
        lower, upper = (n - 1)*_np.pi, (n - 0.5)*_np.pi
        f = lambda z: z*_np.sin(z) - Bi*_np.cos(z)
    elif shape == "cylinder":
        lower = _np.concatenate(([0.0], _special.jn_zeros(1, count - 1))) if count > 1 else _np.zeros(1)
        upper = _special.jn_zeros(0, count)
        f = lambda z: z*_special.j1(z) - Bi*_special.j0(z)
    else:
        lower, upper = (n - 1)*_np.pi, n*_np.pi
        lower[0] = min(1e-3, _np.sqrt(3*Bi)/10)
        f = lambda z: (1 - Bi)*_np.sin(z) - z*_np.cos(z)
    f_lower = f(lower)
    for _ in range(64):
        middle = (lower + upper)/2
        f_middle = f(middle)
        left = _np.sign(f_middle) == _np.sign(f_lower)
        lower, f_lower, upper = _np.where(left, middle, lower), _np.where(left, f_middle, f_lower), _np.where(left, upper, middle)
    return (lower + upper)/2


def _series(shape, Bi, Fo, position=None):
    """theta* at position (x/L or r/r_o) or, with no position, Q/Q_o"""
    if Bi <= 0 or Fo <= 0:
        return 1.0 if position is not None else 0.0
    z = _eigenvalues(shape, Bi, int(min(5000, max(10, _np.ceil(_np.sqrt(40/Fo)/_np.pi) + 3))))
    if shape == "wall":
        C = 4*_np.sin(z)/(2*z + _np.sin(2*z))
        profile, energy = (_np.cos(z*position) if position is not None else None), _np.sin(z)/z
    elif shape == "cylinder":
        C = 2/z*_special.j1(z)/(_special.j0(z)**2 + _special.j1(z)**2)
        profile, energy = (_special.j0(z*position) if position is not None else None), 2*_special.j1(z)/z
    else:
        C = 4*(_np.sin(z) - z*_np.cos(z))/(2*z - _np.sin(2*z))
        profile = _np.sinc(z*position/_np.pi) if position is not None else None
        energy = 3*(_np.sin(z) - z*_np.cos(z))/z**3
    decay = _np.exp(-z**2*Fo)
    return _np.sum(C*decay*profile) if position is not None else 1 - _np.sum(C*energy*decay)


plane_wall_theta = _np.vectorize(lambda Bi, Fo, x_star: _series("wall", Bi, Fo, x_star))
cylinder_theta = _np.vectorize(lambda Bi, Fo, r_star: _series("cylinder", Bi, Fo, r_star))
sphere_theta = _np.vectorize(lambda Bi, Fo, r_star: _series("sphere", Bi, Fo, r_star))
plane_wall_Q_ratio = _np.vectorize(lambda Bi, Fo: _series("wall", Bi, Fo))
cylinder_Q_ratio = _np.vectorize(lambda Bi, Fo: _series("cylinder", Bi, Fo))
sphere_Q_ratio = _np.vectorize(lambda Bi, Fo: _series("sphere", Bi, Fo))

'''

#: the functions, by the name the formula grammar knows them by
FUNCTIONS = {
    "plane_wall_theta": plane_wall_theta, "cylinder_theta": cylinder_theta, "sphere_theta": sphere_theta,
    "plane_wall_Q_ratio": plane_wall_Q_ratio, "cylinder_Q_ratio": cylinder_Q_ratio,
    "sphere_Q_ratio": sphere_Q_ratio,
}
