"""
    _spreading
    ~~~~~~~~~~
    The series of thermal spreading resistance, from a heat source smaller
    than the plate it's on, and the complete elliptic integrals of the
    exact shape factors, for the formula library's equations to call. Not
    star-exported: the names would clash with a notebook's own.

    A rectangular source on a rectangular plate is Muzychka, Culham and
    Yovanovich (2003), Eqs. 20-34; a circular one on a disk is Muzychka,
    Yovanovich and Culham (2004), Eqs. 16-19 and 43. Each plate has
    adiabatic edges, a uniform flux over the source, a convection
    coefficient on the far side, and one or two layers in perfect contact.
    The papers write the effect of the layers and of the convection with
    exponentials that overflow; :func:`_layers` is the same with
    hyperbolic tangents.
"""

from __future__ import annotations

import functools

import numpy as np

from kilojoule._lazy import scipy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..units import Quantity

#: the most terms a sum takes in each direction
MAX_TERMS = 2000


def _plain(x):
    """`x` as a float array: a quantity's magnitude once dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


def _broadcast(function, *args):
    values = np.broadcast_arrays(*[_plain(a) for a in args])
    out = np.vectorize(function, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


def ellipk(m: Quantity) -> float:
    """The complete elliptic integral of the first kind K(m), of the
    parameter m = k**2, not the modulus k"""
    out = scipy.special.ellipk(_plain(m))
    return out.item() if np.ndim(out) == 0 else out


def ellipe(m: Quantity) -> float:
    """The complete elliptic integral of the second kind E(m), of the
    parameter m = k**2, not the modulus k"""
    out = scipy.special.ellipe(_plain(m))
    return out.item() if np.ndim(out) == 0 else out


def _layers(z, Bi, tau, kappa, tau_2):
    """The factor each term gets from the layers and the convection (the
    papers' phi): 1 for an infinitely thick plate. `z` is the eigenvalue
    and Bi = h L/k_1, tau = t_1/L, kappa = k_2/k_1, tau_2 = t_2/L, all with
    the length L the eigenvalue is made dimensionless with"""
    tanh_2 = np.tanh(z * tau_2)
    lower = (z * kappa / Bi + tanh_2) / (z * kappa / Bi * tanh_2 + 1)
    tanh_1 = np.tanh(z * tau)
    return (lower + kappa * tanh_1) / (lower * tanh_1 + kappa)


def _count(share):
    """How many terms a source covering `share` of the plate's side needs"""
    return int(min(MAX_TERMS, max(100, np.ceil(100 / share))))


def _rectangle(c, d, b, x_c, y_c, Bi, tau, kappa, tau_2, x, y):
    """k_1 a (T - T_1D)/Q: averaged over the source with no `x` and `y`, or
    at that point of its surface. Every length is over the plate's side a"""
    m = np.pi * np.arange(1, _count(c) + 1)
    n = np.pi / b * np.arange(1, _count(d / b) + 1)
    source_x = np.cos(m * x_c) * np.sinc(m * c / 2 / np.pi)
    source_y = np.cos(n * y_c) * np.sinc(n * d / 2 / np.pi)
    seen_x = source_x if x is None else np.cos(m * x)
    seen_y = source_y if y is None else np.cos(n * y)
    beta = np.hypot(m[:, None], n)
    total = 2 * np.sum(source_x * seen_x * _layers(m, Bi, tau, kappa, tau_2) / m)
    total += 2 * np.sum(source_y * seen_y * _layers(n, Bi, tau, kappa, tau_2) / n)
    total += 4 * (source_x * seen_x) @ (_layers(beta, Bi, tau, kappa, tau_2) / beta) @ (source_y * seen_y)
    return float(total / b)


def rectangle_spreading(c: Quantity | float, d: Quantity | float, b: Quantity | float, x_c: Quantity | float,
                        y_c: Quantity | float, Bi: Quantity | float, tau: Quantity | float, kappa: Quantity | float,
                        tau_2: Quantity | float) -> float:
    """Dimensionless spreading resistance k_1 a R_s of a c by d source
    centered at (x_c, y_c) on an a by b plate, from the source's average
    temperature. The lengths are over a: c/a, d/a, b/a, x_c/a, y_c/a;
    Bi = h a/k_1, tau = t_1/a; and of the second layer kappa = k_2/k_1 and
    tau_2 = t_2/a (1 and 0 without one)"""
    return _broadcast(lambda *v: _rectangle(*v, None, None), c, d, b, x_c, y_c, Bi, tau, kappa, tau_2)


def rectangle_spreading_at(c: Quantity | float, d: Quantity | float, b: Quantity | float, x_c: Quantity | float,
                           y_c: Quantity | float, Bi: Quantity | float, tau: Quantity | float, kappa: Quantity | float,
                           tau_2: Quantity | float, x: Quantity | float | np.ndarray,
                           y: Quantity | float | np.ndarray) -> float | np.ndarray:
    """The same at the point (x, y) of the surface, over a from the same
    corner, on the source or off it: k_1 a (T - T_inf - Q R_1D)/Q"""
    return _broadcast(_rectangle, c, d, b, x_c, y_c, Bi, tau, kappa, tau_2, x, y)


@functools.lru_cache(maxsize=8)
def _j1_zeros(count):
    """The first `count` positive zeros of J_1, by Newton's method from
    McMahon's expansion"""
    z = np.pi * (np.arange(1, count + 1) + 0.25)
    z = z - 3 / (8 * z)
    for _ in range(4):
        J_1 = scipy.special.j1(z)
        z = z - J_1 / (scipy.special.j0(z) - J_1 / z)
    return z


def _disk(eps, Bi, tau, kappa, tau_2):
    z = _j1_zeros(_count(eps))
    terms = scipy.special.j1(z * eps)**2 / (z**3 * scipy.special.j0(z)**2)
    return float(16 / (np.pi * eps) * np.sum(terms * _layers(z, Bi, tau, kappa, tau_2)))


def disk_spreading(eps: Quantity | float, Bi: Quantity | float, tau: Quantity | float, kappa: Quantity | float,
                   tau_2: Quantity | float) -> float | np.ndarray:
    """Dimensionless spreading resistance 4 k_1 r_s R_s of a circular
    source of radius r_s centered on a disk of radius r_o, from the
    source's average temperature: eps = r_s/r_o, Bi = h r_o/k_1,
    tau = t_1/r_o; and of the second layer kappa = k_2/k_1 and
    tau_2 = t_2/r_o (1 and 0 without one)"""
    return _broadcast(_disk, eps, Bi, tau, kappa, tau_2)


#: code that copied formulas import their series from: the functions
#: above, standalone (numpy and scipy only)
CODE = '''import numpy as _np
from scipy import special as _special


def _layers(z, Bi, tau, kappa, tau_2):
    tanh_2 = _np.tanh(z*tau_2)
    lower = (z*kappa/Bi + tanh_2)/(z*kappa/Bi*tanh_2 + 1)
    tanh_1 = _np.tanh(z*tau)
    return (lower + kappa*tanh_1)/(lower*tanh_1 + kappa)


def _count(share):
    return int(min(2000, max(100, _np.ceil(100/share))))


def _rectangle(c, d, b, x_c, y_c, Bi, tau, kappa, tau_2, x=None, y=None):
    """k_1*a*(T - T_1D)/Q, averaged over the source or at (x, y); every length is over a"""
    m = _np.pi*_np.arange(1, _count(c) + 1)
    n = _np.pi/b*_np.arange(1, _count(d/b) + 1)
    source_x = _np.cos(m*x_c)*_np.sinc(m*c/2/_np.pi)
    source_y = _np.cos(n*y_c)*_np.sinc(n*d/2/_np.pi)
    seen_x = source_x if x is None else _np.cos(m*x)
    seen_y = source_y if y is None else _np.cos(n*y)
    beta = _np.hypot(m[:, None], n)
    total = 2*_np.sum(source_x*seen_x*_layers(m, Bi, tau, kappa, tau_2)/m)
    total += 2*_np.sum(source_y*seen_y*_layers(n, Bi, tau, kappa, tau_2)/n)
    total += 4*(source_x*seen_x) @ (_layers(beta, Bi, tau, kappa, tau_2)/beta) @ (source_y*seen_y)
    return float(total/b)


def _disk(eps, Bi, tau, kappa, tau_2):
    """4*k_1*r_s*R_s of a source of radius r_s = eps*r_o on a disk of radius r_o"""
    z = _np.pi*(_np.arange(1, _count(eps) + 1) + 0.25)
    z = z - 3/(8*z)
    for _ in range(4):  # Newton's method for the zeros of J_1
        z = z - _special.j1(z)/(_special.j0(z) - _special.j1(z)/z)
    terms = _special.j1(z*eps)**2/(z**3*_special.j0(z)**2)
    return float(16/(_np.pi*eps)*_np.sum(terms*_layers(z, Bi, tau, kappa, tau_2)))


rectangle_spreading = _np.vectorize(lambda *v: _rectangle(*v))
rectangle_spreading_at = _np.vectorize(lambda *v: _rectangle(*v))
disk_spreading = _np.vectorize(lambda *v: _disk(*v))

'''

#: the series, by the name the formula grammar knows them by
FUNCTIONS = {
    "rectangle_spreading": rectangle_spreading, "rectangle_spreading_at": rectangle_spreading_at,
    "disk_spreading": disk_spreading,
}
