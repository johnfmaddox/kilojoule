"""
    _view_factors
    ~~~~~~~~~~~~~
    View factors that take a sum or an integral: rectangles of any size
    and offset in parallel or perpendicular planes, two spheres, and a
    plane and the rows of tubes in front of it, for the formula library's
    equations to call, and two flat polygons anywhere in space, for
    :func:`kilojoule.radiation.view_factor`. Not star-exported: the names
    would clash with a notebook's own.

    The rectangles are the closed forms of Gross, Spindler and Hahne
    (1981) as Ehlert and Smith (1993) wrote them: sixteen terms, one for
    each choice of a corner's coordinates. The polygons are Sparrow's
    (1963) contour integral, ``A_i F_ij = (1/2 pi) ∮∮ ln r dr_i·dr_j``,
    with the inner integral along each straight edge in closed form, as
    Mitalas and Stephenson (1966) took it, and the outer one by adaptive
    quadrature.

    A sphere's view factor to another is the mean over its surface of a
    small surface's closed-form view factor to a sphere. The rows of tubes
    are taken one direction at a time: seen along a direction, each tube
    hides a strip of the plane D/cos(phi) wide, and what gets past the rows
    is what no strip covers.
"""

from __future__ import annotations

import numpy as np

from kilojoule._lazy import scipy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..units import Quantity


def _plain(x):
    """`x` as a float array: a quantity's magnitude once dimensionless"""
    if hasattr(x, "magnitude") and hasattr(x, "to"):
        x = x.to("").magnitude
    return np.asarray(x, dtype=float)


def _broadcast(function, *args):
    values = np.broadcast_arrays(*[_plain(a) for a in args])
    out = np.vectorize(function, otypes=[float])(*values)
    return out.item() if out.ndim == 0 else out


# ------------------------------------------------------------- rectangles

def _parallel_term(x, y, eta, xi, z):
    a, b = x - xi, y - eta
    p, q = np.hypot(a, z), np.hypot(b, z)
    return (b*p*np.arctan2(b, p) + a*q*np.arctan2(a, q) - z*z/2*np.log(a*a + b*b + z*z))/(2*np.pi)


def _perpendicular_term(x, y, eta, xi):
    s2, d = x*x + xi*xi, y - eta
    xlogy = scipy.special.xlogy
    logs = xlogy(s2 - d*d, s2 + d*d) - xlogy(s2, s2) + xlogy(d*d, d*d)
    return (d*np.sqrt(s2)*np.arctan2(d, np.sqrt(s2)) - logs/4)/(2*np.pi)


def _corners(term, x, y, eta, xi, *z):
    total = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                for m in (0, 1):
                    total += (-1)**(i + j + k + m)*term(x[i], y[j], eta[k], xi[m], *z)
    return total/((x[1] - x[0])*(y[1] - y[0]))


def _parallel(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2, z):
    if z <= 0 or x_2 <= x_1 or y_2 <= y_1 or xi_2 <= xi_1 or eta_2 <= eta_1:
        return float("nan")
    return float(_corners(_parallel_term, (x_1, x_2), (y_1, y_2), (eta_1, eta_2), (xi_1, xi_2), z))


def _perpendicular(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2):
    if x_1 < 0 or xi_1 < 0 or x_2 <= x_1 or y_2 <= y_1 or xi_2 <= xi_1 or eta_2 <= eta_1:
        return float("nan")
    return float(_corners(_perpendicular_term, (x_1, x_2), (y_1, y_2), (eta_1, eta_2), (xi_1, xi_2)))


def _to_sphere(H, c):
    """View factor of a small surface to a sphere H radii away, c the
    cosine of the angle from its normal to the sphere's center"""
    if H*c >= 1:
        return c/H**2
    if H*c <= -1:
        return 0.0
    s, w = np.sqrt(1 - c*c), np.sqrt(H*H - 1)
    part = c*np.arccos(np.clip(-w*c/s, -1, 1)) - w*np.sqrt(max(0.0, 1 - H*H*c*c))
    return 0.5 - np.arcsin(min(w/(H*s), 1.0))/np.pi + part/(np.pi*H*H)


def _spheres(R, S):
    if not (R > 0 and S >= (1 + R)*(1 - 1e-12)):
        return float("nan")
    # over the cosine of the angle from the line of centers, in the two ranges
    # where a point sees all of the other sphere and a part of it
    marks = (1.0, min(1.0, (1 + R)/S), (1 - R)/S)
    x, weight = np.polynomial.legendre.leggauss(64)
    t = (1 + x)/2
    share, slope = t*t*(3 - 2*t), 6*t*(1 - t)  # closer together at the ends, where the view changes
    total = 0.0
    for high, low in zip(marks, marks[1:]):
        for u, g, w in zip(share, slope, weight):
            c = low + (high - low)*u
            h = np.sqrt(1 + S*S - 2*S*c)
            total += w/2*g*(high - low)*_to_sphere(h/R, (S*c - 1)/h)
    return float(total/2)


def _tube_rows(d, b, shift, n):
    if n == 0:
        return 0.0
    if not (0 < d <= 1 and b > 0 and n > 0 and n == int(n) and n <= 1000):
        return float("nan")
    # beyond this sine of the angle the tubes of one row hide everything
    end = np.sqrt(1 - d*d)
    s = (np.arange(20000) + 0.5)/20000*end
    cosine = np.sqrt(1 - s*s)
    row = np.arange(int(n))[:, None]
    centers = np.sort(np.mod(row*(b*s/cosine + shift), 1), axis=0)
    gaps = np.diff(np.vstack([centers, centers[:1] + 1]), axis=0)
    return float(1 - np.maximum(gaps - d/cosine, 0).sum(axis=0).mean()*end)


def parallel_rectangles(x_1: Quantity | float, x_2: Quantity | float, y_1: Quantity | float, y_2: Quantity | float,
                        xi_1: Quantity | float, xi_2: Quantity | float, eta_1: Quantity | float,
                        eta_2: Quantity | float, z: float) -> float | np.ndarray:
    """View factor from the rectangle x_1 to x_2 by y_1 to y_2 to the
    rectangle xi_1 to xi_2 by eta_1 to eta_2 in a parallel plane a distance
    z away; x and xi are along one axis, y and eta along the other, from
    the same origin"""
    return _broadcast(_parallel, x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2, z)


def perpendicular_rectangles(x_1: Quantity | float, x_2: Quantity | float, y_1: Quantity | float, y_2: Quantity | float,
                             xi_1: Quantity | float, xi_2: Quantity | float, eta_1: Quantity | float,
                             eta_2: Quantity | float) -> float:
    """View factor from the rectangle x_1 to x_2 by y_1 to y_2 to the
    rectangle xi_1 to xi_2 by eta_1 to eta_2 in a perpendicular plane; x
    and xi are each rectangle's distances from the line where the planes
    meet, y and eta the positions along that line, from the same origin"""
    return _broadcast(_perpendicular, x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2)


def separate_spheres(R: Quantity | float, S: Quantity | float) -> float | np.ndarray:
    """View factor from a sphere to another outside it: `R` the other's
    radius and `S` the distance between their centers, over its radius"""
    return _broadcast(_spheres, R, S)


def tube_rows(d: Quantity | float, b: Quantity | float, shift: float, n: int) -> float | np.ndarray:
    """View factor from a plane to the first `n` rows of the long tubes in
    front of it: `d` the tubes' diameter and `b` the distance between rows,
    over the pitch along a row, and `shift` how far each row is moved along
    from the one before, in pitches (0 aligned, 1/2 staggered)"""
    return _broadcast(_tube_rows, d, b, shift, n)


#: code that copied formulas import their sums from: the functions above,
#: standalone (numpy and scipy only)
CODE = '''import numpy as _np
from scipy.special import xlogy as _xlogy


def _parallel_term(x, y, eta, xi, z):
    a, b = x - xi, y - eta
    p, q = _np.hypot(a, z), _np.hypot(b, z)
    return (b*p*_np.arctan2(b, p) + a*q*_np.arctan2(a, q) - z*z/2*_np.log(a*a + b*b + z*z))/(2*_np.pi)


def _perpendicular_term(x, y, eta, xi):
    s2, d = x*x + xi*xi, y - eta
    logs = _xlogy(s2 - d*d, s2 + d*d) - _xlogy(s2, s2) + _xlogy(d*d, d*d)
    return (d*_np.sqrt(s2)*_np.arctan2(d, _np.sqrt(s2)) - logs/4)/(2*_np.pi)


def _corners(term, x, y, eta, xi, *z):
    total = 0.0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                for m in (0, 1):
                    total += (-1)**(i + j + k + m)*term(x[i], y[j], eta[k], xi[m], *z)
    return total/((x[1] - x[0])*(y[1] - y[0]))


def parallel_rectangles(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2, z):
    """F from the rectangle x_1..x_2 by y_1..y_2 to xi_1..xi_2 by eta_1..eta_2, a distance z away"""
    return float(_corners(_parallel_term, (x_1, x_2), (y_1, y_2), (eta_1, eta_2), (xi_1, xi_2), z))


def perpendicular_rectangles(x_1, x_2, y_1, y_2, xi_1, xi_2, eta_1, eta_2):
    """F between rectangles in perpendicular planes; x and xi are from the line where they meet"""
    return float(_corners(_perpendicular_term, (x_1, x_2), (y_1, y_2), (eta_1, eta_2), (xi_1, xi_2)))


def _to_sphere(H, c):
    """View factor of a small surface to a sphere H radii away, c the
    cosine of the angle from its normal to the sphere's center"""
    if H*c >= 1:
        return c/H**2
    if H*c <= -1:
        return 0.0
    s, w = _np.sqrt(1 - c*c), _np.sqrt(H*H - 1)
    part = c*_np.arccos(_np.clip(-w*c/s, -1, 1)) - w*_np.sqrt(max(0.0, 1 - H*H*c*c))
    return 0.5 - _np.arcsin(min(w/(H*s), 1.0))/_np.pi + part/(_np.pi*H*H)


def separate_spheres(R, S):
    """F from a sphere to another outside it: R its radius and S the distance between centers, over the first's radius"""
    # over the cosine of the angle from the line of centers, in the two ranges
    # where a point sees all of the other sphere and a part of it
    marks = (1.0, min(1.0, (1 + R)/S), (1 - R)/S)
    x, weight = _np.polynomial.legendre.leggauss(64)
    t = (1 + x)/2
    share, slope = t*t*(3 - 2*t), 6*t*(1 - t)  # closer together at the ends, where the view changes
    total = 0.0
    for high, low in zip(marks, marks[1:]):
        for u, g, w in zip(share, slope, weight):
            c = low + (high - low)*u
            h = _np.sqrt(1 + S*S - 2*S*c)
            total += w/2*g*(high - low)*_to_sphere(h/R, (S*c - 1)/h)
    return float(total/2)


def tube_rows(d, b, shift, n):
    """F from a plane to the first n rows of tubes: diameter d and row spacing b over the pitch, each row moved by shift"""
    if n == 0:
        return 0.0
    # beyond this sine of the angle the tubes of one row hide everything
    end = _np.sqrt(1 - d*d)
    s = (_np.arange(20000) + 0.5)/20000*end
    cosine = _np.sqrt(1 - s*s)
    row = _np.arange(int(n))[:, None]
    centers = _np.sort(_np.mod(row*(b*s/cosine + shift), 1), axis=0)
    gaps = _np.diff(_np.vstack([centers, centers[:1] + 1]), axis=0)
    return float(1 - _np.maximum(gaps - d/cosine, 0).sum(axis=0).mean()*end)

'''

#: the sums, by the name the formula grammar knows them by
FUNCTIONS = {
    "parallel_rectangles": parallel_rectangles,
    "perpendicular_rectangles": perpendicular_rectangles,
    "separate_spheres": separate_spheres,
    "tube_rows": tube_rows,
}


# --------------------------------------------------------------- polygons

#: how far out of its plane a polygon's corner may be, over its size
FLATNESS = 1e-8


def _newell(points):
    """A polygon's area vector: along its normal, as long as its area"""
    return np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)/2


def _clip(points, origin, normal):
    """The part of the polygon on the side of the plane that `normal`
    points to (Sutherland and Hodgman's clipping, against one plane)"""
    scale = np.abs(points - origin).max() or 1.0
    side = (points - origin) @ normal
    side[np.abs(side) < FLATNESS*scale] = 0.0
    kept = []
    for k in range(len(points)):
        a, b = points[k], points[(k + 1) % len(points)]
        s_a, s_b = side[k], side[(k + 1) % len(points)]
        if s_a >= 0:
            kept.append(a)
        if s_a*s_b < 0:
            kept.append(a + (b - a)*s_a/(s_a - s_b))
    return np.array(kept).reshape(-1, 3)


def _edges(points):
    """(start, unit direction, length) of each side that has a length"""
    out = []
    for k in range(len(points)):
        a, b = points[k], points[(k + 1) % len(points)]
        length = float(np.linalg.norm(b - a))
        if length > 0:
            out.append((a, (b - a)/length, length))
    return out


def _log_along(p, start, direction, length):
    """The integral of ln r along a straight edge, r from the point `p`"""
    d = p - start
    a = float(d @ direction)
    h2 = max(float(d @ d) - a*a, 0.0)
    e = length - a
    xlogy = scipy.special.xlogy
    value = (xlogy(e, e*e + h2) + xlogy(a, a*a + h2))/2 - length
    if h2 > 0:
        h = np.sqrt(h2)
        value += h*(np.arctan(e/h) + np.arctan(a/h))
    return float(value)


def _edge_pair(edge_i, edge_j):
    """The double integral of ln r over two straight edges"""
    start, direction, length = edge_i
    # where the integrand has a kink: abreast of the other edge's ends
    breaks = sorted({float(np.clip((q - start) @ direction, 0, length))
                     for q in (edge_j[0], edge_j[0] + edge_j[1]*edge_j[2])} - {0.0, length})
    value, _ = scipy.integrate.quad(lambda s: _log_along(start + s*direction, *edge_j), 0, length,
                                    points=breaks or None, limit=200, epsabs=0, epsrel=1e-10)
    return value


def _triangles(points, normal):
    """A polygon whose corners aren't quite in one plane, as flat triangles
    that go around the way it does. Of all the ways to cut it, seen along
    `normal`, this is the one whose thinnest triangle is the least thin."""
    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    flat = points @ np.column_stack([u, np.cross(normal, u)])
    n = len(points)
    # the best cuts of the corners from a to b, from those of fewer corners: how thin its thinnest triangle is, and
    # the corner that makes a triangle with a and b
    best, corner = np.full((n, n), np.inf), np.zeros((n, n), dtype=int)
    for span in range(2, n):
        for a in range(n - span):
            b = a + span
            middle = np.arange(a + 1, b)
            one, other = flat[middle] - flat[a], flat[b] - flat[a]
            longest = np.maximum((one**2).sum(axis=1), np.maximum(other @ other, ((other - one)**2).sum(axis=1)))
            # positive where the triangle goes around as the polygon does; cuts all of whose triangles do fill it once
            shape = (one[:, 0]*other[1] - one[:, 1]*other[0])/np.where(longest > 0, longest, 1.0)
            worst = np.minimum(shape, np.minimum(best[a, middle], best[middle, b]))
            corner[a, b], best[a, b] = middle[np.argmax(worst)], worst.max()
    if best[0, n - 1] <= 0:
        raise ValueError("a polygon's sides cross")
    found, left = [], [(0, n - 1)]
    while left:
        a, b = left.pop()
        if b - a > 1:
            c = corner[a, b]
            found.append(points[[a, c, b]])
            left += [(a, c), (c, b)]
    return found


def _exchange(piece_i, piece_j, normals, areas):
    """The view factor between two flat pieces times the area of the
    first and 2 pi, each facing along its normal; `areas` are those of the
    polygons they're of"""
    P, centers = (piece_i, piece_j), (piece_i.mean(axis=0), piece_j.mean(axis=0))
    seen = [_clip(P[k], centers[1 - k], normals[1 - k]) for k in (0, 1)]
    if any(len(s) < 3 or np.linalg.norm(_newell(s - s.mean(axis=0))) <= FLATNESS*areas[k]
           for k, s in enumerate(seen)):
        return 0.0
    # each contour counterclockwise about its own normal
    for k in (0, 1):
        if _newell(seen[k] - seen[k].mean(axis=0)) @ normals[k] < 0:
            seen[k] = seen[k][::-1]
    return _contours(*seen)


def _contours(contour_i, contour_j):
    """The double integral of ln r over two closed contours"""
    total = 0.0
    for edge_i in _edges(contour_i):
        for edge_j in _edges(contour_j):
            cosine = float(edge_i[1] @ edge_j[1])
            if abs(cosine) > 1e-14:
                total += cosine*_edge_pair(edge_i, edge_j)
    return total


def _all_in_front(points, pieces):
    """Whether no corner is behind the plane of any of `pieces`, each with
    its normal"""
    return all(((points - piece.mean(axis=0)) @ normal).min() >= -FLATNESS*np.abs(points - piece.mean(axis=0)).max()
               for piece, normal in pieces)


def polygons(vertices_i: np.ndarray, vertices_j: np.ndarray, bent: bool = False) -> tuple[float, float, float]:
    """View factor from one flat polygon to another with nothing between
    them, each given by its corners in order (rows of x, y, z in the same
    units). Each faces the side the other's center is on; a part of either
    that's behind the other's plane sees nothing and is left out, though
    the factor is still per unit of the whole of polygon i. Returns
    ``(F_ij, A_i, A_j)``.

    With `bent`, a polygon's corners may be a little out of one plane, as
    when one of them is moved by its uncertainty. The polygon is then the
    surface of flat triangles between its corners. Which triangles makes no
    difference to first order: the radiation between two surfaces that see
    all of each other depends only on their edges.
    """
    P = [np.asarray(v, dtype=float).reshape(-1, 3) for v in (vertices_i, vertices_j)]
    areas, normals, centers, flat = [], [], [], []
    for points, which in zip(P, "ij"):
        if len(points) < 3:
            raise ValueError(f"polygon {which} needs at least three corners")
        vector = _newell(points - points.mean(axis=0))
        area = float(np.linalg.norm(vector))
        if area <= 0:
            raise ValueError(f"polygon {which} has no area: its corners are in a line")
        normal = vector/area
        size = np.abs(points - points.mean(axis=0)).max()
        flat.append(np.abs((points - points.mean(axis=0)) @ normal).max() <= 1e-6*size)
        if not flat[-1] and not bent:
            raise ValueError(f"polygon {which} isn't flat: its corners aren't in one plane")
        areas.append(area), normals.append(normal), centers.append(points.mean(axis=0))
    around = list(normals)  # the normals the corners go counterclockwise about
    # each faces the other's center
    for k in (0, 1):
        toward = float((centers[1 - k] - centers[k]) @ normals[k])
        if abs(toward) <= FLATNESS*np.abs(P[1 - k] - centers[k]).max():
            toward = float(((P[1 - k] - centers[k]) @ normals[k]).sum())
        if toward < 0:
            normals[k] = -normals[k]
    if all(flat):
        total = _exchange(*P, normals, areas)
    else:
        pieces = []
        for k in (0, 1):
            if flat[k]:
                pieces.append([(P[k], normals[k])])
                continue
            sign = 1.0 if normals[k] is around[k] else -1.0
            found = [(triangle, _newell(triangle - triangle.mean(axis=0))) for triangle in _triangles(P[k], around[k])]
            pieces.append([(triangle, sign*vector/np.linalg.norm(vector)) for triangle, vector in found])
        if all(_all_in_front(P[k], pieces[1 - k]) for k in (0, 1)):
            # each sees all of the other, so the edges between the triangles cancel
            total = _contours(*(P[k] if normals[k] is around[k] else P[k][::-1] for k in (0, 1)))
        else:
            total = sum(_exchange(one, other, (n_i, n_j), areas) for one, n_i in pieces[0] for other, n_j in pieces[1])
    F = total/(2*np.pi*areas[0])
    return float(min(max(F, 0.0), 1.0)), areas[0], areas[1]
