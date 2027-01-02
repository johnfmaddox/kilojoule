"""
View factors and conduction shape factors beyond the textbooks' tables:
the polygons of kj.radiation.view_factor against closed forms and each
other, the formulas against one another, limits and independent
numerical integration, and the new shape-factor systems against exact
series.
"""

import math

import numpy as np
import pytest
from scipy import integrate

import kilojoule as kj
from kilojoule import Quantity, formulas as F
from kilojoule.formulas import _view_factors
from kilojoule.radiation import area, rectangle, view_factor


HT = F.heat_transfer


def value(formula, unit="", **given):
    """The formula's output as a number; a plain number given for a symbol
    with units is taken to be in them"""
    for name, number in given.items():
        symbol = formula.symbols.get(name)
        if symbol is not None and symbol.units and not hasattr(number, "to") and not isinstance(number, str):
            given[name] = Quantity(number, symbol.units)
    out = formula.evaluate(formula.output, **given)
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ------------------------------------------------------------- polygons

@pytest.mark.parametrize("X, Y, L", [(1, 1, 1), (2, 0.5, 0.3), (0.2, 3, 1)])
def test_polygons_match_aligned_rectangles(X, Y, L):
    found = view_factor(rectangle((0, 0, 0), (X, 0, 0), (0, Y, 0)), rectangle((0, 0, L), (X, 0, 0), (0, Y, 0)))
    assert found == pytest.approx(value(HT.view_factor_3d, X=X, Y=Y, L=L, geometry="aligned parallel rectangles"), rel=1e-6)


@pytest.mark.parametrize("X, Y, Z", [(1, 1, 1), (2, 0.5, 1.5), (0.4, 3, 1)])
def test_polygons_match_rectangles_with_a_common_edge(X, Y, Z):
    found = view_factor(rectangle((0, 0, 0), (X, 0, 0), (0, Y, 0)), rectangle((0, 0, 0), (X, 0, 0), (0, 0, Z)))
    assert found == pytest.approx(value(HT.view_factor_3d, X=X, Y=Y, Z=Z, geometry="perpendicular rectangles"), rel=1e-6)


def test_the_faces_of_a_box_see_only_one_another():
    a, b, c = 2.0, 3.0, 1.5
    faces = {
        "bottom": rectangle((0, 0, 0), (a, 0, 0), (0, b, 0)), "top": rectangle((0, 0, c), (a, 0, 0), (0, b, 0)),
        "front": rectangle((0, 0, 0), (a, 0, 0), (0, 0, c)), "back": rectangle((0, b, 0), (a, 0, 0), (0, 0, c)),
        "left": rectangle((0, 0, 0), (0, b, 0), (0, 0, c)), "right": rectangle((a, 0, 0), (0, b, 0), (0, 0, c)),
    }
    for name, face in faces.items():
        factors = {other: view_factor(face, faces[other]) for other in faces if other != name}
        assert sum(factors.values()) == pytest.approx(1, abs=1e-6)
        for other, factor in factors.items():
            assert area(face)*factor == pytest.approx(area(faces[other])*view_factor(faces[other], face), rel=1e-6)


def test_polygons_of_other_shapes_match_area_integration():
    i = [(0, 0, 0), (2, 0, 0), (0, 1, 0)]
    j = [(0.5, 0.2, 1.5), (0.3, 2, 1.0), (2.5, 1, 2.5)]
    # Gauss points on each triangle (Duffy's map), the double area integral of cos cos/(pi r^2)
    g, w = np.polynomial.legendre.leggauss(40)
    g, w = (g + 1)/2, w/2
    u, v = np.meshgrid(g, g)
    weights = (np.outer(w, w)*(1 - u)).ravel()

    def points(P):
        P = np.array(P, dtype=float)
        return (P[0] + u[..., None]*(P[1] - P[0]) + (v*(1 - u))[..., None]*(P[2] - P[0])).reshape(-1, 3)

    def normal(P):
        P = np.array(P, dtype=float)
        n = np.cross(P[1] - P[0], P[2] - P[0])
        return n/np.linalg.norm(n)

    d = points(j)[None] - points(i)[:, None]
    r2 = (d**2).sum(-1)
    kernel = np.abs(d @ normal(i))*np.abs(d @ normal(j))/(np.pi*r2**2)
    expected = float(weights @ kernel @ weights)*4*area(j)   # each triangle's weights sum to 1/2: dA = 2 A w
    assert view_factor(i, j) == pytest.approx(expected, rel=1e-5)
    assert area(i)*view_factor(i, j) == pytest.approx(area(j)*view_factor(j, i), rel=1e-8)


def test_a_part_behind_the_other_plane_is_left_out():
    floor = rectangle((0, 0, 0), (1, 0, 0), (0, 1, 0))
    through = rectangle((0, 0, -1), (1, 0, 0), (0, 0, 2.5))     # a wall from below the floor to above it
    above = rectangle((0, 0, 0), (1, 0, 0), (0, 0, 1.5))
    assert view_factor(floor, through) == pytest.approx(view_factor(floor, above), rel=1e-8)
    # and the factor back is per unit of the whole wall
    assert area(through)*view_factor(through, floor) == pytest.approx(area(floor)*view_factor(floor, through), rel=1e-8)


def test_surfaces_in_one_plane_see_nothing_of_each_other():
    assert view_factor(rectangle((0, 0, 0), (1, 0, 0), (0, 1, 0)), rectangle((2, 0, 0), (1, 0, 0), (0, 1, 0))) == 0


def test_polygons_take_units():
    i = rectangle(Quantity([0, 0, 0], "m"), Quantity([100, 0, 0], "cm"), Quantity([0, 1, 0], "m"))
    j = [(Quantity(0, "mm"), Quantity(0, "mm"), Quantity(1000, "mm")), (Quantity(1, "m"), Quantity(0, "m"), Quantity(1, "m")),
         (Quantity(1, "m"), Quantity(1, "m"), Quantity(1, "m")), (Quantity(0, "m"), Quantity(1, "m"), Quantity(1, "m"))]
    assert view_factor(i, j) == pytest.approx(0.199825, rel=1e-5)
    assert area(i).to("m^2").magnitude == pytest.approx(1)
    assert area(rectangle((0, 0, 0), (2, 0, 0), (0, 3, 0))) == pytest.approx(6)
    assert kj.radiation.view_factor is view_factor


def test_polygons_refuse_what_they_cannot_take():
    square = rectangle((0, 0, 0), (1, 0, 0), (0, 1, 0))
    with pytest.raises(TypeError, match="units"):
        view_factor(square, rectangle(Quantity([0, 0, 1], "m"), Quantity([1, 0, 0], "m"), Quantity([0, 1, 0], "m")))
    with pytest.raises(ValueError, match="three or more"):
        view_factor(square, [(0, 0, 1), (1, 0, 1)])
    with pytest.raises(ValueError, match="isn't flat"):
        view_factor(square, [(0, 0, 1), (1, 0, 1), (1, 1, 1.5), (0, 1, 1)])
    # the area is of a flat polygon too, with an allowance that goes with the polygon's size
    for scale in (1e-6, 1.0, 1e6):
        with pytest.raises(ValueError, match="isn't flat: its corners aren't in one plane"):
            area(np.array([(0, 0, 0), (1, 0, 0), (1, 1, 1e-3), (0, 1, 0)])*scale)
        assert area(np.array([(0, 0, 0), (1, 0, 0), (1, 1, 1e-9), (0, 1, 0)])*scale) == pytest.approx(scale**2, rel=1e-6, abs=0)
    with pytest.raises(ValueError, match="isn't flat"):
        area(Quantity([(0, 0, 0), (1, 0, 0), (1, 1, 1), (0, 1, 0)], "m"))
    assert area([(0, 0, 0), (1, 0, 0), (2, 0, 0)]) == 0
    with pytest.raises(ValueError, match="lengths"):
        view_factor(Quantity(np.array(square), "kg"), Quantity(np.array(square) + [0, 0, 1], "kg"))


def _moved(points, corner, axis, distance):
    points = np.array(points, dtype=float)
    points[corner, axis] += distance
    return points


def _integrated(triangles_i, triangles_j):
    """A F by integration over the areas of triangles that see all of each other"""
    nodes, weights = np.polynomial.legendre.leggauss(14)
    s, r = (grid.ravel() for grid in np.meshgrid((nodes + 1)/2, (nodes + 1)/2, indexing="ij"))
    weight = np.outer(weights, weights).ravel()/4*(1 - s)
    total = 0.0
    for a, b, c in triangles_i:
        x, n_x = a + np.outer(s, b - a) + np.outer(r*(1 - s), c - a), np.cross(b - a, c - a)
        for d, e, f in triangles_j:
            y, n_y = d + np.outer(s, e - d) + np.outer(r*(1 - s), f - d), np.cross(e - d, f - d)
            line = y[None] - x[:, None]
            kernel = (line @ n_x)*-(line @ n_y)/(line**2).sum(axis=-1)**2/math.pi
            total += weight @ kernel @ weight
    return total


@pytest.mark.parametrize("corner", range(4))
def test_a_slightly_bent_polygon_is_the_triangles_between_its_corners(corner):
    floor = np.array([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)], dtype=float)
    bent = _moved(floor + [0.5, 0, 2], corner, 2, 0.05)
    F, A, _ = _view_factors.polygons(floor, bent, bent=True)
    down = bent[::-1]
    assert A*F == pytest.approx(_integrated([floor[:3], floor[[0, 2, 3]]], [down[:3], down[[0, 2, 3]]]), rel=1e-9)
    with pytest.raises(ValueError, match="polygon j isn't flat"):
        _view_factors.polygons(floor, bent)


@pytest.mark.parametrize("other, axis", [
    ([(0, 0, 2), (4, 0, 2), (4, 3, 2), (0, 3, 2)], 2),
    ([(0, 3.5, -1), (4, 3.5, -1), (4, 3.5, 2), (0, 3.5, 2)], 1),                            # partly below the floor
    ([(0, 0, 2), (4, 0, 2), (4, 1, 2), (1, 1, 2), (1, 3, 2), (0, 3, 2)], 2),                # an L
    ([(0, 0, 2), (2, 0, 2), (4, 0, 2), (4, 3, 2), (2, 3, 2), (0, 3, 2)], 2),                # corners along two sides
], ids=["parallel", "partly behind", "concave", "corners along a side"])
def test_moving_the_corners_one_at_a_time_adds_up_to_moving_the_polygon(other, axis):
    floor, step = [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)], 0.02

    def change(corners):
        up, down = (_view_factors.polygons(floor, _moved(other, corners, axis, d), bent=True)[0] for d in (step, -step))
        return up - down

    assert sum(change(corner) for corner in range(len(other))) == pytest.approx(change(slice(None)), rel=2e-4)


# ------------------------------------------------------------ rectangles

@pytest.mark.parametrize("given", [
    dict(x_1=0, x_2=1, y_1=0, y_2=2, xi_1=1.5, xi_2=3, eta_1=-1, eta_2=0.5, z=0.7),
    dict(x_1=0, x_2=2, y_1=0, y_2=1, xi_1=0.5, xi_2=1, eta_1=0.2, eta_2=0.6, z=2.0),
])
def test_parallel_rectangles_match_the_polygons(given):
    i = rectangle((given["x_1"], given["y_1"], 0), (given["x_2"] - given["x_1"], 0, 0), (0, given["y_2"] - given["y_1"], 0))
    j = rectangle((given["xi_1"], given["eta_1"], given["z"]), (given["xi_2"] - given["xi_1"], 0, 0),
                  (0, given["eta_2"] - given["eta_1"], 0))
    assert value(HT.view_factor_rectangles, arrangement="parallel", **given) == pytest.approx(view_factor(i, j), rel=1e-6)


@pytest.mark.parametrize("given", [
    dict(x_1=0.5, x_2=1.5, y_1=0, y_2=2, xi_1=0.2, xi_2=1, eta_1=1, eta_2=3.5),
    dict(x_1=0, x_2=1, y_1=0, y_2=1, xi_1=1, xi_2=2, eta_1=2, eta_2=3),
    dict(x_1=0, x_2=1, y_1=0, y_2=1, xi_1=0, xi_2=1, eta_1=1, eta_2=2),
])
def test_perpendicular_rectangles_match_the_polygons(given):
    i = rectangle((given["x_1"], given["y_1"], 0), (given["x_2"] - given["x_1"], 0, 0), (0, given["y_2"] - given["y_1"], 0))
    j = rectangle((0, given["eta_1"], given["xi_1"]), (0, given["eta_2"] - given["eta_1"], 0),
                  (0, 0, given["xi_2"] - given["xi_1"]))
    assert value(HT.view_factor_rectangles, arrangement="perpendicular", **given) == pytest.approx(view_factor(i, j), rel=1e-6)


def test_rectangles_take_lengths_with_units_and_arrays():
    same = dict(x_1=Quantity(0, "m"), x_2=Quantity(100, "cm"), y_1=Quantity(0, "m"), y_2=Quantity(1, "m"),
                xi_1=Quantity(0, "m"), xi_2=Quantity(1, "m"), eta_1=Quantity(0, "m"), eta_2=Quantity(1, "m"))
    assert value(HT.view_factor_rectangles, z=Quantity(1000, "mm"), arrangement="parallel", **same) == pytest.approx(0.199825, rel=1e-5)
    out = HT.view_factor_rectangles.evaluate("F_ij", z=Quantity(np.array([0.5, 1.0, 2.0]), "m"), arrangement="parallel", **same)
    out = np.asarray(out.magnitude if hasattr(out, "magnitude") else out, dtype=float)
    assert out[1] == pytest.approx(0.199825, rel=1e-5) and out[0] > out[1] > out[2]


def test_the_rectangle_sums_are_the_same_in_copied_code():
    import kilojoule.symbols as symbols

    space = {}
    exec(_view_factors.CODE, space)
    a = (0, 1, 0, 2, 1.5, 3, -1, 0.5, 0.7)
    assert space["parallel_rectangles"](*a) == pytest.approx(_view_factors.parallel_rectangles(*a))
    b = (0.5, 1.5, 0, 2, 0.2, 1, 1, 3.5)
    assert space["perpendicular_rectangles"](*b) == pytest.approx(_view_factors.perpendicular_rectangles(*b))
    assert not set(symbols.__all__) & {"parallel_rectangles", "perpendicular_rectangles"}


# ------------------------------------------------- cylinders and spheres

@pytest.mark.parametrize("r, L", [(1, 1), (0.5, 3), (1, 0.2)])
def test_the_inside_of_a_cylinder_is_an_enclosure(r, L):
    get = lambda pair: value(HT.view_factor_cylinder, r=r, L=L, pair=pair)
    assert get("side to itself") + 2*get("side to end") == pytest.approx(1)
    assert get("end to side") + get("end to end") == pytest.approx(1)
    assert 2*math.pi*r*L*get("side to end") == pytest.approx(math.pi*r**2*get("end to side"))
    assert get("end to end") == pytest.approx(value(HT.view_factor_3d, r_i=r, r_j=r, L=L, geometry="coaxial parallel disks"))


@pytest.mark.parametrize("r_1, r_2, L", [(1, 2, 3), (1, 1.2, 0.5), (0.5, 3, 2)])
def test_the_gap_between_concentric_cylinders_is_an_enclosure(r_1, r_2, L):
    get = lambda pair: value(HT.view_factor_concentric_cylinders, r_1=r_1, r_2=r_2, L=L, pair=pair)
    A_i, A_o, A_e = 2*math.pi*r_1*L, 2*math.pi*r_2*L, math.pi*(r_2**2 - r_1**2)
    assert get("outer to inner") + get("outer to itself") + 2*get("outer to end") == pytest.approx(1)
    assert get("inner to outer") + 2*get("inner to end") == pytest.approx(1)
    assert get("end to inner") + get("end to outer") + get("end to end") == pytest.approx(1)
    assert A_o*get("outer to inner") == pytest.approx(A_i*get("inner to outer"))
    assert A_o*get("outer to end") == pytest.approx(A_e*get("end to outer"))
    assert A_i*get("inner to end") == pytest.approx(A_e*get("end to inner"))
    assert all(0 < get(pair) < 1 for pair in HT.view_factor_concentric_cylinders.options["pair"])


def test_concentric_cylinders_match_ray_tracing_and_the_long_limit():
    r_1, r_2, L = 1.0, 2.0, 3.0
    rng = np.random.default_rng(7)
    n = 400_000
    z0 = rng.random(n)*L
    u = rng.random(n)
    sine, cosine, phi = np.sqrt(u), np.sqrt(1 - u), 2*np.pi*rng.random(n)
    dx, dy, dz = -cosine, sine*np.cos(phi), sine*np.sin(phi)       # from (r_2, 0, z0), cosine-weighted
    a, b, c = dx*dx + dy*dy, 2*r_2*dx, r_2**2 - r_1**2
    disc = b*b - 4*a*c
    t_in = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0)))/(2*a), np.inf)
    z_in = z0 + t_in*dz
    inner = np.isfinite(t_in) & (z_in >= 0) & (z_in <= L)
    z_out = z0 - b/a*dz
    outer = ~inner & (z_out >= 0) & (z_out <= L)
    get = lambda pair, **given: value(HT.view_factor_concentric_cylinders, **{"r_1": r_1, "r_2": r_2, "L": L, **given}, pair=pair)
    assert get("outer to inner") == pytest.approx(inner.mean(), abs=0.004)
    assert get("outer to itself") == pytest.approx(outer.mean(), abs=0.004)
    assert get("outer to inner", L=4000) == pytest.approx(r_1/r_2, abs=1e-3)
    assert get("outer to itself", L=4000) == pytest.approx(1 - r_1/r_2, abs=1e-3)
    assert get("inner to outer", L=4000) == pytest.approx(1, abs=1e-3)


def test_a_sphere_sends_a_surface_its_share_of_all_directions():
    assert value(HT.view_factor_sphere, r_j=1e6, h=1, geometry="coaxial disk") == pytest.approx(0.5, abs=1e-6)
    # the rectangle's solid angle from the center, integrated
    a, b, h = 1.3, 0.8, 0.6
    omega, _ = integrate.dblquad(lambda y, x: h/(x*x + y*y + h*h)**1.5, 0, a, 0, b)
    assert value(HT.view_factor_sphere, a=a, b=b, h=h, geometry="rectangle with a corner on the axis") == pytest.approx(omega/(4*math.pi))
    # four quarter rectangles of a huge one make half of all directions
    assert 4*value(HT.view_factor_sphere, a=1e6, b=1e6, h=1, geometry="rectangle with a corner on the axis") == pytest.approx(0.5, abs=1e-5)


def test_a_small_surface_to_rectangles_disks_and_a_sphere():
    get = lambda geometry, **given: value(HT.view_factor_element, geometry=geometry, **given)
    a, b, h = 1.3, 0.8, 0.6
    numeric, _ = integrate.dblquad(lambda y, x: h*h/(math.pi*(x*x + y*y + h*h)**2), 0, a, 0, b)
    assert get("parallel rectangle", a=a, b=b, h=h) == pytest.approx(numeric)
    assert get("parallel rectangle", a=1e6, b=1e6, h=1) == pytest.approx(0.25, abs=1e-5)
    s = 0.8
    numeric, _ = integrate.dblquad(lambda z, y: z*s/(math.pi*(s*s + y*y + z*z)**2), 0, a, 0, 0.6)
    assert get("perpendicular rectangle", a=a, b=0.6, s=s) == pytest.approx(numeric)
    assert get("offset disk", r=1.5, h=1.0, s=1e-6) == pytest.approx(get("coaxial disk", r=1.5, h=1.0), rel=1e-6)

    def over_disk(s, h, r):
        f = lambda t, rho: h*h/(math.pi*((s + rho*math.cos(t))**2 + (rho*math.sin(t))**2 + h*h)**2)*rho
        return integrate.dblquad(f, 0, r, 0, 2*math.pi)[0]

    assert get("offset disk", r=0.5, h=0.7, s=1.0) == pytest.approx(over_disk(1.0, 0.7, 0.5), rel=1e-6)
    assert get("sphere", r=0.5, h=2, theta=0) == pytest.approx(0.0625)
    assert get("sphere", r=0.5, h=2, theta=Quantity(math.pi/3, "rad")) == pytest.approx(0.03125)


def test_two_dimensional_additions_agree_with_the_older_cases():
    get = lambda geometry, **given: value(HT.view_factor_2d, geometry=geometry, **given)
    assert get("plates with a common edge", w_i=1, w_j=2, alpha=90) == pytest.approx(get("perpendicular plates", w_i=1, w_j=2))
    assert get("plates with a common edge", w_i=1, w_j=1, alpha=40) == pytest.approx(get("inclined plates", alpha=40))
    assert get("offset parallel plates", w_i=1, w_j=2, L=0.7, a=-0.5) == pytest.approx(get("parallel plates", w_i=1, w_j=2, L=0.7))
    # far off to the side the plates hardly see each other; reciprocity holds for any offset
    assert get("offset parallel plates", w_i=1, w_j=1, L=1, a=50) < 1e-3
    assert 1.0*get("offset parallel plates", w_i=1, w_j=2, L=0.7, a=0.4) == pytest.approx(
        2.0*get("offset parallel plates", w_i=2, w_j=1, L=0.7, a=-0.4))
    strings = value(HT.crossed_strings, c_1=math.hypot(1.4, 0.7), c_2=math.hypot(0.6, 0.7), u_1=math.hypot(0.4, 0.7),
                    u_2=math.hypot(0.4, 0.7), w_i=1)
    assert strings == pytest.approx(get("offset parallel plates", w_i=1, w_j=1, L=0.7, a=0.4))


def test_a_cavity_sees_itself_and_looks_blacker_than_its_walls():
    # a hemisphere over its flat opening
    assert value(HT.cavity_view_factor, A_o=math.pi, A_i=2*math.pi) == pytest.approx(0.5)
    get = lambda **given: value(HT.cavity_apparent_emissivity, **given)
    assert get(epsilon=0.3, A_o=1, A_i=1) == pytest.approx(0.3)                 # a flat surface
    assert get(epsilon=0.3, A_o=1, A_i=1e6) == pytest.approx(1, abs=1e-5)       # a small hole
    # the two-surface enclosure of the cavity and its opening, a black one at 0 K
    A_o, A_i, epsilon = 1.0, 4.0, 0.6
    q = 1/((1 - epsilon)/(epsilon*A_i) + 1/A_o)                                 # per unit of E_b
    assert get(epsilon=epsilon, A_o=A_o, A_i=A_i) == pytest.approx(q/A_o)


# ---------------------------------------------------------- shape factors

def shape(system, **given):
    return value(HT.conduction_shape_factor, "m", system=system, **given)


@pytest.mark.parametrize("z_over_D, tolerance", [(0.75, 0.011), (1.0, 0.004), (2.0, 0.0005)])
def test_a_sphere_near_an_insulated_surface_against_the_image_series(z_over_D, tolerance):
    R, z = 0.5, z_over_D
    beta, n = math.acosh(z/R), np.arange(1, 60)
    exact = 4*math.pi*R*math.sinh(beta)*np.sum((-1.0)**(n + 1)/np.sinh(n*beta))
    assert shape("sphere near an insulated surface", D=1.0, z=z) == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize("D_1, D_2, w, tolerance", [(1.0, 1.0, 2.0, 0.007), (1.0, 0.5, 1.75, 0.004), (1.0, 0.2, 5.6, 1e-4)])
def test_two_spheres_against_the_exact_coefficients(D_1, D_2, w, tolerance):
    a, b = D_1/2, D_2/2
    alpha, n = math.acosh((w*w - a*a - b*b)/(2*a*b)), np.arange(1, 60)
    c_11 = a*b*math.sinh(alpha)*np.sum(1/(b*np.sinh(n*alpha) + a*np.sinh((n - 1)*alpha)))
    c_22 = a*b*math.sinh(alpha)*np.sum(1/(a*np.sinh(n*alpha) + b*np.sinh((n - 1)*alpha)))
    c_12 = -a*b/w*math.sinh(alpha)*np.sum(1/np.sinh(n*alpha))
    exact = 4*math.pi*(c_11*c_22 - c_12**2)/(c_11 + c_22 + 2*c_12)
    assert shape("two spheres", D_1=D_1, D_2=D_2, w=w) == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize("z_over_D, buried, insulated", [(0.5, 0.023, 0.013), (1.0, 0.004, 0.003), (5.0, 1e-4, 1e-4)])
def test_a_disk_near_a_surface_against_loves_equation(z_over_D, buried, insulated):
    # Love's integral equation of two coaxial disks, by Nystrom's method
    g, w = np.polynomial.legendre.leggauss(200)
    kappa = 4*z_over_D                                   # the disk and its image are 2 z apart, over the radius

    def exact(sign):
        kernel = kappa/(math.pi*(kappa**2 + (g[:, None] - g[None, :])**2))*w[None, :]
        f = np.linalg.solve(np.eye(len(g)) - sign*kernel, np.ones(len(g)))
        return 4.0*float(w @ f)/2                        # 4 D times the integral of f from 0 to 1, D = 1

    assert shape("buried disk", D=1.0, z=z_over_D) == pytest.approx(exact(+1), rel=buried)
    assert shape("disk near an insulated surface", D=1.0, z=z_over_D) == pytest.approx(exact(-1), rel=insulated)


def test_cylinders_in_polygons_have_the_conformal_constants():
    for sides, system, per_w in ((3, "cylinder in a triangle", 1/math.sqrt(3)), (6, "cylinder in a hexagon", 1.0),
                                 (4, "cylinder in a square", 1.0)):
        constant = per_w/integrate.quad(lambda s: (1 + s**sides)**(-2/sides), 0, 1)[0]
        expected = 2*math.pi*10/math.log(constant*0.3/0.1)
        assert shape(system, D=0.1, w=0.3, L=10) == pytest.approx(expected, rel=2e-3)


def test_more_shape_factors_at_their_limits():
    assert shape("sphere near an insulated surface", D=0.2, z=1e6) == pytest.approx(2*math.pi*0.2, rel=1e-6)
    assert shape("two spheres", D_1=0.2, D_2=0.1, w=1e6) == pytest.approx(2*math.pi/(1/0.2 + 1/0.1), rel=1e-6)
    assert shape("buried disk", D=0.3, z=1e6) == pytest.approx(4*0.3, rel=1e-6)
    assert shape("disk near an insulated surface", D=0.3, z=1e6) == pytest.approx(4*0.3, rel=1e-6)
    assert shape("cylinder off center between planes", D=0.1, z=0.5, s=1.0, L=10) == pytest.approx(
        shape("cylinder between planes", D=0.1, z=0.5, L=10))
    # close to one plane and far from the other, a buried cylinder
    assert shape("cylinder off center between planes", D=0.1, z=0.5, s=1e4, L=10) == pytest.approx(
        2*math.pi*10/math.log(4*0.5/0.1), rel=1e-6)
    assert shape("prolate spheroid", D=0.1, L=0.1 + 1e-9) == pytest.approx(2*math.pi*0.1, rel=1e-4)      # a sphere
    assert shape("oblate spheroid", D=0.1, L=0.1 - 1e-9) == pytest.approx(2*math.pi*0.1, rel=1e-4)
    assert shape("oblate spheroid", D=0.3, L=1e-9) == pytest.approx(4*0.3, rel=1e-6)                     # a disk
    # a slender spheroid is close to a long cylinder's 2 pi L/ln(2 L/D)
    assert shape("prolate spheroid", D=0.01, L=1.0) == pytest.approx(2*math.pi/math.log(200), rel=0.01)
    # confocal ellipses with no eccentricity left are concentric circles
    assert shape("confocal ellipses", a_1=0.1, b_1=0.1, a_2=0.2, L=10) == pytest.approx(2*math.pi*10/math.log(2))
    # a flat strip of width 2 a_1 in a far larger, nearly round ellipse
    assert shape("confocal ellipses", a_1=0.01, b_1=0.0, a_2=1.0, L=10) == pytest.approx(2*math.pi*10/math.log(200), rel=1e-4)
