"""
The view factors of rings, frustums, cylinder sections, spheres, tube rows
and small surfaces: each against an integration or a ray trace that knows
only the geometry, against the summation rule, against one another, and
against the published tables of two that have no closed form.
"""

import math

import numpy as np
import pytest
from scipy import integrate

import kilojoule as kj
from kilojoule import Quantity, formulas as F
from kilojoule.formulas import _view_factors

HT = F.heat_transfer


def value(name, unit="", **given):
    """A formula's output as a number, plain numbers in its symbols' units"""
    formula = getattr(HT, name)
    for symbol, number in given.items():
        spec = formula.symbols.get(symbol)
        if spec is not None and spec.units and not isinstance(number, str):
            given[symbol] = Quantity(number, spec.units)
    out = formula(**given)
    return float(out.to(unit).magnitude) if hasattr(out, "to") else float(out)


# ---------------------------------------- what the checks are made of

def seen(normal, hits, n=900):
    """The share of a small surface's diffuse radiation that hits something:
    equal parts of its hemisphere's cosine-weighted directions, counted"""
    k = np.array(normal, dtype=float)
    k /= np.linalg.norm(k)
    a = np.cross(k, [1, 0, 0] if abs(k[0]) < 0.9 else [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(k, a)
    steps = (np.arange(n) + 0.5)/n
    u, phi = np.meshgrid(steps, 2*np.pi*steps)
    s, c = np.sqrt(u), np.sqrt(1 - u)
    return float(np.mean(hits(*(s*np.cos(phi)*a[i] + s*np.sin(phi)*b[i] + c*k[i] for i in range(3)))))


def rays(n, normal, side_1, side_2, seed=3):
    """`n` diffuse directions about `normal`, at random"""
    rng = np.random.default_rng(seed)
    u, phi = rng.random(n), 2*np.pi*rng.random(n)
    s, c = np.sqrt(u), np.sqrt(1 - u)
    return [s*np.cos(phi)*side_1[i] + s*np.sin(phi)*side_2[i] + c*normal[i] for i in range(3)]


# ------------------------------------------------------- a small surface

@pytest.mark.parametrize("h, theta", [(3, 30), (1.5, 57), (1.5, 90), (1.05, 125), (3, 80), (2, 99), (1.5, 133), (2, 170)])
def test_a_small_surface_and_a_sphere_at_any_tilt(h, theta):
    toward = (math.sin(math.radians(theta)), 0, math.cos(math.radians(theta)))
    edge = math.sqrt(1 - 1/h**2)
    counted = seen((0, 0, 1), lambda x, y, z: x*toward[0] + z*toward[2] > edge)
    found = value("view_factor_element_sphere", r=1, h=h, theta=theta)
    assert found == pytest.approx(counted, abs=4e-4) and found >= 0


def test_a_sphere_on_the_horizon_joins_its_neighbors():
    """The three cases meet where the plane touches the sphere, above and below"""
    touch = math.degrees(math.acos(1/2))
    for at in (touch, 180 - touch):
        near = [value("view_factor_element_sphere", r=1, h=2, theta=at + step) for step in (-1e-6, 1e-6)]
        assert near[0] == pytest.approx(near[1], abs=1e-7)
    # wholly in front it's the older formula, and facing away it's nothing
    assert value("view_factor_element_sphere", r=0.5, h=2, theta=30) == pytest.approx(
        value("view_factor_element", r=0.5, h=2, theta=30, geometry="sphere"), rel=1e-12)
    assert value("view_factor_element_sphere", r=1, h=2, theta=180) == 0


@pytest.mark.parametrize("s, L", [(1.5, 1), (3, 2), (2, 8), (1.1, 0.3)])
def test_a_small_surface_beside_a_cylinder(s, L):
    def hits(x, y, z):
        a, b = x*x + y*y, s*x
        inside = b*b - a*(s*s - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-b - np.sqrt(inside))/a
            return (inside > 0) & (t > 0) & (t*z >= 0) & (t*z <= L)

    given = dict(r=1, L=L, s=s)
    F_v = value("view_factor_element_cylinder", facing="the cylinder", **given)
    F_h = value("view_factor_element_cylinder", facing="along the axis", **given)
    most = value("view_factor_element_cylinder", facing="to see the most", **given)
    assert F_v == pytest.approx(seen((-1, 0, 0), hits), abs=5e-4)
    assert F_h == pytest.approx(seen((0, 0, 1), hits), abs=5e-4)
    assert most == pytest.approx(math.hypot(F_v, F_h), rel=1e-9)
    assert most == pytest.approx(seen((-F_v, 0, F_h), hits), abs=5e-4)


def test_a_small_surface_beside_a_long_cylinder():
    """Seen from both sides of its level, it's a strip's view of a circle: r/s"""
    assert 2*value("view_factor_element_cylinder", r=1, L=4000, s=2.5, facing="the cylinder") == pytest.approx(1/2.5, rel=1e-3)


@pytest.mark.parametrize("h, s, r", [(0.8, 1, 0.5), (1, 0.3, 0.9), (2, 1, 2), (3, 2, 0.4)])
def test_a_small_surface_and_a_disk_in_a_perpendicular_plane(h, s, r):
    def hits(x, y, z):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = s/x
        return (x > 0) & ((t*y)**2 + (t*z - h)**2 < r*r)

    assert value("view_factor_element", h=h, s=s, r=r, geometry="perpendicular disk") == pytest.approx(seen((0, 0, 1), hits), abs=5e-4)


# ------------------------------------------------- rings, cones, cylinders

@pytest.mark.parametrize("a_1, a_2, b_1, b_2, L", [(0, 1, 0.5, 2, 1), (0.5, 1, 1, 1.5, 0.7), (0.8, 1, 0, 0.5, 0.3)])
def test_coaxial_rings_against_a_ray_trace(a_1, a_2, b_1, b_2, L):
    n = 400_000
    start = np.sqrt(a_1**2 + (a_2**2 - a_1**2)*np.random.default_rng(1).random(n))
    x, y, z = rays(n, (0, 0, 1), (1, 0, 0), (0, 1, 0))
    at = np.hypot(start + L*x/z, L*y/z)
    found = value("view_factor_disks_rings", r_i1=a_1, r_i2=a_2, r_j1=b_1, r_j2=b_2, L=L)
    assert found == pytest.approx(np.mean((at > b_1) & (at < b_2)), abs=3e-3)
    back = value("view_factor_disks_rings", r_i1=b_1, r_i2=b_2, r_j1=a_1, r_j2=a_2, L=L)
    assert found*(a_2**2 - a_1**2) == pytest.approx(back*(b_2**2 - b_1**2), rel=1e-9)


def test_rings_without_holes_are_disks_and_rings_add_up():
    disk = value("view_factor_3d", r_i=1, r_j=1.5, L=0.8, geometry="coaxial parallel disks")
    assert value("view_factor_disks_rings", r_i2=1, r_j2=1.5, L=0.8) == pytest.approx(disk, rel=1e-9)
    parts = [value("view_factor_disks_rings", r_i2=1, r_j1=lo, r_j2=hi, L=0.8) for lo, hi in ((0, 0.4), (0.4, 1.1), (1.1, 1.5))]
    assert sum(parts) == pytest.approx(disk, rel=1e-9)


@pytest.mark.parametrize("r_1, r_2, L", [(1, 0.5, 1.2), (0.4, 1, 0.5), (1, 0, 2)])
def test_the_inside_of_a_frustum_against_a_ray_trace(r_1, r_2, L):
    n, slope = 400_000, math.hypot(L, r_1 - r_2)
    radius = np.sqrt(r_1**2 + (r_2**2 - r_1**2)*np.random.default_rng(1).random(n))
    height = (r_1 - radius)/(r_1 - r_2)*L
    x, y, z = rays(n, (-L/slope, 0, -(r_1 - r_2)/slope), (0, 1, 0), (-(r_1 - r_2)/slope, 0, L/slope))
    with np.errstate(divide="ignore", invalid="ignore"):
        down, up = -height/z, (L - height)/z
        base = (z < 0) & (np.hypot(radius + down*x, down*y) < r_1)
        top = (z > 0) & (np.hypot(radius + up*x, up*y) < r_2)
    cone = {pair: value("view_factor_cone", r_1=r_1, r_2=r_2, L=L, pair=pair)
            for pair in ("side to base", "side to top", "side to itself", "base to side", "base to top")}
    assert cone["side to base"] == pytest.approx(base.mean(), abs=3e-3)
    assert cone["side to top"] == pytest.approx(top.mean(), abs=3e-3)
    assert cone["side to base"] + cone["side to top"] + cone["side to itself"] == pytest.approx(1, abs=1e-9)
    assert cone["base to side"] + cone["base to top"] == pytest.approx(1, abs=1e-9)


def test_a_cone_and_a_cylinder_are_the_frustums_ends():
    # a cone's side to its base is the sine of half its angle, and the base sees only the side
    assert value("view_factor_cone", r_1=1, L=2, pair="side to base") == pytest.approx(1/math.sqrt(5), rel=1e-9)
    assert value("view_factor_cone", r_1=1, L=2, pair="base to side") == pytest.approx(1, abs=1e-12)
    # its side is a cavity behind the base
    assert value("view_factor_cone", r_1=1, L=2, pair="side to itself") == pytest.approx(
        value("cavity_view_factor", A_o=math.pi, A_i=math.pi*math.sqrt(5)), rel=1e-9)
    assert value("view_factor_cone", r_1=1, r_2=1, L=2, pair="side to itself") == pytest.approx(
        value("view_factor_cylinder", r=1, L=2, pair="side to itself"), rel=1e-9)


def test_the_rings_kernel_is_the_sections_and_the_ends_views():
    kernel = lambda x: value("cylinder_ring_kernel", "1/m", x=x, r=1)    # noqa: E731
    for x in (0.0, 0.4, 2.5):
        # what doesn't reach the wall beyond x leaves through a disk there
        beyond = integrate.quad(kernel, x, np.inf, epsabs=1e-7)[0]
        assert value("view_factor_cylinder_ring", x=x, r=1) == pytest.approx(beyond, abs=1e-6)
    # a section to a section is the kernel's mean over the one and integral over the other
    x, w = np.polynomial.legendre.leggauss(12)
    x = (x + 1)/2
    double = sum(a*b/4*2*kernel(0.7 + 0.5*u + 2*v) for u, a in zip(x, w) for v, b in zip(x, w))
    assert value("view_factor_cylinder_sections", r=1, l_i=0.5, l_j=2, d=0.7, pair="section to section") == pytest.approx(double, rel=1e-5)
    assert kernel(-1.3) == kernel(1.3)


def test_the_sections_of_a_tube_and_its_ends_are_an_enclosure():
    lengths = [0.6, 1.1, 0.3, 2.0]
    starts = np.cumsum([0, *lengths])
    for i, l_i in enumerate(lengths):
        total = value("view_factor_cylinder", r=0.7, L=l_i, pair="side to itself")
        for j, l_j in enumerate(lengths):
            if j != i:
                gap = starts[j] - starts[i + 1] if j > i else starts[i] - starts[j + 1]
                there = value("view_factor_cylinder_sections", r=0.7, l_i=l_i, l_j=l_j, d=gap, pair="section to section")
                back = value("view_factor_cylinder_sections", r=0.7, l_i=l_j, l_j=l_i, d=gap, pair="section to section")
                assert there*l_i == pytest.approx(back*l_j, rel=1e-9)
                total += there
        for gap in (starts[i], starts[-1] - starts[i + 1]):
            total += value("view_factor_cylinder_sections", r=0.7, l_i=l_i, d=gap, pair="section to end")
        assert total == pytest.approx(1, abs=1e-9)
    # an end sees every section, and the other end
    whole = sum(value("view_factor_cylinder_sections", r=0.7, l_i=l, d=x, pair="end to section") for l, x in zip(lengths, starts))
    assert whole == pytest.approx(value("view_factor_cylinder", r=0.7, L=starts[-1], pair="end to side"), rel=1e-9)


# ------------------------------------------------- enclosures and spheres

def test_one_surface_inside_another():
    # long concentric cylinders, by the closed form for finite ones made long
    outer = value("view_factor_concentric_cylinders", r_1=1, r_2=2, L=4000, pair="outer to inner")
    A_1, A_2 = 2*math.pi*4000, 4*math.pi*4000
    assert value("view_factor_enclosed_surface", A_1=A_1, A_2=A_2, pair="outer to inner") == pytest.approx(outer, rel=1e-3)
    # concentric spheres, by a ray trace from the outer one
    x, y, z = rays(400_000, (0, 0, -1), (1, 0, 0), (0, 1, 0))
    closest = np.sqrt(1 - z**2)*2        # from the outer sphere, radius 2, to the center
    inner = value("view_factor_enclosed_surface", A_1=4*math.pi, A_2=16*math.pi, pair="outer to inner")
    assert inner == pytest.approx(np.mean(closest < 1), abs=3e-3)
    assert value("view_factor_enclosed_surface", A_1=4*math.pi, A_2=16*math.pi, pair="outer to itself") == pytest.approx(1 - inner)


def test_every_part_of_a_spheres_inside_gets_its_share():
    x, y, z = rays(400_000, (0, 0, -1), (1, 0, 0), (0, 1, 0))
    reach = -2*z                         # along the ray, from the top of a sphere of radius 1
    for low, high in ((-1, 0.0), (0.2, 0.7)):
        hit = 1 + reach*z                # the height where it lands
        share = value("view_factor_inside_sphere", A_j=2*math.pi*(high - low), r=1)
        assert share == pytest.approx(np.mean((hit > low) & (hit < high)), abs=3e-3)
    assert value("view_factor_inside_sphere", A_j=2*math.pi*9, r=3) == pytest.approx(0.5)


def test_two_spheres_against_the_catalog_and_a_ray_trace():
    """Howell's table C-137 for equal spheres, by the gap between them in
    radii; its three figures agree within 1 %"""
    table = {0.0: 7.62e-2, 0.2: 5.95e-2, 0.4: 4.85e-2, 0.6: 4.05e-2, 1.0: 2.94e-2, 1.4: 2.27e-2, 2.0: 1.61e-2, 3.0: 1.02e-2}
    for gap, listed in table.items():
        assert value("view_factor_spheres", r_i=1, r_j=1, s=2 + gap) == pytest.approx(listed, rel=0.01)
    n = 1_000_000
    c = 1 - 2*np.random.default_rng(2).random(n)
    s = np.sqrt(1 - c*c)
    a, b, k = rays(n, (0, 0, 1), (1, 0, 0), (0, 1, 0))
    x, y, z = a*c + k*s, b, k*c - a*s
    for R, S in ((3, 4.2), (0.5, 1.7)):
        along = -s*x + (S - c)*z
        hits = (along > 0) & (s*s + (S - c)**2 - along**2 < R*R)
        assert value("view_factor_spheres", r_i=1, r_j=R, s=S) == pytest.approx(hits.mean(), abs=1.5e-3)
    assert value("view_factor_spheres", r_i=1, r_j=3, s=4.2) == pytest.approx(9*value("view_factor_spheres", r_i=3, r_j=1, s=4.2), rel=1e-6)
    # far apart, the other's share of all directions
    assert value("view_factor_spheres", r_i=1, r_j=2, s=200) == pytest.approx((2/(2*200))**2, rel=1e-3)


# ------------------------------------------------ angles, and rows of tubes

def test_between_two_angles():
    # a narrow strip facing a parallel plate, by the plates' closed form
    narrow = value("view_factor_2d", w_i=1e-4, w_j=2, a=-0.5, L=0.8, geometry="offset parallel plates")
    edges = [math.degrees(math.atan2(at, 0.8)) for at in (-0.5, 1.5)]
    assert value("view_factor_between_angles", phi_1=edges[0], phi_2=edges[1], source="long strip") == pytest.approx(narrow, rel=1e-3)
    assert value("view_factor_between_angles", phi_1=-90, phi_2=90, source="long strip") == pytest.approx(1)
    # a sphere over a disk, and all the way around
    disk = value("view_factor_sphere", r_j=1.5, h=2, geometry="coaxial disk")
    assert value("view_factor_between_angles", phi_1=0, phi_2=math.degrees(math.atan(0.75)), source="sphere") == pytest.approx(disk, rel=1e-9)
    assert value("view_factor_between_angles", phi_1=0, phi_2=180, source="sphere") == pytest.approx(1)


def rows(**given):
    return value("view_factor_tube_rows", **given)


def test_rows_of_tubes_against_the_catalogs_table():
    """Howell's table C-8: a plane to the first and the second of two rows
    in equilateral triangles, by the pitch over the diameter"""
    for pitch, first, second in ((1.5, 0.8154, 0.1380), (2.0, 0.6576, 0.1953), (3.0, 0.4675, 0.2149), (7.0, 0.2142, 0.1503)):
        given = dict(D=1, S_T=pitch, S_L=pitch*math.sqrt(3)/2, arrangement="staggered")
        assert rows(N=1, rows="row N alone", **given) == pytest.approx(first, abs=6e-5)
        assert rows(N=2, rows="row N alone", **given) == pytest.approx(second, abs=6e-5)


def test_one_row_of_tubes_has_the_closed_form():
    for pitch in (1.0, 1.2, 2, 10):
        closed = 1.0 if pitch == 1 else value("view_factor_2d", D=1, s=pitch, geometry="plane and row of cylinders")
        for arrangement in ("aligned", "staggered"):
            assert rows(D=1, S_T=pitch, S_L=2, N=1, arrangement=arrangement, rows="the first N together") == pytest.approx(closed, abs=1e-6)


@pytest.mark.parametrize("arrangement, shift", [("aligned", 0.0), ("staggered", 0.5)])
def test_rows_of_tubes_against_a_ray_trace(arrangement, shift):
    rng = np.random.default_rng(5)
    n, D, S_T, S_L = 200_000, 0.4, 1.0, 0.9
    start, sine = rng.random(n), 2*rng.random(n) - 1
    cosine = np.sqrt(1 - sine**2)
    free, given = np.ones(n, bool), dict(D=D, S_T=S_T, S_L=S_L, arrangement=arrangement)
    for row in range(4):
        # how far each ray's line passes from the nearest tube's center in this row
        across = start + (0.7 + row*S_L)*sine/cosine - row*shift
        off = np.abs((across + 0.5) % 1 - 0.5)*cosine
        free &= off > D/2
        assert rows(N=row + 1, rows="the first N together", **given) == pytest.approx(1 - free.mean(), abs=4e-3)
    alone = [rows(N=k, rows="row N alone", **given) for k in (1, 2, 3, 4)]
    assert sum(alone) == pytest.approx(rows(N=4, rows="the first N together", **given), rel=1e-9)
    assert alone == sorted(alone, reverse=True)


# --------------------------------------------------------------- the library

def test_what_makes_no_sense_isnt_a_number():
    assert math.isnan(_view_factors.separate_spheres(1, 1.5)) and math.isnan(_view_factors.tube_rows(1.5, 1, 0, 1))
    assert math.isnan(_view_factors.tube_rows(0.5, 1, 0, 1.5)) and _view_factors.tube_rows(0.5, 1, 0, 0) == 0


def test_the_numerical_ones_are_the_same_in_copied_code():
    import kilojoule.symbols as symbols

    space = {}
    exec(_view_factors.CODE, space)
    for given in ((1, 2), (3, 4.2), (0.2, 1.3)):
        assert space["separate_spheres"](*given) == pytest.approx(_view_factors.separate_spheres(*given), rel=1e-12)
    for given in ((0.5, 0.9, 0.5, 2), (0.3, 1.2, 0, 5), (0.5, 1, 0, 0)):
        assert space["tube_rows"](*given) == pytest.approx(_view_factors.tube_rows(*given), rel=1e-12)
    assert not set(symbols.__all__) & {"separate_spheres", "tube_rows"}


def test_they_take_arrays_and_show_in_a_cell():
    found = HT.view_factor_tube_rows(D=Quantity(50, "mm"), S_T=Quantity([75, 100, 150], "mm"), S_L=Quantity(100, "mm"), N=2,
                                     arrangement="staggered", rows="the first N together")
    assert np.all(np.diff(np.asarray(getattr(found, "magnitude", found), dtype=float)) < 0)
    from kilojoule.display import Calculations

    space = dict(kj=kj, A_1=Quantity(1, "m^2"), A_2=Quantity(4, "m^2"))
    shown = Calculations(namespace=space, input_string="F_21 = kj.formulas.view_factor_enclosed_surface(A_1=A_1, A_2=A_2, pair='outer to inner')\n").cell_output
    assert r"\frac{ A_{1} }{ A_{2} }" in shown and float(space["F_21"]) == 0.25


@pytest.mark.parametrize("name", [
    "view_factor_enclosed_surface", "view_factor_inside_sphere", "view_factor_spheres", "view_factor_disks_rings",
    "view_factor_cone", "view_factor_cylinder_sections", "view_factor_cylinder_ring", "cylinder_ring_kernel",
    "view_factor_between_angles", "view_factor_element_sphere", "view_factor_element_cylinder", "view_factor_tube_rows"])
def test_each_has_a_source_a_figure_and_a_way_to_be_found(name):
    formula = getattr(HT, name)
    assert formula.citations and formula.figures and "view factors" in str(formula.applies_to)
    assert name in [found.id for found in F.search("view factor")]
