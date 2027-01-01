"""Tests for vector calculus: kj.grad, kj.div,
kj.curl and kj.laplacian in Cartesian, cylindrical and spherical
coordinates, derivatives in index notation, and how both are shown on a
%%kilojoule line."""

import logging

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity as Q

x, y, z = (kj.Variable("m", name=name) for name in "xyz")
r = kj.Variable("m", name="r")
theta, phi = kj.Variable("rad", name="theta"), kj.Variable("rad", name="phi")
degrees = kj.Variable("deg", name="degrees")
xy, xyz = kj.Cartesian(x, y), kj.Cartesian(x, y, z)
cyl, sph = kj.Cylindrical(r, theta, z), kj.Spherical(r, theta, phi)
i, j = kj.Index("i j")
R, U, K = Q(1, "m"), Q(1, "m/s"), Q(1, "K")
a = Q(5, "K/m^2")
T = Q(300, "K") + a*x**2 + 2*a*x*y
V = kj.vector([Q(3, "1/s")*x, -Q(3, "1/s")*y])
#: the uniform velocity U in the x direction
UNIFORM = {
    cyl: kj.vector([U*np.cos(theta), -U*np.sin(theta), 0*U]),
    sph: kj.vector([U*np.sin(theta)*np.cos(phi), U*np.cos(theta)*np.cos(phi), -U*np.sin(phi)]),
}


pytestmark = pytest.mark.usefixtures("every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _numbers(value, units, **point):
    """`value` at a point, in `units`"""
    symbols = {str(s): s for item in np.atleast_1d(value.magnitude) for s in getattr(item, "free_symbols", ())}
    items = [getattr(item, "subs", lambda _: item)({symbols[n]: v for n, v in point.items() if n in symbols})
             for item in np.atleast_1d(value.magnitude)]
    found = Q(np.array(items, dtype=float), value.units).to(units).magnitude
    return found if np.ndim(value.magnitude) else found[0]


def _shown(source, **names):
    namespace = {"kj": kj, "np": np, "Quantity": Q, "Unknown": Unknown, "x": x, "y": y, "z": z, "r": r,
                 "theta": theta, "phi": phi, "xy": xy, "xyz": xyz, "cyl": cyl, "sph": sph, "T": T, "V": V, "i": i,
                 "j": j, "X": xy, "k_f": Q(2, "W/m/K"), "R": R, "W": UNIFORM[cyl], "S": UNIFORM[sph], **names}
    for name in [name for name, value in names.items() if value is None]:
        del namespace[name]
    calc = Calculations(namespace=namespace, input_string=source, solve=True)
    return " ".join(calc.cell_output.split()), namespace


# ---------------------------------------------------------------- operators


def test_the_gradient():
    assert np.allclose(_numbers(kj.grad(T, xy), "K/m", x=1, y=2), [30, 10])
    assert np.allclose(_numbers(kj.grad(T, xyz), "K/m", x=1, y=2), [30, 10, 0])


def test_the_divergence_and_the_curl():
    assert kj.div(V, xy).to("1/s").magnitude == 0
    assert kj.div(-Q(2, "W/m/K")*kj.grad(T, xy), xy).to("W/m^3").magnitude == -20
    turning = kj.vector([-Q(2, "1/s")*y, Q(2, "1/s")*x])
    assert np.allclose(kj.curl(turning, xy).to("1/s").magnitude, [0, 0, 4])


def test_the_laplacian():
    assert kj.laplacian(T, xy).to("K/m^2").magnitude == 10
    flow = U*(1 - (r/R)**2)
    assert kj.laplacian(flow, kj.Cylindrical(r)).to("1/m/s").magnitude == -4
    # solutions of Laplace's equation
    assert kj.laplacian(K*np.log(r/R), kj.Cylindrical(r)).magnitude == 0
    assert kj.laplacian(K*R/r, kj.Spherical(r)).magnitude == 0
    assert kj.laplacian(K*(r/R)**2*np.cos(2*theta), cyl).magnitude == 0
    assert kj.laplacian(K*(R/r)**2*np.cos(theta), sph).magnitude == 0


@pytest.mark.parametrize("system", [cyl, sph], ids=["cylindrical", "spherical"])
def test_a_uniform_field_has_no_derivative(system):
    field = UNIFORM[system]
    assert kj.div(field, system).to("1/s").magnitude == 0
    assert np.all(kj.curl(field, system).to("1/s").magnitude == 0)
    assert np.all(kj.laplacian(field, system).to("1/m/s").magnitude == 0)


@pytest.mark.parametrize("system, f", [
    (xyz, K*x*y**2/R**3*np.sin(z/R)), (cyl, K*r*z/R**2*np.sin(theta)), (sph, K*(r/R)**3*np.sin(theta)*np.cos(phi)),
], ids=["cartesian", "cylindrical", "spherical"])
def test_the_curl_of_a_gradient_is_zero_and_its_divergence_the_laplacian(system, f):
    gradient = kj.grad(f, system)
    assert np.all(kj.curl(gradient, system).to("K/m^2").magnitude == 0)
    point = {"x": 0.3, "y": 0.7, "z": 0.4, "r": 0.6, "theta": 0.8, "phi": 0.5}
    assert _numbers(kj.div(gradient, system), "K/m^2", **point) == pytest.approx(
        _numbers(kj.laplacian(f, system), "K/m^2", **point))


@pytest.mark.parametrize("system", [cyl, sph], ids=["cylindrical", "spherical"])
def test_a_curvilinear_operator_agrees_with_the_cartesian_one(system):
    # f = x² z + y, and F = (x y, y z, x² ), in Cartesian coordinates at one point
    at = {"r": 1.3, "theta": 0.7, "z": 0.9, "phi": 0.4}
    c, s = np.cos, np.sin
    if system is cyl:
        px, py, pz = r*c(theta), r*s(theta), z
        numbers = 1.3*c(0.7), 1.3*s(0.7), 0.9
        basis = [[c(theta), s(theta), 0], [-s(theta), c(theta), 0], [0, 0, 1]]
    else:
        px, py, pz = r*s(theta)*c(phi), r*s(theta)*s(phi), r*c(theta)
        numbers = 1.3*s(0.7)*c(0.4), 1.3*s(0.7)*s(0.4), 1.3*c(0.7)
        basis = [[s(theta)*c(phi), s(theta)*s(phi), c(theta)], [c(theta)*c(phi), c(theta)*s(phi), -s(theta)],
                 [-s(phi), c(phi), 0]]
    f = lambda x, y, z: K*(x**2*z/R**3 + y/R)  # noqa: E731
    field = lambda x, y, z: [U*x*y/R**2, U*y*z/R**2, U*x**2/R**2]  # noqa: E731
    there = dict(zip("xyz", numbers))
    assert _numbers(kj.laplacian(f(px, py, pz), system), "K/m^2", **at) == pytest.approx(
        _numbers(kj.laplacian(f(x, y, z), xyz), "K/m^2", **there))
    turned = kj.vector([sum((e*c for e, c in zip(row, field(px, py, pz))), 0*U) for row in basis])
    assert _numbers(kj.div(turned, system), "1/s", **at) == pytest.approx(
        _numbers(kj.div(kj.vector(field(x, y, z)), xyz), "1/s", **there))
    numeric = np.array([[float(getattr(getattr(e, "magnitude", e), "subs", lambda _: e)(
        {v.magnitude: at[str(v.magnitude)] for v in (theta, phi)})) for e in row] for row in basis])
    for operator, units in ((kj.curl, "1/s"), (kj.laplacian, "1/m/s")):
        expected = numeric @ _numbers(operator(kj.vector(field(x, y, z)), xyz), units, **there)
        assert np.allclose(_numbers(operator(turned, system), units, **at), expected)


def test_an_angle_in_degrees_gives_the_same():
    turned = kj.Cylindrical(r, degrees, z)
    f = K*(r/R)**2*np.cos(2*degrees)
    assert kj.laplacian(f, turned).magnitude == 0
    assert np.allclose(_numbers(kj.grad(f, turned), "K/m", r=1, degrees=30),
                       _numbers(kj.grad(K*(r/R)**2*np.cos(2*theta), cyl), "K/m", r=1, theta=np.pi/6))


def test_spherical_coordinates_in_degrees():
    turned = kj.Spherical(r, degrees)
    f = K*(R/r)**2*np.cos(degrees)
    assert _numbers(kj.laplacian(f, turned), "K/m^2", r=1.2, degrees=40) == pytest.approx(0, abs=1e-12)
    other = K*(r/R)*np.cos(degrees)**2
    assert _numbers(kj.laplacian(other, turned), "K/m^2", r=1.2, degrees=40) == pytest.approx(
        _numbers(kj.laplacian(K*(r/R)*np.cos(theta)**2, sph), "K/m^2", r=1.2, theta=np.radians(40)))


def test_a_coordinate_left_out():
    field = kj.vector([U*r/R, -2*U*z/R])
    assert kj.div(field, kj.Cylindrical(r, z=z)).magnitude == 0
    assert np.allclose(kj.curl(kj.vector([U*z/R, 0*U]), kj.Cylindrical(r, z=z)).to("1/s").magnitude, [0, 1, 0])


def test_a_field_in_celsius_has_a_gradient_in_kelvin():
    found = kj.grad(Q(20, "degC") + a*x**2, kj.Cartesian(x))
    assert found.units == Q(1, "K/m").units and _numbers(found, "K/m", x=2) == pytest.approx([20])
    slope = kj.d(Q(20, "degC") + a*x**2)/kj.d(x)
    assert float(slope.to("K/m").magnitude.subs(x.magnitude, 2)) == 20


@pytest.mark.parametrize("make, message", [
    (lambda: kj.grad(T), r"takes the coordinates too, as in xy = kj.Cartesian\(x, y\)"),
    (lambda: kj.grad(T, (x, y)), "the coordinates are kj.Cartesian"),
    (lambda: kj.grad(V, xy), "takes a scalar field. Write a vector's gradient in index notation"),
    (lambda: kj.div(T, xy), "takes a vector field"),
    (lambda: kj.div(V, xyz), "the vector has 2 components and kj.Cartesian"),
    (lambda: kj.Cartesian(R), "x is an independent variable"),
    (lambda: kj.Cartesian(x, x), "each variable once"),
    (lambda: kj.Cartesian(), "takes its variables"),
    (lambda: kj.Cylindrical(theta=theta), "needs its r"),
    (lambda: kj.Cylindrical(r, z), r"theta is an angle.*kj.Cylindrical\(r, z=z\)"),
    (lambda: kj.Spherical(r, phi=phi), "needs its theta"),
    (lambda: cyl[j], "index notation takes Cartesian coordinates"),
])
def test_a_wrong_call_says_why(make, message):
    with pytest.raises((TypeError, ValueError), match=message):
        make()


# ---------------------------------------------------------------- index notation


def test_derivatives_in_index_notation():
    assert np.allclose(_numbers(kj.tensor(kj.d(T)/kj.d(xy[i]), i), "K/m", x=1, y=2), [30, 10])
    assert (kj.d(V[i])/kj.d(xy[i])).to("1/s").magnitude == 0
    assert (kj.d(kj.d(T)/kj.d(xy[j]))/kj.d(xy[j])).to("K/m^2").magnitude == 10
    convective = kj.tensor(V[j]*kj.d(V[i])/kj.d(xy[j]), i)
    assert np.allclose(_numbers(convective, "m/s^2", x=1, y=2), [9, 18])
    sigma = kj.matrix([[a*x*x, a*x*y], [a*x*y, a*y*y]])
    stress = kj.tensor(kj.d(sigma[i, j])/kj.d(xy[j]), i)
    assert np.allclose(_numbers(stress, "K/m", x=1, y=2), [15, 30])
    assert np.allclose(_numbers(kj.div(sigma, xy), "K/m", x=1, y=2), [15, 30])
    with pytest.raises(TypeError, match="a second derivative in index notation"):
        kj.d(T, 2)/kj.d(xy[j])**2


# ---------------------------------------------------------------- at a point


def test_a_field_at_a_point():
    q = kj.grad(T, xy)
    assert np.allclose(kj.at(q, x=Q(100, "cm"), y=Q(2, "m")).to("K/m").magnitude, [30, 10])
    assert kj.at(T, x=Q(1, "m"), y=Q(2, "m")).to("K").magnitude == 325
    assert not hasattr(kj.at(T, x=Q(1, "m"), y=Q(2, "m")).magnitude, "free_symbols")


def test_a_field_at_arrays_of_points():
    X, Y = np.meshgrid([0.0, 1.0, 2.0], [0.0, 2.0])
    temperatures = kj.at(T, x=Q(X, "m"), y=Q(Y, "m"))
    assert temperatures.shape == (2, 3) and temperatures[1, 1].to("K").magnitude == 325
    assert kj.at(kj.grad(T, xy), x=Q(X, "m"), y=Q(1, "m")).shape == (2, 2, 3)
    with pytest.raises(TypeError, match="y has none"):
        kj.at(T, x=Q(X, "m"))


# ---------------------------------------------------------------- shown


@pytest.mark.parametrize("source, expected", [
    ("g = kj.grad(T, xy)", r"\nabla T"),
    ("q = -k_f*kj.grad(T, xy)", r"-k_{f} \, \nabla T"),
    ("e = kj.div(V, xy)", r"\nabla \cdot \boldsymbol{V}"),
    ("e = kj.div(2*V, xy)", r"\nabla \cdot \left( 2 \cdot \boldsymbol{V} \right)"),
    ("w = kj.curl(V, xy)", r"\nabla \times \boldsymbol{V}"),
    ("L = kj.laplacian(T, xy)", r"\nabla^{2} T"),
    ("L = kj.div(kj.grad(T, xy), xy)", r"\nabla \cdot \nabla T"),
    ("g = kj.grad(kj.div(V, xy), xy)", r"\nabla \left( \nabla \cdot \boldsymbol{V} \right)"),
    ("w = kj.curl(kj.curl(V, xy), xyz)", r"\nabla \times \left( \nabla \times \boldsymbol{V} \right)"),
    ("D = V @ kj.grad(T, xy)", r"\boldsymbol{V} \cdot \nabla T"),
    ("D = kj.grad(T, xy) @ V", r"\left( \nabla T \right) \cdot \boldsymbol{V}"),
    ("e = kj.div(V, xy)**2", r"\left( \nabla \cdot \boldsymbol{V} \right)"),
])
def test_the_operators_are_shown(source, expected):
    assert expected in _shown(source + "\n")[0]


def test_an_expression_of_the_coordinates_is_shown_with_its_units():
    output, _ = _shown("f = T + 0*T\ng = kj.grad(T, xy)\n")
    assert r"\left( 5 x^{2} + 10 x y + 300 \right)\ \mathrm{K}" in output
    assert r"\begin{pmatrix}10 x + 10 y\\ 10 x\end{pmatrix}\ \frac{\mathrm{K}}{\mathrm{m}}" in output


def test_coordinates_are_shown():
    output, _ = _shown("c = kj.Cylindrical(r, z=z)\n")
    assert r"\text{cylindrical coordinates}\ \left( r,\ z \right)" in output


@pytest.mark.parametrize("source, expected", [
    ("g = kj.grad(T, xy)", r"\dfrac{ \partial T }{ \partial x } \\[4pt] \dfrac{ \partial T }{ \partial y }"),
    ("e = kj.div(V, xy)",
     r"\frac{ \partial {V}_{x} }{ \partial x } + \frac{ \partial {V}_{y} }{ \partial y }"),
    ("e = kj.div(W, cyl)",
     r"\frac{1}{r} \frac{ \partial }{ \partial r } \left( r \, {W}_{r} \right) + "
     r"\frac{1}{r} \frac{ \partial {W}_{\theta} }{ \partial \theta } + \frac{ \partial {W}_{z} }{ \partial z }"),
    ("L = kj.laplacian(T_1, kj.Spherical(r))",
     r"\frac{1}{r^{2}} \frac{ \mathrm{d} }{ \mathrm{d} r } "
     r"\left( r^{2} \, \frac{ \mathrm{d} T_{1} }{ \mathrm{d} r } \right)"),
    ("w = kj.curl(V, xy)",
     r"\begin{pmatrix}0 \\[4pt] 0 \\[4pt] \dfrac{ \partial {V}_{y} }{ \partial x } - "
     r"\dfrac{ \partial {V}_{x} }{ \partial y }\end{pmatrix}"),
    ("w = kj.curl(S, sph)", r"\dfrac{1}{r \sin \theta} \dfrac{ \partial }{ \partial \theta } "
                            r"\left( \sin \theta \, {S}_{\phi} \right)"),
    ("m = 3*kj.div(V, xy)", r"3 \cdot \left[ \frac{ \partial {V}_{x} }"),
    ("e = kj.div(-k_f*kj.grad(T, xy), xy)",
     r"\frac{ \partial }{ \partial x } \left( -k_{f} \, \frac{ \partial T }{ \partial x } \right)"),
])
def test_expand_writes_an_operator_out(source, expected):
    output, _ = _shown(f"{source}  #[expand]\n", T_1=K*R/r)
    assert expected in output, output


def test_expand_an_equation():
    output, _ = _shown("kj.div(V, xy) == 0  #[expand]\n")
    assert r"{ \partial y } &= 0 \\" in output and output.endswith(r"\checkmark \end{align}")


def test_expand_another_line_warns(caplog):
    with caplog.at_level(logging.WARNING):
        _shown("q = 2*3  #[expand]\n")
    assert "kj.grad" in caplog.text


def test_index_notation_is_shown_and_written_out():
    output, _ = _shown("A[i] = V[j]*kj.d(V[i])/kj.d(X[j])  #[expand]\n")
    assert r"{V}_{ j } \, \frac{ \partial {V}_{ i } }{ \partial {X}_{ j } }" in output
    assert (r"{V}_{ 0 } \cdot \frac{ \partial {V}_{ 0 } }{ \partial x } + "
            r"{V}_{ 1 } \cdot \frac{ \partial {V}_{ 0 } }{ \partial y }") in output


# ---------------------------------------------------------------- solved


def test_a_field_of_one_coordinate_is_solved():
    source = ("qdot = Quantity(1000, 'W/m^3')\nT_1 = Unknown('degC', of=r)\nc = kj.Cylindrical(r)\n"
              "R_o = Quantity(10, 'cm')\nk_f*kj.laplacian(T_1, c) + qdot == 0  #[expand]\n"
              "kj.at(r*kj.d(T_1)/kj.d(r), r=0) == 0\nT_1(R_o) == Quantity(20, 'degC')\n"
              "q = -k_f*kj.grad(T_1, c)\n")
    output, namespace = _shown(source)
    assert namespace["T_1"](0*R).to("degC").magnitude == pytest.approx(21.25)
    assert _numbers(namespace["q"], "W/m^2", r=0.1) == pytest.approx([50])
    assert r"k_{f} \, \nabla^{2} " in output


def test_an_undefined_field_is_a_function_of_the_coordinates():
    output, _ = _shown("kj.laplacian(T_1, xy) == 0\n")
    assert "is an unknown function of $x$ and $y$" in output
    assert ("its partial differential equation needs 4 conditions and has none: one at each end of $x$, for every $y$, and "
            "one at each end of $y$, for every $x$") in output
