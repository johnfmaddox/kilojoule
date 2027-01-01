"""Tests for index notation: kj.Index,
kj.tensor, the Kronecker delta and the permutation symbol, in plain Python
and on a %%kilojoule line."""

import logging

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Equation, Unknown, params, styles
from kilojoule._tensors._index import Indexed
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "
i, j, k, l, p = kj.Index("i j k l p")
delta, epsilon = kj.kronecker, kj.levi_civita


pytestmark = pytest.mark.usefixtures("every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


@pytest.fixture
def sigma():
    return kj.tensor([[80, 30, 0], [30, 40, 0], [0, 0, 0]], "MPa")


@pytest.fixture
def n():
    return kj.vector([0.6, 0.8, 0])


def _namespace(**values):
    return {"kj": kj, "np": np, "Quantity": Quantity, "Unknown": Unknown, "i": i, "j": j, "k": k,
            "sigma": kj.tensor([[80, 30], [30, 40]], "MPa"), "n": kj.vector([0.6, 0.8]),
            "K": kj.matrix([[2, -1], [-1, 2]], "kN/mm"), "F": kj.vector([3, 0], "kN"),
            "mm": Quantity(1, "mm"), **values}


def _shown(source, namespace=None, **kwargs):
    calc = Calculations(namespace=_namespace() if namespace is None else namespace, input_string=source,
                        **{"solve": True, **kwargs})
    return " ".join(calc.cell_output.split())


def _numbers(array, units=""):
    return array.to(units).magnitude


# ---------------------------------------------------------------- indices


def test_indices_are_named():
    assert repr(i) == "i" and kj.Index("i") == i and i != j
    assert kj.Index("a, b") == (kj.Index("a"), kj.Index("b"))
    with pytest.raises(TypeError, match="takes names"):
        kj.Index(3)
    with pytest.raises(ValueError, match="isn't a name"):
        kj.Index("i 2")


# ---------------------------------------------------------------- products


def test_a_repeated_index_is_summed(sigma, n):
    assert np.allclose(_numbers(kj.tensor(sigma[i, j]*n[j], i), "MPa"), [72, 50, 0])
    assert (sigma[k, k]).to("MPa").magnitude == 120
    assert (sigma[i, j]*sigma[i, j]).to("MPa^2").magnitude == 80**2 + 2*30**2 + 40**2
    assert (sigma[i, j]*n[i]*n[j]).to("MPa").magnitude == pytest.approx(83.2)


def test_an_expression_with_no_index_left_is_a_quantity(sigma):
    assert isinstance(sigma[k, k]/3, Quantity)
    assert isinstance(sigma[i, j], Indexed)


def test_the_order_of_the_indices_is_the_arrays(sigma):
    a = kj.tensor([[1, 2], [3, 4]])
    assert np.allclose(_numbers(kj.tensor(a[i, j], j, i)), [[1, 3], [2, 4]])
    b = kj.tensor([[0, 1], [0, 0]])
    assert np.allclose(_numbers(kj.tensor(a[i, j]*b[j, k], i, k)), a.magnitude @ b.magnitude)
    # a_ij + a_ji
    assert np.allclose(_numbers(kj.tensor(a[i, j] + a[j, i], i, j)), [[2, 5], [5, 8]])


def test_a_number_in_a_subscript(sigma, n):
    assert np.allclose(_numbers(kj.tensor(sigma[i, 0], i), "MPa"), [80, 30, 0])
    assert (sigma[0, i]*n[i]).to("MPa").magnitude == pytest.approx(72)


def test_the_kronecker_delta(sigma):
    assert delta[0, 0] == 1 and delta[0, 1] == 0 and delta[i, i] == 3
    assert (delta[i, j]*sigma[i, j]).to("MPa").magnitude == 120
    same = delta[i, j]*sigma[j, k]
    assert same.indices == ("i", "k") and np.allclose(same.array.magnitude, sigma.magnitude)
    deviatoric = kj.tensor(sigma[i, j] - sigma[k, k]/3*delta[i, j], i, j)
    assert np.allclose(_numbers(deviatoric, "MPa"), [[40, 30, 0], [30, 0, 0], [0, 0, -40]])


def test_the_delta_takes_the_size_of_what_it_is_with():
    plane = kj.tensor([[80, 30], [30, 40]], "MPa")
    assert np.allclose(_numbers(kj.tensor(plane[i, j] - plane[k, k]/2*delta[i, j], i, j), "MPa"),
                       [[20, 30], [30, -20]])
    assert np.allclose(_numbers(kj.tensor(plane[k, k]/2*delta[i, j] - plane[i, j], i, j), "MPa"),
                       [[-20, -30], [-30, 20]])


def test_the_permutation_symbol():
    a, b = kj.vector([1, 2, 3], "m"), kj.vector([4, 5, 6], "N")
    assert np.allclose(_numbers(kj.tensor(epsilon[i, j, k]*a[j]*b[k], i), "N*m"), _numbers(kj.cross(a, b), "N*m"))
    assert epsilon[0, 1, 2] == 1 and epsilon[1, 0, 2] == -1 and epsilon[0, 0, 2] == 0
    assert epsilon[i, j, k]*epsilon[i, j, k] == 6
    # the epsilon-delta identity
    left = kj.tensor(epsilon[i, j, k]*epsilon[i, l, p], j, k, l, p)
    right = kj.tensor(delta[j, l]*delta[k, p] - delta[j, p]*delta[k, l], j, k, l, p)
    assert np.allclose(left.magnitude, right.magnitude)


def test_hookes_law_with_a_tensor_of_four_dimensions():
    E, nu = Quantity(200, "GPa"), 0.3
    lam, mu = E*nu/((1 + nu)*(1 - 2*nu)), E/(2*(1 + nu))
    strain = kj.tensor([[1e-3, 2e-4, 0], [2e-4, -3e-4, 0], [0, 0, 0]])
    C = kj.tensor(lam*delta[i, j]*delta[k, l] + mu*(delta[i, k]*delta[j, l] + delta[i, l]*delta[j, k]), i, j, k, l)
    assert C.shape == (3, 3, 3, 3)
    a = kj.tensor(C[i, j, k, l]*strain[k, l], i, j)
    b = kj.tensor(2*mu*strain[i, j] + lam*strain[k, k]*delta[i, j], i, j)
    assert np.allclose(_numbers(a, "MPa"), _numbers(b, "MPa"))
    assert a[0, 0].to("MPa").magnitude == pytest.approx(234.615, abs=1e-2)


def test_elements_with_units_of_their_own():
    kN, m = Quantity(1, "kN"), Quantity(1, "m")
    K = kj.matrix([[1*kN/m, 2*kN], [2*kN, 3*kN*m]])
    d = kj.vector([Quantity(1, "mm"), Quantity(0.01, "rad")])
    found, matrix = kj.tensor(K[i, j]*d[j], i), K @ d
    for a, b in zip(found, matrix):
        assert a.to(b.units).magnitude == pytest.approx(b.magnitude)
    assert (d[i]*K[i, j]*d[j]).to("kN*mm").magnitude == pytest.approx((d @ K @ d).to("kN*mm").magnitude)


def test_a_tensor_of_three_dimensions():
    T = kj.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "m")
    assert T.shape == (2, 2, 2) and T[1, 0, 1].to("m").magnitude == 6
    with pytest.raises(ValueError, match="different lengths"):
        kj.tensor([[[1, 2]], [[1]]])


def test_assigning_to_an_index_fills_an_array(sigma, n):
    t = kj.vector([0, 0, 0], "MPa")
    t[i] = sigma[i, j]*n[j]
    assert np.allclose(_numbers(t, "MPa"), [72, 50, 0])


# ---------------------------------------------------------------- what's wrong


@pytest.mark.parametrize("make, message", [
    (lambda s, n: s[i], "gives 1 index"),
    (lambda s, n: s[i, j] + n[i], "one has i and j, the other i"),
    (lambda s, n: s[i, j] + 1, "one has i and j, the other none"),
    (lambda s, n: s*n[i], "give the array its indices too"),
    (lambda s, n: s[i, j]**2, r"write the product, a\[i\]\*a\[i\]"),
    (lambda s, n: s[i, j]/n[j], "no division by a vector"),
    (lambda s, n: np.eye(3)[i, j], r"make it a tensor first, A = kj.tensor\(A\)"),
    (lambda s, n: kj.tensor(s[i, j]*n[j], j), "left side's indices are j, and the right side's free indices i"),
    (lambda s, n: kj.tensor(s[i, j]), "say which index is which dimension"),
    (lambda s, n: s[i, j]*kj.vector([1, 2])[j], "index j takes 3 values in one term and 2"),
    (lambda s, n: delta[i], "takes two indices"),
])
def test_a_wrong_expression_says_why(sigma, n, make, message):
    with pytest.raises((IndexError, TypeError, ValueError), match=message):
        make(sigma, n)


# ---------------------------------------------------------------- on a line


def test_an_assignment_defines_the_array():
    namespace = _namespace()
    output = _shown("t[i] = sigma[i, j]*n[j]\n", namespace)
    assert np.allclose(_numbers(namespace["t"], "MPa"), [72, 50])
    assert r"{t}_{ i } &= {\sigma}_{ i j } \, {n}_{ j }" in output
    # the values, with their indices
    assert r"\end{pmatrix}_{ i j }\ \mathrm{MPa} \, \begin{pmatrix}0.6\\ 0.8\end{pmatrix}_{ j }" in output
    assert r"\begin{pmatrix}72.0\\ 50.0\end{pmatrix}_{ i }\ \mathrm{MPa}" in output


def test_a_line_run_again_replaces_the_array():
    namespace = _namespace(t=kj.vector([1, 2, 3], "m"))
    _shown("t[i] = sigma[i, j]*n[j]\n", namespace)
    assert np.allclose(_numbers(namespace["t"], "MPa"), [72, 50])


def test_a_scalar_result():
    namespace = _namespace()
    output = _shown("sigma_m = sigma[k, k]/2\n", namespace)
    assert namespace["sigma_m"].to("MPa").magnitude == 60
    assert r"\frac{ {\sigma}_{ k k } }{ 2 }" in output


def test_the_delta_and_the_permutation_symbol_are_shown():
    output = _shown("delta = kj.kronecker\ns_1[i, j] = sigma[i, j] - sigma[k, k]/2*delta[i, j]\n"
                    "r = kj.vector([0, 1, 0], 'm')\nM[i] = kj.levi_civita[i, j, k]*r[j]*r[k]\n")
    assert r"\cdot {\delta}_{ i j }" in output and r"{\varepsilon}_{ i j k } \, {r}_{ j }" in output


def test_declaring_an_index_shows_nothing():
    namespace = _namespace()
    output = _shown("a, b = kj.Index('a b')\ndelta = kj.kronecker\nt[a] = sigma[a, b]*n[b]\n", namespace)
    assert "Index" not in output and "ronecker" not in output and output.count(r"\begin{align}") == 1


def test_an_index_of_more_than_one_letter_has_commas():
    output = _shown("q, m_1 = kj.Index('rho m_1')\nt[q] = sigma[q, m_1]*n[m_1]\n")
    assert r"{t}_{ \rho }" in output and r"{\sigma}_{ \rho,m_{1} }" in output


def test_a_loop_and_an_if():
    namespace = _namespace()
    _shown("for c in range(3):\n    t[i] = c*sigma[i, j]*n[j]\nif True:\n    s[i] = 2*t[i]\n", namespace)
    assert np.allclose(_numbers(namespace["s"], "MPa"), [288, 200])


def test_kj_tensor_is_shown_as_its_expression():
    assert r"\boldsymbol{t} &= {\sigma}_{ i j } \, {n}_{ j }" in _shown("t = kj.tensor(sigma[i, j]*n[j], i)\n")


@pytest.mark.parametrize("line, message", [
    ("t = sigma[i, j]*n[j]", r"write t\[i\] = \.\.\. for the whole array"),
    ("t[i] = sigma[i, j]*n[i]", "left side's indices are i, and the right side's free indices j"),
    ("q = n[j]*n[j]*n[j]", "the index j is in one term 3 times"),
    ("t[i, 0] = sigma[i, j]*n[j]", "a kj.Index in every place"),
    ("t[i, i] = sigma[i, j]*n[j]", "an index can be on the left side once"),
])
def test_a_wrong_line_says_why(line, message):
    with pytest.raises((TypeError, ValueError), match=message) as error:
        _shown(line + "\n")
    assert line in "".join(error.value.__notes__)


def test_a_table_column_is_not_replaced():
    from kilojoule.symbols import T

    with pytest.raises(TypeError, match="T is a table's column"):
        _shown("T[i] = sigma[i, j]*n[j]\n", _namespace(T=T))


# ---------------------------------------------------------------- equations


def test_a_check():
    namespace = _namespace()
    assert r"\checkmark" in _shown("t = sigma @ n\nsigma[i, j]*n[j] == t[i]\n", namespace)
    assert r"\checkmark" in _shown("sigma[i, j] == sigma[j, i]\n", namespace)
    assert r"\neq" in _shown("sigma[i, j]*n[j] == 2*t[i]\n", namespace)


def test_a_check_against_a_zero_allows_rounding():
    K, d = kj.matrix([[0.1, 0.2], [0.3, -0.1]], "kN/mm"), kj.vector([0.1, 0.3], "mm")
    output = _shown("K[i, j]*d[j] == F[i]\n", _namespace(K=K, d=d, F=kj.vector([0.07, 0], "kN")))
    assert r"\checkmark" in output


@pytest.mark.parametrize("before", ["", "d = Unknown('mm', size=2)\n"])
def test_an_equation_is_solved(before):
    namespace = _namespace()
    output = _shown(before + "K[i, j]*d[j] == F[i]\n", namespace)
    assert np.allclose(_numbers(namespace["d"], "mm"), [2, 1])
    assert r"for $\boldsymbol{d}$, as a linear system" in output
    assert styles.apply("solved", "{d}_{ j }") in output


def test_an_undefined_arrays_units_come_from_the_other_terms():
    namespace = _namespace()
    _shown("K[i, j]*d[j] - 2*F[i] == 0\n", namespace)
    assert np.allclose(_numbers(namespace["d"], "mm"), [4, 2])


def test_an_array_that_depends_on_an_unknown():
    namespace = _namespace()
    output = _shown("d = Unknown('mm', size=2)\nP[i] = K[i, j]*d[j]\nP[i] == F[i]\n", namespace)
    assert np.allclose(_numbers(namespace["P"], "kN"), [3, 0]) and np.allclose(_numbers(namespace["d"], "mm"), [2, 1])
    assert r"lines 3 and 4 for $\boldsymbol{P}$, $\boldsymbol{d}$" in output
    # drawn again with the solved values
    assert UNKNOWN + "{P}" not in output and r"= \begin{pmatrix}3.0\\ 0.0\end{pmatrix}_{ i }\ \mathrm{kN}" in output


def test_a_line_written_out_is_drawn_again():
    output = _shown("d = Unknown('mm', size=2)\nP[i] = K[i, j]*d[j]  #[expand]\nP[i] == F[i]\n")
    assert r"\cdot 2.0\ \mathrm{mm}" in output


def test_an_undefined_array_of_unknown_size_is_shown_as_an_unknown():
    output = _shown("t[i] = tau[i, j]*n[j]\n")
    assert UNKNOWN + r"{\tau}_{ i j }" in output and r"\tau}}}$ isn't defined" in output
    assert r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu t}}}$ (line 2) depends on $" in output


def test_an_undefined_vector_with_units_of_its_own_for_each_element():
    kN, m = Quantity(1, "kN"), Quantity(1, "m")
    namespace = _namespace(K=kj.matrix([[4*kN/m, 1*kN], [1*kN, 3*kN*m]]), R=kj.vector([5*kN, 2*kN*m]))
    _shown("K[i, j]*u[j] == R[i]\n", namespace)
    assert namespace["u"][0].to("m").magnitude == pytest.approx(13/11)
    assert namespace["u"][1].to("").magnitude == pytest.approx(3/11)


def test_a_tensor_is_shown_as_a_matrix():
    output = _shown("A = kj.tensor([[1, 2], [3, 4]], 'MPa')\n")
    assert output == (r"\begin{align} \boldsymbol{A} &= \begin{pmatrix}1.0 & 2.0\\ 3.0 & 4.0\end{pmatrix}\ \mathrm{MPa} "
                      r"\end{align}")
    assert r"\begin{pmatrix}a & 0 \\ 0 & 2 \cdot a \end{pmatrix}" in _shown(
        "a = 3\nA = kj.tensor([[a, 0], [0, 2*a]], 'MPa')\n")


def test_a_result_of_three_dimensions_is_its_symbol():
    output = _shown("B[i, j, k] = sigma[i, j]*n[k]\n")
    assert output.count("{B}_{ i j k }") == 1
    output = _shown("B = kj.tensor([[[1, 2], [3, 4]], [[1, 2], [3, 4]]], 'MPa')\n")
    assert r"B &= \left[ 2 \times 2 \times 2\text{ array} \right]\ \mathrm{MPa}" in output


def test_kj_solve_takes_index_notation():
    K, F = _namespace()["K"], _namespace()["F"]
    d = Unknown("mm", size=2)
    assert np.allclose(_numbers(kj.solve("K[i, j]*d[j] = F[i]")["d"], "mm"), [2, 1])
    assert K is not None and F is not None and d is not None


# ---------------------------------------------------------------- written out


def test_expand_writes_the_sums_out():
    output = _shown("t[i] = sigma[i, j]*n[j]  #[expand]\n")
    assert (r"{t}_{ 0 } &= {\sigma}_{ 0,0 } \cdot {n}_{ 0 } + {\sigma}_{ 0,1 } \cdot {n}_{ 1 }") in output
    assert r"30.0\ \mathrm{MPa} \cdot 0.6 + 40.0\ \mathrm{MPa} \cdot 0.8 = 50.0\ \mathrm{MPa}" in output


def test_expand_leaves_out_what_is_zero():
    params["display.index_start"] = 1
    output = _shown("r = kj.vector([0, 1, 0], 'm')\nG = kj.vector([2, 0, 0], 'kN')\n"
                    "M[i] = kj.levi_civita[i, j, k]*r[j]*G[k]  #[expand show=s]\n")
    assert r"{M}_{ 1 } &= {r}_{ 2 } \cdot {G}_{ 3 } - {r}_{ 3 } \cdot {G}_{ 2 }" in output
    output = _shown("s_1[i, j] = sigma[i, j] - sigma[k, k]/2*kj.kronecker[i, j]  #[expand show=s]\n")
    assert r"_{ 1,2 } &= {\sigma}_{ 1,2 }\\" in output


def test_expand_an_equation():
    output = _shown("K[i, j]*d[j] == F[i]  #[expand]\n")
    assert r"{K}_{ 1,0 } \cdot" in output and r"&= {F}_{ 1 }" in output


def test_expand_on_another_line_warns(caplog):
    with caplog.at_level(logging.WARNING):
        _shown("q = 2*3  #[expand]\n")
    assert "and this isn't one" in caplog.text


def test_expand_a_line_too_long_to_read(caplog):
    namespace = _namespace(C=kj.tensor(np.ones((3, 3, 3, 3))), e=kj.tensor(np.ones((3, 3))))
    with caplog.at_level(logging.WARNING):
        output = _shown("s[i, j] = C[i, j, k, l]*e[k, l]  #[expand]\n", {**namespace, "l": l})
    assert "more than 100 terms" not in caplog.text and output.count("&=") > 9
    with caplog.at_level(logging.WARNING):
        _shown("q = C[i, j, k, l]*C[i, j, k, l]*e[a, b]*e[a, b]  #[expand]\n",
               {**namespace, "l": l, "a": kj.Index("a"), "b": kj.Index("b")})
    assert "more than 100 terms" in caplog.text


def test_an_equation_object():
    equation = Equation("t[i] = sigma[i, j]*n[j]", hide=True)
    assert r"{\sigma}_{ i j }" in equation.markdown()


def test_a_rubric_and_a_student_version_keep_the_line():
    from kilojoule.assignments._student import _options_text
    from kilojoule._markers import scan_options
    from kilojoule.rubric._plaintext import latex_to_text

    options, problems = scan_options("t[i] = sigma[i, j]*n[j]  #[expand box]\n")
    assert not problems and options[0].expand and options[0].box
    assert "expand" in _options_text(options[0])
    assert latex_to_text(r"\begin{pmatrix}72.0\\ 50.0\end{pmatrix}_{ i }\ \mathrm{MPa}") == "(72.0; 50.0)_i MPa"


def test_a_rubric_items_value_is_the_array():
    calc = Calculations(namespace=_namespace(), input_string="t[i] = sigma[i, j]*n[j]  #[3]\n", solve=True)
    ((target, value, _),) = calc._marked_values[0]
    assert target.id == "t" and np.allclose(_numbers(value, "MPa"), [72, 50])
