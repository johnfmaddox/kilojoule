"""Tests for matrices and vectors: how they're shown
on a %%kilojoule line, elements with units of their own, and matrix
equations in the solver."""

import numpy as np
import pytest

import kilojoule
import kilojoule as kj
from kilojoule import Design, Equation, Unknown, params, styles
from kilojoule._tensors._matrix import MixedArray, is_marked
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu "


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _namespace(**values):
    return {
        "kj": kj, "np": np, "Quantity": Quantity, "Unknown": Unknown,
        "mm": Quantity(1, "mm"), "kN": Quantity(1, "kN"), "m": Quantity(1, "m"),
        "K": kj.matrix([[2, -1], [-1, 2]], "kN/mm"), "F": kj.vector([3, 0], "kN"), **values}


def _calc(source, namespace=None, **kwargs):
    return Calculations(namespace=_namespace() if namespace is None else namespace, input_string=source,
                        **{"solve": True, **kwargs})


def _shown(source, namespace=None, **kwargs):
    return " ".join(_calc(source, namespace, **kwargs).cell_output.split())


def _values(quantity, units):
    return pytest.approx(quantity.to(units).magnitude)


def _beam(**more):
    EI, L = Quantity(200, "kN*m^2"), Quantity(2, "m")
    return _namespace(
        K=kj.matrix([[12*EI/L**3, -6*EI/L**2], [-6*EI/L**2, 4*EI/L]]),
        F=kj.vector([Quantity(-5, "kN"), Quantity(0, "kN*m")]), **more)


# ---------------------------------------------------------------- vectors and matrices


def test_a_vector_of_quantities_has_the_first_ones_units():
    F = kj.vector([Quantity(3, "kN"), 0, Quantity(500, "N")])
    assert F.units == Quantity(1, "kN").units
    assert list(F.magnitude) == [3, 0, 0.5]


def test_arithmetic_keeps_a_vector_a_vector():
    K, F = kj.matrix([[2, -1], [-1, 2]], "kN/mm"), kj.vector([3, 0], "kN")
    for result in (2*F, F/2 + F, -F, F.to("N"), K @ F, K.T, kj.inv(K)):
        assert is_marked(result)
    assert not is_marked(Quantity([3, 0], "kN")*2)


def test_a_transpose_keeps_its_units():
    assert kj.matrix([[1, 2], [3, 4]], "kN/mm").T.units == Quantity(1, "kN/mm").units
    with pytest.raises(AttributeError):
        Quantity(1, "m").T


def test_the_matrix_functions_have_units():
    K, F = kj.matrix([[2, -1], [-1, 2]], "kN/mm"), kj.vector([3, 0], "kN")
    assert kj.det(K).to("kN^2/mm^2").magnitude == pytest.approx(3)
    assert kj.norm(F).to("N").magnitude == pytest.approx(3000)
    assert list((kj.inv(K) @ F).to("mm").magnitude) == pytest.approx([2, 1])
    assert list((np.linalg.inv(K) @ F).to("mm").magnitude) == pytest.approx([2, 1])
    assert list(np.linalg.solve(K, F).to("mm").magnitude) == pytest.approx([2, 1])
    moment = kj.cross(kj.vector([0, 1, 0], "m"), kj.vector([2, 0, 0], "kN"))
    assert list(moment.to("kN*m").magnitude) == pytest.approx([0, 0, -2])


@pytest.mark.parametrize("function", [kj.inv, kj.det])
def test_a_function_of_a_square_matrix_says_so(function):
    with pytest.raises(ValueError, match="takes a square matrix, and this is a vector"):
        function(kj.vector([1, 2], "m"))
    with pytest.raises(ValueError, match="this is 1 × 2"):
        function(kj.matrix([[1, 2]], "m"))


@pytest.mark.parametrize("make, message", [
    (lambda: kj.matrix([[1, 2], [3]]), "row"),
    (lambda: kj.vector([[1, 2]]), "matrix"),
    (lambda: kj.matrix([[Quantity(1, "kN"), Quantity(1, "m")], [Quantity(1, "m"), Quantity(1, "m")]]), "units"),
])
def test_a_wrong_array_is_an_error(make, message):
    with pytest.raises((ValueError, TypeError), match=message):
        make()


# ---------------------------------------------------------------- elements with units of their own


def test_elements_with_different_units():
    K, d = _beam()["K"], kj.vector([Quantity(1, "mm"), Quantity(0.001, "rad")])
    assert isinstance(K, MixedArray) and isinstance(d, MixedArray)
    product = K @ d
    assert product[0].to("kN").magnitude == pytest.approx(0, abs=1e-12)
    assert product[1].to("kN*m").magnitude == pytest.approx(0.1)
    back = kj.inv(K) @ product
    assert back[0].to("mm").magnitude == pytest.approx(1)
    assert back[1].to("rad").magnitude == pytest.approx(0.001)


def test_a_matrix_equation_with_elements_in_different_units():
    namespace = _beam()
    output = _shown("K @ d == F\nM = K @ d\n", namespace)
    d = namespace["d"]
    assert d[0].to("m").magnitude == pytest.approx(-1/15)
    assert d[1].to("rad").magnitude == pytest.approx(-0.05)
    assert "\\checkmark" in output and "\\neq" not in output
    assert "as a linear system" in output


# ---------------------------------------------------------------- shown


def test_a_product_is_shown_side_by_side_with_columns():
    output = _shown("d = Quantity(np.array([2, 1]), 'mm')\nP = K @ d\n")
    assert r"\boldsymbol{P} &= \boldsymbol{K} \, \boldsymbol{d}" in output
    assert r"\begin{pmatrix}2\\ 1\end{pmatrix}\ \mathrm{mm}" in output
    assert r"\begin{pmatrix}3.0\\ 0.0\end{pmatrix}\ \mathrm{kN}" in output


def test_a_list_of_values_is_still_a_row():
    output = _shown("T = Quantity([20, 30], 'degC')\n")
    assert r"\begin{pmatrix}20 & 30\end{pmatrix}" in output


def test_a_vector_on_the_left_is_transposed():
    output = _shown("w = d @ K\nU = d @ K @ d\n", _namespace(d=kj.vector([2, 1], "mm")))
    assert r"\boldsymbol{w} &= {\boldsymbol{d}}^{\mathsf{T}} \, \boldsymbol{K}" in output
    # a row times a matrix is a row
    assert r"= \begin{pmatrix}3.0 & 0.0\end{pmatrix}\ \mathrm{kN}" in output
    assert r"{\boldsymbol{d}}^{\mathsf{T}} \, \boldsymbol{K} \, \boldsymbol{d}" in output


def test_the_matrix_functions_are_shown_in_notation():
    output = _shown("K_i = kj.inv(K)\nD = np.linalg.det(K)\nn = kj.norm(F)\ng = kj.dot(F, F)\nK_t = K.T\n")
    for text in (r"{\boldsymbol{K}}^{-1}", r"\left| \boldsymbol{K} \right|", r"\left\lVert \boldsymbol{F} \right\rVert",
                 r"\boldsymbol{F} \cdot \boldsymbol{F}", r"{\boldsymbol{K}}^{\mathsf{T}}"):
        assert text in output


def test_solve_is_shown_as_an_inverse():
    assert r"\boldsymbol{d} &= {\boldsymbol{K}}^{-1} \, \boldsymbol{F}" in _shown("d = np.linalg.solve(K, F)\n")


def test_parentheses_only_where_a_product_needs_them():
    output = _shown("a = 2*K @ F\nb = (K + K) @ F\n")
    assert r"2 \cdot \boldsymbol{K} \, \boldsymbol{F}" in output
    assert r"\left( \boldsymbol{K} + \boldsymbol{K} \right) \, \boldsymbol{F}" in output


def test_a_vector_written_out_shows_its_elements():
    output = _shown("G = kj.vector([2*P, 0*kN])\n", _namespace(P=Quantity(4, "kN")))
    assert r"2 \cdot P" in output.split("=")[1]
    assert r"\begin{pmatrix}8\\ 0\end{pmatrix}\ \mathrm{kN}" in output or "8.0" in output


def test_a_long_vector_is_a_transposed_row():
    output = _shown("v = kj.vector(np.arange(12.), 'mm')\n")
    assert r"11.0\end{pmatrix}^{\mathsf{T}}" in output


@pytest.mark.parametrize("style, K, d", [
    ("bold", r"\boldsymbol{K}", r"\boldsymbol{d}"), ("arrow", r"\boldsymbol{K}", r"\vec{d}"), ("plain", "K", "d")])
def test_the_vectors_setting(style, K, d):
    assert params["display.vectors"] == "bold"
    params["display.vectors"] = style
    output = _shown("P = K @ d\nx = d[1]\n", _namespace(d=kj.vector([2, 1], "mm")))
    assert f"&= {K} \\, {d} \\\\" in output
    # an element is a number: its symbol is plain
    assert "{d}_{ 1 }" in output


@pytest.mark.parametrize("line", [
    "G = [[1, 2], [3, 4]]", "G = [[1, 2], [3]]", "G = (('a', 1), ('b', 2))", "G = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})",
    "G = kj.Cartesian(x, y)", "G = [20, 30]"])
def test_only_an_arrays_symbol_is_bold(line):
    import pandas as pd

    namespace = _namespace(pd=pd, x=kj.Variable("m"), y=kj.Variable("m"))
    assert "boldsymbol" not in _shown(f"{line}\n", namespace) and "boldsymbol" not in _shown("H = G\n", namespace)


def test_the_report_writes_a_vectors_symbol_as_the_lines_do():
    assert r"\boldsymbol{d}}}}$ isn't defined" in _shown("K @ d == F\n", solve=False)
    params["display.vectors"] = "plain"
    assert "**Solved** line 2 for $d$, as a linear system" in _shown("K @ d == F\n")


def test_the_index_start_setting_changes_only_what_is_shown():
    params["display.index_start"] = 1
    namespace = _namespace(d=kj.vector([2, 1], "mm"))
    output = _shown("x = d[0]\ny = K[0, 1]\n", namespace)
    assert "{d}_{ 1 }" in output and "{K}_{ 1,2 }" in output
    assert namespace["x"].to("mm").magnitude == pytest.approx(2)


def test_canceled_matrices():
    namespace = _namespace()
    output = _shown("G = kj.cancel(K) @ kj.cancel(kj.inv(K)) @ F\n", namespace)
    assert r"\cancel{ \boldsymbol{K} } \, \cancel{ {\boldsymbol{K}}^{-1} } \, \boldsymbol{F}" in output
    assert list(namespace["G"].to("kN").magnitude) == [3, 0]


# ---------------------------------------------------------------- the solver


def test_an_undefined_vector_is_solved_for():
    namespace = _namespace()
    output = _shown("K @ d == F\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([2, 1])
    assert namespace["d"].units == Quantity(1, "mm").units and is_marked(namespace["d"])
    assert r"**Solved** line 2 for $\boldsymbol{d}$, as a linear system" in output
    assert r"\checkmark" in output and "**Unknowns**" not in output


@pytest.mark.parametrize("equation", [
    "K @ d + F == 2*F", "K @ d - F == kj.vector([0, 0], 'kN')", "F == K @ d", "2*K @ d == 2*F", "d @ K == F"])
def test_its_units_come_from_the_equations_other_terms(equation):
    namespace = _namespace()
    _calc(equation + "\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([2, 1])


def test_known_and_unknown_elements_on_both_sides():
    # a bar fixed at the left: d_0 is 0 and its force is the reaction
    namespace = _namespace(K=kj.matrix([[2, -1, 0], [-1, 2, -1], [0, -1, 1]], "kN/mm"))
    output = _shown("d = kj.vector([0, Unknown('mm'), Unknown('mm')])\nR_1 = Unknown('kN')\n"
                    "F = kj.vector([R_1, 0, 5*kN])\nK @ d == F\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([0, 5, 10])
    assert namespace["R_1"].to("kN").magnitude == pytest.approx(-5)
    assert list(namespace["F"].to("kN").magnitude) == pytest.approx([-5, 0, 5])
    assert r"for $\boldsymbol{d}$, $\boldsymbol{F}$, $R_{1}$, as a linear system" in output
    assert UNKNOWN not in output.split(r"\boldsymbol{K} \, ", 1)[1]


def test_a_declared_vector_shows_its_elements():
    output = _shown("d = Unknown('mm', size=2)\n", solve=False)
    assert "{d}_{ 0 }" in output and "{d}_{ 1 }" in output and r"\end{pmatrix}\ \mathrm{mm}" in output


def test_a_matrix_unknown():
    namespace = _namespace()
    _calc("X = Unknown('mm/kN', size=(2, 2))\nK @ X == np.eye(2)\n", namespace)
    assert np.allclose((namespace["K"] @ namespace["X"]).to("").magnitude, np.eye(2))


def test_equations_for_elements_and_scalars():
    namespace = _namespace()
    _calc("P = Unknown('kN')\nK @ d == P*kj.vector([1, 0])\nd[0] == 2*mm\n", namespace)
    assert namespace["P"].to("kN").magnitude == pytest.approx(3)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([2, 1])


def test_a_nonlinear_matrix_equation():
    namespace = _namespace()
    output = _shown("d = Unknown('mm', size=2, guess=1)\n"
                    "K @ d + kj.vector([d[0]**3*Quantity(1, 'kN/mm^3'), 0*kN]) == F\n", namespace)
    a, b = namespace["d"].to("mm").magnitude
    assert 2*a - b + a**3 == pytest.approx(3) and 2*b == pytest.approx(a)
    assert "linear system" not in output


def test_a_norm_is_solved_numerically():
    namespace = _namespace()
    output = _shown("d = Unknown('mm', size=2, guess=1)\nd[0] == 2*d[1]\nkj.norm(d) == 5*mm\n", namespace)
    assert kj.norm(namespace["d"]).to("mm").magnitude == pytest.approx(5)
    assert r"for $\boldsymbol{d}$, numerically" in output


def test_more_equations_than_unknowns():
    L = kj.matrix([[1, 2], [3, 4], [5, 7]], "kN/mm")
    namespace = _namespace(L=L)
    output = _shown("L @ d == kj.vector([5, 11, 19], 'kN')\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([1, 2])
    assert r"\neq" not in output
    namespace = _namespace(L=L)
    output = _shown("L @ d == kj.vector([5, 11, 30], 'kN')\n", namespace)
    assert "they disagree" in output and "d" not in namespace


def test_a_singular_matrix_says_so():
    namespace = _namespace(K=kj.matrix([[1, -1], [-1, 1]], "kN/mm"))
    output = _shown("K @ d == F\n", namespace)
    assert r"**Not solved:** line 2 for $\boldsymbol{d}$: its matrix is singular" in output
    assert "d" not in namespace


@pytest.mark.parametrize("declaration, message", [
    ("d = Unknown('mm', size=3)", "it can't be worked out"), ("d = Unknown('kg', size=2)", "units don't match")])
def test_an_equation_that_cannot_hold_says_why(declaration, message):
    output = _shown(declaration + "\nK @ d == F\n")
    assert "**Not used by the solver:** line 3" in output and message in output


def test_a_check_against_a_zero_element_allows_rounding():
    # K d has 1e-16 where F has 0
    K = kj.matrix([[0.1, 0.2], [0.3, -0.1]], "kN/mm")
    d = kj.vector([0.1, 0.3], "mm")
    output = _shown("K @ d == F\n", _namespace(K=K, d=d, F=kj.vector([0.07, 0], "kN")))
    assert r"\checkmark" in output


def test_a_check_that_fails():
    assert r"\neq" in _shown("K @ d == 2*F\n", _namespace(d=kj.vector([2, 1], "mm")))
    beam = _beam(d=kj.vector([Quantity(-1/15, "m"), Quantity(0.05, "rad")]))
    assert r"\neq" in _shown("K @ d == F\n", beam)


# ---------------------------------------------------------------- cells in order


def test_an_earlier_cells_matrix_equation():
    params["solver.solved_lines"] = "in place"
    namespace = _namespace()
    del namespace["F"]
    first = _calc("d = Unknown('mm', size=2)\nF = kj.vector([P, 0*kN])\nK @ d == F\n",
                  {**namespace, "P": Unknown("kN")})
    namespace = first.namespace
    assert UNKNOWN in first.cell_output
    _calc("P == 3*kN\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([2, 1])
    # drawn again with the values, but for the line that declares d
    drawn = first.cell_output.split("\\end{align}", 1)[1]
    assert UNKNOWN not in drawn and r"\checkmark" in drawn


def test_a_cell_run_again_solves_again():
    namespace = _namespace()
    outputs = [_shown("K @ d == F\n", namespace) for _ in range(2)]
    assert outputs[0] == outputs[1]
    namespace["F"] = kj.vector([6, 0], "kN")
    _calc("K @ d == F\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([4, 2])


def test_a_vector_declared_in_an_ordinary_cell():
    namespace = _namespace(d=Unknown("mm", size=2))
    _calc("K @ d == F\n", namespace)
    assert list(namespace["d"].to("mm").magnitude) == pytest.approx([2, 1])


def test_a_solved_vector_is_styled():
    output = _shown("K @ d == F\nx = d[0]\n")
    assert styles.apply("solved", "d") in output
    assert styles.apply("solved", "{d}_{ 0 }") in output


def test_a_table_column_is_not_a_vector():
    from kilojoule.symbols import u

    with pytest.raises(TypeError, match="u is a table's column"):
        _calc("K @ u == F\n", _namespace(u=u))


# ---------------------------------------------------------------- plain Python


def test_kj_solve_with_a_matrix_equation(capsys):
    K, F = kj.matrix([[2, -1], [-1, 2]], "kN/mm"), kj.vector([3, 0], "kN")
    d = Unknown("mm", size=2)
    result = kj.solve("K @ d == F")
    assert list(result["d"].to("mm").magnitude) == pytest.approx([2, 1])
    assert K is not None and F is not None and d is not None


def test_the_optimizer_says_it_cannot_use_one():
    K, F = kj.matrix([[2, -1], [-1, 2]], "kN/mm"), kj.vector([3, 0], "kN")
    A = Design("mm**2", bounds=(1, 10))
    d = Unknown("mm", size=2)
    with pytest.raises(ValueError, match="from a matrix equation"):
        kj.minimize("d[0]", "K*(A/Quantity(1, 'mm**2')) @ d == F")
    assert K is not None and F is not None and A is not None and d is not None


def test_a_matrix_in_a_score_sheet():
    from kilojoule.rubric._plaintext import latex_to_text

    assert latex_to_text(r"{d}^{\mathsf{T}} \, K = \begin{pmatrix}3.0 & 0.0\end{pmatrix}\ \mathrm{kN}") \
        == "dᵀ K = (3.0 0.0) kN"
    assert latex_to_text(r"\left\lVert F \right\rVert") == "‖F‖"
    assert latex_to_text(r"\begin{pmatrix}2 & -1\\ -1 & 2\end{pmatrix}") == "(2 -1; -1 2)"


@pytest.mark.parametrize("vectors, symbol", [("bold", r"\boldsymbol{d}"), ("arrow", r"\vec{d}"), ("plain", "d")])
def test_a_solved_vector_loses_the_mark_of_an_unknown_however_its_symbol_is_shown(vectors, symbol):
    with params.context({"display.vectors": vectors}):
        output = _calc("d = Unknown('mm', size=2)\nK @ d == F").cell_output
    assert "**Solved**" in output and symbol in output
    assert UNKNOWN + symbol + "}" not in output
