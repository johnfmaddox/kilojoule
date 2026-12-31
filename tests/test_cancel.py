"""``cancel(x)`` in a calculation: struck through on a
``%%kilojoule`` line, and left out of what runs"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity, cancel
from kilojoule.display import Calculations


def _squeezed(text):
    return text.replace("\\ ", "").replace(" ", "")


def _run(source, **values):
    """The namespace after a cell, and its output without spaces"""
    options = values.pop("options", {})
    namespace = {"Quantity": Quantity, "kj": kj, "a": Quantity(5, "kW"), "b": Quantity(3, "kW"),
                 "V": Quantity(2, "m^3"), **values}
    return namespace, _squeezed(Calculations(namespace=namespace, input_string=source, **options).cell_output)


def _is(value, number, units=""):
    value = value if isinstance(value, Quantity) else Quantity(value)
    return value.units == Quantity(1, units).units and value.magnitude == pytest.approx(number)


# ---------------------------------------------------------- plain Python


@pytest.mark.parametrize("term, given", [
    (lambda a, b: a + cancel(b), (5, "kW")),
    (lambda a, b: cancel(b) + a, (5, "kW")),
    (lambda a, b: a - cancel(b), (5, "kW")),
    (lambda a, b: cancel(b) - a, (-5, "kW")),
    (lambda a, b: a*cancel(b), (5, "kW")),
    (lambda a, b: cancel(b)*a, (5, "kW")),
    (lambda a, b: a/cancel(b), (5, "kW")),
    (lambda a, b: cancel(b)/a, (0.2, "1/kW")),
    (lambda a, b: a + cancel(b)*cancel(a)/cancel(b)**2, (5, "kW")),
    (lambda a, b: cancel(a)*b/(cancel(a)*a), (0.6, "")),
    (lambda a, b: a - cancel(b, Quantity(1, "kW"), "given"), (4, "kW")),
    (lambda a, b: a**cancel(b), (5, "kW")),
    (lambda a, b: a + cancel(b).to("W"), (5, "kW")),
    (lambda a, b: sum([cancel(b), a, a]), (10, "kW")),
])
def test_a_canceled_term_in_plain_python(term, given):
    assert _is(term(Quantity(5, "kW"), Quantity(3, "kW")), *given)


def test_a_canceled_term_with_numbers_arrays_and_in_place():
    assert 2 - cancel(1) == 2 and cancel(1) - 2 == -2 and np.float64(2)*cancel(3) == 2.0
    assert ((np.array([1, 2]) + cancel(3)) == [1, 2]).all()
    assert ((Quantity([1, 2], "m")/cancel(3)).magnitude == [1, 2]).all()
    assert _is(Quantity(20, "degC") + cancel(1), 20, "degC")
    x = Quantity(1, "m")
    x += cancel(2)
    x -= cancel(2)
    x *= cancel(2)
    x /= cancel(2)
    assert _is(x, 1, "m")
    grown = Quantity(np.array([1.0, 2.0]), "m")
    grown += cancel(2)
    grown *= cancel(2)
    assert (grown.magnitude == [1, 2]).all()


def test_cancel_gives_the_value():
    assert cancel(3, 0) == 0 and cancel(3, 2, "given") == 2
    for wrong in [(3, 0, 1), (3, "a", "b"), (3, 0, "a", "b")]:
        with pytest.raises(TypeError, match=r"^cancel\(\.\.\.\) is written cancel\(x\)"):
            cancel(*wrong)


def test_cancel_is_exported():
    import kilojoule.symbols

    assert "cancel" in kj.__all__ and kilojoule.symbols.cancel is kj.cancel is cancel


# ------------------------------------------------------ %%kilojoule lines


@pytest.mark.parametrize("right, number, units, symbolic, numeric", [
    ("a + cancel(b)", 5, "kW", r"a+\cancel{b}", None),
    ("a + cancel(KE_1) - cancel(W, 0, 'rigid')", 5, "kW",
     r"a+\cancel{\mathrm{KE}_{1}}-\underset{\text{rigid}}{\overset{0}{\cancel{W}}}", r"5\mathrm{kW}-0"),
    ("cancel(b)/V", 0.5, "1/m^3", r"\frac{\cancel{b}}{V}", r"\frac{1}{2\mathrm{m}^{3}}"),
    ("cancel(b)*a/(cancel(b)*V)", 2.5, "kW/m^3", r"\frac{\cancel{b}\cdota}{\cancel{b}\cdotV}",
     r"\frac{5\mathrm{kW}}{2\mathrm{m}^{3}}"),
    ("a - cancel(b, 'small')", 5, "kW", r"a-\underset{\text{small}}{\cancel{b}}", None),
    ("a + kj.cancel(b)", 5, "kW", r"a+\cancel{b}", None),
    ("a*cancel(V)**2", 5, "kW", r"a\cdot{\cancel{V}}^{2}", None),
    ("(a + cancel(b)).to('W')", 5000, "W", r"a+\cancel{b}", None),
    ("a + cancel(d(E)/d(t))", 5, "kW", r"a+\cancel{\frac{\mathrm{d}E}{\mathrm{d}t}}", None),
])
def test_a_canceled_term_in_a_calculation(right, number, units, symbolic, numeric):
    names, output = _run(f"y = {right}\n")
    assert _is(names["y"], number, units)
    assert f"y&={symbolic}" in output
    if numeric is not None:
        assert f"&={numeric}" in output
    # what's canceled isn't an unknown
    assert "Unknowns" not in output and "KE_1" not in names


def test_the_same_value_as_in_plain_python():
    for right in ["a + cancel(b)", "a*cancel(b) - cancel(a)*b", "cancel(b)/V", "a/cancel(b)**2", "V**cancel(b)"]:
        names, _ = _run(f"y = {right}\n")
        assert names["y"] == eval(right, {"cancel": cancel, **{n: names[n] for n in "abV"}})


def test_an_augmented_assignment():
    names, output = _run("a += cancel(b)\na -= cancel(b, Quantity(1, 'kW'))\n")
    assert _is(names["a"], 4, "kW")
    assert r"a&=a+\cancel{b}=5\mathrm{kW}" in output and r"\overset{1\mathrm{kW}}{\cancel{b}}" in output


def test_a_side_canceled_whole():
    # nothing is left of the right side, so it's 0, whatever was canceled
    for right in ["cancel(b)", "-cancel(a*b)", "cancel(a)*cancel(b)", "cancel(b).to('W')", "cancel(undefined)"]:
        names, output = _run(f"y = {right}\n")
        assert names["y"] == 0 and "\\cancel{" in output and "Unknowns" not in output
    names, output = _run("y = cancel(b)\n")
    assert r"y&=\cancel{b}=0" in output
    names, output = _run("y = cancel(b, 0)\n")
    assert names["y"] == 0 and r"y&=\overset{0}{\cancel{b}}=0" in output
    _, output = _run("cancel(b) == a - Quantity(5, 'kW')\n")
    assert r"\cancel{b}&=a-" in output and r"\checkmark" in output


def test_an_errors_note_has_the_line_as_written():
    with pytest.raises(Exception) as error:
        _run("y = a + V + cancel(b)\n")
    assert any("y = a + V + cancel(b)" in note for note in error.value.__notes__)


def test_unknowns_outside_a_canceled_term():
    names, output = _run("y = z_1 + cancel(z_2)\n")
    assert r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1muz_{1}}}}+\cancel{z_{2}}" in output
    listed = output.split("Unknowns")[1]
    assert "z_{1}" in listed and "z_{2}" not in listed


def test_the_solver_leaves_canceled_terms_out():
    names, output = _run("cancel(d(E_cv)/d(t)) == a - Qdot_out - cancel(Wdot)\n", options={"solve": True})
    assert _is(names["Qdot_out"], 5, "kW") and "Wdot" not in names
    assert r"\cancel{\frac{\mathrm{d}" in output
    names, _ = _run("W_1 = Q_1 + cancel(KE)\nW_1 == Quantity(4, 'kJ')\n", options={"solve": True})
    assert _is(names["Q_1"], 4, "kJ")


def test_kj_solve_leaves_canceled_terms_out():
    Q_5 = Quantity(6, "kJ")
    found = kj.solve("cancel(dE, 0, 'steady') == Q_5 - W_5 + cancel(KE_5)")
    assert _is(found["W_5"], 6, "kJ") and list(found) == ["W_5"]
    assert r"\cancel" in found._repr_markdown_()


def test_loops_and_ifs():
    names, output = _run("for i in range(3):\n    a = a + cancel(b*i) + V*0/V*b\n")
    assert _is(names["a"], 5, "kW") and r"a+\cancel{b\cdoti}" in output
    names, output = _run("for i in range(3):\n    y = a + cancel(KE_1)\n")  # KE_1 isn't defined
    assert _is(names["y"], 5, "kW") and "Unknowns" not in output
    names, output = _run("if a > b:\n    y = a - cancel(b)\n")
    assert _is(names["y"], 5, "kW") and r"y&=a-\cancel{b}" in output
    # in a condition or a function it's called, as in plain Python
    names, _ = _run("def f(x):\n    return x + cancel(b)\nif a > cancel(b, b):\n    y = f(a)\n", cancel=cancel)
    assert _is(names["y"], 5, "kW")


def test_markers():
    _, output = _run("y = a + cancel(b)  #[tex.symbolic='s_1']\n")
    assert r"y&=s_1" in output and r"\cancel" not in output
    _, output = _run("y = a + cancel(b)  #[box, show=sr]\n")
    assert r"a+\cancel{b}=\boxed{" in output


def test_a_formula_with_a_canceled_term():
    call = ("kj.formulas.reynolds_number(V=Quantity(2, 'm/s'), D=Quantity(3, 'm'), nu=Quantity(4, 'm^2/s'))")
    names, output = _run(f"y = {call} + cancel(b)\n")
    assert _is(names["y"], 1.5) and r"}+\cancel{b}" in output and "Reynoldsnumber" in output
    names, output = _run(f"y = 3 + cancel({call})\n")
    assert names["y"] == 3 and r"3+\cancel{\frac{" in output
    # one in its arguments: the call as written
    names, output = _run(f"y = {call.replace('D=', 'D=cancel(b)*')}\n")
    assert _is(names["y"], 1.5) and r"\cancel{b}" in output


def test_a_notebooks_own_cancel():
    names, output = _run("y = a*cancel\n", cancel=3)
    assert _is(names["y"], 15, "kW")
    names, output = _run("y = cancel(4)\n", cancel=lambda x: 2*x)
    assert names["y"] == 8 and r"\cancel" not in output
    names, output = _run("y = a + kj.cancel(b)\n", cancel=lambda x: 2*x)
    assert _is(names["y"], 5, "kW") and r"\cancel{b}" in output


def test_a_cancel_written_wrong():
    with pytest.raises(TypeError, match=r"^cancel\(\.\.\.\) is written"):
        _run("y = a + cancel(b, 1, 2)\n")
