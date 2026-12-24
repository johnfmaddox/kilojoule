"""Tests for unknown functions and their derivatives (roadmap feature 4,
step 5, D100–D103): ``kj.Variable``, ``Unknown(units, of=t)``,
``kj.d(T)/kj.d(t)``, ``T(t_0)`` and ``kj.at(f, x=a)``, in plain Python and
in ``%%showcalc``."""

import pytest
import sympy

import kilojoule as kj
from kilojoule import params, styles
from kilojoule._showcalc import calculus, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

UNKNOWN = r"{\color{red}{\underline{"


@pytest.fixture(autouse=True)
def _fresh():
    params.reset(user_file=False)
    unknowns.reset()
    yield
    unknowns.reset()
    params.reset(user_file=False)


def _mug(**more):
    """ME325 Ex1.1c, coffee in a travel mug"""
    namespace = {"kj": kj, "Quantity": Quantity, "Unknown": kj.Unknown,
                 "m": Quantity(0.35, "kg"), "c_p": Quantity(4.18, "kJ/kg/K"), "UA": Quantity(1.2, "W/K"),
                 "T_inf": Quantity(20, "degC"), "T_0": Quantity(85, "degC"), "t_0": Quantity(0, "min")}
    namespace.update(more)
    return namespace


MUG = '''t = kj.Variable("min")
T = Unknown("degC", of=t)
m*c_p*kj.d(T)/kj.d(t) == -UA*(T - T_inf)
T(t_0) == T_0
'''


# ---------------------------------------------------------------- plain Python


def test_a_variable_is_a_quantity_and_not_an_unknown():
    t = kj.Variable("min")
    assert t.units == Quantity(1, "min").units
    assert calculus.is_variable(t) and not unknowns.is_unknown(t)


def test_an_unknown_function_is_an_unknown_quantity_it_can_be_called():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    assert unknowns.is_unknown(T) and calculus.is_function(T)
    assert T.units == Quantity(1, "K").units  # an absolute temperature, shown in degC
    at = T(Quantity(1, "hr"))
    assert unknowns.is_unknown(at) and not calculus.is_function(at)
    assert at.magnitude.args == (60,)  # in the variable's units


def test_a_notebooks_own_sympy_function_is_never_an_unknown():
    t = sympy.Symbol("t")
    assert not unknowns.is_unknown(sympy.Function("T")(t))


def test_a_derivative_has_the_units_of_its_quotient():
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    rate = Quantity(0.35, "kg")*Quantity(4.18, "kJ/kg/K")*kj.d(T)/kj.d(t)
    assert rate.dimensionality == Quantity(1, "W").dimensionality
    assert isinstance(rate.magnitude.atoms(sympy.Derivative).pop(), sympy.Derivative)
    x = kj.Variable("m")
    Tx = kj.Unknown("K", of=x)
    second = kj.d(Tx, 2)/kj.d(x)**2
    assert second.units == Quantity(1, "K/m**2").units
    assert second.magnitude == sympy.Derivative(calculus.applied(Tx), (calculus.applied(Tx).args[0], 2))


def test_a_derivative_at_a_point():
    x = kj.Variable("m")
    T = kj.Unknown("K", of=x)
    slope = kj.at(kj.d(T)/kj.d(x), x=Quantity(0, "m"))
    assert isinstance(slope.magnitude, sympy.Subs)


@pytest.mark.parametrize("wrong, message", [
    (lambda t, T: kj.d(T) + 1, "divided by another"),
    (lambda t, T: T(3), "takes a value of"),
    (lambda t, T: T(Quantity(3, "m")), "takes a value of"),
    (lambda t, T: (2*T)(Quantity(0, "min")), "only an unknown function itself"),
    (lambda t, T: kj.Unknown("K", of=5), "independent variable"),
    (lambda t, T: kj.d(T, 2)/kj.d(t), "the orders differ"),
    (lambda t, T: kj.d(T, 0), "whole number"),
])
def test_what_is_written_wrongly_says_how_to_write_it(wrong, message):
    t = kj.Variable("min")
    T = kj.Unknown("degC", of=t)
    with pytest.raises(TypeError, match=message):
        wrong(t, T)


def test_kj_d_and_at_are_not_in_the_star_import():
    import kilojoule.symbols

    for name in ("d", "at", "Variable"):
        assert name not in kj.__all__ and name not in kilojoule.symbols.__all__


# ---------------------------------------------------------------- %%showcalc


def test_a_cell_shows_the_variable_the_function_and_the_equations():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=MUG).cell_output
    assert r"t &=  \text{variable}\ \left[ \mathrm{min} \right]" in output
    assert r"\text{unknown function of}\ t\ \left[ \mathrm{{}^{\circ}C} \right]" in output
    unknown_T = styles.apply("unknown", "T")
    assert (r"m  \cdot  c_{p}   \cdot  \frac{ \mathrm{d} " + unknown_T + r" }{ \mathrm{d} t }") in output
    assert unknown_T + r"\left( t_{0} \right) &= T_{0}" in output
    assert "is an unknown function of $t$, declared on line 3" in output
    # the variable is named after its target
    assert str(namespace["t"].magnitude) == "t"


def test_the_equations_are_kept_for_the_solver():
    namespace = _mug()
    Calculations(namespace=namespace, input_string=MUG)
    registry = unknowns.registry(namespace)
    assert [rel.line for rel in registry.relations] == [4, 5]
    assert all(rel.variables == ("T",) for rel in registry.relations)


def test_the_algebraic_solver_leaves_an_unknown_function_alone():
    namespace = _mug()
    output = Calculations(namespace=namespace, input_string=MUG, solve=True).cell_output
    assert "**Solved**" not in output and "T" not in namespace
