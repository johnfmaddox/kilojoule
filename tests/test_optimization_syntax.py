"""Tests for the optimizer's syntax, apart from its searches
(test_optimizer.py): what a notebook writes for it, and how mistakes in it
are reported. ``Design(units, bounds=, values=, guess=)``; ``maximize``,
``minimize``, ``target`` and ``tradeoff``; limits (``x >= 0.88``
statements); and the ``#[plot]`` and ``#[table]`` markers."""

import logging
import warnings

import numpy as np
import pytest

import kilojoule
from kilojoule import Design, Unknown, maximize, minimize, target, tradeoff
from kilojoule._optimize import OUTSIDE_NOTE
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

OUTSIDE = "searches only in a %%kilojoule cell"


@pytest.fixture(autouse=True)
def _fresh():
    unknowns.reset()
    yield
    unknowns.reset()


def _namespace(**values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "Design": Design, "maximize": maximize,
                 "minimize": minimize, "target": target, "tradeoff": tradeoff}
    namespace.update(values)
    return namespace


def _calc(source, **values):
    return Calculations(namespace=_namespace(**values), input_string=source)


# ------------------------------------------------------------- Design(...)


def test_a_range_is_kept_in_the_design_variables_units():
    T = Design("degC", bounds=(0.01, 10), guess=4)
    declared = unknowns.declaration(T)
    assert declared.design and declared.values is None
    assert declared.low.to("K").magnitude == pytest.approx(273.16)
    assert declared.high.to("K").magnitude == pytest.approx(283.15)
    assert declared.guess.to("K").magnitude == pytest.approx(277.15)
    assert unknowns.is_design(T)


def test_values_are_kept_in_the_design_variables_units():
    D = Design("in", values=[0.5, Quantity(19.05, "mm"), 1])
    values = unknowns.declaration(D).values
    assert [v.to("in").magnitude for v in values] == pytest.approx([0.5, 0.75, 1])
    assert all(str(v.units) == "in" for v in values)


@pytest.mark.parametrize("given", [range(1, 4), np.array([1.0, 2.0, 3.0]), (1, 2, 3)])
def test_values_take_any_list(given):
    assert [float(v) for v in unknowns.declaration(Design(values=given)).values] == [1, 2, 3]


def test_an_array_quantity_gives_its_values():
    p = Design("kPa", values=Quantity(np.array([1.0, 2.0]), "bar"))
    assert [v.magnitude for v in unknowns.declaration(p).values] == pytest.approx([100, 200])


def test_values_with_no_units_can_be_names():
    fluid = Design(values=["R134a", "R1234yf"])
    assert unknowns.declaration(fluid).values == ("R134a", "R1234yf")
    # with or without a regenerator: tried one by one, as names are
    assert unknowns.declaration(Design(values=[False, True])).values == (False, True)


def test_a_design_variable_is_an_unknown():
    r_p = Design(bounds=(2, 30))
    assert unknowns.is_unknown(r_p) and unknowns.is_unknown(2 * r_p)
    assert unknowns.is_design(r_p) and not unknowns.is_design(2 * r_p)
    assert not unknowns.is_design(Unknown(bounds=(2, 30)))
    assert not unknowns.is_design(3)


@pytest.mark.parametrize("kwargs, error, message", [
    ({}, TypeError, r"takes a range, bounds=\(low, high\), or a list"),
    ({"bounds": (0, 1), "values": [0, 1]}, TypeError, "not both"),
    ({"bounds": (0, None)}, ValueError, "needs both ends"),
    ({"bounds": (None, 1)}, ValueError, "needs both ends"),
    ({"bounds": (1, 0)}, ValueError, "must be below"),
    ({"bounds": (0, 1), "guess": 2}, ValueError, "outside bounds"),
    ({"values": [0, 1], "guess": 0}, TypeError, "takes none"),
    ({"values": 5}, TypeError, "takes a list"),
    ({"values": "abc"}, TypeError, "takes a list"),
    ({"values": [5]}, ValueError, "at least two"),
    ({"values": []}, ValueError, "at least two"),
    ({"values": [1, 2, 1]}, ValueError, "lists 1 twice"),
    ({"values": [1, "a"]}, TypeError, "mixes numbers and 'a'"),
    ({"values": [1, float("inf")]}, ValueError, "must be finite"),
])
def test_a_design_variable_is_checked(kwargs, error, message):
    with pytest.raises(error, match=message):
        Design(**kwargs)


def test_values_with_units_are_checked_against_them():
    with pytest.raises(TypeError, match="doesn't convert to kPa"):
        Design("kPa", values=[1, Quantity(2, "kg")])
    with pytest.raises(TypeError, match="mixes numbers"):
        Design("kPa", values=["a", "b"])
    with pytest.raises(ValueError, match="twice"):
        Design("kPa", values=[100, Quantity(1, "bar")])
    with pytest.raises(TypeError, match="has no units"):
        Design(values=Quantity(np.array([1.0, 2.0]), "bar"))


# --------------------------------------------- maximize, minimize, target


def test_each_call_warns_and_changes_nothing():
    # maximize, minimize, target and tradeoff search only in %%kilojoule
    r_p = Design(bounds=(2, 30))
    work = Quantity(1, "kJ") * r_p
    for call, note in ((lambda: maximize(work), OUTSIDE), (lambda: minimize(work, over=[r_p]), OUTSIDE),
                       (lambda: target(work, Quantity(5, "kJ")), OUTSIDE),
                       (lambda: tradeoff(maximize=work, minimize=r_p, points=5), OUTSIDE)):
        with pytest.warns(UserWarning, match=note):
            assert call() is None


def test_the_warning_is_at_the_notebooks_line():
    r_p = Design(bounds=(2, 30))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        maximize(2 * r_p)
    assert caught[0].filename == __file__
    assert str(caught[0].message) == f"maximize: {OUTSIDE_NOTE}"


def test_kilojoules_minimize_says_it_isnt_scipys():
    with pytest.raises(TypeError, match=r"this is kiloJoule's minimize\. scipy's.*scipy\.optimize\.minimize"):
        _calc("minimize(lambda x: x**2)")
    with pytest.raises(TypeError, match="not a function"):
        _calc("maximize(np.sin)", np=np)
    # in plain Python a function is an objective (tests/test_plain.py)
    for scipys in ((lambda v: v**2, 1.0), (lambda x: x**2,)):
        with pytest.raises(TypeError) as caught:
            minimize(*scipys)
        assert "scipy.optimize.minimize" in caught.value.__notes__[-1]
    with pytest.raises(TypeError, match="arguments aren't known"):
        maximize(max)


@pytest.mark.parametrize("objective, error, message", [
    (5, ValueError, "has a value, 5, so it doesn't depend on a design variable"),
    (Quantity(3, "kJ"), ValueError, "has a value"),
    (True, TypeError, "not a comparison"),
    (np.array([1.0, 2.0]), TypeError, "one value, not an array"),
    ([1, 2], TypeError, "takes a number or a quantity"),
])
def test_the_objective_is_checked(objective, error, message):
    with pytest.raises(error, match=message):
        maximize(objective)


def test_a_name_in_quotes_is_for_plain_python():
    with pytest.raises(TypeError, match=r"not its name in quotes: maximize\(eta_th\)"):
        _calc("maximize('eta_th')")


def test_a_comparison_with_an_unknown_is_not_an_objective():
    x = Design(bounds=(0, 1))
    with pytest.raises(TypeError, match="not a comparison"):
        maximize(x >= 0.5)


def test_over_takes_design_variables():
    r_p, n = Design(bounds=(2, 30)), Design(values=[1, 2])
    with pytest.warns(UserWarning, match=OUTSIDE):
        maximize(r_p * n, over=[r_p, n])
    with pytest.warns(UserWarning, match=OUTSIDE):
        maximize(r_p * n, over=r_p)
    with pytest.raises(TypeError, match=r"over= takes design variables, declared with Design"):
        maximize(r_p * n, over=[2 * r_p])
    with pytest.raises(TypeError, match="over= takes design variables"):
        maximize(r_p * n, over=[Unknown(bounds=(0, 1))])
    with pytest.raises(ValueError, match="lists no design variables"):
        maximize(r_p * n, over=[])


@pytest.mark.parametrize("value, error, message", [
    (50, TypeError, r"has no units, but the objective is in kPa: give them, as in Quantity\(50, 'kPa'\)"),
    (Quantity(50, "kg"), TypeError, "doesn't convert to the objective's units"),
    ("50 kPa", TypeError, "must be a number or a quantity"),
    (Quantity(np.array([1.0, 2.0]), "kPa"), TypeError, "one value"),
])
def test_a_targets_value_is_checked(value, error, message):
    dp = Quantity(1, "kPa") * Design(bounds=(0.5, 2))
    with pytest.raises(error, match=message):
        target(dp, value)


def test_a_target_converts_units():
    dp = Quantity(1, "kPa") * Design(bounds=(0.5, 2))
    with pytest.warns(UserWarning, match=OUTSIDE):
        target(dp, Quantity(0.5, "bar"))
    with pytest.warns(UserWarning, match=OUTSIDE):
        target(Design(bounds=(0, 1)), 0.5)  # no units, a plain number
    with pytest.raises(TypeError, match="doesn't convert"):
        target(Design(bounds=(0, 1)), Quantity(1, "kPa"))


@pytest.mark.parametrize("tol, error, message", [
    (0, ValueError, "must be positive"),
    (-0.1, ValueError, "must be positive"),
    ("1%", TypeError, "tol= takes a fraction"),
    (Quantity(1, "kg"), TypeError, "doesn't convert to the objective's units"),
])
def test_a_targets_tolerance_is_checked(tol, error, message):
    dp = Quantity(1, "kPa") * Design(bounds=(0.5, 2))
    with pytest.raises(error, match=message):
        target(dp, Quantity(50, "kPa"), tol=tol)


def test_a_targets_tolerance_is_a_fraction_or_in_its_units():
    dp = Quantity(1, "kPa") * Design(bounds=(0.5, 2))
    for tol in (1e-3, Quantity(0.5, "kPa"), Quantity(0.005, "bar")):
        with pytest.warns(UserWarning, match=OUTSIDE):
            target(dp, Quantity(50, "kPa"), tol=tol)


@pytest.mark.parametrize("value", [Quantity(50, "degC"), Quantity(120, "degF"), Quantity(320, "K")])
def test_a_temperature_targets_tolerance_is_in_degrees(value):
    T = Quantity(1, "K") * Design(bounds=(300, 340))
    for tol in (0.01, 1, Quantity(0.01, "")):
        with pytest.raises(TypeError, match=r"how many degrees off still counts as met, as in tol=Quantity\(1, '"):
            target(T, value, tol=tol)
    with pytest.warns(UserWarning, match=OUTSIDE):
        target(T, value, tol=Quantity(1, "degC"))


def test_a_temperature_differences_tolerance_may_be_a_fraction():
    Delta_T = Quantity(1, "delta_degC") * Design(bounds=(5, 20))
    with pytest.warns(UserWarning, match=OUTSIDE):
        target(Delta_T, Quantity(10, "delta_degC"), tol=0.01)


# ---------------------------------------------------------------- tradeoff


def test_a_tradeoff_needs_two_objectives():
    r_p = Design(bounds=(2, 30))
    with pytest.raises(ValueError, match="has 1 objective: a trade-off is between at least two"):
        tradeoff(maximize=r_p)
    with pytest.raises(ValueError, match="has 0 objectives"):
        tradeoff()
    with pytest.warns(UserWarning, match=OUTSIDE):
        tradeoff(maximize=[r_p, 2 * r_p])


def test_a_tradeoff_takes_targets_as_pairs():
    r_p = Design(bounds=(2, 30))
    with pytest.warns(UserWarning, match=OUTSIDE):
        tradeoff(minimize=r_p, target=(3 * r_p, 10))
    with pytest.warns(UserWarning, match=OUTSIDE):
        tradeoff(target=[(3 * r_p, 10), (r_p, 5)])
    with pytest.raises(TypeError, match=r"takes a pair, \(objective, value\), or a list of pairs"):
        tradeoff(minimize=r_p, target=3 * r_p)
    with pytest.raises(TypeError, match="has no units"):
        tradeoff(minimize=r_p, target=(Quantity(1, "kPa") * r_p, 10))


@pytest.mark.parametrize("points", [1, 2.5, True, "5"])
def test_points_is_checked(points):
    r_p = Design(bounds=(2, 30))
    with pytest.raises(ValueError, match="points= takes a whole number, at least 2"):
        tradeoff(maximize=r_p, minimize=2 * r_p, points=points)


def test_the_names_are_reached_through_kj():
    # kj.maximize: API names, not bare ones, so scipy's minimize
    # and kiloJoule's don't replace each other
    for name in ("Design", "maximize", "minimize", "target", "tradeoff"):
        assert hasattr(kilojoule, name) and name not in kilojoule.__all__


# ----------------------------------------------------------- in showcalc


CYCLE = (
    "r_p = Design(bounds=(2, 30))\n"
    "n = Design(values=[0, 1, 2])\n"
    "p_2 = r_p*p_1\n"
    "W = p_2*n\n"
)


def test_showcalc_lists_design_variables():
    output = _calc(CYCLE, p_1=Quantity(100, "kPa")).cell_output
    assert r"${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r_{p}}}}$ is a design variable on line 2; no units; between $2$ and $30$" in output
    assert "is a design variable on line 3; no units; one of $0$, $1$, $2$" in output
    assert "Unknown('units')" not in output


DESIGN = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu %s}}}"
UNKNOWN = r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu %s}}}"


def test_design_variables_are_in_the_design_style():
    output = _calc(CYCLE, p_1=Quantity(100, "kPa")).cell_output
    # the line that declares it, and the lines that use it
    assert DESIGN % "r_{p}" + r" &=  {??}" in output
    assert UNKNOWN % "p_{2}" + " &=   " + DESIGN % "r_{p}" + r"  \cdot  p_{1}" in output
    assert UNKNOWN % "W" + " &=   " + UNKNOWN % "p_{2}" + r"  \cdot  " + DESIGN % "n" in output
    # the closing list, where a line depends on one
    assert "depends on $" + DESIGN % "n" + "$ and $" + UNKNOWN % "p_{2}" + "$" in output
    assert UNKNOWN % "r_{p}" not in output and DESIGN % "p_{2}" not in output


def test_a_design_variables_line_gives_its_units():
    output = _calc("D = Design('in', values=[1, 2, 4])\n").cell_output
    assert DESIGN % "D" + r" &=  {??}\ \mathrm{in}" in output


def test_a_substituted_form_keeps_the_design_style():
    output = _calc("r_p = Design(bounds=(2, 30))\np_2 = r_p*p_1 #[show=sn]\n", p_1=Quantity(100, "kPa")).cell_output
    assert output.count(DESIGN % "r_{p}") >= 3  # its line, the symbolic form and the substituted one


def test_an_unknown_with_bounds_isnt_a_design_variable():
    output = _calc("T = Unknown('K', bounds=(300, 400))\nh = 2*T\n").cell_output
    assert UNKNOWN % "T" + r" &=  {?}" in output
    assert "purple" not in output


def test_the_design_style_is_a_setting():
    from kilojoule import Style, params

    with params.context(styles={"design": {"color": "teal", "decoration": "double underline"}}):
        output = _calc(CYCLE, p_1=Quantity(100, "kPa")).cell_output
    assert r"{\color{teal}{\underline{\underline{r_{p}}}}}" in output and "diamond" not in output
    with params.context(styles={"design": None}):
        output = _calc(CYCLE, p_1=Quantity(100, "kPa")).cell_output
    assert r"$r_{p}$ is a design variable" in output
    assert params["styles.design"] == kilojoule.styles.DEFAULTS["design"]


def test_many_values_are_shortened_in_the_list():
    output = _calc("D = Design('in', values=range(1, 11))\n").cell_output
    assert "one of 10 values: " in output and "…" in output


def test_showcalc_runs_the_calls_with_the_cells_unknowns():
    # tradeoff first: maximize gives W a value
    source = CYCLE + "front = tradeoff(maximize=W, minimize=r_p, points=3)\nmaximize(W, over=[r_p, n])\n"
    namespace = _namespace(p_1=Quantity(100, "kPa"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = Calculations(namespace=namespace, input_string=source).cell_output
    assert not [w for w in caught if OUTSIDE in str(w.message)]
    # the searches ran (tests/test_optimizer.py)
    assert "**Trade-off** between $W$ (maximized)" in output
    assert "**Maximized** $W$" in output
    assert "wasn't run" not in output
    assert isinstance(namespace["front"], kilojoule.Front)
    assert "front" not in unknowns.registry(namespace).entries


def test_showcalc_raises_a_calls_error_with_its_line():
    with pytest.raises(TypeError, match="over= takes design variables") as raised:
        _calc(CYCLE + "maximize(W, over=[p_2])\n", p_1=Quantity(100, "kPa"))
    assert any("6\tmaximize(W, over=[p_2])" in note for note in raised.value.__notes__)


def test_strict_mode_still_raises_for_an_undefined_objective():
    with pytest.raises(NameError):
        Calculations(namespace=_namespace(), input_string="maximize(eta)\n", strict=True)


# ------------------------------------------------------------------ limits


def test_a_limit_that_holds_is_checked():
    output = _calc("x_4 >= 0.88\n", x_4=0.9).cell_output
    assert r"x_{4} &\ge 0.88" in output and r"0.9 &\ge 0.88 \quad \checkmark" in output


def test_a_limit_that_fails_says_by_how_much():
    output = _calc("x_4 >= 0.88\n", x_4=0.85).cell_output
    assert r"0.85 &\ngeq 0.88 \qquad \left( \text{fails by } 0.03 \right)" in output


@pytest.mark.parametrize("source, shown", [
    ("x < 1\n", r"0.5 &< 1 \quad \checkmark"),
    ("x <= 0.5\n", r"0.5 &\le 0.5 \quad \checkmark"),
    ("x > 1\n", r"0.5 &\ngtr 1"),
    ("x < 0.5\n", r"0.5 &\nless 0.5 \qquad \text{(the sides are equal)}"),
])
def test_each_kind_of_limit(source, shown):
    assert shown in _calc(source, x=0.5).cell_output


def test_a_chain_of_limits():
    output = _calc("0 <= x <= 1\n", x=0.5).cell_output
    assert r"0 &\le x \le 1" in output and r"0 &\le 0.5 \le 1 \quad \checkmark" in output
    assert r"0 &\le 1.5 \nleq 1" in _calc("0 <= x <= 1\n", x=1.5).cell_output


def test_a_limit_met_with_equality_isnt_failed_by_rounding():
    assert r"\checkmark" in _calc("a + b <= 0.3\n", a=0.1, b=0.2).cell_output


def test_a_limit_converts_units():
    output = _calc("T_3 <= Quantity(600, 'degC')\n", T_3=Quantity(800, "K")).cell_output
    assert r"\checkmark" in output
    output = _calc("T_3 <= Quantity(500, 'degC')\n", T_3=Quantity(800, "K")).cell_output
    assert r"\nleq" in output and r"\text{fails by }" in output


def test_a_limit_between_different_dimensions_says_so():
    output = _calc("p <= Quantity(5, 'kg')\n", p=Quantity(1, "kPa")).cell_output
    assert "different dimensions" in output


def test_a_limit_with_unknowns_is_shown_not_checked():
    output = _calc(CYCLE + "W >= Quantity(3, 'kPa')\n", p_1=Quantity(100, "kPa")).cell_output
    assert r"{\color{gray}{{{}^{{\color{#E07A2F}{\bullet}}}\mkern-1mu W}}} &\ge 3\ \mathrm{kPa}" in output
    assert "wasn't run" not in output


def test_a_limit_takes_a_label():
    output = _calc("x <= 1  #[eq:quality]\n", x=0.5).cell_output
    assert r"\tag{1}" in output


def test_a_limit_in_a_loop_is_checked_in_each_pass():
    output = _calc("for i in range(3):\n    i <= 1\n").cell_output
    assert output.count(r"\checkmark") == 2 and output.count(r"\nleq") == 1


def test_a_comparison_that_isnt_a_limit_is_still_an_expression():
    assert "True" in _calc("x != 1\n", x=0.5).cell_output


# ------------------------------------------------------ #[plot], #[table]


def test_plot_and_table_are_kept_on_an_optimizers_line(caplog):
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _calc(CYCLE + "maximize(W)  #[plot table]\n", p_1=Quantity(100, "kPa"))
    assert "apply only" not in caplog.text


def test_plot_and_table_elsewhere_warn(caplog):
    with caplog.at_level(logging.WARNING):
        _calc("a = 2  #[plot]\nb = 3  #[table]\n")
    assert caplog.text.count("`plot` and `table` apply only to an optimizer's call") == 2


def test_plot_and_table_are_marker_options():
    from kilojoule._markers import parse_marker

    marker = parse_marker("[3 plot table]")
    assert marker.kind == "points" and marker.plot and marker.table
    assert parse_marker("[plot]").has_options


def test_method_is_checked():
    r_p = Design(bounds=(2, 30))
    with pytest.raises(ValueError, match="method= takes one of 'auto', 'symbolic', 'numeric', not 'fast'"):
        maximize(2 * r_p, method="fast")
    with pytest.raises(TypeError, match="method= takes one of"):
        minimize(2 * r_p, method=1)
    with pytest.warns(UserWarning, match=OUTSIDE):
        target(2 * r_p, 10, method="numeric")


def test_maximizes_tol_is_checked():
    r_p = Design(bounds=(2, 30))
    work = Quantity(1, "kJ") * r_p
    with pytest.raises(ValueError, match="maximize: tol= must be positive"):
        maximize(work, tol=-1)
    with pytest.raises(TypeError, match="minimize: tol= takes a fraction of the optimum"):
        minimize(work, tol="1%")
    with pytest.raises(TypeError, match="maximize: tol=1 kPa doesn't convert to the objective's units"):
        maximize(work, tol=Quantity(1, "kPa"))
    with pytest.warns(UserWarning, match=OUTSIDE):
        maximize(work, tol=Quantity(0.1, "kJ"))
