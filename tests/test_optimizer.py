"""Tests for the optimizer: ``maximize`` and
``minimize`` over design variables in a ``%%kilojoule`` cell, through the
cell's equations and earlier cells', within its limits; the result
written back as the solver's values are, tagged with the call, and
cleared when its cell or the equations' cell runs again; the ``#[plot]``
and ``#[table]`` the call's line asks for; ``target``, met by one design or
come as close to as possible; ``tradeoff``'s Pareto front, by the
ε-constraint method over ranges; a symbolic optimum first, ``method=``, and
differential evolution past ``optimize.max_combinations``."""

import math

import pytest

import kilojoule
from kilojoule import Design, Front, Unknown, maximize, minimize, params, target, tradeoff
from kilojoule._showcalc import optimizer, solver, unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity


pytestmark = pytest.mark.usefixtures("every_line_numbered")


@pytest.fixture(autouse=True)
def _fresh():
    """No unknowns, the default settings, and kj.states as it was"""
    params.reset(user_file=False)
    unknowns.reset()
    states = kilojoule.states
    before = (dict(states.dict), list(states._shown), set(states._removed))
    yield
    unknowns.reset()
    params.reset(user_file=False)
    columns, shown, removed = before
    for name in set(states.dict) - set(columns):
        del states.dict[name]
    states._shown[:] = shown
    states._removed.clear()
    states._removed.update(removed)
    for column in states.dict.values():
        column.dict.clear()
    kilojoule._setup.configure_states(states, "thermo", "kSI", "K")


def _namespace(**values):
    namespace = {"Quantity": Quantity, "Unknown": Unknown, "Design": Design, "maximize": maximize,
                 "minimize": minimize, "target": target, "tradeoff": tradeoff, "kj": kilojoule}
    namespace.update(values)
    return namespace


def _calc(source, namespace, **kwargs):
    return Calculations(namespace=namespace, input_string=source, **kwargs)


def _magnitude(value, units=None):
    if units is not None:
        value = value.to(units)
    return float(getattr(value, "magnitude", value))


PARABOLA = "r = Design(bounds=(0.5, 4))\ny = r*(3 - r)\n"


# ------------------------------------------------------------------ ranges


def test_a_range_is_searched_and_the_optimum_written_back():
    namespace = _namespace()
    output = _calc(PARABOLA + "maximize(y, method='numeric')\n", namespace).cell_output
    assert namespace["r"] == pytest.approx(1.5, rel=1e-7)
    assert namespace["y"] == pytest.approx(2.25, rel=1e-12)
    assert r"**Maximized** $y$ over ${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r}}} \in \left[ 0.5,\ 4.0 \right]$" in output
    assert "a grid of 21 points, then Brent's method" in output
    registry = unknowns.registry(namespace)
    assert not registry.entries
    assert {registry.solved[name].method for name in ("r", "y")} == {"optimized"}


def test_minimize_finds_the_intercooler_pressure():
    # the least two-stage compressor work: p_x = sqrt(p_1*p_2)
    namespace = _namespace(p_1=Quantity(100, "kPa"), p_2=Quantity(1600, "kPa"), T_1=Quantity(300, "K"),
                           c_p=Quantity(1.005, "kJ/kg/K"), k=0.2857)
    source = ("p_x = Design('kPa', bounds=(100, 1600))\n"
              "w_1 = c_p*T_1*((p_x/p_1)**k - 1)\n"
              "w_2 = c_p*T_1*((p_2/p_x)**k - 1)\n"
              "minimize(w_1 + w_2)\n")
    output = _calc(source, namespace).cell_output
    assert _magnitude(namespace["p_x"], "kPa") == pytest.approx(400, rel=1e-6)
    assert "**Minimized** $w_{1} + w_{2}$" in output
    # w_1 and w_2 are written; the objective, an expression, is shown
    assert _magnitude(namespace["w_1"]) == pytest.approx(_magnitude(namespace["w_2"]), rel=1e-6)


def test_the_water_density_example():
    # the temperature of water's greatest density
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("T = Design('degC', bounds=(0.01, 10))\n"
              "rho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "maximize(rho)\n")
    _calc(source, namespace)
    assert _magnitude(namespace["T"], "degC") == pytest.approx(3.98, abs=0.02)


def test_two_ranges():
    namespace = _namespace()
    source = ("a = Design(bounds=(-2, 2))\nb = Design(bounds=(-2, 2))\n"
              "f = (a - 0.5)**2 + (b + 0.25)**2 + 1\nminimize(f, method='numeric')\n")
    output = _calc(source, namespace).cell_output
    assert namespace["a"] == pytest.approx(0.5, abs=1e-5)
    assert namespace["b"] == pytest.approx(-0.25, abs=1e-5)
    assert "a grid of 121 points, then L-BFGS-B" in output


def test_an_optimum_at_the_end_of_a_range_is_warned_about():
    output = _calc("r = Design(bounds=(0.5, 1))\ny = r*(3 - r)\nmaximize(y)\n", _namespace()).cell_output
    assert "is the upper end of its range: the optimum may be outside it" in output


def test_an_equation_with_an_unknown_is_solved_at_each_point():
    # x**3 + x == a isn't an assignment: solved numerically at each point
    namespace = _namespace()
    source = ("a = Design(bounds=(0.1, 3))\nz = Unknown(bounds=(-5, 5))\nz**3 + z == a\n"
              "f = (z - 0.6)**2\nminimize(f)\n")
    _calc(source, namespace)
    assert namespace["z"] == pytest.approx(0.6, abs=1e-5)
    assert namespace["a"] == pytest.approx(0.6 ** 3 + 0.6, abs=1e-4)


def test_points_that_cant_be_evaluated_are_skipped_and_counted():
    namespace = _namespace(math=math)
    source = "r = Design(bounds=(-1, 4))\ny = math.sqrt(r)*(3 - r)\nmaximize(y)\n"
    output = _calc(source, namespace).cell_output
    assert namespace["r"] == pytest.approx(1.0, rel=1e-6)
    assert "couldn't be evaluated, and were skipped: at $r = -1.0$, ValueError: " in output


# ------------------------------------------------------------------ lists


def test_every_listed_value_is_tried():
    namespace = _namespace()
    source = "N = Design(values=[1, 2, 3, 4])\ny = N*(5 - N)\nmaximize(y)\n"
    output = _calc(source, namespace).cell_output
    assert namespace["N"] == 2  # 6, tied with N = 3
    assert r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu N}}} \in \{ 1, 2, 3, 4 \}" in output
    assert "each of the 4 values tried; 4 points evaluated" in output
    assert "$N = 3$ gives the same value, within the tolerance" in output


def test_listed_names_are_tried():
    namespace = _namespace(costs={"steel": 3.0, "copper": 9.0, "aluminum": 4.5})
    source = "metal = Design(values=['steel', 'copper', 'aluminum'])\nC = costs[metal]\nmaximize(C)\n"
    output = _calc(source, namespace).cell_output
    assert namespace["metal"] == "copper"
    assert r"\text{copper}" in output


def test_lists_and_ranges_together():
    namespace = _namespace(p_1=Quantity(100, "kPa"))
    source = ("r_p = Design(bounds=(2, 30))\nN = Design(values=[1, 2, 3])\np_2 = r_p*p_1\n"
              "W = N*(p_2 - p_1)*Quantity(1, 'm^3')/r_p**1.5\nmaximize(W, method='numeric')\n")
    output = _calc(source, namespace).cell_output
    assert namespace["N"] == 3
    assert namespace["r_p"] == pytest.approx(3, rel=1e-5)
    assert "each of the 3 values, with a grid of 21 points, then Brent's method over the range" in output


def test_too_many_combinations_for_a_target_is_an_error():
    # maximize and minimize go on with differential evolution
    params["optimize.max_combinations"] = 5
    source = "a = Design(values=[1, 2, 3])\nb = Design(values=[1, 2])\ny = a*b\ntarget(y, 4)\n"
    with pytest.raises(ValueError, match=r"make 6 combinations, more than optimize.max_combinations \(5\), and a "
                                         "target must be shown met by one design only"):
        _calc(source, _namespace())


# ------------------------------------------------------------------ limits


def test_a_limit_is_kept_and_bounds_the_search():
    namespace = _namespace()
    source = PARABOLA + "y >= 2\nmaximize(r)\n"
    output = _calc(source, namespace).cell_output
    # r*(3 - r) >= 2 for r from 1 to 2
    assert namespace["r"] == pytest.approx(2.0, rel=1e-6)
    registry = unknowns.registry(namespace)
    assert [rel.op for rel in registry.limits] == [">="]
    assert "within the limit on line 4" in output


def test_an_active_limit_is_reported():
    namespace = _namespace()
    source = PARABOLA + "y >= 2\nminimize(r)\n"
    output = _calc(source, namespace).cell_output
    assert namespace["r"] == pytest.approx(1.0, rel=1e-6)
    assert "the limit `y >= 2` (line 4) holds with equality: it sets the optimum" in output
    assert "then SLSQP" in output


def test_limits_on_table_entries():
    # the turbine's inlet pressure for the most work with x_2 >= 0.88
    states = kilojoule.states
    water = kilojoule.realfluid.Properties("Water")
    namespace = _namespace(states=states, water=water, **{n: states.dict[n] for n in ("T", "p", "h", "s", "x")})
    source = ("T[1] = Quantity(500, 'degC')\np[1] = Design('kPa', bounds=(2000, 15000))\n"
              "h[1] = water.h(T=T[1], p=p[1])\ns[1] = water.s(T=T[1], p=p[1])\n"
              "p[2] = Quantity(10, 'kPa')\ns[2] = s[1]\nh[2] = water.h(p=p[2], s=s[2])\n"
              "x[2] = water.x(p=p[2], s=s[2])\nw_t = h[1] - h[2]\nx[2] >= 0.88\nmaximize(w_t)\n")
    output = _calc(source, namespace).cell_output
    assert _magnitude(states.dict["x"].dict["2"]) == pytest.approx(0.88, rel=1e-6)
    assert _magnitude(states.dict["p"].dict["1"], "kPa") == pytest.approx(2922, rel=1e-3)
    assert "the limit `x[2] >= 0.88` (line 11) holds with equality" in output


def test_no_point_meeting_the_limits_writes_nothing():
    namespace = _namespace()
    output = _calc(PARABOLA + "y >= 3\nmaximize(y)\n", namespace).cell_output
    assert "**Not optimized:**" in output and "no design found meets the limits" in output
    assert "r" in unknowns.registry(namespace).entries


# ------------------------------------------------------------------ what's searched


def test_over_limits_the_search():
    namespace = _namespace(s=2)
    source = "r = Design(bounds=(0.5, 4))\ny = r*(3 - r)*s\nmaximize(y, over=[r])\n"
    _calc(source, namespace)
    assert namespace["r"] == pytest.approx(1.5, rel=1e-6)


@pytest.mark.parametrize("source, message", [
    ("r = Design(bounds=(0.5, 4))\ny = r*z\nmaximize(y)\n", "depends on z, which nothing determines"),
    (PARABOLA + "r == 2\nmaximize(y)\n", "an equation determines a design variable"),
    ("r = Design(bounds=(0.5, 4))\ns = Design(bounds=(0.5, 4))\ny = r*s\nmaximize(y, over=[r])\n",
     "depends on s too, which over= leaves out"),
    ("r = Design(bounds=(0.5, 4))\ns = Design(bounds=(0.5, 4))\ny = r*2\nmaximize(y, over=[s])\n",
     "over= names s, but the objective doesn't depend on it"),
])
def test_a_search_that_cant_be_set_up_is_an_error(source, message):
    with pytest.raises(ValueError, match=message) as raised:
        _calc(source, _namespace())
    assert any("in this %%kilojoule statement" in note for note in raised.value.__notes__)


def test_an_optimized_objective_has_a_value():
    namespace = _namespace()
    with pytest.raises(ValueError, match="the objective has a value"):
        _calc(PARABOLA + "maximize(y)\nmaximize(y)\n", namespace)


# ------------------------------------------------------------------ cells


def test_the_lines_are_drawn_again_with_the_optimum():
    output = _calc(PARABOLA + "maximize(y)\n", _namespace()).cell_output
    # y's line with r's value put in, and r an ordinary value now
    assert r"&=   1.5   \cdot  \left(  3 -  1.5   \right)" in output
    assert r"y &=   r  \cdot" in output


def test_running_the_cell_again_searches_again():
    namespace = _namespace()
    for _ in range(2):
        _calc(PARABOLA + "maximize(y)\n", namespace)
        assert namespace["r"] == pytest.approx(1.5, rel=1e-6)


def test_a_search_in_a_later_cell():
    namespace = _namespace()
    _calc(PARABOLA, namespace)
    _calc("maximize(y)\n", namespace)
    assert namespace["r"] == pytest.approx(1.5, rel=1e-6)
    # again: the design variable is one again first
    _calc("maximize(y)\n", namespace)
    assert namespace["r"] == pytest.approx(1.5, rel=1e-6)
    # the equations' cell again: they're unknowns until the search runs
    _calc(PARABOLA, namespace)
    assert "r" not in namespace and set(unknowns.registry(namespace).entries) == {"r", "y"}
    _calc("maximize(y)\n", namespace)
    assert namespace["y"] == pytest.approx(2.25)


@pytest.mark.parametrize("solve", [None, True])
def test_the_search_runs_whatever_the_solver_setting(solve):
    namespace = _namespace()
    _calc(PARABOLA + "maximize(y)\n", namespace, solve=solve)
    assert namespace["r"] == pytest.approx(1.5, rel=1e-6)


def test_no_solve_skips_the_search():
    namespace = _namespace()
    output = _calc(PARABOLA + "maximize(y)\n", namespace, solve=False).cell_output
    assert "**Not optimized:** `%%kilojoule --no-solve` skips the search of `maximize(y)`." in output
    assert "r" not in namespace


# ------------------------------------------------------------------ settings


def test_grid_points_is_a_setting():
    params["optimize.grid_points"] = 11
    assert optimizer.grid_points == 11
    output = _calc(PARABOLA + "maximize(y, method='numeric')\n", _namespace()).cell_output
    assert "a grid of 11 points" in output
    with pytest.raises(ValueError, match="whole number, at least 3"):
        params["optimize.grid_points"] = 2


def test_the_settings_are_for_profiles_only():
    from kilojoule._params import PROFILE_ONLY_SECTIONS

    assert "optimize" in PROFILE_ONLY_SECTIONS


def test_a_limits_relation_isnt_the_solvers():
    namespace = _namespace()
    _calc(PARABOLA + "y <= 2\n", namespace, solve=True)
    registry = unknowns.registry(namespace)
    assert len(registry.limits) == 1 and all(rel.op is None for rel in registry.relations)
    assert solver.active(registry, namespace) == [r for r in registry.relations]


def test_setup_takes_the_settings():
    kilojoule.setup("thermo", optimize={"grid_points": 41}, quiet=True)
    assert params["optimize.grid_points"] == 41


def test_a_name_used_again_has_no_old_declaration():
    # sympy keeps one symbol per name: a later undefined `a` isn't the
    # design variable an earlier cell declared
    _calc("a = Design(bounds=(-2, 2))\ny = a**2\nminimize(y)\n", _namespace())
    unknowns.reset()
    namespace = _namespace()
    _calc("z = a*b\na + b == 10\na - b == 2\n", namespace, solve=True)
    assert namespace["a"] == pytest.approx(6)


# ------------------------------------------------------------------ step 2: #[plot] and #[table]


def _figures(output):
    """The PNGs in `output`'s <figure> blocks, with their captions"""
    import base64
    import re

    found = re.findall(r'<figure[^>]*><img src="data:image/png;base64,([^"]+)" alt="([^"]*)"[^>]*>'
                       r"<figcaption>([^<]*)</figcaption></figure>", output)
    return [(base64.b64decode(data), alt, caption) for data, alt, caption in found]


def _table(output):
    """The Markdown table's caption line and rows (cells, as written)"""
    lines = output.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("| "))
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return lines[start - 2], rows[0], rows[2:]


def test_plot_draws_the_objective_against_the_design_variable():
    output = _calc(PARABOLA + "maximize(y)  #[plot]\n", _namespace()).cell_output
    (png, alt, caption), = _figures(output)
    assert png.startswith(b"\x89PNG")
    assert caption == alt == "y against r: maximizing it over r"
    # after the report, and nothing else asked for
    assert output.index("<figure") > output.index("**Maximized**")
    assert "| " not in output


def test_no_marker_no_plot_or_table():
    output = _calc(PARABOLA + "maximize(y)\n", _namespace()).cell_output
    assert "<figure" not in output and "| " not in output


def test_table_lists_the_grid_and_the_optimum():
    output = _calc(PARABOLA + "maximize(y, method='numeric')  #[table]\n", _namespace()).cell_output
    caption, header, rows = _table(output)
    assert caption.startswith("*Maximizing y over r: the ") and "the grid's points and the optimum;" in caption
    assert caption.endswith(" of the local search aren't listed)*")
    assert header == ["$r$", "$y$", ""]
    assert len(rows) == 22  # 21 grid points and the optimum, in order
    assert rows[0] == ["0.500", "1.2500", ""]
    assert ["**1.500**", "**2.2500**", "**optimum**"] in rows
    assert [float(r[0].strip("*")) for r in rows] == sorted(float(r[0].strip("*")) for r in rows)
    assert "<figure" not in output


def test_table_and_plot_in_the_declared_units():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("T = Design('degC', bounds=(0.01, 10))\nrho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "maximize(rho)  #[plot table]\n")
    output = _calc(source, namespace).cell_output
    assert len(_figures(output)) == 1
    caption, header, rows = _table(output)
    assert header[0] == "$T$ [°C]" and header[1].startswith(r"$\rho$ [kg")
    assert rows[0][0] == "0.010"
    best = next(r for r in rows if r[2] == "**optimum**")
    assert best[0] == "**3.978**"
    # the objective with enough decimals to tell the points apart
    assert rows[0][1] == "999.844"
    # the plot comes before the table
    assert output.index("<figure") < output.index("*Maximizing rho")


def test_table_of_lists_says_which_limit_a_point_misses():
    source = ("N = Design(values=[1, 2, 3, 4])\ny = N*(5 - N)\ny <= 5\nmaximize(y)  #[table]\n")
    output = _calc(source, _namespace()).cell_output
    caption, header, rows = _table(output)
    assert caption == "*Maximizing y over N: the 4 points evaluated*"
    assert rows == [["**1**", "**4**", "**optimum**"], ["2", "6", "misses the limit on line 4"],
                    ["3", "6", "misses the limit on line 4"], ["4", "4", ""]]


def test_points_not_evaluated_are_in_the_table_and_shaded(recwarn):
    namespace = _namespace(sqrt=__import__("numpy").sqrt)
    source = "r = Design(bounds=(0, 4))\nz = sqrt(r - 1)*(4 - r)\nr <= 3.2\nminimize(z)  #[plot table]\n"
    output = _calc(source, namespace).cell_output
    assert len(_figures(output)) == 1
    _, _, rows = _table(output)
    assert rows[0] == ["0.00", "-", "not evaluated: the objective is nan, not a finite real number"]
    assert ["3.40", rows[17][1], "misses the limit on line 4"] == rows[17]
    # numpy's "invalid value" warnings aren't shown: the report counts the points
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_a_curve_for_each_listed_value():
    source = ("N = Design(values=[1, 2, 3])\nr = Design(bounds=(0.5, 4))\ny = r*(3 - r)/N + N\n"
              "maximize(y)  #[plot]\n")
    namespace = _namespace()
    output = _calc(source, namespace).cell_output
    (png, alt, caption), = _figures(output)
    assert caption == "y against r: maximizing it over N and r"


def test_listed_names_are_categories():
    namespace = _namespace(costs={"steel": 3.0, "copper": 9.0, "aluminum": 4.5})
    source = "metal = Design(values=['steel', 'copper', 'aluminum'])\nC = costs[metal]\nmaximize(C)  #[plot table]\n"
    output = _calc(source, namespace).cell_output
    assert len(_figures(output)) == 1
    _, header, rows = _table(output)
    assert header[0] == r"$\mathrm{metal}$"
    assert [r[0] for r in rows] == ["steel", "**copper**", "aluminum"]


def test_two_ranges_have_no_plot():
    source = ("a = Design(bounds=(-1, 1))\nb = Design(bounds=(-1, 1))\ny = a**2 + b**2\n"
              "minimize(y)  #[plot]\n")
    output = _calc(source, _namespace()).cell_output
    assert "<figure" not in output
    assert ("- `plot` draws the objective against one design variable, and this search is over 2 ranges "
            "($a$ and $b$): `#[table]` lists the points evaluated") in output


def test_too_many_curves_have_no_plot(monkeypatch):
    from kilojoule._showcalc import optimizer_views

    monkeypatch.setattr(optimizer_views, "max_curves", 2)
    source = ("N = Design(values=[1, 2, 3])\nr = Design(bounds=(0.5, 4))\ny = r*(3 - r)/N + N\n"
              "maximize(y)  #[plot]\n")
    output = _calc(source, _namespace()).cell_output
    assert "<figure" not in output
    assert "there are 3, more than 2: `#[table]` lists the points evaluated" in output


def test_a_search_with_no_feasible_point_still_shows_its_table():
    source = PARABOLA + "y >= 3\nmaximize(y)  #[plot table]\n"
    output = _calc(source, _namespace()).cell_output
    assert "**Not optimized:**" in output
    assert len(_figures(output)) == 1
    _, _, rows = _table(output)
    assert rows and all(r[2] == "misses the limit on line 4" for r in rows)


def test_a_label_mathtext_cant_draw_is_plain_text(monkeypatch):
    from kilojoule._showcalc import optimizer_views

    drawn = []
    draw = optimizer_views._draw

    def fussy(search, result, axis, objective_latex, math):
        drawn.append(math)
        if math:
            raise ValueError("Unknown symbol: \\foo")
        return draw(search, result, axis, objective_latex, math)

    monkeypatch.setattr(optimizer_views, "_draw", fussy)
    output = _calc(PARABOLA + "maximize(y)  #[plot]\n", _namespace()).cell_output
    assert drawn == [True, False]
    assert _figures(output)[0][0].startswith(b"\x89PNG")


def test_no_solve_shows_no_plot():
    output = _calc(PARABOLA + "maximize(y)  #[plot table]\n", _namespace(), solve=False).cell_output
    assert "**Not optimized:**" in output and "<figure" not in output and "| " not in output


# ------------------------------------------------------------------ step 3: target


def test_a_target_met_over_a_range():
    namespace = _namespace()
    output = _calc("r = Design(bounds=(1.6, 4))\ny = r*(3 - r)\ntarget(y, 2, method='numeric')\n",
                   namespace).cell_output
    assert namespace["r"] == pytest.approx(2, rel=1e-9)
    assert namespace["y"] == pytest.approx(2, rel=1e-9)
    assert ("**Met the target** $y = 2$ over ${\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}} \\in \\left[ 1.6,\\ 4.0 \\right]$: "
            "a grid of 21 points, then Brent's method on the crossing;") in output
    assert "y &=  2.0  \\quad \\checkmark" in output
    assert unknowns.registry(namespace).solved["r"].method == "optimized"


def test_a_target_met_twice_is_an_error():
    with pytest.raises(ValueError, match=r"target\(y, 2\): the target is met at r = 1 and r = 2: more than one "
                                         r"design meets it, so none is chosen. Narrow the range"):
        _calc(PARABOLA + "target(y, 2)\n", _namespace())


def test_a_target_out_of_reach_comes_closest():
    namespace = _namespace()
    output = _calc(PARABOLA + "target(y, 5)\n", namespace).cell_output
    assert namespace["r"] == pytest.approx(1.5, rel=1e-6)
    assert "**Closest to the target** $y = 5$" in output
    assert "$y$ is $2.75$ (55 %) below the target." in output
    assert "\\checkmark" not in output.split("**Closest")[1]


def test_a_target_at_the_end_of_its_range_says_so():
    output = _calc("r = Design(bounds=(0, 1))\ny = 2*r\ntarget(y, 5)\n", _namespace()).cell_output
    assert "is the upper end of its range: the target may be met outside it" in output


def _shown(certain, gray, spread):
    """A result as it's written: its uncertain digits in gray, and its ±"""
    return (f"\\left({certain}{{\\color{{gray}}{{{gray}}}}}\\,"
            f"{{\\color{{gray}}{{{{\\scriptstyle \\pm\\,{spread}}}}}}}\\right)")


def test_a_target_from_a_list_and_the_nearest_on_the_other_side():
    namespace = _namespace()
    source = ("D = Design('in', values=[0.5, 0.75, 1, 1.25, 1.5])\ndp = Quantity(1.5, 'kPa*in**5')/D**5\n"
              "target(dp, Quantity(10, 'kPa'))\n")
    output = _calc(source, namespace).cell_output
    assert _magnitude(namespace["D"], "in") == 0.75
    assert "**Closest to the target** $\\mathrm{dp} = 10\\ \\mathrm{kPa}$" in output
    # 1.5, as it's typed, is known to 3.8 %
    assert (f"$\\mathrm{{dp}}$ is ${_shown('3', '.68', '0.24')}\\ \\mathrm{{kPa}}$ (37 %) below the target; the nearest "
            f"result above it is ${_shown('4', '8.0', '1.8')}\\ \\mathrm{{kPa}}$, at $D = 0.5\\ \\mathrm{{in}}$.") in output


def test_a_target_met_by_two_listed_values_is_an_error():
    source = "N = Design(values=[1, 2, 3, 4])\ny = N*(5 - N)\ntarget(y, 6)\n"
    with pytest.raises(ValueError, match="met at N = 2 and N = 3: .* Narrow the list"):
        _calc(source, _namespace())


def test_listed_values_equally_close_are_an_error():
    source = "N = Design(values=[1, 3])\ny = 2*N\ntarget(y, 4)\n"
    with pytest.raises(ValueError, match="N = 1 and N = 3 come equally close to the target"):
        _calc(source, _namespace())


def test_a_target_met_along_a_curve_is_an_error():
    source = "a = Design(bounds=(-1, 1))\nb = Design(bounds=(-1, 1))\ny = a**2 + b**2\ntarget(y, 0.5)\n"
    with pytest.raises(ValueError, match="met along a curve over a and b, not at one design: fix all but one"):
        _calc(source, _namespace())


def test_a_target_met_at_one_point_of_two_ranges():
    namespace = _namespace()
    source = "a = Design(bounds=(-1, 1))\nb = Design(bounds=(-1, 1))\ny = a**2 + b**2\ntarget(y, 0)\n"
    output = _calc(source, namespace).cell_output
    assert "**Met the target**" in output
    assert namespace["a"] == pytest.approx(0, abs=1e-5) and namespace["b"] == pytest.approx(0, abs=1e-5)


def test_a_target_with_lists_and_a_range():
    namespace = _namespace()
    source = ("N = Design(values=[1, 2])\nr = Design(bounds=(0, 2))\ny = N*r\ntarget(y, 3)\n")
    _calc(source, namespace)
    assert namespace["N"] == 2 and namespace["r"] == pytest.approx(1.5, rel=1e-9)
    with pytest.raises(ValueError, match="met at N = 2, r = 1.5 and N = 3, r = 1"):
        unknowns.reset()
        _calc("N = Design(values=[2, 3])\nr = Design(bounds=(0, 2))\ny = N*r\ntarget(y, 3)\n", _namespace())


def test_a_temperature_target_in_its_units():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("p = Design('kPa', bounds=(100, 1000))\nT = water.T(p=p, x=0)\n"
              "target(T, Quantity(250, 'degC'))  #[table]\n")
    output = _calc(source, namespace).cell_output
    assert f"T &= {_shown('179.8', '78', '0.011')}\\ \\mathrm{{{{}}^{{\\circ}}C}}" in output
    # the miss is a difference, 70 Δ°C, not 343 °C; no percentage of a
    # temperature in °C
    assert f"$T$ is ${_shown('70.1', '22', '0.011')}\\ \\mathrm{{\\Delta {{}}^{{\\circ}}C}}$ below the target." in output
    _, header, rows = _table(output)
    assert header[2] == "miss [Δ°C]"


def test_a_density_target_across_substance_units():
    # water's kg_w/m³ and a target in plain kg/m³
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("T = Design('degC', bounds=(4, 10))\nrho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "target(rho, Quantity(999.9, 'kg/m^3'))\n")
    output = _calc(source, namespace).cell_output
    assert "**Met the target**" in output
    assert _magnitude(namespace["T"], "degC") == pytest.approx(7.09, abs=0.01)


@pytest.mark.parametrize("tol, met", [(None, False), (0.01, True), (Quantity(0.5, "kPa"), True),
                                      (Quantity(0.1, "kPa"), False)])
def test_a_targets_tolerance(tol, met):
    source = ("D = Design('in', values=[0.5, 0.75, 1])\ndp = Quantity(1.5, 'kPa*in**5')/D**5\n"
              f"target(dp, Quantity(48.3, 'kPa'), tol={tol!r})\n")
    namespace = _namespace()
    output = _calc(source, namespace).cell_output
    assert ("**Met the target**" in output) is met


def test_a_temperature_tolerance_is_a_difference():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("p = Design('kPa', values=[400, 450, 500])\nT = water.T(p=p, x=0)\n"
              "target(T, Quantity(148, 'degC'), tol=Quantity(1, 'degC'))\n")
    output = _calc(source, namespace).cell_output
    assert "**Met the target**" in output and _magnitude(namespace["p"], "kPa") == 450


def test_a_temperature_targets_tolerance_is_not_a_fraction():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("p = Design('kPa', values=[400, 450, 500])\nT = water.T(p=p, x=0)\n"
              "target(T, Quantity(148, 'degC'), tol=0.01)\n")
    with pytest.raises(TypeError, match="a fraction of a temperature depends on its scale"):
        _calc(source, namespace)
    with pytest.raises(TypeError, match="a fraction of a temperature depends on its scale"):
        kilojoule.target("T", Quantity(320, "K"), "T == T_0 + r*Quantity(1, 'delta_degC')",
                         "T_0 == Quantity(300, 'K')", "r == Design(bounds=(0, 40))", tol=0.01)


def test_a_targets_units_are_checked_once_the_objective_has_them():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("T = Design('degC', bounds=(4, 10))\nrho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "target(rho, Quantity(1, 'kPa'))\n")
    # rho has the density column's units from its name, so the check is made at once
    with pytest.raises(TypeError, match="doesn't convert to the objective's units"):
        _calc(source, namespace)


def test_a_target_plot_and_table():
    output = _calc("r = Design(bounds=(1.6, 4))\ny = r*(3 - r)\ntarget(y, 2, method='numeric')  #[plot table]\n",
                   _namespace()).cell_output
    (png, alt, caption), = _figures(output)
    assert caption == "y against r: aiming it at 2 over r"
    table_caption, header, rows = _table(output)
    assert table_caption.startswith("*Aiming y at 2 over r: the ")
    assert "(the grid's points and the design that meets the target;" in table_caption
    assert header == ["$r$", "$y$", "miss", ""]
    assert ["**2.000**", "**2.0000**", "**0.00000**", "**met**"] in rows


def test_a_target_within_limits():
    namespace = _namespace()
    source = PARABOLA + "r >= 1.5\ntarget(y, 2)\n"
    output = _calc(source, namespace).cell_output
    assert namespace["r"] == pytest.approx(2, rel=1e-9)
    assert "within the limit on line 4" in output


# ------------------------------------------------------------------ step 4: tradeoff


LISTED = "r = Design(values=[1, 2, 3, 4])\na = r*(5 - r)\nb = r**2\n"
CURVE = "r = Design(bounds=(0.5, 4))\na = r*(3 - r)\nb = r**2\n"


def test_a_tradeoff_over_a_list_keeps_the_designs_none_beats():
    # a: 4, 6, 6, 4; b: 1, 4, 9, 16 -- r = 3 and 4 are beaten by r = 2 and 1
    namespace = _namespace()
    output = _calc(LISTED + "front = tradeoff(maximize=a, minimize=b)\n", namespace).cell_output
    assert ("**Trade-off** between $a$ (maximized) and $b$ (minimized) over "
            r"${\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r}}} \in \{ 1, 2, 3, 4 \}$: each of the 4 values tried, and those "
            "another beats on every objective dropped; 4 points evaluated, 2 on the front.") in output
    front = namespace["front"]
    assert isinstance(front, Front) and len(front) == 2
    assert front.columns == ["r", "a", "b"]
    assert list(front) == [{"r": 1, "a": 4, "b": 1}, {"r": 2, "a": 6, "b": 4}]
    caption, header, rows = _table(output)
    assert caption == "*The trade-off between a and b over r: the 2 designs on its front*"
    assert header == ["$r$", "$a$", "$b$"]
    assert rows == [["1", "4", "1"], ["2", "6", "4"]]


def test_a_tradeoff_writes_nothing_back():
    namespace = _namespace()
    output = _calc(LISTED + "front = tradeoff(maximize=a, minimize=b)\n", namespace).cell_output
    registry = unknowns.registry(namespace)
    assert not registry.solved
    assert "r" in registry.entries and "a" in registry.entries
    assert "one of $1$, $2$, $3$, $4$; explored in the trade-off on line 5, not fixed" in output


def test_a_tradeoff_over_a_range_by_the_epsilon_constraint_method():
    # a = r(3 - r) rises to 2.25 at r = 1.5; b = r^2 rises from r = 0.5:
    # the front is r in [0.5, 1.5], b held to 0.75, 1.25, 1.75 between
    namespace = _namespace()
    output = _calc(CURVE + "front = tradeoff(maximize=a, minimize=b, points=5)\n", namespace).cell_output
    assert ("each objective optimized alone, then `a` with `b` held to each of 3 levels between those "
            "optima (the ε-constraint method), each by a grid of 21 points, then Brent's method") in output
    assert ", 5 on the front." in output
    front = namespace["front"]
    assert [row["b"] for row in front] == pytest.approx([0.25, 0.75, 1.25, 1.75, 2.25], rel=1e-6)
    assert list(front["r"]) == pytest.approx([0.5, 0.75**0.5, 1.25**0.5, 1.75**0.5, 1.5], rel=1e-6)
    assert "- The front reaches the lower end of the range of $r$: it may go on outside it" in output


def test_points_sets_the_number_on_the_front():
    namespace = _namespace()
    _calc(CURVE + "front = tradeoff(maximize=a, minimize=b)\n", namespace)
    assert len(namespace["front"]) == optimizer.front_points == 11
    _calc(CURVE + "front = tradeoff(maximize=a, minimize=b, points=2)\n", namespace)
    assert len(namespace["front"]) == 2


def test_two_ranges_and_two_minimized():
    # f1 + f2 is least on the diagonal x = y: the front runs from (0, 0)
    # to (1, 1)
    namespace = _namespace()
    source = ("x = Design(bounds=(0, 1))\ny = Design(bounds=(0, 1))\nf1 = x**2 + y**2\n"
              "f2 = (x - 1)**2 + (y - 1)**2\nfront = tradeoff(minimize=[f1, f2], points=5)\n")
    output = _calc(source, namespace).cell_output
    front = namespace["front"]
    assert front.columns == ["x", "y", "f1", "f2"]
    assert list(front["f2"]) == pytest.approx([2, 1.5, 1, 0.5, 0], abs=1e-6)
    assert list(front["x"]) == pytest.approx(list(front["y"]), abs=1e-4)
    assert "The front reaches both ends of the range of $x$ and both ends of the range of $y$" in output


def test_a_target_in_a_tradeoff_has_its_miss():
    namespace = _namespace()
    output = _calc(CURVE + "front = tradeoff(target=(b, 4), maximize=a, points=5)\n", namespace).cell_output
    assert "between $b$ (closest to $4$) and $a$ (maximized)" in output
    front = namespace["front"]
    assert front.columns == ["r", "b", "b miss", "a"]
    assert front[-1]["r"] == pytest.approx(2, rel=1e-6)
    assert front[0]["r"] == pytest.approx(1.5, rel=1e-6)
    caption, header, rows = _table(output)
    assert header == ["$r$", "$b$", "$b$ miss", "$a$"]
    assert rows[-1][2] in ("0", "0.000", "0.0000")


def test_a_tradeoff_with_units_and_a_list():
    namespace = _namespace(k={"a": 0.01, "b": 0.02}, price={"a": 2.0, "b": 1.0})
    source = ("t = Design('m', bounds=(Quantity(0.01, 'm'), Quantity(0.2, 'm')))\n"
              "metal = Design(values=['a', 'b'])\n"
              "Q = Quantity(10, 'W*m')/(t + k[metal]*Quantity(1, 'm'))\n"
              "C = Quantity(50, '1/m')*t*price[metal]\n"
              "T_s = Quantity(20, 'degC') + Q*Quantity(0.5, 'K/W')\n"
              "Q <= Quantity(300, 'W')\n"
              "front = tradeoff(minimize=Q, target=(T_s, Quantity(60, 'degC')), points=4)\n")
    output = _calc(source, namespace).cell_output
    assert "for each of the 2 values, each objective optimized alone" in output
    assert "within the limit on line 7" in output
    front = namespace["front"]
    assert front.columns == ["t", "metal", "Q", "T_s", "T_s miss"]
    assert all(row["Q"].to("W").magnitude <= 300 * (1 + 1e-6) for row in front)
    miss = front["T_s miss"]
    assert miss.units == kilojoule.units.ureg.delta_degC
    table = front.to_pandas()
    assert list(table.columns) == ["t [m]", "metal", "Q [W]", "T_s [°C]", "T_s miss [Δ°C]"]
    assert len(table) == len(front)


def test_the_front_api():
    front = Front(["r", "a", "name"], [(1.0, Quantity(2, "kJ"), "x"), (2.0, Quantity(3000, "J"), "y")])
    assert len(front) == 2
    assert front[1] == {"r": 2.0, "a": Quantity(3000, "J"), "name": "y"}
    assert list(front["r"]) == [1.0, 2.0]
    assert front["a"].to("kJ").magnitude.tolist() == pytest.approx([2, 3])
    assert front["name"] == ["x", "y"]
    with pytest.raises(KeyError, match="the front's columns are 'r', 'a', 'name'"):
        front["b"]
    assert repr(front) == "<Front: 2 designs; columns r, a, name>"


def test_three_objectives_over_ranges_are_limited():
    source = (CURVE + "c = (r - 2)**2\nfront = tradeoff(maximize=a, minimize=[b, c], points=40)\n")
    with pytest.raises(ValueError, match=r"the levels make 40\^2 = 1600 searches"):
        _calc(source, _namespace())


def test_three_objectives():
    namespace = _namespace()
    source = CURVE + "c = (r - 2)**2\nfront = tradeoff(maximize=a, minimize=[b, c], points=3)\n"
    output = _calc(source, namespace).cell_output
    assert "held to each of the 3^2 = 9 combinations of 3 levels each between those optima" in output
    front = namespace["front"]
    assert front.columns == ["r", "a", "b", "c"]
    # r from 0.5 (b least) to 2 (c least): every r between is on the front
    assert min(front["r"]) == pytest.approx(0.5) and max(front["r"]) == pytest.approx(2, rel=1e-6)


def test_a_tradeoff_plot_and_table():
    output = _calc(CURVE + "front = tradeoff(maximize=a, minimize=b, points=5)  #[plot table]\n",
                   _namespace()).cell_output
    (png, alt, caption), = _figures(output)
    assert png.startswith(b"\x89PNG")
    assert caption == "The trade-off between a and b over r: its front"
    tables = [line for line in output.split("\n") if line.startswith("*The trade-off")]
    assert tables[1].startswith("*The trade-off between a and b over r: the ")
    assert "points evaluated" in tables[1]
    assert "| **0.500** | **1.2500** | **0.2500** | **on the front** |" in output
    assert "| 4.000 | -4.0000 | 16.0000 | dominated |" in output


def test_a_three_objective_plot_has_a_panel_per_pair():
    import io

    from matplotlib import image

    source = CURVE + "c = (r - 2)**2\nfront = tradeoff(maximize=a, minimize=[b, c], points=3)  #[plot]\n"
    (png, alt, caption), = _figures(_calc(source, _namespace()).cell_output)
    height, width = image.imread(io.BytesIO(png)).shape[:2]
    assert width > 2 * height  # three panels side by side


def test_no_front_when_nothing_meets_the_limits():
    namespace = _namespace()
    output = _calc(CURVE + "a >= 5\nfront = tradeoff(maximize=a, minimize=b)\n", namespace).cell_output
    assert "**No trade-off found:** between $a$ (maximized) and $b$ (minimized)" in output
    assert "no design found meets the limits" in output
    assert len(namespace["front"]) == 0


def test_a_tradeoff_takes_its_objectives_written_in_the_call():
    namespace = _namespace()
    with pytest.raises(TypeError, match=r"write maximize='s objectives in the call"):
        _calc(CURVE + "front = tradeoff(maximize=[a] + [b])\n", namespace)


def test_no_solve_skips_a_tradeoff():
    namespace = _namespace()
    output = _calc(LISTED + "front = tradeoff(maximize=a, minimize=b)\n", namespace, solve=False).cell_output
    assert "**Not optimized:** `%%kilojoule --no-solve` skips the search" in output
    assert namespace.get("front") is None


# ------------------------------------------------------------------ step 5: symbolic first, method=, evolution


INTERCOOLER = ("p_x = Design('kPa', bounds=(Quantity(110, 'kPa'), Quantity(1500, 'kPa')))\n"
               "w_1 = c_p*T_1*((p_x/p_1)**k - 1)\nw_2 = c_p*T_1*((p_2/p_x)**k - 1)\nw = w_1 + w_2\n")


def _intercooler_namespace():
    return _namespace(p_1=Quantity(100, "kPa"), p_2=Quantity(1600, "kPa"), T_1=Quantity(300, "K"),
                      c_p=Quantity(1.005, "kJ/kg/K"), k=0.2857)


def test_a_formula_is_optimized_symbolically():
    namespace = _namespace()
    output = _calc(PARABOLA + "maximize(y)\n", namespace).cell_output
    assert ("**Maximized** $y$ over ${\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}} \\in \\left[ 0.5,\\ 4.0 \\right]$: symbolically, "
            "where its derivative is zero and at the ends of the range; 3 points evaluated.") in output
    assert namespace["r"] == pytest.approx(1.5, rel=1e-12)
    assert unknowns.registry(namespace).solved["r"].method == "optimized"


def test_the_intercooler_pressure_symbolically():
    # a float exponent: sympy finds the root only for a positive p_x
    namespace = _intercooler_namespace()
    output = _calc(INTERCOOLER + "minimize(w)\n", namespace).cell_output
    assert "symbolically, where its derivative is zero" in output
    assert _magnitude(namespace["p_x"], "kPa") == pytest.approx(400, rel=1e-9)


def test_two_ranges_symbolically():
    namespace = _namespace()
    source = ("a = Design(bounds=(-2, 2))\nb = Design(bounds=(-2, 2))\n"
              "f = (a - 0.5)**2 + (b + 0.25)**2 + 1\nminimize(f)\n")
    output = _calc(source, namespace).cell_output
    assert "symbolically, where its gradient is zero and on the boundary of the ranges" in output
    assert (namespace["a"], namespace["b"]) == (pytest.approx(0.5, abs=1e-12), pytest.approx(-0.25, abs=1e-12))


def test_an_optimum_on_the_boundary_symbolically():
    # f rises toward a = 2 on every line of b; along a = 2, it's best at b = 1
    namespace = _namespace()
    source = ("a = Design(bounds=(0, 2))\nb = Design(bounds=(0, 2))\nf = a - (b - 1)**2\nmaximize(f)\n")
    output = _calc(source, namespace).cell_output
    assert "symbolically" in output
    assert (namespace["a"], namespace["b"]) == (2, pytest.approx(1))
    assert "$a = 2.0$ is the upper end of its range" in output


def test_symbolic_ends_that_tie_are_noted():
    output = _calc("r = Design(bounds=(1, 3))\ny = (r - 2)**2\nmaximize(y)\n", _namespace()).cell_output
    assert "symbolically" in output
    assert "- $r = 3.0$ gives the same value, within the tolerance" in output


def test_a_property_call_is_searched_numerically():
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    source = ("T = Design('degC', bounds=(0.01, 10))\nrho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "maximize(rho)\n")
    output = _calc(source, namespace).cell_output
    assert "a grid of 21 points, then Brent's method" in output


def test_symbolic_only_without_a_formula_is_not_optimized():
    namespace = _namespace(sqrt=__import__("numpy").sqrt)
    source = "r = Design(bounds=(1, 4))\nz = sqrt(r - 1)*(4 - r)\nmaximize(z, method='symbolic')\n"
    output = _calc(source, namespace).cell_output
    assert ("**Not optimized:** $z$ over ${\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}} \\in \\left[ 1.0,\\ 4.0 \\right]$: no symbolic "
            "optimum: line 3 can't be worked out with symbols") in output
    assert "r" not in namespace


def test_a_symbolic_optimum_outside_the_limits_is_searched_numerically():
    namespace = _namespace()
    output = _calc(PARABOLA + "r <= 1.2\nmaximize(y)\n", namespace).cell_output
    assert "a grid of 21 points, then SLSQP" in output
    assert namespace["r"] == pytest.approx(1.2, rel=1e-6)


def test_a_corner_is_searched_numerically():
    namespace = _namespace(abs=abs)
    output = _calc("r = Design(bounds=(0, 4))\ny = abs(r - 1.3)\nminimize(y)\n", namespace).cell_output
    assert "a grid of 21 points, then Brent's method" in output
    assert namespace["r"] == pytest.approx(1.3, abs=1e-6)


def test_a_cubics_root_is_searched_numerically():
    # x**3 + x == a solved for x is Cardano's formula, whose derivative
    # keeps sympy busy past the time limit: numerically, at once
    import time

    namespace = _namespace()
    source = ("a = Design(bounds=(0.1, 3))\nz = Unknown(bounds=(-5, 5))\nz**3 + z == a\n"
              "f = (z - 0.6)**2\nminimize(f)\n")
    start = time.perf_counter()
    output = _calc(source, namespace).cell_output
    assert time.perf_counter() - start < 3
    assert "a grid of 21 points" in output


def test_a_target_symbolically():
    namespace = _namespace()
    output = _calc("r = Design(bounds=(1.6, 4))\ny = r*(3 - r)\ntarget(y, 2)\n", namespace).cell_output
    assert "**Met the target** $y = 2$" in output
    assert "symbolically, solving for where it equals the target; 1 point evaluated." in output
    assert namespace["r"] == pytest.approx(2, rel=1e-12)


def test_a_target_not_met_symbolically():
    namespace = _namespace()
    output = _calc(PARABOLA + "target(y, 3)\n", namespace).cell_output
    assert "**Closest to the target**" in output
    assert "symbolically: it equals the target nowhere in the range, so the closest point" in output
    assert namespace["r"] == pytest.approx(1.5, rel=1e-9)


def test_a_symbolic_search_fills_its_plot_and_table():
    output = _calc(PARABOLA + "maximize(y)  #[plot table]\n", _namespace()).cell_output
    assert "3 points evaluated, and 19 more for the plot and the table." in output
    caption, header, rows = _table(output)
    assert caption == "*Maximizing y over r: the 22 points evaluated*"
    assert len(rows) == 22 and ["**1.500**", "**2.2500**", "**optimum**"] in rows
    assert len(_figures(output)) == 1


def test_the_method_setting():
    params["optimize.method"] = "numeric"
    output = _calc(PARABOLA + "maximize(y)\n", _namespace()).cell_output
    assert "a grid of 21 points, then Brent's method" in output
    # method= says otherwise for one call
    output = _calc(PARABOLA + "maximize(y, method='auto')\n", _namespace()).cell_output
    assert "symbolically" in output
    with pytest.raises(Exception, match="optimize.method"):
        params["optimize.method"] = "fast"


def test_past_max_combinations_by_differential_evolution():
    params["optimize.max_combinations"] = 100
    namespace = _namespace()
    source = ("a = Design(values=list(range(20)))\nb = Design(values=list(range(20)))\n"
              "y = -(a - 7)**2 - (b - 13)**2 + a*b/10\nmaximize(y)\n")
    output = _calc(source, namespace).cell_output
    best = max((-(a - 7) ** 2 - (b - 13) ** 2 + a * b / 10, a, b) for a in range(20) for b in range(20))
    assert (namespace["y"], namespace["a"], namespace["b"]) == (pytest.approx(best[0]), best[1], best[2])
    assert ("differential evolution over the 400 combinations of values, as they're more than "
            "optimize.max_combinations (100), seeded; it tried ") in output
    assert "- differential evolution is a heuristic: it tried " in output
    # seeded: a re-run gives the same
    assert _calc(source, _namespace()).cell_output == output


def test_differential_evolution_with_a_range_and_a_limit():
    params["optimize.max_combinations"] = 100
    namespace = _namespace()
    source = ("a = Design(values=list(range(20)))\nb = Design(values=list(range(20)))\nr = Design(bounds=(0, 5))\n"
              "y = -(a - 7)**2 - (b - 13)**2 - (r - a/5)**2\na + b <= 15\nmaximize(y)\n")
    output = _calc(source, namespace).cell_output
    assert "then for the best: symbolically" in output
    assert namespace["a"] + namespace["b"] <= 15
    assert namespace["y"] == pytest.approx(-13)
    assert namespace["r"] == pytest.approx(namespace["a"] / 5)


def test_symbolic_only_past_max_combinations_is_an_error():
    params["optimize.max_combinations"] = 5
    source = ("a = Design(values=[1, 2, 3])\nb = Design(values=[1, 2])\nr = Design(bounds=(0, 1))\n"
              "y = a*b*r\nmaximize(y, method='symbolic')\n")
    with pytest.raises(ValueError, match="and a symbolic search tries each one"):
        _calc(source, _namespace())


def test_tol_stops_the_search_within_an_amount_of_the_objective():
    source = ("T = Design('degC', bounds=(0.01, 10))\nrho = water.density(T=T, p=Quantity(1, 'atm'))\n"
              "maximize(rho{})\n")
    default = _namespace(water=kilojoule.realfluid.Properties("Water"))
    output = _calc(source.format(""), default).cell_output
    evaluations = int(output.split(" points evaluated")[0].split("; ")[-1])
    namespace = _namespace(water=kilojoule.realfluid.Properties("Water"))
    output = _calc(source.format(", tol=Quantity(0.001, 'kg/m^3')"), namespace).cell_output
    assert "then Brent's method, to within 0.001 kg/m³;" in output
    assert int(output.split(" points evaluated")[0].split("; ")[-1]) < evaluations
    assert abs(_magnitude(namespace["rho"], "kg/m^3") - _magnitude(default["rho"], "kg/m^3")) <= 0.001


def test_tol_as_a_fraction_of_the_optimum():
    namespace = _namespace()
    source = ("a = Design(bounds=(0, 2))\nb = Design(bounds=(0, 2))\nf = -(a - 1)**2 - (b - 0.5)**2 + a*b/4\n"
              "maximize(f, method='numeric', tol=1e-3)\n")
    output = _calc(source, namespace).cell_output
    assert "then L-BFGS-B, to within 0.1 % of the optimum;" in output
    assert namespace["f"] == pytest.approx(0.146825, rel=1e-3)


def test_tol_sets_what_counts_as_a_tie():
    source = "N = Design(values=[0, 1])\ny = 1 + N*0.0005\nmaximize(y{})\n"
    assert "gives the same value" not in _calc(source.format(""), _namespace()).cell_output
    output = _calc(source.format(", tol=1e-3"), _namespace()).cell_output
    assert "- $N = 0$ gives the same value, within the tolerance" in output


def test_tol_with_differential_evolution():
    params["optimize.max_combinations"] = 100
    source = ("a = Design(values=list(range(20)))\nb = Design(values=list(range(20)))\n"
              "y = -(a - 7)**2 - (b - 13)**2 + a*b/10\nmaximize(y, tol=0.5)\n")
    output = _calc(source, _namespace()).cell_output
    assert "differential evolution" in output and ", to within 50 % of the optimum;" in output


# ------------------------------------------------------------------ the derivation of a symbolic optimum


def test_a_symbolic_optimum_shows_its_derivative():
    output = _calc(PARABOLA + "maximize(y)\n", _namespace()).cell_output
    r = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r}}}"
    assert ("\\begin{align}\n"
            f"  y &= - {{{r}}}^{{2}} + 3 {r} \\\\\n"
            f"  \\frac{{d y}}{{d {r}}} &= 3 - 2 {r} = 0\n"
            "\\end{align}") in output
    assert (f"It's zero at ${r} = 1.5$. Compared with the ends of the range, where $y = 1.25$ at ${r} = 0.5$ and "
            f"$y = -4.0$ at ${r} = 4.0$, it's the largest.") in output
    # before the result
    assert output.index("It's zero at") < output.index("y &=  2.25")


def test_the_intercoolers_derivative_has_its_units_and_exponents():
    output = _calc(INTERCOOLER + "minimize(w)\n", _intercooler_namespace()).cell_output
    p = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu p_{x}}}}"
    assert f"w &= \\frac{{2481}}{{{{{p}}}^{{0.2857}}}} + 80.89 {{{p}}}^{{0.2857}} - 603" in output
    assert f"&= - \\frac{{708.9}}{{{{{p}}}^{{1.2857}}}} + \\frac{{23.11}}{{{{{p}}}^{{0.7143}}}} = 0" in output
    assert f"The formula has $w$ in kJ/kg and ${p}$ in kPa." in output


def test_a_derivative_zero_only_outside_the_range():
    output = _calc("r = Design(bounds=(0.5, 1))\ny = r*(3 - r)\nmaximize(y)\n", _namespace()).cell_output
    assert "It's zero nowhere in the range: only at ${\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}} = 1.5$, outside the range." in output


def test_a_gradient_over_two_ranges():
    source = ("a = Design(bounds=(0, 2))\nb = Design(bounds=(0, 2))\nf = -(a - 1)**2 - (b - 0.5)**2 + a*b/4\n"
              "maximize(f)\n")
    output = _calc(source, _namespace()).cell_output
    assert "\\frac{\\partial f}{\\partial {\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu a}}}} &= " in output
    assert "\\frac{\\partial f}{\\partial {\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu b}}}} &= " in output
    assert "They're all zero at " in output
    assert "Compared with the 8 other candidates on the boundary of the ranges, it's the largest." in output


def test_an_expression_objectives_derivative():
    output = _calc(PARABOLA + "maximize(y - r)\n", _namespace()).cell_output
    assert "\\frac{d}{d {\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}}}\\left( " in output


def test_a_symbolic_targets_equation():
    output = _calc("r = Design(bounds=(1.6, 4))\ny = r*(3 - r)\ntarget(y, 2)\n", _namespace()).cell_output
    r = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu r}}}"
    assert f"  y &= - {{{r}}}^{{2}} + 3 {r} = 2\n" in output
    assert f"It holds at ${r} = 2.0$ (and at ${r} = 1.0$, outside the range)." in output


RADIATOR = ("T_s = Unknown('K')\nepsilon = Design(bounds=(0.1, 0.85))\n"
            "Q_in == epsilon*sigma*A*(T_s**4 - T_space**4)\n")


def _radiator_namespace():
    return _namespace(Q_in=Quantity(34.054, "W"), sigma=Quantity(5.670374e-8, "W/m^2/K^4"),
                      A=Quantity(0.24, "m^2"), T_space=Quantity(3, "K"))


def test_a_unitless_design_variable_before_a_quantity_is_solved_symbolically():
    # epsilon*sigma: sympy's operator gives way to the quantity's, which keeps
    # the units, rather than failing on float(sigma)
    namespace = _radiator_namespace()
    output = _calc(RADIATOR + "target(T_s, Quantity(293.15, 'K'))\n", namespace).cell_output
    assert "symbolically, solving for where it equals the target; 1 point evaluated." in output
    assert namespace["epsilon"] == pytest.approx(0.3388, rel=1e-3)


def test_a_celsius_targets_formula_is_in_kelvin():
    output = _calc(RADIATOR + "target(T_s, Quantity(20, 'degC'))\n", _radiator_namespace()).cell_output
    eps = r"{\color{gray}{{{}^{{\color{#3B82C4}{\scriptscriptstyle \blacklozenge}}}\mkern-2mu \epsilon}}}"
    assert f"T_{{s}} &= \\sqrt[4]{{81 + \\frac{{2.502 \\times 10^{{9}}}}{{{eps}}}}} = 293.15\\ \\mathrm{{K}}" in output
    assert "273" not in output.split("It holds")[0].split("T_{s} &= \\sqrt")[1]
    assert "The formula has $T_{s}$ in K." in output


def test_the_derivation_with_listed_values_is_the_best_ones():
    source = "r = Design(bounds=(0.5, 4))\nn = Design(values=[1, 2])\ny = r*(n + 2 - r)\nmaximize(y)\n"
    output = _calc(source, _namespace()).cell_output
    assert "With $n = 2$:" in output
    assert "&= 4 - 2 {\\color{gray}{{{}^{{\\color{#3B82C4}{\\scriptscriptstyle \\blacklozenge}}}\\mkern-2mu r}}} = 0" in output


def test_a_numeric_search_shows_no_derivation():
    output = _calc(PARABOLA + "maximize(y, method='numeric')\n", _namespace()).cell_output
    assert "It's zero" not in output and "\\frac{d y}" not in output


# ------------------------------------------------------------------ the values written, in their units


def test_a_conversion_ending_the_line_sets_the_units_written():
    # m_x's name gives kg, but the line asks for g
    namespace = _namespace()
    output = _calc("x = Design('mm', values=[1, 2])\nm_x = (Quantity(1, 'kg/m')*x).to('g')\nminimize(m_x)\n",
                   namespace).cell_output
    assert f"{namespace['m_x'].units:~P}" == "g"
    assert "m_{x} &= 1.0\\ \\mathrm{g}" in output


def test_a_temperature_objective_is_written_in_celsius():
    kilojoule.setup("thermo", units="kSI", T="degC", quiet=True)
    namespace = _namespace()
    source = ("w = Design('mm', values=[1, 2])\nT_w = Quantity(30, 'degC') + (Quantity(1, 'K/mm')*w).to('delta_degC')\n"
              "T_w <= Quantity(75, 'degC')\nminimize(T_w)\n")
    output = _calc(source, namespace).cell_output
    assert "T_{w} &= 31.0\\ \\mathrm{{}^{\\circ}C}" in output
    assert "304.15" not in output


# ------------------------------------------------------------------ the uncertainty of what's found


def _insulation():
    """Heat lost through insulation, its price and conductivity known to about 2 %"""
    return _namespace(price_ins=Quantity(400, "USD/m^3"), price_heat=Quantity(0.060, "USD/kWh", uncertainty=0.001),
                      k_ins=Quantity(0.040, "W/m/K", uncertainty=0.001), Delta_T=Quantity(40, "delta_degC"),
                      t_life=Quantity(10, "yr"))


INSULATION = ("L_ins = Design('mm', bounds=(20, 300))\n"
              "heat = (price_heat*t_life*k_ins*Delta_T/L_ins).to('USD/m^2')\n"
              "cost = heat + price_ins*L_ins\n")


@pytest.mark.parametrize("method", ["symbolic", "numeric"])
def test_what_follows_from_a_design_has_its_uncertainty(method):
    namespace = _insulation()
    output = _calc(INSULATION + f"minimize(cost, method='{method}')\ndouble = 2*cost\n", namespace).cell_output
    relative = math.hypot(0.001/0.060, 0.001/0.040)
    heat, cost = namespace["heat"], namespace["cost"]
    assert _magnitude(heat.uncertainty) == pytest.approx(relative*_magnitude(heat), rel=1e-6)
    assert _magnitude(cost.uncertainty) == pytest.approx(_magnitude(heat.uncertainty), rel=1e-6)
    # what's calculated from it afterwards too
    assert _magnitude(namespace["double"].uncertainty) == pytest.approx(2*_magnitude(cost.uncertainty), rel=1e-6)
    # the design is a choice
    assert _magnitude(namespace["L_ins"].uncertainty) == 0
    # and the report shows the digits and the ± the line worked out after it does
    result = f"&= {_shown('11', '6.0', '1.7')}\\ \\frac{{\\mathrm{{USD}}}}{{\\mathrm{{m}}^{{2}}}}"
    assert output.count("\\mathrm{cost} " + result) == 1
    assert output.count(result) == 2


def test_the_designs_compared_with_the_best_show_their_uncertain_digits():
    output = _calc(INSULATION + "minimize(cost)\n", _insulation()).cell_output
    compared = output.split("Compared with the ends of the range")[1].split("it's the smallest")[0]
    assert f"= {_shown('4', '29', '13')}" in compared and f"= {_shown('148', '.05', '0.84')}" in compared


def test_equations_solved_at_a_design_give_its_values_their_uncertainty():
    # q is solved for at each design, and cost depends on it
    namespace = _insulation()
    source = ("L_ins = Design('mm', bounds=(20, 300))\nq = Unknown('W/m^2')\nq*L_ins == k_ins*Delta_T\n"
              "cost = (price_heat*t_life*q + price_ins*L_ins).to('USD/m^2')\nminimize(cost)\n")
    _calc(source, namespace)
    q, cost = namespace["q"], namespace["cost"]
    assert _magnitude(q.uncertainty) == pytest.approx(_magnitude(q)*0.001/0.040, rel=1e-5)
    heat = _magnitude(cost, "USD/m^2") - _magnitude(400*namespace["L_ins"], "m")
    assert _magnitude(cost.uncertainty) == pytest.approx(heat*math.hypot(0.001/0.060, 0.001/0.040), rel=1e-5)


def test_a_missed_target_is_missed_by_an_uncertain_amount():
    # a size from a list is exact however it's typed
    namespace = _namespace(K=Quantity(1.50, "kPa*in**5", uncertainty=0.01))
    source = ("D = Design('in', values=[Quantity(0.5, 'in'), Quantity(0.75, 'in'), 1])\ndp = K/D**5\n"
              "target(dp, Quantity(10, 'kPa'))\n")
    output = _calc(source, namespace).cell_output
    dp = namespace["dp"]
    assert _magnitude(dp.uncertainty) == pytest.approx(0.01/0.75**5, rel=1e-6)
    assert _magnitude(namespace["D"].uncertainty) == 0
    assert f"is ${_shown('3.6', '79', '0.042')}\\ \\mathrm{{kPa}}$ (37 %) below the target" in output
    assert (f"the nearest result above it is ${_shown('48', '.00', '0.32')}\\ \\mathrm{{kPa}}$, "
            "at $D = 0.5\\ \\mathrm{in}$") in output


def test_a_trade_offs_front_has_its_uncertainty():
    namespace = _insulation()
    source = ("L_ins = Design('mm', values=[50, 100, 200])\n"
              "heat = (price_heat*t_life*k_ins*Delta_T/L_ins).to('USD/m^2')\n"
              "insulation = (price_ins*L_ins).to('USD/m^2')\nfront = tradeoff(minimize=[heat, insulation])\n")
    _calc(source, namespace)
    front = namespace["front"]
    heat = front["heat"]
    relative = math.hypot(0.001/0.060, 0.001/0.040)
    assert heat.uncertainty.magnitude == pytest.approx(relative*heat.magnitude, rel=1e-6)
    assert _magnitude(front[0]["heat"].uncertainty) == pytest.approx(relative*_magnitude(front[0]["heat"]), rel=1e-6)
    assert not front["L_ins"].uncertainty.magnitude.any()


def test_uncertainty_turned_off_is_off_for_a_design_too():
    params["uncertainty.track"] = False
    namespace = _insulation()
    output = _calc(INSULATION + "minimize(cost)\n", namespace).cell_output
    assert _magnitude(namespace["cost"].uncertainty) == 0
    assert "\\mathrm{cost} &= 116.04" in output
