"""The dynamics preset: its names, its tables by instant or point, the
units an undefined name takes, and what it leaves alone elsewhere"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Unknown, params
from kilojoule import _setup
from kilojoule._showcalc import unknowns
from kilojoule.display import Calculations
from kilojoule.units import Quantity

SYMBOLS = {"t": "time", "s": "position", "r": "position_vector", "v": "velocity", "a": "acceleration",
           "theta": "angle", "omega": "angular_velocity", "alpha": "angular_acceleration"}


@pytest.fixture
def notebook():
    """A notebook's names after its first two lines, set back to thermo afterward"""
    import kilojoule.symbols as symbols

    namespace = {name: getattr(symbols, name) for name in symbols.__all__}
    namespace.update(kj=kj, np=np)
    yield namespace
    unknowns.reset()
    kj.setup("thermo", quiet=True)
    params.reset(user_file=False)
    unknowns.reset()


def _setup_in(namespace, *args, **kwargs):
    """``kj.setup(...)`` as a notebook with these names runs it"""
    from unittest import mock

    with mock.patch.object(_setup, "_notebook_namespace", lambda depth=2: namespace):
        kj.setup(*args, quiet=True, **kwargs)


def _shown(namespace, source, **kwargs):
    return " ".join(Calculations(namespace=namespace, input_string=source, **kwargs).cell_output.split())


def test_its_symbols_are_its_columns(notebook):
    _setup_in(notebook, "dynamics")
    for symbol, full in SYMBOLS.items():
        assert notebook[symbol].full_name == full, symbol
        assert notebook[symbol] is getattr(kj, symbol) is notebook[full]
    assert [kj.states.dict[key].full_name for key in kj.states.columns] == list(SYMBOLS.values())
    assert notebook["Delta_s"].full_name == "Delta_position"
    assert notebook["Delta_t"].full_name == "Delta_time"
    assert notebook["Delta_omega"].full_name == "Delta_angular_velocity"


@pytest.mark.parametrize("system, length", [("SI", "m"), ("USCS", "ft")])
def test_its_units(notebook, system, length):
    _setup_in(notebook, "dynamics", units=system)
    units = {name: f"{Quantity(1, notebook[name].units).units:~}" for name in SYMBOLS}
    assert units == {"t": "s", "s": length, "r": length, "v": f"{length} / s", "a": f"{length} / s ** 2",
                     "theta": "rad", "omega": "rad / s", "alpha": "rad / s ** 2"}


def test_other_presets_keep_their_names_and_leave_the_new_ones_free(notebook):
    import kilojoule.symbols as symbols

    for preset in ("thermo", "humid air", "fluids", "heat transfer"):
        _setup_in(notebook, preset)
        assert notebook["s"].full_name == "specific_entropy" and notebook["v"].full_name == "specific_volume"
        assert notebook["omega"].full_name == "humidity_ratio"
        assert notebook["Delta_s"].full_name == "Delta_specific_entropy"
        for name in ("t", "r", "a", "theta", "alpha", "position", "time", "Delta_t"):
            assert name not in notebook and not hasattr(kj, name) and name not in symbols.__all__, (preset, name)


def test_switching_back_gives_the_names_and_units_back(notebook):
    before = {name: (notebook[name].full_name, notebook[name].units) for name in ("s", "v", "omega", "Delta_s")}
    _setup_in(notebook, "dynamics")
    _setup_in(notebook, "thermo")
    assert {name: (notebook[name].full_name, notebook[name].units) for name in before} == before
    assert "t" not in notebook and "alpha" not in notebook
    assert kj.processes.dict.own("Delta_position").units != kj.processes.dict.own("Delta_s").units


def test_a_notebooks_own_value_under_one_of_the_names_is_kept(notebook):
    notebook["t"] = Quantity(5, "s")
    _setup_in(notebook, "dynamics")
    assert notebook["t"].magnitude == 5
    _setup_in(notebook, "thermo")
    assert notebook["t"].magnitude == 5


def test_instants_and_the_changes_between_them(notebook):
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, (
        't[1] = Quantity(0, "s")\ns[1] = Quantity(2, "m")\nv[1] = Quantity(3, "m/s")\n'
        't[2] = Quantity(4, "s")\ns[2] = Quantity(-1, "m")\nv[2] = Quantity(-2, "m/s")\n'
        'v_avg = Delta_s[1, 2]/Delta_t[1, 2]\na_avg = Delta_v[1, 2]/Delta_t[1, 2]\n'))
    assert r"\frac{ {\Delta{}s}_{ 1\to{}2 } }{ {\Delta{}t}_{ 1\to{}2 } }" in output
    assert notebook["v_avg"].to("m/s").magnitude == pytest.approx(-0.75)
    assert notebook["a_avg"].to("m/s^2").magnitude == pytest.approx(-1.25)


def test_an_angle_and_an_angular_speed_are_kept_in_radians(notebook):
    _setup_in(notebook, "dynamics")
    _shown(notebook, 'theta[1] = Quantity(30, "deg")\nomega[1] = Quantity(120, "rpm")\n')
    assert kj.states[1, "theta"].magnitude == pytest.approx(np.pi/6)
    assert kj.states[1, "omega"].magnitude == pytest.approx(4*np.pi)


def test_undefined_names_take_their_units_from_their_spelling(notebook):
    _setup_in(notebook, "dynamics")
    _shown(notebook, (
        'v_0 = Quantity(20, "m/s")\na_c = Quantity(-9.81, "m/s^2")\n'
        '0 == v_0 + a_c*t_top\ns_top == v_0*t_top + a_c*t_top**2/2\n'
        'omega_2 = Quantity(10, "rad/s")\nr_B = Quantity(0.2, "m")\n'
        'v_B == omega_2*r_B\nalpha_2*r_B == Quantity(3, "m/s^2")\n'), solve=True)
    assert notebook["t_top"].to("s").magnitude == pytest.approx(20/9.81)
    assert notebook["s_top"].to("m").magnitude == pytest.approx(20**2/(2*9.81))
    assert f"{notebook['v_B'].units:~}" == "m / s" and notebook["v_B"].magnitude == pytest.approx(2.0)
    assert f"{notebook['alpha_2'].units:~}" == "rad / s ** 2" and notebook["alpha_2"].magnitude == pytest.approx(15.0)


def test_a_coordinate_is_a_length_that_may_be_negative(notebook):
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, 'x_B + Quantity(3, "m") == Quantity(1, "m")\n', solve=True)
    assert "Not solved" not in output
    assert notebook["x_B"].to("m").magnitude == pytest.approx(-2.0)
    declared = _shown(notebook, 'd = Unknown("m")\nd + Quantity(3, "m") == Quantity(1, "m")\n', solve=True)
    assert "Not solved" not in declared and notebook["d"].to("m").magnitude == pytest.approx(-2.0)


def test_another_presets_names_are_the_notebooks_own(notebook):
    # x, h and rho are the quality, the enthalpy and the density elsewhere: here a notebook's own
    _setup_in(notebook, "dynamics")
    for name in ("x", "y", "h", "T", "p", "m", "rho", "phi", "Delta_T", "quality", "temperature"):
        assert name not in notebook, name
    assert notebook["v"].full_name == "velocity" and notebook["Delta_s"].full_name == "Delta_position"
    assert kj.x.full_name == "quality"  # kj.x is still kiloJoule's name for the column
    # a name that starts like one of them takes no units from it: T_1 is the notebook's own
    assert unknowns.units_from_name("T_1") == (None, None) and unknowns.units_from_name("m_A") == (None, None)
    assert unknowns.units_from_name("v_0")[0] == "m/s"
    output = _shown(notebook, (
        'x == Quantity(3, "m/s")*Quantity(2, "s")\nh_max == x/2\nrho*Quantity(2, "1/s") == Quantity(8, "m/s")\n'
        'Quantity(5, "m/s")*sin(phi) == Quantity(2, "m/s")\n'), solve=True)
    assert "Not solved" not in output and "Not used" not in output
    assert notebook["x"].to("m").magnitude == pytest.approx(6.0)
    assert notebook["h_max"].to("m").magnitude == pytest.approx(3.0)
    assert notebook["rho"].to("m").magnitude == pytest.approx(4.0)
    assert np.sin(float(getattr(notebook["phi"], "magnitude", notebook["phi"]))) == pytest.approx(0.4)


@pytest.mark.parametrize("system, length", [("SI", "m"), ("USCS", "ft")])
def test_the_names_that_are_lengths(notebook, system, length):
    _setup_in(notebook, "dynamics", units=system)
    for name in ("x", "x_B", "y_A", "z", "h", "h_max", "d_2", "L", "L_AB", "R", "R_o", "rho", "rho_1"):
        assert unknowns.units_from_name(name)[0] == length, name
    for name in ("L_ratio", "k", "T_1"):
        assert unknowns.units_from_name(name) == (None, None), name
    _setup_in(notebook, "thermo")
    assert unknowns.units_from_name("L") == (None, None)
    assert unknowns.units_from_name("h_1")[0] != length and unknowns.units_from_name("rho_1")[0] != length


def test_the_names_come_back_with_another_preset(notebook):
    _setup_in(notebook, "dynamics")
    assert "x" not in notebook and "h" not in notebook
    _setup_in(notebook, "thermo")
    assert notebook["x"].full_name == "quality" and notebook["h"].full_name == "specific_enthalpy"
    assert notebook["T"].full_name == "temperature" and notebook["Delta_T"].full_name == "Delta_temperature"
    assert unknowns.units_from_name("h_max")[0] is not None


def test_elsewhere_x_is_a_quality_and_a_length_is_positive(notebook):
    _setup_in(notebook, "thermo")
    _shown(notebook, 'x_B == 0.5*x_C\nx_C == Quantity(0.8, "")\n', solve=True)
    assert notebook["x_B"].dimensionless and notebook["x_B"].magnitude == pytest.approx(0.4)
    assert params["solver.positive_lengths"] is True
    output = _shown(notebook, 'd = Unknown("m")\nd + Quantity(3, "m") == Quantity(1, "m")\n', solve=True)
    assert "positive" in output


def test_vectors_show_with_unit_vectors(notebook):
    _setup_in(notebook, "dynamics")
    assert params["display.vector_form"] == "ijk"
    output = _shown(notebook, 'r_A = kj.vector([0.3, 0.4, 0], "m")\n')
    assert r"\mathbf{i}" in output and "pmatrix" not in output


def test_the_line_setup_prints_names_no_temperature(notebook, capsys):
    from unittest import mock

    with mock.patch.object(_setup, "_notebook_namespace", lambda depth=2: notebook):
        kj.setup("dynamics")
    printed = capsys.readouterr().out
    assert "set up for dynamics: SI units, states and processes tables empty" in printed


# -- vectors at points, and one point as seen from another


def _numbers(quantity, units):
    return np.asarray(quantity.to(units).magnitude, dtype=float)


def test_a_point_has_vectors_in_the_table(notebook):
    _setup_in(notebook, "dynamics")
    _shown(notebook, 'r["A"] = kj.vector([0, 0.3, 0], "m")\nv["A"] = kj.vector([0, -3.0, 0], "m/s")\n')
    assert np.allclose(_numbers(kj.states["A", "v"], "m/s"), [0, -3, 0])
    assert np.allclose(_numbers(notebook["r"]["A"], "m"), [0, 0.3, 0])


def test_one_point_seen_from_another_comes_from_the_two(notebook):
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, (
        'r["A"] = kj.vector([0, 0.3, 0], "m")\nr["B"] = kj.vector([0.4, 0, 0], "m")\n'
        'd = kj.norm(r["B", "A"])\n'))
    r = notebook["r"]
    assert ("B", "A") in r and ("A", "C") not in r
    assert np.allclose(_numbers(r["B", "A"], "m"), [0.4, -0.3, 0])
    assert np.allclose(_numbers(r["A", "B"], "m"), [-0.4, 0.3, 0])
    assert notebook["d"].to("m").magnitude == pytest.approx(0.5)
    assert r"\boldsymbol{{r}}_{ B/A }" in output and "Unknowns" not in output


def test_a_point_named_as_a_substance_is_still_a_point(notebook):
    # 'C' is carbon where a second index is a species: here it is the car the rain is seen from
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, (
        'v["C"] = kj.vector([20, 0], "m/s")\nv["R"] = kj.vector([0, -8], "m/s")\n'
        'v_rain = kj.norm(v["R", "C"])\n'))
    assert r"\boldsymbol{{v}}_{ R/C }" in output and "C},R" not in output
    assert notebook["v_rain"].to("m/s").magnitude == pytest.approx(21.5407, abs=1e-3)


def test_one_point_seen_from_another_can_be_given(notebook):
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, (
        'v["A"] = kj.vector([0, -3.0, 0], "m/s")\n'
        'r["B", "A"] = kj.vector([0.4, -0.3, 0], "m")\n'
        'omega["AB"] = Quantity(7.5, "rad/s", exact=True)\n'
        'v["B", "A"] = kj.cross(kj.vector([0, 0, omega["AB"]]), r["B", "A"])\n'
        'v["B"] = v["A"] + v["B", "A"]\n'))
    assert r"\boldsymbol{{v}}_{ B/A } &= {\omega}_{ {\mathrm{AB}} }\,\mathbf{k} \times \boldsymbol{{r}}_{ B/A }" in output
    assert np.allclose(_numbers(notebook["v"]["B"], "m/s"), [2.25, 0, 0])
    assert "B/A" in kj.states.rows


def test_the_solver_finds_a_bodys_angular_velocity_from_the_vector_equation(notebook):
    _setup_in(notebook, "dynamics")
    output = _shown(notebook, (
        'r["B", "A"] = kj.vector([0.4, -0.3, 0], "m")\n'
        'v["A"] = kj.vector([0, -3.0, 0], "m/s")\n'
        'v["B"] = kj.vector([v_Bx, 0, 0])\n'
        'v["B"] == v["A"] + kj.cross(kj.vector([0, 0, omega_AB]), r["B", "A"])\n'), solve=True)
    assert "Not solved" not in output and r"\checkmark" in output
    assert notebook["omega_AB"].to("rad/s").magnitude == pytest.approx(7.5)
    assert notebook["v_Bx"].to("m/s").magnitude == pytest.approx(2.25)
    assert r"\mathrm{Vel}" not in output  # the column is shown under its symbol here, v


def test_elsewhere_a_second_index_is_still_a_species(notebook):
    _setup_in(notebook, "thermo")
    assert not notebook["v"].relative and not kj.states.dict.own("position_vector").relative
    with pytest.raises(Exception, match="substance"):
        notebook["v"]["B", "A"]
