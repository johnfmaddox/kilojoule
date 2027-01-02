# -*- coding: utf-8 -*-
"""Tests for the uncertainty that kj.conduction's grids and kj.radiation's
enclosures carry from what they're given into their results, checked
against solving by hand with each value moved and against the formulas'"""

import math
import warnings

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule._uncertainty import _core
from kilojoule.conduction import Grid
from kilojoule.radiation import Enclosure, area, rectangle, view_factor


def exact(value, units):
    return Quantity(value, units, uncertainty=0)


def given(value, units, uncertainty):
    return Quantity(value, units, uncertainty=uncertainty)


def size(value):
    spread = _core.spread_of(value)
    return 0.0 if spread is None else spread.size()


# ---------------------------------------------------------------------- grids

def wall(k=exact(1.5, "W/m/K"), h=exact(25, "W/m^2/K"), T_hot=exact(100, "degC"), T_inf=exact(20, "degC"), width=exact(20, "cm"),
         height=exact(10, "cm"), **more):
    grid = Grid(width=width, height=height, dx=exact(1, "cm"), k=k, **more)
    hot = grid.fix(T_hot, "left")
    air = grid.convection(h, T_inf, "right")
    return grid, hot, air


def test_a_walls_heat_rate_has_the_uncertainty_of_its_resistances():
    k, h = given(1.5, "W/m/K", 0.03), given(25, "W/m^2/K", 0.5)
    T_hot, T_inf = given(100, "degC", 1), given(20, "degC", 2)
    L, H = given(20, "cm", 0.3), given(10, "cm", 0.2)
    grid, hot, air = wall(k, h, T_hot, T_inf, L, H)
    T = grid.solve()
    q = H*(T_hot - T_inf)/(L/k + 1/h)
    assert hot.heat_rate.to("W/m").magnitude == pytest.approx(q.to("W/m").magnitude, rel=1e-9)
    assert size(hot.heat_rate) == pytest.approx(size(q.to("W/m")), rel=2e-3)
    T_s = T_inf + q/(h*H)
    assert size(T[5, -1]) == pytest.approx(size(T_s), rel=2e-3)
    assert size(T[5, 0]) == pytest.approx(1, rel=1e-6) and size(grid.T[5, 0]) == size(T[5, 0])
    # the same causes: what goes in on the left leaves on the right, to rounding
    assert size(hot.heat_rate + air.heat_rate) < 1e-9*size(hot.heat_rate)
    assert size(grid.heat_rate("left")) == size(hot.heat_rate)


def test_what_a_grid_is_given_by_region():
    k_2 = given(0.5, "W/m/K", 0.05)
    grid, hot, _ = wall()
    grid.material(lambda x, y: x > exact(10, "cm"), k=k_2)
    grid.generation(given(5, "kW/m^3", 0.5), lambda x, y: x < exact(10, "cm"))
    grid.heat_flux(given(300, "W/m^2", 20), "top")
    grid.solve()

    def by_hand(k_2=0.5, q_dot=5.0, q=300.0):
        other, hot, _ = wall()
        other.material(lambda x, y: x > exact(10, "cm"), k=exact(k_2, "W/m/K"))
        other.generation(exact(q_dot, "kW/m^3"), lambda x, y: x < exact(10, "cm"))
        other.heat_flux(exact(q, "W/m^2"), "top")
        other.solve()
        return hot.heat_rate.magnitude, other.T.to("K").magnitude
    pairs = [(by_hand(k_2=0.55), by_hand(k_2=0.45)), (by_hand(q_dot=5.5), by_hand(q_dot=4.5)), (by_hand(q=320.0), by_hand(q=280.0))]
    expected = math.sqrt(sum(((more[0] - less[0])/2)**2 for more, less in pairs))
    assert size(hot.heat_rate) == pytest.approx(expected, rel=1e-9)
    of_T = np.sqrt(sum(((more[1] - less[1])/2)**2 for more, less in pairs))
    assert size(grid.T) == pytest.approx(of_T, rel=1e-9, abs=1e-9)


def test_a_grids_size_is_followed_where_every_region_goes_with_it():
    # generation in a square rod held at one temperature: the middle's rise goes as its side squared
    W = given(20, "cm", 0.5)
    rod = Grid(width=W, height=W, dx=exact(1, "cm"), k=exact(1.5, "W/m/K"))
    rod.generation(exact(50, "kW/m^3"))
    rod.fix(exact(20, "degC"), "outside")
    T = rod.solve()
    rise = T[10, 10] - exact(20, "degC")
    assert size(rise)/rise.magnitude == pytest.approx(2*0.5/20, rel=1e-3)
    # a region picked by a function doesn't say how it changes with the side
    rod.remove(lambda x, y: (abs(x - exact(10, "cm")) < exact(2, "cm")) & (abs(y - exact(10, "cm")) < exact(2, "cm")))
    with pytest.warns(kj.UncertaintyWarning, match="width or height is left out"):
        rod.solve()
    assert size(rod.T) == pytest.approx(np.zeros((21, 21)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = Grid(width=exact(20, "cm"), height=exact(20, "cm"), dx=exact(1, "cm"), k=given(1.5, "W/m/K", 0.1))
        plain.fix(exact(20, "degC"), lambda x, y: x < exact(5, "cm"))
        plain.convection(exact(25, "W/m^2/K"), exact(80, "degC"), "right")
        assert np.nanmax(size(plain.solve())) > 0


def test_what_a_value_does_not_change_has_none_of_its_uncertainty():
    # all the heat generated leaves, whatever the conductivity: rounding isn't an uncertainty
    grid = Grid(width=exact(20, "cm"), height=exact(10, "cm"), dx=exact(1, "cm"), k=given(1.5, "W/m/K", 0.1))
    sides = grid.fix(exact(20, "degC"), ["left", "right"])
    grid.generation(exact(50, "kW/m^3"))
    grid.solve()
    assert sides.heat_rate.magnitude == pytest.approx(-1000) and size(sides.heat_rate) == 0
    assert size(grid.T[5, 10]) > 1 and size(grid.T[5, 0]) == 0


def test_a_transient_starts_from_an_uncertain_solution():
    def run(k):
        grid = Grid(width=exact(20, "cm"), height=exact(10, "cm"), dx=exact(1, "cm"), k=k, rho=exact(2000, "kg/m^3"),
                    c_p=exact(850, "J/kg/K"))
        grid.remove(lambda x, y: (x > exact(10, "cm")) & (y > exact(5, "cm")))
        grid.fix(exact(100, "degC"), "left")
        grid.convection(exact(25, "W/m^2/K"), exact(20, "degC"), "right")
        start = grid.solve()
        grid.convection(exact(200, "W/m^2/K"), exact(0, "degC"), "top")
        return grid.transient(start, dt=exact(1, "min"), t_end=exact(20, "min")).T
    T = run(given(1.5, "W/m/K", 0.1))
    by_hand = abs(run(exact(1.6, "W/m/K")).magnitude - run(exact(1.4, "W/m/K")).magnitude)/2
    material = ~np.isnan(by_hand)
    assert np.array_equal(material, ~np.isnan(T.magnitude))
    # the conductivity changes the start and what follows together
    assert size(T)[material] == pytest.approx(by_hand[material], rel=1e-3, abs=2e-4)


def test_temperatures_in_time_have_it_at_each_time():
    values = dict(k=(1.5, "W/m/K", 0.1), rho=(2000, "kg/m^3", 40), c_p=(850, "J/kg/K", 30), h=(35, "W/m^2/K", 5),
                  T_inf=(260, "degC", 4), T_i=(20, "degC", 1))

    def result(method="implicit", **moved):
        g = {name: moved.get(name, exact(number, units)) for name, (number, units, _) in values.items()}
        grid = Grid(width=exact(20, "cm"), height=exact(2, "cm"), dx=exact(1, "cm"), k=g["k"], rho=g["rho"], c_p=g["c_p"])
        side = grid.convection(g["h"], g["T_inf"], "right")
        dt = exact(60 if method == "implicit" else 20, "s")
        return grid.transient(g["T_i"], dt=dt, t_end=exact(1, "hr"), method=method), side
    for method in ("implicit", "explicit"):
        found, side = result(method, **{name: given(*value) for name, value in values.items()})
        changes, rates = [], []
        for name, (number, units, uncertainty) in values.items():
            more, less = (result(method, **{name: exact(number + sign*uncertainty, units)}) for sign in (1, -1))
            changes.append((more[0].T.magnitude - less[0].T.magnitude)/2)
            rates.append((more[1].heat_rate.magnitude - less[1].heat_rate.magnitude)/2)
        assert size(found.T) == pytest.approx(np.sqrt(sum(change**2 for change in changes)), rel=1e-6)
        assert size(found.at(20, 1)[-1]) == pytest.approx(size(found.T)[-1, 1, 20])
        assert size(side.heat_rate) == pytest.approx(math.sqrt(sum(rate**2 for rate in rates)), rel=1e-6)
        assert size(found.T)[0] == pytest.approx(np.ones((3, 21)))        # the start's own, to begin with


def test_a_result_in_time_stays_what_it_was():
    grid = Grid(width=exact(20, "cm"), height=exact(2, "cm"), dx=exact(1, "cm"), k=given(1.5, "W/m/K", 0.1),
                rho=exact(2000, "kg/m^3"), c_p=exact(850, "J/kg/K"))
    grid.convection(exact(35, "W/m^2/K"), exact(260, "degC"), "right")
    first = grid.transient(exact(20, "degC"), dt=exact(1, "min"), t_end=exact(30, "min"))
    alone = first.T.magnitude.copy()
    grid.material(None, k=exact(0.2, "W/m/K"))          # the grid goes on, before the first result's uncertainty is read
    grid.convection(exact(10, "W/m^2/K"), exact(0, "degC"), "left")
    second = grid.transient(exact(20, "degC"), dt=exact(1, "min"), t_end=exact(30, "min"))
    assert first.T.magnitude == pytest.approx(alone, rel=1e-12) and np.max(size(first.T)) > 1
    assert np.max(size(second.T)) == 0 and abs(second.T.magnitude - alone).max() > 10


def test_the_settings_say_what_a_grid_follows():
    grid, hot, _ = wall(k=given(1.5, "W/m/K", 0.1), rho=exact(2000, "kg/m^3"), c_p=exact(850, "J/kg/K"))
    grid.solve()
    with _core.following("off"):
        assert size(hot.heat_rate) == 0
    with _core.following("quick"):                      # one solution more for each value
        assert size(hot.heat_rate) > 0
    result = grid.transient(exact(20, "degC"), dt=exact(1, "min"), t_end=exact(10, "min"))
    with _core.following("quick"):                      # many of them
        assert np.max(size(result.T)) == 0
    assert np.max(size(result.T)) > 0
    with _core.following("monte-carlo"), pytest.warns(kj.UncertaintyWarning, match="the grid have their uncertainty to first order"):
        assert _core.spread_of(result.T).linear


# ----------------------------------------------------------------- enclosures

def kiln(A_1=exact(1, "m^2"), T_1=exact(500, "K"), epsilon=0.8, F=0.5):
    oven = Enclosure()
    oven.surface("heater", A=A_1, epsilon=epsilon, T=T_1)
    oven.surface("load", A=exact(1, "m^2"), epsilon=0.8, T=exact(300, "K"))
    oven.surface("walls", A=exact(2, "m^2"), q=0)
    oven.view_factor("heater", "load", F)
    return oven.solve()


def test_an_enclosures_results_change_as_they_do_by_hand():
    oven = kiln(given(1, "m^2", 0.05), given(500, "K", 5), given(0.8, "", 0.04), given(0.5, "", 0.02))
    moves = [("A_1", exact(1.05, "m^2"), exact(0.95, "m^2")), ("T_1", exact(505, "K"), exact(495, "K")),
             ("epsilon", 0.84, 0.76), ("F", 0.52, 0.48)]
    for read in (lambda oven: oven.q["heater"], lambda oven: oven.q["load"], lambda oven: oven.T["walls"], lambda oven: oven.J["load"],
                 lambda oven: oven.exchange("heater", "walls"), lambda oven: oven.F[1, 2]):
        by_hand = math.sqrt(sum(((read(kiln(**{name: more})) - read(kiln(**{name: less}))).magnitude/2)**2 for name, more, less in moves))
        assert size(read(oven)) == pytest.approx(by_hand, rel=1e-6)
    assert size(oven.T["heater"]) == pytest.approx(5) and size(oven.q["walls"]) == 0
    assert size(oven.q["heater"] + oven.q["load"]) < 1e-6*size(oven.q["heater"])


def test_an_enclosure_of_two_surfaces_has_its_formulas():
    A, T_1 = given(0.3, "m^2", 0.01), given(500, "K", 4)
    epsilon_1, epsilon_2 = given(0.8, "", 0.05), given(0.5, "", 0.05)
    pipe = Enclosure()
    pipe.surface("inner", A=A, epsilon=epsilon_1, T=T_1)
    pipe.surface("outer", A=exact(0.6, "m^2"), epsilon=epsilon_2, T=exact(300, "K"))
    pipe.view_factor("inner", "outer", 1)
    expected = kj.formulas.two_surface_enclosure(A_1=A, A_2=exact(0.6, "m^2"), F_12=1, T_1=T_1, T_2=exact(300, "K"),
                                                 epsilon_1=epsilon_1, epsilon_2=epsilon_2, geometry="general").to("W")
    assert pipe.q["inner"].magnitude == pytest.approx(expected.magnitude)
    assert size(pipe.q["inner"]) == pytest.approx(size(expected), rel=5e-3)


def test_view_factors_that_follow_from_others_change_with_them():
    # all three of the heater's given: the last follows from the first two, and can't change alone
    F = given(0.5, "", 0.02)
    oven = Enclosure()
    oven.surface("heater", A=exact(1, "m^2"), epsilon=0.8, T=exact(500, "K"))
    oven.surface("load", A=exact(1, "m^2"), epsilon=0.8, T=exact(300, "K"))
    oven.surface("walls", A=exact(2, "m^2"), q=0)
    for surface, value in (("heater", 0), ("load", F), ("walls", 1 - F)):
        oven.view_factor("heater", surface, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        oven.solve()
        assert size(oven.q["heater"]) == pytest.approx(size(kiln(F=F).q["heater"]), rel=1e-9)
        assert size(oven.F[0]) == pytest.approx([0, 0.02, 0.02]) and size(oven.F[2, 0]) == pytest.approx(0.01)
    assert (oven.F.magnitude.sum(axis=1)) == pytest.approx([1, 1, 1])


def test_an_emissivity_near_one_goes_one_way():
    oven = kiln(epsilon=given(0.99, "", 0.02))              # 1.01 isn't an emissivity
    less = kiln(epsilon=0.97)
    assert size(oven.q["heater"]) == pytest.approx(oven.q["heater"].magnitude - less.q["heater"].magnitude, rel=1e-6)


def test_the_enclosures_table_shows_it():
    oven = kiln(given(1, "m^2", 0.05))
    lines = oven.table().splitlines()
    assert "1.00 ± 0.05" in lines[1] and "±" in oven._repr_html_() and len({len(line) for line in lines}) == 1
    exact_one = kiln().table()
    assert "±" not in exact_one and exact_one.splitlines()[0] == (
        "surface         A (m²)      ε     T (K)       q (W)    J (W/m²)")


def test_monte_carlo_draws_an_enclosures_values():
    with _core.following("monte-carlo"):
        oven = kiln(T_1=given(500, "K", 5))
        q = oven.q["heater"]
        assert _core.spread_of(q).draws is not None and size(q) > 0


def test_polygons_with_units_give_their_uncertainty():
    L, W, H = given(4, "m", 0.04), exact(3, "m"), given(2, "m", 0.03)
    zero = exact(0, "m")
    floor = rectangle([zero, zero, zero], [L, zero, zero], [zero, W, zero])
    ceiling = rectangle([zero, zero, H], [L, zero, zero], [zero, W, zero])
    assert area(floor).magnitude == pytest.approx(12) and size(area(floor)) == pytest.approx(0.12, rel=1e-6)
    F = view_factor(floor, ceiling)
    closed = kj.formulas.view_factor_3d(geometry="aligned parallel rectangles", X=L, Y=W, L=H)
    assert F.magnitude == pytest.approx(closed.magnitude, rel=1e-6) and size(F) == pytest.approx(size(closed), rel=1e-3)
    assert isinstance(view_factor([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [(0, 0, 1), (1, 0, 1), (1, 1, 1)]), float)


def test_a_heat_rate_by_side_carries_its_uncertainty():
    grid = kj.conduction.Grid(width=Quantity(40, "mm"), height=Quantity(20, "mm"), dx=Quantity(5, "mm"),
                              k=Quantity(1.5, "W/m/K", uncertainty=0.15))
    hot = grid.fix(Quantity(400, "K"), ["left", "top"])
    grid.fix(Quantity(300, "K"), "right")
    grid.solve()
    left, top = grid.heat_rate("left"), grid.heat_rate("top")
    # every heat rate goes with the conductivity
    assert size(left)/left.magnitude == pytest.approx(0.1) == pytest.approx(size(top)/top.magnitude)
    # the two sides share that cause, so together they are the whole boundary's
    assert size(left + top) == pytest.approx(size(hot.heat_rate))
    assert size(grid.heat_rate(["left", "top"]) - hot.heat_rate) == pytest.approx(0, abs=1e-9)


def test_a_polygon_with_each_corner_uncertain_has_an_area():
    def at(value):
        return Quantity(value, "m", uncertainty=0.01)

    found = kj.radiation.area([[at(0), at(0), at(0)], [at(4), at(0), at(0)], [at(4), at(3), at(0)], [at(0), at(3), at(0)]])
    # each of the eight coordinates in the plane moves the area by half the side it's across from
    assert found.magnitude == pytest.approx(12) and size(found) == pytest.approx(0.01*(4*1.5**2 + 4*2**2)**0.5, rel=1e-3)


def test_a_view_factor_has_the_uncertainty_of_every_coordinate():
    def at(x, y, z, of=()):
        return [given(v, "m", 0.01) if i in of else exact(v, "m") for i, v in enumerate((x, y, z))]

    def outline(z, of):
        return [at(0, 0, z, of), at(4, 0, z, of), at(4, 3, z, of), at(0, 3, z, of)]

    floor = outline(0, ())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        across, out = (view_factor(floor, outline(2, of)) for of in ((0, 1), (2,)))
        every = view_factor(floor, outline(2, (0, 1, 2)))
    # by symmetry, each corner gives a quarter of what moving the whole ceiling up does
    closed = kj.formulas.view_factor_3d(geometry="aligned parallel rectangles", X=exact(4, "m"), Y=exact(3, "m"),
                                        L=given(2, "m", 0.01))
    assert size(out) == pytest.approx(size(closed)/2, rel=1e-3)
    assert size(every) == pytest.approx(math.hypot(size(across), size(out)), rel=1e-6)
