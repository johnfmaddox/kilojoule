# -*- coding: utf-8 -*-
"""Array arguments: a lookup or formula given an array for one argument
and single values for the others gives an array, arrays given together
broadcast, and a list of quantities is an array of them"""

import numpy as np
import pytest

import kilojoule as kj
from kilojoule import Quantity
from kilojoule._broadcast import as_array, elementwise


def Q(value, units):
    return Quantity(value, units)


def test_a_list_of_quantities_is_an_array_in_the_first_ones_units():
    values = as_array([Q(300, "K"), Q(80, "degC")])
    assert values.units == Q(1, "K").units
    assert values.magnitude == pytest.approx([300, 353.15])
    assert as_array([1, 2.5]).tolist() == [1, 2.5]
    assert as_array("text") == "text" and as_array(()) == ()
    with pytest.raises(TypeError, match="must all convert to K"):
        as_array([Q(300, "K"), Q(1, "m")])


def test_elementwise_broadcasts_and_keeps_units():
    calls = []

    def lookup(a, b):
        calls.append((a, b))
        return a * b

    result = elementwise(lookup, dict(a=Q([[1.0], [2.0]], "m"), b=np.array([1.0, 2.0, 3.0])))
    assert result.shape == (2, 3) and result.units == Q(1, "m").units
    assert result.magnitude.tolist() == [[1, 2, 3], [2, 4, 6]]
    assert len(calls) == 6
    assert elementwise(lookup, dict(a=2.0, b=3.0)) == 6
    with pytest.raises(ValueError, match="don't broadcast together: a \\(3,\\), b \\(2,\\)"):
        elementwise(lookup, dict(a=np.ones(3), b=np.ones(2)))


def test_realfluid_broadcasts():
    water = kj.realfluid.Properties("Water")
    h = water.h(T=Q([[300.0], [350.0]], "K"), p=Q([1.0, 2.0, 3.0], "bar"))
    assert h.shape == (2, 3)
    assert h[1, 2].to("kJ/kg").magnitude == pytest.approx(
        water.h(T=Q(350, "K"), p=Q(3, "bar")).to("kJ/kg").magnitude)
    listed = water.h(T=[Q(300, "K"), Q(350, "K")], p=Q(1, "bar"))
    assert listed.to("kJ/kg").magnitude == pytest.approx(h[:, 0].to("kJ/kg").magnitude)


def test_a_vectorized_lookup_gets_other_shapes_as_one_list():
    calls = []

    def lookup(a, b):
        calls.append(np.shape(a.magnitude))
        if np.any(a.magnitude > 5):
            raise ValueError(f"no value at {np.max(a.magnitude):g} m")
        return a * b

    b = Q(3.0, "s")
    result = elementwise(lookup, dict(a=Q([[1.0, 2.0], [3.0, 4.0]], "m"), b=b), vectorized=True)
    assert result.magnitude.tolist() == [[3, 6], [9, 12]] and result.units == (Q(1, "m")*b).units
    assert calls == [(4,)]
    with pytest.raises(ValueError, match="no value at 6 m"):  # the first state without one, by itself
        elementwise(lookup, dict(a=Q([[1.0, 6.0], [7.0, 4.0]], "m"), b=b), vectorized=True)


def test_real_fluid_values_dont_depend_on_the_arrays_shape():
    water = kj.realfluid.Properties("Water")
    T, p = Q(np.linspace(300, 900, 12), "K"), Q(1, "atm")
    line = water.rho(T=T, p=p)
    grid = water.rho(T=Q(T.magnitude.reshape(3, 4), "K"), p=p)
    assert grid.units == line.units and np.array_equal(grid.magnitude.ravel(), line.magnitude)


def test_humid_air_takes_arrays():
    air = kj.humidair.Properties()
    w = air.omega(T=Q(300, "K"), rel_hum=np.array([0.2, 0.5, 0.8]), p=Q(1, "bar"))
    assert w.shape == (3,) and np.all(np.diff(w.magnitude) > 0)
    T_wb = air.T_wb(T=Q([[300.0], [320.0]], "K"), rel_hum=[0.2, 0.5, 0.8], p=Q(1, "bar"))
    assert T_wb.shape == (2, 3)
    single = air.T_wb(T=Q(320, "K"), rel_hum=0.5, p=Q(1, "bar"))
    assert T_wb[1, 1].to("K").magnitude == pytest.approx(single.to("K").magnitude)


def test_lists_in_ideal_gas_and_solid_lookups():
    air = kj.idealgas.Properties("Air")
    assert air.h(T=[Q(300, "K"), Q(350, "K")]).shape == (2,)
    copper = kj.solid.Properties("copper")
    assert copper.k(T=[Q(300, "K"), Q(400, "K")]).shape == (2,)


def test_a_formula_takes_lists():
    Nu = kj.formulas.hilpert(Re_D=[2e4, 3e4], Pr=0.7)
    assert Nu.shape == (2,) and Nu.magnitude[0] == pytest.approx(77.976, rel=1e-4)
