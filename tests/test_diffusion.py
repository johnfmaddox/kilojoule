# -*- coding: utf-8 -*-
"""Tests for kilojoule.diffusion: the shipped table is what the transcription
builds, the correlations agree with measured coefficients and with Fuller's
method, pairs are found by any name and in either order, and temperatures
outside the data raise."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from kilojoule import diffusion
from kilojoule.references import _sources
from kilojoule.units import Quantity

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_binary_diffusion",
                                               ROOT / "tools" / "build_binary_diffusion.py")
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

ATM = Quantity(1, "atm")


def K(value):
    return Quantity(value, "K")


def D(a, b, T):
    """D_AB at 1 atm in cm^2/s"""
    return diffusion.Properties(a, b).D_AB(T=K(T), p=ATM).to("cm^2/s").magnitude


def test_the_table_is_what_the_transcription_builds(tmp_path):
    build.build(tmp_path / "table.csv")
    assert (tmp_path / "table.csv").read_bytes() == build.OUT.read_bytes()


@pytest.mark.parametrize("a, b, T, measured, within", [
    # widely tabulated measurements, cm^2/s at 1 atm
    ("H2O", "air", 298.15, 0.26, 0.05), ("He", "air", 276.2, 0.624, 0.05),
    ("CO2", "air", 293, 0.160, 0.05), ("CO2", "N2", 298.2, 0.167, 0.05),
    ("H2", "N2", 297.2, 0.779, 0.05), ("He", "N2", 298, 0.687, 0.05),
    ("CO", "N2", 295.8, 0.212, 0.05), ("H2", "CO2", 298, 0.646, 0.05),
    ("He", "Ar", 298, 0.742, 0.05), ("O2", "N2", 293.2, 0.219, 0.10),
    ("H2", "air", 273, 0.611, 0.10), ("CO2", "H2O", 307.5, 0.198, 0.10),
])
def test_agrees_with_measurements(a, b, T, measured, within):
    assert D(a, b, T) == pytest.approx(measured, rel=within)


_VOLUME = {"H2": 6.12, "He": 2.67, "Ne": 5.98, "Ar": 16.2, "Kr": 24.5, "Xe": 32.7, "N2": 18.5, "O2": 16.3,
           "air": 19.7, "CO": 18.0, "CO2": 26.9, "N2O": 35.9, "H2O": 13.1, "SF6": 71.3, "CH4": 25.14, "C3H8": 66.18}
_MASS = {"H2": 2.016, "He": 4.003, "Ne": 20.18, "Ar": 39.95, "Kr": 83.8, "Xe": 131.3, "N2": 28.01, "O2": 32.0,
         "air": 28.96, "CO": 28.01, "CO2": 44.01, "N2O": 44.01, "H2O": 18.02, "SF6": 146.06, "CH4": 16.04, "C3H8": 44.1}


def test_every_pair_is_near_fullers_method():
    """A misread digit would show: Fuller's estimate is good to a few percent
    for most pairs, and to 25 % for the worst here"""
    ratios = []
    for rows in diffusion._data().values():
        a, b = rows[0]["gas_1"], rows[0]["gas_2"]
        fuller = (1e-3 * 330**1.75 * (1 / _MASS[a] + 1 / _MASS[b])**0.5
                  / (_VOLUME[a]**(1 / 3) + _VOLUME[b]**(1 / 3))**2)
        ratios.append(float(diffusion._evaluate(rows, np.asarray(330.0))) / fuller)
    assert np.max(np.abs(np.log(ratios))) < 0.25
    assert np.median(np.abs(np.log(ratios))) < 0.05


def test_either_order_and_any_name():
    value = diffusion.Properties("H2O", "air").D_AB(T=K(300), p=ATM)
    for a, b in (("air", "water"), ("water", "Air"), ("H2O", "air")):
        pair = diffusion.Properties(a, b)
        assert pair.D_AB(T=K(300), p=ATM) == value
        assert pair.mass_diffusivity(K(300), ATM) == value
    assert diffusion.Properties("water").D_AB(T=K(300), p=ATM) == value  # in air


def test_varies_as_one_over_pressure():
    pair = diffusion.Properties("CO2", "air")
    at = [pair.D_AB(T=K(300), p=Quantity(p, "kPa")).to("m^2/s").magnitude for p in (50, 100)]
    assert at[0] == pytest.approx(2 * at[1])


def test_arrays_and_the_join_between_two_ranges():
    pair = diffusion.Properties("H2O", "air")
    values = pair.D_AB(T=K(np.array([400.0, 449.99, 450.01, 500.0])), p=ATM).magnitude
    assert values.shape == (4,)
    assert np.all(np.diff(values) > 0)
    assert values[2] == pytest.approx(values[1], rel=0.02)


def test_units_follow_the_unit_system():
    si = diffusion.Properties("H2O", "air", unit_system="kSI_C")
    us = diffusion.Properties("H2O", "air", unit_system="USCS_F")
    assert si.D_AB(T=25, p=101.325).units == Quantity(1, "m^2/s").units
    assert us.D_AB(T=77, p=14.6959).units == Quantity(1, "ft^2/hr").units
    assert us.D_AB(T=77, p=14.6959).to("m^2/s").magnitude == pytest.approx(
        si.D_AB(T=25, p=101.325).magnitude, rel=1e-4)
    assert si.T_min.to("K").magnitude == pytest.approx(282)
    assert si.T_max.to("K").magnitude == pytest.approx(1070)


def test_outside_the_data_raises():
    pair = diffusion.Properties("H2O", "air")
    with pytest.raises(ValueError, match="282 K to 1070 K"):
        pair.D_AB(T=K(270), p=ATM)
    with pytest.raises(ValueError, match="282 K to 1070 K"):
        pair.D_AB(T=K(np.array([300.0, 1200.0])), p=ATM)
    with pytest.raises(TypeError, match="temperature and the total pressure"):
        pair.D_AB(T=K(300))
    with pytest.raises(TypeError, match="T and p only"):
        pair.D_AB(T=K(300), p=ATM, x=0)


def test_a_pair_without_data_names_the_ones_there_are():
    with pytest.raises(ValueError, match="water in air"):
        diffusion.Properties("H2O", "He")
    with pytest.raises(ValueError, match="two different gases"):
        diffusion.Properties("H2O", "water")


def test_pairs():
    everything = diffusion.pairs()
    assert len(everything) == len({frozenset(p) for p in everything}) == len(diffusion._data())
    in_air = diffusion.pairs("air")
    assert all(first == "air" for first, _ in in_air)
    assert {"water", "helium", "carbon dioxide"} <= {second for _, second in in_air}
    for a, b in everything:
        assert diffusion.Properties(a, b).D_AB(T=K(330), p=ATM).to("cm^2/s").magnitude > 0


def test_the_source():
    pair = diffusion.Properties("H2O", "air")
    assert [r.key for r in pair.references] == ["MarreroMason1972"]
    assert "Marrero" in pair.source and "282" in pair.source and "5 % to 10 %" in pair.source


def test_sources_lists_it():
    _sources.clear()
    diffusion.Properties("air", "He").D_AB(T=K(300), p=ATM)
    assert _sources._USED["MarreroMason1972"].uses == {"air in helium": ["D_AB"]}
    _sources.clear()
