# -*- coding: utf-8 -*-
"""Surface tension in kilojoule.realfluid: CoolProp's correlations
(Mulero et al. 2012), on the saturation line"""

import numpy as np
import pytest

from kilojoule import aliases, realfluid
from kilojoule.units import Quantity


@pytest.fixture(scope="module")
def water():
    return realfluid.Properties("Water")


def test_water_against_iapws(water):
    # IAPWS (2014) surface tension of ordinary water: 71.97 mN/m at 25 °C, 58.91 at 100 °C
    assert water.sigma(T=Quantity(25, "degC"), x=0).to("mN/m").magnitude == pytest.approx(71.97, rel=2e-3)
    assert water.surface_tension(T=Quantity(100, "degC"), x=0).to("mN/m").magnitude == pytest.approx(58.91, rel=2e-3)


def _N_m(value):
    return value.to("N/m").magnitude


def test_any_quality_or_none_gives_the_saturated_liquids(water):
    T = Quantity(60, "degC")
    liquid = _N_m(water.sigma(T=T, x=0))
    assert _N_m(water.sigma(T=T, x=1)) == pytest.approx(liquid)
    assert _N_m(water.sigma(T=T)) == pytest.approx(liquid)  # T alone: the saturated liquid
    p = Quantity(1, "atm")
    assert _N_m(water.sigma(p=p)) == pytest.approx(_N_m(water.sigma(p=p, x=0)))
    assert _N_m(water.sigma(p=p)) == pytest.approx(0.0589, rel=2e-3)


def test_off_the_saturation_line_says_what_to_give(water):
    with pytest.raises(ValueError, match="saturation line: give T or p with x"):
        water.sigma(T=Quantity(25, "degC"), p=Quantity(1, "atm"))


def test_arrays_and_units(water):
    sigma = water.sigma(T=Quantity([20, 60, 100], "degC"))
    assert sigma.units == Quantity(1, "N/m").units and sigma.shape == (3,)
    assert np.all(np.diff(sigma.magnitude) < 0)  # it falls as the liquid warms
    english = realfluid.Properties("Water", unit_system="English_F").sigma(T=Quantity(212, "degF"))
    assert str(english.units) in ("force_pound / foot", "lbf / ft") or english.check("[force]/[length]")
    assert english.to("N/m").magnitude == pytest.approx(0.0589, rel=2e-3)


def test_other_fluids():
    sigma = realfluid.Properties("R134a").sigma(T=Quantity(0, "degC"), x=1)
    assert 0.010 < sigma.to("N/m").magnitude < 0.013


def test_its_names_and_source(water):
    assert aliases.canonical("sigma") == "surface_tension"
    sources = water._sources_for("surface_tension")
    assert sources and sources[0][0].year == "2012" and "Mulero" in sources[0][0].authors[0]
    assert sources[0][1] == "sigma"
    assert "surface tension: Mulero et al. (2012)" in water.source
    assert any(r.year == "2012" and "Mulero" in r.authors[0] for r in water.references)
