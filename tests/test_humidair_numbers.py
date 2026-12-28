"""Plain numbers in humid-air lookups: read in the unit system's units, as
realfluid and idealgas read them. They used to stop with "'float' object
has no attribute 'to'"."""

import pytest

from kilojoule import humidair
from kilojoule.units import Quantity


@pytest.mark.parametrize("unit_system, plain, given", [
    ("kSI_C", dict(T=25, w=0.01), dict(T=(25, "degC"), w=(0.01, "kg_water/kg_dry_air"))),
    ("SI_K", dict(T=298.15, w=0.01), dict(T=(298.15, "K"), w=(0.01, "kg_water/kg_dry_air"))),
    ("USCS_F", dict(T=77, h=25), dict(T=(77, "degF"), h=(25, "Btu/lb_dry_air"))),
    ("kSI_C", dict(T=25, T_wb=18, p=100),
     dict(T=(25, "degC"), T_wb=(18, "degC"), p=(100, "kPa"))),
])
def test_a_plain_number_is_in_the_unit_systems_units(unit_system, plain, given):
    air = humidair.Properties(unit_system=unit_system)
    expected = air.v(**{name: Quantity(*value) for name, value in given.items()})
    result = air.v(**plain)
    assert result.units == expected.units
    assert result.magnitude == pytest.approx(expected.magnitude, rel=1e-12)


def test_a_plain_number_and_an_array():
    air = humidair.Properties(unit_system="kSI_C")
    result = air.w(T=[20, 25], rel_hum=0.5)
    assert result.magnitude[1] == pytest.approx(
        air.w(T=Quantity(25, "degC"), rel_hum=0.5).magnitude)
