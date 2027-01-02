"""A relative humidity given in percent is a fraction (60 % is 0.6)."""
import pytest

import kilojoule as kj
from kilojoule.units import Quantity


@pytest.mark.parametrize("prop", ["T_dp", "omega", "h", "T_wb"])
def test_rel_hum_in_percent(prop, setup_undone):
    kj.setup("humid air", units="kSI", T="degC")
    air = kj.humidair.Properties()
    T, p = Quantity(24, "degC"), Quantity(1, "atm")
    in_percent = getattr(air, prop)(T=T, rel_hum=Quantity(60, "percent"), p=p)
    as_fraction = getattr(air, prop)(T=T, rel_hum=0.6, p=p)
    assert in_percent.to(as_fraction.units).magnitude == pytest.approx(as_fraction.magnitude)
