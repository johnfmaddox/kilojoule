"""
The inclined plate in free convection: the laminar vertical plate's
correlation with the component of gravity along the plate.

It is checked against the vertical plate's formula at no tilt, against the
horizontal plate's formula near the horizontal, and for the cos(theta)^(1/4)
fall-off its source describes.
"""

import math

import pytest

from kilojoule import Quantity
from kilojoule import formulas as F

INCLINED = F.inclined_plate_free_convection


def nusselt(theta, orientation="hot facing down", Ra=1e7, Pr=0.7):
    return float(INCLINED(Ra_L=Ra, Pr=Pr, theta=Quantity(theta, "deg"), orientation=orientation))


@pytest.mark.parametrize("Ra, Pr", [(1e5, 0.7), (1e7, 0.7), (1e9, 6.0), (1e8, 100.0)])
def test_an_upright_plate_is_the_vertical_plate(Ra, Pr):
    upright = float(F.churchill_chu_vertical_plate_laminar(Ra_L=Ra, Pr=Pr))
    for orientation in ("hot facing down", "hot facing up"):
        assert nusselt(0, orientation, Ra, Pr) == pytest.approx(upright, rel=1e-12)


def test_the_heat_transfer_falls_off_as_the_fourth_root_of_the_cosine():
    upright = nusselt(0)
    for theta in (15, 30, 45, 60, 75, 85):
        expected = 0.68 + (upright - 0.68)*math.cos(math.radians(theta))**0.25
        assert nusselt(theta) == pytest.approx(expected, rel=1e-12)
        assert nusselt(theta) < upright
    # the tilt is an angle, in any units
    assert float(INCLINED(Ra_L=1e7, Pr=0.7, theta=Quantity(math.pi/3, "rad"), orientation="hot facing down")) == pytest.approx(
        nusselt(60), rel=1e-12)
    # both sides give the same while the upper side's boundary layer holds
    assert nusselt(30, "hot facing up") == pytest.approx(nusselt(30, "hot facing down"), rel=1e-12)


@pytest.mark.parametrize("Ra", [1e6, 1e7, 1e8])
def test_a_plate_near_the_horizontal_approaches_the_horizontal_plate(Ra):
    """The lower surface of a hot plate at 87.9 degrees from the vertical,
    against the horizontal plate's own correlation, which is a separate fit
    with another length"""
    flat = float(F.horizontal_plate_free_convection(Ra_L=Ra, orientation="hot facing down"))
    assert nusselt(87.9, Ra=Ra) == pytest.approx(flat, rel=0.25)


def test_outside_its_cases_it_says_which_apply():
    with pytest.raises(ValueError, match="no case of Inclined plate"):
        nusselt(60, "hot facing up")
    with pytest.raises(ValueError, match="no case of Inclined plate"):
        nusselt(89, "hot facing down")
    with pytest.raises(ValueError, match="no case of Inclined plate"):
        nusselt(30, "hot facing up", Ra=1e10)
    assert nusselt(30, "hot facing down", Ra=1e10) > 0 and nusselt(45, "hot facing up") > 0


def test_it_cites_what_was_read_and_shows_a_figure():
    assert [citation.short for citation in INCLINED.citations] == [
        "Lienhard V and Lienhard IV (2024), Sec. 8.4, pp. 434-436", "Rich (1953)", "Fujii and Imura (1972)"]
    assert INCLINED.figures[0].file == "figures/inclined_plate_free_convection.svg"
    assert "inclined plate" in str(INCLINED.applies_to)
