"""
The pressure drop across a bank of tubes, from Zukauskas's charts: the
formulas against the points read from the charts, against measured banks the
same paper shows, and where the charts have no curve.
"""

import math

import numpy as np
import pytest

from kilojoule import Quantity, formulas as F
from kilojoule.formulas import _tube_banks as charts

D = 20.0

#: twice the Euler number of a row, measured on banks (arrangement, S_T/D, S_L/D) and read from
#: Zukauskas (1972), Figures 61 and 62: Reynolds number -> value
MEASURED = {
    ("aligned", 1.3, 1.3): {4e4: 0.395, 6e4: 0.352, 1e5: 0.295, 2e5: 0.253, 4e5: 0.253, 6e5: 0.253, 1e6: 0.254},
    ("aligned", 1.7, 2.3): {2e4: 0.38, 4e4: 0.318, 6e4: 0.289, 1e5: 0.252, 2e5: 0.224, 4e5: 0.225, 6e5: 0.225, 1e6: 0.225},
    ("aligned", 1.9, 1.3): {4e4: 0.201, 6e4: 0.201, 1e5: 0.201, 2e5: 0.202, 4e5: 0.186, 6e5: 0.174, 1e6: 0.16},
    ("aligned", 2.5, 1.3): {2e4: 0.136, 4e4: 0.126, 6e4: 0.12, 1e5: 0.114, 2e5: 0.106, 4e5: 0.098, 6e5: 0.093, 1e6: 0.088},
    ("aligned", 2.5, 1.9): {2e4: 0.184, 4e4: 0.174, 6e4: 0.168, 1e5: 0.161, 2e5: 0.15, 4e5: 0.141, 6e5: 0.136, 1e6: 0.129},
    ("staggered", 1.3, 1): {4e4: 0.364, 6e4: 0.312, 1e5: 0.261, 2e5: 0.218, 4e5: 0.203, 6e5: 0.203, 1e6: 0.202},
    ("staggered", 1.3, 1.5): {4e4: 0.333, 6e4: 0.29, 1e5: 0.245, 2e5: 0.223, 4e5: 0.225, 6e5: 0.224, 1e6: 0.223},
    ("staggered", 1.5, 1): {2e4: 0.355, 4e4: 0.265, 6e4: 0.234, 1e5: 0.205, 2e5: 0.179, 4e5: 0.175, 6e5: 0.184, 1e6: 0.183},
    ("staggered", 2.2, 1.3): {4e4: 0.252, 6e4: 0.221, 1e5: 0.192, 2e5: 0.152, 4e5: 0.148, 6e5: 0.169, 1e6: 0.183},
}


def plain(x):
    """A dimensionless result as a float or an array"""
    x = np.asarray(getattr(x, "magnitude", x), dtype=float)
    return x.item() if x.ndim == 0 else x


def friction(Re, S_T, S_L, arrangement):
    """The friction factor for pitches over the diameter, for one Reynolds number or an array"""
    return plain(F.fluids.tube_bank_friction_factor(
        Re_D_max=Re, S_T=Quantity(S_T*D, "mm"), S_L=Quantity(S_L*D, "mm"), D=Quantity(D, "mm"), arrangement=arrangement))


def correction(Re, S_T, S_L, arrangement):
    """The pitch correction for pitches over the diameter, for one Reynolds number or an array"""
    return plain(F.fluids.tube_bank_pitch_correction(
        Re_D_max=Re, S_T=Quantity(S_T*D, "mm"), S_L=Quantity(S_L*D, "mm"), D=Quantity(D, "mm"), arrangement=arrangement))


# ------------------------------------------------------------ the curves

@pytest.mark.parametrize("arrangement, curves", [("aligned", charts.ALIGNED), ("staggered", charts.STAGGERED)])
def test_the_curves_are_given_back(arrangement, curves):
    for pitch, (Re, f) in curves.items():
        assert list(Re) == sorted(set(Re)) and len(Re) == len(f)
        Re, f = np.array(Re, dtype=float), np.array(f)
        # the formula starts where the curves for both wide pitches are drawn
        drawn = Re >= (0 if pitch <= 1.5 else 1700 if arrangement == "aligned" else 110)
        assert friction(Re[drawn], pitch, pitch, arrangement) == pytest.approx(f[drawn], rel=1e-9)


@pytest.mark.parametrize("arrangement", ["aligned", "staggered"])
def test_between_two_curves_the_friction_factor_is_between_theirs(arrangement):
    Re = np.array([2e3, 1e4, 3e5, 7e5])
    f = [friction(Re, p, p, arrangement) for p in np.linspace(1.25, 2.5, 11)]
    assert all((a > b).all() for a, b in zip(f, f[1:]))


def test_a_pitch_that_is_rounded_takes_the_end_curve():
    # 9.525 mm tubes at 1.25 diameters, the pitch to a tenth of a micrometer
    given = dict(Re_D_max=1e4, S_T=Quantity(11.9062, "mm"), S_L=Quantity(11.9062, "mm"), D=Quantity(9.525, "mm"))
    for arrangement, curves in (("aligned", charts.ALIGNED), ("staggered", charts.STAGGERED)):
        Re, f = curves[1.25]
        assert float(F.fluids.tube_bank_friction_factor(arrangement=arrangement, **given)) == pytest.approx(f[Re.index(1e4)])


# --------------------------------------------------------- the correction

def test_the_banks_the_charts_are_for_need_no_correction():
    Re = np.array([1e3, 5e3, 1e4, 7e4, 1e5, 4e5, 1e6, 2e6])
    assert correction(Re, 1.6, 1.6, "aligned") == pytest.approx(np.ones(8))
    assert correction(Re, 2, 3**0.5, "staggered") == pytest.approx(np.ones(8), abs=2e-4)


def test_the_aligned_exponent_is_continuous():
    for Re in (1e4, 1e5, 1e6):
        below, at = (correction(r, 2.5, 1.5, "aligned") for r in (Re*(1 - 1e-9), Re))
        assert below == pytest.approx(at, rel=1e-6)


def test_from_a_reynolds_number_of_1e5_a_staggered_bank_keeps_its_correction():
    assert correction(1e5, 2, 1, "staggered") == correction(2e6, 2, 1, "staggered") == pytest.approx(0.933)


# ---------------------------------------------------------- measured banks

def test_measured_banks_are_as_near_as_the_entry_says():
    off = {"aligned": [], "staggered": []}
    for (arrangement, S_T, S_L), measured in MEASURED.items():
        Re, value = np.array(list(measured)), np.array(list(measured.values()))
        bank = S_T, S_L, arrangement
        off[arrangement].extend(friction(Re, *bank)*correction(Re, *bank)/value - 1)
    assert [round(100*limit(off["staggered"])) for limit in (min, max)] == [-13, 17]
    assert [round(100*limit(off["aligned"])) for limit in (min, max)] == [-28, 47]
    for text in ("13 % low to 17 % high", "28 % low to 47 % high"):
        assert text in F.fluids.tube_bank_pressure_drop.uncertainty[0].why


def test_the_correction_goes_with_the_quotient_of_the_gaps_not_their_product():
    # the paper's label says the product; the measured banks with S_L/D = 1.3 would be far off with it
    for S_T in (1.9, 2.5):
        measured = MEASURED["aligned", S_T, 1.3]
        Re, value = np.array(list(measured)), np.array(list(measured.values()))
        n = -np.log(correction(Re, S_T, 1.3, "aligned"))/math.log((S_T - 1)/0.3)
        assert (abs(friction(Re, S_T, 1.3, "aligned")*((S_T - 1)*0.3)**-n/value - 1) > 1).all()


def test_the_pressure_drop_of_a_bank():
    bank = dict(S_T=Quantity(32, "mm"), S_L=Quantity(28, "mm"), D=Quantity(16, "mm"), arrangement="staggered")
    f = F.fluids.tube_bank_friction_factor(Re_D_max=8000, **bank)
    chi = F.fluids.tube_bank_pitch_correction(Re_D_max=8000, **bank)
    drop = F.fluids.tube_bank_pressure_drop(N_L=8, chi=chi, f=f, rho=Quantity(1.2, "kg/m^3"), V_max=Quantity(8, "m/s"))
    assert float(f) == pytest.approx(0.367) and float(chi) == pytest.approx(1, abs=2e-3)
    assert drop.to("Pa").magnitude == pytest.approx(8*0.367*1.2*32, rel=3e-3)


# ------------------------------------------------------- outside the charts

@pytest.mark.parametrize("Re, pitch, arrangement", [
    (20, 1.25, "aligned"), (1000, 2, "aligned"), (3e6, 1.5, "aligned"), (1e4, 1.2, "aligned"), (1e4, 3, "aligned"),
    (5, 1.25, "staggered"), (50, 2, "staggered"), (4e6, 1.5, "staggered"), (1e4, 1.2, "staggered")])
def test_where_there_is_no_curve_the_formula_says_so(Re, pitch, arrangement):
    with pytest.raises(ValueError, match="no case of Tube bank, friction factor applies"):
        friction(Re, pitch, pitch, arrangement)


def test_the_functions_alone_give_nan_there():
    assert math.isnan(charts.aligned_bank_friction(1e4, 3)) and math.isnan(charts.aligned_bank_friction(1e7, 1.5))
    assert math.isnan(charts.staggered_bank_friction(50, 2)) and math.isnan(charts.staggered_bank_correction(50, 1))
    assert math.isnan(charts.staggered_bank_correction(1e4, 4))


def test_arrays():
    Re = np.array([1e3, 1e4, 1e5])
    f = charts.staggered_bank_friction(Re, 1.5)
    assert f.shape == (3,) and f[1] == charts.staggered_bank_friction(1e4, 1.5)


def test_copied_code_gives_the_same():
    import kilojoule.symbols as symbols

    for name, given in (("aligned_bank_friction", (2.3e4, 1.7)), ("staggered_bank_friction", (777, 1.33)),
                        ("staggered_bank_correction", (4.4e3, 2.2))):
        space = {}
        exec(charts.CODES[name], space)
        assert space[name](*given) == pytest.approx(charts.FUNCTIONS[name](*given), rel=1e-12)
        assert math.isnan(space[name](1e9 if "friction" in name else 1, 1.5))
        assert name not in symbols.__all__
