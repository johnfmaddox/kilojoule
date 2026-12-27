# -*- coding: utf-8 -*-
"""Tests for the liquids kiloJoule computes itself (kilojoule._backends._liquids),
opened through realfluid.Properties: each correlation reproduces values
its source prints, and the objects answer like realfluid's, with errors
for temperatures outside a source's range and for ambiguous names."""

import numpy as np
import pytest

from kilojoule import realfluid
from kilojoule._backends import _liquids
from kilojoule.units import Quantity


def K(value):
    return Quantity(value, "K")


def mag(q, units):
    return q.to(units).magnitude


# ---------------------------------------------------------------- mercury

@pytest.mark.parametrize("T, mu", [(250, 1.875), (300, 1.531), (350, 1.324), (600, 0.921)])
def test_mercury_viscosity_matches_assael_2012_table_3(T, mu):
    hg = realfluid.Properties("mercury")
    assert mag(hg.mu(K(T)), "mPa*s") == pytest.approx(mu, abs=0.001)


def test_mercury_density_matches_holman_1994():
    hg = realfluid.Properties("mercury")
    assert mag(hg.rho(K(273.15)), "kg/m^3") == pytest.approx(13595.08, abs=0.005)  # Eq. (9)
    assert mag(hg.rho(K(293.15)), "kg/m^3") == pytest.approx(13545.854, abs=0.005)  # Eq. (7)


@pytest.mark.parametrize("T, k", [(250, 7.3), (300, 8.4), (500, 10.9)])
def test_mercury_conductivity_is_nbs8_table_2b(T, k):
    assert mag(realfluid.Properties("Hg").k(K(T)), "W/m/K") == pytest.approx(k)


@pytest.mark.parametrize("T, cp", [(298.15, 27.978), (400, 27.414), (500, 27.175), (600, 27.139)])
def test_mercury_specific_heat_agrees_with_janaf(T, cp):
    """NASA's Hg(L) fit against NIST-JANAF's Hg (ref), J/(mol K)"""
    c_p = mag(realfluid.Properties("mercury").c_p(K(T)), "J/kg/K") * 200.59e-3
    assert c_p == pytest.approx(cp, rel=0.005)


# -------------------------------------------------------- ethylene glycol

def test_ethylene_glycol_correlations_reproduce_their_check_values():
    """The values Mebelli et al. (2021a, 2021b) give "for computer verification" """
    assert _liquids._eg_viscosity(350.0, 0.0) * 1e6 == pytest.approx(9.522, abs=0.001)
    assert _liquids._eg_viscosity(350.0, 0.01) * 1e6 == pytest.approx(9.525, abs=0.001)
    assert _liquids._eg_viscosity(350.0, 1100.0) * 1e6 == pytest.approx(4246.78, abs=0.01)
    assert _liquids._eg_conductivity(350.0, 0.0) * 1e3 == pytest.approx(20.543, abs=0.001)
    assert _liquids._eg_conductivity(350.0, 1100.0) * 1e3 == pytest.approx(269.60, abs=0.01)


# Mebelli et al. (2021a), Table 7, and (2021b), Table 6, at 0.1 MPa:
# T (K), rho (kg/m^3), eta (uPa s), lambda (mW/(m K))
EG_TABLE = [
    (265, 1133.103, 95949.0, 248.24),
    (300, 1108.560, 15586.0, 252.70),
    (330, 1087.278, 5607.1, 255.24),
    (360, 1065.410, 2690.6, 256.63),
    (390, 1042.670, 1549.4, 256.84),
    (420, 1018.783, 1005.4, 255.83),
    (450, 993.452, 706.56, 253.54),
]


@pytest.mark.parametrize("T, rho, eta, lam", EG_TABLE)
def test_ethylene_glycol_matches_the_tabulated_values_at_0_1_MPa(T, rho, eta, lam):
    eg = realfluid.Properties("ethylene glycol")
    assert mag(eg.rho(K(T)), "kg/m^3") == pytest.approx(rho, abs=0.02)
    assert mag(eg.mu(K(T)), "uPa*s") == pytest.approx(eta, rel=2e-4)
    assert mag(eg.k(K(T)), "mW/m/K") == pytest.approx(lam, rel=5e-4)


def test_ethylene_glycol_specific_heat_is_zabransky_table_42_6_3():
    """C/R = A1 + A2 (T/100) + A3 (T/100)^2, R = 8.31451, M = 62.07 g/mol"""
    x = 3.0
    expected = 8.31451 * (5.88415 + 4.37971 * x - 0.109376 * x**2) / 62.07
    assert mag(realfluid.Properties("ethylene glycol").c_p(K(300)), "kJ/kg/K") \
        == pytest.approx(expected)
    assert expected == pytest.approx(2.41, abs=0.02)


# --------------------------------------------------------------- glycerin

# Berger Bioucas et al. (2024), Table 1, averages, mW/(m K); the correlation
# represents the data it fits within 1.64 %
@pytest.mark.parametrize("T, lam", [(268.15, 286.80), (298.15, 283.11), (333.15, 284.38),
                                    (363.15, 287.58)])
def test_glycerin_conductivity_fits_berger_bioucas_2024(T, lam):
    assert mag(realfluid.Properties("glycerol").k(K(T)), "mW/m/K") == pytest.approx(lam, rel=0.0164)


def test_glycerin_density_and_viscosity_are_the_volk_kahler_code():
    """The formulas of Volk and Westbrook's supplementary code (Volk and
    Kahler 2018): rho_g = 1273 - 0.612 T, mu_g = 0.001 * 12100 exp((-1233 + T) T/(9900 + 70 T))"""
    gly = realfluid.Properties("glycerin")
    for t in (20.0, 50.0, 80.0):
        T = Quantity(t, "degC")
        assert mag(gly.rho(T), "kg/m^3") == pytest.approx(1273 - t * 0.612)
        assert mag(gly.mu(T), "Pa*s") == pytest.approx(
            0.001 * 12100 * np.exp((-1233 + t) * t / (9900 + 70 * t)))
    assert mag(gly.mu(Quantity(20, "degC")), "Pa*s") == pytest.approx(1.41, abs=0.01)


def test_glycerin_specific_heat_is_zabransky_table_42_12_3():
    expected = 8.31451 * (9.16889 + 5.73727 * 3.0) / 92.09
    assert mag(realfluid.Properties("glycerin").c_p(K(300)), "kJ/kg/K") == pytest.approx(expected)


# ------------------------------------------------------------ engine oils

# NBS Circular 154 supplement (1925), Group I: V60/Vt at t degF
GROUP_I = {0: 1.0242, 30: 1.0120, 59: 1.0004, 60: 1.0000, 100: 0.9841, 150: 0.9647,
           200: 0.9457, 250: 0.9270}


@pytest.mark.parametrize("t, ratio", sorted(GROUP_I.items()))
def test_oil_expansion_follows_circular_154_group_i(t, ratio):
    T = (t - 32) / 1.8 + 273.15
    assert _liquids._oil_volume_ratio(T) == pytest.approx(ratio, abs=8e-5)


@pytest.mark.parametrize("name, rho15, nu40, nu100", [
    ("SAE 30 engine oil", 895, 108, 12.0), ("SAE 40 engine oil", 900, 160, 15.7)])
def test_engine_oils_reproduce_their_specification(name, rho15, nu40, nu100):
    """Chybowski (2023), Table 4"""
    oil = realfluid.Properties(name)
    assert mag(oil.rho(Quantity(15, "degC")), "kg/m^3") == pytest.approx(rho15)
    assert mag(oil.nu(Quantity(40, "degC")), "mm^2/s") == pytest.approx(nu40)
    assert mag(oil.nu(Quantity(100, "degC")), "mm^2/s") == pytest.approx(nu100)


def test_engine_oil_heat_capacity_and_conductivity_are_cragoe_1929():
    """Eq. (5) and Eq. (4) of NBS MP 97 with d, the specific gravity at 60/60 degF"""
    oil = realfluid.Properties("SAE 30 engine oil", unit_system="USCS_F")
    d = _liquids._SAE30.d
    assert d == pytest.approx(895 / 1.0004 / 999.017)
    T = Quantity(200, "degF")
    assert mag(oil.c_p(T), "Btu/lb/delta_degF") == pytest.approx((0.388 + 0.00045 * 200) / d**0.5)
    assert mag(oil.k(T), "Btu*in/hr/ft^2/delta_degF") == pytest.approx(
        0.813 / d * (1 - 0.0003 * (200 - 32)), rel=1e-6)


def test_unit_constants():
    assert _liquids._BTU_PER_LB_F == pytest.approx(mag(Quantity(1, "Btu/lb/delta_degF"), "J/kg/K"))
    assert _liquids._BTU_IN_PER_HR_FT2_F == pytest.approx(
        mag(Quantity(1, "Btu*in/hr/ft^2/delta_degF"), "W/m/K"), rel=1e-6)


def test_water_density_at_60_F():
    water = realfluid.Properties("Water")
    rho = water.d(T=Quantity(60, "degF"), p=Quantity(1, "atm"))
    assert mag(rho, "kg/m^3") == pytest.approx(_liquids._WATER_RHO60, abs=0.001)


# ------------------------------------------------------------------ the API

def test_realfluid_opens_native_liquids_and_still_opens_coolprop_fluids():
    assert isinstance(realfluid.Properties("mercury"), _liquids.LiquidProperties)
    assert isinstance(realfluid.Properties("Water"), realfluid.Properties)
    assert realfluid.liquids() == ["SAE 30 engine oil", "SAE 40 engine oil", "ethylene glycol",
                                   "glycerin", "mercury", "sodium", "solar salt"]


@pytest.mark.parametrize("name, liquid", [
    ("Glycerol", "glycerin"), ("propane-1,2,3-triol", "glycerin"), ("ETHYLENE_GLYCOL", "ethylene glycol"),
    ("ethane-1,2-diol", "ethylene glycol"), ("Hg", "mercury"), ("sae40", "SAE 40 engine oil")])
def test_names_and_aliases(name, liquid):
    assert realfluid.Properties(name).name == liquid


@pytest.mark.parametrize("name", ["engine oil", "Engine_Oil", "motor oil", "oil"])
def test_a_bare_engine_oil_is_ambiguous(name):
    with pytest.raises(ValueError, match="SAE 30 engine oil.*SAE 40 engine oil"):
        realfluid.Properties(name)


def test_formulas_are_case_sensitive():
    assert _liquids.find("hg") is None  # not mercury: left to CoolProp


def test_temperatures_outside_a_source_raise():
    gly = realfluid.Properties("glycerin")
    gly.k(K(280))  # the conductivity reaches 268 K ...
    with pytest.raises(ValueError, match=r"specific heat is known from 293.1 K to 382.7 K"):
        gly.c_p(K(280))  # ... the specific heat only 293.1 K
    with pytest.raises(ValueError, match="Zábranský et al. \\(2001\\)"):
        gly.Pr(K(280))
    oil = realfluid.Properties("SAE 40 engine oil")
    with pytest.raises(ValueError, match="not at 400 K"):
        oil.rho(K(400))


def test_T_min_and_T_max_bound_every_property():
    gly = realfluid.Properties("glycerin", unit_system="kSI_K")
    assert mag(gly.T_min, "K") == pytest.approx(293.1)
    assert mag(gly.T_max, "K") == pytest.approx(373.15)
    for T in (gly.T_min, gly.T_max):
        gly.Pr(T)


def test_call_styles_match_realfluid():
    eg = realfluid.Properties("ethylene glycol")
    T, p = Quantity(350, "K"), Quantity(1, "atm")
    rho = mag(eg.rho(T), "kg/m^3")
    assert mag(eg.rho(T=T), "kg/m^3") == rho
    assert mag(eg.rho(T, p), "kg/m^3") == rho  # the pressure is accepted and not used
    assert mag(eg.d(T=T, p=Quantity(10, "MPa")), "kg/m^3") == rho
    assert mag(eg.rho(350 - 273.15), "kg/m^3") == pytest.approx(rho)  # kSI_C: degC
    with pytest.raises(TypeError, match="temperature"):
        eg.rho()
    with pytest.raises(TypeError, match="pressure"):
        eg.rho(T, p=5)


def test_derived_properties():
    eg = realfluid.Properties("ethylene glycol")
    T = K(330)
    rho, cp, k, mu = eg.rho(T), eg.c_p(T), eg.k(T), eg.mu(T)
    assert mag(eg.nu(T), "m^2/s") == pytest.approx(mag(mu / rho, "m^2/s"))
    assert mag(eg.alpha(T), "m^2/s") == pytest.approx(mag(k / (rho * cp), "m^2/s"))
    assert mag(eg.Pr(T), "") == pytest.approx(mag(mu * cp / k, ""))
    drho = mag(eg.rho(K(330.5)) - eg.rho(K(329.5)), "kg/m^3")
    assert mag(eg.beta(T), "1/K") == pytest.approx(-drho / mag(rho, "kg/m^3"), rel=1e-4)
    assert mag(eg.v(T), "m^3/kg") == pytest.approx(1 / mag(rho, "kg/m^3"))


def test_aliases_and_arrays():
    hg = realfluid.Properties("mercury", unit_system="SI")
    T = K(np.array([300.0, 400.0]))
    k = hg.k(T)
    assert np.shape(k.magnitude) == (2,)
    assert hg.conductivity(T)[1] == k[1]
    assert hg.viscosity(K(300)) == hg.mu(K(300)) == hg.dynamic_viscosity(K(300))
    assert hg.Cp(K(300)) == hg.cp(K(300)) == hg.c_p(K(300))
    assert hg.density(K(300)) == hg.d(K(300)) == hg.rho(K(300))
    assert hg.kinematic_viscosity(K(300)) == hg.nu(K(300))
    assert hg.thermal_diffusivity(K(300)) == hg.alpha(K(300))


def test_unit_systems():
    hg = realfluid.Properties("mercury", unit_system="USCS_F")
    assert hg.rho(K(300)).units == Quantity(1, "lb/ft^3").units
    assert hg.nu(K(300)).check("[length]**2/[time]")
    assert mag(hg.alpha(K(300)), "ft^2/hr") > 0
    si = realfluid.Properties("mercury", unit_system="SI")
    assert mag(hg.k(K(300)), "W/m/K") == pytest.approx(mag(si.k(K(300)), "W/m/K"))
    with pytest.raises(Exception):
        realfluid.Properties("mercury", unit_system="nonsense")


def test_source_names_each_correlation():
    oil = realfluid.Properties("SAE 40 engine oil")
    text = oil.source
    for expected in ("NBS Circular 154 supplement (1925)", "NBS MP 97 (1929), Eq. (5)",
                     "NBS MP 97 (1929), Eq. (4)", "ASTM D341 (2020)", "Chybowski (2023)"):
        assert expected in text
    assert [r.key for r in oil.references] == ["NBS1925", "Cragoe1929", "ASTMD341"]
    assert set(realfluid.Properties("glycerin").correlations) == {"rho", "c_p", "k", "mu"}
    assert repr(oil) == "realfluid.Properties('SAE 40 engine oil', unit_system='kSI_C')"


# ------------------------------------------------- sodium and solar salt

def test_sodium_matches_the_argonne_reports_table_values():
    na = realfluid.Properties("sodium")
    T = Quantity(700, "K")
    # Fink and Leibowitz (1995): 852 kg/m^3, 1.277 kJ/(kg K), 68.0 W/(m K), 2.64e-4 Pa s at 700 K
    assert na.rho(T).to("kg/m^3").magnitude == pytest.approx(852, abs=1)
    assert na.c_p(T).to("kJ/kg/K").magnitude == pytest.approx(1.277, abs=0.001)
    assert na.k(T).to("W/m/K").magnitude == pytest.approx(68.0, abs=0.1)
    assert na.mu(T).to("Pa*s").magnitude == pytest.approx(2.64e-4, rel=0.005)
    assert na.Pr(T).to("").magnitude == pytest.approx(0.005, abs=0.0005)          # a liquid metal
    assert realfluid.Properties("Na").rho(T) == na.rho(T)
    with pytest.raises(ValueError):
        na.k(Quantity(300, "K"))                                                 # solid below 371 K


def test_solar_salt_follows_the_sandia_design_basis():
    salt = realfluid.Properties("solar salt")
    T = Quantity(400, "degC")
    assert salt.rho(T).to("kg/m^3").magnitude == pytest.approx(2090 - 0.636*400)
    assert salt.c_p(T).to("J/kg/K").magnitude == pytest.approx(1443 + 0.172*400)
    assert salt.k(T).to("W/m/K").magnitude == pytest.approx(0.443 + 1.9e-4*400)
    assert salt.mu(T).to("mPa*s").magnitude == pytest.approx(22.714 - 0.120*400 + 2.281e-4*400**2 - 1.474e-7*400**3)
    assert 1.5 < salt.mu(T).to("mPa*s").magnitude < 2.0 and 4 < salt.Pr(T).to("").magnitude < 7
    assert realfluid.Properties("nitrate salt").rho(T) == salt.rho(T)
    with pytest.raises(ValueError):
        salt.rho(Quantity(200, "degC"))                                          # frozen
