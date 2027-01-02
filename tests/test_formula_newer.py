"""
The correlations and exact solutions newer than the textbooks', against
numbers their papers print: Huang and El-Genk's jet, Lienhard's flat
plate, Meyer et al.'s tubes, Muzychka and Yovanovich's ducts, Khan et
al.'s tube banks and ellipses, spreading resistance (kilojoule.formulas._spreading),
the shape factor of two arcs, Cooper's pool boiling, Kim and Mudawar's
two-phase flow and Martin's chevron plates.
"""

import numpy as np
import pytest

from kilojoule.formulas import _spreading
from kilojoule import Quantity, formulas as F


HT, FL = F.heat_transfer, F.fluids


def Q(value, unit=""):
    return Quantity(value, unit)


def compute(formula, **given):
    return formula.evaluate(formula.output, **given)


def value(formula, unit="", **given):
    given = {k: Q(*v) if isinstance(v, tuple) else v for k, v in given.items()}
    out = formula.evaluate(formula.output, **given)
    return out.to(unit).magnitude if hasattr(out, "to") else out


# ---- Huang and El-Genk: the maxima of the paper's Fig. 6, Nu/(Re^0.76 Pr^0.42)

@pytest.mark.parametrize("r, H, peak", [(0, 4.70, 0.0581), (1, 2.6, 0.0526), (3, 1.0, 0.0428), (10, 5.74, 0.0199)])
def test_huang_el_genk_matches_its_figure(r, H, peak):
    Nu = value(HT.huang_el_genk_jet, Re_D=3e4, Pr=0.7, H=(H, "cm"), r=(r, "cm"), D=(1, "cm"))
    assert Nu / (3e4**0.76 * 0.7**0.42) == pytest.approx(peak, rel=0.02)


def test_huang_el_genk_stays_positive_in_its_range():
    # as printed, with the exponent -0.0904, it doesn't
    for r in range(11):
        for H in (1, 6, 12):
            assert value(HT.huang_el_genk_jet, Re_D=3e4, Pr=0.7, H=(H, "cm"), r=(r, "cm"), D=(1, "cm")) > 0


# ---- Lienhard: A Heat Transfer Textbook, Example 6.9

def test_lienhard_average_is_the_textbooks():
    assert value(HT.lienhard_flat_plate_average, Re_L=1.27e6, Pr=0.708, Re_tr=4e5) == pytest.approx(1433, rel=0.005)


def test_lienhard_local_joins_the_laminar_and_turbulent_laws():
    laminar = value(HT.lienhard_flat_plate_local, Re_x=2e4, Pr=0.7, Re_tr=4e5, surface="isothermal")
    assert laminar == pytest.approx(0.332 * 2e4**0.5 * 0.7**(1 / 3), rel=0.01)
    turbulent = value(HT.lienhard_flat_plate_local, Re_x=4e6, Pr=0.7, Re_tr=1e5, surface="isothermal")
    assert turbulent == pytest.approx(0.0296 * 4e6**0.8 * 0.7**0.6, rel=0.05)


@pytest.mark.filterwarnings("ignore::kilojoule.formulas.FormulaRangeWarning")
def test_lienhard_average_is_the_average_of_the_local():
    x = np.linspace(0, 1, 4001)[1:]
    local = value(HT.lienhard_flat_plate_local, Re_x=2e6 * x, Pr=0.7, Re_tr=2e5, surface="isothermal")
    average = np.sum(np.asarray(local) / x) / len(x)
    assert value(HT.lienhard_flat_plate_average, Re_L=2e6, Pr=0.7, Re_tr=2e5) == pytest.approx(average, rel=0.05)


# ---- Meyer et al.

def test_meyer_tube_joins_its_three_regimes():
    given = dict(Pr=6.0, Pr_s=6.0, Gr_D=2e4, D=(10, "mm"), L=(4, "m"))
    laminar = value(HT.meyer_laminar_mixed_convection, Re_D=700, **{k: v for k, v in given.items() if k != "Pr_s"})
    assert value(HT.meyer_tube, Re_D=700, **given) == pytest.approx(laminar, rel=0.01)
    turbulent = value(HT.meyer_turbulent, Re_D=4e4, Pr=6.0, Pr_s=6.0, tube="long")
    assert value(HT.meyer_tube, Re_D=4e4, **given) == pytest.approx(turbulent, rel=0.01)


def test_meyer_turbulent_is_near_the_papers_simpler_fit():
    # its Eq. 28 for liquids, Nu = 0.013 Re^0.867 Pr^(1/3)
    for Re, Pr in ((2e4, 6.0), (1e5, 6.0)):
        assert value(HT.meyer_turbulent, Re_D=Re, Pr=Pr, Pr_s=Pr, tube="long") == pytest.approx(
            0.013 * Re**0.867 * Pr**(1 / 3), rel=0.1)
    # which is for liquids; in air, Dittus and Boelter's
    assert value(HT.meyer_turbulent, Re_D=1e5, Pr=0.7, Pr_s=0.7, tube="long") == pytest.approx(0.023 * 1e4 * 0.7**0.4, rel=0.1)


# ---- Muzychka and Yovanovich: exact Fanning f Re on sqrt(A), their Table 1

@pytest.mark.parametrize("epsilon, exact", [(1.0, 14.23), (0.5, 16.46), (0.1, 36.81)])
def test_duct_friction_matches_the_exact_solutions(epsilon, exact):
    f = value(FL.muzychka_yovanovich_friction, Re_A=100, epsilon=epsilon, flow="fully developed")
    assert f * 100 / 4 == pytest.approx(exact, rel=0.01)


def test_duct_entry_length_is_where_the_two_frictions_meet():
    given = dict(Re_A=500, epsilon=0.5, A=(25, "cm^2"))
    L = value(FL.duct_hydrodynamic_entry_length, "m", **given)
    developed = value(FL.muzychka_yovanovich_friction, Re_A=500, epsilon=0.5, flow="fully developed")
    assert value(FL.muzychka_yovanovich_friction, L=(L, "m"), flow="developing", **given) == pytest.approx(2**0.5 * developed, rel=0.005)


@pytest.mark.parametrize("surface, exact", [("isothermal", 2.976), ("isoflux", 3.608)])
def test_duct_nusselt_number_of_a_long_square(surface, exact):
    # a square's hydraulic diameter is the square root of its area
    Nu = value(HT.muzychka_yovanovich_duct, Re_A=100, Pr=1.0, epsilon=1.0, L=(1000, "m"), A=(1, "cm^2"),
               surface=surface, value="local", shape="rectangle or ellipse")
    assert Nu == pytest.approx(exact, rel=0.03)


# ---- Khan et al.

def test_khan_ellipse_has_the_circles_and_the_plates_limits():
    for surface, circle, plate in (("isothermal", 0.593, 0.750), ("isoflux", 0.632, 0.912)):
        for b, coefficient in ((10, circle), (0.5, plate)):
            Nu = value(HT.khan_elliptical_cylinder, Re_D=1e4, Pr=1.0, a=(10, "mm"), b=(b, "mm"), surface=surface)
            assert Nu / 100 == pytest.approx(coefficient, rel=0.01)
    assert value(HT.ellipse_equivalent_diameter, "mm", a=(10, "mm"), b=(1e-6, "mm")) == pytest.approx(40 / np.pi, rel=1e-6)


def test_khan_tube_bank_is_near_zukauskas():
    pitch = dict(S_T=(20, "mm"), S_L=(20, "mm"))
    for arrangement in ("aligned", "staggered"):
        khan = value(HT.khan_tube_bank, Re_D_max=5e3, Pr=0.71, D=(10, "mm"), arrangement=arrangement, **pitch)
        zukauskas = value(HT.zukauskas_tube_bank, Re_D_max=5e3, Pr=0.71, Pr_s=0.71, C_2=0.9, arrangement=arrangement, **pitch)
        assert khan == pytest.approx(zukauskas, rel=0.25)


# ---- spreading resistance: Muzychka, Culham and Yovanovich, their cases 2 and 3

SOURCES = [(10, 12.5, 12.5), (25, 37.5, 12.5), (20, 12.5, 37.5), (15, 37.5, 37.5)]


@pytest.mark.parametrize("at, paper", list(zip(SOURCES, (97.40, 103.82, 101.28, 99.94))))
def test_four_sources_on_a_heat_sink(at, paper):
    rise = sum(value(HT.rectangle_spreading_temperature, "K", q=(q, "W"), a=(50, "mm"), b=(50, "mm"), c=(10, "mm"), d=(10, "mm"),
                     x_c=(x, "mm"), y_c=(y, "mm"), x=(at[1], "mm"), y=(at[2], "mm"), h=(400, "W/m^2/K"), k_1=(150, "W/m/K"),
                     t_1=(10, "mm")) for q, x, y in SOURCES)
    assert 25 + rise == pytest.approx(paper, abs=0.03)


def test_a_cross_of_five_sources():
    centers = [(50, 50), (30, 50), (70, 50), (50, 30), (50, 70)]
    rise = sum(value(HT.rectangle_spreading_temperature, "K", q=(5, "W"), a=(100, "mm"), b=(100, "mm"), c=(20, "mm"), d=(20, "mm"),
                     x_c=(x, "mm"), y_c=(y, "mm"), x=(50, "mm"), y=(50, "mm"), h=(50, "W/m^2/K"), k_1=(50, "W/m/K"), t_1=(10, "mm"))
               for x, y in centers)
    assert 25 + rise == pytest.approx(80.61, abs=0.03)


def test_the_average_is_the_surface_temperatures_average():
    args = (0.2, 0.3, 0.8, 0.4, 0.3, 0.5, 0.1, 0.3, 0.05)
    offset = (np.arange(12) + 0.5) / 12 - 0.5
    x, y = np.meshgrid(0.4 + 0.2 * offset, 0.3 + 0.3 * offset)
    assert np.mean(_spreading.rectangle_spreading_at(*args, x, y)) == pytest.approx(_spreading.rectangle_spreading(*args), rel=0.005)


def test_spreading_limits():
    # a uniform flux on a half space, and a source as large as the plate
    assert _spreading.disk_spreading(0.01, 1.0, 50.0, 1.0, 0.0) == pytest.approx(32 / (3 * np.pi**2), rel=0.015)
    assert _spreading.rectangle_spreading(1, 1, 1, 0.5, 0.5, 1.0, 0.1, 1.0, 0.0) == pytest.approx(0, abs=1e-12)
    # two layers of one material are one layer
    assert _spreading.disk_spreading(0.2, 0.5, 0.04, 1.0, 0.06) == pytest.approx(_spreading.disk_spreading(0.2, 0.5, 0.1, 1.0, 0.0))
    # an isothermal far side
    assert np.isfinite(_spreading.disk_spreading(0.2, np.inf, 0.1, 1.0, 0.0))


def test_a_square_spreader_is_near_the_disk():
    side = 1 / np.pi**0.5
    square = _spreading.rectangle_spreading(0.2, 0.2, 1, 0.5, 0.5, 0.5, 0.2, 1, 0)          # k a R
    disk = _spreading.disk_spreading(0.2, 0.5 * side, 0.2 / side, 1, 0) / (4 * 0.2 * side)  # k a R
    assert square == pytest.approx(disk, rel=0.03)


def test_spreading_takes_arrays_and_copies_as_code():
    t = np.array([2.0, 5.0, 10.0])
    given = dict(r_s=Q(5, "mm"), r_o=Q(25, "mm"), h=Q(400, "W/m^2/K"), k_1=Q(150, "W/m/K"))
    together = compute(HT.disk_spreading_resistance, t_1=Q(t, "mm"), **given).to("K/W").magnitude
    assert together == pytest.approx([compute(HT.disk_spreading_resistance, t_1=Q(v, "mm"), **given).to("K/W").magnitude for v in t])
    space = {}
    exec(_spreading.CODE, space)
    assert space["disk_spreading"](0.2, 0.5, 0.1, 0.3, 0.05) == pytest.approx(_spreading.disk_spreading(0.2, 0.5, 0.1, 0.3, 0.05))
    args = (0.2, 0.3, 0.8, 0.4, 0.3, 0.5, 0.1, 0.3, 0.05)
    assert space["rectangle_spreading"](*args) == pytest.approx(_spreading.rectangle_spreading(*args))
    assert space["rectangle_spreading_at"](*args, 0.1, 0.2) == pytest.approx(_spreading.rectangle_spreading_at(*args, 0.1, 0.2))


def test_spreading_functions_are_not_star_exported():
    import kilojoule.symbols as symbols

    assert not set(symbols.__all__) & {"rectangle_spreading", "disk_spreading", "ellipk", "ellipe"}


# ---- the shape factor of two arcs: McKee and Lienhard; opposite and
# exchanged arcs are reciprocal

@pytest.mark.parametrize("arc, gap, S", [(90, 90, 1.0), (60, 120, 0.7817), (72, 72, 0.8963)])
def test_arcs_and_regular_polygons(arc, gap, S):
    found = value(HT.arc_shape_factor, "m", L=(1, "m"), alpha=(arc, "deg"), beta=(arc, "deg"), gamma=(gap, "deg"))
    assert found == pytest.approx(S, abs=1e-3)


def test_either_gap_gives_the_same_shape_factor():
    given = dict(L=(1, "m"), alpha=(70, "deg"), beta=(40, "deg"))
    one, other = (value(HT.arc_shape_factor, "m", gamma=(g, "deg"), **given) for g in (100, 150))
    assert one == pytest.approx(other)


# ---- Cooper: Ji et al.'s Fig. 1, R134a at 3.62 bar on a copper tube

def test_cooper_matches_ji():
    h = value(HT.cooper_pool_boiling, "kW/m^2/K", q_s=(50, "kW/m^2"), p_r=3.62 / 40.59, M=(102.03, "kg/kmol"), R_p=(0.3, "um"),
              heater="horizontal copper cylinder")
    assert h == pytest.approx(7.09, rel=0.01)


# ---- Kim and Mudawar

R134A = dict(rho_l=(1206.7, "kg/m^3"), rho_v=(32.35, "kg/m^3"), mu_l=(195, "uPa*s"), mu_v=(11.7, "uPa*s"), sigma=(8.03, "mN/m"))


def test_two_phase_friction_chain():
    G, X, D = 500, 0.4, (1, "mm")
    l, v = (compute(FL.single_phase_friction_gradient, m_flux_k=Q(G * share, "kg/s/m^2"), D_h=Q(*D), rho=Q(*R134A["rho_" + p]), mu=Q(*R134A["mu_" + p]))
            for share, p in ((1 - X, "l"), (X, "v")))
    C = compute(FL.kim_mudawar_chisholm_parameter, m_flux=Q(G, "kg/s/m^2"), X=X, D_h=Q(*D), **{k: Q(*q) for k, q in R134A.items()})
    both = compute(FL.two_phase_friction_gradient, dp_dz_l=l, dp_dz_v=v, C=C).to("Pa/m").magnitude
    l, v, C = l.to("Pa/m").magnitude, v.to("Pa/m").magnitude, float(C)
    assert both == pytest.approx(l * (1 + C / (l / v)**0.5 + v / l))
    assert C > 0


def test_boiling_raises_the_friction_and_without_flux_does_not():
    given = dict(C=10, m_flux=(300, "kg/s/m^2"), X=0.2, D_h=(1, "mm"), h_fg=(178, "kJ/kg"), **{k: R134A[k] for k in ("rho_l", "mu_l", "sigma")})
    assert value(FL.kim_mudawar_boiling_chisholm, q_flux=(1e-6, "W/m^2"), **given) == pytest.approx(10, rel=1e-3)
    assert value(FL.kim_mudawar_boiling_chisholm, q_flux=(5e4, "W/m^2"), **given) > 10


def test_flow_boiling_is_near_kandlikars_in_a_tube_both_cover():
    given = dict(m_flux=(300, "kg/s/m^2"), X=0.3, h_fg=(178, "kJ/kg"), q_flux=(20, "kW/m^2"))
    small = value(HT.kim_mudawar_flow_boiling, "W/m^2/K", D_h=(5, "mm"), k_l=(0.081, "W/m/K"), Pr_l=3.4, p_r=0.164, **given, **R134A)
    Re = 300 * 0.7 * 0.005 / 195e-6
    h_sp = 0.023 * Re**0.8 * 3.4**0.4 * 0.081 / 0.005
    tube = value(HT.kandlikar_flow_boiling, "W/m^2/K", h_sp=(h_sp, "W/m^2/K"), G_sf=1.63, D=(5, "mm"), orientation="vertical",
                 rho_l=R134A["rho_l"], rho_v=R134A["rho_v"], **given)
    assert small == pytest.approx(tube, rel=0.35)


def test_dryout_quality_falls_with_the_heat_flux():
    given = dict(m_flux=(300, "kg/s/m^2"), D_h=(1, "mm"), h_fg=(178, "kJ/kg"), p_r=0.164, **{k: v for k, v in R134A.items() if k != "mu_v"})
    low, high = (value(HT.kim_mudawar_dryout_quality, q_flux=(q, "kW/m^2"), **given) for q in (10, 80))
    assert 0 < high < low < 1


# ---- Martin's chevron plates; independent values from the ht package (MIT)

def test_chevron_plates():
    assert value(FL.martin_chevron_friction, Re=20000, phi=(45, "deg")) == pytest.approx(0.78189, rel=1e-4)
    # at 0 degrees, a smooth tube's friction
    assert value(FL.martin_chevron_friction, Re=1000, phi=(0, "deg")) == pytest.approx(0.064)
    f = value(FL.martin_chevron_friction, Re=2000, phi=(45, "deg"))
    assert value(HT.martin_chevron, Re=2000, Pr=0.7, phi=(45, "deg"), f=f) == pytest.approx(30.4276, rel=1e-3)  # ht rounds to 0.122 Darcy
