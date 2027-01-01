"""
The solid mechanics formulas: each file's own example is checked when the
library is validated; here entries are checked against one another, in the
limits where two of them must agree, and against an integral or a
derivative worked out numerically.
"""

import math

import numpy as np
import pytest
from scipy import integrate

from kilojoule import Quantity
from kilojoule import formulas as F


def q(value, units=""):
    return Quantity(value, units)


def SI(value, units=""):
    return float(value.to(units).magnitude) if hasattr(value, "to") else float(value)


BEAM = dict(L=q(4, "m"), E=q(200, "GPa"), I=q(8.64e-6, "m^4"))
EI = 200e9*8.64e-6


def test_the_set_is_there_with_a_figure_for_every_formula():
    solids = F.solids
    assert len(solids) >= 149 and solids.title == "Solid mechanics" and len(solids.pages) == 14
    assert [f.id for f in solids if not f.figures] == []
    shown_only = sorted(f.id for f in solids if not f.computes)
    assert shown_only == ["castigliano_theorem", "elastic_curve_equation", "miner_rule", "moment_shear_relation", "shear_load_relation"]
    assert F.search("Mohr's circle").ids and "solids.flexure_formula" in F.search("bending stress").ids
    assert F.solids.where(topic="buckling").ids and F.flexure_formula.set == "solids"


def test_the_elastic_constants_agree():
    E, nu = q(200, "GPa"), 0.3
    G, K = F.shear_modulus(E=E, nu=nu), F.elastic_bulk_modulus(E=E, nu=nu)
    assert SI(E, "Pa") == pytest.approx(9*SI(K, "Pa")*SI(G, "Pa")/(3*SI(K, "Pa") + SI(G, "Pa")))
    stresses = dict(sigma_x=q(100, "MPa"), sigma_y=q(50, "MPa"), sigma_z=q(-30, "MPa"))
    volume = F.volumetric_strain(nu=nu, E=E, **stresses)
    assert SI(volume) == pytest.approx(SI(F.mean_normal_stress(**stresses), "Pa")/SI(K, "Pa"))
    along = [F.generalized_hookes_law(sigma_x=stresses[a], sigma_y=stresses[b], sigma_z=stresses[c], nu=nu, E=E)
             for a, b, c in (("sigma_x", "sigma_y", "sigma_z"), ("sigma_y", "sigma_z", "sigma_x"), ("sigma_z", "sigma_x", "sigma_y"))]
    assert sum(SI(value) for value in along) == pytest.approx(SI(volume))
    back = F.plane_stress_from_strains(E=E, nu=nu, epsilon_x=F.generalized_hookes_law(sigma_x=q(80, "MPa"), sigma_y=q(-40, "MPa"), nu=nu, E=E),
                                       epsilon_y=F.generalized_hookes_law(sigma_x=q(-40, "MPa"), sigma_y=q(80, "MPa"), nu=nu, E=E))
    assert SI(back, "MPa") == pytest.approx(80)


def test_a_formula_solves_for_any_of_its_symbols():
    given = dict(L=q(2, "m"), A=q(400, "mm^2"), E=q(200, "GPa"))
    delta = F.axial_deformation(P=q(50, "kN"), **given)
    assert SI(F.axial_deformation.evaluate("P", delta=delta, **given), "kN") == pytest.approx(50)
    assert SI(F.axial_strain_energy(P=q(50, "kN"), **given), "J") == pytest.approx(50e3*SI(delta, "m")/2)
    assert SI(F.shaft_power_torque(T=q(500, "N*m"), omega=q(1800, "rpm")), "kW") == pytest.approx(500*1800*2*math.pi/60/1e3)
    assert SI(F.shaft_power_torque.evaluate("T", P=q(50, "kW"), omega=q(1800, "rpm")), "N*m") == pytest.approx(50e3/(1800*2*math.pi/60))
    d = q(40, "mm")
    J = F.polar_second_moment(shape="circle", d=d)
    assert SI(J, "m^4") == pytest.approx(2*SI(F.second_moment_of_area(shape="circle", d=d), "m^4"))
    assert SI(F.torsion_shear_stress(T=q(500, "N*m"), r=d/2, J=J), "MPa") == pytest.approx(SI(F.solid_shaft_shear_stress(T=q(500, "N*m"), d=d), "MPa"))
    hollow = F.polar_second_moment(shape="hollow circle", d_o=q(50, "mm"), d_i=q(40, "mm"))
    assert SI(F.torsion_shear_stress(T=q(500, "N*m"), r=q(25, "mm"), J=hollow), "MPa") == pytest.approx(
        SI(F.hollow_shaft_shear_stress(T=q(500, "N*m"), d_o=q(50, "mm"), d_i=q(40, "mm")), "MPa"))


def test_torsion_of_sections_that_aren_t_round():
    square = F.rectangular_bar_torsion_constant(a=q(20, "mm"), b=q(20, "mm"))
    assert SI(square, "mm^4") == pytest.approx(0.1406*20**4, rel=1e-3)
    assert SI(F.rectangular_bar_torsion_stress(T=q(100, "N*m"), a=q(20, "mm"), b=q(20, "mm")), "Pa") == pytest.approx(4.81*100/0.02**3, rel=2e-3)
    # a thin strip: the closed forms of an open section
    strip = dict(a=q(400, "mm"), b=q(4, "mm"))
    assert SI(F.rectangular_bar_torsion_constant(**strip), "mm^4") == pytest.approx(400*4**3/3, rel=1e-2)
    assert SI(F.rectangular_bar_torsion_stress(T=q(20, "N*m"), **strip), "MPa") == pytest.approx(
        SI(F.thin_open_section_shear_stress(T=q(20, "N*m"), b=q(400, "mm"), t=q(4, "mm")), "MPa"), rel=1e-2)
    # a thin round tube by Bredt's formula and by the torsion formula
    r, t = 50.0, 1.0
    tube = F.thin_walled_tube_shear_stress(T=q(500, "N*m"), t=q(t, "mm"), A_m=q(math.pi*r**2, "mm^2"))
    exact = F.hollow_shaft_shear_stress(T=q(500, "N*m"), d_o=q(2*r + t, "mm"), d_i=q(2*r - t, "mm"))
    assert SI(tube, "MPa") == pytest.approx(SI(exact, "MPa"), rel=2e-2)
    twist = F.thin_walled_tube_twist(T=q(500, "N*m"), L=q(1, "m"), s=q(2*math.pi*r, "mm"), A_m=q(math.pi*r**2, "mm^2"), G=q(77, "GPa"), t=q(t, "mm"))
    round_twist = F.angle_of_twist(T=q(500, "N*m"), L=q(1, "m"), G=q(77, "GPa"), J=F.polar_second_moment(shape="thin-walled tube", r_m=q(r, "mm"), t=q(t, "mm")))
    assert SI(twist, "rad") == pytest.approx(SI(round_twist, "rad"))


def test_the_beam_table_agrees_with_the_deflection_curves():
    P, w, M_0 = q(10, "kN"), q(5, "kN/m"), q(6, "kN*m")
    cases = [("cantilever", "end force", F.cantilever_beam_deflection, dict(P=P), 4.0),
             ("cantilever", "uniform load", F.cantilever_beam_deflection, dict(w=w), 4.0),
             ("cantilever", "end moment", F.cantilever_beam_deflection, dict(M_0=M_0), 4.0),
             ("simply supported", "center force", F.simply_supported_beam_deflection, dict(P=P), 2.0),
             ("simply supported", "uniform load", F.simply_supported_beam_deflection, dict(w=w), 2.0),
             ("fixed", "center force", F.fixed_beam_deflection, dict(P=P), 2.0),
             ("fixed", "uniform load", F.fixed_beam_deflection, dict(w=w), 2.0)]
    for support, load, curve, value, at in cases:
        largest = F.beam_maximum_deflection(support=support, load=load, **value, **BEAM)
        assert SI(curve(load=load, x=q(at, "m"), **value, **BEAM), "m") == pytest.approx(SI(largest, "m")), (support, load)
        every = curve(load=load, x=q(np.linspace(0, 4, 81), "m"), **value, **BEAM).to("m").magnitude
        assert max(every) == pytest.approx(SI(largest, "m"), rel=1e-9)
    propped = F.propped_cantilever_deflection(w=w, x=q(np.linspace(0, 4, 4001), "m"), **BEAM).to("m").magnitude
    assert max(propped) == pytest.approx(SI(F.beam_maximum_deflection(support="propped cantilever", load="uniform load", w=w, **BEAM), "m"), rel=1e-6)
    # left out, the position makes the deflection a function of it
    curve = F.simply_supported_beam_deflection(load="force at a", P=P, a=q(2, "m"), **BEAM)
    center = F.simply_supported_beam_deflection(load="center force", P=P, **BEAM)
    for x in (0.5, 1.7, 2.0, 3.1):
        assert SI(curve(q(x, "m")), "m") == pytest.approx(SI(center(q(x, "m")), "m"))
    # the slope at the end is the curve's derivative there
    h = 1e-5
    end = (SI(F.cantilever_beam_deflection(load="uniform load", w=w, x=q(4, "m"), **BEAM), "m")
           - SI(F.cantilever_beam_deflection(load="uniform load", w=w, x=q(4 - h, "m"), **BEAM), "m"))/h
    assert end == pytest.approx(SI(F.beam_end_slope(support="cantilever", load="uniform load", w=w, **BEAM), "rad"), rel=1e-4)
    assert SI(F.beam_maximum_moment(support="fixed", load="uniform load", w=w, L=q(4, "m")), "kN*m") == pytest.approx(5*16/12)
    with pytest.raises(Exception):
        F.beam_maximum_deflection(support="fixed", load="end moment", M_0=M_0, **BEAM)


def test_bending_and_shear_in_a_section():
    b, h = q(60, "mm"), q(120, "mm")
    I = F.second_moment_of_area(shape="rectangle", b=b, h=h)
    S = F.elastic_section_modulus(shape="rectangle", b=b, h=h)
    assert SI(S, "m^3") == pytest.approx(SI(F.section_modulus(I=I, c=h/2), "m^3"))
    M = q(5, "kN*m")
    assert SI(F.maximum_bending_stress(M=M, c=h/2, I=I), "MPa") == pytest.approx(-SI(F.flexure_formula(M=M, y=h/2, I=I), "MPa"))
    assert SI(F.plastic_moment(S_y=q(250, "MPa"), Z=F.plastic_section_modulus(section="rectangle", b=b, h=h)), "kN*m") == pytest.approx(
        1.5*250e6*SI(S, "m^3")/1e3)
    V = q(20, "kN")
    tau = F.rectangular_section_shear_stress(V=V, b=b, h=h)
    total, _ = integrate.quad(lambda y: SI(tau(q(y, "m")), "Pa")*0.06, -0.06, 0.06)
    assert total == pytest.approx(20e3)                                   # the shear stress adds up to the shear force
    assert SI(tau(q(0, "mm")), "MPa") == pytest.approx(SI(F.maximum_transverse_shear_stress(V=V, A=b*h, section="rectangle"), "MPa"))
    assert SI(F.parallel_axis_theorem(I_c=I, A=b*h, d=h/2), "mm^4") == pytest.approx(60*120**3/3)
    assert SI(F.radius_of_gyration(I=I, A=b*h), "mm") == pytest.approx(120/math.sqrt(12))
    # a curved beam of large radius is a straight one
    r_c, depth = 2.4, 0.12
    r_n = F.curved_beam_neutral_radius(r_i=q(r_c - depth/2, "m"), r_o=q(r_c + depth/2, "m"), section="rectangle")
    inner = F.curved_beam_stress(M=M, r_n=r_n, r=q(r_c - depth/2, "m"), A=b*h, r_c=q(r_c, "m"))
    assert SI(inner, "MPa") == pytest.approx(SI(F.maximum_bending_stress(M=M, c=h/2, I=I), "MPa"), rel=3e-2)
    assert SI(inner, "MPa") > SI(F.maximum_bending_stress(M=M, c=h/2, I=I), "MPa")


def test_stress_at_a_point_keeps_what_turning_can_t_change():
    given = dict(sigma_x=q(80, "MPa"), sigma_y=q(-40, "MPa"), tau_xy=q(25, "MPa"))
    high, low = (SI(F.principal_stresses(**given, which=which), "MPa") for which in ("maximum", "minimum"))
    assert high + low == pytest.approx(40) and high - low == pytest.approx(2*SI(F.maximum_in_plane_shear_stress(**given), "MPa"))
    angle = F.principal_angle(**given)
    assert SI(F.plane_stress_normal(**given, theta=angle), "MPa") == pytest.approx(high)
    assert SI(F.plane_stress_shear(**given, theta=angle), "MPa") == pytest.approx(0, abs=1e-9)
    for theta in (10, 75, 130):
        turned = dict(sigma_x=F.plane_stress_normal(**given, theta=q(theta, "deg")),
                      sigma_y=F.plane_stress_normal(**given, theta=q(theta + 90, "deg")),
                      tau_xy=F.plane_stress_shear(**given, theta=q(theta, "deg")))
        assert SI(F.von_mises_stress(**turned, state="plane stress"), "MPa") == pytest.approx(SI(F.von_mises_stress(**given, state="plane stress"), "MPa"))
    principal = dict(sigma_1=q(high, "MPa"), sigma_2=q(0, "MPa"), sigma_3=q(low, "MPa"))
    mises = SI(F.von_mises_stress(**principal, state="principal"), "MPa")
    tresca = SI(F.tresca_stress(sigma_1=principal["sigma_1"], sigma_3=principal["sigma_3"]), "MPa")
    assert mises <= tresca <= 2/math.sqrt(3)*mises + 1e-9
    assert SI(F.octahedral_shear_stress(**principal), "MPa") == pytest.approx(math.sqrt(2)/3*mises)
    shear = F.von_mises_stress(sigma_x=q(0, "MPa"), sigma_y=q(0, "MPa"), tau_xy=q(100, "MPa"), state="plane stress")
    assert SI(shear, "MPa") == pytest.approx(100*math.sqrt(3))
    strains = dict(epsilon_x=500e-6, epsilon_y=-300e-6, gamma_xy=200e-6)
    assert SI(F.principal_strains(**strains, which="maximum")) - SI(F.principal_strains(**strains, which="minimum")) == pytest.approx(
        SI(F.maximum_in_plane_shear_strain(**strains)))
    bar = dict(P=q(50, "kN"), A=q(400, "mm^2"))
    assert SI(F.inclined_plane_normal_stress(**bar, theta=q(30, "deg")), "MPa") == pytest.approx(
        SI(F.plane_stress_normal(sigma_x=q(125, "MPa"), sigma_y=q(0, "MPa"), tau_xy=q(0, "MPa"), theta=q(30, "deg")), "MPa"))


def test_vessels_and_disks():
    p, r_i = q(2, "MPa"), 0.5
    thick = dict(p_i=p, r_i=q(r_i, "m"), r_o=q(r_i + 0.01, "m"))
    hoop = F.thick_cylinder_stress(component="hoop", r=q(r_i, "m"), **thick)
    assert SI(hoop, "MPa") == pytest.approx(SI(F.thin_cylinder_hoop_stress(p=p, r=q(r_i, "m"), t=q(10, "mm")), "MPa"), rel=2e-2)
    assert SI(F.thick_cylinder_axial_stress(**thick), "MPa") == pytest.approx(SI(F.thin_cylinder_axial_stress(p=p, r=q(r_i, "m"), t=q(10, "mm")), "MPa"), rel=2e-2)
    wall = dict(p_i=q(50, "MPa"), p_o=q(8, "MPa"), r_i=q(50, "mm"), r_o=q(100, "mm"))
    sums = []
    for r in (50, 65, 80, 100):
        radial = SI(F.thick_cylinder_stress(component="radial", r=q(r, "mm"), **wall), "MPa")
        sums.append(radial + SI(F.thick_cylinder_stress(component="hoop", r=q(r, "mm"), **wall), "MPa"))
    assert sums == pytest.approx([sums[0]]*4) and SI(F.thick_cylinder_stress(component="radial", r=q(50, "mm"), **wall), "MPa") == pytest.approx(-50)
    assert SI(F.thick_cylinder_stress(component="radial", r=q(100, "mm"), **wall), "MPa") == pytest.approx(-8)
    assert sums[0] == pytest.approx(2*SI(F.thick_cylinder_axial_stress(**wall), "MPa"))
    solid = F.rotating_disk_stress(disk="solid", nu=0.3, rho=q(7850, "kg/m^3"), omega=q(1000, "rad/s"), r_o=q(150, "mm"))
    bored = F.rotating_disk_stress(disk="with a bore", nu=0.3, rho=q(7850, "kg/m^3"), omega=q(1000, "rad/s"), r_o=q(150, "mm"), r_i=q(0.01, "mm"))
    assert SI(bored, "MPa") == pytest.approx(2*SI(solid, "MPa"), rel=1e-6)          # a pinhole doubles it
    fit = dict(delta=q(0.02, "mm"), R=q(25, "mm"), r_o=q(50, "mm"), E_o=q(200, "GPa"), nu_o=0.3, E_i=q(200, "GPa"), nu_i=0.3)
    assert SI(F.press_fit_pressure(**fit), "MPa") == pytest.approx(200e3*0.02/25*(50**2 - 25**2)*25**2/(2*25**2*50**2))


def test_columns():
    given = dict(E=q(200, "GPa"), L=q(3, "m"))
    I, A = q(2.16e-6, "m^4"), q(7200, "mm^2")
    r = F.radius_of_gyration(I=I, A=A)
    pinned = F.euler_buckling_load(I=I, **given)
    assert SI(pinned, "N")/SI(A, "m^2") == pytest.approx(SI(F.critical_buckling_stress(r=r, **given), "Pa"))
    fixed = F.euler_buckling_load(I=I, K=F.effective_length_factor(ends="fixed-fixed"), **given)
    assert SI(fixed, "N") == pytest.approx(4*SI(pinned, "N"))
    S_y = q(250, "MPa")
    at = SI(F.transition_slenderness(E=given["E"], S_y=S_y))
    johnson = F.johnson_column(S_y=S_y, L=q(at*0.02, "m"), r=q(20, "mm"), E=given["E"])
    euler = F.critical_buckling_stress(E=given["E"], L=q(at*0.02, "m"), r=q(20, "mm"))
    assert SI(johnson, "MPa") == pytest.approx(125) and SI(euler, "MPa") == pytest.approx(125)
    assert SI(F.slenderness_ratio(L=q(at*0.02, "m"), r=q(20, "mm"))) == pytest.approx(at)
    centered = dict(A=A, c=q(30, "mm"), r=r, L=q(3, "m"), E=given["E"])
    assert SI(F.secant_formula(P=q(100, "kN"), e=q(0, "mm"), **centered), "MPa") == pytest.approx(100e3/7200)
    load = F.secant_formula.evaluate("P", sigma_max=S_y, e=q(10, "mm"), bounds=(1e3, SI(pinned, "N")*0.999), **centered)
    assert 0 < SI(load, "N") < SI(pinned, "N")
    assert SI(F.secant_formula(P=load, e=q(10, "mm"), **centered), "MPa") == pytest.approx(250)


def test_fatigue_and_fracture():
    cycle = dict(sigma_max=q(180, "MPa"), sigma_min=q(-60, "MPa"))
    amplitude, mean = F.stress_amplitude(**cycle), F.cycle_mean_stress(**cycle)
    assert SI(amplitude, "MPa") + SI(mean, "MPa") == pytest.approx(180) and SI(F.stress_ratio(**cycle)) == pytest.approx(-1/3)
    strengths = dict(S_e=q(200, "MPa"), S_ut=q(500, "MPa"), S_y=q(400, "MPa"))
    factor = {name: SI(F.fatigue_safety_factor(criterion=name, sigma_a=amplitude, sigma_m=mean,
                                               **{k: v for k, v in strengths.items() if k in (("S_e", "S_ut") if name in ("Goodman", "Gerber") else ("S_e", "S_y"))}))
              for name in ("Goodman", "Gerber", "Soderberg", "ASME elliptic")}
    assert factor["Soderberg"] < factor["Goodman"] < factor["Gerber"] and factor["Soderberg"] < factor["ASME elliptic"]
    for name in ("Goodman", "Gerber"):
        none = F.fatigue_safety_factor(criterion=name, sigma_a=amplitude, sigma_m=q(0, "MPa"), S_e=strengths["S_e"], S_ut=strengths["S_ut"])
        assert SI(none) == pytest.approx(200/120)
    equal = F.goodman_equivalent_stress(sigma_a=amplitude, sigma_m=mean, S_ut=strengths["S_ut"])
    assert SI(equal, "MPa") == pytest.approx(120/(1 - 60/500))              # at this mean stress, the amplitude alone scaled
    basquin = dict(sigma_f=q(900, "MPa"), b=-0.09)
    life = F.basquin_equation.evaluate("N_f", sigma_a=q(300, "MPa"), bounds=(1, 1e12), **basquin)
    assert SI(F.basquin_equation(N_f=life, **basquin), "MPa") == pytest.approx(300) and SI(life) == pytest.approx(0.5*(300/900)**(1/-0.09))
    assert SI(F.fatigue_notch_factor(q=SI(F.notch_sensitivity(form="Peterson", a_m=q(0.1, "mm"), r=q(2, "mm"))), K_t=3.0)) == pytest.approx(1 + 2/1.05)
    assert SI(F.elliptical_hole_factor(a=q(5, "mm"), b=q(5, "mm"))) == pytest.approx(3)
    assert SI(F.circular_hole_stress(sigma=q(50, "MPa"), a=q(10, "mm"), r=q(10, "mm"), theta=q(90, "deg")), "MPa") == pytest.approx(150)
    assert SI(F.finite_width_hole_factor(d=q(1, "mm"), w=q(1000, "mm"))) == pytest.approx(3, rel=4e-3)
    # the life of a growing crack is the Paris law added up
    crack = dict(C=q(1e-11, "m"), m=3.0)
    cycles = F.paris_life(a_i=q(1, "mm"), a_f=q(10, "mm"), Delta_sigma=q(100, "MPa"), Y=1.12, **crack)

    def per_length(a):
        K = F.stress_intensity_factor(Y=1.12, sigma=q(100, "MPa"), a=q(a, "m"))
        return 1/SI(F.paris_law(Delta_K=K, **crack), "m")

    added, _ = integrate.quad(per_length, 0.001, 0.01)
    assert SI(cycles) == pytest.approx(added, rel=1e-6)
    K = F.stress_intensity_factor(sigma=q(100, "MPa"), a=q(5, "mm"))
    assert SI(F.stress_intensity_factor.evaluate("a", K_I=K, sigma=q(100, "MPa")), "mm") == pytest.approx(5)
    assert SI(F.energy_release_rate(state="plane stress", K_I=K, E=q(70, "GPa")), "J/m^2") == pytest.approx(SI(K, "Pa*m**0.5")**2/70e9)
    griffith = F.griffith_fracture_stress(E=q(70, "GPa"), gamma_s=q(1, "J/m^2"), a=q(1, "mm"))
    at_fracture = F.stress_intensity_factor(sigma=griffith, a=q(1, "mm"))
    assert SI(F.energy_release_rate(state="plane stress", K_I=at_fracture, E=q(70, "GPa")), "J/m^2") == pytest.approx(2.0)   # two new surfaces
    assert SI(F.center_crack_geometry_factor(a=q(0.01, "mm"), w=q(100, "mm"))) == pytest.approx(1, rel=1e-6)
    zone = {state: SI(F.crack_tip_plastic_zone(state=state, K_I=K, S_y=q(500, "MPa")), "mm") for state in ("plane stress", "plane strain")}
    assert zone["plane stress"] == pytest.approx(3*zone["plane strain"])


def test_contact_springs_plates_and_impact():
    E_star = F.contact_modulus(nu_1=0.3, E_1=q(200, "GPa"), nu_2=0.3, E_2=q(200, "GPa"))
    R = F.effective_contact_radius(R_1=q(20, "mm"), R_2=q(20, "mm"))
    a = F.hertz_sphere_contact_radius(F=q(1, "kN"), R=R, E_star=E_star)
    p_0 = F.hertz_sphere_contact_pressure(F=q(1, "kN"), R=R, E_star=E_star)
    assert SI(p_0, "Pa") == pytest.approx(1.5*1000/(math.pi*SI(a, "m")**2))
    b = F.hertz_cylinder_contact_width(F=q(1, "kN"), R=R, L=q(20, "mm"), E_star=E_star)
    line = F.hertz_cylinder_contact_pressure(F=q(1, "kN"), R=R, L=q(20, "mm"), E_star=E_star)
    assert SI(line, "Pa") == pytest.approx(4/math.pi*1000/(2*SI(b, "m")*0.02))
    spring = dict(F=q(200, "N"), D=q(30, "mm"), d=q(4, "mm"))
    plain, wahl = (SI(F.helical_spring_shear_stress(factor=name, **spring), "MPa") for name in ("none", "Wahl"))
    assert plain == pytest.approx(SI(F.solid_shaft_shear_stress(T=q(200*0.015, "N*m"), d=q(4, "mm")), "MPa")) and wahl > plain
    D_p = F.plate_flexural_rigidity(E=q(200, "GPa"), t=q(5, "mm"), nu=0.3)
    plate = dict(p=q(50, "kPa"), a=q(100, "mm"), D_p=D_p)
    ratio = SI(F.circular_plate_deflection(edge="simply supported", nu=0.3, **plate), "mm")/SI(F.circular_plate_deflection(edge="clamped", **plate), "mm")
    assert ratio == pytest.approx(5.3/1.3)
    assert SI(F.impact_factor(h=q(0, "mm"), delta_st=q(0.5, "mm"))) == pytest.approx(2)
    assert SI(F.true_strain(epsilon=1e-6)) == pytest.approx(1e-6, rel=1e-5) and SI(F.true_stress(sigma=q(400, "MPa"), epsilon=0.1), "MPa") == pytest.approx(440)
    assert SI(F.ramberg_osgood(sigma=q(280, "MPa"), E=q(70, "GPa"), S_y=q(280, "MPa"), n=15)) == pytest.approx(0.004 + 0.002)
    assert SI(F.thermal_stress(E=q(200, "GPa"), alpha=q(12e-6, "1/K"), Delta_T=q(50, "K")), "MPa") == pytest.approx(
        -SI(F.hookes_law(E=q(200, "GPa"), epsilon=F.thermal_strain(alpha=q(12e-6, "1/K"), Delta_T=q(50, "K"))), "MPa"))
