"""
kj.dimensional: the dimensionless groups of a problem's variables, by
the Buckingham Pi theorem.

The groups of textbook problems are checked by their forms, every group
by having no dimensions, and a model's speed by the group it is to keep.
"""

from fractions import Fraction

import pytest

from kilojoule import Quantity
from kilojoule import formulas as F
from kilojoule.dimensional import Group, pi_groups

DRAG = {"F": "N", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s"}


def test_the_drag_of_a_sphere_has_two_groups():
    groups = pi_groups(DRAG, repeating=["rho", "V", "D"])
    assert groups.count == len(groups) == 2 and groups.rank == 3 and groups.dimensions == ["M", "L", "T"]
    assert groups.matrix == [[1, 1, 0, 0, 1], [1, -3, 1, 1, -1], [-2, 0, -1, 0, -1]]
    force, viscous = groups
    assert force.powers == {"F": 1, "rho": -1, "V": -2, "D": -2} and force.expression == "F/(rho*V**2*D**2)"
    assert viscous.powers == {"mu": 1, "rho": -1, "V": -1, "D": -1}
    assert force.name.startswith("force coefficient") and viscous.name == "1 over the Reynolds number"
    assert force.latex == r"\frac{F}{\rho\,V^{2}\,D^{2}}" and viscous.latex == r"\frac{\mu}{\rho\,V\,D}"
    assert groups[1] is viscous and "Pi_1 = F/(rho*V**2*D**2)" in groups.table()
    # the theorem's count is the library's
    assert int(F.buckingham_pi_theorem(n=5, r=groups.rank).magnitude) == groups.count
    assert [formula.id.split(".")[-1] for formula in groups.formulas] == ["buckingham_pi_theorem"]
    # repeating variables are chosen when none are given: the first independent ones after the first variable
    assert pi_groups(DRAG).repeating == ["rho", "V", "D"]
    # quantities give their units
    same = pi_groups({"F": Quantity(3, "lbf"), "rho": Quantity(1.2, "kg/m^3"), "V": Quantity(20, "mph"), "D": Quantity(2, "ft"),
                      "mu": Quantity(18, "uPa*s")})
    assert [group.powers for group in same] == [group.powers for group in groups]


def test_every_group_has_no_dimensions():
    problems = (
        {"Delta_p": "Pa", "rho": "kg/m^3", "V": "m/s", "D": "m", "mu": "Pa*s", "L": "m", "epsilon": "mm"},
        {"V": "m/s", "g": "m/s^2", "h": "m", "lambda": "m", "sigma": "N/m", "rho": "kg/m^3"},
        {"P": "W", "rho": "kg/m^3", "N": "1/s", "D": "m", "Q": "m^3/s", "mu": "Pa*s"},
        {"h": "W/m^2/K", "k": "W/m/K", "D": "m", "V": "m/s", "rho": "kg/m^3", "mu": "Pa*s", "c_p": "J/kg/K"},
        {"f": "Hz", "V": "m/s", "D": "m", "theta": "rad"},
    )
    for variables in problems:
        groups = pi_groups(variables)
        assert groups.count == len(variables) - groups.rank
        values = {name: Quantity(1.7 + index, units) for index, (name, units) in enumerate(variables.items())}
        for group in groups:
            group.value(**{name: values[name] for name in group.powers})         # raises if it has dimensions
        # each variable that isn't repeated is in one group, to the first power
        others = [name for name in variables if name not in groups.repeating]
        assert [next(name for name in group.powers if name in others) for group in groups] == others
    pipe, waves, pump, heat, vortex = (pi_groups(variables) for variables in problems)
    assert [group.name for group in pipe] == ["Euler number, a pressure coefficient", "1 over the Reynolds number", "ratio of lengths",
                                              "ratio of lengths"]
    assert [group.name for group in pi_groups(problems[1], repeating=["rho", "g", "h"])] == [
        "Froude number", "ratio of lengths", "1 over the Bond number"]
    assert [group.name for group in pi_groups(problems[2], repeating=["rho", "N", "D"])][:2] == ["power coefficient", "flow coefficient"]
    assert heat.rank == 4 and heat.count == 3 and heat.dimensions == ["M", "L", "T", "Θ"]
    assert [group.name for group in vortex] == ["Strouhal number", None] and vortex[1].powers == {"theta": 1}
    assert waves.count == 3 and pump.count == 3


def test_a_froude_number_has_half_powers():
    group = pi_groups({"V": "m/s", "g": "m/s^2", "h": "m"}, repeating=["g", "h"])[0]
    assert group.powers == {"V": 1, "g": Fraction(-1, 2), "h": Fraction(-1, 2)} and group.name == "Froude number"
    assert group.expression == "V/(g**(1/2)*h**(1/2))" and group.latex == r"\frac{V}{g^{1/2}\,h^{1/2}}"
    value = group.value(V=Quantity(3, "m/s"), g=Quantity(9.81, "m/s^2"), h=Quantity(2, "m"))
    assert float(value.magnitude) == pytest.approx(3/(9.81*2)**0.5)


def test_a_model_keeps_a_group_by_the_value_of_one_variable():
    reynolds = pi_groups(DRAG, repeating=["rho", "V", "D"])[1]
    air = dict(mu=Quantity(18, "uPa*s"), rho=Quantity(1.2, "kg/m^3"))
    water = dict(mu=Quantity(1, "mPa*s"), rho=Quantity(998, "kg/m^3"))
    prototype = reynolds.value(V=Quantity(30, "m/s"), D=Quantity(2, "m"), **air)
    assert float(prototype.magnitude) == pytest.approx(18e-6/(1.2*30*2))
    # a tenth-scale model in water, at the same Reynolds number
    speed = reynolds.solve("V", like=prototype, D=Quantity(20, "cm"), **water)
    assert float(speed.to("m/s").magnitude) == pytest.approx(30*2*1.2/18e-6*1e-3/(998*0.2))
    assert float(reynolds.value(V=speed, D=Quantity(20, "cm"), **water).magnitude) == pytest.approx(float(prototype.magnitude))
    with pytest.raises(ValueError, match="isn't in the group"):
        reynolds.solve("F", like=prototype, D=Quantity(20, "cm"), **water)
    with pytest.raises(TypeError, match="give a value for"):
        reynolds.solve("V", like=prototype, D=Quantity(20, "cm"))
    with pytest.raises(TypeError, match="needs"):
        reynolds.value(V=Quantity(30, "m/s"))
    with pytest.raises(ValueError, match="dimensionless"):
        reynolds.value(V=Quantity(30, "m/s"), D=Quantity(2, "s"), **air)


def test_repeating_variables_must_be_independent():
    with pytest.raises(ValueError, match="independent dimensions"):
        pi_groups({"F": "N", "V": "m/s", "D": "m", "L": "m", "mu": "Pa*s"}, repeating=["V", "D", "L"])
    with pytest.raises(ValueError, match="rank 3"):
        pi_groups(DRAG, repeating=["rho", "V"])
    with pytest.raises(ValueError, match="isn't among"):
        pi_groups(DRAG, repeating=["rho", "V", "nu"])
    with pytest.raises(ValueError, match="two variables"):
        pi_groups({"V": "m/s"})
    # variables with no dimensions at all are groups by themselves
    ratios = pi_groups({"eta": "", "theta": "deg"})
    assert ratios.rank == 0 and ratios.count == 2 and ratios.repeating == []
    # two dimensions that only occur together count once: force and energy with a length
    work = pi_groups({"W": "J", "F": "N", "d": "m"})
    assert work.rank == 2 and work.count == 1 and work[0].powers == {"W": 1, "F": -1, "d": -1}


def test_the_steps_show_the_matrix_and_the_groups():
    groups = pi_groups(DRAG, repeating=["rho", "V", "D"], names={"F": "F_D"})
    steps = groups.steps()
    text = steps.markdown()
    assert "dimensional matrix" in text and "| M | 1 | 1 | 0 | 0 | 1 |" in text and "Buckingham Pi" in text
    assert r"\frac{F_D}{\rho\,V^{2}\,D^{2}}" in text and "Reynolds number" in text
    assert int(steps.values["k"].magnitude) == 2
    assert groups._repr_markdown_().count("\n") == 3 and "Group(mu/(rho*V*D))" in repr(groups[1])
    assert isinstance(groups[0], Group) and repr(groups) == "Groups(5 variables, rank 3, 2 groups)"
