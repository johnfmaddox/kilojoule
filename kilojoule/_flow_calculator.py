"""The compressible flow calculators of an editor's Properties view
(:mod:`kilojoule._property_finder` lists them beside the substances): the
ratios of isentropic flow, a normal shock, an oblique shock, an expansion
fan, a cone's shock, and Fanno and Rayleigh flow, from the ratio of
specific heats and one or two values, and the code that finds the same in
a notebook

What a gas table at the back of a textbook gives, without the
interpolation: any one of a row's values finds the others. The numbers
come from :mod:`kilojoule.formulas._compressible`, as
:mod:`kilojoule.compressible`'s tools' do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable, Collection
from typing import Any

from . import _magic
from .formulas import _compressible as _c

#: the kind they're listed under, and what one is called
KIND, HEADING, ONE = "compressible", "Compressible flow", "compressible flow"

#: what the page's form says for one of them, in place of a substance's words
LABELS = {"load": "the lines that find its values", "lookup": "one value, from those below", "button": "Calculate",
          "busy": "Calculating…"}

GAMMA = "heat_capacity_ratio"

#: each value a calculator takes or gives: its name in words, the symbol the
#: page shows, the units it's typed in, and the name a notebook's variable has
QUANTITIES = {
    GAMMA: ("ratio of specific heats", "γ", "", "gamma"),
    "Mach_number": ("Mach number", "Ma", "", "Ma"),
    "stagnation_temperature_ratio": ("stagnation over static temperature", "T₀/T", "", "T_ratio"),
    "stagnation_pressure_ratio": ("stagnation over static pressure", "p₀/p", "", "p_ratio"),
    "stagnation_density_ratio": ("stagnation over static density", "ρ₀/ρ", "", "rho_ratio"),
    "area_ratio": ("area over the sonic throat's", "A/A*", "", "A_ratio"),
    "area_ratio_subsonic": ("area over the sonic throat's, of a subsonic flow", "A/A*", "", "A_ratio"),
    "area_ratio_supersonic": ("area over the sonic throat's, of a supersonic flow", "A/A*", "", "A_ratio"),
    "Mach_angle": ("Mach angle", "μ", "deg", "mu"),
    "Prandtl_Meyer_angle": ("Prandtl-Meyer angle", "ν", "deg", "nu"),
    "Mach_number_ahead": ("Mach number ahead", "Ma₁", "", "Ma_1"),
    "Mach_number_behind": ("Mach number behind", "Ma₂", "", "Ma_2"),
    "pressure_ratio": ("pressure behind over pressure ahead", "p₂/p₁", "", "p_ratio"),
    "temperature_ratio": ("temperature behind over temperature ahead", "T₂/T₁", "", "T_ratio"),
    "density_ratio": ("density behind over density ahead", "ρ₂/ρ₁", "", "rho_ratio"),
    "stagnation_pressure_ratio_across": ("stagnation pressure behind over that ahead", "p₀₂/p₀₁", "", "p_0_ratio"),
    "pitot_pressure_ratio": ("stagnation pressure behind over static pressure ahead", "p₀₂/p₁", "", "pitot_ratio"),
    "deflection": ("angle the flow turns through", "θ", "deg", "theta"),
    "shock_angle": ("angle of the shock to the flow ahead", "β", "deg", "beta"),
    "largest_deflection": ("largest deflection with an attached shock", "θ max", "deg", "theta_max"),
    "normal_Mach_number_ahead": ("Mach number of the velocity normal to the shock", "Ma n1", "", "Ma_n1"),
    "turn": ("angle the flow turns through", "θ", "deg", "theta"),
    "Prandtl_Meyer_angle_ahead": ("Prandtl-Meyer angle ahead", "ν₁", "deg", "nu_1"),
    "Prandtl_Meyer_angle_behind": ("Prandtl-Meyer angle behind", "ν₂", "deg", "nu_2"),
    "Mach_angle_ahead": ("Mach angle ahead", "μ₁", "deg", "mu_1"),
    "Mach_angle_behind": ("Mach angle behind", "μ₂", "deg", "mu_2"),
    "cone_half_angle": ("half-angle of the cone", "θ c", "deg", "theta_c"),
    "surface_Mach_number": ("Mach number on the cone's surface", "Ma s", "", "Ma_s"),
    "surface_pressure_ratio": ("pressure on the cone over the flow's", "p s/p₁", "", "p_surface_ratio"),
    "largest_cone_half_angle": ("bluntest cone with an attached shock", "θ c max", "deg", "theta_max"),
    "friction_length": ("friction length to Mach 1, f L*/D", "f L*/D", "", "fL_star_D"),
    "friction_length_subsonic": ("friction length to Mach 1, of a subsonic flow", "f L*/D", "", "fL_star_D"),
    "friction_length_supersonic": ("friction length to Mach 1, of a supersonic flow", "f L*/D", "", "fL_star_D"),
    "pressure_to_sonic": ("pressure over the pressure at Mach 1", "p/p*", "", "p_to_sonic"),
    "temperature_to_sonic": ("temperature over the temperature at Mach 1", "T/T*", "", "T_to_sonic"),
    "density_to_sonic": ("density over the density at Mach 1", "ρ/ρ*", "", "rho_to_sonic"),
    "velocity_to_sonic": ("velocity over the velocity at Mach 1", "V/V*", "", "V_to_sonic"),
    "stagnation_pressure_to_sonic": ("stagnation pressure over that at Mach 1", "p₀/p₀*", "", "p_0_to_sonic"),
    "stagnation_temperature_to_sonic": ("stagnation temperature over that at Mach 1", "T₀/T₀*", "", "T_0_to_sonic"),
    "stagnation_temperature_to_sonic_subsonic": ("stagnation temperature over that at Mach 1, of a subsonic flow",
                                                 "T₀/T₀*", "", "T_0_to_sonic"),
    "stagnation_temperature_to_sonic_supersonic": ("stagnation temperature over that at Mach 1, of a supersonic flow",
                                                   "T₀/T₀*", "", "T_0_to_sonic"),
}


def _degrees(value):
    from .units import Quantity

    return Quantity(math.degrees(value), "deg")


def _one(known, *names):
    """The one of `names` that's given, and its value"""
    found = [name for name in names if name in known]
    if len(found) != 1:
        raise ValueError("Give one of " + ", ".join(QUANTITIES[name][0] for name in dict.fromkeys(names)) + ".")
    return found[0], known[found[0]]


def _supersonic(M, what="A shock"):
    if not M > 1:
        raise ValueError(f"{what} needs a Mach number above 1 ahead of it; this one is {M:.5g}.")
    return M


# ------------------------------------------------------------- what each finds


def _isentropic(known, g):
    name, value = _one(known, "Mach_number", "stagnation_pressure_ratio", "stagnation_temperature_ratio",
                       "area_ratio_subsonic", "area_ratio_supersonic", "Mach_angle", "Prandtl_Meyer_angle")
    if name == "Mach_number":
        M = value
    elif name == "stagnation_pressure_ratio":
        if value < 1:
            raise ValueError("The stagnation pressure is never below the static pressure: the ratio is 1 or more.")
        M = _c.mach_from_pressure_ratio(value, g)
    elif name == "stagnation_temperature_ratio":
        if value < 1:
            raise ValueError("The stagnation temperature is never below the static temperature: the ratio is 1 or more.")
        M = math.sqrt(2/(g - 1)*(value - 1))
    elif name.startswith("area_ratio"):
        M = _c.mach_from_area(value, g, name.endswith("supersonic"))
    elif name == "Mach_angle":
        if not 0 < value <= math.pi/2:
            raise ValueError("A Mach angle is between 0 and 90 degrees.")
        M = 1/math.sin(value)
    else:
        M = _c.mach_from_prandtl_meyer(value, g)
    if not M > 0:
        raise ValueError("The Mach number must be positive.")
    found = {"Mach_number": M, "stagnation_temperature_ratio": _c.temperature_ratio(M, g),
             "stagnation_pressure_ratio": _c.pressure_ratio(M, g), "stagnation_density_ratio": _c.density_ratio(M, g),
             "area_ratio": _c.area_ratio(M, g)}
    if M >= 1:
        found.update(Mach_angle=_degrees(_c.mach_angle(M)), Prandtl_Meyer_angle=_degrees(_c.prandtl_meyer(M, g)))
    return found


def _normal(known, g):
    name, value = _one(known, "Mach_number_ahead", "Mach_number_behind", "pressure_ratio", "stagnation_pressure_ratio_across")
    if name == "Mach_number_ahead":
        M = value
    elif name == "Mach_number_behind":
        if not math.sqrt((g - 1)/(2*g)) < value < 1:
            raise ValueError(f"Behind a normal shock the Mach number is between {math.sqrt((g - 1)/(2*g)):.4g} and 1.")
        M = _c.shock_mach(value, g)        # the relation between the two is the same both ways
    elif name == "pressure_ratio":
        if value < 1:
            raise ValueError("The pressure rises across a shock: the ratio is 1 or more.")
        M = math.sqrt(1 + (g + 1)/(2*g)*(value - 1))
    else:
        M = _c.mach_from_shock_loss(value, g)
    _supersonic(M)
    return {"Mach_number_ahead": M, "Mach_number_behind": _c.shock_mach(M, g), "pressure_ratio": _c.shock_pressure(M, g),
            "temperature_ratio": _c.shock_temperature(M, g), "density_ratio": _c.shock_density(M, g),
            "stagnation_pressure_ratio_across": _c.shock_stagnation_pressure(M, g),
            "pitot_pressure_ratio": _c.pitot_ratio(M, g)}


def _oblique(strong):
    def solve(known, g):
        if "Mach_number_ahead" not in known:
            raise ValueError("Give the Mach number ahead of the shock.")
        M = _supersonic(known["Mach_number_ahead"])
        name, value = _one(known, "deflection", "shock_angle")
        if name == "deflection":
            theta, beta = value, _c.shock_angle(M, value, g, strong)
        else:
            if not _c.mach_angle(M) <= value <= math.pi/2:
                raise ValueError(f"A shock's angle is between the Mach angle, {math.degrees(_c.mach_angle(M)):.5g} "
                                 "degrees here, and 90 degrees.")
            theta, beta = _c.deflection(M, value, g), value
        normal = M*math.sin(beta)
        return {"Mach_number_ahead": M, "shock_angle": _degrees(beta), "deflection": _degrees(theta),
                "Mach_number_behind": _c.oblique_mach(M, beta, theta, g), "normal_Mach_number_ahead": normal,
                "pressure_ratio": _c.shock_pressure(normal, g), "temperature_ratio": _c.shock_temperature(normal, g),
                "density_ratio": _c.shock_density(normal, g),
                "stagnation_pressure_ratio_across": _c.shock_stagnation_pressure(normal, g),
                "largest_deflection": _degrees(_c.max_deflection(M, g))}

    return solve


def _expansion(known, g):
    if "Mach_number_ahead" not in known:
        raise ValueError("Give the Mach number ahead of the fan.")
    M = known["Mach_number_ahead"]
    if M < 1:
        raise ValueError(f"An expansion fan needs a Mach number of 1 or more ahead of it; this one is {M:.5g}.")
    name, value = _one(known, "turn", "Mach_number_behind", "pressure_ratio")
    ahead = _c.prandtl_meyer(M, g)
    if name == "turn":
        if value < 0:
            raise ValueError("An expansion turns the flow away from itself: the turn is positive.")
        M_2 = _c.mach_from_prandtl_meyer(ahead + value, g)
    elif name == "Mach_number_behind":
        M_2 = value
    else:
        if not 0 < value <= 1:
            raise ValueError("The pressure falls through an expansion: the ratio is between 0 and 1.")
        M_2 = _c.mach_from_pressure_ratio(_c.pressure_ratio(M, g)/value, g)
    if M_2 < M:
        raise ValueError("The flow speeds up through an expansion: the Mach number behind is above the one ahead.")
    behind = _c.prandtl_meyer(M_2, g)
    return {"Mach_number_ahead": M, "Mach_number_behind": M_2, "turn": _degrees(behind - ahead),
            "pressure_ratio": _c.pressure_ratio(M, g)/_c.pressure_ratio(M_2, g),
            "temperature_ratio": _c.temperature_ratio(M, g)/_c.temperature_ratio(M_2, g),
            "density_ratio": _c.density_ratio(M, g)/_c.density_ratio(M_2, g),
            "Prandtl_Meyer_angle_ahead": _degrees(ahead), "Prandtl_Meyer_angle_behind": _degrees(behind),
            "Mach_angle_ahead": _degrees(_c.mach_angle(M)), "Mach_angle_behind": _degrees(_c.mach_angle(M_2))}


def _cone(known, g):
    missing = [QUANTITIES[name][0] for name in ("Mach_number_ahead", "cone_half_angle") if name not in known]
    if missing:
        raise ValueError(f"Give the {' and the '.join(missing)}.")
    M, cone = _supersonic(known["Mach_number_ahead"], "A cone's shock"), known["cone_half_angle"]
    beta, surface = _c.cone_shock(M, cone, g)
    theta = _c.deflection(M, beta, g)
    behind = _c.oblique_mach(M, beta, theta, g)
    normal = M*math.sin(beta)
    return {"Mach_number_ahead": M, "cone_half_angle": _degrees(cone), "shock_angle": _degrees(beta),
            "surface_Mach_number": surface,
            "surface_pressure_ratio": _c.shock_pressure(normal, g)*_c.pressure_ratio(behind, g)/_c.pressure_ratio(surface, g),
            "Mach_number_behind": behind, "stagnation_pressure_ratio_across": _c.shock_stagnation_pressure(normal, g),
            "largest_cone_half_angle": _degrees(_c.cone_max_angle(M, g)[0])}


def _fanno(known, g):
    name, value = _one(known, "Mach_number", "friction_length_subsonic", "friction_length_supersonic")
    M = value if name == "Mach_number" else _c.mach_from_fanno_length(value, g, name.endswith("supersonic"))
    if not M > 0:
        raise ValueError("The Mach number must be positive.")
    ratios = _c.fanno_ratios(M, g)
    return {"Mach_number": M, "friction_length": _c.fanno_length(M, g), "pressure_to_sonic": ratios["p"],
            "temperature_to_sonic": ratios["T"], "density_to_sonic": ratios["rho"], "velocity_to_sonic": ratios["V"],
            "stagnation_pressure_to_sonic": ratios["p_0"]}


def _rayleigh(known, g):
    name, value = _one(known, "Mach_number", "stagnation_temperature_to_sonic_subsonic",
                       "stagnation_temperature_to_sonic_supersonic")
    M = value if name == "Mach_number" else _c.mach_from_rayleigh(value, g, name.endswith("supersonic"))
    if not M > 0:
        raise ValueError("The Mach number must be positive.")
    ratios = _c.rayleigh_ratios(M, g)
    return {"Mach_number": M, "stagnation_temperature_to_sonic": ratios["T_0"], "pressure_to_sonic": ratios["p"],
            "temperature_to_sonic": ratios["T"], "density_to_sonic": ratios["rho"], "velocity_to_sonic": ratios["V"],
            "stagnation_pressure_to_sonic": ratios["p_0"]}


# ------------------------------------------------------------- the calculators


@dataclass(frozen=True)
class Model:
    """One calculator: what it's given, what it finds, and how a notebook
    finds the same"""
    name: str                # in the list
    words: str               # what it's for, a sentence
    search: str              # more words a search finds it by
    count: int               # how many values it takes besides the ratio of specific heats
    given: tuple             # the values to choose from
    start: tuple             # the ones the form starts with, with a value each
    finds: tuple             # what it gives, the first being what a lookup finds
    solve: Callable
    tool: str = ""           # kj.compressible's class that solves it, if one does
    more: str = ""           # what that tool does besides, in a sentence
    variable: str = ""       # a notebook's name for the solved tool
    takes: tuple = ()        # (value, the tool's argument) for each value the tool takes
    extra: str = ""          # more arguments of the tool's call
    reads: tuple = ()        # (value, how a notebook reads it): {v} is the tool, {kj} kiloJoule
    formulas: tuple = ()     # the library's formulas behind it
    label: str = ""          # among an entry's models: "weak shock"


#: what most of the tools do besides finding ratios
_MORE = ("takes a temperature and a pressure too, for values and not only ratios, draws itself, and shows its steps in a "
         "`%%kilojoule` cell.")


def _formula(name, property=None, **arguments):
    """How a notebook reads a value from the library's formula `name`"""
    given = ", ".join(f"{key}={value}" for key, value in {**arguments, "gamma": "gamma"}.items())
    return "{kj}.formulas." + name + "(" + given + (f", property='{property}'" if property else "") + ")"


_SHOCK_READS = (("Mach_number_behind", "{v}.Ma_2"), ("pressure_ratio", "{v}.p_ratio"), ("temperature_ratio", "{v}.T_ratio"),
                ("density_ratio", "{v}.rho_ratio"), ("stagnation_pressure_ratio_across", "{v}.p_0_ratio"))
_TO_SONIC = (("pressure_to_sonic", "pressure"), ("temperature_to_sonic", "temperature"), ("density_to_sonic", "density"),
             ("velocity_to_sonic", "velocity"), ("stagnation_pressure_to_sonic", "stagnation pressure"))


def _oblique_model(strong):
    return Model(
        "Oblique shock", "The shock a wedge or a ramp makes in a supersonic flow, which turns the flow.",
        "wedge ramp theta beta Mach deflection weak strong detached", 2, ("Mach_number_ahead", "deflection", "shock_angle"),
        (("Mach_number_ahead", "2"), ("deflection", "10")),
        ("shock_angle", "deflection", "Mach_number_behind", "normal_Mach_number_ahead", "pressure_ratio", "temperature_ratio",
         "density_ratio", "stagnation_pressure_ratio_across", "largest_deflection"),
        _oblique(strong), "ObliqueShock", "", "shock",
        (("Mach_number_ahead", "Ma"), ("deflection", "theta"), ("shock_angle", "beta")), ", strong=True" if strong else "",
        (("shock_angle", "{v}.beta"), ("deflection", "{v}.theta"), ("normal_Mach_number_ahead", "{v}.Ma_n1"),
         ("largest_deflection", "{v}.theta_max"), *_SHOCK_READS),
        ("oblique_shock_angle", "oblique_shock_deflection", "oblique_shock_maximum_deflection", "oblique_shock_mach_behind",
         "normal_shock"), "strong shock" if strong else "weak shock")


MODELS = {
    "isentropic": Model(
        "Isentropic flow", "A gas flow's stagnation values, and the area it passes through, over its own: what it reaches "
        "when brought to rest, or sped up, without losses.",
        "stagnation total nozzle area Mach gas tables", 1,
        ("Mach_number", "stagnation_pressure_ratio", "stagnation_temperature_ratio", "area_ratio_subsonic",
         "area_ratio_supersonic", "Mach_angle", "Prandtl_Meyer_angle"),
        (("Mach_number", "2"),),
        ("stagnation_pressure_ratio", "Mach_number", "stagnation_temperature_ratio", "stagnation_density_ratio", "area_ratio",
         "Mach_angle", "Prandtl_Meyer_angle"),
        _isentropic, "Flow", "takes a temperature and a pressure too, for values and not only ratios, and shows its steps "
        "in a `%%kilojoule` cell.", "state", (("Mach_number", "Ma"),), "",
        (("Mach_number", "{v}.Ma"), ("stagnation_temperature_ratio", "{v}.T_ratio"), ("stagnation_pressure_ratio", "{v}.p_ratio"),
         ("stagnation_density_ratio", "{v}.rho_ratio"), ("area_ratio", "{v}.A_ratio"), ("Mach_angle", "{v}.mach_angle"),
         ("Prandtl_Meyer_angle", _formula("prandtl_meyer_angle", Ma="{v}.Ma"))),
        ("isentropic_flow_ratio", "area_mach_ratio", "mach_angle", "prandtl_meyer_angle")),
    "normal_shock": Model(
        "Normal shock", "What is behind a shock at right angles to a supersonic flow, over what is ahead of it.",
        "shock wave Rankine Hugoniot pitot gas tables", 1,
        ("Mach_number_ahead", "Mach_number_behind", "pressure_ratio", "stagnation_pressure_ratio_across"),
        (("Mach_number_ahead", "2"),),
        ("pressure_ratio", "Mach_number_ahead", "Mach_number_behind", "temperature_ratio", "density_ratio",
         "stagnation_pressure_ratio_across", "pitot_pressure_ratio"),
        _normal, "NormalShock", "", "shock", (("Mach_number_ahead", "Ma"),), "",
        (("Mach_number_ahead", "{v}.Ma_1"), ("pitot_pressure_ratio", "{v}.pitot_ratio"), *_SHOCK_READS),
        ("normal_shock", "rayleigh_pitot")),
    "oblique_weak": _oblique_model(False),
    "oblique_strong": _oblique_model(True),
    "expansion": Model(
        "Expansion fan", "A supersonic flow turning away from itself around a corner, through a Prandtl-Meyer fan.",
        "Prandtl Meyer corner turn fan", 2, ("Mach_number_ahead", "turn", "Mach_number_behind", "pressure_ratio"),
        (("Mach_number_ahead", "2"), ("turn", "15")),
        ("Mach_number_behind", "turn", "pressure_ratio", "temperature_ratio", "density_ratio", "Prandtl_Meyer_angle_ahead",
         "Prandtl_Meyer_angle_behind", "Mach_angle_ahead", "Mach_angle_behind"),
        _expansion, "Expansion", "", "fan",
        (("Mach_number_ahead", "Ma"), ("turn", "theta"), ("Mach_number_behind", "Ma_2"), ("pressure_ratio", "p_ratio")), "",
        (("Mach_number_behind", "{v}.Ma_2"), ("turn", "{v}.theta"), ("pressure_ratio", "{v}.p_ratio"),
         ("temperature_ratio", "{v}.T_ratio"), ("density_ratio", "{v}.rho_ratio"), ("Prandtl_Meyer_angle_ahead", "{v}.nu_1"),
         ("Prandtl_Meyer_angle_behind", "{v}.nu_2"), ("Mach_angle_ahead", "{v}.mu_1"), ("Mach_angle_behind", "{v}.mu_2")),
        ("prandtl_meyer_angle", "isentropic_flow_ratio", "mach_angle")),
    "cone": Model(
        "Shock on a cone", "The shock on a cone that points into a supersonic flow, and the Mach number and pressure on "
        "its surface.",
        "Taylor Maccoll conical nose spike", 2, ("Mach_number_ahead", "cone_half_angle"),
        (("Mach_number_ahead", "2"), ("cone_half_angle", "10")),
        ("shock_angle", "surface_Mach_number", "surface_pressure_ratio", "Mach_number_behind",
         "stagnation_pressure_ratio_across", "largest_cone_half_angle"),
        _cone, "Cone", "takes the flow's pressure too, for the pressure on the cone, and shows what it solved in a "
        "`%%kilojoule` cell.", "cone", (("Mach_number_ahead", "Ma"), ("cone_half_angle", "theta_c")), "",
        (("shock_angle", "{v}.beta"), ("surface_Mach_number", "{v}.Ma_surface"), ("surface_pressure_ratio", "{v}.p_surface_ratio"),
         ("Mach_number_behind", "{v}.Ma_2"), ("stagnation_pressure_ratio_across", "{v}.p_0_ratio"),
         ("largest_cone_half_angle", "{v}.theta_max")),
        ("cone_shock_angle", "cone_surface_mach")),
    "fanno": Model(
        "Fanno flow", "A gas in a duct of constant area with friction and no heat transfer: each value over its value "
        "where the flow is sonic, and the friction length to there.",
        "friction duct pipe adiabatic choking gas tables", 1,
        ("Mach_number", "friction_length_subsonic", "friction_length_supersonic"), (("Mach_number", "0.5"),),
        ("pressure_to_sonic", "Mach_number", "friction_length", "temperature_to_sonic", "density_to_sonic", "velocity_to_sonic",
         "stagnation_pressure_to_sonic"),
        _fanno,
        reads=(("friction_length", _formula("fanno_length", Ma="Ma")),
               *((name, _formula("fanno_flow_ratio", property, Ma="Ma")) for name, property in _TO_SONIC)),
        formulas=("fanno_length", "fanno_flow_ratio")),
    "rayleigh": Model(
        "Rayleigh flow", "A gas heated or cooled in a duct of constant area without friction: each value over its value "
        "where the flow is sonic.",
        "heat addition duct combustor thermal choking gas tables", 1,
        ("Mach_number", "stagnation_temperature_to_sonic_subsonic", "stagnation_temperature_to_sonic_supersonic"),
        (("Mach_number", "0.5"),),
        ("stagnation_temperature_to_sonic", "Mach_number", "pressure_to_sonic", "temperature_to_sonic", "density_to_sonic",
         "velocity_to_sonic", "stagnation_pressure_to_sonic"),
        _rayleigh,
        reads=(("stagnation_temperature_to_sonic", _formula("rayleigh_stagnation_temperature", Ma="Ma")),
               *((name, _formula("rayleigh_flow_ratio", property, Ma="Ma")) for name, property in _TO_SONIC)),
        formulas=("rayleigh_stagnation_temperature", "rayleigh_flow_ratio")),
}

#: the entries of the list: its ID -> its models, the first being the one it starts with
ENTRIES = {
    "flow:isentropic": ("isentropic",), "flow:normal_shock": ("normal_shock",),
    "flow:oblique_shock": ("oblique_weak", "oblique_strong"), "flow:expansion": ("expansion",), "flow:cone": ("cone",),
    "flow:fanno": ("fanno",), "flow:rayleigh": ("rayleigh",),
}


def entries() -> list[tuple[str, str, str, tuple, str]]:
    """``(id, name, detail, models, more words to find it by)`` of each"""
    made = []
    for id, models in ENTRIES.items():
        model = MODELS[models[0]]
        detail = f"kj.compressible.{model.tool}" if model.tool else "kj.formulas." + model.formulas[-1]
        made.append((id, model.name, detail, models, f"{model.search} compressible gas dynamics"))
    return made


def model_name(model: str) -> str:
    """What a model is called where an entry has several"""
    return MODELS[model].label or MODELS[model].name.lower()


# -------------------------------------------------------------------- the form


def form(model: str) -> dict[str, Any]:
    """What the page's form needs, as :func:`kilojoule._property_finder.form`
    gives it for a substance: the values to choose from, the ones it starts
    with (each with a value), what it finds, and the ratio of specific
    heats, always there"""
    spec = MODELS[model]

    def row(name):
        return {"name": name, "words": QUANTITIES[name][0], "units": QUANTITIES[name][2]}

    return {"count": spec.count, "fixed": [{**row(GAMMA), "value": "1.4"}], "given": [row(name) for name in spec.given],
            "start": [name for name, _ in spec.start], "values": dict(spec.start),
            "finds": [{"name": name, "words": QUANTITIES[name][0]} for name in spec.finds]}


def _known(model, given):
    """The form's rows as numbers: the ratio of specific heats, and the
    values by name, angles in radians"""
    from .units import Quantity

    spec, known, g = MODELS[model], {}, 1.4
    for row in given:
        name, text, units = row.get("name"), str(row.get("value", "")).strip(), (row.get("units") or "").strip()
        if name not in (GAMMA, *spec.given) or not text:
            continue
        what = QUANTITIES[name][0]
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"The {what}: {text!r} isn't a number.") from None
        typed = QUANTITIES[name][2]
        if typed:
            try:
                number = float(Quantity(number, units or typed).to("rad").magnitude)
            except Exception:
                raise ValueError(f"The {what}: {units!r} aren't units of an angle, such as deg.") from None
        elif units and units not in ("dimensionless", "1"):
            raise ValueError(f"The {what} has no units.")
        if name == GAMMA:
            g = number
        else:
            known[name] = number
    if not g > 1:
        raise ValueError("The ratio of specific heats is above 1: 1.4 for air, 1.667 for a monatomic gas.")
    return known, g


def state(model: str, given: Collection[dict[str, str]], text: Callable) -> dict[str, Any]:
    """What the calculator finds from the form's rows, as
    :func:`kilojoule._property_finder.state` gives a substance's: ``rows``,
    the values given first, ``source``, and ``message`` where there are
    none

    :param text: writes a value as the page shows one
    """
    spec = MODELS[model]
    try:
        known, g = _known(model, given)
        if len(known) < spec.count:
            need = "a value" if spec.count == 1 else f"{spec.count} values"
            return {"rows": [], "source": "", "message": f"Give {need}, besides the ratio of specific heats, to find the others."}
        found = spec.solve(known, g)
    except ValueError as error:
        message = str(error)
        return {"rows": [], "source": "", "message": message[0].upper() + message[1:] + ("" if message.endswith(".") else ".")}
    typed = [name for name in known if name in spec.given]
    rows = [{"name": GAMMA, "words": QUANTITIES[GAMMA][0], "symbol": QUANTITIES[GAMMA][1], "text": text(g), "given": True}]
    for name in dict.fromkeys([*typed, *spec.finds]):
        value = found.get(_plain(name))
        if value is None:
            continue
        rows.append({"name": name, "words": QUANTITIES[name][0], "symbol": QUANTITIES[name][1], "text": text(value),
                     "given": name in typed})
    return {"rows": rows, "source": _source(spec), "message": ""}


def _plain(name):
    """A value's name without the branch a given one carries"""
    return name.removesuffix("_subsonic").removesuffix("_supersonic")


def _source(spec):
    names = ", ".join(f"`{name}`" for name in spec.formulas)
    return f"- An ideal gas with constant specific heats. The library's formulas behind it: {names}."


def about(model: str, kj: str = "kj") -> tuple[str, str]:
    """A calculator's heading and what follows its form, as Markdown"""
    spec = MODELS[model]
    head = f"## {spec.name}\n\n{ONE} · ideal gas, constant specific heats\n\n{spec.words}"
    lines = "\n".join(_lines(model, dict(spec.start), "1.4", None, kj, spec.solve(*_known(model, _rows(spec)))))
    guide = (f"`{kj}.compressible.{spec.tool}` {spec.more or _MORE}" if spec.tool else
             f"`{kj}.compressible.{'Fanno' if model == 'fanno' else 'Rayleigh'}` solves a whole duct, from its length "
             "and friction or from the heat added.")
    tail = [f"Give the ratio of specific heats and {'one' if spec.count == 1 else 'two'} of the values listed, and "
            "it finds the rest.", f"### In a notebook\n\n```python\n{lines}\n```\n\n{guide}",
            "### Sources\n\n" + _source(spec)]
    return head, "\n\n".join(tail)


def _rows(spec):
    return [{"name": name, "value": value, "units": QUANTITIES[name][2]} for name, value in spec.start]


# -------------------------------------------------------------------- the code


def _typed(name, text):
    """A value as a notebook writes it: a number, or an angle with its units"""
    units = QUANTITIES[name][2]
    return f'Quantity({text}, "{units}")' if units else text


def _lines(model, values, gamma, find, kj, found):
    """The lines that find a calculator's values in a notebook

    :param values: the values typed, name -> text
    :param find: the one value to read, or ``None`` for all of them
    :param found: what the calculator found, for a value the tool doesn't take
    """
    spec = MODELS[model]
    lines = [f"gamma = {gamma}"]
    if spec.tool:
        takes, arguments = dict(spec.takes), []
        for name, text in values.items():
            variable = QUANTITIES[name][3]
            lines.append(f"{variable} = {_typed(name, text)}")
            if name in takes:
                arguments.append(f"{takes[name]}={variable}")
        if not all(name in takes for name in values):
            # found from another of its values: the tool takes the Mach number
            first, argument = spec.takes[0]
            number = found[first]
            variable, value = QUANTITIES[first][3], _typed(first, f"{float(getattr(number, 'magnitude', number)):.6g}")
            lines.append(f"{variable} = {value}   # found from the {' and the '.join(QUANTITIES[n][0] for n in values)}")
            arguments = [f"{argument}={variable}"]
        lines.append(f"{spec.variable} = {kj}.compressible.{spec.tool}(gamma, {', '.join(arguments)}{spec.extra})")
    else:
        name, text = next(iter(values.items()))
        if name == "Mach_number":
            lines.append(f"Ma = {text}")
        else:
            lines.append(f"Ma = {float(found['Mach_number']):.6g}   # found from the {QUANTITIES[name][0]}")
    for name, read in spec.reads:
        if (find is None or name == find) and name not in values and (name in found or find is not None):
            lines.append(f"{QUANTITIES[name][3]} = {read.format(v=spec.variable, kj=kj)}")
    return lines


def code(model: str, kj: str, what: str, given: Collection[dict[str, str]], find: str | None, magic: bool,
         escape: Callable) -> str:
    """The code to insert, as a VS Code snippet: the lines that find every
    value (``what="load"``), or the one value `find`

    :param escape: writes text for a snippet
    :raises ValueError: if the values typed don't make a state of it
    """
    spec = MODELS[model]
    rows = [row for row in given if str(row.get("value", "")).strip()]
    if not any(row.get("name") in spec.given for row in rows):
        rows = [*[row for row in rows if row.get("name") == GAMMA], *_rows(spec)]     # nothing typed yet: its example
    known, _ = _known(model, rows)
    if len(known) < spec.count:
        raise ValueError(f"Give {'a value' if spec.count == 1 else f'{spec.count} values'} to write the code with.")
    gamma = next((str(row["value"]).strip() for row in rows if row.get("name") == GAMMA), "1.4")
    found = spec.solve(*_known(model, rows))
    values = {row["name"]: str(row["value"]).strip() for row in rows if row.get("name") in spec.given}
    if what != "load":
        find = find if find in dict(spec.reads) else next(name for name, _ in spec.reads if name not in values)
        if find in values:
            raise ValueError(f"The {QUANTITIES[find][0]} is one of the values given: choose another to find.")
    lines = _lines(model, values, gamma, None if what == "load" else find, kj, found)
    return (f"{_magic.CELL}\n" if magic and what != "load" else "") + escape("\n".join(lines)) + "$0"
