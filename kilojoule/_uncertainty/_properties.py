"""
    _properties
    ~~~~~~~~~~~
    The uncertainty of a property value: what its
    source reports, or kiloJoule's estimate, with a note saying so, where
    the source reports none.

    :func:`of_lookup` gives each value a property object returns two
    kinds of uncertainty:

    - its **inputs'**: the lookup is evaluated again with each input that
      has an uncertainty raised and lowered by it (sequential
      perturbation), since no library that supplies properties carries
      one through;
    - its **source's**: how well the equation of state, correlation or
      table is known at that state.

    A source's uncertainty is one :class:`~._core.Cause` for each kind of
    property of each substance (the density of water, the viscosity of
    R-134a), shared by every value of it. Two enthalpies of water are off
    the same way, so their difference is uncertain by the part of itself
    that the equation's heat capacity is, not by the two enthalpies'
    uncertainties added. Enthalpy, internal energy and entropy have an
    arbitrary zero: theirs is taken as the heat capacity's, of the value
    measured from that zero.

    Three things are particular to a saturated state. A quality typed as 0
    or 1 names saturated liquid or saturated vapor, and isn't a
    measurement, so it's exact (:func:`naming_a_state`), as a relative
    humidity of 0 or 1 is. A temperature
    and a pressure within their uncertainty of saturation could be either
    side of it, where the properties jump: what's found is how far the
    value may be off in the phase it's in (:func:`_in_one_phase`), with a
    warning that the two don't fix the state. And where liquid and vapor
    are both present, the one of temperature and pressure that a lookup is
    given fixes the other along the fluid's vapor-pressure curve, whatever
    the second input is (a quality, or an enthalpy as in
    ``T(p=p_2, h=h_1)``): a pressure found from a temperature has that
    curve's uncertainty, and so has every value found from a pressure.

    A value found backwards, from a property the equation calculates
    (``T(p=p_2, s=s_1)``, ``h(p=p_2, s=s_1)``), has the uncertainty of
    that property too: the lookup is evaluated with it shifted by its
    uncertainty.

    What the sources report is in ``data/reported.json``, one entry for
    each reference: where it was read (the paper, its abstract, or
    another publication that quotes it), and each figure with the
    property, the phase and the range of temperature and pressure it's
    stated for. :data:`ESTIMATES` are kiloJoule's own figures, used where
    there is none.
"""

from __future__ import annotations

import json
import logging
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, TYPE_CHECKING

import numpy as np
from collections.abc import Callable

from .. import _uncertainty as _package
from . import _core, _digits
from ._core import Cause, Spread

if TYPE_CHECKING:
    from ..units import Quantity

logger = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent / "data" / "reported.json"

#: what the data calls the units of a figure for a property that has none
_NO_UNIT = ("emissivity units", "absorptance units")


class Stated(NamedTuple):
    """An uncertainty of one kind of property at one state"""

    size: float  #: a fraction of the value, or in `unit` if `absolute`
    basis: str  #: where it comes from, for a budget and the list of sources
    estimated: bool = False  #: whether it's kiloJoule's estimate, not the source's
    absolute: bool = False
    unit: str = ""  #: of an `absolute` one; none is the property's own, as for an emissivity


#: full property name -> the kinds of property it's uncertain in:
#: (the cause's name, the sign it changes with, the kind looked up)
RULES = {
    "density": (("density", 1, "density"),),
    "molar_density": (("density", 1, "density"),),
    "specific_volume": (("density", -1, "density"),),
    "molar_volume": (("density", -1, "density"),),
    "humid_air_specific_volume": (("density", -1, "density"),),
    "compressibility_factor": (("density", -1, "density"),),
    "isobaric_specific_heat": (("heat capacity", 1, "heat_capacity"),),
    "isochoric_specific_heat": (("heat capacity", 1, "heat_capacity"),),
    "heat_capacity_ratio": (("heat capacity ratio", 1, "heat_capacity"),),
    "speed_of_sound": (("speed of sound", 1, "speed_of_sound"),),
    "isobaric_expansion_coefficient": (("expansion coefficient", 1, "expansion"),),
    "dynamic_viscosity": (("viscosity", 1, "viscosity"),),
    "kinematic_viscosity": (("viscosity", 1, "viscosity"), ("density", -1, "density")),
    "thermal_conductivity": (("thermal conductivity", 1, "conductivity"),),
    "electrical_conductivity": (("electrical conductivity", 1, "electrical_conductivity"),),
    "thermal_diffusivity": (("thermal conductivity", 1, "conductivity"), ("density", -1, "density"),
                            ("heat capacity", -1, "heat_capacity")),
    "prandtl_number": (("heat capacity", 1, "heat_capacity"), ("viscosity", 1, "viscosity"),
                       ("thermal conductivity", -1, "conductivity")),
    "surface_tension": (("surface tension", 1, "surface_tension"),),
    "mass_diffusivity": (("diffusion coefficient", 1, "diffusivity"),),
    "total_hemispherical_emissivity": (("emissivity", 1, "emissivity"),),
    "total_normal_emissivity": (("emissivity", 1, "emissivity"),),
    "solar_absorptivity": (("solar absorptivity", 1, "solar_absorptivity"),),
    "humidity_ratio": (("humidity", 1, "humidity"),),
    "relative_humidity": (("humidity", 1, "humidity"),),
    "water_mole_fraction": (("humidity", 1, "humidity"),),
    "wet_bulb_temperature": (("humidity", 1, "humid_temperature"),),
    "dew_point_temperature": (("humidity", 1, "humid_temperature"),),
}
for _name in ("specific_internal_energy", "specific_enthalpy", "specific_entropy", "specific_gibbs_energy",
              "molar_internal_energy", "molar_enthalpy", "molar_entropy", "molar_gibbs_energy",
              "molar_isobaric_heat_capacity", "molar_isochoric_heat_capacity", "humid_air_specific_enthalpy",
              "humid_air_specific_entropy", "humid_air_isobaric_specific_heat",
              "humid_air_isochoric_specific_heat"):
    RULES[_name] = (("heat capacity", 1, "heat_capacity"),)
del _name

#: properties that are a heat capacity integrated from a zero: every value of one, of one substance, is
#: taken to be off by the same fraction (the middle of the figures stated for its heat capacity), so
#: that a difference of two is off by that fraction of itself, wherever the zero is
INTEGRALS = frozenset({
    "specific_internal_energy", "specific_enthalpy", "specific_entropy", "specific_gibbs_energy",
    "molar_internal_energy", "molar_enthalpy", "molar_entropy", "molar_gibbs_energy",
    "humid_air_specific_enthalpy", "humid_air_specific_entropy"})

#: the property a lookup's input is
_INPUT_NAMES = {"h": "specific_enthalpy", "u": "specific_internal_energy", "s": "specific_entropy",
                "h_molar": "molar_enthalpy", "u_molar": "molar_internal_energy", "s_molar": "molar_entropy"}

#: a property whose zero a convention moves -> the kind of offset a real fluid adds to CoolProp's
_ZERO_KINDS = {"specific_enthalpy": "h", "specific_internal_energy": "h", "specific_entropy": "s",
               "molar_enthalpy": "h_molar", "molar_internal_energy": "h_molar", "molar_entropy": "s_molar"}

#: a lookup's input that the equation calculates -> (the cause's name, its sign, the kind looked up):
#: a value found from it has its uncertainty too
INPUTS = {
    "h": ("heat capacity", 1, "heat_capacity"), "u": ("heat capacity", 1, "heat_capacity"),
    "s": ("heat capacity", 1, "heat_capacity"), "h_molar": ("heat capacity", 1, "heat_capacity"),
    "u_molar": ("heat capacity", 1, "heat_capacity"), "s_molar": ("heat capacity", 1, "heat_capacity"),
    "v": ("density", -1, "density"), "d": ("density", 1, "density"), "rho": ("density", 1, "density"),
    "v_molar": ("density", -1, "density"), "d_molar": ("density", 1, "density"),
    "rho_molar": ("density", 1, "density"),
}

#: kiloJoule's estimate, in percent, for a kind of property whose source states no uncertainty:
#: model -> kind -> percent (``"K"``: kelvin). They're typical of the sources of each kind that do
#: state one, rounded up
ESTIMATES = {
    "equation of state": {
        "density": 0.5, "heat_capacity": 2.0, "speed_of_sound": 1.0, "vapor_pressure": 0.5,
        "viscosity": 5.0, "conductivity": 5.0, "surface_tension": 3.0, "expansion": 3.0,
    },
    "ideal gas": {"heat_capacity": 1.0, "expansion": 0.0, "density": 0.0, "speed_of_sound": 0.5},
    "humid air": {
        "density": 0.2, "heat_capacity": 1.0, "viscosity": 3.0, "conductivity": 5.0, "humidity": 0.5,
        "humid_temperature": ("K", 0.1),
    },
    "liquid": {"density": 0.5, "heat_capacity": 3.0, "viscosity": 5.0, "conductivity": 5.0, "expansion": 5.0},
    "solid": {
        "density": 1.0, "heat_capacity": 5.0, "conductivity": 10.0, "emissivity": ("absolute", 0.05),
        "solar_absorptivity": ("absolute", 0.05), "electrical_conductivity": 5.0,
    },
    "diffusion": {"diffusivity": 10.0},
}

#: NASA's dilute-gas transport fits, which state no uncertainty: how far they are from CoolProp's
#: reference models at 1 atm, in percent (kilojoule._backends._gas_transport.ACCURACY)
_NASA_TRANSPORT = {True: {"viscosity": 1.0, "conductivity": 3.0}, False: {"viscosity": 7.0, "conductivity": 23.0}}
_SIMPLE_GASES = frozenset({"n2", "o2", "ar", "he", "h2", "ch4", "xe", "co2", "nitrogen", "oxygen", "argon",
                           "helium", "hydrogen", "methane", "xenon", "carbondioxide", "air"})

_KIND_WORDS = {
    "density": "density", "heat_capacity": "heat capacity", "speed_of_sound": "speed of sound",
    "vapor_pressure": "vapor pressure", "viscosity": "viscosity", "conductivity": "thermal conductivity",
    "surface_tension": "surface tension", "emissivity": "emissivity", "solar_absorptivity": "solar absorptivity",
    "diffusivity": "diffusion coefficient", "expansion": "expansion coefficient", "humidity": "humidity",
    "humid_temperature": "wet-bulb and dew-point temperature", "electrical_conductivity": "electrical conductivity",
    "saturated_liquid_density": "saturated liquid density", "saturated_vapor_density": "saturated vapor density",
}

#: a kind with no figure of its own takes another's
_FALLBACK = {"saturated_liquid_density": "density", "saturated_vapor_density": "density",
             "heat_capacity_cv": "heat_capacity"}

#: the names a property object's correlations go by -> kind
_CORRELATION_KEYS = {"density": ("rho",), "heat_capacity": ("c_p", "cp"), "conductivity": ("k",),
                     "viscosity": ("mu",), "emissivity": ("emissivity",),
                     "solar_absorptivity": ("solar_absorptivity",), "diffusivity": ("D_AB", "D"),
                     "surface_tension": ("sigma",)}

_READ = {"paper": "", "abstract": ", from its abstract", "secondary": ", as quoted elsewhere"}


@lru_cache(maxsize=1)
def reported() -> dict:
    """What each source reports: reference key -> ``{"found", "level",
    "url", "note", "rows"}`` (``data/reported.json``)"""
    with open(DATA, encoding="utf-8") as file:
        return json.load(file)


def _normal(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _short(reference) -> str:
    return getattr(reference, "short", None) or getattr(reference, "key", "") or "its source"


# ---------------------------------------------------------------- matching rows

_MODERATE = re.compile(r"room|moderate|normal|near")
_EXTREME = re.compile(r"low|high|extreme|melting")


def _fits(row, state) -> int | None:
    """How closely `row` is stated for `state`: the number of its limits
    the state is within, or ``None`` if it's outside one"""
    score = 0
    T, p, phase = state.get("T"), state.get("p"), state.get("phase")
    for low, high, value in (("T_min", "T_max", T), ("p_min", "p_max", p)):
        if low in row or high in row:
            if value is None:
                return None
            if value < row.get(low, -np.inf) * (1 - 1e-9) or value > row.get(high, np.inf) * (1 + 1e-9):
                return None
            score += 1
    wanted = row.get("phase")
    if wanted:
        if phase is None or wanted == "critical":
            return None
        # a figure for the phase the state is in says more than one for a range of T and p that
        # takes in every phase, and one for the dilute gas more than one for all of the vapor
        if wanted == "dilute":
            if phase != "vapor" or p is None or p > 1.0:
                return None
            score += 4
        elif wanted == phase:
            score += 3
        elif wanted != state.get("also"):
            return None
    words = row.get("range_note", "")
    if words and "T_min" not in row and "T_max" not in row and T is not None:
        # "moderate temperatures", "low and high temperatures": no numbers to compare with
        moderate = 200.0 <= T <= 500.0
        if _MODERATE.search(words) and not _EXTREME.search(words):
            if not moderate:
                return None
            score += 1
        elif _EXTREME.search(words) and not _MODERATE.search(words):
            if moderate:
                return None
            score += 1
    return score


def _from_rows(key, kind, state, names=(), reference=None) -> Stated | None:
    """What the source `key` reports for `kind` at `state`, for the
    substance or material called any of `names`"""
    entry = reported().get(key)
    if entry is None:
        return None
    wanted = {_normal(name) for name in names if name}
    rows = []
    for row in entry["rows"]:
        if row["property"] != kind:
            continue
        own = [_normal(name) for name in row.get("fluids", ())] + ([_normal(row["material"])] if "material" in row else [])
        if own and not wanted.intersection(own):
            continue
        rows.append((bool(own), row))
    if not rows:
        return None
    if any(own for own, _ in rows):  # figures for this one, not the source's general ones
        rows = [(own, row) for own, row in rows if own]
    fitting = [] if state.get("typical") else [
        (score, row["value"], row) for _, row in rows if (score := _fits(row, state)) is not None]
    outside = ""
    if fitting:
        # the closest fit; of two as close, one figure before a range of them, then the larger
        best = max(score for score, _, _ in fitting)
        row = max((item for item in fitting if item[0] == best), key=lambda item: ("from" not in item[2], item[1]))[2]
    else:
        # none is stated for this state: the middle one of those stated, the critical region's left out,
        # and of the same phase if there are any
        usual = [row for _, row in rows if row.get("phase") != "critical" and row["unit"] == "%"]
        same = [row for row in usual if state.get("phase") and row.get("phase") in (
            state["phase"], "dilute" if state["phase"] == "vapor" and (state.get("p") or 0) <= 1.0 else state["phase"])]
        usual = sorted(same or usual or [row for _, row in rows], key=lambda row: row["value"])
        row = usual[(len(usual) - 1) // 2]
        outside = (", the middle of the figures it states" if state.get("typical") or len(usual) > 1 and not same
                   else ", outside the range it's stated for" if any(k in row for k in ("T_min", "T_max", "p_min", "p_max"))
                   else "")
    who = _short(reference) if reference is not None else key
    words = _KIND_WORDS.get(kind, kind.replace("_", " "))
    read = _READ.get(entry["found"], "")
    if row["unit"] == "%":
        return Stated(row["value"] / 100.0, f"{row['value']:g} % for {words}, {who}{read}{outside}")
    return Stated(row["value"], f"{row['value']:g} {row['unit']} for {words}, {who}{read}{outside}", absolute=True,
                  unit="" if row["unit"] in _NO_UNIT else row["unit"])


def _estimate(model, kind, reference=None) -> Stated | None:
    figure = ESTIMATES.get(model, {}).get(kind)
    if figure is None:
        figure = ESTIMATES["equation of state"].get(kind) if model != "equation of state" else None
    if figure is None or figure == 0.0:
        return None
    who = f"{_short(reference)} states" if reference is not None else "its source states"
    words = _KIND_WORDS.get(kind, kind.replace("_", " "))
    if isinstance(figure, tuple):
        unit, size = figure
        shown = f"{size:g} K" if unit == "K" else f"{size:g}"
        return Stated(size, f"kiloJoule's estimate, {shown} for {words}: {who} none", True, True,
                      "K" if unit == "K" else "")
    return Stated(figure / 100.0, f"kiloJoule's estimate, {figure:g} % for {words}: {who} none", True)


# ------------------------------------------------- a correlation's own text

_NUMBER = r"\d+(?:\.\d+)?"
_CLAUSE = re.compile(
    rf"(?:±\s*)?(?P<a>{_NUMBER})"
    rf"(?:\s*%?\s*(?:to|–|-)\s*(?P<b>{_NUMBER})\s*(?=%))?"  # 3 to 5 %, 3 % to 5 %: a range, when a % follows
    r"\s*(?P<percent>%)?(?P<unit>\s*kg/m\^3)?"
    rf"(?:\s*(?:(?P<at>at)|(?P<upto>to)|from\s*(?P<low>{_NUMBER})\s*K\s*to)\s*(?P<T>{_NUMBER})\s*K)?")


@lru_cache(maxsize=4096)
def _clauses(text):
    """The figures in a correlation's uncertainty as text: ``[(size,
    percent, how, T_low, T)]``, `how` one of ``"at"``, ``"to"``,
    ``"from"`` or ``""``"""
    found = []
    for part in re.split(r",| and ", text):
        match = _CLAUSE.search(part)
        if not match:
            continue
        size = max(float(match["a"]), float(match["b"] or 0))
        how = "at" if match["at"] else "to" if match["upto"] else "from" if match["low"] else ""
        found.append((size, bool(match["percent"]), how, float(match["low"] or 0), float(match["T"] or 0)))
    return tuple(found)


def _from_text(text, T, reference, kind) -> Stated | None:
    """The uncertainty a correlation states as text, at temperature `T`"""
    clauses = _clauses(text)
    if not clauses:
        return None
    percent = clauses[0][1]
    size = None
    if T is not None:
        points = [(c[4], c[0]) for c in clauses if c[2] == "at"]
        if len(points) > 1:
            size = float(np.interp(T, [t for t, _ in points], [u for _, u in points]))
        else:
            for u, _, how, low, high in clauses:
                if (how == "from" and low <= T <= high) or (how == "to" and T <= high):
                    size = u
                    break
    if size is None:
        size = max(c[0] for c in clauses)
    words = _KIND_WORDS.get(kind, kind)
    basis = f"{text.strip()} for {words}, {_short(reference)}"
    if "one standard deviation" in text:
        size, basis = 2 * size, f"twice {basis}"
    return Stated(size / 100.0 if percent else size, basis, absolute=not percent,
                  unit="kg/m^3" if not percent and "kg/m^3" in text else "")


# ------------------------------------------------------------------ the models


def _temperature(args, kwargs):
    """The temperature a lookup is at, in K, or ``None``"""
    for key in ("T", "temperature"):
        if key in kwargs:
            return _kelvin(kwargs[key])
    for value in args:
        if _core.is_quantity(value) and value.check("[temperature]"):
            return _kelvin(value)
    return None


def _kelvin(value):
    try:
        found = value.to("K")._magnitude if _core.is_quantity(value) else value
        return float(found) if np.ndim(found) == 0 else float(np.mean(found))
    except Exception:
        return None


#: CoolProp's phase -> (the phase a figure is stated for, another it may be stated for). Above its
#: critical temperature and below its critical pressure a fluid is a gas, as air and nitrogen are at
#: room conditions: CoolProp calls that supercritical_gas, and a source states its figure for the gas
_PHASES = {"gas": ("vapor", None), "liquid": ("liquid", None), "supercritical": ("supercritical", None),
           "supercritical_gas": ("vapor", "supercritical"), "supercritical_liquid": ("liquid", "supercritical"),
           "twophase": (None, None), "critical_point": (None, None)}

_states = {}


def _fluid_state(obj, kwargs) -> dict:
    """The state a real fluid's lookup is at: T in K, p in MPa and the
    phase, each ``None`` where it can't be found, and the quality of one
    found to be liquid and vapor together"""
    try:
        key = (id(obj), obj._coolprop, tuple(sorted((k, float(v._magnitude), str(v._units)) for k, v in kwargs.items())))
    except Exception:
        key = None
    if key is not None and key in _states:
        return _states[key]
    state = {"T": None, "p": None, "phase": None, "also": None}
    try:
        T = kwargs["T"] if "T" in kwargs else obj._lookup("T", **kwargs)
        state["T"] = _kelvin(T)
        p = kwargs["p"] if "p" in kwargs else obj._lookup("p", **kwargs)
        p = p.to("MPa")._magnitude
        state["p"] = float(p) if np.ndim(p) == 0 else float(np.mean(p))
        if "x" in kwargs:
            x = kwargs["x"]
            x = float(np.mean(getattr(x, "_magnitude", x)))
            state["phase"] = "liquid" if x <= 0 else "vapor" if x >= 1 else None
        else:
            phase = obj._lookup("phase", **kwargs)
            phase = phase if isinstance(phase, str) else str(np.ravel(getattr(phase, "_magnitude", phase))[0])
            if phase == "twophase":  # a mixture of the two: the one there's more of
                x = obj._lookup("x", **kwargs)
                state["quality"] = float(np.mean(getattr(x, "_magnitude", x)))
                phase = "gas" if state["quality"] >= 0.5 else "liquid"
            state["phase"], state["also"] = _PHASES.get(phase, (None, None))
    except Exception as error:
        logger.debug("the state of a lookup couldn't be found: %s", error)
    if key is not None:
        if len(_states) > 512:
            _states.clear()
        _states[key] = state
    return state


_GROUP = {"viscosity": "VISCOSITY", "conductivity": "CONDUCTIVITY", "surface_tension": "SURFACE_TENSION"}


def _fluid_stated(obj, kind, state) -> Stated | None:
    """A real fluid's uncertainty of `kind` at `state`: what the paper
    CoolProp cites reports, or kiloJoule's estimate"""
    from ..realfluid import _cited

    fluid = obj._coolprop
    cited = _cited(fluid, _GROUP.get(kind, "EOS")) if isinstance(fluid, str) else ()
    names = (fluid, getattr(getattr(obj, "substance", None), "name", None))
    reference = None
    for reference, own in cited:
        if own:  # NASA's dilute-gas fit, where CoolProp has no transport model
            simple = bool({_normal(name) for name in names if name} & _SIMPLE_GASES)
            figure = _NASA_TRANSPORT[simple][kind]
            return Stated(figure / 100.0, f"kiloJoule's estimate, {figure:g} % for {_KIND_WORDS[kind]}: "
                          f"{_short(reference)} states none, and that is how far the fits for "
                          f"{'simple' if simple else 'polar and many-atom'} gases are from CoolProp's models", True)
        for wanted in (kind, _FALLBACK.get(kind)):
            if wanted and (found := _from_rows(reference.key, wanted, state, names, reference)) is not None:
                return found
    kind = _FALLBACK.get(kind, kind)
    return _estimate("equation of state", kind, reference)


def _correlation_stated(obj, kind, state, model) -> Stated | None:
    """The uncertainty of `kind` for a property object that has its
    correlations (a solid, a surface, a liquid, a pair of gases): the
    correlation's own, what its source reports, or kiloJoule's estimate"""
    correlations = getattr(obj, "correlations", None) or {}
    correlation = next((correlations[key] for key in _CORRELATION_KEYS.get(kind, ()) if key in correlations), None)
    if isinstance(correlation, (list, tuple)):
        correlation = correlation[0] if correlation else None
    reference = getattr(correlation, "reference", None)
    if correlation is not None and correlation.uncertainty:
        found = _from_text(correlation.uncertainty, state.get("T"), reference, kind)
        if found is not None:
            return found
    if reference is not None:
        names = (getattr(obj, "name", None), getattr(obj, "material", None),
                 getattr(getattr(obj, "substance", None), "name", None))
        found = _from_rows(reference.key, kind, state, names, reference)
        if found is not None:
            return found
    return _estimate(model, kind, reference)


def _ideal_stated(obj, kind, state) -> Stated | None:
    reference = None
    try:
        name = {"viscosity": "dynamic_viscosity", "conductivity": "thermal_conductivity"}.get(kind, "specific_enthalpy")
        reference = obj._sources_for(name)[0][0]
    except Exception:
        pass
    if kind in ("viscosity", "conductivity"):
        names = {_normal(n) for n in (getattr(getattr(obj, "substance", None), "name", None),
                                      getattr(getattr(obj, "substance", None), "formula", None),
                                      getattr(obj, "fluid", None)) if n}
        simple = bool(names & _SIMPLE_GASES)
        figure = _NASA_TRANSPORT[simple][kind]
        return Stated(figure / 100.0, f"kiloJoule's estimate, {figure:g} % for {_KIND_WORDS[kind]}: "
                      f"{_short(reference) if reference else 'its source'} states none, and that is how far the fits "
                      f"for {'simple' if simple else 'polar and many-atom'} gases are from CoolProp's models", True)
    return _estimate("ideal gas", kind, reference)


def _humid_stated(obj, kind, state) -> Stated | None:
    reference = None
    try:
        reference = obj._sources_for("specific_enthalpy")[0][0]
    except Exception:
        pass
    return _estimate("humid air", kind, reference)


def _model(obj) -> str | None:
    """Which of the models above a property object is"""
    for cls in type(obj).__mro__:
        found = _MODELS.get((cls.__module__, cls.__name__))
        if found:
            return found
    return None


_MODELS = {
    ("kilojoule.realfluid", "Properties"): "equation of state",
    ("kilojoule._backends._liquids", "LiquidProperties"): "liquid",
    ("kilojoule.idealgas", "Properties"): "ideal gas",
    ("kilojoule.humidair", "Properties"): "humid air",
    ("kilojoule.solid", "Properties"): "solid",
    ("kilojoule.solid", "Surface"): "solid",
    ("kilojoule.diffusion", "Properties"): "diffusion",
}


def stated(obj: Any, kind: str, state: dict | None = None) -> Stated | None:
    """The uncertainty of one kind of property (``"density"``,
    ``"heat_capacity"``, ``"viscosity"``, ``"conductivity"``, ...) for a
    property object at a state (``{"T": K, "p": MPa, "phase": ...}``), or
    ``None`` if it has none

    What a source gives, and an estimate, is taken to be an interval that
    holds 95 %, whether or not the source says so: most that do say 95 %,
    or twice a standard uncertainty. It's converted to the interval a ± is
    (``uncertainty.level``).
    """
    found = _as_stated(obj, kind, state or {})
    factor = _package.from_95_percent()
    if found is None or factor == 1.0:
        return found
    return found._replace(size=found.size*factor, basis=f"{found.basis}, taken as a 95 % interval")


def _as_stated(obj, kind, state) -> Stated | None:
    """The figure of :func:`stated` as its source has it"""
    model = _model(obj)
    if model == "equation of state":
        return _fluid_stated(obj, kind, state)
    if model == "ideal gas":
        return _ideal_stated(obj, kind, state)
    if model == "humid air":
        return _humid_stated(obj, kind, state)
    if model in ("liquid", "solid", "diffusion"):
        return _correlation_stated(obj, kind, state, model)
    return None


# -------------------------------------------------------------------- the hook


_zeros = {}


def _zero(obj, model, name):
    """Where the source of property `name` has its zero, as a quantity:
    CoolProp's own zero under a convention that moves it, and an ideal
    gas's enthalpy at 25 °C, which leaves the enthalpy of formation out.
    ``None`` for zero."""
    if model == "equation of state":
        kind = _ZERO_KINDS.get(name)
        shift = getattr(obj, "_shift", None) if kind else None
        return shift.get(kind) if shift else None
    if model == "ideal gas" and name in ("specific_enthalpy", "specific_internal_energy", "molar_enthalpy",
                                         "molar_internal_energy"):
        key = (id(obj), _subject(obj), name, getattr(obj, "convention", None))
        if key not in _zeros:
            from ..references import _sources
            from ..units import Quantity

            token = _sources._DEPTH.set(_sources._DEPTH.get() + 1)  # not a lookup of the notebook's
            try:
                with _core.untracked():
                    _zeros[key] = getattr(obj, name)(T=Quantity(298.15, "K"))
            except Exception:
                _zeros[key] = None
            finally:
                _sources._DEPTH.reset(token)
        return _zeros[key]
    return None


def _from_zero(value, zero):
    """`value`, a quantity, measured from `zero`, as a quantity in its
    units"""
    if zero is None:
        return value
    with _core.untracked():
        return value - zero.to(value.units)


def _subject(obj) -> str:
    try:
        return str(obj._sources_subject())
    except Exception:
        return getattr(obj, "name", None) or type(obj).__name__


def _absolute_change(found, sign, result):
    """How much `result` changes with an absolute figure, in its own
    units, or ``None`` where the figure doesn't say

    A density's figure also gives a specific volume's, which goes as one
    over it."""
    from ..units import Quantity

    ones = np.ones(np.shape(result._magnitude)) if np.ndim(result._magnitude) else 1.0
    if not found.unit:
        return sign * found.size * ones
    with _core.untracked():
        try:  # a difference, since a temperature's units can have a zero of their own
            size, none = (Quantity(size, found.unit).to(result.units)._magnitude for size in (found.size, 0.0))
            return sign * (size - none) * ones
        except Exception as error:
            if sign < 0:
                return sign * (Quantity(found.size, found.unit) * result).to("")._magnitude * result._magnitude
            logger.debug("%s isn't a figure for a value in %s: %s", found.basis, result.units, error)
            return None


def _source_spread(obj, name, call, args, kwargs, result):
    """The spread a value has from its source, or ``None``"""
    model = _model(obj)
    if model is None:
        return None
    fluid = model == "equation of state"
    if fluid or model in ("ideal gas", "humid air"):
        try:
            from ..aliases import keywords

            given = obj._update_kwargs(args, kwargs) if hasattr(obj, "_update_kwargs") else keywords(kwargs)
        except Exception:
            given = dict(kwargs)
    else:
        given = dict(kwargs)
    if fluid and isinstance(given.get("x"), (int, float)):  # x=1 is the same state as x=Quantity(1, "")
        from ..units import Quantity

        with _core.untracked():
            given = {**given, "x": Quantity(given["x"], "")}
    scalars = {k: v for k, v in given.items() if _core.is_quantity(v) and _core.is_numeric(v._magnitude)}
    found_state = []

    def state_of(name_or_key):
        """The state to look a figure up at: none for a property with one figure for the substance"""
        if name_or_key in INTEGRALS:
            return {"typical": True}
        if not found_state:  # found once, and only if a figure depends on it
            found_state.append(_fluid_state(obj, scalars) if fluid and len(scalars) == len(given)
                               else {"T": _temperature(args, given)})
        return found_state[0]

    subject = _subject(obj)
    value = result._magnitude
    shared = {}

    def add(group, change, found):
        cause = Cause(("property", subject, group), kind="property", label=f"{group} of {subject}",
                      basis=found.basis, estimated=found.estimated)
        _core._add(shared, cause, _core._plain(change))
        if found.estimated:
            note_estimate(subject, group, found.basis)

    for group, sign, kind in RULES.get(name, ()):
        if fluid and name == "pressure":
            break
        found = stated(obj, kind, state_of(name))
        if found is None:
            continue
        if name in INTEGRALS and not found.absolute:
            add(group, sign * found.size * _from_zero(result, _zero(obj, model, name))._magnitude, found)
            continue
        if found.absolute:
            change = _absolute_change(found, sign, result) if len(RULES[name]) == 1 else None
            if change is not None:
                add(group, change, found)
            continue
        add(group, sign * found.size * value, found)

    if fluid or model == "ideal gas":
        def again(key, new):
            with _core.untracked():
                other = call(**{**given, key: new})
            return (other.to(result.units)._magnitude if other._units != result._units else other._magnitude) - value

        for key, (group, sign, kind) in INPUTS.items():
            if key not in given or not _core.is_quantity(given[key]) or name in _OWN.get(key, ()):
                continue
            found = stated(obj, kind, state_of(_INPUT_NAMES.get(key)))
            if found is None or found.absolute or not found.size:
                continue
            try:  # the equation's property is off by its uncertainty: so is the state found from it
                with _core.untracked():
                    off = sign * found.size * _from_zero(given[key], _zero(obj, model, _INPUT_NAMES.get(key)))
                    new = _core.without(given[key]) - off
                add(group, again(key, new), found)
            except Exception as error:
                logger.debug("%s of %s with %s shifted failed: %s", name, subject, key, error, exc_info=True)
        if fluid and name not in ("quality", "phase"):
            # where liquid and vapor are both present, the one of T and p that's given fixes the other
            # along the vapor-pressure curve: what's found from it is off as that curve is
            fixing, fixed = ("T", "p") if name == "pressure" else ("p", "T")
            inside = fixing in given and ("x" in given or fixed not in given and _two_phase(
                obj, given, found_state[0] if found_state else None))
            found = stated(obj, "vapor_pressure", state_of("pressure")) if np.any(inside) else None
            if found is not None and not found.absolute and found.size:
                try:
                    if fixing == "T":
                        add("vapor pressure", np.where(inside, found.size * value, 0.0)[()], found)
                    elif _core.is_quantity(given["p"]):
                        with _core.untracked():
                            new = _core.without(given["p"]) * (1.0 - found.size)
                        add("vapor pressure", np.where(inside, again("p", new), 0.0)[()], found)
                except Exception as error:
                    logger.debug("%s of %s along saturation failed: %s", name, subject, error)
    return Spread(shared) if shared else None


#: a quality this close to 0 or 1 is saturated liquid or saturated vapor
_ON_THE_LINE = 1e-9


def _two_phase(obj, given, state=None):
    """Whether the state a real fluid's lookup finds is liquid and vapor
    together, with a quality between 0 and 1: one answer for each state
    of several

    `state` is that state where it's been worked out (:func:`_fluid_state`),
    which says without another lookup."""
    try:
        if state is not None and state.get("phase") is not None:
            x = state.get("quality", -1.0)
        else:
            with _core.untracked(), _core.quietly():  # asked only for an uncertainty: it reports nothing of its own
                x = obj._lookup("Q", **given)
        x = np.asarray(getattr(x, "_magnitude", x), dtype=float)
        # saturated liquid or vapor found from its own enthalpy, say, is 0 or 1 to within rounding: neither
        return ((x > _ON_THE_LINE) & (x < 1.0 - _ON_THE_LINE))[()]
    except Exception as error:
        logger.debug("the quality of a lookup's state couldn't be found: %s", error)
        return False


#: a lookup's input -> the properties that are that input, whose value has no uncertainty from it
_OWN = {
    "h": ("specific_enthalpy",), "u": ("specific_internal_energy",), "s": ("specific_entropy",),
    "v": ("specific_volume", "density"), "d": ("density", "specific_volume"), "rho": ("density", "specific_volume"),
    "h_molar": ("molar_enthalpy",), "u_molar": ("molar_internal_energy",), "s_molar": ("molar_entropy",),
    "v_molar": ("molar_volume", "molar_density"), "d_molar": ("molar_density", "molar_volume"),
    "rho_molar": ("molar_density", "molar_volume"),
}

#: the estimates used since :func:`clear_notes`: (subject, kind of property) -> the note
_NOTES = {}


def note_estimate(subject: str, group: str, basis: str) -> None:
    """Record that a value used kiloJoule's estimate of an uncertainty,
    for ``kj.Sources()`` to list"""
    _NOTES.setdefault((subject, group), basis)


def notes() -> dict:
    """The estimates used: ``(subject, kind of property)`` -> the note"""
    return dict(_NOTES)


def clear_notes() -> None:
    """Forget the estimates recorded (:func:`kilojoule.setup` does)"""
    _NOTES.clear()


# --------------------------------------------------------------- saturated states


#: the inputs whose 0 and 1 name a state (:func:`naming_a_state`), by the names lookups and tables know them by
NAMING = ("x", "rel_hum")

#: the keywords humid air's lookups take for a relative humidity
_HUMIDITY = frozenset({"rel_hum", "relative_humidity", "relhum", "RelHum", "RH", "R", "phi"})


def naming_a_state(fraction: Any) -> Any:
    """A quality or a relative humidity with no uncertainty where it's 0
    or 1 and its only uncertainty is its last digit's: written so, it names
    a state (saturated liquid or saturated vapor, dry air or saturated air)
    and isn't a measurement. One given with ``uncertainty=`` keeps it."""
    spread = _core.spread_of(fraction)
    if spread is None or any(cause.kind != "typed" for cause in spread.causes()):
        return fraction
    try:
        value = fraction.to("")._magnitude
    except Exception:  # neither: another quantity of the same symbol
        return fraction
    named = (value == 0) | (value == 1)
    if not np.any(named):
        return fraction
    if np.ndim(value) == 0:
        return _core.without(fraction)
    kept = Spread({cause: np.where(named, 0.0, change) for cause, change in spread.shared.items()},
                  tuple((cause, index, np.where(named, 0.0, change)) for cause, index, change in spread.own),
                  np.where(named, 0.0, spread.bend), spread.told)
    return _core.attach(_core.without(fraction), kept if np.any(kept.size()) else None)


def _with_states_named(args, kwargs):
    """A lookup's arguments, with a quality or a relative humidity of 0 or
    1 naming a state"""
    from ..aliases import keywords

    def names(key, value):
        return _core.spread_of(value) is not None and (
            key in _HUMIDITY or next(iter(keywords({key: value}))) in (*NAMING, "phi"))

    return (tuple(naming_a_state(a) if getattr(a, "property_symbol", None) in NAMING else a for a in args),
            {k: naming_a_state(v) if names(k, v) else v for k, v in kwargs.items()})


@lru_cache(maxsize=512)
def _saturation_pressure(fluid: str, T: float, quality: int) -> float:
    """The pressure of saturated liquid (0) or vapor (1) at `T` in K, in
    Pa; ``nan`` where there's none"""
    from ..realfluid import _CP

    try:
        return float(_CP.PropsSI("P", "T", T, "Q", quality, fluid))
    except Exception:
        return float("nan")


def _side(fluid, T, p):
    """Which side of saturation each temperature (K) and pressure (Pa) is
    on: 1 for liquid, -1 for vapor, 0 for neither, as above the critical
    temperature"""
    T, p = np.broadcast_arrays(np.asarray(T, dtype=float), np.asarray(p, dtype=float))
    bubble, dew = (np.reshape([_saturation_pressure(fluid, float(t), q) for t in T.flat], T.shape) for q in (0, 1))
    return np.where(p >= bubble, 1, np.where(p <= dew, -1, 0))


def _in_one_phase(obj, call, args, kwargs) -> tuple[Callable, str | None]:
    """`call`, a real fluid's lookup, for finding its uncertainty at a
    temperature and pressure: where raising or lowering one of them by its
    uncertainty takes the state across saturation, it gives ``nan`` there,
    so that only the change on the state's own side counts

    Returned with what to warn about, ``None`` for a state that's far
    enough from saturation, whose lookup is `call` itself."""
    fluid = obj._coolprop
    given = obj._update_kwargs(args, kwargs)
    T, p = given.get("T"), given.get("p")
    if not isinstance(fluid, str) or not (_core.is_quantity(T) and _core.is_quantity(p)):
        return call, None

    def side(T, p):
        return _side(fluid, T.to("K")._magnitude, p.to("Pa")._magnitude)

    here = side(T, p)
    crossing = np.zeros(np.shape(here), dtype=bool)
    for value, other, order in ((T, p, 1), (p, T, -1)):
        spread = _core.spread_of(value)
        for sign in (1.0, -1.0) if spread is not None else ():
            there = side(*(_core.shifted(value, sign*spread.size()), other)[::order])
            crossing = crossing | ((here != 0) & (there == -here))
    if not np.any(crossing):
        return call, None

    def kept(*args, **kwargs):
        value = call(*args, **kwargs)
        given = obj._update_kwargs(args, kwargs)
        crossed = side(given["T"], given["p"]) == -here
        if not np.any(crossed & (here != 0)):
            return value
        return value.__class__(np.where(crossed & (here != 0), np.nan, value._magnitude)[()], value._units)

    return kept, _near_saturation(obj, T, p, here, crossing)


def _near_saturation(obj, T, p, here, crossing) -> str:
    """Says that a temperature and a pressure don't fix the state, for the
    first state they don't"""
    first = np.unravel_index(int(np.argmax(crossing)), np.shape(crossing))
    at = " and ".join(f"{_digits.as_text(np.broadcast_to(v._magnitude, np.shape(crossing))[first], 6)} {v.units:~P}"
                       for v in (T, p))
    phase, other = ("liquid", "vapor") if here[first] > 0 else ("vapor", "liquid")
    return (
        f"{_subject(obj)} at {at} is within the uncertainty of those values "
        f"of being saturated, so it could be {phase} or {other}: near saturation a temperature and a pressure depend "
        f"on each other and don't fix the state. The uncertainty of its properties is that of {phase}. For a "
        "saturated state, give one of the two and the quality: 0 for saturated liquid, 1 for saturated vapor.")


#: kiloJoule's folder: a warning points at the notebook's line, not at one in it
_KILOJOULE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def of_lookup(obj: Any, name: str, call: Callable, args: tuple, kwargs: dict,
              result: Quantity | str | dict[str, float]) -> Quantity | str | dict[str, float]:
    """`result`, the value of property `name` that ``call(*args,
    **kwargs)`` gave, with its uncertainty: its inputs', by sequential
    perturbation, and its source's"""
    if not _core.is_quantity(result) or not _core.is_numeric(result._magnitude):
        return result
    spread = None
    try:
        args, kwargs = _with_states_named(args, kwargs)
    except Exception as error:  # an uncertainty never stops a calculation
        logger.debug("a lookup's quality couldn't be read: %s", error, exc_info=True)
    if _core.tracked_in(*args, *kwargs.values()):
        perturb, message = call, None
        if _model(obj) == "equation of state":
            try:
                perturb, message = _in_one_phase(obj, call, args, kwargs)
            except Exception as error:
                logger.debug("which side of saturation a lookup is on couldn't be found: %s", error, exc_info=True)
        if message is not None:
            warnings.warn(message, _core.UncertaintyWarning, skip_file_prefixes=(_KILOJOULE,))
        new = _core.through(perturb, args, kwargs, result, _package.dimensionless, elementwise=True,
                            what=f"{_subject(obj)}'s {name.replace('_', ' ')}")
        spread = _core.spread_of(new)
    if _package.properties:
        try:
            source = _source_spread(obj, name, call, args, kwargs, result)
        except Exception as error:  # an uncertainty never stops a calculation
            logger.debug("the source's uncertainty of %s couldn't be found: %s", name, error, exc_info=True)
            source = None
        if source is not None:
            shape = np.shape(result._magnitude) or None
            spread = source if spread is None else _core.combined([(1.0, spread), (1.0, source)], shape)
    if spread is None:
        return result
    return _core.attach(_core.shifted(result, None), spread)
