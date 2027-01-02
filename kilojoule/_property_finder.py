"""What an editor's Properties view shows (:mod:`kilojoule.editor`'s
``properties.*``): the substances and materials kiloJoule has properties
for, what's known of one, a state of it looked up, and the code that does
the same in a notebook

One list for every property module: the fluids of
:mod:`~kilojoule.realfluid` (each with its ideal gas, where
:mod:`~kilojoule.idealgas` has one), its liquids, humid air, the solids and
surfaces of :mod:`~kilojoule.solid`, and the gases only NASA has. The
calculators of compressible flow are in it too
(:mod:`kilojoule._flow_calculator`): what a gas table gives, from the
ratio of specific heats and a value or two.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from collections.abc import Collection
from typing import Any

from . import _flow_calculator as calculator
from . import _magic
from ._uncertainty import _digits

#: the kinds, in the order they're listed: its heading, and what one is called
KINDS = {
    "fluid": "Fluids", "humid air": "Humid air", calculator.KIND: calculator.HEADING, "liquid": "Liquids",
    "solid": "Solids", "surface": "Surfaces", "gas": "Ideal gases",
}
#: what one of a kind is called
_ONE = {"fluid": "fluid", "humid air": "humid air", "liquid": "liquid", "solid": "solid", "surface": "surface", "gas": "ideal gas",
        calculator.KIND: calculator.ONE}
#: at most this many are listed: the rest are found by typing
LIMIT = 300

#: the models a kind's properties come from: (id, what it's called, the call that loads it)
_MODELS = {
    "realfluid": ("real fluid", "{kj}.realfluid.Properties({name})"),
    "idealgas": ("ideal gas", "{kj}.idealgas.Properties({name})"),
    "liquid": ("liquid", "{kj}.realfluid.Properties({name})"),
    "humidair": ("humid air", "{kj}.humidair.Properties()"),
    "solid": ("solid", "{kj}.solid.Properties({name})"),
    "surface": ("surface", "{kj}.solid.Surface({name})"),
    # the compressible flow calculators: nothing to load, the code is the calculator's own
    **{model: (calculator.model_name(model), "") for model in calculator.MODELS},
}

#: for each model: the properties that fix a state (how many are needed, which
#: ones, and the ones the form starts with), and the ones it gives, the
#: first being what a lookup finds unless another is chosen. All by their full
#: names, which are what's shown and what's written in a notebook.
_STATES = {
    "realfluid": (2, ("temperature", "pressure", "quality", "specific_volume", "specific_enthalpy", "specific_entropy",
                      "specific_internal_energy", "density"),
                  ("temperature", "pressure"),
                  ("specific_enthalpy", "temperature", "pressure", "specific_volume", "density", "specific_internal_energy",
                   "specific_entropy", "quality", "phase", "isobaric_specific_heat", "isochoric_specific_heat",
                   "heat_capacity_ratio", "dynamic_viscosity", "thermal_conductivity", "prandtl_number",
                   "isobaric_expansion_coefficient")),
    "idealgas": (2, ("temperature", "pressure", "specific_volume", "specific_enthalpy", "specific_entropy",
                     "specific_internal_energy"),
                 ("temperature", "pressure"),
                 ("specific_enthalpy", "temperature", "pressure", "specific_volume", "density", "specific_internal_energy",
                  "specific_entropy", "isobaric_specific_heat", "isochoric_specific_heat", "heat_capacity_ratio")),
    "liquid": (1, ("temperature",), ("temperature",),
               ("density", "isobaric_specific_heat", "thermal_conductivity", "dynamic_viscosity", "kinematic_viscosity",
                "thermal_diffusivity", "prandtl_number", "isobaric_expansion_coefficient")),
    "humidair": (2, ("temperature", "relative_humidity", "humidity_ratio", "wet_bulb_temperature", "dew_point_temperature",
                     "specific_enthalpy"),
                 ("temperature", "relative_humidity"),
                 ("humidity_ratio", "temperature", "relative_humidity", "wet_bulb_temperature", "dew_point_temperature",
                  "specific_enthalpy", "specific_volume", "specific_entropy")),
    "solid": (1, ("temperature",), ("temperature",),
              ("thermal_conductivity", "isobaric_specific_heat", "density", "thermal_diffusivity",
               "total_hemispherical_emissivity")),
    "surface": (1, ("temperature",), ("temperature",), ("total_normal_emissivity", "solar_absorptivity")),
}
#: what a model's state takes besides, always in the form and starting at a value: (name, value, units).
#: Humid air's state is two of its properties at a pressure.
_ALSO = {"humidair": (("pressure", "1", "atm"),)}
#: the words for a property whose name with spaces isn't quite how it's written
_WORDS = {"wet_bulb_temperature": "wet-bulb temperature", "dew_point_temperature": "dew-point temperature",
          "prandtl_number": "Prandtl number"}
#: the units a value is typed in, by system: SI, then English
_UNITS = {
    "temperature": ("degC", "degF"), "wet_bulb_temperature": ("degC", "degF"), "dew_point_temperature": ("degC", "degF"),
    "pressure": ("kPa", "psi"), "specific_volume": ("m^3/kg", "ft^3/lb"), "density": ("kg/m^3", "lb/ft^3"),
    "specific_enthalpy": ("kJ/kg", "Btu/lb"), "specific_internal_energy": ("kJ/kg", "Btu/lb"),
    "specific_entropy": ("kJ/kg/K", "Btu/lb/degR"),
}

@dataclass(frozen=True)
class Item:
    """One line of the list"""
    id: str
    name: str
    kind: str
    detail: str  # a formula, or a category
    words: str  # what a search looks in
    models: tuple  # of _MODELS' keys

    @property
    def variable(self) -> str:
        """A Python name for its properties object"""
        text = re.sub(r"\W+", "_", self.name.split(",")[0].strip().lower()).strip("_")
        return text if text.isidentifier() else f"fluid_{text}" if text else "substance"


def _folded(text):
    return re.sub(r"[\s_\-]+", "", text.lower())


@functools.lru_cache(maxsize=1)
def items() -> tuple[Item, ...]:
    """Every substance and material with properties, in the list's order"""
    from kilojoule import realfluid, solid, substances

    found = {kind: [] for kind in KINDS}

    def add(kind, id, name, detail, models, *more):
        words = " ".join([name, detail, kind, *more]).lower()
        found[kind].append(Item(id, name, kind, detail, f"{words} {_folded(words)}", models))

    for sub in substances.all_substances():
        fluid, gas = "coolprop" in sub.sources, _has_ideal_gas(sub)
        if not (fluid or gas) or sub.kind == "blend":
            continue
        formula = sub.formula if sub.formula and sub.formula != sub.name else ""
        models = (("realfluid",) if fluid else ()) + (("idealgas",) if gas else ())
        add("fluid" if fluid else "gas", f"substance:{sub.id}", sub.name, formula, models, *sub.synonyms, sub.cas or "")
    add("humid air", "humidair", "humid air", "dry air and water vapor", ("humidair",), "psychrometrics moist air")
    for id, name, detail, models, more in calculator.entries():
        add(calculator.KIND, id, name, detail, models, more)
    for name in realfluid.liquids():
        add("liquid", f"liquid:{name}", name, "", ("liquid",))
    for kind, names, model in (("solid", solid.materials, "solid"), ("surface", solid.surfaces, "surface")):
        categories = {}
        for name in names():
            categories.setdefault(name, "")
        for category in _categories(names):
            for name in names(category):
                categories[name] = category
        for name, category in categories.items():
            add(kind, f"{kind}:{name}", name, category, (model,))
    for kind in ("fluid", "gas"):
        found[kind].sort(key=lambda item: item.name.lower())
    return tuple(item for kind in KINDS for item in found[kind])


def _has_ideal_gas(sub):
    """Whether kilojoule.idealgas has the substance: NASA lists a few gases with no fits, only an enthalpy of formation"""
    from kilojoule._backends import _nasa

    if sub.ideal_gas != "nasa" or sub.components:
        return bool(sub.ideal_gas)
    try:
        return bool(_nasa.species(sub.nasa("g")).fits)
    except Exception:
        return False


def _categories(names):
    """The categories a list of kilojoule.solid's takes, read from its description"""
    return re.findall(r'``"([^"]+)"``', names.__doc__.split(":param category:")[1].split(":returns:")[0])


def get(id: str) -> Item:
    for item in items():
        if item.id == id:
            return item
    raise ValueError(f"kiloJoule has no properties for {id!r}")


def find(text: str = "", kind: str = "") -> list[Item]:
    """The items with every word of `text` in a name, formula, synonym or
    category, those of `kind` only if one is named: the ones whose name or
    formula is the text first, then those that start with it"""
    words = [(w, _folded(w)) for w in text.lower().split()]
    whole = _folded(text)
    found = []
    for place, item in enumerate(items()):
        if kind and item.kind != kind:
            continue
        if all(w in item.words or f in item.words for w, f in words):
            names = (_folded(item.name), _folded(item.detail))
            rank = 0 if whole and whole in names else 1 if whole and names[0].startswith(whole) else 2
            found.append((rank if whole else 0, place, item))
    return [item for *_, item in sorted(found, key=lambda t: t[:2])]


def kinds(text: str = "") -> list[tuple[str, str, int]]:
    """How many of each kind a search finds: (kind, its heading, the count)"""
    counts = dict.fromkeys(KINDS, 0)
    for item in find(text):
        counts[item.kind] += 1
    return [(kind, heading, counts[kind]) for kind, heading in KINDS.items()]


# ---------------------------------------------------------------- one of them


def load(item: Item, model: str | None = None) -> Any:
    """Its properties object"""
    from kilojoule import humidair, idealgas, realfluid, solid

    model = model or item.models[0]
    if model not in item.models:
        raise ValueError(f"{item.name} has no {_MODELS.get(model, (model,))[0]} properties")
    if item.kind == calculator.KIND:
        raise ValueError(f"{item.name} is a calculator: it has no properties object to load")
    name = item.name
    if model == "humidair":
        return humidair.Properties()
    if model == "solid":
        return solid.Properties(name)
    if model == "surface":
        return solid.Surface(name)
    return (idealgas if model == "idealgas" else realfluid).Properties(name)


def _name(item):
    """What the property modules call it, as code writes it"""
    return json.dumps(item.name, ensure_ascii=False)


def full_name(name: str, thing: Any = None) -> str:
    """A property's full name, from that or from any shorter one a notebook
    may write (``h``, ``cp``, a course's own symbol); the name itself if
    it's no property's

    :param thing: the properties object it's looked up from, which has a
        say in what a shorter name means (a surface's ``emissivity``)
    """
    from kilojoule import aliases

    if thing is None:
        return aliases.canonical(name) or name
    return aliases.canonical(name, getattr(thing, "_aliases", None), aliases._has(type(thing))) or name


def symbol(name: str) -> str:
    """The symbol the notebook's nomenclature gives a full name, for a
    variable that holds the value: ``h`` for ``specific_enthalpy``"""
    from kilojoule import nomenclature

    return nomenclature.symbol(name) or name


def words(name: str) -> str:
    """A property's name in words"""
    return _WORDS.get(name) or name.replace("_", " ")


def _system():
    """0 for SI units, 1 for English"""
    from kilojoule import params

    return 1 if str(params["units.system"]).lower().startswith(("english", "usc", "e")) else 0


def form(model: str) -> dict[str, Any]:
    """What the page's state form needs for a model: how many properties fix
    a state, the ones to choose from with the units each is typed in, the
    ones it starts with, the ones a lookup can find, and what it takes
    besides (``fixed``: humid air's pressure), each starting at a value.
    Each property goes by its full name."""
    if model in calculator.MODELS:
        return calculator.form(model)
    count, given, start, finds = _STATES[model]
    system = _system()
    return {
        "count": count,
        "fixed": [{"name": name, "words": words(name), "value": value, "units": units} for name, value, units in _ALSO.get(model, ())],
        "given": [{"name": name, "words": words(name), "units": _UNITS.get(name, ("", ""))[system]} for name in given],
        "start": list(start),
        "finds": [{"name": name, "words": words(name)} for name in finds if name != "phase"],
    }


def about(item: Item, kj: str = "kj") -> tuple[str, str]:
    """What's known of an item without looking anything up: its heading and
    what follows the state form, as Markdown"""
    from kilojoule import substances

    if item.kind == calculator.KIND:
        return calculator.about(item.models[0], kj)
    head = [f"## {item.name}" + (f" · {item.detail}" if item.detail and item.kind in ("fluid", "gas") else "")]
    facts, more = [], []
    if item.id.startswith("substance:"):
        sub = substances.get(item.id.removeprefix("substance:"), warn=False)
        also = ", ".join(sub.synonyms[:4])
        head.append(" · ".join(filter(None, [
            _ONE[item.kind], f"CAS {sub.cas}" if sub.cas else "", f"also {also}" if also else ""])))
        for label, attribute in (("Molar mass", "M"), ("Critical temperature", "T_critical"), ("Critical pressure", "p_critical")):
            try:
                facts.append((label, _text(getattr(sub, attribute))))
            except Exception:  # not in the sources
                pass
        if len(item.models) > 1:
            more.append("**Real fluid** follows the substance through its liquid, vapor and two-phase states. "
                        "**Ideal gas** is the gas alone, with properties that depend on temperature only.")
    else:
        head.append(" · ".join(filter(None, [_ONE[item.kind], item.detail if item.kind != "humid air" else ""])))
    source = ""
    if item.kind != "fluid":  # (a fluid's is CoolProp's to say, with a state looked up)
        try:
            thing = load(item)
            source = getattr(thing, "source", "") or ""
            if hasattr(thing, "T_min") and hasattr(thing, "T_max"):
                facts.append(("Temperatures", f"{_text(thing.T_min)} to {_text(thing.T_max)}"))
            if getattr(thing, "description", "") and thing.description != item.name:
                head.append(thing.description)
        except Exception as error:
            more.append(f"*{error}*")
    tail = []
    if facts:
        tail.append("| | |\n|---|---|\n" + "\n".join(f"| {label} | {value} |" for label, value in facts))
    tail += more
    tail.append("### In a notebook\n\n" + "\n\n".join(f"```python\n{code}\n```" for code in examples(item, kj)))
    if source:
        tail.append("### Sources\n\n" + _sources(source, thing))
    return "\n\n".join(head), "\n\n".join(tail)


def _in_words(name, thing):
    """A property's name in words, from any name it goes by; anything else as it is"""
    full = full_name(name, thing)
    return words(full) if full != name or hasattr(thing, name) else name


def _sources(source, thing):
    """A properties object's `source` text, a line for each property, by its name in words"""
    lines = (re.sub(r"^(\w+)(?=: )", lambda found: _in_words(found[0], thing), line.strip())
             for line in str(source).splitlines())
    return "\n".join(f"- {line}" for line in lines if line)


def _text(value):
    """A value as the page shows it: a number to five figures and its units,
    without the substance's name; a temperature in the notebook's units"""
    from kilojoule import params

    if str(getattr(value, "dimensionality", "")) == "[temperature]" and params["units.T"]:
        try:
            value = value.to(params["units.T"])
        except Exception:  # a difference of temperatures stays as it is
            pass
    magnitude = getattr(value, "magnitude", value)
    units = getattr(value, "units", None)
    if isinstance(magnitude, str):
        return {"twophase": "two-phase"}.get(magnitude, magnitude.replace("_", " "))
    try:
        number = _digits.as_text(float(magnitude), 5)
    except (TypeError, ValueError):
        return str(value)
    if units is None or str(units) in ("", "dimensionless"):
        return number
    return f"{number} {_plain_units(units)}"


def _plain_units(units):
    """Units as text, with a substance's own mass or amount written plainly (kg_water as kg)"""
    text = f"{units:~}" if hasattr(units, "dimensionality") else str(units)
    text = re.sub(r"\b(kg|g|lb|lbm|kmol|mol|lbmol|pound|pound_mole)_[A-Za-z0-9_]+", r"\1", text)
    text = text.replace(" ", "").replace("**", "^").replace("*", "·")
    return text.replace("^2", "²").replace("^3", "³")


def examples(item: Item, kj: str = "kj") -> list[str]:
    """Code that uses its properties, in a notebook's own names: one piece
    for each model, to read and to copy from. The values are the
    reader's own (``T_1``, ``p_1``)."""
    v = item.variable
    made = []
    for model in item.models:
        loads = f"{v} = {_MODELS[model][1].format(kj=kj, name=_name(item))}"
        if model == "realfluid":
            made.append(f"{loads}\n"
                        f"# two properties fix a state: any two of temperature, pressure, specific_volume, density,\n"
                        f"# specific_internal_energy, specific_enthalpy, specific_entropy and quality\n"
                        f"h_1 = {v}.specific_enthalpy(temperature=T_1, pressure=p_1)\n"
                        f"T_2 = {v}.temperature(pressure=p_2, specific_entropy=s_1)\n"
                        f"h_g = {v}.specific_enthalpy(pressure=p_2, quality=1)   # saturated vapor; 0 is saturated liquid\n"
                        f"{kj}.states.fix(3, {v}, pressure=p_3, quality=0)   # or a whole row of the states table\n"
                        f"{v}.Ts_diagram()   # with pv_diagram, ph_diagram, hs_diagram")
        elif model == "idealgas":
            name = v if len(item.models) == 1 else f"{v}_gas"
            made.append(f"{name} = {_MODELS[model][1].format(kj=kj, name=_name(item))}\n"
                        f"# energy, enthalpy and specific heats depend on temperature only\n"
                        f"h_1 = {name}.specific_enthalpy(temperature=T_1)\n"
                        f"c_p = {name}.isobaric_specific_heat(temperature=T_1)\n"
                        f"gamma = {name}.heat_capacity_ratio(temperature=T_1)\n"
                        f"# entropy and volume need the pressure too\n"
                        f"s_1 = {name}.specific_entropy(temperature=T_1, pressure=p_1)\n"
                        f"T_2 = {name}.temperature(specific_entropy=s_1, pressure=p_2)   # an isentropic process's end\n"
                        f"{name}.specific_gas_constant, {name}.molar_mass")
        elif model == "liquid":
            made.append(f"{loads}\n"
                        f"# each at a temperature\n"
                        f"rho = {v}.density(temperature=T_1)\n"
                        f"c_p = {v}.isobaric_specific_heat(temperature=T_1)\n"
                        f"k = {v}.thermal_conductivity(temperature=T_1)\n"
                        f"mu = {v}.dynamic_viscosity(temperature=T_1)\n"
                        f"Pr = {v}.prandtl_number(temperature=T_1)")
        elif model == "humidair":
            made.append(f"humid_air = {kj}.humidair.Properties()   # at 1 atm; Properties(pressure=p_1) for another\n"
                        f"# two properties fix a state, at that pressure or at one given with them; per mass of dry air\n"
                        f"omega_1 = humid_air.humidity_ratio(temperature=T_1, relative_humidity=phi_1)\n"
                        f"h_1 = humid_air.specific_enthalpy(temperature=T_1, relative_humidity=phi_1, pressure=p_1)\n"
                        f"T_wb = humid_air.wet_bulb_temperature(temperature=T_1, humidity_ratio=omega_1)\n"
                        f"humid_air.psychrometric_chart()")
        elif model == "solid":
            made.append(f"{loads}\n"
                        f"# each at a temperature\n"
                        f"k = {v}.thermal_conductivity(temperature=T_1)\n"
                        f"c_p = {v}.isobaric_specific_heat(temperature=T_1)\n"
                        f"alpha = {v}.thermal_diffusivity(temperature=T_1)\n"
                        f"rho = {v}.density()")
        elif model == "surface":
            made.append(f"{loads}\n"
                        f"epsilon = {v}.total_normal_emissivity(temperature=T_s)   # of its own radiation, at its temperature\n"
                        f"alpha_s = {v}.solar_absorptivity()   # of sunlight")
    return made


# ---------------------------------------------------------------- a state


def _given(given):
    """The form's rows as keyword arguments, by full name: values with their units"""
    from kilojoule.units import Quantity

    known = {}
    for row in given:
        name, text, units = full_name(row["name"]), str(row.get("value", "")).strip(), (row.get("units") or "").strip()
        if not text:
            continue
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{name}: {text!r} isn't a number") from None
        if not units:
            known[name] = number
            continue
        try:
            known[name] = Quantity(number, units)
            typed = _UNITS.get(name, ("", ""))[0]
            if typed:
                Quantity(1, units).to(typed) if "deg" not in typed else known[name].to("K")
        except Exception:
            raise ValueError(f"{name}: {units!r} aren't units of {words(name)}") from None
    return known


def state(item: Item, model: str | None = None, given: list[dict[str, str]] = ()) -> dict[str, Any]:
    """Its properties at a state: ``rows``, each a property by its full
    ``name``, with its ``symbol`` and its value as text, the ones given
    first; ``source``, where they're from; and ``message``, why there are
    none"""
    model = model or item.models[0]
    if model in calculator.MODELS:
        return calculator.state(model, given, _text)
    count, _, _, finds = _STATES[model]
    try:
        known = _given(given)
    except ValueError as error:
        return {"rows": [], "source": "", "message": str(error)}
    also = [name for name, *_ in _ALSO.get(model, ())]
    if len([name for name in known if name not in also]) < count and not (model == "idealgas" and "temperature" in known) and model != "surface":
        need = "a value" if count == 1 else f"{count} values"
        with_it = f", besides the {' and '.join(map(words, also))}," if also else ""
        return {"rows": [], "source": "", "message": f"Give {need}{with_it} to look the others up."}
    thing = load(item, model)
    rows, first = [], None
    for name in dict.fromkeys([*known, *finds]):
        try:
            value = known[name] if name in known else _look_up(thing, name, known)
        except Exception as error:  # this one isn't to be had at this state
            first = first or error
            continue
        rows.append({"name": name, "words": words(name), "symbol": symbol(name) if name != "phase" else "",
                     "text": _text(value), "given": name in known})
    if not any(not row["given"] for row in rows):
        return {"rows": [], "source": "", "message": str(first) if first else "Nothing could be looked up at this state."}
    return {"rows": rows, "source": _sources(getattr(thing, "source", "") or "", thing), "message": ""}


def _look_up(thing, name, known):
    """A property at a state; one that depends on no state (a surface's solar absorptivity) without it"""
    method = getattr(thing, name)
    try:
        return method(**known)
    except TypeError:
        if known:
            return method()
        raise


# ---------------------------------------------------------------- code


def _escape(text):
    from .snippets._syntax import escape

    return escape(text)


def code(item: Item, model: str | None = None, kj: str = "kj", what: str = "load",
         given: Collection[dict[str, str]] = (), find: str | None = None, magic: bool = True) -> str:
    """The code to insert, as a VS Code snippet (Tab goes through its
    names; the state's number is typed once)

    :param what: ``"load"``, the line that makes its properties object, or
        ``"lookup"``: the values given, then the property `find` at that
        state, by their full names (``water.specific_enthalpy(temperature=T_1,
        ...)``), each value in a variable named by its symbol
    """
    model = model or item.models[0]
    if model in calculator.MODELS:
        return calculator.code(model, kj, what, given, find, magic, _escape)
    variable = item.variable if model != "idealgas" or len(item.models) == 1 else f"{item.variable}_gas"
    if model == "humidair":
        variable = "humid_air"
    loads = _MODELS[model][1].format(kj=kj, name=_name(item))
    if what == "load":
        return f"${{1:{variable}}} = {_escape(loads)}$0"
    count, choices, _, finds = _STATES[model]
    find = full_name(find) if find else finds[0]
    if find not in finds:
        raise ValueError(f"{_MODELS[model][0]} properties have no {find!r}")
    lines, arguments, last = [], [], []
    also = [name for name, *_ in _ALSO.get(model, ())]
    for row in given:
        name, text, units = full_name(row["name"]), str(row.get("value", "")).strip(), (row.get("units") or "").strip()
        if name not in (*choices, *also) or name in [a.split("=")[0] for a in arguments + last]:
            continue
        if name in also and not text:
            continue  # left to the properties object: its own pressure
        held = f"{symbol(name)}_$1"
        value = _escape(text) if text else "..."
        lines.append(f"{held} = " + (f'Quantity({value}, "{_escape(units)}")' if units else value))
        (last if name in also else arguments).append(f"{name}={held}")
    arguments += last  # the state's own properties first, then what it's at
    lines.append(f"{symbol(find)}_$1 = ${{2:{variable}}}.{find}({', '.join(arguments)})$0")
    # the state's number, typed once
    lines[0] = lines[0].replace("_$1", "_${1:1}", 1)
    return (f"{_magic.CELL}\n" if magic else "") + "\n".join(lines)
