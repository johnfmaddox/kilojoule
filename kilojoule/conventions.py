"""
    conventions
    ~~~~~~~~~~~
    Where a substance's enthalpy and entropy are zero: one choice per
    substance, the same in :mod:`~kilojoule.idealgas`,
    :mod:`~kilojoule.realfluid` and :mod:`~kilojoule.humidair`. Differences
    such as h2 - h1 never depend on it.

    Built-in conventions, whose names always mean these:

    - ``"standard"``, the default: the zeros of the property tables
      engineering courses use. Air: h = 0 and s = 0 at 0 degC and
      101.325 kPa (ASHRAE's psychrometric zero, which psychrometric
      charts use). Water and every other fluid CoolProp has: CoolProp's
      reference state for it (the steam tables' zero for water, IIR for
      R-134a). Every other substance: the formation basis.
    - ``"formation"``: h includes the enthalpy of formation and s is the
      absolute entropy, at 1 bar, for every substance. A substance
      without formation data is an error under it.
    - ``"legacy"``: each module's own zero, as before kiloJoule 0.7:
      NASA's formation basis in idealgas, CoolProp's in realfluid,
      ASHRAE's in humidair.

    A notebook names its convention in ``setup(..., convention="formation")``
    or a profile, or for one object, ``realfluid.Properties("R134a",
    convention="formation")``. Others are defined in a ``kilojoule.toml``
    (in the notebook's folder or above it, the user's own, or the file
    ``setup(config=...)`` names), starting from a built-in one::

        [conventions.me321]
        base = "standard"
        R134a = "ASHRAE"     # h = s = 0 for saturated liquid at -40 degC
        CO2 = "formation"
        nitrogen = { T = "0 degC", p = "1 atm", h = "0 kJ/kg", s = "0 kJ/kg/K" }

    A substance's entry is one of: ``"IIR"`` (h = 200 kJ/kg, s = 1
    kJ/(kg K) for saturated liquid at 0 degC), ``"ASHRAE"`` (0 and 0 at
    -40 degC), ``"NBP"`` (0 and 0 at the normal boiling point),
    ``"CoolProp"`` (CoolProp's own), ``"formation"``, ``"standard"`` or
    ``"legacy"`` (that convention's choice for the substance), or a
    state: ``T`` with ``p`` or ``x``, and the ``h`` and ``s`` it has
    (0 if left out), each a value with its units. The state is the real
    fluid's where CoolProp has the substance, else the ideal gas's.

    How it's applied: each module adds a constant Δh and Δs to its own
    values (and takes them off h, u and s given as inputs). Between
    CoolProp's zeros and NASA's, the constants come from CoolProp's
    ideal-gas part and NASA's fits at 25 degC and 1 bar, so an
    ideal-gas object and a real-fluid object agree at low pressure.
    CoolProp's ``set_reference_state``, which changes every object of a
    fluid in the session, isn't used.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from .common import MissingPropertyError

if TYPE_CHECKING:
    from .substances import Substance
    from pathlib import Path
    from .mixtures import Mixture

__all__ = ["Convention", "ConventionError", "get", "BUILT_IN", "describe"]

BUILT_IN = ("standard", "formation", "legacy")

R_u = 8.314462618  # kJ/(kmol K)
T_BRIDGE = 298.15  # K, where CoolProp's zeros are tied to NASA's
P_BRIDGE = 100.0  # kPa


class ConventionError(ValueError):
    """A convention that doesn't exist, can't be read, or can't apply to
    a substance"""


@dataclass(frozen=True)
class _State:
    """A reference state: h and s at T with p (kPa) or x"""

    T: float  # K
    p: float | None = None  # kPa
    x: float | None = None
    h: float = 0.0  # kJ/kg, or kJ/kmol if molar
    s: float = 0.0  # kJ/(kg K), or kJ/(kmol K) if molar
    molar: bool = False
    label: str = ""

    def text(self):
        if self.label:
            return self.label
        where = (f"saturated liquid at {self.T:g} K" if self.x == 0 else
                 f"saturated vapor at {self.T:g} K" if self.x == 1 else
                 f"quality {self.x:g} at {self.T:g} K" if self.x is not None else
                 f"{self.T:g} K and {self.p:g} kPa")
        unit = "kmol" if self.molar else "kg"
        return f"h = {self.h:g} kJ/{unit}, s = {self.s:g} kJ/({unit} K) at {where}"


# CoolProp's named reference states, as states
NAMED = {
    "IIR": _State(273.15, x=0, h=200.0, s=1.0,
                  label="IIR: h = 200 kJ/kg, s = 1 kJ/(kg K) for saturated liquid at 0 °C"),
    "ASHRAE": _State(233.15, x=0, label="ASHRAE: h = s = 0 for saturated liquid at -40 °C"),
    "NBP": _State(None, p=101.325, x=0,
                  label="NBP: h = s = 0 for saturated liquid at the normal boiling point"),
}
PSYCHROMETRIC = _State(273.15, p=101.325,
                       label="h = 0, s = 0 at 0 °C and 101.325 kPa (ASHRAE's psychrometric zero)")

# a substance's choice: ("native",), ("coolprop",), ("formation",) or ("state", _State)
_NATIVE, _COOLPROP, _FORMATION = ("native",), ("coolprop",), ("formation",)


@dataclass(frozen=True)
class Convention:
    """Where enthalpy and entropy are zero, for every substance::

        from kilojoule import conventions

        formation = conventions.get("formation")
        formation.name   # 'formation'
        water = kj.realfluid.Properties("water", convention=formation)
        water.specific_enthalpy(temperature=Quantity(25, "degC"), quality=0)
        # -15866.48 kJ/kg_water, where the steam tables have 104.83

    A notebook chooses one by name, ``kj.setup(convention="formation")``,
    and a ``kilojoule.toml`` can define more.

    :ivar name: the convention's name
    :ivar base: the built-in convention it starts from: ``"standard"``,
        ``"formation"`` or ``"legacy"``
    :ivar entries: the substances it treats differently from its base,
        each with its own reference state
    :ivar path: the settings file that defines it, or ``None`` for a
        built-in one
    """

    name: str
    base: str = "standard"
    entries: tuple = ()  # ((substance id, choice), ...)
    path: str = field(default=None, compare=False)

    def choice(self, substance: Mixture | Substance) -> tuple[Any, ...]:
        """How `substance`'s zero is chosen"""
        for sid, choice in self.entries:
            if sid == substance.id:
                return choice
        return _base_choice(self.base, substance)

    def __str__(self):
        return self.name


def _base_choice(base, substance):
    if base == "legacy":
        return _NATIVE
    if base == "formation":
        return _FORMATION
    if substance.name == "air":
        return ("state", PSYCHROMETRIC)
    if substance.sources.get("coolprop"):
        return _COOLPROP
    return _FORMATION


_BUILT_IN = {name: Convention(name, name) for name in BUILT_IN}
# conventions setup() resolved, with the file it found each in
_session = {}


def get(name: str | Convention | None = None) -> Convention:
    """A convention, by its name::

        from kilojoule import conventions

        conventions.get().name      # 'standard': the notebook's
        kj.setup("thermo", convention="formation")
        conventions.get().name      # 'formation'
        conventions.get("legacy")   # Convention(name='legacy', base='legacy', ...)

    :param name: a built-in name (``"standard"``, ``"formation"``,
        ``"legacy"``), a name a ``kilojoule.toml`` defines, or a
        :class:`Convention`, which is returned as it is (default: the
        notebook's, the ``properties.convention`` setting)
    :returns: the convention
    :raises ConventionError: if no settings file defines the name, or
        its definition can't be read
    """
    if isinstance(name, Convention):
        return name
    if name is None:
        from ._params import params

        name = params["properties.convention"]
    if not isinstance(name, str):
        raise ConventionError(f"a convention is named by a string, not {name!r}")
    if name in _BUILT_IN:
        return _BUILT_IN[name]
    if name in _session:
        return _session[name]
    return load(name)


def load(name: str, config: str | Path | None = None) -> Convention:
    """Read the convention `name` from the settings files
    (:func:`kilojoule._params.find_definition`)"""
    from ._params import ParameterError, find_definition

    if name in _BUILT_IN:
        return _BUILT_IN[name]
    try:
        definition, path = find_definition("conventions", name, config=config)
    except ParameterError as error:
        raise ConventionError(
            f"{error} Built in: {', '.join(repr(b) for b in BUILT_IN)}.") from None
    return parse(name, definition, path)


def remember(convention: Convention) -> None:
    """Keep a convention setup() resolved, for objects created later"""
    if convention.name not in _BUILT_IN:
        _session[convention.name] = convention


_VALUE = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*)")


def _quantity(text, what, where):
    from .units import Quantity

    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if what in ("x",):
            return Quantity(text, "")
        raise ConventionError(f"{where}: give {what} with its units, e.g. {what} = \"{text} "
                              f"{ {'T': 'degC', 'p': 'kPa', 'h': 'kJ/kg', 's': 'kJ/kg/K'}[what] }\"")
    match = _VALUE.fullmatch(str(text))
    if not match:
        raise ConventionError(f"{where}: {what} = {text!r} isn't a value with units")
    try:
        return Quantity(float(match.group(1)), match.group(2) or "")
    except Exception:
        raise ConventionError(f"{where}: {what} = {text!r} has units kiloJoule doesn't know") from None


def _state(table, where):
    unknown = set(table) - {"T", "p", "x", "h", "s"}
    if unknown:
        raise ConventionError(f"{where}: a reference state takes T, p or x, h and s, "
                              f"not {', '.join(sorted(unknown))}")
    if "T" not in table or ("p" in table) == ("x" in table):
        raise ConventionError(f"{where}: a reference state needs T and one of p or x")
    T = _quantity(table["T"], "T", where).to("K").magnitude
    p = x = None
    if "p" in table:
        p = _quantity(table["p"], "p", where).to("kPa").magnitude
    else:
        x = float(_quantity(table["x"], "x", where).to("").magnitude)
    values = {}
    molar = None
    for key, mass_units, molar_units in (("h", "kJ/kg", "kJ/kmol"), ("s", "kJ/kg/K", "kJ/kmol/K")):
        if key not in table:
            values[key] = 0.0
            continue
        q = _quantity(table[key], key, where)
        for units, is_molar in ((mass_units, False), (molar_units, True)):
            try:
                values[key] = q.to(units).magnitude
            except Exception:
                continue
            if molar not in (None, is_molar):
                raise ConventionError(f"{where}: give h and s both per kg or both per kmol")
            molar = is_molar
            break
        else:
            raise ConventionError(f"{where}: {key} = {table[key]!r} isn't in {mass_units} "
                                  f"or {molar_units}")
    return _State(T, p=p, x=x, h=values["h"], s=values["s"], molar=bool(molar))


def parse(name: str, definition: dict[str, Any], path: Path | None = None) -> Convention:
    """A :class:`Convention` from its table in a settings file"""
    from . import substances

    where = f"[conventions.{name}]" + (f" in {path}" if path else "")
    if name in _BUILT_IN:
        raise ConventionError(f"{where}: {name!r} is built in and can't be redefined; "
                              f"choose another name")
    if not isinstance(definition, dict):
        raise ConventionError(f"{where} must be a table")
    base = definition.get("base", "standard")
    if base not in BUILT_IN:
        raise ConventionError(f"{where}: base = {base!r} isn't one of "
                              f"{', '.join(repr(b) for b in BUILT_IN)}")
    entries = []
    for key, value in definition.items():
        if key == "base":
            continue
        try:
            sub = substances.get(key, warn=False)
        except Exception as error:
            raise ConventionError(f"{where}: {error}") from None
        here = f"{where}, {key}"
        if isinstance(value, dict):
            choice = ("state", _state(value, here))
        elif value in NAMED:
            choice = ("state", NAMED[value])
        elif value in ("CoolProp", "coolprop", "DEF"):
            choice = _COOLPROP
        elif value in BUILT_IN:
            choice = _base_choice(value, sub)
        else:
            raise ConventionError(
                f"{here} = {value!r}: give one of {', '.join(map(repr, [*NAMED, 'CoolProp', *BUILT_IN]))}, "
                f"or a state, {{ T = \"0 degC\", p = \"1 atm\", h = \"0 kJ/kg\", s = \"0 kJ/kg/K\" }}")
        if choice != _NATIVE and choice[0] != "formation" and not sub.sources.get("coolprop"):
            if choice == _COOLPROP or choice[1].x is not None:
                raise ConventionError(f"{here}: CoolProp doesn't have {sub}, so its zero can only "
                                      f"be 'formation' or a state with T and p (an ideal-gas state)")
        entries.append((sub.id, choice))
    return Convention(name, base, tuple(entries), str(path) if path else None)


def describe(substance: Substance, convention: Convention) -> str:
    """Where a substance's enthalpy and entropy are zero under a
    convention, in words::

        from kilojoule import conventions, substances

        water = substances.get("water")
        conventions.describe(water, conventions.get("standard"))
        # "CoolProp's reference state for Water"
        conventions.describe(water, conventions.get("formation"))
        # 'h includes the enthalpy of formation, s is absolute (1 bar)'

    :param substance: the substance, from :func:`kilojoule.substances.get`
    :param convention: the convention, from :func:`get`
    :returns: a phrase such as ``"h includes the enthalpy of formation, s
        is absolute (1 bar)"``
    """
    choice = convention.choice(substance)
    if choice == _NATIVE:
        return "each module's own zero (legacy)"
    if choice == _COOLPROP:
        return f"CoolProp's reference state for {substance.sources.get('coolprop')}"
    if choice == _FORMATION:
        return "h includes the enthalpy of formation, s is absolute (1 bar)"
    return choice[1].text()


# ------------------------------------------------------------ evaluation

@functools.lru_cache(maxsize=None)
def _coolprop_state(key):
    import CoolProp

    return CoolProp.AbstractState("HEOS", key)


def _coolprop_ideal_gas(key, T, p):
    """CoolProp's ideal-gas h and s (kJ/kmol, kJ/(kmol K)) at T (K) and p (kPa)"""
    import CoolProp

    state = _coolprop_state(key)
    p_low = 1e-6  # kPa: a gas for every fluid, the ideal-gas part being independent of density
    state.update(CoolProp.DmolarT_INPUTS, p_low * 1000 / (R_u * T), T)
    h = state.hmolar_idealgas()
    s = state.smolar_idealgas() - R_u * math.log(p / p_low)
    return h, s


def _coolprop_real(key, ref):
    """CoolProp's h and s (kJ/kmol, kJ/(kmol K)) at the state `ref`"""
    import CoolProp.CoolProp as CP

    if ref.x is not None and ref.T is None:
        args = ("P", ref.p * 1000, "Q", ref.x)
    elif ref.x is not None:
        args = ("T", ref.T, "Q", ref.x)
    else:
        args = ("T", ref.T, "P", ref.p * 1000)
    return CP.PropsSI("Hmolar", *args, key), CP.PropsSI("Smolar", *args, key)


def _ideal_gas(substance):
    from .idealgas import _backend

    return _backend(substance)


def _formation(substance, T, p):
    """h and s on the formation basis of the ideal gas at T and p"""
    if substance.ideal_gas:
        gas = _ideal_gas(substance)
        return float(gas.h_molar(T)), float(gas.s_molar(T, p))
    if T != T_BRIDGE:
        raise MissingPropertyError(f"no formation data for {substance} at {T} K")
    h = substance.ho_f_molar.to("kJ/kmol").magnitude
    s = substance.so_molar.to("kJ/kmol/K").magnitude - R_u * math.log(p / 100.0)
    return h, s


def _target(ref, M):
    """A state's h and s, molar"""
    return (ref.h, ref.s) if ref.molar else (ref.h * M, ref.s * M)


@functools.lru_cache(maxsize=None)
def _offset(substance, module, choice, convention_name):
    """(Δh, Δs) in kJ/kmol and kJ/(kmol K) to add to `module`'s own
    values of `substance`"""
    if choice == _NATIVE:
        return 0.0, 0.0
    key = substance.sources.get("coolprop")
    if module == "realfluid":
        if choice == _COOLPROP:
            return 0.0, 0.0
        if choice == _FORMATION:
            try:
                h_f, s_f = _formation(substance, T_BRIDGE, P_BRIDGE)
            except MissingPropertyError:
                raise ConventionError(
                    f"kiloJoule has no enthalpy of formation for {substance}, so the "
                    f"{convention_name!r} convention can't apply to it; give this object "
                    f"convention=\"standard\"") from None
            h, s = _coolprop_ideal_gas(key, T_BRIDGE, P_BRIDGE)
            return h_f - h, s_f - s
        ref = choice[1]
        import CoolProp.CoolProp as CP

        M = CP.PropsSI("molarmass", key) * 1000
        h_t, s_t = _target(ref, M)
        h, s = _coolprop_real(key, ref)
        return h_t - h, s_t - s
    if module == "idealgas":
        if choice == _FORMATION:
            return 0.0, 0.0
        gas = _ideal_gas(substance)
        if key is None:  # an ideal-gas state, checked when parsed
            ref = choice[1]
            h_t, s_t = _target(ref, gas.M)
            return h_t - float(gas.h_molar(ref.T)), s_t - float(gas.s_molar(ref.T, ref.p))
        dh, ds = _offset(substance, "realfluid", choice, convention_name)
        h_cp, s_cp = _coolprop_ideal_gas(key, T_BRIDGE, P_BRIDGE)
        h_ig, s_ig = float(gas.h_molar(T_BRIDGE)), float(gas.s_molar(T_BRIDGE, P_BRIDGE))
        return dh + h_cp - h_ig, ds + s_cp - s_ig
    raise ValueError(f"no module {module!r}")


def offset(substance: Mixture | Substance, module: str, convention: Convention | None = None) -> tuple[float, float]:
    """The constant Δh and Δs, in kJ/kmol and kJ/(kmol K), that
    `module` (``"idealgas"`` or ``"realfluid"``) adds to its own values
    of `substance` under `convention`"""
    convention = get(convention)
    choice = convention.choice(substance)
    fractions = getattr(substance, "mole_fractions", None)
    if fractions is not None and choice != _NATIVE:
        # a declared mixture (kilojoule.Mixture): on the formation
        # basis, its components' offsets weighted by mole fraction (not
        # cached: a mixture declared again may have another composition)
        if choice == _FORMATION:
            if module == "idealgas":
                return 0.0, 0.0
            parts = [(y, _offset(sub, module, _FORMATION, convention.name))
                     for sub, y in fractions.items()]
            return sum(y * dh for y, (dh, _) in parts), sum(y * ds for y, (_, ds) in parts)
        if module == "idealgas":  # a reference state of its own
            return _offset.__wrapped__(substance, module, choice, convention.name)
        raise ConventionError(
            f"A reference state for the real-fluid mixture {substance.name} isn't supported: its "
            "h and s are zero on the formation basis, or at each component's CoolProp zero "
            "with convention='legacy'")
    return _offset(substance, module, choice, convention.name)


def humid_air_offsets(convention: Convention | None = None) -> tuple[float, float, float, float]:
    """(Δh, Δs) of dry air, per kg of dry air, and of water, per kg of
    water, that humidair adds to its own values (kJ/kg, kJ/(kg K))"""
    from . import substances
    import CoolProp.CoolProp as CP

    convention = get(convention)
    air, water = substances.get("air"), substances.get("water")
    result = []
    for sub, own in ((air, ("state", PSYCHROMETRIC)), (water, _COOLPROP)):
        choice = convention.choice(sub)
        if choice == _NATIVE or choice == own:
            result += [0.0, 0.0]
            continue
        dh, ds = _offset(sub, "realfluid", choice, convention.name)
        dh0, ds0 = _offset(sub, "realfluid", own, convention.name)
        M = CP.PropsSI("molarmass", sub.sources["coolprop"]) * 1000
        result += [(dh - dh0) / M, (ds - ds0) / M]
    return tuple(result)
