"""
    aliases
    ~~~~~~~
    The names of properties in kiloJoule's property modules
    (:mod:`~kilojoule.realfluid`, :mod:`~kilojoule.idealgas`,
    :mod:`~kilojoule.humidair` and :mod:`~kilojoule.solid`), and the
    shortcuts that stand for them.

    Every property has a full name that says what it is
    (``thermal_conductivity``, ``heat_capacity_ratio``,
    ``specific_enthalpy``) and is the same in every module. Short names
    stand for them, looked up in this order:

    - **An object's own shortcuts**, given as ``aliases=`` when it is made.
    - **Shortcuts** set for the session (``aliases.set``,
      ``setup(aliases=...)``). By default ``conductivity`` is the thermal
      conductivity and ``emissivity`` the total hemispherical emissivity
      (for a ``solid.Surface``, the total normal emissivity).
    - **The nomenclature's symbols** (:mod:`kilojoule.nomenclature`):
      ``rho`` for ``density``, ``h`` for ``specific_enthalpy``, ``k`` for
      ``thermal_conductivity``, ``gamma`` for ``heat_capacity_ratio``.
      A course that writes ``k`` for the ratio of specific heats says so
      in its nomenclature, and ``air.k(...)`` follows. A symbol that
      stands for two properties is the one the object has.
    - **Other spellings** that always mean the same property: ``cp``,
      ``Cp``, ``d``, ``viscosity``, ``heat_ratio``, ... (:data:`NAMES`
      lists them)::

          from kilojoule import aliases, realfluid

          air = realfluid.Properties("Air")
          air.thermal_conductivity(temperature=T, pressure=p)
          air.k(T=T, p=p)          # the same, by the nomenclature's symbols

          aliases.set(conductivity="electrical_conductivity")  # for this session
          aliases.set(lam="thermal_conductivity")             # a new shortcut
          aliases.reset()                                     # kiloJoule's defaults

          # for one object only
          air = realfluid.Properties("Air", aliases={"k": "heat_capacity_ratio"})

    Keyword arguments take a full name or its symbol:
    ``water.specific_enthalpy(temperature=T, quality=0)`` is
    ``water.h(T=T, x=0)``.
"""

from __future__ import annotations

import difflib
import inspect
import keyword
from types import MappingProxyType
from collections.abc import Collection
from typing import Any

from . import nomenclature

__all__ = ["NAMES", "DEFAULTS", "set", "reset", "current", "canonical"]

# full name: (what it is, fixed short names)
_NAMES = {
    # state
    "temperature": ("temperature", ("T",)),
    "pressure": ("pressure", ("p",)),
    "density": ("density", ("rho", "d")),
    "specific_volume": ("specific volume", ("v",)),
    "specific_internal_energy": ("specific internal energy", ("u",)),
    "specific_enthalpy": ("specific enthalpy", ("h",)),
    "specific_entropy": ("specific entropy", ("s",)),
    "specific_gibbs_energy": ("specific Gibbs function, h - T s", ("g",)),
    "quality": ("vapor quality", ("x",)),
    "phase": ("phase", ()),
    "isobaric_specific_heat": ("constant-pressure specific heat", ("c_p", "cp", "Cp", "c")),
    "isochoric_specific_heat": ("constant-volume specific heat", ("c_v", "cv", "Cv")),
    "heat_capacity_ratio": ("ratio of specific heats, c_p/c_v", ("heat_ratio",)),
    "speed_of_sound": ("speed of sound", ("a",)),
    "compressibility_factor": ("compressibility factor", ("Z",)),
    "isobaric_expansion_coefficient": ("volumetric thermal expansion coefficient", ("beta",)),
    # transport
    "thermal_conductivity": ("thermal conductivity", ()),
    "electrical_conductivity": ("electrical conductivity", ()),
    "dynamic_viscosity": ("dynamic viscosity", ("mu", "viscosity")),
    "kinematic_viscosity": ("kinematic viscosity", ("nu",)),
    "thermal_diffusivity": ("thermal diffusivity", ("alpha",)),
    "prandtl_number": ("Prandtl number", ("Pr",)),
    "surface_tension": ("surface tension of a liquid against its vapor", ("sigma",)),
    "mass_diffusivity": ("binary diffusion coefficient of a pair of gases", ("D_AB",)),
    # radiation
    "total_hemispherical_emissivity": ("total hemispherical emissivity", ()),
    "total_normal_emissivity": ("total normal emissivity", ()),
    "solar_absorptivity": ("solar absorptivity", ("alpha_s",)),
    # a solid's stiffness and strength
    "modulus_of_elasticity": ("modulus of elasticity (Young's modulus)", ("E",)),
    "shear_modulus": ("shear modulus", ("G",)),
    "poisson_ratio": ("Poisson's ratio", ()),
    "yield_strength": ("yield strength in tension", ("S_y",)),
    "ultimate_strength": ("ultimate strength in tension", ("S_ut",)),
    "shear_strength": ("ultimate strength in shear", ("S_us",)),
    "modulus_of_rupture": ("modulus of rupture in bending", ("S_r",)),
    "compressive_strength": ("strength in compression", ("S_uc",)),
    # constants of a substance
    "molar_mass": ("molar mass", ("M", "mm", "mw")),
    "specific_gas_constant": ("specific gas constant", ("R",)),
    "critical_temperature": ("critical-point temperature", ("T_critical",)),
    "critical_pressure": ("critical-point pressure", ("p_critical",)),
    "triple_point_temperature": ("triple-point temperature", ("T_triple",)),
    "triple_point_pressure": ("triple-point pressure", ("p_triple",)),
    "minimum_temperature": ("lowest temperature of the data", ("T_min",)),
    "maximum_temperature": ("highest temperature of the data", ("T_max",)),
    "minimum_pressure": ("lowest pressure of the data", ("p_min",)),
    "maximum_pressure": ("highest pressure of the data", ("p_max",)),
    "mole_fractions": ("mole fractions of a mixture", ("X",)),
    "mass_fractions": ("mass fractions of a mixture", ("Y",)),
    # molar basis
    "molar_density": ("molar density", ("d_molar",)),
    "molar_volume": ("molar volume", ("v_molar",)),
    "molar_internal_energy": ("molar internal energy", ("u_molar",)),
    "molar_enthalpy": ("molar enthalpy", ("h_molar",)),
    "molar_entropy": ("molar entropy", ("s_molar",)),
    "molar_gibbs_energy": ("molar Gibbs function, h - T s", ("g_molar",)),
    "molar_isobaric_heat_capacity": ("molar constant-pressure heat capacity", ("cp_molar",)),
    "molar_isochoric_heat_capacity": ("molar constant-volume heat capacity", ("cv_molar",)),
    # humid air (specific values are per kg of dry air unless named otherwise)
    "wet_bulb_temperature": ("wet-bulb temperature", ("T_wb",)),
    "dew_point_temperature": ("dew-point temperature", ("T_dp",)),
    "humidity_ratio": ("humidity ratio", ("w", "omega", "hum_rat", "humrat")),
    "relative_humidity": ("relative humidity", ("phi", "rel_hum", "relhum")),
    "water_mole_fraction": ("mole fraction of water vapor", ("y",)),
    "humid_air_specific_volume": ("specific volume per kg of humid air", ("v_ha",)),
    "humid_air_specific_enthalpy": ("specific enthalpy per kg of humid air", ("h_ha",)),
    "humid_air_specific_entropy": ("specific entropy per kg of humid air", ("s_ha",)),
    "humid_air_isobaric_specific_heat": (
        "constant-pressure specific heat per kg of humid air", ("cp_ha",)),
    "humid_air_isochoric_specific_heat": (
        "constant-volume specific heat per kg of humid air", ("cv_ha",)),
    "water_specific_volume": ("specific volume of water", ("v_w",)),
    "water_specific_enthalpy": ("specific enthalpy of water", ("h_w",)),
    "water_specific_entropy": ("specific entropy of water", ("s_w",)),
}

#: Each property's full name: (what it is, its fixed short names)
NAMES = MappingProxyType(_NAMES)

#: The adjustable shortcuts and the properties they stand for by default.
#: The symbols (``k``, ``gamma``, ``epsilon``) are the nomenclature's.
DEFAULTS = MappingProxyType({
    "conductivity": "thermal_conductivity",
    "emissivity": "total_hemispherical_emissivity",
})

# fixed short name -> full name
_FIXED = {short: name for name, (_, shorts) in _NAMES.items() for short in shorts}

# keyword arguments: full name -> the short keyword the modules read
_KEYWORDS = {
    name: shorts[0] for name, (_, shorts) in _NAMES.items()
    if name in (
        "temperature", "pressure", "density", "specific_volume",
        "specific_internal_energy", "specific_enthalpy", "specific_entropy", "quality",
        "molar_density", "molar_internal_energy", "molar_enthalpy", "molar_entropy",
        "wet_bulb_temperature", "dew_point_temperature", "relative_humidity",
        "humid_air_specific_volume", "humid_air_specific_enthalpy",
        "humid_air_specific_entropy", "water_mole_fraction",
    )
}
_KEYWORDS["humidity_ratio"] = "w"

# attributes of property objects that aren't properties; a shortcut
# can't take one of these names, which would hide it
_RESERVED = {
    "fluid", "name", "material", "description", "unit_system", "verbose", "water",
    "source", "references", "correlations", "aliases", "liquid", "category", "formula",
    "HEOS", "BICU", "property_diagram", "Ts_diagram", "pv_diagram", "Tv_diagram",
    "hs_diagram", "ph_diagram", "pT_diagram", "psychrometric_chart",
    "cached_psychrometric_chart", "format_units", "rounded_array",
}

# the keywords the modules read as they are
_NATIVE_KEYWORDS = frozenset(_FIXED) | frozenset(_KEYWORDS.values())

_session = dict(DEFAULTS)
_classes = []  # property classes
_has_cache = {}  # class: the full names it defines


def _has(cls: type) -> frozenset:
    """The properties a class defines, by full name"""
    found = _has_cache.get(cls)
    if found is None:
        found = _has_cache[cls] = frozenset(n for n in _NAMES if _static(cls, n) is not None)
    return found


def canonical(name: str, aliases: dict[str, str | None] | None = None,
              among: Collection[str] | None = None) -> str | None:
    """The full name of the property that a name stands for::

        kj.aliases.canonical("k")              # 'thermal_conductivity', by its symbol
        kj.aliases.canonical("cp")             # 'isobaric_specific_heat', another spelling
        kj.aliases.canonical("conductivity")   # 'thermal_conductivity', a shortcut
        kj.aliases.canonical("k", aliases={"k": "heat_capacity_ratio"})   # 'heat_capacity_ratio'

    A name is looked up in this order: a full name, the object's own
    shortcuts, the notebook's shortcuts, the nomenclature's symbols and
    aliases, then the other spellings.

    :param name: a full name, a symbol, another spelling or a shortcut
    :param aliases: a property object's own shortcuts, which come before
        the notebook's
    :param among: the properties an object has, by full name. A symbol
        that stands for two properties is the one among them
    :returns: the full name, such as ``"thermal_conductivity"`` for
        ``"k"``, or ``None`` if the name stands for no property
    """
    if name in _NAMES:
        return name
    if aliases and name in aliases:
        return aliases[name]
    if name in _session:
        return _session[name]
    found = None
    if among is not None:
        found = nomenclature.full_name(name, among=among)
    if found is None:
        found = nomenclature.full_name(name, among=_NAMES, changed_only=among is not None)
    if found is None:
        found = _FIXED.get(name)
    if found is None and among is not None:
        found = nomenclature.full_name(name, among=_NAMES)
    return found


def set(**shortcuts: str | None) -> None:  # noqa: A001 -- aliases.set(...) reads as intended
    """Set shortcuts for every property object in the notebook::

        kj.aliases.set(lam="thermal_conductivity")
        air = kj.realfluid.Properties("Air")
        T_1 = Quantity(300, "K")
        p_1 = Quantity(1, "atm")
        air.lam(T=T_1, p=p_1)   # 0.0264 W/(m K), as air.thermal_conductivity(...) gives

    ``kj.aliases.set(conductivity="electrical_conductivity")`` makes
    ``conductivity`` the electrical conductivity, and
    ``kj.aliases.set(conductivity=None)`` removes the shortcut
    ``conductivity``. A property's symbol, such as ``k``, isn't a
    shortcut, and stays. A shortcut
    can't be a full name, a fixed short name or the name of another
    attribute of a property object. :func:`reset` puts kiloJoule's own
    shortcuts back.

    :param **shortcuts: ``shortcut="full_name"``, or ``shortcut=None`` to
        remove it
    :raises ValueError: for a name a shortcut can't have, or a property
        kiloJoule doesn't have
    """
    checked = _checked(shortcuts)
    for shortcut, name in checked.items():
        if name is None:
            _session.pop(shortcut, None)
        else:
            _session[shortcut] = name


def reset() -> None:
    """Put kiloJoule's own shortcuts back (:data:`DEFAULTS`)::

        kj.aliases.set(lam="thermal_conductivity")
        kj.aliases.reset()
        kj.aliases.current()   # conductivity and emissivity only: lam is gone

    ``kj.setup()`` does this each time it runs.
    """
    _session.clear()
    _session.update(DEFAULTS)


def current() -> dict[str, str]:
    """The shortcuts in effect in the notebook::

        kj.aliases.set(lam="thermal_conductivity")
        kj.aliases.current()
        # {'conductivity': 'thermal_conductivity',
        #  'emissivity': 'total_hemispherical_emissivity', 'lam': 'thermal_conductivity'}

    :returns: each shortcut's full name, by shortcut
    """
    return dict(_session)


def keywords(kwargs: dict[str, Any]) -> dict[str, Any]:
    """`kwargs` with any full names replaced by the short keywords the
    property modules read (``temperature`` by ``T``)

    A list of quantities or numbers becomes an array, so a lookup gives
    the property at each of them.

    :param kwargs: keyword arguments of a property lookup
    :returns: a new dict
    :raises TypeError: when a property is given twice, by both names
    """
    from ._broadcast import as_array

    result = {}
    for key, value in kwargs.items():
        short = _KEYWORDS.get(key)
        if short is None:
            # a symbol of the nomenclature: a course's own first, then a
            # keyword the modules read as it is, then kiloJoule's symbols
            full = nomenclature.full_name(key, among=_KEYWORDS, changed_only=True)
            if full is None and key not in _NATIVE_KEYWORDS:
                full = nomenclature.full_name(key, among=_KEYWORDS)
            short = _KEYWORDS[full] if full is not None else key
        if short in result:
            raise TypeError(f"{key} and {short} are the same property; give one of them")
        result[short] = as_array(value)
    return result


def _checked(shortcuts):
    """`shortcuts`, validated

    :raises ValueError: as :func:`set` does
    """
    checked = {}
    for shortcut, name in dict(shortcuts).items():
        if (not isinstance(shortcut, str) or not shortcut.isidentifier()
                or keyword.iskeyword(shortcut) or shortcut.startswith("_")):
            raise ValueError(f"{shortcut!r} can't be a shortcut: use a Python name "
                             "that doesn't start with an underscore")
        if shortcut in _NAMES:
            raise ValueError(f"{shortcut!r} is a property's full name, not a shortcut")
        if shortcut in _FIXED:
            raise ValueError(f"{shortcut!r} is a fixed short name for {_FIXED[shortcut]}; "
                             "choose another name for the shortcut")
        if shortcut in _RESERVED or any(_static(cls, shortcut) for cls in _classes):
            raise ValueError(f"{shortcut!r} is already an attribute of property objects; "
                             "choose another name for the shortcut")
        if name is not None and name not in _NAMES:
            hint = ""
            if canonical(name) is not None:
                hint = f" Give the full name: {canonical(name)!r}."
            else:
                close = difflib.get_close_matches(str(name), list(_NAMES), n=3)
                if close:
                    hint = " Did you mean " + " or ".join(repr(c) for c in close) + "?"
            raise ValueError(f"{name!r} isn't a property's full name.{hint} "
                             "kilojoule.aliases.NAMES lists them.")
        checked[shortcut] = name
    return checked


def _record_sources(cls):
    """Wrap `cls`'s own property methods so each records its sources
    for ``kj.Sources()``. A class says where a property
    comes from with ``_sources_for(name)``.

    The wrapper is one more frame between a notebook and the method: a
    warning a property method gives should find the notebook's line with
    ``skip_file_prefixes``, not ``stacklevel``."""
    from .references import _sources

    if "_sources_for" not in {k for c in cls.__mro__ for k in vars(c)}:
        return
    for name in _NAMES:
        attribute = vars(cls).get(name)
        if isinstance(attribute, property) and attribute.fget is not None \
                and not getattr(attribute.fget, "_kj_recorded", False):
            setattr(cls, name, property(_sources.recorded(attribute.fget, name),
                                        attribute.fset, attribute.fdel, attribute.__doc__))
        elif inspect.isfunction(attribute) and not getattr(attribute, "_kj_recorded", False):
            setattr(cls, name, _sources.recorded(attribute, name))


def _static(cls, name):
    """`cls`'s own attribute `name`, without running it, or ``None``"""
    try:
        return inspect.getattr_static(cls, name)
    except AttributeError:
        return None


def _label(obj):
    """How an error names a property object: ``idealgas.Properties``"""
    return getattr(type(obj), "_label", None) or (
        f"{type(obj).__module__.rsplit('.', 1)[-1]}.{type(obj).__qualname__}")


class PropertyNames:
    """Gives a property class its short names

    A subclass defines each property under its full name (a method or a
    ``property``). Any other name is looked up when it is used
    (:func:`canonical`): the object's own shortcuts, the session's, the
    nomenclature's symbols, then the other spellings in :data:`NAMES`.
    A name the class defines itself is that attribute, whatever the
    nomenclature says. A subclass calls :meth:`_set_aliases` in its
    ``__init__`` with the ``aliases=`` its user gave.
    """

    _label = None  # how errors name the class, e.g. "realfluid.Properties"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _classes.append(cls)
        _record_sources(cls)

    def _sources_subject(self):
        """What ``kj.Sources()`` says a source was used for: the substance"""
        subject = self.__dict__.get("substance") or self.__dict__.get("name")
        return str(getattr(subject, "name", subject)) if subject else (
            self._label or type(self).__name__)

    def _sources_software(self, name):
        """The libraries (``kilojoule.references._sources.SOFTWARE``) that supplied
        property `name`"""
        return ()

    def _set_aliases(self, aliases):
        """Keep this object's own shortcuts, validated

        :param aliases: a dict of shortcut: full name (or ``None`` to
            remove a session shortcut for this object), or ``None``
        """
        self.__dict__["_aliases"] = _checked(aliases) if aliases else {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(f"{_label(self)!r} object has no attribute {name!r}")
        if _static(type(self), name) is not None:
            # a property whose code raised AttributeError: let that error show
            return object.__getattribute__(self, name)
        own = self.__dict__.get("_aliases") or {}
        target = canonical(name, own, _has(type(self)))
        if target is None:
            raise AttributeError(self._alias_unknown(name))
        if _static(type(self), target) is None:
            raise AttributeError(self._alias_missing(name, target))
        return getattr(self, target)

    def __setattr__(self, name, value):
        # ha.p = ... sets ha.pressure, where the class makes it settable
        if not name.startswith("_") and name not in self.__dict__ \
                and _static(type(self), name) is None:
            target = canonical(name, self.__dict__.get("_aliases") or {}, _has(type(self)))
            if target is not None and isinstance(_static(type(self), target), property):
                name = target
        object.__setattr__(self, name, value)

    def __dir__(self):
        names = super().__dir__()
        own = self.__dict__.get("_aliases") or {}
        has = _has(type(self))
        shortcuts = {**{short: name for short, name in _FIXED.items()},
                     **{short: name for name in has
                        for short in nomenclature.short_names(name)},
                     **_session, **own}
        return sorted({*names, *(s for s, n in shortcuts.items() if n in has)})

    def _alias_unknown(self, name):
        known = [n for n in dir(self) if not n.startswith("_")]
        close = difflib.get_close_matches(name, known, n=3)
        hint = (" Did you mean " + " or ".join(repr(c) for c in close) + "?") if close else ""
        return f"{_label(self)} has no property or attribute {name!r}.{hint}"

    def _alias_missing(self, name, target):
        what = _NAMES[target][0]
        if name == target:
            message = f"{_label(self)} has no {what} ({target})."
        else:
            message = f"{_label(self)} has no {what}, which {name!r} stands for ({target})."
        if target == "thermal_conductivity" and _static(type(self), "heat_capacity_ratio"):
            ratio = nomenclature.symbol("heat_capacity_ratio") or "heat_capacity_ratio"
            message += (f" For the ratio of specific heats, use {ratio} or heat_capacity_ratio: "
                        f"{name!r} is the thermal conductivity in kiloJoule's nomenclature. A "
                        f"course that writes {name} for the ratio sets heat_capacity_ratio = "
                        f"\"{name}\" under [nomenclature].")
        elif name in DEFAULTS and _session.get(name) == DEFAULTS[name]:
            message += f" kilojoule.aliases.set({name}=...) can make it stand for another property."
        return message
