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
    stand for them:

    - **Fixed short names** always mean the same property: ``T``, ``p``,
      ``rho``, ``h``, ``s``, ``c_p``, ``mu``, ``Pr``, ``heat_ratio``, ...
      (:data:`NAMES` lists them).
    - **Adjustable shortcuts** have a default that a notebook can change.
      By default ``k`` and ``conductivity`` are the thermal conductivity,
      ``gamma`` the ratio of specific heats, and ``emissivity`` and
      ``epsilon`` the total hemispherical emissivity, in every module
      (for a ``solid.Surface``, which has measured surfaces, they are
      the total normal emissivity)::

          from kilojoule import aliases, realfluid

          air = realfluid.Properties("Air")
          air.k(T=T, p=p)          # thermal conductivity
          air.gamma(T=T, p=p)      # ratio of specific heats

          aliases.set(conductivity="electrical_conductivity")  # for this session
          aliases.set(lam="thermal_conductivity")             # a new shortcut
          aliases.set(k=None)                                 # no shortcut k
          aliases.reset()                                     # kiloJoule's defaults

          # for one object only
          air = realfluid.Properties("Air", aliases={"k": "heat_capacity_ratio"})

    Keyword arguments take the full names too:
    ``water.specific_enthalpy(temperature=T, quality=0)`` is
    ``water.h(T=T, x=0)``.

    A shortcut changes which property a line computes, so a notebook
    sets its own: nothing applies one from a file by itself. (The
    ``setup()`` function planned in the roadmap will take them as an
    argument or from a profile the notebook names.)
"""

from __future__ import annotations

import difflib
import inspect
import keyword
from types import MappingProxyType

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

#: The adjustable shortcuts and the properties they stand for by default
DEFAULTS = MappingProxyType({
    "k": "thermal_conductivity",
    "conductivity": "thermal_conductivity",
    "gamma": "heat_capacity_ratio",
    "emissivity": "total_hemispherical_emissivity",
    "epsilon": "total_hemispherical_emissivity",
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

_session = dict(DEFAULTS)
_classes = []  # property classes, which get the fixed short names


def canonical(name: str, aliases: dict[str, str | None] | None = None) -> str | None:
    """The full name of the property that a name stands for

    :param name: a full name, a fixed short name or a shortcut
    :param aliases: a property object's own shortcuts, which come before
        the notebook's
    :returns: the full name, such as ``"thermal_conductivity"`` for
        ``"k"``, or ``None`` if the name stands for no property
    """
    if name in _NAMES:
        return name
    if name in _FIXED:
        return _FIXED[name]
    if aliases and name in aliases:
        return aliases[name]
    return _session.get(name)


def set(**shortcuts: str | None) -> None:  # noqa: A001 -- aliases.set(...) reads as intended
    """Set shortcuts for every property object in the notebook

    ``kj.aliases.set(conductivity="electrical_conductivity")`` makes
    ``conductivity`` the electrical conductivity, and
    ``kj.aliases.set(k=None)`` removes the shortcut ``k``. A shortcut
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
    """Put kiloJoule's own shortcuts back (:data:`DEFAULTS`)"""
    _session.clear()
    _session.update(DEFAULTS)


def current() -> dict[str, str]:
    """The shortcuts in effect in the notebook

    :returns: each shortcut's full name, by shortcut
    """
    return dict(_session)


def keywords(kwargs):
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
        short = _KEYWORDS.get(key, key)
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
            if name in _FIXED:
                hint = f" Give the full name: {_FIXED[name]!r}."
            elif name in _session:
                hint = f" Give the full name: {_session[name]!r}."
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
    for ``kj.Sources()`` (feature 19). A class says where a property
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
    """Gives a property class its fixed short names and shortcuts

    A subclass defines each property under its full name (a method or a
    ``property``). The fixed short names in :data:`NAMES` become class
    attributes for the same method, and shortcuts are looked up when an
    attribute isn't found. A subclass calls :meth:`_set_aliases` in its
    ``__init__`` with the ``aliases=`` its user gave.
    """

    _label = None  # how errors name the class, e.g. "realfluid.Properties"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _classes.append(cls)
        _record_sources(cls)
        for name, (_, shorts) in _NAMES.items():
            attribute = _static(cls, name)
            if attribute is None:
                continue
            for short in shorts:
                if _static(cls, short) is None:
                    setattr(cls, short, attribute)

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
        if name in _NAMES or name in _FIXED:
            target = name if name in _NAMES else _FIXED[name]
        else:
            target = own[name] if name in own else _session.get(name)
        if target is None:
            raise AttributeError(self._alias_unknown(name))
        if _static(type(self), target) is None:
            raise AttributeError(self._alias_missing(name, target))
        return getattr(self, target)

    def __dir__(self):
        names = super().__dir__()
        own = self.__dict__.get("_aliases") or {}
        shortcuts = {**_session, **own}
        return sorted({*names, *(s for s, n in shortcuts.items()
                                 if n is not None and _static(type(self), n) is not None)})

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
            message += (f" For the ratio of specific heats, use gamma or heat_capacity_ratio: "
                        f"{name!r} is the thermal conductivity in every kiloJoule module.")
        elif name in DEFAULTS and _session.get(name) == DEFAULTS[name]:
            message += f" kilojoule.aliases.set({name}=...) can make it stand for another property."
        return message
