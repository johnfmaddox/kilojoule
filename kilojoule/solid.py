"""
    solid
    ~~~~~
    Thermal properties of solids, from public data: thermal conductivity,
    specific heat, density and thermal diffusivity of pure metals,
    ceramics and glasses. A companion to :mod:`kilojoule.realfluid` and
    :mod:`kilojoule.idealgas` for heat-transfer problems::

        from kilojoule import solid
        from kilojoule.units import Quantity

        cu = solid.Properties("copper")
        T = Quantity(400, "K")
        cu.k(T)        # thermal conductivity
        cu.c_p(T)      # specific heat
        cu.rho()       # density near 25 degC
        cu.alpha(T)    # thermal diffusivity, k/(rho c_p)
        solid.materials()

    A material is named in words, case aside (``"copper"``,
    ``"aluminum oxide"``, ``"alumina"``), or by its symbol or formula,
    written exactly (``"Cu"``, ``"Al2O3"``). ``solid.materials()`` lists
    the names.

    Sources (``Properties(...).source`` gives a material's, and
    ``.references`` the :class:`~kilojoule.references.Reference` objects):

    - Thermal conductivity: the recommended values of NSRDS-NBS 8 (1966)
      and NSRDS-NBS 16 (1968), with straight lines between their rows.
      Some rows are values the reports extrapolated or estimated.
    - Specific heat: NASA's fits for the solid phases (NASA/TP-2002-211556),
      from 200 K where they agree with the NIST-JANAF tables there.
    - Density: X-ray densities from NBS Circular 539 (1953-55), at
      25-26 degC. Thermal expansion is neglected, as in textbook tables:
      the density is the same at every temperature.

    Temperatures outside a property's data raise ValueError, and a
    property without a public source raises
    :class:`~kilojoule.common.MissingPropertyError`.
"""

import difflib
import json
import re
from functools import lru_cache
from importlib import resources

import numpy as np

from .aliases import PropertyNames, keywords
from .common import MissingPropertyError, preferred_units_from_type
from .references import Correlation, get as _ref
from .units import Quantity

__all__ = ["Properties", "materials"]

R = 8.314472  # J/(mol K), the value NASA's fits use
_FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")


@lru_cache(maxsize=None)
def _data():
    path = resources.files("kilojoule").joinpath("solid_data", "solids.json")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _key(name):
    """A name with case, spaces and punctuation ignored"""
    return "".join(ch for ch in name.lower() if ch.isalnum())


@lru_cache(maxsize=None)
def _index():
    """({key: material}, {formula: material}): names and aliases in
    words match case-insensitively, symbols and formulas exactly."""
    by_key, by_formula = {}, {}
    for record in _data()["materials"]:
        for name in (record["name"], *record["aliases"]):
            if _FORMULA.match(name):
                by_formula[name] = record
            else:
                by_key[_key(name)] = record
    return by_key, by_formula


def _find(material):
    by_key, by_formula = _index()
    if not isinstance(material, str):
        raise TypeError(f"name a material with a string, not {material!r}")
    choices = _data()["ambiguous"].get(material) or _data()["ambiguous"].get(material.lower())
    if choices:
        raise ValueError(f"{material!r} could be any of " + ", ".join(repr(c) for c in choices)
                         + "; name one of them")
    if material in by_formula:
        return by_formula[material]
    if _key(material) in by_key:
        return by_key[_key(material)]
    same_letters = [f for f in by_formula if f.lower() == material.lower()]
    if same_letters:
        raise ValueError(f"kilojoule.solid has no material named {material!r}. Symbols and "
                         f"formulas are case-sensitive: did you mean {same_letters[0]!r}?")
    names = [n for r in _data()["materials"] for n in (r["name"], *r["aliases"])]
    lowered = {n.lower(): n for n in names}
    close = [lowered[c] for c in
             difflib.get_close_matches(material.lower(), list(lowered), n=3, cutoff=0.6)]
    hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
    raise ValueError(f"kilojoule.solid has no material named {material!r}.{hint} "
                     "solid.materials() lists them.")


def materials(category=None):
    """The names of the materials kilojoule.solid has

    :param category: ``"metal"``, ``"ceramic"`` or ``"glass"`` to list
        only those (Default value = None, for all)
    :returns: a list of names, each accepted by :class:`Properties`
    """
    records = _data()["materials"]
    if category is not None:
        categories = {r["category"] for r in records}
        if category not in categories:
            raise ValueError(f"category is one of {sorted(categories)}, not {category!r}")
    return [r["name"] for r in records if category in (None, r["category"])]


class Properties(PropertyNames):
    """Thermal properties of one solid material

    The methods are named in full (``thermal_conductivity``,
    ``isobaric_specific_heat``, ``density``, ``thermal_diffusivity``),
    with the short names of :mod:`kilojoule.aliases` (``k``, ``c_p``,
    ``rho``, ``alpha``). Each takes the temperature positionally, or as
    ``T=`` or ``temperature=``.

    :param material: a name from :func:`materials`, an alias such as
        ``"alumina"``, or a symbol or formula such as ``"Cu"``
    :param unit_system: units of the results, and of temperatures given
        as plain numbers: one of kilojoule's unit systems, e.g.
        ``"kSI_C"``, ``"kSI_K"``, ``"SI"``, ``"USCS_F"`` (Default value = "kSI_C")
    :param aliases: shortcuts for this object only (Default value = None)
    """

    _label = "solid.Properties"

    def __init__(self, material, unit_system="kSI_C", aliases=None):
        self._set_aliases(aliases)
        record = _find(material)
        self._record = record
        self.material = self.name = record["name"]
        self.category = record["category"]
        self.description = record["description"]
        self.unit_system = unit_system
        preferred_units_from_type("temperature", unit_system)  # an unknown system fails here

    def __repr__(self):
        return f"solid.Properties({self.name!r}, unit_system={self.unit_system!r})"

    @property
    def correlations(self):
        """The :class:`~kilojoule.references.Correlation` behind each
        property kiloJoule has for this material, keyed ``"k"``, ``"c_p"``
        and ``"rho"``"""
        r = self._record
        k = r["conductivity"]
        flagged = [f"{label} at {_temperatures(k[label])} K"
                   for label in ("extrapolated", "estimated") if label in k]
        found = {"k": Correlation(
            "thermal conductivity", _ref(k["source"]), k["where"], k["T"][0], k["T"][-1],
            note="; ".join(["straight lines between its rows", *flagged]))}
        if "specific_heat" in r:
            cp = r["specific_heat"]
            found["c_p"] = Correlation("specific heat", _ref(cp["source"]),
                                       ", ".join(cp["species"]), cp["T_low"], cp["T_high"],
                                       note=cp.get("check", ""))
        if "density" in r:
            rho = r["density"]
            found["rho"] = Correlation("density", _ref(rho["source"]), rho["where"],
                                       note="the same at every temperature")
        return found

    @property
    def references(self):
        """The sources of this material's properties, as
        :class:`~kilojoule.references.Reference` objects"""
        refs = []
        for corr in self.correlations.values():
            if corr.reference not in refs:
                refs.append(corr.reference)
        return refs

    @property
    def source(self):
        """Where each property comes from, with its range of temperature"""
        found = self.correlations
        lines = [f"{self.name}: {self.description}"]
        for prop in ("k", "c_p", "rho"):
            text = found[prop].citation if prop in found else "no public source in kiloJoule yet"
            lines.append(f"{prop}: {text}")
        if "note" in self._record:
            lines.append(self._record["note"])
        return "\n".join(lines)

    def _units(self, quantity_type):
        return preferred_units_from_type(quantity_type, self.unit_system)

    def _kelvin(self, args, kwargs, required=True):
        """The temperature given, as a float array in K; plain numbers are in
        the unit system's temperature unit"""
        kwargs = keywords(kwargs)
        given = list(args) + ([kwargs.pop("T")] if "T" in kwargs else [])
        if kwargs:
            raise TypeError(f"{self.name}: give the temperature only, not {', '.join(kwargs)}")
        if len(given) > 1:
            raise TypeError(f"{self.name}: give one temperature")
        if not given:
            if required:
                raise TypeError(f"{self.name}: give the temperature, e.g. .k(T)")
            return None
        T = given[0]
        if not isinstance(T, Quantity):
            T = Quantity(T, self._units("temperature"))
        return np.asarray(T.to("K").magnitude, dtype=float)

    def _check_range(self, prop, T, low, high, source):
        outside = (T < low - 1e-9) | (T > high + 1e-9)
        if np.any(outside):
            bad = T[outside] if T.ndim else T
            raise ValueError(
                f"{self.name}: {prop} is known from {low:g} K to {high:g} K ({source}), "
                f"not at {_temperatures(np.atleast_1d(bad))} K")

    def _missing(self, prop):
        raise MissingPropertyError(
            f"kilojoule.solid has no public data for the {prop} of {self.name} yet")

    def thermal_conductivity(self, *args, **kwargs):
        """Thermal conductivity {also .k() and .conductivity()}

        :param T: temperature
        :returns: thermal conductivity as a dimensional quantity
        """
        T = self._kelvin(args, kwargs)
        data = self._record["conductivity"]
        self._check_range("k", T, data["T"][0], data["T"][-1], _ref(data["source"]).short)
        value = np.interp(T, data["T"], data["k"])
        return Quantity(_scalar(value, T), "W/m/K").to(self._units("conductivity"))

    def isobaric_specific_heat(self, *args, **kwargs):
        """Specific heat {also .c_p(), .cp() and .c()}

        :param T: temperature
        :returns: specific heat as a dimensional quantity
        """
        if "specific_heat" not in self._record:
            self._missing("specific heat")
        T = self._kelvin(args, kwargs)
        data = self._record["specific_heat"]
        self._check_range("c_p", T, data["T_low"], data["T_high"], _ref(data["source"]).short)
        Ts = np.atleast_1d(T)
        cp = np.full(Ts.shape, np.nan)
        for i, (low, high, *a) in enumerate(data["fits"]):
            if i == 0:
                low = data["T_low"]
            use = np.isnan(cp) & (Ts >= low - 1e-9) & (Ts <= high + 1e-9)
            t = Ts[use]
            cp[use] = (a[0] / t**2 + a[1] / t + a[2] + a[3] * t + a[4] * t**2
                       + a[5] * t**3 + a[6] * t**4)
        value = R * cp / data["M"]  # J/(g K)
        value = value.reshape(T.shape) if T.ndim else value[0]
        return Quantity(value, "kJ/kg/K").to(self._units("specific heat"))

    def density(self, *args, **kwargs):
        """Density near 25 degC {also .rho()}

        Thermal expansion is neglected, as in textbook tables, so the
        value is the same at every temperature.

        :param T: ignored; accepted so that every property takes T (Default value = None)
        :returns: density as a dimensional quantity
        """
        self._kelvin(args, kwargs, required=False)
        if "density" not in self._record:
            self._missing("density")
        return Quantity(self._record["density"]["value"], "kg/m^3").to(self._units("density"))

    def thermal_diffusivity(self, *args, **kwargs):
        """Thermal diffusivity, k/(rho c_p) {also .alpha()}

        :param T: temperature
        :returns: thermal diffusivity as a dimensional quantity
        """
        k = self.thermal_conductivity(*args, **kwargs)
        cp = self.isobaric_specific_heat(*args, **kwargs)
        rho = self.density()
        units = "m^2/s" if self._units("density") == "kg/m^3" else "ft^2/hr"
        return (k / (rho * cp)).to(units)


def _scalar(value, T):
    return float(value) if np.ndim(T) == 0 else value


def _temperatures(values):
    return ", ".join(f"{v:g}" for v in values)
