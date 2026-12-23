"""
    solid
    ~~~~~
    Thermal properties of solids, from public data: thermal conductivity,
    specific heat, density, thermal diffusivity and emissivity of pure
    metals, engineering alloys, ceramics, glasses, polymers, composites,
    and building and insulation materials. A companion to
    :mod:`kilojoule.realfluid` and :mod:`kilojoule.idealgas` for
    heat-transfer problems::

        from kilojoule import solid
        from kilojoule.units import Quantity

        cu = solid.Properties("copper")
        T = Quantity(400, "K")
        cu.k(T)        # thermal conductivity
        cu.c_p(T)      # specific heat
        cu.rho()       # density near 25 degC
        cu.alpha(T)    # thermal diffusivity, k/(rho c_p)
        cu.emissivity(T)  # total hemispherical emissivity, ideal surface
        solid.materials()
        solid.materials("alloy")
        solid.Properties("corkboard").k(T)  # insulation, near room temperature

    A material is named in words, case, spaces and punctuation aside
    (``"copper"``, ``"aluminum oxide"``, ``"alumina"``, ``"SS 304"``,
    ``"6061-T6"``), or by its symbol or formula, written exactly (``"Cu"``,
    ``"Al2O3"``). ``solid.materials()`` lists the names.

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
    - Beryllium: conductivity, specific heat and density from the
      recommended tables of NASA CR-71699 (Touloukian, 1966), from
      0.1 K or 5 K to the melting point, with the density at 300 K.
    - Alloys: the recommended tables of NASA CR-71699 (Touloukian, 1966)
      for aluminum 2219-T852, 6061-T6 and 7075-T6, a dilute beryllium
      alloy, Inconel X-750,
      stainless steels 304 and 347, and Ti-5Al-2.5Sn, from 0.1 K or 1 K
      to the melting range, with their densities at 300 K; and for
      stainless steel 316, the fits of Argonne report ANL-75-55 (Kim,
      1975), from 300 K to 1700 K. Some of the report's values are
      extrapolated, estimated, or (specific heats at low temperatures)
      calculated from the Kopp-Neumann law; ``.source`` says which.
    - Low temperatures: the curve fits of NIST's cryogenic material
      properties database, from about 4 K to 300 K, for alloys kiloJoule
      has no other source for (aluminum 1100, 3003-F, 5083 and 6063-T5,
      stainless steel 310, nickel steels, Inconel 718, Invar, Ti-6Al-4V,
      Ti 15-3-3-3, cartridge brass, beryllium copper), polymers (nylon,
      Kapton, Teflon, PET) and G-10CR; and for "stainless steel 316,
      cryogenic", the same steel as "stainless steel 316" below 300 K.
      Most have no density yet.
    - Emissivity: the total hemispherical emissivity of ideal (clean,
      optically smooth) surfaces recommended in NASA CR-71699, Chapter
      III (DeWitt, Chua and Parrott, 1966), for aluminum, beryllium,
      chromium, copper, iron, nickel, niobium, tin, titanium, aluminum
      6061-T6 and 7075-T6, stainless steel 347, Inconel X-750, and the
      oxides of aluminum, magnesium and silicon (normal total, which the
      report treats as hemispherical), with a typical value for white
      beryllium oxide. Real surfaces, oxidized, rough or dirty, emit
      more, often several times as much. ``.source`` gives the
      uncertainty, and the temperatures where the report's curve is
      less certain.

    - Building and insulation materials, plastics and rubber: NIST
      Standard Reference Database 81, the guarded-hot-plate measurements
      NBS and NIST made from 1932 to 1983, mostly near 24 degC. For each
      material, kiloJoule takes a set of the database's records (one
      product type and range of density) and fits a straight line through
      them, or takes their mean where they don't show how k changes with
      temperature; the density is the specimens' mean. It holds only over
      the temperatures measured, and ``.source`` gives the records, their
      densities and their scatter about the fit. Real products vary more
      than one fit shows, with density, moisture and age. The database
      has no specific heats, so ``c_p`` and ``alpha`` raise
      :class:`~kilojoule.common.MissingPropertyError`.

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
from ._setup import session_unit_system
from .common import MissingPropertyError, preferred_units_from_type, input_units_from_type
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

    :param category: ``"metal"``, ``"alloy"``, ``"ceramic"``, ``"glass"``,
        ``"polymer"``, ``"composite"``, ``"insulation"`` or ``"building"`` to list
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

    def __init__(self, material, unit_system=None, aliases=None):
        self._set_aliases(aliases)
        unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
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
        property kiloJoule has for this material, keyed ``"k"``, ``"c_p"``,
        ``"rho"`` and ``"emissivity"``"""
        r = self._record
        found = {}
        if "conductivity" in r:
            found["k"] = _correlation("thermal conductivity", r["conductivity"])
        if "specific_heat" in r:
            found["c_p"] = _correlation("specific heat", r["specific_heat"])
        if "density" in r:
            rho = r["density"]
            found["rho"] = Correlation("density", _ref(rho["source"]), rho["where"],
                                       note="the same at every temperature")
        if "emissivity" in r:
            found["emissivity"] = _correlation("total hemispherical emissivity",
                                               r["emissivity"])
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

    #: the correlations each property needs, by full name
    _NEEDS = {"thermal_conductivity": ("k",), "isobaric_specific_heat": ("c_p",),
              "density": ("rho",), "specific_volume": ("rho",),
              "total_hemispherical_emissivity": ("emissivity",),
              "thermal_diffusivity": ("k", "c_p", "rho")}

    def _sources_for(self, name):
        """The correlations behind property `name`, for ``kj.Sources()``"""
        found = self.correlations
        return [(found[key].reference, key) for key in self._NEEDS.get(name, ()) if key in found]

    @property
    def source(self):
        """Where each property comes from, with its range of temperature"""
        found = self.correlations
        lines = [f"{self.name}: {self.description}"]
        for prop in ("k", "c_p", "rho", "emissivity"):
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
            T = Quantity(T, input_units_from_type("temperature", self.unit_system))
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

    def _property(self, prop, key, args, kwargs, units):
        """A tabulated or fitted property at the temperature given"""
        T = self._kelvin(args, kwargs)
        data = self._record[key]
        low, high = _limits(data)
        self._check_range(prop, T, low, high, _ref(data["source"]).short)
        return Quantity(_scalar(_evaluate(data, T), T), units)

    def thermal_conductivity(self, *args, **kwargs):
        """Thermal conductivity {also .k() and .conductivity()}

        :param T: temperature
        :returns: thermal conductivity as a dimensional quantity
        """
        if "conductivity" not in self._record:
            self._missing("thermal conductivity")
        k = self._property("k", "conductivity", args, kwargs, "W/m/K")
        return k.to(self._units("conductivity"))

    def isobaric_specific_heat(self, *args, **kwargs):
        """Specific heat {also .c_p(), .cp() and .c()}

        :param T: temperature
        :returns: specific heat as a dimensional quantity
        """
        if "specific_heat" not in self._record:
            self._missing("specific heat")
        cp = self._property("c_p", "specific_heat", args, kwargs, "J/kg/K")
        return cp.to(self._units("specific heat"))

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

    def total_hemispherical_emissivity(self, *args, **kwargs):
        """Total hemispherical emissivity of an ideal surface {also
        .emissivity() and .epsilon()}

        The value for a clean, optically smooth surface of the bulk
        material. Real surfaces (oxidized, rough, blasted, dirty) emit
        more, often several times as much; ``.source`` gives the
        uncertainty.

        :param T: temperature
        :returns: emissivity as a dimensionless quantity
        """
        if "emissivity" not in self._record:
            self._missing("emissivity")
        return self._property("emissivity", "emissivity", args, kwargs, "dimensionless")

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


def _limits(data):
    """The lowest and highest temperatures, in K, a property is known at"""
    if data["form"] == "table":
        return data["T"][0], data["T"][-1]
    if data["form"] == "nasa9":
        return data["T_low"], data["T_high"]
    return data["T_min"], data["T_max"]


def _evaluate(data, T):
    """A property in SI units (W/(m K), J/(kg K)) at temperatures T in K"""
    if data["form"] == "table":
        return np.interp(T, data["T"], data["values"])
    if data["form"] == "polynomial":
        return np.polynomial.polynomial.polyval(T, data["coefficients"])
    if data["form"] == "log10poly":
        return _log10poly(data["segments"], T)
    Ts = np.atleast_1d(T)
    cp = np.full(Ts.shape, np.nan)
    for i, (low, high, *a) in enumerate(data["fits"]):
        if i == 0:
            low = data["T_low"]
        use = np.isnan(cp) & (Ts >= low - 1e-9) & (Ts <= high + 1e-9)
        t = Ts[use]
        cp[use] = (a[0] / t**2 + a[1] / t + a[2] + a[3] * t + a[4] * t**2
                   + a[5] * t**3 + a[6] * t**4)
    value = R * cp / data["M"] * 1000  # J/(kg K)
    return value.reshape(T.shape) if T.ndim else value[0]


def _log10poly(segments, T):
    """log10 y = a + b x + ... + i x^8 with x = log10(T/K), from the first
    segment [T_low, T_high, a, ..., i] that covers each T"""
    Ts = np.atleast_1d(T)
    y = np.full(Ts.shape, np.nan)
    for low, high, *a in segments:
        use = np.isnan(y) & (Ts >= low - 1e-9) & (Ts <= high + 1e-9)
        y[use] = 10 ** np.polynomial.polynomial.polyval(np.log10(Ts[use]), a)
    return y.reshape(T.shape) if np.ndim(T) else y[0]


# How each flag on a table's rows reads in .source
_FLAGS = {"extrapolated": "extrapolated", "estimated": "estimated",
          "calculated": "calculated by the Kopp-Neumann law",
          "less_certain": "less certain (the dashed part of the source's curve)"}


def _correlation(quantity, data):
    """The Correlation behind one tabulated or fitted property"""
    low, high = _limits(data)
    if data["form"] == "table":
        notes = ["straight lines between its rows"]
        notes += [f"{text} {_rows(data[flag], data['T'])}"
                  for flag, text in _FLAGS.items() if flag in data]
        if data.get("note"):
            notes.append(data["note"])
        uncertainty = _uncertainty(data["uncertainty"], data["T"]) if "uncertainty" in data else ""
        return Correlation(quantity, _ref(data["source"]), data["where"], low, high,
                           uncertainty=uncertainty, note="; ".join(notes))
    if data["form"] in ("polynomial", "log10poly"):
        return Correlation(quantity, _ref(data["source"]), data["where"], low, high,
                           uncertainty=data.get("uncertainty", ""), note=data.get("note", ""))
    return Correlation(quantity, _ref(data["source"]), ", ".join(data["species"]), low, high,
                       note=data.get("check", ""))


def _rows(flagged, T):
    """Flagged rows of a table as runs: 'from 1 K to 300 K', 'at 1300 K',
    'from 1 K to 4 K and at 200 K'"""
    flagged, runs = set(flagged), []
    for t in T:
        if t not in flagged:
            continue
        if runs and runs[-1][1] == T[T.index(t) - 1]:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    parts = [f"at {a:g} K" if a == b else f"from {a:g} K to {b:g} K" for a, b in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _uncertainty(values, T):
    """'+/-0.02', or by temperature: '+/-0.01 from 50 K to 800 K and +/-0.02
    from 900 K to 1200 K'"""
    runs = []
    for t, u in zip(T, values):
        if runs and runs[-1][0] == u:
            runs[-1][2] = t
        else:
            runs.append([u, t, t])
    parts = [f"\u00b1{u:g}" + ("" if len(runs) == 1 else f" from {a:g} K to {b:g} K")
             for u, a, b in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _temperatures(values):
    return ", ".join(f"{v:g}" for v in values)
