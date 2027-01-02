"""
    solid
    ~~~~~
    Properties of solids, from public data: thermal conductivity,
    specific heat, density, thermal diffusivity and emissivity of pure
    metals, engineering alloys, ceramics, glasses, polymers, composites,
    woods, and building and insulation materials; and the emissivity and
    solar absorptivity of real surfaces. A companion to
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
        steel = solid.Properties("alloy steel 4130")
        steel.E()      # modulus of elasticity, at room temperature
        steel.S_y()    # yield strength, a minimum for design
        solid.materials()
        solid.materials("alloy")
        solid.Properties("corkboard").k(T)  # insulation, near room temperature

        paint = solid.Surface("Z-93")  # a real surface: paint, oxide, finish
        paint.emissivity(T)            # total normal emissivity
        paint.solar_absorptivity()     # also paint.alpha_s()
        solid.surfaces()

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
      stainless steel 310, nickel steels, Invar, Ti 15-3-3-3, cartridge
      brass), polymers (nylon, Kapton, Teflon, PET) and G-10CR; and for
      "stainless steel 316, cryogenic", "Inconel 718, cryogenic",
      "Ti-6Al-4V, cryogenic" and "beryllium copper, cryogenic", the same
      alloys as the entries without "cryogenic", which have other
      sources. Most have no density yet.
    - More alloys: MIL-HDBK-5J (2003), whose curves kiloJoule reads into
      tables, for AISI 4130 and 4340, stainless steels 17-4PH and 301,
      aluminum 2024 and 5052, magnesium AZ31B, Inconel 600, 625 and 718,
      Hastelloy X, Ti-6Al-4V, beryllium copper and manganese bronze.
    - Carbon steels (1010, 1020, A36): NIST NCSTAR 1-3E's equations, the
      conductivity from a composition kiloJoule assumes for the grade.
      Wrought iron, gray cast iron and a high-carbon steel: Shelton's
      measurements (NBS, 1934) from 100 degC to 500 degC.
    - Stiffness and strength at room temperature: MIL-HDBK-5J's design
      tables for alloys and beryllium, one product form of each, with
      minimum strengths; NIST NCSTAR 1-3D for the elastic constants of
      carbon steel and A36's minimum yield strength; and the Wood
      Handbook's averages for clear wood at 12 % moisture. ``.source``
      says which form and which kind of value.
    - Graphite (ATJ and pyrolytic): NSRDS-NBS 16 and NASA's specific heat.
      Ice: the fits of CRREL Report 81-10 (Yen, 1981). Silicon's
      conductivity is Ames Laboratory's (IS-835, 1963), from 615 K to
      1100 K only.
    - Specific heats NASA has no fit for: USGS Bulletin 2131 (1995) for
      gold, platinum, diamond and thorium dioxide, and the NIST-JANAF
      tables for fused quartz and silicon.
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
      has no specific heats: for most of these materials they are the
      rounded values of NBSIR 85-3223 (Gross, 1985), some for a similar
      product, as ``.source`` says. For the rest ``c_p`` and ``alpha``
      raise :class:`~kilojoule.common.MissingPropertyError`.
    - Woods by species: the Wood Handbook's equations (FPL-GTR-282, ch.
      4, 2021) at 12% moisture, with heat flow across the grain.
    - Brick, window glass, boards, solid PVC and polystyrene: NBSIR
      85-3223. A single value given at room temperature is used from
      0 degC to 50 degC.
    - Real surfaces (:class:`Surface`): NASA RP-1121 (Henninger, 1984)
      for paints, coatings, anodized aluminum and metal finishes, NBSIR
      85-3223 for building surfaces, and Wade (NASA, 1959) for oxidized
      high-temperature alloys.

    Temperatures outside a property's data raise ValueError, and a
    property without a public source raises
    :class:`~kilojoule.common.MissingPropertyError`.
"""

from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from importlib import resources

import numpy as np

from .aliases import PropertyNames, keywords
from ._setup import session_unit_system
from .common import MissingPropertyError, preferred_units_from_type, input_units_from_type
from .references import Correlation, Reference, get as _ref
from .units import Quantity

__all__ = ["Properties", "Surface", "materials", "surfaces"]

R = 8.314472  # J/(mol K), the value NASA's fits use
_FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")


@lru_cache(maxsize=None)
def _data(kind="solids"):
    path = resources.files("kilojoule").joinpath("solid_data", f"{kind}.json")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _key(name):
    """A name with case, spaces and punctuation ignored"""
    return "".join(ch for ch in name.lower() if ch.isalnum())


@lru_cache(maxsize=None)
def _index(kind="solids"):
    """({key: record}, {formula: record}) of the materials, or with
    kind="surfaces" the surfaces: names and aliases in words match
    case-insensitively, symbols and formulas exactly."""
    by_key, by_formula = {}, {}
    for record in _data(kind)[_KINDS[kind][0]]:
        for name in (record["name"], *record["aliases"]):
            if _FORMULA.match(name):
                by_formula[name] = record
            else:
                by_key[_key(name)] = record
    return by_key, by_formula


# data file: (its list of records, what one is, the function that lists them)
_KINDS = {"solids": ("materials", "material", "materials"),
          "surfaces": ("surfaces", "surface", "surfaces")}


def _find(name, kind="solids"):
    records, what, listing = _KINDS[kind]
    by_key, by_formula = _index(kind)
    if not isinstance(name, str):
        raise TypeError(f"name a {what} with a string, not {name!r}")
    ambiguous = _data(kind)["ambiguous"]
    choices = ambiguous.get(name) or ambiguous.get(name.lower())
    if choices:
        raise ValueError(f"{name!r} could be any of " + ", ".join(repr(c) for c in choices)
                         + "; name one of them")
    if name in by_formula:
        return by_formula[name]
    if _key(name) in by_key:
        return by_key[_key(name)]
    same_letters = [f for f in by_formula if f.lower() == name.lower()]
    if same_letters:
        raise ValueError(f"kilojoule.solid has no {what} named {name!r}. Symbols and "
                         f"formulas are case-sensitive: did you mean {same_letters[0]!r}?")
    names = [n for r in _data(kind)[records] for n in (r["name"], *r["aliases"])]
    lowered = {n.lower(): n for n in names}
    close = [lowered[c] for c in
             difflib.get_close_matches(name.lower(), list(lowered), n=3, cutoff=0.6)]
    hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
    raise ValueError(f"kilojoule.solid has no {what} named {name!r}.{hint} "
                     f"solid.{listing}() lists them.")


def materials(category: str | None = None) -> list[str]:
    """The names of the solid materials there are::

        kj.solid.materials()              # all 158: 'aluminum', 'copper', 'gold', ...
        kj.solid.materials("insulation")  # 'glass fiber batt', ..., 'corkboard', ...
        cork = kj.solid.Properties("corkboard")   # a name opens its properties
        cork.thermal_conductivity(Quantity(24, "degC"))   # 0.0407 W/(m K)

    :param category: one kind only: ``"metal"``, ``"alloy"``,
        ``"ceramic"``, ``"glass"``, ``"polymer"``, ``"composite"``,
        ``"insulation"`` or ``"building"`` (default: every kind)
    :returns: the names, each of which :class:`Properties` opens
    """
    return _names("solids", category)


def surfaces(category: str | None = None) -> list[str]:
    """The names of the real surfaces there are::

        kj.solid.surfaces()                  # all 62: paints, coatings, metals, ...
        kj.solid.surfaces("oxidized metal")  # 'aluminum, oxidized', 'steel, oxidized', ...
        steel = kj.solid.Surface("steel, oxidized")   # a name opens its properties
        steel.total_normal_emissivity()      # 0.95

    :param category: one kind only: ``"paint"``, ``"coating"``,
        ``"metal"``, ``"oxidized metal"`` or ``"building"`` (default:
        every kind)
    :returns: the names, each of which :class:`Surface` opens
    """
    return _names("surfaces", category)


def _names(kind, category):
    records = _data(kind)[_KINDS[kind][0]]
    if category is not None:
        categories = {r["category"] for r in records}
        if category not in categories:
            raise ValueError(f"category is one of {sorted(categories)}, not {category!r}")
    return [r["name"] for r in records if category in (None, r["category"])]


class _Temperature:
    """What :class:`Properties` and :class:`Surface` share: their units, the
    temperature they are given, and the range it must be in"""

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


class Properties(_Temperature, PropertyNames):
    """The properties of a solid material::

        copper = kj.solid.Properties("copper")
        k_1 = copper.k(T_1)

        steel = kj.solid.Properties("alloy steel 4130")
        E_steel = steel.E()
        S_y = steel.S_y()

    Each property is a method named in full (``thermal_conductivity``,
    ``isobaric_specific_heat``, ``density``, ``thermal_diffusivity``),
    with short names for it (``k``, ``c_p``, ``rho``, ``alpha``). Each
    takes the temperature, by itself or as ``T=``.

    The stiffness and the strengths (``modulus_of_elasticity``,
    ``shear_modulus``, ``poisson_ratio``, ``yield_strength``,
    ``ultimate_strength``, ``shear_strength`` and, for wood,
    ``modulus_of_rupture`` and ``compressive_strength``; ``E``, ``G``,
    ``nu``, ``S_y``, ``S_ut``, ``S_us``, ``S_r`` and ``S_uc``) are for
    room temperature and take nothing. A metal's strengths are minimums
    for design, lower than the typical values many textbooks give.

    :param material: a name from :func:`materials`; another name for one,
        such as ``"alumina"``; or a symbol or formula, such as ``"Cu"``
    :param unit_system: the unit system its values come in, and in which
        a plain number given for a temperature is read, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in °C if that hasn't run)
    :param aliases: shortcuts for this object only, such as
        ``{"lam": "thermal_conductivity"}``
    """

    _label = "solid.Properties"

    def __init__(self, material: str, unit_system: str | None = None,
                 aliases: dict[str, str | None] | None = None) -> None:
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
    def correlations(self) -> dict[str, Correlation]:
        """How each of this material's properties is computed, and from
        which source

        :returns: a correlation for each property there is, by ``"k"``,
            ``"c_p"``, ``"rho"``, ``"emissivity"``, ``"elastic"`` (E, G and
            Poisson's ratio) and ``"strength"``
        """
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
        m = self._mechanical_record
        if m:
            where = f"{m['where']}, for {m['product']}"
            found["elastic"] = Correlation("elastic constants", _ref(m["source"]), where,
                                           note="at room temperature")
            if any(key.startswith("S_") for key in m):
                found["strength"] = Correlation("strengths", _ref(m["source"]), where,
                                                note=f"at room temperature; {m['meaning']}")
        return found

    @property
    def _mechanical_record(self):
        return _data("mechanical")["materials"].get(self.name, {})

    @property
    def references(self) -> list[Reference]:
        """The papers and handbooks this material's properties come from"""
        refs = []
        for corr in self.correlations.values():
            if corr.reference not in refs:
                refs.append(corr.reference)
        return refs

    #: the correlations each property needs, by full name
    _NEEDS = {"thermal_conductivity": ("k",), "isobaric_specific_heat": ("c_p",),
              "density": ("rho",), "specific_volume": ("rho",),
              "total_hemispherical_emissivity": ("emissivity",),
              "thermal_diffusivity": ("k", "c_p", "rho"),
              "modulus_of_elasticity": ("elastic",), "shear_modulus": ("elastic",),
              "poisson_ratio": ("elastic",), "yield_strength": ("strength",),
              "ultimate_strength": ("strength",), "shear_strength": ("strength",),
              "modulus_of_rupture": ("strength",), "compressive_strength": ("strength",)}

    def _sources_for(self, name):
        """The correlations behind property `name`, for ``kj.Sources()``"""
        found = self.correlations
        return [(found[key].reference, key) for key in self._NEEDS.get(name, ()) if key in found]

    def _sources_software(self, name):
        # a density, a modulus or a strength is one number
        return () if self._NEEDS.get(name) in (("rho",), ("elastic",), ("strength",)) else ("NumPy",)

    @property
    def source(self) -> str:
        """Where each property comes from, with the range of temperature
        it's known over, as text to print"""
        found = self.correlations
        lines = [f"{self.name}: {self.description}"]
        for prop in ("k", "c_p", "rho", "emissivity"):
            text = found[prop].citation if prop in found else "no public source in kiloJoule yet"
            lines.append(f"{prop}: {text}")
        for prop, label in (("elastic", "E, G, nu"), ("strength", "strengths")):
            if prop in found:
                lines.append(f"{label}: {found[prop].citation}")
        if "note" in self._record:
            lines.append(self._record["note"])
        return "\n".join(lines)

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

    def thermal_conductivity(self, *args: Quantity | float,
                             **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """The thermal conductivity at a temperature; also ``k`` and
        ``conductivity``::

            copper = kj.solid.Properties("copper")
            T_1 = Quantity(400, "K")
            k_1 = copper.thermal_conductivity(T_1)   # 392 W/(m K)
            k_1 = copper.k(T=T_1)                    # the same, by its short name

        :param *args: the temperature: a quantity, or a number in the
            object's temperature unit
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the thermal conductivity
        :raises ValueError: for a temperature outside the range the
            property is known over
        """
        if "conductivity" not in self._record:
            self._missing("thermal conductivity")
        k = self._property("k", "conductivity", args, kwargs, "W/m/K")
        return k.to(self._units("conductivity"))

    def isobaric_specific_heat(self, *args: Quantity | float, **kwargs: Quantity | float) -> Quantity:
        """The specific heat at a temperature; also ``c_p``, ``cp`` and
        ``c``::

            copper = kj.solid.Properties("copper")
            T_1 = Quantity(400, "K")
            c_1 = copper.isobaric_specific_heat(T_1)   # 399 J/(kg K), with SI units
            c_1 = copper.c_p(T_1)                      # the same, by its short name

        :param *args: the temperature: a quantity, or a number in the
            object's temperature unit
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the specific heat
        :raises ValueError: for a temperature outside the range the
            property is known over
        """
        if "specific_heat" not in self._record:
            self._missing("specific heat")
        cp = self._property("c_p", "specific_heat", args, kwargs, "J/kg/K")
        return cp.to(self._units("specific heat"))

    def density(self, *args: Quantity | float, **kwargs: Quantity | float) -> Quantity:
        """The density near 25 °C; also ``rho``::

            copper = kj.solid.Properties("copper")
            rho = copper.density()   # 8932 kg/m^3
            rho = copper.rho()       # the same, by its short name

        Thermal expansion is neglected, as textbook tables neglect it, so
        the value is the same at every temperature.

        :param *args: a temperature, which is ignored: it's taken so that
            every property can be given one
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the density
        """
        self._kelvin(args, kwargs, required=False)
        if "density" not in self._record:
            self._missing("density")
        return Quantity(self._record["density"]["value"], "kg/m^3").to(self._units("density"))

    def total_hemispherical_emissivity(self, *args: Quantity | float, **kwargs: Quantity | float) -> Quantity:
        """The total hemispherical emissivity of an ideal surface of the
        material, at a temperature; also ``emissivity`` and ``epsilon``::

            copper = kj.solid.Properties("copper")
            T_1 = Quantity(400, "K")
            epsilon = copper.total_hemispherical_emissivity(T_1)   # 0.035, polished
            epsilon = copper.emissivity(T_1)           # the same, by a short name

        The value is for a clean, optically smooth surface of the bulk
        material. A real surface (oxidized, rough, blasted, dirty) emits
        more, often several times as much: see :class:`Surface`.
        ``source`` gives the uncertainty.

        :param *args: the temperature: a quantity, or a number in the
            object's temperature unit
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the emissivity, a number with no units
        :raises ValueError: for a temperature outside the range the
            property is known over
        """
        if "emissivity" not in self._record:
            self._missing("emissivity")
        return self._property("emissivity", "emissivity", args, kwargs, "dimensionless")

    def thermal_diffusivity(self, *args: Quantity | float, **kwargs: Quantity | float) -> Quantity:
        """The thermal diffusivity, k/(ρ c_p), at a temperature; also
        ``alpha``::

            copper = kj.solid.Properties("copper")
            T_1 = Quantity(400, "K")
            alpha = copper.thermal_diffusivity(T_1)   # 1.10e-4 m^2/s
            alpha = copper.alpha(T_1)                 # the same, by its short name

        :param *args: the temperature: a quantity, or a number in the
            object's temperature unit
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the thermal diffusivity
        :raises ValueError: for a temperature outside the range the
            property is known over
        """
        k = self.thermal_conductivity(*args, **kwargs)
        cp = self.isobaric_specific_heat(*args, **kwargs)
        rho = self.density()
        units = "m^2/s" if self._units("density") == "kg/m^3" else "ft^2/hr"
        return (k / (rho * cp)).to(units)

    def _mechanical(self, prop, key):
        """A modulus or a strength, in MPa or GPa, or ksi"""
        record = self._mechanical_record
        if key not in record:
            self._missing(prop)
        english = self.unit_system.startswith("USCS")
        units = "ksi" if english else "GPa" if key in ("E", "G") else "MPa"
        return Quantity(record[key], "MPa").to(units)

    def modulus_of_elasticity(self) -> Quantity:
        """The modulus of elasticity (Young's modulus) in tension at room
        temperature; also ``E``

        For wood it is along the grain, from a bending test.

        :returns: the modulus of elasticity
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("modulus of elasticity", "E")

    def shear_modulus(self) -> Quantity:
        """The shear modulus at room temperature; also ``G``

        :returns: the shear modulus
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("shear modulus", "G")

    def yield_strength(self) -> Quantity:
        """The yield strength in tension at room temperature; also ``S_y``

        It is a minimum for design, for the product form ``source`` names.
        Typical values, which many textbooks give, are higher.

        :returns: the yield strength
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("yield strength", "S_y")

    def ultimate_strength(self) -> Quantity:
        """The ultimate strength in tension at room temperature; also
        ``S_ut``

        It is a minimum for design, for the product form ``source`` names.
        Typical values, which many textbooks give, are higher.

        :returns: the ultimate strength
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("ultimate strength", "S_ut")

    def shear_strength(self) -> Quantity:
        """The ultimate strength in shear at room temperature; also
        ``S_us``

        For a metal it is a minimum for design. For wood it is along the
        grain, an average of clear specimens.

        :returns: the shear strength
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("shear strength", "S_us")

    def modulus_of_rupture(self) -> Quantity:
        """The modulus of rupture of a wood, its largest bending stress at
        failure; also ``S_r``

        It is an average of small clear specimens at 12 % moisture. Lumber
        with knots is weaker.

        :returns: the modulus of rupture
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("modulus of rupture", "S_r")

    def compressive_strength(self) -> Quantity:
        """The strength of a wood in compression along the grain; also
        ``S_uc``

        It is an average of small clear specimens at 12 % moisture. Lumber
        with knots is weaker.

        :returns: the compressive strength
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        return self._mechanical("compressive strength", "S_c")

    def poisson_ratio(self) -> Quantity:
        """Poisson's ratio at room temperature; also ``nu``

        :returns: Poisson's ratio, a number with no units
        :raises MissingPropertyError: for a material with no public value
            in kiloJoule yet
        """
        record = self._mechanical_record
        if "nu" not in record:
            self._missing("Poisson's ratio")
        return Quantity(record["nu"], "dimensionless")


class Surface(_Temperature, PropertyNames):
    """The radiative properties of a real surface: a paint or a coating; a
    finished, tarnished or oxidized metal; a building material::

        paint = kj.solid.Surface("black paint, Parsons")
        epsilon = paint.emissivity()

    ``emissivity`` (also ``epsilon``) is the total normal emissivity, as
    the sources measured it, and ``solar_absorptivity`` (also
    ``alpha_s``) is the fraction of sunlight absorbed. The hemispherical
    emissivity a heat balance needs is close to the normal one: a few
    percent lower for paints and other nonmetals, and up to about 30%
    higher for bright metals. For a clean, smooth surface of a bulk
    metal, use ``kj.solid.Properties(...).emissivity``.

    :param surface: a name from :func:`surfaces`, or another name for
        one, such as ``"A-276"``
    :param unit_system: the unit system its values come in, and in which
        a plain number given for a temperature is read, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in °C if that hasn't run)
    :param aliases: shortcuts for this object only, such as
        ``{"lam": "thermal_conductivity"}``
    """

    _label = "solid.Surface"

    def __init__(self, surface: str, unit_system: str | None = None,
                 aliases: dict[str, str | None] | None = None) -> None:
        self._set_aliases({"emissivity": "total_normal_emissivity",
                           "epsilon": "total_normal_emissivity", **(aliases or {})})
        unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
        record = _find(surface, "surfaces")
        self._record = record
        self.name = record["name"]
        self.category = record["category"]
        self.description = record["description"]
        self.unit_system = unit_system
        preferred_units_from_type("temperature", unit_system)  # an unknown system fails here

    def __repr__(self):
        return f"solid.Surface({self.name!r}, unit_system={self.unit_system!r})"

    @property
    def correlations(self) -> dict[str, Correlation]:
        """How each of this surface's properties is known, and from which
        source

        :returns: a correlation for each, by ``"emissivity"`` and
            ``"solar_absorptivity"``
        """
        r = self._record
        reference = _ref(r["source"])
        found = {"emissivity": Correlation("total normal emissivity", reference, r["where"],
                                           r["T_min"], r["T_max"], note=r["note"])}
        if "solar_absorptivity" in r:
            found["solar_absorptivity"] = Correlation("solar absorptivity", reference, r["where"])
        return found

    @property
    def references(self) -> list[Reference]:
        """The source this surface's properties come from, in a list"""
        return [_ref(self._record["source"])]

    def _sources_for(self, name):
        """The correlations behind property `name`, for ``kj.Sources()``"""
        key = {"total_normal_emissivity": "emissivity"}.get(name, name)
        found = self.correlations
        return [(found[key].reference, key)] if key in found else []

    @property
    def source(self) -> str:
        """Where the values come from, with the range of temperature
        they're known over, as text to print"""
        found = self.correlations
        lines = [f"{self.name}: {self.description}"]
        for prop in ("emissivity", "solar_absorptivity"):
            text = found[prop].citation if prop in found else "no public source in kiloJoule yet"
            lines.append(f"{prop}: {text}")
        return "\n".join(lines)

    def total_normal_emissivity(self, *args: Quantity | float, **kwargs: Quantity | float) -> Quantity:
        """The total normal emissivity; also ``emissivity`` and
        ``epsilon``::

            paint = kj.solid.Surface("black paint, Parsons")
            epsilon = paint.total_normal_emissivity()   # 0.91
            epsilon = paint.emissivity(Quantity(300, "K"))   # the same, and 300 K is in its range

        It's one value over the range of temperature ``source`` gives.

        :param *args: the surface's temperature, to have it checked
            against that range (default: no check)
        :param **kwargs: the temperature by name, ``T=`` or
            ``temperature=``, in place of `*args`
        :returns: the emissivity, a number with no units
        :raises ValueError: for a temperature outside that range
        """
        T = self._kelvin(args, kwargs, required=False)
        r = self._record
        if T is not None:
            self._check_range("emissivity", T, r["T_min"], r["T_max"], _ref(r["source"]).short)
        value = r["emissivity"]
        return Quantity(np.full(T.shape, value) if np.ndim(T) else value, "dimensionless")

    def solar_absorptivity(self) -> Quantity:
        """The solar absorptivity: the fraction of the sun's radiation the
        surface absorbs, whatever its temperature; also ``alpha_s``::

            paint = kj.solid.Surface("white paint, Z-93")
            alpha_s = paint.solar_absorptivity()   # 0.17: it absorbs 17% of the sunlight
            alpha_s = paint.alpha_s()              # the same, by its short name

        :returns: the absorptivity, a number with no units
        """
        if "solar_absorptivity" not in self._record:
            raise MissingPropertyError(
                f"kilojoule.solid has no public data for the solar absorptivity of {self.name} yet")
        return Quantity(self._record["solar_absorptivity"], "dimensionless")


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
