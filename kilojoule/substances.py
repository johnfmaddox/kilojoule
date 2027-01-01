"""
    substances
    ~~~~~~~~~~
    kiloJoule's substance registry: one entry per substance, shared by
    every property module, with its names, identifiers, the key each data
    source uses for it, and its constants::

        from kilojoule import substances

        propylene = substances.get("propylene")
        substances.get("C3H6")            # the default isomer, with a warning
        substances.get("115-07-1")        # a CAS number, InChI or InChIKey
        propylene.M                       # 42.08 kg/kmol
        propylene.ho_f_molar              # 20,000 kJ/kmol, the gas at 25 degC
        substances.search("butene")

    A substance is written as:

    - a **name**, matched whatever its case, and with spaces, hyphens and
      underscores left out: ``"carbon dioxide"``, ``"Carbon_Dioxide"`` and
      CoolProp's ``"CarbonDioxide"`` are one name. A name never warns.
    - a **formula**, matched case-sensitively (``"CO"`` is carbon
      monoxide, ``"Co"`` cobalt) in any order or grouping (``"CH3CH2OH"``
      is ``"C2H6O"``). Ions end in their charge (``"O2-"``, ``"Ar+"``).
      Where several substances share the formula, it gives the default
      listed in ``docs/substances.md`` and warns with
      :class:`~kilojoule.common.AmbiguousSubstanceWarning`, every time,
      unless ``params["properties.warn_ambiguous"]`` is False.
    - a **source's key**, exactly: a NASA species name (``"C4H10,isobutane"``,
      NASA's structural formulas such as ``"CH3OCH3"``) or a CoolProp fluid
      name (``"IsoButane"``).
    - a **CAS number, InChI or InChIKey**, exactly.

    Anything else raises :class:`UnknownSubstanceError`, a ValueError,
    with the closest names.

    The registry is built offline by ``tools/build_substances.py`` from
    CoolProp's fluids, the NASA Glenn thermodynamic database and the
    combustion tables' substances, and ships as
    ``kilojoule/substance_data/substances.json``. See ``docs/substances.md``.
"""

from __future__ import annotations

import difflib
import functools
import json
import re
import warnings
from importlib import resources
from types import MappingProxyType
from typing import NamedTuple, TYPE_CHECKING
from collections.abc import Mapping

from .common import AmbiguousSubstanceWarning, MissingPropertyError
from .units import Quantity, with_substance

if TYPE_CHECKING:
    from .mixtures import Mixture

__all__ = ["Substance", "Formation", "UnknownSubstanceError", "get", "search", "all_substances",
           "defaults", "isomers", "normalize", "parse_formula", "hill", "declare", "declared"]


class UnknownSubstanceError(ValueError):
    """Raised when a name, formula or identifier matches no substance in the
    registry. The message suggests the closest names."""


class Formation(NamedTuple):
    """A phase's enthalpy and Gibbs function of formation and absolute
    entropy at 25 degC and 1 bar; None where the sources have none"""

    ho_f_molar: Quantity
    go_f_molar: Quantity | None
    so_molar: Quantity | None


def normalize(name: str) -> str:
    """A name as the registry matches it: case, spaces, underscores and
    hyphens aside"""
    return re.sub(r"[\s_\-]+", "", name).casefold()


_FORMULA_PART = re.compile(r"([A-Z][a-z]?|\(|\))(\d+(?:\.\d+)?)?")
_ELEMENTS = frozenset("""
    H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
    Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
    Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po
    At Rn Fr Ra Ac Th Pa U Np Pu D""".split())


def _composition(formula):
    stack, position = [{}], 0
    for match in _FORMULA_PART.finditer(formula):
        if match.start() != position:
            return None
        position = match.end()
        token, count = match.group(1), float(match.group(2) or 1)
        if token == "(":
            if match.group(2):
                return None
            stack.append({})
        elif token == ")":
            if len(stack) == 1:
                return None
            for element, n in stack.pop().items():
                stack[-1][element] = stack[-1].get(element, 0) + n * count
        else:
            stack[-1][token] = stack[-1].get(token, 0) + count
    if position != len(formula) or len(stack) != 1 or not stack[0]:
        return None
    return {element: round(n, 6) for element, n in stack[0].items()}


def parse_formula(text: str) -> tuple[dict[str, float], int] | None:
    """The composition and charge a formula stands for

    :param text: e.g. ``"C2H5OH"``, ``"(CH3)2CO"``, ``"O2-"``, ``"Ar+"``, ``"e-"``
    :returns: ``(composition, charge)``, e.g. ``({"C": 2.0, "H": 6.0, "O": 1.0}, 0)``,
        or None if the text isn't a formula of known elements
    """
    if text == "e-":
        return {}, -1
    match = re.fullmatch(r"(.+?)([+-]+|[+-]\d)?", text)
    if match is None:
        return None
    composition = _composition(match.group(1))
    if composition is None or not set(composition) <= _ELEMENTS:
        return None
    sign = match.group(2) or ""
    if sign[1:].isdigit():
        charge = int(sign[1:]) * (1 if sign[0] == "+" else -1)
    else:
        charge = sign.count("+") - sign.count("-")
    return composition, charge


def _key(composition, charge=0):
    return tuple(sorted((e, round(n, 6)) for e, n in composition.items())), charge


def _count(n):
    return "" if n == 1 else (f"{n:g}" if n != int(n) else str(int(n)))


def hill(composition: Mapping, charge: int = 0) -> str:
    """A composition's Hill formula: C, then H, then the other elements
    alphabetically; with no carbon, every element alphabetically"""
    if not composition and charge == -1:
        return "e-"
    order = sorted(composition)
    if "C" in composition:
        order = ["C"] + (["H"] if "H" in composition else []) + [
            e for e in order if e not in ("C", "H")]
    text = "".join(f"{e}{_count(composition[e])}" for e in order)
    if charge:
        sign = "+" if charge > 0 else "-"
        text += sign if abs(charge) == 1 else f"{sign}{abs(charge)}"
    return text


class Substance:
    """A substance kiloJoule knows, with its names and its constants::

        from kilojoule import substances

        propylene = substances.get("propylene")
        propylene.formula      # 'C3H6'
        propylene.synonyms     # ('R1270', 'propene')
        propylene.M            # 42.08 kg_C3H6/kmol_C3H6, its molar mass
        propylene.LHV          # 45770 kJ/kg_C3H6, its lower heating value
        propylene.T_critical   # 364.21 K

    :func:`get` gives one; a notebook doesn't make them.

    What identifies it: ``name``, ``synonyms``, ``formula``,
    ``composition`` (the atoms in one formula unit), ``cas``, ``inchi``
    and ``inchikey``. ``kind`` is ``"pure"``, ``"mixture"`` or
    ``"blend"`` (a fuel given per carbon atom), and ``abbreviation`` is
    the letters shown after kg in its units (kg_w).

    Its constants are quantities in its own units (kg_CO2/kmol_CO2,
    kJ/kmol_CO2): ``M``; ``ho_f_molar``, ``go_f_molar`` and ``so_molar``,
    for the gas at 25 °C and 1 bar; ``HHV`` and ``LHV``, for a fuel;
    ``T_critical`` and ``p_critical``. A constant its sources don't give
    raises :class:`~kilojoule.common.MissingPropertyError`.

    :param data: the substance's entry in kiloJoule's list
    """

    __slots__ = ("_data",)

    def __init__(self, data: dict) -> None:
        self._data = data

    def __getattr__(self, attr):
        if attr in ("id", "name", "kind"):
            return self._data[attr]
        if attr in ("formula", "cas", "inchi", "inchikey", "abbreviation"):
            return self._data.get(attr)
        if attr == "charge":
            return self._data.get("charge", 0)
        if attr == "synonyms":
            return tuple(self._data.get("synonyms", ()))
        if attr == "composition":
            c = self._data.get("composition")
            return None if c is None else MappingProxyType(c)
        if attr == "sources":
            return MappingProxyType(self._data.get("sources", {}))
        if attr == "components":
            c = self._data.get("components")
            return None if c is None else MappingProxyType(c)
        if attr == "ideal_gas":
            if "ideal_gas" in self._data:
                return self._data["ideal_gas"]
            sources = self._data.get("sources", {})
            return "nasa" if "g" in sources.get("nasa", {}) or self._data.get("components") else None
        raise AttributeError(f"Substance has no attribute {attr!r}")

    def __repr__(self):
        return f"<Substance {self}>"

    def __str__(self):
        formula = self.formula
        return f"{self.name} ({formula})" if formula and formula != self.name else self.name

    def __eq__(self, other):
        return isinstance(other, Substance) and other.id == self.id

    def __hash__(self):
        return hash(self.id)

    def __reduce__(self):
        return get, (self.id,)

    # -- sources

    def nasa(self, phase: str = "g") -> str | None:
        """The NASA species of a phase (``"g"``, ``"l"``, or NASA's label of
        a solid phase such as ``"cr"``), or None"""
        return self._data.get("sources", {}).get("nasa", {}).get(phase)

    @property
    def phases(self) -> tuple[str, ...]:
        """The phases NASA has data for, by label"""
        return tuple(self._data.get("sources", {}).get("nasa", {}))

    def condensed_phase(self, key: str) -> str | None:
        """How to describe the liquid or solid phase NASA calls `key`
        (``"liquid"`` for ``"H2O(L)"``), when the substance has a gas
        too; None if `key` isn't such a phase"""
        if self.nasa("g") is None:
            return None
        label = next((label for label in self.phases if label != "g" and self.nasa(label) == key),
                     None)
        if label is None:
            return None
        return {"l": "liquid", "c": "condensed"}.get(label, "solid")

    # -- constants

    def _missing(self, what):
        return MissingPropertyError(f"kiloJoule has no {what} for {self}")

    @property
    def M(self) -> Quantity:
        """Molar mass"""
        if "M" not in self._data:
            raise self._missing("molar mass")
        return with_substance(Quantity(self._data["M"], "kg/kmol"), self)

    molar_mass = M

    def formation(self, phase: str = "g") -> Formation:
        """Enthalpy and Gibbs function of formation and absolute entropy of
        a phase at 25 degC and 1 bar

        :param phase: ``"g"``, ``"l"`` or ``"s"`` (Default value = "g")
        :returns: a :class:`Formation`, with None for a value the sources lack
        :raises MissingPropertyError: if there is no enthalpy of formation
            for the phase
        """
        values = self._data.get("formation", {}).get(phase)
        if values is None:
            phases = ", ".join(self._data.get("formation", {})) or "none"
            raise self._missing(f"enthalpy of formation of phase {phase!r} (phases: {phases})")
        h, g, s = values
        own = lambda value, units: None if value is None else with_substance(
            Quantity(value, units), self)
        return Formation(own(h, "kJ/kmol"), own(g, "kJ/kmol"), own(s, "kJ/kmol/K"))

    def _gas(self, index, what):
        value = self.formation("g")[index]
        if value is None:
            raise self._missing(what)
        return value

    @property
    def ho_f_molar(self) -> Quantity:
        """Enthalpy of formation of the gas at 25 degC"""
        return self._gas(0, "enthalpy of formation of the gas")

    @property
    def go_f_molar(self) -> Quantity:
        """Gibbs function of formation of the gas at 25 degC and 1 bar"""
        return self._gas(1, "Gibbs function of formation of the gas")

    @property
    def so_molar(self) -> Quantity:
        """Absolute entropy of the gas at 25 degC and 1 bar"""
        return self._gas(2, "absolute entropy of the gas")

    def _fuel(self, key):
        fuel = self._data.get("fuel")
        if fuel is None:
            raise self._missing("heating value")
        return with_substance(Quantity(fuel[key], "kJ/kg"), self)

    @property
    def HHV(self) -> Quantity:
        """Higher heating value at 25 degC, of the fuel in :attr:`fuel_phase`"""
        return self._fuel("HHV")

    @property
    def LHV(self) -> Quantity:
        """Lower heating value at 25 degC, of the fuel in :attr:`fuel_phase`"""
        return self._fuel("LHV")

    @property
    def fuel_phase(self) -> str:
        """The phase the heating values are for, or None"""
        return self._data.get("fuel", {}).get("phase")

    def _critical(self, index, units):
        if "critical" not in self._data:
            raise self._missing("critical point")
        return Quantity(self._data["critical"][index], units)

    @property
    def T_critical(self) -> Quantity:
        """Critical temperature (CoolProp)"""
        return self._critical(0, "K")

    @property
    def p_critical(self) -> Quantity:
        """Critical pressure (CoolProp)"""
        return self._critical(1, "kPa")


@functools.cache
def _registry():
    """(substances, exact keys, normalized names, formula groups, defaults)"""
    path = resources.files("kilojoule").joinpath("substance_data", "substances.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    subs = tuple(Substance(entry) for entry in data["substances"])
    formulas = set()
    groups = {}
    for sub in subs:
        if sub.formula:
            formulas.add(normalize(sub.formula))
        if sub.composition is not None:
            formulas.add(normalize(hill(sub.composition, sub.charge)))
            if sub.kind == "pure":
                groups.setdefault(_key(sub.composition, sub.charge), []).append(sub)
    exact, names = {}, {}
    for sub in subs:
        keys = [sub.id, sub.cas, sub.inchi, sub.inchikey, sub.sources.get("coolprop"),
                *sub._data.get("sources", {}).get("nasa", {}).values()]
        for key in keys:
            if key:
                exact.setdefault(key, sub)
        for name in (sub.name, *sub.synonyms):
            n = normalize(name)
            # a name that reads as a formula ("co", NASA's "ALCL3") only exactly
            if name in sub._data.get("sources", {}).get("nasa", {}).values() or n in formulas:
                exact.setdefault(name, sub)
            else:
                names.setdefault(n, sub)
    by_id = {sub.id: sub for sub in subs}
    defaults = {formula: by_id[i] for formula, i in data["defaults"].items()}
    return subs, exact, names, {k: tuple(v) for k, v in groups.items()}, defaults


#: the mixtures this session declared (kilojoule.Mixture), by id,
#: name and abbreviation as written; found before the registry's own
_DECLARED = {}
#: units a declared mixture's abbreviation can't be: those that already
#: name a substance in unit names (kg_w, kg_a)
_RESERVED = ("w", "a", "da", "ha")


def declare(mixture: Mixture) -> Mixture:
    """Make a :class:`~kilojoule.mixtures.Mixture` a substance of the
    registry for the session, found by its id, name and abbreviation

    The same abbreviation declared again gives the same substance: the
    one declared before if the composition is the same, else the new one,
    with a warning (a cell that runs again after an edit).

    :returns: the substance to use, `mixture` or the one declared before
    :raises ValueError: for a name or abbreviation that is a registry
        substance's name, or another mixture's
    """
    from . import mixtures, units

    abbreviation, name = mixture.abbreviation, mixture.name
    _, exact, names, _, _ = _registry()
    for text, what in ((abbreviation, "abbreviation"), (name, "name")):
        sub = names.get(normalize(text))
        if sub is not None or text in _RESERVED:
            sub = sub or get({"w": "water", "a": "air", "da": "air", "ha": "humid air"}[text])
            raise ValueError(f"{text!r} is {sub.name} in kiloJoule's registry, so it can't be a "
                             f"mixture's {what}; choose another, such as 'P' for products")
    for text in {abbreviation, name}:
        try:
            sub = _get(text, warn=False)
        except UnknownSubstanceError:
            continue
        if sub in mixture._seen:
            raise ValueError(f"{text!r} is {sub.name}, a component of the mixture, so it can't be "
                             "the mixture's name or abbreviation too")
    before = _DECLARED.get(mixture.id)
    for text in (name, normalize(name)):
        other = _DECLARED.get(text)
        if other is not None and other.id != mixture.id:
            raise ValueError(f"{name!r} is already the mixture {other.abbreviation!r}; give this "
                             "one another name")
    if before is not None:
        if before.same_as(mixture) and before.name == name:
            return before
        mixtures._replaced(before, mixture)
        for key in [k for k, v in _DECLARED.items() if v is before]:
            del _DECLARED[key]
    for key in (mixture.id, abbreviation, name, normalize(name)):
        _DECLARED[key] = mixture
    units.define_mixture(mixture, mixture._seen)
    return mixture


def declared() -> dict[str, Mixture]:
    """The mixtures this session declared, ``{abbreviation: Mixture}``"""
    return {m.abbreviation: m for m in dict.fromkeys(_DECLARED.values())}


def all_substances(kind: str | None = None) -> tuple[Substance, ...]:
    """Every substance in the registry, or those of one kind (``"pure"``,
    ``"mixture"`` or ``"blend"``)"""
    subs = _registry()[0]
    return subs if kind is None else tuple(s for s in subs if s.kind == kind)


def defaults() -> dict[str, Substance]:
    """The default substance of each formula several substances share, by
    Hill formula: ``{"C3H6": <Substance propylene (C3H6)>, ...}``"""
    return dict(_registry()[4])


def _warn_ambiguous():
    from ._params import params

    return params["properties.warn_ambiguous"]


def _join(words, conjunction="or"):
    words = list(words)
    if len(words) < 3:
        return f" {conjunction} ".join(words)
    return ", ".join(words[:-1]) + f", {conjunction} " + words[-1]


def isomers(substance: str) -> tuple[Substance, ...]:
    """The other pure substances with a substance's formula"""
    substance = get(substance, warn=False) if isinstance(substance, str) else substance
    if substance.composition is None:
        return ()
    group = _registry()[3].get(_key(substance.composition, substance.charge), ())
    return tuple(s for s in group if s != substance)


def get(substance: str | Substance, *, warn: bool | None = None, stacklevel: int = 1) -> Substance:
    """The substance a name, a formula or an identifier stands for::

        from kilojoule import substances

        propylene = substances.get("propylene")   # a name, whatever its case
        substances.get("115-07-1")    # the same substance, by its CAS number
        substances.get("C3H6")        # propylene again, with a warning:
                                      # cyclopropane is C3H6 too
        propylene.M                   # 42.08 kg_C3H6/kmol_C3H6, its molar mass

    :param substance: a name (``"propylene"``), a formula (``"C3H6"``), a
        CAS number, an InChI or InChIKey, or the name NASA's or CoolProp's
        data gives it. A :class:`Substance` is returned as it is
    :param warn: whether to warn when a formula several substances share
        is taken as its default (default: the
        ``properties.warn_ambiguous`` setting)
    :param stacklevel: which line the warning points at: 1 for the one
        that calls this, 2 for the one that called that
    :returns: the substance
    :raises UnknownSubstanceError: if nothing matches; the message has
        the names it might be
    """
    if isinstance(substance, Substance):
        return substance
    if not isinstance(substance, str):
        raise TypeError(f"a substance is named by a string, not {substance!r}")
    text = substance.strip()
    if _DECLARED and (text in _DECLARED or normalize(text) in _DECLARED):
        return _DECLARED.get(text) or _DECLARED[normalize(text)]
    return _get(text, warn=warn, stacklevel=stacklevel + 1)


def _get(text, warn=None, stacklevel=1):
    """:func:`get` of the registry's own substances, without the
    mixtures the session declared"""
    subs, exact, names, groups, defaults_ = _registry()
    if text in exact:
        return exact[text]
    if normalize(text) in names:
        return names[normalize(text)]
    parsed = parse_formula(text)
    if parsed is not None:
        group = groups.get(_key(*parsed))
        if group is None:
            raise UnknownSubstanceError(
                f"kiloJoule has no substance with the formula {text}" + _suggest(text))
        if len(group) == 1:
            return group[0]
        default = defaults_[hill(*parsed)]
        others = [s for s in group if s != default]
        if (_warn_ambiguous() if warn is None else warn):
            warnings.warn(
                f"{text} is taken as {default.name}; write {default.name!r} to silence this, "
                f"or {_join(repr(s.name) for s in others)} for "
                f"{'the other isomer' if len(others) == 1 else 'another isomer'}",
                AmbiguousSubstanceWarning,
                stacklevel=stacklevel + 1,
            )
        return default
    raise UnknownSubstanceError(f"kiloJoule has no substance {text!r}" + _suggest(text))


def _suggest(text):
    """'; did you mean ...' with formulas that differ only in case and the
    closest names"""
    subs, exact, names, groups, defaults_ = _registry()
    folded = normalize(text)
    found = []
    for sub in subs:
        if sub.kind == "pure" and sub.formula and normalize(sub.formula) == folded:
            if sub.formula != text:
                found.append(f"{sub.formula} ({sub.name})" if sub.name != sub.formula
                             else sub.formula)
    for n in difflib.get_close_matches(folded, list(names), n=5, cutoff=0.75):
        name = names[n].name
        if name not in found:
            found.append(name)
    found = list(dict.fromkeys(found))[:6]
    if not found:
        return " (names, formulas, CAS numbers, InChI and InChIKey are accepted)"
    return f"; did you mean {_join(repr(f) for f in found)}?"


def search(text: str, kind: str | None = None) -> tuple[Substance, ...]:
    """The substances with some text in a name or a formula::

        from kilojoule import substances

        found = substances.search("octane")   # n-octane (C8H18) and isooctane (C8H18)
        [fuel.name for fuel in found]         # ['n-octane', 'isooctane']
        substances.search("butene")           # 1-butene, isobutene and five more
        substances.search("air", kind="mixture")   # air and humid air

    Capitals and spaces don't matter.

    :param text: what to look for, such as ``"butene"``
    :param kind: one kind only: ``"pure"``, ``"mixture"`` or ``"blend"``
        (default: every kind)
    :returns: the substances, the best matches first
    """
    folded = normalize(text)
    found = []
    for sub in all_substances(kind):
        candidates = [sub.name, *sub.synonyms, sub.formula or ""]
        if any(folded in normalize(c) for c in candidates):
            exactness = 0 if any(normalize(c) == folded for c in candidates) else 1
            found.append((exactness, len(sub.name), sub.name, sub))
    return tuple(s for *_, s in sorted(found, key=lambda t: t[:3]))
