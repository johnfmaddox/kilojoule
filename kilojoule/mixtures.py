"""
    mixtures
    ~~~~~~~~
    A notebook's own mixtures as substances::

        import kilojoule as kj

        products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")
        gas = kj.idealgas.Properties(products)       # or kj.realfluid.Properties(products)
        kj.states.fix('P', gas, T, p)                # h in kJ/kg_P

        gas = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P", model="idealgas")

    A mixture is a substance of the registry (:mod:`kilojoule.substances`)
    for the session, found by its abbreviation and its name, with units of
    its own (kg_P, kmol_P). Its components' units combine into the
    mixture's: kg_CO2/kmol_P + kg_N2/kmol_P is kg_P/kmol_P, and y_CO2·p
    is in kPa.

    The abbreviation is required, so that two mixtures (lean and rich
    products) can't share a subscript by accident. Declaring the same
    abbreviation again, as a cell that runs again does, gives the same
    substance; with another composition it replaces the first, with a
    warning.

    Under every convention but ``"legacy"``, a declared mixture's h
    includes its components' enthalpies of formation and s is absolute
    (:mod:`kilojoule.conventions`), so its values add with those of other
    species in a reacting mixture's energy balance.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, TYPE_CHECKING

from . import substances
from ._uncertainty import _digits
from .units import Quantity

if TYPE_CHECKING:
    from .organization._states import QuantityTable
    from .substances import Substance

__all__ = ["Mixture", "UnknownComposition", "components_of", "COMPOSITION_COLUMNS"]

_MODELS = ("idealgas", "realfluid")


def _amount(name, value, basis):
    """(number, basis) of one component's amount: a number, or a
    Quantity in mass or mole units (or a fraction)"""
    if isinstance(value, Quantity):
        for units, kind in (("kmol", "mole"), ("kg", "mass")):
            try:
                return float(value.to(units).magnitude), kind
            except Exception:
                pass
        if value.dimensionless:
            return float(value.to("").magnitude), basis
        raise ValueError(f"{name}'s amount is in {value.units:~P}; give a mole or mass amount "
                         "(kmol, kg) or a fraction")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name}'s amount is a number or a Quantity, not {value!r}")
    return float(value), basis


def components_of(substance: Mixture | Substance) -> dict[Substance, float | None] | None:
    """A mixture's components and their mole fractions, as
    ``{Substance: y}``, or None for a pure substance: a declared
    :class:`Mixture`, air (N2, O2, Ar, CO2), or humid air (dry air and
    water, whose fractions depend on the state: None for each)"""
    if substance is None:
        return None
    if isinstance(substance, Mixture):
        return dict(substance.mole_fractions)
    if substance.name == "humid air":
        return {substances.get("air"): None, substances.get("water"): None}
    listed = substance.components
    if not listed:
        return None
    total = sum(listed.values())
    return {substances.get(name, warn=False): y / total for name, y in listed.items()}


#: the states columns a mixture's composition is read from, in order:
#: the first that holds any of the state's species
COMPOSITION_COLUMNS = ("N", "y", "m", "mf")


class UnknownComposition(ValueError):
    """A mixture's composition depends on a species amount that is an
    unknown of a ``%%kilojoule`` cell"""


class Mixture(substances.Substance):
    """A mixture, used as one substance::

        products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")
        products = kj.Mixture(species="P")

    Its composition is fixed, by `components`, or is the one a state's
    species entries give, with `species`.

    :param components: each component and its amount. A component is
        named as :func:`kilojoule.substances.get` takes it. An amount is
        in moles, or a mole fraction (they're scaled to add to one); a
        mass or a mass fraction with ``basis="mass"``; or a quantity in
        kmol or kg. A component that's a mixture itself, such as air,
        adds its own components
    :param abbreviation: the letters after kg in the mixture's units:
        kg_P for ``"P"``. It's needed with `components` (default, with
        `species`: the state's name)
    :param basis: what a plain number is: ``"mole"`` or ``"mass"``
    :param name: the mixture's name (default: its abbreviation)
    :param model: ``"idealgas"`` or ``"realfluid"`` gives that module's
        property object for the mixture, in place of the mixture
    :param species: in place of `components`, the state whose species
        entries give the composition, read each time it's used: the
        amounts ``N[state, i]``, or else the mole fractions ``y``, the
        masses ``m`` or the mass fractions ``mf``. The state takes the
        mixture as its substance
    :param table: with `species`, the states table (default:
        ``kj.states``)
    :param **kwargs: with `model`, passed on to the property object:
        ``unit_system=``, ``convention=``
    :returns: the mixture; or, with `model`, its property object
    :raises TypeError: without an abbreviation, or with both `components`
        and `species`
    """

    __slots__ = ("_fixed", "_state", "_table", "_seen")

    def __new__(cls, components: dict[str, float | Quantity] | None = None, abbreviation: str | None = None, *,
                basis: str = "mole", name: str | None = None, model: str | None = None,
                species: str | int | None = None, table: Any = None, **kwargs: Any) -> Any:
        if species is not None:
            if components is not None:
                raise TypeError("A mixture's composition comes from its components or from a "
                                "state's species rows (species=), not both")
            if not isinstance(species, (str, int)) or isinstance(species, bool):
                raise TypeError(f"species= names a state, such as 'P', not {species!r}")
            if abbreviation is None:
                abbreviation = str(species)
        if abbreviation is None:
            raise TypeError(
                "A mixture needs an abbreviation, the subscript of its units: "
                "kj.Mixture({...}, abbreviation='P') gives kg_P and kmol_P. It's required so two "
                "mixtures (lean and rich products) can't share one by accident.")
        if not isinstance(abbreviation, str) or not abbreviation.strip():
            raise ValueError(f"A mixture's abbreviation is text, such as 'P', not {abbreviation!r}")
        abbreviation = abbreviation.strip()
        if not abbreviation.isidentifier():
            raise ValueError(f"A mixture's abbreviation goes in unit names (kg_P), so it's "
                             f"letters, digits and underscores, not {abbreviation!r}")
        if basis not in ("mole", "mass"):
            raise ValueError(f"basis={basis!r}: a mixture's amounts are 'mole' or 'mass' amounts")
        if model is not None and model not in _MODELS:
            raise ValueError(f"model={model!r}: a mixture's properties come from "
                             + " or ".join(repr(m) for m in _MODELS))
        if not kwargs.keys() <= {"unit_system", "convention", "aliases", "verbose"}:
            unknown = ", ".join(sorted(kwargs.keys() - {"unit_system", "convention", "aliases",
                                                         "verbose"}))
            raise TypeError(f"Mixture() got unexpected keyword arguments: {unknown}")
        if model is None and kwargs:
            raise TypeError(f"{', '.join(kwargs)} go to a property object: give model='idealgas' "
                            "or model='realfluid' too")
        fixed = None if species is not None else cls._fractions_of(components, basis)
        name = abbreviation if name is None else str(name)
        self = object.__new__(cls)
        substances.Substance.__init__(self, {
            "id": f"mixture:{abbreviation}",
            "name": name,
            "kind": "mixture",
            "abbreviation": abbreviation,
        })
        self._fixed = fixed
        self._state = None if species is None else str(species)
        self._table = table
        self._seen = set(fixed or ())
        self = substances.declare(self)
        if self._state is not None:
            self._take_state()
        if model is None:
            return self
        if model == "idealgas":
            from .idealgas import Properties
        else:
            from .realfluid import Properties
        return Properties(self, **kwargs)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass  # __new__ did it

    @staticmethod
    def _fractions_of(components, basis):
        """{Substance: mole fraction} from the amounts given"""
        if components is None or not hasattr(components, "items") or not components:
            raise TypeError("A mixture's components are a dict of substances and amounts: "
                            "kj.Mixture({'CO2': 3, 'H2O': 4, 'N2': 18.8}, abbreviation='P'); or "
                            "species='P' for the composition in state P's species rows")
        moles = {}
        kinds = set()
        for key, value in components.items():
            sub = substances.get(key, stacklevel=4)
            amount, kind = _amount(sub.name, value, basis)
            kinds.add(kind)
            if amount < 0:
                raise ValueError(f"{sub.name}'s amount is negative ({amount:g})")
            if amount == 0:
                continue
            parts = components_of(sub)
            if parts is not None and None in parts.values():
                raise ValueError(f"{sub.name}'s composition depends on its state, so it can't be "
                                 "a component of a fixed mixture; give its components")
            if kind == "mass":
                amount = amount / sub.M.to("kg/kmol").magnitude
            if parts is None:
                parts = {sub: 1.0}
            for part, y in parts.items():
                if part.composition is None and part.kind != "pure":
                    raise ValueError(f"{part.name} can't be a component of a mixture")
                try:
                    part.M
                except Exception:
                    raise ValueError(f"kiloJoule has no molar mass for {part}, so it can't be a "
                                     "component of a mixture") from None
                moles[part] = moles.get(part, 0.0) + amount * y
        if len(kinds) > 1:
            raise ValueError("A mixture's amounts are all mole amounts or all mass amounts")
        total = sum(moles.values())
        if total <= 0:
            raise ValueError("A mixture needs a positive amount of some component")
        return {sub: n / total for sub, n in moles.items()}

    # -- composition from a state's species rows

    @property
    def species_state(self) -> str | None:
        """The state whose species rows give the composition, or None for
        a fixed one"""
        return self._state

    @property
    def table(self) -> QuantityTable:
        """The states table of :attr:`species_state`"""
        if self._table is not None:
            return self._table
        import kilojoule

        return kilojoule.states

    def _take_state(self):
        """Make the mixture its state's substance, unless the state has
        another"""
        table = self.table
        current = table._state_substance(self._state)
        if current is None or current == self:
            table[self._state, "substance"] = self
        self._observe(table._species_in(self._state))

    def _observe(self, found):
        """Declare the species `found` as components of this mixture, if
        they aren't already, so that their units combine into its own
        (:func:`kilojoule.units.define_mixture`)"""
        from . import units

        found = set(found)
        if not found <= self._seen:
            self._seen |= found
            units.define_mixture(self, self._seen)

    def _read(self):
        """{Substance: mole fraction} from the state's species rows"""
        from .organization import SpeciesKey

        table, state = self.table, self._state
        self._check_unknowns(table, state)
        for name in COMPOSITION_COLUMNS:
            column = table.dict.get(name)
            if column is None:
                continue
            found = {key.substance: value for key, value in column.species.items()
                     if key.state == state}
            if not found:
                continue
            amounts = {}
            for sub, value in found.items():
                if isinstance(value, Quantity):
                    value = value.to("kg" if name in ("m",) else "kmol" if name == "N" else "")
                    value = value.magnitude
                if name in ("m", "mf"):
                    value = value / sub.M.to("kg/kmol").magnitude
                amounts[sub] = float(value)
            if any(a < 0 for a in amounts.values()):
                bad = next(SpeciesKey(state, s) for s, a in amounts.items() if a < 0)
                raise ValueError(f"{name}[{bad.state!r}, {bad.label!r}] is negative, so "
                                 f"{self.name}'s composition isn't one")
            total = sum(amounts.values())
            if total <= 0:
                raise ValueError(f"State {state}'s species amounts ({name}) add to zero, so "
                                 f"{self.name} has no composition")
            fractions = {sub: a / total for sub, a in amounts.items() if a}
            self._check_others(table, state, name, fractions)
            self._observe(fractions)
            return fractions
        raise ValueError(
            f"{self.name}'s composition comes from state {state}'s species rows, which have "
            f"none yet: give them first, N[{state!r}, 'CO2'] = … (or y, m, mf)")

    def _check_others(self, table, state, source, fractions):
        """Raise ValueError if another composition column gives a species,
        with an amount, that the source column ``source`` doesn't have"""
        from .organization import SpeciesKey

        for name in COMPOSITION_COLUMNS[COMPOSITION_COLUMNS.index(source) + 1:]:
            column = table.dict.get(name)
            if column is None:
                continue
            for key, value in column.species.items():
                if key.state != state or key.substance in fractions:
                    continue
                if not (value.magnitude if isinstance(value, Quantity) else value):
                    continue
                key = SpeciesKey(state, key.substance)
                raise ValueError(
                    f"{name}[{state!r}, {key.label!r}] is given, but {self.name}'s "
                    f"composition comes from {source}[{state!r}, …], which has no "
                    f"{key.label}: give it there too, or remove it")

    def _check_unknowns(self, table, state):
        """Raise :class:`UnknownComposition` if a species amount of the
        state is an unknown of a ``%%kilojoule`` cell; in the cell running,
        the line then depends on it"""
        from ._showcalc import unknowns
        from .organization import SpeciesKey

        found = []
        for registry in list(unknowns._REGISTRIES.values()):
            for name, entry in registry.entries.items():
                if (isinstance(name, unknowns.Cell) and isinstance(name.state, SpeciesKey)
                        and name.state.state == state and entry.kind != "undefined"
                        and getattr(name.column, "table", None) is table
                        and name.column.property_symbol in COMPOSITION_COLUMNS
                        and not name.column._holds(name.state)):
                    found.append(name)
        if not found:
            return
        session = unknowns._ACTIVE.get()
        if session is not None:
            for name in found:
                session.supply(name)
        names = ", ".join(sorted(str(name) for name in found))
        raise UnknownComposition(
            f"{self.name}'s composition depends on {names}, which "
            f"{'is' if len(found) == 1 else 'are'} unknown, so its properties are too")

    # -- composition

    @property
    def _fractions(self):
        return self._fixed if self._state is None else self._read()

    @property
    def mole_fractions(self) -> dict[substances.Substance, float]:
        """Each component's mole fraction, by its substance"""
        return dict(self._fractions)

    @property
    def mass_fractions(self) -> dict[substances.Substance, float]:
        """Each component's mass fraction, by its substance"""
        masses = {sub: y * sub.M.to("kg/kmol").magnitude for sub, y in self._fractions.items()}
        total = sum(masses.values())
        return {sub: m / total for sub, m in masses.items()}

    @property
    def M(self) -> Quantity:
        """The mixture's molar mass, in its own units: kg_P/kmol_P"""
        from .units import with_substance

        M = sum(y * sub.M.to("kg/kmol").magnitude for sub, y in self._fractions.items())
        return with_substance(Quantity(M, "kg/kmol"), self)

    molar_mass = M

    @property
    def components(self) -> dict[str, float]:
        """Each component's mole fraction, by the name NASA's data gives
        the component, or by its own identifier where NASA has none"""
        fractions = self._fractions
        nasa = {sub.nasa("g"): y for sub, y in fractions.items()}
        return nasa if None not in nasa else {sub.id: y for sub, y in fractions.items()}

    @property
    def ideal_gas(self) -> str:
        """``"nasa"`` if NASA has every component's gas, else None"""
        return "nasa" if all(sub.nasa("g") for sub in self._fractions) else None

    def composition_key(self) -> tuple[tuple[str, float], ...]:
        """The composition as a hashable value, to tell when it changed"""
        return tuple(sorted((sub.id, round(y, 15)) for sub, y in self._fractions.items()))

    @property
    def coolprop(self) -> str:
        """The mixture as CoolProp names it, ``"HEOS::CarbonDioxide[0.3]&..."``

        :raises ValueError: for a component CoolProp doesn't have
        """
        parts = []
        for sub, y in self._fractions.items():
            key = sub.sources.get("coolprop")
            if key is None:
                raise ValueError(
                    f"CoolProp has no equation of state for {sub}, a component of {self.name}, "
                    f"so realfluid can't open the mixture; idealgas.Properties() evaluates it as "
                    "an ideal gas")
            parts.append(f"{key}[{y!r}]")
        return "HEOS::" + "&".join(parts)

    def __repr__(self):
        if self._state is not None:
            return f"<Mixture {self.abbreviation}: from state {self._state}'s species rows>"
        parts = " + ".join(f"{_digits.as_text(y, 4)} {sub.formula or sub.name}"
                           for sub, y in self._fractions.items())
        return f"<Mixture {self.abbreviation}: {parts}>"

    def __str__(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, substances.Substance) and other.id == self.id

    def __hash__(self):
        return hash(self.id)

    def same_as(self, other: Mixture) -> bool:
        """Whether `other` is the same mixture: the same components at the
        same fractions, or the same state's species rows"""
        if not isinstance(other, Mixture):
            return False
        if self._state is not None or other._state is not None:
            return self._state == other._state and self._table is other._table
        if self._fixed.keys() != other._fixed.keys():
            return False
        return all(abs(y - other._fixed[sub]) <= 1e-12 for sub, y in self._fixed.items())


def _replaced(old, new):
    """Warn that declaring `new` replaced `old`, a different mixture with
    the same abbreviation"""
    warnings.warn(
        f"{new.abbreviation} was {old!r} and is now {new!r}. An abbreviation names one "
        "mixture: values stored in its units before now belong to the new composition. Give "
        "the other mixture another abbreviation if both are meant.",
        UserWarning, stacklevel=4)
