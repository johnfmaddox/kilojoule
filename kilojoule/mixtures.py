"""
    mixtures
    ~~~~~~~~
    A notebook's own mixtures as substances (feature 18, D62)::

        import kilojoule as kj

        products = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")
        gas = kj.idealgas.Properties(products)       # or kj.realfluid.Properties(products)
        kj.states.fix('P', gas, T, p)                # h in kJ/kg_P

        gas = kj.Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P", model="idealgas")

    A mixture is a substance of the registry (:mod:`kilojoule.substances`)
    for the session, found by its abbreviation and its name, with units of
    its own (kg_P, kmol_P) and its components declared for D19's rules:
    kg_CO2/kmol_P + kg_N2/kmol_P is kg_P/kmol_P, and y_CO2·p is in kPa.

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

import numbers
import warnings

from . import substances
from .units import Quantity

__all__ = ["Mixture", "components_of"]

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


def components_of(substance):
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


class Mixture(substances.Substance):
    """A mixture of registry substances at a fixed composition, as a
    substance of its own (D62)

    ``Mixture({"CO2": 3, "H2O": 4, "N2": 18.8}, abbreviation="P")``

    :param components: each component, by anything
        :func:`kilojoule.substances.get` takes (a name, a formula, ...),
        and its amount: mole amounts or fractions (normalized), mass ones
        with ``basis="mass"``, or Quantities in kmol or kg. A component
        that is a mixture itself (air, another declared mixture) adds its
        own components.
    :param abbreviation: the subscript of the mixture's units, kg_P for
        ``"P"`` (required)
    :param basis: ``"mole"`` or ``"mass"``, for plain numbers (Default
        value = "mole")
    :param name: the mixture's name (Default value = None: the
        abbreviation)
    :param model: ``"idealgas"`` or ``"realfluid"`` to get that module's
        property object for the mixture instead of the mixture (Default
        value = None)
    :param **kwargs: with `model`, passed to the property object
        (``unit_system``, ``convention``, ...)
    :returns: the mixture, or with `model` its property object
    :raises TypeError: without an abbreviation
    """

    __slots__ = ("_fractions",)

    def __new__(cls, components=None, abbreviation=None, *, basis="mole", name=None, model=None,
                **kwargs):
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
        fractions = cls._fractions_of(components, basis)
        name = abbreviation if name is None else str(name)
        self = object.__new__(cls)
        M = sum(y * sub.M.to("kg/kmol").magnitude for sub, y in fractions.items())
        nasa = {sub.nasa("g"): y for sub, y in fractions.items()}
        data = {
            "id": f"mixture:{abbreviation}",
            "name": name,
            "kind": "mixture",
            "abbreviation": abbreviation,
            "M": M,
            "components": nasa if None not in nasa else {sub.id: y for sub, y in fractions.items()},
            "ideal_gas": "nasa" if None not in nasa else None,
        }
        substances.Substance.__init__(self, data)
        self._fractions = fractions
        self = substances.declare(self)
        if model is None:
            return self
        if model == "idealgas":
            from .idealgas import Properties
        else:
            from .realfluid import Properties
        return Properties(self, **kwargs)

    def __init__(self, *args, **kwargs):
        pass  # __new__ did it

    @staticmethod
    def _fractions_of(components, basis):
        """{Substance: mole fraction} from the amounts given"""
        if components is None or not hasattr(components, "items") or not components:
            raise TypeError("A mixture's components are a dict of substances and amounts: "
                            "kj.Mixture({'CO2': 3, 'H2O': 4, 'N2': 18.8}, abbreviation='P')")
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

    # -- composition

    @property
    def mole_fractions(self):
        """Each component's mole fraction, ``{Substance: y}``"""
        return dict(self._fractions)

    @property
    def mass_fractions(self):
        """Each component's mass fraction, ``{Substance: mf}``"""
        masses = {sub: y * sub.M.to("kg/kmol").magnitude for sub, y in self._fractions.items()}
        total = sum(masses.values())
        return {sub: m / total for sub, m in masses.items()}

    @property
    def coolprop(self):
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
        parts = " + ".join(f"{y:.4g} {sub.formula or sub.name}"
                           for sub, y in self._fractions.items())
        return f"<Mixture {self.abbreviation}: {parts}>"

    def __str__(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, substances.Substance) and other.id == self.id

    def __hash__(self):
        return hash(self.id)

    def same_as(self, other):
        """Whether `other` is a mixture of the same components at the same
        fractions"""
        if not isinstance(other, Mixture) or self._fractions.keys() != other._fractions.keys():
            return False
        return all(abs(y - other._fractions[sub]) <= 1e-12 for sub, y in self._fractions.items())


def _replaced(old, new):
    """Warn that declaring `new` replaced `old`, a different mixture with
    the same abbreviation"""
    warnings.warn(
        f"{new.abbreviation} was {old!r} and is now {new!r}. An abbreviation names one "
        "mixture: values stored in its units before now belong to the new composition. Give "
        "the other mixture another abbreviation if both are meant.",
        UserWarning, stacklevel=4)
