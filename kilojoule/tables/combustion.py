"""
    combustion
    ~~~~~~~~~~
    Property tables for combustion and chemical equilibrium, built from
    public data and shipped with kiloJoule:

    ``Table("formation")``
        Enthalpy of formation, Gibbs function of formation, absolute
        entropy and molar mass at 25 degC and 1 bar, for fuels and the
        reactants and products of combustion problems.
    ``Table("fuels")``
        Molar mass, density, enthalpy of vaporization, specific heat, and
        higher and lower heating values of 81 fuels: hydrocarbons,
        alcohols, ethers, biodiesel esters, gasoline, diesel, natural gas,
        jet and rocket fuels, ammonia and hydrazines.
    ``Table("N2")``, ``Table("Carbon dioxide")``, ... (see :func:`ideal_gases`)
        Ideal-gas enthalpy, internal energy, absolute entropy at 1 bar and
        specific heat per kmol against temperature, up to 6000 K, for the
        gases of combustion products and their dissociation, and the
        fuels that are gases at room temperature. Enthalpy is zero at
        0 K, as in textbook ideal-gas tables.
    ``Table("air")``
        The same per kg of dry air, with the relative pressure and
        relative specific volume for isentropic processes.
    ``Table("Kp")``
        Natural logarithms of the equilibrium constants of formation of
        the same gases, which give ln Kp of any reaction among them.

    Their columns are named like the textbook tables they stand in for
    (Cengel and Boles, Tables A-17 to A-28), so a notebook written for
    the textbook's tables works with them after one change to how each
    table is opened::

        from kilojoule.tables import combustion

        A26 = combustion.Table("formation")
        A27 = combustion.Table("fuels")
        CO2 = combustion.Table("CO2")
        A28 = combustion.Table("Kp")
        A26.ho_f_molar("CO2")       # -393,510 kJ/kmol
        A26.ho_f_molar("H2O", "l")  # by formula and phase
        A27.HHV("CH4")              # 55,513 kJ/kg
        A27.HHV("Isooctane")        # by name
        CO2.h_molar(T)              # interpolated in T
        A28.ln_Kp("O2 <-> 2 O", T=T)

    A substance is picked by name, case aside, or by formula. A formula
    can be written in any order or grouping (``CH4O`` finds methanol,
    listed as ``CH3OH``). A name or phase that matches no row raises
    ValueError.

    Some lookups have more than one answer, and then the table picks one
    and warns with :class:`~kilojoule.common.AmbiguousSubstanceWarning`:

    - A formula several isomers share (``C8H18``: n-octane and isooctane)
      gives the first one listed: the isomer the textbook table lists
      (ethylbenzene for ``C8H10``), else the straight-chain isomer
      (n-pentane for ``C5H12``), else the most common. Give the name to choose another.
    - A substance listed in more than one phase (``H2O``: water vapor and
      liquid water) gives the gas. Give the phase to choose another.

    The Kp table takes any balanced reaction among its gases, written
    with formulas or one-word names, ``<->``, ``<=>``, ``=`` or ``⇌`` for
    the arrow, and whole, fractional or decimal coefficients:
    ``A28.ln_Kp("CO + H2O <-> CO2 + H2", T=T)``. ``Kp`` gives Kp itself,
    and ``T(reaction, ln_Kp=...)`` or ``T(reaction, Kp=...)`` the
    temperature. :mod:`kilojoule.reactions` computes the same values from
    the Gibbs functions themselves, with no interpolation, and is the
    recommended way to get them.

    Sources: the NASA Glenn thermodynamic database (McBride, Zehe and
    Gordon, NASA/TP-2002-211556) as distributed with NASA CEA; measured
    values from the NIST Chemistry WebBook; CoolProp's reference
    equations of state for liquid properties; and for gasoline, diesel
    and natural gas, US EPA default formulas and published heating
    values. Each file's header gives the details. The files are built by
    ``tools/build_combustion_tables.py``, which lists the source of each
    value; rebuild them there rather than editing them.

    Values are for a 1 bar standard state, as in the NASA and NIST data.
    Tables that use 1 atm give a gas's absolute entropy 0.11 kJ/(kmol K)
    lower, R ln(1.01325), and Kp for partial pressures in atm.
"""

from __future__ import annotations

import csv
import functools
import re
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from kilojoule.common import AmbiguousSubstanceWarning
from kilojoule.tables import _table
from kilojoule.units import Quantity, with_substance

DATA_DIR = Path(__file__).resolve().parent / "combustion_data"
GAS_DIR = DATA_DIR / "ideal_gas"
SUBSTANCE_TABLES = ("formation", "fuels")
PHASE_NAMES = {"g": "gas", "l": "liquid", "s": "solid"}

_FORMULA_PART = re.compile(r"([A-Z][a-z]?|\(|\))(\d+(?:\.\d+)?)?")


def formula_composition(formula: str) -> dict[str, float]:
    """Atoms per formula unit of a chemical formula

    Repeated elements add up and parenthesized groups multiply out, so
    ``C2H5OH``, ``CH3CH2OH`` and ``C2H6O`` all give
    ``{"C": 2.0, "H": 6.0, "O": 1.0}``. Counts may be fractional, as in
    ``CH1.94``.

    :param formula: the formula as text
    :returns: dict of element to count, or None if the text isn't a formula
    """
    stack = [{}]
    position = 0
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


def read_rows(path: Path) -> tuple[list[str], list[list]]:
    """The column names of a table file and the rows after them, the
    units row first, without the comment lines"""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    return rows[0], rows[1:]


@functools.cache
def _gases():
    """(name, formula, composition) of each gas in the formation table, in
    its order, which puts the default isomer of each formula first"""
    columns, rows = read_rows(DATA_DIR / "formation.csv")
    name, formula, phase = (columns.index(c) for c in ("substance", "formula", "phase"))
    return tuple(
        (row[name], row[formula], formula_composition(row[formula]))
        for row in rows[1:]  # after the units row
        if row[phase] == "g"
    )


@functools.cache
def ideal_gases() -> tuple[str, ...]:
    """The names of the gases with ideal-gas tables, in the formation
    table's order, for ``Table(name)``"""
    return tuple(name for name, _, _ in _gases() if (GAS_DIR / f"{name}.csv").is_file())


def resolve_gas(value: str, available: tuple[str, ...], what: str, stacklevel: int = 2) -> str:
    """The name of the gas a name or formula stands for

    A name matches whatever its case. A formula matches as written, or
    else by composition, and gives the first gas the formation table
    lists with it: the default isomer. If other gases with that formula
    are available too, this warns with
    :class:`~kilojoule.common.AmbiguousSubstanceWarning`.

    :param value: a name, such as ``"Propylene"``, or a formula, ``"C3H6"``
    :param available: the names of the gases there are data for
    :param what: what the data is, for error messages ("an ideal-gas table")
    :param stacklevel: passed to `warnings.warn`, counting from the caller
    :returns: the gas's name
    :raises ValueError: if the value is no gas, or a gas with no data
    """
    gases = _gases()
    for name, _, _ in gases:
        if name.lower() == value.lower():
            if name not in available:
                raise ValueError(f"kiloJoule has no {what} for {name}")
            return name
    matches = [name for name, formula, _ in gases if formula == value]
    if not matches:
        composition = formula_composition(value)
        matches = [name for name, _, c in gases if composition and c == composition]
    if not matches:
        raise ValueError(
            f"{value!r} is not a gas kiloJoule has {what} for; give a formula "
            f"(case matters: CO is carbon monoxide) or a name: {_join(list(available), 'or')}"
        )
    default, others = matches[0], [m for m in matches[1:] if m in available]
    if default not in available:
        hint = f"; the others with that formula are {_join(others, 'and')}" if others else ""
        raise ValueError(f"{value} is taken as {default}, and kiloJoule has no {what} for it{hint}")
    if others:
        warnings.warn(
            f"{value} could be {_join([default, *others])}; using {default}. "
            f"Give the name to choose, e.g. {others[0]!r}",
            AmbiguousSubstanceWarning,
            stacklevel=stacklevel + 1,
        )
    return default


_ARROW = re.compile(r"<->|<=>|->|=>|⇌|↔|→|=")
_TERM = re.compile(r"(\d+/\d+|\d*\.\d+|\d+)?\s*([A-Za-z][\w,()\-]*)")


def parse_reaction(reaction: str) -> dict[str, Fraction]:
    """Species and stoichiometric coefficients of a reaction

    :param reaction: e.g. ``"CO2 <-> CO + 1/2 O2"``; the arrow may be
        ``<->``, ``<=>``, ``->``, ``=``, ``⇌`` or ``→``, species formulas
        or one-word names, and coefficients whole numbers, fractions or
        decimals
    :returns: dict of each species as written to its coefficient as a
        Fraction, negative for reactants: ``{"CO2": -1, "CO": 1, "O2": 1/2}``
    :raises ValueError: if the text isn't a reaction
    """
    sides = _ARROW.split(reaction)
    if len(sides) != 2:
        raise ValueError(f"{reaction!r} needs one arrow, as in 'O2 <-> 2 O'")
    nu = {}
    for sign, side in zip((-1, 1), sides):
        for term in side.split("+"):
            match = _TERM.fullmatch(term.strip())
            if match is None:
                raise ValueError(
                    f"{term.strip()!r} in {reaction!r} is not a coefficient and a "
                    "species, such as '2 H2O' or '1/2 O2'"
                )
            count, species = match.groups()
            nu[species] = nu.get(species, 0) + sign * Fraction(count or 1)
    return {species: n for species, n in nu.items() if n}


def resolve_reaction(reaction: str, available: tuple[str, ...], what: str, stacklevel: int = 2) -> dict[str, Fraction]:
    """A reaction's gases, by name, and their coefficients, after checking
    that it balances

    :param reaction: the reaction as text, see :func:`parse_reaction`
    :param available: the names of the gases there are data for
    :param what: what the data is, for error messages
    :param stacklevel: passed to `warnings.warn`, counting from the caller
    :returns: dict of gas name to coefficient, negative for reactants
    :raises ValueError: if a species has no data or the reaction doesn't balance
    """
    nu = {}
    for species, n in parse_reaction(reaction).items():
        name = resolve_gas(species, available, what, stacklevel + 1)
        nu[name] = nu.get(name, 0) + n
    formulas = {name: composition for name, _, composition in _gases()}
    balance = {}
    for name, n in nu.items():
        for element, count in formulas[name].items():
            balance[element] = balance.get(element, 0) + n * Fraction(count).limit_denominator()
    if any(balance.values()):
        raise ValueError(f"{reaction!r} doesn't balance: " + "; ".join(
            f"{el} is {float(-n):g} short on the right" if n < 0 else
            f"{el} is {float(n):g} short on the left" for el, n in balance.items() if n))
    return {name: n for name, n in nu.items() if n}


def kelvin(T: Quantity, name: str = "T") -> float:
    """The magnitude of a temperature in K. A plain number is taken as K,
    with a warning, as table lookups do."""
    if isinstance(T, Quantity):
        return T.to("K").magnitude
    warnings.warn(
        f"Expected {name}={T} to be a Quantity with units of temperature; "
        "taking it as K. To remove this warning, give the units, e.g. "
        "Quantity(2000, 'K').",
        stacklevel=3,
    )
    return T


class Table(_table.Table):
    """One of kiloJoule's combustion tables: ``"formation"``,
    ``"fuels"``, ``"air"``, ``"Kp"``, or the ideal-gas table of a gas, by
    name or formula (``"N2"``, ``"Nitrogen"``).

    Each column is a lookup method named after it, with the formula and
    default handling described in :mod:`kilojoule.tables.combustion`.

    Formation table columns: ``substance``, ``formula``, ``phase``
    (``s``, ``l`` or ``g``), ``M``, ``ho_f_molar``, ``go_f_molar``,
    ``so_molar``.

    Fuels table columns: ``fuel``, ``phase``, ``formula``, ``M``,
    ``density``, ``h_fg``, ``c_p``, ``HHV``, ``LHV``.

    Ideal-gas table columns: ``T``, ``h_molar``, ``u_molar``,
    ``so_molar``, ``c_p_molar``. Air: ``T``, ``h``, ``u``, ``so``,
    ``p_r``, ``v_r``, ``c_p``, ``c_v``, ``gamma``. Each column can be looked
    up from any other, ``N2.h_molar(T)`` or ``N2.T(h_molar=h)``.

    The Kp table has ``ln_Kf(gas, T)``, the equilibrium constant of the
    gas's formation from its elements, and for any reaction among its
    gases ``ln_Kp(reaction, T)``, ``Kp(reaction, T)`` and
    ``T(reaction, ln_Kp=...)`` or ``T(reaction, Kp=...)``.

    Values a row does not have are NaN: the density of a gas, the
    enthalpy of vaporization of carbon, the density of a fuel CoolProp
    has no model of, the entropy and Gibbs function of a fuel whose
    absolute entropy is not published.
    """

    def __init__(self, name: str, unit_system: str = "kSI_K", verbose: bool = False) -> None:
        """
        :param name: ``"formation"``, ``"fuels"``, ``"air"``, ``"Kp"``,
            or a gas's name or formula (see :func:`ideal_gases`)
        :param unit_system: unit system used for return values (Default value = "kSI_K")
        :param verbose: show debug messages from this table's lookups
            (see :func:`kilojoule.debug_logging`) (Default value = False)
        """
        if not isinstance(name, str):
            raise TypeError(f"Table() takes the table's name as text, not {name!r}")
        if name in SUBSTANCE_TABLES:
            self.kind, file = "substance", DATA_DIR / f"{name}.csv"
        elif name.lower() == "kp":
            self.kind, file = "Kp", DATA_DIR / "Kp.csv"
        elif name.lower() == "air":
            self.kind, file = "gas", GAS_DIR / "air.csv"
        else:
            try:
                gas = resolve_gas(name, ideal_gases(), "ideal-gas table", stacklevel=2)
            except ValueError as error:
                raise ValueError(
                    f"no combustion table named {name!r}: {error}. The tables are "
                    "'formation', 'fuels', 'air', 'Kp' and one per gas."
                ) from None
            self.kind, file = "gas", GAS_DIR / f"{gas}.csv"
        super().__init__(file=file, unit_system=unit_system, verbose=verbose)
        self.table_name = name
        # a gas table's values are in its gas's units, kJ/kmol_N2
        self._substance = None
        if self.kind == "gas":
            self._substance = _registry_substance("air" if file.stem == "air" else file.stem)
        if self.kind == "substance":
            self._name_column = self.df.columns[0]
            self._compositions = [formula_composition(f) for f in self.df["formula"]]
        elif self.kind == "Kp":
            del self.species, self.formula  # rows, not lookups
            T = self.df["T"].values.quantity.magnitude
            ln_kf = self.df["ln_Kf"].values.quantity.magnitude
            species = self.df["species"].to_numpy()
            self._kf = {name: (T[species == name], ln_kf[species == name])
                        for name in dict.fromkeys(species)}
            self.ln_Kf = self._ln_Kf
            self.ln_Kp = self._ln_Kp
            self.Kp = self._Kp
            self.T = self._T

    # Formation and fuels tables

    def _resolve(self, value, dep_sym):
        """The name of the substance a lookup value stands for

        A name, a phase, or text that matches no formula is returned as
        it is. A formula, matched as written or else by composition, gives
        the first substance listed with it, with a warning if there are
        others.
        """
        names = self.df[self._name_column]
        if (
            not isinstance(value, str)
            or (names == value).any()
            or (self.df["phase"] == value).any()
        ):
            return value
        mask = (self.df["formula"] == value).to_numpy()
        if not mask.any():
            composition = formula_composition(value)
            if composition is None:
                return value
            mask = [c == composition for c in self._compositions]
        substances = list(dict.fromkeys(names[mask]))
        if not substances:
            return value
        if len(substances) > 1:
            warnings.warn(
                f"{value} could be {_join(substances)}; using {substances[0]}. "
                f"Give the name to choose, e.g. {dep_sym}({substances[1]!r})",
                AmbiguousSubstanceWarning,
                stacklevel=3,
            )
        return substances[0]

    def _property_lookup(self, dep_sym, *args, verbose=False, **kwargs):
        """Look up `dep_sym` for the row the arguments pick, as in
        :meth:`kilojoule.tables._table.Table._property_lookup`, after
        resolving formulas to substances. If the arguments pick one
        substance in several phases, returns the gas with a warning."""
        if self.kind != "substance":
            result = super()._property_lookup(dep_sym, *args, verbose=verbose, **kwargs)
            if self._substance is None:
                return result
            return with_substance(result, self._substance)
        resolved = [self._resolve(arg, dep_sym) for arg in args]
        if "formula" in kwargs:
            name = self._resolve(kwargs["formula"], dep_sym)
            if name != kwargs["formula"]:
                del kwargs["formula"]
                kwargs.setdefault(self._name_column, name)
        result = super()._property_lookup(dep_sym, *resolved, verbose=verbose, **kwargs)
        if not isinstance(result, pd.Series):
            return self._in_row_units(result, self._matched[0])
        rows = self.df.loc[result.index]
        if rows[self._name_column].nunique() != 1:
            return result
        phases = list(rows["phase"])
        label = next((a for a in args if isinstance(a, str)), rows[self._name_column].iloc[0])
        warnings.warn(
            f"{label} is listed as {_join([PHASE_NAMES[p] for p in phases], 'and')}; "
            f"using the {PHASE_NAMES[phases[0]]}. Give the phase to choose, "
            f"e.g. {dep_sym}({label!r}, {phases[1]!r})",
            AmbiguousSubstanceWarning,
            stacklevel=2,
        )
        return self._in_row_units(result.iloc[0], result.index[0])

    def _in_row_units(self, value, row):
        """A formation or fuels table value in its row's substance's units,
        kJ/kmol_CO2"""
        substance = _registry_substance(self.df.loc[row, self._name_column])
        return value if substance is None else with_substance(value, substance)

    # Kp table

    def _ln_kp_series(self, reaction, stacklevel):
        """Temperatures in K and ln Kp of a reaction at each, where every gas has ln Kf"""
        nu = resolve_reaction(reaction, tuple(self._kf), "ln Kf data", stacklevel + 1)
        _table._record_libraries("NumPy")
        T = functools.reduce(np.intersect1d, (self._kf[name][0] for name in nu))
        ln_kp = sum(float(n) * np.interp(T, *self._kf[name]) for name, n in nu.items())
        return T, ln_kp

    @staticmethod
    def _at(T, T_K, values, label):
        """values interpolated at T"""
        if not T_K[0] <= T <= T_K[-1]:
            raise ValueError(f"{label} is tabulated from {T_K[0]:g} to {T_K[-1]:g} K, not at {T:g} K")
        return Quantity(float(np.interp(T, T_K, values)), "dimensionless")

    def _ln_Kf(self, species, T, verbose=False):
        """ln Kf of a gas at T: the equilibrium constant of its formation
        from its elements in their reference states, for pressures in bar"""
        name = resolve_gas(species, tuple(self._kf), "ln Kf data", stacklevel=2)
        _table._record_libraries("NumPy")
        return self._at(kelvin(T), *self._kf[name], f"ln Kf of {name}")

    def _ln_Kp(self, reaction, T, verbose=False):
        """ln Kp of a reaction at T, for partial pressures in bar"""
        T_K, ln_kp = self._ln_kp_series(reaction, stacklevel=2)
        return self._at(kelvin(T), T_K, ln_kp, f"ln Kp of {reaction}")

    def _Kp(self, reaction, T, verbose=False):
        """Kp of a reaction at T, for partial pressures in bar"""
        T_K, ln_kp = self._ln_kp_series(reaction, stacklevel=2)
        return np.exp(self._at(kelvin(T), T_K, ln_kp, f"Kp of {reaction}"))

    def _T(self, reaction, ln_Kp=None, Kp=None, verbose=False):
        """The temperature at which a reaction has the ln Kp or Kp given"""
        if (ln_Kp is None) == (Kp is None):
            raise TypeError("T() needs one of ln_Kp=... or Kp=...")
        target = ln_Kp if Kp is None else np.log(Kp)
        target = float(getattr(target, "magnitude", target))
        T_K, ln_kp = self._ln_kp_series(reaction, stacklevel=2)
        return Quantity(_crossing(T_K, ln_kp, target, reaction), "K")


@functools.cache
def _registry_substance(name):
    """The registry substance a table names, or None"""
    from kilojoule import substances

    try:
        return substances.get(name, warn=False)
    except substances.UnknownSubstanceError:
        return None


def _crossing(T, values, target, reaction):
    """The T at which straight lines through (T, values) reach target"""
    above = values >= target
    crossings = np.nonzero(above[1:] != above[:-1])[0]
    if len(crossings) != 1:
        where = ("nowhere" if not len(crossings) else
                 "at " + _join([f"{T[i]:g} K" for i in crossings], "and"))
        raise ValueError(
            f"ln Kp of {reaction} reaches {target:g} {where} between "
            f"{T[0]:g} and {T[-1]:g} K (it goes from {values[0]:g} to {values[-1]:g})"
        )
    i = crossings[0]
    return float(T[i] + (target - values[i]) * (T[i + 1] - T[i]) / (values[i + 1] - values[i]))


def _join(words, conjunction="or"):
    """'a', 'a or b', 'a, b or c'"""
    return " ".join([", ".join(words[:-1]), conjunction, words[-1]]) if len(words) > 1 else words[0]
