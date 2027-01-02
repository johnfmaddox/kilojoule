"""
    Cengel
    ~~~~~~
    Deprecated. kiloJoule no longer ships the property tables of Cengel
    and Boles, "Thermodynamics: An Engineering Approach", which are under
    copyright. ``Cengel.Table`` now opens a replacement built from public
    data, with the same lookups, and warns with
    :class:`~kilojoule.common.KilojouleDeprecationWarning`:

    ===============  ===============================================
    Cengel.Table     Opens instead
    ===============  ===============================================
    ``"A1"``         realfluid (CoolProp): M, R and critical point
    ``"A17"``        ``combustion.Table("air")``
    ``"A18"``        ``combustion.Table("N2")``
    ``"A19"``        ``combustion.Table("O2")``
    ``"A20"``        ``combustion.Table("CO2")``
    ``"A21"``        ``combustion.Table("CO")``
    ``"A22"``        ``combustion.Table("H2")``
    ``"A23"``        ``combustion.Table("H2O")``
    ``"A24"``        ``combustion.Table("O")``
    ``"A25"``        ``combustion.Table("OH")``
    ``"A26"``        ``combustion.Table("formation")``
    ``"A27"``        ``combustion.Table("fuels")``
    ``"A28"``        ``combustion.Table("Kp")``
    ===============  ===============================================

    Other tables raise :class:`~kilojoule.common.MissingDataFileError`.
    ``Cengel.Table(file=...)`` still reads a copy of a table you have,
    for now.

    The values differ slightly from the textbook's: they come from the
    NASA Glenn database rather than the JANAF tables, entropies are for
    1 bar rather than 1 atm, and Kp is for partial pressures in bar.

    To move a notebook, open the new tables directly (see
    :mod:`kilojoule.tables.combustion`)::

        from kilojoule.tables import combustion

        A26 = combustion.Table("formation")
        N2 = combustion.Table("N2")

    The recommended method, though, is the realfluid library
    (:mod:`kilojoule.realfluid`). It evaluates each fluid's reference
    equation of state at the state given, rather than interpolating along
    one pressure in a table, and covers about 120 fluids::

        from kilojoule import realfluid

        air = realfluid.Properties("Air")
        air.M, air.R, air.T_critical, air.p_critical
        N2 = realfluid.Properties("Nitrogen")
        N2.h_molar(T=T, p=p)
        N2.s_molar(T=T, p=p)

    For combustion, mind three things. realfluid's zero for h and s
    differs from one fluid to another, so use it for changes such as
    h(T) - h(T0), and the tables for absolute entropies and Gibbs
    functions. Water at 25 degC and 1 atm is a liquid there. And it has
    no O or OH. For Kp, :mod:`kilojoule.reactions` is recommended: it
    computes Kp of any reaction from the Gibbs functions, with no
    interpolation.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import warnings

from kilojoule.common import (
    AmbiguousUnitsError,  # noqa: F401 -- still importable from here
    KilojouleDeprecationWarning,
    MissingDataFileError,
)
from kilojoule.tables import _table, combustion
from kilojoule.units import Quantity
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

REPLACEMENTS = {
    "A17": "air", "A18": "N2", "A19": "O2", "A20": "CO2", "A21": "CO",
    "A22": "H2", "A23": "H2O", "A24": "O", "A25": "OH",
    "A26": "formation", "A27": "fuels", "A28": "Kp",
}

MESSAGE = """\
kilojoule.tables.Cengel is deprecated: kiloJoule no longer ships the property tables of Cengel and Boles. Cengel.Table now opens replacements built from public data (NASA, NIST, EPA), with the same lookups.

To move to the new tables, open them from kilojoule.tables.combustion:

    from kilojoule.tables import combustion
    A26 = combustion.Table("formation")  # was Cengel.Table("A26")
    A27 = combustion.Table("fuels")      # A27
    A28 = combustion.Table("Kp")         # A28
    air = combustion.Table("air")        # A17
    N2 = combustion.Table("N2")          # A18; also "O2" (A19), "CO2" (A20), "CO" (A21),
                                         # "H2" (A22), "H2O" (A23), "O" (A24), "OH" (A25)

The recommended method, though, is the realfluid library. It evaluates each fluid's reference equation of state at the state you give, instead of interpolating along one pressure in a table:

    from kilojoule import realfluid
    air = realfluid.Properties("Air")
    air.M, air.R, air.T_critical, air.p_critical  # was Cengel.Table("A1")
    N2 = realfluid.Properties("Nitrogen")
    N2.h_molar(T=T, p=p), N2.s_molar(T=T, p=p)

For combustion, realfluid's zero for h and s differs from one fluid to another, water at 25 degC and 1 atm is a liquid, and there is no O or OH: use it for changes such as h(T) - h(T0), and the tables for absolute entropies. For Kp, kilojoule.reactions is recommended: reactions.ln_Kp("O2 <-> 2 O", T) computes it from the Gibbs functions, with no interpolation.

The values differ slightly from the textbook's: entropies are for 1 bar, not 1 atm, and Kp is for pressures in bar. help(kilojoule.tables.Cengel) repeats this."""

# Point the warning at the notebook's import, past the import machinery.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.warn(
    MESSAGE,
    KilojouleDeprecationWarning,
    skip_file_prefixes=("<frozen importlib", os.path.dirname(importlib.__file__), _PACKAGE),
)


class Table(_table.Table):
    """Deprecated: opens the public replacement of a Cengel and Boles
    table (see :mod:`kilojoule.tables.Cengel`), or reads a copy of a
    table you pass as `file`.

    :param material: the table, e.g. ``"A26"``
    :param file: a copy of a table in kiloJoule's CSV format, read as it is
    :param unit_system: unit system used for return values (Default value = "kSI_K")
    :param verbose: show debug messages from this table's lookups
    :raises MissingDataFileError: for a table with no public replacement
    """

    def __new__(cls, material=None, file=None, unit_system="kSI_K", verbose=False):
        if file is not None:
            warnings.warn(
                "kilojoule.tables.Cengel is deprecated. Reading your own copy of a "
                "table still works for now; help(kilojoule.tables.Cengel) lists the "
                "public tables that replace the textbook's.",
                KilojouleDeprecationWarning,
                stacklevel=2,
            )
            return super().__new__(cls)
        key = re.sub(r"[\s\-]", "", str(material)).upper()
        if key == "A1":
            warnings.warn(
                'Cengel.Table("A1") is deprecated and now answers from realfluid '
                '(CoolProp). Use it directly: after "from kilojoule import '
                'realfluid", realfluid.Properties("Air").M, .R, .T_critical and '
                ".p_critical.",
                KilojouleDeprecationWarning,
                stacklevel=2,
            )
            return CriticalProperties()
        if key in REPLACEMENTS:
            new = REPLACEMENTS[key]
            kp = (
                ' For Kp, kilojoule.reactions is recommended: reactions.ln_Kp("O2 <-> 2 O", T) '
                "computes it from the Gibbs functions, with no interpolation."
                if new == "Kp" else ""
            )
            warnings.warn(
                f'Cengel.Table("{material}") is deprecated and now opens '
                f'combustion.Table("{new}"), built from public data. Open that '
                'instead, after "from kilojoule.tables import combustion".'
                f"{kp} help(kilojoule.tables.Cengel) explains the move.",
                KilojouleDeprecationWarning,
                stacklevel=2,
            )
            return combustion.Table(new, unit_system=unit_system, verbose=verbose)
        raise MissingDataFileError(
            f"Cengel and Boles's Table {material} no longer ships with kiloJoule, "
            "and has no public replacement. For properties at a state, use realfluid, "
            'e.g. realfluid.Properties("Water").h(T=T, p=p). To read your own copy '
            f'of the table, pass its file: Cengel.Table(file="{material}.csv").'
        )

    def __init__(self, material: str | None = None, file: Path | None = None, unit_system: str = "kSI_K",
                 verbose: bool = False) -> None:
        super().__init__(file=file, unit_system=unit_system, verbose=verbose)
        self.material = material


# Names in Table A-1 that CoolProp knows by another name.
_SYNONYMS = {"methylalcohol": "Methanol", "ethylalcohol": "Ethanol"}


def _normalize(name):
    return re.sub(r"[\s\-_,()]", "", name).lower()


@functools.cache
def _coolprop_names():
    """CoolProp's fluid names, keyed by their normalized names and aliases"""
    from kilojoule import realfluid

    names = {}
    for fluid in realfluid.fluids():
        names.setdefault(_normalize(fluid), fluid)
        for alias in realfluid._CP.get_fluid_param_string(fluid, "aliases").split(","):
            if alias:
                names.setdefault(_normalize(alias), fluid)
    return names


def coolprop_name(substance: str) -> str:
    """CoolProp's name for a substance as Table A-1 names it, trying the
    name, the code in parentheses ("R-134a") and the name without it"""
    names = _coolprop_names()
    tries = [substance, *re.findall(r"\(([^)]*)\)", substance), re.sub(r"\(.*?\)", "", substance)]
    for name in tries:
        key = _normalize(name)
        key = _normalize(_SYNONYMS.get(key, key))
        if key in names:
            return names[key]
    raise ValueError(
        f"realfluid (CoolProp) has no fluid named {substance!r}; "
        "realfluid.fluids() lists the names it knows"
    )


class CriticalProperties:
    """Table A-1's lookups, answered by realfluid: ``M``, ``R``,
    ``T_crit``, ``p_crit`` and ``v_molar_crit`` of a fluid by name, as
    ``A1.M("Air")``. Prefer ``realfluid.Properties("Air").M`` and its
    ``R``, ``T_critical`` and ``p_critical``."""

    _UNITS = {"M": "kg/kmol", "R": "kJ/kg/K", "T_crit": "K", "p_crit": "MPa",
              "v_molar_crit": "m^3/kmol"}

    def __init__(self) -> None:
        for column in self._UNITS:
            setattr(self, column, functools.partial(self._lookup, column))

    def _lookup(self, column, substance):
        from kilojoule import realfluid

        fluid = coolprop_name(substance)
        M = realfluid.PropsSI("molar_mass", fluid)  # kg/mol
        value = {
            "M": lambda: Quantity(M, "kg/mol"),
            "R": lambda: Quantity(realfluid.PropsSI("gas_constant", fluid) / M, "J/kg/K"),
            "T_crit": lambda: Quantity(realfluid.PropsSI("Tcrit", fluid), "K"),
            "p_crit": lambda: Quantity(realfluid.PropsSI("pcrit", fluid), "Pa"),
            "v_molar_crit": lambda: 1 / Quantity(realfluid.PropsSI("rhomolar_critical", fluid), "mol/m^3"),
        }[column]()
        return value.to(self._UNITS[column])

    def __repr__(self):
        return "Table A-1 lookups (M, R, T_crit, p_crit, v_molar_crit) from realfluid"
