"""
    Bergman
    ~~~~~~~
    Deprecated. kiloJoule no longer ships the property tables of Bergman,
    Lavine, Incropera and DeWitt, "Fundamentals of Heat and Mass
    Transfer", which are under copyright. ``Bergman.Properties`` now opens
    a replacement computed from public sources, with the same lookups
    (``oil.rho(T)``, ``oil.k(T)``, ...), and warns with
    :class:`~kilojoule.common.KilojouleDeprecationWarning`:

    ==========================  ==============================================
    Bergman.Properties          Opens instead
    ==========================  ==============================================
    ``"air"``                   ``realfluid.Properties("Air")`` at 1 atm
    ``"N2"``, ``"O2"``          ``"Nitrogen"``, ``"Oxygen"`` at 1 atm
    ``"H2"``, ``"He"``          ``"Hydrogen"``, ``"Helium"`` at 1 atm
    ``"co"``, ``"co2"``         ``"CarbonMonoxide"``, ``"CarbonDioxide"`` at 1 atm
    ``"ammonia"``               ``"Ammonia"`` at 1 atm
    ``"Steam"``                 ``"Water"`` at 1 atm
    ``"r134a"``, ``"r22"``      ``"R134a"``, ``"R22"``, saturated liquid (x = 0)
    ``"engine_oil_unused"``     ``realfluid.Properties("SAE 40 engine oil")``
    ``"ethylene_glycol"``       ``realfluid.Properties("ethylene glycol")``
    ``"glycerin"``              ``realfluid.Properties("glycerin")``
    ``"mercury"``               ``realfluid.Properties("mercury")``
    ==========================  ==============================================

    The gases and refrigerants come from CoolProp's reference equations of
    state, and carbon monoxide's viscosity and conductivity, which CoolProp
    lacks, from NASA's fits for dilute gases; the four liquids from cited
    correlations (``.source`` names them). The values differ somewhat from the textbook's. Engine oils in
    particular differ from one to another: the textbook's is more viscous
    than either the SAE 30 or the SAE 40 oil kiloJoule has. Each property
    holds over the range of temperature its source gives, which can be
    narrower than the textbook table's.

    ``Bergman.Properties(file=...)`` still reads a copy of a table you
    have, for now. Other names raise
    :class:`~kilojoule.common.MissingDataFileError`.

    To move a notebook, open the replacement directly::

        from kilojoule import realfluid

        oil = realfluid.Properties("SAE 40 engine oil")
        oil.rho(T), oil.mu(T), oil.nu(T), oil.k(T), oil.c_p(T), oil.Pr(T)
        air = realfluid.Properties("Air")
        air.conductivity(T=T, p=p)   # a gas needs its pressure too
"""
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
from kilojoule.aliases import PropertyNames, keywords
from kilojoule.units import Quantity

# table name (normalized) -> (CoolProp name, state) for the gases and
# refrigerants, or the name of a liquid kiloJoule computes itself
GASES = {
    "air": "Air", "n2": "Nitrogen", "o2": "Oxygen", "h2": "Hydrogen", "he": "Helium",
    "co": "CarbonMonoxide", "co2": "CarbonDioxide", "ammonia": "Ammonia", "steam": "Water",
}
SATURATED_LIQUIDS = {"r134a": "R134a", "r22": "R22"}
LIQUIDS = {
    "engineoilunused": "SAE 40 engine oil",
    "ethyleneglycol": "ethylene glycol",
    "glycerin": "glycerin",
    "mercury": "mercury",
}

MESSAGE = """\
kilojoule.tables.Bergman is deprecated: kiloJoule no longer ships the property tables of Bergman, Lavine, Incropera and DeWitt. Bergman.Properties now opens replacements computed from public sources, with the same lookups.

To move to them, open them from realfluid:

    from kilojoule import realfluid
    oil = realfluid.Properties("SAE 40 engine oil")  # was Bergman.Properties("engine_oil_unused")
    eg = realfluid.Properties("ethylene glycol")     # also "glycerin" and "mercury"
    oil.rho(T), oil.mu(T), oil.k(T), oil.c_p(T), oil.Pr(T)
    air = realfluid.Properties("Air")                # also "Nitrogen", "Water", "R134a", ...
    air.conductivity(T=T, p=p), air.Pr(T=T, p=p)     # a gas needs its pressure too

print(oil.source) names the source of each property. The values differ somewhat from the textbook's, and engine oils differ from one to another. help(kilojoule.tables.Bergman) repeats this."""

# Point the warning at the notebook's import, past the import machinery.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
warnings.warn(
    MESSAGE,
    KilojouleDeprecationWarning,
    skip_file_prefixes=("<frozen importlib", os.path.dirname(importlib.__file__), _PACKAGE),
)


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class Properties:
    """Deprecated: opens the public replacement of a Bergman table (see
    :mod:`kilojoule.tables.Bergman`), or reads a copy of a table you pass
    as `file`.

    :param material: the table's name, e.g. ``"engine_oil_unused"``
    :param file: a copy of a table in the two-header-row CSV format, read as it is
    :param unit_system: unit system used for return values (Default value = "kSI_K")
    :param verbose: show debug messages from a copy's lookups
    :raises MissingDataFileError: for a table with no public replacement
    """

    def __new__(cls, material=None, file=None, unit_system="kSI_K", verbose=False):
        from kilojoule import realfluid

        if file is not None:
            warnings.warn(
                "kilojoule.tables.Bergman is deprecated. Reading your own copy of a table "
                "still works for now; help(kilojoule.tables.Bergman) lists the public "
                "replacements for the textbook's tables.",
                KilojouleDeprecationWarning,
                stacklevel=2,
            )
            return _TableCopy(file, unit_system=unit_system, verbose=verbose)
        key = _normalize(material)
        if key in LIQUIDS:
            new = f'realfluid.Properties("{LIQUIDS[key]}")'
            replacement = realfluid.Properties(LIQUIDS[key], unit_system=unit_system)
        elif key in GASES:
            new = f'realfluid.Properties("{GASES[key]}") at p = 1 atm'
            replacement = _FixedState(GASES[key], unit_system, p=Quantity(1, "atm"))
        elif key in SATURATED_LIQUIDS:
            new = f'realfluid.Properties("{SATURATED_LIQUIDS[key]}") at x = 0'
            replacement = _FixedState(SATURATED_LIQUIDS[key], unit_system, x=Quantity(0, ""))
        else:
            raise MissingDataFileError(
                f"Bergman's table {material!r} no longer ships with kiloJoule, and has no "
                "public replacement. help(kilojoule.tables.Bergman) lists those that do. "
                "To read your own copy of the table, pass its file: "
                f'Bergman.Properties(file="{material}.csv").'
            )
        warnings.warn(
            f"Bergman.Properties({material!r}) is deprecated and now opens {new}, computed "
            'from public sources. Open that instead, after "from kilojoule import realfluid". '
            "help(kilojoule.tables.Bergman) explains the move.",
            KilojouleDeprecationWarning,
            stacklevel=2,
        )
        return replacement


class _FixedState(PropertyNames):
    """A realfluid fluid at a fixed pressure or quality, looked up by
    temperature alone as Bergman's tables were: ``air.k(T)``"""

    def __init__(self, fluid, unit_system, **state):
        from kilojoule import realfluid

        self._set_aliases(None)
        self._fluid = realfluid.Properties(fluid, unit_system=unit_system)
        self._state = state
        self.fluid = self.material = fluid
        self.unit_system = unit_system

    def __repr__(self):
        state = ", ".join(f"{k}={v.magnitude:g} {v.units:~}".rstrip() for k, v in self._state.items())
        return f"realfluid.Properties({self.fluid!r}) at {state}"

    def _kwargs(self, args, kwargs):
        kwargs = keywords(kwargs)
        T = kwargs.pop("T", None)
        if kwargs:
            raise TypeError(f"look up {self.fluid} by temperature only, not {sorted(kwargs)}")
        if args:
            if T is not None or len(args) > 1:
                raise TypeError(f"{self.fluid}: give one temperature")
            T = args[0]
        if T is None:
            raise TypeError(f"{self.fluid}: give the temperature, e.g. .rho(T)")
        return dict(T=T, **self._state)

    def _sources_subject(self):
        return self._fluid._sources_subject()

    def _sources_for(self, name):
        return self._fluid._sources_for(name)

    def _sources_software(self, name):
        return self._fluid._sources_software(name)

    def density(self, *args, **kwargs):
        return self._fluid.density(**self._kwargs(args, kwargs))

    def isobaric_specific_heat(self, *args, **kwargs):
        return self._fluid.isobaric_specific_heat(**self._kwargs(args, kwargs))

    @property
    def source(self):
        """Where this fluid's properties come from"""
        return self._fluid.source

    def _transport(self, method, args, kwargs):
        return getattr(self._fluid, method)(**self._kwargs(args, kwargs))

    def thermal_conductivity(self, *args, **kwargs):
        return self._transport("thermal_conductivity", args, kwargs)

    def dynamic_viscosity(self, *args, **kwargs):
        return self._transport("dynamic_viscosity", args, kwargs)

    def kinematic_viscosity(self, *args, **kwargs):
        return self._transport("kinematic_viscosity", args, kwargs)

    def thermal_diffusivity(self, *args, **kwargs):
        return self._transport("thermal_diffusivity", args, kwargs).to("m^2/s")

    def prandtl_number(self, *args, **kwargs):
        return self._transport("prandtl_number", args, kwargs)

    def isobaric_expansion_coefficient(self, *args, **kwargs):
        """Volumetric thermal expansion coefficient, -(1/rho)(d rho/dT) at constant p"""
        from kilojoule import realfluid

        state = self._kwargs(args, kwargs)
        T = state.pop("T")
        if not isinstance(T, Quantity):
            from kilojoule.common import input_units_from_type

            T = Quantity(T, input_units_from_type("temperature", self.unit_system))
        (name, value), = state.items()
        symbol, value = ("P", value.to("Pa").magnitude) if name == "p" else ("Q", value.magnitude)
        result = realfluid.PropsSI("isobaric_expansion_coefficient", "T", T.to("K").magnitude,
                                   symbol, value, self.fluid)
        return Quantity(result, "1/K")

    def _fluid_units(self, quantity_type):
        from kilojoule.common import preferred_units_from_type

        return preferred_units_from_type(quantity_type, self.unit_system)


class _TableCopy:
    """A copy of a Bergman table you supply, in the two-header-row CSV
    format (property symbols, then units), interpolated linearly against
    one column: ``table.k(T=...)``, or ``table.k(T)`` with the column
    told by the value's units"""

    def __init__(self, file, unit_system="kSI_K", verbose=False):
        import pandas as pd
        import pint_pandas  # noqa: F401 -- registers the .pint accessor

        self.file = file
        self.unit_system = unit_system
        self.verbose = verbose
        self.df = pd.read_csv(file, header=[0, 1]).pint.quantify(level=-1)
        self.symbol_to_units = {col: str(self.df[col][0].units) for col in self.df.columns}
        self.units_to_symbol = {}
        for symbol, units in self.symbol_to_units.items():
            self.units_to_symbol.setdefault(units, []).append(symbol)
        self.properties = self.symbol_to_units.keys()
        for symbol in self.properties:
            setattr(self, symbol, functools.partial(self._lookup, symbol))

    def _identify_symbol(self, value):
        import pint

        for units, symbols in self.units_to_symbol.items():
            try:
                value.to(units)
            except pint.DimensionalityError:
                continue
            if len(symbols) > 1:
                raise AmbiguousUnitsError(
                    f"{value} could be any of {symbols}; give one by keyword, e.g. "
                    + " or ".join(f"func({s}={value})" for s in symbols))
            return symbols[0]
        raise ValueError(f"no column of {self.file} has units like {value}")

    def _lookup(self, symbol, *args, **kwargs):
        import numpy as np

        from ._table import _record_libraries

        given = [(self._identify_symbol(arg), arg) for arg in args] + list(kwargs.items())
        if len(given) != 1:
            raise TypeError(f"look {symbol} up by one property, e.g. .{symbol}(T=T)")
        (indep, value), = given
        x = self.df[indep].values.quantity.magnitude
        y = self.df[symbol].values.quantity.magnitude
        x_value = value.to(self.symbol_to_units[indep]).magnitude
        if not min(x) <= x_value <= max(x):
            raise ValueError(f"{indep} = {value} is outside {self.file}")
        _record_libraries("pandas", "NumPy")
        order = np.argsort(x)
        return Quantity(float(np.interp(x_value, x[order], y[order])),
                        self.symbol_to_units[symbol])
