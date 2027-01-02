"""
    common
    ~~~~~~
    Shared utilities used across the package: standard/normal
    temperature-pressure constants, symbol/unit-type/unit-system
    lookup tables, `AmbiguousUnitsError`, `AmbiguousSubstanceWarning`,
    `KilojouleDeprecationWarning`, `MissingDataFileError`,
    `MissingPropertyError`, and `get_caller_namespace`.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from . import units
import inspect
import types
import warnings

if TYPE_CHECKING:
    from .units import Quantity

STP = {"T": units.Quantity(0, "degC"), "p": units.Quantity(1, "bar")}
NTP = {"T": units.Quantity(20, "degC"), "p": units.Quantity(1, "atm")}


class AmbiguousUnitsError(Exception):
    """Raised when a value's units match more than one property symbol,
    so the intended property cannot be inferred from units alone."""

    pass


class AmbiguousSubstanceWarning(UserWarning):
    """Warned when a lookup names a substance ambiguously -- a formula
    shared by several isomers, or a substance listed in more than one
    phase -- and a default was used. The message names the default and
    how to choose another."""


class KilojouleDeprecationWarning(DeprecationWarning):
    """The warning for something kiloJoule will remove, with what to use
    in its place::

        from kilojoule.tables import Bergman     # an older notebook's line
        oil = Bergman.Properties("engine_oil_unused")
        # KilojouleDeprecationWarning: Bergman.Properties('engine_oil_unused') is
        # deprecated and now opens realfluid.Properties("SAE 40 engine oil"), ...
        oil = kj.realfluid.Properties("SAE 40 engine oil")   # what to write in its place

    Python hides most deprecation warnings. kiloJoule always shows this
    one, because the notebook's author is the one who has to act on it.
    """


class ProfileNotFoundWarning(UserWarning):
    """The warning from ``kj.setup(profile=...)`` when no settings file
    defines the profile::

        kj.setup("thermo", profile="me321")   # in a folder with no kilojoule.toml
        # ProfileNotFoundWarning: No profile named 'me321'. kiloJoule looked in: ...
        # Going on with the preset's defaults instead.

    A notebook copied away from its course's ``kilojoule.toml`` gets it.
    ``kj.setup()`` goes on with the preset's own settings, and the message
    says where kiloJoule looked.
    """


class OutOfRangeWarning(UserWarning):
    """The warning for a state outside the range a substance's properties
    were fitted to::

        water = kj.realfluid.Properties("water")
        T_1 = Quantity(2200, "K")
        p_1 = Quantity(100, "kPa")
        h_1 = water.specific_enthalpy(temperature=T_1, pressure=p_1)
        # OutOfRangeWarning: Water at a temperature of 2200 K is beyond 2000 K, the
        # highest its equation of state covers (T_max). ...
        water.T_max   # 2000 K

    Above a fluid's highest temperature, say, the value is extrapolated
    and may be far off. The message names the limit.
    """


# Shown every time, not once per line, so a re-run cell warns again.
warnings.filterwarnings("always", category=AmbiguousSubstanceWarning)
warnings.filterwarnings("always", category=OutOfRangeWarning)
warnings.filterwarnings("always", category=KilojouleDeprecationWarning)
warnings.filterwarnings("always", category=ProfileNotFoundWarning)


class MissingDataFileError(FileNotFoundError):
    """Raised when a textbook property table is not available: a table
    of Cengel and Boles's, or of Bergman et al.'s, that kilojoule has no
    public replacement for.

    Textbook data files are not distributed with kilojoule for copyright
    reasons. The message says what to use instead, or how to read a copy
    obtained separately (e.g. from your course materials).
    """

    pass


class MissingPropertyError(LookupError):
    """Raised when kilojoule has no public data for a property of a
    material, e.g. the specific heat of gold in :mod:`kilojoule.solid`.
    The message names the property and the material."""


def invert_dict(original_dict: dict[str, Any], replace_empty_string: bool = True) -> dict[str, str]:
    """Invert a dictionary of lists: each item of a list becomes a key,
    with the list's own key as its value

    :param original_dict: a dictionary whose values are lists
    :param replace_empty_string: ``True`` replaces a value of ``" "`` with
        ``None``
    :returns: the inverted dictionary
    """
    new_dict = {value: key for key in original_dict for value in original_dict[key]}
    if replace_empty_string:
        for key, val in new_dict.items():
            if val == " ":
                new_dict[key] = None
    return new_dict


# Associate common variable symbols with quantity types
type_to_symb_dict = {
    "time": ["t", "time"],
    "temperature": ["T", "Temp", "Tdb", "T_db", "Twb", "T_wb"],
    "pressure": ["p"],
    "specific volume": ["v", "v_a", "vol"],
    "volume": ["V", "Vol", "Volume"],
    "mass specific internal energy": [
        "u",
    ],
    "mass specific enthalpy": ["h"],
    "molar specific internal energy": ["u_bar", "h_bar", "hbar", "ubar"],
    "molar specific enthalpy": ["h_bar", "hbar"],
    "energy": [
        "E",
        "Q",
        "W",
        "PE",
        "KE",
        "DeltaE",
        "DeltaKE",
        "DeltaPE",
        "Delta_E",
        "Delta_KE",
        "Delta_PE",
    ],
    "power": ["Wdot", "W_dot", "Qdot", "Q_dot", "Pow", "pow", "Power", "power"],
    "mass specific entropy": ["s"],
    "molar specific entropy": ["s_bar", "entropy_molar"],
    "entropy": ["S", "entropy", "Entropy"],
    "mass density": ["rho", "d", "density"],
    "mass": ["m", "mass"],
    "mass dry air": ["m_a", "ma", "m_dry_air"],
    "mass humid air": ["m_ha", "mha", "m_humid_air"],
    "mass water": ["m_w", "mw", "m_water", "mwater"],
    "molar density": ["rhobar", "rho_bar", "dbar", "d_bar"],
    "moles": ["N"],
    "moles dry air": ["N_a", "N_da", "Na", "Nda"],
    "moles humid air": ["N_ha", "Nha"],
    "moles water": ["N_w", "Nw"],
    "mass flow rate": [
        "mdot",
        "m_dot",
        "mass_flow",
        "m_flow",
        "m_flowrate",
        "mass_flowrate",
    ],
    "molar flow rate": ["Ndot", "N_dot", "Nflow", "N_flow", "Nflowrate", "N_flowrate"],
    "volumetric flow rate": ["Vdot", "V_dot", "Vol_dot", "Vol_flow", "V_flow"],
    "velocity": ["Vel", "vel", "velocity", "Velocity", "a", "speed_of_sound", "speed"],
    "mass specific heat": [
        "c",
        "C",
        "cp",
        "cv",
        "Cp",
        "Cv",
        "c_p",
        "c_v",
        "C_p",
        "C_v",
    ],
    "molar specific heat": [
        "c_mol",
        "C_mol",
        "cpmol",
        "cvmol",
        "Cpmol",
        "Cvmol",
        "c_p_mol",
        "c_v_mol",
        "C_p_mol",
        "C_v_mol",
        "cbar",
        "Cbar",
        "cpbar",
        "cvbar",
        "Cpbar",
        "Cvbar",
        "c_p_bar",
        "c_v_bar",
        "C_p_bar",
        "C_v_bar",
    ],
    "specific gas constant": ["R"],
    "gas constant": ["Rbar", "R_bar", "R_univ", "Runiv"],
    "thermal conductivity": ["cond", "Cond", "conductivity", "Conductivity"],
    "dynamic viscosity": ["mu", "viscosity", "visc"],
    "kinematic viscosity": ["nu", "viscosity_kinematic", "visc_kin"],
    " ": ["x", "quality", "phase"],
}
symb_to_type_dict = invert_dict(type_to_symb_dict)

# Default CoolProps units for symbols
CP_units_to_symb = {
    "K": ["T", "T_critical", "T_triple", "T_max", "T_min", "T_freeze", "T_reducing"],
    "Pa": ["p", "p_critical", "p_triple", "p_max", "p_min", "p_reducing"],
    "kg/m^3": ["D"],
    "mol/m^3": ["Dmolar"],
    "m^3/kg": ["v"],
    "m^3/mol": ["vmolar"],
    "J/kg": ["u", "h", "g", "HelmholtzMass"],
    "J/mol": ["umolar", "hmolar", "gmolar", "HelmholtzMolar"],
    "J/kg/K": ["C", "CpMass", "CvMass", "s"],
    "J/mol/K": ["CpMolar", "CvMolar", "smolar"],
    "kg/mol": ["M", "molar_mass"],
    "m/s": ["speed_of_sound"],
    "W/m/degK": ["conductivity"],
    "Pa*s": ["viscosity"],
    " ": ["phase", "Q", "Prandtl"],
}
CP_symb_to_units = invert_dict(CP_units_to_symb)
CP_symbUpper_to_units = {k.upper(): v for k, v in CP_symb_to_units.items()}

predefined_unit_types = {
    "T": "temperature",
    "p": "pressure",
    "v": "specific volume",
    "v_da": "dry air specific volume",
    "v_ha": "humid air specific volume",
    "Vol": "volume",
    "Vel": "velocity",
    "u": "specific energy",
    "U": "energy",
    "h": "specific energy",
    "h_da": "dry air specific energy",
    "h_ha": "humid air specific energy",
    "H": "energy",
    "s": "specific entropy",
    "s_da": "dry air specific entropy",
    "S": "entropy",
    "x": "vapor quality",
    "d": "density",
    "rho": "density",
    "m": "mass",
    "mdot": "mass flow rate",
    "Vdot": "volumetric flow rate",
    "Phase": "string",
    "C": "specific heat",
    "omega": "humidity ratio",
}

predefined_unit_systems = {
    # Define common unit systems for quickly defining preferred units
    "SI": {
        "temperature": "K",
        "pressure": "Pa",
        "specific volume": "m^3/kg",
        "volume": "m^3",
        "density": "kg/m^3",
        "molar density": "mol/m^3",
        "molar specific volume": "m^3/mol",
        "specific energy": "J/kg",
        "molar specific energy": "J/mol",
        "energy": "J",
        "specific entropy": "J/kg/K",
        "molar specific entropy": "J/mol/K",
        "entropy": "J/K",
        "vapor quality": " ",
        "mass": "kg",
        "molar mass": "kg/kmol",
        "mass flow rate": "kg/s",
        "volumetric flow rate": "m^3/s",
        "string": " ",
        "specific heat": "J/kg/K",
        "molar specific heat": "J/mol/K",
        "velocity": "m/s",
        "conductivity": "W/m/K",
        "viscosity": "Pa*s",
        "surface tension": "N/m",
        "expansion coefficient": "1/K",
        "dry air specific volume": "m^3/kg_dry_air",
        "humid air specific volume": "m^3/kg_humid_air",
        "dry air specific energy": "J/kg_dry_air",
        "humid air specific energy": "J/kg_humid_air",
        "dry air specific heat": "J/kg_dry_air/K",
        "humid air specific heat": "J/kg_humid_air/K",
        "dry air specific entropy": "J/kg_dry_air/K",
        "humid air specific entropy": "J/kg_humid_air/K",
        "water mole fraction": "mole_water/mole_humid_air",
        "humidity ratio": "kg_water/kg_dry_air",
        "dimensionless": " ",
    },
    "kSI": {
        "temperature": "K",
        "pressure": "kPa",
        "specific volume": "m^3/kg",
        "volume": "m^3",
        "density": "kg/m^3",
        "molar density": "kmol/m^3",
        "molar specific volume": "m^3/kmol",
        "specific energy": "kJ/kg",
        "molar specific energy": "kJ/kmol",
        "energy": "kJ",
        "specific entropy": "kJ/kg/K",
        "molar specific entropy": "kJ/kmol/K",
        "entropy": "kJ/K",
        "vapor quality": " ",
        "mass": "kg",
        "molar mass": "kg/kmol",
        "mass flow rate": "kg/s",
        "volumetric flow rate": "m^3/s",
        "string": " ",
        "specific heat": "kJ/kg/K",
        "molar specific heat": "kJ/kmol/K",
        "velocity": "m/s",
        "conductivity": "W/m/K",
        "viscosity": "Pa*s",
        "surface tension": "N/m",
        "expansion coefficient": "1/K",
        "dry air specific volume": "m^3/kg_dry_air",
        "humid air specific volume": "m^3/kg_humid_air",
        "dry air specific energy": "kJ/kg_dry_air",
        "humid air specific energy": "kJ/kg_humid_air",
        "dry air specific heat": "kJ/kg_dry_air/K",
        "humid air specific heat": "kJ/kg_humid_air/K",
        "dry air specific entropy": "kJ/kg_dry_air/K",
        "humid air specific entropy": "kJ/kg_humid_air/K",
        "water mole fraction": "mole_water/mole_humid_air",
        "humidity ratio": "kg_water/kg_dry_air",
        "dimensionless": " ",
    },
    "USCS_R": {
        "temperature": "degR",
        "pressure": "psi",
        "specific volume": "ft^3/lb",
        "volume": "ft^3",
        "density": "lb/ft^3",
        "molar density": "lbmol/ft^3",
        "molar specific volume": "ft^3/lbmol",
        "specific energy": "Btu/lb",
        "molar specific energy": "Btu/lbmol",
        "energy": "Btu",
        "specific entropy": "Btu/lb/degR",
        "entropy": "Btu/degR",
        "vapor quality": " ",
        "mass": "lb",
        "molar mass": "lb/lbmol",
        "mass flow rate": "lb/s",
        "volumetric flow rate": "m^3/s",
        "string": " ",
        "specific heat": "Btu/lb/degR",
        "molar specific heat": "Btu/lbmol/degR",
        "velocity": "ft/s",
        "conductivity": "Btu/hr/ft/degR",
        "viscosity": "lbf*s/ft^2",
        "surface tension": "lbf/ft",
        "expansion coefficient": "1/delta_degF",
        "dry air specific volume": "ft^3/lb_dry_air",
        "humid air specific volume": "ft^3/lb_humid_air",
        "dry air specific energy": "Btu/lb_dry_air",
        "humid air specific energy": "Btu/lb_humid_air",
        "dry air specific heat": "Btu/lb_dry_air/degR",
        "humid air specific heat": "Btu/lb_humid_air/degR",
        "dry air specific entropy": "Btu/lb_dry_air/degR",
        "humid air specific entropy": "Btu/lb_humid_air/degR",
        "water mole fraction": "mole_water/mole_humid_air",
        "humidity ratio": "lb_water/lb_dry_air",
        "dimensionless": " ",
    },
}
# A unit system with temperatures shown in degC or degF gives the same
# values as its absolute twin: temperatures in K (degR), and specific heats,
# entropies and conductivities per K (degR). Only how temperatures are
# shown differs (see DISPLAY_TEMPERATURES).
predefined_unit_systems["SI_C"] = predefined_unit_systems["SI"]
predefined_unit_systems["kSI_C"] = predefined_unit_systems["kSI"]
predefined_unit_systems["USCS_F"] = predefined_unit_systems["USCS_R"]
predefined_unit_systems["English_F"] = predefined_unit_systems["USCS_F"]
predefined_unit_systems["English_R"] = predefined_unit_systems["USCS_R"]
predefined_unit_systems["Metric_C"] = predefined_unit_systems["kSI_C"]
predefined_unit_systems["Metric_K"] = predefined_unit_systems["kSI"]
predefined_unit_systems["kSI_K"] = predefined_unit_systems["kSI"]
predefined_unit_systems["SI_K"] = predefined_unit_systems["SI"]


default_isoline_colors = {
    "T": [0.8, 0.8, 0.0, 0.4],
    "p": [0.0, 0.8, 0.8, 0.4],
    "v": [0.8, 0.0, 0.8, 0.4],
    "h": [0.8, 0.0, 0.0, 0.4],
    "s": [0.0, 0.8, 0.0, 0.4],
    "x": [0.4, 0.4, 0.4, 0.4],
}

# Set default preferred units (this can be redefined on the fly after importing)
units.preferred_units = "SI_C"  # 'SI_C', 'SI_K', 'English_F', 'English_R'


def preferred_units_from_symbol(symbol: str, unit_system: str = "SI_C") -> str:
    """The units a unit system uses for a variable, by the variable's name

    :param symbol: the variable's name, such as ``"T"``
    :param unit_system: the unit system, by name
    :returns: the units, as text
    """
    return predefined_unit_systems[unit_system][predefined_unit_types[symbol]]


#: The unit each unit system shows absolute temperatures in, where that
#: isn't the unit they're stored in
DISPLAY_TEMPERATURES = {
    "SI_C": "degC",
    "kSI_C": "degC",
    "Metric_C": "degC",
    "USCS_F": "degF",
    "English_F": "degF",
}


def display_temperature(unit_system: str) -> str | None:
    """The unit `unit_system` shows temperatures in, ``"degC"`` or
    ``"degF"``, or ``None`` if it shows them as stored (K, degR)

    :raises KeyError: for an unknown unit system
    """
    predefined_unit_systems[unit_system]
    return DISPLAY_TEMPERATURES.get(unit_system)


def input_units_from_type(quantity_type: str, unit_system: str = "SI_C") -> str:
    """The units a plain number given for a `quantity_type` is read in:
    the unit system's units, with temperatures in the unit they're shown
    in (a plain ``T=30`` in a degC system is 30 degC)"""
    if quantity_type == "temperature" and display_temperature(unit_system):
        return display_temperature(unit_system)
    return preferred_units_from_type(quantity_type, unit_system)


def to_preferred(quantity: Quantity, quantity_type: str, unit_system: str) -> Quantity:
    """`quantity` in `unit_system`'s units for `quantity_type`, an absolute
    temperature marked with the unit the system shows it in (see
    :func:`kilojoule.units.mark_temperature`)"""
    from .units import mark_temperature

    result = quantity.to(preferred_units_from_type(quantity_type, unit_system))
    return mark_temperature(result, display_temperature(unit_system))


def preferred_units_from_type(quantity_type: str, unit_system: str = "SI_C") -> str:
    """The units a unit system uses for a kind of quantity

    :param quantity_type: the kind of quantity, such as ``"temperature"``
    :param unit_system: the unit system, by name
    :returns: the units, as text
    """
    return predefined_unit_systems[unit_system][quantity_type]


# Adapted from: https://stackoverflow.com/questions/6618795/get-locals-from-calling-namespace-in-python
def past_indexing(frame: types.FrameType | None) -> types.FrameType | None:
    """The code that reads a table's entry, from `frame`, which asked the
    column for it: the one before, if that is a quantity's own indexing
    (``x[1]``, with ``x`` an independent variable too)"""
    if frame is not None and frame.f_code is units.Quantity.__getitem__.__code__:
        return frame.f_back
    return frame


def get_caller_namespace(n: int = 2) -> dict[str, Any]:
    """Get the local variables in the caller's frame, `n` frames up.

    At a notebook cell's top level this is the notebook's own globals
    dict, so names a calculation assigns land in the notebook. Inside a
    function, Python 3.13+ returns a live ``FrameLocalsProxy`` instead
    (PEP 667), which ``eval``/``exec`` reject as a namespace ("globals
    must be a real dict"), so it's copied to a plain dict -- the same
    snapshot earlier Pythons returned.

    Frames of :func:`kilojoule._logging.verbose_logging`'s wrapper aren't
    counted, so a decorated function sees its own caller. A ``%%kilojoule``
    statement's lenient local namespace gives the notebook's namespace
    behind it.
    """
    frame = inspect.currentframe()
    try:
        for _ in range(n):
            frame = frame.f_back
            while frame.f_globals.get("__name__") == "kilojoule._logging":
                frame = frame.f_back
        result = frame.f_locals
    finally:
        del frame
    if not isinstance(result, dict) and type(result).__name__ == "FrameLocalsProxy":
        result = dict(result)
    # a %%kilojoule statement with unknowns runs with a lenient local
    # namespace in front of the notebook's (kilojoule._showcalc.unknowns)
    return getattr(result, "kilojoule_namespace", result)
