"""
    realfluid
    ~~~~~~~~~
    Real-fluid thermodynamic properties, backed by CoolProp. See
    :class:`Properties` for the main entry point. A fluid is named as
    kiloJoule's substance registry takes it (:mod:`kilojoule.substances`):
    a name (``"water"``, ``"carbon dioxide"``, CoolProp's ``"R134a"``), a
    formula, a CAS number, InChI or InChIKey.

    Where h and s are zero follows the convention
    (:mod:`kilojoule.conventions`): under ``"standard"``, the default,
    CoolProp's reference state for each fluid (the steam tables' zero for
    water, IIR for R-134a), except air, whose zero is ASHRAE's (h = s = 0
    at 0 degC and 101.325 kPa), the same as in :mod:`kilojoule.humidair`.

    A few liquids CoolProp lacks -- engine oils, ethylene glycol, glycerin
    and mercury -- kiloJoule computes itself from cited correlations, at
    atmospheric pressure; ``Properties("mercury")`` opens one and
    :func:`liquids` lists them (see :mod:`kilojoule._backends._liquids`).

    Where CoolProp has no viscosity or thermal conductivity model for a
    gas, such as carbon monoxide, kiloJoule uses NASA's fit for the dilute
    gas, for states up to 5% of the critical density (see
    :mod:`kilojoule._backends._gas_transport`). ``Properties(...).source`` names
    the source of each property.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import warnings
from typing import TYPE_CHECKING, Any

from .units import STATE_INPUTS, Quantity, SubstanceUnits, ureg
from .common import (
    invert_dict,
    CP_symbUpper_to_units,
    preferred_units_from_type,
    preferred_units_from_symbol,
    input_units_from_type,
    to_preferred,
    AmbiguousUnitsError,
    OutOfRangeWarning,
)
from .plotting import PropertyPlot
from .aliases import PropertyNames, keywords
from . import _broadcast, conventions, substances
from ._backends import _gas_transport, _liquids
from ._backends._liquids import LiquidProperties, liquids
from ._lazy import LazyModule
from ._logging import verbose_logging
from ._setup import session_unit_system
from ._uncertainty import _core as _uncertainty, _digits
import numpy as np

if TYPE_CHECKING:
    from .references import Correlation, Reference
    from .substances import Substance

logger = logging.getLogger(__name__)

# CoolProp takes over a second to import, so it loads when the first
# property is looked up rather than with kilojoule
CoolProp = LazyModule("CoolProp")
_CP = LazyModule("CoolProp.CoolProp")


def __getattr__(name):
    """CoolProp's `PropsSI`, `PhaseSI` and `FluidsList`, still reachable as
    ``realfluid.PropsSI`` etc. but loaded on first use"""
    if name in ("PropsSI", "PhaseSI", "FluidsList"):
        return getattr(_CP, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Default CoolProps units for symbols
CP_units_to_symb = {
    "K": ["T", "T_critical", "T_triple", "T_max", "T_min", "T_freeze", "T_reducing"],
    "Pa": ["p", "p_critical", "p_triple", "p_max", "p_min", "p_reducing"],
    "kg/m^3": ["D", "rhomass"],
    "mol/m^3": ["Dmolar"],
    "m^3/kg": ["v"],
    "m^3/mol": ["vmolar"],
    "J/kg": ["u", "h", "g", "HelmholtzMass", "hmass", "umass"],
    "J/mol": ["umolar", "hmolar", "gmolar", "HelmholtzMolar"],
    "J/kg/K": ["C", "CpMass", "CvMass", "s", "smass"],
    "J/mol/K": ["CpMolar", "CvMolar", "smolar", "GAS_CONSTANT"],
    "kg/mol": ["M", "molar_mass", "MOLARMASS"],
    "m/s": ["speed_of_sound"],
    "W/m/delta_degC": ["conductivity"],
    "Pa*s": ["viscosity"],
    "N/m": ["surface_tension"],
    "1/K": ["isobaric_expansion_coefficient"],
    " ": ["phase", "Q", "Prandtl", "x"],
}
CP_symb_to_units = invert_dict(CP_units_to_symb)
CP_symbUpper_to_units = {k.upper(): v for k, v in CP_symb_to_units.items()}

CP_symb_to_local_symb = {
    "Q": "x",
    "CpMass": "Cp",
    "CvMass": "Cv",
    "CpMolar": "Cp_molar",
    "CvMolar": "Cv_molar",
    "smolar": "s_molar",
    "umolar": "u_molar",
    "hmolar": "h_molar",
    "gmolar": "g_molar",
    "vmolar": "v_molar",
    "HelmholtzMass": "Helmholtz",
    "HelmholtzMolar": "Helmholtz_molar",
    "D": "density",
    "DMolar": "density_molar",
}

CP_type_to_symb = {
    "temperature": [
        "T",
        "T_critical",
        "T_triple",
        "T_max",
        "T_min",
        "T_freeze",
        "T_reducing",
    ],
    "pressure": ["p", "p_critical", "p_triple", "p_max", "p_min", "p_reducing"],
    "density": ["D"],
    "specific volume": ["v"],
    "molar density": ["Dmolar"],
    "molar specific volume": ["vmolar"],
    "specific energy": ["u", "h", "g", "HelmholtzMass"],
    "molar specific energy": ["umolar", "hmolar", "gmolar", "HelmholtzMolar"],
    "specific heat": ["C", "CpMass", "CvMass", "s"],
    "molar specific heat": ["CpMolar", "CvMolar", "smolar", "gas_constant"],
    "molar mass": ["M", "molar_mass", "MOLARMASS"],
    "velocity": ["speed_of_sound"],
    "conductivity": ["conductivity"],
    "viscosity": ["viscosity"],
    "surface tension": ["surface_tension"],
    "expansion coefficient": ["isobaric_expansion_coefficient"],
    "dimensionless": ["phase", "Q", "Prandtl"],
}
CP_symb_to_type = invert_dict(CP_type_to_symb)

# the kind of quantity of each symbol a lookup's input goes to CoolProp by:
# it says which of the unit system's units a plain number is read in
_CP_INPUT_TYPES = {
    "T": "temperature",
    "P": "pressure",
    "V": "specific volume",
    "D": "density",
    "U": "specific energy",
    "H": "specific energy",
    "S": "specific heat",
    "Q": "dimensionless",
    "UMOLAR": "molar specific energy",
    "HMOLAR": "molar specific energy",
    "SMOLAR": "molar specific heat",
    "DMOLAR": "molar density",
}

CP_kw_to_AS = {
    "d": "Dmass",
    "rho": "Dmass",
    "v": "Dmass",
    "d_molar": "Dmolar",
    "h": "Hmass",
    "h_molar": "Hmolar",
    "T": "T",
    "p": "P",
    "x": "Q",
    "Q": "Q",
    "s": "Smass",
    "s_molar": "Smolar",
    "u": "Umass",
    "u_molar": "Umolar",
}
CP_AS_to_kw = invert_dict(CP_kw_to_AS)

CP_kw_to_AS_desired = {
    "d": "rhomass",
    "rho": "rhomass",
    "v": "rhomass",
    "d_molar": "rhomolar",
    "h": "hmass",
    "h_molar": "hmolar",
    "T": "T",
    "p": "p",
    "x": "Q",
    "Q": "Q",
    "s": "smass",
    "s_molar": "smolar",
    "u": "umass",
    "u_molar": "umolar",
    "T_triple": "Ttriple",
}


# properties a convention moves by a constant (kilojoule.conventions),
# as inputs: keyword -> (kind of constant, unit type of a plain number)
_SHIFTED_INPUTS = {
    "h": ("h", "specific energy"),
    "u": ("h", "specific energy"),
    "s": ("s", "specific heat"),
    "h_molar": ("h_molar", "molar specific energy"),
    "u_molar": ("h_molar", "molar specific energy"),
    "s_molar": ("s_molar", "molar specific heat"),
}
# and as results: PropertyLookup's name -> kind
_SHIFTED_OUTPUTS = {"h": "h", "u": "h", "s": "s", "hmolar": "h_molar", "umolar": "h_molar",
                    "smolar": "s_molar"}


def _resolve(fluid):
    """(the registry substance, CoolProp's name) for `fluid`; a CoolProp
    mixture or backend string is (None, the string)

    :raises ValueError: for a substance CoolProp doesn't have
    """
    if isinstance(fluid, str) and any(mark in fluid for mark in ("::", "&", "[")):
        return None, fluid
    substance = substances.get(fluid, stacklevel=3)
    if getattr(substance, "species_state", None) is not None:
        return substance, None  # its rows give the composition, at each use
    if getattr(substance, "mole_fractions", None) is not None:  # kj.Mixture
        key = substance.coolprop
        _check_pairs(substance)
        return substance, key
    key = substance.sources.get("coolprop")
    if key is None:
        if substance.name == "humid air":
            hint = "; humidair.Properties() has humid air"
        elif substance.ideal_gas:
            hint = f"; idealgas.Properties({substance.name!r}) has it as an ideal gas"
        else:
            hint = ""
        raise ValueError(f"CoolProp has no equation of state for {substance}, so "
                         f"realfluid can't open it{hint}")
    return substance, key


_PAIR = re.compile(r"binary pair \[([^,\]]+),([^\]]+)\]")


def _check_pairs(mixture):
    """Raise ValueError if CoolProp lacks the binary interaction
    parameters of a pair of `mixture`'s components"""
    import CoolProp

    names = [sub.sources["coolprop"] for sub in mixture.mole_fractions]
    if len(names) < 2:
        return
    try:
        CoolProp.AbstractState("HEOS", "&".join(names))
    except ValueError as error:
        found = _PAIR.search(str(error))
        if found is None:
            raise ValueError(f"CoolProp can't open {mixture.name} ({' & '.join(names)}): "
                             f"{error}") from None
        pair = []
        for cas in found.groups():
            try:
                pair.append(substances.get(cas.strip()).name)
            except Exception:
                pair.append(cas.strip())
        raise ValueError(
            f"CoolProp has no binary interaction parameters for {pair[0]} with {pair[1]}, so "
            f"realfluid can't evaluate {mixture.name}. idealgas.Properties() evaluates it as an "
            "ideal gas.") from None


def fluids() -> list[str]:
    """The names of the fluids ``kj.realfluid.Properties`` opens with
    CoolProp's equations of state::

        kj.realfluid.fluids()              # ['1-Butene', 'Acetone', 'Air', 'Ammonia', ...]
        "R134a" in kj.realfluid.fluids()   # True
        refrigerant = kj.realfluid.Properties("R134a")   # a name opens its properties

    :returns: the names. :func:`liquids` lists the liquids kiloJoule adds
    """
    return _CP.FluidsList()


@functools.lru_cache(maxsize=None)
def _upper_limits(fluid):
    """CoolProp's ``(T_max, p_max)`` for `fluid`, in K and Pa, or None
    where CoolProp gives none (some mixtures)"""
    try:
        return _CP.PropsSI("Tmax", fluid), _CP.PropsSI("pmax", fluid)
    except ValueError:
        return None


# Point the warning at the notebook's line, past kilojoule's own frames.
_PACKAGE = os.path.dirname(os.path.abspath(__file__))


def _check_range(CP_desired, PropsSI_args, result):
    """Warn with :class:`OutOfRangeWarning` when the state a PropsSI
    call evaluated lies above the fluid's ``T_max`` or ``p_max``, where
    CoolProp extrapolates its equations and the values may be far off.

    Only the upper limits are checked: CoolProp's ``T_min`` is often the
    triple point, and liquid water at 0 degC is just below its own.
    Two-phase states lie below the critical point, so aren't checked. A
    value only tried, by the solver say, isn't either.
    """
    if _uncertainty.perturbing() or _uncertainty.trying():
        return
    fluid = PropsSI_args[-1]
    inputs = dict(zip(PropsSI_args[1:-1:2], PropsSI_args[2:-1:2]))
    if len(inputs) != 2 or "Q" in inputs:
        return  # a constant of the fluid, or a two-phase state
    limits = _upper_limits(fluid)
    if limits is None:
        return
    T = result if CP_desired == "T" else inputs.get("T")
    if T is None:
        args = [a for pair in inputs.items() for a in pair]
        try:
            T = _CP.PropsSI("T", *args, fluid)
        except ValueError:
            return
    p = result if CP_desired == "P" else inputs.get("P")
    for name, value, limit, unit in (("temperature", T, limits[0], "K"), ("pressure", p, limits[1], "Pa")):
        if value is None:
            continue
        highest = np.nanmax(np.asarray(value, dtype=float))
        if highest > limit * (1 + 1e-9):
            shown = f"{_digits.as_text(highest, 6)} K" if unit == "K" else f"{_digits.as_text(highest / 1e6, 6)} MPa"
            top = f"{_digits.as_text(limit, 6)} K" if unit == "K" else f"{_digits.as_text(limit / 1e6, 6)} MPa"
            symbol = "T_max" if unit == "K" else "p_max"
            warnings.warn(
                f"{fluid} at a {name} of {shown} is beyond {top}, the highest its "
                f"equation of state covers ({symbol}). CoolProp extrapolates there, "
                "so the values may be far off.",
                OutOfRangeWarning,
                skip_file_prefixes=(_PACKAGE,),
            )


@verbose_logging
def PropertyLookup(
    desired: str,
    T: Quantity | float | None = None,
    p: Quantity | float | None = None,
    v: Quantity | float | None = None,
    u: Quantity | float | None = None,
    h: Quantity | float | None = None,
    s: Quantity | float | None = None,
    x: Quantity | float | None = None,
    d: Quantity | float | None = None,
    rho: Quantity | float | None = None,
    u_molar: Quantity | float | None = None,
    h_molar: Quantity | float | None = None,
    s_molar: Quantity | float | None = None,
    d_molar: Quantity | float | None = None,
    fluid: str | None = None,
    unit_system: str | None = None,
    verbose: bool = False,
    **kwargs: Any,
) -> Quantity | str:
    """
    Each of the follow properties/parameters is expected to be a quantity with units

    :param desired: Dependent from two of the following independent properties
    :param T: Temperature (Default value = None)
    :param p: pressure (Default value = None)
    :param v: mass specific volume (Default value = None)
    :param u: mass specific internal energy (Default value = None)
    :param h: mass specific enthalpy (Default value = None)
    :param s: mass specific entropy (Default value = None)
    :param x: mass quality (Default value = None)
    :param d: mass density (Default value = None)
    :param rho: mass density (Default value = None)
    :param u_molar: molar specific internal energy (Default value = None)
    :param h_molar: molar specific enthalpy (Default value = None)
    :param s_molar: molar specific entropy (Default value = None)
    :param d_molar: molar density (Default value = None)
    :param fluid: fluid name (Default value = None)
    :param unit_system: unit system for return value - one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = )
    :param verbose: show debug information (Default value = False)
    :param **kwargs:

    """

    # Translate common variable names into CoolProp syntax, i.e. quality
    CP_symb_trans = {"x": "Q", "rho": "D"}
    # flag to determine whether the result from CoolProps should be inverted, i.e. density to specific volume
    invert_result = False
    if desired in CP_symb_trans.keys():
        # CoolProp expects all parameters to be capitalized
        CP_desired = CP_symb_trans[desired].upper()
    elif desired.upper() in ["V"]:
        # Use CoolProp library to return specific volume by inverting the density
        invert_result = True
        CP_desired = "D"
    elif desired in ["vmolar"]:
        # Use CoolProp library to return specific volume by inverting the density
        invert_result = True
        CP_desired = "DMOLAR"
    else:
        CP_desired = (
            desired.upper()
        )  # CoolProp expects all parameters to be capitalized

    if "phase" in desired.lower():
        PropsSI_args = (
            []
        )  # don't add a desired parameter for the call to CoolProp.PhaseSI
    else:
        # add the desired parameter as the first argument to pass to CoolProp.PropsSI
        PropsSI_args = [CP_desired]

    def process_indep_arg(arg, CPSymb, exponent=1, AltSymb=None):
        """
        Add a property symbol and its value to the CoolProp.PropSI argument string

        :param arg: value of independent parameter
        :param CPSymb: CoolProp symbol
        :param exponent: exponent used to invert the value (Default value = 1)
        :param AltSymb: symbol to use for inverted values (Default value = None)

        """
        if arg is not None:
            if AltSymb:
                PropsSI_args.append(AltSymb)
            else:
                # Add independent parameter symbol to argument list
                PropsSI_args.append(CPSymb)
            if CP_symbUpper_to_units[CPSymb] is not None:
                # Add independent parameter value to argument list with appropriate magnitude and units stripped (invert specific volume to get density if needed)
                if not isinstance(arg, Quantity):  # a plain number is in the unit system's units
                    arg = Quantity(arg, input_units_from_type(
                        _CP_INPUT_TYPES[CPSymb], unit_system or ureg.preferred_units))
                value = (arg.to(CP_symbUpper_to_units[CPSymb]).magnitude) ** exponent
            else:
                value = arg  # Add independent paramter value directly to argument list if it has no units that need to be adjusted
            PropsSI_args.append(value)

    # Process all the possible independent arguments
    process_indep_arg(T, "T")
    process_indep_arg(p, "P")
    process_indep_arg(v, "V", exponent=-1, AltSymb="D")
    process_indep_arg(u, "U")
    process_indep_arg(h, "H")
    process_indep_arg(s, "S")
    process_indep_arg(x, "Q")
    process_indep_arg(d, "D")
    process_indep_arg(rho, "D")
    process_indep_arg(u_molar, "UMOLAR")
    process_indep_arg(h_molar, "HMOLAR")
    process_indep_arg(s_molar, "SMOLAR")
    process_indep_arg(d_molar, "DMOLAR")

    # Add the fluid name as the last parameter to the argument list
    PropsSI_args.append(fluid)
    logger.debug("calling CoolProp PropsSI(%s)", ", ".join(str(i) for i in PropsSI_args))
    # Make call to PropsSI or PhaseSI
    if "phase" in desired.lower():
        result = _CP.PhaseSI(*PropsSI_args)
        return result
    else:
        try:
            if _gas_transport.needed(_CP, CP_desired, fluid):
                # no viscosity or conductivity model in CoolProp: NASA's
                # dilute-gas fit, or MissingPropertyError
                result = _gas_transport.lookup(_CP, CP_desired, PropsSI_args)
            else:
                result = _CP.PropsSI(*PropsSI_args)
        except ValueError as e:
            # CoolProp's quality-based (QT_flash) lookups reject a
            # temperature that is even a few ULPs above its own internal
            # critical point -- a false rejection that shows up whenever a
            # value like T_critical has round-tripped through a unit
            # conversion and back (e.g. K -> degC -> K, going through
            # PropertyLookup twice), since an additive/offset conversion
            # like that isn't perfectly precision-preserving. Retry once
            # with the offending temperature nudged down by a relative
            # epsilon far larger than that floating-point noise (~1e-14
            # relative here) but far smaller than anything physically
            # meaningful.
            if "numerical critical point" in str(e) and "T" in PropsSI_args:
                t_idx = PropsSI_args.index("T") + 1
                PropsSI_args[t_idx] *= 1 - 1e-9
                result = _CP.PropsSI(*PropsSI_args)
            else:
                raise
        _check_range(CP_desired, PropsSI_args, result)
    # Determine the units of the value as returned from CoolProp
    CP_return_units = CP_symbUpper_to_units[CP_desired]
    CP_return_type = CP_symb_to_type[desired]
    # Convert the returned value to the preferred units; a temperature is
    # absolute, marked with the unit the system shows it in
    unit_system = unit_system or ureg.preferred_units
    if preferred_units_from_type(CP_return_type, unit_system) is not None:
        if invert_result:
            result = Quantity(result, CP_return_units) ** -1
        else:
            result = Quantity(result, CP_return_units)
        result = to_preferred(result, CP_return_type, unit_system)
    return result


@functools.lru_cache(maxsize=None)
def _cited(fluid, group):
    """``((Reference, own), ...)`` behind CoolProp's `group` (``"EOS"``,
    ``"VISCOSITY"``, ``"CONDUCTIVITY"``) for `fluid`: NASA's fit where
    CoolProp has no transport model (`own` is ``"mu"`` or ``"k"``), else
    the paper CoolProp cites (`own` empty); cached, as each property
    call records them for ``kj.Sources()``"""
    from .references._sources import coolprop_reference

    own = {"VISCOSITY": "mu", "CONDUCTIVITY": "k"}.get(group)
    if own:
        correlations = _gas_transport.correlations(_CP, fluid)
        if own in correlations:
            return ((correlations[own].reference, own),)
    ref = coolprop_reference(fluid, group)
    return ((ref, ""),) if ref is not None else ()


class Properties(PropertyNames, SubstanceUnits):
    """The properties of a fluid, as liquid, vapor or a mixture of the
    two::

        water = kj.realfluid.Properties("water")
        h_1 = water.h(T=T_1, p=p_1)

    Each property is a method named in full (``specific_enthalpy``,
    ``thermal_conductivity``, ``heat_capacity_ratio``), with short names
    for it (``h``; ``k`` and ``conductivity``; ``gamma`` and
    ``heat_ratio``). A lookup takes two properties of the state, by
    either kind of name: ``water.h(T=T_1, x=0)`` is
    ``water.specific_enthalpy(temperature=T_1, quality=0)``.

    The liquids kiloJoule computes itself (:func:`liquids`, such as
    ``"mercury"``) open the same way. Their properties depend on
    temperature alone.

    :param fluid: the fluid: a name (``"water"``, ``"air"``,
        ``"R134a"``, ``"carbon dioxide"``); a formula (``"CO2"``; one that
        several substances share is taken as its default, with a
        warning); a CAS number, InChI or InChIKey; a substance from
        :func:`kilojoule.substances.get`; or a mixture as CoolProp writes
        one (``"HEOS::Water[0.5]&Ethanol[0.5]"``)
    :param unit_system: the unit system its values come in, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in °C if that hasn't run)
    :param aliases: shortcuts for this object only, such as
        ``{"k": "heat_capacity_ratio"}``
    :param convention: where enthalpy and entropy are zero:
        ``"standard"``, ``"formation"``, ``"legacy"`` or one a
        ``kilojoule.toml`` defines (default: the notebook's, or
        ``"standard"``)
    :param abbreviation: the letters after kg in its units, such as
        ``"w"`` for kJ/kg_w, for every object of the substance
        (default: as set before, or kiloJoule's own: w for water, a
        refrigerant's number, or the formula)
    :raises kilojoule.substances.UnknownSubstanceError: for a name
        kiloJoule doesn't know, with the names it might be
    :raises ValueError: for a substance CoolProp doesn't have
    """

    _label = "realfluid.Properties"

    def __new__(cls, fluid: str | Substance | None = None, unit_system: str | None = None,
                aliases: dict[str, str | None] | None = None, convention: str | conventions.Convention | None = None,
                abbreviation: str | None = None) -> Properties | LiquidProperties:
        liquid = _liquids.find(fluid)
        if liquid is not None:
            if abbreviation is not None:
                raise ValueError(f"{fluid} isn't in kiloJoule's substance registry, so its values "
                                 "are in plain units, without an abbreviation")
            return LiquidProperties(liquid, unit_system=unit_system, aliases=aliases)
        return super().__new__(cls)

    def __init__(self, fluid: str | Substance, unit_system: str | None = None,
                 aliases: dict[str, str | None] | None = None, convention: str | conventions.Convention | None = None,
                 abbreviation: str | None = None) -> None:
        self._set_aliases(aliases)
        self.substance, self._coolprop = _resolve(fluid)
        # a mixture whose composition is a state's species rows gets
        # its CoolProp name and offsets again whenever they change
        self._dynamic = getattr(self.substance, "species_state", None) is not None
        self._composition = None
        self._mixture = self._dynamic or (
            self.substance is not None and self._coolprop.startswith("HEOS::"))
        if abbreviation is not None:
            self.abbreviation = abbreviation
        self.fluid = fluid if isinstance(fluid, str) else self.substance.name
        self._convention = conventions.get(convention)
        if not self._dynamic:
            self._shift = self._offsets()
        self.unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
        self._units_to_independent_property = {
            "K": ["T"],
            "Pa": ["p"],
            "m^3/g": ["v"],
            "m^3/mol": ["v_molar"],
            "J/g/K": ["s"],
            "J/mol/K": ["s_molar"],
            "J/g": ["u", "h"],
            "g/m^3": ["d"],
            "mol/m^3": ["d_molar"],
            "": ["x"],
        }

    def _refresh(self):
        if self._dynamic:
            key = self.substance.composition_key()
            if key != self._composition:
                _check_pairs(self.substance)
                self._coolprop_now = self.substance.coolprop
                self._shift_now = self._offsets()
                self._composition = key

    @property
    def _coolprop(self):
        self._refresh()
        return self._coolprop_now

    @_coolprop.setter
    def _coolprop(self, value):
        self._coolprop_now = value

    @property
    def _shift(self):
        self._refresh()
        return self._shift_now

    @_shift.setter
    def _shift(self, value):
        self._shift_now = value

    def _offsets(self):
        """The constants this object adds to CoolProp's h, u and s, by
        kind, or None"""
        if self.substance is None:
            if self._convention.base != "legacy" and (
                    self._convention.base != "standard" or self._convention.entries):
                raise conventions.ConventionError(
                    f"{self.fluid} isn't in kiloJoule's substance registry, so only the "
                    "'standard' and 'legacy' conventions (CoolProp's zero) apply to it")
            return None
        dh, ds = conventions.offset(self.substance, "realfluid", self._convention)
        if not (dh or ds):
            return None
        M = (self.substance.M.to("kg/kmol").magnitude if self._mixture
             else _CP.PropsSI("molarmass", self._coolprop) * 1000)  # kg/kmol
        return {
            "h": Quantity(dh / M, "kJ/kg"),
            "s": Quantity(ds / M, "kJ/kg/K"),
            "h_molar": Quantity(dh, "kJ/kmol"),
            "s_molar": Quantity(ds, "kJ/kmol/K"),
        }

    @property
    def convention(self) -> str:
        """The name of the convention that sets where this fluid's
        enthalpy and entropy are zero"""
        return self._convention.name

    def __repr__(self):
        if self._dynamic:
            return (f"<{self._label}: {self.substance}, CoolProp, from state "
                    f"{self.substance.species_state}'s species rows>")
        return f"<{self._label}: {self.substance or self._coolprop}, CoolProp {self._coolprop}>"

    @property
    def correlations(self) -> dict[str, Correlation]:
        """How each property that doesn't come from CoolProp is computed

        :returns: the correlation behind the viscosity (``"mu"``) and the
            thermal conductivity (``"k"``) of a gas CoolProp has no
            transport model for; empty for most fluids
        """
        return _gas_transport.correlations(_CP, self._coolprop)

    @property
    def references(self) -> list[Reference]:
        """The papers and databases this fluid's properties come from"""
        from .references import get

        refs = [get("Bell2014")]
        for group in ("EOS", "VISCOSITY", "CONDUCTIVITY", "SURFACE_TENSION"):
            for ref, _ in self._group_sources(group, ""):
                if ref not in refs:
                    refs.append(ref)
        return refs

    def _group_sources(self, group, detail):
        """``[(Reference, detail)]`` behind CoolProp's `group` for this
        fluid: kiloJoule's own fit where CoolProp has no transport model
        (its detail ``"mu"`` or ``"k"``), else the paper CoolProp cites
        (none for a mixture)"""
        return [(ref, own or detail) for ref, own in _cited(self._coolprop, group)]

    def _sources_for(self, name):
        """The sources of property `name` (a full name), for ``kj.Sources()``"""
        from .references._sources import COOLPROP_GROUPS, symbol

        groups = COOLPROP_GROUPS.get(name, ("EOS",))
        found = []
        for group in groups:
            detail = {"VISCOSITY": "mu", "CONDUCTIVITY": "k"}.get(group, symbol(name))
            found += self._group_sources(group, detail)
        return found

    def _sources_subject(self):
        return self.substance.name if self.substance else self._coolprop

    def _sources_software(self, name):
        return ("CoolProp",)

    @property
    def source(self) -> str:
        """Where this fluid's properties come from, and where its enthalpy
        and entropy are zero, as text to print"""
        from .references import get

        lines = [f"{self._coolprop}: CoolProp's reference equation of state and transport "
                 f"models ({get('Bell2014').short}; coolprop.org cites each fluid's)"]
        cited = [(what, self._group_sources(group, "")) for what, group in (
            ("equation of state", "EOS"), ("viscosity", "VISCOSITY"),
            ("thermal conductivity", "CONDUCTIVITY"), ("surface tension", "SURFACE_TENSION"))]
        lines += [f"{what}: {found[0][0].short}" for what, found in cited
                  if found and not found[0][1]]  # NASA's fits are listed below
        correlations = self.correlations
        lines += [f"{p}: {c.citation}" for p, c in correlations.items()]
        if correlations:
            lines.append(_gas_transport.ACCURACY[0].upper() + _gas_transport.ACCURACY[1:] + ".")
        zero = (conventions.describe(self.substance, self._convention) if self.substance
                else f"CoolProp's reference state for {self._coolprop}")
        lines.append(f"Zero of h and s: {zero} (convention {self.convention!r})")
        return "\n".join(lines)

    def _lookup(self, desired, **kwargs):
        """
        Call PropertyLookup to evaluate the desired property for the indepent properties specified
        as keyword arguments

        :param desired: desired property
        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar

        """
        # a list of quantities is an array of them
        kwargs = {key: _broadcast.as_array(value) for key, value in kwargs.items()}
        given = sorted(key for key, value in kwargs.items() if key in STATE_INPUTS and value is not None)
        if len(given) != 2:
            raise TypeError(
                f"{self._sources_subject()}: a state needs two properties, such as T and p, or T and x; "
                f"got {'only ' if len(given) == 1 else ''}{', '.join(given) or 'none'}")
        self._check_inputs(kwargs)
        shift = self._shift
        if shift:  # CoolProp's own h, u and s, from the convention's
            for key, (kind, unit_type) in _SHIFTED_INPUTS.items():
                value = kwargs.get(key)
                if value is None:
                    continue
                if not isinstance(value, Quantity):
                    value = Quantity(value, input_units_from_type(unit_type, self.unit_system))
                kwargs[key] = value - shift[kind]
        try:
            # arrays broadcast, for PropsSI as 1-D arrays of one length
            result = _broadcast.elementwise(
                lambda **given: PropertyLookup(desired, fluid=self._coolprop, unit_system=self.unit_system,
                                               **given),
                kwargs, vectorized=True)
        except ValueError as error:
            if not self._mixture:
                raise
            given = ", ".join(f"{k}={v}" for k, v in kwargs.items() if v is not None)
            raise ValueError(
                f"CoolProp's flash for {self.substance.name} at {given} failed: {error}. Mixture "
                "flashes fail more often than a pure fluid's, especially in two phases; another "
                "pair of inputs (T and p) or idealgas.Properties() may work.") from None
        kind = _SHIFTED_OUTPUTS.get(desired)
        if shift and kind:
            result = result + shift[kind]
        return self._in_substance_units(result)

    def _lookup_trivial(self, desired, **kwargs):
        """Like :meth:`_lookup`, for CoolProp "trivial" properties that depend
        only on the fluid (e.g. `T_critical`, `M`), not on two independent
        properties -- and tags the result with `property_source = self`

        :param desired: desired trivial property
        :param **kwargs: currently unused (trivial properties take no independent properties)
        :returns: the property value as a Quantity
        """
        result = self._in_substance_units(PropertyLookup(
            desired, fluid=self._coolprop, unit_system=self.unit_system, **kwargs
        ))
        result.property_source = self
        return result

    def _update_kwargs(self, args, kwargs):
        """use argument unit to identify appropriate keyword"""
        kwargs = keywords(kwargs)
        enthalpy_check = False
        for arg in args:
            if isinstance(arg, Quantity):
                try:
                    arg_symb = arg.property_symbol
                    arg_dict = {arg_symb: arg}
                    kwargs = dict(**arg_dict, **kwargs)
                except:
                    for units, sym in self._units_to_independent_property.items():
                        try:
                            arg.to(
                                units
                            )  # check if the argument can be converted to the specified unit
                            if len(sym) > 1:
                                raise AmbiguousUnitsError(
                                    f'Unable to determine the property type for {arg}. A value with units {units} could be any of the following: {" ".join(sym)}, use the key-value syntax instead, i.e. {" or ".join([i+"=..." for i in sym])}'
                                )
                            else:
                                arg.to(units)
                                new_kwa = {f"{sym[0]}": arg}
                                kwargs = dict(**new_kwa, **kwargs)
                        except:
                            pass
        return kwargs

    def temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Temperature from two independent intensive properties

        example:
        >> fluid.T(v=v1, p=p1)

        :param **kwargs: any two dimensional quantities of p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: Temperature as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("T", **kwargs)

    def pressure(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        pressure from two independent intensive properties

        example:
        >> fluid.p(T=T1, v=v1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: pressure as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("p", **kwargs)

    def density(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        density from two independent intensive properties

        example:
        >> fluid.d(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: density as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("D", **kwargs)

    def specific_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific volume from two independent intensive properties

        example:
        >> fluid.v(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: specific volume as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("v", **kwargs)

    def specific_enthalpy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        enthalpy from two independent intensive properties

        example:
        >> fluid.h(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific enthalpy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("h", **kwargs)

    def specific_internal_energy(self, *args: Quantity | float,
                                 **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        internal energy from two independent intensive properties

        example:
        >> fluid.u(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific internal energy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("u", **kwargs)

    def specific_entropy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        entropy from two independent intensive properties

        example:
        >> fluid.s(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific entropy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("s", **kwargs)

    def quality(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity | str:
        """
        vapor quality from two independent intensive properties

        example:
        >> fluid.x(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: vapor quality dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        value = self._lookup("Q", **kwargs)
        if 0 <= value <= 1:
            return value
        else:
            return "N/A"

    def phase(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> str:
        """
        fluid phase from two independent intensive properties

        example:
        >> fluid.phase(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: phase descriptor as a string
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("phase", **kwargs)

    def isobaric_specific_heat(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant pressure specific heat from two independent intensive properties

        example:
        >> fluid.cp(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar,d_molar
        :returns: constant pressure specific heat as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("CpMass", **kwargs)

    def isochoric_specific_heat(self, *args: Quantity | float,
                                **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant volume specific heat from two independent intensive properties

        example:
        >> fluid.cv(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: constant volume specific heat as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("CvMass", **kwargs)

    def heat_capacity_ratio(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        ratio of specific heats, c_p/c_v, from two independent intensive properties
        {also accessible as .gamma() and .heat_ratio()}

        example:
        >> fluid.gamma(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar,d_molar
        :returns: the ratio of specific heats as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return (self._lookup("CpMass", **kwargs) / self._lookup("CvMass", **kwargs)).to("")

    @property
    def molar_mass(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar mass

        example:
        >> fluid.M

        :param **kwargs: ignored
        :returns: molar mass as a dimensional quantity
        """
        # kwargs = self._update_kwargs(args,kwargs)
        return self._lookup_trivial("MOLARMASS", **kwargs)

    @property
    def specific_gas_constant(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific gas constant, R_u/M

        example:
        >> fluid.R

        :param **kwargs: ignored
        :returns: the specific gas constant as a dimensional quantity
        """
        # kwargs = self._update_kwargs(args,kwargs)
        return self._lookup_trivial("gas_constant", **kwargs) / self.molar_mass

    @property
    def critical_temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Critical point temperature

        example:
        >> fluid.T_critical

        :param **kwargs: ignored
        :returns: Temperature at the critical point as a dimensional quantity
        """
        return self._lookup_trivial("T_critical", **kwargs)

    @property
    def triple_point_temperature(self, *args: Quantity | float,
                                 **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Triple point temperature

        example:
        >> fluid.T_triple

        :param **kwargs: ignored
        :returns: Temperature at the triple point as a dimensional quantity
        """
        return self._lookup_trivial("T_triple", **kwargs)

    @property
    def maximum_temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Maximum temperature of validity

        example:
        >> fluid.T_max

        :param **kwargs: ignored
        :returns: maximum valid Temperature as a dimensional quantity
        """
        return self._lookup_trivial("T_max", **kwargs)

    @property
    def minimum_temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Minimum temperature of validity

        example:
        >> fluid.T_min

        :param **kwargs: ignored
        :returns: minimum valid Temperature as a dimensional quantity
        """
        return self._lookup_trivial("T_min", **kwargs)

    @property
    def critical_pressure(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Critical point pressure

        example:
        >> fluid.p_critical

        :param **kwargs: ignored
        :returns: pressure at the critical point as a dimensional quantity
        """
        return self._lookup_trivial("p_critical", **kwargs)

    @property
    def triple_point_pressure(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Triple point pressure

        example:
        >> fluid.p_triple

        :param **kwargs: ignored
        :returns: pressure at the triple point as a dimensional quantity
        """
        return self._lookup_trivial("p_triple", **kwargs)

    @property
    def maximum_pressure(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Maximum pressure of validity

        example:
        >> fluid.p_max

        :param **kwargs: ignored
        :returns: maximum valid pressure as a dimensional quantity
        """
        return self._lookup_trivial("p_max", **kwargs)

    @property
    def minimum_pressure(self, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Minimum pressure of validity

        example:
        >> fluid.p_min

        :param **kwargs: ignored
        :returns: minimum valid pressure as a dimensional quantity
        """
        return self._lookup_trivial("p_min", **kwargs)

    def molar_density(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar density from two independent intensive properties

        example:
        >> fluid.d_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: molar density as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("Dmolar", **kwargs)

    def molar_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar specific volume from two independent intensive properties

        example:
        >> fluid.v_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: molar specific volume as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("vmolar", **kwargs)

    def molar_enthalpy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar enthalpy from two independent intensive properties

        example:
        >> fluid.h_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: molar specific enthalpy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("hmolar", **kwargs)

    def molar_internal_energy(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar internal energy from two independent intensive properties

        example:
        >> fluid.u_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: molar specific internal energy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("umolar", **kwargs)

    def molar_entropy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar entropy from two independent intensive properties

        example:
        >> fluid.s_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar

        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("smolar", **kwargs)

    def _gibbs(self, h_name, s_name, kwargs):
        """h - T s, from the lookups `h_name` and `s_name`, with T in K"""
        T = self._lookup("T", **kwargs) if "T" not in kwargs else kwargs["T"]
        if not isinstance(T, Quantity):
            T = Quantity(T, input_units_from_type("temperature", self.unit_system))
        T = Quantity(T.to("K").magnitude, "K")
        return self._in_substance_units(
            self._lookup(h_name, **kwargs) - T * self._lookup(s_name, **kwargs))

    def specific_gibbs_energy(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific Gibbs function, g = h - T s, from two independent
        intensive properties: ``fluid.g(T=T1, p=p1)``

        :returns: specific Gibbs function as a dimensional quantity
        """
        return self._gibbs("h", "s", self._update_kwargs(args, kwargs))

    def molar_gibbs_energy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar Gibbs function, h - T s, from two independent intensive
        properties: ``fluid.g_molar(T=T1, p=p1)``

        :returns: molar Gibbs function as a dimensional quantity
        """
        return self._gibbs("hmolar", "smolar", self._update_kwargs(args, kwargs))

    def molar_isobaric_heat_capacity(self, *args: Quantity | float,
                                     **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar constant pressure specific heat from two independent intensive properties

        example:
        >> fluid.cp_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: molar constant pressure specific heat as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("CpMolar", **kwargs)

    def molar_isochoric_heat_capacity(self, *args: Quantity | float,
                                      **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        molar constant volume specific heat from two independent intensive properties

        example:
        >> fluid.cv_molar(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: molar constant volume specific heat as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("CvMolar", **kwargs)

    def speed_of_sound(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        speed of sound from two independent intensive properties

        example:
        >> fluid.a(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,rho,u_molar,h_molar,s_molar,d_molar
        :returns: speed of sound as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("speed_of_sound", **kwargs)

    def thermal_conductivity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        thermal conductivity from two independent intensive properties
        {also accessible as .k() and .conductivity()}

        example:
        >> fluid.k(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: thermal conductivity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("conductivity", **kwargs)

    def dynamic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        dynamic viscosity from two independent intensive properties

        example:
        >> fluid.viscosity(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: dynamic viscosity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("viscosity", **kwargs)

    def kinematic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        kinematic viscosity from two independent intensive properties

        example:
        >> fluid.kinematic_viscosity(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: kinematic viscosity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return (self._lookup("viscosity", **kwargs) / self._lookup("D", **kwargs)).to(
            "m^2/s"
        )

    def thermal_diffusivity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        thermal diffusivity from two independent intensive properties

        example:
        >> fluid.thermal_diffusivity(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: thermal diffusivity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return (self._lookup("conductivity", **kwargs) / (
            self._lookup("D", **kwargs) * self._lookup("CpMass", **kwargs)
        )).to("m^2/s")

    def surface_tension(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        surface tension of the liquid against its vapor, on the saturation
        line, from the temperature or the pressure and a quality
        {also accessible as .sigma()}

        example:
        >> water.sigma(T=T1, x=0)
        >> water.surface_tension(p=p1, x=0)

        :param **kwargs: T or p, with x (any quality: it's the same for the
            liquid and the vapor); or T or p alone, for the saturated liquid
        :returns: surface tension as a dimensional quantity
        :raises ValueError: for a state off the saturation line (T and p),
            or one of CoolProp's incompressible liquids, which have none
        """
        if str(self._coolprop).upper().startswith("INCOMP::"):
            raise ValueError(f"{self._coolprop}: CoolProp's incompressible liquids have no surface tension "
                             "(nor a vapor to have one against); give it in the problem")
        kwargs = self._update_kwargs(args, kwargs)
        given = {k for k, v in kwargs.items() if v is not None}
        if given in ({"T"}, {"p"}):
            kwargs["x"] = 0  # the saturated liquid
        elif "x" not in given:
            raise ValueError(
                "surface tension is a property of a liquid against its vapor, so it's found on the "
                "saturation line: give T or p with x, such as fluid.sigma(T=T, x=0), or T or p alone; "
                "not " + " and ".join(sorted(given)))
        return self._lookup("surface_tension", **kwargs)

    def isobaric_expansion_coefficient(self, *args: Quantity | float,
                                       **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        volumetric thermal expansion coefficient, -(1/rho)(d rho/dT) at
        constant pressure, from two independent intensive properties: what
        the Rayleigh and Grashof numbers of free convection take
        {also accessible as .beta()}

        For a gas at low pressure it's close to an ideal gas's, 1/T.

        example:
        >> air.beta(T=T_f, p=p_atm)
        >> water.isobaric_expansion_coefficient(T=T1, x=0)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar,d_molar
        :returns: the expansion coefficient as a dimensional quantity
        :raises ValueError: for a mixture of liquid and vapor, which has
            none: at a constant pressure its temperature doesn't change; or
            for one of CoolProp's incompressible liquids, whose model
            doesn't give it
        """
        kwargs = self._update_kwargs(args, kwargs)
        if self._coolprop.upper().startswith("INCOMP::"):
            raise ValueError(f"{self._coolprop}: CoolProp's incompressible liquids have no expansion coefficient; "
                             "it can be worked out from the density at two temperatures, "
                             "-(rho_2 - rho_1)/(T_2 - T_1)/rho")
        quality = self._lookup("Q", **kwargs)  # outside the two-phase region CoolProp gives a number below 0 or above 1
        quality = np.asarray(getattr(quality, "magnitude", quality), dtype=float)
        if np.any((quality > 0) & (quality < 1)):
            raise ValueError("a mixture of liquid and vapor has no expansion coefficient: at a constant pressure its "
                             "temperature doesn't change. The saturated liquid (x=0) and the saturated vapor (x=1) have one")
        return self._lookup("isobaric_expansion_coefficient", **kwargs)

    def prandtl_number(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Prandtl number from two independent intensive properties

        example:
        >> fluid.Pr(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar,d_molar
        :returns: Prandtl number as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("Prandtl", **kwargs)

    def property_diagram(
        self,
        x: str | None = None,
        y: str | None = None,
        x_units: str | None = None,
        y_units: str | None = None,
        saturation: bool = True,
        unit_system: str | None = None,
        **kwargs: Any,
    ) -> PropertyPlot:
        """A property diagram of this fluid, for any two properties::

            hs = water.property_diagram(x="s", y="h")

        ``Ts_diagram()``, ``pv_diagram()``, ``Tv_diagram()``,
        ``hs_diagram()``, ``ph_diagram()`` and ``pT_diagram()`` are the
        same call for the usual pairs.

        :param x: the property across the bottom, by name: ``"s"``
        :param y: the property up the side, by name: ``"T"``
        :param x_units: the units of `x` (default: the unit system's)
        :param y_units: the units of `y` (default: the unit system's)
        :param saturation: ``False`` leaves out the saturation lines
        :param unit_system: the unit system that gives the axes their
            units (default: this object's)
        :param **kwargs: passed on to
            :class:`~kilojoule.plotting.PropertyPlot`: ``log_x=``,
            ``caption=``, ``error_bars=``, ``error_bar_style=``
        :returns: the diagram
        """
        unit_system = unit_system or self.unit_system
        return PropertyPlot(
            x=x,
            y=y,
            x_units=x_units,
            y_units=y_units,
            property_table=self,
            saturation=saturation,
            unit_system=unit_system,
            **kwargs,
        )

    def Ts_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Temperature-entropy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="s", y="T", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def pv_diagram(self, unit_system: str | None = None, saturation: bool | None = None, log_x: bool | None = None,
                   log_y: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param log_x: log-scale x-axis (Default value = None, `False` for 'Air', else `True`)
        :param log_y: log-scale y-axis (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        if self._coolprop == "Air":
            log_x = log_x or False
            log_y = log_y or False
        else:
            log_x = log_x or True
            log_y = log_y or True
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="v",
            y="p",
            unit_system=unit_system,
            saturation=saturation,
            log_x=log_x,
            log_y=log_y,
            **kwargs,
        )

    def Tv_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Temperature-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="v", y="T", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def hs_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Enthalpy-entropy (Mollier) diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="s", y="h", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def ph_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-enthalpy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="h", y="p", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def pT_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-temperature (phase) diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, `False` for 'Air', else `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if saturation is None:
            saturation = self._coolprop != "Air"
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="T", y="p", unit_system=unit_system, saturation=saturation, **kwargs
        )


def LegacyPropertyPlot(
    x: str | None = None,
    y: str | None = None,
    x_units: str | None = None,
    y_units: str | None = None,
    plot_type: str | None = None,
    fluid: str | None = None,
    saturation: bool = False,
    unit_system: str = "kSI_C",
    **kwargs: Any,
) -> PropertyPlot:
    """Deprecated: builds a `Properties` instance and its `PropertyPlot` in one
    call, instead of `Properties(fluid, ...).property_diagram(...)`

    :param x: property symbol for the x-axis, e.g. 's' (Default value = None)
    :param y: property symbol for the y-axis, e.g. 'T' (Default value = None)
    :param x_units: units for the x-axis (Default value = None)
    :param y_units: units for the y-axis (Default value = None)
    :param plot_type: currently unused (Default value = None)
    :param fluid: CoolProp fluid name (Default value = None)
    :param saturation: plot the saturation dome (Default value = False)
    :param unit_system: unit system for return values and default axis units (Default value = "kSI_C")
    :param **kwargs: passed through to both `Properties` and `PropertyPlot`
    :returns: the `PropertyPlot`
    """
    props = Properties(fluid=fluid, unit_system=unit_system, **kwargs)
    return PropertyPlot(
        x=x,
        y=y,
        x_units=x_units,
        y_units=y_units,
        property_table=props,
        saturation=saturation,
        unit_system=unit_system,
        **kwargs,
    )
