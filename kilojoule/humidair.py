"""
    humidair
    ~~~~~~~~
    Humid-air (psychrometric) thermodynamic properties, backed by
    CoolProp's HAPropsSI. See :class:`Properties` for the main entry
    point.

    Where h and s are zero follows the convention
    (:mod:`kilojoule.conventions`). Under ``"standard"``, the default,
    they're ASHRAE's: dry air has h = s = 0 at 0 degC and 101.325 kPa,
    and water the steam tables' zero, the same as air and water in
    :mod:`kilojoule.realfluid` and :mod:`kilojoule.idealgas`. Another
    convention moves h and s by dry air's constant plus the humidity
    ratio times water's.
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any

import pint

from . import units
from .units import Quantity, ureg
from .aliases import PropertyNames, keywords
from .common import (
    KilojouleDeprecationWarning,
    input_units_from_type,
    invert_dict,
    CP_symbUpper_to_units,
    preferred_units_from_type,
    preferred_units_from_symbol,
    to_preferred,
)
from .realfluid import Properties as rfprop
from . import _broadcast, conventions, substances
from ._uncertainty import _digits
from .plotting import PropertyPlot, plt
from ._lazy import LazyModule
from ._logging import verbose_logging
from ._setup import session_unit_system
import numpy as np
import re
from numpy import floor, ceil, log10
import functools

logger = logging.getLogger(__name__)

# CoolProp loads at the first property lookup, not with kilojoule
CoolProp = LazyModule("CoolProp")
_CP = LazyModule("CoolProp.CoolProp")


def __getattr__(name):
    """CoolProp's `HAPropsSI` and `set_reference_state`, still reachable as
    ``humidair.HAPropsSI`` etc. but loaded on first use"""
    if name in ("HAPropsSI", "set_reference_state"):
        return getattr(_CP, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Default CoolProps units for symbols
CP_HA_units_to_symb = {
    "K": [
        "T",
        "B",
        "Twb",
        "T_wb",
        "WetBulb",
        "D",
        "Tdp",
        "DewPoint",
        "T_dp",
        "Tdb",
        "T_db",
    ],
    "Pa": ["P", "P_w"],
    "J/kg_dry_air/K": ["C", "cp", "Cw", "cpw", "CV", "S", "Sda", "Entropy"],
    "J/kg_humid_air/K": ["Cha", "cp_ha", "CVha", "cv_ha", "Sha"],
    "J/kg_dry_air": ["H", "Hda", "Enthalpy"],
    "J/kg_humid_air": ["Hha"],
    "J/lb_water": ["Hw"],
    "W/m/degK": ["K", "k", "Conductivity"],
    "Pa*s": ["M", "Visc", "mu"],
    "mol_water/mol_humid_air": ["psi_w", "Y"],
    "m^3/kg_dry_air": ["V", "Vda"],
    "m^3/kg_humid_air": ["Vha"],
    "kg_water/kg_dry_air": ["W", "Omega", "HumRat"],
    " ": ["R", "RH", "RelHum", "phi"],
}
CP_HA_symb_to_units = invert_dict(CP_HA_units_to_symb)

CP_HA_trans_inv = {
    "Twb": ["B", "Twb", "T_wb", "WetBulb"],
    "Tdb": ["Tdb", "T_db", "DryBulb", "T"],
    "Tdp": ["Tdp", "D", "DewPoint", "T_dp"],
    "C": ["C", "cp", "Cp", "C_p", "c_p"],
    "Cha": ["Cha", "C_ha", "cha", "c_ha", "cp_ha"],
    "CV": ["CV", "Cv", "cv", "c_v"],
    "CVha": ["CVha", "Cvha", "Cv_ha", "cvha", "c_v_ha", "cv_ha"],
    "H": ["H", "Hda", "Enthalpy", "h", "hda", "h_da"],
    "Hha": ["Hha", "h_ha", "hha", "Enthalpy_Humid_Air"],
    "K": ["K", "k", "conductivity", "Conductivity"],
    "M": ["M", "Visc", "mu", "viscosity"],
    "Y": ["Y", "psi_w", "mole_fraction", "y"],
    "P": ["P", "p", "pressure"],
    "P_w": ["P_w", "p_w", "partial_pressure_water"],
    "R": ["R", "RelHum", "RH", "rel_hum", "phi"],
    "S": ["S", "s", "sda", "Sda", "s_da", "Entropy"],
    "Sha": ["Sha", "s_ha", "sha"],
    "V": ["V", "v", "v_da", "vda"],
    "Vha": ["Vha", "v_ha", "vha"],
    "W": [
        "W",
        "w",
        "Omega",
        "HumRat",
        "spec_hum",
        "specific_humidity",
        "omega",
        "humidity",
        "absolute_humidity",
    ],
    "Z": ["Z", "compressibility_factor"],
}
CP_HA_trans = invert_dict(CP_HA_trans_inv)

CP_HA_symb_to_local = {
    "Twb": "T_wb",
    "Tdb": "T_db",
    "Tdp": "T_dp",
    "C": "Cp",
    "Cha": "Cp_ha",
    "CV": "Cv",
    "CVha": "Cv_ha",
    "H": "h",
    "Hha": "h_ha",
    "K": "conductivity",
    "M": "viscosity",
    "Y": "psi_w",
    "P": "p",
    "P_w": "p_w",
    "R": "rel_hum",
    "S": "s",
    "Sha": "s_ha",
    "V": "v",
    "Vha": "v_ha",
    "W": "spec_hum",
    "Z": "Z",
}

CP_HA_type_to_symb = {
    "temperature": [
        "B",
        "Twb",
        "T_wb",
        "WetBulb",
        "Tdb",
        "T_db",
        "DryBulb",
        "T",
        "Tdp",
        "D",
        "DewPoint",
        "T_dp",
    ],
    "pressure": ["P", "p", "pressure", "P_w", "p_w", "partial_pressure_water"],
    "density": ["D", "d", "rho"],
    "dry air specific volume": ["V", "v", "v_da", "vda"],
    "humid air specific volume": ["Vha", "v_ha", "vha"],
    "dry air specific energy": ["H", "Hda", "Enthalpy", "h", "hda", "h_da"],
    "humid air specific energy": ["Hha", "h_ha", "hha", "Enthalpy_Humid_Air"],
    "dry air specific heat": ["C", "cp", "Cp", "C_p", "c_p", "CV", "Cv", "cv", "c_v"],
    "dry air specific entropy": ["S", "s", "sda", "Sda", "s_da", "Entropy"],
    "humid air specific heat": [
        "Cha",
        "C_ha",
        "cha",
        "c_ha",
        "CVha",
        "Cvha",
        "Cv_ha",
        "cvha",
        "c_v_ha",
    ],
    "humid air specific entropy": ["Sha", "s_ha", "sha"],
    "conductivity": ["K", "k", "conductivity", "Conductivity"],
    "viscosity": ["M", "Visc", "mu", "viscosity"],
    "water mole fraction": ["Y", "psi_w", "y"],
    "humidity ratio": [
        "W",
        "Omega",
        "HumRat",
        "spec_hum",
        "specific_humidity",
        "omega",
        "humidity",
        "absolute_humidity",
    ],
    "dimensionless": ["R", "RelHum", "RH", "rel_hum", "phi", "Z"],
}
CP_HA_symb_to_type = invert_dict(CP_HA_type_to_symb)


def _unknown_property(arg):
    """The error for a positional argument :meth:`Properties._update_kwargs`
    can't identify"""
    return ValueError(
        f"Unable to determine property type for {arg} based on units"
        " (a dimensionless value is read as relative humidity, from 0 to 1):"
        " pass it as a keyword argument, e.g. T=..., rel_hum=..., w=..."
    )


@verbose_logging
def PropertyLookup(
    desired: str,
    unit_system: str | None = None,
    verbose: bool = False,
    **kwargs: Any,
) -> Quantity:
    """
    Each of the follow properties/parameters is expected to be a quantity with units

    :param desired: Dependent from two of the following independent properties
    :param T: dry-bulb Temperature (Default value = None)
    :param T_wb: wet-bulb Temperature (Default value = None)
    :param T_dp: dew-point Temperature (Default value = None)
    :param p: pressure (Default value = None)
    :param p_w: partial pressure of water vapor (Default value = None)
    :param w: humidity ratio (Default value = None)
    :param v: mixture volume per unit dry air (Default value = None)
    :param v_ha: mixture volume per unit humid air (Default value = None)
    :param h: mixture enthalpy per unit dry air (Default value = None)
    :param h_ha: mixture enthalpy per unit humid air (Default value = None)
    :param s: mixture entropy per unit dry air (Default value = None)
    :param rel_hum: relative humidity (Default value = None)
    :param y: water mole fraction (Default value = None)
    :param unit_system: unit system for return value - one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = )
    :param verbose: show debug information (Default value = False)
    :param **kwargs:

    """
    desired = CP_HA_trans[desired]
    PropsSI_args = [
        desired
    ]  # add the desired parameter as the first argument to pass to CoolProp.PropsSI

    def process_indep_arg(arg, CPSymb):
        """
        Add a property symbol and its value to the CoolProp.PropSI argument string

        :param arg: value of independent parameter
        :param CPSymb: CoolProp symbol
        :param exponent: exponent used to invert the value (Default value = 1)
        :param AltSymb: symbol to use for inverted values (Default value = None)

        """
        if arg is not None:
            # if AltSymb: PropsSI_args.append(AltSymb)
            # else:
            PropsSI_args.append(
                CPSymb
            )  # Add independent parameter symbol to argument list
            if CP_HA_symb_to_units[CPSymb] is not None:
                if not isinstance(arg, Quantity):  # a plain number is in the unit system's units
                    arg = Quantity(arg, input_units_from_type(
                        CP_HA_symb_to_type[CPSymb], unit_system or units.preferred_units))
                value = float(
                    arg.to(CP_HA_symb_to_units[CPSymb]).magnitude
                )  # Add independent parameter value to argument list with appropriate magnitude and units stripped
            elif isinstance(arg, Quantity):
                try:  # a percent is a fraction: 60 % is 0.6
                    value = float(arg.to("").magnitude)
                except pint.DimensionalityError:
                    value = float(arg.magnitude)
            else:
                value = float(
                    arg
                )  # Add independent paramter value directly to argument list if it has no units that need to be adjusted
            PropsSI_args.append(value)

    for k, v in kwargs.items():
        if k in CP_HA_trans.keys():
            process_indep_arg(v, CP_HA_trans[k])

    def humidity_search(PropsSI_args):
        """Find dry-bulb temperature by a coarse-to-fine line search, for the
        `R` (relative humidity) + `W` (humidity ratio) + `P` combination that
        `HAPropsSI` can't invert for `T` directly

        Searches temperature in decreasing step sizes (5, 1, 0.1, 0.01 K,
        each tried in both directions) until the relative humidity at the
        current guess matches `R_target` at that resolution, then evaluates
        `desired` at the resulting `(P, W, T)` state.

        :param PropsSI_args: the CoolProp `HAPropsSI` argument list being
            built by the enclosing :func:`PropertyLookup` call (read for `P`/`R`/`W`)
        :returns: the resolved dry-bulb temperature in K (if `desired` is
            `"Tdb"`), else `desired` evaluated at the resolved state
        """
        desired = PropsSI_args[0]
        for i, v in enumerate(PropsSI_args):
            if v == "P":
                P = PropsSI_args[i + 1]
            elif v == "R":
                R_target = PropsSI_args[i + 1]
            elif v == "W":
                W = PropsSI_args[i + 1]
        T = 273.15  # starting guess
        T_guess = T
        n_steps = 100
        search_steps = [5, -5, 1, -1, 0.1, -0.1, 0.01, -0.01]
        for step in search_steps:
            cont = True
            n_step = 0
            while cont:
                if n_step > 0:
                    T_guess += step
                try:
                    R = _CP.HAPropsSI("R", "T", T_guess, "W", W, "P", P)
                    error = abs(R_target - R)
                    if step > 0:
                        T = T_guess
                        if R < R_target:
                            cont = False
                    elif step < 0 and R < R_target:
                        T = T_guess
                    else:
                        cont = False
                except ValueError:
                    if step < 0:
                        cont = False
                n_step += 1
                if n_step > n_steps:
                    cont = False

        if desired == "Tdb":
            return T
        else:
            return _CP.HAPropsSI(desired, "P", P, "W", W, "Tdb", T)

    logger.debug("calling CoolProp HAPropsSI(%s)", ", ".join(str(i) for i in PropsSI_args))

    if "R" in PropsSI_args[1:] and "W" in PropsSI_args[1:]:
        result = humidity_search(PropsSI_args)
    else:
        result = _CP.HAPropsSI(*PropsSI_args)

    # Determine the units of the value as returned from CoolProp
    CP_return_units = CP_HA_symb_to_units[desired]
    CP_return_type = CP_HA_symb_to_type[desired]
    # Convert the returned value to the preferred units; a temperature is
    # absolute, marked with the unit the system shows it in
    unit_system = unit_system or units.preferred_units
    if preferred_units_from_type(CP_return_type, unit_system) is not None:
        result = to_preferred(Quantity(result, CP_return_units), CP_return_type, unit_system)
    return result



_TRANSPORT_GROUPS = {"thermal_conductivity": "CONDUCTIVITY", "dynamic_viscosity": "VISCOSITY",
                     "kinematic_viscosity": "VISCOSITY"}


@functools.lru_cache(maxsize=None)
def _cited(name):
    """``((Reference, detail), ...)`` behind humid air property `name` (a
    full name); cached, as each property call records them. ASHRAE RP-1485,
    which CoolProp's HAPropsSI implements, for all but the transport
    properties. HAPropsSI mixes dry air's and water vapor's viscosity and
    conductivity as Tsilingiris (2008) does, by Wilke's (1950) rule, from
    CoolProp's Air (Lemmon and Jacobsen 2004) and Water (IAPWS: Huber et
    al. 2009, 2012) models; kinematic viscosity also needs the density,
    from RP-1485."""
    from . import references
    from .references._sources import _coolprop_library, coolprop_reference

    rp1485 = [_coolprop_library().get("Herrmann-2009")]
    group = _TRANSPORT_GROUPS.get(name)
    if group is None:
        found = rp1485
    else:
        found = [references.get("Tsilingiris2008"), references.get("Wilke1950"),
                 coolprop_reference("Air", group), coolprop_reference("Water", group)]
        if name == "kinematic_viscosity":
            found += rp1485
    return tuple((ref, "") for ref in found if ref is not None)


class Properties(PropertyNames):
    """The properties of humid air: dry air with water vapor in it, at one
    pressure::

        humid_air = kj.humidair.Properties()
        h_1 = humid_air.h(T=T_1, rel_hum=0.5)

    Each property is a method named in full (``relative_humidity``,
    ``humidity_ratio``, ``thermal_conductivity``), with short names for it
    (``rel_hum``; ``omega``; ``k``). A lookup takes two properties of the
    state. A value per unit mass is per kg of dry air unless its name says
    otherwise (``humid_air_specific_enthalpy``, or ``h_ha``).

    :param pressure: the pressure the air is at (default: 1 atm)
    :param unit_system: the unit system its values come in, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in °C if that hasn't run)
    :param aliases: shortcuts for this object only, such as
        ``{"k": "heat_capacity_ratio"}``
    :param convention: where enthalpy and entropy are zero:
        ``"standard"``, ``"formation"``, ``"legacy"`` or one a
        ``kilojoule.toml`` defines (default: the notebook's, or
        ``"standard"``)
    :param names: the pressure by a short name, as in a lookup: ``p``, or
        the course's symbol for it
    """

    _label = "humidair.Properties"

    def __init__(self, pressure: Quantity | None = None, unit_system: str | None = None,
                 aliases: dict[str, str | None] | None = None,
                 convention: str | conventions.Convention | None = None,
                 **names: Quantity | None) -> None:
        for name, value in names.items():
            if list(keywords({name: None})) != ["p"]:
                raise TypeError(f"{self._label}() takes no {name!r}: it takes pressure, unit_system, "
                                "aliases and convention")
            if pressure is not None:
                raise TypeError(f"{name} and pressure are the same property; give one of them")
            pressure = value
        self._set_aliases(aliases)
        self.substance = substances.get("humid air")
        self._convention = conventions.get(convention)
        offsets = conventions.humid_air_offsets(self._convention)
        self._shift = offsets if any(offsets) else None
        unit_system = session_unit_system("kSI_C") if unit_system is None else unit_system
        self.fluid = "humidair"
        self.__p = Quantity(1.0, "atm") if pressure is None else pressure
        self.unit_system = unit_system
        self.water = rfprop("water", unit_system=unit_system, convention=self._convention)

    @property
    def convention(self) -> str:
        """The name of the convention that sets where humid air's enthalpy
        and entropy are zero"""
        return self._convention.name

    def _sources_for(self, name):
        """The sources of property `name`, for ``kj.Sources()``"""
        return list(_cited(name))

    def _sources_software(self, name):
        return ("CoolProp",)

    def _warn_water_method(self, short, prop):
        """Warn that `short` (``h_w``, ``s_w``, ``v_w``) is deprecated, with
        its replacement: a realfluid water object with this object's
        convention, so h and s have the same zero as the humid air's"""
        options = "" if self.convention == conventions.get().name else f", convention={self.convention!r}"
        warnings.warn(
            f"humidair's {short}() is deprecated and will be removed in kiloJoule 1.0. Use a "
            f'water object, water = realfluid.Properties("water"{options}), and '
            f"water.{prop}(T=..., x=0). In a states table the water is a state of its own: "
            f"{prop}['w'] = water.{prop}(T=T['w'], x=0), or states.fix('w', water, T, x=0).",
            KilojouleDeprecationWarning,
            skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),),
        )

    def __repr__(self):
        return f"<{self._label}: humid air at {self.pressure}>"

    def _lookup(self, desired, **kwargs):
        """
        Call PropertyLookup to evaluate the desired property for the indepent properties specified
        as keyword arguments

        :param desired: desired property
        :param **kwargs: any three dimensional quantities of T,T_wb,T_dp,p,p_w,w,v,v_ha,h,h_ha,s,s_ha,rel_hum,mole_fraction,
        """
        unit_system = kwargs.pop("unit_system", self.unit_system)

        def lookup(**given):
            if not self._shift:
                return PropertyLookup(desired, unit_system=self.unit_system, **given)
            return self._shifted_lookup(desired, given)

        # HAPropsSI takes one state at a time: arrays are looked up an
        # element at a time, broadcast together
        result = _broadcast.elementwise(lookup, kwargs)
        return units.tag_lookup(result, self.substance)

    def _shifted_lookup(self, desired, kwargs):
        """:meth:`_lookup` under a convention that moves h and s: CoolProp's
        own values, moved by dry air's constant plus w times water's"""
        dh_a, ds_a, dh_w, ds_w = self._shift
        given = {CP_HA_trans.get(key): key for key in kwargs if key in CP_HA_trans}
        moved = [given[k] for k in ("H", "Hha", "S", "Sha") if k in given]
        if moved and "W" not in given:
            raise ValueError(
                f"Under the {self.convention!r} convention, humid air's h and s move with its "
                f"humidity ratio, so a state fixed by {', '.join(moved)} needs w as well; "
                f"got {', '.join(kwargs)}")
        w = None
        if "W" in given:
            value = kwargs[given["W"]]
            w = float(value.to("kg_water/kg_dry_air").magnitude if isinstance(value, Quantity)
                      else value)

        def constant(symbol, w):
            dh, ds = dh_a + w * dh_w, ds_a + w * ds_w
            per_humid_air = symbol in ("Hha", "Sha")
            value = dh if symbol in ("H", "Hha") else ds
            if per_humid_air:
                value /= 1 + w
            unit = "kJ/kg_humid_air" if per_humid_air else "kJ/kg_dry_air"
            return Quantity(value, unit if symbol in ("H", "Hha") else unit + "/K")

        native = dict(kwargs)
        for symbol in ("H", "Hha", "S", "Sha"):
            if symbol in given:
                key = given[symbol]
                value = native[key]
                if not isinstance(value, Quantity):
                    value = Quantity(value, preferred_units_from_type(
                        CP_HA_symb_to_type[symbol], self.unit_system))
                native[key] = value - constant(symbol, w)
        result = PropertyLookup(desired, unit_system=self.unit_system, **native)
        symbol = CP_HA_trans[desired]
        if symbol in ("H", "Hha", "S", "Sha"):
            if w is None:
                w = float(PropertyLookup("W", unit_system=self.unit_system, **native)
                          .to("kg_water/kg_dry_air").magnitude)
            result = result + constant(symbol, w)
        return result

    def _update_kwargs(self, args, kwargs, water=False):
        """use argument unit to identify appropriate keyword

        :raises ValueError: for an argument whose units match no property
            (a dimensionless value is a relative humidity, from 0 to 1)
        """
        kwargs = keywords(kwargs)
        for arg in args:
            if isinstance(arg, Quantity):
                try:
                    arg_symb = arg.property_symbol
                    arg_dict = {arg_symb: arg}
                    kwargs = dict(**arg_dict, **kwargs)
                except:
                    try:
                        arg.to("K")  # Temperature
                        kwargs = dict(T=arg, **kwargs)
                    except:
                        try:
                            arg.to("kPa")  # pressure
                            kwargs = dict(p=arg, **kwargs)
                        except:
                            try:
                                arg.to("m^3/kg")  # specific volume
                                kwargs = dict(v=arg, **kwargs)
                            except:
                                try:
                                    arg.to("kJ/kg/K")  # entropy
                                    kwargs = dict(s=arg, **kwargs)
                                except:
                                    try:
                                        arg.to("J/kg_dry_air")  # enthalpy
                                        kwargs = dict(h=arg, **kwargs)
                                    except:
                                        try:
                                            arg.to(
                                                "J/kg_humid_air"
                                            )  # enthalpy humid air
                                            kwargs = dict(h_ha=arg, **kwargs)
                                        except:
                                            try:
                                                arg.to(
                                                    "kg_water/kg_dry_air"
                                                )  # molar density
                                                kwargs = dict(w=arg, **kwargs)
                                            except:
                                                if arg.dimensionless and (
                                                    0 <= arg <= 1
                                                ):  # relative humidity
                                                    kwargs = dict(
                                                        rel_hum=arg, **kwargs
                                                    )
                                                else:
                                                    raise _unknown_property(arg) from None
            elif 0 <= arg <= 1:  # relative humidity
                kwargs = dict(rel_hum=arg, **kwargs)
            else:
                raise _unknown_property(arg)
        if not water and "p" not in kwargs.keys():
            kwargs = dict(p=self.__p, **kwargs)
        return kwargs

    @property
    def pressure(self) -> Quantity:
        """The pressure the humid air is at, which a lookup uses unless
        it's given another. It can be set::

            humid_air.pressure = Quantity(85, "kPa")
        """
        return self.__p

    @pressure.setter
    def pressure(self, pressure: Quantity) -> None:
        """Set the pressure a lookup uses unless it's given another"""
        self.__p = pressure

    def temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Dry-bulb Temperature from two independent intensive properties

        example:
        >> humair.T(rel_hum=rel_hum_2, h=h_1)

        :param **kwargs: any two dimensional quantities of p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: Dry-bulb Temperature as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("T", **kwargs)

    def wet_bulb_temperature(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Wet-bulb Temperature from two independent intensive properties

        example:
        >> humair.T_wb(rel_hum=rel_hum_2, h=h_1)

        :param **kwargs: any two dimensional quantities of p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: Wet-bulb Temperature as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("T_wb", **kwargs)

    def dew_point_temperature(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Dew-point Temperature from two independent intensive properties

        example:
        >> humair.T_dp(rel_hum=rel_hum_2, h=h_1)

        :param **kwargs: any two dimensional quantities of p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: Dew-point Temperature as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("T_dp", **kwargs)

    def humidity_ratio(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        humidity ratio from two independent intensive properties

        example:
        >> fluid.v(T=T_1, h=h_2)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: humidity ratio as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("w", **kwargs)

    def specific_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        mixture volume per unit of dry air from two independent intensive properties

        example:
        >> fluid.v(T=T_1, h=p_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: specific volume per unit dry air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("v", **kwargs)

    def humid_air_specific_volume(self, *args: Quantity | float,
                                  **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        mixture volume per unit of humid air from two independent intensive properties

        example:
        >> fluid.v_ha(T=T_1, h=p_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,u_molar,h_molar,s_molar,d_molar
        :returns: specific volume per unit humid air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("v_ha", **kwargs)

    def water_specific_volume(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Deprecated: specific volume of liquid or vapor water, from two of its own
        properties (``v_w(T=T_1, x=0)``). Use a water object,
        ``realfluid.Properties("water")``, whose values carry their
        substance; in a ``states`` table, the water is a state of its own
        (``v['w'] = water.v(T=T['w'], x=0)``)."""
        self._warn_water_method("v_w", "v")
        kwargs = self._update_kwargs(args, kwargs, water=True)
        return Quantity(self.water.v(**kwargs).to("m^3/kg").magnitude, "m^3/kg_water")

    def specific_enthalpy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        enthalpy per unit dry air from two independent intensive properties

        example:
        >> fluid.h(T=T_1, rel_hum=re1_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific enthalpy per unit dry air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("h", **kwargs)

    def humid_air_specific_enthalpy(self, *args: Quantity | float,
                                    **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        enthalpy per unit humid air from two independent intensive properties

        example:
        >> fluid.h_ha(T=T_1, rel_hum=re1_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific enthalpy per unit humid air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("h_ha", **kwargs)

    def water_specific_enthalpy(self, *args: Quantity | float,
                                **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Deprecated: specific enthalpy of liquid or vapor water, from two of its own
        properties (``h_w(T=T_1, x=0)``). Use a water object,
        ``realfluid.Properties("water")``, whose values carry their
        substance; in a ``states`` table, the water is a state of its own
        (``h['w'] = water.h(T=T['w'], x=0)``)."""
        self._warn_water_method("h_w", "h")
        kwargs = self._update_kwargs(args, kwargs, water=True)
        return Quantity(self.water.h(**kwargs).to("kJ/kg").magnitude, "kJ/kg_water")

    def specific_entropy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        entropy per unit dry air from two independent intensive properties

        example:
        >> fluid.s(T=T_1, h=h_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific entropy per unit dry air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("s", **kwargs)

    def humid_air_specific_entropy(self, *args: Quantity | float,
                                   **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        entropy per unit humid air from two independent intensive properties

        example:
        >> fluid.s_ha(T=T_1, h=h_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: specific entropy per unit humid air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("s_ha", **kwargs)

    def water_specific_entropy(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """Deprecated: specific entropy of liquid or vapor water, from two of its own
        properties (``s_w(T=T_1, x=0)``). Use a water object,
        ``realfluid.Properties("water")``, whose values carry their
        substance; in a ``states`` table, the water is a state of its own
        (``s['w'] = water.s(T=T['w'], x=0)``)."""
        self._warn_water_method("s_w", "s")
        kwargs = self._update_kwargs(args, kwargs, water=True)
        return Quantity(self.water.s(**kwargs).to("kJ/kg/K").magnitude, "kJ/kg_water/K")

    def relative_humidity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        relative humidity from two independent intensive properties

        example:
        >> fluid.rel_hum(T=T_1, h=h_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: relative humidity as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("rel_hum", **kwargs)

    def water_mole_fraction(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        water mole fraction from two independent intensive properties

        example:
        >> fluid.y(T=T_1, h=h_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar
        :returns: water mole fraction as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("Y", **kwargs)

    def isobaric_specific_heat(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific heat per unit dry air from two independent intensive properties

        example:
        >> fluid.cp(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: specific heat per unit dry air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("cp", **kwargs)

    def humid_air_isobaric_specific_heat(self, *args: Quantity | float,
                                         **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific heat per unit humid air from two independent intensive properties

        example:
        >> fluid.cp_ha(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: specific heat per unit humid air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("cp_ha", **kwargs)

    def isochoric_specific_heat(self, *args: Quantity | float,
                                **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant volume specific heat per unit dry air from two independent intensive properties

        example:
        >> fluid.cv(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: constant volume specific heat per unit dry air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("cv", **kwargs)

    def humid_air_isochoric_specific_heat(self, *args: Quantity | float,
                                          **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant volume specific heat per unit humid air from two independent intensive properties

        example:
        >> fluid.cv_ha(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: constant volume specific heat per unit humid air as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("cv_ha", **kwargs)

    def heat_capacity_ratio(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        ratio of specific heats, c_p/c_v, of the humid air from two independent intensive properties
        {also accessible as .gamma() and .heat_ratio()}

        example:
        >> fluid.gamma(T=T_1, rel_hum=rel_hum_1)

        :returns: the ratio of specific heats as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        cp = self._lookup("cp_ha", **kwargs)
        cv = self._lookup("cv_ha", **kwargs)
        return Quantity((cp / cv).to("").magnitude, "")

    def thermal_conductivity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        thermal conductivity from two independent intensive properties
        {also accessible as .k() and .conductivity()}

        example:
        >> fluid.k(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: thermal conductivity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("k", **kwargs)

    def dynamic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        dynamic viscosity from two independent intensive properties

        example:
        >> fluid.viscosity(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: dynamic viscosity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("mu", **kwargs)

    def kinematic_viscosity(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        kinematic viscosity, mu/rho = mu v_ha, from two independent intensive properties

        example:
        >> fluid.kinematic_viscosity(T=T1, p=p1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,u_molar,h_molar,s_molar,d_molar
        :returns: kinematic viscosity as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        mu = self._lookup("viscosity", **kwargs)
        v_ha = self._lookup("v_ha", **kwargs)
        return Quantity(mu.to("Pa*s").magnitude * v_ha.to("m^3/kg_humid_air").magnitude, "m^2/s")

    def compressibility_factor(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        Compressibility factor

        example:
        >> fluid.Z(T=T_1, rel_hum=rel_hum_1)

        :param **kwargs: any two dimensional quantities of T,p,v,u,h,s,x,d,rho,u_molar,h_molar,s_molar,d_molar
        :returns: Compressibility factor as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        return self._lookup("Z", **kwargs)

    def property_diagram(
        self,
        x: str | None = None,
        y: str | None = None,
        x_units: str | None = None,
        y_units: str | None = None,
        saturation: bool = False,
        unit_system: str | None = None,
        **kwargs: Any,
    ) -> PropertyPlot:
        """A property diagram of humid air, for any two properties::

            Tv = humid_air.property_diagram(x="v", y="T")

        ``Ts_diagram()``, ``pv_diagram()``, ``Tv_diagram()``,
        ``hs_diagram()``, ``ph_diagram()`` and ``pT_diagram()`` are the
        same call for the usual pairs.

        For humidity ratio against temperature, use
        :meth:`psychrometric_chart`, which draws the lines a psychrometric
        chart has.

        :param x: the property across the bottom, by name: ``"s"``
        :param y: the property up the side, by name: ``"T"``
        :param x_units: the units of `x` (default: the unit system's)
        :param y_units: the units of `y` (default: the unit system's)
        :param saturation: ``True`` draws the saturation line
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

    def format_units(self, units: str, displaystyle: bool = True) -> str:
        """Render a units string as LaTeX for psychrometric-chart axis labels

        Abbreviates `_water`/`_dry_air` suffixes to `_w`/`_a`, renders `deg`
        as a degree symbol, and (if `displaystyle`) renders a `a/b` unit
        string as a `\\frac{a}{b}`.

        :param units: units string to format, e.g. "kg_water/kg_dry_air"
        :param displaystyle: render as a LaTeX fraction rather than `a/b` (Default value = True)
        :returns: the formatted LaTeX string
        """
        units = re.sub("_water", "_w", units)
        units = re.sub("_dry_air", "_a", units)
        units = re.sub("deg", r"^\\circ{}\!", units)
        match = re.match("(.*)/(.*)", units)
        if match and displaystyle:
            units = f"\\frac{{{match.group(1)}}}{{{match.group(2)}}}"
        return units

    def rounded_array(self, val1: float, val2: float, n: int = 20, spacing: float | None = None) -> np.ndarray:
        """Build a "nice"-spaced array of tick values spanning `val1` to `val2`,
        for psychrometric chart gridlines

        If `spacing` isn't given, tries spacings of 1, 2, 2.5, 5, and 10
        times a power of ten and picks whichever produces a tick count
        closest to `n`, mirroring how plotting libraries auto-pick
        human-friendly tick intervals.

        :param val1: one end of the range
        :param val2: the other end of the range
        :param n: target number of ticks (Default value = 20)
        :param spacing: force this tick spacing instead of choosing one automatically (Default value = None)
        :returns: a numpy array of tick values spanning `[val1, val2]`
        """
        if spacing is not None:
            spacing_mag = floor(log10(spacing))
            start = (
                spacing * 10**spacing_mag * round(val1 / (spacing * 10**spacing_mag))
            )
            ret_array = np.arange(start, val2 + spacing, spacing)
        else:
            dir = 1 if val2 > val1 else -1
            delta = abs(val2 - val1)
            mag_delta = floor(log10(delta))
            spacing = round(delta / n, -int(floor(log10(delta / n))))
            spacing_mag = floor(log10(spacing))
            spacings = {}
            lists = {}
            lengths = {}
            for i in [1, 2, 2.5, 5, 10]:
                spacings[i] = (
                    dir * i * 10**spacing_mag * round(spacing / (i * 10**spacing_mag))
                )
                spacings[i] = dir * i * 10**spacing_mag
                start = i * 10**spacing_mag * round(val1 / (i * 10**spacing_mag))
                if spacings[i] == 0:
                    spacings[i] = i * 10**spacing_mag
                lists[i] = np.arange(start, val2 + spacings[i], spacings[i])
                if lists[i][0] == -0:
                    lists[i][0] = 0
                lengths[i] = len(lists[i])
            kys = list(lengths.keys())
            lst = list(lengths.values())
            L = lst[min(range(len(lst)), key=lambda i: abs(lst[i] - n))]
            K = kys[lst.index(L)]
            ret_array = lists[K]
        if ret_array[0] == -0:
            ret_array[0] = 0
        if ret_array[-1] > val2 or ret_array[-1] < val1:
            ret_array = ret_array[:-1]
        if ret_array[0] < val1 or ret_array[-1] > val2:
            ret_array = ret_array[1:]
        return ret_array

    def psychrometric_chart(
        self,
        Tmin: Quantity | None = None,
        Tmax: Quantity | None = None,
        wmin: Quantity | None = None,
        wmax: Quantity | None = None,
        main_labels_color: str | None = None,
        major_grid_style: dict | None = None,
        minor_grid_style: dict | None = None,
        n_h: int = 15,
        n_v: int = 20,
        h_isoline_style: dict | None = None,
        v_isoline_style: dict | None = None,
        rel_hum_isoline_style: dict | None = None,
        Twb_isoline_style: dict | None = None,
        unit_system: str | None = None,
        redraw: bool = False,
        cache: bool = True,
        **kwargs: Any,
    ) -> PropertyPlot:
        """A psychrometric chart: humidity ratio against temperature, with
        lines of constant enthalpy, specific volume, relative humidity and
        wet-bulb temperature::

            chart = humid_air.psychrometric_chart()
            chart.plot_state(kj.states[1])

        The chart is kept once it's drawn, so asking for the same one
        again is quick. Another pressure has a chart of its own.

        :param Tmin: the lowest temperature on the chart (default: 30 °F)
        :param Tmax: the highest temperature (default: 50 °C)
        :param wmin: the lowest humidity ratio (default: 0)
        :param wmax: the highest humidity ratio (default: 0.03 kg of
            water per kg of dry air)
        :param main_labels_color: the color of the labels (default: black)
        :param major_grid_style: how the major grid lines are drawn, as
            Matplotlib keywords
        :param minor_grid_style: how the minor grid lines are drawn
        :param n_h: how many lines of constant enthalpy
        :param n_v: how many lines of constant specific volume
        :param h_isoline_style: how the lines of constant enthalpy and
            their labels are drawn
        :param v_isoline_style: the same, for constant specific volume
        :param rel_hum_isoline_style: the same, for constant relative
            humidity
        :param Twb_isoline_style: the same, for constant wet-bulb
            temperature
        :param unit_system: the unit system that gives the axes their
            units (default: this object's)
        :param redraw: ``True`` draws the chart afresh, in place of the
            one kept
        :param cache: ``False`` doesn't keep the chart
        :param **kwargs: passed on to the drawing of the chart
        :returns: the chart, a property diagram
        """
        if self.cached_psychrometric_chart.cache_info().currsize > 0:
            show_psych = True
        else:
            show_psych = False

        if redraw or not cache:
            self.cached_psychrometric_chart.cache_clear()
        if kwargs.get("error_bar_style"):  # what the chart is kept by has to be hashable
            kwargs["error_bar_style"] = tuple(dict(kwargs["error_bar_style"]).items())

        psych = self.cached_psychrometric_chart(
            Tmin,
            Tmax,
            wmin,
            wmax,
            main_labels_color,
            major_grid_style,
            minor_grid_style,
            n_h,
            n_v,
            h_isoline_style,
            v_isoline_style,
            rel_hum_isoline_style,
            Twb_isoline_style,
            unit_system or self.unit_system,
            self.__p,
            **kwargs,
        )

        if show_psych:
            psych.show()
        return psych

    @functools.lru_cache()
    def cached_psychrometric_chart(
        self,
        Tmin: Quantity | None = None,
        Tmax: Quantity | None = None,
        wmin: Quantity | None = None,
        wmax: Quantity | None = None,
        main_labels_color: str | None = None,
        major_grid_style: dict[str, Any] | None = None,
        minor_grid_style: dict[str, Any] | None = None,
        n_h: int = 15,
        n_v: int = 20,
        h_isoline_style: dict[str, Any] | None = None,
        v_isoline_style: dict[str, Any] | None = None,
        rel_hum_isoline_style: dict[str, Any] | None = None,
        Twb_isoline_style: dict[str, Any] | None = None,
        unit_system: str | None = None,
        pressure: Quantity | None = None,
        **kwargs: Any,
    ) -> PropertyPlot:
        """Draw the full ASHRAE-style psychrometric chart; does the actual work
        for :meth:`psychrometric_chart`, which callers should use instead

        Memoized with `functools.lru_cache` -- repeat calls with identical
        arguments return the same `PropertyPlot` instead of redrawing it, so
        `main_labels_color`/`*_grid_style`/`*_isoline_style` arguments must
        be hashable (e.g. tuples of items, not plain dicts, if overridden).

        :param Tmin: lower temperature axis limit (Default value = None)
        :param Tmax: upper temperature axis limit (Default value = None)
        :param wmin: lower humidity ratio axis limit (Default value = None)
        :param wmax: upper humidity ratio axis limit (Default value = None)
        :param main_labels_color: color for axis/isoline labels (Default value = None, "black")
        :param major_grid_style: line style dict for major gridlines (Default value = None)
        :param minor_grid_style: line style dict for minor gridlines (Default value = None)
        :param n_h: number of constant-enthalpy isolines (Default value = 15)
        :param n_v: number of constant-specific-volume isolines (Default value = 20)
        :param h_isoline_style: line/label style dict for constant-enthalpy isolines (Default value = None)
        :param v_isoline_style: line/label style dict for constant-specific-volume isolines (Default value = None)
        :param rel_hum_isoline_style: line/label style dict for constant-relative-humidity isolines (Default value = None)
        :param Twb_isoline_style: line/label style dict for constant-wet-bulb isolines (Default value = None)
        :param unit_system: unit system for axis units (Default value = None, uses `self.unit_system`)
        :param pressure: the object's pressure, which the chart is drawn at: here so that a chart
            drawn at another pressure isn't returned (Default value = None)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        psych = self.property_diagram(
            x="T",
            y="omega",
            saturation=False,
            unit_system=unit_system,
            p=self.__p,
            **kwargs,
        )

        # Line Styles
        main_labels_color = main_labels_color or "black"
        major_grid_style = major_grid_style or dict(
            linestyle="-", linewidth=0.5, color=[0.4, 0.4, 0.4, 0.4]
        )
        minor_grid_style = minor_grid_style or dict(
            linestyle="-", linewidth=0.25, color=[0.4, 0.4, 0.4, 0.4]
        )
        h_isoline_style = h_isoline_style or dict(
            linestyle="-",
            linewidth=0.5,
            color=[0.4, 0.4, 0.4, 0.4],
            pos=0,
            labelprops=dict(ha="right", va="center", pos=0.0),
        )
        v_isoline_style = v_isoline_style or dict(
            linestyle="-",
            linewidth=0.5,
            color=[0.4, 0.4, 0.4, 0.4],
            labelprops=dict(color="grey", offset=2),
        )
        rel_hum_isoline_style = rel_hum_isoline_style or dict(
            linestyle="-",
            linewidth=0.5,
            color=[0.4, 0.4, 0.4, 0.4],
            labelprops=dict(ha="right", color="grey", offset=2),
        )
        Twb_isoline_style = Twb_isoline_style or dict(
            linestyle=(0, (5, 10)),
            linewidth=0.5,
            color=[0.4, 0.4, 0.4, 0.4],
            pos=0.2,
            labelprops=dict(ha="left", color="grey", offset=2),
        )

        # Set Axis limits
        if Tmin is None:
            Tmin = Quantity(30.0, "degF")
        Tmin = Tmin.to(psych.x_units)
        if Tmax is None:
            Tmax = Quantity(50.0, "degC")
        Tmax = Tmax.to(psych.x_units)
        if wmin is None:
            wmin = Quantity(0.0, "kg_water/kg_dry_air")
        wmin = wmin.to(psych.y_units)
        if wmax is None:
            wmax = Quantity(0.03, "kg_water/kg_dry_air")
        wmax = wmax.to(psych.y_units)
        psych.Tmin, psych.Tmax, psych.wmin, psych.wmax = Tmin, Tmax, wmin, wmax
        psych.ax.set_xlim(left=Tmin.magnitude, right=Tmax.magnitude)
        psych.ax.set_ylim(bottom=wmin.magnitude, top=wmax.magnitude)

        # Set axis labels
        x_units_str = f"{self.format_units(f'{psych.x_units}')}"
        y_units_str = f"{self.format_units(f'{psych.y_units}')}"
        psych.ax.set_xlabel(
            f"Dry-Bulb Temperature, $T_{{\\mathrm{{db}}}}\\ [\\mathrm{{{x_units_str}}}]$"
        )
        psych.ax.set_ylabel(
            f"Humidity Ratio, $\\omega\\ \\left[\\mathrm{{{y_units_str}}}\\right]$"
        )

        # Set axis style
        psych.ax.yaxis.tick_right()
        psych.ax.yaxis.set_label_position("right")
        psych.ax.spines["right"].set_visible(True)
        psych.ax.spines["left"].set_visible(False)

        # Add Plot Title
        try:
            pressure_str = f"{psych.props.p}"
        except:
            pressure_str = f"{psych.props.p:~L}"
        title = f"Psychrometric Chart\nPressure: $\\mathrm{{{pressure_str}}}$"
        psych.text(
            (0.05 * (Tmax - Tmin) + Tmin).magnitude,
            (0.9 * (wmax - wmin) + wmin).magnitude,
            title,
            fontsize=12,
        )

        # Draw grid
        # Dry-bulb grid
        tickscale = 1
        x_major_ticks = self.rounded_array(Tmin.magnitude, Tmax.magnitude, spacing=5)
        x_minor_ticks = self.rounded_array(Tmin.magnitude, Tmax.magnitude, spacing=1)
        plt.xticks(x_major_ticks)
        ymin = wmin
        for i in x_major_ticks:
            ymax = min(psych.props.w(T_db=Quantity(i, psych.x_units), rel_hum=1), wmax)
            psych.ax.plot([i, i], [ymin.magnitude, ymax.magnitude], **major_grid_style)
        for i in x_minor_ticks:
            ymax = min(psych.props.w(T_db=Quantity(i, psych.x_units), rel_hum=1), wmax)
            psych.ax.plot([i, i], [ymin.magnitude, ymax.magnitude], **minor_grid_style)

        # Humidity ratio grid
        y_minor_ticks = self.rounded_array(
            wmin.magnitude, wmax.magnitude, spacing=0.001
        )
        y_major_ticks = self.rounded_array(
            wmin.magnitude, wmax.magnitude, spacing=0.005
        )
        plt.yticks(y_major_ticks)
        xmax = Tmax
        for i in y_major_ticks:
            xmin = Tmin
            try:
                phi_left_lim = psych.props.rel_hum(
                    T_db=Tmin, w=Quantity(i, psych.y_units)
                )
            except:
                xmin = psych.props.T(w=Quantity(i, psych.y_units), rel_hum=1).to(
                    psych.x_units
                )
            psych.ax.plot([xmin.magnitude, xmax.magnitude], [i, i], **major_grid_style)
        for i in y_minor_ticks:
            xmin = Tmin
            try:
                phi_left_lim = psych.props.rel_hum(
                    T_db=Tmin, w=Quantity(i, psych.y_units)
                )
            except:
                xmin = psych.props.T(w=Quantity(i, psych.y_units), rel_hum=1).to(
                    psych.x_units
                )
            psych.ax.plot([xmin.magnitude, xmax.magnitude], [i, i], **minor_grid_style)

        # Saturated line
        psych._plot_iso_wrapper(
            iso_symb="rel_hum", iso_value=1, label=False, linestyle="-", color="black"
        )
        # Relative humidity lines
        for i in [0.1]:
            lstyle = dict(**rel_hum_isoline_style)
            lstyle["labelprops"] = dict(**rel_hum_isoline_style["labelprops"])
            lstyle["labelprops"]["color"] = main_labels_color
            psych._plot_iso_wrapper(
                iso_symb="rel_hum",
                iso_value=i,
                label=f"$\\phi=10\\%$",
                xcoor=(Tmin + 0.95 * (Tmax - Tmin)).magnitude,
                **lstyle,
            )
        for i in [
            0.02,
            0.04,
            0.06,
            0.08,
            0.15,
            0.2,
            0.25,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
        ]:
            rel_hum = i
            xmin, xmax = Tmin, Tmax
            if psych.props.w(rel_hum=rel_hum, T=Tmax) > wmax:
                xmax = psych.props.T(w=wmax, rel_hum=rel_hum)
                psych.plot_iso_line(
                    iso_symb="rel_hum",
                    iso_value=rel_hum,
                    x_range=[xmin, xmax],
                    label=f"{int(i*100)}%",
                    ycoor=(wmin + 0.95 * (wmax - wmin)).magnitude,
                    **rel_hum_isoline_style,
                )
            else:
                psych.plot_iso_line(
                    iso_symb="rel_hum",
                    iso_value=rel_hum,
                    x_range=[xmin, xmax],
                    label=f"{int(i*100)}%",
                    xcoor=(Tmin + 0.95 * (Tmax - Tmin)).magnitude,
                    **rel_hum_isoline_style,
                )

        # Enthalpy lines
        hmin = psych.props.h(T=Tmin, w=wmin)
        hmax = psych.props.h(T=Tmax, w=wmax)
        h_units = hmin.units
        h_units_str = f"{self.format_units(f'{h_units}')}"
        for i in self.rounded_array(hmin.magnitude, hmax.magnitude, 15):
            h = Quantity(i, h_units)
            xmin = max(psych.props.T(h=h, rel_hum=1), Tmin, psych.props.T(h=h, w=wmax))
            xmax = min(psych.props.T(h=h, w=wmin), Tmax, psych.props.T(h=h, w=wmin))
            try:
                psych.plot_iso_line(
                    iso_symb="h",
                    iso_value=h,
                    x_range=[xmin, xmax],
                    label=f"{int(i) if i.is_integer() else i}",
                    **h_isoline_style,
                )
            except:
                pass
        # Enthalpy axis label
        psych._plot_iso_wrapper(
            iso_symb="rel_hum",
            iso_value=1,
            label=f"Enthalpy, $h$ $\\left[\\mathrm{{{h_units_str}}}\\right]$",
            linewidth=None,
            pos=0.5,
            labelprops=dict(offset=25),
        )

        # Specific volume lines
        vmin = psych.props.v(T=Tmin, omega=wmin)
        vmax = psych.props.v(T=Tmax, omega=wmax)
        v_units = vmin.units
        v_units_str = f"{self.format_units(f'{v_units}',displaystyle=False)}"
        v_list = self.rounded_array(vmin.magnitude, vmax.magnitude, 20)
        v_main_label_index = int(len(v_list) * 0.6)
        for i, val in enumerate(v_list):
            v = Quantity(val, v_units)
            ymax = min(psych.props.w(v=v, rel_hum=1), wmax)
            try:
                ymin = max(psych.props.w(T=Tmax, v=v), wmin)
            except ValueError:
                ymin = wmin
            v_string = int(val) if val.is_integer() else f"{_digits.half_up(val, 5):.5}".rstrip()
            if i == v_main_label_index:
                lstyle = dict(**v_isoline_style)
                lstyle["labelprops"] = dict(**v_isoline_style["labelprops"])
                lstyle["labelprops"]["color"] = main_labels_color
                psych.plot_iso_line(
                    iso_symb="v",
                    iso_value=v,
                    y_range=[ymax, ymin],
                    n_points=10,
                    label=f"$v={v_string}\\ \\mathrm{{{v_units_str}}}$",
                    pos=0.7,
                    **lstyle,
                )
            else:
                try:
                    psych.plot_iso_line(
                        iso_symb="v",
                        iso_value=v,
                        y_range=[ymax, ymin],
                        label=v_string,
                        n_points=10,
                        pos=0.7,
                        **v_isoline_style,
                    )
                except:
                    pass

        # Wet-bulb Temperature lines
        T_units = Tmin.units
        T_units_str = f"{self.format_units(f'{T_units}',displaystyle=False)}"
        Twb_main_label_index = int(len(x_major_ticks) * 0.5)
        for i, T in enumerate(x_major_ticks[:-1]):
            Twb = Quantity(T, psych.x_units)
            ymax = min(psych.props.w(T=Twb, rel_hum=1), wmax)
            try:
                ymin = max(psych.props.w(T=Tmax, T_wb=Twb), wmin)
            except ValueError:
                ymin = wmin
            if ymin < wmax:
                if i == Twb_main_label_index:
                    lstyle = dict(**Twb_isoline_style)
                    lstyle["labelprops"] = dict(**Twb_isoline_style["labelprops"])
                    lstyle["labelprops"]["color"] = main_labels_color
                    psych.plot_iso_line(
                        iso_symb="T_wb",
                        iso_value=Twb,
                        y_range=[ymax, ymin],
                        n_points=10,
                        label=f"$T_\\mathrm{{wb}}={int(T)}\\mathrm{{{T_units_str}}}$",
                        **lstyle,
                    )
                else:
                    psych.plot_iso_line(
                        iso_symb="T_wb",
                        iso_value=Twb,
                        y_range=[ymax, ymin],
                        n_points=10,
                        label=f"${int(T)}\\mathrm{{{T_units_str}}}$",
                        **Twb_isoline_style,
                    )

        return psych

    def Ts_diagram(self, unit_system: str | None = None, saturation: bool = False, **kwargs: Any) -> PropertyPlot:
        """Temperature-entropy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = False)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="s", y="T", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def pv_diagram(self, unit_system: str | None = None, saturation: bool | None = None, log_x: bool | None = None,
                   log_y: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-specific volume diagram; see :meth:`property_diagram`

        .. note:: the `self.fluid == "Air"` branch below is dead code left
           over from copying this from realfluid.py/idealgas.py --
           `Properties.fluid` is always the literal string `"humidair"`
           here (set in `__init__`), never `"Air"`, so `saturation`/`log_x`/
           `log_y` always take the `else` values.

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, always resolves to `True`)
        :param log_x: log-scale x-axis (Default value = None, always resolves to `True`)
        :param log_y: log-scale y-axis (Default value = None, always resolves to `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if self.fluid == "Air":
            saturation = saturation or False
            log_x = log_x or False
            log_y = log_y or False
        else:
            saturation = True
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

        .. note:: see the note on :meth:`pv_diagram` -- the `fluid == "Air"`
           check below is dead code; `saturation` always resolves to `True`.

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, always resolves to `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if self.fluid == "Air":
            saturation = saturation or False
        else:
            saturation = saturation or True
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="v", y="T", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def hs_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Enthalpy-entropy diagram; see :meth:`property_diagram`

        .. note:: see the note on :meth:`pv_diagram` -- the `fluid == "Air"`
           check below is dead code; `saturation` always resolves to `True`.

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, always resolves to `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if self.fluid == "Air":
            saturation = saturation or False
        else:
            saturation = saturation or True
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="s", y="h", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def ph_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-enthalpy diagram; see :meth:`property_diagram`

        .. note:: see the note on :meth:`pv_diagram` -- the `fluid == "Air"`
           check below is dead code; `saturation` always resolves to `True`.

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, always resolves to `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if self.fluid == "Air":
            saturation = saturation or False
        else:
            saturation = saturation or True
        unit_system = unit_system or self.unit_system
        return self.property_diagram(
            x="h", y="p", unit_system=unit_system, saturation=saturation, **kwargs
        )

    def pT_diagram(self, unit_system: str | None = None, saturation: bool | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-temperature diagram; see :meth:`property_diagram`

        .. note:: see the note on :meth:`pv_diagram` -- the `fluid == "Air"`
           check below is dead code; `saturation` always resolves to `True`.

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param saturation: plot the saturation dome (Default value = None, always resolves to `True`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        if self.fluid == "Air":
            saturation = saturation or False
        else:
            saturation = saturation or True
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
    unit_system: str = "SI_C",
    **kwargs: Any,
) -> PropertyPlot:
    """Deprecated: builds a `Properties` instance and its `PropertyPlot` in one
    call, instead of `Properties(pressure=...).property_diagram(...)`

    :param x: property symbol for the x-axis, e.g. 'T' (Default value = None)
    :param y: property symbol for the y-axis, e.g. 'w' (Default value = None)
    :param x_units: units for the x-axis (Default value = None)
    :param y_units: units for the y-axis (Default value = None)
    :param plot_type: currently unused (Default value = None)
    :param fluid: currently unused -- accepted for signature compatibility
        with the `realfluid`/`idealgas` versions of this function, but humid
        air has no fluid to select; pass `pressure=...` (via `**kwargs`) instead (Default value = None)
    :param saturation: plot the saturation dome (Default value = False)
    :param unit_system: unit system for return values and default axis units (Default value = "SI_C")
    :param **kwargs: passed through to both `Properties` and `PropertyPlot`
    :returns: the `PropertyPlot`
    """
    props = Properties(unit_system=unit_system, **kwargs)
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
