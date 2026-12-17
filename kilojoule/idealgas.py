"""
    idealgas
    ~~~~~~~~
    Ideal-gas thermodynamic properties, backed by PYroMat. See
    :class:`Properties` for the main entry point.
"""
import logging

from .aliases import PropertyNames, keywords
from .common import (
    preferred_units_from_type,
    preferred_units_from_symbol,
    predefined_unit_types,
    input_units_from_type,
    to_preferred,
    invert_dict,
)
from .units import ureg, Quantity
from .plotting import PropertyPlot
from ._lazy import LazyModule
from ._logging import verbose_logging
from ._setup import session_unit_system

logger = logging.getLogger(__name__)

pm = LazyModule("pyromat")  # loads when the first ideal gas is created

# universal gas constant
R_u = R_bar = Quantity(8.31446261815324, "kJ/kmol/K")
R_u_si = 8.31446261815324

# Default PYroMat units for symbols
pm_units_to_symb = {
    "K": ["T"],
    "bar": ["p"],
    "kg/m^3": ["d"],
    "m^3/kg": ["v"],
    "kJ/kg/K": ["Cp", "Cv", "cp", "cv", "C", "c", "s", "R"],
    "kg/kmol": ["M", "MW", "m", "mw", "mm"],
    "kJ/kg": ["h", "u", "e"],
    " ": ["gamma", "gam", "k"],
}
pm_symb_to_units = invert_dict(pm_units_to_symb)

# kilojoule's ideal-gas property symbols -> PYroMat's keyword and units
_PM_KEYWORDS = {
    "T": ("T", "K"),
    "h": ("h", "kJ/kg"),
    "u": ("e", "kJ/kg"),
    "p": ("p", "bar"),
    "d": ("d", "kg/m^3"),
    "v": ("v", "m^3/kg"),
    "s": ("s", "kJ/kg/K"),
}


def _given(kwargs):
    """The properties in `kwargs`, for an error message"""
    names = [symb for symb, value in kwargs.items() if value is not None]
    return ", ".join(names) or "none"

# class Mixture:
#     """ """
#     def __init__(self, formula=None, y=None, mf=None, unit_system="SI_K", verbose=False):


# class IdealGasProperty(Quantity):
#     """ """
#     def __init__(self, value, units, property_source, property_symbol):
#         self.property_source = property_source
#         self.property_symbol = property_symbol
#         super().__init__(value, units)


class Properties(PropertyNames):
    """A class to return thermodynamic properties for an ideal gas, backed by PYroMat

    Each property is a method named in full (``specific_enthalpy``,
    ``heat_capacity_ratio``), with the short names of
    :mod:`kilojoule.aliases` (``h``; ``gamma`` and ``heat_ratio``).
    ``k`` is the thermal conductivity in every kiloJoule module, which
    the ideal-gas model doesn't give.
    """

    _label = "idealgas.Properties"

    def __init__(self, fluid, unit_system=None, verbose=False, aliases=None):
        """
        :param fluid: PYroMat ideal-gas species name, e.g. 'N2', 'CO2' (looked
            up as `ig.{fluid}`; 'air'/'Air' is special-cased to PYroMat's `ig.air`)
        :param unit_system: unit system for return values -- one of 'SI_C', 'SI_K', 'English_F', 'English_R' (Default value = None: ``setup()``'s units, or "kSI_K" before ``setup()``)
        :param verbose: show debug messages from this object's property
            lookups (see :func:`kilojoule.debug_logging`) (Default value = False)
        :param aliases: shortcuts for this object only, e.g.
            ``{"k": "heat_capacity_ratio"}`` (Default value = None)
        """
        self._set_aliases(aliases)
        self.verbose = verbose
        self.unit_system = session_unit_system("kSI_K") if unit_system is None else unit_system
        self.fluid = fluid
        if fluid.lower() == "air":
            fluid = "air"
        self._pm = pm.get(f"ig.{fluid}")
        self._pm.config = pm.config
        self._units_to_independent_property = {
            "K": ["T"],
            "Pa": ["p"],
            "m^3/g": ["v"],
            "J/g/K": ["s"],
            "J/g": ["u", "h"],
            "g/m^3": ["d"],
        }

    def _update_kwargs(self, args, kwargs, min_length=2):
        """Merge positional Quantity args into `kwargs`, inferring each one's
        property keyword from its units (or its `.property_symbol` if set),
        then drop redundant dependent properties and enforce a minimum count

        Positional arguments whose units match both internal energy and
        enthalpy (`kJ/kg`, ambiguous between `u`/`h`) raise `ValueError`
        asking for the explicit keyword form instead.

        :param args: positional Quantity arguments to classify and merge into `kwargs`
        :param kwargs: explicit `symbol=value` arguments
        :param min_length: minimum number of independent properties required after merging (Default value = 2)
        :returns: the merged, unit-coerced kwargs dict
        """
        kwargs = keywords(kwargs)
        enthalpy_check = False
        for arg in args:
            try:
                arg_symb = arg.property_symbol
                arg_dict = {arg_symb: arg}
                kwargs = dict(**arg_dict, **kwargs)
            except:
                try:
                    arg.to("K")
                    kwargs = dict(T=arg, **kwargs)
                except:
                    try:
                        arg.to("kPa")
                        kwargs = dict(p=arg, **kwargs)
                    except:
                        try:
                            arg.to("m^3/kg")
                            kwargs = dict(v=arg, **kwargs)
                        except:
                            try:
                                arg.to("kJ/kg/K")
                                kwargs = dict(s=arg, **kwargs)
                            except:
                                try:
                                    arg.to("kg/m^3")
                                    kwargs = dict(d=arg, **kwargs)
                                except:
                                    try:
                                        arg.to("kJ/kg")  # internal energy or enthalpy
                                        enthalpy_check = True
                                    except:
                                        raise ValueError(
                                            f"Unable to determine property type for {arg} based on units:"
                                            " pass it as a keyword argument, e.g. T=..., p=..., s=..."
                                        ) from None
        if enthalpy_check:
            raise ValueError(
                """
Cannot distinguish between internal energy and enthalpy based on units.
Use the long-form `(keyword = argument)` notation, i.e.
>>> s[1] = air.s(p[1],h=h[1]) # short-form for p, long-form for h
"""
            )
        for k, v in kwargs.items():
            if not isinstance(v, Quantity):
                arg_units = input_units_from_type(predefined_unit_types[k], self.unit_system)
                kwargs[k] = Quantity(v, arg_units)
        # If two dependent variables are used, drop one
        keys = kwargs.keys()
        if "T" in keys and "h" in keys:
            del kwargs["h"]
        if "T" in keys and "u" in keys:
            del kwargs["u"]
        if "u" in keys and "h" in keys:
            del kwargs["u"]
        if len(kwargs) < min_length:
            raise Exception(f"Must supply at least {min_length} independent properties")
        return kwargs

    def _to_quantity(self, pm_symb, pm_result, pm_result_type):
        """
        Processes the result from a PYroMat call to strip and array wrapping
        and converted to the preferred unit type

        :param pm_symb: string from of symbol using PYroMat nomenclature
        :param pm_result: value returned from PYroMat
        :param pm_result_type: type of quantity - used to determine final (preferred units)
        :returns: a dimensional quantity in the preferred units
        """
        try:
            pm_result = pm_result[0]
        except Exception:
            pass  # PYroMat returned a scalar
        result_units = pm_symb_to_units[pm_symb]
        return to_preferred(Quantity(pm_result, result_units), pm_result_type, self.unit_system)

    def _pm_state(self, kwargs):
        """PYroMat keywords, in its units, for the state that `kwargs` gives

        The first given of T, h and u (any one of them fixes an ideal gas's
        temperature), then the first given of p, d, v and s, or two of them
        if none of T, h and u was given. Keys that aren't properties of the
        gas (a mass flow rate, ...) are left out.

        :param kwargs: kilojoule property symbols and Quantities
        :returns: dict of PYroMat keywords and floats
        """
        given = [symb for symb in _PM_KEYWORDS if kwargs.get(symb) is not None]
        thermal = [symb for symb in given if symb in ("T", "h", "u")][:1]
        others = [symb for symb in given if symb in ("p", "d", "v", "s")]
        if "d" in others and "v" in others:
            others.remove("v")  # the same property
        state = {}
        for symb in thermal + others[: 2 - len(thermal)]:
            pm_symb, units = _PM_KEYWORDS[symb]
            state[pm_symb] = kwargs[symb].to(units).magnitude
        return state

    @verbose_logging
    def _get_p_from_others(self, verbose=False, **kwargs):
        """Pressure, as a float in bar, from `p` itself or two other
        properties: one of T, h and u with one of v (or d) and s, or v (or
        d) with s

        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: kilojoule property symbols and Quantities
        :returns: pressure as a float in the default PYroMat units
        :raises ValueError: if the properties don't fix the pressure
        """
        if kwargs.get("p") is not None:
            return kwargs["p"].to("bar").magnitude
        state = self._pm_state(kwargs)
        if len(state) < 2:
            raise ValueError(
                f"The pressure of an ideal gas needs two properties, not both of "
                f"them from T, h and u; got {_given(kwargs)}"
            )
        logger.debug("calling PYroMat p(%s)", state)
        return self._pm.p(**state)[0]

    @verbose_logging
    def _get_T_from_others(self, verbose=False, **kwargs):
        """Temperature, as a float in K, from `T` itself, from h or u alone,
        or from two of p, v (or d) and s

        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: kilojoule property symbols and Quantities
        :returns: temperature as a float in the default PYroMat units
        :raises ValueError: if the properties don't fix the temperature
        """
        if kwargs.get("T") is not None:
            return kwargs["T"].to("K").magnitude
        state = self._pm_state(kwargs)
        if not ("h" in state or "e" in state or len(state) == 2):
            raise ValueError(
                f"The temperature of an ideal gas needs T, h or u, or two of p, "
                f"v (or d) and s; got {_given(kwargs)}"
            )
        logger.debug("calling PYroMat T(%s)", state)
        return self._pm.T(**state)[0]

    @verbose_logging
    def temperature(self, *args, verbose=False, **kwargs):
        """
        Temperature from one or two independent, intensive properties

        example:
        >>> air.T(v=v1, p=p1)
        >>> air.T(h=h1)
        >>> air.T(u=u1)
        >>> air.T(d=d1, s=s1)

        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: one or two dimensional quantities of p,d,v,u,h,s
        :returns: Temperature as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        logger.debug("T from %s", kwargs)
        pm_result = self._get_T_from_others(verbose=verbose, **kwargs)
        return self._to_quantity("T", pm_result, "temperature")

    def pressure(self, *args, **kwargs):
        """
        pressure from two independent, intensive properties

        example:
        >>> air.p(v=v1, T=T1)
        >>> air.p(v=v1, h=h1)
        >>> air.p(d=d1, s=s1)

        :param **kwargs: two dimensional quantities of T,d,v,u,h,s
        :returns: pressure as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        pm_result = self._get_p_from_others(**kwargs)
        return self._to_quantity("p", pm_result, "pressure")

    def isobaric_specific_heat(self, *args, **kwargs):
        """
        constant pressure specific heat from one or two independent, intensive properties

        example:
        >>> air.cp(T=T1)
        >>> air.cp(h=h1)
        >>> air.cp(d=d1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: constant pressure specific as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        T_pm = self._get_T_from_others(**kwargs)
        pm_result = self._pm.cp(T=T_pm)[0]
        return self._to_quantity("Cp", pm_result, "specific heat")

    def isochoric_specific_heat(self, *args, **kwargs):
        """
        constant volume specific heat from one or two independent, intensive properties

        example:
        >>> air.cv(T=T1)
        >>> air.cv(h=h1)
        >>> air.cv(d=d1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: constant pressure specific as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        T_pm = self._get_T_from_others(**kwargs)
        pm_result = self._pm.cv(T=T_pm)[0]
        return self._to_quantity("Cv", pm_result, "specific heat")

    def heat_capacity_ratio(self, *args, **kwargs):
        """
        ratio of specific heats, c_p/c_v, from one or two independent, intensive properties
        {also accessible as .gamma() and .heat_ratio()}

        example:
        >>> air.gamma(T=T1)
        >>> air.gamma(h=h1)
        >>> air.gamma(d=d1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: the ratio of specific heats as a dimensionless quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        T_pm = self._get_T_from_others(**kwargs)
        pm_result = self._pm.gam(T=T_pm)
        return self._to_quantity("k", pm_result, "dimensionless")

    def density(self, *args, **kwargs):
        """
        density from two independent, intensive properties

        example:
        >>> air.d(T=T1, p=p1)
        >>> air.d(v=v1)
        >>> air.d(h=h1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param p: pressure as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: density as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        T_pm = self._get_T_from_others(**kwargs)
        p_pm = self._get_p_from_others(**kwargs)
        pm_result = self._pm.d(T=T_pm, p=p_pm)[0]
        return self._to_quantity("d", pm_result, "density")

    def specific_volume(self, *args, **kwargs):
        """
        specific volume from two independent, intensive properties

        example:
        >>> air.v(T=T1, p=p1)
        >>> air.v(d=d1)
        >>> air.v(h=h1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param p: pressure as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: specific volume as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        d = self.d(**kwargs)
        return 1 / d

    def specific_internal_energy(self, *args, **kwargs):
        """
        specific internal energy from one or two independent, intensive properties

        example:
        >>> air.u(T=T1)
        >>> air.u(h=h1)
        >>> air.u(d=d1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of p,d,v,h,s
        :returns: specific internal energy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        T_pm = self._get_T_from_others(**kwargs)
        pm_result = self._pm.e(T=T_pm)[0]
        return self._to_quantity("e", pm_result, "specific energy")

    @verbose_logging
    def specific_enthalpy(self, *args, verbose=False, **kwargs):
        """
        specific enthalpy from one or two independent, intensive properties

        example:
        >>> air.h(T=T1)
        >>> air.h(h=h1)
        >>> air.h(d=d1, s=s1)

        :param T: temperature as a dimensional quantity (Default value = None)
        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: zero, one, or two dimensional quantities of p,d,v,u,s
        :returns: specific enthalpy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        T_pm = self._get_T_from_others(**kwargs)
        pm_result = self._pm.h(T=T_pm)[0]
        return self._to_quantity("h", pm_result, "specific energy")

    def specific_entropy(self, *args, **kwargs):
        """
        specific entropy from two independent, intensive properties

        example:
        >>> T1 = Quantity(300,'K')
        >>> p1 = Quantity(100,'kPa')
        >>> air.s(T=T1, p=p1)
        6.7077 kJ/K/kg
        >>> air.s(d=d1, u=u1)
        ...
        >>> air.s(h=h1, p=p1)
        ...

        :param T: temperature as a dimensional quantity (Default value = None)
        :param p: pressure as a dimensional quantity (Default value = None)
        :param **kwargs: zero, one, or two dimensional quantities of d,v,u,h,s
        :returns: specific entropy as a dimensional quantity
        """
        kwargs = self._update_kwargs(args, kwargs)
        T_pm = self._get_T_from_others(**kwargs)
        p_pm = self._get_p_from_others(**kwargs)
        pm_result = self._pm.s(T=T_pm, p=p_pm)[0]
        return self._to_quantity("s", pm_result, "specific entropy")

    @property
    @verbose_logging
    def specific_gas_constant(self, *args, **kwargs):
        """
        specific gas constant (independent of state)

        example:
        >>> air.R
        0.28705 kJ/K/kg
        """
        try:
            pm_result = self._pm.R
            if not isinstance(pm_result, float):
                pm_result = self._pm.R()
        except Exception as e:
            logger.debug("PYroMat has no R for %s (%s); using R_u/M", self.fluid, e)
            pm_result = R_u_si / self._pm.mw()
        return self._to_quantity("R", pm_result, "specific heat")

    @property
    def molar_mass(self, *args, **kwargs):
        """molar mass (independent of state)
        {also accessible as .M, .mm and .mw}

        example:
        >>> air.mm
        28.965 kg/kmol

        """
        pm_result = self._pm.mw()
        return self._to_quantity("mw", pm_result, "molar mass")

    @property
    @verbose_logging
    def mole_fractions(self, *args, **kwargs):
        """mixture composition as mole fractions (independent of state)

        example:
        >>> air.X
        {'ig.Ar': 0.009350187003740077,
        'ig.CO2': 0.00031400628012560254,
        'ig.N2': 0.7808556171123423,
        'ig.O2': 0.2094801896037921}
        """
        try:
            pm_result = self._pm.X()
        except AttributeError as e:
            logger.debug("PYroMat has no X() for %s (%s); a pure substance", self.fluid, e)
            pm_result = {self._pm.data["id"]: 1.0}
        return pm_result

    @property
    @verbose_logging
    def mass_fractions(self, *args, **kwargs):
        """mixture composition as mass fractions (independent of state)

        example:
        >>> air.Y
        {'ig.Ar': 0.012895634840195168,
        'ig.CO2': 0.0004771062632750561,
        'ig.N2': 0.7552055804206431,
        'ig.O2': 0.23142167847588652}
        """
        try:
            pm_result = self._pm.Y()
        except AttributeError as e:
            logger.debug("PYroMat has no Y() for %s (%s); a pure substance", self.fluid, e)
            pm_result = {self._pm.data["id"]: 1.0}
        return pm_result

    def property_diagram(
        self,
        x=None,
        y=None,
        x_units=None,
        y_units=None,
        saturation=False,
        unit_system=None,
        **kwargs,
    ):
        """Create a :class:`~kilojoule.plotting.PropertyPlot` of this gas for
        an arbitrary pair of properties; the `x*_diagram`/`*y_diagram` methods
        below are convenience wrappers around this for common property pairs

        :param x: property symbol for the x-axis, e.g. 's' (Default value = None)
        :param y: property symbol for the y-axis, e.g. 'T' (Default value = None)
        :param x_units: units for the x-axis (Default value = None, inferred from `unit_system`)
        :param y_units: units for the y-axis (Default value = None, inferred from `unit_system`)
        :param saturation: plot the saturation dome (Default value = False).
            An ideal gas has no `T_triple`/`p_triple`, so passing `True`
            raises `AttributeError` from `PropertyPlot` -- there's nothing
            meaningful to plot.
        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to `PropertyPlot`
        :returns: the `PropertyPlot`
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

    def Ts_diagram(self, unit_system=None, **kwargs):
        """Temperature-entropy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="s", y="T", unit_system=unit_system, **kwargs)

    def pv_diagram(self, unit_system=None, **kwargs):
        """Pressure-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="v", y="p", unit_system=unit_system, **kwargs)

    def Tv_diagram(self, unit_system=None, **kwargs):
        """Temperature-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="v", y="T", unit_system=unit_system, **kwargs)

    def hs_diagram(self, unit_system=None, **kwargs):
        """Enthalpy-entropy (Mollier) diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="s", y="h", unit_system=unit_system, **kwargs)

    def ph_diagram(self, unit_system=None, **kwargs):
        """Pressure-enthalpy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="h", y="p", unit_system=unit_system, **kwargs)

    def pT_diagram(self, unit_system=None, **kwargs):
        """Pressure-temperature diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="T", y="p", unit_system=unit_system, **kwargs)


def LegacyPropertyPlot(
    x=None,
    y=None,
    x_units=None,
    y_units=None,
    plot_type=None,
    fluid=None,
    unit_system="SI_C",
    **kwargs,
):
    """Deprecated: builds a `Properties` instance and its `PropertyPlot` in one
    call, instead of `Properties(fluid, ...).property_diagram(...)`

    :param x: property symbol for the x-axis, e.g. 's' (Default value = None)
    :param y: property symbol for the y-axis, e.g. 'T' (Default value = None)
    :param x_units: units for the x-axis (Default value = None)
    :param y_units: units for the y-axis (Default value = None)
    :param plot_type: currently unused (Default value = None)
    :param fluid: PYroMat ideal-gas species name, e.g. 'N2' (Default value = None)
    :param unit_system: unit system for return values and default axis units (Default value = "SI_C")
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
        saturation=False,
        unit_system=unit_system,
        **kwargs,
    )
