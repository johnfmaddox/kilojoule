"""
    idealgas
    ~~~~~~~~
    Ideal-gas thermodynamic properties of any gas in kiloJoule's substance
    registry (:mod:`kilojoule.substances`), by name, formula, CAS number,
    InChI or InChIKey. See :class:`Properties` for the main entry point.

    The values come from NASA's 9-coefficient fits (McBride, Zehe and
    Gordon, NASA/TP-2002-211556), evaluated by kiloJoule
    (:mod:`kilojoule._backends._nasa`). The gases whose NASA fits start at 298.15 K,
    where PYroMat's start lower (ethane, propane, n-butane and 145 others),
    use PYroMat instead, so no temperature range is lost (D17, until a
    parity test drops PYroMat). Each substance has one source, fixed when
    the registry is built; ``.source`` names it.

    Where h and s are zero follows the convention
    (:mod:`kilojoule.conventions`): under ``"standard"``, the default, a
    gas CoolProp has takes CoolProp's zero (air ASHRAE's, h = s = 0 at
    0 degC and 101.325 kPa), the same as in :mod:`kilojoule.realfluid`,
    and every other gas the formation basis. Under ``"formation"``, h
    includes the enthalpy of formation and s is the absolute entropy for
    every gas, so the values of different gases can be added in an
    energy balance of a reacting mixture.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from .aliases import PropertyNames, keywords
from .common import (
    predefined_unit_types,
    predefined_unit_systems,
    input_units_from_type,
    to_preferred,
)
from .units import Quantity, SubstanceUnits
from .plotting import PropertyPlot
from ._lazy import LazyModule
from ._logging import verbose_logging
from ._setup import session_unit_system
from . import conventions, substances
from ._backends import _nasa

if TYPE_CHECKING:
    from .references import Reference
    from .substances import Substance

logger = logging.getLogger(__name__)

pm = LazyModule("pyromat")  # loads for the first gas that uses it

# universal gas constant
R_u = R_bar = Quantity(8.31446261815324, "kJ/kmol/K")
R_u_si = 8.31446261815324

# the properties that fix a state, in the units kilojoule works in:
# K, kPa, kJ/kg, kJ/(kg K), m^3/kg, kg/m^3 and their molar forms
_UNITS = {
    "T": "K",
    "p": "kPa",
    "h": "kJ/kg",
    "u": "kJ/kg",
    "s": "kJ/kg/K",
    "v": "m^3/kg",
    "d": "kg/m^3",
    "h_molar": "kJ/kmol",
    "u_molar": "kJ/kmol",
    "s_molar": "kJ/kmol/K",
    "v_molar": "m^3/kmol",
    "d_molar": "kmol/m^3",
}
_INPUT_TYPES = {
    "h_molar": "molar specific energy",
    "u_molar": "molar specific energy",
    "s_molar": "molar specific heat",
    "v_molar": "molar specific volume",
    "d_molar": "molar density",
}


def _given(kwargs):
    """The properties in `kwargs`, for an error message"""
    names = [symb for symb, value in kwargs.items() if value is not None]
    return ", ".join(names) or "none"


def _molar_entropy_type(unit_system):
    """The unit type of a molar entropy (some unit systems have only the
    molar specific heat, the same dimensions)"""
    if "molar specific entropy" in predefined_unit_systems[unit_system]:
        return "molar specific entropy"
    return "molar specific heat"


class _PyromatGas:
    """A PYroMat ideal gas with the interface of :class:`kilojoule._backends._nasa.IdealGas`:
    K, kPa, kJ/kmol and kJ/(kmol K), floats or arrays"""

    def __init__(self, key):
        self.key = key
        self._pm = pm.get(key)
        self.M = float(self._pm.mw())
        self.R = R_u_si / self.M  # kJ/(kg K)
        T_lim = self._pm.Tlim() if callable(getattr(self._pm, "Tlim", None)) else self._pm.data["Tlim"]
        self.T_min, self.T_max = float(T_lim[0]), float(T_lim[-1])
        self.y = {key: 1.0}

    def __repr__(self):
        return f"PYroMat {self.key}"

    def _check(self, T):
        T = np.asarray(T, float)
        if np.any(T < self.T_min - 1e-9) or np.any(T > self.T_max + 1e-9):
            bad = T.min() if np.any(T < self.T_min - 1e-9) else T.max()
            raise ValueError(f"PYroMat's fits for {self.key} cover {self.T_min:g} to "
                             f"{self.T_max:g} K, not {bad:g} K")
        return T

    def _call(self, method, **kwargs):
        result = np.asarray(getattr(self._pm, method)(**kwargs), float)
        if np.any(np.isnan(result)):
            raise ValueError(f"PYroMat gave no {method} for {self.key} at {kwargs}")
        return float(result.ravel()[0]) if result.size == 1 else result

    def cp_molar(self, T):
        return self._call("cp", T=self._check(T)) * self.M

    def cv_molar(self, T):
        return self._call("cv", T=self._check(T)) * self.M

    def gamma(self, T):
        return self._call("gam", T=self._check(T))

    def h_molar(self, T):
        return self._call("h", T=self._check(T)) * self.M

    def u_molar(self, T):
        return self._call("e", T=self._check(T)) * self.M

    def s_molar(self, T, p):
        return self._call("s", T=self._check(T), p=np.asarray(p, float) / 100) * self.M

    def T_from_h_molar(self, h):
        return self._call("T", h=np.asarray(h, float) / self.M)

    def T_from_u_molar(self, u):
        return self._call("T", e=np.asarray(u, float) / self.M)

    def T_from_s_molar(self, s, p):
        return self._call("T", s=np.asarray(s, float) / self.M, p=np.asarray(p, float) / 100)

    def p_from_s_molar(self, s, T):
        return self._call("p", T=self._check(T), s=np.asarray(s, float) / self.M) * 100


def _backend(substance):
    """The ideal gas behind a registry substance

    :raises ValueError: if the registry has no ideal-gas data for it
    """
    source = substance.ideal_gas
    if source == "pyromat":
        return _PyromatGas(substance.sources["pyromat"])
    if source is None and getattr(substance, "mole_fractions", None) is not None:
        missing = [sub.name for sub in substance.mole_fractions if sub.nasa("g") is None]
        raise ValueError(f"kiloJoule has no ideal-gas data for {', '.join(missing)}, a component "
                         f"of {substance.name}")
    if source is None:
        hint = ""
        if substance.name == "humid air":
            hint = "; humidair.Properties() has it"
        elif substance.sources.get("coolprop"):
            hint = f"; realfluid.Properties({substance.sources['coolprop']!r}) has it"
        raise ValueError(f"kiloJoule has no ideal-gas data for {substance}{hint}")
    return _nasa.IdealGas.of(substance)


class _Shifted:
    """An ideal gas whose h, u and s are moved by constants, for a
    convention (:mod:`kilojoule.conventions`); otherwise the gas"""

    def __init__(self, gas, dh, ds):
        self._native, self.dh, self.ds = gas, dh, ds

    def __getattr__(self, name):
        return getattr(self._native, name)

    def h_molar(self, T):
        return self._native.h_molar(T) + self.dh

    def u_molar(self, T):
        return self._native.u_molar(T) + self.dh

    def s_molar(self, T, p):
        return self._native.s_molar(T, p) + self.ds

    def T_from_h_molar(self, h):
        return self._native.T_from_h_molar(np.asarray(h, float) - self.dh)

    def T_from_u_molar(self, u):
        return self._native.T_from_u_molar(np.asarray(u, float) - self.dh)

    def T_from_s_molar(self, s, p):
        return self._native.T_from_s_molar(np.asarray(s, float) - self.ds, p)

    def p_from_s_molar(self, s, T):
        return self._native.p_from_s_molar(np.asarray(s, float) - self.ds, T)


class Properties(PropertyNames, SubstanceUnits):
    """The properties of a gas, as an ideal gas::

        air = kj.idealgas.Properties("air")
        h_1 = air.h(T=T_1)

    Each property is a method named in full (``specific_enthalpy``,
    ``heat_capacity_ratio``), with short names for it (``h``; ``gamma``
    and ``heat_ratio``) and a form per mole (``h_molar``, ``s_molar``,
    ``cp_molar``). ``k`` is the thermal conductivity, as everywhere in
    kiloJoule, which the ideal-gas model doesn't give.

    The constants of the gas are attributes: ``M`` and ``R``; ``T_min``
    and ``T_max``, the range of its data; ``T_critical`` and
    ``p_critical``; ``ho_f_molar``, ``go_f_molar`` and ``so_molar``, at
    25 °C and 1 bar; and ``HHV`` and ``LHV``.

    :param fluid: the gas: a name (``"air"``, ``"carbon dioxide"``,
        ``"propylene"``); a formula (``"CO2"``; one that several
        substances share is taken as its default, with a warning); a CAS
        number, InChI or InChIKey; or a substance from
        :func:`kilojoule.substances.get`
    :param unit_system: the unit system its values come in, by name:
        ``"SI_K"``, ``"SI_C"``, ``"kSI_K"``, ``"kSI_C"``, ``"USCS_R"`` or ``"USCS_F"`` (default: the
        notebook's, from ``kj.setup()``; kSI in K if that hasn't run)
    :param verbose: ``True`` shows debugging messages from this object's
        lookups
    :param aliases: shortcuts for this object only, such as
        ``{"k": "heat_capacity_ratio"}``
    :param convention: where enthalpy and entropy are zero:
        ``"standard"``, ``"formation"``, ``"legacy"`` or one a
        ``kilojoule.toml`` defines (default: the notebook's, or
        ``"standard"``)
    :param abbreviation: the letters after kg in its units, such as
        ``"a"`` for kJ/kg_a, for every object of the substance
        (default: as set before, or kiloJoule's own: a for air, or the
        formula)
    :raises kilojoule.substances.UnknownSubstanceError: for a name
        kiloJoule doesn't know, with the names it might be
    :raises ValueError: for a substance with no ideal-gas data
    """

    _label = "idealgas.Properties"

    def __init__(self, fluid: str | Substance, unit_system: str | None = None, verbose: bool = False,
                 aliases: dict[str, str | None] | None = None, convention: str | conventions.Convention | None = None,
                 abbreviation: str | None = None) -> None:
        self._set_aliases(aliases)
        self.verbose = verbose
        self.unit_system = session_unit_system("kSI_K") if unit_system is None else unit_system
        self.fluid = str(fluid)
        self.substance = substances.get(fluid, stacklevel=2)
        state = self.substance.condensed_phase(fluid) if isinstance(fluid, str) else None
        if state is not None:  # NASA's name of a condensed phase: H2O(L)
            raise ValueError(f"{fluid} is {state} {self.substance.name}; for the ideal gas, "
                             f"write {self.substance.nasa('g') or self.substance.name!r}")
        if abbreviation is not None:
            self.abbreviation = abbreviation
        self._convention = conventions.get(convention)
        # a mixture whose composition is a state's species rows (D64) is
        # built again whenever they change, at the next use
        self._dynamic = getattr(self.substance, "species_state", None) is not None
        self._composition = None
        if not self._dynamic:
            self._build()

    def _build(self):
        """The gas behind the substance, with the convention's offsets"""
        native = _backend(self.substance)
        dh, ds = conventions.offset(self.substance, "idealgas", self._convention)
        self._native_now = native
        self._gas_now = _Shifted(native, dh, ds) if dh or ds else native

    def _refresh(self):
        if self._dynamic:
            key = self.substance.composition_key()
            if key != self._composition:
                self._build()
                self._composition = key

    @property
    def _native(self):
        self._refresh()
        return self._native_now

    @property
    def _gas(self):
        self._refresh()
        return self._gas_now

    @property
    def convention(self) -> str:
        """The name of the convention that sets where this gas's enthalpy
        and entropy are zero"""
        return self._convention.name

    def __repr__(self):
        return f"<{self._label}: {self._description()}>"

    def _description(self):
        if self._dynamic:
            return f"{self.substance}, ideal gas, NASA Glenn 2002, from state " \
                   f"{self.substance.species_state}'s species rows"
        source = "PYroMat" if isinstance(self._native, _PyromatGas) else "NASA Glenn 2002"
        return f"{self.substance}, ideal gas, {source}"

    @property
    def references(self) -> list[Reference]:
        """The papers and databases this gas's properties come from"""
        from .references import get

        return [get("Martin2015" if isinstance(self._native, _PyromatGas) else "McBride2002")]

    def _sources_for(self, name):
        """The sources of property `name`, for ``kj.Sources()``: NASA
        Glenn's fits; a PYroMat gas is listed under its software only"""
        from .references import get

        return [] if isinstance(self._native, _PyromatGas) else [(get("McBride2002"), "")]

    def _sources_software(self, name):
        return ("PYroMat",) if isinstance(self._native, _PyromatGas) else ()

    @property
    def source(self) -> str:
        """Where this gas's properties come from, and where its enthalpy
        and entropy are zero, as text to print"""
        from .references import get

        if isinstance(self._native, _PyromatGas):
            nasa = self.substance.nasa("g")
            text = (f"{self._description()}: {get('Martin2015').short}, {self._gas.key}, "
                    f"{self._gas.T_min:g} to {self._gas.T_max:g} K (NASA's fits for {nasa} "
                    f"start at {_nasa.species(nasa).fits[0][0]:g} K)")
        else:
            species = ", ".join(self._gas.y)
            text = (f"{self._description()}: {get('McBride2002').short}, NASA's {species}, "
                    f"{self._gas.T_min:g} to {self._gas.T_max:g} K")
        zero = conventions.describe(self.substance, self._convention)
        return f"{text}\nZero of h and s: {zero} (convention {self.convention!r})"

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
            symbol = getattr(arg, "property_symbol", None)
            if symbol is not None:
                kwargs = {symbol: arg, **kwargs}
                continue
            for symbol, units in (("T", "K"), ("p", "kPa"), ("v", "m^3/kg"), ("s", "kJ/kg/K"),
                                  ("d", "kg/m^3"), (None, "kJ/kg")):
                try:
                    arg.to(units)
                except Exception:
                    continue
                if symbol is None:
                    enthalpy_check = True  # internal energy or enthalpy
                else:
                    kwargs = {symbol: arg, **kwargs}
                break
            else:
                raise ValueError(
                    f"Unable to determine property type for {arg} based on units:"
                    " pass it as a keyword argument, e.g. T=..., p=..., s=..."
                )
        if enthalpy_check:
            raise ValueError(
                """
Cannot distinguish between internal energy and enthalpy based on units.
Use the long-form `(keyword = argument)` notation, i.e.
>>> s[1] = air.s(p[1],h=h[1]) # short-form for p, long-form for h
"""
            )
        for k, v in kwargs.items():
            if not isinstance(v, Quantity) and v is not None:
                unit_type = _INPUT_TYPES.get(k) or predefined_unit_types.get(k)
                if unit_type is None:
                    continue  # not a property of the gas (left out of the state)
                kwargs[k] = Quantity(v, input_units_from_type(unit_type, self.unit_system))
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

    def _values(self, kwargs):
        """The state properties in `kwargs` as floats (or arrays) in
        kilojoule's working units, molar ones converted to specific"""
        M = self._gas.M
        values = {}
        for symb, units in _UNITS.items():
            if kwargs.get(symb) is None:
                continue
            value = np.asarray(kwargs[symb].to(units).magnitude, float)
            if symb.endswith("_molar"):
                symb = symb[:-6]
                value = value * M if symb == "d" else value / M
            values.setdefault(symb, value)
        if "d" in values:
            values.setdefault("v", 1 / values.pop("d"))
        return values

    @verbose_logging
    def _state(self, kwargs, need_p, verbose=False):
        """Temperature (K) and, if `need_p`, pressure (kPa) of the state
        `kwargs` gives: T from T, h or u, or from two of p, v (or d) and s;
        p from p, or from T with v (or d) or s

        :param kwargs: property symbols and Quantities; keys that aren't
            properties of the gas (a mass flow rate, ...) are left out
        :param need_p: whether the pressure is needed too
        :param verbose: show debug messages for this call (Default value = False)
        :returns: (T, p), p None unless `need_p`
        :raises ValueError: if the properties don't fix what's needed
        """
        self._check_inputs(kwargs)
        gas, M = self._gas, self._gas.M
        R = gas.R  # kJ/(kg K)
        x = self._values(kwargs)
        logger.debug("%s: state from %s", self.fluid, {k: v.tolist() for k, v in x.items()})
        p, v, s = x.get("p"), x.get("v"), x.get("s")
        if "T" in x:
            T = x["T"]
        elif "h" in x:
            T = gas.T_from_h_molar(x["h"] * M)
        elif "u" in x:
            T = gas.T_from_u_molar(x["u"] * M)
        elif p is not None and v is not None:
            T = p * v / R
        elif p is not None and s is not None:
            T = gas.T_from_s_molar(s * M, p)
        elif v is not None and s is not None:
            T = _nasa._solve(lambda T: gas.s_molar(T, R * T / v),
                             lambda T: gas.cv_molar(T) / T, s * M,
                             gas.T_min, gas.T_max, "an entropy of")
        else:
            raise ValueError(
                f"The temperature of an ideal gas needs T, h or u, or two of p, "
                f"v (or d) and s; got {_given(kwargs)}"
            )
        T = np.asarray(T, float)
        if not need_p:
            logger.debug("%s: T = %s K", self.fluid, T.tolist())
            return T, None
        if p is None:
            if v is not None:
                p = R * T / v
            elif s is not None:
                p = gas.p_from_s_molar(s * M, T)
            else:
                raise ValueError(
                    f"The pressure of an ideal gas needs two properties, not both of "
                    f"them from T, h and u; got {_given(kwargs)}"
                )
        logger.debug("%s: T = %s K, p = %s kPa", self.fluid, T.tolist(), np.asarray(p).tolist())
        return T, np.asarray(p, float)

    def _result(self, value, units, quantity_type):
        """`value` in `units` as a Quantity in this object's unit system"""
        value = float(value) if np.ndim(value) == 0 else np.asarray(value)
        return self._in_substance_units(
            to_preferred(Quantity(value, units), quantity_type, self.unit_system))

    def _T(self, args, kwargs, verbose=False):
        kwargs = self._update_kwargs(args, kwargs, min_length=1)
        return self._state(kwargs, need_p=False, verbose=verbose)[0]

    def _Tp(self, args, kwargs, verbose=False):
        kwargs = self._update_kwargs(args, kwargs)
        return self._state(kwargs, need_p=True, verbose=verbose)

    # -- state properties

    @verbose_logging
    def temperature(self, *args: Quantity | float, verbose: bool = False,
                    **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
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
        return self._result(self._T(args, kwargs, verbose), "K", "temperature")

    @verbose_logging
    def pressure(self, *args: Quantity | float, verbose: bool = False,
                 **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        pressure from two independent, intensive properties

        example:
        >>> air.p(v=v1, T=T1)
        >>> air.p(v=v1, h=h1)
        >>> air.p(d=d1, s=s1)

        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: two dimensional quantities of T,d,v,u,h,s
        :returns: pressure as a dimensional quantity
        """
        return self._result(self._Tp(args, kwargs, verbose)[1], "kPa", "pressure")

    def isobaric_specific_heat(self, *args: Quantity | float,
                               **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant pressure specific heat from one or two independent, intensive properties

        example:
        >>> air.cp(T=T1)
        >>> air.cp(h=h1)
        >>> air.cp(d=d1, s=s1)

        :param **kwargs: one or two dimensional quantities of T,p,d,v,u,h,s
        :returns: constant pressure specific heat as a dimensional quantity
        """
        T = self._T(args, kwargs)
        return self._result(self._gas.cp_molar(T) / self._gas.M, "kJ/kg/K", "specific heat")

    def isochoric_specific_heat(self, *args: Quantity | float,
                                **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        constant volume specific heat from one or two independent, intensive properties

        example:
        >>> air.cv(T=T1)
        >>> air.cv(h=h1)
        >>> air.cv(d=d1, s=s1)

        :param **kwargs: one or two dimensional quantities of T,p,d,v,u,h,s
        :returns: constant volume specific heat as a dimensional quantity
        """
        T = self._T(args, kwargs)
        return self._result(self._gas.cv_molar(T) / self._gas.M, "kJ/kg/K", "specific heat")

    def heat_capacity_ratio(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        ratio of specific heats, c_p/c_v, from one or two independent, intensive properties
        {also accessible as .gamma() and .heat_ratio()}

        example:
        >>> air.gamma(T=T1)
        >>> air.gamma(h=h1)
        >>> air.gamma(d=d1, s=s1)

        :param **kwargs: one or two dimensional quantities of T,p,d,v,u,h,s
        :returns: the ratio of specific heats as a dimensionless quantity
        """
        T = self._T(args, kwargs)
        return self._result(self._gas.gamma(T), "", "dimensionless")

    def density(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        density from two independent, intensive properties

        example:
        >>> air.d(T=T1, p=p1)
        >>> air.d(h=h1, s=s1)

        :param **kwargs: two dimensional quantities of T,p,d,v,u,h,s
        :returns: density as a dimensional quantity
        """
        T, p = self._Tp(args, kwargs)
        return self._result(p / (self._gas.R * T), "kg/m^3", "density")

    def specific_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific volume from two independent, intensive properties

        example:
        >>> air.v(T=T1, p=p1)
        >>> air.v(h=h1, s=s1)

        :param **kwargs: two dimensional quantities of T,p,d,v,u,h,s
        :returns: specific volume as a dimensional quantity
        """
        T, p = self._Tp(args, kwargs)
        return self._result(self._gas.R * T / p, "m^3/kg", "specific volume")

    def specific_internal_energy(self, *args: Quantity | float,
                                 **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific internal energy from one or two independent, intensive properties

        example:
        >>> air.u(T=T1)
        >>> air.u(h=h1)
        >>> air.u(d=d1, s=s1)

        :param **kwargs: one or two dimensional quantities of T,p,d,v,h,s
        :returns: specific internal energy as a dimensional quantity
        """
        T = self._T(args, kwargs)
        return self._result(self._gas.u_molar(T) / self._gas.M, "kJ/kg", "specific energy")

    @verbose_logging
    def specific_enthalpy(self, *args: Quantity | float, verbose: bool = False,
                          **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific enthalpy from one or two independent, intensive properties

        example:
        >>> air.h(T=T1)
        >>> air.h(u=u1)
        >>> air.h(d=d1, s=s1)

        :param verbose: show debug messages for this call (Default value = False)
        :param **kwargs: one or two dimensional quantities of T,p,d,v,u,s
        :returns: specific enthalpy as a dimensional quantity
        """
        T = self._T(args, kwargs, verbose)
        return self._result(self._gas.h_molar(T) / self._gas.M, "kJ/kg", "specific energy")

    def specific_entropy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific entropy from two independent, intensive properties

        example:
        >>> air.s(T=T1, p=p1)
        >>> air.s(d=d1, u=u1)
        >>> air.s(h=h1, p=p1)

        :param **kwargs: two dimensional quantities of T,p,d,v,u,h
        :returns: specific entropy as a dimensional quantity
        """
        T, p = self._Tp(args, kwargs)
        return self._result(self._gas.s_molar(T, p) / self._gas.M, "kJ/kg/K", "specific entropy")

    def specific_gibbs_energy(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """
        specific Gibbs function, g = h - T s, from two independent,
        intensive properties: ``co2.g(T=T1, p=p1)``

        :param **kwargs: two dimensional quantities of T,p,d,v,u,h,s
        :returns: specific Gibbs function as a dimensional quantity
        """
        T, p = self._Tp(args, kwargs)
        g = self._gas.h_molar(T) - T * self._gas.s_molar(T, p)
        return self._result(g / self._gas.M, "kJ/kg", "specific energy")

    # -- molar

    def molar_density(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar density from two independent, intensive properties: ``air.d_molar(T=T1, p=p1)``"""
        T, p = self._Tp(args, kwargs)
        return self._result(p / (self._gas.R * self._gas.M * T), "kmol/m^3", "molar density")

    def molar_volume(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar volume from two independent, intensive properties: ``air.v_molar(T=T1, p=p1)``"""
        T, p = self._Tp(args, kwargs)
        return self._result(self._gas.R * self._gas.M * T / p, "m^3/kmol", "molar specific volume")

    def molar_internal_energy(self, *args: Quantity | float,
                              **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar internal energy from one or two independent, intensive properties: ``air.u_molar(T=T1)``"""
        T = self._T(args, kwargs)
        return self._result(self._gas.u_molar(T), "kJ/kmol", "molar specific energy")

    def molar_enthalpy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar enthalpy, with the enthalpy of formation, from one or two
        independent, intensive properties: ``co2.h_molar(T=T1)``"""
        T = self._T(args, kwargs)
        return self._result(self._gas.h_molar(T), "kJ/kmol", "molar specific energy")

    def molar_entropy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """absolute molar entropy from two independent, intensive properties: ``co2.s_molar(T=T1, p=p1)``"""
        T, p = self._Tp(args, kwargs)
        return self._result(self._gas.s_molar(T, p), "kJ/kmol/K",
                            _molar_entropy_type(self.unit_system))

    def molar_gibbs_energy(self, *args: Quantity | float, **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar Gibbs function, h - T s, with the enthalpy of formation and
        the absolute entropy, from two independent, intensive properties:
        ``co2.g_molar(T=T1, p=p1)``"""
        T, p = self._Tp(args, kwargs)
        return self._result(self._gas.h_molar(T) - T * self._gas.s_molar(T, p), "kJ/kmol",
                            "molar specific energy")

    def molar_isobaric_heat_capacity(self, *args: Quantity | float,
                                     **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar c_p from one or two independent, intensive properties: ``air.cp_molar(T=T1)``"""
        T = self._T(args, kwargs)
        return self._result(self._gas.cp_molar(T), "kJ/kmol/K", "molar specific heat")

    def molar_isochoric_heat_capacity(self, *args: Quantity | float,
                                      **kwargs: Quantity | float | list | np.ndarray) -> Quantity:
        """molar c_v from one or two independent, intensive properties: ``air.cv_molar(T=T1)``"""
        T = self._T(args, kwargs)
        return self._result(self._gas.cv_molar(T), "kJ/kmol/K", "molar specific heat")

    # -- constants

    @property
    def specific_gas_constant(self) -> Quantity:
        """
        specific gas constant (independent of state)

        example:
        >>> air.R
        0.28705 kJ/K/kg
        """
        return self._result(self._gas.R, "kJ/kg/K", "specific heat")

    @property
    def molar_mass(self) -> Quantity:
        """molar mass (independent of state)
        {also accessible as .M, .mm and .mw}

        example:
        >>> air.mm
        28.965 kg/kmol
        """
        return self._result(self._gas.M, "kg/kmol", "molar mass")

    @property
    def minimum_temperature(self) -> Quantity:
        """The lowest temperature the data cover"""
        return self._result(self._gas.T_min, "K", "temperature")

    @property
    def maximum_temperature(self) -> Quantity:
        """The highest temperature the data cover"""
        return self._result(self._gas.T_max, "K", "temperature")

    @property
    def critical_temperature(self) -> Quantity:
        """The substance's critical-point temperature (a constant; the
        ideal-gas model has no critical point)"""
        return self._result(self.substance.T_critical.to("K").magnitude, "K", "temperature")

    @property
    def critical_pressure(self) -> Quantity:
        """The substance's critical-point pressure (a constant)"""
        return self._result(self.substance.p_critical.to("kPa").magnitude, "kPa", "pressure")

    def _components(self):
        """Each component's registry name and mole fraction"""
        if isinstance(self._native, _PyromatGas) or len(self._gas.y) == 1:
            return {self.substance.name: 1.0}
        return {substances.get(name).name: y for name, y in self._gas.y.items()}

    @property
    def mole_fractions(self) -> dict[str, float]:
        """mixture composition as mole fractions, by registry name
        (independent of state)

        example:
        >>> air.X
        {'nitrogen': 0.78084, 'oxygen': 0.209476, 'argon': 0.009365,
         'carbon dioxide': 0.000319}
        """
        return self._components()

    @property
    def mass_fractions(self) -> dict[str, float]:
        """mixture composition as mass fractions, by registry name
        (independent of state)

        example:
        >>> air.Y
        {'nitrogen': 0.7552, 'oxygen': 0.2314, 'argon': 0.0129,
         'carbon dioxide': 0.0005}
        """
        y = self._components()
        if len(y) == 1:
            return y
        masses = {name: x * _nasa.species(nasa).M
                  for (name, x), nasa in zip(y.items(), self._gas.y)}
        total = sum(masses.values())
        return {name: m / total for name, m in masses.items()}

    @property
    def ho_f_molar(self) -> Quantity:
        """The enthalpy of formation of the gas at 25 °C, in kJ/kmol"""
        return self.substance.ho_f_molar

    @property
    def go_f_molar(self) -> Quantity:
        """The Gibbs function of formation of the gas at 25 °C, in kJ/kmol"""
        return self.substance.go_f_molar

    @property
    def so_molar(self) -> Quantity:
        """The absolute entropy of the gas at 25 °C and 1 bar, in
        kJ/(kmol·K)"""
        return self.substance.so_molar

    @property
    def HHV(self) -> Quantity:
        """The higher heating value of the gas as a fuel, in kJ/kg"""
        return self.substance.HHV

    @property
    def LHV(self) -> Quantity:
        """The lower heating value of the gas as a fuel, in kJ/kg"""
        return self.substance.LHV

    # -- diagrams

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
        """A property diagram of this gas, for any two properties::

            Ts = air.property_diagram(x="s", y="T")

        ``Ts_diagram()``, ``pv_diagram()``, ``Tv_diagram()``,
        ``hs_diagram()``, ``ph_diagram()`` and ``pT_diagram()`` are the
        same call for the usual pairs.

        :param x: the property across the bottom, by name: ``"s"``
        :param y: the property up the side, by name: ``"T"``
        :param x_units: the units of `x` (default: the unit system's)
        :param y_units: the units of `y` (default: the unit system's)
        :param saturation: leave it ``False``: an ideal gas has no saturation lines, and
            ``True`` is an error
        :param unit_system: the unit system that gives the axes their
            units (default: this object's)
        :param **kwargs: passed on to
            :class:`~kilojoule.plotting.PropertyPlot`: ``log_x=``,
            ``caption=``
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

    def Ts_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Temperature-entropy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="s", y="T", unit_system=unit_system, **kwargs)

    def pv_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="v", y="p", unit_system=unit_system, **kwargs)

    def Tv_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Temperature-specific volume diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="v", y="T", unit_system=unit_system, **kwargs)

    def hs_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Enthalpy-entropy (Mollier) diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="s", y="h", unit_system=unit_system, **kwargs)

    def ph_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-enthalpy diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="h", y="p", unit_system=unit_system, **kwargs)

    def pT_diagram(self, unit_system: str | None = None, **kwargs: Any) -> PropertyPlot:
        """Pressure-temperature diagram; see :meth:`property_diagram`

        :param unit_system: unit system for default axis units (Default value = None, uses `self.unit_system`)
        :param **kwargs: passed through to :meth:`property_diagram`
        :returns: the `PropertyPlot`
        """
        unit_system = unit_system or self.unit_system
        return self.property_diagram(x="T", y="p", unit_system=unit_system, **kwargs)


def LegacyPropertyPlot(
    x: str | None = None,
    y: str | None = None,
    x_units: str | None = None,
    y_units: str | None = None,
    plot_type: str | None = None,
    fluid: str | None = None,
    unit_system: str = "SI_C",
    **kwargs: Any,
) -> PropertyPlot:
    """Deprecated: builds a `Properties` instance and its `PropertyPlot` in one
    call, instead of `Properties(fluid, ...).property_diagram(...)`

    :param x: property symbol for the x-axis, e.g. 's' (Default value = None)
    :param y: property symbol for the y-axis, e.g. 'T' (Default value = None)
    :param x_units: units for the x-axis (Default value = None)
    :param y_units: units for the y-axis (Default value = None)
    :param plot_type: currently unused (Default value = None)
    :param fluid: the gas, e.g. 'N2' (Default value = None)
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
