"""Compressible flow of a gas: ``kj.compressible``

The flow of a gas fast enough for its density to change: a :class:`Flow`
is one state of it, with its stagnation values; a :class:`NormalShock`,
an :class:`ObliqueShock`, an :class:`Expansion` fan and a :class:`Cone`
are what turns or stops a supersonic stream; a :class:`Nozzle` finds what
a converging or a converging-diverging nozzle does at any back pressure,
a shock inside it included; and :class:`Fanno` and :class:`Rayleigh` are
a duct of constant area with friction and with heating. ::

    air = kj.idealgas.Properties("Air")
    nozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, "K"), p_0=Quantity(500, "kPa"),
                                    A_throat=Quantity(10, "cm^2"), A_exit=Quantity(30, "cm^2"),
                                    p_back=Quantity(250, "kPa"))
    nozzle.regime, nozzle.m_dot, nozzle.Ma_exit, nozzle.A_shock
    nozzle.plot()

The gas is an ideal gas with constant specific heats. Give a property
object, such as ``kj.idealgas.Properties("Air")``, whose ratio of
specific heats is taken at the temperature given, or the ratio itself,
``1.4``, with ``R=`` for anything that needs the gas constant (a
velocity, a density, a flow rate).

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. A solved tool names the ones it used
(``nozzle.formulas``), in a ``%%kilojoule`` cell a line that ends in one
shows its steps, and a value given with an uncertainty is followed into
every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from .formulas import _compressible as _c
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Cone", "Expansion", "Fanno", "Flow", "NormalShock", "Nozzle", "ObliqueShock", "Rayleigh"]

_NAN = float("nan")

#: the temperature a property object's ratio of specific heats is taken at when the flow's isn't given
_ROOM = 298.15


def _is_number(value):
    return isinstance(value, (int, float)) or (hasattr(value, "units") and not hasattr(value, "heat_capacity_ratio"))


def _gas(gas, T, gamma, R):
    """The ratio of specific heats and the gas constant to work with:
    ``(gamma, R or None, the gas's name)``

    `gas` is a property object, or the ratio of specific heats itself.
    """
    name = None
    if gas is None and gamma is None:
        raise TypeError("give the gas: a property object such as kj.idealgas.Properties('Air'), or its ratio of "
                        "specific heats, 1.4")
    if gas is not None and not _is_number(gas):
        if not hasattr(gas, "heat_capacity_ratio"):
            raise TypeError(f"the gas is a property object such as kj.idealgas.Properties('Air'), or its ratio of "
                            f"specific heats; not {gas!r}")
        name = getattr(gas, "fluid", None)
        at = T if T is not None else Quantity(_ROOM, "K")
        if gamma is None:
            try:
                gamma = gas.heat_capacity_ratio(T=at)
            except Exception:
                gamma = gas.heat_capacity_ratio(T=at, p=Quantity(101.325, "kPa"))
        if R is None:
            R = getattr(gas, "specific_gas_constant", None)
            if R is None and hasattr(gas, "molar_mass"):
                R = Quantity(8.314462618, "J/mol/K")/gas.molar_mass
    elif gamma is None:
        gamma = gas
    gamma = _tools.with_units(gamma, "", "the ratio of specific heats")
    if not _tools.number(gamma, "") > 1:
        raise ValueError("the ratio of specific heats is above 1")
    if R is not None:
        R = _tools.with_units(R, "J/kg/K", "the gas constant").to("J/kg/K")
    return gamma, R, name


def _positive(value, units, what):
    found = _tools.with_units(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


def _temperature(value, what):
    """An absolute temperature, whatever units it was given in"""
    found = _tools.with_units(value, "K", what).to("K")
    if not _tools.number(found, "K") > 0:
        raise ValueError(f"{what} must be above absolute zero")
    return found


def _mach(value, what="the Mach number"):
    found = _tools.with_units(value, "", what)
    if not _tools.number(found, "") > 0:
        raise ValueError(f"{what} must be positive")
    return found


def _angle(value, what):
    return _tools.with_units(value, "rad", what)


def _q(value, units):
    """A result as a quantity; a value that doesn't apply stays nan"""
    return Quantity(float(value), units)


class _Tool:
    """What the tools share: the gas, the solved values, and the ways a
    solved tool is shown"""

    _NOUN = "flow"

    def _start(self, gas, T, gamma, R):
        self.gamma, self.R, self._name = _gas(gas, T, gamma, R)
        self.gas = gas
        self._formulas = []

    def _run(self, **given):
        """Solve with these values, each result with its uncertainty"""
        given = {name: value for name, value in given.items() if value is not None}
        self._given = given
        self._solution = _tools.propagated(self._solve, given, what=f"the {self._NOUN}")

    def _solve(self, given):
        raise NotImplementedError

    def _value(self, name, why=None):
        found = self._solution[name]
        if isinstance(found.magnitude, float) and math.isnan(found.magnitude):
            raise AttributeError(why or self._MISSING.get(name, f"{name} isn't known for this {self._NOUN}"))
        return found

    _MISSING: dict = {}

    def _has(self, name) -> bool:
        found = self._solution.get(name)
        return found is not None and not (isinstance(found.magnitude, float) and math.isnan(found.magnitude))

    def _note(self, *names):
        self._formulas = _tools.used(*dict.fromkeys(names))

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        raise NotImplementedError

    def table(self) -> str:
        """The solution, as text to print, here a normal shock's::

            air = kj.idealgas.Properties("Air")
            shock = kj.compressible.NormalShock(air, Ma=2.0, T=Quantity(300, "K"), p=Quantity(100, "kPa"))
            print(shock.table())      # "NormalShock(Air, Ma=2)", then "Mach number ahead = 2", "p_2/p_1 = 4.4999", ...

        :returns: a line that names the tool, then a line for each result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def _gas_text(self):
        return self._name or f"gamma = {_tools.number(self.gamma, ''):.4g}"

    def _base(self):
        """The names every tool's steps start from"""
        given = {"gamma": self.gamma}
        if self.R is not None:
            given["R"] = self.R
        return given


_NEEDS_R = ("give the gas constant, R=, or a property object for the gas: a velocity, a density and a flow rate "
            "need it")
_NEEDS_STATE = "give the temperature and the pressure of the flow, T= and p=, for values and not only ratios"


def _static(given, g, R):
    """The numbers of the static state given, T (K) and p (Pa), nan for
    one that isn't; and R (J/kg/K) or nan"""
    T = _tools.number(given["T"], "K") if "T" in given else _NAN
    p = _tools.number(given["p"], "Pa") if "p" in given else _NAN
    return T, p, (_tools.number(given["R"], "J/kg/K") if "R" in given else _NAN)


# --------------------------------------------------------------------- flow


class Flow(_Tool):
    """One state of a gas flow, with its stagnation values: what the gas
    would reach if brought to rest without losses::

        jet = kj.compressible.Flow(air, Ma=2.0, T=Quantity(220, "K"), p=Quantity(30, "kPa"))
        jet.T_0, jet.p_0, jet.V, jet.A_ratio

    Give the Mach number, or what fixes it: a velocity with a
    temperature, a static and a stagnation pressure, or a static and a
    stagnation temperature. With a temperature and a pressure, static or
    stagnation, the others follow.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number
    :param V: in place of the Mach number, the velocity
    :param T: the static temperature
    :param p: the static pressure
    :param T_0: the stagnation temperature
    :param p_0: the stagnation pressure
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "flow"
    _MISSING = dict.fromkeys(("T", "T_0", "p", "p_0", "rho", "rho_0", "c", "V", "mass_flux"), _NEEDS_STATE)

    def __init__(self, gas: Any = None, *, Ma: Any = None, V: Any = None, T: Any = None, p: Any = None,
                 T_0: Any = None, p_0: Any = None, gamma: Any = None, R: Any = None) -> None:
        T = None if T is None else _temperature(T, "the temperature")
        T_0 = None if T_0 is None else _temperature(T_0, "the stagnation temperature")
        self._start(gas, T if T is not None else T_0, gamma, R)
        self._run(gamma=self.gamma, R=self.R, Ma=None if Ma is None else _mach(Ma),
                  V=None if V is None else _positive(V, "m/s", "the velocity"), T=T, T_0=T_0,
                  p=None if p is None else _positive(p, "Pa", "the pressure"),
                  p_0=None if p_0 is None else _positive(p_0, "Pa", "the stagnation pressure"))
        names = ["fluids.isentropic_flow_ratio", "fluids.area_mach_ratio", "fluids.mach_number"]
        if self._has("c"):
            names += ["fluids.speed_of_sound", "fluids.stagnation_temperature"]
        if _tools.number(self.Ma, "") > 1:
            names.append("fluids.mach_angle")
        self._note(*names)

    def _solve(self, given):
        g = _tools.number(given["gamma"], "")
        R = _tools.number(given["R"], "J/kg/K") if "R" in given else _NAN
        value = {name: _tools.number(given[name], units) if name in given else _NAN
                 for name, units in (("Ma", ""), ("V", "m/s"), ("T", "K"), ("T_0", "K"), ("p", "Pa"), ("p_0", "Pa"))}
        M, V, T, T_0, p, p_0 = (value[name] for name in ("Ma", "V", "T", "T_0", "p", "p_0"))
        if math.isnan(M):
            if not math.isnan(V) and not math.isnan(R) and not math.isnan(T):
                M = V/math.sqrt(g*R*T)
            elif not math.isnan(V) and not math.isnan(R) and not math.isnan(T_0):
                T = T_0 - V**2/(2*g*R/(g - 1))
                if T <= 0:
                    raise ValueError("the velocity is more than a gas at that stagnation temperature can reach")
                M = V/math.sqrt(g*R*T)
            elif not math.isnan(p) and not math.isnan(p_0):
                if p_0 < p:
                    raise ValueError("the stagnation pressure can't be below the static pressure")
                M = _c.mach_from_pressure_ratio(p_0/p, g)
            elif not math.isnan(T) and not math.isnan(T_0):
                if T_0 < T:
                    raise ValueError("the stagnation temperature can't be below the static temperature")
                M = math.sqrt(2/(g - 1)*(T_0/T - 1))
            elif not math.isnan(V):
                raise TypeError("a velocity gives the Mach number with a temperature, T= or T_0=, and the gas "
                                "constant: " + _NEEDS_R)
            else:
                raise TypeError("give the Mach number, Ma=, or what fixes it: V= with T=, p= with p_0=, or T= with T_0=")
        if M <= 0:
            raise ValueError("the Mach number must be positive")
        t_ratio, p_ratio = _c.temperature_ratio(M, g), _c.pressure_ratio(M, g)
        T = T if not math.isnan(T) else T_0/t_ratio
        T_0 = T*t_ratio
        p = p if not math.isnan(p) else p_0/p_ratio
        p_0 = p*p_ratio
        c = math.sqrt(g*R*T)
        rho = p/(R*T)
        return {"Ma": _q(M, ""), "T_ratio": _q(t_ratio, ""), "p_ratio": _q(p_ratio, ""),
                "rho_ratio": _q(_c.density_ratio(M, g), ""), "A_ratio": _q(_c.area_ratio(M, g), ""),
                "mach_angle": _q(math.degrees(_c.mach_angle(M)) if M >= 1 else _NAN, "deg"),
                "T": _q(T, "K"), "T_0": _q(T_0, "K"), "p": _q(p/1000, "kPa"), "p_0": _q(p_0/1000, "kPa"),
                "rho": _q(rho, "kg/m^3"), "rho_0": _q(rho*_c.density_ratio(M, g), "kg/m^3"),
                "c": _q(c, "m/s"), "V": _q(M*c, "m/s"), "mass_flux": _q(rho*M*c, "kg/m^2/s")}

    Ma = property(lambda self: self._value("Ma"), doc="The Mach number")
    T = property(lambda self: self._value("T"), doc="The static temperature")
    p = property(lambda self: self._value("p"), doc="The static pressure")
    rho = property(lambda self: self._value("rho", _NEEDS_R), doc="The density")
    T_0 = property(lambda self: self._value("T_0"), doc="The stagnation temperature")
    p_0 = property(lambda self: self._value("p_0"), doc="The stagnation pressure")
    rho_0 = property(lambda self: self._value("rho_0", _NEEDS_R), doc="The stagnation density")
    c = property(lambda self: self._value("c", _NEEDS_R), doc="The speed of sound")
    V = property(lambda self: self._value("V", _NEEDS_R), doc="The velocity")
    mass_flux = property(lambda self: self._value("mass_flux", _NEEDS_R),
                         doc="The mass flow rate for a unit of the flow's area, the density times the velocity")
    T_ratio = property(lambda self: self._value("T_ratio"), doc="The stagnation over the static temperature")
    p_ratio = property(lambda self: self._value("p_ratio"), doc="The stagnation over the static pressure")
    rho_ratio = property(lambda self: self._value("rho_ratio"), doc="The stagnation over the static density")
    A_ratio = property(lambda self: self._value("A_ratio"),
                       doc="The flow's area over the area of the throat at which it would be sonic, A/A*")
    mach_angle = property(lambda self: self._value("mach_angle", "a Mach angle is a supersonic flow's: this one is "
                                                   "subsonic"),
                          doc="The Mach angle, the half-angle of the cone that a small disturbance in a supersonic "
                              "flow spreads in")

    def at(self, *, Ma: Any = None, A_ratio: Any = None, p: Any = None, supersonic: bool | None = None) -> Flow:
        """Another state of the same flow, reached without losses: the
        same stagnation temperature and pressure, at another Mach number::

            air = kj.idealgas.Properties("Air")
            jet = kj.compressible.Flow(air, Ma=2.0, T=Quantity(220, "K"), p=Quantity(30, "kPa"))
            throat = jet.at(Ma=1.0)                       # where the same flow is sonic
            throat.T, throat.p                            # 330.3 K and 123.99 kPa
            jet.at(A_ratio=3.0).Ma                        # 2.639: supersonic, as the jet is
            jet.at(A_ratio=3.0, supersonic=False).Ma      # 0.1974, the subsonic flow through the same area
            jet.at(p=Quantity(100, "kPa")).Ma             # 1.175, where its pressure has risen to 100 kPa

        :param Ma: the Mach number there
        :param A_ratio: in place of it, the area there over the sonic
            throat's, A/A*
        :param p: in place of it, the static pressure there
        :param supersonic: with an area, which of the two Mach numbers
            that fit it (default: as this state is)
        :returns: the flow there
        """
        if sum(item is not None for item in (Ma, A_ratio, p)) != 1:
            raise TypeError("give one of the Mach number, the area ratio and the pressure there")
        more = {"gamma": self.gamma, "R": self.R}
        for name in ("T_0", "p_0"):
            if self._has(name):
                more[name] = self._solution[name]
        g = self.gamma
        if A_ratio is not None:
            fast = _tools.number(self.Ma, "") > 1 if supersonic is None else bool(supersonic)
            Ma = _tools.propagated(lambda area, ratio: _q(_c.mach_from_area(_tools.number(area, ""), _tools.number(
                ratio, ""), fast), ""), _tools.with_units(A_ratio, "", "the area ratio"), g)
        if p is not None and "p_0" not in more:
            raise TypeError("a pressure fixes the state when this flow's stagnation pressure is known")
        there = Flow(p=p, **more) if p is not None else Flow(Ma=Ma, **more)
        # the same gas, with the ratio of specific heats and the gas constant that this state has
        there.gas, there._name = self.gas, self._name
        return there

    def steps(self) -> Steps:
        """How the state is reached, as the lines of a ``%%kilojoule``
        cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            jet = kj.compressible.Flow(air, Ma=2.0, T=Quantity(220, "K"), p=Quantity(30, "kPa"))
            print(jet.steps().source)     # the lines themselves, to copy
            jet.steps()                   # at the end of a cell, each step with its formula: T_0 = 396.5 K, ...

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = self._base()
        lines = ['"**A state of a gas flow.** The Mach number is the flow\'s speed over the speed of sound in it:"']
        asked = self._given
        if "Ma" in asked:
            given["Ma"] = asked["Ma"]
        elif "V" in asked and self._has("c"):
            given.update(V=asked["V"], T=self.T)
            lines += ["c = kj.formulas.speed_of_sound(gamma=gamma, R_gas=R, T=T)", "Ma = kj.formulas.mach_number(V=V, c=c)"]
        else:
            given["Ma"] = self.Ma
            lines.append(_tools.results([("Mach number, from the two values given", self.Ma)]))
        lines += ['"Brought to rest without heat transfer, the gas turns its kinetic energy into enthalpy: its '
                  'stagnation temperature is its own plus V squared over 2 c_p, which for an ideal gas with constant '
                  'specific heats depends on the Mach number alone. Without losses its entropy stays the same too, '
                  'which gives the pressure and the density:"',
                  "#= formulas.stagnation_temperature",
                  "T_ratio = kj.formulas.isentropic_flow_ratio(Ma=Ma, gamma=gamma, property='temperature')",
                  "p_ratio = kj.formulas.isentropic_flow_ratio(Ma=Ma, gamma=gamma, property='pressure')"]
        if self._has("T"):
            if "T" in asked or "T_0" not in asked:
                given.setdefault("T", self.T)
                lines.append("T_0 = T_ratio*T")
            else:
                given["T_0"] = self.T_0
                lines.append("T = T_0/T_ratio")
        if self._has("p"):
            if "p" in asked or "p_0" not in asked:
                given["p"] = self.p
                lines.append("p_0 = p_ratio*p")
            else:
                given["p_0"] = self.p_0
                lines.append("p = p_0/p_ratio")
        if self._has("c") and "V" not in asked:
            lines += ["c = kj.formulas.speed_of_sound(gamma=gamma, R_gas=R, T=T)", "V = Ma*c"]
        lines += ['"The area the same flow would pass through, over the throat at which it would be sonic:"',
                  "A_ratio = kj.formulas.area_mach_ratio(Ma=Ma, gamma=gamma)"]
        if _tools.number(self.Ma, "") > 1:
            lines += ['"A small disturbance spreads in this supersonic flow within a cone of half-angle"',
                      "mu = kj.formulas.mach_angle(Ma=Ma)"]
        return Steps("\n".join(lines), given)

    def _rows(self):
        rows = [("Mach number", _tools.said(self.Ma)), ("T_0/T", _tools.said(self.T_ratio)),
                ("p_0/p", _tools.said(self.p_ratio)), ("A/A*", _tools.said(self.A_ratio))]
        for name, label in (("T", "temperature"), ("T_0", "stagnation temperature"), ("p", "pressure"),
                            ("p_0", "stagnation pressure"), ("V", "velocity")):
            if self._has(name):
                rows.append((label, _tools.said(self._solution[name])))
        return rows

    def __repr__(self):
        return f"Flow({self._gas_text()}, Ma={_tools.number(self.Ma, ''):.5g})"


# ------------------------------------------------------------- normal shock


def _upstream(tool, gas, Ma, T, p, gamma, R):
    """What every shock and fan starts from: the gas, and the stream
    ahead of it"""
    T = None if T is None else _temperature(T, "the temperature")
    tool._start(gas, T, gamma, R)
    Ma = _mach(Ma)
    if not _tools.number(Ma, "") > 1:
        raise ValueError(f"{tool._NEEDS_SUPERSONIC}: Ma = {_tools.number(Ma, ''):.5g}")
    return Ma, T, None if p is None else _positive(p, "Pa", "the pressure")


def _behind(M_1, M_2, ratios, T, p, R, g, stagnation):
    """The values on the two sides of a shock or a fan, as results"""
    c_1, c_2 = math.sqrt(g*R*T), math.sqrt(g*R*T*ratios["T"])
    p_01 = p*_c.pressure_ratio(M_1, g)
    return {"T_1": _q(T, "K"), "p_1": _q(p/1000, "kPa"), "T_2": _q(T*ratios["T"], "K"),
            "p_2": _q(p*ratios["p"]/1000, "kPa"), "rho_1": _q(p/(R*T), "kg/m^3"),
            "rho_2": _q(p/(R*T)*ratios["rho"], "kg/m^3"), "V_1": _q(M_1*c_1, "m/s"), "V_2": _q(M_2*c_2, "m/s"),
            "T_0": _q(T*_c.temperature_ratio(M_1, g), "K"), "p_01": _q(p_01/1000, "kPa"),
            "p_02": _q(p_01*stagnation/1000, "kPa"), "entropy_rise": _q(-R*math.log(stagnation), "J/kg/K")}


class _Sides(_Tool):
    """A shock or a fan: the stream ahead of it, 1, and behind it, 2"""

    _MISSING = dict.fromkeys(("T_1", "p_1", "T_2", "p_2", "rho_1", "rho_2", "V_1", "V_2", "T_0", "p_01", "p_02",
                              "entropy_rise"), _NEEDS_STATE)

    Ma_1 = property(lambda self: self._value("Ma_1"), doc="The Mach number ahead of it")
    Ma_2 = property(lambda self: self._value("Ma_2"), doc="The Mach number behind it")
    p_ratio = property(lambda self: self._value("p_ratio"), doc="The pressure behind over the pressure ahead")
    T_ratio = property(lambda self: self._value("T_ratio"), doc="The temperature behind over the temperature ahead")
    rho_ratio = property(lambda self: self._value("rho_ratio"), doc="The density behind over the density ahead")
    p_0_ratio = property(lambda self: self._value("p_0_ratio"),
                         doc="The stagnation pressure behind over the stagnation pressure ahead: 1 without losses")
    T_1 = property(lambda self: self._value("T_1"), doc="The temperature ahead")
    p_1 = property(lambda self: self._value("p_1"), doc="The pressure ahead")
    T_2 = property(lambda self: self._value("T_2"), doc="The temperature behind")
    p_2 = property(lambda self: self._value("p_2"), doc="The pressure behind")
    rho_1 = property(lambda self: self._value("rho_1", _NEEDS_R), doc="The density ahead")
    rho_2 = property(lambda self: self._value("rho_2", _NEEDS_R), doc="The density behind")
    V_1 = property(lambda self: self._value("V_1", _NEEDS_R), doc="The velocity ahead")
    V_2 = property(lambda self: self._value("V_2", _NEEDS_R), doc="The velocity behind")
    T_0 = property(lambda self: self._value("T_0"), doc="The stagnation temperature, the same on both sides")
    p_01 = property(lambda self: self._value("p_01"), doc="The stagnation pressure ahead")
    p_02 = property(lambda self: self._value("p_02"), doc="The stagnation pressure behind")
    entropy_rise = property(lambda self: self._value("entropy_rise", _NEEDS_R),
                            doc="The entropy the gas gains for a unit of its mass")

    def _side_rows(self):
        rows = [("Mach number ahead", _tools.said(self.Ma_1)), ("Mach number behind", _tools.said(self.Ma_2)),
                ("p_2/p_1", _tools.said(self.p_ratio)), ("T_2/T_1", _tools.said(self.T_ratio)),
                ("rho_2/rho_1", _tools.said(self.rho_ratio)), ("p_02/p_01", _tools.said(self.p_0_ratio))]
        for name, label in (("p_2", "pressure behind"), ("T_2", "temperature behind"), ("V_2", "velocity behind")):
            if self._has(name):
                rows.append((label, _tools.said(self._solution[name])))
        return rows

    def _state_lines(self, given, ratio="p_ratio", temperature="T_ratio"):
        """The lines that turn the ratios into the values behind"""
        lines = []
        if self._has("p_2"):
            given.update(p_1=self.p_1, T_1=self.T_1)
            lines += ['"With the stream\'s pressure and temperature, the values behind:"', f"p_2 = {ratio}*p_1",
                      f"T_2 = {temperature}*T_1"]
            if self._has("V_2"):
                lines += ["c_2 = kj.formulas.speed_of_sound(gamma=gamma, R_gas=R, T=T_2)", "V_2 = Ma_2*c_2"]
        return lines


class NormalShock(_Sides):
    """A normal shock: the thin jump at which a supersonic flow turns
    subsonic, at right angles to it::

        shock = kj.compressible.NormalShock(air, Ma=2.0, T=Quantity(300, "K"), p=Quantity(100, "kPa"))
        shock.Ma_2, shock.p_2, shock.T_2, shock.p_0_ratio

    Mass, momentum and energy are the same on its two sides, which fixes
    everything behind it from the Mach number ahead. Its entropy rises,
    and its stagnation pressure falls.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number ahead of the shock, above 1
    :param T: the temperature ahead, for values and not only ratios
    :param p: the pressure ahead
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "shock"
    _NEEDS_SUPERSONIC = "a shock needs a supersonic flow ahead of it"

    def __init__(self, gas: Any = None, *, Ma: Any, T: Any = None, p: Any = None, gamma: Any = None,
                 R: Any = None) -> None:
        Ma, T, p = _upstream(self, gas, Ma, T, p, gamma, R)
        self._run(gamma=self.gamma, R=self.R, Ma=Ma, T=T, p=p)
        self._note("fluids.normal_shock", "fluids.shock_mass_balance", "fluids.shock_momentum_balance",
                   "fluids.shock_energy_balance", "fluids.normal_shock_entropy", "fluids.rayleigh_pitot")

    def _solve(self, given):
        g, M = _tools.number(given["gamma"], ""), _tools.number(given["Ma"], "")
        T, p, R = _static(given, g, 0)
        ratios = {"p": _c.shock_pressure(M, g), "T": _c.shock_temperature(M, g), "rho": _c.shock_density(M, g)}
        loss, M_2 = _c.shock_stagnation_pressure(M, g), _c.shock_mach(M, g)
        return {"Ma_1": _q(M, ""), "Ma_2": _q(M_2, ""), "p_ratio": _q(ratios["p"], ""), "T_ratio": _q(ratios["T"], ""),
                "rho_ratio": _q(ratios["rho"], ""), "p_0_ratio": _q(loss, ""), "pitot_ratio": _q(_c.pitot_ratio(M, g), ""),
                **_behind(M, M_2, ratios, T, p, R, g, loss)}

    pitot_ratio = property(lambda self: self._value("pitot_ratio"),
                           doc="The stagnation pressure behind over the static pressure ahead: what a Pitot tube in "
                               "the supersonic stream reads, over the stream's pressure")

    def steps(self) -> Steps:
        """How the shock's jump is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            shock = kj.compressible.NormalShock(air, Ma=2.0, T=Quantity(300, "K"), p=Quantity(100, "kPa"))
            print(shock.steps().source)     # the lines themselves, to copy
            shock.steps()                   # at the end of a cell: the three balances, then Ma_2 = 0.5773, ...

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = {**self._base(), "Ma_1": self.Ma_1}
        lines = ['"**A normal shock.** The gas passes through it too quickly to exchange heat, and it is too thin for '
                 'friction on a wall to count. Mass, momentum and energy are therefore the same on its two sides:"',
                 "#= formulas.shock_mass_balance", "#= formulas.shock_momentum_balance",
                 "#= formulas.shock_energy_balance",
                 '"For an ideal gas with constant specific heats these three have one solution besides no change at '
                 'all, which gives everything behind the shock from the Mach number ahead:"',
                 "Ma_2 = kj.formulas.normal_shock(Ma_1=Ma_1, gamma=gamma, property='Mach number behind')",
                 "p_ratio = kj.formulas.normal_shock(Ma_1=Ma_1, gamma=gamma, property='pressure')",
                 "rho_ratio = kj.formulas.normal_shock(Ma_1=Ma_1, gamma=gamma, property='density')",
                 "T_ratio = kj.formulas.normal_shock(Ma_1=Ma_1, gamma=gamma, property='temperature')",
                 '"The stagnation temperature is the same behind it, since the energy is. The stagnation pressure is '
                 'lower, which is the shock\'s loss:"',
                 "p_0_ratio = kj.formulas.normal_shock(Ma_1=Ma_1, gamma=gamma, property='stagnation pressure')"]
        lines += self._state_lines(given)
        if self.R is not None:
            lines += ['"The entropy the gas gains follows from that loss:"',
                      "Delta_s = kj.formulas.normal_shock_entropy(p_0_ratio=p_0_ratio, R_gas=R)"]
        return Steps("\n".join(lines), given)

    def plot(self, ax: Any = None) -> Any:
        """Draw the shock in a duct, with the Mach number, the pressure
        and the temperature on each side::

            air = kj.idealgas.Properties("Air")
            shock = kj.compressible.NormalShock(air, Ma=2.0, T=Quantity(300, "K"), p=Quantity(100, "kPa"))
            shock.plot()      # Mach 2, 100 kPa and 300 K ahead of the shock; Mach 0.5773, 450 kPa and 506.2 K behind

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._compressible_plot import normal_shock

        return normal_shock(self, ax)

    def _rows(self):
        return self._side_rows()

    def __repr__(self):
        return f"NormalShock({self._gas_text()}, Ma={_tools.number(self.Ma_1, ''):.5g})"


# ------------------------------------------------------------ oblique shock


class ObliqueShock(_Sides):
    """An oblique shock: the shock a wedge or a ramp makes in a
    supersonic flow, at an angle to it, which turns the flow::

        shock = kj.compressible.ObliqueShock(air, Ma=2.0, theta=Quantity(10, "deg"))
        shock.beta, shock.Ma_2, shock.p_ratio, shock.theta_max
        shock.plot()

    Give the angle the flow is turned through, the wedge's, or the
    shock's own angle. A deflection has two shocks, and the weak one is
    the one seen unless ``strong=True``. Beyond the largest deflection,
    :attr:`theta_max`, no attached shock exists: the shock stands off
    the body, and the error says so.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number ahead of the shock, above 1
    :param theta: the angle the flow is turned through, a quantity in
        degrees or radians
    :param beta: in place of it, the angle of the shock to the flow
        ahead
    :param strong: ``True`` for the strong shock of the two that turn the
        flow by `theta`
    :param T: the temperature ahead, for values and not only ratios
    :param p: the pressure ahead
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "shock"
    _NEEDS_SUPERSONIC = "a shock needs a supersonic flow ahead of it"

    def __init__(self, gas: Any = None, *, Ma: Any, theta: Any = None, beta: Any = None, strong: bool = False,
                 T: Any = None, p: Any = None, gamma: Any = None, R: Any = None) -> None:
        if (theta is None) == (beta is None):
            raise TypeError("give the angle the flow turns through, theta=, or the shock's angle, beta=: one of them")
        Ma, T, p = _upstream(self, gas, Ma, T, p, gamma, R)
        self.strong = bool(strong)
        self._run(gamma=self.gamma, R=self.R, Ma=Ma, T=T, p=p,
                  theta=None if theta is None else _angle(theta, "the deflection"),
                  beta=None if beta is None else _angle(beta, "the shock's angle"))
        self._note("fluids.oblique_shock_angle", "fluids.oblique_shock_deflection",
                   "fluids.oblique_shock_maximum_deflection", "fluids.oblique_shock_mach_behind", "fluids.normal_shock",
                   "fluids.mach_angle")

    def _solve(self, given):
        g, M = _tools.number(given["gamma"], ""), _tools.number(given["Ma"], "")
        T, p, R = _static(given, g, 0)
        if "beta" in given:
            beta = _tools.number(given["beta"], "rad")
            if not _c.mach_angle(M) <= beta <= math.pi/2 + 1e-12:
                raise ValueError(f"a shock's angle is between the Mach angle, {math.degrees(_c.mach_angle(M)):.5g} "
                                 f"degrees at Mach {M:.5g}, and 90 degrees")
            theta = _c.deflection(M, beta, g)
        else:
            theta = _tools.number(given["theta"], "rad")
            beta = _c.shock_angle(M, theta, g, self.strong)
        normal = M*math.sin(beta)
        ratios = {"p": _c.shock_pressure(normal, g), "T": _c.shock_temperature(normal, g),
                  "rho": _c.shock_density(normal, g)}
        loss = _c.shock_stagnation_pressure(normal, g)
        M_2 = _c.oblique_mach(M, beta, theta, g)
        return {"Ma_1": _q(M, ""), "Ma_2": _q(M_2, ""), "beta": _q(math.degrees(beta), "deg"),
                "theta": _q(math.degrees(theta), "deg"), "Ma_n1": _q(normal, ""), "Ma_n2": _q(_c.shock_mach(normal, g), ""),
                "theta_max": _q(math.degrees(_c.max_deflection(M, g)), "deg"),
                "beta_at_max": _q(math.degrees(_c.strongest_turn_angle(M, g)), "deg"),
                "mach_angle": _q(math.degrees(_c.mach_angle(M)), "deg"),
                "p_ratio": _q(ratios["p"], ""), "T_ratio": _q(ratios["T"], ""), "rho_ratio": _q(ratios["rho"], ""),
                "p_0_ratio": _q(loss, ""), **_behind(M, M_2, ratios, T, p, R, g, loss)}

    beta = property(lambda self: self._value("beta"), doc="The angle of the shock to the flow ahead of it")
    theta = property(lambda self: self._value("theta"), doc="The angle the flow is turned through")
    Ma_n1 = property(lambda self: self._value("Ma_n1"),
                     doc="The Mach number of the velocity ahead that is normal to the shock, which the jump follows from")
    Ma_n2 = property(lambda self: self._value("Ma_n2"), doc="The Mach number of the velocity behind that is normal to the shock")
    theta_max = property(lambda self: self._value("theta_max"),
                         doc="The largest angle an attached shock can turn this flow through")
    beta_at_max = property(lambda self: self._value("beta_at_max"), doc="The shock's angle at the largest deflection")
    mach_angle = property(lambda self: self._value("mach_angle"),
                          doc="The Mach angle of the flow ahead: the angle of a shock too weak to turn the flow")

    def steps(self) -> Steps:
        """How the shock is reached, as the lines of a ``%%kilojoule``
        cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            shock = kj.compressible.ObliqueShock(air, Ma=2.0, theta=Quantity(10, "deg"))
            print(shock.steps().source)     # the lines themselves, to copy
            shock.steps()                   # at the end of a cell: the largest turn, 22.97 degrees, then the
                                            # shock's angle, 39.31 degrees, and the jump across it

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = {**self._base(), "Ma_1": self.Ma_1}
        lines = ['"**An oblique shock.** Only the velocity normal to the shock changes across it; the velocity along '
                 'it is the same on both sides. The flow is therefore turned, and the shock\'s angle and the angle of '
                 'the turn are tied by"', "#= formulas.oblique_shock_deflection"]
        if "theta" in self._given:
            given["theta"] = self._given["theta"]
            lines += ['"The most an attached shock can turn this flow:"',
                      "theta_max = kj.formulas.oblique_shock_maximum_deflection(Ma_1=Ma_1, gamma=gamma)",
                      f'"The turn asked for is less, so two shocks give it. The {"strong" if self.strong else "weak"} '
                      'one, from the solution of that relation for the shock\'s angle:"',
                      f"beta = kj.formulas.oblique_shock_angle(theta=theta, Ma_1=Ma_1, gamma=gamma, "
                      f"shock='{'strong' if self.strong else 'weak'}')"]
        else:
            given["beta"] = self._given["beta"]
            lines += ["theta = kj.formulas.oblique_shock_deflection(beta=beta, Ma_1=Ma_1, gamma=gamma)"]
        lines += ['"The Mach number of the velocity normal to the shock goes into the normal shock relations:"',
                  "Ma_n1 = Ma_1*sin(beta)",
                  "p_ratio = kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, property='pressure')",
                  "T_ratio = kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, property='temperature')",
                  "p_0_ratio = kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, property='stagnation pressure')",
                  "Ma_n2 = kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, property='Mach number behind')",
                  '"Behind the shock that normal velocity is at the angle beta - theta to the flow:"',
                  "Ma_2 = kj.formulas.oblique_shock_mach_behind(Ma_n2=Ma_n2, beta=beta, theta=theta)"]
        from . import _math

        given["sin"] = _math.sin
        lines += self._state_lines(given)
        return Steps("\n".join(lines), given)

    def plot(self, ax: Any = None, *, chart: bool = False) -> Any:
        """Draw the shock on its wedge, at its own angles, with the Mach
        number on each side and the pressure ratio across it. Where the
        flow ahead was given a temperature and a pressure (``T=``,
        ``p=``), those are shown on each side too::

            air = kj.idealgas.Properties("Air")
            shock = kj.compressible.ObliqueShock(air, Ma=2.0, theta=Quantity(10, "deg"))
            shock.plot()               # the 10 degree wedge, with its shock at 39.31 degrees to the flow
            shock.plot(chart=True)     # every turn a Mach 2 flow can take, up to 22.97 degrees, with this shock marked

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param chart: ``True`` for the curve of deflection against shock
            angle at this Mach number instead, with this shock marked on
            it
        :returns: the Matplotlib axes
        """
        from ._compressible_plot import oblique_chart, oblique_shock

        return oblique_chart(self, ax) if chart else oblique_shock(self, ax)

    def _rows(self):
        return [("shock angle", _tools.said(self.beta)), ("deflection", _tools.said(self.theta)),
                ("largest deflection", _tools.said(self.theta_max)), *self._side_rows()]

    def __repr__(self):
        return (f"ObliqueShock({self._gas_text()}, Ma={_tools.number(self.Ma_1, ''):.5g}, "
                f"theta={_tools.number(self.theta, 'deg'):.5g} deg)")


# ---------------------------------------------------------------- expansion


class Expansion(_Sides):
    """A Prandtl-Meyer expansion: the fan in which a supersonic flow
    turns away from itself around a corner, speeding up without loss::

        fan = kj.compressible.Expansion(air, Ma=2.0, theta=Quantity(15, "deg"))
        fan.Ma_2, fan.p_ratio, fan.mu_1, fan.mu_2
        fan.plot()

    Give the angle of the turn, the Mach number behind the fan, or the
    pressure behind it over the pressure ahead.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number ahead of the fan, 1 or more
    :param theta: the angle the flow turns through, a quantity in
        degrees or radians
    :param Ma_2: in place of it, the Mach number behind the fan
    :param p_ratio: in place of it, the pressure behind over the
        pressure ahead, below 1
    :param T: the temperature ahead, for values and not only ratios
    :param p: the pressure ahead
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "expansion"
    _NEEDS_SUPERSONIC = "an expansion fan needs a flow at Mach 1 or more ahead of it"

    def __init__(self, gas: Any = None, *, Ma: Any, theta: Any = None, Ma_2: Any = None, p_ratio: Any = None,
                 T: Any = None, p: Any = None, gamma: Any = None, R: Any = None) -> None:
        if sum(item is not None for item in (theta, Ma_2, p_ratio)) != 1:
            raise TypeError("give one of the angle of the turn, theta=, the Mach number behind, Ma_2=, and the "
                            "pressure behind over the pressure ahead, p_ratio=")
        T = None if T is None else _temperature(T, "the temperature")
        self._start(gas, T, gamma, R)
        Ma = _mach(Ma)
        if _tools.number(Ma, "") < 1:
            raise ValueError(f"{self._NEEDS_SUPERSONIC}: Ma = {_tools.number(Ma, ''):.5g}")
        self._run(gamma=self.gamma, R=self.R, Ma=Ma, T=T, p=None if p is None else _positive(p, "Pa", "the pressure"),
                  theta=None if theta is None else _angle(theta, "the turn"),
                  Ma_2=None if Ma_2 is None else _mach(Ma_2, "the Mach number behind"),
                  p_ratio=None if p_ratio is None else _tools.with_units(p_ratio, "", "the pressure ratio"))
        self._note("fluids.prandtl_meyer_angle", "fluids.isentropic_flow_ratio", "fluids.mach_angle")

    def _solve(self, given):
        g, M = _tools.number(given["gamma"], ""), _tools.number(given["Ma"], "")
        T, p, R = _static(given, g, 0)
        nu_1 = _c.prandtl_meyer(M, g)
        if "theta" in given:
            theta = _tools.number(given["theta"], "rad")
            if theta < 0:
                raise ValueError("an expansion turns the flow away from itself: the turn is positive. A turn the "
                                 "other way makes a shock: ObliqueShock")
            M_2 = _c.mach_from_prandtl_meyer(nu_1 + theta, g)
        else:
            if "Ma_2" in given:
                M_2 = _tools.number(given["Ma_2"], "")
            else:
                ratio = _tools.number(given["p_ratio"], "")
                if not 0 < ratio <= 1:
                    raise ValueError("the pressure falls through an expansion: p_ratio is between 0 and 1")
                M_2 = _c.mach_from_pressure_ratio(_c.pressure_ratio(M, g)/ratio, g)
            if M_2 < M:
                raise ValueError("the flow speeds up through an expansion: the Mach number behind is above the one ahead")
            theta = _c.prandtl_meyer(M_2, g) - nu_1
        ratios = {"p": _c.pressure_ratio(M, g)/_c.pressure_ratio(M_2, g),
                  "T": _c.temperature_ratio(M, g)/_c.temperature_ratio(M_2, g),
                  "rho": _c.density_ratio(M, g)/_c.density_ratio(M_2, g)}
        return {"Ma_1": _q(M, ""), "Ma_2": _q(M_2, ""), "theta": _q(math.degrees(theta), "deg"),
                "nu_1": _q(math.degrees(nu_1), "deg"), "nu_2": _q(math.degrees(_c.prandtl_meyer(M_2, g)), "deg"),
                "mu_1": _q(math.degrees(_c.mach_angle(M)), "deg"), "mu_2": _q(math.degrees(_c.mach_angle(M_2)), "deg"),
                "p_ratio": _q(ratios["p"], ""), "T_ratio": _q(ratios["T"], ""), "rho_ratio": _q(ratios["rho"], ""),
                "p_0_ratio": _q(1.0, ""), **_behind(M, M_2, ratios, T, p, R, g, 1.0)}

    theta = property(lambda self: self._value("theta"), doc="The angle the flow turns through")
    nu_1 = property(lambda self: self._value("nu_1"), doc="The Prandtl-Meyer angle of the Mach number ahead")
    nu_2 = property(lambda self: self._value("nu_2"), doc="The Prandtl-Meyer angle of the Mach number behind")
    mu_1 = property(lambda self: self._value("mu_1"),
                    doc="The Mach angle ahead: the angle of the fan's first wave to the flow ahead")
    mu_2 = property(lambda self: self._value("mu_2"),
                    doc="The Mach angle behind: the angle of the fan's last wave to the flow behind")

    def steps(self) -> Steps:
        """How the expansion is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            fan = kj.compressible.Expansion(air, Ma=2.0, theta=Quantity(15, "deg"))
            print(fan.steps().source)     # the lines themselves, to copy
            fan.steps()                   # at the end of a cell: the Prandtl-Meyer angle ahead, 26.38 degrees, and
                                          # behind, 41.38 degrees, then Ma_2 = 2.598 and the ratios

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = {**self._base(), "Ma_1": self.Ma_1}
        lines = ['"**An expansion fan.** A supersonic flow turns around a corner through a fan of Mach waves, each of '
                 'which turns it a little and speeds it up a little, without loss. The angle a flow has turned through '
                 'since it was sonic is its Prandtl-Meyer angle:"',
                 "nu_1 = kj.formulas.prandtl_meyer_angle(Ma=Ma_1, gamma=gamma)"]
        if "theta" in self._given:
            given["theta"] = self._given["theta"]
            lines += ['"The turn adds to it, and the Mach number behind the fan is the one with that angle:"',
                      "nu_2 = nu_1 + theta",
                      "Ma_2 = kj.formulas.prandtl_meyer_angle.evaluate('Ma', nu_pm=nu_2, gamma=gamma)"]
        else:
            given["Ma_2"] = self.Ma_2
            lines += ['"The Mach number behind the fan has a larger one, and the difference is the turn:"',
                      "nu_2 = kj.formulas.prandtl_meyer_angle(Ma=Ma_2, gamma=gamma)", "theta = nu_2 - nu_1"]
        lines += ['"The flow loses nothing, so its stagnation pressure and temperature are the same behind the fan, '
                  'and the static ones follow from the two Mach numbers:"',
                  "p_ratio = kj.formulas.isentropic_flow_ratio(Ma=Ma_1, gamma=gamma, property='pressure')"
                  "/kj.formulas.isentropic_flow_ratio(Ma=Ma_2, gamma=gamma, property='pressure')",
                  "T_ratio = kj.formulas.isentropic_flow_ratio(Ma=Ma_1, gamma=gamma, property='temperature')"
                  "/kj.formulas.isentropic_flow_ratio(Ma=Ma_2, gamma=gamma, property='temperature')",
                  '"The fan lies between the Mach wave of the flow ahead and that of the flow behind:"',
                  "mu_1 = kj.formulas.mach_angle(Ma=Ma_1)", "mu_2 = kj.formulas.mach_angle(Ma=Ma_2)"]
        lines += self._state_lines(given)
        return Steps("\n".join(lines), given)

    def plot(self, ax: Any = None) -> Any:
        """Draw the fan around its corner, at its own angles, with the
        Mach number on each side and the pressure ratio across it. Where
        the flow ahead was given a temperature and a pressure (``T=``,
        ``p=``), those are shown on each side too::

            air = kj.idealgas.Properties("Air")
            fan = kj.compressible.Expansion(air, Ma=2.0, theta=Quantity(15, "deg"))
            fan.plot()      # the 15 degree corner and its fan: Mach 2 ahead, Mach 2.598 at 0.3931 of the pressure behind

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._compressible_plot import expansion

        return expansion(self, ax)

    def _rows(self):
        return [("turn", _tools.said(self.theta)), *self._side_rows()]

    def __repr__(self):
        return (f"Expansion({self._gas_text()}, Ma={_tools.number(self.Ma_1, ''):.5g}, "
                f"theta={_tools.number(self.theta, 'deg'):.5g} deg)")


# --------------------------------------------------------------------- cone


class Cone(_Tool):
    """The shock on a cone that points into a supersonic flow, at no
    angle of attack::

        nose = kj.compressible.Cone(air, Ma=2.0, theta_c=Quantity(10, "deg"))
        nose.beta, nose.Ma_surface, nose.p_surface_ratio

    Behind a cone's shock the flow goes on turning and slowing toward
    the surface, the same along each ray from the tip, so the shock is
    weaker than a wedge's of the same angle. That flow satisfies the
    Taylor-Maccoll equation, which is integrated numerically from the
    shock to the surface with a Runge-Kutta method; the shock angle is
    the one for which the surface comes out at the cone's angle.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number of the flow, above 1
    :param theta_c: the cone's half-angle, a quantity in degrees or
        radians
    :param p: the pressure of the flow, for the pressure on the cone
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "cone"

    def __init__(self, gas: Any = None, *, Ma: Any, theta_c: Any, p: Any = None, gamma: Any = None,
                 R: Any = None) -> None:
        self._start(gas, None, gamma, R)
        Ma = _mach(Ma)
        if not _tools.number(Ma, "") > 1:
            raise ValueError(f"a cone's shock needs a supersonic flow: Ma = {_tools.number(Ma, ''):.5g}")
        self._run(gamma=self.gamma, Ma=Ma, theta_c=_angle(theta_c, "the cone's half-angle"),
                  p=None if p is None else _positive(p, "Pa", "the pressure"))
        self._note("fluids.cone_shock_angle", "fluids.cone_surface_mach", "fluids.oblique_shock_deflection",
                   "fluids.normal_shock", "fluids.isentropic_flow_ratio")
        from .references import _sources

        _sources.record_software("SciPy", "solving differential equations")

    def _solve(self, given):
        g, M = _tools.number(given["gamma"], ""), _tools.number(given["Ma"], "")
        cone = _tools.number(given["theta_c"], "rad")
        beta, M_s = _c.cone_shock(M, cone, g)
        theta = _c.deflection(M, beta, g)
        M_2 = _c.oblique_mach(M, beta, theta, g)
        normal = M*math.sin(beta)
        behind = _c.shock_pressure(normal, g)
        surface = behind*_c.pressure_ratio(M_2, g)/_c.pressure_ratio(M_s, g)
        p = _tools.number(given["p"], "Pa") if "p" in given else _NAN
        return {"beta": _q(math.degrees(beta), "deg"), "Ma_2": _q(M_2, ""), "Ma_surface": _q(M_s, ""),
                "theta_shock": _q(math.degrees(theta), "deg"), "p_shock_ratio": _q(behind, ""),
                "p_surface_ratio": _q(surface, ""), "p_0_ratio": _q(_c.shock_stagnation_pressure(normal, g), ""),
                "theta_max": _q(math.degrees(_c.cone_max_angle(M, g)[0]), "deg"),
                "C_p": _q((surface - 1)/(g/2*M**2), ""), "p_surface": _q(p*surface/1000, "kPa")}

    beta = property(lambda self: self._value("beta"), doc="The angle of the shock to the flow, its half-angle")
    Ma_2 = property(lambda self: self._value("Ma_2"), doc="The Mach number just behind the shock")
    Ma_surface = property(lambda self: self._value("Ma_surface"), doc="The Mach number on the cone's surface")
    theta_shock = property(lambda self: self._value("theta_shock"),
                           doc="The angle the shock itself turns the flow through, less than the cone's: the rest of "
                               "the turn is behind the shock")
    p_shock_ratio = property(lambda self: self._value("p_shock_ratio"),
                             doc="The pressure just behind the shock over the flow's")
    p_surface_ratio = property(lambda self: self._value("p_surface_ratio"),
                               doc="The pressure on the cone's surface over the flow's")
    p_0_ratio = property(lambda self: self._value("p_0_ratio"),
                         doc="The stagnation pressure behind the shock over that ahead")
    C_p = property(lambda self: self._value("C_p"), doc="The pressure coefficient on the cone's surface")
    theta_max = property(lambda self: self._value("theta_max"),
                         doc="The largest half-angle of a cone with an attached shock at this Mach number")
    p_surface = property(lambda self: self._value("p_surface", "give the flow's pressure, p=, for the pressure on the "
                                                  "cone"), doc="The pressure on the cone's surface")

    def steps(self) -> Steps:
        """What was solved, and how: the cone's flow has no closed form,
        so the steps say what was integrated and show what came of it::

            air = kj.idealgas.Properties("Air")
            nose = kj.compressible.Cone(air, Ma=2.0, theta_c=Quantity(10, "deg"))
            print(nose.steps().source)     # the lines themselves, to copy
            nose.steps()                   # at the end of a cell: how it was integrated, then the shock's angle,
                                           # 31.21 degrees, and the Mach number on the surface, 1.834

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from .display._steps import Steps

        given = {"gamma": self.gamma, "Ma_1": self._given["Ma"], "theta_c": self._given["theta_c"]}
        lines = ['"**A cone in a supersonic flow.** The shock is a cone too. Just behind it the flow has turned less '
                 'than the cone\'s angle, and it goes on turning and slowing down to the surface, the same along '
                 'every ray from the tip. That flow satisfies the Taylor-Maccoll equation, an ordinary differential '
                 'equation in the ray\'s angle, which has no solution in closed form."',
                 '"It was integrated with a Runge-Kutta method of order 5(4), with a relative tolerance of 1e-10, '
                 'from a trial shock angle, where the oblique shock relations give the velocity, down to the ray on '
                 'which no velocity is left across the rays: the surface. The shock angle was varied, by Brent\'s '
                 'method, until that surface was the cone:"',
                 "beta = kj.formulas.cone_shock_angle(Ma_1=Ma_1, theta_c=theta_c, gamma=gamma)",
                 "Ma_s = kj.formulas.cone_surface_mach(Ma_1=Ma_1, theta_c=theta_c, gamma=gamma)",
                 '"The shock itself turns the flow through less than the cone\'s angle:"',
                 "theta = kj.formulas.oblique_shock_deflection(beta=beta, Ma_1=Ma_1, gamma=gamma)",
                 '"The Mach number normal to it gives the pressure just behind it, and from there to the surface the '
                 'flow loses nothing:"', "Ma_n1 = Ma_1*sin(beta)",
                 "p_shock_ratio = kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, property='pressure')",
                 "Ma_2 = kj.formulas.oblique_shock_mach_behind(Ma_n2=kj.formulas.normal_shock(Ma_1=Ma_n1, gamma=gamma, "
                 "property='Mach number behind'), beta=beta, theta=theta)",
                 "p_surface_ratio = p_shock_ratio*kj.formulas.isentropic_flow_ratio(Ma=Ma_2, gamma=gamma, "
                 "property='pressure')/kj.formulas.isentropic_flow_ratio(Ma=Ma_s, gamma=gamma, property='pressure')"]
        from . import _math

        given["sin"] = _math.sin
        return Steps("\n".join(lines), given)

    def _rows(self):
        return [("shock angle", _tools.said(self.beta)), ("Mach number on the surface", _tools.said(self.Ma_surface)),
                ("surface pressure over the flow's", _tools.said(self.p_surface_ratio)),
                ("largest cone half-angle", _tools.said(self.theta_max))]

    def __repr__(self):
        return (f"Cone({self._gas_text()}, Ma={_tools.number(self._given['Ma'], ''):.5g}, "
                f"theta_c={_tools.number(self._given['theta_c'], 'deg'):.5g} deg)")


# ------------------------------------------------------------------- nozzle

#: what a nozzle does at a back pressure, from the highest to the lowest
REGIMES = ("subsonic", "shock in the nozzle", "overexpanded", "design", "underexpanded", "choked")


class Nozzle(_Tool):
    """A converging or a converging-diverging nozzle fed from a
    reservoir, at any back pressure::

        nozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, "K"), p_0=Quantity(500, "kPa"),
                                        A_throat=Quantity(10, "cm^2"), A_exit=Quantity(30, "cm^2"),
                                        p_back=Quantity(250, "kPa"))
        nozzle.regime, nozzle.m_dot, nozzle.Ma_exit, nozzle.p_exit, nozzle.A_shock
        nozzle.plot()

    The flow is without losses but for a normal shock, should one stand
    in the diverging part. As the back pressure is lowered from the
    reservoir's, a converging-diverging nozzle is in turn

    - ``"subsonic"`` throughout, a venturi;
    - choked, with a ``"shock in the nozzle"``, behind which the flow is
      subsonic again;
    - ``"overexpanded"``: supersonic to the exit, where the pressure is
      below the back pressure and oblique shocks outside raise it;
    - at its ``"design"`` condition, the exit pressure the back pressure;
    - ``"underexpanded"``: the exit pressure above the back pressure,
      with expansion fans outside.

    With no ``A_exit`` the nozzle only converges, and is ``"subsonic"``
    or ``"choked"``.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param T_0: the stagnation temperature of the gas that enters, the
        reservoir's
    :param p_0: its stagnation pressure
    :param A_throat: the area of the throat
    :param A_exit: the area of the exit of a converging-diverging nozzle
        (default: the throat's, for a nozzle that only converges)
    :param p_back: the pressure the nozzle discharges into
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "nozzle"
    _MISSING = {**dict.fromkeys(("m_dot", "V_exit", "thrust"), _NEEDS_R),
                **dict.fromkeys(("A_shock", "Ma_shock_1", "Ma_shock_2", "p_0_exit_ratio"),
                                "there is no shock in this nozzle at this back pressure")}

    def __init__(self, gas: Any = None, *, T_0: Any, p_0: Any, A_throat: Any, A_exit: Any = None, p_back: Any,
                 gamma: Any = None, R: Any = None) -> None:
        T_0 = _temperature(T_0, "the stagnation temperature")
        self._start(gas, T_0, gamma, R)
        self.converging = A_exit is None
        A_throat = _positive(A_throat, "m^2", "the throat's area")
        A_exit = A_throat if A_exit is None else _positive(A_exit, "m^2", "the exit's area")
        if _tools.number(A_exit, "m^2") < _tools.number(A_throat, "m^2"):
            raise ValueError("the exit can't be smaller than the throat, which is the smallest area of the nozzle")
        if _tools.number(A_exit, "m^2") == _tools.number(A_throat, "m^2"):
            self.converging = True
        self._run(gamma=self.gamma, R=self.R, T_0=T_0, p_0=_positive(p_0, "Pa", "the stagnation pressure"),
                  A_t=A_throat, A_e=A_exit, p_b=_positive(p_back, "Pa", "the back pressure"))
        names = ["fluids.isentropic_flow_ratio", "fluids.critical_pressure_ratio", "fluids.area_mach_ratio",
                 "fluids.nozzle_mass_flow", "fluids.choked_mass_flow", "fluids.nozzle_thrust"]
        if not self.converging:
            names += ["fluids.nozzle_mach_subsonic", "fluids.nozzle_mach_supersonic", "fluids.normal_shock",
                      "fluids.nozzle_exit_mach_behind_shock"]
        self._note(*names)

    def _solve(self, given):
        g = _tools.number(given["gamma"], "")
        R = _tools.number(given["R"], "J/kg/K") if "R" in given else _NAN
        T_0, p_0 = _tools.number(given["T_0"], "K"), _tools.number(given["p_0"], "Pa")
        A_t, A_e, p_b = (_tools.number(given[name], units) for name, units in (("A_t", "m^2"), ("A_e", "m^2"),
                                                                              ("p_b", "Pa")))
        if not p_b < p_0:
            raise ValueError("the back pressure isn't below the reservoir's: nothing flows")
        ratio = p_b/p_0
        area = A_e/A_t
        shock = dict.fromkeys(("A_s", "M_1", "M_2", "loss"), _NAN)
        turn = _NAN
        critical = 1/_c.pressure_ratio(1.0, g)
        if area == 1:
            first = second = third = critical
            if ratio >= critical:
                regime, M_e, p_e, M_t, choked = 0, _c.mach_from_pressure_ratio(1/ratio, g), p_b, _NAN, False
                M_t = M_e
            else:
                regime, M_e, p_e, M_t, choked = 5, 1.0, critical*p_0, 1.0, True
            stagnation = p_0
        else:
            subsonic, supersonic = _c.mach_from_area(area, g, False), _c.mach_from_area(area, g, True)
            first, third = 1/_c.pressure_ratio(subsonic, g), 1/_c.pressure_ratio(supersonic, g)
            second = third*_c.shock_pressure(supersonic, g)
            stagnation, choked, M_t = p_0, True, 1.0
            if ratio > first:
                regime, choked = 0, False
                M_e, p_e = _c.mach_from_pressure_ratio(1/ratio, g), p_b
                M_t = _c.mach_from_area(_c.area_ratio(M_e, g)/area, g, False)
            elif ratio >= second:
                regime = 1
                # the exit's Mach number from the back pressure: p_b A_e/(p_0 A_t) is p/p_0 times A/A* there
                constant = (2/(g + 1))**((g + 1)/(2*(g - 1)))
                group = (constant/(ratio*area))**2
                M_e = math.sqrt((-1 + math.sqrt(1 + 2*(g - 1)*group))/(g - 1))
                p_e = p_b
                stagnation = p_b*_c.pressure_ratio(M_e, g)
                loss = min(stagnation/p_0, 1.0)
                M_1 = _c.mach_from_shock_loss(loss, g)
                shock = {"A_s": A_t*_c.area_ratio(M_1, g), "M_1": M_1, "M_2": _c.shock_mach(M_1, g), "loss": loss}
            else:
                M_e, p_e = supersonic, third*p_0
                if abs(ratio - third) <= 1e-9*third:
                    regime, turn = 3, 0.0
                elif ratio > third:
                    regime = 2
                    # the oblique shock at the lip that raises the jet's pressure to the back pressure
                    beta = math.asin(min(1.0, math.sqrt(((g + 1)/(2*g)*(p_b/p_e - 1) + 1))/M_e))
                    turn = -math.degrees(_c.deflection(M_e, beta, g))
                else:
                    regime = 4
                    jet = _c.mach_from_pressure_ratio(1/ratio, g)
                    turn = math.degrees(_c.prandtl_meyer(jet, g) - _c.prandtl_meyer(M_e, g))
        T_e = T_0/_c.temperature_ratio(M_e, g)
        V_e = M_e*math.sqrt(g*R*T_e)
        flow = A_e*stagnation/math.sqrt(R*T_0)*_c.mass_flow_function(M_e, g)
        return {"regime": _q(regime, ""), "choked": _q(1.0 if choked else 0.0, ""), "Ma_exit": _q(M_e, ""),
                "Ma_throat": _q(M_t, ""), "p_exit": _q(p_e/1000, "kPa"), "T_exit": _q(T_e, "K"),
                "V_exit": _q(V_e, "m/s"), "m_dot": _q(flow, "kg/s"), "thrust": _q(flow*V_e + (p_e - p_b)*A_e, "N"),
                "p_first": _q(first*p_0/1000, "kPa"), "p_second": _q(second*p_0/1000, "kPa"),
                "p_design": _q(third*p_0/1000, "kPa"), "p_critical": _q(critical*p_0/1000, "kPa"),
                "A_shock": _q(shock["A_s"]*1e4, "cm^2"), "Ma_shock_1": _q(shock["M_1"], ""),
                "Ma_shock_2": _q(shock["M_2"], ""), "p_0_exit_ratio": _q(stagnation/p_0, ""),
                "jet_turn": _q(turn, "deg")}

    @property
    def regime(self) -> str:
        """What the nozzle does at this back pressure: one of
        :data:`REGIMES`"""
        return REGIMES[int(round(float(self._solution["regime"].magnitude)))]

    @property
    def choked(self) -> bool:
        """Whether the throat is sonic, and the flow rate as large as the
        reservoir can give"""
        return bool(float(self._solution["choked"].magnitude) > 0.5)

    Ma_exit = property(lambda self: self._value("Ma_exit"), doc="The Mach number at the exit")
    Ma_throat = property(lambda self: self._value("Ma_throat"), doc="The Mach number at the throat")
    p_exit = property(lambda self: self._value("p_exit"), doc="The pressure at the exit, inside the nozzle")
    T_exit = property(lambda self: self._value("T_exit"), doc="The temperature at the exit")
    V_exit = property(lambda self: self._value("V_exit"), doc="The velocity at the exit")
    m_dot = property(lambda self: self._value("m_dot"), doc="The mass flow rate")
    thrust = property(lambda self: self._value("thrust"),
                      doc="The thrust: the momentum the flow leaves with, and the exit's pressure above the back "
                          "pressure on the exit's area")
    p_first = property(lambda self: self._value("p_first"),
                       doc="The back pressure below which the throat is sonic: the highest that chokes the nozzle")
    p_second = property(lambda self: self._value("p_second"),
                        doc="The back pressure at which the shock stands at the exit: below it the flow is "
                            "supersonic all the way")
    p_design = property(lambda self: self._value("p_design"),
                        doc="The back pressure the nozzle is designed for, at which the supersonic flow leaves at the "
                            "back pressure")
    p_critical = property(lambda self: self._value("p_critical"), doc="The pressure at a sonic throat")
    A_shock = property(lambda self: self._value("A_shock"), doc="The nozzle's area where the shock stands")
    Ma_shock_1 = property(lambda self: self._value("Ma_shock_1"), doc="The Mach number just ahead of the shock")
    Ma_shock_2 = property(lambda self: self._value("Ma_shock_2"), doc="The Mach number just behind the shock")
    p_0_exit_ratio = property(lambda self: self._value("p_0_exit_ratio"),
                              doc="The stagnation pressure at the exit over the reservoir's: below 1 behind a shock")
    jet_turn = property(lambda self: self._value("jet_turn", "the jet leaves straight where the nozzle isn't "
                                                 "supersonic at its exit"),
                        doc="The angle the edge of the jet turns through as it leaves: outward, positive, through "
                            "the expansion fan of an underexpanded nozzle, and inward through the oblique shock of an "
                            "overexpanded one")

    def steps(self) -> Steps:
        """How the nozzle's flow is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            nozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, "K"), p_0=Quantity(500, "kPa"),
                                            A_throat=Quantity(10, "cm^2"), A_exit=Quantity(30, "cm^2"),
                                            p_back=Quantity(250, "kPa"))
            print(nozzle.steps().source)     # the lines themselves, to copy
            nozzle.steps()                   # at the end of a cell: the back pressures between the regimes, 486.6,
                                             # 188 and 23.65 kPa, then the shock, the exit and the flow rate

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._compressible_steps import nozzle_steps

        return nozzle_steps(self)

    def plot(self, ax: Any = None, *, x: Any = None, A: Any = None) -> Any:
        """Draw the nozzle with the Mach number and the pressure along
        it, the shock where one stands, and dashed the two flows without
        a shock that the nozzle's shape allows

        The results don't depend on the nozzle's shape between its
        throat and its exit, only where along it each area is. Without a
        shape, a smooth one is drawn. A smooth nozzle, then one of a
        shape that is given::

            air = kj.idealgas.Properties("Air")
            nozzle = kj.compressible.Nozzle(air, T_0=Quantity(300, "K"), p_0=Quantity(500, "kPa"),
                                            A_throat=Quantity(10, "cm^2"), A_exit=Quantity(30, "cm^2"),
                                            p_back=Quantity(250, "kPa"))
            nozzle.plot()                                   # the shock stands where the area is 23.4 cm^2
            x = Quantity([0, 5, 10, 20, 30], "cm")          # the nozzle's own shape: positions along it,
            A = Quantity([25, 14, 10, 20, 30], "cm^2")      # and the area at each
            nozzle.plot(x=x, A=A)                           # the shock is then 23.4 cm along the nozzle

        :param ax: three Matplotlib axes, one above another, to draw on
            (default: a new figure)
        :param x: the positions along the nozzle at which its area is
            given
        :param A: the area at each
        :returns: the three Matplotlib axes: the nozzle, the Mach number
            and the pressure
        """
        from ._compressible_plot import nozzle

        return nozzle(self, ax, x, A)

    def _rows(self):
        rows = [("regime", self.regime), ("exit Mach number", _tools.said(self.Ma_exit)),
                ("exit pressure", _tools.said(self.p_exit))]
        if self._has("m_dot"):
            rows.append(("mass flow rate", _tools.said(self.m_dot)))
        if self._has("A_shock"):
            rows += [("area at the shock", _tools.said(self.A_shock)),
                     ("Mach number ahead of the shock", _tools.said(self.Ma_shock_1))]
        return rows

    def __repr__(self):
        return f"Nozzle({self._gas_text()}, {self.regime})"


# ------------------------------------------------------------- Fanno, Rayleigh


class _Duct(_Tool):
    """A duct of constant area: the flow at its inlet, 1, and its
    outlet, 2"""

    _MISSING = {**dict.fromkeys(("T_1", "p_1", "T_2", "p_2", "p_01", "p_02", "T_01", "T_02"), _NEEDS_STATE),
                **dict.fromkeys(("V_1", "V_2", "entropy_rise", "q", "q_max"), _NEEDS_R),
                **dict.fromkeys(("x_shock", "Ma_shock_1", "Ma_shock_2"), "no shock stands in this duct")}

    Ma_1 = property(lambda self: self._value("Ma_1"), doc="The Mach number at the inlet")
    Ma_2 = property(lambda self: self._value("Ma_2"), doc="The Mach number at the outlet")
    p_ratio = property(lambda self: self._value("p_ratio"), doc="The outlet's pressure over the inlet's")
    T_ratio = property(lambda self: self._value("T_ratio"), doc="The outlet's temperature over the inlet's")
    V_ratio = property(lambda self: self._value("V_ratio"), doc="The outlet's velocity over the inlet's")
    p_0_ratio = property(lambda self: self._value("p_0_ratio"),
                         doc="The outlet's stagnation pressure over the inlet's")
    T_1 = property(lambda self: self._value("T_1"), doc="The temperature at the inlet")
    p_1 = property(lambda self: self._value("p_1"), doc="The pressure at the inlet")
    T_2 = property(lambda self: self._value("T_2"), doc="The temperature at the outlet")
    p_2 = property(lambda self: self._value("p_2"), doc="The pressure at the outlet")
    V_1 = property(lambda self: self._value("V_1"), doc="The velocity at the inlet")
    V_2 = property(lambda self: self._value("V_2"), doc="The velocity at the outlet")
    p_01 = property(lambda self: self._value("p_01"), doc="The stagnation pressure at the inlet")
    p_02 = property(lambda self: self._value("p_02"), doc="The stagnation pressure at the outlet")
    T_01 = property(lambda self: self._value("T_01"), doc="The stagnation temperature at the inlet")
    T_02 = property(lambda self: self._value("T_02"), doc="The stagnation temperature at the outlet")
    entropy_rise = property(lambda self: self._value("entropy_rise"),
                            doc="The entropy the gas gains from the inlet to the outlet, for a unit of its mass")

    @property
    def choked(self) -> bool:
        """Whether the flow leaves at Mach 1: the duct passes no more"""
        return abs(_tools.number(self.Ma_2, "") - 1) < 1e-9

    def _states(self, M_1, M_2, ratios, T, p, R, g, stagnation, heated=1.0):
        """The two ends' values, from the ratios across the duct"""
        T_01 = T*_c.temperature_ratio(M_1, g)
        p_01 = p*_c.pressure_ratio(M_1, g)
        return {"T_1": _q(T, "K"), "p_1": _q(p/1000, "kPa"), "T_2": _q(T*ratios["T"], "K"),
                "p_2": _q(p*ratios["p"]/1000, "kPa"), "V_1": _q(M_1*math.sqrt(g*R*T), "m/s"),
                "V_2": _q(M_2*math.sqrt(g*R*T*ratios["T"]), "m/s"), "T_01": _q(T_01, "K"),
                "T_02": _q(T_01*heated, "K"), "p_01": _q(p_01/1000, "kPa"), "p_02": _q(p_01*stagnation/1000, "kPa")}

    def _duct_rows(self):
        rows = [("Mach number in", _tools.said(self.Ma_1)), ("Mach number out", _tools.said(self.Ma_2)),
                ("p_2/p_1", _tools.said(self.p_ratio)), ("T_2/T_1", _tools.said(self.T_ratio)),
                ("p_02/p_01", _tools.said(self.p_0_ratio))]
        for name, label in (("p_2", "pressure out"), ("T_2", "temperature out")):
            if self._has(name):
                rows.append((label, _tools.said(self._solution[name])))
        return rows


class Fanno(_Duct):
    """Fanno flow: a gas in a duct of constant area with friction and no
    heat transfer::

        pipe = kj.compressible.Fanno(air, Ma=0.3, T=Quantity(300, "K"), p=Quantity(200, "kPa"),
                                     f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"))
        pipe.Ma_2, pipe.p_2, pipe.T_2, pipe.L_star
        pipe.plot()

    Friction drives the flow toward Mach 1 from either side, and at
    Mach 1 the duct is choked. A subsonic flow can't enter a duct longer
    than its :attr:`L_star`: ``choked=True`` in place of the inlet's Mach
    number finds the fastest flow the duct passes. A supersonic flow in
    a duct too long for it gets a normal shock, placed so that the
    subsonic flow behind it just reaches Mach 1 at the outlet.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number at the inlet
    :param f: the Darcy friction factor, averaged along the duct
    :param L: the duct's length
    :param D: its hydraulic diameter
    :param T: the temperature at the inlet, for values and not only
        ratios
    :param p: the pressure at the inlet
    :param choked: ``True``, with no `Ma`, for the subsonic inlet Mach
        number at which the duct chokes at its outlet
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "duct"

    def __init__(self, gas: Any = None, *, Ma: Any = None, f: Any, L: Any, D: Any, T: Any = None, p: Any = None,
                 choked: bool = False, gamma: Any = None, R: Any = None) -> None:
        if (Ma is None) != bool(choked):
            raise TypeError("give the inlet's Mach number, Ma=, or choked=True to find the one the duct chokes at")
        T = None if T is None else _temperature(T, "the temperature")
        self._start(gas, T, gamma, R)
        self._run(gamma=self.gamma, R=self.R, Ma=None if Ma is None else _mach(Ma), T=T,
                  p=None if p is None else _positive(p, "Pa", "the pressure"),
                  f=_positive(f, "", "the friction factor"), L=_positive(L, "m", "the length"),
                  D=_positive(D, "m", "the diameter"))
        self._note("fluids.fanno_length", "fluids.fanno_flow_ratio", "fluids.moody_friction_factor",
                   *(("fluids.normal_shock",) if self._has("x_shock") else ()))

    def _solve(self, given):
        g = _tools.number(given["gamma"], "")
        T, p, R = _static(given, g, 0)
        f, L, D = (_tools.number(given[name], units) for name, units in (("f", ""), ("L", "m"), ("D", "m")))
        length = f*L/D
        shock = {"x": _NAN, "M_1": _NAN, "M_2": _NAN}
        if "Ma" not in given:
            M_1 = _c.mach_from_fanno_length(length, g, False)
        else:
            M_1 = _tools.number(given["Ma"], "")
        ahead = _c.fanno_length(M_1, g)
        start = _c.fanno_ratios(M_1, g)
        loss = 1.0
        if length <= ahead*(1 + 1e-12):
            M_2 = _c.mach_from_fanno_length(max(ahead - length, 0.0), g, M_1 > 1)
            end = _c.fanno_ratios(M_2, g)
        elif M_1 > 1:
            def off(x):
                before = _c.mach_from_fanno_length(max(ahead - f*x/D, 0.0), g, True)
                return _c.fanno_length(_c.shock_mach(before, g), g) - f*(L - x)/D

            if off(0.0) < 0:
                raise ValueError(
                    f"this duct is too long for a Mach {M_1:.5g} flow even with a shock at its inlet: the shock "
                    "moves upstream, into what feeds the duct, and the inlet's flow changes")
            from kilojoule._lazy import scipy

            x = scipy.optimize.brentq(off, 0.0, min(L, ahead*D/f), xtol=1e-12*L, rtol=1e-13)
            before = _c.mach_from_fanno_length(max(ahead - f*x/D, 0.0), g, True)
            after = _c.shock_mach(before, g)
            shock = {"x": x, "M_1": before, "M_2": after}
            # the ratios to the shock, across it, and from it to the sonic outlet
            to, behind, M_2 = _c.fanno_ratios(before, g), _c.fanno_ratios(after, g), 1.0
            jump = {"p": _c.shock_pressure(before, g), "T": _c.shock_temperature(before, g),
                    "rho": _c.shock_density(before, g), "p_0": _c.shock_stagnation_pressure(before, g)}
            jump["V"] = 1/jump["rho"]
            end = {name: start[name]*(to[name]/start[name])*jump[name]/behind[name] for name in ("p", "T", "rho", "V", "p_0")}
        else:
            most = _c.mach_from_fanno_length(length, g, False)
            raise ValueError(
                f"this duct is longer than the {ahead*D/f:.5g} m in which friction brings a Mach {M_1:.5g} flow to "
                f"Mach 1, so that flow can't enter it. The fastest it passes enters at Mach {most:.5g}: "
                "Fanno(..., choked=True) solves for it")
        ratios = {name: end[name]/start[name] for name in ("p", "T", "rho", "V", "p_0")}
        loss = ratios["p_0"]
        return {"Ma_1": _q(M_1, ""), "Ma_2": _q(M_2, ""), "p_ratio": _q(ratios["p"], ""), "T_ratio": _q(ratios["T"], ""),
                "V_ratio": _q(ratios["V"], ""), "p_0_ratio": _q(loss, ""), "fL_D": _q(length, ""),
                "fL_star_D": _q(ahead, ""), "L_star": _q(ahead*D/f, "m"), "x_shock": _q(shock["x"], "m"),
                "Ma_shock_1": _q(shock["M_1"], ""), "Ma_shock_2": _q(shock["M_2"], ""),
                "entropy_rise": _q(-R*math.log(loss), "J/kg/K"),
                **self._states(M_1, M_2, ratios, T, p, R, g, loss)}

    L_star = property(lambda self: self._value("L_star"),
                      doc="The length of this duct in which friction would bring the inlet's flow to Mach 1")
    fL_D = property(lambda self: self._value("fL_D"), doc="The duct's friction length, f L/D")
    x_shock = property(lambda self: self._value("x_shock"), doc="How far from the inlet the shock stands")
    Ma_shock_1 = property(lambda self: self._value("Ma_shock_1"), doc="The Mach number just ahead of the shock")
    Ma_shock_2 = property(lambda self: self._value("Ma_shock_2"), doc="The Mach number just behind the shock")

    def steps(self) -> Steps:
        """How the outlet's flow is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            pipe = kj.compressible.Fanno(air, Ma=0.3, T=Quantity(300, "K"), p=Quantity(200, "kPa"),
                                         f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"))
            print(pipe.steps().source)     # the lines themselves, to copy
            pipe.steps()                   # at the end of a cell: the duct's friction length, 4, of the 5.3 that
                                           # would choke the flow, then Ma_2 = 0.4744 and the ratios

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._compressible_steps import fanno_steps

        return fanno_steps(self)

    def plot(self, ax: Any = None) -> Any:
        """Plot the Fanno line, every state the flow can have in this
        duct, on temperature-entropy axes, with the inlet and the outlet
        marked on it and the shock's jump where one stands::

            air = kj.idealgas.Properties("Air")
            pipe = kj.compressible.Fanno(air, Ma=0.3, T=Quantity(300, "K"), p=Quantity(200, "kPa"),
                                         f=0.02, L=Quantity(10, "m"), D=Quantity(5, "cm"))
            pipe.plot()      # the inlet, 1, at 300 K and the outlet, 2, at 292.25 K, both on the subsonic branch

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._compressible_plot import duct_line

        return duct_line(self, ax, "Fanno")

    def _rows(self):
        rows = [*self._duct_rows(), ("length to choke the inlet's flow", _tools.said(self.L_star))]
        if self._has("x_shock"):
            rows.append(("shock at", _tools.said(self.x_shock)))
        return rows

    def __repr__(self):
        return (f"Fanno({self._gas_text()}, Ma {_tools.number(self.Ma_1, ''):.4g} to "
                f"{_tools.number(self.Ma_2, ''):.4g})")


class Rayleigh(_Duct):
    """Rayleigh flow: a gas heated or cooled in a duct of constant area
    without friction::

        burner = kj.compressible.Rayleigh(air, Ma=0.2, T=Quantity(500, "K"), p=Quantity(400, "kPa"),
                                          q=Quantity(600, "kJ/kg"))
        burner.Ma_2, burner.T_2, burner.p_2, burner.p_0_ratio, burner.q_max
        burner.plot()

    Heating raises the stagnation temperature and drives the flow toward
    Mach 1 from either side; at Mach 1 the duct is choked, and no more
    heat can be added without changing the flow that enters
    (:attr:`q_max`). Cooling does the opposite.

    :param gas: a property object for the gas, or its ratio of specific
        heats
    :param Ma: the Mach number at the inlet
    :param q: the heat added for a unit of the gas's mass; negative for
        cooling
    :param T_0_out: in place of it, the stagnation temperature at the
        outlet
    :param choked: in place of it, ``True`` for the most heat the flow
        can take, which brings it to Mach 1
    :param T: the temperature at the inlet
    :param p: the pressure at the inlet
    :param gamma: the ratio of specific heats, in place of the property
        object's
    :param R: the gas constant, for a gas given by its ratio of specific
        heats
    """

    _NOUN = "duct"

    def __init__(self, gas: Any = None, *, Ma: Any, q: Any = None, T_0_out: Any = None, choked: bool = False,
                 T: Any = None, p: Any = None, gamma: Any = None, R: Any = None) -> None:
        if sum((q is not None, T_0_out is not None, bool(choked))) != 1:
            raise TypeError("give one of the heat added, q=, the outlet's stagnation temperature, T_0_out=, and "
                            "choked=True for the most heat the flow can take")
        T = None if T is None else _temperature(T, "the temperature")
        self._start(gas, T, gamma, R)
        if T is None and not choked:
            raise TypeError("the heat added is counted from the inlet's temperature: give T=")
        if q is not None and self.R is None:
            raise TypeError("a heat for a unit of mass needs the gas's specific heat: " + _NEEDS_R)
        self._run(gamma=self.gamma, R=self.R, Ma=_mach(Ma), T=T,
                  p=None if p is None else _positive(p, "Pa", "the pressure"),
                  q=None if q is None else _tools.with_units(q, "J/kg", "the heat added"),
                  T_0_out=None if T_0_out is None else _temperature(T_0_out, "the outlet's stagnation temperature"))
        self._note("fluids.rayleigh_stagnation_temperature", "fluids.rayleigh_flow_ratio",
                   "fluids.isentropic_flow_ratio", "fluids.stagnation_temperature")

    def _solve(self, given):
        g, M_1 = _tools.number(given["gamma"], ""), _tools.number(given["Ma"], "")
        T, p, R = _static(given, g, 0)
        c_p = g*R/(g - 1)
        start = _c.rayleigh_ratios(M_1, g)
        T_01 = T*_c.temperature_ratio(M_1, g)
        sonic = T_01/start["T_0"]                          # the stagnation temperature at which the flow is sonic
        if "q" in given:
            T_02 = T_01 + _tools.number(given["q"], "J/kg")/c_p
        elif "T_0_out" in given:
            T_02 = _tools.number(given["T_0_out"], "K")
        else:
            T_02 = sonic
        heated = T_02/T_01 if not math.isnan(T_01) else 1/start["T_0"]
        target = heated*start["T_0"]
        if target > 1 + 1e-12:
            raise ValueError(
                f"that is more heat than a Mach {M_1:.5g} flow can take: it reaches Mach 1, and chokes, when its "
                f"stagnation temperature is {sonic:.5g} K, after {c_p*(sonic - T_01)/1000:.5g} kJ/kg. With more, the "
                "flow that enters must change. Rayleigh(..., choked=True) gives the flow at that limit")
        if target <= 0:
            raise ValueError("the outlet's stagnation temperature must be above absolute zero")
        M_2 = _c.mach_from_rayleigh(min(target, 1.0), g, M_1 > 1)
        end = _c.rayleigh_ratios(M_2, g)
        ratios = {name: end[name]/start[name] for name in ("p", "T", "rho", "V", "p_0")}
        # the entropy of an ideal gas: c_p ln(T_2/T_1) - R ln(p_2/p_1)
        return {"Ma_1": _q(M_1, ""), "Ma_2": _q(M_2, ""), "p_ratio": _q(ratios["p"], ""), "T_ratio": _q(ratios["T"], ""),
                "V_ratio": _q(ratios["V"], ""), "p_0_ratio": _q(ratios["p_0"], ""), "T_0_ratio": _q(heated, ""),
                "q": _q(c_p*(T_02 - T_01)/1000, "kJ/kg"), "q_max": _q(c_p*(sonic - T_01)/1000, "kJ/kg"),
                "T_0_star": _q(sonic, "K"),
                "entropy_rise": _q(c_p*math.log(ratios["T"]) - R*math.log(ratios["p"]), "J/kg/K"),
                **self._states(M_1, M_2, ratios, T, p, R, g, ratios["p_0"], heated)}

    T_0_ratio = property(lambda self: self._value("T_0_ratio"),
                         doc="The outlet's stagnation temperature over the inlet's")
    q = property(lambda self: self._value("q"), doc="The heat added for a unit of the gas's mass")
    q_max = property(lambda self: self._value("q_max"),
                     doc="The most heat the inlet's flow can take, which brings it to Mach 1")
    T_0_star = property(lambda self: self._value("T_0_star", _NEEDS_STATE),
                        doc="The stagnation temperature at which the flow is sonic")

    def steps(self) -> Steps:
        """How the outlet's flow is reached, as the lines of a
        ``%%kilojoule`` cell that find it by hand::

            air = kj.idealgas.Properties("Air")
            burner = kj.compressible.Rayleigh(air, Ma=0.2, T=Quantity(500, "K"), p=Quantity(400, "kPa"),
                                              q=Quantity(600, "kJ/kg"))
            print(burner.steps().source)     # the lines themselves, to copy
            burner.steps()                   # at the end of a cell: the outlet's stagnation temperature, 1087 K,
                                             # from the heat added, then Ma_2 = 0.3147 and the ratios

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._compressible_steps import rayleigh_steps

        return rayleigh_steps(self)

    def plot(self, ax: Any = None) -> Any:
        """Plot the Rayleigh line, every state the flow can have in this
        duct, on temperature-entropy axes, with the inlet and the outlet
        marked on it::

            air = kj.idealgas.Properties("Air")
            burner = kj.compressible.Rayleigh(air, Ma=0.2, T=Quantity(500, "K"), p=Quantity(400, "kPa"),
                                              q=Quantity(600, "kJ/kg"))
            burner.plot()      # the inlet, 1, at 500 K and the outlet, 2, at 1066 K, both on the subsonic branch

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._compressible_plot import duct_line

        return duct_line(self, ax, "Rayleigh")

    def _rows(self):
        rows = self._duct_rows()
        if self._has("q"):
            rows += [("heat added", _tools.said(self.q)), ("most heat it can take", _tools.said(self.q_max))]
        return rows

    def __repr__(self):
        return (f"Rayleigh({self._gas_text()}, Ma {_tools.number(self.Ma_1, ''):.4g} to "
                f"{_tools.number(self.Ma_2, ''):.4g})")
