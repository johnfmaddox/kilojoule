"""Steady-flow devices, from the efficiencies you give them: ``kj.devices``

A :class:`Compressor`, a :class:`Pump`, a :class:`Fan` and a :class:`Valve`
take what is known of the fluid as it enters and of the device (its outlet
pressure, its efficiency), and find the outlet state, the work and the
power. ::

    r134a = kj.realfluid.Properties("R134a")
    compressor = kj.devices.Compressor(r134a)
    compressor.inlet(p=Quantity(200, "kPa"), x=1)
    compressor.solve(p_out=Quantity(1, "MPa"), efficiency=0.8, m_dot=Quantity(0.05, "kg/s"))
    compressor.T_out, compressor.h_out, compressor.w_in, compressor.power

The fluid is a property object (``kj.realfluid.Properties("R134a")``,
``kj.idealgas.Properties("Air")``), and the inlet any two of its properties
that fix its state. A pump or a fan can be given a density in place of a
fluid, for its power alone.

They go with the heat exchangers of :mod:`kilojoule.exchangers` in a cycle:
a compressor's outlet pressure and enthalpy are a condenser stream's ``p``
and ``h_in``, and a valve's are an evaporator's. With the states table, a
device takes a state's values and gives the next state's:
``kj.states.fix(2, r134a, pressure=compressor.p_out,
specific_enthalpy=compressor.h_out)``.

There are no maps of a particular machine here: the efficiency is yours to
give, from the maker's data or the problem's statement. Every relation
used is a formula of :mod:`kilojoule.formulas` too, with its source. A
solved device names the ones it used (``compressor.formulas``), and in a
``%%kilojoule`` cell a line that ends in a solved device shows its steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Compressor", "Fan", "Pump", "Valve"]

#: the properties an inlet can be given by, with the units a plain number of each stands for
INLET_UNITS = {"T": "K", "p": "Pa", "h": "J/kg", "s": "J/kg/K", "x": "", "v": "m^3/kg", "rho": "kg/m^3", "u": "J/kg"}

#: standard gravity, for a pump's head
_G = Quantity(9.80665, "m/s^2")


def _used(*names):
    """The library's formulas by these names, each noted as used so that
    ``kj.Sources()`` lists its sources, as when a notebook evaluates it"""
    from . import formulas
    from .references import _sources

    found = []
    for name in names:
        formula = formulas.get(name)
        _sources.record_formula(formula)
        found.append(formula)
    return found


def _quantity(value, units, what):
    """`value` as a quantity; a plain number is taken to be in `units`"""
    if hasattr(value, "units"):
        try:
            value.to(units or "dimensionless")
        except Exception as error:
            raise ValueError(f"{what} must be in {units or 'no units'} or units that convert ({error})") from None
        return value
    return Quantity(float(value), units) if units else float(value)


def _number(value, what):
    """A ratio or an efficiency as a float"""
    if hasattr(value, "to"):
        try:
            return float(value.to("dimensionless").magnitude)
        except Exception:
            raise ValueError(f"{what} is a number without units") from None
    return float(value)


def _positive(value, units, what):
    found = _quantity(value, units, what)
    if not found.to(units).magnitude > 0:
        raise ValueError(f"{what} must be positive")
    return found


def _celsius(*temperatures):
    """Whether any of these temperatures was given in °C: then results are shown in °C"""
    return any(hasattr(one, "units") and one.units == Quantity(1.0, "degC").units for one in temperatures)


def _said(value, units=None):
    """A quantity as text, in `units` if given"""
    if not hasattr(value, "units"):
        return f"{float(value):.4g}"
    return f"{(value.to(units) if units else value):.5g~P}"


def _results(rows):
    """A Markdown table of results, as a line of the steps"""
    body = "\n".join(f"| {name} | {value} |" for name, value in rows)
    return f'"""\n| Result | |\n| --- | --- |\n{body}\n"""'


class _Device:
    """What the devices share: a fluid, its state at the inlet, and the
    ways a solved device is shown"""

    _NOUN = "device"
    _INLET_NEEDED = "say what the fluid is as it enters first: inlet(T=..., p=...), or two other properties"

    def __init__(self, fluid: Any) -> None:
        self.fluid = fluid
        self._known = None
        self._in = None
        self._solution = None

    def _set_inlet(self, known):
        if self.fluid is None:
            raise TypeError(f"an inlet state is for a {self._NOUN} with a fluid: its properties are looked up from it")
        wrong = [name for name in known if name not in INLET_UNITS]
        if wrong:
            raise TypeError(f"the inlet is given by two of {', '.join(INLET_UNITS)}; not {', '.join(wrong)}")
        if len(known) != 2:
            raise TypeError("give two properties of the fluid as it enters, such as T and p, or p and x: "
                            f"{len(known)} {'was' if len(known) == 1 else 'were'} given")
        known = {name: _quantity(value, INLET_UNITS[name], f"the inlet's {name}") for name, value in known.items()}
        found = {}
        for name in ("p", "T", "h", "s"):
            if name in known:
                found[name] = known[name]
                continue
            try:
                found[name] = getattr(self.fluid, name)(**known)
            except Exception as error:
                raise ValueError(f"the inlet's {name} can't be found from {' and '.join(known)}: {error}") from error
        self._known, self._in, self._solution = known, found, None
        return self

    def _inlet_state(self):
        if self._in is None:
            raise TypeError(self._INLET_NEEDED)
        return self._in

    def _look_up(self, name, **given):
        """A property at the outlet, with what failed said plainly"""
        try:
            return getattr(self.fluid, name)(**given)
        except Exception as error:
            said = ", ".join(f"{key} = {_said(value)}" for key, value in given.items())
            raise ValueError(f"the fluid's {name} can't be found at {said}: {error}") from error

    def _inlet_lines(self, *names):
        """The lines that look up the inlet's properties `names`, and the
        values they start from"""
        given = {f"{name}_i": value for name, value in self._known.items()}
        given["fluid"] = self.fluid
        arguments = ", ".join(f"{name}={name}_i" for name in self._known)
        lines = [f"{name}_i = fluid.{name}({arguments})" for name in names if name not in self._known]
        return lines, given

    def _solved(self):
        if self._solution is None:
            raise RuntimeError(f"solve the {self._NOUN} first: solve(...)")
        return self._solution

    def _result(self, name, missing):
        found = self._solved().get(name)
        if found is None:
            raise AttributeError(missing)
        return found

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source"""
        self._solved()
        return list(self._formulas)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _temperature(self, value):
        """A temperature as it is shown: in °C when one was given in °C"""
        return value.to("degC") if self._solved()["celsius"] else value

    def _rows(self):
        raise NotImplementedError

    def table(self) -> str:
        """The solution, as text to print"""
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        if self._solution is None:
            return None
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        return f"{type(self).__name__}({getattr(self.fluid, 'fluid', None) or getattr(self.fluid, 'name', None) or ''})"

    # ------------------------------------------------------------ the inlet

    @property
    def p_in(self) -> Quantity:
        """The pressure at the inlet"""
        return self._inlet_state()["p"]

    @property
    def T_in(self) -> Quantity:
        """The temperature at the inlet"""
        return self._inlet_state()["T"]

    @property
    def h_in(self) -> Quantity:
        """The specific enthalpy at the inlet"""
        return self._inlet_state()["h"]

    @property
    def s_in(self) -> Quantity:
        """The specific entropy at the inlet"""
        return self._inlet_state()["s"]

    # ----------------------------------------------------------- the outlet

    @property
    def p_out(self) -> Quantity:
        """The pressure at the outlet"""
        return self._result("p_out", f"the {self._NOUN} was solved without a fluid: it has a pressure rise, no outlet state")

    @property
    def h_out(self) -> Quantity:
        """The specific enthalpy at the outlet"""
        return self._result("h_out", f"the {self._NOUN} was solved without a fluid: it has no outlet state")

    @property
    def T_out(self) -> Quantity:
        """The temperature at the outlet"""
        return self._temperature(self._result("T_out", f"the {self._NOUN} was solved without a fluid: it has no outlet state"))

    @property
    def s_out(self) -> Quantity:
        """The specific entropy at the outlet"""
        return self._result("s_out", f"the {self._NOUN} was solved without a fluid: it has no outlet state")

    @property
    def entropy_generated(self) -> Quantity:
        """The entropy generated for a unit mass of the fluid: its entropy
        at the outlet less at the inlet, the device being adiabatic"""
        return self.s_out - self.s_in


def _outlet_pressure(p_in, p_out, ratio, what):
    """The outlet pressure from itself or from the pressure ratio"""
    if (p_out is None) == (ratio is None):
        raise TypeError(f"give {what}, one of them")
    if p_out is not None:
        return _positive(p_out, "Pa", "the outlet pressure"), None
    ratio = _number(ratio, "the pressure ratio")
    if not ratio > 0:
        raise ValueError("the pressure ratio must be positive")
    return p_in*ratio, ratio


# --------------------------------------------------------------- compressor

class Compressor(_Device):
    """An adiabatic compressor, from its isentropic efficiency::

        compressor = kj.devices.Compressor(r134a)
        compressor.inlet(p=Quantity(200, "kPa"), x=1)
        compressor.solve(p_out=Quantity(1, "MPa"), efficiency=0.8, m_dot=Quantity(0.05, "kg/s"))
        compressor.T_out, compressor.h_out, compressor.w_in, compressor.power

    An isentropic compression to the outlet pressure sets the least work;
    the efficiency is that work over the work the compressor takes. Given
    the outlet's temperature or enthalpy in place of the efficiency, it
    finds the efficiency.

    :param fluid: a property object, such as
        ``kj.realfluid.Properties("R134a")`` or ``kj.idealgas.Properties("Air")``
    """

    _NOUN = "compressor"

    def inlet(self, **known: Quantity | float) -> Compressor:
        """Say what the fluid is as it enters: two of its properties

        :param known: two of ``T``, ``p``, ``h``, ``s``, ``x``, ``v``,
            ``rho`` and ``u`` that fix the state, such as ``T=`` and
            ``p=``, or ``p=`` and ``x=1`` for saturated vapor
        :returns: the compressor
        """
        return self._set_inlet(known)

    def solve(self, *, p_out: Quantity | float | None = None, pressure_ratio: float | None = None,
              efficiency: float | None = None, T_out: Quantity | float | None = None,
              h_out: Quantity | float | None = None, m_dot: Quantity | float | None = None) -> Compressor:
        """Find the outlet state, the work and the power

        Give `p_out` or `pressure_ratio`, and one of `efficiency`, `T_out`
        and `h_out`.

        :param p_out: the pressure at the outlet
        :param pressure_ratio: in place of that, the outlet pressure over
            the inlet's
        :param efficiency: its isentropic efficiency, above 0 and at most 1
        :param T_out: in place of the efficiency, the temperature at the
            outlet, to find the efficiency
        :param h_out: in place of the efficiency, the enthalpy at the outlet
        :param m_dot: the mass flow rate, for the power
        :returns: the compressor
        """
        start = self._inlet_state()
        p_2, ratio = _outlet_pressure(start["p"], p_out, pressure_ratio, "the outlet pressure p_out or the pressure_ratio")
        if not p_2.to("Pa").magnitude > start["p"].to("Pa").magnitude:
            raise ValueError(f"a compressor raises the pressure: the outlet's {_said(p_2, 'kPa')} is no more than the "
                             f"inlet's {_said(start['p'], 'kPa')}")
        if sum(value is not None for value in (efficiency, T_out, h_out)) != 1:
            raise TypeError("give one of efficiency, T_out and h_out")
        h_1 = start["h"]
        h_s = self._look_up("h", p=p_2, s=start["s"])
        given_T = None
        if efficiency is not None:
            efficiency = _number(efficiency, "the efficiency")
            if not 0 < efficiency <= 1:
                raise ValueError("the efficiency must be above 0 and at most 1")
            h_2 = h_1 + (h_s - h_1)/efficiency
        else:
            if T_out is not None:
                given_T = _quantity(T_out, "K", "the outlet temperature")
                h_2 = self._look_up("h", T=given_T, p=p_2)
            else:
                h_2 = _quantity(h_out, "J/kg", "the outlet enthalpy")
            efficiency = float(((h_s - h_1)/(h_2 - h_1)).to("dimensionless").magnitude)
            if not 0 < efficiency <= 1 + 1e-9:
                raise ValueError(
                    f"that outlet would take an isentropic efficiency of {efficiency:.3f}: an adiabatic compressor's "
                    f"outlet has an enthalpy of {_said(h_s, 'kJ/kg')} at the least, an isentropic compression's")
        flow = None if m_dot is None else _positive(m_dot, "kg/s", "the mass flow rate")
        self._solution = dict(
            p_out=p_2, ratio=ratio, h_out=h_2, h_s=h_s, efficiency=efficiency, m_dot=flow, given_T=given_T,
            T_out=given_T if given_T is not None else self._look_up("T", h=h_2, p=p_2),
            T_s=self._look_up("T", p=p_2, s=start["s"]), s_out=self._look_up("s", h=h_2, p=p_2),
            celsius=_celsius(start["T"], given_T), rated=T_out is not None or h_out is not None)
        self._formulas = _used("thermo.compressor_isentropic_efficiency", "thermo.steady_flow_energy")
        return self

    @property
    def efficiency(self) -> float:
        """Its isentropic efficiency"""
        return self._solved()["efficiency"]

    @property
    def pressure_ratio(self) -> float:
        """The outlet pressure over the inlet's"""
        return float((self.p_out/self.p_in).to("dimensionless").magnitude)

    @property
    def h_out_s(self) -> Quantity:
        """The enthalpy an isentropic compression to the outlet pressure
        would end at"""
        return self._solved()["h_s"]

    @property
    def T_out_s(self) -> Quantity:
        """The temperature an isentropic compression to the outlet pressure
        would end at"""
        return self._temperature(self._solved()["T_s"])

    @property
    def w_in(self) -> Quantity:
        """The work it takes for a unit mass of the fluid: the enthalpy at
        the outlet less at the inlet"""
        return self.h_out - self.h_in

    @property
    def w_in_s(self) -> Quantity:
        """The work an isentropic compressor would take for a unit mass"""
        return self.h_out_s - self.h_in

    @property
    def power(self) -> Quantity:
        """The power it takes, when it was solved with a mass flow rate"""
        flow = self._result("m_dot", "the power needs the mass flow rate: solve(..., m_dot=...)")
        return (flow*self.w_in).to("kW")

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same outlet state,
        work and power by hand, shown as a ``%%kilojoule`` cell shows
        calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved
        compressor shows them, with the stages that line shows.

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        lines, given = self._inlet_lines("p", "h", "s")
        if solution["ratio"] is not None:
            given["r_p"] = solution["ratio"]
            lines.append("p_e = r_p*p_i")
        else:
            given["p_e"] = solution["p_out"]
        lines += ['"An isentropic compression to the outlet pressure would end with the inlet\'s entropy:"',
                  "h_e_s = fluid.h(p=p_e, s=s_i)"]
        shown = ".to('degC')" if solution["celsius"] else ""
        if solution["rated"]:
            if solution["given_T"] is not None:
                given["T_e"] = solution["given_T"]
                lines.append("h_e = fluid.h(T=T_e, p=p_e)")
            else:
                given["h_e"] = solution["h_out"]
            lines += ['"The efficiency is the isentropic work over the work the compressor takes:"',
                      "eta_c = kj.formulas.compressor_isentropic_efficiency(h_e_s=h_e_s, h_i=h_i, h_e=h_e)"]
            if solution["given_T"] is None:
                lines.append(f"T_e = fluid.T(h=h_e, p=p_e){shown}")
        else:
            given["eta_c"] = solution["efficiency"]
            lines += ['"The efficiency is the isentropic work over the work the compressor takes, which gives the '
                      'outlet\'s enthalpy:"',
                      "#= formulas.compressor_isentropic_efficiency",
                      "h_e = h_i + (h_e_s - h_i)/eta_c",
                      f"T_e = fluid.T(h=h_e, p=p_e){shown}"]
        lines += ['"With no heat transfer and no change of kinetic or potential energy, the work it takes is the rise '
                  'in enthalpy:"',
                  "w_in = h_e - h_i"]
        if solution["m_dot"] is not None:
            given["m_dot"] = solution["m_dot"]
            lines.append("Wdot_in = (m_dot*w_in).to('kW')")
        return Steps("\n".join(lines), given)

    def _rows(self):
        solution = self._solved()
        rows = [("inlet", f"{_said(self.p_in, 'kPa')}, {_said(self._temperature(self.T_in))}, h = {_said(self.h_in, 'kJ/kg')}"),
                ("outlet", f"{_said(self.p_out, 'kPa')}, {_said(self.T_out)}, h = {_said(self.h_out, 'kJ/kg')}"),
                ("isentropic outlet", f"{_said(self.T_out_s)}, h = {_said(self.h_out_s, 'kJ/kg')}"),
                ("efficiency", f"{solution['efficiency']:.4f}"), ("w_in", _said(self.w_in, "kJ/kg"))]
        if solution["m_dot"] is not None:
            rows.append(("power", _said(self.power)))
        return rows


# --------------------------------------------------------------------- pump

class Pump(_Device):
    """A pump for a liquid, from its efficiency::

        pump = kj.devices.Pump(water)
        pump.inlet(p=Quantity(10, "kPa"), x=0)
        pump.solve(p_out=Quantity(8, "MPa"), efficiency=0.85, m_dot=Quantity(20, "kg/s"))
        pump.h_out, pump.w_in, pump.power

    The liquid is taken as incompressible: the isentropic work is its
    specific volume times the pressure rise. With a density in place of a
    fluid it finds the work, the head and the power, without an outlet
    state::

        pump = kj.devices.Pump(rho=Quantity(998, "kg/m^3"))
        pump.solve(pressure_rise=Quantity(150, "kPa"), efficiency=0.7, V_dot=Quantity(12, "L/s"))
        pump.power, pump.head

    :param fluid: a property object, such as ``kj.realfluid.Properties("Water")``
    :param rho: in place of a fluid, the liquid's density
    """

    _NOUN = "pump"
    _INLET_NEEDED = ("say what the liquid is as it enters first: inlet(p=..., x=0), or two other properties; or make the "
                     "pump with a density, Pump(rho=...)")

    def __init__(self, fluid: Any = None, *, rho: Quantity | float | None = None) -> None:
        if (fluid is None) == (rho is None):
            raise TypeError("give the pump a fluid or a density rho, one of them")
        super().__init__(fluid)
        self._rho = None if rho is None else _positive(rho, "kg/m^3", "the density")

    def inlet(self, **known: Quantity | float) -> Pump:
        """Say what the liquid is as it enters: two of its properties

        :param known: two of ``T``, ``p``, ``h``, ``s``, ``x``, ``v``,
            ``rho`` and ``u`` that fix the state, such as ``p=`` and
            ``x=0`` for saturated liquid, or ``T=`` and ``p=``
        :returns: the pump
        """
        return self._set_inlet(known)

    def solve(self, *, efficiency: float, p_out: Quantity | float | None = None,
              pressure_rise: Quantity | float | None = None, m_dot: Quantity | float | None = None,
              V_dot: Quantity | float | None = None) -> Pump:
        """Find the work, the head and the power, and with a fluid the
        outlet state

        Give `p_out` or `pressure_rise`; a pump made with a density takes
        `pressure_rise`.

        :param efficiency: its efficiency, above 0 and at most 1: the
            isentropic work over the work it takes
        :param p_out: the pressure at the outlet
        :param pressure_rise: in place of that, the outlet pressure less
            the inlet's
        :param m_dot: the mass flow rate, for the power
        :param V_dot: in place of that, the volume flow rate at the inlet
        :returns: the pump
        """
        if (p_out is None) == (pressure_rise is None):
            raise TypeError("give the outlet pressure p_out or the pressure_rise, one of them")
        efficiency = _number(efficiency, "the efficiency")
        if not 0 < efficiency <= 1:
            raise ValueError("the efficiency must be above 0 and at most 1")
        if m_dot is not None and V_dot is not None:
            raise TypeError("give m_dot or V_dot, not both")
        start = None
        if self.fluid is not None:
            start = self._inlet_state()
            v = self._known["v"] if "v" in self._known else self._look_up("v", **self._known)
            rise = (_positive(pressure_rise, "Pa", "the pressure rise") if pressure_rise is not None
                    else _positive(p_out, "Pa", "the outlet pressure") - start["p"])
        else:
            if p_out is not None:
                raise TypeError("a pump made with a density has no inlet pressure: give pressure_rise")
            v = 1/self._rho
            rise = _positive(pressure_rise, "Pa", "the pressure rise")
        if not rise.to("Pa").magnitude > 0:
            raise ValueError(f"a pump raises the pressure: the outlet's {_said(p_out, 'kPa')} is no more than the "
                             f"inlet's {_said(start['p'], 'kPa')}")
        work = (v*rise/efficiency).to("kJ/kg")
        flow = None
        if m_dot is not None:
            flow = _positive(m_dot, "kg/s", "the mass flow rate")
        elif V_dot is not None:
            flow = (_positive(V_dot, "m^3/s", "the volume flow rate")/v).to("kg/s")
        solution = dict(v=v, rise=rise, efficiency=efficiency, work=work, m_dot=flow, V_dot=V_dot, by_rise=p_out is None,
                        celsius=False)
        if start is not None:
            p_2 = start["p"] + rise
            h_2 = start["h"] + work
            solution.update(p_out=p_2, h_out=h_2, T_out=self._look_up("T", h=h_2, p=p_2),
                            s_out=self._look_up("s", h=h_2, p=p_2), celsius=_celsius(start["T"]))
        self._solution = solution
        self._formulas = _used("thermo.pump_isentropic_efficiency", "thermo.steady_flow_energy", "fluids.pump_power")
        return self

    @property
    def efficiency(self) -> float:
        """Its efficiency"""
        return self._solved()["efficiency"]

    @property
    def pressure_rise(self) -> Quantity:
        """The pressure at the outlet less at the inlet"""
        return self._solved()["rise"].to("kPa")

    @property
    def head(self) -> Quantity:
        """The head it adds: the pressure rise as a height of the liquid"""
        solution = self._solved()
        return (solution["rise"]*solution["v"]/_G).to("m")

    @property
    def w_in(self) -> Quantity:
        """The work it takes for a unit mass of the liquid"""
        return self._solved()["work"]

    @property
    def w_in_s(self) -> Quantity:
        """The work an isentropic pump would take for a unit mass: the
        specific volume times the pressure rise"""
        solution = self._solved()
        return (solution["v"]*solution["rise"]).to("kJ/kg")

    @property
    def power(self) -> Quantity:
        """The power it takes, when it was solved with a flow rate"""
        flow = self._result("m_dot", "the power needs a flow rate: solve(..., m_dot=...), or V_dot=...")
        return (flow*self.w_in).to("kW")

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same work, head,
        power and outlet state by hand, shown as a ``%%kilojoule`` cell
        shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved pump
        shows them, with the stages that line shows.

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        given = {"eta_p": solution["efficiency"], "g": _G}
        if self.fluid is not None:
            lines, given_inlet = self._inlet_lines("p", "v", "h")
            given.update(given_inlet)
            if solution["by_rise"]:
                given["Delta_p"] = solution["rise"]
                lines.append("p_e = p_i + Delta_p")
            else:
                given["p_e"] = solution["p_out"]
                lines.append("Delta_p = p_e - p_i")
        else:
            lines = ["v_i = (1/rho).to('m^3/kg')"]
            given.update(rho=self._rho, Delta_p=solution["rise"])
        lines += ['"A liquid hardly changes volume, so the isentropic work is its specific volume times the pressure '
                  'rise. The efficiency is that work over the work the pump takes:"',
                  "#= formulas.pump_isentropic_efficiency",
                  "w_in = (v_i*Delta_p/eta_p).to('kJ/kg')",
                  "H = (v_i*Delta_p/g).to('m')"]
        if self.fluid is not None:
            lines += ['"With no heat transfer, the work it takes is the rise in enthalpy:"', "h_e = h_i + w_in",
                      f"T_e = fluid.T(h=h_e, p=p_e){'.to(' + repr('degC') + ')' if solution['celsius'] else ''}"]
        if solution["V_dot"] is not None:
            given["Vdot"] = _quantity(solution["V_dot"], "m^3/s", "the volume flow rate")
            lines += ['"The power, from the head:"',
                      "Wdot_in = kj.formulas.pump_power(rho=1/v_i, Vdot=Vdot, h_pump=H, eta=eta_p).to('kW')"]
        elif solution["m_dot"] is not None:
            given["m_dot"] = solution["m_dot"]
            lines.append("Wdot_in = (m_dot*w_in).to('kW')")
        return Steps("\n".join(lines), given)

    def _rows(self):
        solution = self._solved()
        rows = []
        if self.fluid is not None:
            rows += [("inlet", f"{_said(self.p_in, 'kPa')}, {_said(self._temperature(self.T_in))}, h = {_said(self.h_in, 'kJ/kg')}"),
                     ("outlet", f"{_said(self.p_out, 'kPa')}, {_said(self.T_out)}, h = {_said(self.h_out, 'kJ/kg')}")]
        rows += [("pressure rise", _said(self.pressure_rise)), ("head", _said(self.head)),
                 ("efficiency", f"{solution['efficiency']:.4f}"), ("w_in", _said(self.w_in))]
        if solution["m_dot"] is not None:
            rows.append(("power", _said(self.power)))
        return rows

    def __repr__(self):
        if self.fluid is None:
            return f"Pump(rho={_said(self._rho)})"
        return super().__repr__()


# ---------------------------------------------------------------------- fan

class Fan(_Device):
    """A fan, from its efficiency: the air is taken as incompressible
    through its small pressure rise::

        fan = kj.devices.Fan(rho=Quantity(1.2, "kg/m^3"), c_p=Quantity(1.006, "kJ/kg/K"))
        fan.solve(pressure_rise=Quantity(500, "Pa"), efficiency=0.6, V_dot=Quantity(2, "m^3/s"))
        fan.power, fan.air_power, fan.temperature_rise

    The pressure rise and the efficiency go together: the total pressure
    rise with the total efficiency, or the static with the static.

    :param rho: the density of the air, or of another gas
    :param c_p: its specific heat, for the temperature rise
    """

    _NOUN = "fan"

    def __init__(self, *, rho: Quantity | float, c_p: Quantity | float | None = None) -> None:
        super().__init__(None)
        self._rho = _positive(rho, "kg/m^3", "the density")
        self._c_p = None if c_p is None else _positive(c_p, "J/kg/K", "the specific heat")

    def solve(self, *, pressure_rise: Quantity | float, efficiency: float, V_dot: Quantity | float | None = None,
              m_dot: Quantity | float | None = None) -> Fan:
        """Find the power, and the air's temperature rise

        Give `V_dot` or `m_dot`.

        :param pressure_rise: the pressure the fan adds
        :param efficiency: its efficiency, above 0 and at most 1: the power
            given to the air over the power it takes
        :param V_dot: the volume flow rate
        :param m_dot: in place of that, the mass flow rate
        :returns: the fan
        """
        if (V_dot is None) == (m_dot is None):
            raise TypeError("give the volume flow rate V_dot or the mass flow rate m_dot, one of them")
        efficiency = _number(efficiency, "the efficiency")
        if not 0 < efficiency <= 1:
            raise ValueError("the efficiency must be above 0 and at most 1")
        rise = _positive(pressure_rise, "Pa", "the pressure rise")
        if V_dot is not None:
            volume = _positive(V_dot, "m^3/s", "the volume flow rate")
        else:
            volume = (_positive(m_dot, "kg/s", "the mass flow rate")/self._rho).to("m^3/s")
        self._solution = dict(rise=rise, efficiency=efficiency, V_dot=volume, given_m_dot=m_dot, celsius=False)
        self._formulas = _used("fluids.pumping_power", *(["thermo.fan_temperature_rise"] if self._c_p is not None else []))
        return self

    @property
    def efficiency(self) -> float:
        """Its efficiency"""
        return self._solved()["efficiency"]

    @property
    def pressure_rise(self) -> Quantity:
        """The pressure it adds"""
        return self._solved()["rise"]

    @property
    def V_dot(self) -> Quantity:
        """The volume flow rate"""
        return self._solved()["V_dot"]

    @property
    def m_dot(self) -> Quantity:
        """The mass flow rate"""
        return (self._solved()["V_dot"]*self._rho).to("kg/s")

    @property
    def air_power(self) -> Quantity:
        """The power given to the air: the volume flow rate times the
        pressure rise"""
        solution = self._solved()
        return (solution["V_dot"]*solution["rise"]).to("W")

    @property
    def power(self) -> Quantity:
        """The power it takes: the air power over the efficiency"""
        return self.air_power/self._solved()["efficiency"]

    @property
    def w_in(self) -> Quantity:
        """The work it takes for a unit mass of the air"""
        solution = self._solved()
        return (solution["rise"]/(self._rho*solution["efficiency"])).to("J/kg")

    @property
    def temperature_rise(self) -> Quantity:
        """How much the air warms through the fan, all of the fan's power
        ending up in it: for a fan made with a specific heat"""
        if self._c_p is None:
            raise AttributeError("the temperature rise needs the specific heat: Fan(rho=..., c_p=...)")
        return (self.w_in/self._c_p).to("delta_degC")

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same power and
        temperature rise by hand with the library's formulas, shown as a
        ``%%kilojoule`` cell shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved fan
        shows them, with the stages that line shows.

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        given = {"rho": self._rho, "Delta_p": solution["rise"], "eta_f": solution["efficiency"]}
        lines = []
        if solution["given_m_dot"] is not None:
            given["m_dot"] = _quantity(solution["given_m_dot"], "kg/s", "the mass flow rate")
            lines.append("Vdot = (m_dot/rho).to('m^3/s')")
        else:
            given["Vdot"] = solution["V_dot"]
        lines += ['"The power the fan gives the air is the volume flow rate times the pressure rise, and the power it '
                  'takes is that over its efficiency:"',
                  "Wdot_air = kj.formulas.pumping_power(Delta_p=Delta_p, Vdot=Vdot)",
                  "Wdot_in = Wdot_air/eta_f"]
        if self._c_p is not None:
            given["c_p"] = self._c_p
            lines += ['"All of that power ends up in the air, which warms by:"',
                      "Delta_T = kj.formulas.fan_temperature_rise(Delta_p=Delta_p, rho=rho, c_p=c_p, eta=eta_f)"]
        return Steps("\n".join(lines), given)

    def _rows(self):
        solution = self._solved()
        rows = [("pressure rise", _said(self.pressure_rise, "Pa")), ("volume flow rate", _said(self.V_dot)),
                ("mass flow rate", _said(self.m_dot)), ("efficiency", f"{solution['efficiency']:.4f}"),
                ("air power", _said(self.air_power)), ("power", _said(self.power))]
        if self._c_p is not None:
            rows.append(("temperature rise", _said(self.temperature_rise)))
        return rows

    def __repr__(self):
        return f"Fan(rho={_said(self._rho)})"


# -------------------------------------------------------------------- valve

class Valve(_Device):
    """A throttling valve: the fluid's pressure drops with no work and no
    heat transfer, so its enthalpy stays the same::

        valve = kj.devices.Valve(r134a)
        valve.inlet(p=Quantity(1, "MPa"), x=0)
        valve.solve(p_out=Quantity(200, "kPa"))
        valve.T_out, valve.x_out, valve.entropy_generated

    A liquid that leaves below its saturation pressure flashes: part of it
    evaporates, and it leaves colder, as a mixture of liquid and vapor.

    :param fluid: a property object, such as
        ``kj.realfluid.Properties("R134a")`` or ``kj.idealgas.Properties("Air")``
    """

    _NOUN = "valve"

    def inlet(self, **known: Quantity | float) -> Valve:
        """Say what the fluid is as it enters: two of its properties

        :param known: two of ``T``, ``p``, ``h``, ``s``, ``x``, ``v``,
            ``rho`` and ``u`` that fix the state, such as ``p=`` and
            ``x=0`` for saturated liquid, or ``T=`` and ``p=``
        :returns: the valve
        """
        return self._set_inlet(known)

    def solve(self, *, p_out: Quantity | float | None = None,
              pressure_drop: Quantity | float | None = None) -> Valve:
        """Find the outlet state

        Give `p_out` or `pressure_drop`.

        :param p_out: the pressure at the outlet
        :param pressure_drop: in place of that, the inlet pressure less
            the outlet's
        :returns: the valve
        """
        start = self._inlet_state()
        if (p_out is None) == (pressure_drop is None):
            raise TypeError("give the outlet pressure p_out or the pressure_drop, one of them")
        if p_out is not None:
            p_2 = _positive(p_out, "Pa", "the outlet pressure")
        else:
            p_2 = start["p"] - _positive(pressure_drop, "Pa", "the pressure drop")
        if not 0 < p_2.to("Pa").magnitude < start["p"].to("Pa").magnitude:
            raise ValueError(f"a valve lowers the pressure: the outlet's {_said(p_2, 'kPa')} must be above zero and "
                             f"below the inlet's {_said(start['p'], 'kPa')}")
        h = start["h"]
        quality = None
        try:
            found = self.fluid.x(h=h, p=p_2)
            quality = float(found.to("dimensionless").magnitude if hasattr(found, "to") else found)
        except Exception:
            quality = None          # one phase: the fluid has no quality there
        if quality is not None and not 0 <= quality <= 1:
            quality = None
        self._solution = dict(p_out=p_2, h_out=h, T_out=self._look_up("T", h=h, p=p_2),
                              s_out=self._look_up("s", h=h, p=p_2), x_out=quality, by_drop=p_out is None,
                              celsius=_celsius(start["T"]))
        self._formulas = _used("thermo.throttling_valve")
        return self

    @property
    def x_out(self) -> float | None:
        """The quality at the outlet, for a mixture of liquid and vapor;
        ``None`` for one phase"""
        return self._solved()["x_out"]

    @property
    def pressure_drop(self) -> Quantity:
        """The pressure at the inlet less at the outlet"""
        return (self.p_in - self.p_out).to("kPa")

    @property
    def temperature_change(self) -> Quantity:
        """The temperature at the outlet less at the inlet: negative for a
        fluid that cools as it is throttled"""
        return (self._solved()["T_out"].to("K") - self.T_in.to("K")).to("delta_degC")

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same outlet state
        by hand, shown as a ``%%kilojoule`` cell shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved valve
        shows them, with the stages that line shows.

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        lines, given = self._inlet_lines("p", "h", "s")
        if solution["by_drop"]:
            given["Delta_p"] = self.pressure_drop
            lines.append("p_e = p_i - Delta_p")
        else:
            given["p_e"] = solution["p_out"]
        shown = ".to('degC')" if solution["celsius"] else ""
        lines += ['"A valve does no work and is too small to exchange much heat, so the enthalpy stays the same:"',
                  "h_e = kj.formulas.throttling_valve(h_i=h_i)",
                  f"T_e = fluid.T(h=h_e, p=p_e){shown}"]
        if solution["x_out"] is not None:
            lines.append("x_e = fluid.x(h=h_e, p=p_e)")
        lines += ['"The entropy it generates, for a unit mass:"', "s_e = fluid.s(h=h_e, p=p_e)", "s_gen = s_e - s_i"]
        return Steps("\n".join(lines), given)

    def _rows(self):
        solution = self._solved()
        rows = [("inlet", f"{_said(self.p_in, 'kPa')}, {_said(self._temperature(self.T_in))}, h = {_said(self.h_in, 'kJ/kg')}"),
                ("outlet", f"{_said(self.p_out, 'kPa')}, {_said(self.T_out)}, h = {_said(self.h_out, 'kJ/kg')}")]
        if solution["x_out"] is not None:
            rows.append(("quality at the outlet", f"{solution['x_out']:.4f}"))
        rows.append(("entropy generated", _said(self.entropy_generated)))
        return rows
