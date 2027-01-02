"""Liquids that aren't Newtonian, in a pipe: ``kj.rheology``

A :class:`PowerLaw` fluid's shear stress goes as a power of the shear
rate (paints, polymer solutions, food pastes), and a :class:`Bingham`
plastic flows only above a yield stress (slurries, drilling mud,
toothpaste). A :class:`PipeFlow` of either has the pressure drop of a
flow rate, or the flow rate of a pressure drop, with the velocity across
the pipe::

    gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
    flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
    flow.solve(Q=Quantity(2, "L/s"))
    flow.pressure_drop, flow.Re, flow.regime
    flow.plot()

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. A solved flow names the ones it used
(``flow.formulas``), in a ``%%kilojoule`` cell a line that ends in one
shows its steps, and a value given with an uncertainty is followed into
every result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _tools
from ._lazy import scipy
from .units import Quantity

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Bingham", "PipeFlow", "PowerLaw"]

#: the generalized Reynolds number below which a power-law fluid's pipe flow is taken as laminar
LAMINAR = 2100.0


def _q(value: float, units: str) -> Quantity:
    return Quantity(float(value), units)


def _positive(value: Any, units: str, what: str) -> Quantity:
    found = _tools.with_units(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


class PowerLaw:
    """A fluid whose shear stress is a power of the shear rate::

        kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))

    With `n` below 1 it thins as it is sheared, as most do; above 1 it
    thickens; at 1 it is Newtonian, and `K` is its viscosity.

    :param K: the consistency index, in Pa·sⁿ, or in Pa as the shear
        stress at a shear rate of 1/s, which is the same number
    :param n: the flow behavior index
    :param rho: the fluid's density
    """

    model = "power law"

    def __init__(self, K: Any, n: Any, rho: Any) -> None:
        self.n = _positive(n, "", "the flow behavior index")
        index = _tools.number(self.n, "")
        self._units = f"Pa*s**{index!r}"
        if hasattr(K, "units") and K.check("[pressure]"):
            # given as a stress at 1/s: the same number, in the units the power law has it in
            from ._uncertainty import _core

            stress = K.to("Pa")
            self.K_stress = stress
            K = _core.attach(Quantity(float(stress.magnitude), self._units), _core.spread_of(stress))
        self.K = _positive(K, self._units, "the consistency index")
        if not hasattr(self, "K_stress"):
            from ._uncertainty import _core

            #: the consistency index as the shear stress at a shear rate of 1/s, as the library's formulas take it
            self.K_stress = _core.attach(Quantity(_tools.number(self.K, self._units), "Pa"), _core.spread_of(self.K))
        self.rho = _positive(rho, "kg/m^3", "the density")

    def _given(self) -> dict:
        return {"K": self.K, "n": self.n, "rho": self.rho}

    def _numbers(self, given: dict) -> tuple:
        n = _tools.number(given["n"], "")
        return _tools.number(given["K"], self._units), n, _tools.number(given["rho"], "kg/m^3")

    def stress(self, rate: Any) -> Quantity:
        """The shear stress at a shear rate::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            gel.stress(Quantity(100, "1/s"))      # (39.62 ± 0.90) Pa: 2.5 times 100 to the power 0.6

        :param rate: the shear rate
        :returns: the shear stress
        """
        def stress(rate, K, n):
            return _q(_tools.number(K, self._units)*_tools.number(rate, "1/s")**_tools.number(n, ""), "Pa")

        _tools.used("fluids.power_law_fluid")
        return _tools.propagated(stress, _positive(rate, "1/s", "the shear rate"), self.K, self.n, what="the shear stress")

    def apparent_viscosity(self, rate: Any) -> Quantity:
        """The shear stress over the shear rate, at a shear rate: the
        viscosity of the Newtonian fluid that would be sheared as hard
        there::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            gel.apparent_viscosity(Quantity(1, "1/s"))        # (2.50 ± 0.06) Pa⋅s
            gel.apparent_viscosity(Quantity(100, "1/s"))      # (0.3962 ± 0.0090) Pa⋅s: it thins as it is sheared

        :param rate: the shear rate
        :returns: the apparent viscosity
        """
        def viscosity(rate, K, n):
            return _q(_tools.number(K, self._units)*_tools.number(rate, "1/s")**(_tools.number(n, "") - 1), "Pa*s")

        _tools.used("fluids.power_law_fluid")
        return _tools.propagated(viscosity, _positive(rate, "1/s", "the shear rate"), self.K, self.n,
                                 what="the apparent viscosity")

    def __repr__(self):
        return f"PowerLaw(K={_tools.said(self.K)}, n={_tools.said(self.n)})"


class Bingham:
    """A plastic that flows only where the shear stress is above its
    yield stress, and as a Newtonian fluid does for the stress above
    it::

        kj.rheology.Bingham(tau_y=Quantity(8, "Pa"), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))

    :param tau_y: the yield stress
    :param mu_p: the plastic viscosity
    :param rho: the fluid's density
    """

    model = "Bingham plastic"

    def __init__(self, tau_y: Any, mu_p: Any, rho: Any) -> None:
        self.tau_y = _positive(tau_y, "Pa", "the yield stress")
        self.mu_p = _positive(mu_p, "Pa*s", "the plastic viscosity")
        self.rho = _positive(rho, "kg/m^3", "the density")

    def _given(self) -> dict:
        return {"tau_y": self.tau_y, "mu_p": self.mu_p, "rho": self.rho}

    def _numbers(self, given: dict) -> tuple:
        return (_tools.number(given["tau_y"], "Pa"), _tools.number(given["mu_p"], "Pa*s"),
                _tools.number(given["rho"], "kg/m^3"))

    def stress(self, rate: Any) -> Quantity:
        """The shear stress at a shear rate::

            mud = kj.rheology.Bingham(tau_y=Quantity(8, "Pa"), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))
            mud.stress(Quantity(100, "1/s"))      # 10 Pa: the 8 Pa it yields at, and 2 Pa for the shearing

        :param rate: the shear rate
        :returns: the shear stress
        """
        def stress(rate, tau_y, mu_p):
            return _q(_tools.number(tau_y, "Pa") + _tools.number(mu_p, "Pa*s")*_tools.number(rate, "1/s"), "Pa")

        _tools.used("fluids.bingham_plastic")
        return _tools.propagated(stress, _positive(rate, "1/s", "the shear rate"), self.tau_y, self.mu_p,
                                 what="the shear stress")

    def apparent_viscosity(self, rate: Any) -> Quantity:
        """The shear stress over the shear rate, at a shear rate::

            mud = kj.rheology.Bingham(tau_y=Quantity(8, "Pa"), mu_p=Quantity(20, "mPa*s"), rho=Quantity(1200, "kg/m^3"))
            mud.apparent_viscosity(Quantity(100, "1/s"))       # 0.1 Pa⋅s
            mud.apparent_viscosity(Quantity(1000, "1/s"))      # 0.028 Pa⋅s, nearer the plastic viscosity

        :param rate: the shear rate
        :returns: the apparent viscosity
        """
        shear = _positive(rate, "1/s", "the shear rate")
        return (self.stress(shear)/shear).to("Pa*s")

    def __repr__(self):
        return f"Bingham(tau_y={_tools.said(self.tau_y)}, mu_p={_tools.said(self.mu_p)})"


# ---------------------------------------------------------------- the numbers


def _dodge_metzner(Re: float, n: float) -> float:
    """The Fanning friction factor of a power-law fluid's turbulent flow
    in a smooth pipe, by Dodge and Metzner's equation"""
    def off(f):
        return 1/math.sqrt(f) - 4/n**0.75*math.log10(Re*f**(1 - n/2)) + 0.4/n**1.2

    return scipy.optimize.brentq(off, 1e-6, 1.0, xtol=1e-16, rtol=1e-13)


def _power_law(V: float, D: float, L: float, K: float, n: float, rho: float, factor: float = 1.0) -> dict:
    """A power-law fluid's pipe flow at the mean velocity `V`, in SI"""
    Re = rho*V**(2 - n)*D**n/(K*8**(n - 1)*((3*n + 1)/(4*n))**n)
    laminar = Re <= LAMINAR
    f = 64/Re if laminar else factor*4*_dodge_metzner(Re, n)
    return {"Re": Re, "f": f, "dp": f*L/D*rho*V*V/2, "laminar": laminar, "rate": 8*V/D*(3*n + 1)/(4*n)}


def _bingham_flow(dp: float, D: float, L: float, tau_y: float, mu_p: float) -> float:
    """The flow rate a pressure drop drives a Bingham plastic at, by the
    Buckingham-Reiner equation; none below the yield stress at the wall"""
    wall = D*dp/(4*L)
    if wall <= tau_y:
        return 0.0
    xi = tau_y/wall
    return math.pi*(D/2)**4*dp/(8*mu_p*L)*(1 - 4*xi/3 + xi**4/3)


class PipeFlow:
    """Fully developed flow of a fluid that isn't Newtonian in a round
    pipe::

        flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
        flow.solve(Q=Quantity(2, "L/s"))            # the pressure drop of a flow rate
        flow.solve(pressure_drop=Quantity(60, "kPa"))     # the flow rate of a pressure drop

    A power-law fluid's flow is laminar below a generalized Reynolds
    number of 2100, where it has an exact solution, and turbulent above
    it, where its friction factor is Dodge and Metzner's, for a smooth
    pipe. A Bingham plastic's flow is solved where it is laminar, by the
    Buckingham-Reiner equation; past its laminar limit, which Hanks's
    criterion gives, it is refused.

    :param fluid: a :class:`PowerLaw` or a :class:`Bingham`
    :param D: the pipe's inner diameter
    :param L: the length the pressure drop is over
    """

    def __init__(self, fluid: PowerLaw | Bingham, D: Any, L: Any) -> None:
        if not isinstance(fluid, (PowerLaw, Bingham)):
            raise TypeError("the fluid is a kj.rheology.PowerLaw or a kj.rheology.Bingham")
        self.fluid = fluid
        self.D = _positive(D, "m", "the diameter")
        self.L = _positive(L, "m", "the length")
        self._solution = self._asked = None
        self._formulas = []

    def _solve(self, given: dict) -> dict:
        D, L = _tools.number(given["D"], "m"), _tools.number(given["L"], "m")
        area = math.pi*D*D/4
        if isinstance(self.fluid, PowerLaw):
            K, n, rho = self.fluid._numbers(given)
            factor = _tools.number(given.get("phi", 1.0), "")
            if "Q" in given:
                V = _tools.number(given["Q"], "m^3/s")/area
            else:
                dp = _tools.number(given["dp"], "Pa")
                high = 1e-6
                while _power_law(high, D, L, K, n, rho, factor)["dp"] < dp:
                    high *= 4
                    if high > 1e6:
                        raise ValueError("no flow rate has that pressure drop")
                # the pressure drop steps up where the flow turns turbulent: the flow rate is the one just short of more
                V = scipy.optimize.brentq(lambda v: _power_law(v, D, L, K, n, rho, factor)["dp"] - dp, 1e-12, high,
                                          xtol=1e-16, rtol=1e-13)
            flow = _power_law(V, D, L, K, n, rho, factor)
            dp = flow["dp"]
            found = {"Re": _q(flow["Re"], ""), "f": _q(flow["f"], ""), "rate": _q(flow["rate"], "1/s")}
        else:
            tau_y, mu_p, rho = self.fluid._numbers(given)
            least = 4*tau_y*L/D
            if "Q" in given:
                Q = _tools.number(given["Q"], "m^3/s")
                high = 2*least
                while _bingham_flow(high, D, L, tau_y, mu_p) < Q:
                    high *= 2
                dp = scipy.optimize.brentq(lambda p: _bingham_flow(p, D, L, tau_y, mu_p) - Q, least, high, xtol=1e-12, rtol=1e-13)
                V = Q/area
            else:
                dp = _tools.number(given["dp"], "Pa")
                if dp <= least:
                    raise ValueError(f"a pressure drop of {dp/1000:.5g} kPa doesn't move the plastic: the shear stress at "
                                     f"the wall must pass its yield stress, which takes {least/1000:.5g} kPa over this pipe")
                V = _bingham_flow(dp, D, L, tau_y, mu_p)/area
            wall = D*dp/(4*L)
            hedstrom = rho*D*D*tau_y/mu_p**2
            # the laminar limit, by Hanks's criterion: the yield ratio there, and the Reynolds number that goes with it
            ratio = scipy.optimize.brentq(lambda x: 16800*x/(1 - x)**3 - hedstrom, 1e-15, 1 - 1e-12, xtol=1e-16)
            limit = hedstrom*(1 - 4*ratio/3 + ratio**4/3)/(8*ratio)
            found = {"Re": _q(rho*V*D/mu_p, ""), "f": _q(dp*D/(L*rho*V*V/2), ""), "He": _q(hedstrom, ""), "Re_c": _q(limit, ""),
                     "r_plug": _q(tau_y/wall*D/2*1000, "mm"), "V_plug": _q(wall*D/(4*mu_p)*(1 - tau_y/wall)**2, "m/s"),
                     "rate": _q((wall - tau_y)/mu_p, "1/s")}
        found.update(Q=_q(V*area*1000, "L/s"), V=_q(V, "m/s"), dp=_q(dp/1000, "kPa"), tau_w=_q(D*dp/(4*L), "Pa"),
                     head=_q(dp/(rho*9.80665), "m"))
        return found

    def solve(self, *, Q: Any = None, pressure_drop: Any = None) -> PipeFlow:
        """Solve the flow one of two ways::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
            flow.solve(Q=Quantity(2, "L/s"))
            flow.pressure_drop, flow.regime      # (93.2 ± 2.1) kPa and "laminar"
            flow.solve(pressure_drop=Quantity(60, "kPa"))
            flow.Q                               # (0.960 ± 0.036) L/s

        :param Q: a volume flow rate: the pressure drop it takes
        :param pressure_drop: in place of it, a pressure drop: the flow
            rate it drives
        :returns: the flow, solved
        :raises ValueError: for a pressure drop too small to move a
            Bingham plastic, or a Bingham plastic's flow that isn't
            laminar
        """
        if (Q is None) == (pressure_drop is None):
            raise TypeError("give a flow rate, Q=, or a pressure drop, pressure_drop=")
        given = {**self.fluid._given(), "D": self.D, "L": self.L}
        if Q is not None:
            given["Q"] = _positive(Q, "m^3/s", "the flow rate")
        else:
            given["dp"] = _positive(pressure_drop, "Pa", "the pressure drop")
        self._asked = "Q" if Q is not None else "dp"
        names = ["fluids.metzner_reed_reynolds_number", "fluids.power_law_fluid"]
        if isinstance(self.fluid, PowerLaw):
            from ._uncertainty._core import untracked

            with untracked():
                first = self._solve(given)
            self.laminar = bool(_tools.number(first["Re"], "") <= LAMINAR)
            if self.laminar:
                names += ["fluids.power_law_pipe_pressure_drop", "fluids.power_law_velocity_profile"]
            else:
                names += ["fluids.dodge_metzner_friction_factor", "fluids.darcy_weisbach"]
                from . import formulas

                # the correlation's own uncertainty, as a factor on the friction factor
                factor = formulas.get("fluids.dodge_metzner_friction_factor")._accuracy_factor(
                    Re_MR=first["Re"], n=Quantity(_tools.number(self.fluid.n, ""), ""))
                from ._uncertainty import _core

                if hasattr(factor, "units") and _core.spread_of(factor) is not None:
                    given["phi"] = factor
        else:
            from ._uncertainty._core import untracked

            with untracked():
                first = self._solve(given)
            reynolds, limit = _tools.number(first["Re"], ""), _tools.number(first["Re_c"], "")
            if reynolds > limit:
                raise ValueError(f"the flow isn't laminar: its Reynolds number, {reynolds:.5g}, is above this plastic's laminar "
                                 f"limit in this pipe, {limit:.5g} (Hanks's criterion), and the Buckingham-Reiner equation "
                                 "is for laminar flow. kj.rheology has no turbulent solution for a Bingham plastic")
            self.laminar = True
            names = ["fluids.bingham_plastic", "fluids.buckingham_reiner", "fluids.bingham_plug_radius", "fluids.hedstrom_number",
                     "fluids.bingham_critical_yield_ratio", "fluids.bingham_laminar_reynolds"]
        self._solution = _tools.propagated(self._solve, given, what="the pipe flow")
        self._formulas = _tools.used(*names)
        from .references import _sources

        _sources.record_software("SciPy", "solving equations")
        return self

    # ------------------------------------------------------------- results

    def _value(self, name):
        if self._solution is None:
            raise AttributeError("solve the flow first: PipeFlow.solve(Q=...) or solve(pressure_drop=...)")
        if name not in self._solution:
            raise AttributeError(f"{name} is a Bingham plastic's: this fluid is a power-law fluid")
        return self._solution[name]

    @property
    def Q(self) -> Quantity:
        """The volume flow rate"""
        return self._value("Q")

    @property
    def V(self) -> Quantity:
        """The mean velocity"""
        return self._value("V")

    @property
    def pressure_drop(self) -> Quantity:
        """The pressure drop over the pipe's length"""
        return self._value("dp")

    @property
    def head_loss(self) -> Quantity:
        """That pressure drop as a head of the fluid"""
        return self._value("head")

    @property
    def wall_shear_stress(self) -> Quantity:
        """The shear stress at the pipe's wall"""
        return self._value("tau_w")

    @property
    def wall_shear_rate(self) -> Quantity:
        """The shear rate at the pipe's wall, in laminar flow"""
        return self._value("rate")

    @property
    def Re(self) -> Quantity:
        """The Reynolds number: Metzner and Reed's generalized one for a
        power-law fluid, and the one on the plastic viscosity for a
        Bingham plastic"""
        return self._value("Re")

    @property
    def f(self) -> Quantity:
        """The Darcy friction factor"""
        return self._value("f")

    @property
    def regime(self) -> str:
        """``"laminar"`` or ``"turbulent"``"""
        self._value("Re")
        return "laminar" if self.laminar else "turbulent"

    @property
    def plug_radius(self) -> Quantity:
        """The radius of a Bingham plastic's plug: the core that moves as
        a solid, where the shear stress is below the yield stress"""
        return self._value("r_plug")

    @property
    def plug_velocity(self) -> Quantity:
        """The velocity of a Bingham plastic's plug, the fastest in the
        pipe"""
        return self._value("V_plug")

    @property
    def hedstrom_number(self) -> Quantity:
        """A Bingham plastic's Hedstrom number: its yield stress against
        its viscous stresses in this pipe"""
        return self._value("He")

    @property
    def critical_reynolds(self) -> Quantity:
        """The Reynolds number above which a Bingham plastic's flow in
        this pipe is no longer laminar, by Hanks's criterion"""
        return self._value("Re_c")

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    def velocity(self, r: Any) -> Quantity:
        """The velocity at a radius, in laminar flow::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
            flow.solve(Q=Quantity(2, "L/s"))
            flow.velocity(Quantity(0, "cm"))                   # 1.7825 m/s at the axis, 1.75 times the mean
            flow.velocity(Quantity([0, 1, 2, 2.5], "cm"))      # [1.7825 1.6277 0.7994 0] m/s, out to the wall

        :param r: the distance from the pipe's axis, one or an array
        :returns: the velocity there
        :raises ValueError: for a turbulent flow, or a radius outside the
            pipe
        """
        self._value("Re")
        if not self.laminar:
            raise ValueError("the velocity across the pipe is known for laminar flow; this flow is turbulent")
        r = _tools.with_units(r, "m", "the radius")
        radius = np.asarray(r.to("m").magnitude, dtype=float)
        R = _tools.number(self.D, "m")/2
        if np.any(radius < 0) or np.any(radius > R*(1 + 1e-12)):
            raise ValueError(f"the radius is from 0 to the pipe's, {R*1000:.5g} mm")

        def numbers(r, D):
            return np.asarray(r.to("m").magnitude, dtype=float), _tools.number(D, "m")/2

        if isinstance(self.fluid, PowerLaw):
            def profile(r, D, V, n):
                radius, R = numbers(r, D)
                n = _tools.number(n, "")
                return Quantity(_tools.number(V, "m/s")*(3*n + 1)/(n + 1)*(1 - (radius/R)**((n + 1)/n)), "m/s")

            return _tools.propagated(profile, r, self.D, self.V, self.fluid.n, what="the velocity across the pipe")

        def profile(r, D, wall, fluid):
            radius, R = numbers(r, D)
            tau_y, mu_p, _ = self.fluid._numbers(fluid)
            wall = _tools.number(wall, "Pa")
            outside = np.maximum(radius, tau_y/wall*R)          # inside the plug, the velocity at its edge
            return Quantity(wall/(2*mu_p*R)*(R*R - outside**2) - tau_y/mu_p*(R - outside), "m/s")

        return _tools.propagated(profile, r, self.D, self.wall_shear_stress, self.fluid._given(),
                                 what="the velocity across the pipe")

    def plot(self, ax: Any = None) -> Any:
        """Plot the velocity across the pipe, beside a Newtonian fluid's
        parabola at the same flow rate::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
            flow.solve(Q=Quantity(2, "L/s"))
            flow.plot()      # the gel's blunt profile, 1.78 m/s at the axis, and the parabola, which reaches 2.04 m/s

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._rheology_plot import profile

        return profile(self, ax)

    def steps(self) -> Steps:
        """How the solution is reached, as the lines of a ``%%kilojoule``
        cell::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
            flow.solve(Q=Quantity(2, "L/s"))
            flow.steps()                   # at the end of a cell: the mean velocity, the generalized Reynolds number,
                                           # 149.6, then the laminar pressure drop, 93.2 kPa, each with its formula
            print(flow.steps().source)     # the lines themselves, to copy

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._rheology_steps import flow_steps

        self._value("Re")
        return flow_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        rows = [("flow rate", "Q"), ("mean velocity", "V"), ("pressure drop", "dp"), ("Reynolds number", "Re"),
                ("Darcy friction factor", "f"), ("shear stress at the wall", "tau_w"), ("plug radius", "r_plug"),
                ("plug velocity", "V_plug"), ("Hedstrom number", "He"), ("laminar to a Reynolds number of", "Re_c")]
        return [("regime", self.regime)] + [(label, _tools.shown(self._solution[name])) for label, name in rows
                                            if name in self._solution]

    def table(self) -> str:
        """The solution, as text to print::

            gel = kj.rheology.PowerLaw(K=Quantity(2.5, "Pa*s**0.6"), n=0.6, rho=Quantity(1050, "kg/m^3"))
            flow = kj.rheology.PipeFlow(gel, D=Quantity(5, "cm"), L=Quantity(20, "m"))
            flow.solve(Q=Quantity(2, "L/s"))
            print(flow.table())      # the flow, then "regime = laminar", "flow rate = 2 L/s", ...

        :returns: a line that names the flow, then a line for each result
        """
        self._value("Re")
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        if self._solution is None:
            return f"<p>{self!r}</p>"
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        how = {None: "not solved", "Q": "at a flow rate", "dp": "at a pressure drop"}[self._asked]
        return f"PipeFlow({self.fluid!r}, D={_tools.said(self.D)}, {how})"
