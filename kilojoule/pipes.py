"""Pipe systems: ``kj.pipes``

A :class:`System` is a line of pipes from one place to another, with
pipes in parallel where the line divides. It finds the head the flow
needs, the flow a head drives, or where a :class:`Pump` runs on it, with
the pump's power and its margin against cavitation::

    line = kj.pipes.System(kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5),
                           rho=rho, mu=mu, static_head=Quantity(12, "m"))
    pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
    line.solve(pump=pump)
    line.Q, line.head, line.power
    line.plot()

A :class:`Network` is pipes that meet at junctions, with reservoirs that
hold a head and junctions that take a flow, solved for the flow in every
pipe. :meth:`Pipe.sized` finds the diameter that carries a flow at a head
loss, and a :class:`Bend` has the force the flow puts on a bend, a
reducer or a nozzle.

Every relation used is a formula of :mod:`kilojoule.formulas` too, with
its figure and its source. A solved system names the ones it used
(``line.formulas``), in a ``%%kilojoule`` cell a line that ends in one
shows its steps, and a value given with an uncertainty is followed into
every result. An input that has units is given as a quantity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _once, _tools
from ._lazy import scipy
from ._uncertainty._core import untracked as _untracked
from .units import Quantity

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .display._steps import Steps
    from .formulas import Formula

__all__ = ["Bend", "Network", "Parallel", "Pipe", "Pump", "System"]

#: standard gravity, m/s²
G = 9.80665
_NAN = float("nan")


#: the library's formula for each value of a pipe's ``friction=``
_FRICTION = {"Churchill": "fluids.churchill_friction_factor", "Colebrook": "fluids.moody_friction_factor"}
#: the Reynolds number laminar flow ends at with ``friction="Colebrook"``, the formula's own, and
#: the one its turbulent equation holds from
_CRITICAL, _TURBULENT = 2300.0, 4000.0


def _friction(Re: float, e_D: float, which: str = "Churchill") -> float:
    """The Darcy friction factor in any regime: by Churchill's equation,
    or for `which` ``"Colebrook"``, 64/Re in laminar flow and Colebrook's
    equation above it"""
    if Re <= 0:
        return 0.0
    if which == "Colebrook":
        if Re <= _CRITICAL:
            return 64/Re
        # Newton's method on x = 1/sqrt(f), from Haaland's explicit formula
        x = -1.8*math.log10((e_D/3.7)**1.11 + 6.9/Re)
        for _ in range(20):
            inside = e_D/3.7 + 2.51*x/Re
            step = (x + 2*math.log10(inside))/(1 + 2*2.51/(Re*inside*math.log(10)))
            x -= step
            if abs(step) < 1e-15*x:
                break
        return 1/x**2
    turbulent = (2.457*math.log(1/((7/Re)**0.9 + 0.27*e_D)))**16
    transition = (37530/Re)**16
    return 8*((8/Re)**12 + (turbulent + transition)**-1.5)**(1/12)


def _loss(Q: float, L: float, D: float, e: float, K: float, rho: float, mu: float,
          factor: float = 1.0, friction: str = "Churchill") -> tuple[float, float, float, float]:
    """A pipe's head loss at the flow rate `Q`, all in SI numbers:
    ``(head loss, velocity, Reynolds number, friction factor)``; the loss
    has the flow's sign. The friction factor is the correlation's times
    `factor`, which stands for the correlation's own uncertainty"""
    V = abs(Q)/(math.pi*D**2/4)
    Re = rho*V*D/mu
    f = factor*_friction(Re, e/D, friction)
    return math.copysign((f*L/D + K)*V**2/(2*G), Q), V, Re, f


def _flow_at(h: float, L: float, D: float, e: float, K: float, rho: float, mu: float, factor: float = 1.0,
             friction: str = "Churchill") -> float:
    """The flow rate at which a pipe's head loss is `h`, with its sign:
    the head loss rises steadily with the flow, so one flow has it, found
    by Brent's method between 0 and a flow that loses more. Where the
    friction factor jumps (:func:`_met`), it's the flow at the jump"""
    if h == 0:
        return 0.0
    want = abs(h)
    high = 1e-6
    while _loss(high, L, D, e, K, rho, mu, factor, friction)[0] < want:
        high *= 4
        if high > 1e9:
            raise ValueError("no flow rate gives that head loss")
    found = scipy.optimize.brentq(lambda Q: _loss(Q, L, D, e, K, rho, mu, factor, friction)[0] - want, 0.0, high,
                                  xtol=1e-15, rtol=1e-13)
    return math.copysign(found, h)


def _met(got: float, want: float, pipes: Sequence[Pipe]) -> None:
    """Check that what was solved for has the head loss it was solved
    for, in m. 64/Re and Colebrook's equation don't meet: the head loss
    jumps where laminar flow ends, and no flow has one in between

    :raises ValueError: if it hasn't
    """
    if abs(got - want) > 1e-6*abs(want) + 1e-9 and any(pipe.friction == "Colebrook" for pipe in pipes):
        raise ValueError(
            f"no steady flow fits: with friction='Colebrook' the head loss jumps at a Reynolds number of {_CRITICAL:g}, where "
            "64/Re gives way to Colebrook's equation, and the one needed is in the jump. Leave friction= out: Churchill's "
            "equation has no jump")


def _check_range(pipes: Sequence[Pipe], reynolds: Sequence[float]) -> None:
    """Have Moody's formula say so for a pipe it's used outside its range
    for, as the ``formulas.out_of_range`` setting has it"""
    from . import formulas

    for pipe, Re in zip(pipes, reynolds):
        e, D = _tools.number(pipe.roughness, "m"), _tools.number(pipe.D, "m")
        if pipe.friction == "Colebrook" and (_CRITICAL < Re < _TURBULENT or e/D > 0.05):
            formulas.get(_FRICTION["Colebrook"]).evaluate("f", Re_D=_q(Re, ""), epsilon=_q(e, "m"), D=_q(D, "m"))


def _scatter(Re: float, e_D: float, friction: str = "Churchill") -> Any:
    """1, with the friction factor correlation's own uncertainty at a
    Reynolds number, or ``None`` where it has none (laminar flow) or
    correlations' uncertainties aren't followed: what the friction factor
    is multiplied by, so that every result carries it"""
    from . import formulas

    if not Re > 0:
        return None
    rough = {"e_D": _q(e_D, "")} if friction == "Churchill" else {"epsilon": _q(e_D, "m"), "D": _q(1, "m")}
    factor = formulas.get(_FRICTION[friction])._accuracy_factor(Re_D=_q(Re, ""), **rough)
    from ._uncertainty import _core

    return factor if hasattr(factor, "units") and _core.spread_of(factor) is not None else None


def _with_scatter(given: dict, reynolds: Sequence[float], pipes: Sequence[Pipe]) -> dict:
    """`given` with each pipe's friction factor's own uncertainty, under
    ``phi0``, ``phi1``, ...: the pipes' Reynolds numbers are from a first
    solution without it"""
    for index, (Re, pipe) in enumerate(zip(reynolds, pipes)):
        factor = _scatter(Re, _tools.number(pipe.roughness, "m")/_tools.number(pipe.D, "m"), pipe.friction)
        if factor is not None:
            given[f"phi{index}"] = factor
    return given


def _q(value: float, units: str) -> Quantity:
    return Quantity(float(value), units)


def _positive(value: Any, units: str, what: str) -> Quantity:
    found = _tools.with_units(value, units, what)
    if not _tools.number(found, units) > 0:
        raise ValueError(f"{what} must be positive")
    return found


# --------------------------------------------------------------------- pipes


class Pipe:
    """A length of round pipe with its fittings::

        kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)

    Its head loss is the friction along it, with the friction factor of
    fully developed flow in any regime, and the losses in its fittings,
    which `K` stands for.

    :param L: its length
    :param D: its inner diameter
    :param roughness: the roughness height of its wall (default: smooth)
    :param K: the loss coefficients of its fittings added up: entrance,
        bends, valves, and an exit into a tank, which is 1
    :param name: a name for it in tables and plots
    :param friction: where its friction factor is from: ``"Churchill"``,
        one equation for any flow, or ``"Colebrook"``, 64/Re in laminar
        flow and Colebrook's equation in turbulent flow, as a hand
        calculation or the Moody chart has it
    """

    def __init__(self, L: Any, D: Any, roughness: Any = None, K: Any = 0.0, name: str | None = None,
                 friction: str = "Churchill") -> None:
        self.L = _positive(L, "m", "a pipe's length")
        self.D = _positive(D, "m", "a pipe's diameter")
        self.roughness = Quantity(0, "m") if roughness is None else _tools.with_units(roughness, "m", "the roughness")
        self.K = _tools.with_units(K, "", "the loss coefficient")
        if _tools.number(self.roughness, "m") < 0 or _tools.number(self.K, "") < 0:
            raise ValueError("the roughness and the loss coefficient can't be negative")
        self.name = name
        if not isinstance(friction, str) or friction.capitalize() not in _FRICTION:
            raise ValueError(f"friction= is 'Churchill' or 'Colebrook', not {friction!r}")
        self.friction = friction.capitalize()
        self._sizing = None

    def _numbers(self, given: dict | None = None, index: int | None = None) -> tuple:
        """Its length, diameter, roughness and loss coefficient in SI
        numbers: its own, or those `given` under its `index`, and then
        with the factor on its friction factor, 1 unless one is given, and
        where that is from"""
        if given is None:
            source = (self.L, self.D, self.roughness, self.K)
        else:
            source = tuple(given[f"{name}{index}"] for name in ("L", "D", "e", "K")) + (given.get(f"phi{index}", 1.0),)
        numbers = tuple(_tools.number(value, units) for value, units in zip(source, ("m", "m", "m", "", "")))
        return numbers if given is None else (*numbers, self.friction)

    def head_loss(self, Q: Any, rho: Any, mu: Any) -> Quantity:
        """Its head loss at a flow rate::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            pipe.head_loss(Quantity(18, "L/s"), rho, mu)      # 7.131 m, ± 0.89 m for the friction factor's own uncertainty

        :param Q: the volume flow rate
        :param rho: the fluid's density
        :param mu: the fluid's dynamic viscosity
        :returns: the head loss
        """
        def loss(Q, rho, mu, L, D, e, K, factor):
            numbers = [_tools.number(value, units) for value, units in zip(
                (Q, L, D, e, K, rho, mu, factor), ("m^3/s", "m", "m", "m", "", "kg/m^3", "Pa*s", ""))]
            return _q(_loss(*numbers, self.friction)[0], "m")

        _tools.used("fluids.head_loss", _FRICTION[self.friction])
        values = (_tools.with_units(Q, "m^3/s", "the flow rate"), _positive(rho, "kg/m^3", "the density"),
                  _positive(mu, "Pa*s", "the viscosity"), self.L, self.D, self.roughness, self.K)
        numbers = [_tools.number(value, units) for value, units in zip(values, ("m^3/s", "kg/m^3", "Pa*s", "m", "m", "m"))]
        reynolds = numbers[1]*abs(numbers[0])/(math.pi*numbers[4]**2/4)*numbers[4]/numbers[2]
        _check_range([self], [reynolds])
        factor = _scatter(reynolds, numbers[5]/numbers[4], self.friction)
        return _tools.propagated(loss, *values, 1.0 if factor is None else factor, what="a pipe's head loss")

    @classmethod
    def sized(cls, *, Q: Any, head_loss: Any, L: Any, rho: Any, mu: Any, roughness: Any = None, K: Any = 0.0,
              name: str | None = None, friction: str = "Churchill") -> Pipe:
        """The pipe whose diameter carries a flow rate at a head loss::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe.sized(Q=Quantity(18, "L/s"), head_loss=Quantity(5, "m"), L=Quantity(120, "m"),
                                       rho=rho, mu=mu, roughness=Quantity(0.045, "mm"), K=2)
            pipe.D      # 105.3 mm: the next standard size up is the one to use

        The diameter is in the friction factor, the velocity and the
        relative roughness at once, so it has no closed form. It is
        found by Brent's method, so that the head loss is the one given.
        Swamee and Jain's explicit formula, which the steps show beside
        it, is within a few percent of it for a pipe without fittings.

        :param Q: the volume flow rate it must carry
        :param head_loss: the head it may lose
        :param L: its length
        :param rho: the fluid's density
        :param mu: the fluid's dynamic viscosity
        :param roughness: the roughness height of its wall (default: smooth)
        :param K: the loss coefficients of its fittings added up
        :param name: a name for it in tables and plots
        :param friction: where its friction factor is from, as for a pipe
        :returns: the pipe; ``.D`` is the diameter
        """
        given = dict(Q=_positive(Q, "m^3/s", "the flow rate"), h=_positive(head_loss, "m", "the head loss"),
                     L=_positive(L, "m", "the length"), rho=_positive(rho, "kg/m^3", "the density"),
                     mu=_positive(mu, "Pa*s", "the viscosity"),
                     e=Quantity(0, "m") if roughness is None else _tools.with_units(roughness, "m", "the roughness"),
                     K=_tools.with_units(K, "", "the loss coefficient"))

        def made(D):
            return cls(L=given["L"], D=D, roughness=given["e"], K=given["K"], name=name, friction=friction)

        kind = made(given["L"]).friction  # (checked: the diameter is still to come)

        def diameter(given):
            Q, h, L, rho, mu, e, K = (_tools.number(given[name], units) for name, units in (
                ("Q", "m^3/s"), ("h", "m"), ("L", "m"), ("rho", "kg/m^3"), ("mu", "Pa*s"), ("e", "m"), ("K", "")))
            factor = _tools.number(given.get("phi0", 1.0), "")
            low, high = 1e-4, 1e-3
            while _loss(Q, L, high, e, K, rho, mu, factor, kind)[0] > h:
                high *= 2
                if high > 1e3:
                    raise ValueError("no diameter loses that little head")
            found = scipy.optimize.brentq(lambda D: _loss(Q, L, D, e, K, rho, mu, factor, kind)[0] - h, low, high,
                                          xtol=1e-14, rtol=1e-13)
            _met(_loss(Q, L, found, e, K, rho, mu, factor, kind)[0], h, [made(_q(found, "m"))])
            return _q(found*1000, "mm")

        with _untracked():
            first = _tools.number(diameter(given), "m")
        flow, density, viscosity = (_tools.number(given[name], units) for name, units in (
            ("Q", "m^3/s"), ("rho", "kg/m^3"), ("mu", "Pa*s")))
        reynolds, about = [density*flow/(math.pi*first**2/4)*first/viscosity], [made(_q(first, "m"))]
        _check_range(about, reynolds)
        D = _tools.propagated(diameter, _with_scatter(dict(given), reynolds, about), what="a pipe's diameter")
        pipe = made(D)
        pipe._sizing = given
        _tools.used("fluids.head_loss", _FRICTION[kind], "fluids.pipe_diameter_swamee_jain")
        from .references import _sources

        _sources.record_software("SciPy", "solving equations")
        return pipe

    def steps(self) -> Steps:
        """How a pipe made by :meth:`sized` got its diameter, as the
        lines of a ``%%kilojoule`` cell::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe.sized(Q=Quantity(18, "L/s"), head_loss=Quantity(5, "m"), L=Quantity(120, "m"),
                                       rho=rho, mu=mu, roughness=Quantity(0.045, "mm"), K=2)
            print(pipe.steps().source)     # the lines themselves, to copy
            pipe.steps()                   # at the end of a cell: Swamee and Jain's estimate, 105.0 mm, the
                                           # diameter found, 105.3 mm, and the check that it loses 5 m

        :returns: the steps; ``.source`` has the lines, to copy
        :raises ValueError: for a pipe whose diameter was given
        """
        from ._pipes_steps import friction_factor
        from .display._steps import Steps

        if self._sizing is None:
            raise ValueError("this pipe's diameter was given: Pipe.sized(...) finds one, and shows how")
        s = self._sizing
        given = {"Vdot": s["Q"], "h_L": s["h"], "L": s["L"], "rho": s["rho"], "mu": s["mu"], "epsilon": s["e"],
                 "K_sum": s["K"], "D": self.D, "pi": math.pi}
        lines = ['"**Sizing a pipe.** The head a pipe loses depends on its diameter through the velocity, the Reynolds '
                 'number and the relative roughness at once:"', "#= formulas.head_loss",
                 f"#= formulas.{_FRICTION[self.friction].removeprefix('fluids.')}",
                 '"so the diameter that loses a given head has no closed form. For a pipe without fittings, Swamee and '
                 'Jain\'s explicit formula is within a few percent of it:"',
                 "nu = (mu/rho).to('m^2/s')"]
        if _tools.number(s["e"], "m") > 0:
            lines.append("D_estimate = kj.formulas.pipe_diameter_swamee_jain(Vdot=Vdot, h_L=h_L, L=L, nu=nu, epsilon=epsilon).to('mm')")
        else:
            lines.append('"(it is for a rough pipe; this one is smooth, so the search below starts without it)"')
        lines += ['"The diameter itself was found by Brent\'s method, so that the head loss is the one given:"',
                  _tools.results([("diameter", self.D)]),
                  '"With it, the head loss comes back:"', "V = (Vdot/(pi*D**2/4)).to('m/s')",
                  "Re_D = (rho*V*D/mu).to('')",
                  f"f = {friction_factor(self)}",
                  "h_check = kj.formulas.head_loss(f=f, L=L, D=D, K_sum=K_sum, V=V)"]
        return Steps("\n".join(lines), given)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def __repr__(self):
        named = f"{self.name}: " if self.name else ""
        friction = "" if self.friction == "Churchill" else ", friction='Colebrook'"
        return f"Pipe({named}L={_tools.said(self.L)}, D={_tools.said(self.D)}{friction})"


class Parallel:
    """Pipes side by side between the same two points of a
    :class:`System`: the flow divides among them so that each loses the
    same head ::

        kj.pipes.Parallel(pipe_a, pipe_b)
        kj.pipes.Parallel([pipe_a, pipe_b], pipe_c)      # a branch of two pipes in series, beside a third

    :param *branches: each a :class:`Pipe`, or a list of them in series
    """

    def __init__(self, *branches: Pipe | Sequence[Pipe]) -> None:
        if len(branches) < 2:
            raise ValueError("pipes in parallel are two branches or more")
        self.branches = [[branch] if isinstance(branch, Pipe) else list(branch) for branch in branches]
        for branch in self.branches:
            if not branch or not all(isinstance(pipe, Pipe) for pipe in branch):
                raise TypeError("a branch is a Pipe, or a list of them in series")

    def __repr__(self):
        return f"Parallel({len(self.branches)} branches)"


# ---------------------------------------------------------------------- pump


class Pump:
    """A pump, by its curve: the head it gives at each flow rate ::

        pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"),
                             efficiency=[0, 0.62, 0.78, 0.60], NPSH_r=Quantity([1.5, 1.8, 2.6, 4.0], "m"))
        pump = kj.pipes.Pump(shutoff_head=Quantity(40, "m"), max_flow=Quantity(35, "L/s"))   # a parabola

    Points read from a maker's curve are fitted with a parabola by least
    squares: ``H = a + b Q + c Q²`` through three points or more, and
    ``H = a + c Q²`` through two. Its efficiency is fitted the same way,
    through zero at no flow, and the head its inlet needs against
    cavitation, ``NPSH_r``, as ``a + c Q²``.

    :param Q: the flow rates of the curve's points
    :param H: the head at each
    :param shutoff_head: in place of points, the head at no flow
    :param max_flow: with it, the flow rate at which the head is zero
    :param efficiency: the efficiency at each point, or one number for all
    :param NPSH_r: the net positive suction head required at each point, or
        one value for all
    :param name: a name for it in tables and plots
    """

    def __init__(self, Q: Any = None, H: Any = None, *, shutoff_head: Any = None, max_flow: Any = None,
                 efficiency: Any = None, NPSH_r: Any = None, name: str | None = None) -> None:
        self.name = name
        if (Q is None) != (H is None) or (shutoff_head is None) != (max_flow is None) or (Q is None) == (shutoff_head is None):
            raise TypeError("give the curve's points, Q= and H=, or its two ends, shutoff_head= and max_flow=")
        if Q is None:
            head, flow = _positive(shutoff_head, "m", "the shutoff head"), _positive(max_flow, "m^3/s", "the largest flow")
            self._given = {"H0": head, "Qmax": flow}
            self._points = None
        else:
            flows, heads = _tools.with_units(Q, "m^3/s", "the flow rates"), _tools.with_units(H, "m", "the heads")
            if np.ndim(flows.magnitude) != 1 or np.shape(flows.magnitude) != np.shape(heads.magnitude) or len(flows.magnitude) < 2:
                raise ValueError("a pump's curve is two points or more, with a head for each flow rate")
            self._given = {"Q": flows, "H": heads}
            self._points = len(flows.magnitude)
        count = self._points
        for key, value, units, what in (("eta", efficiency, "", "the efficiency"), ("NPSH", NPSH_r, "m", "NPSH_r")):
            if value is None:
                continue
            if not units and not hasattr(value, "units") and np.ndim(value):
                value = Quantity(np.asarray(value, dtype=float), units)      # a list of efficiencies, which have no units
            value = _tools.with_units(value, units, what)
            if np.ndim(value.magnitude) and (count is None or len(value.magnitude) != count):
                raise ValueError(f"{what} is one value, or one for each point of the curve")
            self._given[key] = value
        # how this pump's curve is made from the one given: its flows times _sq, its heads times _sh
        self._sq, self._sh, self._sn = 1.0, 1.0, 1.0
        self._made = ""
        self._fit(self._given)

    def _fit(self, given: dict) -> dict:
        """The curves' coefficients from the points `given`, in SI"""
        if "H0" in given:
            H0, Qmax = _tools.number(given["H0"], "m"), _tools.number(given["Qmax"], "m^3/s")
            head = (H0, 0.0, -H0/Qmax**2)
            flows = None
        else:
            flows = np.asarray(given["Q"].to("m^3/s").magnitude, dtype=float)
            heads = np.asarray(given["H"].to("m").magnitude, dtype=float)
            if len(flows) == 2:
                c = (heads[1] - heads[0])/(flows[1]**2 - flows[0]**2)
                head = (heads[0] - c*flows[0]**2, 0.0, c)
            else:
                c2, c1, c0 = np.polyfit(flows, heads, 2)
                head = (float(c0), float(c1), float(c2))
        eta = npsh = None
        if "eta" in given:
            values = np.asarray(given["eta"].to("").magnitude, dtype=float)
            if values.ndim == 0:
                eta = ("constant", float(values))
            else:
                # b1 Q + b2 Q², which is zero at no flow, by least squares
                matrix = np.column_stack([flows, flows**2])
                b1, b2 = np.linalg.lstsq(matrix, values, rcond=None)[0]
                eta = ("curve", float(b1), float(b2))
        if "NPSH" in given:
            values = np.asarray(given["NPSH"].to("m").magnitude, dtype=float)
            if values.ndim == 0:
                npsh = (float(values), 0.0)
            else:
                matrix = np.column_stack([np.ones_like(flows), flows**2])
                a, c = np.linalg.lstsq(matrix, values, rcond=None)[0]
                npsh = (float(a), float(c))
        return {"head": head, "eta": eta, "npsh": npsh}

    def _curves(self, given: dict | None = None):
        """``(head, efficiency, NPSH required)``, functions of a flow
        rate in m³/s, for this pump as it is run: at its speed, and with
        the others like it"""
        fit = self._fit(self._given if given is None else given)
        sq, sh, sn = self._sq, self._sh, self._sn
        a, b, c = fit["head"]

        def head(Q):
            q = Q/sq
            return sh*(a + b*q + c*q**2)

        def eta(Q):
            if fit["eta"] is None:
                return _NAN
            if fit["eta"][0] == "constant":
                return fit["eta"][1]
            q = Q/sq
            return fit["eta"][1]*q + fit["eta"][2]*q**2

        def npsh(Q):
            if fit["npsh"] is None:
                return _NAN
            q = Q/sq
            return sn*(fit["npsh"][0] + fit["npsh"][1]*q**2)

        return head, eta, npsh

    def _like(self, sq, sh, sn, made):
        new = Pump.__new__(Pump)
        new.__dict__.update(self.__dict__)
        new._sq, new._sh, new._sn = self._sq*sq, self._sh*sh, self._sn*sn
        new._made = made
        return new

    def at_speed(self, ratio: float) -> Pump:
        """The same pump at another speed, by the affinity laws: its
        flows change as the speed, and its heads as the speed squared::

            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            slow = pump.at_speed(0.8)
            slow.shutoff_head                 # 25.6 m: 0.64 of the 40 m at full speed
            slow.head(Quantity(16, "L/s"))    # 17.92 m: the point at 20 L/s and 28 m, at 0.8 and 0.64 of them

        :param ratio: the new speed over the one its curve is for
        :returns: the pump at that speed
        """
        ratio = float(ratio)
        if not ratio > 0:
            raise ValueError("the speed ratio must be positive")
        _tools.used("fluids.pump_affinity_laws")
        return self._like(ratio, ratio**2, ratio**2, f"at {ratio:g} times its speed")

    def in_series(self, n: int = 2) -> Pump:
        """`n` of these pumps one after another: at each flow rate their
        heads add::

            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            two = pump.in_series(2)
            two.head(Quantity(20, "L/s"))      # 56 m, twice the 28 m of one pump at that flow rate

        :param n: how many pumps
        :returns: the pumps together, as one
        """
        if int(n) != n or n < 1:
            raise ValueError("n is a whole number of pumps, 1 or more")
        _tools.used("fluids.pumps_in_series")
        return self._like(1.0, float(n), 1.0, f"{int(n)} in series")

    def in_parallel(self, n: int = 2) -> Pump:
        """`n` of these pumps side by side: at each head their flow
        rates add::

            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            two = pump.in_parallel(2)
            two.head(Quantity(40, "L/s"))      # 28 m, the head of one pump at 20 L/s: each carries half the flow

        :param n: how many pumps
        :returns: the pumps together, as one
        """
        if int(n) != n or n < 1:
            raise ValueError("n is a whole number of pumps, 1 or more")
        _tools.used("fluids.pumps_in_parallel")
        return self._like(float(n), 1.0, 1.0, f"{int(n)} in parallel")

    def head(self, Q: Any) -> Quantity:
        """The head it gives at a flow rate, from its fitted curve::

            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            pump.head(Quantity(15, "L/s"))              # 33.25 m, between the points given at 10 and 20 L/s
            pump.head(Quantity([5, 15, 25], "L/s"))     # [39.25 33.25 21.25] m

        :param Q: the volume flow rate, one or an array
        :returns: the head
        """
        flow = np.asarray(_tools.with_units(Q, "m^3/s", "the flow rate").to("m^3/s").magnitude, dtype=float)
        return Quantity(self._curves()[0](flow), "m")

    def efficiency(self, Q: Any) -> Quantity:
        """Its efficiency at a flow rate, from its fitted curve::

            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"),
                                 efficiency=[0, 0.62, 0.78, 0.60])
            pump.efficiency(Quantity(18, "L/s"))               # 0.7916
            pump.efficiency(Quantity([10, 20, 30], "L/s"))     # [0.60105 0.79895 0.59368]: the fit, near the points given

        :param Q: the volume flow rate, one or an array
        :returns: the efficiency
        :raises ValueError: for a pump given no efficiency
        """
        if "eta" not in self._given:
            raise ValueError("this pump was given no efficiency: Pump(..., efficiency=...)")
        flow = np.asarray(_tools.with_units(Q, "m^3/s", "the flow rate").to("m^3/s").magnitude, dtype=float)
        return Quantity(self._curves()[1](flow) + 0*flow, "")

    @property
    def shutoff_head(self) -> Quantity:
        """The head at no flow"""
        return _q(self._curves()[0](0.0), "m")

    def __repr__(self):
        named = f"{self.name}: " if self.name else ""
        made = f", {self._made}" if self._made else ""
        return f"Pump({named}shutoff head {float(self.shutoff_head.magnitude):.4g} m{made})"


# -------------------------------------------------------------------- system



class System:
    """A line of pipes from one place to another, with what the flow
    must overcome besides friction ::

        line = kj.pipes.System(suction, discharge, rho=rho, mu=mu, static_head=Quantity(12, "m"))
        line.solve(pump=pump)          # where the pump runs on it
        line.solve(Q=Quantity(18, "L/s"))      # the head that flow needs
        line.solve(head=Quantity(25, "m"))     # the flow that head drives

    The elements are in series, in the order of the flow. One of them can
    be a :class:`Parallel`. The system's head at a flow rate is the
    static head, the pressure rise as a head, and the head lost in the
    pipes.

    :param *elements: the pipes, each a :class:`Pipe` or a
        :class:`Parallel`, in the order of the flow
    :param rho: the fluid's density
    :param mu: the fluid's dynamic viscosity
    :param fluid: in place of them, a property object such as
        ``kj.realfluid.Properties("water")``, with `T` and `p`
    :param T: the fluid's temperature, with `fluid`
    :param p: the fluid's pressure, with `fluid` (default: 1 atm)
    :param static_head: how much higher the flow ends than it begins: the
        height of the surface it is delivered to above the one it is taken
        from (default: none)
    :param pressure_rise: the pressure where it ends above the pressure
        where it begins (default: none)
    :param pump_after: how many of the elements are ahead of the pump, on
        its suction side (default: none, the pump first)
    :param z_pump: the pump's height above the surface the liquid is
        taken from, for its suction head
    :param p_source: the absolute pressure on that surface (default: 1 atm)
    :param p_vapor: the liquid's vapor pressure, for its suction head;
        looked up when a `fluid` is given
    """

    def __init__(self, *elements: Pipe | Parallel, rho: Any = None, mu: Any = None, fluid: Any = None, T: Any = None,
                 p: Any = None, static_head: Any = None, pressure_rise: Any = None, pump_after: int = 0,
                 z_pump: Any = None, p_source: Any = None, p_vapor: Any = None) -> None:
        if not elements or not all(isinstance(element, (Pipe, Parallel)) for element in elements):
            raise TypeError("a system is one or more pipes: kj.pipes.Pipe(...) and kj.pipes.Parallel(...)")
        self.elements = list(elements)
        self.fluid = fluid
        if fluid is not None:
            if T is None:
                raise TypeError("a fluid's properties are looked up at a temperature: give T=")
            T = _tools.with_units(T, "K", "the fluid's temperature")
            state = dict(T=T, p=Quantity(1, "atm") if p is None else _tools.with_units(p, "Pa", "the fluid's pressure"))
            rho = fluid.density(**state) if rho is None else rho
            mu = fluid.dynamic_viscosity(**state) if mu is None else mu
            if p_vapor is None and z_pump is not None:
                try:
                    p_vapor = fluid.pressure(T=T, x=0)
                except Exception:
                    p_vapor = None
        if rho is None or mu is None:
            raise TypeError("give the fluid's density and viscosity, rho= and mu=, or fluid= with T=")
        self.rho, self.mu = _positive(rho, "kg/m^3", "the density"), _positive(mu, "Pa*s", "the viscosity")
        self.static_head = Quantity(0, "m") if static_head is None else _tools.with_units(static_head, "m", "the static head")
        self.pressure_rise = Quantity(0, "Pa") if pressure_rise is None else _tools.with_units(pressure_rise, "Pa", "the pressure rise")
        if int(pump_after) != pump_after or not 0 <= pump_after <= len(elements):
            raise ValueError("pump_after counts the elements ahead of the pump: from 0 to all of them")
        self.pump_after = int(pump_after)
        self.z_pump = None if z_pump is None else _tools.with_units(z_pump, "m", "the pump's height")
        self.p_source = Quantity(1, "atm") if p_source is None else _positive(p_source, "Pa", "the source's pressure")
        self.p_vapor = None if p_vapor is None else _tools.with_units(p_vapor, "Pa", "the vapor pressure")
        #: every pipe, in order, with where it is: (pipe, element index, branch index or None)
        self._pipes = []
        for place, element in enumerate(self.elements):
            if isinstance(element, Pipe):
                self._pipes.append((element, place, None))
            else:
                self._pipes += [(pipe, place, branch) for branch, pipes in enumerate(element.branches) for pipe in pipes]
        self.pump = None
        self._solution = self._asked = None
        self._formulas = []

    # ------------------------------------------------------------- numbers

    def _given(self, pump=None, **asked):
        given = {"rho": self.rho, "mu": self.mu, "z": self.static_head, "dp": self.pressure_rise, "p_source": self.p_source}
        for index, (pipe, _, _) in enumerate(self._pipes):
            given.update({f"L{index}": pipe.L, f"D{index}": pipe.D, f"e{index}": pipe.roughness, f"K{index}": pipe.K})
        if self.z_pump is not None:
            given["z_pump"] = self.z_pump
        if self.p_vapor is not None:
            given["p_vapor"] = self.p_vapor
        if pump is not None:
            given.update({f"pump_{key}": value for key, value in pump._given.items()})
        given.update({key: value for key, value in asked.items() if value is not None})
        return given

    def _model(self, given):
        """The system in numbers: ``(loss, rho, mu)``, where ``loss(Q,
        upto=None)`` gives the head lost at the flow `Q` and each pipe's
        ``(flow, loss, velocity, Reynolds number, friction factor)``; with
        `upto`, in the first that many elements only"""
        rho, mu = _tools.number(given["rho"], "kg/m^3"), _tools.number(given["mu"], "Pa*s")
        pipes = [pipe for pipe, _, _ in self._pipes]
        numbers = [pipe._numbers(given, index) for index, pipe in enumerate(pipes)]
        where = {}
        for index, (_, place, branch) in enumerate(self._pipes):
            where.setdefault(place, {}).setdefault(branch, []).append(index)

        def branch_loss(Q, indices, rows):
            total = 0.0
            for index in indices:
                L, D, e, K, *factor = numbers[index]
                h, V, Re, f = _loss(Q, L, D, e, K, rho, mu, *factor)
                rows[index] = (Q, h, V, Re, f)
                total += h
            return total

        def loss(Q, upto=None, check=False):
            rows, total = {}, 0.0
            for place in range(len(self.elements) if upto is None else upto):
                branches = where[place]
                if None in branches:
                    total += branch_loss(Q, branches[None], rows)
                    continue
                # in parallel: the head lost is the same in every branch, and their flows add up to Q
                def flows(h):
                    found = []
                    for indices in branches.values():
                        if len(indices) == 1:
                            L, D, e, K, *factor = numbers[indices[0]]
                            found.append(_flow_at(h, L, D, e, K, rho, mu, *factor))
                        else:
                            high = 1e-6
                            while branch_loss(high, indices, {}) < h:
                                high *= 4
                            found.append(scipy.optimize.brentq(lambda q: branch_loss(q, indices, {}) - h, 0.0, high,
                                                               xtol=1e-15, rtol=1e-13))
                    return found

                if Q == 0:
                    shared = 0.0
                else:
                    high = min(branch_loss(abs(Q), indices, {}) for indices in branches.values())   # all of it in one branch
                    shared = scipy.optimize.brentq(lambda h: sum(flows(h)) - abs(Q), 0.0, high, xtol=1e-15, rtol=1e-13)
                for indices, q in zip(branches.values(), flows(shared) if Q else [0.0]*len(branches)):
                    lost = branch_loss(math.copysign(q, Q) if Q else 0.0, indices, rows)
                    if check:
                        _met(abs(lost), shared, pipes)
                total += math.copysign(shared, Q) if Q else 0.0
            return total, rows

        return loss, rho, mu

    def _solve(self, given):
        loss, rho, mu = self._model(given)
        static = _tools.number(given["z"], "m") + _tools.number(given["dp"], "Pa")/(rho*G)
        pump = self.pump if any(key.startswith("pump_") for key in given) else None
        curves = None
        if pump is not None:
            curves = pump._curves({key.removeprefix("pump_"): value for key, value in given.items() if key.startswith("pump_")})

        def system(Q):
            return static + loss(Q)[0]

        if "Q" in given:
            Q = _tools.number(given["Q"], "m^3/s")
        elif "head" in given:
            head = _tools.number(given["head"], "m")
            if head <= static:
                raise ValueError(f"a head of {head:.5g} m drives no flow: the system's static head is {static:.5g} m")
            high = 1e-6
            while system(high) < head:
                high *= 4
            Q = scipy.optimize.brentq(lambda q: system(q) - head, 0.0, high, xtol=1e-15, rtol=1e-13)
        else:
            shutoff = curves[0](0.0)
            if shutoff <= static:
                raise ValueError(f"the pump can't start a flow: its head at no flow, {shutoff:.5g} m, isn't above the "
                                 f"system's static head, {static:.5g} m")
            high = 1e-6
            while curves[0](high) > system(high):
                high *= 2
                if high > 1e6:
                    raise ValueError("the pump's curve never meets the system's")
            Q = scipy.optimize.brentq(lambda q: curves[0](q) - system(q), 0.0, high, xtol=1e-15, rtol=1e-13)
        lost, rows = loss(Q, check=True)
        head = static + lost
        if "head" in given:
            _met(lost, _tools.number(given["head"], "m") - static, [pipe for pipe, _, _ in self._pipes])
        elif "Q" not in given:
            _met(lost, curves[0](Q) - static, [pipe for pipe, _, _ in self._pipes])
        count = len(self._pipes)
        table = np.array([rows[index] for index in range(count)], dtype=float)
        found = {"Q": _q(Q*1000, "L/s"), "head": _q(head, "m"), "head_loss": _q(lost, "m"), "static": _q(static, "m"),
                 "pressure_drop": _q(rho*G*lost/1000, "kPa"), "fluid_power": _q(rho*G*Q*head/1000, "kW"),
                 "Q_pipes": Quantity(table[:, 0]*1000, "L/s"), "h_pipes": Quantity(table[:, 1], "m"),
                 "V": Quantity(table[:, 2], "m/s"), "Re": Quantity(table[:, 3], ""), "f": Quantity(table[:, 4], "")}
        eta = curves[1](Q) if curves is not None else _NAN
        found["efficiency"] = _q(eta, "")
        found["power"] = _q(rho*G*Q*head/eta/1000 if eta == eta and eta > 0 else _NAN, "kW")
        npsh_a = npsh_r = _NAN
        if "z_pump" in given and "p_vapor" in given:
            suction = loss(Q, upto=self.pump_after)[0]
            npsh_a = (_tools.number(given["p_source"], "Pa") - _tools.number(given["p_vapor"], "Pa"))/(rho*G) \
                - _tools.number(given["z_pump"], "m") - suction
            found["suction_loss"] = _q(suction, "m")
        else:
            found["suction_loss"] = _q(_NAN, "m")
        if curves is not None:
            npsh_r = curves[2](Q)
        found.update(NPSH_a=_q(npsh_a, "m"), NPSH_r=_q(npsh_r, "m"))
        return found

    def solve(self, *, pump: Pump | None = None, Q: Any = None, head: Any = None) -> System:
        """Solve the system one of three ways::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            line.solve(pump=pump).Q                    # 23.29 L/s, where the pump runs on this line
            line.solve(Q=Quantity(18, "L/s")).head     # 19.13 m, the head that flow needs
            line.solve(head=Quantity(25, "m")).Q       # 24.56 L/s, the flow that head drives

        :param pump: a pump: where its curve meets the system's, the
            operating point
        :param Q: in place of it, a flow rate: the head it needs
        :param head: in place of it, a head: the flow rate it drives
        :returns: the system, solved
        """
        if sum(item is not None for item in (pump, Q, head)) != 1:
            raise TypeError("give one of a pump, a flow rate Q= and a head=")
        if pump is not None and not isinstance(pump, Pump):
            raise TypeError("pump= takes a kj.pipes.Pump")
        self.pump = pump
        asked = {"Q": None if Q is None else _positive(Q, "m^3/s", "the flow rate"),
                 "head": None if head is None else _tools.with_units(head, "m", "the head")}
        self._asked = "pump" if pump is not None else "Q" if Q is not None else "head"
        given = self._given(pump, **asked)
        with _untracked():
            first = self._solve(given)
        pipes, reynolds = [pipe for pipe, _, _ in self._pipes], np.asarray(first["Re"].magnitude, dtype=float)
        _check_range(pipes, reynolds)
        _with_scatter(given, reynolds, pipes)
        self._solution = _tools.propagated(self._solve, given, what="the pipe system")
        names = ["fluids.system_head", "fluids.head_loss", *dict.fromkeys(_FRICTION[pipe.friction] for pipe in pipes)]
        if any(isinstance(element, Parallel) for element in self.elements):
            names.append("fluids.pipes_in_parallel")
        if len(self._pipes) > 1:
            names.append("fluids.pipes_in_series")
        if pump is not None:
            names += ["fluids.pump_operating_point", "fluids.pump_power"]
        if self._has("NPSH_a"):
            names.append("fluids.npsh_from_source")
        self._formulas = _tools.used(*names)
        from .references import _sources

        _sources.record_software("SciPy", "solving equations")
        return self

    # ------------------------------------------------------------- results

    def _has(self, name) -> bool:
        found = None if self._solution is None else self._solution.get(name)
        return found is not None and not (np.ndim(found.magnitude) == 0 and math.isnan(float(found.magnitude)))

    def _value(self, name, why=None):
        if self._solution is None:
            raise AttributeError("solve the system first: System.solve(pump=...), solve(Q=...) or solve(head=...)")
        if not self._has(name):
            raise AttributeError(why or f"{name} isn't known for this system")
        return self._solution[name]

    @property
    def Q(self) -> Quantity:
        """The volume flow rate through the system"""
        return self._value("Q")

    @property
    def head(self) -> Quantity:
        """The system's head at that flow rate: what a pump must supply, or the
        head that drives it"""
        return self._value("head")

    @property
    def head_loss(self) -> Quantity:
        """The head lost in the pipes and their fittings"""
        return self._value("head_loss")

    @property
    def pressure_drop(self) -> Quantity:
        """That head loss as a pressure"""
        return self._value("pressure_drop")

    @property
    def fluid_power(self) -> Quantity:
        """The power the flow takes up: the fluid's weight flow rate times the
        head"""
        return self._value("fluid_power")

    @property
    def power(self) -> Quantity:
        """The power to the pump's shaft"""
        return self._value("power", "the shaft power needs the pump's efficiency: Pump(..., efficiency=...)")

    @property
    def efficiency(self) -> Quantity:
        """The pump's efficiency where it runs"""
        return self._value("efficiency", "the pump was given no efficiency: Pump(..., efficiency=...)")

    @property
    def NPSH_available(self) -> Quantity:
        """The net positive suction head at the pump's inlet: its margin
        against cavitation"""
        return self._value("NPSH_a", "the suction head needs the pump's height above the source and the liquid's vapor "
                           "pressure: System(..., z_pump=..., p_vapor=...), or fluid= with T=")

    @property
    def NPSH_required(self) -> Quantity:
        """The net positive suction head the pump needs at that flow rate"""
        return self._value("NPSH_r", "the pump was given no NPSH_r: Pump(..., NPSH_r=...)")

    @property
    def velocities(self) -> Quantity:
        """The mean velocity in each pipe, in the order they were given"""
        return self._value("V")

    @property
    def reynolds_numbers(self) -> Quantity:
        """The Reynolds number in each pipe"""
        return self._value("Re")

    @property
    def friction_factors(self) -> Quantity:
        """The Darcy friction factor in each pipe"""
        return self._value("f")

    @property
    def head_losses(self) -> Quantity:
        """The head lost in each pipe"""
        return self._value("h_pipes")

    @property
    def flow_rates(self) -> Quantity:
        """The flow rate in each pipe: the system's, or a branch's share of it"""
        return self._value("Q_pipes")

    @property
    def cavitates(self) -> bool:
        """Whether the suction head available is below what the pump
        requires, so that the liquid would boil at its inlet"""
        return bool(_tools.number(self.NPSH_available, "m") < _tools.number(self.NPSH_required, "m"))

    def curve(self, Q: Any) -> Quantity:
        """The system's head at each of several flow rates: its curve::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            line.curve(Quantity([0, 10, 20, 30], "L/s"))      # [12 14.316 20.738 31.181] m: the static head at no
                                                              # flow, and the pipe's loss above it

        :param Q: the volume flow rates, an array
        :returns: the head at each
        """
        flows = np.atleast_1d(np.asarray(_tools.with_units(Q, "m^3/s", "the flow rates").to("m^3/s").magnitude, dtype=float))
        loss, rho, _ = self._model(self._given())
        static = _tools.number(self.static_head, "m") + _tools.number(self.pressure_rise, "Pa")/(rho*G)
        return Quantity(np.array([static + loss(float(q))[0] for q in flows]), "m")

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    # ------------------------------------------------------------- showing

    def plot(self, ax: Any = None) -> Any:
        """Plot the system's curve, and the pump's with the point where
        they meet; with an uncertainty, that point's error bars::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            line.solve(pump=pump)
            line.plot()      # the two curves, which cross at the operating point: 23.29 L/s and 23.73 m

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._pipes_plot import system_curves

        return system_curves(self, ax)

    def plot_grade_lines(self, ax: Any = None) -> Any:
        """Plot the energy and hydraulic grade lines along the system:
        the head the liquid has at each place, and that head less its
        velocity head, from the surface it is taken from to where it is
        delivered, with the pump's rise::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            pump = kj.pipes.Pump(Q=Quantity([0, 10, 20, 30], "L/s"), H=Quantity([40, 37, 28, 13], "m"))
            line.solve(pump=pump)
            line.plot_grade_lines()      # up 23.73 m at the pump, then down along the 120 m of pipe to 12 m

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._pipes_plot import grade_lines

        return grade_lines(self, ax)

    def steps(self) -> Steps:
        """How the solution is reached, as the lines of a ``%%kilojoule``
        cell that find it by hand::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            line.solve(Q=Quantity(18, "L/s"))
            print(line.steps().source)     # the lines themselves, to copy
            line.steps()                   # at the end of a cell: the energy balance, then the pipe's velocity,
                                           # Reynolds number, friction factor and loss, and the head, 19.13 m

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._pipes_steps import system_steps

        self._value("Q")
        return system_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        rows = [("flow rate", _tools.shown(self.Q)), ("head", _tools.shown(self.head)),
                ("head lost to friction and fittings", _tools.shown(self.head_loss))]
        for name, label in (("efficiency", "pump efficiency"), ("power", "shaft power"), ("NPSH_a", "NPSH available"),
                            ("NPSH_r", "NPSH required")):
            if self._has(name):
                rows.append((label, _tools.shown(self._solution[name])))
        if self._has("NPSH_a") and self._has("NPSH_r"):
            rows.append(("cavitates", "yes" if self.cavitates else "no"))
        return rows

    def _pipe_rows(self):
        """A row of numbers for each pipe: its name, flow rate (L/s),
        velocity (m/s), Reynolds number, friction factor, head loss (m)"""
        return [(pipe.name or str(index + 1),
                 *(float(self._solution[key].magnitude[index]) for key in ("Q_pipes", "V", "Re", "f", "h_pipes")))
                for index, (pipe, _, _) in enumerate(self._pipes)]

    def table(self) -> str:
        """The solution, as text to print: the system's values, then a
        line for each pipe::

            rho, mu = Quantity(998.2, "kg/m^3"), Quantity(1.002e-3, "Pa*s")      # water at 20 °C
            pipe = kj.pipes.Pipe(L=Quantity(120, "m"), D=Quantity(10, "cm"), roughness=Quantity(0.045, "mm"), K=4.5)
            line = kj.pipes.System(pipe, rho=rho, mu=mu, static_head=Quantity(12, "m"))
            line.solve(Q=Quantity(18, "L/s"))
            print(line.table())      # "flow rate = 18 L/s", "head = 19.131 m", ..., then the pipe's flow rate,
                                     # velocity, Reynolds number, friction factor and head loss
        """
        self._value("Q")
        lines = [repr(self)] + [f"{name} = {value}" for name, value in self._rows()]
        lines.append(f"{'pipe':<12} {'Q (L/s)':>10} {'V (m/s)':>9} {'Re':>10} {'f':>8} {'h_L (m)':>9}")
        for name, *values in self._pipe_rows():
            lines.append(f"{name:<12} {values[0]:>10.4g} {values[1]:>9.4g} {values[2]:>10.4g} {values[3]:>8.4g} "
                         f"{values[4]:>9.4g}")
        return "\n".join(lines)

    def _repr_html_(self):
        if self._solution is None:
            return f"<p>{self!r}</p>"
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        pipes = "".join("<tr><td>" + "</td><td>".join([name, *(f"{value:.4g}" for value in values)]) + "</td></tr>"
                        for name, *values in self._pipe_rows())
        heads = "".join(f"<th>{head}</th>" for head in ("pipe", "Q (L/s)", "V (m/s)", "Re", "f", "h<sub>L</sub> (m)"))
        return (f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"
                f"<table><thead><tr>{heads}</tr></thead><tbody>{pipes}</tbody></table>")

    def __repr__(self):
        how = {None: "not solved", "pump": "with a pump", "Q": "at a flow rate", "head": "at a head"}[self._asked]
        return f"System({len(self._pipes)} pipe{'s' if len(self._pipes) != 1 else ''}, {how})"


# ------------------------------------------------------------------- network


class Network:
    """Pipes that meet at junctions, with reservoirs that hold a head::

        net = kj.pipes.Network(rho=rho, mu=mu)
        net.reservoir("A", head=Quantity(60, "m"))
        net.junction("B", demand=Quantity(20, "L/s"))
        net.junction("C", demand=Quantity(35, "L/s"))
        net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
        net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
        net.pipe("B", "C", L=Quantity(500, "m"), D=Quantity(15, "cm"))
        net.solve()
        net.flows, net.heads

    At each junction the flows in and out balance, and around each loop
    the head losses add to zero. The heads at the junctions are the
    unknowns: each pipe's flow follows from the heads at its two ends,
    and the heads are found, by Newton's method, so that every junction
    balances.

    :param rho: the fluid's density
    :param mu: the fluid's dynamic viscosity
    """

    def __init__(self, *, rho: Any, mu: Any) -> None:
        self.rho, self.mu = _positive(rho, "kg/m^3", "the density"), _positive(mu, "Pa*s", "the viscosity")
        self._nodes = {}      # name -> {"head" or "demand", "elevation", "at"}
        self._links = []      # (name, from, to, Pipe)
        self._solution = None
        self._formulas = []

    @_once.builds
    def reservoir(self, name: str, head: Any, at: tuple | None = None) -> Network:
        """Add a reservoir, or any place whose head is held: its water
        surface's height, or a pressure head above a datum::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"))      # a tank whose water surface is 60 m above the datum

        :param name: its name
        :param head: the head it holds
        :param at: where to draw it in the plot, ``(x, y)``
        :returns: the network
        """
        self._add(name, {"head": _tools.with_units(head, "m", "a reservoir's head"), "at": at})
        return self

    @_once.builds
    def junction(self, name: str, demand: Any = None, elevation: Any = None, at: tuple | None = None) -> Network:
        """Add a junction, where pipes meet::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.junction("B", demand=Quantity(20, "L/s"))                                 # 20 L/s is drawn off at B
            net.junction("C", demand=Quantity(35, "L/s"), elevation=Quantity(10, "m"))    # C is 10 m up, for its pressure
            net.junction("D")                                                             # pipes only meet at D

        :param name: its name
        :param demand: the flow taken out of the network there (default:
            none); negative for a flow put in
        :param elevation: its height, for the pressure there
        :param at: where to draw it in the plot, ``(x, y)``
        :returns: the network
        """
        self._add(name, {"demand": Quantity(0, "m^3/s") if demand is None else _tools.with_units(demand, "m^3/s", "a demand"),
                         "elevation": None if elevation is None else _tools.with_units(elevation, "m", "an elevation"), "at": at})
        return self

    def _add(self, name, node):
        if name in self._nodes:
            raise ValueError(f"the network already has a place named {name!r}")
        self._nodes[str(name)] = node
        self._solution = None

    @_once.builds
    def pipe(self, start: str, end: str, *, L: Any, D: Any, roughness: Any = None, K: Any = 0.0,
             name: str | None = None, friction: str = "Churchill") -> Network:
        """Add a pipe between two places; its flow is counted positive
        from `start` to `end`::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"))
            net.junction("B", demand=Quantity(20, "L/s"))
            net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))                    # the pipe "A-B"
            net.pipe("A", "B", L=Quantity(650, "m"), D=Quantity(15, "cm"), name="bypass")     # a second one beside it
            net.solve().flows      # 16.1 L/s in "A-B" and 3.9 L/s in "bypass", both from A to B

        :param start: the name of the place it starts at
        :param end: the name of the place it ends at
        :param L: its length
        :param D: its inner diameter
        :param roughness: the roughness height of its wall (default: smooth)
        :param K: the loss coefficients of its fittings added up
        :param name: its name (default: the two places', ``"A-B"``)
        :param friction: where its friction factor is from,
            ``"Churchill"`` or ``"Colebrook"``, as for a :class:`Pipe`
        :returns: the network
        """
        for place in (start, end):
            if place not in self._nodes:
                raise ValueError(f"the network has no place named {place!r}: add it with reservoir() or junction() first")
        if start == end:
            raise ValueError("a pipe joins two places")
        name = name or f"{start}-{end}"
        if any(link[0] == name for link in self._links):
            raise ValueError(f"the network already has a pipe named {name!r}: give one of them name=")
        self._links.append((name, str(start), str(end), Pipe(L=L, D=D, roughness=roughness, K=K, name=name,
                                                           friction=friction)))
        self._solution = None
        return self

    def _solve(self, given):
        rho, mu = _tools.number(given["rho"], "kg/m^3"), _tools.number(given["mu"], "Pa*s")
        names = list(self._nodes)
        free = [name for name in names if "demand" in self._nodes[name]]
        fixed = {name: _tools.number(given[f"head_{name}"], "m") for name in names if "head" in self._nodes[name]}
        demand = np.array([_tools.number(given[f"demand_{name}"], "m^3/s") for name in free])
        numbers = [pipe._numbers(given, index) for index, (_, _, _, pipe) in enumerate(self._links)]

        def flows(heads):
            at = {**fixed, **dict(zip(free, heads))}
            found = []
            for index, (_, start, end, _) in enumerate(self._links):
                L, D, e, K, *factor = numbers[index]
                found.append(_flow_at(at[start] - at[end], L, D, e, K, rho, mu, *factor))
            return np.array(found)

        def unbalanced(heads):
            found = flows(heads)
            net = -demand.copy()
            for q, (_, start, end, _) in zip(found, self._links):
                if start in free:
                    net[free.index(start)] -= q
                if end in free:
                    net[free.index(end)] += q
            return net

        start = np.full(len(free), np.mean(list(fixed.values()))) - 0.01*np.arange(1, len(free) + 1)
        scale = max(float(np.abs(demand).max()) if len(demand) else 0.0, 1e-6)
        solution = scipy.optimize.root(lambda h: unbalanced(h)/scale, start, method="hybr", tol=1e-13)
        heads = solution.x
        left = float(np.abs(unbalanced(heads)).max()) if len(free) else 0.0
        if not solution.success and left > 1e-8*scale:
            raise ValueError("the network's heads couldn't be found: check that every junction is joined to a reservoir "
                             "by pipes")
        found = flows(heads)
        rows = np.array([_loss(q, *numbers[index][:4], rho, mu, *numbers[index][4:]) for index, q in enumerate(found)])
        at = {**fixed, **dict(zip(free, heads))}
        for (_, start, end, pipe), lost in zip(self._links, rows[:, 0]):
            _met(lost, at[start] - at[end], [pipe])
        result = {"flows": Quantity(found*1000, "L/s"), "heads": Quantity(np.array([at[name] for name in names]), "m"),
                  "losses": Quantity(rows[:, 0], "m"), "V": Quantity(rows[:, 1], "m/s"), "Re": Quantity(rows[:, 2], ""),
                  "f": Quantity(rows[:, 3], ""), "unbalanced": left/scale}
        pressures = np.full(len(names), _NAN)
        for index, name in enumerate(names):
            elevation = self._nodes[name].get("elevation")
            if elevation is not None:
                pressures[index] = rho*G*(at[name] - _tools.number(given[f"z_{name}"], "m"))/1000
        result["pressures"] = Quantity(pressures, "kPa")
        return result

    def solve(self) -> Network:
        """Find the flow in every pipe and the head at every junction::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"))
            net.junction("B", demand=Quantity(20, "L/s"))
            net.junction("C", demand=Quantity(35, "L/s"))
            net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
            net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
            net.pipe("B", "C", L=Quantity(500, "m"), D=Quantity(15, "cm"))
            net.solve().flows["B-C"]      # 10.9 L/s, from B to C

        :returns: the network, solved
        :raises ValueError: for a network with no reservoir, or a junction
            no pipe reaches
        """
        if not any("head" in node for node in self._nodes.values()):
            raise ValueError("a network needs one reservoir or more, a place whose head is known: reservoir(name, head=...)")
        if not self._links:
            raise ValueError("a network needs pipes: pipe(start, end, L=..., D=...)")
        reached = {place for _, start, end, _ in self._links for place in (start, end)}
        alone = [name for name in self._nodes if name not in reached]
        if alone:
            raise ValueError(f"no pipe reaches {', '.join(alone)}")
        given = {"rho": self.rho, "mu": self.mu}
        for name, node in self._nodes.items():
            if "head" in node:
                given[f"head_{name}"] = node["head"]
            else:
                given[f"demand_{name}"] = node["demand"]
                if node["elevation"] is not None:
                    given[f"z_{name}"] = node["elevation"]
        for index, (_, _, _, pipe) in enumerate(self._links):
            given.update({f"L{index}": pipe.L, f"D{index}": pipe.D, f"e{index}": pipe.roughness, f"K{index}": pipe.K})
        with _untracked():
            first = self._solve(given)
        pipes, reynolds = [pipe for *_, pipe in self._links], np.asarray(first["Re"].magnitude, dtype=float)
        _check_range(pipes, reynolds)
        _with_scatter(given, reynolds, pipes)
        self._solution = _tools.propagated(self._solve, given, what="the pipe network")
        self._formulas = _tools.used("fluids.node_continuity", "fluids.loop_head_balance", "fluids.head_loss",
                                     *dict.fromkeys(_FRICTION[pipe.friction] for pipe in pipes))
        from .references import _sources

        _sources.record_software("SciPy", "solving equations")
        return self

    def _solved(self):
        if self._solution is None:
            raise AttributeError("solve the network first: Network.solve()")
        return self._solution

    def _by(self, key, names):
        found = self._solved()[key]
        return {name: found[index] for index, name in enumerate(names)}

    @property
    def flows(self) -> dict[str, Quantity]:
        """The flow rate in each pipe, by the pipe's name: positive from
        the place it starts at to the place it ends at"""
        return self._by("flows", [link[0] for link in self._links])

    @property
    def heads(self) -> dict[str, Quantity]:
        """The head at each place, by its name"""
        return self._by("heads", list(self._nodes))

    @property
    def head_losses(self) -> dict[str, Quantity]:
        """The head lost in each pipe, with its flow's sign"""
        return self._by("losses", [link[0] for link in self._links])

    @property
    def velocities(self) -> dict[str, Quantity]:
        """The mean velocity in each pipe"""
        return self._by("V", [link[0] for link in self._links])

    @property
    def pressures(self) -> dict[str, Quantity]:
        """The gage pressure at each junction that was given an
        elevation: the head there above its height, as a pressure"""
        found = self._by("pressures", list(self._nodes))
        return {name: value for name, value in found.items() if not math.isnan(float(value.magnitude))}

    @property
    def unbalanced(self) -> float:
        """The largest flow left unbalanced at a junction, over the
        largest demand: how well the solution satisfies continuity"""
        return float(self._solved()["unbalanced"])

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution
        rests on, each with its source"""
        return list(self._formulas)

    def plot(self, ax: Any = None) -> Any:
        """Draw the network: its places where they were put (``at=``), or
        around a circle, and on each pipe an arrow the way its flow goes,
        with the flow rate::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"), at=(0, 1))
            net.junction("B", demand=Quantity(20, "L/s"), at=(2, 1))
            net.junction("C", demand=Quantity(35, "L/s"), at=(1, 0))
            net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
            net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
            net.pipe("B", "C", L=Quantity(500, "m"), D=Quantity(15, "cm"))
            net.solve().plot()      # A at the left, B at the right, C below; 30.9, 24.1 and 10.9 L/s on the pipes

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._pipes_plot import network

        return network(self, ax)

    def steps(self) -> Steps:
        """What was solved and how, with the flows and heads found and the
        balance they satisfy::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"))
            net.junction("B", demand=Quantity(20, "L/s"))
            net.junction("C", demand=Quantity(35, "L/s"))
            net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
            net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
            net.pipe("B", "C", L=Quantity(500, "m"), D=Quantity(15, "cm"))
            net.solve().steps()      # at the end of a cell: the balances, how the heads were found, the flows and
                                     # heads, and a check that pipe A-B loses the head between its ends

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._pipes_steps import network_steps

        self._solved()
        return network_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def table(self) -> str:
        """The solution, as text to print: a line for each pipe, then
        one for each place::

            net = kj.pipes.Network(rho=Quantity(998.2, "kg/m^3"), mu=Quantity(1.002e-3, "Pa*s"))      # water at 20 °C
            net.reservoir("A", head=Quantity(60, "m"))
            net.junction("B", demand=Quantity(20, "L/s"))
            net.junction("C", demand=Quantity(35, "L/s"))
            net.pipe("A", "B", L=Quantity(600, "m"), D=Quantity(25, "cm"))
            net.pipe("A", "C", L=Quantity(800, "m"), D=Quantity(20, "cm"))
            net.pipe("B", "C", L=Quantity(500, "m"), D=Quantity(15, "cm"))
            print(net.solve().table())      # pipe A-B: 30.9 L/s, 0.6295 m/s, 0.7907 m lost; ...; the head at B: 59.21 m
        """
        self._solved()
        lines = [repr(self), f"{'pipe':<12} {'Q (L/s)':>10} {'V (m/s)':>9} {'h_L (m)':>9}"]
        flows, losses, velocities = self.flows, self.head_losses, self.velocities
        for name, *_ in self._links:
            lines.append(f"{name:<12} {float(flows[name].magnitude):>10.4g} {float(velocities[name].magnitude):>9.4g} "
                         f"{float(losses[name].magnitude):>9.4g}")
        lines.append(f"{'place':<12} {'head (m)':>10}")
        lines += [f"{name:<12} {float(value.magnitude):>10.4g}" for name, value in self.heads.items()]
        return "\n".join(lines)

    def _repr_html_(self):
        if self._solution is None:
            return f"<p>{self!r}</p>"
        losses, velocities = self.head_losses, self.velocities
        pipes = "".join(f"<tr><td>{name}</td><td>{float(value.to('L/s').magnitude):.4g}</td>"
                        f"<td>{float(velocities[name].magnitude):.4g}</td><td>{float(losses[name].magnitude):.4g}</td></tr>"
                        for name, value in self.flows.items())
        places = "".join(f"<tr><td>{name}</td><td>{float(value.magnitude):.4g}</td></tr>" for name, value in self.heads.items())
        return (f"<table><caption>{self!r}</caption><thead><tr><th>pipe</th><th>Q (L/s)</th><th>V (m/s)</th>"
                f"<th>h<sub>L</sub> (m)</th></tr></thead><tbody>{pipes}</tbody></table>"
                f"<table><thead><tr><th>place</th><th>head (m)</th></tr></thead><tbody>{places}</tbody></table>")

    def __repr__(self):
        solved = "solved" if self._solution is not None else "not solved"
        places, pipes = len(self._nodes), len(self._links)
        return (f"Network({places} place{'s' if places != 1 else ''}, {pipes} pipe{'s' if pipes != 1 else ''}, "
                f"{solved})")


# ---------------------------------------------------------------------- bend


class Bend:
    """A bend, a reducer or a nozzle in a pipe, and the force the flow
    puts on it::

        bend = kj.pipes.Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"),
                             Q=Quantity(0.2, "m^3/s"), rho=rho, p_in=Quantity(150, "kPa"))
        bend.force, bend.direction, bend.F_x, bend.F_y
        bend.plot()

    The flow comes in along x and leaves turned through `angle`,
    counterclockwise, in a horizontal plane, so that weight has no part.
    The force follows from the momentum balance on the fluid in the
    bend: the pressure forces on its two ends and the momentum the flow
    brings in and carries out. Pressures are gage pressures, since the
    atmosphere presses on the outside of the bend all around.

    :param angle: the angle the flow is turned through; 0 for a reducer
        or a nozzle, 180 degrees for a return bend
    :param D_in: the diameter the flow comes in by
    :param Q: the volume flow rate
    :param rho: the fluid's density
    :param p_in: the gage pressure where the flow comes in
    :param D_out: the diameter it leaves by (default: the same)
    :param p_out: the gage pressure where it leaves; 0 for a nozzle that
        discharges to the atmosphere (default: from the energy balance
        between the two ends, with the loss `K`)
    :param K: the bend's loss coefficient, on the velocity head where the
        flow leaves (default: no loss)
    """

    def __init__(self, angle: Any, D_in: Any, Q: Any, rho: Any, p_in: Any, D_out: Any = None, p_out: Any = None,
                 K: Any = 0.0) -> None:
        given = {"theta": _tools.with_units(angle, "rad", "the angle"), "D_1": _positive(D_in, "m", "the diameter in"),
                 "Q": _positive(Q, "m^3/s", "the flow rate"), "rho": _positive(rho, "kg/m^3", "the density"),
                 "p_1": _tools.with_units(p_in, "Pa", "the pressure in"), "K": _tools.with_units(K, "", "the loss coefficient")}
        given["D_2"] = given["D_1"] if D_out is None else _positive(D_out, "m", "the diameter out")
        if p_out is not None:
            given["p_2"] = _tools.with_units(p_out, "Pa", "the pressure out")
        if _tools.number(given["K"], "") < 0:
            raise ValueError("the loss coefficient can't be negative")
        self._given = given
        #: whether the pressure where the flow leaves was given, and not found from the energy balance
        self.p_out_given = p_out is not None
        self._solution = _tools.propagated(self._solve, given, what="the force on the bend")
        names = ["fluids.pipe_bend_force_x", "fluids.pipe_bend_force_y"] + ([] if self.p_out_given else ["fluids.bernoulli"])
        self._formulas = _tools.used(*names)

    @staticmethod
    def _solve(given: dict) -> dict:
        theta, D_1, D_2, Q, rho, p_1, K = (_tools.number(given[name], units) for name, units in (
            ("theta", "rad"), ("D_1", "m"), ("D_2", "m"), ("Q", "m^3/s"), ("rho", "kg/m^3"), ("p_1", "Pa"), ("K", "")))
        A_1, A_2 = math.pi*D_1**2/4, math.pi*D_2**2/4
        V_1, V_2 = Q/A_1, Q/A_2
        p_2 = _tools.number(given["p_2"], "Pa") if "p_2" in given else p_1 + rho*(V_1**2 - V_2**2)/2 - K*rho*V_2**2/2
        out = p_2*A_2 + rho*Q*V_2
        F_x = p_1*A_1 + rho*Q*V_1 - out*math.cos(theta)
        F_y = -out*math.sin(theta)
        # a component that is only rounding, such as the sine of a half turn, is none
        scale = abs(p_1*A_1) + abs(out) + rho*Q*(V_1 + V_2)
        F_x, F_y = (0.0 if abs(part) < 1e-12*scale else part for part in (F_x, F_y))
        return {"V_in": _q(V_1, "m/s"), "V_out": _q(V_2, "m/s"), "p_out": _q(p_2/1000, "kPa"), "F_x": _q(F_x/1000, "kN"),
                "F_y": _q(F_y/1000, "kN"), "force": _q(math.hypot(F_x, F_y)/1000, "kN"),
                "direction": _q(math.degrees(math.atan2(F_y, F_x)), "deg")}

    @property
    def V_in(self) -> Quantity:
        """The mean velocity where the flow comes in"""
        return self._solution["V_in"]

    @property
    def V_out(self) -> Quantity:
        """The mean velocity where the flow leaves"""
        return self._solution["V_out"]

    @property
    def p_out(self) -> Quantity:
        """The gage pressure where the flow leaves"""
        return self._solution["p_out"]

    @property
    def F_x(self) -> Quantity:
        """The force of the fluid on the bend along x, the way the flow
        comes in"""
        return self._solution["F_x"]

    @property
    def F_y(self) -> Quantity:
        """The force of the fluid on the bend along y, a quarter turn
        counterclockwise from x"""
        return self._solution["F_y"]

    @property
    def force(self) -> Quantity:
        """The size of the force of the fluid on the bend; its supports,
        or the bolts of its flanges, hold it with the opposite force"""
        return self._solution["force"]

    @property
    def direction(self) -> Quantity:
        """The direction of that force, counterclockwise from x"""
        return self._solution["direction"]

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the force
        rests on, each with its source"""
        return list(self._formulas)

    def plot(self, ax: Any = None) -> Any:
        """Draw the bend with the flow through it and the force on it::

            rho = Quantity(998.2, "kg/m^3")      # water at 20 °C
            bend = kj.pipes.Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"),
                                 Q=Quantity(0.2, "m^3/s"), rho=rho, p_in=Quantity(150, "kPa"))
            bend.plot()      # the velocity and the pressure at each end, and an arrow for the 12.44 kN on the bend

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :returns: the Matplotlib axes
        """
        from ._pipes_plot import bend

        return bend(self, ax)

    def steps(self) -> Steps:
        """How the force is worked out, as the lines of a
        ``%%kilojoule`` cell::

            rho = Quantity(998.2, "kg/m^3")      # water at 20 °C
            bend = kj.pipes.Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"),
                                 Q=Quantity(0.2, "m^3/s"), rho=rho, p_in=Quantity(150, "kPa"))
            print(bend.steps().source)     # the lines themselves, to copy
            bend.steps()                   # at the end of a cell: the two velocities, the pressure where the flow
                                           # leaves, 133.8 kPa, then F_x = 11.17 kN and F_y = -5.47 kN

        :returns: the steps; ``.source`` has the lines, to copy
        """
        from ._pipes_steps import bend_steps

        return bend_steps(self)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)

    def _rows(self):
        return [(label, _tools.shown(self._solution[name])) for name, label in (
            ("V_in", "velocity in"), ("V_out", "velocity out"), ("p_out", "pressure out"), ("F_x", "force along x"),
            ("F_y", "force along y"), ("force", "force on the bend"), ("direction", "its direction, from x"))]

    def table(self) -> str:
        """The results, as text to print::

            rho = Quantity(998.2, "kg/m^3")      # water at 20 °C
            bend = kj.pipes.Bend(angle=Quantity(90, "deg"), D_in=Quantity(30, "cm"), D_out=Quantity(20, "cm"),
                                 Q=Quantity(0.2, "m^3/s"), rho=rho, p_in=Quantity(150, "kPa"))
            print(bend.table())      # "velocity in = 2.8294 m/s", ..., "force on the bend = 12.437 kN", ...

        :returns: a line that names the bend, then a line for each result
        """
        return "\n".join([repr(self)] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self!r}</caption><tbody>{rows}</tbody></table>"

    def __repr__(self):
        angle = _tools.number(self._given["theta"], "deg")
        return f"Bend({angle:.4g} deg, {_tools.said(self._given['D_1'])} to {_tools.said(self._given['D_2'])})"
