"""Heat exchangers, sized and rated: ``kj.exchangers.HeatExchanger``

A :class:`HeatExchanger` has a flow arrangement, a hot stream and a cold
stream. Give each stream what is known of it, then one more fact about
the exchanger (its ``UA``, its effectiveness, its heat rate, a stream's
outlet, or the closest the two temperatures may come), and
:meth:`~HeatExchanger.solve` finds the rest. ::

    hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
    hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
    hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
    hx.solve(UA=Quantity(9, "kW/K"))
    hx.q, hx.effectiveness, hx.F, hx.hot.T_out, hx.cold.T_out

A stream is called to say what it is, and has its results once the
exchanger is solved. It is a heat capacity rate that stays the same
(``C``, or ``m_dot`` and ``c_p``), a fluid that condenses or boils at one
temperature (``T``), or a fluid whose properties kiloJoule looks up along
the way (``fluid=``, with ``m_dot`` and ``p``), which may change phase
part of the way through: ::

    water, r134a = kj.realfluid.Properties("Water"), kj.realfluid.Properties("R134a")
    condenser = kj.exchangers.HeatExchanger("counterflow")
    condenser.hot(fluid=r134a, m_dot=Quantity(0.05, "kg/s"), p=Quantity(1, "MPa"), T_in=Quantity(70, "degC"))
    condenser.cold(fluid=water, m_dot=Quantity(0.4, "kg/s"), p=Quantity(1, "atm"), T_in=Quantity(20, "degC"))
    condenser.solve(pinch=Quantity(3, "delta_degC"))
    condenser.UA, condenser.zones, condenser.plot()

An input with units is given as a quantity, as a formula's is: a plain
number for one is an error, not a guess at its units. Ratios and counts
(an effectiveness, a number of transfer units, a relative humidity) are
plain numbers.

The arrangements are counterflow, parallel flow, cross flow (neither
fluid mixed, both, or one) and shell and tube: a one-pass shell (TEMA E),
split flow (G), double split flow (H) or divided flow (J), with one or
more tube passes, and several shells in series. For a shell the energy
balances of the shell fluid and of every tube pass are solved exactly;
cross flow uses its exact series. A fluid with looked-up properties needs
counterflow or parallel flow, where the two temperatures are followed
from end to end.

:func:`arrangement_effectiveness`, :func:`transfer_units` and
:func:`correction_factor` give an arrangement's P-NTU relation, its
inverse and its LMTD correction factor without building an exchanger.
A counterflow regenerator's periodic operation and a counterflow
exchanger whose wall conducts heat along its length are formulas of
:mod:`kilojoule.formulas`: ``periodic_regenerator_effectiveness`` and
``conducting_wall_effectiveness``.

:class:`CoolingTower` cools water with air by evaporation, by Merkel's
method, and :class:`CoolingCoil` cools and dries air with a coolant.
:class:`EvaporativeCooler` is a coil wetted by sprayed water in rising
air, which condenses or cools the fluid in its tubes, and
:class:`EnthalpyWheel` a wheel that passes heat and moisture between a
building's supply air and its exhaust air. Their streams are called and
read as an exchanger's are: ``tower.water(...)``, then
``tower.water.T_out``.

An exchanger in service has deposits on its surfaces: ``fouling=`` in
:meth:`~HeatExchanger.solve` adds their resistance to the clean
exchanger's, and the solved exchanger says what they cost it. A
:class:`Passage` is the tubes or channels a stream goes through, for
its pressure drop and the power to pump it.

Each of these, once solved, is a design point. ``off_design`` solves it
again at the same size as one input changes (a flow rate, an inlet
temperature, the air's wet-bulb temperature), and gives the results as an
:class:`OffDesign`: arrays, a table and a plot. ::

    curves = hx.off_design("cold", m_dot=Quantity([0.5, 1.0, 1.5, 2.0], "kg/s"))
    curves["q"], curves["hot.T_out"]
    curves.plot("hot.T_out", "cold.T_out")

The uncertainty of what a tool is given, and of the properties it looks
up, is followed into each of its results, which its tables show. ::

    hx.solve(UA=Quantity(9, "kW/K", uncertainty=1.8))
    hx.q.to("kW")           # (356 ± 14) kW

Every relation used here is a formula of :mod:`kilojoule.formulas` too, with
its source. A solved exchanger names the ones it used (``hx.formulas``),
and they are listed by ``kj.Sources()`` as a formula's are when a notebook
evaluates it.
"""

from __future__ import annotations

import functools
import inspect
import logging
import math

import numpy as np

from . import _tools
from ._lazy import scipy
from ._uncertainty import _core as _uncertainty
from .formulas import _exchangers
from .formulas._exchangers import _MAX_PASSES, _Network
from .formulas._exchangers import _SATURATED as SATURATED
from .formulas._exchangers import _divided_flow_network as _divided_flow_shell
from .formulas._exchangers import _one_pass_network as _one_pass_shell
from .references import _libraries, _sources
from .units import Quantity
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from .display._steps import Steps
    from .formulas import Formula

logger = logging.getLogger(__name__)

__all__ = ["ARRANGEMENTS", "CoolingCoil", "CoolingTower", "EnthalpyWheel", "EvaporativeCooler", "HeatExchanger", "OffDesign",
           "Passage", "AirStream", "Coolant", "SprayWater", "Stream", "TowerWater", "TubeFluid",
           "arrangement_effectiveness", "correction_factor", "transfer_units"]

#: the flow arrangements, by name
ARRANGEMENTS = ("counterflow", "parallel flow", "cross flow", "shell and tube")

#: the shells of a shell-and-tube exchanger, by TEMA letter
SHELLS = {"E": "one pass", "G": "split flow", "H": "double split flow", "J": "divided flow"}


def _needs_units(value, units, what):
    """Refuse a plain number for an input that has units, as a formula does"""
    raise TypeError(f"{what} has units, so it's given as a quantity (in {units}, or anything that converts), "
                    f"not the number {value!r}")


def _magnitude(value, units, what):
    """The quantity `value` as a float in `units`; for a ratio or a count,
    whose `units` are empty, a plain number too"""
    if hasattr(value, "to"):
        try:
            return float(value.to(units).magnitude)
        except Exception as error:
            raise ValueError(f"{what} must be in {units or 'no units'} or units that convert ({error})") from None
    if units:
        _needs_units(value, units, what)
    return float(value)


def _temperature(value, what):
    """An absolute temperature in K"""
    if not hasattr(value, "to"):
        _needs_units(value, "K", what)
    try:
        T = float(value.to("K").magnitude)
    except Exception as error:
        raise ValueError(f"{what} must be a temperature ({error})") from None
    if T <= 0:
        raise ValueError(f"{what} must be above absolute zero")
    return T


def _difference(value, what):
    """A temperature difference in K"""
    if not hasattr(value, "to"):
        _needs_units(value, "delta_degC", what)
    for units in ("delta_degC", "K"):
        try:
            return float(value.to(units).magnitude)
        except Exception:
            continue
    raise ValueError(f"{what} must be a temperature difference")


def _flow_rate(value, what):
    """A mass flow rate in kg/s, above 0"""
    flow = _magnitude(value, "kg/s", what)
    if not flow > 0:
        raise ValueError(f"{what} must be positive")
    return flow


# ------------------------------------------------------ results, and their uncertainty

class _result(property):
    """A result of a tool, or of one of its streams

    The method gives it as it follows from the solution's numbers. Read,
    it has the uncertainty too that what the tool was given and what it
    looked up give it (:meth:`_Tool._uncertain`).
    """

    def __set_name__(self, owner, name):
        super().__set_name__(owner, name)
        self._name = name

    def __get__(self, holder, owner=None):
        if holder is None:
            return self
        with _uncertainty.untracked():
            value = super().__get__(holder, owner)
        return holder._uncertain(self._name, value)


@functools.lru_cache(maxsize=None)
def _result_names(kind):
    """The names of the results a class has"""
    return [name for name in dir(kind) if isinstance(inspect.getattr_static(kind, name), _result)]


def _blank(value):
    """`value` with nan for each of its numbers"""
    if isinstance(value, dict):
        return {key: _blank(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_blank(item) for item in value]
    return Quantity(value.magnitude*math.nan, value.units) if hasattr(value, "units") else value


def _laid_out(value):
    """The shapes of the numbers in a result"""
    return [np.shape(getattr(one, "magnitude", one)) for one in _uncertainty._leaves(value)]


class _Tool:
    """What the tools share: the uncertainty of their results

    A tool finds its solution with plain numbers. When a result is first
    read, the tool is solved again with each uncertain value it was given
    raised and lowered by its uncertainty, and with the properties it
    looks up raised and lowered by their sources' (:func:`._tools.followed`).
    That gives the uncertainty of all its results, which are kept.
    """

    _STREAMS = ()
    _solution = None    # the numbers it found, once it's solved
    _asked_for = None   # what solve() was given
    _kept = {}          # its results with their uncertainty: those of what it was given, and those of its solution

    def _takes_long(self):
        """Whether solving it takes looking many properties up, or a
        differential equation: its uncertainty is then one of the slow ones,
        which ``uncertainty.slow`` turns off"""
        return False

    def _again(self, given):
        """Another like it, from `given`: what it was made with, what its
        streams were given, and what solve() was, if it's to be solved"""
        other = type(self)(**given["made"])
        for name in self._STREAMS:
            if name in given:
                getattr(other, name)(**given[name])
        return other.solve(**given["solve"]) if "solve" in given else other

    def _results(self):
        """Every result it has, by name, a stream's with the stream in front"""
        found = {}
        not_there = (AttributeError, RuntimeError)      # not one of this solution's, or not solved yet
        if self._solution is None:
            not_there += TypeError,                     # a stream that hasn't been said
        for holder, before in [(self, ""), *((getattr(self, name), f"{name}.") for name in self._STREAMS)]:
            for name in _result_names(type(holder)):
                try:
                    value = getattr(holder, name)
                except not_there:
                    continue
                if value is not None:
                    found[before + name] = value
        return found

    def _followed(self, solved):
        """Its results with their uncertainty, kept from the last time if
        nothing has changed: all of them, or those there are before it is
        solved, a stream's state as it enters for one"""
        streams = {name: getattr(self, name) for name in self._STREAMS}
        given = {"made": self._made, **{name: stream._arguments | stream._outlet_given for name, stream in streams.items()
                                        if stream._arguments is not None}}
        depends_on = [stream._arguments for stream in streams.values()] + [self._solution if solved else None]
        settings = _uncertainty.correlations(), _uncertainty.drawing()
        kept = self._kept.get(solved)
        if kept is not None and kept[1] == settings and all(one is other for one, other in zip(kept[0], depends_on)):
            return kept[2]
        if solved:
            given["solve"] = self._asked_for
        first = {}

        def solve(given):
            found = self._again(given)._results()
            first.update({} if first else found)
            # a result laid out another way, an exchanger with one more zone, says nothing of this one's
            return {name: found[name] if _laid_out(found.get(name)) == _laid_out(value) else _blank(value)
                    for name, value in first.items()}
        found = _tools.followed(solve, given, what=self._NOUN)
        self._kept = {**self._kept, solved: (depends_on, settings, found)}
        return found

    def _uncertain(self, name, value):
        """`value`, the result `name`, with its uncertainty"""
        if value is None or not _uncertainty.tracking():
            return value
        before = self._followed(solved=False)
        if name in before:
            return before[name]
        if self._solution is None or (self._takes_long() and not _uncertainty.slow()):
            return value
        return self._followed(solved=True).get(name, value)


# ------------------------------------------------- exact shell arrangements

def _split_flow_shell(NTU, R, passes, cells=2):
    """The shell fluid enters at the middle of a long baffle, runs to its
    ends on one side and back on the other. `cells` half-lengths: two for
    split flow, four for double split flow, each with an equal share of
    the shell fluid. One tube pass has half its tubes on each side of the
    baffle; with two, the tube fluid enters on the side the shell fluid
    leaves from."""
    net = _Network()
    C_shell, UA = 1/cells, NTU/(2*cells)
    C_tube = 1/R/2 if passes == 1 else 1/R
    zones = []
    for k in range(cells):
        outward = -1 if k % 2 == 0 else 1
        tubes = (1, 1) if passes == 1 else (-1, 1)        # above the baffle, below it
        # streams: shell above the baffle, shell below it, tubes above, tubes below
        zones.append(net.zone([(C_shell, outward), (C_shell, -outward), (C_tube, tubes[0]), (C_tube, tubes[1])],
                              {(0, 2): UA, (1, 3): UA}))
        net.inlet((zones[-1], 0), 1.0)
        net.inlet((zones[-1], 1), [(1.0, (zones[-1], 0))])
    net.inlet((zones[0], 3), 0.0)
    for a, b in zip(zones, zones[1:]):
        net.inlet((b, 3), [(1.0, (a, 3))])
    if passes == 1:
        net.inlet((zones[0], 2), 0.0)
        for a, b in zip(zones, zones[1:]):
            net.inlet((b, 2), [(1.0, (a, 2))])
    else:
        net.inlet((zones[-1], 2), [(1.0, (zones[-1], 3))])
        for a, b in zip(zones[::-1], zones[-2::-1]):
            net.inlet((b, 2), [(1.0, (a, 2))])
    net.solve()
    return 1 - sum(net.out(zone, 1) for zone in zones)/cells


def _shell(shell, passes, NTU, R):
    """The shell fluid's temperature effectiveness in one shell"""
    if shell == "E" and passes == 1:
        return _counterflow(NTU, R)
    if shell in ("G", "H") and passes not in (1, 2):
        raise ValueError(f"a {SHELLS[shell]} shell ({shell}) is solved for one or two tube passes, not {passes}")
    if passes > _MAX_PASSES:
        raise ValueError(f"a shell is solved for up to {_MAX_PASSES} tube passes, not {passes}")
    NTU = min(NTU, SATURATED/max(1.0, R))
    if shell == "E":
        return _one_pass_shell(NTU, R, passes)
    if shell == "J":
        return _divided_flow_shell(NTU, R, passes)
    return _split_flow_shell(NTU, R, passes, cells=2 if shell == "G" else 4)


# ---------------------------------------------------------------- sources

def _used(*names):
    """The library's formulas by these names, each noted as used so that
    ``kj.Sources()`` lists its sources, as when a notebook evaluates it"""
    from . import formulas

    found = []
    for name in names:
        formula = formulas.get(name)
        _sources.record_formula(formula)
        for case in formula.cases or (None,):
            _libraries.note_functions(formula._functions_of(case))
        found.append(formula)
    return found


def _root(function, low, high, **tolerances):
    """Where `function` is zero between `low` and `high`"""
    found = float(scipy.optimize.brentq(function, low, high, **tolerances))
    _sources.record_software("SciPy", "solving equations")
    return found


# ------------------------------------------------------- P-NTU relations

def _counterflow(NTU, R):
    if abs(R - 1) < 1e-12:
        return NTU/(1 + NTU)
    grow = math.exp(-NTU*(1 - R)) if NTU*(R - 1) < 700 else math.inf
    return 1/R if math.isinf(grow) else (1 - grow)/(1 - R*grow)


def _in_series(P, R, n):
    """n alike in series, the two fluids in overall counterflow"""
    if n == 1:
        return P
    if abs(R - 1) < 1e-12:
        return n*P/(1 + (n - 1)*P)
    X = ((1 - P*R)/(1 - P))**n
    return (X - 1)/(X - R)


class _Arrangement:
    """A flow arrangement and its options, checked once"""

    def __init__(self, name, mixed="neither", shell="E", tube_passes=2, shells=1):
        if name not in ARRANGEMENTS:
            raise ValueError(f"no flow arrangement {name!r}; the arrangements are {', '.join(ARRANGEMENTS)}")
        if mixed not in ("neither", "both", "1", "2"):
            raise ValueError("mixed says which fluids of a cross-flow exchanger are mixed: 'neither', 'both', "
                             "or one of the two")
        shell = str(shell).upper()
        if shell not in SHELLS:
            raise ValueError(f"no shell {shell!r}; the shells are " + ", ".join(f"{k} ({v})" for k, v in SHELLS.items()))
        if int(tube_passes) != tube_passes or tube_passes < 1:
            raise ValueError("tube_passes is a whole number, 1 or more")
        if int(shells) != shells or shells < 1:
            raise ValueError("shells is a whole number, 1 or more")
        self.name, self.mixed, self.shell = name, mixed, shell
        self.tube_passes, self.shells = int(tube_passes), int(shells)
        if name == "shell and tube":
            _shell(shell, self.tube_passes, 1.0, 1.0)       # an arrangement that isn't solved says so now

    def P(self, NTU, R):
        """Fluid 1's temperature effectiveness: the shell fluid's, or in
        cross flow with one fluid mixed the fluid the option names"""
        if NTU <= 0:
            return 0.0
        if R <= 1e-12:
            return -math.expm1(-NTU)
        if self.name == "counterflow":
            return _counterflow(NTU, R)
        if self.name == "parallel flow":
            return -math.expm1(-NTU*(1 + R))/(1 + R)
        if self.name == "cross flow":
            if self.mixed == "neither":
                return float(_exchangers.cross_flow_unmixed(NTU, R))
            if self.mixed == "both":
                return 1/(1/-math.expm1(-NTU) + R/-math.expm1(-R*NTU) - 1/NTU)
            if self.mixed == "1":
                return -math.expm1(math.expm1(-R*NTU)/R)
            return -math.expm1(R*math.expm1(-NTU))/R
        return _in_series(_shell(self.shell, self.tube_passes, NTU/self.shells, R), R, self.shells)

    def NTU(self, P, R):
        """The smallest number of transfer units that gives fluid 1 the
        temperature effectiveness `P`"""
        if P <= 0:
            return 0.0
        if P >= 1 or P*R >= 1:
            raise ValueError(f"a temperature effectiveness of {P:.4g} with a heat capacity rate ratio of {R:.4g} "
                             "would take one fluid past the other's inlet temperature")
        grid = np.logspace(-4, 4, 81)
        # none does it with fewer transfer units than counterflow, so the search starts at the size that would take
        least = P/(1 - P) if abs(R - 1) < 1e-9 else math.log((1 - R*P)/(1 - P))/(1 - R)
        for k in range(max(int(np.searchsorted(grid, least)) - 2, 0), len(grid)):
            value = self.P(grid[k], R)
            if value >= P:              # the first size that reaches it
                break
        else:
            most = max(self.P(N, R) for N in grid)
            raise ValueError(f"{self.describe()} can't reach a temperature effectiveness of {P:.4g} at a heat "
                             f"capacity rate ratio of {R:.4g}: the most it reaches is {most:.4g}")
        if k == 0:
            return P*grid[0]/value
        return _root(lambda N: self.P(N, R) - P, grid[k - 1], grid[k], xtol=1e-14, rtol=1e-12)

    def formulas(self, R):
        """The names of the library's formulas for this arrangement at the
        heat capacity rate ratio `R` (fluid 1's over fluid 2's)"""
        HT = "heat_transfer."
        if R <= 1e-12 or math.isinf(R):
            return [HT + "single_stream_effectiveness"]     # one fluid at one temperature: any arrangement
        if self.name == "counterflow":
            return [HT + "counterflow_effectiveness"]
        if self.name == "parallel flow":
            return [HT + "parallel_flow_effectiveness"]
        if self.name == "cross flow":
            if self.mixed == "neither":
                return [HT + "cross_flow_unmixed_series_effectiveness"]
            if self.mixed == "both":
                return [HT + "cross_flow_both_mixed_effectiveness"]
            larger_mixed = (R >= 1) == (self.mixed == "1")  # the mixed fluid has the larger heat capacity rate
            return [HT + ("cross_flow_cmax_mixed_effectiveness" if larger_mixed else "cross_flow_cmin_mixed_effectiveness")]
        if self.shell == "E":
            one = {1: "counterflow_effectiveness", 2: "shell_and_tube_effectiveness",
                   3: "three_tube_pass_shell_effectiveness",
                   4: "four_tube_pass_shell_effectiveness"}.get(self.tube_passes, "tube_passes_shell_effectiveness")
        elif self.shell == "J":
            one = ("divided_flow_shell_effectiveness" if self.tube_passes in (1, 2, 4)
                   else "tube_passes_divided_flow_shell_effectiveness")
        else:
            one = "split_flow_shell_effectiveness" if self.shell == "G" else "double_split_flow_shell_effectiveness"
        return [HT + one] + ([HT + "multiple_shell_pass_effectiveness"] if self.shells > 1 else [])

    def describe(self):
        if self.name == "cross flow":
            mixed = {"neither": "neither fluid mixed", "both": "both fluids mixed",
                     "1": "one fluid mixed", "2": "one fluid mixed"}[self.mixed]
            return f"cross flow, {mixed}"
        if self.name == "shell and tube":
            shells = "" if self.shells == 1 else f"{self.shells} shells in series, each "
            passes = "1 tube pass" if self.tube_passes == 1 else f"{self.tube_passes} tube passes"
            return f"shell and tube, {shells}{SHELLS[self.shell]} ({self.shell}) with {passes}"
        return self.name


def _number(value, what):
    return _magnitude(value, "", what)


def _fluid_option(mixed):
    try:
        return {"neither": "neither", "both": "both", "fluid 1": "1", "fluid 2": "2", "1": "1", "2": "2"}[str(mixed)]
    except KeyError:
        raise ValueError("mixed is 'neither', 'both', 'fluid 1' or 'fluid 2'") from None


def arrangement_effectiveness(arrangement: str, NTU_1: Quantity | float, R_1: Quantity | float, *,
                              mixed: str = "neither", shell: str = "E", tube_passes: int = 2,
                              shells: int = 1) -> Quantity | float:
    """One fluid's temperature effectiveness in a flow arrangement: its
    temperature change over the difference between the two inlet
    temperatures

    Fluid 1 is the shell fluid of a shell-and-tube exchanger, and either
    fluid of the others. Oil in a shell with two tube passes has 2
    transfer units and 0.8 of the heat capacity rate of the water in the
    tubes. It enters at 150 °C, and the water at 20 °C::

        P_1 = kj.exchangers.arrangement_effectiveness("shell and tube", 2.0, 0.8, shell="E", tube_passes=2)
        P_1                                 # 0.607
        T_out = 150 - P_1*(150 - 20)        # the oil leaves at 71.1 °C
        kj.exchangers.arrangement_effectiveness("counterflow", 2.0, 0.8)    # 0.711 in counterflow

    :param arrangement: ``"counterflow"``, ``"parallel flow"``, ``"cross flow"``
        or ``"shell and tube"``
    :param NTU_1: fluid 1's number of transfer units, U A/C_1
    :param R_1: fluid 1's heat capacity rate over fluid 2's, C_1/C_2
    :param mixed: for cross flow, the fluids that are mixed: ``"neither"``,
        ``"both"``, ``"fluid 1"`` or ``"fluid 2"``
    :param shell: for shell and tube, the shell's TEMA letter: ``"E"`` (one
        pass), ``"G"`` (split flow), ``"H"`` (double split flow) or ``"J"``
        (divided flow)
    :param tube_passes: for shell and tube, how many tube passes each shell has
    :param shells: for shell and tube, how many shells in series, the two
        fluids in overall counterflow
    :returns: P_1, between 0 and 1; with its uncertainty where `NTU_1` or `R_1` has one
    """
    spec = _Arrangement(arrangement, _fluid_option(mixed), shell, tube_passes, shells)
    NTU, R = _number(NTU_1, "NTU_1"), _number(R_1, "R_1")
    _used(*spec.formulas(R))
    return _tools.propagated(lambda NTU, R: spec.P(_number(NTU, "NTU_1"), _number(R, "R_1")), NTU_1, R_1,
                             what="the effectiveness", result=spec.P(NTU, R))


def transfer_units(arrangement: str, P_1: Quantity | float, R_1: Quantity | float, *, mixed: str = "neither",
                   shell: str = "E", tube_passes: int = 2, shells: int = 1) -> Quantity | float:
    """The number of transfer units a flow arrangement needs for a
    temperature effectiveness: :func:`arrangement_effectiveness`, inverted

    Where two sizes give the same effectiveness (cross flow with both
    fluids mixed, past its peak), it is the smaller. The size a cross-flow
    exchanger needs for a fluid with 0.8 of the other's heat capacity rate
    to change by 0.6 of the difference between the two inlet temperatures::

        NTU_1 = kj.exchangers.transfer_units("cross flow", 0.6, 0.8)    # 1.514
        UA = NTU_1*Quantity(4.2, "kW/K")    # 6.36 kW/K, when that fluid's heat capacity rate is 4.2 kW/K

    :param arrangement: the flow arrangement, as for :func:`arrangement_effectiveness`
    :param P_1: fluid 1's temperature effectiveness
    :param R_1: fluid 1's heat capacity rate over fluid 2's
    :param mixed: for cross flow, the fluids that are mixed
    :param shell: for shell and tube, the shell's TEMA letter
    :param tube_passes: for shell and tube, how many tube passes each shell has
    :param shells: for shell and tube, how many shells in series
    :returns: NTU_1 = U A/C_1; with its uncertainty where `P_1` or `R_1` has one
    :raises ValueError: when the arrangement can't reach `P_1` at any size
    """
    spec = _Arrangement(arrangement, _fluid_option(mixed), shell, tube_passes, shells)
    P, R = _number(P_1, "P_1"), _number(R_1, "R_1")
    _used(*spec.formulas(R))
    return _tools.propagated(lambda P, R: spec.NTU(_number(P, "P_1"), _number(R, "R_1")), P_1, R_1,
                             what="the number of transfer units", result=spec.NTU(P, R))


def _correction(P, R, NTU):
    if P <= 0 or NTU <= 0:
        return 1.0
    counter = P/(1 - P) if abs(R - 1) < 1e-9 else math.log((1 - R*P)/(1 - P))/(1 - R)
    return counter/NTU


def correction_factor(arrangement: str, P_1: Quantity | float, R_1: Quantity | float, *, mixed: str = "neither",
                      shell: str = "E", tube_passes: int = 2, shells: int = 1) -> Quantity | float:
    """The LMTD correction factor F of a flow arrangement: the transfer
    units counterflow needs for the same duty, over the number this
    arrangement needs

    A shell with two tube passes cools its shell fluid from 150 °C to
    80 °C with a tube fluid that enters at 20 °C. Their heat capacity
    rates are 4.2 kW/K and 6.27 kW/K::

        P_1 = (150 - 80)/(150 - 20)         # 0.538
        F = kj.exchangers.correction_factor("shell and tube", P_1, 4.2/6.27, shell="E", tube_passes=2)
        F                                   # 0.879

    :param arrangement: the flow arrangement, as for :func:`arrangement_effectiveness`
    :param P_1: fluid 1's temperature effectiveness
    :param R_1: fluid 1's heat capacity rate over fluid 2's
    :param mixed: for cross flow, the fluids that are mixed
    :param shell: for shell and tube, the shell's TEMA letter
    :param tube_passes: for shell and tube, how many tube passes each shell has
    :param shells: for shell and tube, how many shells in series
    :returns: F, 1 for counterflow and less for the others; with its uncertainty where `P_1` or `R_1` has one
    :raises ValueError: when the arrangement can't reach `P_1` at any size
    """
    spec = _Arrangement(arrangement, _fluid_option(mixed), shell, tube_passes, shells)
    P, R = _number(P_1, "P_1"), _number(R_1, "R_1")
    _used(*spec.formulas(R), "heat_transfer.lmtd_correction_from_ntu")

    def factor(P, R):
        P, R = _number(P, "P_1"), _number(R, "R_1")
        return _correction(P, R, spec.NTU(P, R))
    return _tools.propagated(factor, P_1, R_1, what="the correction factor", result=_correction(P, R, spec.NTU(P, R)))


# -------------------------------------------------------------------- steps

#: the relations written with an effectiveness, NTU and C_r on the smaller heat capacity rate
_ON_SMALLER = frozenset({"counterflow_effectiveness", "parallel_flow_effectiveness", "cross_flow_unmixed_series_effectiveness",
                         "cross_flow_both_mixed_effectiveness", "cross_flow_cmax_mixed_effectiveness",
                         "cross_flow_cmin_mixed_effectiveness", "single_stream_effectiveness"})

_PASSES = {1: "one", 2: "two", 4: "four"}


def _scaled(value, unit):
    """`unit`, with a kilo in front for a value of 1000 or more of it"""
    return f"k{unit}" if abs(value) >= 1000 else unit


def _difference_units(temperature):
    """The units of a difference of temperatures given in `temperature`'s"""
    for scale, difference in (("degC", "delta_degC"), ("degF", "delta_degF"), ("degR", "degR")):
        if temperature.units == Quantity(1, scale).units:
            return difference
    return "K"


def _results(rows):
    """A Markdown table of results, as a line of the steps"""
    body = "\n".join(f"| {name} | {value} |" for name, value in rows)
    return f'"""\n| Result | |\n| --- | --- |\n{body}\n"""'


def _aligned(rows, sides):
    """The lines of a table of text, each column as wide as its widest
    cell, its cells on the left (``<``) or the right (``>``)"""
    widths = [max(len(cell) for cell in column) for column in zip(*rows)]
    return ["  ".join(f"{cell:{side}{width}}" for cell, side, width in zip(row, sides, widths)).rstrip() for row in rows]


def _bounds(name, target, known, root):
    """What a line that solves the formula `name` for `target` adds to it:
    nothing, or bounds around `root` where the formula alone finds two
    sizes with the same effectiveness (past a relation's peak)"""
    limits = f", bounds=(0, {1.2*root:.4g})"
    if known is None:
        return limits
    try:
        _used("heat_transfer." + name)[0].evaluate(target, **known)
    except ValueError:
        return limits
    return ""


def _lumped_steps(hx):
    """The lines and the given values of an exchanger whose streams' heat
    capacity rates stay the same: its relation, on the way it was solved"""
    hot, cold, solution, asked = hx.hot, hx.cold, hx._solution, hx._asked
    spec = hx._arrangement
    name = solution["formulas"][0].split(".")[1]
    single = name == "single_stream_effectiveness"
    shells = 1 if single or spec.name != "shell and tube" else spec.shells
    given, lines = {}, []
    T_hot = hot._given["T_in"]
    delta = _difference_units(T_hot)
    for stream, s in ((hot, "h"), (cold, "c")):
        raw = stream._given
        given[f"T_{s}_in"] = raw["T_in"].to(T_hot.units)
        if not math.isfinite(stream._C):
            continue
        if raw["C"] is not None:
            given[f"C_{s}"] = raw["C"]
        else:
            given[f"m_dot_{s}"], given[f"c_p_{s}"] = raw["m_dot"], raw["c_p"]
            lines.append(f"C_{s} = (m_dot_{s}*c_p_{s}).to('{_scaled(stream._C, 'W')}/K')")
    q_units, UA_units = _scaled(solution["q"], "W"), _scaled(solution["UA"], "W") + "/K"
    small, large = ("h", "c") if hot._C <= cold._C else ("c", "h")
    lines.append(f"C_min = C_{small}")
    if not single:
        lines += [f"C_max = C_{large}", "C_r = kj.formulas.capacity_rate_ratio(C_min=C_min, C_max=C_max)"]
    lines.append(f"q_max = (C_min*(T_h_in - T_c_in)).to('{q_units}')")
    on_shell = name not in _ON_SMALLER and name != "shell_and_tube_effectiveness"
    option, R = "", None
    if on_shell:
        shell, tube = ("h", "c") if hx._first == "hot" else ("c", "h")
        lines += [f"C_s = C_{shell}", f"C_t = C_{tube}", "R_s = (C_s/C_t).to('')"]
        formula = _used("heat_transfer." + name)[0]
        if "tube_passes" in (formula.options or {}):
            option = f', tube_passes="{_PASSES[spec.tube_passes]}"'
        elif "N" in formula.symbols:
            option = f", N={spec.tube_passes}"
        R = (hot._C if shell == "h" else cold._C)/(cold._C if shell == "h" else hot._C)
    relation = f"kj.formulas.{name}"
    one = "epsilon_1" if shells > 1 or name == "shell_and_tube_effectiveness" else "epsilon"
    several = "kj.formulas.multiple_shell_pass_effectiveness"
    # the overall coefficient, when it was solved with one, and its deposits
    fouled = solution["fouling"] is not None
    U = "U"
    if solution["U"] is not None:
        coefficient = asked["U"] if asked["U"] is not None else solution["U_clean"]
        given["U_c" if fouled else "U"] = coefficient
        if fouled:
            given["Rprimeprime_f"] = asked["fouling"]
            U = "U_f"
    in_service = "U_f = kj.formulas.fouled_overall_coefficient(U_c=U_c, Rprimeprime_f=Rprimeprime_f)"
    if "UA" in asked or "A" in asked:
        # rating: from the size to the heat rate
        if solution["U"] is not None:
            if "A" in asked:
                given["A"] = asked["A"]
            else:
                given["UA_c" if fouled else "UA"] = asked["UA"]
                if fouled:
                    lines.append("A = (UA_c/U_c).to('m^2')")
            if fouled:
                lines.append(in_service)
            if fouled or "A" in asked:
                lines.append(f"UA = ({U}*A).to('{UA_units}')")
        elif fouled:
            given["UA_c"], given["R_f"] = asked["UA"], asked["fouling"]
            lines.append(f"UA = (1/(1/UA_c + R_f)).to('{UA_units}')")
        else:
            given["UA"] = asked["UA"]
        if on_shell:
            lines.append("NTU_s = (UA/C_s).to('')" if shells == 1 else f"NTU_s = (UA/({shells}*C_s)).to('')")
            lines.append(f"P_s = {relation}(NTU_s=NTU_s, R_s=R_s{option})")
            if shells == 1:
                lines += [f"q = (P_s*C_s*(T_h_in - T_c_in)).to('{q_units}')", "epsilon = (q/q_max).to('')"]
            else:
                lines.append("epsilon_1 = P_s" if R <= 1 else "epsilon_1 = P_s*R_s")
        else:
            units = "NTU_1" if one == "epsilon_1" else "NTU"
            lines.append(f"{units} = kj.formulas.number_of_transfer_units(UA=UA, C_min=C_min)" if shells == 1
                         else f"{units} = (UA/({shells}*C_min)).to('')")
            arguments = ("NTU_1=NTU_1" if name == "shell_and_tube_effectiveness" else f"NTU={units}") + ("" if single else ", C_r=C_r")
            lines.append(f"{one} = {relation}({arguments})")
            if shells == 1 and one == "epsilon_1":
                lines.append("epsilon = epsilon_1")
        if shells > 1:
            lines.append(f"epsilon = {several}(epsilon_1=epsilon_1, C_r=C_r, n={shells})")
        if not (on_shell and shells == 1):
            lines.append(f"q = (epsilon*q_max).to('{q_units}')")
    else:
        # sizing: from the heat rate to the size
        outlet = next(((stream, s) for stream, s in ((hot, "h"), (cold, "c")) if stream._outlet is not None), None)
        if outlet is not None:
            stream, s = outlet
            given[f"T_{s}_out"] = stream._given["T_out"].to(T_hot.units)
            change = "T_h_in - T_h_out" if s == "h" else "T_c_out - T_c_in"
            lines += [f"q = (C_{s}*({change})).to('{q_units}')", "epsilon = (q/q_max).to('')"]
        elif "q" in asked:
            given["q"] = asked["q"]
            lines.append("epsilon = (q/q_max).to('')")
        elif "pinch" in asked:
            # with steady heat capacity rates the two temperatures are closest at an end: where both streams leave
            # in parallel flow, and otherwise where the stream with the smaller rate does
            given["Delta_T_pinch"] = asked["pinch"]
            together = spec.name == "parallel flow" and not single
            where = "both streams leave" if together else f"the {'hot' if small == 'h' else 'cold'} stream leaves"
            rate = "/(1/C_h + 1/C_c)" if together else "*C_min"
            lines += [f'"The two temperatures are closest where {where}:"',
                      f"q = ((T_h_in - T_c_in - Delta_T_pinch){rate}).to('{q_units}')", "epsilon = (q/q_max).to('')"]
        else:
            given["epsilon"] = asked["effectiveness"]
            lines.append(f"q = (epsilon*q_max).to('{q_units}')")
        if shells > 1:
            lines += ["#= formulas.multiple_shell_pass_effectiveness", '"Solved for one shell\'s effectiveness:"',
                      f'epsilon_1 = {several}.evaluate("epsilon_1", epsilon=epsilon, C_r=C_r, n={shells})  #[show=r]']
        lines.append(f"#= formulas.{name}")
        times = "" if shells == 1 else f"{shells}*"
        if on_shell:
            lines.append(("P_s = (q/(C_s*(T_h_in - T_c_in))).to('')" if shells == 1
                          else "P_s = epsilon_1" if R <= 1 else "P_s = (epsilon_1/R_s).to('')"))
            C_shell = hot._C if shell == "h" else cold._C
            known = None
            if shells == 1:
                known = dict(P_s=solution["q"]/(C_shell*(hot._T_in - cold._T_in)), R_s=R)
                if "tube_passes" in option:
                    known["tube_passes"] = _PASSES[spec.tube_passes]
                elif option:
                    known["N"] = spec.tube_passes
            limits = _bounds(name, "NTU_s", known, solution["UA"]/(shells*C_shell))
            lines += ['"Solved for the number of transfer units:"',
                      f'NTU_s = {relation}.evaluate("NTU_s", P_s=P_s, R_s=R_s{option}{limits})  #[show=r]',
                      f"UA = ({times}NTU_s*C_s).to('{UA_units}')"]
        else:
            units = "NTU_1" if one == "epsilon_1" else "NTU"
            target = "NTU_1" if name == "shell_and_tube_effectiveness" else "NTU"
            known = ("epsilon_1" if name == "shell_and_tube_effectiveness" else "epsilon") + "=" + (
                "epsilon_1" if shells > 1 else "epsilon")
            C_min = min(hot._C, cold._C)
            numbers = None
            if shells == 1:
                numbers = {known.split("=")[0]: solution["q"]/solution["q_max"]}
                if not single:
                    numbers["C_r"] = C_min/max(hot._C, cold._C)
            limits = "" if name in ("counterflow_effectiveness", "parallel_flow_effectiveness") and shells == 1 else _bounds(
                name, target, numbers, solution["UA"]/(shells*C_min))
            lines += ['"Solved for the number of transfer units:"',
                      f'{units} = {relation}.evaluate("{target}", {known}{"" if single else ", C_r=C_r"}{limits})  #[show=r]',
                      f"UA = ({times}{units}*C_min).to('{UA_units}')"]
    if solution["U"] is not None and not ("UA" in asked or "A" in asked):
        # sizing: the area that conductance needs
        if fouled:
            lines.append(in_service)
        lines.append(f"A = (UA/{U}).to('m^2')")
    elif solution["U"] is not None and "UA" in asked and not fouled:
        lines.append("A = (UA/U).to('m^2')")
    if fouled and solution["U"] is not None:
        lines += ["CF = kj.formulas.cleanliness_factor(U_f=U_f, U_c=U_c)",
                  "OS = kj.formulas.fouling_over_surface(U_c=U_c, Rprimeprime_f=Rprimeprime_f)"]
    elif fouled:
        lines.append("CF = (UA/UA_c).to('')")
    for stream, s, sign in ((hot, "h", "-"), (cold, "c", "+")):
        if math.isfinite(stream._C) and f"T_{s}_out" not in given:
            lines.append(f"T_{s}_out = T_{s}_in {sign} (q/C_{s}).to('{delta}')")
    return "\n".join(lines), given


def _followed_steps(hx):
    """The lines of an exchanger with a fluid whose properties are looked
    up: the equations of one of its parts, its zones and its results"""
    columns = ["hot", "cold", "q", "UA"] + (["U", "A"] if hx.zones and "A" in hx.zones[0] else [])
    units = {"q": "kW", "UA": "W/K", "U": "W/m^2/K", "A": "m^2"}
    table = ["| " + " | ".join(columns) + " |", "|" + " --- |"*len(columns)]
    for zone in hx.zones:
        table.append("| " + " | ".join(_shown(zone[name], units[name]) if name in units else zone[name] for name in columns) + " |")
    rows = [("heat rate", _shown(hx.q, _scaled(hx._solution["q"], "W"))), ("UA", _shown(hx.UA)),
            ("hot outlet", _shown(hx.hot.T_out, "degC")), ("cold outlet", _shown(hx.cold.T_out, "degC")),
            ("closest approach", _shown(hx.pinch))]
    fouling = []
    if hx._solution["A"] is not None:
        rows.append(("area", _shown(hx.A)))
    if hx._solution["fouling"] is not None:
        fouling = ['"Deposits add their fouling resistance to the clean coefficient\'s, in every part:"',
                   "#= formulas.fouled_overall_coefficient"]
        rows += [("cleanliness factor", _shown(hx.cleanliness)),
                 ("extra area for fouling", _shown(hx.over_surface, "percent"))]
    zones = "\n".join(table)
    lines = ['"The two temperatures are followed from the hot stream\'s inlet to its outlet, through parts short enough '
             'that each stream\'s heat capacity rate is steady in a part. A part\'s conductance is its heat rate over '
             'its log mean temperature difference, and the parts\' conductances add up to the exchanger\'s."',
             "#= formulas.log_mean_temperature_difference", "#= formulas.lmtd_rate_equation", *fouling,
             '"The parts between changes of phase, added up:"', f'"""\n{zones}\n"""', _results(rows)]
    return "\n".join(lines), {}


# ------------------------------------------------------------------ streams

#: how many values of the enthalpy a fluid's temperature is looked up at
TABLE_POINTS = 240

#: how many steps the two temperatures are followed in from end to end
STEPS = 200


def _lookup(fluid, name, **given):
    """A property of `fluid` as a float array in SI units; a fluid that
    takes no pressure (an ideal gas's enthalpy) is asked without it"""
    units = {"T": "K", "h": "J/kg"}[name]
    arguments = {key: Quantity(value, {"T": "K", "h": "J/kg", "p": "Pa", "x": ""}[key]) for key, value in given.items()}

    def find():
        try:
            return getattr(fluid, name)(**arguments)
        except Exception:
            if "p" not in arguments or len(arguments) < 2:
                raise
            return getattr(fluid, name)(**{key: value for key, value in arguments.items() if key != "p"})
    return _tools.number_found(find, units, ("fluid", id(fluid), name, *_as_key(given)))


def _as_key(given):
    """The numbers a property is looked up at, by name, as something a
    dictionary can have as a key"""
    return [(name, np.asarray(getattr(value, "magnitude", value), dtype=float).tobytes()) for name, value in given.items()]


class _ToolStream:
    """What the streams of every tool share: the tool a stream is in, its
    name there, and what it was given

    A stream is there from the start. Calling it says what it is, and the
    tool is what the call gives back, so that calls can follow one another
    as far as ``solve``.
    """

    def __init__(self, tool, name):
        self._tool, self._name = tool, name
        self._arguments = None      # what it was given at its inlet, to give it to another tool
        self._outlet_given = {}     # and at its outlet, where that is what the tool is solved for
        self._T_in = None           # K

    def _keep(self, arguments, **found):
        """Take what a call gave, all of it found to be right: the tool is
        then unsolved"""
        self._arguments = arguments
        vars(self).update(found)
        self._tool._solution = None
        return self._tool

    def _known(self):
        if self._arguments is None:
            raise RuntimeError(f"say what {_whose(self._name)} is first: {self._name}(...)")
        return self

    @property
    def m_dot(self) -> Quantity:
        """Its mass flow rate, as it was given"""
        found = self._known()._arguments.get("m_dot")
        if found is None:
            raise AttributeError(f"{_whose(self._name)} was given without its mass flow rate")
        return found

    @_result
    def T_in(self) -> Quantity:
        """Its inlet temperature"""
        return Quantity(self._known()._T_in, "K")

    def _uncertain(self, name, value):
        return self._tool._uncertain(f"{self._name}.{name}", value)


def _whose(name):
    """A stream in words, from its name in its tool"""
    return f"the {name} stream" if name in ("hot", "cold") else f"the {name} air" if name in ("supply", "exhaust") else f"the {name}"


def _streams_given(tool):
    """Refuse to solve a tool while one of its streams hasn't been said, naming the ones that are missing"""
    missing = [name for name in tool._STREAMS if getattr(tool, name)._arguments is None]
    if missing:
        *most, last = (_whose(name) for name in missing)
        raise TypeError(f"say what {f'{", ".join(most)} and {last} are' if most else f'{last} is'} first: "
                        + ", ".join(f"{name}(...)" for name in missing))


def _capacity_rate(what, C, m_dot, c_p, others="", one_temperature=False):
    """A stream's heat capacity rate in W/K, from itself or from its mass
    flow rate and its specific heat. `others` says what else the stream can
    be given as, and `one_temperature` whether it can be given as ``T``"""
    if C is None:
        if m_dot is None or c_p is None:
            raise TypeError(f"{what}: give its heat capacity rate C, or m_dot and c_p{others}")
        C = _flow_rate(m_dot, f"the mass flow rate of {what}")*_magnitude(c_p, "J/kg/K", f"the specific heat of {what}")
    elif m_dot is not None or c_p is not None:
        raise TypeError(f"{what}: give C, or m_dot and c_p, not both")
    elif one_temperature and math.isinf(getattr(C, "magnitude", C)):
        raise ValueError(f"{what}: a fluid that condenses or boils at one temperature is given as that temperature, T=..., "
                         "not as an infinite heat capacity rate")
    else:
        C = _magnitude(C, "W/K", f"the heat capacity rate of {what}")
    if not 0 < C < math.inf:
        raise ValueError(f"{what}: its heat capacity rate must be positive and finite")
    return C


class _CapacityStream(_ToolStream):
    """A stream with a heat capacity rate, or one temperature throughout"""

    def __init__(self, tool, name):
        super().__init__(tool, name)
        self._C = None              # W/K; infinite for one temperature throughout

    @_result
    def C(self) -> Quantity:
        """Its heat capacity rate"""
        if self._known()._C is None:
            raise AttributeError(f"{_whose(self._name)} has no one heat capacity rate: its properties are looked up")
        if not math.isfinite(self._C):
            raise AttributeError(f"{_whose(self._name)} has no heat capacity rate: it stays at one temperature")
        return Quantity(self._C, "W/K")


class Stream(_CapacityStream):
    """One of a :class:`HeatExchanger`'s two streams: ``hx.hot`` or
    ``hx.cold``

    Call it to say what it is. After the exchanger is solved,
    :attr:`T_out` is its outlet temperature, and for a fluid whose
    properties are looked up :attr:`h_out` and :attr:`x_out` are its
    outlet enthalpy and quality. ::

        hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
        hx.hot.T_out

    :param exchanger: the exchanger it is in
    :param side: ``"hot"`` or ``"cold"``
    """

    def __init__(self, exchanger: HeatExchanger, side: str) -> None:
        super().__init__(exchanger, side)
        self.side = side
        self.fluid = None
        self._flow = None       # kg/s, of a fluid whose properties are looked up
        self._p = None          # Pa
        self._h_in = None       # J/kg
        self._outlet = None     # ("T", K), ("h", J/kg) or ("x", quality), as given
        self._given = {}        # what the steps start from, in the units it was given in
        self._saturation = None  # (h_f, h_g) at p, or () when the fluid has none there

    def __call__(self, C: Quantity | None = None, *, m_dot: Quantity | None = None, c_p: Quantity | None = None,
                 T: Quantity | None = None, fluid: Any = None, p: Quantity | None = None, T_in: Quantity | None = None,
                 x_in: float | None = None, h_in: Quantity | None = None, T_out: Quantity | None = None,
                 x_out: float | None = None, h_out: Quantity | None = None) -> HeatExchanger:
        """Say what the stream is

        Give its heat capacity rate, as `C` or as `m_dot` and `c_p`, and
        its inlet temperature. Or give `T` alone, for a fluid that
        condenses or boils at one temperature. Or give a fluid, with
        `m_dot`, `p` and its inlet state (`T_in`, or `x_in` for a mixture
        of liquid and vapor, or `h_in`): its temperature is then looked up
        along the exchanger, through any change of phase. An outlet, if
        one is known, takes the place of what
        :meth:`HeatExchanger.solve` would be given.

        :param C: its heat capacity rate
        :param m_dot: its mass flow rate
        :param c_p: its specific heat, with `m_dot` in place of `C`
        :param T: the one temperature it stays at, for a fluid that
            condenses or boils
        :param fluid: a property object (``kj.realfluid.Properties("Water")``,
            ``kj.idealgas.Properties("Air")``) in place of `C`
        :param p: its pressure, with `fluid`; taken to be the same throughout
            (default: 1 atm)
        :param T_in: its inlet temperature
        :param x_in: in place of `T_in`, its inlet quality
        :param h_in: in place of `T_in`, its inlet enthalpy
        :param T_out: its outlet temperature, if that is known
        :param x_out: its outlet quality, if that is known
        :param h_out: its outlet enthalpy, if that is known
        :returns: the exchanger
        """
        # read apart from this one, so that a call with a mistake in it changes nothing
        found = Stream(self._tool, self.side)
        found._read(C, m_dot, c_p, T, fluid, p, T_in, x_in, h_in, T_out, x_out, h_out)
        vars(self).update(vars(found))
        self._outlet_given = dict(T_out=T_out, x_out=x_out, h_out=h_out)
        return self._keep(dict(C=C, m_dot=m_dot, c_p=c_p, T=T, fluid=fluid, p=p, T_in=T_in, x_in=x_in, h_in=h_in))

    def _read(self, C, m_dot, c_p, T, fluid, p, T_in, x_in, h_in, T_out, x_out, h_out):
        name = f"the {self.side} stream"
        self._given = dict(C=C, m_dot=m_dot, c_p=c_p, T_in=T_in if T is None else T, T_out=T_out)
        if T is not None:
            if any(value is not None for value in (C, m_dot, c_p, fluid, p, T_in, x_in, h_in)):
                raise TypeError(f"{name}: T is all there is to give for a fluid that condenses or boils at one temperature")
            if any(value is not None for value in (T_out, x_out, h_out)):
                raise TypeError(f"{name}: it stays at the temperature T, so its outlet says nothing of the heat rate")
            self._C, self._T_in = math.inf, _temperature(T, f"the temperature of {name}")
            return
        if fluid is not None:
            if C is not None or c_p is not None:
                raise TypeError(f"{name}: give a fluid, or a heat capacity rate, not both")
            if m_dot is None:
                raise TypeError(f"{name}: a fluid needs its mass flow rate, m_dot")
            self.fluid = fluid
            self._flow = _flow_rate(m_dot, f"the mass flow rate of {name}")
            self._p = 101325.0 if p is None else _magnitude(p, "Pa", f"the pressure of {name}")
            if sum(value is not None for value in (T_in, x_in, h_in)) != 1:
                raise TypeError(f"{name}: give its inlet as one of T_in, x_in and h_in")
            if h_in is not None:
                self._h_in = _magnitude(h_in, "J/kg", f"the inlet enthalpy of {name}")
            elif x_in is not None:
                x = _number(x_in, f"the inlet quality of {name}")
                self._h_in, self._T_in = self._enthalpy(x=x), float(_lookup(fluid, "T", p=self._p, x=x))
            else:
                self._T_in = _temperature(T_in, f"the inlet temperature of {name}")
                self._h_in = self._enthalpy(T=self._T_in)
            if h_in is not None:
                self._T_in = float(self._temperature_at(self._h_in))
        else:
            if any(value is not None for value in (x_in, h_in, x_out, h_out, p)):
                raise TypeError(f"{name}: a quality, an enthalpy or a pressure needs a fluid")
            self._C = _capacity_rate(name, C, m_dot, c_p, ", or a fluid, or T for one that condenses or boils at one "
                                     "temperature", one_temperature=True)
            if T_in is None:
                raise TypeError(f"{name}: give its inlet temperature, T_in")
            self._T_in = _temperature(T_in, f"the inlet temperature of {name}")
        given = [(kind, value) for kind, value in (("T", T_out), ("x", x_out), ("h", h_out)) if value is not None]
        if len(given) > 1:
            raise TypeError(f"{name}: give one outlet at most")
        if given:
            kind, value = given[0]
            self._outlet = (kind, _temperature(value, f"the outlet temperature of {name}") if kind == "T"
                            else _number(value, f"the outlet quality of {name}") if kind == "x"
                            else _magnitude(value, "J/kg", f"the outlet enthalpy of {name}"))

    # what the fluid is, along the way --------------------------------------

    @property
    def looked_up(self) -> bool:
        """Whether its temperature comes from a fluid's properties"""
        return self.fluid is not None

    def _saturated(self):
        if self._saturation is None:
            try:
                h_f = float(_lookup(self.fluid, "h", p=self._p, x=0.0))
                h_g = float(_lookup(self.fluid, "h", p=self._p, x=1.0))
                self._saturation = (h_f, h_g) if h_g > h_f else ()
            except Exception:
                self._saturation = ()
        return self._saturation

    def _enthalpy(self, **given):
        return float(_lookup(self.fluid, "h", p=self._p, **given))

    def _heat_to(self, T):
        """The heat rate that would bring it to the temperature `T`, W"""
        if not self.looked_up:
            return self._C*abs(self._T_in - T)
        low, high = sorted((self._T_in, T))
        # the fluid may not exist all the way to T (water below freezing):
        # go as far toward it as its properties do
        for fraction in np.linspace(1, 0, 41):
            reach = self._T_in + fraction*(T - self._T_in)
            try:
                h = self._enthalpy(T=reach)
            except Exception:
                continue
            if math.isfinite(h):
                break
        else:
            return 0.0
        change = self._h_in - h if self.side == "hot" else h - self._h_in
        return max(self._flow*change, 0.0)

    def _leaves_at(self, T):
        """Its outlet temperature, K: the one it was given, or a given
        quality's, and otherwise `T`, which was found"""
        kind, value = self._outlet or (None, None)
        if kind == "x" and self.looked_up and 0 <= value <= 1:
            return float(_lookup(self.fluid, "T", p=self._p, x=value))
        return value if kind == "T" else T

    def _tabulate(self, q_most):
        """Look its temperature up over the enthalpies it can reach"""
        if not self.looked_up:
            return
        span = q_most/self._flow
        low, high = (self._h_in - span, self._h_in) if self.side == "hot" else (self._h_in, self._h_in + span)
        h = np.linspace(low, high, TABLE_POINTS)
        h = np.unique(np.concatenate([h, [b for b in self._saturated() if low < b < high]]))
        self._table = (h, self._temperature_at(h))

    def _temperature_at(self, h):
        """Its temperature, K, where its enthalpy is `h`, J/kg"""
        if not _tools.moved():
            return self._looked_up_temperature(h)
        # The properties are moved by their sources' uncertainty. That moves a state's enthalpy and not its temperature,
        # so the temperature sought is that of the state whose enthalpy has become h. How far enthalpies have moved is
        # known at two states of one phase, and is in proportion between and beyond them
        bounds = self._saturated()
        saturation = lambda: [float(_lookup(self.fluid, "T", p=self._p, x=x)) for x in (0.0, 1.0)]     # noqa: E731
        with _tools.unmoved():
            if bounds:
                T_own = saturation()
                states = T_own[1] + 5.0, T_own[1] + 30.0
            else:
                T = float(_lookup(self.fluid, "T", h=self._h_in, p=self._p))
                states = T, T + (10.0 if self.side == "cold" else -10.0)
            own = [self._enthalpy(T=T) for T in states]
        now = [self._enthalpy(T=T) for T in states]
        with _tools.unmoved():
            T = self._looked_up_temperature(own[0] + (h - now[0])*(own[1] - own[0])/(now[1] - now[0]))
        if not bounds:
            return T
        # where it boils or condenses, its temperature is the one its vapor pressure gives
        boils = (h >= bounds[0]) & (h <= bounds[1])
        return np.where(boils, np.interp(h, bounds, saturation()), T)

    def _looked_up_temperature(self, h):
        try:
            T = _lookup(self.fluid, "T", h=h, p=self._p)
            if T.shape != np.shape(h):
                raise ValueError
            return T
        except Exception:
            return np.array([float(_lookup(self.fluid, "T", h=value, p=self._p)) for value in np.ravel(h)]).reshape(np.shape(h))

    def _temperatures(self, change):
        """Its temperature after gaining the heat rate `change` (an array, W;
        negative for the hot stream)"""
        if not self.looked_up:
            return self._T_in + (change/self._C if math.isfinite(self._C) else 0.0*change)
        return np.interp(self._h_in + change/self._flow, *self._table)

    def _breaks(self):
        """The heat rates gained at which it starts or stops changing phase"""
        if not self.looked_up:
            return []
        return [self._flow*(h - self._h_in) for h in self._saturated()]

    def _phase(self, change):
        """What it is after gaining the heat rate `change`"""
        if not self.looked_up:
            return "single phase" if math.isfinite(self._C) else "two-phase"
        bounds = self._saturated()
        if not bounds:
            return "single phase"
        h = self._h_in + change/self._flow
        return "liquid" if h <= bounds[0] else "vapor" if h >= bounds[1] else "two-phase"

    # results ----------------------------------------------------------------

    @_result
    def p(self) -> Quantity:
        """Its pressure, for a fluid whose properties are looked up"""
        self._needs_fluid("p")
        return Quantity(self._p, "Pa")

    @_result
    def T_out(self) -> Quantity:
        """Its outlet temperature"""
        return Quantity(self._tool._solved()["T_out"][self.side], "K")

    @_result
    def h_in(self) -> Quantity:
        """Its inlet enthalpy, for a fluid whose properties are looked up"""
        self._needs_fluid("h_in")
        return Quantity(self._h_in, "J/kg")

    @_result
    def h_out(self) -> Quantity:
        """Its outlet enthalpy, for a fluid whose properties are looked up"""
        self._needs_fluid("h_out")
        q = self._tool._solved()["q"]
        return Quantity(self._h_in + (-q if self.side == "hot" else q)/self._flow, "J/kg")

    @_result
    def x_out(self) -> Quantity | None:
        """Its outlet quality, for a fluid that leaves as a mixture of
        liquid and vapor, or the one it was given; ``None`` when it leaves
        as one or the other"""
        self._needs_fluid("x_out")
        kind, value = self._outlet or (None, None)
        if kind == "x" and 0 <= value <= 1:
            return Quantity(value, "")
        bounds = self._saturated()
        h = float(self.h_out.magnitude)
        if not bounds or not bounds[0] < h < bounds[1]:
            return None
        return Quantity((h - bounds[0])/(bounds[1] - bounds[0]), "")

    def _needs_fluid(self, name):
        if not self._known().looked_up:
            raise AttributeError(f"the {self.side} stream has no {name}: it was given without a fluid")

    def __repr__(self):
        if self._arguments is None:
            return f"Stream({self.side!r})"
        if self.looked_up:
            what = f"fluid, m_dot={self._flow:g} kg/s, p={self._p:g} Pa, T_in"
        else:
            what = f"C={self._C:g} W/K, T_in" if math.isfinite(self._C) else "T"
        return f"Stream({self.side!r}, {what}={self._T_in:g} K)"


def _log_mean(a, b):
    """The log mean of two positive differences, arrays"""
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(np.abs(a - b) > 1e-12*np.maximum(a, b), (a - b)/np.log(a/b), (a + b)/2)
    return mean


class HeatExchanger(_Tool):
    """A heat exchanger with two streams::

        hx = kj.exchangers.HeatExchanger("counterflow")
        hx.hot(C=C_h, T_in=T_hi)
        hx.cold(C=C_c, T_in=T_ci)
        hx.solve(UA=UA)
        hx.q, hx.hot.T_out, hx.cold.T_out

    ``hot`` and ``cold`` are its two streams, each a :class:`Stream`.

    :param arrangement: ``"counterflow"``, ``"parallel flow"``, ``"cross flow"``
        or ``"shell and tube"``
    :param mixed: for cross flow, the streams that are mixed across their
        flow: ``"neither"``, ``"both"``, ``"hot"`` or ``"cold"``
    :param shell: for shell and tube, the shell's TEMA letter: ``"E"`` (one
        pass), ``"G"`` (split flow), ``"H"`` (double split flow) or ``"J"``
        (divided flow)
    :param tube_passes: for shell and tube, how many tube passes each shell has
    :param shells: for shell and tube, how many shells in series, the two
        fluids in overall counterflow
    :param shell_fluid: for shell and tube, the stream in the shell:
        ``"hot"`` or ``"cold"``
    """

    def __init__(self, arrangement: str = "counterflow", *, mixed: str = "neither", shell: str = "E",
                 tube_passes: int = 2, shells: int = 1, shell_fluid: str = "hot") -> None:
        if mixed not in ("neither", "both", "hot", "cold"):
            raise ValueError("mixed is 'neither', 'both', 'hot' or 'cold'")
        if shell_fluid not in ("hot", "cold"):
            raise ValueError("shell_fluid is 'hot' or 'cold'")
        # fluid 1 of the arrangement's relation: the shell fluid, or the
        # mixed one of a cross-flow exchanger with one fluid mixed
        self._first = shell_fluid if arrangement == "shell and tube" else "cold" if mixed == "cold" else "hot"
        self._arrangement = _Arrangement(arrangement, {"hot": "1", "cold": "1"}.get(mixed, mixed), shell, tube_passes,
                                         shells)
        self.arrangement = arrangement
        self._options = dict(arrangement=arrangement, mixed=mixed, shell=shell, tube_passes=tube_passes, shells=shells,
                             shell_fluid=shell_fluid)
        self._made = self._options
        self._solution = None
        #: the hot stream: call it to say what it is, then read its results
        self.hot = Stream(self, "hot")
        #: the cold stream
        self.cold = Stream(self, "cold")

    # -------------------------------------------------------------- solving

    def solve(self, *, UA: Quantity | None = None, effectiveness: float | None = None, q: Quantity | None = None,
              pinch: Quantity | None = None, A: Quantity | None = None,
              U: Quantity | Callable[[str, str], Quantity] | None = None,
              fouling: Quantity | None = None) -> HeatExchanger:
        """Find the heat rate and the outlets from one fact about the
        exchanger

        Give one of `UA`, `effectiveness`, `q`, `pinch`, or `A` with `U`;
        or none of them, when a stream was given its outlet. `U` with a
        fact other than `A` finds the area. `fouling` makes `U` (or `UA`)
        the clean exchanger's, and solves the exchanger as it is in
        service, with its deposits.

        What an exchanger of a known size does, and then the size a heat
        rate of 294 kW needs::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            hx.q.to("kW")                       # (355.6 ± 4.8) kW
            hx.hot.T_out.to("degC")             # (65.3 ± 1.1) °C
            hx.solve(q=Quantity(294, "kW"))
            hx.UA.to("kW/K")                    # (4.72 ± 0.11) kW/K

        :param UA: its overall conductance, the overall coefficient times the area
        :param effectiveness: its heat rate over the most that is possible
        :param q: its heat rate
        :param pinch: the smallest difference between the two streams'
            temperatures along it (counterflow and parallel flow)
        :param A: its area, with `U`
        :param U: its overall heat transfer coefficient: with `A`, or with
            another fact to find the area. For counterflow and parallel
            flow it can be a function of what the hot and the cold stream
            are (``"liquid"``, ``"two-phase"``, ``"vapor"`` or
            ``"single phase"``) that gives the coefficient where they are
            that, for an exchanger whose streams change phase
        :param fouling: the fouling resistance its deposits add in service.
            With `U`, for a unit of the area `U` is based on (m²·K/W); with
            `UA` alone, the whole of it (K/W)
        :returns: the exchanger
        """
        _streams_given(self)
        if A is not None and U is None:
            raise TypeError("the area A needs the overall coefficient U with it")
        given = {"UA": UA, "effectiveness": effectiveness, "q": q, "pinch": pinch, "A": A}
        given = {name: value for name, value in given.items() if value is not None}
        asked = dict(given)
        outlets = [stream for stream in (self.hot, self.cold) if stream._outlet is not None]
        if len(given) + len(outlets) != 1:
            raise TypeError("give one of UA, effectiveness, q, pinch, or A with U, or one stream's outlet: "
                            f"{len(given) + len(outlets)} were given")
        if self.hot._T_in <= self.cold._T_in:
            raise ValueError(f"the hot stream enters at {self.hot._T_in:.2f} K, no warmer than the cold stream's "
                             f"{self.cold._T_in:.2f} K")
        if callable(U):
            def coefficient(hot, cold):
                def find():
                    value = U(hot, cold)
                    _magnitude(value, "W/m^2/K", "the overall coefficient")
                    return value
                return float(_tools.number_found(find, "W/m^2/K", ("U", id(U), hot, cold)))
        elif U is not None:
            uniform = _magnitude(U, "W/m^2/K", "the overall coefficient")
            coefficient = lambda hot, cold: uniform  # noqa: E731
        else:
            coefficient = None
        # deposits: a resistance in series with the clean exchanger's
        clean, resistance = coefficient, None
        if fouling is not None:
            if U is not None:
                resistance = _magnitude(fouling, "m^2*K/W", "the fouling resistance that goes with U")
                coefficient = lambda hot, cold: 1.0/(1.0/clean(hot, cold) + resistance)  # noqa: E731
            elif "UA" in given:
                resistance = _magnitude(fouling, "K/W", "the fouling resistance that goes with UA")
            else:
                raise TypeError("fouling adds to a clean exchanger's resistance: give its clean coefficient U, or its "
                                "clean UA")
            if resistance < 0:
                raise ValueError("the fouling resistance can't be negative")
            if U is not None and "UA" in given:
                if callable(U):
                    raise TypeError("with fouling and a coefficient for each phase, give the area A in place of UA")
                # the clean conductance fixes the area
                given = {"A": Quantity(_magnitude(given["UA"], "W/K", "UA")/clean("", ""), "m^2")}
        followed = self.arrangement in ("counterflow", "parallel flow")
        if not followed:
            for stream in (self.hot, self.cold):
                if stream.looked_up:
                    raise ValueError(
                        f"a fluid whose properties are looked up needs counterflow or parallel flow; for "
                        f"{self._arrangement.describe()}, give the {stream.side} stream a heat capacity rate")
            if "pinch" in given:
                raise ValueError("pinch is for counterflow and parallel flow, where the two temperatures are "
                                 "followed from end to end")
            if callable(U):
                raise ValueError("an overall coefficient that depends on the streams' phases is for counterflow and "
                                 "parallel flow")
        values = {}
        if "UA" in given:
            values["UA"] = _magnitude(given["UA"], "W/K", "UA")
            if resistance is not None:
                values["UA"] = 1.0/(1.0/values["UA"] + resistance)
        if "A" in given:
            values["A"] = _magnitude(given["A"], "m^2", "the area")
        if "q" in given:
            values["q"] = _magnitude(given["q"], "W", "the heat rate")
        if "effectiveness" in given:
            values["effectiveness"] = _number(given["effectiveness"], "the effectiveness")
            if not 0 < values["effectiveness"] <= 1:
                raise ValueError("the effectiveness must be above 0 and at most 1")
        if "pinch" in given:
            values["pinch"] = _difference(given["pinch"], "the pinch")
        for name, value in values.items():
            if name != "effectiveness" and not value > 0:
                raise ValueError(f"{name} must be positive")
        if outlets:
            values["q"] = self._outlet_heat(outlets[0])
        solution = (self._follow if followed else self._lump)(values, coefficient)
        # the coefficient, where the exchanger has one throughout
        solution["U"] = solution["U_clean"] = None
        if U is not None and not (callable(U) and (self.hot.looked_up or self.cold.looked_up)):
            phases = self.hot._phase(0.0), self.cold._phase(0.0)
            solution["U"], solution["U_clean"] = coefficient(*phases), clean(*phases)
        solution["fouling"], solution["cleanliness"] = resistance, 1.0
        if resistance is not None:
            if U is None:
                solution["cleanliness"] = 1.0 - resistance*solution["UA"]
            else:
                # the area a clean exchanger needs for the same heat rate, over this one's
                needed = (self._conductance(solution["q"], clean)[0] if followed
                          else solution["UA"]/clean(self.hot._phase(0.0), self.cold._phase(0.0)))
                solution["cleanliness"] = needed/solution["A"]
            solution["formulas"] = list(solution["formulas"]) + [
                "heat_transfer.fouled_overall_coefficient", "heat_transfer.cleanliness_factor",
                "heat_transfer.fouling_over_surface"]
        solution["T_out"] = {stream.side: stream._leaves_at(solution["T_out"][stream.side]) for stream in (self.hot, self.cold)}
        self._solution = solution
        self._formulas = _used(*solution["formulas"])
        self._asked_for = dict(UA=UA, effectiveness=effectiveness, q=q, pinch=pinch, A=A, U=U, fouling=fouling)
        self._asked = {**asked, "U": None if callable(U) else U, "fouling": fouling}
        self._coefficient = U
        return self

    def _outlet_heat(self, stream):
        """The heat rate a stream's given outlet means"""
        kind, value = stream._outlet
        if not stream.looked_up:
            change = stream._C*(value - stream._T_in)
        else:
            h = value if kind == "h" else stream._enthalpy(**{kind: value})
            change = stream._flow*(h - stream._h_in)
        q = -change if stream.side == "hot" else change
        if q <= 0:
            raise ValueError(f"the {stream.side} stream's outlet is {'warmer' if stream.side == 'hot' else 'colder'} "
                             "than its inlet")
        return q

    def _lump(self, values, coefficient):
        """Constant heat capacity rates, any arrangement: its P-NTU relation"""
        hot, cold = self.hot, self.cold
        difference = hot._T_in - cold._T_in
        first, second = (hot, cold) if self._first == "hot" else (cold, hot)
        relation = self._arrangement
        if not math.isfinite(first._C):
            if not math.isfinite(second._C):
                raise ValueError("both streams stay at one temperature: the heat rate is U A times their difference")
            # the other fluid sees one temperature whatever the arrangement
            first, second, relation = second, first, _Arrangement("counterflow")
        R = first._C/second._C if math.isfinite(second._C) else 0.0
        q_max = min(hot._C, cold._C)*difference
        if "A" in values:
            values = {"UA": values["A"]*coefficient(hot._phase(0.0), cold._phase(0.0))}
        if "UA" in values:
            UA = values["UA"]
            q = relation.P(UA/first._C, R)*first._C*difference
        else:
            q = values["q"] if "q" in values else values["effectiveness"]*q_max
            if q > q_max*(1 + 1e-12):
                raise ValueError(f"a heat rate of {q:.6g} W is more than the most possible, {q_max:.6g} W")
            UA = relation.NTU(q/(first._C*difference), R)*first._C
        T_out = {"hot": hot._T_in - (q/hot._C if math.isfinite(hot._C) else 0.0),
                 "cold": cold._T_in + (q/cold._C if math.isfinite(cold._C) else 0.0)}
        P = q/(first._C*difference)
        return dict(q=q, UA=UA, q_max=q_max, T_out=T_out, F=_correction(P, R, UA/first._C), profile=None, zones=None,
                    pinch=None, A=None if coefficient is None else UA/coefficient(hot._phase(0.0), cold._phase(0.0)),
                    formulas=relation.formulas(R))

    # the two temperatures, followed from end to end --------------------------

    def _stations(self, q, counter=None):
        """Heat rates given up by the hot stream, from its inlet to its
        outlet, where the temperatures are found: evenly spaced, and where
        either stream starts or stops changing phase"""
        if counter is None:
            counter = self.arrangement == "counterflow"
        points = [-change for change in self.hot._breaks()]
        points += [q - change if counter else change for change in self.cold._breaks()]
        inside = [point for point in points if 1e-9*q < point < q*(1 - 1e-9)]
        return np.unique(np.concatenate([np.linspace(0.0, q, STEPS + 1), inside])), sorted(inside)

    def _profile(self, q, counter=None):
        if counter is None:
            counter = self.arrangement == "counterflow"
        Q, breaks = self._stations(q, counter)
        T_hot = self.hot._temperatures(-Q)
        T_cold = self.cold._temperatures(q - Q if counter else Q)
        return Q, T_hot, T_cold, breaks

    def _approach(self, q, counter=None):
        """The smallest difference between the two temperatures"""
        _, T_hot, T_cold, _ = self._profile(q, counter)
        return float(np.min(T_hot - T_cold))

    def _meeting(self, q_most, counter):
        """The heat rate at which the two temperatures first meet somewhere
        along the exchanger, `q_most` at the most"""
        if self._approach(q_most, counter) >= -1e-9:
            return q_most
        return _root(lambda q: self._approach(q, counter), 0.0, q_most, xtol=1e-12*q_most)

    def _conductance(self, q, coefficient=None):
        """UA (or, with a coefficient, the area) for the heat rate `q`, and
        its parts between the changes of phase"""
        Q, T_hot, T_cold, breaks = self._profile(q)
        difference = T_hot - T_cold
        if np.any(difference <= 0):
            return 1e300, []
        UA = np.diff(Q)/_log_mean(difference[:-1], difference[1:])
        counter = self.arrangement == "counterflow"
        zones, total = [], 0.0
        for start, stop in zip([0.0] + breaks, breaks + [q]):
            inside = (Q[:-1] >= start - 1e-9*q) & (Q[1:] <= stop + 1e-9*q)
            middle = (start + stop)/2
            hot = self.hot._phase(-middle)
            cold = self.cold._phase(q - middle if counter else middle)
            part = float(np.sum(UA[inside]))
            zone = dict(hot=hot, cold=cold, q=stop - start, UA=part)
            if coefficient is not None:
                zone["U"] = coefficient(hot, cold)
                zone["A"] = part/zone["U"]
            total += zone["A"] if coefficient is not None else part
            zones.append(zone)
        return total, zones

    def _follow(self, values, coefficient):
        """Counterflow or parallel flow: the two temperatures from end to end"""
        hot, cold = self.hot, self.cold
        if not hot.looked_up and not cold.looked_up and not math.isfinite(hot._C) and not math.isfinite(cold._C):
            raise ValueError("both streams stay at one temperature: the heat rate is U A times their difference")
        counter = self.arrangement == "counterflow"
        # the most either stream could exchange were it brought to the other's inlet temperature
        limits = [stream._heat_to(other._T_in) for stream, other in ((hot, cold), (cold, hot))]
        q_most = min(limit for limit in limits if math.isfinite(limit))
        hot._tabulate(q_most)
        cold._tabulate(q_most)
        # the most any exchanger could transfer is what counterflow does when
        # the temperatures meet, inside it or at an end; parallel flow stops
        # sooner, when they meet at the outlet
        q_max = self._meeting(q_most, True)
        q_limit = q_max if counter else self._meeting(q_most, False)
        if "q" in values or "effectiveness" in values:
            q = values["q"] if "q" in values else values["effectiveness"]*q_max
            if q > q_limit*(1 + 1e-9):
                most = "the most possible" if counter else "the most parallel flow can transfer"
                raise ValueError(f"a heat rate of {q:.6g} W is more than {most}, {q_limit:.6g} W: the two "
                                 "temperatures would cross")
            q = min(q, q_limit)
        elif "pinch" in values:
            if values["pinch"] >= hot._T_in - cold._T_in:
                raise ValueError("the pinch must be less than the difference between the two inlet temperatures")
            q = _root(lambda q: self._approach(q) - values["pinch"], 0.0, q_limit, xtol=1e-13*q_limit)
        else:
            target = values["UA"] if "UA" in values else values["A"]
            use = None if "UA" in values else coefficient
            top = q_limit*(1 - 1e-10)
            if self._conductance(top, use)[0] <= target:
                q = top
            else:
                q = _root(lambda q: self._conductance(q, use)[0] - target, 1e-12*q_limit, top, xtol=1e-13*q_limit)
        UA, zones = self._conductance(q, None)
        area = None
        if coefficient is not None:
            area, zones = self._conductance(q, coefficient)
        Q, T_hot, T_cold, _ = self._profile(q)
        difference = T_hot - T_cold
        at = int(np.argmin(difference))
        F = None
        # the conductance is each part's heat rate over its log mean temperature difference
        formulas = ["heat_transfer.log_mean_temperature_difference", "heat_transfer.lmtd_rate_equation"]
        if not hot.looked_up and not cold.looked_up:
            first, second = (hot, cold) if math.isfinite(hot._C) else (cold, hot)
            R = first._C/second._C if math.isfinite(second._C) else 0.0
            F = _correction(q/(first._C*(hot._T_in - cold._T_in)), R, UA/first._C) if math.isfinite(UA) else None
            # with heat capacity rates that stay the same, that is the arrangement's own relation
            formulas = self._arrangement.formulas(R) + formulas
        return dict(q=q, UA=UA, q_max=q_max, F=F, A=area, zones=zones, formulas=formulas,
                    T_out={"hot": float(T_hot[-1]), "cold": float(T_cold[0] if counter else T_cold[-1])},
                    profile=(Q, T_hot, T_cold), pinch=(float(difference[at]), float(Q[at]/q) if q else 0.0))

    # -------------------------------------------------------------- results

    _NOUN, _STREAMS, _SCALED, _SHARE = "the exchanger", ("hot", "cold"), ("hot", "cold"), True

    def _takes_long(self):
        return self.hot.looked_up or self.cold.looked_up

    _SHOWN = ("q", "hot.T_out", "cold.T_out", "effectiveness")

    def off_design(self, stream: str, *, resistance_share: float | None = None, flow_exponent: float | None = None,
                   size: Callable[[Any], dict[str, Any]] | None = None, **varied: Any) -> OffDesign:
        """Solve the exchanger again at the same size as one input of a
        stream changes: what it does off its design point

        The solved exchanger is the design point. Give the stream, and
        the input that changes with its values: ``m_dot=``, ``C=``,
        ``T_in=``, or another of what the stream takes. Its size stays
        what the design point has: its area and overall coefficient when it
        was solved with `U`, its conductance ``UA`` otherwise, deposits
        and all.

        A flow rate that changes also changes that stream's convection
        coefficient. `resistance_share` and `flow_exponent` allow for that
        with the library's ``off_design_conductance``: the conductance
        changes as if `resistance_share` of the design resistance were that
        stream's convection, whose coefficient goes with the flow rate to
        the power `flow_exponent`.

        An exchanger as its cold stream's flow rate goes from a third of
        the design value to a third more, and the same with 40 % of the
        resistance on that stream's side, in turbulent flow in tubes::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))            # the design point
            flows = Quantity([0.5, 1.0, 1.5, 2.0], "kg/s")
            hx.off_design("cold", m_dot=flows)["hot.T_out"].to("degC")      # 100.86, 77.072, 65.337 and 58.62 °C
            curves = hx.off_design("cold", m_dot=flows, resistance_share=0.4, flow_exponent=0.8)
            curves["UA"]                                # 5757.1, 7803.9, 9000 and 9806.4 W/K

        :param stream: the stream whose input changes: ``"hot"`` or ``"cold"``
        :param resistance_share: the share of the design resistance
            ``1/UA`` on that stream's side, 0 to 1, with `flow_exponent`
        :param flow_exponent: the Reynolds number's exponent in that
            stream's convection correlation, such as 0.8 for turbulent
            flow in a tube, with `resistance_share`
        :param size: in place of those, a function of the changed input's
            value that gives :meth:`solve`'s arguments there, such as
            ``lambda m_dot: {"A": A, "U": U_at(m_dot)}``
        :param varied: the one input that changes, by name, with its values:
            a quantity that holds an array, or a list
        :returns: the results at each value
        """
        return _off_design(self, stream, size, resistance_share, flow_exponent, varied)

    def _same_size(self, other, stream, factor, share):
        """The arguments that solve `other` at this exchanger's size, a
        stream's convection coefficient multiplied by `factor`"""
        solution, fouling = self._solved(), self._asked["fouling"]
        with_area = solution["A"] is not None and self._coefficient is not None
        if share is None:
            if with_area:
                return dict(A=self.A, U=self._coefficient, fouling=fouling)
            if fouling is not None:
                return dict(UA=self.UA_clean, fouling=fouling)
            return dict(UA=self.UA)
        if callable(self._coefficient):
            raise TypeError("resistance_share and flow_exponent are for one overall coefficient throughout; with a coefficient for "
                            "each phase, give size a function that makes the coefficient for each flow rate")
        deposits = (solution["fouling"] or 0.0)*(solution["U"] if with_area else solution["UA"])
        if _number(share, "resistance_share") > 1.0 - deposits + 1e-12:
            raise ValueError(f"the deposits are {deposits:.3f} of the design resistance, which leaves at most "
                             f"{1.0 - deposits:.3f} for one stream's resistance_share")
        change = 1.0/(share/factor + 1.0 - share)
        service = (self.U if with_area else self.UA)*change
        if fouling is not None:
            # the clean exchanger's, which the deposits' resistance is added to again
            units = service.units
            service = (1.0/(1.0/service - fouling)).to(units)
        return dict(A=self.A, U=service, fouling=fouling) if with_area else dict(UA=service, fouling=fouling)

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the exchanger first: solve(UA=...), or with what else is known of it")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: the arrangement's relation, and for
        temperatures followed from end to end the log mean temperature
        difference"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same heat rate and
        outlets by hand with the library's formulas, shown as a
        ``%%kilojoule`` cell shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved exchanger
        (``hx.solve(UA=...)``, or ``hx``) shows them, with the stages that
        line shows. Streams with a heat capacity rate that stays the same
        get every step. Fluids whose properties are looked up are followed
        through many short parts, so their steps are the equations of a
        part and a table of the exchanger's zones.

        As the last line of any notebook cell the steps are shown, and
        printed they are the lines themselves::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            print(hx.steps())       # 11 lines, from C_c = (m_dot_c*c_p_c).to('kW/K') to T_c_out, to copy into a cell
            hx.steps()              # each of those lines with its equation, its numbers and its result

        :returns: the steps; ``.source`` has the lines, to copy
        """
        self._solved()
        from .display._steps import Steps

        looked_up = self.hot.looked_up or self.cold.looked_up
        return Steps(*(_followed_steps(self) if looked_up else _lumped_steps(self)))

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def q(self) -> Quantity:
        """Its heat rate, from the hot stream to the cold one"""
        return Quantity(self._solved()["q"], "W")

    @_result
    def q_max(self) -> Quantity:
        """The most heat it could transfer were it endlessly large: until
        the two temperatures meet somewhere along it"""
        return Quantity(self._solved()["q_max"], "W")

    @_result
    def effectiveness(self) -> Quantity:
        """Its heat rate over the most possible"""
        solution = self._solved()
        return Quantity(solution["q"]/solution["q_max"], "")

    @_result
    def UA(self) -> Quantity:
        """Its overall conductance"""
        return Quantity(self._solved()["UA"], "W/K")

    @_result
    def A(self) -> Quantity:
        """Its area, when it was solved with an overall coefficient `U`"""
        area = self._solved()["A"]
        if area is None:
            raise AttributeError("the area needs an overall coefficient: solve(A=..., U=...)")
        return Quantity(area, "m^2")

    @_result
    def U(self) -> Quantity:
        """Its overall heat transfer coefficient in service, when it was
        solved with one coefficient `U` throughout"""
        found = self._solved()["U"]
        if found is None:
            raise AttributeError("the exchanger was solved without one overall coefficient throughout: "
                                 "solve(U=...), or see zones for each part's")
        return Quantity(found, "W/m^2/K")

    @_result
    def U_clean(self) -> Quantity:
        """Its overall heat transfer coefficient without its deposits: the
        `U` it was solved with"""
        found = self._solved()["U_clean"]
        if found is None:
            raise AttributeError("the exchanger was solved without one overall coefficient throughout: "
                                 "solve(U=...), or see zones for each part's")
        return Quantity(found, "W/m^2/K")

    @_result
    def cleanliness(self) -> Quantity:
        """Its cleanliness factor: the overall coefficient in service over
        the clean one; 1 when it was solved without fouling. With a
        coefficient for each phase, the area a clean exchanger needs for
        the same heat rate over this one's"""
        return Quantity(self._solved()["cleanliness"], "")

    @_result
    def over_surface(self) -> Quantity:
        """The extra area its fouling calls for, as a fraction of the area
        a clean exchanger needs for the same heat rate"""
        return Quantity(1.0/self._solved()["cleanliness"] - 1.0, "")

    @_result
    def A_clean(self) -> Quantity:
        """The area a clean exchanger needs for the same heat rate"""
        return self.A*self._solved()["cleanliness"]

    @_result
    def UA_clean(self) -> Quantity:
        """Its overall conductance without its deposits"""
        solution = self._solved()
        if solution["U_clean"] is None and solution["A"] is not None:
            raise AttributeError("with a coefficient for each phase, the clean exchanger's parts differ: "
                                 "clean() solves it")
        return Quantity(solution["UA"]/solution["cleanliness"], "W/K")

    def clean(self) -> HeatExchanger:
        """The same exchanger without its deposits, solved: what it does
        when it is new, or just cleaned

        It has the same streams and the same size (its area, or its clean
        conductance). An exchanger sized with a fouling allowance transfers
        more than its duty while it is clean::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"), T_out=Quantity(80, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(U=Quantity(1200, "W/m^2/K"), fouling=Quantity(0.0004, "m^2*K/W"))
            hx.q.to("kW")               # (294.0 ± 4.0) kW in service, with its deposits
            hx.clean().q.to("kW")       # (336.0 ± 5.9) kW when it is new

        :returns: a new exchanger, solved
        """
        solution = self._solved()
        other = HeatExchanger(**self._options)
        for stream in (self.hot, self.cold):
            getattr(other, stream.side)(**stream._arguments)
        if solution["A"] is not None:
            return other.solve(A=self.A, U=self._coefficient)
        return other.solve(UA=self.UA_clean)

    @_result
    def mean_temperature_difference(self) -> Quantity:
        """The mean difference between the two streams' temperatures: its
        heat rate over its overall conductance"""
        solution = self._solved()
        return Quantity(solution["q"]/solution["UA"], "delta_degC")

    def _constant(self, name):
        for stream in (self.hot, self.cold):
            if stream.looked_up:
                raise AttributeError(f"{name} is defined for heat capacity rates that stay the same; the "
                                     f"{stream.side} stream's properties are looked up")

    @_result
    def C_r(self) -> Quantity:
        """The smaller heat capacity rate over the larger"""
        _streams_given(self)
        self._constant("C_r")
        low, high = sorted((self.hot._C, self.cold._C))
        return Quantity(low/high if math.isfinite(high) else 0.0, "")

    @_result
    def NTU(self) -> Quantity:
        """Its number of transfer units, UA over the smaller heat capacity rate"""
        self._constant("NTU")
        return Quantity(self._solved()["UA"]/min(self.hot._C, self.cold._C), "")

    @_result
    def F(self) -> Quantity:
        """Its LMTD correction factor: 1 for counterflow, less for the others"""
        self._constant("F")
        found = self._solved()["F"]
        return None if found is None else Quantity(found, "")

    @_result
    def pinch(self) -> Quantity:
        """The smallest difference between the two streams' temperatures
        along it (counterflow and parallel flow)"""
        found = self._solved()["pinch"]
        if found is None:
            raise AttributeError("the pinch is found for counterflow and parallel flow")
        return Quantity(found[0], "delta_degC")

    @_result
    def pinch_location(self) -> Quantity:
        """Where the pinch is: the fraction of the heat rate the hot stream
        has given up by then, 0 at its inlet and 1 at its outlet"""
        found = self._solved()["pinch"]
        if found is None:
            raise AttributeError("the pinch is found for counterflow and parallel flow")
        return Quantity(found[1], "")

    @_result
    def profile(self) -> dict[str, Quantity]:
        """The two temperatures along it (counterflow and parallel flow):
        ``q``, the heat rate the hot stream has given up from its inlet,
        with ``T_hot`` and ``T_cold`` there, as arrays"""
        found = self._solved()["profile"]
        if found is None:
            raise AttributeError("the temperatures are followed for counterflow and parallel flow")
        Q, T_hot, T_cold = found
        return {"q": Quantity(Q, "W"), "T_hot": Quantity(T_hot, "K"), "T_cold": Quantity(T_cold, "K")}

    @_result
    def zones(self) -> list[dict[str, Any]]:
        """Its parts between the points where a stream starts or stops
        changing phase, from the hot stream's inlet (counterflow and
        parallel flow): for each, what the ``hot`` and the ``cold`` stream
        are there, its heat rate ``q`` and its conductance ``UA``; and its
        ``U`` and area ``A`` when it was solved with a coefficient"""
        found = self._solved()["zones"]
        if found is None:
            raise AttributeError("the zones are found for counterflow and parallel flow")
        units = {"q": "W", "UA": "W/K", "U": "W/m^2/K", "A": "m^2"}
        return [{key: Quantity(value, units[key]) if key in units else value for key, value in zone.items()}
                for zone in found]

    # -------------------------------------------------------------- showing

    def plot(self, ax: Any = None, *, y_units: str = "degC") -> Any:
        """Plot the two temperatures against the heat rate transferred, from
        the hot stream's inlet to its outlet (counterflow and parallel
        flow), in the colors and line weights of :mod:`kilojoule.figures`::

            hx = kj.exchangers.HeatExchanger("counterflow")
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(C=Quantity(6.27, "kW/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            ax = hx.plot()                  # the two temperatures in °C, over the 413 kW transferred
            ax.set_title("Counterflow")     # the axes are Matplotlib's, to add to

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param y_units: the temperature axis's units, such as ``"K"``
        :returns: the Matplotlib axes
        """
        import matplotlib.pyplot as plt

        from . import figures, styles

        with _uncertainty.untracked():
            profile = self.profile
        if ax is None:
            # the figure style's axes; its fonts too after kj.figures.use_style()
            _, ax = plt.subplots(figsize=(4.8, 3.4))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(figures.LW["thin"])
                ax.spines[side].set_color(figures.INK2)
            ax.tick_params(width=figures.LW["thin"], length=3)
            ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
            ax.set_axisbelow(True)
        Q = profile["q"].to("kW").magnitude
        plain = styles.no_color
        ax.plot(Q, profile["T_hot"].to(y_units).magnitude, color=figures.INK if plain else figures.ROLE["heat"], ls="-",
                lw=figures.LW["data"], label="hot")
        ax.plot(Q, profile["T_cold"].to(y_units).magnitude, color=figures.INK if plain else figures.ROLE["flow"],
                ls="--" if plain else "-", lw=figures.LW["data"], label="cold")
        ax.set_xlabel("Heat rate transferred (kW)")
        ax.set_ylabel(f"Temperature ({Quantity(1, y_units).units:~P})")
        ax.legend(frameon=False)
        _sources.record_software("Matplotlib", "plots")
        return ax

    def _rows(self):
        solution = self._solved()
        rows = []
        for stream in (self.hot, self.cold):
            if stream.looked_up:
                what = f"fluid, {_shown(stream.m_dot, 'kg/s')}"
            else:
                what = f"C = {_shown(stream.C, _scaled(stream._C, 'W') + '/K')}" if math.isfinite(stream._C) else "one temperature"
            rows.append((stream.side, what, *(_tools.shown_number(T, "K", ".2f") for T in (stream.T_in, stream.T_out))))
        facts = [("q", _shown(self.q, _scaled(solution["q"], "W"))),
                 ("UA", _shown(self.UA, _scaled(solution["UA"], "W") + "/K")), ("effectiveness", _shown(self.effectiveness))]
        if solution["F"] is not None:
            facts.append(("F", _shown(self.F)))
        if solution["pinch"] is not None:
            facts.append(("pinch", _shown(self.pinch, "K")))
        if solution["A"] is not None:
            facts.append(("A", _shown(self.A)))
        if solution["U"] is not None:
            facts.append(("U", _shown(self.U)))
        if solution["fouling"] is not None:
            if solution["U_clean"] is not None:
                facts.append(("U clean", _shown(self.U_clean)))
            facts.append(("cleanliness", _shown(self.cleanliness)))
        return rows, facts

    def __repr__(self):
        return f"HeatExchanger({self._arrangement.describe()})"

    def table(self) -> str:
        """The streams and the solution, as text to print::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            print(hx.table())       # the arrangement, each stream in and out in K, then q, UA, effectiveness and F

        :returns: the text, a line for each stream and for each result
        """
        rows, facts = self._rows()
        rows = [("stream", "", "T in (K)", "T out (K)"), *rows]
        lines = [self._arrangement.describe(), *_aligned(rows, "<<>>")]
        lines += [f"{name} = {value}" for name, value in facts]
        return "\n".join(lines)

    def _repr_html_(self):
        if self._solution is None:
            return None
        rows, facts = self._rows()
        streams = "".join(f"<tr><td>{side}</td><td>{what}</td><td>{T_in}</td><td>{T_out}</td></tr>"
                          for side, what, T_in, T_out in rows)
        found = "".join(f"<tr><td>{name}</td><td colspan='3'>{value}</td></tr>" for name, value in facts)
        return (f"<table><caption>{self._arrangement.describe()}</caption><thead><tr><th>stream</th><th></th>"
                f"<th>T in (K)</th><th>T out (K)</th></tr></thead><tbody>{streams}{found}</tbody></table>")


# ----------------------------------------------------------------- passages

#: the Reynolds number up to which the flow in a passage is laminar
LAMINAR_LIMIT = 2300.0


class Passage(_Tool):
    """The tubes or channels that one stream of a heat exchanger flows
    through: its pressure drop there, and the power to pump it ::

        tubes = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2, K_pass=1.5)
        tubes.solve(m_dot=Quantity(6, "kg/s"), rho=rho, mu=mu)
        tubes.pressure_drop, tubes.pumping_power, tubes.velocity, tubes.Re, tubes.f

    The stream is shared evenly by the tubes of a pass, and goes through
    the passes one after another. Its pressure drop is the friction along
    each pass, with the friction factor of fully developed flow, and the
    losses where it enters the tubes, leaves them and turns, which
    `K_pass` stands for. Without `K_pass` it is the friction alone, which
    the table and the steps say.

    :param D: a tube's inner diameter; the hydraulic diameter of a channel
        that is not round
    :param L: the length of one pass
    :param tubes: how many tubes or channels there are, all passes together
    :param tube_passes: how many passes the tubes are divided evenly among
    :param roughness: the wall's roughness height (default: smooth)
    :param K_pass: the loss coefficients of one pass added up, on the
        velocity in the tubes (default: none, the result being friction
        alone)
    :param flow_area: the flow area of one channel, for a channel that is
        not a round tube
    :param laminar: the friction factor times the Reynolds number of
        laminar flow in the channel: 64 in a round tube, 96 between wide
        plates
    """

    def __init__(self, D: Quantity, L: Quantity, *, tubes: int = 1, tube_passes: int = 1,
                 roughness: Quantity | None = None, K_pass: float | None = None, flow_area: Quantity | None = None,
                 laminar: float = 64.0) -> None:
        self._made = dict(D=D, L=L, tubes=tubes, tube_passes=tube_passes, roughness=roughness, K_pass=K_pass,
                          flow_area=flow_area, laminar=laminar)
        roughness = Quantity(0.0, "m") if roughness is None else roughness
        self._given = dict(D=D, L=L, roughness=roughness, flow_area=flow_area)
        self._D = _magnitude(D, "m", "the diameter")
        self._L = _magnitude(L, "m", "the length of a pass")
        self._roughness = _magnitude(roughness, "m", "the roughness")
        #: the loss coefficients of one pass added up, or ``None`` when they were left out
        self.K_pass = None if K_pass is None else _number(K_pass, "the loss coefficient of a pass")
        self._K = self.K_pass or 0.0
        self.laminar = _number(laminar, "the laminar friction factor times the Reynolds number")
        if not (self._D > 0 and self._L > 0 and self.laminar > 0):
            raise ValueError("the diameter, the length of a pass and the laminar constant must be positive")
        if self._roughness < 0 or self._K < 0:
            raise ValueError("the roughness and the loss coefficient of a pass can't be negative")
        for name, count in (("tubes", tubes), ("tube_passes", tube_passes)):
            if int(count) != count or count < 1:
                raise ValueError(f"{name} is a whole number, 1 or more")
        if tubes % tube_passes:
            raise ValueError(f"{tubes} tubes can't be divided evenly among {tube_passes} passes")
        self.tubes, self.tube_passes = int(tubes), int(tube_passes)
        self._flow_area = math.pi*self._D**2/4 if flow_area is None else _magnitude(flow_area, "m^2", "the flow area")
        if not self._flow_area > 0:
            raise ValueError("the flow area must be positive")
        self._solution = None

    @property
    def D(self) -> Quantity:
        """The tubes' inner diameter, or the channels' hydraulic diameter"""
        return self._given["D"]

    @property
    def L(self) -> Quantity:
        """The length of one pass"""
        return self._given["L"]

    @property
    def roughness(self) -> Quantity:
        """The roughness height of the wall"""
        return self._given["roughness"]

    @_result
    def flow_area(self) -> Quantity:
        """The flow area of one tube or channel"""
        return Quantity(self._flow_area, "m^2")

    @_result
    def surface_area(self) -> Quantity:
        """The surface the stream wets, all tubes together: a channel's
        wetted perimeter, four times its flow area over its hydraulic
        diameter, times the length of a pass and the number of tubes. For
        round tubes it is the area of their inner surfaces"""
        return Quantity(4*self._flow_area/self._D*self._L*self.tubes, "m^2")

    def solve(self, *, m_dot: Quantity, rho: Quantity, mu: Quantity,
              efficiency: float = 1.0) -> Passage:
        """Find the stream's pressure drop and the power to pump it

        Give the properties at the stream's mean temperature. Between a
        Reynolds number of 2300 and about 4000 the flow is neither laminar
        nor fully turbulent, and the friction factor there comes with a
        warning.

        Water at 40 °C through 40 tubes in two passes, with a pump whose
        efficiency is 0.7::

            tubes = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2, K_pass=1.5)
            tubes.solve(m_dot=Quantity(6, "kg/s"), rho=Quantity(992, "kg/m^3"), mu=Quantity(0.00065, "Pa*s"), efficiency=0.7)
            tubes.pressure_drop.to("kPa")       # (12.794 ± 0.019) kPa, ± 1.4 kPa for the friction factor's own uncertainty
            tubes.shaft_power                   # (110.55 ± 0.16) W, ± 12 W for the friction factor's

        :param m_dot: the stream's mass flow rate
        :param rho: its density
        :param mu: its dynamic viscosity
        :param efficiency: the efficiency of the pump or fan, for the power
            to its shaft
        :returns: the passage
        """
        asked = dict(m_dot=m_dot, rho=rho, mu=mu, efficiency=efficiency)
        flow = _magnitude(m_dot, "kg/s", "the mass flow rate")
        density = _magnitude(rho, "kg/m^3", "the density")
        viscosity = _magnitude(mu, "Pa*s", "the viscosity")
        efficiency = _number(efficiency, "the efficiency")
        if not (flow > 0 and density > 0 and viscosity > 0):
            raise ValueError("the mass flow rate, the density and the viscosity must be positive")
        if not 0 < efficiency <= 1:
            raise ValueError("the efficiency is above 0 and at most 1")
        velocity = flow*self.tube_passes/(density*self.tubes*self._flow_area)
        Re = density*velocity*self._D/viscosity
        names = ["fluids.tube_pass_velocity"]
        if Re <= LAMINAR_LIMIT and self.laminar != 64.0:
            f = self.laminar/Re
        else:
            # laminar in a round tube, or Colebrook's equation with the hydraulic diameter
            names.append("fluids.moody_friction_factor")
            formula = _used(names[-1])[0]
            f = float(_tools.number_found(lambda: formula(Re_D=Re, epsilon=Quantity(self._roughness, "m"), D=Quantity(self._D, "m")),
                                          "", ("f", Re, self._roughness, self._D)))
        head = density*velocity**2/2
        friction, fittings = self.tube_passes*f*self._L/self._D*head, self.tube_passes*self._K*head
        power = (friction + fittings)*flow/density
        self._solution = dict(velocity=velocity, Re=Re, f=f, friction=friction, fittings=fittings,
                              pressure_drop=friction + fittings, power=power, shaft=power/efficiency,
                              formulas=names + ["fluids.tube_passes_pressure_drop", "fluids.pumping_power"])
        self._asked = self._asked_for = asked
        self._formulas = _used(*self._solution["formulas"])
        return self

    _NOUN = "the passage"

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the passage first: solve(m_dot=..., rho=..., mu=...)")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: the velocity in the tubes, the friction
        factor, the pressure drop and the pumping power"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same pressure drop
        and power by hand with the library's formulas, shown as a
        ``%%kilojoule`` cell shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved passage
        (``tubes.solve(m_dot=..., rho=..., mu=...)``, or ``tubes``) shows
        them, with the stages that line shows.

        As the last line of any notebook cell the steps are shown, and
        printed they are the lines themselves::

            tubes = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2, K_pass=1.5)
            tubes.solve(m_dot=Quantity(6, "kg/s"), rho=Quantity(992, "kg/m^3"), mu=Quantity(0.00065, "Pa*s"))
            print(tubes.steps())    # 7 lines, from A_c = (pi*D**2/4).to('mm**2') to Wdot_pump, to copy into a cell
            tubes.steps()           # each of those lines with its equation, its numbers and its result

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        asked, raw = self._asked, self._given
        given = dict(D=raw["D"], L=raw["L"], N_t=self.tubes, N_p=self.tube_passes,
                     K_p=0.0 if self.K_pass is None else self._made["K_pass"], m_dot=asked["m_dot"], rho=asked["rho"],
                     mu=asked["mu"])
        lines = []
        if raw["flow_area"] is None:
            given["pi"] = math.pi
            lines.append(f"A_c = (pi*D**2/4).to('{given['D'].units:~}**2')")
        else:
            given["A_c"] = raw["flow_area"]
        lines += ["V = kj.formulas.tube_pass_velocity(mdot=m_dot, rho=rho, N_t=N_t, N_p=N_p, A_c=A_c).to('m/s')",
                  "Re_D = (rho*V*D/mu).to('')"]
        if "fluids.moody_friction_factor" not in solution["formulas"]:
            lines += [f'"Laminar flow, where the friction factor of this channel is {self.laminar:g} over the Reynolds number:"',
                      f"f = {self.laminar:g}/Re_D"]
        elif solution["Re"] <= LAMINAR_LIMIT:
            lines.append("f = kj.formulas.moody_friction_factor(Re_D=Re_D)")
        else:
            given["epsilon"] = raw["roughness"].to(given["D"].units)
            lines.append("f = kj.formulas.moody_friction_factor(Re_D=Re_D, epsilon=epsilon, D=D)")
        units = _scaled(solution["pressure_drop"], "Pa")
        if self.K_pass is None:
            lines.append('"No loss coefficient was given for a pass (K_pass), so K_p is zero and the pressure drop is the '
                         'friction along the tubes alone, without the losses where the stream enters them, leaves them '
                         'and turns:"')
        lines += [f"Delta_p = kj.formulas.tube_passes_pressure_drop(N_p=N_p, f=f, L=L, D=D, K_p=K_p, rho=rho, V=V).to('{units}')",
                  "Vdot = (m_dot/rho).to('L/s')",
                  f"Wdot_pump = kj.formulas.pumping_power(Delta_p=Delta_p, Vdot=Vdot).to('{_scaled(solution['power'], 'W')}')"]
        if solution["shaft"] != solution["power"]:
            given["eta_pump"] = asked["efficiency"]
            lines.append("Wdot_shaft = Wdot_pump/eta_pump")
        return Steps("\n".join(lines), given)

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def velocity(self) -> Quantity:
        """The stream's mean velocity in the tubes"""
        return Quantity(self._solved()["velocity"], "m/s")

    @_result
    def Re(self) -> Quantity:
        """Its Reynolds number, on the diameter"""
        return Quantity(self._solved()["Re"], "")

    @_result
    def f(self) -> Quantity:
        """Its Darcy friction factor"""
        return Quantity(self._solved()["f"], "")

    @_result
    def pressure_drop(self) -> Quantity:
        """Its pressure drop: friction and the passes' fittings together;
        friction alone when no `K_pass` was given"""
        return Quantity(self._solved()["pressure_drop"], "Pa")

    @_result
    def friction_pressure_drop(self) -> Quantity:
        """The part of its pressure drop that is friction along the tubes"""
        return Quantity(self._solved()["friction"], "Pa")

    @_result
    def fittings_pressure_drop(self) -> Quantity:
        """The part of its pressure drop that is the passes' fittings:
        where it enters the tubes, leaves them and turns. It is zero when
        no `K_pass` was given for them"""
        return Quantity(self._solved()["fittings"], "Pa")

    @_result
    def pumping_power(self) -> Quantity:
        """The power a pump or fan gives the stream to overcome the
        pressure drop: the pressure drop times the volume flow rate"""
        return Quantity(self._solved()["power"], "W")

    @_result
    def shaft_power(self) -> Quantity:
        """The power to the pump's or fan's shaft: the pumping power over
        its efficiency"""
        return Quantity(self._solved()["shaft"], "W")

    def _rows(self):
        solution = self._solved()
        regime = ("laminar" if solution["Re"] <= LAMINAR_LIMIT else "turbulent" if solution["Re"] >= 4000
                  else "between laminar and turbulent")
        alone = self.K_pass is None
        rows = [("velocity", _shown(self.velocity)), ("Reynolds number", f"{_shown(self.Re)}, {regime}"),
                ("friction factor", _shown(self.f)),
                ("pressure drop", _shown(self.pressure_drop, _scaled(solution["pressure_drop"], "Pa"))
                 + (", friction only (no K_pass given)" if alone else ""))]
        if not alone:
            rows += [("friction", _shown(self.friction_pressure_drop, _scaled(solution["friction"], "Pa"))),
                     ("fittings", _shown(self.fittings_pressure_drop, _scaled(solution["fittings"], "Pa")))]
        rows.append(("pumping power", _shown(self.pumping_power, _scaled(solution["power"], "W"))))
        if solution["shaft"] != solution["power"]:
            rows.append(("shaft power", _shown(self.shaft_power, _scaled(solution["shaft"], "W"))))
        return rows

    def describe(self) -> str:
        """What the passage is, in words"""
        tubes = "1 tube" if self.tubes == 1 else f"{self.tubes} tubes"
        passes = "" if self.tube_passes == 1 else f" in {self.tube_passes} passes"
        return f"{tubes}{passes}, D = {1000*self._D:.4g} mm, L = {self._L:.4g} m"

    def __repr__(self):
        return f"Passage({self.describe()})"

    def table(self) -> str:
        """The passage and the solution, as text to print::

            tubes = kj.exchangers.Passage(D=Quantity(16, "mm"), L=Quantity(3, "m"), tubes=40, tube_passes=2, K_pass=1.5)
            tubes.solve(m_dot=Quantity(6, "kg/s"), rho=Quantity(992, "kg/m^3"), mu=Quantity(0.00065, "Pa*s"))
            print(tubes.table())    # the velocity, Reynolds number and friction factor, then the pressure drop and power

        :returns: the text, a line for the passage and for each result
        """
        return "\n".join([self.describe()] + [f"{name} = {value}" for name, value in self._rows()])

    def _repr_html_(self):
        if self._solution is None:
            return None
        rows = "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in self._rows())
        return f"<table><caption>{self.describe()}</caption><tbody>{rows}</tbody></table>"


# --------------------------------------- streams of the tools with humid air

#: liquid water's specific heat where none is given, J/kg/K
WATER_SPECIFIC_HEAT = 4186.0


#: a humidity ratio's units, as the humid air properties have them
_HUMIDITY_RATIO = "kg_water/kg_dry_air"


class _AirTool(_Tool):
    """What the tools with humid air share: its properties at their pressure"""

    def _takes_long(self):
        return True

    def _at_pressure(self, pressure):
        from . import humidair

        self._pressure = None if pressure is None else _magnitude(pressure, "Pa", "the pressure")
        self._air = (humidair.Properties() if pressure is None
                     else humidair.Properties(pressure=Quantity(self._pressure, "Pa")))

    def _humid(self, name, units, **given):
        given = {key: _uncertainty.without(value) if hasattr(value, "units") else value for key, value in given.items()}
        return _tools.number_found(lambda: getattr(self._air, name)(**given), units,
                                   ("air", name, self._pressure, *_as_key(given)))


class AirStream(_ToolStream):
    """Humid air that goes through a :class:`CoolingTower`, a
    :class:`CoolingCoil`, an :class:`EvaporativeCooler` or an
    :class:`EnthalpyWheel`: their ``air``, and a wheel's ``supply`` and
    ``exhaust``

    Call it to say what the air is as it enters, and read what it leaves as
    once the tool is solved::

        coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
        coil.air.T_out, coil.air.humidity_ratio_out

    Flow rates and enthalpies are per mass of dry air. A cooling tower and
    an evaporative cooler take the air they let out as saturated.

    :param tool: the tool it is in
    :param name: its name there, such as ``"air"``
    """

    def __init__(self, tool: Any, name: str) -> None:
        super().__init__(tool, name)

    def __call__(self, m_dot: Quantity, T_in: Quantity, *, relative_humidity: float | None = None,
                 wet_bulb_temperature: Quantity | None = None, humidity_ratio: Quantity | float | None = None) -> Any:
        """Say what the air is as it enters: its temperature, and one of
        its relative humidity, its wet-bulb temperature and its humidity
        ratio

        :param m_dot: the mass flow rate of dry air
        :param T_in: its temperature
        :param relative_humidity: its relative humidity, 0 to 1
        :param wet_bulb_temperature: in place of that, its wet-bulb temperature
        :param humidity_ratio: or its humidity ratio
        :returns: the tool it is in
        """
        what = "the air" if self._name == "air" else _whose(self._name)
        moisture = {"relative_humidity": relative_humidity, "wet_bulb_temperature": wet_bulb_temperature,
                    "humidity_ratio": humidity_ratio}
        given = {key: value for key, value in moisture.items() if value is not None}
        if len(given) != 1:
            raise TypeError(f"give {what}'s relative humidity, its wet-bulb temperature or its humidity ratio, one of them")
        (key, value), = given.items()
        value = (Quantity(_temperature(value, f"{what}'s wet-bulb temperature"), "K") if key == "wet_bulb_temperature"
                 else _number(value, f"{what}'s {key.replace('_', ' ')}"))
        T, flow = _temperature(T_in, f"{what}'s inlet temperature"), _flow_rate(m_dot, f"{what}'s mass flow rate")
        state = dict(temperature=Quantity(T, "K"), **{key: value})
        humid = self._tool._humid
        return self._keep(dict(m_dot=m_dot, T_in=T_in, **moisture), _flow=flow, _T_in=T, _state=state,
                          _wet_bulb=value.magnitude if key == "wet_bulb_temperature" else None,
                          _h_in=float(humid("specific_enthalpy", "J/kg", **state)),
                          _omega_in=float(humid("humidity_ratio", "", **state)))

    @property
    def _T_wb(self):
        """Its wet-bulb temperature as it enters, K"""
        if self._wet_bulb is None:
            self._wet_bulb = float(self._tool._humid("wet_bulb_temperature", "K", **self._state))
        return self._wet_bulb

    @_result
    def _wet_bulb_in(self):
        self._known()
        return Quantity(self._T_wb, "K")

    def _out(self, name):
        return self._tool._solved()["out"][self._name][name]

    @_result
    def T_out(self) -> Quantity:
        """The temperature it leaves at"""
        return Quantity(self._out("T"), "K")

    @_result
    def h_in(self) -> Quantity:
        """Its enthalpy as it enters, per mass of dry air"""
        return Quantity(self._known()._h_in, "J/kg")

    @_result
    def h_out(self) -> Quantity:
        """Its enthalpy as it leaves, per mass of dry air"""
        return Quantity(self._out("h"), "J/kg")

    @_result
    def humidity_ratio_in(self) -> Quantity:
        """Its humidity ratio as it enters"""
        return Quantity(self._known()._omega_in, _HUMIDITY_RATIO)

    @_result
    def humidity_ratio_out(self) -> Quantity:
        """Its humidity ratio as it leaves"""
        return Quantity(self._out("omega"), _HUMIDITY_RATIO)

    @_result
    def relative_humidity_out(self) -> Quantity:
        """Its relative humidity as it leaves; 1 for air that would leave a
        coil or a wheel past saturation"""
        return Quantity(self._out("relative_humidity"), "")

    def __repr__(self):
        if self._arguments is None:
            return f"AirStream({self._name!r})"
        return f"AirStream({self._name!r}, m_dot={self._flow:g} kg/s, T_in={self._T_in:g} K)"


class TowerWater(_ToolStream):
    """The water a :class:`CoolingTower` cools: ``tower.water``

    Call it to say what the water is; once the tower is solved,
    :attr:`T_out` is the temperature it leaves at::

        tower = kj.exchangers.CoolingTower()
        tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
        tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
        tower.solve(NTU=1.5)
        tower.water.T_out.to("degC")        # (29.215 ± 0.061) °C

    :param tool: the tower
    :param name: ``"water"``
    """

    def __init__(self, tool: CoolingTower, name: str) -> None:
        super().__init__(tool, name)

    def __call__(self, m_dot: Quantity, T_in: Quantity) -> CoolingTower:
        """Say what the water is

        :param m_dot: its mass flow rate
        :param T_in: the temperature it arrives at, to be cooled
        :returns: the tower
        """
        return self._keep(dict(m_dot=m_dot, T_in=T_in), _flow=_flow_rate(m_dot, "the water's mass flow rate"),
                          _T_in=_temperature(T_in, "the water's inlet temperature"))

    @_result
    def T_out(self) -> Quantity:
        """The temperature it leaves at"""
        return Quantity(self._tool._solved()["T_out"], "K")

    def __repr__(self):
        return f"TowerWater({'' if self._arguments is None else f'm_dot={self._flow:g} kg/s, T_in={self._T_in:g} K'})"


class Coolant(_CapacityStream):
    """The coolant of a :class:`CoolingCoil`: ``coil.coolant``

    Call it to say what the coolant is; once the coil is solved,
    :attr:`T_out` is the temperature it leaves at::

        coil = kj.exchangers.CoolingCoil()
        coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
        coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
        coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
        coil.coolant.T_out.to("degC")       # (13.38 ± 0.22) °C

    :param tool: the coil
    :param name: ``"coolant"``
    """

    def __init__(self, tool: CoolingCoil, name: str) -> None:
        super().__init__(tool, name)

    def __call__(self, C: Quantity | None = None, *, m_dot: Quantity | None = None, c_p: Quantity | None = None,
                 T_in: Quantity) -> CoolingCoil:
        """Say what the coolant is: its heat capacity rate, as `C` or as
        `m_dot` and `c_p`, and the temperature it enters at

        :param C: its heat capacity rate
        :param m_dot: its mass flow rate
        :param c_p: its specific heat, with `m_dot` in place of `C`
        :param T_in: its inlet temperature
        :returns: the coil
        """
        return self._keep(dict(C=C, m_dot=m_dot, c_p=c_p, T_in=T_in), _C=_capacity_rate("the coolant", C, m_dot, c_p),
                          _T_in=_temperature(T_in, "the coolant's inlet temperature"))

    @_result
    def T_out(self) -> Quantity:
        """The temperature it leaves at"""
        return Quantity(self._tool._solved()["T_coolant"], "K")

    def __repr__(self):
        return f"Coolant({'' if self._arguments is None else f'C={self._C:g} W/K, T_in={self._T_in:g} K'})"


class TubeFluid(_CapacityStream):
    """The fluid in the tubes of an :class:`EvaporativeCooler`:
    ``cooler.fluid``

    Call it to say what the fluid is; once the cooler is solved,
    :attr:`T_out` is the temperature it leaves at. Water from a process,
    cooled in the tubes::

        cooler = kj.exchangers.EvaporativeCooler()
        cooler.fluid(m_dot=Quantity(2.8, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(50, "degC"))
        cooler.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
        cooler.water(m_dot=Quantity(4.5, "kg/s"))
        cooler.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
        cooler.fluid.T_out.to("degC")       # (34.61 ± 0.17) °C

    :param tool: the cooler
    :param name: ``"fluid"``
    """

    def __init__(self, tool: EvaporativeCooler, name: str) -> None:
        super().__init__(tool, name)

    def __call__(self, C: Quantity | None = None, *, m_dot: Quantity | None = None, c_p: Quantity | None = None,
                 T_in: Quantity | None = None, T: Quantity | None = None, flow: str = "down") -> EvaporativeCooler:
        """Say what the fluid is: its heat capacity rate, as `C` or as
        `m_dot` and `c_p`, and the temperature it enters at; or `T` alone,
        for a fluid that condenses, which makes this an evaporative
        condenser

        :param C: its heat capacity rate
        :param m_dot: its mass flow rate
        :param c_p: its specific heat, with `m_dot` in place of `C`
        :param T_in: its inlet temperature
        :param T: the one temperature it condenses at
        :param flow: ``"down"`` when it enters the top row of tubes and
            leaves the bottom one, with the water; ``"up"`` when it goes
            the other way
        :returns: the cooler
        """
        if flow not in ("down", "up"):
            raise ValueError("flow is 'down' or 'up'")
        what, arguments = "the fluid", dict(C=C, m_dot=m_dot, c_p=c_p, T_in=T_in, T=T, flow=flow)
        if T is not None:
            if any(value is not None for value in (C, m_dot, c_p, T_in)):
                raise TypeError(f"{what}: T is all there is to give for one that condenses at one temperature")
            return self._keep(arguments, _C=math.inf, _T_in=_temperature(T, "the fluid's condensing temperature"),
                              _direction=flow)
        C = _capacity_rate(what, C, m_dot, c_p, ", or T for one that condenses at one temperature", one_temperature=True)
        if T_in is None:
            raise TypeError(f"{what}: give its inlet temperature, T_in")
        return self._keep(arguments, _C=C, _T_in=_temperature(T_in, "the fluid's inlet temperature"), _direction=flow)

    @_result
    def T_out(self) -> Quantity:
        """The temperature it leaves at"""
        return Quantity(self._tool._solved()["T_fluid"], "K")

    def __repr__(self):
        if self._arguments is None:
            return "TubeFluid()"
        return f"TubeFluid(C={self._C:g} W/K, T_in={self._T_in:g} K)" if math.isfinite(self._C) else f"TubeFluid(T={self._T_in:g} K)"


class SprayWater(_ToolStream):
    """The water sprayed over the coil of an :class:`EvaporativeCooler`,
    which falls to a sump and is pumped back: ``cooler.water``

    Call it to say how much water there is; once the cooler is solved,
    :attr:`T` is its temperature at the sprays and :attr:`T_max` the
    warmest it gets::

        cooler = kj.exchangers.EvaporativeCooler()
        cooler.fluid(m_dot=Quantity(2.8, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(50, "degC"))
        cooler.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
        cooler.water(m_dot=Quantity(4.5, "kg/s"))
        cooler.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
        cooler.water.T.to("degC")           # (31.79 ± 0.11) °C, at the sprays and in the sump
        cooler.water.T_max.to("degC")       # (35.01 ± 0.10) °C, the warmest it gets on its way down

    :param tool: the cooler
    :param name: ``"water"``
    """

    def __init__(self, tool: EvaporativeCooler, name: str) -> None:
        super().__init__(tool, name)

    def __call__(self, m_dot: Quantity) -> EvaporativeCooler:
        """Say how much water is sprayed over the coil

        :param m_dot: the mass flow rate of the water the pump sends round
        :returns: the cooler
        """
        return self._keep(dict(m_dot=m_dot), _flow=_flow_rate(m_dot, "the water's mass flow rate"))

    @_result
    def T_in(self) -> Quantity:
        """The temperature it reaches the sprays at, which is :attr:`T`"""
        return self.T

    @_result
    def T(self) -> Quantity:
        """Its temperature at the sprays, which is also its temperature in
        the sump"""
        return Quantity(self._tool._solved()["T_water"], "K")

    @_result
    def T_max(self) -> Quantity:
        """The warmest it gets on its way down the coil"""
        return Quantity(self._tool._solved()["T_water_max"], "K")

    def __repr__(self):
        return f"SprayWater({'' if self._arguments is None else f'm_dot={self._flow:g} kg/s'})"


# ------------------------------------------------------------ cooling towers

class CoolingTower(_AirTool):
    """A counterflow cooling tower, by Merkel's method: water falls through
    air that rises, and is cooled toward the air's wet-bulb temperature by
    evaporation::

        tower = kj.exchangers.CoolingTower()
        tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
        tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
        tower.solve(NTU=1.5)
        tower.water.T_out, tower.range, tower.approach, tower.q

    At each height the water gives up heat in proportion to the difference
    between the enthalpy of saturated air at the water's temperature and
    the enthalpy of the air there (a Lewis number of 1), and the water lost
    to evaporation is left out of the energy balance. The tower's size is
    its number of transfer units on the water, ``K a V/m_dot_w`` (the
    Merkel number), the integral of ``c_w dT/(h_s - h_a)`` over the water's
    cooling, which is integrated numerically with the humid air's own
    saturation curve.

    ``water`` and ``air`` are its two streams, a :class:`TowerWater` and an
    :class:`AirStream`.

    :param pressure: the pressure of the air (default: 1 atm)
    :param c_p: the water's specific heat (default: 4186 J/kg/K)
    """

    def __init__(self, pressure: Quantity | None = None, c_p: Quantity | None = None) -> None:
        self._at_pressure(pressure)
        self._c = WATER_SPECIFIC_HEAT if c_p is None else _magnitude(c_p, "J/kg/K", "the water's specific heat")
        self._made = dict(pressure=pressure, c_p=c_p)
        self._solution = None
        #: the water: call it to say what it is, then read its results
        self.water = TowerWater(self, "water")
        #: the air
        self.air = AirStream(self, "air")

    #: how many temperatures the saturation curve is looked up at
    POINTS = 121

    def _curves(self):
        """Saturated air's enthalpy and humidity ratio against temperature,
        from the entering air's wet-bulb temperature to the entering water's"""
        T = np.linspace(self.air._T_wb, self.water._T_in, self.POINTS)
        state = dict(temperature=Quantity(T, "K"), relative_humidity=1.0)
        return T, self._humid("specific_enthalpy", "J/kg", **state), self._humid("humidity_ratio", "", **state)

    def _driving(self, T_out, T, h_s):
        """The enthalpy difference that drives the cooling, at the
        temperatures the water passes through on its way down to `T_out`"""
        along = np.linspace(T_out, self.water._T_in, 400)
        h_air = self.air._h_in + self.water._flow*self._c*(along - T_out)/self.air._flow
        return along, np.interp(along, T, h_s) - h_air

    def _transfer_units(self, T_out, T, h_s):
        along, difference = self._driving(T_out, T, h_s)
        if np.any(difference <= 0):
            return 1e300
        inverse = self._c/difference
        return float(np.sum((inverse[1:] + inverse[:-1])/2*np.diff(along)))

    def solve(self, *, NTU: float | None = None, T_out: Quantity | None = None,
              approach: Quantity | None = None) -> CoolingTower:
        """Find the cooled water's temperature from the tower's size, or the
        size from the temperature

        Give one of `NTU`, `T_out` and `approach`. What a tower of a known
        size does, and then the size that cools the water to 28 °C::

            tower = kj.exchangers.CoolingTower()
            tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
            tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            tower.solve(NTU=1.5)
            tower.water.T_out.to("degC")            # (29.215 ± 0.061) °C
            tower.solve(T_out=Quantity(28, "degC"))
            tower.NTU                               # 2.146 ± 0.042

        :param NTU: its number of transfer units on the water, K a V/m_dot_w
        :param T_out: the temperature the water leaves at
        :param approach: in place of that, how far above the entering air's
            wet-bulb temperature the water leaves
        :returns: the tower
        """
        _streams_given(self)
        if sum(value is not None for value in (NTU, T_out, approach)) != 1:
            raise TypeError("give one of NTU, T_out and approach")
        m_w, T_in = self.water._flow, self.water._T_in
        T_wb = self.air._T_wb
        if T_in <= T_wb:
            raise ValueError(f"the water arrives at {T_in:.2f} K, no warmer than the air's wet-bulb temperature, "
                             f"{T_wb:.2f} K: the tower can't cool it")
        T, h_s, omega_s = self._curves()

        def closest(T_out):
            return float(np.min(self._driving(T_out, T, h_s)[1]))
        # the coldest the water can leave: where the air would reach
        # saturation at the water's temperature somewhere in the tower
        floor = T_wb
        if closest(T_wb + 1e-9) < 0:
            floor = _root(closest, T_wb + 1e-9, T_in - 1e-9, xtol=1e-10)
        if NTU is not None:
            target = _number(NTU, "NTU")
            if not target > 0:
                raise ValueError("NTU must be positive")
            low = floor + 1e-7*(T_in - floor)
            if self._transfer_units(low, T, h_s) <= target:
                found = low
            else:
                found = _root(lambda T_out: self._transfer_units(T_out, T, h_s) - target, low, T_in - 1e-9,
                              xtol=1e-11)
        else:
            found = (_temperature(T_out, "the water's outlet temperature") if T_out is not None
                     else T_wb + _difference(approach, "the approach"))
            if not floor < found < T_in:
                raise ValueError(f"the water can leave between {floor:.2f} K, the coldest this air flow can bring it "
                                 f"to, and {T_in:.2f} K, its inlet temperature; not at {found:.2f} K")
        q = m_w*self._c*(T_in - found)
        h_out = self.air._h_in + q/self.air._flow
        # the leaving air taken as saturated, as Merkel's method does
        T_air = float(np.interp(h_out, h_s, T)) if h_out <= h_s[-1] else float("nan")
        omega_out = float(np.interp(h_out, h_s, omega_s)) if h_out <= h_s[-1] else float("nan")
        self._solution = dict(T_out=found, q=q, NTU=self._transfer_units(found, T, h_s),
                              out={"air": dict(T=T_air, h=h_out, omega=omega_out, relative_humidity=1.0)},
                              evaporation=self.air._flow*(omega_out - self.air._omega_in),
                              q_max=m_w*self._c*(T_in - floor))
        self._asked_for = dict(NTU=NTU, T_out=T_out, approach=approach)
        self._formulas = _used("thermo.merkel_number")
        return self

    _NOUN, _STREAMS, _SCALED, _SHARE = "the tower", ("water", "air"), ("water", "air"), False
    _SHOWN = ("water.T_out", "approach", "q", "NTU")

    def off_design(self, stream: str, *, flow_exponent: float | None = None,
                   size: Callable[[Any], dict[str, Any]] | None = None, **varied: Any) -> OffDesign:
        """Solve the tower again at the same size as one input of the water
        or the air changes: what it does off its design point

        The solved tower is the design point. Give the stream, and the
        input that changes with its values: ``m_dot=``, ``T_in=``, or for
        the air ``wet_bulb_temperature=``, ``relative_humidity=`` or
        ``humidity_ratio=``. The tower keeps the product of its mass
        transfer coefficient and its surface, so its transfer units, which
        are that product over the water's flow rate, change when the
        water's flow rate does.

        The cooled water's temperature as the weather changes the air's
        wet-bulb temperature::

            tower = kj.exchangers.CoolingTower()
            tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
            tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            tower.solve(NTU=1.5)                    # the design point
            curves = tower.off_design("air", wet_bulb_temperature=Quantity([16, 20, 24, 28], "degC"))
            curves["water.T_out"].to("degC")        # 25.731, 27.344, 29.215 and 31.386 °C

        :param stream: the stream whose input changes: ``"water"`` or ``"air"``
        :param flow_exponent: with a flow rate that changes, the power of it
            that the mass transfer coefficient goes with, from the fill's
            data (the library's ``coefficient_flow_factor``); without it
            the coefficient stays the same
        :param size: in place of that, a function of the changed input's
            value that gives :meth:`solve`'s arguments there, such as
            ``lambda m_dot: {"NTU": NTU_at(m_dot)}``
        :param varied: the one input that changes, by name, with its values:
            a quantity that holds an array, or a list
        :returns: the results at each value
        """
        return _off_design(self, stream, size, None, flow_exponent, varied)

    def _same_size(self, other, stream, factor, share):
        return dict(NTU=(self.NTU*factor*self.water.m_dot/other.water.m_dot).to(""))

    def _scaled_name(self, stream):
        return "KA", (self.NTU*self.water.m_dot).to("kg/s")

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the tower first: solve(NTU=...), or with the water's outlet temperature")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: Merkel's integral, which is taken here
        over many more temperatures than the formula's four"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps, shown as a ``%%kilojoule`` cell shows
        calculations: Merkel's integral as the library's formula has it,
        and what the tower found

        The tower takes the integral over many temperatures and searches
        for the outlet temperature, so there is no line of numbers to
        substitute: the steps are the equation and the results. In a
        ``%%kilojoule`` cell, a line that ends in the solved tower shows
        them. As the last line of any notebook cell they are shown too::

            tower = kj.exchangers.CoolingTower()
            tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
            tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            tower.solve(NTU=1.5)
            tower.steps()       # Merkel's integral, then a table: water outlet 29.22 °C, range, approach, heat rate

        :returns: the steps; ``.source`` has the lines
        """
        self._solved()
        from .display._steps import Steps

        rows = [("water outlet", _shown(self.water.T_out, "degC")), ("range", _shown(self.range)),
                ("approach", _shown(self.approach)), ("transfer units (Merkel number)", _shown(self.NTU)),
                ("heat rate", _shown(self.q, _scaled(self._solution["q"], "W"))), ("water evaporated", _shown(self.evaporation))]
        lines = ['"Merkel\'s method: one enthalpy difference, between saturated air at the water\'s temperature and the '
                 'air beside it, drives both the heat and the vapor from the water to the air. The tower\'s transfer '
                 'units are the integral of the water\'s heat over that difference, from the outlet temperature to the '
                 'inlet\'s. The formula takes it at four temperatures:"',
                 "#= formulas.merkel_number",
                 f'"The tower takes the same integral over {self.POINTS} temperatures, with saturated air\'s enthalpy '
                 'from the humid air properties, and finds the outlet temperature that gives its transfer units."',
                 _results(rows)]
        return Steps("\n".join(lines), {})

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def q(self) -> Quantity:
        """The heat rate taken from the water"""
        return Quantity(self._solved()["q"], "W")

    @_result
    def NTU(self) -> Quantity:
        """Its number of transfer units on the water, K a V/m_dot_w"""
        return Quantity(self._solved()["NTU"], "")

    @_result
    def range(self) -> Quantity:
        """How much the water is cooled: its inlet temperature less its outlet's"""
        return Quantity(self.water._T_in - self._solved()["T_out"], "delta_degC")

    @_result
    def approach(self) -> Quantity:
        """How far above the entering air's wet-bulb temperature the water leaves"""
        return Quantity(self._solved()["T_out"] - self.air._T_wb, "delta_degC")

    @_result
    def effectiveness(self) -> Quantity:
        """The heat rate over the most this air flow could take from the
        water, in a tower without end"""
        solution = self._solved()
        return Quantity(solution["q"]/solution["q_max"], "")

    @_result
    def evaporation(self) -> Quantity:
        """The water evaporated, to be made up, taking the leaving air to
        be saturated"""
        return Quantity(self._solved()["evaporation"], "kg/s")

    def __repr__(self):
        return "CoolingTower(counterflow)"

    def table(self) -> str:
        """The streams and the solution, as text to print::

            tower = kj.exchangers.CoolingTower()
            tower.water(m_dot=Quantity(10, "kg/s"), T_in=Quantity(40, "degC"))
            tower.air(m_dot=Quantity(9, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            tower.solve(NTU=1.5)
            print(tower.table())    # each stream in and out in K, then q, NTU, range, approach and evaporation

        :returns: the text, a line for each stream and for each result
        """
        solution, water, air = self._solved(), self.water, self.air
        return "\n".join([
            "counterflow cooling tower",
            f"water  {_shown(water.m_dot, 'kg/s')}   in {_shown(water.T_in, 'K')}   out {_shown(water.T_out, 'K')}",
            f"air    {_shown(air.m_dot, 'kg/s')}   in {_shown(air.T_in, 'K')}, wet bulb {_shown(air._wet_bulb_in, 'K')}   "
            f"out {_shown(air.T_out, 'K')}, saturated",
            f"q = {_shown(self.q, _scaled(solution['q'], 'W'))}",
            f"NTU = {_shown(self.NTU)}",
            f"range = {_shown(self.range, 'K')}",
            f"approach = {_shown(self.approach, 'K')}",
            f"evaporation = {_shown(self.evaporation)}"])


# -------------------------------------------------------------- cooling coils

class CoolingCoil(_AirTool):
    """A counterflow coil that cools humid air with chilled water or brine,
    drying the air where the coil's surface is below the air's dew point::

        coil = kj.exchangers.CoolingCoil()
        coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
        coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
        coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
        coil.q, coil.q_sensible, coil.q_latent, coil.condensate, coil.air.T_out, coil.air.humidity_ratio_out

    The air, the surface and the coolant are followed along the coil. At
    each point the surface takes the temperature at which what the air
    gives it, by convection and by the vapor that condenses on it, is what
    the coolant takes from it; the vapor diffuses to the surface as heat
    does (a Lewis number of 1). Where the surface is warmer than the air's
    dew point it stays dry.

    ``air`` and ``coolant`` are its two streams, an :class:`AirStream` and
    a :class:`Coolant`.

    :param pressure: the pressure of the air (default: 1 atm)
    """

    #: specific heats of water vapor and of liquid water, J/kg/K
    C_VAPOR, C_LIQUID = 1860.0, WATER_SPECIFIC_HEAT

    def __init__(self, pressure: Quantity | None = None) -> None:
        self._at_pressure(pressure)
        self._made = dict(pressure=pressure)
        self._solution = None
        #: the air: call it to say what it is, then read its results
        self.air = AirStream(self, "air")
        #: the coolant
        self.coolant = Coolant(self, "coolant")

    def solve(self, *, hA_air: Quantity, hA_coolant: Quantity) -> CoolingCoil:
        """Find the heat rate, the leaving air and the condensate::

            coil = kj.exchangers.CoolingCoil()
            coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
            coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
            coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
            coil.q.to("kW")                 # (46.40 ± 0.39) kW
            coil.air.T_out.to("degC")       # (11.37 ± 0.10) °C
            coil.condensate                 # (0.00576 ± 0.00010) kg/s

        :param hA_air: the air side's conductance: its convection coefficient
            times its surface, fins counted at their efficiency
        :param hA_coolant: the conductance from the surface to the coolant:
            the tube wall and the coolant's convection coefficient times its
            surface, in series
        :returns: the coil
        """
        _streams_given(self)
        G_a = _magnitude(hA_air, "W/K", "hA_air")
        G_c = _magnitude(hA_coolant, "W/K", "hA_coolant")
        if not (G_a > 0 and G_c > 0):
            raise ValueError("hA_air and hA_coolant must be positive")
        C_c, T_c_in = self.coolant._C, self.coolant._T_in
        m_a, T_in, omega_in = self.air._flow, self.air._T_in, self.air._omega_in
        if T_c_in >= T_in:
            raise ValueError("the coolant enters no colder than the air: this is a cooling coil")
        # saturated air's humidity ratio, from below the coolant's inlet to the air's
        T = np.linspace(T_c_in - 1.0, T_in + 1.0, 161)
        omega_s = self._humid("humidity_ratio", "", temperature=Quantity(T, "K"), relative_humidity=1.0)
        # the air's specific heat per mass of dry air, and the enthalpy of its vapor, from the humid air's own enthalpy
        h = lambda T, omega: float(self._humid("specific_enthalpy", "J/kg", temperature=Quantity(T, "K"),       # noqa: E731
                                               humidity_ratio=omega))
        c_m = h(T_in + 0.5, omega_in) - h(T_in - 0.5, omega_in)
        step = max(omega_in, 1e-3)*0.05
        h_vapor = (h(T_in, omega_in + step) - h(T_in, omega_in))/step

        # a spline through the table, as straight lines between its points would have a corner at each, which the
        # integration has to slow down for. It's read at thousands of points, one at a time: with plain numbers that
        # takes a tenth of the time NumPy does
        first, apart, last = float(T[0]), float(T[1] - T[0]), len(T) - 2
        pieces = scipy.interpolate.CubicSpline(T, omega_s).c.T.tolist()
        brentq = scipy.optimize.brentq

        def saturation(T_s):
            """Saturated air's humidity ratio at the temperature `T_s`, from the table"""
            k = min(max(int((T_s - first)/apart), 0), last)
            along = T_s - first - k*apart
            a, b, c, d = pieces[k]
            return ((a*along + b)*along + c)*along + d

        def surface(T_a, omega, T_c):
            """The surface's temperature, the heat it passes on and the vapor it condenses, per conductance"""
            T_s = (G_a*T_a + G_c*T_c)/(G_a + G_c)
            if saturation(T_s) >= omega:
                return T_s, 0.0                     # dry: warmer than the air's dew point
            latent = h_vapor + self.C_VAPOR*(T_a - T_in) - self.C_LIQUID*(T_s - 273.15)

            def unbalanced(T_s):
                return (G_a*(T_a - T_s) + G_a/c_m*(omega - saturation(T_s))*latent - G_c*(T_s - T_c))
            T_s = brentq(unbalanced, T_c, max(T_a, T_c + 1e-9), xtol=1e-10)
            return T_s, max(G_a/c_m*(omega - saturation(T_s)), 0.0)

        def along(x, state):
            T_a, omega, T_c, *_ = state.tolist()
            T_s, condensing = surface(T_a, omega, T_c)
            q = G_c*(T_s - T_c)
            sensible = G_a*(T_a - T_s)
            return [-sensible/(m_a*c_m), -condensing/m_a, -q/C_c, q, sensible, condensing]

        def march(T_c_out):
            return scipy.integrate.solve_ivp(along, (0.0, 1.0), [T_in, omega_in, T_c_out, 0.0, 0.0, 0.0], rtol=1e-8,
                                             atol=1e-10, dense_output=True)
        # the coolant leaves where the air enters: find the outlet temperature that has it enter at T_c_in
        T_c_out = _root(lambda guess: march(guess).y[2, -1] - T_c_in, T_c_in, T_in - 1e-9, xtol=1e-9)
        found = march(T_c_out)
        _sources.record_software("SciPy", "solving differential equations")
        T_a, omega, _, q, sensible, condensate = found.y[:, -1]
        x = np.linspace(0, 1, 401)
        wet = np.array([surface(*found.sol(point)[:3].tolist())[1] > 0 for point in x])
        # the march can end a little past saturation, where the humid air's properties have no relative humidity
        most = float(self._humid("humidity_ratio", "", temperature=Quantity(T_a, "K"), relative_humidity=1.0))
        relative = 1.0 if omega >= most else float(
            self._humid("relative_humidity", "", temperature=Quantity(T_a, "K"), humidity_ratio=omega))
        leaving = dict(T=float(T_a), h=h(T_a, omega), omega=float(omega), relative_humidity=min(relative, 1.0))
        self._solution = dict(q=q, sensible=sensible, condensate=condensate, T_coolant=T_c_out, wet=float(np.mean(wet)),
                              out={"air": leaving})
        self._asked_for = dict(hA_air=hA_air, hA_coolant=hA_coolant)
        self._formulas = _used("thermo.cooling_coil_surface_balance", "thermo.wet_surface_condensation_rate")
        return self

    _NOUN, _STREAMS, _SCALED, _SHARE = "the coil", ("air", "coolant"), ("air", "coolant"), False
    _SHOWN = ("q", "q_sensible", "q_latent", "air.T_out")

    def off_design(self, stream: str, *, flow_exponent: float | None = None,
                   size: Callable[[Any], dict[str, Any]] | None = None, **varied: Any) -> OffDesign:
        """Solve the coil again at the same size as one input of the air or
        the coolant changes: what it does off its design point

        The solved coil is the design point. Give the stream, and the
        input that changes with its values: ``m_dot=``, ``T_in=``, ``C=``
        for the coolant, or for the air ``wet_bulb_temperature=``,
        ``relative_humidity=`` or ``humidity_ratio=``. The coil keeps its two conductances.

        What the coil takes from the air as its chilled water arrives
        warmer::

            coil = kj.exchangers.CoolingCoil()
            coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
            coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
            coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))     # the design point
            curves = coil.off_design("coolant", T_in=Quantity([4, 6, 8, 10], "degC"))
            curves["q"].to("kW")            # 52.46, 46.397, 40.326 and 34.308 kW
            curves["q_latent"].to("kW")     # 17.657, 14.287, 10.809 and 7.278 kW of it from drying the air

        :param stream: the stream whose input changes: ``"air"`` or ``"coolant"``
        :param flow_exponent: with a flow rate that changes, the power of it
            that the stream's own conductance goes with (the library's
            ``coefficient_flow_factor``); without it the conductance stays
            the same
        :param size: in place of that, a function of the changed input's
            value that gives :meth:`solve`'s arguments there
        :param varied: the one input that changes, by name, with its values:
            a quantity that holds an array, or a list
        :returns: the results at each value
        """
        return _off_design(self, stream, size, None, flow_exponent, varied)

    def _same_size(self, other, stream, factor, share):
        key = "hA_air" if stream == "air" else "hA_coolant"
        size = self._asked_for
        return {**size, key: size[key]*factor}

    def _scaled_name(self, stream):
        name, size = ("hA_a", "hA_air") if stream == "air" else ("hA_c", "hA_coolant")
        return name, self._asked_for[size].to("W/K")

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the coil first: solve(hA_air=..., hA_coolant=...)")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: the energy balance of the coil's surface
        and the rate at which vapor condenses on it, applied at every point
        along the coil"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps, shown as a ``%%kilojoule`` cell shows
        calculations: the two equations that hold at every point of the
        coil, as the library's formulas have them, and what the coil found

        The coil is followed from the air's inlet to its outlet, the two
        equations solved together at each point, so there is no one line
        of numbers to substitute: the steps are the equations and the
        results. In a ``%%kilojoule`` cell, a line that ends in the solved
        coil shows them. As the last line of any notebook cell they are
        shown too::

            coil = kj.exchangers.CoolingCoil()
            coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
            coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
            coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
            coil.steps()        # the two equations, then a table: heat rate 46.397 kW, sensible, latent, condensate

        :returns: the steps; ``.source`` has the lines
        """
        self._solved()
        from .display._steps import Steps

        units = _scaled(self._solution["q"], "W")
        rows = [("heat rate", _shown(self.q, units)), ("sensible", _shown(self.q_sensible, units)),
                ("latent", _shown(self.q_latent, units)), ("condensate", _shown(self.condensate)),
                ("air outlet", _shown(self.air.T_out, "degC")),
                ("humidity ratio of the leaving air", _shown(self.air.humidity_ratio_out)),
                ("coolant outlet", _shown(self.coolant.T_out, "degC")),
                ("share of the surface that is wet", _shown(self.wet_fraction))]
        lines = ['"At each point of the coil, what the air gives the surface, by convection and by the vapor that '
                 'condenses on it, is what the coolant takes from it:"',
                 "#= formulas.cooling_coil_surface_balance",
                 '"Vapor condenses where the surface is colder than the air\'s dew point, at a rate set by the same '
                 'conductance as the heat:"',
                 "#= formulas.wet_surface_condensation_rate",
                 '"The air and the coolant are followed along the coil in counterflow, with the two equations solved '
                 'together for the surface\'s temperature at each point."',
                 _results(rows)]
        return Steps("\n".join(lines), {})

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def q(self) -> Quantity:
        """The heat rate the coolant takes up: sensible and latent together"""
        return Quantity(self._solved()["q"], "W")

    @_result
    def q_sensible(self) -> Quantity:
        """The part of the heat rate that cools the air"""
        return Quantity(self._solved()["sensible"], "W")

    @_result
    def q_latent(self) -> Quantity:
        """The part of the heat rate that condenses vapor out of the air"""
        solution = self._solved()
        return Quantity(solution["q"] - solution["sensible"], "W")

    @_result
    def condensate(self) -> Quantity:
        """The water condensed out of the air"""
        return Quantity(self._solved()["condensate"], "kg/s")

    @_result
    def wet_fraction(self) -> Quantity:
        """The fraction of the coil's surface that is wet"""
        return Quantity(self._solved()["wet"], "")

    def __repr__(self):
        return "CoolingCoil(counterflow)"

    def table(self) -> str:
        """The streams and the solution, as text to print::

            coil = kj.exchangers.CoolingCoil()
            coil.air(m_dot=Quantity(2, "kg/s"), T_in=Quantity(27, "degC"), relative_humidity=0.5)
            coil.coolant(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.19, "kJ/kg/K"), T_in=Quantity(6, "degC"))
            coil.solve(hA_air=Quantity(8, "kW/K"), hA_coolant=Quantity(12, "kW/K"))
            print(coil.table())     # each stream in and out in K, then q, the condensate and the wet fraction

        :returns: the text, a line for each stream and for each result
        """
        solution, air, coolant = self._solved(), self.air, self.coolant
        units = _scaled(solution["q"], "W")
        return "\n".join([
            "counterflow cooling coil",
            f"air      {_shown(air.m_dot, 'kg/s')}   in {_shown(air.T_in, 'K')}, {_shown(air.humidity_ratio_in)}   "
            f"out {_shown(air.T_out, 'K')}, {_shown(air.humidity_ratio_out)}",
            f"coolant  C = {_shown(coolant.C, _scaled(coolant._C, 'W') + '/K')}   in {_shown(coolant.T_in, 'K')}   "
            f"out {_shown(coolant.T_out, 'K')}",
            f"q = {_shown(self.q, units)}, {_shown(self.q_sensible, units)} of it sensible",
            f"condensate = {_shown(self.condensate)}",
            f"wet fraction = {_shown(self.wet_fraction)}"])


# ------------------------------------------------------- evaporative coolers

class EvaporativeCooler(_AirTool):
    """An evaporative condenser, or a closed-circuit fluid cooler: a coil of
    tubes wetted by water that is sprayed over it, falls to a sump and is
    pumped back, in air that rises through the coil::

        condenser = kj.exchangers.EvaporativeCooler()
        condenser.fluid(T=Quantity(35, "degC"))
        condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
        condenser.water(m_dot=Quantity(4.5, "kg/s"))
        condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
        condenser.q, condenser.water.T, condenser.evaporation, condenser.air.T_out

    The fluid in the tubes heats the film of water on them, and the water
    gives that heat to the air, as sensible heat and as vapor together, in
    proportion to the difference between the enthalpy of saturated air at
    the water's temperature and the air's own (Merkel's method, a Lewis
    number of 1). The water's temperature changes down the coil and comes
    back to the top as it left the bottom. The air's, the water's and the
    fluid's balances are solved together along the coil.

    ``fluid``, ``water`` and ``air`` are its streams: a
    :class:`TubeFluid`, a :class:`SprayWater` and an :class:`AirStream`.

    :param pressure: the pressure of the air (default: 1 atm)
    :param c_p: the water's specific heat (default: 4186 J/kg/K)
    """

    def __init__(self, pressure: Quantity | None = None, c_p: Quantity | None = None) -> None:
        self._at_pressure(pressure)
        self._c = WATER_SPECIFIC_HEAT if c_p is None else _magnitude(c_p, "J/kg/K", "the water's specific heat")
        self._made = dict(pressure=pressure, c_p=c_p)
        self._solution = None
        #: the fluid in the tubes: call it to say what it is, then read its results
        self.fluid = TubeFluid(self, "fluid")
        #: the water sprayed over them
        self.water = SprayWater(self, "water")
        #: the air
        self.air = AirStream(self, "air")

    #: how many temperatures the saturation curve is looked up at
    POINTS = 161

    def solve(self, *, UA: Quantity, KA: Quantity | None = None,
              hA_air: Quantity | None = None) -> EvaporativeCooler:
        """Find the heat rate, the water's temperature and the leaving air

        Give `UA`, and one of `KA` and `hA_air`. A condenser for refrigerant
        at 35 °C::

            condenser = kj.exchangers.EvaporativeCooler()
            condenser.fluid(T=Quantity(35, "degC"))
            condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            condenser.water(m_dot=Quantity(4.5, "kg/s"))
            condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
            condenser.q.to("kW")                # (119.11 ± 0.86) kW
            condenser.water.T.to("degC")        # (30.599 ± 0.034) °C

        :param UA: the conductance from the fluid in the tubes to the water
            film: the overall coefficient between them times the tubes'
            outer surface
        :param KA: the mass transfer coefficient from the water to the air
            (on the humidity ratio) times the wetted surface, a mass flow
            rate
        :param hA_air: in place of `KA`, the convection coefficient between
            the water and the air times the wetted surface: with a Lewis
            number of 1, `KA` is this over the humid air's specific heat
        :returns: the cooler
        """
        _streams_given(self)
        if (KA is None) == (hA_air is None):
            raise TypeError("give KA or hA_air, one of them")
        to_film = _magnitude(UA, "W/K", "UA")
        air, m_w = self.air, self.water._flow
        C, T_in, flow = self.fluid._C, self.fluid._T_in, self.fluid._direction
        m_a, h_in, T_wb = air._flow, air._h_in, air._T_wb
        if T_in <= T_wb:
            raise ValueError(f"the fluid enters at {T_in:.2f} K, no warmer than the air's wet-bulb temperature, "
                             f"{T_wb:.2f} K: the cooler can't cool it")
        if KA is not None:
            to_air = _magnitude(KA, "kg/s", "KA")
        else:
            # the humid air's specific heat, per mass of dry air
            h = lambda T: float(self._humid("specific_enthalpy", "J/kg", temperature=Quantity(T, "K"),     # noqa: E731
                                            humidity_ratio=air._omega_in))
            to_air = _magnitude(hA_air, "W/K", "hA_air")/(h(air._T_in + 0.5) - h(air._T_in - 0.5))
        if not (to_film > 0 and to_air > 0):
            raise ValueError("UA and KA (or hA_air) must be positive")
        # saturated air's enthalpy and humidity ratio against temperature
        T = np.linspace(T_wb - 3.0, T_in + 3.0, self.POINTS)
        state = dict(temperature=Quantity(T, "K"), relative_humidity=1.0)
        h_s, omega_s = self._humid("specific_enthalpy", "J/kg", **state), self._humid("humidity_ratio", "", **state)
        curve = scipy.interpolate.CubicSpline(T, h_s)

        def saturated(T_w):
            # past the table's ends the curve goes on as a straight line, for a trial that strays there
            inside = np.clip(T_w, T[0], T[-1])
            return curve(inside) + curve(inside, 1)*(T_w - inside)
        up, c_w = flow == "up", self._c

        def along(x, y):
            """From the top of the coil (x = 0) to the bottom: the fluid's
            temperature, the air's enthalpy and the water's temperature"""
            T_p, h_a, T_w = y
            from_tubes, to_the_air = to_film*(T_p - T_w), to_air*(saturated(T_w) - h_a)
            return np.vstack([(from_tubes if up else -from_tubes)/C, -to_the_air/m_a, (from_tubes - to_the_air)/(m_w*c_w)])

        def ends(top, bottom):
            # the fluid enters at one end, the air at the bottom, and the water comes round
            return np.array([(bottom[0] if up else top[0]) - T_in, bottom[1] - h_in, top[2] - bottom[2]])

        x = np.linspace(0.0, 1.0, 41)
        middle = (T_wb + T_in)/2
        guess = np.vstack([np.full(x.size, T_in) if not math.isfinite(C) else np.linspace(T_in, middle, x.size)[::-1 if up else 1],
                           np.linspace(float(saturated(middle)), h_in, x.size), np.full(x.size, middle)])
        # a large cooler's temperatures change sharply near its ends: it is reached from a
        # smaller one, a factor of two in size at a time, each solution the next one's start
        rates = [to_air/m_a, to_film/(m_w*c_w), to_air*float(curve(T_in, 1))/(m_w*c_w)] + (
            [to_film/C] if math.isfinite(C) else [])
        scales = [1.0]
        while max(rates)*scales[0] > 2.0:
            scales.insert(0, scales[0]/2)
        for scale in scales:
            # the table of the saturation curve allows no tighter a tolerance than the first of these;
            # a cooler many times larger than its streams can use settles for a looser one
            for tolerance in ((1e-6, 1e-5, 1e-4) if scale == 1.0 else (1e-5, 1e-4)):
                found = scipy.integrate.solve_bvp(lambda x, y: scale*along(x, y), ends, x, guess, tol=tolerance,
                                                  max_nodes=20000)
                if found.status == 0:
                    break
            else:
                raise RuntimeError(f"the cooler's balances could not be solved ({found.message}): UA and KA may be "
                                   "far larger than the streams can use")
            x, guess = found.x, found.y
        x = np.linspace(0.0, 1.0, 201)
        T_p, h_a, T_w = found.sol(x)
        q = m_a*(h_a[0] - h_in)
        h_out = float(h_a[0])
        # the leaving air taken as saturated, as Merkel's method does
        inside = h_out <= h_s[-1]
        T_air = float(np.interp(h_out, h_s, T)) if inside else float("nan")
        omega_out = float(np.interp(h_out, h_s, omega_s)) if inside else float("nan")
        self._solution = dict(q=q, T_fluid=float(T_p[0] if up else T_p[-1]), T_water=float(T_w[0]), T_water_max=float(np.max(T_w)),
                              evaporation=m_a*(omega_out - air._omega_in), UA=to_film, KA=to_air,
                              out={"air": dict(T=T_air, h=h_out, omega=omega_out, relative_humidity=1.0)},
                              profile=(x, T_p, T_w, h_a, np.interp(h_a, h_s, T)),
                              q_max=m_a*(float(saturated(T_in)) - h_in))
        self._asked_for = dict(UA=UA, KA=KA, hA_air=hA_air)
        self._formulas = _used("thermo.evaporative_cooler_film_balance", "thermo.enthalpy_potential_heat_flux")
        return self

    _NOUN, _STREAMS, _SCALED, _SHARE = "the cooler", ("fluid", "water", "air"), ("air",), False
    _SHOWN = ("q", "water.T", "fluid.T_out", "evaporation")

    def off_design(self, stream: str, *, flow_exponent: float | None = None,
                   size: Callable[[Any], dict[str, Any]] | None = None, **varied: Any) -> OffDesign:
        """Solve the cooler again at the same size as one input of the air,
        the water or the fluid changes: what it does off its design point

        The solved cooler is the design point. Give the stream, and the
        input that changes with its values: ``m_dot=``, ``T_in=``, ``C=``
        for the fluid (``T=``, the condensing temperature, for a
        condenser), or for the air ``wet_bulb_temperature=``,
        ``relative_humidity=`` or ``humidity_ratio=``. The cooler keeps its two conductances, ``UA`` and ``KA``.

        The heat a condenser rejects as the weather changes the air's
        wet-bulb temperature::

            condenser = kj.exchangers.EvaporativeCooler()
            condenser.fluid(T=Quantity(35, "degC"))
            condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            condenser.water(m_dot=Quantity(4.5, "kg/s"))
            condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))      # the design point
            curves = condenser.off_design("air", wet_bulb_temperature=Quantity([18, 21, 24, 27], "degC"))
            curves["q"].to("kW")                # 166.11, 143.94, 119.11 and 91.279 kW

        :param stream: the stream whose input changes: ``"air"``,
            ``"water"`` or ``"fluid"``
        :param flow_exponent: with the air's flow rate changing, the power of
            it that ``KA`` goes with (the library's
            ``coefficient_flow_factor``); without it ``KA`` stays the same.
            The water's flow rate changes both conductances, and the
            fluid's a part of ``UA``: `size` allows for those
        :param size: in place of that, a function of the changed input's
            value that gives :meth:`solve`'s arguments there, such as
            ``lambda m_dot: {"UA": UA_at(m_dot), "KA": KA_at(m_dot)}``
        :param varied: the one input that changes, by name, with its values:
            a quantity that holds an array, or a list
        :returns: the results at each value
        """
        return _off_design(self, stream, size, None, flow_exponent, varied)

    def _same_size(self, other, stream, factor, share):
        return dict(UA=self._asked_for["UA"], KA=self._KA*factor)

    def _scaled_name(self, stream):
        return "KA", self._KA

    @_result
    def _UA(self):
        return Quantity(self._solved()["UA"], "W/K")

    @_result
    def _KA(self):
        return Quantity(self._solved()["KA"], "kg/s")

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the cooler first: solve(UA=..., KA=...)")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: the water film's energy balance, and the
        heat a wet surface gives to air"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps, shown as a ``%%kilojoule`` cell shows
        calculations: the two balances that hold at each point of the
        coil, as the library's formulas have them, and what the cooler
        found

        The balances are solved together along the coil, so there is no
        line of numbers to substitute: the steps are the equations and the
        results. In a ``%%kilojoule`` cell, a line that ends in the solved
        cooler shows them. As the last line of any notebook cell they are
        shown too::

            condenser = kj.exchangers.EvaporativeCooler()
            condenser.fluid(T=Quantity(35, "degC"))
            condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            condenser.water(m_dot=Quantity(4.5, "kg/s"))
            condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
            condenser.steps()       # the two balances, then a table: heat rate 119.11 kW, the water, the leaving air

        :returns: the steps; ``.source`` has the lines
        """
        solution = self._solved()
        from .display._steps import Steps

        condenser = not math.isfinite(self.fluid._C)
        rows = [("heat rate", _shown(self.q, _scaled(solution["q"], "W")))]
        if not condenser:
            rows.append(("fluid outlet", _shown(self.fluid.T_out, "degC")))
        rows += [("water at the sprays and in the sump", _shown(self.water.T, "degC")),
                 ("warmest water in the coil", _shown(self.water.T_max, "degC")),
                 ("leaving air, taken as saturated", _shown(self.air.T_out, "degC")),
                 ("water evaporated", _shown(self.evaporation))]
        lines = ['"At each point of the coil the air takes heat from the water film, as sensible heat and as vapor '
                 'together, in proportion to one enthalpy difference (Merkel\'s method):"',
                 "#= formulas.enthalpy_potential_heat_flux",
                 '"The film is heated by the fluid in the tubes and cooled by the air, and what is left over warms '
                 'the water as it falls:"',
                 "#= formulas.evaporative_cooler_film_balance",
                 '"The cooler solves these with the air\'s and the fluid\'s own balances from the top of the coil to the '
                 'bottom, for the water temperature that comes back to the sprays as it left the sump. Over the whole '
                 'coil the water keeps none of the heat: all of it goes to the air."',
                 _results(rows)]
        return Steps("\n".join(lines), {})

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def q(self) -> Quantity:
        """The heat rate taken from the fluid in the tubes, all of which
        the air carries off"""
        return Quantity(self._solved()["q"], "W")

    @_result
    def evaporation(self) -> Quantity:
        """The water evaporated, to be made up, taking the leaving air to
        be saturated"""
        return Quantity(self._solved()["evaporation"], "kg/s")

    @_result
    def effectiveness(self) -> Quantity:
        """The heat rate over the most this air flow could carry off: what
        it would take up were it brought to saturation at the fluid's
        inlet temperature"""
        solution = self._solved()
        return Quantity(solution["q"]/solution["q_max"], "")

    @_result
    def profile(self) -> dict[str, Quantity]:
        """What happens down the coil, as arrays: ``x``, the share of the
        coil's surface passed from the top; ``T_fluid`` and ``T_water``
        there; ``h_air``, the air's enthalpy; and ``T_air_saturated``, the
        temperature of saturated air with that enthalpy"""
        x, T_p, T_w, h_a, T_a = self._solved()["profile"]
        return {"x": Quantity(x, ""), "T_fluid": Quantity(T_p, "K"), "T_water": Quantity(T_w, "K"),
                "h_air": Quantity(h_a, "J/kg"), "T_air_saturated": Quantity(T_a, "K")}

    def plot(self, ax: Any = None, *, y_units: str = "degC") -> Any:
        """Plot the fluid's and the water's temperatures down the coil,
        with the temperature of saturated air that has the air's enthalpy,
        in the colors and line weights of :mod:`kilojoule.figures`::

            condenser = kj.exchangers.EvaporativeCooler()
            condenser.fluid(T=Quantity(35, "degC"))
            condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            condenser.water(m_dot=Quantity(4.5, "kg/s"))
            condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
            ax = condenser.plot()       # three curves in °C, from the top of the coil to the bottom
            ax.set_title("Evaporative condenser")       # the axes are Matplotlib's, to add to

        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param y_units: the temperature axis's units, such as ``"K"``
        :returns: the Matplotlib axes
        """
        import matplotlib.pyplot as plt

        from . import figures, styles

        with _uncertainty.untracked():
            profile = self.profile
        if ax is None:
            _, ax = plt.subplots(figsize=(4.8, 3.4))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(figures.LW["thin"])
                ax.spines[side].set_color(figures.INK2)
            ax.tick_params(width=figures.LW["thin"], length=3)
            ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
            ax.set_axisbelow(True)
        x = profile["x"].magnitude
        plain = styles.no_color
        ax.plot(x, profile["T_fluid"].to(y_units).magnitude, color=figures.INK if plain else figures.ROLE["heat"], ls="-",
                lw=figures.LW["data"], label="fluid in the tubes")
        ax.plot(x, profile["T_water"].to(y_units).magnitude, color=figures.INK if plain else figures.ROLE["flow"],
                ls="--" if plain else "-", lw=figures.LW["data"], label="water film")
        ax.plot(x, profile["T_air_saturated"].to(y_units).magnitude, color=figures.INK2, ls=":", lw=figures.LW["data"],
                label="saturated air with the air's enthalpy")
        ax.set_xlabel("Share of the coil's surface, from the top")
        ax.set_ylabel(f"Temperature ({Quantity(1, y_units).units:~P})")
        ax.legend(frameon=False, fontsize="small", loc="upper right")
        return ax

    def __repr__(self):
        if self.fluid._arguments is None:
            return "EvaporativeCooler()"
        return "EvaporativeCooler(condenser)" if not math.isfinite(self.fluid._C) else "EvaporativeCooler(fluid cooler)"

    def table(self) -> str:
        """The streams and the solution, as text to print::

            condenser = kj.exchangers.EvaporativeCooler()
            condenser.fluid(T=Quantity(35, "degC"))
            condenser.air(m_dot=Quantity(6, "kg/s"), T_in=Quantity(30, "degC"), wet_bulb_temperature=Quantity(24, "degC"))
            condenser.water(m_dot=Quantity(4.5, "kg/s"))
            condenser.solve(UA=Quantity(30, "kW/K"), KA=Quantity(5.4, "kg/s"))
            print(condenser.table())    # the fluid, the water and the air in K, then q, UA, KA and the evaporation

        :returns: the text, a line for each stream and for each result
        """
        solution, air, water, fluid = self._solved(), self.air, self.water, self.fluid
        condenser = not math.isfinite(fluid._C)
        return "\n".join([
            "evaporative condenser" if condenser else "evaporative fluid cooler",
            f"fluid  condensing at {_shown(fluid.T_in, 'K')}" if condenser
            else f"fluid  C = {_shown(fluid.C, _scaled(fluid._C, 'W') + '/K')}   in {_shown(fluid.T_in, 'K')}   "
                 f"out {_shown(fluid.T_out, 'K')}, flowing {fluid._direction}",
            f"water  {_shown(water.m_dot, 'kg/s')}   at the sprays {_shown(water.T, 'K')}   warmest {_shown(water.T_max, 'K')}",
            f"air    {_shown(air.m_dot, 'kg/s')}   in {_shown(air.T_in, 'K')}, wet bulb {_shown(air._wet_bulb_in, 'K')}   "
            f"out {_shown(air.T_out, 'K')}, saturated",
            f"q = {_shown(self.q, _scaled(solution['q'], 'W'))}",
            f"UA = {_shown(self._UA, _scaled(solution['UA'], 'W') + '/K')}",
            f"KA = {_shown(self._KA)}",
            f"evaporation = {_shown(self.evaporation)}"])


# ------------------------------------------------------------ enthalpy wheels

class EnthalpyWheel(_AirTool):
    """An enthalpy wheel, or another air-to-air energy recovery exchanger: a
    building's supply air and its exhaust air pass through it, and it moves
    heat and moisture from the one to the other::

        wheel = kj.exchangers.EnthalpyWheel()
        wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
        wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
        wheel.solve(sensible=0.75, latent=0.70)
        wheel.supply.T_out, wheel.supply.humidity_ratio_out, wheel.q, wheel.q_sensible, wheel.q_latent

    Its performance is given as two rated effectivenesses, as AHRI Standard
    1060 defines them: the sensible one on the temperatures and the latent
    one on the humidity ratios. The supply air's leaving state follows from
    them, and the exhaust air's from balances of water and of energy, with
    the humid air's own enthalpy. A wheel without a desiccant, or a plate
    exchanger of metal, has ``latent=0``.

    ``supply`` and ``exhaust`` are its two streams, each an
    :class:`AirStream`.

    :param pressure: the pressure of the air (default: 1 atm)
    """

    def __init__(self, pressure: Quantity | None = None) -> None:
        self._at_pressure(pressure)
        self._made = dict(pressure=pressure)
        self._solution = None
        #: the supply air, the outdoor air on its way into the building: call it to say what it is as it enters
        self.supply = AirStream(self, "supply")
        #: the exhaust air, the building's return air on its way out
        self.exhaust = AirStream(self, "exhaust")

    def solve(self, *, sensible: float, latent: float = 0.0) -> EnthalpyWheel:
        """Find the two leaving states and the heat and moisture
        transferred

        A leaving stream that comes out past saturation gets a warning:
        water would condense, or frost form, in the wheel, which the rated
        effectivenesses don't describe.

        Outdoor air at 35 °C on a summer day, cooled and dried by a
        building's return air at 24 °C::

            wheel = kj.exchangers.EnthalpyWheel()
            wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
            wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
            wheel.solve(sensible=0.75, latent=0.70)
            wheel.supply.T_out.to("degC")       # (28.13 ± 0.51) °C
            wheel.q.to("kW")                    # (23.8 ± 1.4) kW

        :param sensible: its sensible effectiveness, on the temperatures
        :param latent: its latent effectiveness, on the humidity ratios
            (default: 0, no moisture transferred)
        :returns: the wheel
        """
        _streams_given(self)
        asked = dict(sensible=sensible, latent=latent)
        sensible, latent = _number(sensible, "the sensible effectiveness"), _number(latent, "the latent effectiveness")
        if not (0 <= sensible <= 1 and 0 <= latent <= 1):
            raise ValueError("an effectiveness is between 0 and 1")
        supply, exhaust = self.supply, self.exhaust
        share = min(supply._flow, exhaust._flow)/supply._flow
        back = supply._flow/exhaust._flow
        T_2 = supply._T_in - sensible*share*(supply._T_in - exhaust._T_in)
        omega_2 = supply._omega_in - latent*share*(supply._omega_in - exhaust._omega_in)
        h = lambda T, omega: float(self._humid("specific_enthalpy", "J/kg", temperature=Quantity(T, "K"),       # noqa: E731
                                               humidity_ratio=omega))
        # the exhaust air takes up the water and the energy the supply air gives
        omega_4 = exhaust._omega_in + back*(supply._omega_in - omega_2)
        try:
            h_2 = h(T_2, omega_2)
            h_4 = exhaust._h_in + back*(supply._h_in - h_2)
            T_4 = float(self._humid("temperature", "K", specific_enthalpy=Quantity(h_4, "J/kg"), humidity_ratio=omega_4))
        except ValueError:
            raise ValueError("with these effectivenesses a stream would leave the wheel so far past saturation that "
                             "the humid air's properties can't be found: water would condense or frost form in the "
                             "wheel") from None
        relative = {}
        for name, T, omega in (("supply", T_2, omega_2), ("exhaust", T_4, omega_4)):
            most = float(self._humid("humidity_ratio", "", temperature=Quantity(T, "K"), relative_humidity=1.0))
            if omega <= most*(1 + 1e-9):
                relative[name] = min(float(self._humid("relative_humidity", "", temperature=Quantity(T, "K"),
                                                       humidity_ratio=min(omega, most))), 1.0)
                continue
            import warnings

            relative[name] = 1.0
            warnings.warn(f"the {name} air would leave the wheel past saturation, with {omega/most:.2f} times the water "
                          f"that saturated air holds at {T:.1f} K: water would condense or frost form in the wheel, "
                          "which the rated effectivenesses don't describe", RuntimeWarning, stacklevel=2)
        q = supply._flow*(supply._h_in - h_2)
        q_sensible = supply._flow*(supply._h_in - h(T_2, supply._omega_in))
        most = min(supply._flow, exhaust._flow)*(supply._h_in - exhaust._h_in)
        self._solution = dict(q=q, q_sensible=q_sensible, moisture=supply._flow*(supply._omega_in - omega_2),
                              out={"supply": dict(T=T_2, h=h_2, omega=omega_2, relative_humidity=relative["supply"]),
                                   "exhaust": dict(T=T_4, h=h_4, omega=omega_4, relative_humidity=relative["exhaust"])},
                              total=q/most if most else float("nan"), sensible=sensible, latent=latent)
        self._asked_for = asked
        self._formulas = _used("thermo.energy_recovery_sensible_effectiveness", "thermo.energy_recovery_latent_effectiveness",
                               "thermo.energy_recovery_total_effectiveness")
        return self

    _NOUN, _STREAMS, _SCALED, _SHARE = "the wheel", ("supply", "exhaust"), (), False

    def _takes_long(self):
        return False            # two states in and two out

    _SHOWN = ("supply.T_out", "supply.humidity_ratio_out", "q", "effectiveness")

    def off_design(self, stream: str, *, size: Callable[[Any], dict[str, Any]] | None = None,
                   **varied: Any) -> OffDesign:
        """Solve the wheel again as one input of the supply or the exhaust
        air changes: what it does off its design point

        The solved wheel is the design point. Give the stream, and the
        input that changes with its values: ``m_dot=``, ``T_in=``,
        ``relative_humidity=``, ``wet_bulb_temperature=`` or
        ``humidity_ratio=``. The wheel keeps its two rated
        effectivenesses.

        The energy a wheel recovers as the outdoor air gets hotter, its
        relative humidity staying at 50 %::

            wheel = kj.exchangers.EnthalpyWheel()
            wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
            wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
            wheel.solve(sensible=0.75, latent=0.70)         # the design point
            curves = wheel.off_design("supply", T_in=Quantity([28, 32, 36, 40], "degC"))
            curves["supply.T_out"].to("degC")   # 25.5, 27, 28.5 and 30 °C
            curves["q"].to("kW")                # 7.6192, 16.356, 26.448 and 38.182 kW

        :param stream: the stream whose input changes: ``"supply"`` or
            ``"exhaust"``
        :param size: a function of the changed input's value that gives
            :meth:`solve`'s arguments there, for effectivenesses that
            change with it, such as ``lambda m_dot: {"sensible":
            rated(m_dot), "latent": 0.6}``
        :param varied: the one input that changes, by name, with its values:
            a quantity that holds an array, or a list
        :returns: the results at each value
        """
        return _off_design(self, stream, size, None, None, varied)

    def _same_size(self, other, stream, factor, share):
        return dict(self._asked_for)

    def _solved(self):
        if self._solution is None:
            raise RuntimeError("solve the wheel first: solve(sensible=..., latent=...)")
        return self._solution

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the solution rests
        on, each with its source: the sensible, latent and total
        effectiveness of the rating standard"""
        self._solved()
        return list(self._formulas)

    def steps(self) -> Steps:
        """The solution's steps: the lines that find the same leaving
        states by hand with the library's formulas and the humid air's
        properties, shown as a ``%%kilojoule`` cell shows calculations

        In a ``%%kilojoule`` cell, a line that ends in the solved wheel
        (``wheel.solve(sensible=..., latent=...)``, or ``wheel``) shows
        them, with the stages that line shows. The stations are numbered
        as the standard numbers them: 1 and 2 the supply air entering and
        leaving, 3 and 4 the exhaust air.

        As the last line of any notebook cell the steps are shown, and
        printed they are the lines themselves::

            wheel = kj.exchangers.EnthalpyWheel()
            wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
            wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
            wheel.solve(sensible=0.75, latent=0.70)
            print(wheel.steps())    # 16 lines, from m_dot_min = m_dot_e to epsilon_t, to copy into a cell
            wheel.steps()           # those lines with their equations, their numbers and their results

        :returns: the steps; ``.source`` has the lines, to copy
        """
        solution = self._solved()
        from .display._steps import Steps

        supply, exhaust = self.supply, self.exhaust
        T_1 = supply._arguments["T_in"]
        given = dict(air=self._air, m_dot_s=supply.m_dot, m_dot_e=exhaust.m_dot,
                     T_1=T_1, T_3=exhaust._arguments["T_in"].to(T_1.units),
                     omega_1=supply.humidity_ratio_in, omega_3=exhaust.humidity_ratio_in,
                     epsilon_s=self._asked_for["sensible"], epsilon_l=self._asked_for["latent"])
        smaller = "m_dot_s" if supply._flow <= exhaust._flow else "m_dot_e"
        units = _scaled(abs(solution["q"]), "W")
        lines = [f"m_dot_min = {smaller}",
                 "#= formulas.energy_recovery_sensible_effectiveness",
                 '"Solved for the supply air\'s leaving temperature:"',
                 "T_2 = T_1 - epsilon_s*(m_dot_min/m_dot_s)*(T_1 - T_3)",
                 "#= formulas.energy_recovery_latent_effectiveness",
                 '"Solved for its leaving humidity ratio:"',
                 "omega_2 = omega_1 - epsilon_l*(m_dot_min/m_dot_s)*(omega_1 - omega_3)",
                 '"The exhaust air takes up the water the supply air gives, and the energy:"',
                 "omega_4 = omega_3 + (m_dot_s/m_dot_e)*(omega_1 - omega_2)",
                 "h_1 = air.h(T=T_1, omega=omega_1)", "h_2 = air.h(T=T_2, omega=omega_2)", "h_3 = air.h(T=T_3, omega=omega_3)",
                 "h_4 = h_3 + (m_dot_s/m_dot_e)*(h_1 - h_2)",
                 f"T_4 = air.T(h=h_4, omega=omega_4).to('{T_1.units:~}')",
                 f"q = (m_dot_s*(h_1 - h_2)).to('{units}')",
                 "epsilon_t = kj.formulas.energy_recovery_total_effectiveness(mdot_2=m_dot_s, mdot_min=m_dot_min, "
                 "h_1=h_1, h_2=h_2, h_3=h_3)"]
        return Steps("\n".join(lines), given)

    def _kj_steps_(self, stages):
        # not solved yet, there are none: the line shows what the tool is
        return self.steps()._kj_steps_(stages) if self._solution is not None else ""

    @_result
    def q(self) -> Quantity:
        """The energy the supply air gives the exhaust air, heat and
        moisture together: negative when the supply air is the one that
        gains, as in winter"""
        return Quantity(self._solved()["q"], "W")

    @_result
    def q_sensible(self) -> Quantity:
        """The part of it that is the supply air's change of temperature,
        at its entering humidity ratio"""
        return Quantity(self._solved()["q_sensible"], "W")

    @_result
    def q_latent(self) -> Quantity:
        """The part of it that is the moisture transferred"""
        solution = self._solved()
        return Quantity(solution["q"] - solution["q_sensible"], "W")

    @_result
    def moisture(self) -> Quantity:
        """The water the supply air gives the exhaust air: negative when
        the supply air is the one that is humidified"""
        return Quantity(self._solved()["moisture"], "kg/s")

    @_result
    def effectiveness(self) -> Quantity:
        """Its total effectiveness: the supply air's change of enthalpy
        over the most possible, the smaller flow times the difference
        between the two entering enthalpies"""
        return Quantity(self._solved()["total"], "")

    def __repr__(self):
        return "EnthalpyWheel()"

    def table(self) -> str:
        """The streams and the solution, as text to print::

            wheel = kj.exchangers.EnthalpyWheel()
            wheel.supply(m_dot=Quantity(1.2, "kg/s"), T_in=Quantity(35, "degC"), relative_humidity=0.5)
            wheel.exhaust(m_dot=Quantity(1.0, "kg/s"), T_in=Quantity(24, "degC"), relative_humidity=0.5)
            wheel.solve(sensible=0.75, latent=0.70)
            print(wheel.table())    # each stream's temperature (K) and humidity ratio in and out, then the results

        :returns: the text, a line for each stream and for each result
        """
        solution = self._solved()
        rows = [("stream", "kg/s", "T in (K)", "omega in", "T out (K)", "omega out")]
        for name in self._STREAMS:
            air = getattr(self, name)
            rows.append((name, _tools.shown_number(air.m_dot, "kg/s"), _tools.shown_number(air.T_in, "K", ".2f"),
                         _tools.shown_number(air.humidity_ratio_in, _HUMIDITY_RATIO), _tools.shown_number(air.T_out, "K", ".2f"),
                         _tools.shown_number(air.humidity_ratio_out, _HUMIDITY_RATIO)))
        units = _scaled(abs(solution["q"]), "W")
        rated = (_tools.shown_number(self._asked_for[name], "", ".3f") for name in ("sensible", "latent"))
        return "\n".join([
            "energy recovery wheel", *_aligned(rows, "<>>>>>"),
            "effectiveness: sensible {}, latent {}, ".format(*rated) + f"total {_shown(self.effectiveness)}",
            f"q = {_shown(self.q, units)}, {_shown(self.q_sensible, units)} of it sensible and {_shown(self.q_latent, units)} latent",
            f"moisture = {_shown(self.moisture)}"])


# -------------------------------------------------------------- off design

#: inputs of which a stream is given one: a changed one takes the others' place
_ALTERNATIVES = (("T_in", "x_in", "h_in"), ("relative_humidity", "wet_bulb_temperature", "humidity_ratio"))

#: the inputs that can change, with their units
_INPUT_UNITS = {"m_dot": "kg/s", "C": "W/K", "c_p": "J/kg/K", "T": "K", "T_in": "K", "p": "Pa", "h_in": "J/kg", "x_in": "",
                "wet_bulb_temperature": "K", "relative_humidity": "", "humidity_ratio": ""}

_INPUT_LABELS = {"m_dot": "mass flow rate", "C": "heat capacity rate", "c_p": "specific heat", "T": "temperature",
                 "T_in": "inlet temperature", "p": "pressure", "h_in": "inlet enthalpy", "x_in": "inlet quality",
                 "wet_bulb_temperature": "wet-bulb temperature", "relative_humidity": "relative humidity",
                 "humidity_ratio": "humidity ratio"}

_RESULT_LABELS = {"q": "heat rate", "hot.T_out": "hot outlet", "cold.T_out": "cold outlet", "UA": "UA", "U": "U",
                  "water.T_out": "water outlet", "NTU": "transfer units", "q_sensible": "sensible", "q_latent": "latent",
                  "air.T_out": "air outlet", "coolant.T_out": "coolant outlet", "water.T": "spray water",
                  "water.T_max": "warmest water", "fluid.T_out": "fluid outlet", "evaporation": "water evaporated",
                  "supply.T_out": "supply outlet", "exhaust.T_out": "exhaust outlet",
                  "supply.humidity_ratio_out": "supply humidity ratio", "exhaust.humidity_ratio_out": "exhaust humidity ratio",
                  "air.humidity_ratio_out": "humidity ratio out", "q_max": "most heat possible",
                  "mean_temperature_difference": "mean temperature difference"}


def _owner(stream):
    """Whose input it is, in words"""
    return f"{_whose(stream)}'s"


def _swept(values, name):
    """The values an input takes, as a list of quantities (plain numbers,
    for an input without units)"""
    units = _INPUT_UNITS[name]
    if hasattr(values, "units"):
        # a curve is what the tool does at exactly these values, so they have no uncertainty
        return [Quantity(float(one), values.units) for one in np.atleast_1d(values.magnitude)]
    if isinstance(values, (str, bytes)):
        raise TypeError(f"give {name} its values as a quantity that holds an array, or a list")
    values = [values] if np.ndim(values) == 0 else list(values)
    if units and not all(hasattr(one, "units") for one in values):
        raise TypeError(f"{name} has units, so its values are given as a quantity that holds an array (in {units}, or "
                        "anything that converts), or a list of quantities, not as plain numbers")
    return [_uncertainty.without(one) for one in values] if units else [_number(one, name) for one in values]


def _said(value):
    return f"{value:.5g~P}" if hasattr(value, "units") else f"{value:.5g}"


def _design_input(stream, name):
    """What a stream of the design point has for an input, where that is known"""
    found = stream._arguments.get(name)
    if found is not None:
        return found if _INPUT_UNITS[name] else _number(found, name)
    if name == "C":
        return stream.C
    if name == "wet_bulb_temperature":
        return Quantity(stream._T_wb, "K")
    if name == "humidity_ratio":
        return stream._omega_in
    return None


def _rebuilt(tool, stream, name, value):
    """The same tool, unsolved, with one input of one stream changed"""
    other = type(tool)(**tool._made)
    for key in tool._STREAMS:
        arguments = dict(getattr(tool, key)._arguments)
        if key == stream:
            for group in _ALTERNATIVES:
                if name in group:
                    arguments.update({one: None for one in group if one in arguments})
            if name == "C":
                arguments.update({one: None for one in ("m_dot", "c_p") if one in arguments})
            arguments[name] = value
        getattr(other, key)(**arguments)
    return other


def _off_design(tool, stream, size, share, exponent, varied):
    """A solved tool, solved again at its size for each value of one input"""
    tool._solved()
    if stream not in tool._STREAMS:
        raise ValueError(f"the streams are {' and '.join(repr(one) for one in tool._STREAMS)}; not {stream!r}")
    if len(varied) != 1:
        raise TypeError("give the one input that changes, with its values: m_dot=..., T_in=...")
    (name, values), = varied.items()
    given = getattr(tool, stream)
    arguments = given._arguments
    can = [key for key in inspect.signature(given).parameters if key in _INPUT_UNITS]
    if name not in can:
        raise TypeError(f"{_owner(stream)} inputs that can change are {', '.join(can)}; not {name}")
    if name == "T" and arguments["T"] is None:
        raise TypeError(f"{_whose(stream)} was given an inlet temperature: change T_in")
    if name != "T" and arguments.get("T") is not None:
        raise TypeError(f"{_whose(stream)} stays at one temperature: change T, not {name}")
    values = _swept(values, name)
    if not values:
        raise ValueError(f"give {name} one value at least")
    if name == "m_dot" and arguments.get("m_dot") is None:
        raise TypeError(f"{_owner(stream)} flow was given as its heat capacity rate: change C")
    if name == "C" and arguments.get("fluid") is not None:
        raise TypeError(f"{_owner(stream)} heat capacity rate isn't a number to change: its properties are looked up, so "
                        "change m_dot")
    design = _design_input(given, name)
    scaled = share is not None or exponent is not None
    said = "resistance_share and flow_exponent" if tool._SHARE else "flow_exponent"
    if size is not None and (scaled or not callable(size)):
        raise TypeError(f"size is a function of the changed input's value that gives solve()'s arguments, in place of {said}")
    if scaled:
        if name not in ("m_dot", "C"):
            raise TypeError(f"{said} {'say' if tool._SHARE else 'says'} how a conductance changes with a flow rate: with "
                            "m_dot or C")
        if stream not in tool._SCALED:
            raise TypeError(f"{_owner(stream)} flow rate changes more than one conductance of {tool._NOUN}: give size a "
                            "function that makes them for each flow rate")
        if exponent is None or (tool._SHARE and share is None):
            raise TypeError("give resistance_share and flow_exponent together: the share of the design resistance on "
                            "that stream's side, and the power of the flow rate its convection coefficient goes with")
        _number(exponent, "flow_exponent")
        if share is not None and not 0 <= _number(share, "resistance_share") <= 1:
            raise ValueError("resistance_share is between 0 and 1")
        tool._same_size(tool, stream, 1.0, share)
    points = []
    for value in values:
        try:
            other = _rebuilt(tool, stream, name, value)
            if size is not None:
                held = size(value)
                if not isinstance(held, dict):
                    raise TypeError("size must give solve()'s arguments as a dict, such as {'UA': ...}")
            else:
                factor = (value/design).to("")**exponent if scaled else 1.0
                held = tool._same_size(other, stream, factor, share)
            points.append(other.solve(**held))
        except (TypeError, ValueError, RuntimeError) as error:
            raise type(error)(f"at {name} = {_said(value)}: {error}") from error
    return OffDesign(tool, stream, name, values, points, design, share, exponent, size is not None)


def _shown(value, units=None):
    """A result as it prints by itself, with its uncertainty, in `units` if given"""
    # an overall coefficient's units the way they are written: W/m²/K
    return _tools.shown(value, units).replace("W/K/m²", "W/m²/K")


def _display(values, units=None):
    """Values in the units the curves show them in, with those units'
    name and the units themselves: °C for temperatures and kW for heat
    rates of 1 kW or more, unless `units` says otherwise"""
    if not hasattr(values, "units"):
        return np.asarray(values, dtype=float), "", None
    if units is not None:
        values = values.to(units)
    elif values.units == Quantity(1.0, "K").units:
        values = values.to("degC")
    elif values.units == Quantity(1.0, "W").units and np.max(np.abs(values.magnitude)) >= 1000:
        values = values.to("kW")
    # an overall coefficient's units the way they are written: W/m²/K
    name = f"{values.units:~P}".replace("W/K/m²", "W/m²/K")
    return np.asarray(values.magnitude, dtype=float), name, values.units


def _point(value, units):
    """One value in the units a curve is shown in"""
    return np.array([value.to(units).magnitude if hasattr(value, "units") else float(value)])


def _named(tool, name):
    """A result of a solved tool by its name, such as ``q`` or ``hot.T_out``"""
    found = tool
    try:
        for part in name.split("."):
            found = getattr(found, part)
    except AttributeError as error:
        if str(error).startswith(("'", "type object")):
            raise AttributeError(f"{type(tool).__name__} has no result {name!r}") from None
        raise
    if callable(found):
        raise AttributeError(f"{name!r} of {type(tool).__name__} is not a number or a quantity")
    return found


class OffDesign:
    """What a solved exchanger, tower, coil, cooler or wheel does off its
    design point: its results as one input changes, its size held

    A tool's ``off_design`` makes one::

        curves = hx.off_design("cold", m_dot=Quantity([0.5, 1.0, 1.5, 2.0], "kg/s"))
        curves["q"], curves["hot.T_out"], curves["effectiveness"]
        curves.plot("hot.T_out", "cold.T_out")
        print(curves.table())

    A result is named as on the tool, a stream's with the stream in front
    (``"hot.T_out"``). ``design`` is the tool at its design point, and
    ``points`` the tool solved at each value, for anything else of it:
    ``curves.points[0].steps()``.

    :param design: the tool at its design point
    :param stream: the stream whose input changes
    :param name: the input that changes
    :param values: its values
    :param points: the tool, solved at each value
    :param at_design: the input's value at the design point, where that
        is known
    :param resistance_share: the share of the design resistance on the
        stream's side, when one was given
    :param flow_exponent: the power of the flow rate a conductance goes
        with, when one was given
    :param by_size: whether a function gave the size at each value
    """

    def __init__(self, design: Any, stream: str, name: str, values: list[Any], points: list[Any], at_design: Any,
                 resistance_share: float | None, flow_exponent: float | None, by_size: bool) -> None:
        #: the tool at its design point
        self.design = design
        #: the stream whose input changes
        self.stream = stream
        #: the input that changes
        self.name = name
        #: the tool, solved at each value
        self.points = points
        #: the share of the design resistance on the stream's side, when one was given
        self.resistance_share = resistance_share
        #: the power of the flow rate a conductance goes with, when one was given
        self.flow_exponent = flow_exponent
        self._values, self._at_design, self._by_size = values, at_design, by_size

    @property
    def values(self) -> Quantity | np.ndarray:
        """The values of the input that changes, as an array"""
        first = self._values[0]
        if not hasattr(first, "units"):
            return np.array(self._values, dtype=float)
        return Quantity(np.array([one.to(first.units).magnitude for one in self._values], dtype=float), first.units)

    def __getitem__(self, result: str) -> Quantity | np.ndarray:
        found = [_named(point, result) for point in self.points]
        first = found[0]
        if not hasattr(first, "units"):
            return np.array(found, dtype=float)
        found = [one.to(first.units) for one in found]
        with _uncertainty.untracked():
            values = Quantity(np.array([one.magnitude for one in found], dtype=float), first.units)
        return _uncertainty.attach(values, _uncertainty.gathered([_uncertainty.spread_of(one) for one in found], (len(found),)))

    def __len__(self) -> int:
        return len(self.points)

    @property
    def formulas(self) -> list[Formula]:
        """The formulas of :mod:`kilojoule.formulas` that the curves rest on,
        each with its source: the design point's, and the ones that say how
        a conductance changes with a flow rate when `resistance_share` or
        `flow_exponent` was given"""
        added = []
        if self.flow_exponent is not None:
            added = ["heat_transfer.off_design_conductance"] if self.resistance_share is not None else []
            added.append("heat_transfer.coefficient_flow_factor")
        found = list(self.design.formulas)
        return found + [formula for formula in _used(*added) if formula not in found]

    def _shown(self):
        names = list(self.design._SHOWN)
        if self.resistance_share is not None:
            names.append("UA")
        return names

    def _input_label(self):
        return f"{_owner(self.stream)[4:]} {_INPUT_LABELS[self.name]}"

    def _columns(self, results):
        """The table's columns: each one's heading, its units and its cells' text"""
        columns = []
        for label, values in [(self._input_label(), self.values),
                              *((_RESULT_LABELS.get(name, name), self[name]) for name in results or self._shown())]:
            numbers, units, unit = _display(values)
            columns.append((label, units, [f"{number:.5g}" if unit is None else _tools.shown_number(value, unit)
                                           for number, value in zip(numbers, values)]))
        return columns

    def table(self, *results: str) -> str:
        """The results at each value, as text to print::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            curves = hx.off_design("cold", m_dot=Quantity([0.5, 1.0, 1.5, 2.0], "kg/s"))
            print(curves.table())               # a row for each flow rate: q, the two outlets, the effectiveness
            print(curves.table("q", "NTU"))     # the heat rate and the transfer units alone

        :param results: the results to list, by name (default: the tool's
            main ones)
        :returns: a table, a row for each value
        """
        columns = self._columns(results)
        heads = [f"{label} ({units})" if units else label for label, units, _ in columns]
        cells = [column for _, _, column in columns]
        widths = [max(len(head), *(len(cell) for cell in column)) for head, column in zip(heads, cells)]
        lines = ["  ".join(head.rjust(width) for head, width in zip(heads, widths))]
        lines += ["  ".join(column[row].rjust(width) for column, width in zip(cells, widths))
                  for row in range(len(self.points))]
        return "\n".join(lines)

    def _markdown_table(self, results=(), most=12):
        """The table as Markdown, `most` rows of it at the most, evenly spread"""
        columns = self._columns(results)
        rows = range(len(self.points))
        if len(rows) > most:
            rows = sorted({round(k*(len(self.points) - 1)/(most - 1)) for k in range(most)})
        heads = [f"{label} ({units})" if units else label for label, units, _ in columns]
        lines = ["| " + " | ".join(heads) + " |", "|" + " --- |"*len(heads)]
        lines += ["| " + " | ".join(cells[row] for _, _, cells in columns) + " |" for row in rows]
        return "\n".join(lines), len(rows)

    def _repr_markdown_(self):
        return self._markdown_table(most=len(self.points))[0]

    def __repr__(self):
        return (f"OffDesign({self.design!r}, {_owner(self.stream)[4:]} {self.name}, {len(self.points)} "
                f"value{'s' if len(self.points) != 1 else ''})")

    def plot(self, *results: str, ax: Any = None, x_units: str | None = None, y_units: str | None = None) -> Any:
        """Plot results against the input that changes, in the colors and
        line weights of :mod:`kilojoule.figures`, with the design point
        marked::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            curves = hx.off_design("cold", m_dot=Quantity([0.5, 1.0, 1.5, 2.0], "kg/s"))
            curves.plot("hot.T_out", "cold.T_out")      # the two outlets in °C against the cold stream's flow rate
            curves.plot("q", y_units="W")               # another figure: the heat rate, in W in place of kW

        :param results: the results to plot, by name; they share one axis,
            so they need the same units (default: the tool's first result)
        :param ax: Matplotlib axes to draw on (default: a new figure)
        :param x_units: the units of the input that changes (default: as
            it was given; °C for a temperature)
        :param y_units: the results' units (default: °C for temperatures,
            kW for heat rates of 1 kW or more)
        :returns: the Matplotlib axes
        """
        import matplotlib.pyplot as plt

        from . import figures, styles

        names = list(results) or self._shown()[:1]
        x, x_shown, x_unit = _display(self.values, x_units)
        with _uncertainty.untracked():      # the curves are the values alone
            curves = [(name, *_display(self[name], y_units)) for name in names]
            at_design = {name: _named(self.design, name) for name in names} if self._at_design is not None else {}
        if len({units for _, _, units, _ in curves}) > 1:
            raise ValueError("results on one plot need the same units: " + ", ".join(
                f"{name} is in {units or 'no units'}" for name, _, units, _ in curves) + "; plot them one at a time")
        if ax is None:
            _, ax = plt.subplots(figsize=(4.8, 3.4))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(figures.LW["thin"])
                ax.spines[side].set_color(figures.INK2)
            ax.tick_params(width=figures.LW["thin"], length=3)
            ax.grid(True, color="#e6e6e6", lw=figures.LW["grid"], zorder=0)
            ax.set_axisbelow(True)
        plain = styles.no_color
        colors = [figures.ROLE["flow"], figures.ROLE["heat"], figures.ROLE["radiation"], figures.INK2]
        dashes = ["-", "--", "-.", ":"]
        for k, (name, y, _, _) in enumerate(curves):
            color = figures.ROLE["heat"] if name.startswith("hot") else (
                figures.ROLE["flow"] if name.startswith("cold") else colors[k % 4])
            ax.plot(x, y, color=figures.INK if plain else color, ls=dashes[k % 4] if plain else "-",
                    lw=figures.LW["data"], label=_RESULT_LABELS.get(name, name))
        marked = self._at_design is not None
        for k, (name, _, _, unit) in enumerate(curves if marked else ()):
            ax.plot(_point(self._at_design, x_unit), _point(at_design[name], unit), ls="", marker="o", ms=5,
                    mfc="white", mec=figures.INK, mew=figures.LW["thin"], zorder=5, label=None if k else "design")
        label = self._input_label()
        ax.set_xlabel(f"{label[0].upper()}{label[1:]}" + (f" ({x_shown})" if x_shown else ""))
        units = curves[0][2]
        if len(curves) == 1:
            label = _RESULT_LABELS.get(names[0], names[0])
            ax.set_ylabel(f"{label[0].upper()}{label[1:]}" + (f" ({units})" if units else ""))
        else:
            kind = {"°C": "Temperature", "K": "Temperature", "kW": "Heat rate", "W": "Heat rate"}.get(units, "")
            ax.set_ylabel(f"{kind} ({units})" if kind and units else kind or units)
        if len(curves) > 1 or marked:
            ax.legend(frameon=False, fontsize="small")
        return ax

    def steps(self, point: int = -1) -> Steps:
        """The curves' steps, shown as a ``%%kilojoule`` cell shows
        calculations: what is held, how a conductance changes with the
        flow rate when `flow_exponent` was given, worked at one value, and the results at each value

        In a ``%%kilojoule`` cell, a line that ends in the curves shows
        them. ``curves.points[k].steps()`` has every step of the tool at
        one value. As the last line of any notebook cell they are shown
        too::

            hx = kj.exchangers.HeatExchanger("shell and tube", shell="E", tube_passes=2)
            hx.hot(C=Quantity(4.2, "kW/K"), T_in=Quantity(150, "degC"))
            hx.cold(m_dot=Quantity(1.5, "kg/s"), c_p=Quantity(4.18, "kJ/kg/K"), T_in=Quantity(20, "degC"))
            hx.solve(UA=Quantity(9, "kW/K"))
            curves = hx.off_design("cold", m_dot=Quantity([0.5, 1.0, 1.5, 2.0], "kg/s"),
                                   resistance_share=0.4, flow_exponent=0.8)
            curves.steps()      # the conductance worked at 2 kg/s, 9806.4 W/K, then the results at each flow rate
            curves.steps(0)     # the same worked at the first value, 0.5 kg/s

        :param point: which value the lines are worked at, by its place
            in the values (default: the last)
        :returns: the steps; ``.source`` has the lines
        """
        from .display._steps import Steps

        design, stream, name = self.design, self.stream, self.name
        noun, what = design._NOUN, f"{_owner(stream)} {_INPUT_LABELS[name]}"
        chosen, value = self.points[point], self._values[point]
        lines, given = [], {}
        flow = "m_dot" if name == "m_dot" else "C"
        if self._by_size:
            lines.append(f'"Off its design point, {noun} has at each value of {what} the size that the function '
                         'given as size says."')
        elif self.flow_exponent is None:
            lines.append(f'"Off its design point {noun} keeps its size, and only {what} changes."')
        else:
            given.update({flow: value, f"{flow}_d": self._at_design, "n": self.flow_exponent})
            ratio = "the flow rate" if name == "m_dot" else "the heat capacity rate (the specific heat staying the same)"
            if self.resistance_share is not None:
                given.update(UA_d=design.UA, s=self.resistance_share)
                lines.append(
                    f'"Off its design point {noun} keeps its size, and only {what} changes. Its conductance changes '
                    f'because that stream\'s convection coefficient does, with {ratio} to the power n. At the design '
                    'point that stream\'s side has the share s of the resistance between the two streams:"')
                if name == "m_dot":
                    lines.append("UA = kj.formulas.off_design_conductance(UA_d=UA_d, s=s, mdot=m_dot, mdot_d=m_dot_d, n=n)")
                else:
                    lines += ["#= formulas.off_design_conductance",
                              "UA = (UA_d/(s*(C/C_d)**(-n) + 1 - s)).to('W/K')"]
            else:
                symbol, given_size = design._scaled_name(stream)
                given[f"{symbol}_d"] = given_size
                lines.append(
                    f'"Off its design point {noun} keeps its size, and only {what} changes. The conductance that '
                    f'depends on it changes with {ratio} to the power n:"')
                if name == "m_dot":
                    lines.append("h_ratio = kj.formulas.coefficient_flow_factor(mdot=m_dot, mdot_d=m_dot_d, n=n)")
                else:
                    lines += ["#= formulas.coefficient_flow_factor", "h_ratio = ((C/C_d)**n).to('')"]
                lines.append(f"{symbol} = {symbol}_d*h_ratio")
                if isinstance(chosen, CoolingTower):
                    given["m_dot_w"] = chosen.water.m_dot
                    lines += ['"The tower\'s transfer units are that conductance over the water\'s flow rate:"',
                              "Me = (KA/m_dot_w).to('')"]
        rows = []
        for result in self._shown():
            found = _named(chosen, result)
            rows.append((_RESULT_LABELS.get(result, result), _shown(found, _display(found)[2])))
        table, shown = self._markdown_table()
        every = "each value" if shown == len(self.points) else f"{shown} of the {len(self.points)} values"
        lines += [f'"With that, {noun} is solved as at its design point. With {what} at {_said(value)}:"', _results(rows),
                  f'"The same at {every} of {what}:"', f'"""\n{table}\n"""']
        return Steps("\n".join(lines), given)

    def _kj_steps_(self, stages):
        return self.steps()._kj_steps_(stages)
