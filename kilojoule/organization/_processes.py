"""The processes table (:class:`ProcessTable`): heat, work and the change
in each property from one state to another"""

from __future__ import annotations

import pint
import re
from typing import TYPE_CHECKING, Any, Sequence

from .. import organization as _package  # its settings are read where they're used, so a new value takes effect
from ..units import Quantity, substances_of, to_keeping_substance, with_substance
from ..common import get_caller_namespace
from .._showcalc import unknowns as _unknowns
from ..references import _sources
from ._columns import (
    Column, ColumnRange, SUBSTANCE, _index_text, _natural_key, _rows_define, _species_gas, species_key,
    species_label,
)
from ._states import PATH, QuantityTable, _SEPARATOR
from . import pd

if TYPE_CHECKING:
    from collections.abc import Mapping
    from ..reactions import Reaction
    from ..substances import Substance
    from ._columns import SubstanceColumn
    from ._states import _Row

def process_id(key: Any) -> str:
    """The ID a process index names: ``'2-3'`` for ``(2, 3)`` or
    ``'2-3'``, the name itself for a process named for its equipment
    (``'comp'``)"""
    if isinstance(key, tuple):
        if len(key) != 2:
            raise KeyError(f"A process goes from one state to another, q[2, 3]; got {key!r}")
        return _SEPARATOR.join(str(state) for state in key)
    return str(key)


def process_states(pid: str) -> tuple[str, str] | None:
    """The two states a process ID names, ``('2', '3')`` for ``'2-3'``,
    or ``None`` for a name such as ``'comp'``"""
    parts = pid.split(_SEPARATOR)
    if len(parts) == 2 and all(parts):
        return tuple(parts)
    return None


def _process_text(pid):
    """A process ID as it's written in an index: ``2, 3`` or ``'comp'``"""
    pair = process_states(pid)
    if pair is None:
        return _index_text(pid)
    return ", ".join(_index_text(state) for state in pair)


def _mixture_name(state):
    """The abbreviation of the mixture a reaction makes state `state`:
    its ID (P, kg_P), or ``mix2`` for one that can't be in a unit's
    name (a number)"""
    state = str(state)
    if state.isidentifier():
        return state
    return "mix" + re.sub(r"\W", "_", state)


def _reaction_basis(reaction, basis):
    """The factor on a reaction's coefficients that gives one species
    the amount `basis`; 1 for none"""
    if basis is None:
        return 1.0
    if not isinstance(basis, Quantity):
        raise TypeError(f"basis= is an amount of one species, Quantity(1, 'kmol_C3H8'); got "
                        f"{basis!r}")
    named = substances_of(basis)
    if len(named) != 1:
        raise ValueError(f"basis= names one species in its units, as Quantity(1, 'kmol_C3H8'); "
                         f"got {basis.units:~P}")
    sub = next(iter(named))
    sides = [sum(group.get(sub, 0) for group in groups)
             for groups in (reaction.reactants, reaction.products)]
    if all(sides) or not any(sides):
        where = "both sides of" if all(sides) else "not in"
        raise ValueError(f"basis=: {sub.name} is {where} {reaction.equation!r}; give the amount "
                         f"of a species on one side")
    try:
        amount = to_keeping_substance(basis, "kmol")
    except pint.DimensionalityError:
        amount = to_keeping_substance(basis / sub.M, "kmol")
    return amount.magnitude / float(sides[0] or sides[1])


def _stream_ids(states, which):
    """The state IDs of a process's inlets or outlets, from one state or
    a list of them, as a tuple"""
    if isinstance(states, (list, tuple, set)):
        ids = tuple(str(state) for state in states)
        if not ids:
            raise ValueError(f"A process needs at least one {which}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"A process's {which}s are different states; got {list(states)!r}")
        return ids
    return (str(states),)


def _process_label(pid):
    """A process ID as the table shows it: $2\\to 3$, or its name"""
    pair = process_states(pid)
    if pair is None:
        return pid
    return f"${pair[0]} \\to {pair[1]}$"


class ProcessColumn(Column):
    """A column of the processes table (``q``, ``Wdot``): a value for each
    process

    ``q[2, 3]`` is the entry for the process from state 2 to state 3, the
    same entry as ``q["2-3"]``. ``Wdot["comp"]`` is the entry of a process
    named for its equipment. :meth:`net` adds the entries around a cycle.

    The heat transfers of a cycle, and its compressor's power::

        q[2, 3] = Quantity(1200, "kJ/kg")     # heat added from state 2 to state 3
        q[4, 1] = Quantity(-750, "kJ/kg")     # heat given off from 4 to 1: out is negative
        q[2, 3]                               # 1200 kJ/kg
        (1, 2) in q                           # False: no heat transfer from 1 to 2
        Wdot["comp"] = Quantity(-15, "kW")    # work in is negative

    :param property_symbol: the column's name, such as ``"q"``
    :param units: the units its values are kept in (default: the unit
        system's for its name)
    :param unit_system: the unit system to take the units from, as for
        :class:`Column`
    """

    def __init__(self, property_symbol: str | None = None, units: str | None = None, unit_system: str = "SI_C") -> None:
        super().__init__(property_symbol, units=units, unit_system=unit_system)
        if property_symbol is not None:
            _package.process_symbols.add(str(property_symbol))

    def __repr__(self):
        return f"<kilojoule.ProcessColumn for {self.property_symbol}>"

    def set_units(self, units: str | None = None, display: str | None = None) -> None:
        """As for :class:`Column`; the units of a column ``setup()`` gives
        the processes table (``q``, ``Wdot``) come from its kind of
        quantity when not given"""
        if units is None and self.property_symbol is not None:
            from .._setup import process_units

            units = process_units(str(self.property_symbol), self.unit_system)
        super().set_units(units, display)

    def __getitem__(self, item):
        """A process's value, ``q[2, 3]``; ``q[:]`` is every process the
        column has a value for, as a :class:`ColumnRange`"""
        if isinstance(item, slice):
            if item != slice(None):
                raise TypeError(f"A process column has no ranges: name its processes, "
                                f"{self.property_symbol}[1, 2], or take them all, "
                                f"{self.property_symbol}[:]")
            return ColumnRange(self, self.states)
        return super().__getitem__(item)

    def entry_index(self, key: str) -> str:
        """An entry's index as Python code: ``2, 3`` or ``'comp'``"""
        return _process_text(key)

    def _key(self, item):
        return process_id(item)

    def index_text(self, key: str) -> str:
        """``2,3`` for process ``'2-3'``, as in ``q[2,3]``"""
        pair = process_states(key)
        return key if pair is None else ",".join(pair)

    @property
    def states(self) -> list[str]:
        """The processes the column has a value for, in the table's order"""
        if self.table is not None:
            return [pid for pid in self.table.rows if pid in self.dict]
        return sorted(self.dict, key=_natural_key)

    processes = states

    def cycle(self, *states: str | int) -> list[str]:
        """The names of the processes around a cycle through some states,
        back to the first: ``q.cycle(1, 2, 3)`` is ``["1-2", "2-3",
        "3-1"]``

        The four processes of a cycle with four states::

            q.cycle(1, 2, 3, 4)               # ['1-2', '2-3', '3-4', '4-1']

        :param *states: the cycle's states, in order
        :returns: the processes' names
        """
        if len(states) < 2:
            raise TypeError(f"A cycle goes through two states or more, in order, as in {self.property_symbol}.net(1, 2, 3, 4)"
                            f" or {self.property_symbol}.cycle(1, 2, 3, 4); got {', '.join(map(str, states)) or 'none'}")
        ids = [str(state) for state in states]
        return [process_id(pair) for pair in zip(ids, ids[1:] + ids[:1])]

    def net(self, *states: str | int) -> Quantity:
        """The sum of the column's entries around a cycle:
        ``q.net(1, 2, 3, 4)`` is ``q[1, 2] + q[2, 3] + q[3, 4] + q[4, 1]``

        Each entry keeps its sign, so heat transfer out is negative. A
        process with no entry adds nothing, and a ``%%kilojoule`` cell
        shows it as a 0 in the sum.

        The net work of a cycle, and its thermal efficiency::

            w[1, 2] = Quantity(-250, "kJ/kg")     # work in, at the compressor
            w[3, 4] = Quantity(700, "kJ/kg")      # work out, at the turbine
            q[2, 3] = Quantity(1200, "kJ/kg")     # heat added
            w_net = w.net(1, 2, 3, 4)             # 450 kJ/kg
            eta_th = w_net/q[2, 3]                # 0.375

        :param *states: the cycle's states, in order; the last process
            goes from the last state back to the first
        :returns: the sum, in the column's units
        """
        from .._showcalc.unknowns import entry_unknown

        total = None
        for pid in self.cycle(*states):
            value = self.dict.get(pid)
            if value is None:
                value = entry_unknown(self, pid)
            if value is None:
                continue
            total = value if total is None else total + value
        if total is None:
            return Quantity(0, self.units) if self.units is not None else 0
        return total


DIFFERENCE_PREFIX = "Delta_"
"""The start of a difference column's name: ``Delta_h`` for ``h``"""


def _difference_units(column):
    """The units of the change in a states column's property: its own,
    or for a temperature shown in degC (degF), delta_degC (delta_degF)"""
    if column.display_units in ("degC", "degF"):
        return "delta_" + column.display_units
    return column.units


def has_difference(column: Column | SubstanceColumn) -> bool:
    """Whether a states column's property has a change over a process:
    a column with units that aren't dimensionless, other than a
    substance's constants (M, R, c_v, c_p)"""
    from .._setup import CONSTANT_PROPERTIES

    if column.units is None or column.property_symbol == SUBSTANCE:
        return False
    if column.property_symbol in CONSTANT_PROPERTIES:
        return False
    try:
        return not Quantity(1, column.units).dimensionless
    except Exception:
        return False


#: The states columns a state's amount is read from, in order, to weight
#: a per-amount value: per unit of dry air or water (humid air, before m,
#: since a plain kg times kJ/kg_a is kJ too), per unit mass (m), or per
#: mole (N, through the molar mass); and their rates
_WEIGHTS = {"amount": ("m_a", "m_w", "m", "N"), "rate": ("mdot_a", "mdot_w", "mdot")}

#: Extensive states columns that are a weighted value too, for a state
#: with no value of its own: m·v is Vol, mdot·v is Vdot, m·phi is X and
#: mdot·psi is Xdot
_WEIGHTED_SOURCES = {"Vol": ("v", "amount"), "Vdot": ("v", "rate"),
                     "X": ("phi", "amount"), "Xdot": ("psi", "rate")}


def _molar_mass(states, state):
    """A state's molar mass: its M, else its substance's; or None"""
    column = states.dict.get("M")
    M = column.dict.get(state) if column is not None else None
    if M is None:
        substance = states._state_substance(state)
        if isinstance(substance, str):
            from .. import substances

            try:
                substance = substances.get(substance)
            except Exception:
                substance = None
        M = getattr(substance, "M", None)
    return M if isinstance(M, Quantity) else None


def weighted(states: QuantityTable, state: str, value: Quantity | None, basis: str,
             units: str | None = None) -> Quantity | None:
    """A per-amount `value` of `state` times the state's own amount,
    ``m[2]*h[2]`` (`basis` ``"amount"``) or ``mdot[2]*h[2]`` (``"rate"``),
    in `units`; or ``None`` if the state has no amount that fits

    The amount is the first of m_a, m_w, m and N (as N·M), or of
    mdot_a, mdot_w and mdot, that the state has and that gives `units`:
    humid air's h, per kg of dry air, is weighted by m_a.
    """
    if not isinstance(value, Quantity):
        return None
    for name in _WEIGHTS[basis]:
        column = states.dict.get(name)
        amount = column.dict.get(state) if column is not None else None
        if not isinstance(amount, Quantity):
            continue
        if name == "N":
            M = _molar_mass(states, state)
            if M is None:
                continue
            amount = amount * M
        product = amount * value
        try:
            return product.to(units) if units is not None else product.to_reduced_units()
        except pint.DimensionalityError:
            continue
    return None


#: a species' molar property: the states column that may hold it, the
#: ideal gas's method, and whether it needs the partial pressure
_MOLAR = {"u": (None, "u_molar", False), "h": ("h_molar", "h_molar", False),
          "s": ("s_molar", "s_molar", True), "g": ("g_molar", "g_molar", True)}
_R_MOLAR = Quantity(8.31446261815324, "kJ/kmol/K")


def species_terms(states: QuantityTable, state: str, source: str) -> list[tuple[Substance, Quantity, Quantity]] | None:
    """``[(substance, N_i, ū_i or h̄_i, s̄_i, ḡ_i)]`` for a state's species
    rows: each species' value from the state's ``h_molar``,
    ``s_molar`` or ``g_molar`` row if it has one (a value looked up in a
    table, or filled by ``fix()``), else as an ideal gas at the state's T
    (and its partial pressure, y_i·p) on the formation basis. ū_i is
    h̄_i − R̄T. ``None`` if the state has no N rows, or a value can't be had.
    """
    column = states.dict.get("N")
    rows = {key.substance: value for key, value in (column.species.items() if column else ())
            if key.state == state and isinstance(value, Quantity)}
    if not rows or source not in _MOLAR:
        return None
    name, method, needs_p = _MOLAR[source]
    T = states.dict["T"].dict.get(state) if "T" in states.dict else None
    p = states.dict["p"].dict.get(state) if "p" in states.dict else None
    n = {sub: to_keeping_substance(value, "kmol").magnitude for sub, value in rows.items()}
    total = sum(n.values())
    if total <= 0:
        return None
    terms = []
    for sub, value in rows.items():
        key = species_key(state, sub)
        held = name or "h_molar"
        molar = states.dict[held].species.get(key) if held in states.dict else None
        if molar is not None and source == "u":
            if not isinstance(T, Quantity):
                return None
            molar = molar - with_substance(_R_MOLAR, sub) * T.to("K")
        if molar is None:
            gas = _species_gas(sub, states.unit_system)
            if gas is None or not isinstance(T, Quantity) or (needs_p and not isinstance(p, Quantity)):
                return None
            kwargs = {"T": T, "p": p * (n[sub] / total)} if needs_p else {"T": T}
            molar = getattr(gas, method)(**kwargs)
        terms.append((sub, value, molar))
    return terms


def species_sum(states: QuantityTable, state: str, source: str, basis: str,
                units: str | None = None) -> Quantity | None:
    """Σ N_i·ū_i (h̄_i, s̄_i, ḡ_i) over a state's species rows, from
    :func:`species_terms`, so the sums across a reaction compare

    With `basis` ``"rate"``, the amounts are scaled to the state's mdot.
    ``None`` if a term can't be had, or there's no mdot for a rate.
    """
    terms = species_terms(states, state, source)
    if terms is None:
        return None
    total = sum(value * molar for _, value, molar in terms)
    if basis == "rate":
        mdot = states.dict["mdot"].dict.get(state) if "mdot" in states.dict else None
        if not isinstance(mdot, Quantity):
            return None
        n = {sub: to_keeping_substance(value, "kmol").magnitude for sub, value, _ in terms}
        mass = sum(n_i * sub.M.to(f"{sub.M.units:~}").magnitude for sub, n_i in n.items())  # kg
        per_second = Quantity(to_keeping_substance(mdot, "kg/s").magnitude / mass, "1/s")
        total = total * per_second
    return total.to(units) if units is not None else total


def _extensive(column) -> bool:
    """Whether a states column's values add over streams"""
    from .._setup import COLUMNS, EXTENSIVE_KINDS

    return COLUMNS.get(str(column.property_symbol)) in EXTENSIVE_KINDS


class DifferenceColumn(ProcessColumn):
    """A ``Delta_`` column: the change in a state's property over each
    process. ``Delta_h[2, 3]`` is ``h[3] - h[2]``

    In the tables ``kj.setup("thermo")`` makes, a process whose two states
    both have the property gets the difference, worked out again each
    time it's read or shown, so it follows the states. A value set by
    hand (``Delta_u[1, 2] = q[1, 2] - w[1, 2]``) is kept until both states
    have the property; then their difference replaces it.

    The rise in enthalpy through a compressor, and the work it takes with
    no heat transfer::

        h[1] = Quantity(300, "kJ/kg")
        h[2] = Quantity(520, "kJ/kg")
        Delta_h[1, 2]                     # 220 kJ/kg
        w[1, 2] = -Delta_h[1, 2]          # -220 kJ/kg: work in is negative
        h[2] = Quantity(540, "kJ/kg")
        Delta_h[1, 2]                     # 240 kJ/kg: it follows the states

    :param source: the states column it's the change in, by name:
        ``"h"``
    :param units: the units its values are kept in (default: the unit
        system's for its name)
    :param unit_system: the unit system to take the units from, as for
        :class:`Column`
    """

    def __init__(self, source: str, units: str | None = None, unit_system: str = "SI_C") -> None:
        self.source = str(source)
        """The states column it's the change in: ``"h"``"""
        self.computed = set()
        """Processes whose value is the states' difference"""
        super().__init__(DIFFERENCE_PREFIX + self.source, units=units, unit_system=unit_system)

    def __repr__(self):
        return f"<kilojoule.DifferenceColumn for {self.property_symbol}>"

    def _source(self):
        table = self.table
        if table is None or not table.differences or table.states_table is None:
            return None
        return table.states_table.dict.own(self.source)

    def difference(self, process: str | tuple[int, int]) -> Quantity | None:
        """The states' difference for a process, ``h[3] - h[2]``, or
        ``None`` if a state doesn't have the property (or the table
        doesn't fill differences in)

        A process with several inlets or outlets has Σ out − Σ in for a
        column whose values add (m, Vol, X, …), and none for the others.
        Vol, Vdot, X and Xdot take m·v, mdot·v, m·phi and mdot·psi for a
        state with no value of its own.
        """
        source = self._source()
        if source is None:
            return None
        streams = self.table.streams(process_id(process))
        if streams is None:
            return None
        inlets, outlets = streams
        single = len(inlets) == 1 and len(outlets) == 1
        if not single and not _extensive(source):
            return None
        values = {}
        for state in (*inlets, *outlets):
            values[state] = self._state_value(source, state)
            if values[state] is None:
                return None
        if single:
            try:
                value = values[outlets[0]] - values[inlets[0]]
            except pint.DimensionalityError:
                # per kg of different substances, across a reaction: no change
                return None
        else:
            value = sum(values[s] for s in outlets[1:]) + values[outlets[0]] - sum(
                values[s] for s in inlets[1:]) - values[inlets[0]]
        return self._store(value) if self.units is not None else value

    def _state_value(self, source, state):
        """A state's value in `source`, or its weighted value (``m*v``
        for Vol); ``None`` if it has neither"""
        value = source.dict.get(state)
        if value is None and self.source in _WEIGHTED_SOURCES:
            name, basis = _WEIGHTED_SOURCES[self.source]
            states = self.table.states_table
            column = states.dict.get(name)
            intensive = column.dict.get(state) if column is not None else None
            value = weighted(states, state, intensive, basis, source.units)
        return value

    def refresh(self) -> None:
        """Fill in the states' difference for each process of the table"""
        for pid in self.computed:
            self.dict.pop(pid, None)
        self.computed.clear()
        if self._source() is None:
            return
        for pid in self.table._process_ids():
            value = self.difference(pid)
            if value is not None:
                self.dict[pid] = value
                self.computed.add(pid)
        if self.computed and self.shown_when_filled:
            self.table._show(self.property_symbol)

    #: whether the table shows the column once it has a value, rather
    #: than once the notebook uses it
    shown_when_filled = True

    def __getitem__(self, item):
        """The change over a process: the states' difference where both
        have the property, else a value set by hand"""
        if not isinstance(item, slice):
            value = self.difference(item)
            if value is not None:
                if _sources.from_notebook():
                    self._used(item)
                return value
            self._forget(self._key(item))
        else:
            self.refresh()
        return super().__getitem__(item)

    def _used(self, process):
        """The notebook read this process's change: the states' values it's
        made from count as used"""
        source = self._source()
        ids = self.table.state_ids(process_id(process)) if source is not None else None
        if ids:
            _sources.used_all(source.dict.get(state) for state in ids)

    def _forget(self, pid):
        """Drop a difference the states no longer give"""
        if pid in self.computed:
            self.computed.discard(pid)
            self.dict.pop(pid, None)

    def __setitem__(self, item, value):
        self.computed.discard(self._key(item))
        super().__setitem__(item, value)

    def __delitem__(self, item):
        self.computed.discard(self._key(item))
        super().__delitem__(item)

    def __contains__(self, item):
        if self.difference(item) is not None:
            return True
        self._forget(self._key(item))
        return super().__contains__(item)

    @property
    def states(self) -> list[str]:
        self.refresh()
        return super().states

    processes = states

    def items(self) -> list[tuple[str, Any]]:
        self.refresh()
        return super().items()


class FlowColumn(DifferenceColumn):
    """A column of the processes table worked out from its states' values,
    each weighted by that state's own amount

    ``Delta_H["mix"]`` is the sum of m·h over the outlets less the sum
    over the inlets, and ``H_in["burner"]`` is the sum over the inlets.
    ``Delta_Hdot`` and ``Hdot_in`` are the same with mass flow rates.

    An entry is filled in when every state it uses has the value and an
    amount: a mass (``m_a``, ``m_w``, ``m``), an amount in moles (``N``)
    or a flow rate (``mdot_a``, ``mdot_w``, ``mdot``). With each state's
    own amount, ``Delta_U[1, 2]`` is ``m[2]*u[2] - m[1]*u[1]``, as a
    closed system or a tank being filled needs.

    The heat transfer of a mixing chamber, from its streams' enthalpies::

        kj.processes.add("mix", [1, 2], 3)    # two inlets, states 1 and 2, and one outlet
        mdot[1] = Quantity(2, "kg/s")
        mdot[2] = Quantity(3, "kg/s")
        mdot[3] = Quantity(5, "kg/s")
        h[1] = Quantity(100, "kJ/kg")
        h[2] = Quantity(400, "kJ/kg")
        h[3] = Quantity(270, "kJ/kg")
        Qdot["mix"] = Hdot_out["mix"] - Hdot_in["mix"]    # 1350 kW - 1400 kW = -50 kW

    :param name: the column's name, such as ``"Delta_H"``
    :param flow: what it adds up: the value that's weighted, whether by
        amount or by rate, and over which streams
    :param units: the units its values are kept in (default: the unit
        system's for its name)
    :param unit_system: the unit system to take the units from, as for
        :class:`Column`
    """

    def __init__(self, name: str, flow: Any, units: str | None = None, unit_system: str = "SI_C") -> None:
        self.flow = flow
        """Its :class:`kilojoule._setup.Flow`: the value weighted, by
        amount or rate, and which streams"""
        self.source = flow.source
        self.computed = set()
        ProcessColumn.__init__(self, name, units=units, unit_system=unit_system)

    def __repr__(self):
        return f"<kilojoule.FlowColumn for {self.property_symbol}>"

    @property
    def shown_when_filled(self) -> bool:
        """A change (``Delta_H``) shows once filled, as the other
        ``Delta_`` columns do; a sum over inlets or outlets (``H_in``) once the notebook uses it, so a
        cycle's processes don't each show m·h of their states"""
        return self.flow.side == "net"

    def _state_value(self, source, state):
        """A state's value in `source`; for g, h − T s from the state's
        h, T and s when it has no g of its own"""
        value = source.dict.get(state)
        if value is None and self.flow.source == "g":
            states = self.table.states_table
            h, T, s = (states.dict[name].dict.get(state) if name in states.dict else None
                       for name in ("h", "T", "s"))
            if all(isinstance(q, Quantity) for q in (h, T, s)):
                try:
                    value = h - T.to("K") * s  # an absolute T, whatever it's shown in
                except pint.DimensionalityError:
                    return None
        return value

    def __getitem__(self, item):
        value = super().__getitem__(item)
        if not isinstance(item, slice) and self.table is not None:
            self.table._show(self.property_symbol)
        return value

    def difference(self, process: str | tuple[int, int]) -> Quantity | None:
        """Its value for a process, from the states, or ``None``"""
        source = self._source()
        if source is None:
            return None
        streams = self.table.streams(process_id(process))
        if streams is None:
            return None
        inlets, outlets = streams
        states = self.table.states_table
        units = self.units or None
        reacting = self.table.reaction(process) is not None
        totals = {}
        for side, ids in (("in", inlets), ("out", outlets)):
            if self.flow.side not in ("net", side):
                continue
            total = None
            for state in ids:
                if reacting:
                    value = species_sum(states, state, self.flow.source, self.flow.basis, units)
                else:
                    value = weighted(states, state, self._state_value(source, state),
                                     self.flow.basis, units)
                if value is None:
                    return None
                total = value if total is None else total + value
            totals[side] = total
        if self.flow.side == "net":
            value = totals["out"] - totals["in"]
        else:
            value = totals[self.flow.side]
        return self._store(value) if self.units is not None else value


class PathColumn(Column):
    """A :class:`ProcessTable`'s ``path`` column: how a process goes from
    its first state to its last, as plots draw it (``'isentropic'``,
    ``'isobaric'``)"""

    def __init__(self) -> None:
        super().__init__(PATH)

    def set_units(self, units: str | pint.Unit | None = None, display: str | None = None) -> None:
        self.units = None
        self.display_units = None

    def __repr__(self):
        return "<kilojoule.PathColumn>"

    _key = staticmethod(process_id)

    def __setitem__(self, item, value):
        key = self._key(item)
        if value is None:
            self.dict.pop(key, None)
            return
        if not isinstance(value, str):
            raise TypeError(f"A process's path is text, such as 'isentropic'; got {value!r}")
        self.dict[key] = value
        if self.table is not None:
            self.table._show(PATH)


class ProcessRow(dict):
    """One process of a :class:`ProcessTable`, as a dict of its entries
    with its ``ID``. A plot draws it from its states:
    ``Ts.plot_process(processes[2, 3])``."""

    def __init__(self, table: ProcessTable, pid: str, entries: dict[str, Quantity | str]) -> None:
        super().__init__(entries)
        self.table = table
        self.process = pid

    @property
    def state_ids(self) -> tuple[str, str] | None:
        """The IDs of its first and last states, ``('2', '3')``, or
        ``None`` for a named process given none (:meth:`ProcessTable.add`)
        or one with several inlets or outlets"""
        return self.table.state_ids(self.process)

    @property
    def reaction(self) -> Reaction:
        """Its :class:`kilojoule.reactions.Reaction`, or ``None``"""
        return self.table.reaction(self.process)

    @property
    def inlets(self) -> tuple[str, str]:
        """The IDs of its inlet states, ``('F', 'A')``, or ``()``"""
        streams = self.table.streams(self.process)
        return streams[0] if streams else ()

    @property
    def outlets(self) -> tuple[str, ...]:
        """The IDs of its outlet states, ``('P',)``, or ``()``"""
        streams = self.table.streams(self.process)
        return streams[1] if streams else ()

    def _state(self, which):
        ids = self.state_ids
        if ids is None and self.table.streams(self.process) is not None:
            raise KeyError(f"Process {self.process!r} has {len(self.inlets)} inlet(s) and "
                           f"{len(self.outlets)} outlet(s): its first and last states, and "
                           f"plots of it, are for one stream in and one out")
        if ids is None:
            raise KeyError(f"Process {self.process!r} has no states: give them with "
                           f"processes.add({self.process!r}, 1, 2)")
        states = self.table.states_table
        if states is None:
            raise KeyError(f"Process {self.process!r} has no states table to find its states in")
        state = ids[which]
        if state not in states:
            raise KeyError(f"Process {_process_label(self.process).strip('$')} goes from state "
                           f"{ids[0]} to state {ids[1]}, and the states table has no state {state}")
        return states[state]

    @property
    def begin(self) -> _Row:
        """Its first state, as a dict (``states[2]``)"""
        return self._state(0)

    @property
    def end(self) -> _Row:
        """Its last state, as a dict (``states[3]``)"""
        return self._state(1)


class ProcessTable(QuantityTable):
    """A table of processes: a row for each process and a column for each
    quantity, such as the heat and the work of each step of a cycle

    ``kj.processes`` is the notebook's table, made by ``kj.setup()``
    beside ``kj.states``. A process is named by its states, ``q[2, 3]``
    for the one from state 2 to state 3 (the same entry as ``q["2-3"]``),
    or for its equipment, ``Wdot["comp"]``. ``kj.processes[2, 3]`` is the
    process itself, which a property diagram draws, and
    ``kj.processes[2, 3, "path"] = "isentropic"`` says how it goes.
    :meth:`add` gives a named process its states.

    Three processes of a gas turbine cycle::

        q[2, 3] = Quantity(1200, "kJ/kg")             # heat added from state 2 to state 3
        w[3, 4] = Quantity(700, "kJ/kg")              # the turbine's work, from 3 to 4
        kj.processes[3, 4, "path"] = "isentropic"     # how 3 to 4 goes, for a plot
        kj.processes.add("comp", 1, 2)                # the compressor, named for what it is
        Wdot["comp"] = Quantity(-15, "kW")
        kj.processes.rows                             # ['2-3', '3-4', 'comp']
        kj.processes.display()                        # shows the table

    :param properties: the columns to start with, as for
        :class:`QuantityTable`
    :param states: the states table whose states the processes join
    :param unit_system: as for :class:`QuantityTable`
    :param add_to_namespace: as for :class:`QuantityTable`
    """

    column_class = ProcessColumn
    _row_names = ("process", "processes")

    @property
    def caption(self) -> str:
        """The caption :meth:`display` puts above the table"""
        return _package.default_process_caption

    def __init__(self, properties: Sequence[str] | dict[str, str] | None = None, states: QuantityTable | None = None,
                 unit_system: str = "kSI_C", add_to_namespace: bool | dict | None = None) -> None:
        super().__init__(properties=properties, unit_system=unit_system,
                         add_to_namespace=add_to_namespace)
        del self.dict[SUBSTANCE]  # a process has no substance of its own
        self.dict[PATH] = PathColumn()
        self.dict[PATH].table = self
        self.states_table = states
        self._states = {}
        """process ID -> (inlets, outlets), for named processes"""
        self._reactions = {}
        """process ID -> its :class:`kilojoule.reactions.Reaction`"""
        self._reaction_rows = {}
        """process ID -> the species entries its reaction filled"""
        self.differences = False
        """Whether ``Delta_`` columns are filled in from the states table; ``setup("thermo")`` turns it on"""

    def _show(self, property):
        if property not in self._shown and property not in self._removed:
            if property == PATH:
                self._shown.insert(0, property)  # describes the row
            else:
                self._shown.append(property)

    def _fit_to_state(self, state, value, what=None):
        """A process has no substance: its values are stored as they are"""
        return value

    def add(self, process: str | int, begin: str | int | Sequence[str | int] | None = None,
            end: str | int | Sequence[str | int] | None = None, path: str | None = None,
            reaction: str | Reaction | None = None, basis: Quantity | None = None) -> ProcessRow:
        """Add a process, or say which states a process joins and how it
        goes::

            kj.processes.add("comp", 1, 2)             # the compressor: state 1 to state 2
            kj.processes.add(2, 3, path="isobaric")    # how 2 to 3 goes
            kj.processes.add("mix", [1, 2], 3)         # a mixing chamber: two inlets
            kj.processes.add("hx", [1, 3], [2, 4])     # a heat exchanger

        A named process with its states can be drawn:
        ``Ts.plot_process(kj.processes["comp"])``.

        :param process: the process's name; or its first state, when
            `begin` and `end` aren't both given
        :param begin: the first state, or a list of inlets; or the last
            state, when `process` is the first
        :param end: the last state, or a list of outlets
        :param path: how the process goes, such as ``"isentropic"`` or
            ``"isobaric"``, for a process with one inlet and one outlet
        :param reaction: a reaction among the process's states, as text
            or a :class:`kilojoule.reactions.Reaction`. Each reactant, or
            group of them in parentheses, goes to the inlets in order and
            the products to the outlets, and the species' amounts fill
            the states' ``N`` entries
        :param basis: with `reaction`, the amount of one species, such as
            ``Quantity(1, "kmol_C3H8")`` or ``Quantity(1, "kg_C3H8")``;
            the others scale with it (default: each species' amount is
            its coefficient, in kmol)
        :returns: the process
        """
        if basis is not None and reaction is None:
            raise TypeError("basis= goes with reaction=")
        if isinstance(process, (list, tuple, set)):
            raise TypeError("A process with several inlets or outlets needs a name: "
                            "processes.add('mix', [1, 2], 3)")
        if end is None and begin is not None:
            if isinstance(begin, (list, tuple, set)):
                raise TypeError(f"Give a process's outlets too: processes.add({process!r}, "
                                f"{list(begin)!r}, 3)")
            pid = process_id((process, begin))
        elif begin is None and end is None:
            pid = process_id(process)
        else:
            pid = process_id(process)
            if process_states(pid) is not None:
                raise ValueError(f"A process named for its states, {pid!r}, has those states")
            streams = (_stream_ids(begin, "inlet"), _stream_ids(end, "outlet"))
            shared = set(streams[0]) & set(streams[1])
            if shared:
                raise ValueError(f"Process {pid!r}: state {sorted(shared)[0]} can't be an inlet "
                                 f"and an outlet")
            if path is not None and not (len(streams[0]) == len(streams[1]) == 1):
                raise ValueError(f"Process {pid!r} has several inlets or outlets: a path is "
                                 f"for one stream in and one out")
            self._states[pid] = streams
        if path is not None and self.state_ids(pid) is None and self.streams(pid) is not None:
            raise ValueError(f"Process {pid!r} has several inlets or outlets: a path is "
                             f"for one stream in and one out")
        if reaction is not None:
            self._react(pid, reaction, basis)
        self._states.setdefault(pid, None)
        if path is not None:
            self.dict[PATH][pid] = path
        return self[pid]

    def reaction(self, process: str | tuple) -> Reaction | None:
        """The reaction a process was given with :meth:`add`

        A burner that takes in fuel (F) and air (A) and gives off products
        (P)::

            kj.processes.add("burner", ["F", "A"], "P",
                             reaction="CH4 + 2 (O2 + 3.76 N2) -> CO2 + 2 H2O + 7.52 N2")
            kj.processes.reaction("burner")   # Reaction('CH4 + 2 (O2 + 3.76 N2) -> CO2 + 2 H2O + 7.52 N2')
            kj.processes.reaction((1, 2))     # None: the process from 1 to 2 has no reaction

        :param process: the process: ``(2, 3)``, ``"2-3"`` or its name
        :returns: the reaction, or ``None`` if it has none
        """
        return self._reactions.get(process_id(process))

    def _react(self, pid, reaction, basis):
        """Put `reaction`'s species in process `pid`'s states"""
        from .. import reactions
        from ..mixtures import Mixture, components_of

        if isinstance(reaction, str):
            reaction = reactions.Reaction(reaction, _stacklevel=5)
        elif not isinstance(reaction, reactions.Reaction):
            raise TypeError(f"reaction= is a reaction, as text or kj.reactions.Reaction; got "
                            f"{reaction!r}")
        streams = self.streams(pid)
        if streams is None:
            raise ValueError(f"Process {pid!r} needs its states for a reaction: "
                             f"processes.add({pid!r}, ['F', 'A'], 'P', reaction=...)")
        states = self.states_table
        if states is None or "N" not in states.dict:
            raise ValueError("A reaction fills its states' N rows: the processes table needs a "
                             "states table with an N column")
        placed = {}
        for groups, ids, which in ((reaction.reactants, streams[0], "reactant"),
                                   (reaction.products, streams[1], "product")):
            if len(ids) == 1:
                merged = {}
                for group in groups:
                    for sub, n in group.items():
                        merged[sub] = merged.get(sub, 0) + n
                placed[ids[0]] = merged
            elif len(groups) == len(ids):
                placed.update(zip(ids, groups))
            else:
                where = "inlets" if which == "reactant" else "outlets"
                raise ValueError(
                    f"{reaction.equation!r} has {len(groups)} {which} terms or groups for process "
                    f"{pid!r}'s {len(ids)} {where}: give each stream its term, grouping a "
                    f"stream's species in parentheses, as 'C3H8 + 5 (O2 + 3.76 N2) -> …'")
        factor = _reaction_basis(reaction, basis)
        # each state's substance first, so nothing is filled if one doesn't fit
        for state, group in placed.items():
            current = states._state_substance(state)
            if current is None or _rows_define(current, state):
                continue
            if len(group) == 1 and getattr(current, "id", None) == next(iter(group)).id:
                continue
            parts = components_of(current) if len(group) > 1 else None
            total = float(sum(group.values()))
            if parts and set(parts) == set(group) and all(
                    abs(float(group[sub]) / total - (parts[sub] or 0)) < 1e-9 for sub in group):
                continue
            written = " + ".join(f"{float(n):g} {species_label(sub)}" for sub, n in group.items())
            made = (next(iter(group)).name if len(group) == 1
                    else f"kj.Mixture(species={state!r})")
            raise ValueError(
                f"State {state} is {current.name}, and process {pid!r}'s reaction gives it "
                f"{written}. Give the state no substance (the reaction makes it {made}), or "
                f"the same composition.")
        N = states.dict["N"]
        for key in self._reaction_rows.pop(pid, ()):
            N.species.pop(key, None)  # what the reaction filled before, if it changed
        for key in [key for key in N.species if key.state in placed]:
            N.species.pop(key)  # and any other species, e.g. from kj.equilibrium
        filled = []
        for state, group in placed.items():
            if states._state_substance(state) is None:
                if len(group) == 1:
                    states.dict[SUBSTANCE][state] = next(iter(group))
                else:
                    Mixture(species=state, table=states, abbreviation=_mixture_name(state))
            for sub, n in group.items():
                N[state, sub] = Quantity(float(n) * factor, "kmol")
                filled.append(species_key(state, sub))
            N[state] = Quantity(float(sum(group.values())) * factor, "kmol")
        self._reactions[pid] = reaction
        self._reaction_rows[pid] = filled

    def streams(self, process: str | tuple) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """The states a process joins: its inlets, then its outlets

        A mixing chamber with two inlets, and a process named by its two
        states::

            kj.processes.add("mix", [1, 2], 3)
            kj.processes.streams("mix")       # (('1', '2'), ('3',))
            kj.processes.streams((3, 4))      # (('3',), ('4',))

        :param process: the process: ``(2, 3)``, ``"2-3"`` or its name
        :returns: the inlets' names and the outlets' names, such as
            ``(("1", "2"), ("3",))``; ``None`` for a named process that
            was given no states
        """
        pid = process_id(process)
        streams = self._states.get(pid)
        if streams is not None:
            return streams
        pair = process_states(pid)
        return None if pair is None else ((pair[0],), (pair[1],))

    def state_ids(self, process: str | tuple) -> tuple[str, str] | None:
        """The first and last states of a process

        A compressor from state 1 to state 2, and a mixing chamber, which
        has two inlets and so no first state::

            kj.processes.add("comp", 1, 2)
            kj.processes.state_ids("comp")    # ('1', '2')
            kj.processes.add("mix", [2, 3], 4)
            kj.processes.state_ids("mix")     # None

        :param process: the process: ``(2, 3)``, ``"2-3"`` or its name
        :returns: the two states' names, such as ``("2", "3")``; ``None``
            for a process that was given no states, or that has several
            inlets or outlets
        """
        streams = self.streams(process)
        if streams is None or len(streams[0]) != 1 or len(streams[1]) != 1:
            return None
        return streams[0][0], streams[1][0]

    @property
    def columns(self) -> Mapping[str, Column]:
        """The columns the table shows, in order, by name:
        ``kj.processes.columns["q"]`` is the q column, and ``for name in
        kj.processes.columns`` gives their names

        A ``Delta_`` column is one of them once the states table has the
        values for it::

            h[1] = Quantity(300, "kJ/kg")
            h[2] = Quantity(520, "kJ/kg")
            w[1, 2] = Quantity(-220, "kJ/kg")     # the table has the process from 1 to 2
            "Delta_h" in kj.processes.columns     # True
            kj.processes.columns["Delta_h"][1, 2]   # 220 kJ/kg

        :returns: the shown columns, by name
        """
        self.refresh()
        return super().columns

    properties = columns

    @property
    def rows(self) -> list[str]:
        """The names of the processes the table has, in order: ``"1-2"``,
        ``"2-3"``, ``"10-11"``, then the named ones"""
        return sorted(self._process_ids(), key=self._natural_keys)

    def _process_ids(self):
        """The processes the table has: named by :meth:`add`, or with a
        value that isn't only the states' difference"""
        ids = set(self._states)
        for column in self.dict.values():
            computed = getattr(column, "computed", ())
            ids.update(pid for pid in column.dict if pid not in computed)
        return ids

    def add_property(self, property: str, units: str | None = None, unit_system: str | None = None,
                     add_to_namespace: bool | dict | None = None) -> Column:
        """Add a column to the table

        A name that starts with ``Delta_`` makes the change in the states
        column of that name over each process: ``Delta_h`` from ``h``.

        A column for the heat each process loses to the surroundings::

            Qdot_loss = kj.processes.add_property("Qdot_loss", "kW")
            Qdot_loss[2, 3] = Quantity(1500, "W")
            Qdot_loss[2, 3]                   # 1.5 kW: converted to the column's units

        :param property: the column's name
        :param units: the column's units (default: the unit system's for
            a name it knows)
        :param unit_system: the unit system to take the units from
            (default: the table's)
        :param add_to_namespace: ``True`` makes the column a name where
            this is called; a dict puts the column in it
        :returns: the column
        """
        from .._setup import FLOW_COLUMNS

        property = self.dict.key(str(property))
        if property not in self.dict and property in FLOW_COLUMNS:
            column = FlowColumn(property, FLOW_COLUMNS[property], units=units,
                                unit_system=unit_system or self.unit_system)
            column.table = self
            self.dict[property] = column
            self._shown.append(property)
            if add_to_namespace is not None:
                namespace = get_caller_namespace() if add_to_namespace is True else add_to_namespace
                namespace[property] = column
            return column
        source = property[len(DIFFERENCE_PREFIX):] if property.startswith(DIFFERENCE_PREFIX) else None
        if property not in self.dict and source:
            states = self.states_table
            if units is None and states is not None and states.dict.own(source) is not None:
                units = _difference_units(states.dict.own(source))
            column = DifferenceColumn(source, units=units, unit_system=unit_system or self.unit_system)
            column.table = self
            self.dict[property] = column
            self._shown.append(property)
            if add_to_namespace is not None:
                namespace = get_caller_namespace() if add_to_namespace is True else add_to_namespace
                namespace[property] = column
            return column
        return super().add_property(property, units=units, unit_system=unit_system,
                                    add_to_namespace=add_to_namespace)

    def refresh(self) -> None:
        """Fill in the ``Delta_`` columns from the states table: one for
        each states column that has units, added if the table doesn't
        have it yet

        The table does this itself before it's read or shown. It does
        nothing unless the table fills these columns in, as the one
        ``kj.setup("thermo")`` makes does.

        A compressor's two states and its work, and then the change in
        enthalpy that the table works out::

            h[1] = Quantity(300, "kJ/kg")
            h[2] = Quantity(520, "kJ/kg")
            w[1, 2] = Quantity(-220, "kJ/kg")     # the table now has the process from 1 to 2
            kj.processes.refresh()
            "Delta_h" in kj.processes.columns     # True: the column is filled in, and shown
        """
        if not self.differences or self.states_table is None:
            return
        for name, column in list(self.states_table.dict.items()):
            if not has_difference(column):
                continue
            delta = self.dict.own(DIFFERENCE_PREFIX + name)
            if delta is None:
                delta = self.add_property(DIFFERENCE_PREFIX + name)
                self._shown.remove(delta.property_symbol)
            if not isinstance(delta, DifferenceColumn) or isinstance(delta, FlowColumn):
                continue
            units = _difference_units(column)
            if delta.units != units:
                delta.set_units(units)
            delta.refresh()
        for column in list(self.dict.values()):
            if isinstance(column, FlowColumn):
                column.refresh()

    states = rows
    processes = rows

    def _split(self, key):
        """``(process ID, column name or None)`` for an index:
        ``processes[2, 3]``, ``processes[2, 3, 'q']``, ``processes['comp', 'q']``"""
        if isinstance(key, tuple) and len(key) >= 2 and isinstance(key[-1], str) and key[-1] in self.dict:
            rest = key[:-1]
            return process_id(rest[0] if len(rest) == 1 else rest), key[-1]
        return process_id(key), None

    def __contains__(self, process):
        return process_id(process) in self.rows

    def __getitem__(self, key):
        """A process as a :class:`ProcessRow` (``processes[2, 3]``,
        ``processes['comp']``), or one entry (``processes[2, 3, 'q']``)"""
        if isinstance(key, slice):
            raise TypeError("A process table has no ranges: name its processes, processes[1, 2]")
        self.refresh()
        pid, name = self._split(key)
        if name is not None:
            return self.dict[name][pid]  # by any of the column's names
        entries = {column: self.dict[column].dict[pid]
                   for column in self._shown if pid in self.dict[column].dict}
        entries["ID"] = pid
        return ProcessRow(self, pid, entries)

    def __setitem__(self, index, value):
        """One entry: ``processes[2, 3, 'path'] = 'isentropic'``,
        ``processes['comp', 'Wdot'] = …``"""
        if not (isinstance(index, tuple) and len(index) >= 2 and isinstance(index[-1], str)):
            raise IndexError("Set one entry of a process: processes[2, 3, 'q'] = …")
        name, rest = self.dict.key(index[-1]), index[:-1]
        pid = process_id(rest[0] if len(rest) == 1 else rest)
        if _unknowns.is_unknown(value) and name in self.dict:
            if _unknowns.table_store(self.dict[name], pid, value):
                return
        if name not in self._shown:
            self.add_property(name)
        self.dict[name][pid] = value

    def __delitem__(self, item):
        """Delete a process from every column"""
        pid = process_id(item)
        for column in self.dict.values():
            column.dict.pop(pid, None)
        self._states.pop(pid, None)
        self._reactions.pop(pid, None)
        self._reaction_rows.pop(pid, None)

    def clear(self) -> None:
        """Empty every column, and forget which states each process joins::

            q[2, 3] = Quantity(1200, "kJ/kg")
            kj.processes.add("comp", 1, 2)
            len(kj.processes)                 # 2
            kj.processes.clear()              # to start a problem over
            len(kj.processes)                 # 0

        The columns stay, with no values in them.
        """
        for column in self.dict.values():
            column.dict.clear()
            if isinstance(column, DifferenceColumn):
                column.computed.clear()
        self._states.clear()
        self._reactions.clear()
        self._reaction_rows.clear()

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """The table's values as a dict of dicts::

            q[2, 3] = Quantity(1200, "kJ/kg")
            w[3, 4] = Quantity(700, "kJ/kg")
            values = kj.processes.to_dict()
            values["w"]["3-4"]                # 700 kJ/kg
            list(values["q"])                 # ['2-3']: the processes q has a value for

        :returns: each column's values by process, by the column's name
        """
        self.refresh()
        return super().to_dict()

    def to_pandas(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """The table as a pandas DataFrame of numbers, with a row for each
        process

        Headings as plain text, to pick a column out by::

            q[2, 3] = Quantity(1200, "kJ/kg")
            w[3, 4] = Quantity(700, "kJ/kg")
            df = kj.processes.to_pandas(plainstr=True)
            list(df.columns)                  # ['q [kJ/kg]', 'w [kJ/kg]']
            df.loc["2-3", "q [kJ/kg]"]        # 1200.0, a plain number

        :param *args: as for :meth:`QuantityTable.to_pandas`
        :param **kwargs: as for :meth:`QuantityTable.to_pandas`
        :returns: the DataFrame
        """
        self.refresh()
        df = super().to_pandas(*args, **kwargs)
        if not kwargs.get("plainstr"):
            df.index = df.index.map(_process_label)
        return df

    def display(self, *args: Any, row: str | tuple | None = None, **kwargs: Any) -> str:
        """Show the table, or one process's row::

            q[2, 3] = Quantity(1200, "kJ/kg")
            w[3, 4] = Quantity(700, "kJ/kg")
            kj.processes.display()                    # every process
            kj.processes.display(row=(2, 3))          # the process from 2 to 3 alone
            kj.processes.display(caption="Brayton cycle")   # with a caption of your own

        :param *args: as for :meth:`QuantityTable.display`
        :param row: a process, to show its row alone: ``(2, 3)``,
            ``"2-3"`` or its name (default: every process)
        :param **kwargs: as for :meth:`QuantityTable.display`
        :returns: the table as HTML
        """
        if row is not None:
            row = _process_label(process_id(row))
        return super().display(*args, row=row, **kwargs)
