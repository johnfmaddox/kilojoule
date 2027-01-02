"""
    _core
    ~~~~~
    What a value is uncertain in, and how that carries through a
    calculation.

    A value stays the plain number it always was. Beside it, a
    :class:`Spread` holds how much the value changes with each
    :class:`Cause` of uncertainty, with its sign, so that what two values
    have in common is known: ``x - x`` has no uncertainty, and
    ``h_2 - h_1`` has less than either enthalpy when both come from the
    same equation of state.

    Arithmetic carries the uncertainty by its first-order rules, as pint
    and the uncertainties package do. Everything else (numpy's functions,
    property lookups, any function given to :func:`propagate`) goes by the
    method of sequential perturbations (Moffat 1988): the function is
    evaluated with each input raised and lowered by its uncertainty, and
    half of the difference is that input's part of the result's. The
    parts add as the root of the sum of their squares.

    Both are first-order estimates: they take a result to change evenly
    over its inputs' uncertainties. How far it doesn't is followed beside
    them (:attr:`Spread.bend`), so that a result whose uncertainty is
    poorly estimated can be told from the rest (:func:`doubt`).

    Nothing here imports :mod:`kilojoule.units`, whose Quantity uses it: a
    quantity is recognized by its magnitude and units.
"""

from __future__ import annotations

import bisect
import contextlib
import contextvars
import functools
import itertools
import logging
import math
import os
import sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .. import _complex, _uncertainty as _package
from . import _digits

logger = logging.getLogger(__name__)

_KILOJOULE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: the attribute of a quantity that holds its Spread; absent for an exact value
ATTRIBUTE = "_spread"

#: a change below this part of the numbers it's the difference of is rounding: a solution found again
#: with a value moved a little is good to about 1e-11, so this is above that
_ROUNDING = 1e-9

#: a cause's changes that add up to less than this part of them cancel: (x + y) - x has none of x's. It's
#: looser, since some of them can have cancelled before, in a term of the sum, and left its rounding
_CANCELLED = 1e-7

#: an array function is evaluated once for each value with an uncertainty of its own, up to this many;
#: past it, so many times with all of them raised or lowered at random
MAX_ELEMENTS = 1000
_DRAWS = 200

#: more causes than this, each of one element of a list put together as an array, become the array's own
_MAX_GATHERED = 300

#: a first-order uncertainty is in doubt where the average of the results with the inputs raised and
#: lowered by their uncertainties is this part of it from the value. For one input, those two results are
#: the ends of the value's interval, so the interval's middle is a third of the ± from the value
DOUBTFUL = 1/3
#: the bend (:attr:`Spread.bend`) of a value whose own isn't known, such as a differential equation's
#: solution. What's calculated from it isn't known either, and nothing is said of it
UNKNOWN = math.nan
#: where a sum's changes cancel, a bend up to this part of the largest of them is taken to cancel too. A
#: density times a specific volume from the same source is 1 exactly, but each is given as changing evenly,
#: which leaves the product a bend of the square of their relative uncertainty
_CANCELS_WITH = 0.1
_every_bend = contextvars.ContextVar("kilojoule_every_bend", default=False)
#: a function in doubt whose inputs change together is evaluated with each two of them moved at once, for
#: up to this many pairs; past it, nothing is said of its uncertainty
_MAX_PAIRS = 60

_untracked = contextvars.ContextVar("kilojoule_untracked", default=False)
#: what a cell or a line says of following uncertainties, over the settings: ``(track, slow,
#: monte_carlo)``, each ``None`` where it says nothing
_asked = contextvars.ContextVar("kilojoule_uncertainty_asked", default=(None, None, None))
_correlations = contextvars.ContextVar("kilojoule_correlations", default=None)
_checked = contextvars.ContextVar("kilojoule_uncertainty_checked", default=None)
_perturbing = contextvars.ContextVar("kilojoule_perturbing", default=False)
_trying = contextvars.ContextVar("kilojoule_trying", default=False)
_numbers = itertools.count(1)
#: ``(number, what IPython says of it)`` for each run of a cell that made causes of its own: the number of
#: the first, and ``None`` outside a cell
_runs: list = []
_recalled = contextvars.ContextVar("kilojoule_recalled_causes", default=None)


class UncertaintyWarning(UserWarning):
    """An uncertainty kiloJoule couldn't work out::

        gap = Quantity(0.20, "mm", uncertainty=(+0.05, -0.02))
        # UncertaintyWarning: An uncertainty that isn't even, +0.05 and -0.02 mm, is
        # followed by Monte Carlo only. Here it's taken as ± 0.035 mm, ...
        gap                               # (0.200 ± 0.035) mm

    It's a warning, so the calculation goes on, and the message says what
    was done in its place. Python's ``warnings`` module stops at the line
    (``warnings.simplefilter("error", kj.UncertaintyWarning)``) or says
    nothing (``"ignore"``).
    """


def tracking() -> bool:
    """Whether uncertainties are followed now"""
    if _untracked.get():
        return False
    asked = _asked.get()[0]
    return _package.track if asked is None else asked


def slow() -> bool:
    """Whether the uncertainties that take solving again are found now: a
    differential equation's solution's, and those of a function a formula
    gives"""
    asked = _asked.get()[1]
    return _package.slow if asked is None else asked


def drawing() -> bool:
    """Whether uncertainties are found by drawing the causes at random
    now (:mod:`._monte_carlo`), beside the first-order changes"""
    asked = _asked.get()[2]
    return (_package.monte_carlo if asked is None else asked) and tracking()


@contextlib.contextmanager
def following(level: str | None) -> Iterator[None]:
    """Follow uncertainties inside a ``with`` as a cell's ``--uncertainty``
    or a line's ``#[uncertainty=...]`` says, whatever the settings

    :param level: ``"on"`` (all of them), ``"quick"`` (all but the slow
        ones), ``"off"`` (none: what's calculated is exact),
        ``"monte-carlo"`` or ``"first-order"`` (all of them, found that
        way), or ``None`` to leave things as they are
    """
    if level is None:
        yield
        return
    token = _asked.set({"on": (True, True, None), "quick": (True, False, None), "off": (False, None, None),
                        "monte-carlo": (True, True, True), "first-order": (True, True, False)}[level])
    try:
        yield
    finally:
        _asked.reset(token)


def correlations() -> str:
    """What a correlation adds to an uncertainty now, one of
    :data:`~kilojoule._uncertainty.CORRELATIONS`"""
    asked = _correlations.get()
    return _package.correlations if asked is None else asked


@contextlib.contextmanager
def correlating(choice: str | None) -> Iterator[None]:
    """Take correlations' own uncertainty inside a ``with`` as a cell's
    ``--correlations`` or a line's ``#[correlations=...]`` says, whatever
    the settings

    :param choice: one of :data:`~kilojoule._uncertainty.CORRELATIONS`, or
        ``None`` to leave things as they are
    """
    if choice is None:
        yield
        return
    token = _correlations.set(choice)
    try:
        yield
    finally:
        _correlations.reset(token)


def checking() -> bool:
    """Whether how good a first-order uncertainty is is followed now, for
    a warning where it's poor (``uncertainty.check``)"""
    asked = _checked.get()
    return (_package.check if asked is None else asked) != "off" and not drawing()


@contextlib.contextmanager
def checked(choice: str | None) -> Iterator[None]:
    """Check uncertainties inside a ``with`` as a cell's
    ``--check-uncertainty`` or a line's ``#[check_uncertainty=...]`` says,
    whatever the settings

    :param choice: one of :data:`~kilojoule._uncertainty.CHECKS`, or
        ``None`` to leave things as they are
    """
    if choice is None:
        yield
        return
    token = _checked.set(choice)
    try:
        yield
    finally:
        _checked.reset(token)


@contextlib.contextmanager
def untracked() -> Iterator[None]:
    """Calculate without uncertainties inside a ``with``: the values are
    the same, and nothing calculated has an uncertainty"""
    token = _untracked.set(True)
    try:
        yield
    finally:
        _untracked.reset(token)


@contextlib.contextmanager
def tracked() -> Iterator[None]:
    """Follow uncertainties again inside a ``with`` that's in an
    :func:`untracked` one: for a property looked up on the way through a
    calculation with plain numbers, whose source's uncertainty is wanted"""
    token = _untracked.set(False)
    try:
        yield
    finally:
        _untracked.reset(token)


def perturbing() -> bool:
    """Whether what's being evaluated now is only for an uncertainty: a
    function with an input raised or lowered by its own. Such an
    evaluation says nothing of its own: a formula or a property lookup
    doesn't report that the raised value is outside its range."""
    return _perturbing.get()


@contextlib.contextmanager
def quietly() -> Iterator[None]:
    """Evaluate inside a ``with`` only for an uncertainty (:func:`perturbing`)"""
    token = _perturbing.set(True)
    try:
        yield
    finally:
        _perturbing.reset(token)


def trying() -> bool:
    """Whether what's being evaluated now is a value the solver or the
    optimizer tries on the way to its answer. One outside a formula's or
    a property's range isn't reported, as the answer may well be inside;
    it's still an error where the notebook made it one."""
    return _trying.get()


@contextlib.contextmanager
def trials() -> Iterator[None]:
    """Evaluate inside a ``with`` only to try values (:func:`trying`)"""
    token = _trying.set(True)
    try:
        yield
    finally:
        _trying.reset(token)


def _own_key():
    """A key no other cause has; inside :func:`same_causes`, the one given
    at this place the last time"""
    recalled = _recalled.get()
    if recalled is None:
        return "own", _own_number()
    keys, place = recalled
    k = next(place)
    if k == len(keys):
        keys.append(("own", _own_number()))
    return keys[k]


def _own_number():
    """The next cause's number, with the run of a cell it's in noted"""
    number = next(_numbers)
    run = current_run()
    if not _runs or _runs[-1][1] is not run:
        _runs.append((number, run))
    return number


def current_run() -> Any:
    """What IPython says of the cell being run, an object of its own for
    each run; ``None`` outside one"""
    shell = getattr(sys.modules.get("IPython"), "get_ipython", lambda: None)()
    return getattr(getattr(getattr(shell, "displayhook", None), "exec_result", None), "info", None)


def place_of(number: int) -> tuple | None:
    """Where the cause with this number was made, the same when its cell is
    run again: ``(the cell's text, which of the cells with that text it is,
    which of its causes)``; ``None`` for one made outside a cell

    A cell is known by its ID. Where the notebook is run without them, a
    cell with the same text is taken as another one."""
    k = bisect.bisect_right(_runs, number, key=lambda run: run[0]) - 1
    if k < 0 or getattr(_runs[k][1], "raw_cell", None) is None:
        return None
    first, info = _runs[k]
    cells = []
    for j, (_, other) in enumerate(_runs[:k + 1]):
        if getattr(other, "raw_cell", None) == info.raw_cell:
            cell = getattr(other, "cell_id", None) or j
            if cell not in cells:
                cells.append(cell)
    return info.raw_cell, cells.index(getattr(info, "cell_id", None) or k), number - first


@contextlib.contextmanager
def same_causes(keys: list) -> Iterator[None]:
    """Give the numbers typed in code that's run again the causes they had
    the first time, inside a ``with``: an equation's, evaluated once for
    what they change and once more for how the solution follows them

    :param keys: an empty list the first time, and the same one again
    """
    token = _recalled.set((keys, itertools.count()))
    try:
        yield
    finally:
        _recalled.reset(token)


class Cause:
    """One thing a result is uncertain in: a number typed with so many
    digits, a value given with an uncertainty, or a property's source

    :param key: what makes it the same cause as another; by default, it's
        a cause of its own
    :param kind: ``"typed"``, ``"given"``, ``"property"``, ``"constant"`` or
        ``"correlation"``
    :param label: its name in an uncertainty budget
    :param basis: where the size of the uncertainty comes from
    :param estimated: whether that's kiloJoule's estimate, its source
        giving none
    :param ratio: for an uncertainty that isn't even, how many times as
        far the value can be above as below: 2 for +0.02 and -0.01, and 1
        for an even one. An array has one for each of its elements.
    """

    __slots__ = ("key", "kind", "label", "basis", "estimated", "ratio")

    def __init__(self, key: Any = None, *, kind: str = "given", label: str = "", basis: str = "",
                 estimated: bool = False, ratio: Any = 1.0) -> None:
        self.key = _own_key() if key is None else key
        self.kind = kind
        self.label = label
        self.basis = basis
        self.estimated = estimated
        self.ratio = ratio

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Cause) and self.key == other.key

    def __repr__(self) -> str:
        return f"<Cause {self.label or self.key}: {self.basis}>"

    def __reduce__(self):
        return _restored_cause, (self.key, self.kind, self.label, self.basis, self.estimated, self.ratio)

    def element(self, index: int) -> Cause:
        """The cause of one element of an array whose elements each have an
        uncertainty of their own"""
        ratio = self.ratio if np.ndim(self.ratio) == 0 else float(np.ravel(self.ratio)[index])
        return Cause((self.key, index), kind=self.kind, label=f"{self.label}[{index}]" if self.label else "",
                     basis=self.basis, estimated=self.estimated, ratio=ratio)

    @property
    def uneven(self) -> bool:
        """Whether its uncertainty reaches farther one way than the other"""
        return bool(np.any(np.not_equal(self.ratio, 1.0)))


def _restored_cause(key, kind, label, basis, estimated, ratio=1.0):
    return Cause(key, kind=kind, label=label, basis=basis, estimated=estimated, ratio=ratio)


def names_of(namespace: dict) -> dict[Cause, str]:
    """The variable that holds each cause in `namespace`: the first whose
    uncertainty is that cause's alone"""
    names = {}
    for name, value in namespace.items():
        its = spread_of(value)
        if its is not None and not str(name).startswith("_") and len(its.causes()) == 1:
            names.setdefault(next(iter(its.causes())), str(name))
    return names


def called(cause: Cause, names: dict[Cause, str]) -> str:
    """What the notebook calls `cause`, by the `names` :func:`names_of`
    gives: its variable, its label, or what kind it is"""
    if cause.kind in ("property", "correlation"):
        return cause.label
    return names.get(cause) or cause.label or {"typed": "a typed value", "given": "a given value"}.get(cause.kind, cause.kind)


class Spread:
    """How a value changes with each cause of its uncertainty, in the
    value's units (a temperature in °C changes by Δ°C)

    :param shared: cause -> the change, with its sign, from raising that
        cause by its uncertainty; for an array, one for each element or
        one for all
    :param own: for an array whose elements each have an uncertainty of
        their own, ``(cause, index, change)``: `index` says which of the
        cause's elements each element depends on (-1: none)
    :param bend: how far the value's average over its causes is from the
        value, to second order: 0 where it changes evenly with them, and
        :data:`UNKNOWN` where it isn't known
    :param told: whether the notebook has been told that this
        uncertainty, or one it comes from, is in doubt
    :param draws: how far the value is from the one shown in each trial,
        an array with the trials first, where the uncertainty was found by
        drawing the causes (:mod:`._monte_carlo`)
    :param linear: whether it comes from a value whose changes are all
        that's known of it, a differential equation's solution. It's kept
        to first order then, Monte Carlo or not: ``k*kj.d(T)/kj.d(x)``
        with every trial's own k, and a slope that only changes evenly
        with k, has their difference left where the two cancel
    """

    __slots__ = ("shared", "own", "bend", "told", "draws", "linear")

    def __init__(self, shared: dict[Cause, Any], own: tuple = (), bend: Any = 0.0, told: bool = False,
                 draws: np.ndarray | None = None, linear: bool = False) -> None:
        self.shared = shared
        self.own = own
        self.bend = bend
        self.told = told
        self.draws = draws
        self.linear = linear

    def __reduce__(self):
        return Spread, (self.shared, self.own, self.bend, self.told, self.draws, self.linear)

    def __bool__(self) -> bool:
        return bool(self.shared) or bool(self.own) or self.draws is not None

    @property
    def uneven(self) -> bool:
        """Whether one of its causes has an uncertainty that isn't even"""
        return any(cause.uneven for cause in self.shared) or any(entry[0].uneven for entry in self.own)

    def size(self) -> Any:
        """The uncertainty, a number or an array: of its draws, if it has
        them, or else to first order"""
        return self.first_order() if self.draws is None else _monte_carlo.size(self.draws)

    def first_order(self) -> Any:
        """The root of the sum of the squares of its parts, a number or an
        array"""
        if not self.own:
            values = list(self.shared.values())
            if all(isinstance(v, float) for v in values):
                return math.sqrt(math.fsum(v * v for v in values))
            return np.sqrt(sum(np.square(v) for v in values))
        total = sum((np.square(v) for v in self.shared.values()), start=0.0)
        for i, (cause, index, change) in enumerate(self.own):
            total = total + np.square(change)
            for other, there, its in self.own[i + 1:]:
                if other == cause:  # x[1:] - x[:-1]: some elements depend on the same one
                    total = total + 2.0 * change * its * ((index == there) & (index >= 0))
        return np.sqrt(np.maximum(total, 0.0))

    def parts(self, kind: str) -> tuple[Any, Any]:
        """The uncertainty in two: that of the causes of `kind`, and that of
        the rest (each as :meth:`size` gives it, 0 for none)"""
        shared = [{}, {}]
        for cause, change in self.shared.items():
            shared[cause.kind != kind][cause] = change
        own = tuple(tuple(e for e in self.own if (e[0].kind != kind) == rest) for rest in (False, True))
        parts = tuple(Spread(changes, each).size() if changes or each else 0.0 for changes, each in zip(shared, own))
        if self.draws is None:
            return parts
        # the whole is the draws', in the proportion the two have to first order
        whole, first = self.size(), np.asarray(self.first_order())
        if not np.any(parts[0]):
            return 0.0, whole
        with np.errstate(all="ignore"):
            factor = np.where(first > 0, whole/np.where(first > 0, first, 1.0), 0.0)
        return tuple(_plain(part*factor) for part in parts)

    def scaled(self, factor: Any) -> Spread | None:
        """The spread of `factor` times the value"""
        return combined([(factor, self)])

    def at(self, key: Any, shape: tuple) -> Spread | None:
        """The spread of the elements `key` of an array of `shape`"""
        shared = {}
        for cause, change in self.shared.items():
            part = np.broadcast_to(change, shape)[key]
            _put(shared, cause, _plain(part))
        own = []
        for cause, index, change in self.own:
            where, part = index[key], change[key]
            if np.ndim(where) == 0:
                if where >= 0:
                    _add(shared, cause.element(int(where)), float(part))
            else:
                own.append((cause, where, part))
        return _spread(shared, own, _plain(np.broadcast_to(self.bend, shape)[key]), self.told,
                       None if self.draws is None else self.draws[(slice(None), *_as_tuple(key))], self.linear)

    def rearranged(self, function: Callable, shape: tuple) -> Spread | None:
        """The spread of an array of `shape` after `function`, which only
        moves or repeats elements"""
        shared = {}
        for cause, change in self.shared.items():
            _put(shared, cause, _plain(function(np.broadcast_to(change, shape))))
        own = tuple((cause, function(index), function(change)) for cause, index, change in self.own)
        bend = _plain(function(np.broadcast_to(self.bend, shape))) if np.any(self.bend) else 0.0
        draws = None if self.draws is None else np.stack([function(trial) for trial in self.draws])
        return _spread(shared, own, bend, self.told, draws, self.linear)

    def causes(self) -> dict[Cause, Any]:
        """Each cause and its part of the uncertainty (without the sign)"""
        parts = {cause: np.abs(change) for cause, change in self.shared.items()}
        for cause, _, change in self.own:
            parts[cause] = np.sqrt(np.square(parts.get(cause, 0.0)) + np.square(change))
        return parts


def _as_tuple(key):
    return key if isinstance(key, tuple) else (key,)


def _plain(value):
    """A 0-d array or a numpy number as a float"""
    return float(value) if np.ndim(value) == 0 else value


def _put(shared, cause, change):
    if np.any(change):
        shared[cause] = change


def _add(shared, cause, change):
    """Add `change` to the part of `cause`; two that cancel to rounding
    leave none"""
    before = shared.get(cause)
    if before is None:
        _put(shared, cause, change)
        return
    total = before + change
    if isinstance(total, float):
        if abs(total) <= _CANCELLED * max(abs(before), abs(change)):
            del shared[cause]
        else:
            shared[cause] = total
        return
    total = settled(total, np.maximum(np.abs(before), np.abs(change)), _CANCELLED)
    if np.any(total):
        shared[cause] = total
    else:
        del shared[cause]


def settled(change: Any, size: Any, part: float = _ROUNDING) -> Any:
    """`change`, a number or an array, with 0 where it's no more than
    `part` of `size`, that of the numbers it's the difference of"""
    return _plain(np.where(np.abs(change) <= part * np.asarray(size), 0.0, change))


def is_linear(*spreads: Spread | None) -> bool:
    """Whether a value calculated from values with these spreads is kept
    to first order (:attr:`Spread.linear`)"""
    return any(spread is not None and spread.linear for spread in spreads)


def _spread(shared, own, bend=0.0, told=False, draws=None, linear=False):
    """A :class:`Spread`, or ``None`` for an exact value. One that changes
    with none of its causes to first order and has a bend, as at the top
    of a curve, isn't exact."""
    own = tuple(entry for entry in own if np.any(entry[2]))
    if not (shared or own or np.any(np.nan_to_num(bend)) or draws is not None and np.any(draws)):
        return None
    return Spread(shared, own, bend, told, draws, linear)


def _is_bent(bend):
    """Whether `bend` is anything but 0: a shift, or :data:`UNKNOWN`"""
    return bend != 0.0 if isinstance(bend, float) else bool(np.any(bend))


def _total(terms):
    """The sum of `terms`, numbers or arrays: 0 where they cancel to
    rounding, and :data:`UNKNOWN` where one of them isn't a number"""
    if all(isinstance(term, float) for term in terms):
        total = sum(terms)
        if not math.isfinite(total):
            return UNKNOWN
        return total if len(terms) == 1 or abs(total) > _CANCELLED * max(map(abs, terms), default=0.0) else 0.0
    with np.errstate(all="ignore"):
        total = sum(np.asarray(term, dtype=float) for term in terms)
        largest = functools.reduce(np.maximum, [np.abs(term) for term in terms])
        total = np.where(np.isfinite(total), total, UNKNOWN)
        return _plain(np.where(np.abs(total) <= _CANCELLED * largest, 0.0, total))


def covariance(first: Spread | None, second: Spread | None) -> Any:
    """The covariance of two values: the sum of the products of their
    changes with each cause they share, a number or an array"""
    if first is None or second is None:
        return 0.0
    total = 0.0
    for cause, change in first.shared.items():
        its = second.shared.get(cause)
        if its is not None:
            total = total + change * its
    for cause, index, change in first.own:
        for other, there, its in second.own:
            if other == cause:
                total = total + change * its * ((index == there) & (index >= 0))
    return total


def combined(parts: list[tuple[Any, Spread]], shape: tuple | None = None, bends: tuple = (),
             draws: Callable | None = None) -> Spread | None:
    """The spread of a sum of values, each times a factor

    :param parts: ``(factor, spread)`` pairs
    :param shape: the result's shape, needed when it's wider than an
        operand with elements of their own
    :param bends: what a function that isn't a sum adds to the result's
        bend, beside its slopes (the factors) times its operands' bends
    :param draws: a function for the result's draws, where it isn't a sum
        (:func:`._monte_carlo.operated`)
    """
    shared = {}
    own = []
    bends = list(bends)
    told = False
    for factor, spread in parts:
        factor = _plain(factor)
        told = told or spread.told
        if _is_bent(spread.bend):
            bends.append(_plain(factor * spread.bend))
        for cause, change in spread.shared.items():
            _add(shared, cause, _plain(factor * change))
        for cause, index, change in spread.own:
            change = factor * change
            if shape is not None:
                change, index = np.broadcast_to(change, shape), np.broadcast_to(index, shape)
            for i, (other, there, its) in enumerate(own):
                if other == cause and (there is index or np.array_equal(there, index)):
                    total = its + change
                    own[i] = (cause, index, settled(total, np.maximum(np.abs(its), np.abs(change)), _CANCELLED))
                    break
            else:
                own.append((cause, index, change))
    bend = _total(bends) if bends else 0.0
    if _is_bent(bend):
        bend = _uncancelled(bend, Spread(shared, tuple(own)).size(), parts)
    linear = is_linear(*(spread for _, spread in parts))
    if linear or not drawing():
        return _spread(shared, own, bend, told, None, linear)
    return _spread(shared, own, bend, told, _monte_carlo.summed(parts, shape or ()) if draws is None else draws())


@contextlib.contextmanager
def every_bend() -> Iterator[None]:
    """Keep every sum's bend inside a ``with``, even where its changes
    cancel: the two sides of an equation cancel at its solution, and what
    they bend by is what moves the solution"""
    token = _every_bend.set(True)
    try:
        yield
    finally:
        _every_bend.reset(token)


def doubt(spread: Spread | None) -> float:
    """How far off a first-order uncertainty may be: how much averaging
    over its causes moves the value, as a part of the uncertainty (for an
    array, its worst element's). It's infinite for a value that has none
    to first order and isn't exact, as at the top of a curve, and 0 for
    one whose average isn't known."""
    if spread is None or not _is_bent(spread.bend):
        return 0.0
    size, bend = np.asarray(spread.size(), dtype=float), np.abs(spread.bend)
    with np.errstate(all="ignore"):
        parts = np.where(size > 0, bend / np.where(size > 0, size, 1.0), np.where(bend > 0, np.inf, 0.0))
    return float(np.max(np.where(np.isnan(parts), 0.0, parts), initial=0.0))


def _uncancelled(bend, size, parts):
    """`bend`, a sum's, with 0 where the changes of its `parts` cancel,
    to a `size` that it would put in doubt, and it's small beside them"""
    if _every_bend.get() or np.all(DOUBTFUL * np.asarray(size) >= np.abs(bend)):
        return bend
    largest = functools.reduce(np.maximum, [np.abs(factor) * spread.size() for factor, spread in parts])
    cancels = (np.abs(bend) > DOUBTFUL * np.asarray(size)) & (np.abs(bend) <= _CANCELS_WITH * np.asarray(largest))
    return _plain(np.where(cancels, 0.0, bend))


def multilinear(operation: Callable, values: list) -> Spread | None:
    """The spread of ``operation(*magnitudes)``, an operation on arrays
    that is linear in each of them (a matrix product, a sum over indices,
    a trace): a cause's change is the operation with one array's change in
    that array's place, summed over the arrays

    :param operation: the operation, on magnitudes
    :param values: its operands, quantities or arrays
    :returns: the result's spread, or ``NotImplemented`` when an operand's
        elements each have an uncertainty of their own
    """
    numbers = [getattr(value, "_magnitude", value) for value in values]
    spreads = [spread_of(value) for value in values]
    if any(spread is not None and spread.own for spread in spreads):
        return NotImplemented
    shared = {}
    bends = []

    def with_changes(changes):
        """The operation with some of the arrays, by their place, changed for others"""
        moved = [np.broadcast_to(changes[k], np.shape(number)) if k in changes else number
                 for k, number in enumerate(numbers)]
        return np.asarray(operation(*moved), dtype=float), moved

    with np.errstate(all="ignore"):
        for k, spread in enumerate(spreads):
            if spread is None:
                continue
            for cause, change in spread.shared.items():
                found, moved = with_changes({k: change})
                # terms that cancel leave rounding, not a change: 3*0.05 - 0.15
                size = np.asarray(operation(*(np.abs(np.asarray(number, dtype=float)) for number in moved)))
                found = np.where(np.abs(found) <= _ROUNDING*size, 0.0, found)
                _add(shared, cause, _plain(found))
            if not checking():
                continue
            if np.any(spread.bend):
                bends.append(with_changes({k: spread.bend})[0])
            for m, other in enumerate(spreads[k + 1:], k + 1):  # two that change together bend their product
                for cause in spread.shared.keys() & other.shared.keys() if other is not None else ():
                    bends.append(with_changes({k: spread.shared[cause], m: other.shared[cause]})[0])
    told = any(spread is not None and spread.told for spread in spreads)
    draws, linear = None, is_linear(*spreads)
    if drawing() and not linear and any(spread is not None for spread in spreads):
        changes = [_monte_carlo.draws_of(spread, np.shape(number)) for number, spread in zip(numbers, spreads)]
        with np.errstate(all="ignore"):
            draws = np.stack([operation(*(number if spread is None else number + change[i] for number, spread, change
                                          in zip(numbers, spreads, changes))) for i in range(_package.trials)])
            draws = draws - np.asarray(operation(*numbers), dtype=float)
    return _spread(shared, (), _total(bends) if bends else 0.0, told, draws, linear)


def single(cause: Cause, change: Any) -> Spread | None:
    """The spread of a value with one cause, all its elements together"""
    change = _plain(change)
    return Spread({cause: change}) if np.any(change) else None


def each(cause: Cause, changes: np.ndarray) -> Spread | None:
    """The spread of an array whose elements each have an uncertainty of
    their own"""
    changes = np.asarray(changes, dtype=float)
    if changes.ndim == 0:
        return single(cause, changes)
    if not np.any(changes):
        return None
    index = np.arange(changes.size).reshape(changes.shape)
    return Spread({}, ((cause, index, changes),))


def gathered(spreads: list[Spread | None], shape: tuple) -> Spread | None:
    """The spread of an array put together from values, each with its own
    spread or ``None``, in the array's order"""
    uses = {}
    for i, spread in enumerate(spreads):
        if spread is not None:
            for cause, change in spread.shared.items():
                uses.setdefault(cause, []).append((i, float(change)))
    bend, told = 0.0, any(spread is not None and spread.told for spread in spreads)
    if any(spread is not None and np.any(spread.bend) for spread in spreads):
        bend = np.array([0.0 if spread is None else float(spread.bend) for spread in spreads]).reshape(shape)
    draws, linear = None, is_linear(*spreads)
    if drawing() and not linear and any(spread is not None for spread in spreads):
        draws = np.stack([np.broadcast_to(_monte_carlo.draws_of(spread, ()), (_package.trials,)) for spread in spreads],
                         axis=1).reshape(_package.trials, *shape)
    if not uses and not np.any(bend) and draws is None:
        return None
    alone = [cause for cause, places in uses.items() if len(places) == 1]
    own = ()
    if len(alone) > _MAX_GATHERED:
        squares, ratios = np.zeros(len(spreads)), np.ones(len(spreads))
        for cause in alone:
            (i, change), = uses.pop(cause)
            # an element with one cause keeps which way that one reaches farther
            ratios[i] = 1.0 if squares[i] or not change else float(cause.ratio)**(1 if change > 0 else -1)
            squares[i] += change * change
        ratio = ratios.reshape(shape) if np.any(ratios != 1.0) else 1.0
        together = each(Cause(kind=alone[0].kind, label="its values", basis=alone[0].basis, ratio=ratio),
                        np.sqrt(squares).reshape(shape))
        own = together.own
    shared = {}
    for cause, places in uses.items():
        changes = np.zeros(len(spreads))
        for i, change in places:
            changes[i] = change
        shared[cause] = changes.reshape(shape)
    return _spread(shared, own, bend, told, draws, linear)


# --------------------------------------------------------------- quantities


def is_quantity(value: Any) -> bool:
    return hasattr(value, "_magnitude") and hasattr(value, "_units")


def spread_of(value: Any) -> Spread | None:
    """The spread `value` carries, or ``None`` for an exact one, or for
    anything that isn't a quantity"""
    try:
        return value.__dict__.get(ATTRIBUTE)
    except AttributeError:
        return None


def attach(quantity: Any, spread: Spread | None) -> Any:
    """Give `quantity`, one just calculated, its spread"""
    if spread is not None and tracking():
        quantity.__dict__[ATTRIBUTE] = spread
    else:
        quantity.__dict__.pop(ATTRIBUTE, None)
    return quantity


def not_followed(quantity: Any) -> Any:
    """`quantity`, a complex number calculated from values with an
    uncertainty, as it is: with none, which the notebook is told"""
    if tracking() and not perturbing() and not trying():
        import pint

        # said at the line that calculates it, not at pint's or numpy's
        libraries = (_KILOJOULE, os.path.dirname(pint.__file__), os.path.dirname(np.__file__))
        warnings.warn("an uncertainty isn't followed through complex numbers: a value that comes from one is "
                      "shown as exact", UncertaintyWarning, skip_file_prefixes=libraries)
    return quantity


def without(quantity: Any) -> Any:
    """A copy of `quantity` with the same value and no uncertainty"""
    return shifted(quantity, None)


def shifted(quantity: Any, change: Any) -> Any:
    """A copy of `quantity` with `change`, in its units, added to its
    magnitude, and no uncertainty of its own"""
    magnitude = quantity._magnitude
    new = quantity.__class__(magnitude if change is None else magnitude + change, quantity._units)
    for name, attribute in quantity.__dict__.items():
        # what kiloJoule keeps with a value: how a temperature is shown, its substance (pint's own
        # start with an underscore, and are worked out again for the copy)
        if not name.startswith("_"):
            new.__dict__[name] = attribute
    return new


def separate_parts(spread: Spread) -> tuple[Any, Any] | None:
    """The uncertainty of the correlations a value came through, and that
    of everything else, where the two are written apart
    (``uncertainty.correlations``); ``None`` where they aren't, or there's
    none of a correlation"""
    if correlations() != "separate" or not any(
            cause.kind == "correlation" for cause in (*spread.shared, *(entry[0] for entry in spread.own))):
        return None
    return spread.parts("correlation")


def written_parts(spread: Spread, shape: tuple = ()) -> np.ndarray:
    """What each number of a value of `shape` is rounded by and written
    with: an array of :class:`._digits.Parts`"""
    parts = separate_parts(spread)
    own, rest = (0.0, spread.size()) if parts is None else parts
    own, rest = np.broadcast_to(own, shape), np.broadcast_to(rest, shape)
    causes = {*spread.shared, *(entry[0] for entry in spread.own)}
    cause = next(iter(causes)) if len(causes) == 1 else None
    entered = cause is not None and cause.kind in ("typed", "given")
    unit = _package.typed_size() if entered and cause.kind == "typed" else None
    given = _monte_carlo.given_ends(spread, shape)
    if given is not None:
        ends = _monte_carlo.notable(*given, shape)
    else:
        draws = _monte_carlo.shown(spread, shape)
        ends = None if draws is None else _monte_carlo.uneven(draws, shape)
    found = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        size, place = float(rest[index]), None
        if unit and size > 0:  # one in the last digit typed, or a set fraction of that
            power = math.log10(size/unit)
            if abs(power - round(power)) < 1e-6:
                place = round(power)
        found[index] = _digits.Parts(size, float(own[index]), entered, place, None if ends is None else ends[index],
                                     given is not None)
    return found


def is_numeric(magnitude: Any) -> bool:
    """Whether a magnitude is a number, or an array of them: not a sympy
    expression, or an array of mixed units"""
    if isinstance(magnitude, (float, int)):
        return True
    if isinstance(magnitude, np.ndarray):
        return magnitude.dtype.kind in "fiu"
    return isinstance(magnitude, (np.floating, np.integer))


# ------------------------------------------------------- sequential perturbation


def _find(value, found, depth=0):
    """The quantities with an uncertainty in `value`, an argument: one, or
    a list, tuple or dictionary of them"""
    if spread_of(value) is not None:
        if is_numeric(value._magnitude):
            found.append(value)
    elif depth < 3 and type(value) in (list, tuple):
        for item in value:
            _find(item, found, depth + 1)
    elif depth < 3 and type(value) is dict:
        for item in value.values():
            _find(item, found, depth + 1)


def tracked_in(*values: Any) -> list:
    """The quantities with an uncertainty among `values`, each once"""
    found = []
    for value in values:
        _find(value, found)
    return list({id(q): q for q in found}.values())


def _replaced(value, new, depth=0):
    """`value` with each quantity whose id is in `new` replaced"""
    if id(value) in new:
        return new[id(value)]
    if depth < 3 and type(value) in (list, tuple):
        return type(value)(_replaced(item, new, depth + 1) for item in value)
    if depth < 3 and type(value) is dict:
        return {key: _replaced(item, new, depth + 1) for key, item in value.items()}
    return value


def _leaves(result):
    """The numbers and quantities of a function's result: one, or those of
    a tuple, list or dictionary"""
    if is_quantity(result):
        return [result] if is_numeric(result._magnitude) else []
    if isinstance(result, bool) or isinstance(result, np.bool_):
        return []
    if is_numeric(result):
        return [result]
    if type(result) in (list, tuple) or hasattr(result, "_fields"):
        return [leaf for item in result for leaf in _leaves(item)]
    if type(result) is dict:
        return [leaf for item in result.values() for leaf in _leaves(item)]
    return []


def _magnitudes(result, like):
    """The magnitudes of `result`'s leaves, in the units of `like`'s"""
    leaves = _leaves(result)
    if len(leaves) != len(like):
        raise ValueError("it gives a different number of values")
    found = []
    for leaf, reference in zip(leaves, like):
        if is_quantity(leaf) and is_quantity(reference):
            magnitude = leaf._magnitude if leaf._units == reference._units else leaf.to(reference.units)._magnitude
        else:
            magnitude = getattr(leaf, "_magnitude", leaf)
        if np.shape(magnitude) != np.shape(getattr(reference, "_magnitude", reference)):
            raise ValueError("it gives an array of another shape")
        found.append(magnitude)
    return found


def _half_difference(call, base, scale=1.0, bends=None):
    """Half the change of each leaf from ``call(-1)`` to ``call(1)``; the
    change on one side where the other fails or isn't a number; ``None``
    where both do

    :param bends: a list, emptied and given each leaf's bend: how far the
        average of the two sides is from the middle, :data:`UNKNOWN`
        where there's only one
    """
    if bends is not None:
        bends.clear()
    sides = []
    for sign in (1.0, -1.0):
        try:
            with warnings.catch_warnings():  # said once already, for the value itself
                warnings.simplefilter("ignore")
                sides.append(_magnitudes(call(sign * scale), base))
        except Exception as error:
            logger.debug("a perturbed value failed: %s", error)
            sides.append(None)
    above, below = sides
    if above is None and below is None:
        return None
    changes = []
    for i, leaf in enumerate(base):
        middle = np.asarray(getattr(leaf, "_magnitude", leaf), dtype=float)
        up = None if above is None else np.asarray(above[i], dtype=float) - middle
        down = None if below is None else middle - np.asarray(below[i], dtype=float)
        bend = UNKNOWN
        if up is None or down is None:
            change = up if down is None else down
        else:
            change, bend = (up + down) / 2.0, (up - down) / 2.0
            bad = ~np.isfinite(change)
            if np.any(bad):
                change = np.where(bad, np.where(np.isfinite(up), up, down), change)
        if not np.all(np.isfinite(change)):
            if not np.all(np.isfinite(middle)):  # not a number to begin with
                change = np.where(np.isfinite(change), change, 0.0)
            else:
                return None
        changes.append(change / scale)
        if bends is not None:
            bends.append(_plain(np.where(np.isfinite(bend), bend, UNKNOWN) / scale**2))
    return changes


def _change(call, base, what, bends=None):
    """:func:`_half_difference`, with smaller steps where the whole
    uncertainty is out of the function's range on both sides"""
    for scale in (1.0, 0.1, 0.01):
        found = _half_difference(call, base, scale, bends)
        if found is not None:
            return found
    warnings.warn(f"{what} couldn't be evaluated a little above or below one of its values, so its "
                  "uncertainty leaves that value's out", UncertaintyWarning, stacklevel=2)
    return None


def perturbed(call: Callable, inputs: list, base: list, *, elementwise: bool,
              what: str = "a function") -> list[Spread | None]:
    """The spread of each of a function's results, by sequential
    perturbation of its inputs, with its draws where they're followed

    The parameters are :func:`_perturbed`'s.
    """
    found = _perturbed(call, inputs, base, elementwise=elementwise, what=what)
    if not drawing() or is_linear(*map(spread_of, inputs)):
        return found
    draws = _monte_carlo.evaluated(call, inputs, base, elementwise=elementwise, what=what)
    return [_spread({}, (), draws=its) if spread is None else
            Spread(spread.shared, spread.own, spread.bend, spread.told, its) for spread, its in zip(found, draws)]


def _perturbed(call: Callable, inputs: list, base: list, *, elementwise: bool,
               what: str = "a function") -> list[Spread | None]:
    """The spread of each of a function's results, by sequential
    perturbation of its inputs

    :param call: ``call({id(quantity): quantity})``, the function with
        those of its inputs replaced
    :param inputs: its inputs that have an uncertainty
    :param base: its results with none replaced, as :func:`_leaves` gives
        them
    :param elementwise: whether each element of a result depends only on
        the same element of each input, so that they can all be changed at
        once
    :param what: the function, for a warning
    """
    parts = [[] for _ in base]
    bent = [[] for _ in base]
    follow = checking()
    told = any(spread_of(q).told for q in inputs)
    with untracked(), quietly(), np.errstate(all="ignore"):
        if elementwise or all(np.ndim(q._magnitude) == 0 for q in inputs):
            moved = []
            for q in inputs:
                spread = spread_of(q)
                size = spread.size()
                if _is_bent(spread.bend):  # one that's only bent, at the top of a curve: moved by that, for the slope
                    size = _plain(np.where(size > 0, size, np.abs(np.nan_to_num(spread.bend))))
                bends = [] if follow else None
                changes = _change(lambda sign: call({id(q): shifted(q, sign * size)}), base, what, bends)
                if changes is None:
                    continue
                for terms, bend in zip(bent, bends or ()):
                    terms.append(bend)
                moved.append((q, size, bends))
                for part, change in zip(parts, changes):
                    with np.errstate(all="ignore"):
                        factor = np.where(size > 0, change / np.where(size > 0, size, 1.0), 0.0)
                    part.append((factor, spread))

            def spreads():
                return [_bent_alone(combined(part, np.shape(getattr(leaf, "_magnitude", leaf)), terms), terms)
                        if part else None for part, leaf, terms in zip(parts, base, bent)]

            found = spreads()
            if follow and len(moved) > 1 and any(doubt(spread) >= DOUBTFUL for spread in found):
                bent = _bent_together(call, base, moved, bent)
                found = spreads()
            return found
        shared = [{} for _ in base]
        for cause, moves in _by_cause(inputs):
            bends = [] if follow else None
            changes = _change(lambda sign: call({id(q): shifted(q, sign * change) for q, change in moves}),
                              base, what, bends)
            if changes is None:
                continue
            for terms, bend in zip(bent, bends or ()):
                terms.append(bend)
            for found, change in zip(shared, changes):
                _add(found, cause, _plain(change))
        own = [() for _ in base]
        for cause, count in _crowded(inputs):
            for i, spread in enumerate(_sampled(call, inputs, base, cause, count)):
                if spread is not None:
                    shared[i].update(spread.shared)
                    own[i] += spread.own
                    bent[i].append(spread.bend)
        alone = [list(terms) for terms in bent]
        moves = [(q, spread_of(q).bend) for q in inputs if np.any(spread_of(q).bend)] if follow else []
        if any(np.any(np.isnan(bend)) for _, bend in moves):
            bent = [[*terms, UNKNOWN] for terms in bent]
        elif moves:  # the inputs' own bends go through as a change would
            carried = _half_difference(lambda sign: call({id(q): shifted(q, sign * bend) for q, bend in moves}), base)
            for terms, bend in zip(bent, carried or itertools.repeat(UNKNOWN)):
                terms.append(_plain(bend))
    linear = is_linear(*map(spread_of, inputs))
    return [_bent_alone(_spread(found, entries, _total(terms) if terms else 0.0, told, None, linear), its)
            for found, entries, terms, its in zip(shared, own, bent, alone)]


def _bent_alone(spread, terms):
    """`spread`, a function's result, whose bend isn't known where one of
    the function's inputs' isn't: there it's what the function alone
    bends it by, `terms`, if that's enough to doubt it. A friction factor
    jumps at a transition wherever the Reynolds number came from."""
    if spread is None or not np.any(np.isnan(spread.bend)):
        return spread
    alone = _total(terms) if terms else 0.0
    with np.errstate(all="ignore"):
        enough = (np.abs(alone) > 0) & (np.abs(alone) >= DOUBTFUL * np.asarray(spread.size()))
    spread.bend = _plain(np.where(np.isnan(spread.bend) & enough, alone, spread.bend))
    return spread


def _bent_together(call, base, moved, bent):
    """The terms of each result's bend, `bent`, with what its inputs that
    change together (Re and Pr, from one viscosity) bend it by, which
    moving one at a time leaves out: the elements of a stiffness matrix
    that all have the same length in them can bend its inverse one by
    one, and not together

    :param moved: ``(input, how much it was moved, the bends that gave)``
    """
    pairs = [(first, second, shared) for first, second in itertools.combinations(moved, 2)
             if np.any(shared := covariance(spread_of(first[0]), spread_of(second[0])))]
    if len(pairs) > _MAX_PAIRS:
        return [[UNKNOWN] for _ in base]
    bent = [list(terms) for terms in bent]
    for (q, size, alone), (other, its, others), shared in pairs:
        together = []
        if _half_difference(lambda sign: call({id(q): shifted(q, sign * size), id(other): shifted(other, sign * its)}),
                            base, bends=together) is None:
            continue
        sizes = np.multiply(size, its)
        correlation = np.where(sizes > 0, shared / np.where(sizes > 0, sizes, 1.0), 0.0)
        for terms, both, one, two in zip(bent, together, alone, others):
            terms.append(_plain((both - one - two) * correlation))
    return bent


def _own_causes(inputs):
    """The causes with elements of their own in `inputs`, each with the
    element numbers used"""
    found = {}
    for q in inputs:
        for cause, index, change in spread_of(q).own:
            used = np.unique(index[(index >= 0) & (change != 0)])
            found[cause] = np.union1d(found[cause], used) if cause in found else used
    return found


def _by_cause(inputs):
    """``(cause, [(input, its change)])`` for each cause of the inputs, an
    array's elements each a cause"""
    causes = dict.fromkeys(cause for q in inputs for cause in spread_of(q).shared)
    elements = {cause.element(int(i)): (cause, i) for cause, used in _own_causes(inputs).items()
                if len(used) <= MAX_ELEMENTS for i in used}
    for cause in {**causes, **elements}:
        moves = []
        for q in inputs:
            spread = spread_of(q)
            change = spread.shared.get(cause, 0.0)
            if cause in elements:
                whole, i = elements[cause]
                for other, index, its in spread.own:
                    if other == whole:
                        change = change + np.where(index == i, its, 0.0)
            if np.any(change):
                moves.append((q, change))
        yield cause, moves


def _crowded(inputs):
    return [(cause, len(used)) for cause, used in _own_causes(inputs).items() if len(used) > MAX_ELEMENTS]


def _sampled(call, inputs, base, cause, count):
    """The spreads from an array with more elements than are perturbed one
    at a time: all are raised or lowered at random (the same way each time
    it's run), and the root-mean-square change is what theirs add to"""
    random = np.random.default_rng(0)
    size = 1 + max(int(index.max()) for q in inputs for other, index, _ in spread_of(q).own if other == cause)
    squares = [0.0 for _ in base]
    bent = [0.0 for _ in base]
    bends = [] if checking() else None
    done = 0
    for _ in range(_DRAWS):
        signs = random.choice((-1.0, 1.0), size=size)
        moves = []
        for q in inputs:
            change = 0.0
            for other, index, its in spread_of(q).own:
                if other == cause:
                    change = change + np.where(index >= 0, signs[index] * its, 0.0)
            if np.any(change):
                moves.append((q, change))
        changes = _half_difference(lambda sign: call({id(q): shifted(q, sign * c) for q, c in moves}), base,
                                   bends=bends)
        if changes is None:
            continue
        done += 1
        # signs at random: what two elements bend together averages out, and what each does alone is left
        bent = [total + bend for total, bend in zip(bent, bends or bent)] if bends else bent
        squares = [total + np.square(change) for total, change in zip(squares, changes)]
    if not done:
        return [None for _ in base]
    label = f"{count} values of {cause.label or 'an array'}"
    found = [each(Cause(kind=cause.kind, label=label, basis=cause.basis), np.sqrt(total / done)) for total in squares]
    for spread, bend in zip(found, bent):
        if spread is not None:
            spread.bend = _plain(bend / done)
    return found


def rebuilt(result: Any, spreads: list[Spread | None], quantity: Callable) -> Any:
    """`result` with each of its leaves given its spread; a plain number
    that has one becomes a dimensionless quantity

    :param quantity: makes one of a number
    """
    if not any(spread is not None for spread in spreads):
        return result
    remaining = iter(spreads)

    def build(value):
        if len(_leaves(value)) == 1 and (is_quantity(value) or is_numeric(value)):
            spread = next(remaining)
            if spread is None:
                return value
            new = shifted(value, None) if is_quantity(value) else quantity(value)
            return attach(new, spread)
        if hasattr(value, "_fields"):
            return type(value)(*(build(item) for item in value))
        if type(value) in (list, tuple):
            return type(value)(build(item) for item in value)
        if type(value) is dict:
            return {key: build(item) for key, item in value.items()}
        return value

    return build(result)


def through(function: Callable, args: tuple, kwargs: dict, result: Any, quantity: Callable, *,
            elementwise: bool = False, what: str | None = None) -> Any:
    """`result`, what `function` gave for these arguments, with the
    uncertainty their uncertainties give it, by sequential perturbation"""
    if not tracking():
        return result
    inputs = tracked_in(*args, *kwargs.values())
    if not inputs:
        return result
    base = _leaves(result)
    if not base:
        return not_followed(result) if _complex.is_complex(result) else result

    def call(new):
        return function(*(_replaced(a, new) for a in args), **{k: _replaced(v, new) for k, v in kwargs.items()})

    name = what or getattr(function, "__name__", "a function")
    return rebuilt(result, perturbed(call, inputs, base, elementwise=elementwise, what=name), quantity)


def propagate(function: Callable, *, elementwise: bool = False) -> Callable:
    """A function whose results carry the uncertainty of its arguments

    kiloJoule follows uncertainty through arithmetic, numpy's functions,
    property lookups and the formula library by itself, so a function
    written with those needs nothing. One that takes a value's magnitude
    out (``x.magnitude``, ``float(x)``), or calls another library, loses
    it there. Wrapped, it's evaluated once more with each argument raised
    by its uncertainty and once with it lowered, and half of the
    difference is that argument's part of the result's uncertainty (the
    method of sequential perturbations)::

        @kj.propagate
        def friction(Re, eps_D):
            return my_library.colebrook(Re.magnitude, eps_D.magnitude)

        f = friction(Re, eps_D)
        root = kj.propagate(scipy.special.jv)(0, x)

    A plain number it returns becomes a dimensionless quantity when it has
    an uncertainty.

    :param function: the function
    :param elementwise: whether, given arrays, each element of the result
        depends only on the same element of each argument, as with
        ``np.exp``. All the elements are then changed at once, which is
        faster; for any other function (a sum, an interpolation) it would
        be wrong.
    :returns: the function, with the same arguments
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if not tracking() or not tracked_in(*args, *kwargs.values()):
            return function(*args, **kwargs)
        with untracked():
            result = function(*args, **kwargs)
        return through(function, args, kwargs, result, _package.dimensionless, elementwise=elementwise)

    return wrapper


from . import _monte_carlo  # noqa: E402  (it uses this module)
