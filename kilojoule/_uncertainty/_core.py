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

    Nothing here imports :mod:`kilojoule.units`, whose Quantity uses it: a
    quantity is recognized by its magnitude and units.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import itertools
import logging
import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .. import _uncertainty as _package
from . import _digits

logger = logging.getLogger(__name__)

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

_untracked = contextvars.ContextVar("kilojoule_untracked", default=False)
#: what a cell or a line says of following uncertainties, over the settings: ``(track, slow)``,
#: each ``None`` where it says nothing
_asked = contextvars.ContextVar("kilojoule_uncertainty_asked", default=(None, None))
_correlations = contextvars.ContextVar("kilojoule_correlations", default=None)
_perturbing = contextvars.ContextVar("kilojoule_perturbing", default=False)
_trying = contextvars.ContextVar("kilojoule_trying", default=False)
_numbers = itertools.count(1)


class UncertaintyWarning(UserWarning):
    """An uncertainty kiloJoule couldn't work out"""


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


@contextlib.contextmanager
def following(level: str | None) -> Iterator[None]:
    """Follow uncertainties inside a ``with`` as a cell's ``--uncertainty``
    or a line's ``#[uncertainty=...]`` says, whatever the settings

    :param level: ``"on"`` (all of them), ``"quick"`` (all but the slow
        ones), ``"off"`` (none: what's calculated is exact), or ``None``
        to leave things as they are
    """
    if level is None:
        yield
        return
    token = _asked.set({"on": (True, True), "quick": (True, False), "off": (False, None)}[level])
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


@contextlib.contextmanager
def untracked() -> Iterator[None]:
    """Calculate without uncertainties inside a ``with``: the values are
    the same, and nothing calculated has an uncertainty"""
    token = _untracked.set(True)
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
    """

    __slots__ = ("key", "kind", "label", "basis", "estimated")

    def __init__(self, key: Any = None, *, kind: str = "given", label: str = "", basis: str = "",
                 estimated: bool = False) -> None:
        self.key = ("own", next(_numbers)) if key is None else key
        self.kind = kind
        self.label = label
        self.basis = basis
        self.estimated = estimated

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Cause) and self.key == other.key

    def __repr__(self) -> str:
        return f"<Cause {self.label or self.key}: {self.basis}>"

    def __reduce__(self):
        return _restored_cause, (self.key, self.kind, self.label, self.basis, self.estimated)

    def element(self, index: int) -> Cause:
        """The cause of one element of an array whose elements each have an
        uncertainty of their own"""
        return Cause((self.key, index), kind=self.kind, label=f"{self.label}[{index}]" if self.label else "",
                     basis=self.basis, estimated=self.estimated)


def _restored_cause(key, kind, label, basis, estimated):
    return Cause(key, kind=kind, label=label, basis=basis, estimated=estimated)


class Spread:
    """How a value changes with each cause of its uncertainty, in the
    value's units (a temperature in °C changes by Δ°C)

    :param shared: cause -> the change, with its sign, from raising that
        cause by its uncertainty; for an array, one for each element or
        one for all
    :param own: for an array whose elements each have an uncertainty of
        their own, ``(cause, index, change)``: `index` says which of the
        cause's elements each element depends on (-1: none)
    """

    __slots__ = ("shared", "own")

    def __init__(self, shared: dict[Cause, Any], own: tuple = ()) -> None:
        self.shared = shared
        self.own = own

    def __reduce__(self):
        return Spread, (self.shared, self.own)

    def __bool__(self) -> bool:
        return bool(self.shared) or bool(self.own)

    def size(self) -> Any:
        """The uncertainty: the root of the sum of the squares of its
        parts, a number or an array"""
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
        return tuple(Spread(changes, each).size() if changes or each else 0.0 for changes, each in zip(shared, own))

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
        return _spread(shared, own)

    def rearranged(self, function: Callable, shape: tuple) -> Spread | None:
        """The spread of an array of `shape` after `function`, which only
        moves or repeats elements"""
        shared = {}
        for cause, change in self.shared.items():
            _put(shared, cause, _plain(function(np.broadcast_to(change, shape))))
        own = tuple((cause, function(index), function(change)) for cause, index, change in self.own)
        return _spread(shared, own)

    def causes(self) -> dict[Cause, Any]:
        """Each cause and its part of the uncertainty (without the sign)"""
        parts = {cause: np.abs(change) for cause, change in self.shared.items()}
        for cause, _, change in self.own:
            parts[cause] = np.sqrt(np.square(parts.get(cause, 0.0)) + np.square(change))
        return parts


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


def _spread(shared, own):
    own = tuple(entry for entry in own if np.any(entry[2]))
    return Spread(shared, own) if shared or own else None


def combined(parts: list[tuple[Any, Spread]], shape: tuple | None = None) -> Spread | None:
    """The spread of a sum of values, each times a factor

    :param parts: ``(factor, spread)`` pairs
    :param shape: the result's shape, needed when it's wider than an
        operand with elements of their own
    """
    shared = {}
    own = []
    for factor, spread in parts:
        factor = _plain(factor)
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
    return _spread(shared, own)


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
    with np.errstate(all="ignore"):
        for k, spread in enumerate(spreads):
            if spread is None:
                continue
            for cause, change in spread.shared.items():
                moved = list(numbers)
                moved[k] = np.broadcast_to(change, np.shape(numbers[k]))
                found = np.asarray(operation(*moved), dtype=float)
                # terms that cancel leave rounding, not a change: 3*0.05 - 0.15
                size = np.asarray(operation(*(np.abs(np.asarray(number, dtype=float)) for number in moved)))
                found = np.where(np.abs(found) <= _ROUNDING*size, 0.0, found)
                _add(shared, cause, _plain(found))
    return _spread(shared, ())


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
    if not uses:
        return None
    alone = [cause for cause, places in uses.items() if len(places) == 1]
    own = ()
    if len(alone) > _MAX_GATHERED:
        squares = np.zeros(len(spreads))
        for cause in alone:
            (i, change), = uses.pop(cause)
            squares[i] += change * change
        together = each(Cause(kind=alone[0].kind, label="its values", basis=alone[0].basis),
                        np.sqrt(squares).reshape(shape))
        own = together.own
    shared = {}
    for cause, places in uses.items():
        changes = np.zeros(len(spreads))
        for i, change in places:
            changes[i] = change
        shared[cause] = changes.reshape(shape)
    return _spread(shared, own)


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
    unit = _package.TYPED.get(_package.typed) if entered and cause.kind == "typed" else None
    found = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        size, place = float(rest[index]), None
        if unit and size > 0:  # one in the last digit typed, or a set fraction of that
            power = math.log10(size/unit)
            if abs(power - round(power)) < 1e-6:
                place = round(power)
        found[index] = _digits.Parts(size, float(own[index]), entered, place)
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


def _half_difference(call, base, scale=1.0):
    """Half the change of each leaf from ``call(-1)`` to ``call(1)``; the
    change on one side where the other fails or isn't a number; ``None``
    where both do"""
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
        if up is None or down is None:
            change = up if down is None else down
        else:
            change = (up + down) / 2.0
            bad = ~np.isfinite(change)
            if np.any(bad):
                change = np.where(bad, np.where(np.isfinite(up), up, down), change)
        if not np.all(np.isfinite(change)):
            if not np.all(np.isfinite(middle)):  # not a number to begin with
                change = np.where(np.isfinite(change), change, 0.0)
            else:
                return None
        changes.append(change / scale)
    return changes


def _change(call, base, what):
    """:func:`_half_difference`, with smaller steps where the whole
    uncertainty is out of the function's range on both sides"""
    for scale in (1.0, 0.1, 0.01):
        found = _half_difference(call, base, scale)
        if found is not None:
            return found
    warnings.warn(f"{what} couldn't be evaluated a little above or below one of its values, so its "
                  "uncertainty leaves that value's out", UncertaintyWarning, stacklevel=2)
    return None


def perturbed(call: Callable, inputs: list, base: list, *, elementwise: bool,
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
    with untracked(), quietly(), np.errstate(all="ignore"):
        if elementwise or all(np.ndim(q._magnitude) == 0 for q in inputs):
            for q in inputs:
                spread = spread_of(q)
                size = spread.size()
                changes = _change(lambda sign: call({id(q): shifted(q, sign * size)}), base, what)
                if changes is None:
                    continue
                for part, change in zip(parts, changes):
                    with np.errstate(all="ignore"):
                        factor = np.where(size > 0, change / np.where(size > 0, size, 1.0), 0.0)
                    part.append((factor, spread))
            return [combined(part, np.shape(getattr(leaf, "_magnitude", leaf))) if part else None
                    for part, leaf in zip(parts, base)]
        shared = [{} for _ in base]
        for cause, moves in _by_cause(inputs):
            changes = _change(lambda sign: call({id(q): shifted(q, sign * change) for q, change in moves}),
                              base, what)
            if changes is None:
                continue
            for found, change in zip(shared, changes):
                _add(found, cause, _plain(change))
        own = [() for _ in base]
        for cause, count in _crowded(inputs):
            for i, spread in enumerate(_sampled(call, inputs, base, cause, count)):
                if spread is not None:
                    shared[i].update(spread.shared)
                    own[i] += spread.own
    return [_spread(found, entries) for found, entries in zip(shared, own)]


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
        changes = _half_difference(lambda sign: call({id(q): shifted(q, sign * c) for q, c in moves}), base)
        if changes is None:
            continue
        done += 1
        squares = [total + np.square(change) for total, change in zip(squares, changes)]
    if not done:
        return [None for _ in base]
    label = f"{count} values of {cause.label or 'an array'}"
    return [each(Cause(kind=cause.kind, label=label, basis=cause.basis), np.sqrt(total / done)) for total in squares]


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
        return result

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
