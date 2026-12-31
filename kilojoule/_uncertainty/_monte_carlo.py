"""
    _monte_carlo
    ~~~~~~~~~~~~
    Uncertainty found by drawing the causes at random.

    The first-order rules (:mod:`._core`) take a result to change evenly
    over its causes' uncertainties. Here each cause is drawn many times
    from a normal distribution, and every operation is done with each of
    the draws (JCGM 101:2008), so a result that curves or jumps has the
    uncertainty it has.

    The draws go with the values. A :class:`~._core.Spread` holds how far
    its value is from the one shown in each trial
    (:attr:`~._core.Spread.draws`), and trial number 7 has the same draw of
    a cause wherever that cause is used, in whichever cell: what two
    values have in common stays in common. A value with no draws of its
    own, one calculated to first order, takes them from its changes with
    each cause.
"""

from __future__ import annotations

import functools
import logging
import math
import statistics
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from .. import _uncertainty as _package
from . import _core

logger = logging.getLogger(__name__)

#: a function evaluated with all the trials at once is evaluated with this many of them one at a time as
#: well: one that doesn't take arrays element by element gives other values, and is then evaluated trial by trial
_COMPARED = 3

#: how many steps of Newton's method a trial of the solver's equations is given
_ITERATIONS = 25

#: an interval is written by its ends where its middle is this part of its half-width or more from the
#: value: a ± would then be wrong in the second digit at both ends
UNEVEN = 1/10

#: how many causes' draws are kept, to be used again
_KEPT = 512


def coverage_factor() -> float:
    """How many standard deviations of a normal distribution a ± is:
    1.96 for the interval that holds 95 % of it (``uncertainty.level``)"""
    return statistics.NormalDist().inv_cdf((1 + _package.level)/2)


@functools.lru_cache(maxsize=4)
def _quantiles(count):
    """`count` values that divide a normal distribution into equal parts,
    the middle of each"""
    normal = statistics.NormalDist()
    return np.array([normal.inv_cdf((i + 0.5)/count) for i in range(count)])


def _repeated(key):
    """A cause's `key`, the same when its cell is run again, which then
    shows the same digits"""
    if isinstance(key, tuple) and len(key) == 2:
        if key[0] == "own":
            return "own", _core.place_of(key[1]) or key[1]
        return _repeated(key[0]), key[1]  # an element's
    return key


@functools.lru_cache(maxsize=_KEPT)
def _drawn(key, count):
    """The draws of the cause with this `key`: the same values for every
    cause, each in an order of its own (Latin hypercube sampling), which
    takes fewer trials than values at random"""
    seed = np.frombuffer(repr(_repeated(key)).encode(), dtype=np.uint8)
    draws = np.random.default_rng(seed).permutation(_quantiles(count))
    draws.flags.writeable = False
    return draws


def of_cause(cause: _core.Cause, count: int) -> np.ndarray:
    """What the change with `cause` is multiplied by in each trial

    For an uncertainty that isn't even (:attr:`~._core.Cause.ratio`), the
    change is half of its two sides together, and what multiplies it is a
    lognormal distribution moved to have its median at 0: as many trials
    above the value as below, and the part ``uncertainty.level`` of them
    between the two sides as they were given.
    """
    draws, factor, ratio = _drawn(cause.key, count), coverage_factor(), float(cause.ratio)
    if abs(ratio - 1.0) < 1e-9:
        return draws/factor
    return 2*ratio/(ratio*ratio - 1)*np.expm1(math.log(ratio)/factor*draws)


def draws_of(spread: _core.Spread | None, shape: tuple) -> Any:
    """How far a value of `shape` is from the one shown in each trial, an
    array with the trials first; 0 for an exact value

    One calculated to first order has none, and gets them from its
    changes."""
    if spread is None:
        return 0.0
    from ..references import _sources

    _sources.record_software("NumPy", "Monte Carlo trials")
    count = _package.trials
    if spread.draws is not None and len(spread.draws) == count:
        return spread.draws
    total = np.zeros((count, *shape))
    for cause, change in spread.shared.items():
        total += np.multiply.outer(of_cause(cause, count), np.broadcast_to(change, shape))
    for cause, index, change in spread.own:
        index, change = np.broadcast_to(index, shape), np.broadcast_to(change, shape)
        for place in np.ndindex(shape):
            if index[place] >= 0 and change[place]:
                total[(slice(None), *place)] += of_cause(cause.element(int(index[place])), count)*change[place]
    return total


def shown(spread: _core.Spread, shape: tuple) -> np.ndarray | None:
    """The draws a value of `shape` is shown by: its own, or ``None`` for
    one with only its changes. A value that was entered with an uncertainty
    that isn't even has none of its own, and is shown by those its changes
    give, where uncertainties are found by Monte Carlo."""
    if spread.draws is not None or not has_draws(spread):
        return spread.draws
    return np.broadcast_to(draws_of(spread, shape_of(spread)), (_package.trials, *shape))


def has_draws(spread: _core.Spread | None) -> bool:
    """Whether a value with this spread is shown by draws (:func:`shown`)"""
    return spread is not None and (spread.draws is not None or spread.uneven and _core.drawing())


def summed(parts: list, shape: tuple) -> np.ndarray:
    """The draws of a sum of values, each times a factor: ``(factor,
    spread)`` pairs, as :func:`~._core.combined` takes them"""
    shape = np.broadcast_shapes(shape, *(np.shape(factor) for factor, _ in parts), *(shape_of(s) for _, s in parts))
    terms = [factor*aligned(draws_of(spread, shape_of(spread)), len(shape)) for factor, spread in parts]
    total = np.broadcast_to(sum(terms), (_package.trials, *shape))
    if len(terms) == 1:
        return total
    largest = functools.reduce(np.maximum, [np.max(np.abs(term), axis=0) for term in terms])
    # x*y - y*x: what's left is rounding
    return np.where(np.max(np.abs(total), axis=0) <= _core._CANCELLED*largest, 0.0, total)


def shape_of(spread: _core.Spread | None) -> tuple:
    """The shape of the changes of a value: its own, or ``()`` for an
    array whose elements all change by the same"""
    if spread is None:
        return ()
    if spread.draws is not None:
        return spread.draws.shape[1:]
    return np.broadcast_shapes(*(np.shape(change) for change in (*spread.shared.values(), *(e[2] for e in spread.own))))


def aligned(draws: Any, ndim: int) -> Any:
    """`draws` with the trials first and then `ndim` dimensions"""
    missing = ndim + 1 - np.ndim(draws)
    return draws if missing <= 0 or not np.ndim(draws) else np.reshape(
        draws, (np.shape(draws)[0], *(1,)*missing, *np.shape(draws)[1:]))


def evaluated(call: Callable, inputs: list, base: list, *, elementwise: bool, what: str = "a function") -> list | None:
    """The draws of each of a function's results: the function evaluated
    with its inputs as they are in each trial

    :param call: ``call({id(quantity): quantity})``, as for
        :func:`~._core.perturbed`
    :param inputs: its inputs that have an uncertainty
    :param base: its results at the values shown
    :param elementwise: whether each element of a result depends only on
        the same element of each input
    :returns: for each result, an array with the trials first; ``None``
        if it couldn't be evaluated
    """
    count = _package.trials
    middles = [np.asarray(getattr(leaf, "_magnitude", leaf), dtype=float) for leaf in base]
    changes = [(q, draws_of(_core.spread_of(q), np.shape(q._magnitude))) for q in inputs]

    def one(i):
        return _core._magnitudes(call({id(q): _core.shifted(q, _core._plain(change[i])) for q, change in changes}), base)

    def together():
        """All the trials in one evaluation, or ``None`` where that isn't
        the same as one at a time"""
        ndim = max(np.ndim(m) for m in middles)
        found = _core._leaves(call({id(q): _core.shifted(q, aligned(change, ndim)) for q, change in changes}))
        if len(found) != len(base):
            return None
        out = []
        for leaf, reference, middle in zip(found, base, middles):
            if _core.is_quantity(leaf) and _core.is_quantity(reference) and leaf._units != reference._units:
                leaf = leaf.to(reference.units)
            magnitude = np.asarray(getattr(leaf, "_magnitude", leaf), dtype=float)
            if magnitude.shape != (count, *middle.shape):
                return None
            out.append(magnitude)
        for i in np.linspace(0, count - 1, _COMPARED).astype(int):
            for whole, alone in zip(out, one(i)):
                if not np.allclose(whole[i], alone, rtol=1e-7, atol=0, equal_nan=True):
                    return None
        return out

    with _core.untracked(), _core.quietly(), np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # said once already, for the value itself
        found = None
        if elementwise or all(np.ndim(q._magnitude) == 0 for q in inputs):
            try:
                found = together()
            except Exception as error:
                logger.debug("%s doesn't take all the trials at once: %s", what, error)
        if found is None:
            found = [np.full((count, *middle.shape), np.nan) for middle in middles]
            for i in range(count):
                try:
                    values = one(i)
                except Exception as error:
                    logger.debug("%s failed in trial %d: %s", what, i, error)
                    continue
                for whole, value in zip(found, values):
                    whole[i] = value
    draws = [whole - middle for whole, middle in zip(found, middles)]
    if all(np.isfinite(middle).all() for middle in middles):
        report_missing(f"{what} couldn't be evaluated", draws, [change for _, change in changes])
    return draws


def solved(residuals: Callable, start: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """The unknowns of a set of equations in each trial, by Newton's
    method with every trial at once

    :param residuals: ``residuals(x)``, how far each equation is from
        holding in each trial: ``(trials, equations)`` for the unknowns
        `x`, ``(trials, unknowns)``
    :param start: where to start
    :param sizes: the size of each unknown, for how close is close enough
    :returns: the unknowns, ``nan`` in the trials that didn't converge
    """
    x = np.array(start, dtype=float)
    done = np.zeros(len(x), dtype=bool)
    with np.errstate(all="ignore"):
        for _ in range(_ITERATIONS):
            off = residuals(x)
            slopes = np.empty((*off.shape, x.shape[1]))
            for j, size in enumerate(sizes):
                step = 1e-6*size
                moved = x.copy()
                moved[:, j] += step
                slopes[:, :, j] = (residuals(moved) - off)/step
            usable = np.isfinite(slopes).all(axis=(1, 2)) & np.isfinite(off).all(axis=1)
            change = np.full_like(x, np.nan)
            change[usable] = -(np.linalg.pinv(slopes[usable]) @ off[usable][:, :, None])[:, :, 0]
            x = np.where(done[:, None], x, x + change)
            done |= np.all(np.abs(change) <= 1e-7*sizes, axis=1)
            if done.all():
                break
    x[~done] = np.nan
    return x


def _missing(draws):
    """The trials that one of the `draws` has no value in"""
    missing = np.zeros(_package.trials, dtype=bool)
    for its in draws:
        if np.ndim(its):
            missing |= ~np.isfinite(its.reshape(len(its), -1)).all(axis=1)
    return missing


def report_missing(what: str, draws: list, inputs: list = ()) -> None:
    """Say how many of the trials have no value, if any don't: they're
    left out of the uncertainty

    :param inputs: the draws of what it was calculated from. The trials
        those have no value in were reported with them
    """
    missing = _missing(draws) & ~_missing(inputs)
    if missing.any():
        part = f"{np.mean(missing):.1%}" if np.mean(missing) >= 0.001 else "a few"
        warnings.warn(f"{what} in {part} of the trials, so its uncertainty leaves those out",
                      _core.UncertaintyWarning, stacklevel=2)


def operated(operation: Callable, operands: list, result: Any) -> np.ndarray | None:
    """The draws of ``operation(*operands)``, arithmetic that was given
    `result`"""
    inputs = [q for q in operands if _core.spread_of(q) is not None]

    def call(new):
        return operation(*(new.get(id(q), q) for q in operands))

    found = evaluated(call, list({id(q): q for q in inputs}.values()), [result], elementwise=True, what="arithmetic")
    return found[0]


def size(draws: np.ndarray) -> Any:
    """The ± of a value with these draws: half the width of the interval
    that holds ``uncertainty.level`` of them, with as many below it as
    above"""
    low, high = interval(draws)
    return _core._plain((high - low)/2)


def given_ends(spread: _core.Spread, shape: tuple) -> tuple[np.ndarray, np.ndarray] | None:
    """How far the two ends of a value's interval are from it, where they
    follow from its one cause without drawing it: for a value entered with
    an uncertainty that isn't even, the two sides as they were given

    :returns: the lower ends and the upper, arrays of `shape`; ``None``
        for a value with draws of its own, with more causes than one or
        with none that's uneven, and where Monte Carlo is off
    """
    if spread.draws is not None or not has_draws(spread) or len(spread.shared) + len(spread.own) != 1:
        return None
    if spread.shared:
        (cause, change), = spread.shared.items()
        ratio = cause.ratio
        if np.ndim(ratio):
            return None
    else:
        cause, index, change = spread.own[0]
        ratio = cause.ratio if not np.ndim(cause.ratio) else np.where(
            index >= 0, np.ravel(cause.ratio)[np.clip(index, 0, np.size(cause.ratio) - 1)], 1.0)
    short, far = -2*change/(ratio + 1), 2*ratio*change/(ratio + 1)
    return np.broadcast_to(np.minimum(short, far), shape), np.broadcast_to(np.maximum(short, far), shape)


def uneven(draws: np.ndarray, shape: tuple) -> np.ndarray:
    """For each number of a value of `shape`, how far the ends of its
    interval are from it where they aren't even about it (:data:`UNEVEN`),
    and ``None`` where a ± says it"""
    return notable(*interval(draws), shape)


def notable(low: Any, high: Any, shape: tuple) -> np.ndarray:
    """:func:`uneven` for the ends of an interval, as far as they are from
    the value"""
    low, high = (np.broadcast_to(end, shape) for end in (low, high))
    found = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        ends = float(low[index]), float(high[index])
        middle, half = (ends[0] + ends[1])/2, (ends[1] - ends[0])/2
        found[index] = ends if math.isfinite(half) and abs(middle) > UNEVEN*half else None
    return found


def interval(draws: np.ndarray) -> tuple[Any, Any]:
    """The ends of that interval, from the value shown. Trials that
    couldn't be evaluated are left out."""
    tail = (1 - _package.level)/2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a value with no trial that could be evaluated: nan
        low, high = np.nanquantile(draws, (tail, 1 - tail), axis=0)
    return low, high
