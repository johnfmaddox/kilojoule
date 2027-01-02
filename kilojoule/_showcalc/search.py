"""Unknown values that take a whole solution to try: a convection
coefficient from a measured temperature, where the partial differential
equation is solved again for each value

What's known is what a trial gives: how far each equation is from holding
(its *difference*), or an error where the values can't be. A trial can be
*coarse*, quick and close, or exact.

- :func:`one` looks for a single unknown over many orders of magnitude,
  with coarse trials, and finds each place its equation holds.
- :func:`several` looks for more than one, from the best of a table of
  coarse trials.
- :func:`polished` goes from either's result to where the exact trials
  hold.
- :func:`fitted` finds the values that more equations than unknowns hold
  for most nearly: the least sum of the squares of their differences.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

#: the powers of ten of an unknown's units that are tried: these first, and the ones past them if
#: they hold no solution (a thermal diffusivity is about 1e-7 to 1e-4 m²/s)
DECADES, PAST = range(-6, 7), (range(-15, -5), range(6, 13))
#: about how many combinations of several unknowns' values are tried
_COMBINATIONS = 64


@dataclass
class Range:
    """Where one unknown is looked for

    :ivar low: its lowest value, or ``-inf``
    :ivar high: its highest value, or ``inf``
    :ivar guess: a value it's thought to be near, or ``None``
    """

    low: float = -math.inf
    high: float = math.inf
    guess: float | None = None

    def stages(self, points: int = 9) -> list[np.ndarray]:
        """The values to try, in order in each stage; a stage is for when
        those before it hold no solution

        :param points: how many are spread evenly between two bounds
        """
        import numpy as np

        found = []
        if self.guess:
            found.append(np.sort(self.guess*np.logspace(-1, 1, 9)))
        decades = np.array([10.0**n for n in DECADES])
        past = [np.array([10.0**n for n in powers]) for powers in PAST]
        both = math.isfinite(self.low) and math.isfinite(self.high)
        even = np.linspace(self.low, self.high, points + 2)[1:-1] if both else np.empty(0)
        found.append(np.unique(np.concatenate([[0.0] if self.low < 0 else [], decades, even[even > 0]])))
        if self.low < 0:
            found.append(np.unique(np.concatenate([-decades, even[even < 0], [0.0]])))
        found += past
        if self.low < 0:
            found += [np.sort(-powers) for powers in past]
        found = [stage[(stage >= self.low) & (stage <= self.high)] for stage in found]
        return [stage for stage in found if stage.size]


@dataclass
class Looked:
    """What a search for one unknown saw

    :ivar roots: the values its equation nearly holds at, the one to take
        first
    :ivar tried: every value tried that gave a difference, in order
    :ivar differences: the difference at each
    :ivar why: the error of the last value that gave none
    """

    roots: list[float] = field(default_factory=list)
    tried: list[float] = field(default_factory=list)
    differences: list[float] = field(default_factory=list)
    why: Exception | None = None

    def span(self) -> float:
        """How far apart the differences are: how much the unknown can
        change its equation at all"""
        return max(self.differences) - min(self.differences) if self.differences else 0.0


def one(difference: Callable[[float], float], within: Range) -> Looked:
    """Look for the values of one unknown that `difference` is 0 at

    :param difference: the difference for a value, from a coarse trial;
        it raises an exception for a value that can't be
    """
    import numpy as np

    looked = Looked()
    known = {}

    def at(x):
        x = float(x)
        if x not in known:
            try:
                known[x] = float(difference(x))
            except Exception as error:
                looked.why, known[x] = error, math.nan
        return known[x]

    for stage in within.stages():
        points = [float(x) for x in stage]
        values = [at(x) for x in points]
        good = [v for v in values if math.isfinite(v)]
        if good:
            # closer together where the difference changes, and where it turns back near 0
            span = max(good) - min(good)
            for i, (a, b) in enumerate(itertools.pairwise(points)):
                apart = abs(values[i + 1] - values[i])
                if apart > 0.05*span or _turns(values, i):
                    for x in _between(a, b, 3 if _turns(values, i) else 2):
                        at(x)
        points = sorted(x for x in known if stage[0] <= x <= stage[-1] and math.isfinite(known[x]))
        roots = [x for x in points if known[x] == 0]
        for a, b in itertools.pairwise(points):
            if known[a]*known[b] < 0:
                roots.append(_crossing(at, a, b))
        if roots:
            first = within.guess
            looked.roots = sorted(roots, key=lambda x: abs(x - first) if first is not None else abs(x))
            break
    looked.tried = sorted(x for x in known if math.isfinite(known[x]))
    looked.differences = [known[x] for x in looked.tried]
    if not np.any(np.isfinite(list(known.values()))):
        logger.debug("no value tried gives a difference: %s", looked.why)
    return looked


def _turns(values, i) -> bool:
    """Whether the difference comes near 0 and turns back around the
    interval after value `i`, without a change of sign there: two
    solutions can be close together in it"""
    near = [v for v in values[max(i - 1, 0):i + 3] if math.isfinite(v)]
    if len(near) < 3 or min(near) < 0 < max(near):
        return False
    sizes = [abs(v) for v in near]
    return min(sizes) not in (sizes[0], sizes[-1])


def _between(a, b, n) -> list[float]:
    """`n` values between `a` and `b`: spread by their ratio if they're of
    one sign, as orders of magnitude are"""
    import numpy as np

    if a*b > 0:
        return [float(math.copysign(x, a)) for x in np.geomspace(abs(a), abs(b), n + 2)[1:-1]]
    return [float(x) for x in np.linspace(a, b, n + 2)[1:-1]]


def _crossing(at, a, b) -> float:
    """Where the difference `at` is 0 between `a` and `b`, where its signs
    differ, to a part in a million"""
    from scipy.optimize import brentq

    ratio = a*b > 0
    sign = math.copysign(1.0, a)

    def value(s):
        found = at(sign*math.exp(s) if ratio else s)
        if not math.isfinite(found):
            raise ValueError("no difference there")
        return found

    low, high = (math.log(abs(a)), math.log(abs(b))) if ratio else (a, b)
    try:
        # (a coarse trial has rounding of its own: closer than this is noise)
        found = brentq(value, low, high, xtol=1e-6 if ratio else 1e-6*max(abs(a), abs(b)), maxiter=60)
    except ValueError:
        found = (low + high)/2
    return sign*math.exp(found) if ratio else float(found)


def several(differences: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], within: Sequence[Range]) -> np.ndarray | None:
    """Values of several unknowns that `differences` are all nearly 0 at,
    or ``None`` if none are found

    :param differences: ``(differences, sizes)`` for the values, as many as
        there are unknowns, from a coarse trial: each equation's
        difference, and the size of its larger side
    """
    import numpy as np
    from scipy.optimize import least_squares

    each = max(3, int(round(_COMBINATIONS**(1/len(within)))))
    axes = []
    for r in within:
        if r.guess is not None:
            axes.append([r.guess*f for f in (1.0, 0.3, 3.0)] if r.guess else [0.0])
            continue
        stage = r.stages()[0]
        stage = stage[stage != 0] if len(stage) > 1 else stage
        # the orders of magnitude around the units' own first
        middle = [x for x in stage if 1e-3 <= abs(x) <= 1e5] or list(stage)
        axes.append([middle[int(i)] for i in np.unique(np.linspace(0, len(middle) - 1, each).round())])

    def parts(x):
        # of the equation's own size: one side can be anything from 0 to very large
        values, sizes = differences(x)
        return np.asarray(values, dtype=float)/np.where(np.asarray(sizes) > 0, sizes, 1.0)

    table = []
    for point in itertools.product(*axes):
        try:
            values = parts(np.array(point, dtype=float))
        except Exception:
            continue
        if np.all(np.isfinite(values)):
            table.append((np.array(point, dtype=float), values))
    if not table:
        return None
    spans = np.ptp([values for _, values in table], axis=0)
    spans[spans == 0] = 1.0
    table.sort(key=lambda item: float(np.sum((item[1]/spans)**2)))
    for start, _ in table[:3]:
        # by ratio, for one that stays on its side of 0
        by_ratio = np.array([r.low >= 0 and x > 0 for r, x in zip(within, start)])
        put = np.where(by_ratio, np.log(np.where(by_ratio, start, 1.0)), start)

        def values_at(s, by_ratio=by_ratio):
            return np.where(by_ratio, np.exp(np.where(by_ratio, np.clip(s, -700, 700), 0.0)), s)

        def residuals(s, values_at=values_at):
            try:
                found = parts(values_at(s))/spans
            except Exception:
                return np.full(len(within), 1e3)
            return np.where(np.isfinite(found), found, 1e3)

        bounds = [], []
        for r, ratio in zip(within, by_ratio):
            for side, limit in zip(bounds, (r.low, r.high)):
                side.append(limit if not ratio else -math.inf if limit <= 0 else math.log(limit)
                            if math.isfinite(limit) else limit)
        put = np.clip(put, np.nextafter(bounds[0], np.inf), np.nextafter(bounds[1], -np.inf))
        found = least_squares(residuals, put, bounds=bounds, x_scale="jac", diff_step=1e-3, xtol=1e-8, ftol=1e-12,
                              gtol=1e-12, max_nfev=40)
        if np.max(np.abs(found.fun*spans)) < 1e-4:
            return values_at(found.x)
    return None


def slopes(differences: Callable[[np.ndarray], np.ndarray], x: np.ndarray, within: Sequence[Range]) -> np.ndarray:
    """How each difference changes with each unknown at `x`: a row for
    each difference"""
    import numpy as np

    columns = []
    for i, r in enumerate(within):
        step = 1e-3*(abs(x[i]) or 1.0)
        sides = [np.array(x, dtype=float) for _ in range(2)]
        sides[0][i] = min(x[i] + step, r.high)
        sides[1][i] = max(x[i] - step, r.low)
        up, down = (np.asarray(differences(side), dtype=float) for side in sides)
        columns.append((up - down)/(sides[0][i] - sides[1][i]))
    return np.array(columns).T


def polished(differences: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], x: np.ndarray, slope: np.ndarray,
             part: float = 0.0, most: int = 12) -> tuple[np.ndarray, bool]:
    """``(x, whether the differences are 0 there)``: the values near `x`
    that exact trials hold at. The last trial is the one at the values
    returned.

    :param differences: the differences for the values, and what's small
        enough for each to be 0
    :param slope: how they change with the values, about (:func:`slopes`)
    :param part: a part of the first differences that's small enough too
    """
    import numpy as np

    x = np.array(x, dtype=float)
    values, enough = differences(x)
    values = np.asarray(values, dtype=float)
    enough = np.maximum(enough, part*np.max(np.abs(values)))
    slope = np.array(slope, dtype=float)
    for _ in range(most):
        if np.all(np.abs(values) <= enough):
            return x, True
        try:
            step = -np.linalg.solve(slope, values)
        except np.linalg.LinAlgError:
            return x, False
        for _ in range(6):
            try:
                after = np.asarray(differences(x + step)[0], dtype=float)
                if np.all(np.isfinite(after)):
                    break
            except Exception as error:
                logger.debug("a step of %s from %s was too long: %s", step, x, error)
            step = step/4
        else:
            return x, False
        # Broyden's update: the slope that this step showed
        slope = slope + np.outer(after - values - slope @ step, step)/(step @ step)
        x, values = x + step, after
    return x, bool(np.all(np.abs(values) <= enough))


@dataclass
class Fit:
    """Values that more equations than unknowns hold for as nearly as they
    can

    :ivar x: the values
    :ivar differences: each equation's difference there
    :ivar slopes: how the differences change with the values: a row for
        each difference
    :ivar covariance: the values' covariance, from how far the differences
        scatter: ``None`` with no more equations than values, or where the
        equations don't tell the values apart
    """

    x: np.ndarray
    differences: np.ndarray
    slopes: np.ndarray
    covariance: np.ndarray | None = None

    @property
    def scatter(self) -> float:
        """The root of the mean square of the differences, with a value
        taken from their number for each unknown found from them; ``nan``
        with no more equations than values"""
        free = self.differences.size - self.x.size
        return math.sqrt(float(self.differences @ self.differences)/free) if free > 0 else math.nan


def fitted(differences: Callable[[np.ndarray], np.ndarray], within: Sequence[Range],
           rough: Callable[[np.ndarray], np.ndarray] | None = None, start: np.ndarray | None = None) -> Fit | None:
    """The values of the unknowns that make the sum of the squares of
    `differences` least, or ``None`` if no values tried give any

    :param differences: every equation's difference for the values, by an
        exact trial; it raises an exception for values that can't be
    :param within: where each unknown is looked for
    :param rough: the same by a coarse trial, to look for where to start
    :param start: values to start from, near the ones to find: then
        nowhere else is looked
    """
    import warnings

    import numpy as np
    from scipy.optimize import least_squares

    with np.errstate(all="ignore"), warnings.catch_warnings():
        # values far from the ones to find overflow, or leave a function's range: they aren't the fit
        warnings.simplefilter("ignore", RuntimeWarning)
        return _fitted(differences, within, rough, start, least_squares)


def _fitted(differences, within, rough, start, least_squares) -> Fit | None:
    """:func:`fitted`, with the warnings of trial values quiet"""
    import numpy as np

    def close(by_ratio, values_at, put, trial, tolerance):
        """The least squares from `put`, and the sum there; ``None`` if no
        trial there gives the differences"""
        size = None

        def residuals(s):
            # as parts of their size at the start: the search stops by how small they've become
            nonlocal size
            try:
                found = np.asarray(trial(values_at(s)), dtype=float)/scale
            except Exception as error:
                if size is None:
                    raise
                logger.debug("no differences at %s: %s", values_at(s), error)
                return np.full(size, 1e6)
            size = found.size
            return np.where(np.isfinite(found), found, 1e6)

        try:
            first = np.asarray(trial(values_at(put)), dtype=float)
        except Exception as error:
            logger.debug("no differences at %s to start from: %s", values_at(put), error)
            return None
        if not np.all(np.isfinite(first)):
            return None
        scale = float(np.sqrt(np.mean(np.square(first)))) or 1.0
        bounds = [], []
        for r, ratio in zip(within, by_ratio):
            for side, limit in zip(bounds, (r.low, r.high)):
                side.append(limit if not ratio else -math.inf if limit <= 0 else math.log(limit)
                            if math.isfinite(limit) else limit)
        put = np.clip(put, np.nextafter(bounds[0], np.inf), np.nextafter(bounds[1], -np.inf))
        try:
            found = least_squares(residuals, put, bounds=bounds, x_scale="jac", diff_step=1e-4, xtol=tolerance,
                                  ftol=tolerance, gtol=tolerance, max_nfev=60)
        except Exception as error:
            logger.debug("the least squares from %s failed: %s", values_at(put), error)
            return None
        return values_at(found.x), float(found.fun @ found.fun)*scale**2

    def transformed(x):
        """Whether each unknown is searched by its ratio (one that stays
        positive), how the values come from what's searched, and what's
        searched for `x`"""
        by_ratio = np.array([r.low >= 0 and xi > 0 for r, xi in zip(within, x)])

        def values_at(s):
            return np.where(by_ratio, np.exp(np.where(by_ratio, np.clip(s, -700, 700), 0.0)), s)

        return by_ratio, values_at, np.where(by_ratio, np.log(np.where(by_ratio, x, 1.0)), x)

    coarse = rough or differences
    if start is None:
        table = []
        for point in _table(within):
            try:
                values = np.asarray(coarse(point), dtype=float)
            except Exception as error:
                logger.debug("no differences at %s: %s", point, error)
                continue
            if np.all(np.isfinite(values)):
                table.append((float(values @ values), point))
        if not table:
            return None
        table.sort(key=lambda item: item[0])
        best, started = None, []
        for total, point in table:
            # the sum can have more than one low place: the next best start is tried too, unless it's
            # far worse, or on the same level as one tried (where the unknowns change nothing)
            if len(started) == 3 or started and total > 100*started[0]:
                break
            if any(abs(total - other) <= 1e-9*other for other in started):
                continue
            started.append(total)
            found = close(*transformed(point), coarse, 1e-6)
            if found is not None and (best is None or found[1] < best[1]):
                best = found
        if best is None:
            return None
        start = best[0]
    found = close(*transformed(np.array(start, dtype=float)), differences, 1e-10)
    if found is None:
        return None
    x = found[0]
    values = np.asarray(differences(x), dtype=float)
    slope = slopes(differences, x, within)
    covariance = None
    free = values.size - x.size
    if free > 0 and np.all(np.isfinite(slope)):
        normal = slope.T @ slope
        if np.linalg.matrix_rank(normal) == x.size:
            covariance = float(values @ values)/free*np.linalg.inv(normal)
    return Fit(x, values, slope, covariance)


def _table(within: Sequence[Range]) -> list[np.ndarray]:
    """The values tried first for unknowns looked for `within`: every one
    of an unknown's on its own, and a few of each for several"""
    import numpy as np

    each = None if len(within) == 1 else max(3, int(round(_COMBINATIONS**(1/len(within)))))
    axes = []
    for r in within:
        if r.guess is not None:
            axes.append([r.guess*f for f in (1.0, 0.3, 3.0)] if r.guess else [0.0])
            continue
        stage = r.stages()[0]
        stage = stage[stage != 0] if len(stage) > 1 else stage
        if each is None:
            axes.append(list(stage))
            continue
        # the orders of magnitude around the units' own first
        middle = [x for x in stage if 1e-3 <= abs(x) <= 1e5] or list(stage)
        axes.append([middle[int(i)] for i in np.unique(np.linspace(0, len(middle) - 1, each).round())])
    return [np.array(point, dtype=float) for point in itertools.product(*axes)]
