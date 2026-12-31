"""
    _uncertainty
    ~~~~~~~~~~~~
    Uncertainty carried through calculations.

    - :mod:`._core`: what a value is uncertain in (:class:`~._core.Spread`),
      the first-order rules for arithmetic, and sequential perturbation for
      everything else
    - :mod:`._monte_carlo`: the same, by drawing the causes at random
    - :mod:`._infer`: the uncertainty of a number typed with a decimal
      point, read from its digits
    - :mod:`._text`: values written as text, ``"2.5 ± 0.1 m"``
    - :mod:`._digits`: how many digits an uncertain value is shown with
    - :mod:`._properties`: the uncertainty each property's source reports
    - :mod:`._check`: a warning where a first-order uncertainty is poor

    The settings below are read as ``_package.X`` and set through
    ``kj.params["uncertainty.X"]``.
"""

from __future__ import annotations

import functools
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from ..units import Quantity

#: whether uncertainties are followed at all (``uncertainty.track``)
track = True

#: the uncertainty of a number typed with a decimal point and no uncertainty
#: given (``uncertainty.typed``): ``"GUM"`` (2.5 is ±0.057), ``"last digit"``
#: (±0.1), ``"half digit"`` (±0.05) or ``"exact"``
typed = "GUM"

#: whether a property value has its source's uncertainty (``uncertainty.properties``)
properties = True

#: what a correlation of the formula library adds to the uncertainty of its inputs (``uncertainty.correlations``):
#: ``"separate"``, its own scatter, written as a second ±; ``"combined"``, in one ± with the rest; ``"off"``, nothing
correlations = "separate"

#: whether the uncertainties that take solving again are found (``uncertainty.slow``): those of a
#: differential equation's solution, and of a function a formula gives
slow = True

#: what's done where an uncertainty, a first-order estimate, is in doubt (``uncertainty.check``): ``"warn"``
#: says so where it's shown, ``"off"`` doesn't check
check = "warn"

#: whether uncertainties are found by drawing the causes at random (``uncertainty.monte_carlo``), and not to
#: first order alone
monte_carlo = False

#: how many times each cause is drawn (``uncertainty.trials``)
trials = 10000

#: the part of its distribution that a value's ± holds (``uncertainty.level``): the ± of a value given is taken
#: as this interval of a normal distribution, a source's figure is brought to it (:func:`from_95_percent`),
#: and a result's is the same interval
level = 0.95

#: the ways of reading a typed number (:func:`typed_size`) -> its uncertainty, in units of its last digit. The
#: GUM's is a standard uncertainty, of a value anywhere within half a unit either way: a rectangular
#: distribution of width 1 (JCGM 100:2008, F.2.2.1)
TYPED = {"last digit": 1.0, "half digit": 0.5, "GUM": 12**-0.5, "exact": None}

#: how far uncertainties are followed in a cell or on a line (``--uncertainty``, ``#[uncertainty=...]``):
#: all of them, all but the slow ones, or none; or all of them, found by drawing the causes or to first order
LEVELS = ("on", "quick", "off", "monte-carlo", "first-order")

#: what :data:`correlations` can be
CORRELATIONS = ("separate", "combined", "off")

#: what :data:`check` can be
CHECKS = ("warn", "off")


def coverage_factor() -> float:
    """How many standard uncertainties a ± is: 1.96, for the interval that
    holds 95 % of a normal distribution (``uncertainty.level``)"""
    return _coverage_factor(level)


def from_95_percent() -> float:
    """What an interval that holds 95 % of a normal distribution, as a
    source's figure is taken to be, is multiplied by to hold the part of
    it that a ± does (``uncertainty.level``): 1 unless that's changed"""
    return coverage_factor()/_coverage_factor(0.95)


@functools.lru_cache(maxsize=16)
def _coverage_factor(part):
    return statistics.NormalDist().inv_cdf((1 + part)/2)


def typed_size() -> float | None:
    """The ± of a number typed with a decimal point, in units of its last
    digit (``uncertainty.typed``), or ``None`` for one taken as exact"""
    size = TYPED.get(typed)
    return size*coverage_factor() if typed == "GUM" else size


def dimensionless(value: float | np.ndarray) -> Quantity:
    """A dimensionless quantity of a number"""
    from ..units import Quantity

    return Quantity(value, "")
