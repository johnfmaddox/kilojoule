"""
    _uncertainty
    ~~~~~~~~~~~~
    Uncertainty carried through calculations.

    - :mod:`._core`: what a value is uncertain in (:class:`~._core.Spread`),
      the first-order rules for arithmetic, and sequential perturbation for
      everything else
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

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from ..units import Quantity

#: whether uncertainties are followed at all (``uncertainty.track``)
track = True

#: the uncertainty of a number typed with a decimal point and no uncertainty
#: given (``uncertainty.typed``): ``"last digit"`` (2.5 is ±0.1), ``"half
#: digit"`` (±0.05), ``"GUM"`` (±0.029) or ``"exact"``
typed = "last digit"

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

#: each way of reading a typed number -> its uncertainty, in units of its last digit. The GUM's is the
#: standard uncertainty of a value anywhere within half a unit either way, a rectangular distribution
#: of width 1 (JCGM 100:2008, F.2.2.1)
TYPED = {"last digit": 1.0, "half digit": 0.5, "GUM": 12**-0.5, "exact": None}

#: how far uncertainties are followed in a cell or on a line (``--uncertainty``, ``#[uncertainty=...]``):
#: all of them, all but the slow ones, or none
LEVELS = ("on", "quick", "off")

#: what :data:`correlations` can be
CORRELATIONS = ("separate", "combined", "off")

#: what :data:`check` can be
CHECKS = ("warn", "off")


def dimensionless(value: float | np.ndarray) -> Quantity:
    """A dimensionless quantity of a number"""
    from ..units import Quantity

    return Quantity(value, "")
