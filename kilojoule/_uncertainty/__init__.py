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
#: digit"`` (±0.05) or ``"exact"``
typed = "last digit"

#: whether a property value has its source's uncertainty (``uncertainty.properties``)
properties = True

#: whether the uncertainties that take solving again are found (``uncertainty.slow``): those of a
#: differential equation's solution, and of a function a formula gives
slow = True

TYPED = ("last digit", "half digit", "exact")

#: how far uncertainties are followed in a cell or on a line (``--uncertainty``, ``#[uncertainty=...]``):
#: all of them, all but the slow ones, or none
LEVELS = ("on", "quick", "off")


def dimensionless(value: float | np.ndarray) -> Quantity:
    """A dimensionless quantity of a number"""
    from ..units import Quantity

    return Quantity(value, "")
