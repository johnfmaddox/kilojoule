"""Values that are uncertain together, and calibrations

Two values calculated from the same uncertain number share its
uncertainty, and kiloJoule follows that by itself. :func:`correlated` is
for values that come with their covariance already worked out, such as
the intercept and slope of a fitted line: it gives them the signed
changes that reproduce the covariance, so everything calculated from
them carries it.

A :class:`Calibration` is a function from an instrument's reading to the
value it stands for, with coefficients that are uncertain together. Each
value it gives depends on the same coefficients, so two readings of one
instrument are off the same way: an offset cancels in their difference,
and a scale error applies to the difference alone.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _uncertainty as _package
from . import _core, _digits
from ._core import Cause, Spread, UncertaintyWarning

if TYPE_CHECKING:
    from ..units import Quantity

#: names for a form, and the polynomial's order each stands for
ORDERS = {"constant": 0, "linear": 1, "quadratic": 2, "cubic": 3}


def _matrix(values, covariance, uncertainties, correlation, what):
    """The covariance matrix of `values`, numbers, from the one given or
    from uncertainties and a correlation matrix, at the size of a ±: its
    diagonal is each value's ± squared. A covariance is of standard
    uncertainties, so the one given is multiplied by the square of
    :func:`~kilojoule._uncertainty.coverage_factor`."""
    n = len(values)
    if covariance is not None:
        if uncertainties is not None or correlation is not None:
            raise TypeError(f"{what}: give a covariance, or uncertainties with a correlation, not both")
        matrix = np.array(covariance, dtype=float)*_package.coverage_factor()**2
    else:
        if uncertainties is None:
            raise TypeError(f"{what} needs a covariance, or uncertainties (with a correlation, if there is one)")
        sizes = np.array(uncertainties, dtype=float)
        if sizes.shape != (n,):
            raise ValueError(f"{what}: {n} values and {sizes.size} uncertainties")
        if np.any(sizes < 0):
            raise ValueError(f"{what}: an uncertainty can't be negative")
        r = np.eye(n) if correlation is None else np.array(correlation, dtype=float)
        if r.shape != (n, n):
            raise ValueError(f"{what}: the correlation of {n} values is a matrix of {n} by {n}")
        if not np.allclose(np.diag(r), 1.0) or np.any(np.abs(r) > 1 + 1e-12):
            raise ValueError(f"{what}: a correlation matrix has 1 on its diagonal, and nothing past -1 or 1")
        matrix = r*np.outer(sizes, sizes)
    if matrix.shape != (n, n):
        raise ValueError(f"{what}: the covariance of {n} values is a matrix of {n} by {n}, not one of "
                         f"{' by '.join(map(str, matrix.shape)) or 'one number'}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{what}: the covariance has a value that isn't a number")
    scale = np.sqrt(np.outer(np.abs(np.diag(matrix)), np.abs(np.diag(matrix))))
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-12*float(np.max(scale, initial=0.0))):
        raise ValueError(f"{what}: a covariance matrix is symmetric")
    return (matrix + matrix.T)/2


def _factor(matrix, what):
    """`S` with ``S @ S.T`` the covariance `matrix`: a column for each
    independent cause, the rows the values' signed changes"""
    sizes = np.sqrt(np.abs(np.diag(matrix)))
    scale = np.where(sizes > 0, sizes, 1.0)
    # by correlation, so that values of different sizes are judged alike
    values, vectors = np.linalg.eigh(matrix/np.outer(scale, scale))
    if values.min(initial=0.0) < -1e-9*max(values.max(initial=0.0), 1e-300):
        raise ValueError(f"{what}: no set of values has this covariance (it isn't positive semidefinite: "
                         "a correlation is past what the others allow)")
    keep = values > 1e-14*max(values.max(initial=0.0), 1e-300)
    return (vectors[:, keep]*np.sqrt(values[keep]))*scale[:, None]


def _expanded(uncertainties, standard_uncertainties, what):
    """Uncertainties as ±s, from those or from standard uncertainties"""
    if standard_uncertainties is None:
        return uncertainties
    if uncertainties is not None:
        raise TypeError(f"{what}: give uncertainties or standard uncertainties, not both")
    return [size*_package.coverage_factor() for size in standard_uncertainties]


def correlated(values: Sequence[float | Quantity], covariance: Any = None, units: str | Sequence[str] | None = None, *,
               uncertainties: Sequence[float] | None = None, standard_uncertainties: Sequence[float] | None = None,
               correlation: Any = None, label: str = "") -> tuple[Quantity, ...]:
    """Values that are uncertain together: with a covariance matrix, or
    with uncertainties and a correlation matrix

    Each value comes back as a quantity. Whatever is calculated from them
    has the uncertainty their covariance gives it::

        intercept, slope = kj.correlated([1.02, 0.498], [[4e-4, -1.5e-5], [-1.5e-5, 1e-6]])
        a, b = kj.correlated([1.02, 0.498], uncertainties=[0.02, 0.001], correlation=[[1, -0.75], [-0.75, 1]])

    :param values: the values, numbers or quantities
    :param covariance: their covariance matrix, as numbers in the values'
        units: the product of the two values' units for each element. Its
        diagonal is the squares of standard uncertainties, as a fit gives
        it, and a value's ± is 1.96 times its own: the interval that holds
        95 %
    :param units: the units of the values, one for all or one for each
        (default: each value's own, or none)
    :param uncertainties: instead of a covariance, each value's
        uncertainty, as a number in its units: its ±
    :param standard_uncertainties: in place of `uncertainties`, each
        value's standard uncertainty (one standard deviation)
    :param correlation: with either of those, the correlation matrix
        (default: none are correlated)
    :param label: what they're called together in an uncertainty budget
    :returns: the values, each a quantity with its uncertainty
    :raises ValueError: if the matrix isn't one a set of values can have
    """
    from ..units import Quantity

    values = list(values)
    if isinstance(units, str) or units is None:
        units = [units]*len(values)
    if len(units) != len(values):
        raise ValueError(f"kj.correlated(...): {len(values)} values and {len(units)} units")
    nominal = []
    for value, unit in zip(values, units):
        if _core.is_quantity(value):
            value = _core.without(value if unit is None else value.to(unit))
        else:
            value = Quantity(value, "" if unit is None else unit)
        if np.ndim(value._magnitude):
            raise TypeError("kj.correlated(...) takes single values, not arrays: give each element as a value")
        nominal.append(value)
    uncertainties = _expanded(uncertainties, standard_uncertainties, "kj.correlated(...)")
    matrix = _matrix(nominal, covariance, uncertainties, correlation, "kj.correlated(...)")
    if not _core.tracking():
        return tuple(nominal)
    factor = _factor(matrix, "kj.correlated(...)")
    causes = [Cause(kind="correlated", label=label or "correlated values", basis="given, with its covariance")
              for _ in range(factor.shape[1])]
    found = []
    for value, row in zip(nominal, factor):
        shared = {cause: float(change) for cause, change in zip(causes, row) if change != 0}
        found.append(_core.attach(value, Spread(shared) if shared else None))
    return tuple(found)


def _form(form):
    """``(kind, order or function, names of its coefficients)`` of a
    calibration's `form`"""
    if isinstance(form, str):
        if form.lower() in ("log", "logarithmic"):
            return "log", None, ("offset", "scale")
        if form.lower() not in ORDERS:
            raise ValueError(f"a calibration's form is {', '.join(map(repr, ORDERS))}, 'log', a polynomial's "
                             f"order or a function f(reading, *coefficients); not {form!r}")
        form = ORDERS[form.lower()]
    if isinstance(form, (int, np.integer)) and not isinstance(form, bool):
        if form < 0:
            raise ValueError("a polynomial's order is 0 or more")
        names = ("offset", "scale") if form == 1 else tuple(f"c_{k}" for k in range(form + 1))
        return "polynomial", int(form), names
    if callable(form):
        try:
            parameters = list(inspect.signature(form).parameters.values())[1:]
        except (TypeError, ValueError):
            parameters = []
        if any(p.kind is p.VAR_POSITIONAL for p in parameters):
            return "function", form, None
        return "function", form, tuple(p.name for p in parameters)
    raise TypeError(f"a calibration's form is a name, a polynomial's order or a function; not {form!r}")


def _units_text(quantity):
    """The units of `quantity` as text that makes them again: a
    temperature's as it's shown (``degC``)"""
    from ..units import display_units

    return display_units(quantity) or str(quantity.units)


class Calibration:
    """A calibration: the function from an instrument's reading to the
    value it stands for, with coefficients that are uncertain

    Called with a reading, it gives the value, with the uncertainty of the
    coefficients and of the reading. Every value depends on the same
    coefficients, so what two readings share is known::

        thermometer = kj.Calibration("linear", [0.0, 1.000], uncertainties=[0.2, 0.005],
                                     reading_units="degC", units="degC")
        T_1 = thermometer(Quantity(80, "degC"))      # 80 °C ± 0.45
        T_2 = thermometer(Quantity(20, "degC"))      # 20 °C ± 0.22
        T_1 - T_2                                    # 60 Δ°C ± 0.3: the offset cancels

    The forms: ``"linear"``, ``offset + scale*x``; a polynomial of any
    order, ``2`` or ``"quadratic"``, ``c_0 + c_1*x + c_2*x**2``;
    ``"log"``, ``offset + scale*ln(x)``; or a function of your own,
    ``f(x, *coefficients)``, written with arithmetic and numpy's
    functions. ``x`` is the reading as a number in `reading_units`, and
    the result is a number in `units`, so a reading in °C is used as its
    number of degrees.

    :meth:`fit` makes one from calibration data.
    """

    def __init__(self, form: str | int | Callable = "linear", coefficients: Sequence[float | Quantity] | None = None, *,
                 uncertainties: Sequence[float] | None = None, standard_uncertainties: Sequence[float] | None = None,
                 covariance: Any = None, correlation: Any = None,
                 reading_units: str | None = None, units: str | None = None,
                 repeatability: float | str | Quantity | None = None, name: str | None = None) -> None:
        """
        :param form: ``"linear"`` (default), ``"quadratic"``, ``"cubic"``,
            a polynomial's order, ``"log"``, or a function ``f(x,
            *coefficients)``
        :param coefficients: the coefficients, lowest order first (for a
            line, the offset and then the scale): numbers, or quantities,
            which keep the uncertainty they have
        :param uncertainties: each coefficient's uncertainty, a number:
            its ±
        :param standard_uncertainties: in place of those, each one's
            standard uncertainty (one standard deviation)
        :param covariance: in place of either, the coefficients'
            covariance matrix, whose diagonal is the squares of standard
            uncertainties
        :param correlation: with uncertainties, the coefficients'
            correlation matrix (default: none are correlated)
        :param reading_units: the units the coefficients take a reading
            in. A reading in other units is converted, and a plain number
            is taken to be in these
        :param units: the units of the value the coefficients give
        :param repeatability: an uncertainty each reading has on its own,
            beside the calibration's: a number in `units`, a quantity, or
            a percentage of the value (``"0.1 %"``)
        :param name: the instrument, for an uncertainty budget
        """
        from ..units import Quantity

        self.kind, self._how, names = _form(form)
        self.form = form
        self.reading_units = reading_units
        self.units = units
        self.repeatability = repeatability
        self.name = name
        self.scatter = None
        """for a fitted calibration, the standard deviation of the
        calibration points about the fit, a number in `units`"""
        self.points = None
        """for a fitted calibration, the number of points it was fitted to"""
        self._factor = _package.coverage_factor()  # how many standard uncertainties its coefficients' ± are
        if coefficients is None:
            raise TypeError("kj.Calibration(form, coefficients, ...) needs its coefficients; "
                            "kj.Calibration.fit(form, readings, references) finds them from data")
        coefficients = list(coefficients)
        if names is not None and len(names) != len(coefficients):
            raise ValueError(f"{self._described()} has {len(names)} coefficients ({', '.join(names)}), "
                             f"not {len(coefficients)}")
        names = names or tuple(f"c_{k}" for k in range(len(coefficients)))
        self.names = names
        whose = f"{name}'s " if name else ""
        uncertainties = _expanded(uncertainties, standard_uncertainties, "kj.Calibration(...)")
        numbers = [self._coefficient(value, k) for k, value in enumerate(coefficients)]
        if covariance is not None or correlation is not None:
            numbers = list(correlated([_core.without(q) for q in numbers], covariance, uncertainties=uncertainties,
                                      correlation=correlation, label=f"{whose}calibration"))
        elif uncertainties is not None:
            if len(uncertainties) != len(numbers):
                raise ValueError(f"{len(numbers)} coefficients and {len(uncertainties)} uncertainties")
            for k, size in enumerate(uncertainties):
                if size < 0:
                    raise ValueError("an uncertainty can't be negative")
                numbers[k] = _core.without(numbers[k])
                if size and _core.tracking():
                    cause = Cause(kind="given", label=f"{whose}{names[k]}", basis="given")
                    numbers[k]._with_uncertainty(float(size), "given", cause)
        self.coefficients = tuple(numbers)
        """the coefficients, as numbers without units (quantities that
        carry their uncertainty)"""
        self._quantity = Quantity

    def _described(self) -> str:
        if self.kind == "polynomial":
            return {0: "a constant", 1: "a line", 2: "a quadratic", 3: "a cubic"}.get(
                self._how, f"a polynomial of order {self._how}")
        return "a logarithmic form" if self.kind == "log" else "this form"

    def _coefficient(self, value, k):
        """Coefficient `k` as a number without units, a quantity that
        keeps the uncertainty `value` has"""
        from ..units import Quantity

        if not _core.is_quantity(value):
            return Quantity(float(value), "")
        if np.ndim(value._magnitude):
            raise TypeError("a coefficient is one value, not an array")
        if value.dimensionless and (self.kind != "polynomial" or self.units is None):
            return value.to("")
        if self.kind != "polynomial":
            raise TypeError(f"a coefficient of {self._described()} is a number, for a reading in `reading_units` "
                            f"and a value in `units`; not one with units ({value.units:~P})")
        if self.units is None or (k and self.reading_units is None):
            raise TypeError("coefficients with units need the calibration's `units`"
                            + (" and `reading_units`" if k else "") + ", to be put in")
        from ..units import is_absolute_temperature, is_offset_temperature

        def difference(units):  # Δ°C for °C
            return (Quantity(2, units) - Quantity(1, units)).units

        # a change of the value over a change of the reading to the k-th power; the first is the value
        # where the reading is 0, which can be given as a temperature too
        target = difference(self.units)
        if k:
            target = target/difference(self.reading_units)**k
        elif is_absolute_temperature(value) or is_offset_temperature(value):
            target = self.units
        try:
            converted = value.to(target)
        except Exception as error:
            raise TypeError(f"coefficient {k} is in {value.units:~P}, and this calibration's is in "
                            f"{target:~P}") from error
        return _core.attach(Quantity(converted._magnitude, ""), _core.spread_of(converted))

    @property
    def covariance(self) -> np.ndarray:
        """The covariance matrix of the coefficients: its diagonal is the
        squares of their standard uncertainties"""
        n = len(self.coefficients)
        matrix = np.zeros((n, n))
        spreads = [_core.spread_of(c) for c in self.coefficients]
        for i in range(n):
            for j in range(n):
                if spreads[i] is not None and spreads[j] is not None:
                    matrix[i, j] = sum(change*spreads[j].shared.get(cause, 0.0)
                                       for cause, change in spreads[i].shared.items())/self._factor**2
        return matrix

    def _evaluate(self, x, coefficients):
        """The form's value for the number `x`"""
        if self.kind == "polynomial":
            total = coefficients[-1]
            for c in reversed(coefficients[:-1]):
                total = total*x + c
            return total + 0*x if len(coefficients) == 1 else total
        if self.kind == "log":
            return coefficients[0] + coefficients[1]*np.log(x)
        return self._how(x, *coefficients)

    def _number(self, reading):
        """`reading` as a number in `reading_units`, a quantity without
        units that keeps its uncertainty"""
        from ..units import Quantity

        if not _core.is_quantity(reading):
            return Quantity(np.asarray(reading, dtype=float) if np.ndim(reading) else float(reading), "")
        if self.reading_units is None:
            if not reading.dimensionless:
                raise TypeError(f"this calibration takes a number: give it `reading_units` to take a reading "
                                f"in {reading.units:~P}")
            converted = reading.to("")
        else:
            try:
                converted = reading.to(self.reading_units)
            except Exception as error:
                raise TypeError(f"this calibration takes a reading in {self.reading_units}, not one in "
                                f"{reading.units:~P}") from error
        return _core.attach(Quantity(converted._magnitude, ""), _core.spread_of(converted))

    def __call__(self, reading: Quantity | float | Sequence[float] | np.ndarray) -> Quantity:
        """The value a reading stands for::

            thermometer = kj.Calibration("linear", [0.0, 1.000], uncertainties=[0.2, 0.005],
                                         reading_units="degC", units="degC")
            T_hot = thermometer(Quantity(80, "degC"))      # (80.00 ± 0.45) °C
            T_hot = thermometer(80)                        # the same: a number is in the reading's units
            thermometer(Quantity([20, 50, 80], "degC"))    # three readings at once: [20 50 80] °C

        :param reading: the reading, or an array of them: a quantity, or
            numbers in the calibration's `reading_units`
        :returns: the value, in the calibration's `units`, with the
            uncertainty of the calibration and of the reading
        """
        from ..units import Quantity

        found = self._evaluate(self._number(reading), self.coefficients)
        if _core.is_quantity(found):
            if not found.dimensionless:
                raise TypeError(f"a calibration's function gives a number, for a value in `units`; this one gave "
                                f"{found.units:~P}")
            found = found.to("")
        magnitude = getattr(found, "_magnitude", found)
        value = Quantity(np.array(magnitude, dtype=float) if np.ndim(magnitude) else float(magnitude),
                         "" if self.units is None else self.units)
        spread = _core.spread_of(found)
        if self.repeatability is not None and _core.tracking():
            size = np.asarray(value._uncertainty_size(self.repeatability), dtype=float)
            cause = Cause(kind="given", label=f"{self.name + chr(39) + 's ' if self.name else ''}repeatability",
                          basis="given")
            if size.ndim == 0 and np.ndim(value._magnitude):
                size = np.full(np.shape(value._magnitude), float(size))
            own = _core.each(cause, size) if size.ndim else _core.single(cause, float(size))
            parts = [(1.0, part) for part in (spread, own) if part is not None]
            spread = _core.combined(parts, np.shape(value._magnitude) or None) if parts else None
        return _core.attach(value, spread)

    def __repr__(self) -> str:
        numbers = [_digits.as_text(float(c._magnitude), 5) for c in self.coefficients]
        if self.kind == "polynomial":
            terms = [numbers[0]] + [f"{c} x" + (f"^{k}" if k > 1 else "") for k, c in enumerate(numbers) if k]
            shown = " + ".join(terms)
        elif self.kind == "log":
            shown = f"{numbers[0]} + {numbers[1]} ln(x)"
        else:
            shown = f"{getattr(self._how, '__name__', 'f')}(x, {', '.join(numbers)})"
        units = f"; x in {self.reading_units or 'no units'}, value in {self.units or 'no units'}"
        return f"<Calibration{' of ' + self.name if self.name else ''}: {shown}{units}>"

    @classmethod
    def fit(cls, form: str | int | Callable, readings: Any, references: Any, *, sigma: Any = None,
            start: Sequence[float] | None = None, reading_units: str | None = None, units: str | None = None,
            repeatability: float | str | Quantity | None = None, name: str | None = None) -> Calibration:
        """A calibration fitted to data by least squares

        The coefficients have the covariance of the fit, so a value read
        off the calibration has the uncertainty of the fitted curve there:
        least at the middle of the calibration points, and growing outside
        them. It's the interval that holds 95 %, as any other ± is: the
        standard error times the factor of Student's t distribution for
        the number of points, 1.96 for many and more for a few. Without `sigma`, the covariance is found from how far the
        points scatter about the fit. With it, from the uncertainty given
        for each point. The readings are taken as they are: an uncertainty
        they have isn't used.

        A pressure transducer's voltage at five known pressures, and the
        pressure that a later reading stands for::

            volts = Quantity([1.02, 2.01, 2.98, 4.03, 5.00], "V")
            pressures = Quantity([0, 50, 100, 150, 200], "kPa")
            transducer = kj.Calibration.fit("linear", volts, pressures, name="transducer")
            p = transducer(Quantity(3.50, "V"))        # (124.6 ± 1.7) kPa
            transducer.scatter                         # 1.0976: the points are about 1 kPa off the line

        :param form: as for :class:`Calibration`
        :param readings: the instrument's readings at the calibration
            points, quantities or numbers
        :param references: the true values there, quantities or numbers
        :param sigma: the uncertainty of each reference value, its ±, one
            number or one for each point, in the references' units; or ``"own"``,
            for the uncertainties the references have (default: none, and
            the scatter of the points about the fit says how uncertain it
            is, whatever digits the data were typed with)
        :param start: for a function of your own, a first guess of its
            coefficients
        :param reading_units: the units to take the readings in (default:
            the readings' own)
        :param units: the units of the values (default: the references')
        :param repeatability: as for :class:`Calibration`; or
            ``"scatter"``, for the scatter of the points about the fit
        :param name: the instrument, for an uncertainty budget
        :returns: the calibration; its `scatter` is the standard deviation
            of the points about the fit
        :raises ValueError: with fewer points than coefficients
        """
        from scipy.optimize import curve_fit
        from scipy.stats import t as students

        kind, how, names = _form(form)
        if _core.is_quantity(readings):
            reading_units = reading_units or _units_text(readings)
            x = np.asarray(readings.to(reading_units)._magnitude, dtype=float)
        else:
            x = np.asarray(readings, dtype=float)
        given = None
        if _core.is_quantity(references):
            units = units or _units_text(references)
            converted = references.to(units)
            y = np.asarray(converted._magnitude, dtype=float)
            if _core.spread_of(converted) is not None:
                given = np.broadcast_to(np.asarray(_core.spread_of(converted).size(), dtype=float), y.shape)
        else:
            y = np.asarray(references, dtype=float)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError(f"a fit takes as many readings as references, in one list each: {x.shape} and {y.shape}")
        if isinstance(sigma, str):
            if sigma != "own":
                raise ValueError(f"sigma is each point's uncertainty, or 'own' for the references' own; not {sigma!r}")
            if given is None or not np.all(given > 0):
                raise ValueError("sigma='own' needs an uncertainty for every reference value")
            sigma = given
        elif _core.is_quantity(sigma):
            sigma = sigma.to((references[..., :1] - references[..., :1]).units if _core.is_quantity(references)
                             else "")._magnitude
        if sigma is not None:
            sigma = np.broadcast_to(np.asarray(getattr(sigma, "_magnitude", sigma), dtype=float), y.shape)
            if np.any(sigma <= 0):
                raise ValueError("each point's sigma is more than zero")
        if kind == "function":
            if start is None:
                if names is None:
                    raise TypeError("a fit of a function with any number of coefficients needs `start`, "
                                    "a first guess of them")
                start = [1.0]*len(names)
            count = len(start)

            def model(x, *p):
                return np.asarray(how(x, *p), dtype=float)
        else:
            count = len(names)
            if kind == "log":
                if np.any(x <= 0):
                    raise ValueError("a logarithmic calibration takes readings above zero")
                columns = [np.ones_like(x), np.log(x)]
            else:
                columns = [x**k for k in range(count)]
            design = np.stack(columns, axis=1)

            def model(x, *p):
                return design @ np.asarray(p) if x is fitted else sum(
                    c*(np.log(x) if kind == "log" and k else x**k if kind != "log" else 1.0) for k, c in enumerate(p))

            fitted = x
            if start is None:
                start = np.linalg.lstsq(design, y, rcond=None)[0]
        if x.size < count:
            raise ValueError(f"{count} coefficients need at least {count} calibration points, not {x.size}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # said below, in kiloJoule's words
            found, covariance = curve_fit(model, x, y, p0=np.asarray(start, dtype=float), sigma=sigma,
                                          absolute_sigma=sigma is not None)
        from ..references import _sources

        _sources.record_software("SciPy", "fitting")
        residuals = y - model(x, *found)
        scatter = float(np.sqrt(np.sum(residuals**2)/(x.size - count))) if x.size > count else None
        if not np.all(np.isfinite(covariance)):
            if sigma is None and x.size == count:
                warnings.warn(f"a fit of {count} coefficients to {count} points goes through them all, and says "
                              "nothing of its uncertainty: the calibration is exact. Give more points, or each "
                              "point's `sigma`.", UncertaintyWarning, stacklevel=2)
            else:
                warnings.warn("the fit's covariance couldn't be found, so the calibration is exact",
                              UncertaintyWarning, stacklevel=2)
            covariance = np.zeros((count, count))
        factor = _package.coverage_factor()
        if sigma is not None:  # each point's is a ±, and so is what they give the coefficients
            covariance = covariance/factor**2
        elif x.size > count:
            factor = float(students.ppf((1 + _package.level)/2, x.size - count))
            covariance = covariance*(factor/_package.coverage_factor())**2
        if repeatability == "scatter":
            repeatability = None if scatter is None else scatter*factor
        made = cls(form, list(found), covariance=covariance, reading_units=reading_units, units=units,
                   repeatability=repeatability, name=name)
        made._factor = factor
        made.scatter, made.points = scatter, int(x.size)
        return made
