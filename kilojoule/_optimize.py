"""The optimizer's calls (roadmap feature 14): ``maximize``, ``minimize``,
``target`` and ``tradeoff``.

Design variables are declared with :func:`~kilojoule._showcalc.unknowns.Design`;
limits are ``<``, ``<=``, ``>`` and ``>=`` statements in a ``%%kilojoule``
cell, as equations are ``==`` statements.

Each searches in a ``%%kilojoule`` cell, which keeps the equations the
search solves (:mod:`kilojoule._showcalc.optimizer`): there each call
checks its arguments and hands the cell a :class:`Request`. In plain
Python the objective is given as text or as a function, with its
equations and limits as text after it (:mod:`kilojoule._plain`); a
quantity there has no equations, so the call checks its arguments,
warns at the notebook's line, and changes nothing. ``tradeoff`` gives a
:class:`Front`, a table of the designs on the trade-off's front.
"""

import contextvars
import numbers
import sys
from dataclasses import dataclass, field

from ._params import solver_warning

OUTSIDE_NOTE = ("given a quantity, the optimizer searches only in a %%kilojoule cell, which keeps the equations it "
                "solves: here the call is checked, and changes nothing. In plain Python, give the objective as text, "
                "with its equations after it, or as a function")

#: the requests of the ``%%kilojoule`` statement running now, a list, or
#: ``None`` outside one
_REQUESTS = contextvars.ContextVar("kilojoule_optimizer_requests", default=None)


@dataclass
class Request:
    """A call of ``maximize``, ``minimize`` or ``target`` in a
    ``%%kilojoule`` cell, checked: the cell searches"""

    kind: str
    """``"maximize"``, ``"minimize"`` or ``"target"``"""
    objective: object
    """the objective's value, holding the unknowns"""
    over: list | None = None
    """the design variables to search, if not all"""
    value: object = None
    """for a target, the value to aim for"""
    tol: object = None
    """how near counts: for a target, as met; for ``maximize`` and
    ``minimize``, as the optimum. A fraction of the target or optimum, or
    a quantity in the objective's units; ``None`` for the default"""
    goals: dict | None = None
    """for a trade-off, ``{"maximize": [...], "minimize": [...],
    "target": [(objective, value), ...]}``"""
    points: int | None = None
    """for a trade-off, its ``points=``"""
    method: str | None = None
    """``method=``: ``"auto"``, ``"symbolic"`` or ``"numeric"``; ``None``
    for the ``optimize.method`` setting"""
    result: object = None
    """for a trade-off, the :class:`Front` the cell found: what the call
    gives"""
    search: object = None
    """the :class:`~kilojoule._showcalc.optimizer.Search` it made"""
    outcome: object = None
    """what the search gave"""
    written: list = field(default_factory=list)
    """the names it gave values"""


def _request(kind, objective, over, value=None, tol=None, goals=None, points=None, method=None) -> bool:
    """Hand the ``%%kilojoule`` cell running the call a :class:`Request`:
    whether there is one"""
    requests = _REQUESTS.get()
    if requests is None:
        return False
    requests.append(Request(kind, objective, None if over is None else _listed(over), value, tol, goals, points,
                            method=method))
    return True


class Front:
    """A trade-off's Pareto front (roadmap feature 14, D29): a row for
    each design on it, where no objective can get better without another
    getting worse

    ``front = kj.tradeoff(maximize=eta_th, minimize=C_total)``, in a
    ``%%kilojoule`` cell. A column for each design variable and each
    objective (a target has its value's column and its miss's,
    ``"dp miss"``), named as written. ``front["eta_th"]`` is a column (a
    quantity array, or a list for values that aren't numbers),
    ``front[0]`` a row (a dict), ``len(front)`` the number of designs,
    and ``front.to_pandas()`` a DataFrame with the units in the column
    names. Shown, it's the table the cell shows.
    """

    def __init__(self, columns, rows, markdown=""):
        self.columns = list(columns)
        """the column names: design variables, then objectives"""
        self._rows = [tuple(row) for row in rows]
        self._markdown = markdown

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return (dict(zip(self.columns, row)) for row in self._rows)

    def __getitem__(self, key):
        if isinstance(key, int):
            return dict(zip(self.columns, self._rows[key]))
        if key not in self.columns:
            raise KeyError(f"{key!r}: the front's columns are {', '.join(map(repr, self.columns))}")
        column = [row[self.columns.index(key)] for row in self._rows]
        return _column(column)

    def to_pandas(self):
        """The front as a pandas DataFrame: magnitudes, with each
        column's units in its name (``"p_2 [kPa]"``)"""
        import pandas as pd

        data = {}
        for name in self.columns:
            values = self[name]
            units = getattr(values, "units", None)
            label = name + (f" [{units:~P}]" if units is not None and not values.dimensionless else "")
            data[label] = list(getattr(values, "magnitude", values))
        return pd.DataFrame(data)

    def _repr_markdown_(self):
        return self._markdown

    def __repr__(self):
        return f"<Front: {len(self)} design{'' if len(self) == 1 else 's'}; columns {', '.join(self.columns)}>"


def _column(values):
    """A column's values as one quantity array, a numpy array, or a list"""
    import numpy as np

    from .units import Quantity

    if values and all(isinstance(v, Quantity) for v in values):
        units = values[0].units
        try:
            return Quantity(np.array([v.to(units).magnitude for v in values], dtype=float), units)
        except Exception:
            return values
    if values and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values):
        return np.array(values, dtype=float)
    return values


def _plain_call(kind, goals, equations, over=None, method=None, tol=None, points=None):
    """What the call gives if it's a plain one, its objective text or a
    function (:mod:`kilojoule._plain`), else ``None``"""
    from . import _plain

    objectives = [g[0] if k == "target" else g for k, given in goals.items() for g in given]
    if not _plain.is_plain(*objectives):
        if equations:
            raise TypeError(f"{kind} takes equations after its objective only in plain Python, with the objective as "
                            "text or a function. In a %%kilojoule cell, write each on a line of its own")
        return None
    _method(kind, method)
    frame = sys._getframe(2)
    try:
        return _plain.optimize(_plain.Aim(kind, goals, over, tol, method, points), equations, frame)
    except TypeError as error:
        if kind == "minimize" and callable(objectives[0]):
            error.add_note("this is kiloJoule's minimize: scipy's, whose function takes an array, is "
                           "scipy.optimize.minimize")
        raise
    finally:
        del frame


def _optimization(function):
    """Mark `function` as one of the optimizer's calls, which ``%%kilojoule``
    runs even when its arguments hold unknowns"""
    function._kilojoule_optimization = True
    return function


def is_optimization(function) -> bool:
    """Whether `function` is one of the optimizer's calls"""
    return getattr(function, "_kilojoule_optimization", False) is True


@_optimization
def maximize(objective, /, *equations, over=None, method=None, tol=None):
    """Pick the design variables that make `objective` largest (roadmap
    feature 14)

    ``maximize(eta_th)`` searches every design variable (:func:`Design`)
    that `objective` depends on, within the limits (``x[6] >= 0.88``
    statements) that apply, and writes the best design and the values
    solved with it back, as the solver does, in a ``%%kilojoule`` cell.

    In plain Python, give the objective as text, with its equations and
    limits after it, or as a function, called with the values its
    arguments' names have; the call gives a
    :class:`~kilojoule._plain.Solution`::

        r = Design("mm", bounds=(1, 50))
        best = maximize("Q", "Q = h*A*dT", "A = 2*pi*r*L", "r <= r_max")
        best = maximize(heat_rate)      # def heat_rate(r): ...

    :param objective: the quantity to make largest: a name, a table
        entry or a formula, holding a design variable; in plain Python,
        its text, or a function
    :param equations: in plain Python, the equations and limits, as text
        or :class:`~kilojoule.display.Equation` objects
    :param over: the design variables to search, if not all of them
    :param method: ``"auto"`` (symbolically where the objective works
        out to a formula in the design variables, else numerically),
        ``"symbolic"`` or ``"numeric"``; ``None`` for the
        ``optimize.method`` setting
    :param tol: how near the best value counts as the optimum: a
        positive number, a fraction of the optimum (``1e-4``), or a
        quantity in the objective's units (``Quantity(0.1, 'kJ/kg')``); the
        local search stops within it, and designs within it of the best
        are reported as ties. ``None`` for as close as the search gets,
        with ties within ``display.check_tolerance``
    :raises TypeError: for an objective that isn't one number or
        quantity (a function, a name in quotes, a comparison), or an
        `over` that isn't a list of design variables
    :raises ValueError: for an objective with a value, which can't
        depend on a design variable, or a `method` that isn't one of
        those
    """
    found = _plain_call("maximize", {"maximize": [objective]}, equations, over, method, tol)
    if found is not None:
        return found
    _objective("maximize", objective)
    _over(over)
    _method("maximize", method)
    _tolerance(objective, tol, "maximize")
    if not _request("maximize", objective, over, tol=tol, method=method):
        solver_warning(f"maximize: {OUTSIDE_NOTE}")


@_optimization
def minimize(objective, /, *equations, over=None, method=None, tol=None):
    """Pick the design variables that make `objective` smallest (roadmap
    feature 14); otherwise as :func:`maximize`

    This is kiloJoule's ``minimize``, not scipy's
    (``scipy.optimize.minimize``): a function's arguments are design
    variables by name, with units, not an array.
    """
    found = _plain_call("minimize", {"minimize": [objective]}, equations, over, method, tol)
    if found is not None:
        return found
    _objective("minimize", objective)
    _over(over)
    _method("minimize", method)
    _tolerance(objective, tol, "minimize")
    if not _request("minimize", objective, over, tol=tol, method=method):
        solver_warning(f"minimize: {OUTSIDE_NOTE}")


@_optimization
def target(objective, value, /, *equations, over=None, tol=None, method=None):
    """Pick the design variables that bring `objective` closest to
    `value` (roadmap feature 14, D30); otherwise as :func:`maximize`

    ``target(dp, Quantity(50, 'kPa'))``: as close as the ranges and lists
    allow, with the miss reported. A target met by more than one design
    is an error, never a quiet choice.

    :param value: the target: a number, or a quantity in units that
        convert to `objective`'s
    :param tol: how near counts as met: a positive number, a fraction of
        the target (``1e-3``), or a quantity in the objective's units
        (``Quantity(0.5, 'kPa')``); ``None`` for
        ``display.check_tolerance``, as ``==`` checks use
    :param method: as for :func:`maximize`: ``"auto"`` solves
        ``objective == value`` symbolically where it can
    :raises TypeError: as for :func:`maximize`, and for a `value` or
        `tol` that isn't one number or quantity, or whose units don't fit
    :raises ValueError: for a `tol` that isn't positive
    """
    found = _plain_call("target", {"target": [(objective, value)]}, equations, over, method, tol)
    if found is not None:
        return found
    _objective("target", objective)
    _target_value(objective, value)
    _over(over)
    _tolerance(objective, tol)
    _method("target", method)
    if not _request("target", objective, over, value, tol, method=method):
        solver_warning(f"target: {OUTSIDE_NOTE}")


@_optimization
def tradeoff(*equations, maximize=None, minimize=None, target=None, over=None, points=None):
    """The Pareto front between two or more objectives (roadmap
    feature 14, D29): the designs where none can get better without
    another getting worse

    ``front = tradeoff(maximize=eta_th, minimize=C_total)``, in a
    ``%%kilojoule`` cell, gives a :class:`Front`, a row for each design on
    the front, and shows it. Each of `maximize` and `minimize` takes one
    objective or a list; `target` takes a pair, ``(objective, value)``,
    or a list of pairs, whose miss is minimized. No design is chosen, so
    nothing is written back. In plain Python the objectives are text or
    functions, and `equations` as for :func:`maximize`.

    :param points: how many points to find on the front over ranges (at
        least 2), or ``None`` for 11
    :raises TypeError: as for :func:`maximize` and :func:`target`, and
        for a `target` that isn't a pair or a list of pairs
    :raises ValueError: for fewer than two objectives in all
    """
    from ._plain import is_plain

    goals = {"maximize": _listed(maximize), "minimize": _listed(minimize), "target": _pairs(target)}
    plain = is_plain(*goals["maximize"], *goals["minimize"], *(g for g, _ in goals["target"]))
    if equations and not plain:
        _plain_call("tradeoff", goals, equations)  # raises: they're for plain Python
    count = 0
    for name in ("maximize", "minimize"):
        for objective in goals[name]:
            if not plain:
                _objective(f"tradeoff({name}=)", objective)
            count += 1
    for objective, value in goals["target"]:
        if not plain:
            _objective("tradeoff(target=)", objective)
            _target_value(objective, value)
        count += 1
    if count < 2:
        raise ValueError(
            f"tradeoff(...) has {count} objective{'' if count == 1 else 's'}: a trade-off is between at "
            "least two. For one, use maximize(...), minimize(...) or target(...)")
    if points is not None and (isinstance(points, bool) or not isinstance(points, numbers.Integral)
                               or points < 2):
        raise ValueError(f"points= takes a whole number, at least 2, not {points!r}")
    if plain:
        return _plain_call("tradeoff", goals, equations, over, points=points)
    _over(over)
    if not _request("tradeoff", None, over, goals=goals, points=points):
        solver_warning(f"tradeoff: {OUTSIDE_NOTE}")
    return None


#: ``method=``'s values, and the ``optimize.method`` setting's
METHODS = ("auto", "symbolic", "numeric")


def _method(call, method):
    """Check `method`: one of :data:`METHODS`, or ``None``"""
    if method is None:
        return
    if not isinstance(method, str):
        raise TypeError(f"{call}: method= takes one of {', '.join(map(repr, METHODS))}, not {method!r}")
    if method not in METHODS:
        raise ValueError(f"{call}: method= takes one of {', '.join(map(repr, METHODS))}, not {method!r}")


def _listed(given) -> list:
    if given is None:
        return []
    if isinstance(given, (list, tuple)):
        return list(given)
    return [given]


def _pairs(given) -> list:
    """`target=`'s pairs: one ``(objective, value)``, or a list of them"""
    if given is None:
        return []
    if isinstance(given, tuple) and len(given) == 2 and not isinstance(given[0], (tuple, list)):
        return [given]
    if isinstance(given, (list, tuple)) and all(isinstance(p, (tuple, list)) and len(p) == 2 for p in given):
        return [tuple(p) for p in given]
    raise TypeError(
        "target= takes a pair, (objective, value), or a list of pairs, as in "
        f"target=(dp, Quantity(50, 'kPa')); not {given!r}")


def _objective(call, objective):
    """Check that `objective` can be optimized: one number or quantity,
    holding an unknown"""
    import numpy as np

    from ._showcalc.unknowns import is_unknown
    from .units import Quantity

    if isinstance(objective, str):
        raise TypeError(f"{call} takes the quantity itself, not its name in quotes: {call}({objective})")
    if callable(objective) and not isinstance(objective, Quantity):
        message = f"{call} takes the quantity to optimize, not a function"
        if call == "minimize":
            message += (": this is kiloJoule's minimize. scipy's, which takes a function, is "
                        "scipy.optimize.minimize")
        raise TypeError(message)
    if _is_comparison(objective):
        raise TypeError(f"{call} takes a quantity, not a comparison: a limit (x[6] >= 0.88) goes "
                        "on a line of its own")
    if is_unknown(objective):
        return
    if not isinstance(objective, numbers.Real | Quantity | np.ndarray) or isinstance(objective, bool):
        raise TypeError(f"{call} takes a number or a quantity, not {objective!r}")
    if np.size(getattr(objective, "magnitude", objective)) != 1:
        raise TypeError(f"{call} takes one value, not an array")
    raise ValueError(
        f"{call}: the objective has a value, {objective}, so it doesn't depend on a design "
        "variable: declare one with Design(...), and work the objective out from it")


def _is_comparison(value) -> bool:
    import numpy as np

    magnitude = getattr(value, "magnitude", value)
    # x >= 0.88 gives a bool, or with an unknown x a sympy relation
    return isinstance(magnitude, (bool, np.bool_)) or getattr(magnitude, "is_Relational", False) is True


def _target_value(objective, value):
    """Check `target`'s value: one number or quantity, with units that
    convert to the objective's"""
    import numpy as np

    from ._showcalc.unknowns import declaration, is_unknown
    from .units import Quantity

    if isinstance(value, bool) or not isinstance(value, numbers.Real | Quantity) or is_unknown(value):
        raise TypeError(f"target: the value to aim for must be a number or a quantity, not {value!r}")
    if np.size(getattr(value, "magnitude", value)) != 1:
        raise TypeError("target: the value to aim for must be one value, not an array")
    if not isinstance(objective, Quantity) and any(
            declaration(symbol) is None for symbol in getattr(objective, "free_symbols", ())):
        # an unknown whose units aren't known yet (a property call's
        # result, in a %%kilojoule cell): the search checks its values'
        return
    has_units = isinstance(objective, Quantity) and not objective.dimensionless
    if isinstance(value, Quantity) and not value.dimensionless:
        if not has_units or objective.dimensionality != value.dimensionality:
            shown = f"{objective.units:~P}" if isinstance(objective, Quantity) else "no units"
            raise TypeError(f"target: the value, {value}, doesn't convert to the objective's units ({shown})")
    elif has_units:
        raise TypeError(
            f"target: the value, {value}, has no units, but the objective is in {objective.units:~P}: "
            f"give them, as in Quantity({value}, '{objective.units:~C}')")


def _tolerance(objective, tol, call="target"):
    """Check `tol=`: ``None``, a positive number (a fraction of the
    target, or of the optimum), or a positive quantity in the objective's
    units"""
    import math

    from .units import Quantity

    if tol is None:
        return
    of = "the target" if call == "target" else "the optimum"
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real | Quantity):
        raise TypeError(f"{call}: tol= takes a fraction of {of}, or a quantity in the objective's units; "
                        f"not {tol!r}")
    magnitude = getattr(tol, "magnitude", tol)
    if not isinstance(magnitude, numbers.Real) or not math.isfinite(magnitude) or magnitude <= 0:
        raise ValueError(f"{call}: tol= must be positive, not {tol}")
    if isinstance(tol, Quantity) and not tol.dimensionless:
        if isinstance(objective, Quantity) and objective.dimensionality != tol.dimensionality:
            raise TypeError(f"{call}: tol={tol} doesn't convert to the objective's units: give a fraction of "
                            f"{of}, or a quantity in its units")


def _over(over):
    """Check `over=`: ``None``, or a list of design variables"""
    from ._showcalc.unknowns import is_design

    if over is None:
        return
    items = _listed(over)
    if not items:
        raise ValueError("over= lists no design variables: leave it out to search them all")
    for item in items:
        if not is_design(item):
            raise TypeError(f"over= takes design variables, declared with Design(...); not {item!r}")
