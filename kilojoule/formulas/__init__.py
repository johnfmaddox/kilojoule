"""
    formulas
    ~~~~~~~~
    Ready-made equations: laws, definitions and correlations, each with
    its source, assumptions, range, notes and cases::

        import kilojoule as kj
        from kilojoule.symbols import *

        kj.formulas.dittus_boelter              # shown with everything about it
        kj.formulas.dittus_boelter(Re_D=Re_D, Pr=Pr, process="cooling")   # Nu_D
        kj.formulas.dittus_boelter.evaluate("Re_D", Nu_D=150, Pr=0.7, process="heating")
        kj.formulas.dittus_boelter.solved_for("Re_D")
        kj.formulas.dittus_boelter.show(Nu_D="Nu_D_air", Re_D="Re_D_air", Pr="Pr_air")
        kj.Equation(kj.formulas.hilpert, Re_D="Re_D_water", Pr="Pr_water", show="sn")
        print(kj.formulas.hilpert.code())       # plain Python to paste
        kj.formulas.heat_transfer               # a set, with its formulas listed
        kj.formulas.search("Nusselt").where(flow="external", Re_D=2e4)
        kj.formulas.browse()                    # widgets to search with (ipywidgets)

    A formula is reached by its ID (``formulas.hilpert``) when only one set
    has it, else through its set (``formulas.heat_transfer.hilpert``), or
    by name with :func:`get` (``formulas.get("Dittus–Boelter")``).

    Finding formulas
    ----------------
    :func:`search` matches words against each formula's name, aliases,
    output, description, ``applies_to`` values and assumptions, and gives
    a :class:`FormulaList`: a table, with the ``applies_to`` keys and the
    ranges left to narrow it by listed under it. ``.where(flow="external")``
    keeps the formulas that apply to a value, and ``.where(Re_D=2e4)`` those whose
    range admits a value, showing which case applies. A set has
    ``search`` and ``where`` too (``formulas.heat_transfer.where(...)``).

    Adding formulas
    ---------------
    Write one TOML file per formula, named for its ID, in a set folder (see
    :mod:`kilojoule.formulas._sets` for where sets are found: your own
    ``formulas/`` folder in kiloJoule's config folder, or ``formulas/``
    next to a course's ``kilojoule.toml``). Upgrades never touch either.
    The fields are :class:`Formula`'s arguments plus ``schema = 1``; the
    built-in files in ``kilojoule/formulas/heat_transfer/`` are examples.
    After adding or editing one, :func:`reload`; ``kilojoule formulas
    validate PATH`` checks a set, examples included.

    A file with ``extends = "set.id"`` adds references, a note or
    instructions to another set's formula (a textbook's equation numbers,
    say) without copying it.

    ``params["formulas.out_of_range"]`` says what a value outside a
    formula's range does: ``"warn"`` (default), ``"error"`` or ``"ignore"``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from .._uncertainty import _digits
from ._formula import (
    Balance, Case, Citation, Condition, Formula, FormulaError, FormulaRangeError,
    FormulaRangeWarning, RangeCheck, Symbol,
)
from . import _figures
from ._search import FormulaList
from ._sets import FormulaFileWarning, FormulaSet, library as _library, read_root
from typing import Any

__all__ = [
    "Formula", "FormulaSet", "FormulaList", "FormulaError", "FormulaRangeWarning", "FormulaRangeError",
    "FormulaFileWarning", "Balance", "RangeCheck", "Case", "Symbol", "Condition", "Citation",
    "get", "add", "reload", "sets", "ids", "problems", "validate", "search", "browse",
]


def get(name: str) -> Formula:
    """A formula, by its name or its ID::

        f = kj.formulas.get("Reynolds number")      # or by its ID, "reynolds_number"
        f(V=Quantity(3, "m/s"), D=Quantity(25, "mm"), nu=Quantity(15, "mm^2/s"))
        # 5000: air at 20 °C, at 3 m/s in a 25 mm tube

    :param name: the formula's full ID (``"heat_transfer.hilpert"``), its
        ID alone (``"hilpert"``), or one of its names
        (``"Dittus–Boelter"``); capitals and dashes don't matter
    :returns: the formula
    :raises KeyError: if there's none, or more than one set has it
    """
    return _library.get(name)


def search(text: str = "", **conditions: Any) -> FormulaList:
    """Find formulas by words::

        kj.formulas.search("cylinder cross flow")
        kj.formulas.search("Nusselt", flow="external", Re_D=2e4)

    A formula matches when its name, ID, output, description, what it
    applies to or its assumptions have every word, in any order; capitals
    and accents don't matter. With no words, every formula is listed.
    Shown, the result is a table, with what's left to narrow it by under
    it.

    :param text: the words to look for
    :param **conditions: what the formulas must fit, as
        :meth:`FormulaList.where` takes them: ``flow="external"`` for what
        a formula applies to, ``Re_D=2e4`` for a value its range must admit
    :returns: the formulas found
    """
    from ._search import search as _search

    every = [f for s in _library.sets().values() for f in s]
    return _search(every, text, **conditions)


def browse(text: str = "", **conditions: Any) -> Any:
    """Search the formulas with boxes and lists, in a notebook::

        kj.formulas.browse()                              # every formula, to narrow down
        kj.formulas.browse("Nusselt", flow="external")    # starting from a search

    There's a box for words, a list for each thing a formula can apply
    to, with the number of formulas each choice leaves, and boxes for the
    values of symbols that have ranges. Pick a formula to see it, with a
    call to paste. The search is also written as a line of code to keep.

    It needs ipywidgets (``pip install "kilojoule[widgets]"``). Without
    it, it warns and gives the table :func:`search` gives.

    :param text: words to start the search with
    :param **conditions: what the formulas must fit, as
        :meth:`FormulaList.where` takes them: ``flow="external"`` for what
        a formula applies to, ``Re_D=2e4`` for a value its range must admit
    :returns: the browser, which a cell that ends with it shows
    """
    from ._browse import browse as _browse

    return _browse(text, **conditions)


def add(formula: Formula) -> Formula:
    """Add a formula defined in the notebook, until the kernel restarts::

        f = kj.formulas.add(kj.Formula("adiabatic_fin_efficiency", name="Fin efficiency, adiabatic tip",
                                       kind="model", equation="eta_f = tanh(m*L)/(m*L)", output="eta_f",
                                       symbols={"eta_f": {}, "m": {"units": "1/m"}, "L": {"units": "m"}},
                                       set="mine"))
        kj.formulas.mine.adiabatic_fin_efficiency(m=Quantity(14, "1/m"), L=Quantity(50, "mm"))   # 0.86338

    Adding one with the same set and ID again replaces it.

    :param formula: the formula, a :class:`Formula`
    :returns: the formula
    """
    return _library.add(formula)


def reload() -> None:
    """Read every formula file again: after you add or change one, or
    change the folder you're working in::

        kj.formulas.reload()      # after saving a course's formulas/me325/adiabatic_fin_efficiency.toml
        kj.formulas.me325         # the course's set, with the new formula in it

    A file that can't be read is left out, with a warning that names it
    and says why.
    """
    _library.reload()


def sets() -> dict[str, FormulaSet]:
    """Every formula set there is::

        list(kj.formulas.sets())    # ['fluids', 'heat_transfer', 'mass_transfer', 'textbooks', ...]
        kj.formulas.sets()["heat_transfer"].title      # 'Heat transfer'

    :returns: the sets, by name
    """
    return dict(_library.sets())


def ids() -> list[str]:
    """Every formula's full ID, such as ``"heat_transfer.hilpert"``::

        "heat_transfer.hilpert" in kj.formulas.ids()                    # True
        [i for i in kj.formulas.ids() if i.endswith("biot_number")]     # ['heat_transfer.biot_number']

    :returns: the IDs, one set's after another's
    """
    return _library.ids()


def problems() -> list[tuple]:
    """The formula files that couldn't be read, and so were left out::

        kj.formulas.problems()      # [] when every file was read
        # with kind = "rule" in a course's formulas/me325/adiabatic_fin_efficiency.toml, that file's
        # path and "kind is one of law, definition, correlation, model, not 'rule'"

    :returns: each file with the reason, as ``(path, message)``
    """
    return _library.problems


def validate(path: str | Path | None = None) -> list[str]:
    """Check formula files, and say what's wrong with them::

        kj.formulas.validate("formulas")      # a course's folder of sets; [] when nothing is wrong
        # with a wrong value in an example of one file, a message for it:
        # ['...adiabatic_fin_efficiency.toml: example 1: eta_f is 0.863383, not 0.9 (within 0.10%)']

    Beyond reading each file, it checks that every reference is found,
    that what a formula applies to is something its set declares, that
    the sides of each equation have the same dimensions, and that every
    example gives the value it expects. A set's theory pages, and the
    concepts beside the sets, are checked too: each link leads to a file
    that's there, and each name is a concept's or a formula's.

    :param path: a folder of formula sets (default: every set there is)
    :returns: what's wrong, a message each; empty when nothing is
    """
    if path is None:
        found = list(_library.sets().values())
        messages = [f"{p}: {m}" if p else m for p, m in _library.problems]
    else:
        path = Path(path)
        if not path.is_dir():
            return [f"{path}: there's no such folder"]
        found, messages = [], []
        for result, notes, extends in read_root(path, "checked", path.name):
            messages += [f"{p}: {m}" for p, m in notes]
            for set_name, file, data, _ in extends:
                try:
                    _library._find(data["extends"])
                except LookupError as error:
                    messages.append(f"{file}: extends {data['extends']!r}: {error}")
            if result is not None:
                found.append(result)
    for formula_set in found:
        for formula in formula_set:
            messages += [f"{formula.source_file or formula.qualified_id}: {m}"
                         for m in _formula_problems(formula, formula_set)]
        messages += _page_problems(formula_set)
    from ._docs import theory_problems

    # the sets' theory pages, and the concepts beside them: a link or a name that leads nowhere
    messages += [f"{p}: {m}" if p else m for p, m in theory_problems(found)]
    return messages


def _page_problems(formula_set):
    """What's wrong with the IDs a set's pages list (``[[pages]]`` in its set.toml)"""
    where = f"{Path(formula_set.path) / 'set.toml'}" if formula_set.path else formula_set.name
    messages, seen = [], {}
    for page in formula_set.pages:
        for name in page.ids:
            if name not in formula_set.formulas:
                messages.append(f"{where}: the page {page.name!r} lists {name!r}, which isn't one of the set's formulas")
            elif name in seen:
                messages.append(f"{where}: {name!r} is listed on two pages, {seen[name]!r} and {page.name!r}")
            seen.setdefault(name, page.name)
    return messages


def _formula_problems(formula, formula_set):
    from ..units import Quantity

    found = []
    if formula.kind == "correlation" and not formula.citations:
        found.append("a correlation cites its source (references = [...])")
    for citation in formula.citations:
        if citation.reference is None:
            found.append(f"it cites {citation.key!r}, which neither kiloJoule's bibliography nor "
                         "its set.toml has")
    if formula_set.applies_to:
        for key, values in formula.applies_to.items():
            if key not in formula_set.applies_to:
                found.append(f"applies_to key {key!r} isn't one its set declares ({', '.join(formula_set.applies_to)})")
                continue
            for value in values:
                if value not in formula_set.applies_to[key]:
                    found.append(f"applies_to {key} = {value!r} isn't one of {', '.join(formula_set.applies_to[key])}")
    for name in formula.see_also:
        try:
            if _library.related(formula, name, formula_set) is formula:
                found.append(f"see_also {name!r} is the formula itself")
        except LookupError as error:
            found.append(f"see_also {name!r}: {error}")
    for number, name in _figures.unknown_symbols(formula.figures, {*formula.symbols, *formula.options}):
        found.append(f"figure {number} shows {name}, which isn't one of its symbols or options")
    if formula.computes:
        for case in formula.cases or [None]:
            # distinct values, so a difference of two symbols isn't zero;
            # intermediates worked out, so their units are checked too
            ones = {n: Quantity(1 + 0.37 * (k + 1), formula.symbols[n].units)
                    for k, n in enumerate(formula.equation_symbols) if n not in formula.all_intermediates}
            try:
                # only units matter: a log of these made-up values may be NaN
                with np.errstate(all="ignore"):
                    lhs, rhs = (Quantity(1) * formula._side(i, ones, case) for i in (0, 1))
                if lhs.dimensionality != rhs.dimensionality:
                    found.append(f"its sides have different dimensions: {lhs.units:~P} and {rhs.units:~P}")
                    break
            except Exception as error:
                found.append(f"its sides can't be evaluated with each symbol's units: {error}")
                break
    for i, example in enumerate(formula.examples, 1):
        found += _example_problems(formula, i, example)
    from . import _charts

    for i, chart in enumerate(formula._charts, 1):
        try:
            for label, x, y in _charts.data(formula, chart, points=9):
                if not np.isfinite(y).any():
                    found.append(f"chart {i}: its curve {label or ''} has no finite value")
        except Exception as error:
            found.append(f"chart {i} can't be worked out: {type(error).__name__}: {error}")
    return found


def _example_problems(formula, number, example):
    from ..units import Quantity

    tolerance = example.get("tolerance", 1e-3)

    def value(name, given):
        if name in formula.options:
            return given
        if isinstance(given, str):
            return Quantity(given)
        return Quantity(given, formula.symbols[name].units)

    try:
        given = {k: value(k, v) for k, v in example["given"].items()}
    except Exception as error:
        return [f"example {number}: {error}"]
    found = []
    for name, expected in example["expect"].items():
        if name not in formula.symbols:
            found.append(f"example {number} expects {name!r}, which isn't one of its symbols")
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = formula.evaluate(name, **{k: v for k, v in given.items() if k != name})
            except Exception as error:
                found.append(f"example {number}: finding {name} raises {type(error).__name__}: {error}")
                continue
        if any(issubclass(w.category, FormulaRangeWarning) for w in caught):
            found.append(f"example {number} is outside the formula's range")
        target = value(name, expected).to(formula.symbols[name].units).magnitude
        got = result.to(formula.symbols[name].units).magnitude
        if abs(got - target) > tolerance * abs(target):
            found.append(f"example {number}: {name} is {_digits.as_text(got, 6)}, not {_digits.as_text(target, 6)} "
                         f"(within {tolerance:.2%})")
    return found


def __getattr__(name):
    # formulas.hilpert, formulas.heat_transfer
    if name.startswith("_"):
        raise AttributeError(name)
    loaded = _library.sets()
    if name in loaded:
        return loaded[name]
    try:
        return _library._find(name)
    except LookupError as error:
        raise AttributeError(str(error)) from None


def __dir__():
    names = set(globals()) | set(_library.sets())
    names |= {f.id for s in _library.sets().values() for f in s}
    return sorted(names)
