"""How far a correlation's values are from the measurements it was fitted
to: a formula's ``uncertainty`` field

A law or a definition is exact, and adds nothing to the uncertainty of
the values put in it. A correlation adds its own scatter, which is often
the largest part of a result's. Its source states it in one of a few
ways, and a formula file keeps the statement as it was made::

    [[uncertainty]]
    within = 20                  # percent: the data are within ±20 %...
    covers = 90                  # ...or this percentage of them are
    when = "Re_D >= 1e4"         # where it's stated for (default: everywhere)
    source = "Gnielinski1975"    # who states it, a reference's key
    where = "abstract"
    note = "for liquids; gases agree more closely"

``mean = 16`` (the mean absolute deviation) and ``rms = 5.5`` (the
standard deviation) take the place of ``within``. ``unstated = "why"`` is
for a correlation no figure was found for: nothing is added, and the
formula says so. ``none = "why"`` is for one that adds none: a solution,
or a fit to one, rather than a fit to measurements, or a part of another
correlation, counted there.

The statements are brought to one level, the interval that holds about
95 % of the data (or the part ``uncertainty.level`` says), by taking the
deviations as normally distributed (:meth:`Accuracy.percent`).
"""

from __future__ import annotations

import numbers
from collections.abc import Iterator
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _uncertainty as _package
from .._uncertainty import _core
from .._uncertainty._core import Cause

if TYPE_CHECKING:
    from ._formula import Condition, Formula

#: the ways a deviation is stated, each a percentage
MEASURES = ("within", "mean", "rms")
#: the ways a formula says it has none
NONE = ("unstated", "none")
FIELDS = (*MEASURES, "covers", *NONE, "when", "source", "where", "note")

#: the largest a correlation's uncertainty is taken to be, percent
LARGEST = 100.0

#: of normally distributed deviations: the standard deviation over the mean absolute deviation, √(π/2)
_RMS_PER_MEAN = (np.pi/2)**0.5


class AccuracyError(ValueError):
    """An ``uncertainty`` field that isn't valid"""


@dataclass(frozen=True)
class Accuracy:
    """What a source states of a correlation's accuracy: one row of its
    ``uncertainty`` field"""

    measure: str
    """``"within"``, ``"mean"``, ``"rms"``, ``"unstated"`` or ``"none"``"""
    value: float | None = None
    covers: float | None = None
    condition: Condition | None = None
    options: tuple = ()
    source: str = ""
    where: str = ""
    note: str = ""
    why: str = ""

    @property
    def percent(self) -> float | None:
        """The interval that holds about 95 % of the data, percent of the
        value; ``None`` where there's none

        A plain "within 20 %" is taken as it is. "90 % within 20 %" is
        scaled by the ratio of a normal distribution's 95 % and 90 %
        intervals, a standard deviation by 1.96, and a mean absolute
        deviation by 1.96·√(π/2) = 2.46. Where the ``uncertainty.level``
        setting isn't 95 %, the interval is the one that holds that part.
        """
        if self.value is None:
            return None
        deviations = _package.coverage_factor()  # how many standard deviations the interval reaches
        if self.measure == "rms":
            size = deviations*self.value
        elif self.measure == "mean":
            size = deviations*_RMS_PER_MEAN*self.value
        elif self.covers is not None:
            size = self.value*deviations/NormalDist().inv_cdf(0.5 + self.covers/200)
        else:
            size = self.value*_package.from_95_percent()
        return min(size, LARGEST)

    @property
    def size(self) -> str:
        """The interval in words: ``±25 %``; ``""`` where there's none"""
        if self.percent is None:
            return ""
        return f"±{self.percent:.{1 if self.percent < 9.95 else 0}f} %".replace(".0 ", " ")

    def describe(self) -> str:
        """The statement in words: ``90 % of the data within 20 %``"""
        if self.measure in NONE:
            return self.why
        if self.measure == "rms":
            return f"standard deviation {self.value:g} %"
        if self.measure == "mean":
            return f"mean absolute deviation {self.value:g} %"
        if self.covers is not None:
            return f"{self.covers:g} % of the data within {self.value:g} %"
        return f"within {self.value:g} %"

    def holds(self, options: dict, magnitudes: dict) -> Any:
        """Whether it's stated for these values: ``True``, ``False``, one of
        them for each element of an array, or ``None`` if a value it depends
        on isn't known"""
        if any(name in options and options[name] != value for name, value in self.options):
            return False
        undecided = any(name not in options for name, _ in self.options)
        if self.condition is not None:
            try:
                found = self.condition.mask(magnitudes)
            except (TypeError, ValueError):  # an unknown's value
                found = None
            if found is None:
                undecided = True
            elif not np.any(found):
                return False
            elif not undecided:
                return found
        return None if undecided else True

    def field(self) -> dict:
        """The row as a formula file writes it"""
        entry = {self.measure: self.why if self.measure in NONE else self.value}
        if self.covers is not None:
            entry["covers"] = self.covers
        if self.condition is not None and self.options:
            entry["when"] = {**dict(self.options), "condition": self.condition.text}
        elif self.condition is not None:
            entry["when"] = self.condition.text
        elif self.options:
            entry["when"] = dict(self.options)
        entry.update({name: getattr(self, name) for name in ("source", "where", "note") if getattr(self, name)})
        return entry


def _percentage(value, name, place, most=None):
    if isinstance(value, str) and value.strip().endswith("%"):
        value = value.strip()[:-1]
        try:
            value = float(value)
        except ValueError:
            pass
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not value > 0 or (most and value >= most):
        raise AccuracyError(f"{place}: {name} is a percentage, not {value!r}")
    return float(value)


def parse(entries: Any, kind: str, options: dict, condition: Any, where: str) -> tuple[Accuracy, ...]:
    """A formula's ``uncertainty`` field as :class:`Accuracy` rows

    :param entries: a list of tables, one table, or a percentage by itself
    :param kind: the formula's kind
    :param options: the formula's options, name -> its choices
    :param condition: reads a condition's text
    :param where: the formula file, for an error
    :raises AccuracyError: if it isn't valid
    """
    if entries is None or (isinstance(entries, (list, tuple)) and not entries):
        return ()
    if kind in ("law", "definition"):
        raise AccuracyError(f"{where}: a {kind} is exact, so it has no uncertainty of its own")
    if isinstance(entries, (str, numbers.Real)):
        entries = [{"within": entries}]
    elif isinstance(entries, dict):
        entries = [entries]
    found = []
    for i, entry in enumerate(entries, 1):
        place = f"{where}, uncertainty {i}"
        if not isinstance(entry, dict):
            raise AccuracyError(f"{place}: it's a table with one of {', '.join((*MEASURES, *NONE))}")
        extra = set(entry) - set(FIELDS)
        if extra:
            raise AccuracyError(f"{place}: it has {', '.join(sorted(extra))}; it takes {', '.join(FIELDS)}")
        measures = [name for name in (*MEASURES, *NONE) if name in entry]
        if len(measures) != 1:
            raise AccuracyError(f"{place}: it gives one of {', '.join((*MEASURES, *NONE))}, "
                                f"not {' and '.join(measures) or 'none'}")
        measure = measures[0]
        value, why, covers = None, "", entry.get("covers")
        if measure in NONE:
            why = entry[measure]
            if not isinstance(why, str) or not why.strip():
                raise AccuracyError(f"{place}: {measure} says why, in words")
        else:
            value = _percentage(entry[measure], measure, place)
        if covers is not None:
            if measure != "within":
                raise AccuracyError(f"{place}: covers goes with within, the percentage of the data inside it")
            covers = _percentage(covers, "covers", place, most=100)
        chosen, test = {}, None
        when = entry.get("when")
        if isinstance(when, dict):
            chosen = dict(when)
            when = chosen.pop("condition", None)
        if when is not None:
            if not isinstance(when, str):
                raise AccuracyError(f"{place}: when is a condition (a string) or a table of options")
            test = condition(when, place)
        for name, choice in chosen.items():
            if choice not in options.get(name, ()):
                raise AccuracyError(f"{place}: when has {name} = {choice!r}, which isn't one of its options")
        texts = {name: entry.get(name, "") for name in ("source", "where", "note")}
        if not all(isinstance(text, str) for text in texts.values()):
            raise AccuracyError(f"{place}: source, where and note are text")
        found.append(Accuracy(measure, value, covers, test, tuple(chosen.items()), why=why, **texts))
    return tuple(found)


# ------------------------------------------------------------- using them


def following() -> bool:
    """Whether correlations add their uncertainty now"""
    return _core.correlations() != "off" and _core.tracking()


def chosen(rows: tuple[Accuracy, ...], options: dict, magnitudes: dict) -> list[tuple[int, Any]]:
    """Which rows apply to some values: ``(number, where)`` pairs, `where`
    ``True`` or a mask over the elements of an array. The first that's
    stated for them applies; where a value needed to tell isn't known, the
    largest of those that could be."""
    found, left, possible = [], None, []
    for number, row in enumerate(rows):
        holds = row.holds(options, magnitudes)
        if holds is None:
            possible.append(number)
        elif holds is False:
            continue
        elif holds is True or np.ndim(holds) == 0 or np.all(holds):
            possible.append(number)
            break
        else:
            holds = np.asarray(holds, dtype=bool)
            here = holds if left is None else holds & left
            left = ~holds if left is None else left & ~holds
            if np.any(here):
                found.append((number, here))
            if not np.any(left):
                return found
    if possible:
        number = max(possible, key=lambda n: rows[n].percent or 0.0)
        found.append((number, True if left is None else left))
    return found


def cause(formula: Formula, number: int) -> Cause:
    """The cause row `number` of `formula` is: one for every value the
    formula gives, which are off the same way"""
    row = formula.uncertainty[number]
    stated = row.describe() + (f" ({_short(formula, row)})" if row.source else "")
    name, label = formula._accuracy_name
    return Cause(("correlation", name, number), kind="correlation", label=label, basis=stated)


def _short(formula, row):
    reference = formula._reference(row.source)
    return row.source if reference is None else reference.short


def applying(formula: Formula, options: dict, magnitudes: dict) -> Iterator[tuple[Cause, Any]]:
    """``(cause, fraction)`` for each row that applies to some values: the
    fraction of the output it is, a number or one for each element"""
    if not formula.uncertainty:
        note_unstated(formula, "none given")
    for number, where in chosen(formula.uncertainty, options, magnitudes):
        row = formula.uncertainty[number]
        if row.measure == "unstated":
            note_unstated(formula, row.why)
        if row.percent is None:
            continue
        record(formula, row)
        yield cause(formula, number), row.percent/100 if where is True else np.where(where, row.percent/100, 0.0)


# ----------------------------------------------------------------- notes

#: the correlations used since :func:`clear_notes` that add no uncertainty of their own, because none
#: was found: the formula's name -> the formula and why
_NOTES = {}


def record(formula: Formula, row: Accuracy) -> None:
    """Record who states the uncertainty a formula used, for
    ``kj.Sources()``"""
    if not row.source or _core.perturbing():
        return
    from ..references import _sources

    reference = formula._reference(row.source)
    if reference is not None:
        _sources.record(reference, formula.name, "uncertainty", kind=_sources.FORMULA)


def note_unstated(formula: Formula, why: str) -> None:
    """Record that a correlation was used whose uncertainty isn't known"""
    if formula.kind == "correlation" and not _core.perturbing():
        _NOTES.setdefault(formula.name, (formula, why))


def notes() -> dict:
    """The correlations used with no uncertainty of their own: name -> why"""
    return {name: why for name, (_, why) in _NOTES.items()}


def notes_markdown() -> dict:
    """:func:`notes` as Markdown, with the math in them set as LaTeX"""
    return {formula._text_markdown(name): formula._text_markdown(why) for name, (formula, why) in _NOTES.items()}


def clear_notes() -> None:
    """Forget them (:func:`kilojoule.setup` does)"""
    _NOTES.clear()


def footnote(formula: Formula, rows: tuple[Accuracy, ...], options: dict) -> str:
    """The footnote where a formula is shown, as Markdown: ``Uncertainty
    of Gnielinski: ±20 % (Gnielinski, 1975, abstract).``, or that none is
    known; ``""`` for one that adds none"""
    if formula.kind != "correlation" and not rows:
        return ""
    name = formula._text_markdown(formula.name)
    if not rows:
        return f"No uncertainty is given for {name}."
    possible = [rows[n] for n in range(len(rows)) if rows[n].holds(options, {}) is not False]
    stated = sorted((r for r in possible if r.percent is not None), key=lambda r: r.percent)
    if not stated:
        if any(r.measure == "unstated" for r in possible):
            return f"No published uncertainty was found for {name}."
        return ""
    sizes = [row.size for row in stated]
    size = sizes[0] if sizes[0] == sizes[-1] else f"{sizes[0]} to {sizes[-1]}, depending on its range"
    cited = list(dict.fromkeys(_cited(formula, row) for row in stated if row.source))
    source = f" ({'; '.join(cited)})" if cited else ""
    return f"Uncertainty of {name}: {_escaped(size + source)}."


def _cited(formula, row):
    """Who states a row, as cited inside brackets: ``Gnielinski, 1975,
    abstract``"""
    import re

    text = re.sub(r" \(([^()]*)\)$", r", \1", _short(formula, row))
    return f"{text}, {row.where}" if row.where else text


def _escaped(text):
    from . import _texts

    return _texts.escaped(text)
