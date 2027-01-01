"""Finding formulas::

    formulas.search("Nusselt")
    formulas.search("Nusselt").where(flow="external", geometry="circular cylinder")
    formulas.search("Nusselt").where(Re_D=2e4, Pr=0.7)

:func:`kilojoule.formulas.search` matches words against each formula's
name, aliases, ID, output, description, ``applies_to`` values and
assumptions, and gives a :class:`FormulaList`. ``.where(key=value)`` keeps
the formulas that apply to that value of an ``applies_to`` key; ``.where(symbol=value)`` keeps those whose range admits
the value, and says which case applies. Under its table a list says which
``applies_to`` keys and ranges are left to narrow it by.
"""

from __future__ import annotations

import difflib
import unicodedata
from collections import Counter

from . import _texts
from ._formula import _format_value, _render_latex
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from ._formula import Formula
    from ._figures import Figures


def _loose(text):
    """`text` compared loosely: case, accents and the kind of dash ignored"""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    for dash in "–—‐":
        text = text.replace(dash, "-")
    return text


def _haystack(formula):
    """What a search looks in, for `formula`: ``(name part, the rest)``"""
    name = " ".join([formula.id, formula.qualified_id, formula.name, *formula.aliases])
    output = formula.symbols[formula.output].label if formula.output else ""
    applies = [v for values in formula.applies_to.values() for v in values]
    rest = " ".join([output, formula.description, *applies, *formula.assumptions])
    return _loose(name), _loose(rest)


def _as_tuple(value):
    return tuple(value) if isinstance(value, (list, tuple, set, frozenset)) else (value,)


class FormulaList:
    """The formulas a search found::

        found = kj.formulas.search("cylinder cross flow")
        found[0]            # the first
        found.hilpert       # one, by its ID
        found.where(Re_D=2e4)

    It's a list: it has a length, and a loop goes through its formulas.
    :meth:`where` and :meth:`search` narrow it. Shown, it's a table of
    the formulas with what they apply to, their ranges and their sources,
    and what's left to narrow by under it.

    :ivar query: the words that were searched for
    :ivar applies_to: what :meth:`where` asked the formulas to apply to
    :ivar given: the values :meth:`where` asked their ranges to admit, by
        symbol
    :ivar left_out: each formula :meth:`where` dropped because of its
        range or its units, with why
    :param formulas: the formulas to hold
    """

    def __init__(self, formulas: Iterable[Formula], query: str = "", applies_to: dict | None = None,
                 given: dict | None = None, left_out: list | None = None) -> None:
        self._formulas = list(formulas)
        self.query = query
        self.applies_to = dict(applies_to or {})
        self.given = dict(given or {})
        self.left_out = list(left_out or [])
        self._status = {}  # qualified ID -> what applies for `given`
        if self.given:
            self._formulas, dropped = self._judge(self._formulas)
            self.left_out += dropped

    def _derived(self, formulas, **changes):
        fields = dict(query=self.query, applies_to=self.applies_to, given=self.given, left_out=self.left_out)
        fields.update(changes)
        return FormulaList(formulas, **fields)

    # ------------------------------------------------------------- the list

    def __iter__(self):
        return iter(self._formulas)

    def __len__(self):
        return len(self._formulas)

    def __bool__(self):
        return bool(self._formulas)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._derived(self._formulas[index])
        if isinstance(index, str):
            return self._by_id(index)
        return self._formulas[index]

    def __contains__(self, item):
        if isinstance(item, str):
            return any(item in (f.id, f.qualified_id) for f in self)
        return item in self._formulas

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._by_id(name)
        except KeyError as error:
            raise AttributeError(error.args[0]) from None

    def __dir__(self):
        return [*super().__dir__(), *(f.id for f in self)]

    def _by_id(self, name):
        found = [f for f in self if name in (f.id, f.qualified_id)]
        if len(found) == 1:
            return found[0]
        if found:
            raise KeyError(f"{name!r} is in more than one set: "
                           + ", ".join(f.qualified_id for f in found))
        hint = difflib.get_close_matches(name, [f.id for f in self], n=1)
        raise KeyError(f"these formulas don't include {name!r}"
                       + (f"; did you mean {hint[0]!r}?" if hint else ""))

    @property
    def ids(self) -> list[str]:
        """Each formula's full ID, such as ``"heat_transfer.hilpert"``"""
        return [f.qualified_id for f in self]

    # ------------------------------------------------------------ narrowing

    def search(self, text: str = "") -> FormulaList:
        """The formulas of the list that match some words::

            found = kj.formulas.search("cylinder cross flow")
            found.search("Nusselt")        # those of them that give a Nusselt number
            found.search("drag").ids       # ['fluids.cylinder_drag_coefficient']

        A formula matches when its name, ID, output, description, what it
        applies to or its assumptions have every word, in any order;
        capitals and accents don't matter.

        :param text: the words to look for
        :returns: the formulas that match, those with the words in their
            name first
        """
        words = [_loose(w) for w in str(text).split()]
        if not words:
            return self
        scored = []
        for formula in self:
            name, rest = _haystack(formula)
            if all(w in name or w in rest for w in words):
                scored.append((-sum(w in name for w in words), formula))
        scored.sort(key=lambda item: item[0])  # stable: the library's order otherwise
        query = " ".join(filter(None, [self.query, str(text).strip()]))
        return self._derived([f for _, f in scored], query=query)

    def where(self, **conditions: Any) -> FormulaList:
        """The formulas of the list that fit some conditions::

            found.where(flow="external", geometry="cylinder")
            found.where(Re_D=2e4, D=Quantity(2, "cm"))

        - **What a formula applies to:** ``flow="external"`` keeps the
          formulas that apply to it, and a list of values keeps those that
          apply to any of them.
        - **A symbol's value:** ``Re_D=2e4`` keeps the formulas whose range
          admits the value, and shows which case of each applies. A formula
          whose range doesn't mention the symbol stays, marked "range not
          stated". One that doesn't use the symbol is dropped, and one where
          the symbol has other units is left out, with a note.

        :param **conditions: the conditions, by name
        :returns: the formulas that fit
        :raises ValueError: for something no formula set applies to; the
            message has what was probably meant
        """
        vocabulary = self.vocabulary()
        symbols = {n for f in self for n in f.symbols}
        applies, given = dict(self.applies_to), dict(self.given)
        kept = list(self._formulas)
        for key, value in conditions.items():
            if key in vocabulary:
                values = _as_tuple(value)
                for v in values:
                    if v not in vocabulary[key]:
                        hint = difflib.get_close_matches(str(v), [str(c) for c in vocabulary[key]], n=1)
                        raise ValueError(
                            f"{key}={v!r}: the values of {key} are {', '.join(map(repr, vocabulary[key]))}"
                            + (f"; did you mean {hint[0]!r}?" if hint else ""))
                applies[key] = values
                kept = [f for f in kept if set(f.applies_to.get(key, ())) & set(values)]
            elif key in symbols:
                given[key] = value
                kept = [f for f in kept if key in f.symbols]
            else:
                choices = sorted(vocabulary) + sorted(symbols)
                hint = difflib.get_close_matches(key, choices, n=1)
                raise ValueError(
                    f"{key!r} is neither an applies_to key nor a symbol of these formulas; applies_to keys: "
                    f"{', '.join(sorted(vocabulary)) or 'none'}"
                    + (f". Did you mean {hint[0]!r}?" if hint else ""))
        return self._derived(kept, applies_to=applies, given=given)

    def _judge(self, formulas):
        """``(kept, left out)`` for `self.given`, and each kept formula's
        status: the case that applies, ranges not stated or not checked"""
        kept, dropped = [], []
        for formula in formulas:
            values, why = {}, None
            for name, value in self.given.items():
                if name not in formula.symbols:
                    continue
                try:
                    values[name] = formula._convert(name, value)
                except TypeError as error:
                    why = str(error).removeprefix(f"{formula.name}: ")
                    break
            if why is None:
                magnitudes = formula._magnitudes(formula.with_defaults(values))
                failed = [c for c in formula.range if c.holds(magnitudes) is False]
                if failed:
                    why = "outside its range: " + "; ".join(f"${c.latex(formula._latex_names())}$" for c in failed)
            status = []
            if why is None and formula.cases:
                # the cases the values allow; an option isn't given here
                magnitudes = formula._magnitudes(formula.with_defaults(values))
                possible = [c for c in formula.cases
                            if c.condition is None or c.condition.holds(magnitudes) is not False]
                if not possible:
                    why = "no case applies: " + "; ".join(
                        f"${c.condition.latex(formula._latex_names())}$" for c in formula.cases if c.condition)
                elif len(possible) == 1 and possible[0].condition is not None:
                    status.append(formula._case_latex(possible[0]))
            if why is not None:
                dropped.append((formula, why))
                continue
            for name in values:
                about = [c for c in formula.range if name in c.names]
                if not about:
                    status.append(f"range of {_latex(formula, name)} not stated")
                else:
                    unchecked = [c for c in about
                                 if c.holds(formula._magnitudes(formula.with_defaults(values))) is None]
                    if unchecked:
                        status.append("not checked: " + "; ".join(
                            f"${c.latex(formula._latex_names())}$" for c in unchecked))
            self._status[formula.qualified_id] = status
            kept.append(formula)
        return kept, dropped

    # ----------------------------------------------------------- summaries

    def vocabulary(self) -> dict[str, tuple[str, ...]]:
        """``applies_to`` key -> the values it can take: those the formulas' sets
        declare, then any others the formulas use"""
        from ._sets import library

        sets = library.sets()
        vocabulary = {}
        for formula in self:
            declared = sets[formula.set].applies_to if formula.set in sets else {}
            for key, values in declared.items():
                vocabulary.setdefault(key, list(values))
        for formula in self:
            for key, values in formula.applies_to.items():
                known = vocabulary.setdefault(key, [])
                known += [v for v in values if v not in known]
        return {k: tuple(v) for k, v in vocabulary.items()}

    def applies_to_counts(self) -> dict[str, Counter]:
        """``applies_to`` key -> Counter of the values these formulas have,
        for the keys that would narrow the list (more than one value, or not on
        every formula), in the sets' order"""
        counts = {}
        for key, values in self.vocabulary().items():
            counter = Counter(v for f in self for v in f.applies_to.get(key, ()) if v in values)
            have = sum(1 for f in self if f.applies_to.get(key))
            if counter and (len(counter) > 1 or have < len(self)):
                counts[key] = Counter({v: counter[v] for v in values if counter[v]})
        return counts

    @property
    def figures(self) -> Figures:
        """The figures of these formulas, each once, headed by the formulas
        that have it: a cell's last line, they're shown"""
        from ._figures import Figures

        order, users = [], {}
        for formula in self:
            for figure in formula.figures:
                if figure.path not in users:
                    order.append(figure)
                    users[figure.path] = []
                users[figure.path].append(formula)
        labels = ["**" + "; ".join(f._text_markdown(f.name) for f in users[figure.path]) + "**"
                  for figure in order]
        return Figures(order, labels)

    def ranges(self) -> list[str]:
        """The symbols these formulas state a range for: what
        ``where(symbol=value)`` can narrow by::

            found = kj.formulas.search("Nusselt", flow="external", geometry="circular cylinder")
            found.ranges()              # ['Pr', 'Re_D']
            found.where(Re_D=500000)    # so this narrows it: Hilpert's range ends at 4 × 10⁵, and it's left out

        :returns: the symbols' names, the most used first
        """
        counter = Counter()
        for formula in self:
            known = formula._magnitudes(formula.defaults)
            names = {n for c in formula.range for n in c.names if any(c.bounds(n, known))}
            names |= {n for case in formula.cases if case.condition for n in case.condition.names}
            # a symbol with a default is set, not narrowed by
            counter.update(names - set(self.given) - formula.defaults.keys())
        return [n for n, _ in counter.most_common()]

    def _heading(self):
        what = f"{len(self)} formula{'s' if len(self) != 1 else ''}"
        if self.query:
            what += f' for "{self.query}"'
        asked = [f"{k} = {' or '.join(map(str, v))}" for k, v in self.applies_to.items()]
        asked += [f"{k} = {_format_value(v)}" for k, v in self.given.items()]
        if asked:
            what += ", where " + ", ".join(asked)
        return what

    def markdown(self, thumbnails: bool = False) -> str:
        """The list as a Markdown table, with what's left to narrow by under
        it::

            found = kj.formulas.search("Nusselt", flow="external", geometry="circular cylinder")
            print(found.markdown())
            # a heading in bold, then the table, which starts:
            # | Formula | Gives | Applies to | Range | Source |
            # |---|---|---|---|---|

        :param thumbnails: ``True`` gives the table a column with a small
            copy of each formula's figures, as a notebook shows it
        :returns: the Markdown
        """
        lines = [f"**{_texts.escaped(self._heading())}**", ""]
        thumbnails = thumbnails and any(f.figures for f in self)
        if self:
            header = ["Formula", "Gives", "Applies to", "Range", "Source"]
            if thumbnails:
                header.insert(1, "Figure")
            if self.given:
                header.append("Here")
            lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            for f in self:
                latex = f._latex_names()
                row = [
                    (f"[**{_name(f)}**]({f.docs_url})" if f.docs_url else f"**{_name(f)}**")
                    + f" `{f.qualified_id}`",
                    f"${_render_latex(f.output, latex)}$" if f.output else "—",
                    _cell(", ".join(v for values in f.applies_to.values() for v in values)) or "—",
                    "; ".join(f"${c.latex(latex)}$" for c in f.range) or "not stated",
                    _cell(f.source) or "—",
                ]
                if thumbnails:
                    row.insert(1, "<br>".join(figure.thumbnail() for figure in f.figures))
                if self.given:
                    row.append(_cell("; ".join(self._status.get(f.qualified_id, []))) or "in range")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")
        hints = self._hints()
        if hints:
            lines += ["Narrow with `.where(…)`:", ""] + [f"- {_texts.escaped(h)}" for h in hints] + [""]
        drawn = len({figure.path for f in self for figure in f.figures})
        if drawn:
            which = "the figure" if drawn == 1 else f"the {drawn} figures"
            lines += [f"`.figures` shows {which} of {'this formula' if len(self) == 1 else 'these formulas'}.", ""]
        if self.left_out:
            lines += ["Left out:", ""]
            lines += [f"- {f._text_markdown(f.name)} (`{f.qualified_id}`): {_cell(why)}" for f, why in self.left_out]
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _hints(self, code=lambda text: f"`{text}`"):
        hints = []
        if len(self) < 2:
            return hints
        for key, counter in self.applies_to_counts().items():
            hints.append(f"{key}: " + ", ".join(f"{v} ({n})" for v, n in counter.items()))
        ranges = self.ranges()
        if ranges:
            hints.append(f"ranges: {', '.join(map(code, ranges))}, e.g. {code(f'.where({ranges[0]}=…)')}")
        return hints

    def _repr_markdown_(self):
        from .._params import params

        return self.markdown(thumbnails=params["formulas.thumbnails"])

    def __str__(self):
        return self.markdown()

    def __repr__(self):
        lines = [self._heading() + (":" if self else "")]
        width = max((len(f.qualified_id) for f in self), default=0)
        for f in self:
            applies = ", ".join(v for values in f.applies_to.values() for v in values)
            lines.append(f"  {f.qualified_id:<{width}}  {f.name}" + (f" ({applies})" if applies else ""))
        hints = self._hints(code=str)
        if hints:
            lines.append("Narrow with .where(…):")
            lines += [f"  {h}" for h in hints]
        if self.left_out:
            lines.append("Left out:")
            lines += [f"  {f.qualified_id}: {why.replace('$', '')}" for f, why in self.left_out]
        return "\n".join(lines)


def _latex(formula, name):
    return f"${_render_latex(name, formula._latex_names())}$"


def _cell(text):
    """`text` for a Markdown table cell"""
    return _texts.escaped(str(text)).replace("|", "\\|")


def _name(formula):
    """A formula's name for a Markdown table cell"""
    return formula._text_markdown(formula.name).replace("|", "\\|")


def search(formulas: list[Formula], text: str = "", **conditions: Any) -> FormulaList:
    """:class:`FormulaList` of `formulas` matching `text`, narrowed by
    `conditions` (see :meth:`FormulaList.where`)"""
    found = FormulaList(formulas).search(text)
    return found.where(**conditions) if conditions else found
