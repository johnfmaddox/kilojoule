"""Browsing the formula library with widgets (roadmap D53)::

    kj.formulas.browse()
    kj.formulas.browse("Nusselt", flow="external")

A search box, a drop-down for each ``applies_to`` key that would narrow
the list (each value with the number of formulas it leaves), and values
for the symbols with ranges (``Re_D = 2e4``) narrow the library as
:func:`kilojoule.formulas.search` does. Pick a formula to see everything
about it and a call to paste. The search is written out as a line of
code too, so a notebook can keep it: widgets don't print in a PDF.

Needs ipywidgets (``pip install "kilojoule[widgets]"``). :class:`Browse`
does the searching and writes the code, with no widgets, so it's tested
on its own; :class:`FormulaBrowser` puts widgets on it.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, TYPE_CHECKING

from .._widgets import INSTALL, _escape, _string, copy_button  # noqa: F401 (copy_button: tests)

if TYPE_CHECKING:
    from ..units import Quantity
    from ._formula import Formula
    from ._search import FormulaList

logger = logging.getLogger(__name__)


def _value_code(value):
    """A given value as code: ``2e4``, ``Quantity(2, "cm")``"""
    if hasattr(value, "units") and hasattr(value, "magnitude"):
        units = f"{value.units:~C}"
        if units in ("", "dimensionless"):
            return f"{value.magnitude:g}"
        return f"Quantity({value.magnitude:g}, {_string(units)})"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_string(v) if isinstance(v, str) else _value_code(v) for v in value) + "]"
    if isinstance(value, str):
        return _string(value)
    return f"{value:g}" if isinstance(value, float) else repr(value)


class Browse:
    """The state of a formula browser, with no widgets: words, the
    ``applies_to`` values chosen and the symbol values given; what they
    find, what's left to narrow by, and the code that finds it again

    :ivar text: the words searched for
    :ivar applies_to: ``applies_to`` key -> the value chosen
    :ivar given: symbol -> its value (a number or a quantity)
    """

    def __init__(self, text: str = "", prefix: str = "kj.formulas", **conditions: Any) -> None:
        from . import search

        self._everything = search()
        self.prefix = prefix
        self.text = str(text)
        self.applies_to = {}
        self.given = {}
        vocabulary = self._everything.vocabulary()
        for key, value in conditions.items():
            if key in vocabulary:
                self.choose(key, value)
            else:
                self.give(key, value)

    # ------------------------------------------------------------ changing

    def choose(self, key: str, value: str | None) -> None:
        """Keep the formulas that apply to `value` of ``applies_to`` key
        `key`; ``None`` takes the choice away

        :raises ValueError: for a key or value no formula set has
        """
        if value is None:
            self.applies_to.pop(key, None)
            return
        vocabulary = self._everything.vocabulary()
        if key not in vocabulary:
            raise ValueError(f"no formula set has the applies_to key {key!r}; they have "
                             + ", ".join(sorted(vocabulary)))
        if value not in vocabulary[key]:
            raise ValueError(f"{key}={value!r}: its values are " + ", ".join(map(repr, vocabulary[key])))
        self.applies_to[key] = value

    def give(self, name: str, value: Quantity | float | None) -> None:
        """Keep the formulas whose range admits `value` of symbol `name`;
        ``None`` takes it away"""
        if value is None:
            self.given.pop(name, None)
            return
        if not any(name in f.symbols for f in self._everything):
            raise ValueError(f"no formula has a symbol {name!r}")
        units = self.units_of(name)
        has_units = hasattr(value, "units") and hasattr(value, "to")
        try:
            if has_units:
                value.to(units or "")
        except Exception:
            raise ValueError(f"{name} is in {units or 'no units (a number)'}, not {value.units:~P}") from None
        if units and not has_units and units not in ("dimensionless", ""):
            raise ValueError(f"{name} has units: give them ({units}, or units that convert)")
        self.given[name] = value

    def clear(self) -> None:
        """Back to every formula"""
        self.text = ""
        self.applies_to.clear()
        self.given.clear()

    # ------------------------------------------------------------ finding

    def _conditions(self, without=None):
        conditions = {k: v for k, v in self.applies_to.items() if k != without}
        conditions.update(self.given)
        return conditions

    @property
    def found(self) -> FormulaList:
        """The formulas found: a :class:`~kilojoule.formulas._search.FormulaList`"""
        return self._found()

    def _found(self, without=None):
        return self._everything.search(self.text).where(**self._conditions(without))

    def choices(self) -> dict[str, list[tuple]]:
        """``applies_to`` key -> ``[(value, count), …]`` for each key worth a
        drop-down: one chosen, or one whose values would narrow what's
        found. A key's counts are of what the other choices find, so a
        choice can be changed, not only added to."""
        out = {}
        found = self.found
        for key, values in self._everything.vocabulary().items():
            pool = self._found(without=key) if key in self.applies_to else found
            counter = Counter(v for f in pool for v in f.applies_to.get(key, ()))
            narrows = any(n < len(pool) for n in counter.values())  # some value leaves fewer
            if key in self.applies_to or narrows:
                out[key] = [(v, counter[v]) for v in values if counter[v] or self.applies_to.get(key) == v]
        return out

    def without(self, key: str) -> int:
        """How many formulas there'd be without the choice for `key`"""
        return len(self._found(without=key))

    def ranges(self) -> list[str]:
        """The symbols the formulas found state a range for, most used
        first, not counting those given: what a value can narrow by"""
        return [n for n in self.found.ranges() if n not in self.given]

    def ranges_of(self, formula: Formula) -> list[str]:
        """The symbols `formula` states a range for, not counting those
        given: the values that would say whether it applies"""
        from ._search import FormulaList

        return [n for n in FormulaList([formula]).ranges() if n not in self.given]

    def units_of(self, name: str) -> str:
        """The units the formulas found give symbol `name` (the first that
        has it), as text: what a value of it is in, if none is given"""
        for formula in [*self.found, *self._everything]:
            if name in formula.symbols:
                units = formula.symbols[name].units
                return "" if units is None else str(units)
        return ""

    def code(self) -> str:
        """The line that finds them again:
        ``kj.formulas.search("Nusselt", flow="external", Re_D=2e4)``"""
        args = [_string(self.text)] if self.text.strip() else []
        args += [f"{k}={_value_code(v)}" for k, v in self._conditions().items()]
        return f"{self.prefix}.search({', '.join(args)})"


class FormulaBrowser:
    """Widgets on a :class:`Browse`: shown, a notebook can search the
    formula library by words, ``applies_to`` choices and values

    :ivar state: the :class:`Browse` the widgets change
    """

    def __init__(self, text: str = "", prefix: str = "kj.formulas", rows: int = 10, **conditions: Any) -> None:
        import ipywidgets as w

        self.state = Browse(text, prefix=prefix, **conditions)
        self.prefix = prefix
        self._busy = False
        self._dropdowns = {}

        full = w.Layout(width="100%")
        self.words = w.Text(value=self.state.text, placeholder="words: Nusselt cylinder, view factor, fin…",
                            description="Search", continuous_update=True,
                            layout=w.Layout(flex="1 1 auto", width="auto"))
        self.facets = w.HBox(layout=w.Layout(flex_flow="row wrap"))
        self.symbol = w.Dropdown(description="Value of", options=[], layout=w.Layout(width="14em"),
                                 style={"description_width": "initial"})
        self.amount = w.Text(placeholder="2e4", layout=w.Layout(width="8em"))
        self.units = w.Text(placeholder="units", layout=w.Layout(width="8em"))
        self.add = w.Button(description="Add value", layout=w.Layout(width="auto"))
        self.values = w.HBox(layout=w.Layout(flex_flow="row wrap"))
        self.clear = w.Button(description="Clear", layout=w.Layout(width="6em", flex="0 0 auto"))
        self.message = w.HTML()
        self.count = w.HTML()
        self.results = w.Select(options=[], rows=rows, layout=full)
        self.detail = w.Output()
        self.table = w.Output()
        self.tabs = w.Tab(children=[self.detail, self.table])
        self.tabs.set_title(0, "Formula")
        self.tabs.set_title(1, "Table")
        grow = w.Layout(flex="1 1 auto", width="auto")
        self.search_code = w.Textarea(description="Find them", rows=1, layout=grow,
                                      style={"description_width": "6em"})
        self.call_code = w.Textarea(description="Use it", rows=6, layout=grow,
                                    style={"description_width": "6em"})
        self.copy_search = w.HTML()
        self.copy_call = w.HTML()
        self.its_values = w.HBox(layout=w.Layout(flex_flow="row wrap", align_items="center"))
        self.widget = w.VBox([
            w.HBox([self.words, self.clear], layout=full),
            self.facets,
            w.HBox([self.symbol, self.amount, self.units, self.add]),
            self.values,
            self.message,
            self.count,
            self.results,
            self.its_values,
            w.HBox([self.search_code, self.copy_search], layout=full),
            w.HBox([self.call_code, self.copy_call], layout=full),
            self.tabs,
        ])

        self.words.observe(self._on_words, names="value")
        self.symbol.observe(self._on_symbol, names="value")
        self.add.on_click(self._on_add)
        self.clear.on_click(self._on_clear)
        self.results.observe(self._on_select, names="value")
        self.tabs.observe(self._on_tab, names="selected_index")
        self.refresh()

    # ------------------------------------------------------------ results

    @property
    def found(self) -> FormulaList:
        """The formulas found"""
        return self.state.found

    @property
    def selected(self) -> Formula | None:
        """The formula picked, or ``None``"""
        if not self.results.value:
            return None
        from . import get

        return get(self.results.value)

    @property
    def code(self) -> str:
        """The line that finds the formulas again"""
        return self.state.code()

    # ------------------------------------------------------------ drawing

    def refresh(self) -> None:
        """Redraw everything from the state"""
        import ipywidgets as w

        self._busy = True
        try:
            found = self.state.found
            # the drop-downs, made once a key is worth one, in the sets' order
            shown = []
            for key, pairs in self.state.choices().items():
                dropdown = self._dropdowns.get(key)
                if dropdown is None:
                    dropdown = w.Dropdown(description=key, layout=w.Layout(width="auto"),
                                          style={"description_width": "initial"})
                    dropdown.observe(lambda change, key=key: self._on_choice(key, change), names="value")
                    self._dropdowns[key] = dropdown
                # "" is "any": a drop-down whose value is None shows nothing
                options = [(f"any ({len(found) if key not in self.state.applies_to else self.state.without(key)})", "")]
                options += [(f"{v} ({n})", v) for v, n in pairs]
                dropdown.options = options
                dropdown.value = self.state.applies_to.get(key, "")
                shown.append(dropdown)
            self.facets.children = shown
            ranges = self.state.ranges()
            keep = self.symbol.value if self.symbol.value in ranges else (ranges[0] if ranges else None)
            self.symbol.options = ranges
            self.symbol.value = keep
            self.units.value = self.state.units_of(keep) if keep else ""
            self.values.children = [self._given_button(name, value) for name, value in self.state.given.items()]
            self.count.value = f"<b>{len(found)} formula{'s' if len(found) != 1 else ''}</b>"
            picked = self.results.value
            self.results.options = [(f"{f.name}  ·  {f.qualified_id}", f.qualified_id) for f in found]
            ids = found.ids
            self.results.value = picked if picked in ids else (ids[0] if ids else None)
            self.search_code.value = self.state.code()
            self.copy_search.value = copy_button(self.search_code.value)
        finally:
            self._busy = False
        self._show_selected()
        if self.tabs.selected_index == 1:
            self._show_table()

    def _given_button(self, name, value):
        import ipywidgets as w

        button = w.Button(description=f"{name} = {_value_code(value)}  ✕", layout=w.Layout(width="auto"),
                          tooltip="take this value away")
        button.on_click(lambda _, name=name: self._remove(name))
        return button

    def _show_selected(self):
        from IPython.display import Markdown, display

        formula = self.selected
        self.detail.clear_output()
        self._show_its_values(formula)
        if formula is None:
            self.call_code.value = ""
            self.copy_call.value = ""
            return
        self.call_code.value = formula.template(prefix=self.prefix)
        self.copy_call.value = copy_button(self.call_code.value)
        with self.detail:
            display(Markdown(formula.markdown()))

    def _show_its_values(self, formula):
        """A button for each symbol the formula picked states a range for:
        a click puts it in the value box, ready for a number"""
        import ipywidgets as w

        names = self.state.ranges_of(formula) if formula is not None else []
        if not names:
            self.its_values.children = []
            return
        buttons = []
        for name in names:
            units = self.state.units_of(name)
            button = w.Button(description=name, layout=w.Layout(width="auto"),
                              tooltip=f"give a value of {name}" + (f" ({units})" if units else ""))
            button.on_click(lambda _, name=name: self.pick_symbol(name))
            buttons.append(button)
        self.its_values.children = [w.HTML("Narrow by its value of&nbsp;"), *buttons]

    def pick_symbol(self, name: str) -> None:
        """Put symbol `name` in the value box, with its units"""
        if name not in self.symbol.options:
            self._busy = True
            try:
                self.symbol.options = [*self.symbol.options, name]
            finally:
                self._busy = False
        self.symbol.value = name
        self.units.value = self.state.units_of(name)
        self.message.value = f"Type a value of {_escape(name)}, then Add value."

    def _show_table(self):
        from IPython.display import Markdown, display

        self.table.clear_output()
        with self.table:
            display(Markdown(self.state.found.markdown()))

    # ------------------------------------------------------------ events

    def _on_words(self, change):
        if self._busy:
            return
        self.state.text = change["new"]
        self.refresh()

    def _on_choice(self, key, change):
        if self._busy:
            return
        self.state.choose(key, change["new"] or None)
        self.refresh()

    def _on_symbol(self, change):
        if not self._busy and change["new"]:
            self.units.value = self.state.units_of(change["new"])

    def _on_add(self, _=None):
        from ..units import Quantity

        name, text, units = self.symbol.value, self.amount.value.strip(), self.units.value.strip()
        self.message.value = ""
        if not name or not text:
            self.message.value = "Pick a symbol and type its value."
            return
        try:
            number = float(text)
            value = Quantity(number, units) if units else number
            self.state.give(name, value)
            self.state.found  # a value in the wrong units raises here
        except Exception as error:  # a typo in a value or its units: say so, keep going
            self.state.give(name, None)
            self.message.value = f"<span style='color:#b03a2e'>{_escape(error)}</span>"
            return
        self.amount.value = ""
        self.refresh()

    def _remove(self, name):
        self.state.give(name, None)
        self.refresh()

    def _on_clear(self, _=None):
        self.state.clear()
        self._busy = True
        self.words.value = ""
        self._busy = False
        self.message.value = ""
        self.refresh()

    def _on_select(self, change):
        if not self._busy:
            self._show_selected()

    def _on_tab(self, change):
        if change["new"] == 1:
            self._show_table()

    # ------------------------------------------------------------ showing

    def _repr_mimebundle_(self, include=None, exclude=None):
        # the widgets, and for what can't show them (a PDF, a plain
        # terminal) the search as a line of code
        bundle = dict(self.widget._repr_mimebundle_(include=include, exclude=exclude) or {})
        bundle["text/plain"] = repr(self)
        bundle["text/markdown"] = self._markdown()
        return bundle

    def _markdown(self):
        found = len(self.found)
        return (f"Formula browser (its widgets show in a live notebook): {found} "
                f"formula{'s' if found != 1 else ''}, found by `{self.code}`")

    def __repr__(self):
        found = len(self.found)
        return f"<FormulaBrowser: {found} formula{'s' if found != 1 else ''}; {self.code}>"


def browse(text: str = "", prefix: str = "kj.formulas", **conditions: Any) -> FormulaBrowser | FormulaList:
    """A formula browser to show in a notebook (:class:`FormulaBrowser`);
    without ipywidgets, a warning saying how to install it and the
    search's table instead"""
    try:
        import ipywidgets  # noqa: F401
    except ImportError:
        import warnings

        from . import search

        warnings.warn(f"browsing formulas needs ipywidgets: {INSTALL}. Here is the search instead.",
                      stacklevel=2)
        return search(text, **conditions)
    return FormulaBrowser(text, prefix=prefix, **conditions)
