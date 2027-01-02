"""
    params
    ~~~~~~
    One place for kiloJoule's settings: :data:`params`, exported as
    ``kilojoule.params``.

    Keys are dotted, grouped by section::

        from kilojoule import params

        params["display.significant_figures"]          # 'auto'
        params["display.significant_figures"] = 4      # for this session
        with params.context(display={"significant_figures": 3}):
            ...                                        # for one block
        params.reset()                                 # back to the defaults

    Every key and value is checked: a misspelled key or a value that
    can't be used raises :class:`ParameterError`, with the choices.

    The settings live where kiloJoule's code has always read them
    (``kilojoule.organization.table_sig_figs``, ...); this store checks
    what is written to them, resets them, and reads them from files.

    **Files.** Settings files are TOML. The user's own file,
    ``kilojoule.toml`` in :func:`config_dir`, applies its display
    sections (``[display]``, ``[styles]``, ``[names]``, ``[abbreviations]``,
    ``[matplotlib]``) to every
    notebook automatically, since they never change a value. Settings
    that change values or their units (``[properties]``, ``[units]``,
    ``[solver]``)
    apply only through a profile the notebook names,
    ``setup(..., profile="me321")``, defined under ``[profiles.me321]``
    in the user's file, in a ``kilojoule.toml`` in the notebook's
    folder or a folder above it, or in a file the notebook names.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import importlib
import os
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

__all__ = ["params", "Parameters", "ParameterError", "config_dir", "user_config_file"]

CONFIG_FILE = "kilojoule.toml"

# sections of the user's file that apply to every notebook by themselves
AUTO_SECTIONS = ("display", "styles", "names", "nomenclature", "abbreviations", "matplotlib",
                 "formulas")
# sections that change values or their units: only in a profile
PROFILE_ONLY_SECTIONS = ("properties", "units", "solver", "optimize", "uncertainty", "devices")
# sections that hold definitions, applied only when a notebook names one
DEFINITION_SECTIONS = ("profiles", "conventions")
# sections read by kiloJoule's tools, not by notebooks: [problems] lists
# problem banks (kilojoule.problems); [grading] has close, how far off
# a value may be and be listed as close when scoring (kilojoule.rubric);
# [homework] has format, what the course takes (kilojoule.homework)
TOOL_SECTIONS = ("problems", "grading", "homework", "walkthrough")


class ParameterError(ValueError):
    """A setting that doesn't exist, a value it can't take, or a
    settings file kiloJoule can't use::

        try:
            kj.setup("thermo", units="metric")
        except kj.ParameterError as error:
            print(error)
            # 'metric' isn't a unit system. The choices are 'SI', 'kSI', 'USCS'.

    The message says what's wrong, with the choices where there are some.
    """


class DefinitionNotFound(ParameterError):
    """No settings file defines the profile or convention asked for"""


class UnknownParameterError(ParameterError, KeyError):
    """A key :data:`params` doesn't have"""

    def __str__(self):
        # KeyError's str() is the repr of its argument; show the message
        return str(self.args[0]) if self.args else ""


# ----------------------------------------------------------------- checks


def _takes(**schema):
    """What a check lets through, as a JSON Schema fragment, for an editor
    to offer (:mod:`kilojoule.settings`); the check itself has the say"""
    def mark(check):
        check.schema = schema
        return check

    return mark


def _int_between(low, high):
    @_takes(type="integer", minimum=low, maximum=high)
    def check(value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ParameterError(f"must be a whole number from {low} to {high}, not {value!r}")
        if not low <= value <= high:
            raise ParameterError(f"must be from {low} to {high}, not {value}")
        return value
    return check


@_takes(type="number", minimum=0, exclusiveMaximum=1)
def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
        raise ParameterError(f"must be a number from 0 up to (not including) 1, not {value!r}")
    return float(value)


@_takes(type="number", minimum=0.5, exclusiveMaximum=1)
def _level(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.5 <= value < 1:
        raise ParameterError(f"must be a number from 0.5 up to (not including) 1, not {value!r}")
    return float(value)


@_takes(type="number", exclusiveMinimum=0)
def _seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise ParameterError(f"must be a number of seconds greater than 0, not {value!r}")
    return float(value)


def _whole(least):
    """A check for a whole number, at least `least`"""
    @_takes(type="integer", minimum=least)
    def check(value):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ParameterError(f"must be a whole number, at least {least}, not {value!r}")
        return value

    return check


@_takes(type="boolean")
def _boolean(value):
    if not isinstance(value, bool):
        raise ParameterError(f"must be True or False, not {value!r}")
    return value


#: ``solver.method``'s values: symbolic first, then numeric (the
#: default); symbolic only; numeric only
SOLVER_METHODS = ("auto", "symbolic", "numeric")
#: where a line's solved form is drawn (``solver.solved_lines``)
SOLVED_LINES = ("in report", "in place")

def solver_warning(message: str) -> None:
    """Warn at the user's line (the optimizer isn't here yet)"""
    import warnings

    warnings.warn(message, skip_file_prefixes=(os.path.dirname(__file__),))


@_takes(type="string")
def _text(value):
    if not isinstance(value, str):
        raise ParameterError(f"must be text, not {value!r}")
    return value


@_takes(type="string", pattern=r"^[A-Za-z0-9 .,-]*$")
def _label(value):
    """A word or two for a subscript: what LaTeX sets as it's written"""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9 .,-]*", value):
        raise ParameterError(f"must be letters, digits, spaces and . , - only, not {value!r}")
    return value.strip()


@_takes(type=["string", "array"], items={"type": "string"})
def _textbooks(value):
    """Books by their subset of the formula set ``textbooks``:
    ``"bergman7"``, ``"textbooks.bergman7"`` or a list of them"""
    names = [value] if isinstance(value, str) else value
    try:
        names = list(names)
    except TypeError:
        raise ParameterError(f"must be a textbook's name, e.g. 'bergman7', or a list of them, "
                             f"not {value!r}") from None
    found = []
    for name in names:
        book = name.removeprefix("textbooks.") if isinstance(name, str) else None
        if not book or not book.isidentifier():
            raise ParameterError(f"a textbook is named by its subset of the formula set textbooks, "
                                 f"e.g. 'bergman7', not {name!r}")
        found.append(book)
    return tuple(dict.fromkeys(found))


@_takes(type="array", items={"type": "string"})
def _words(value):
    if isinstance(value, str):
        raise ParameterError(
            f"must be a set or list of words, not the text {value!r} "
            f"(write [{value!r}] for one word)")
    try:
        words = set(value)
    except TypeError:
        raise ParameterError(f"must be a set or list of words, not {value!r}") from None
    if not all(isinstance(word, str) and word for word in words):
        raise ParameterError(f"must hold only words (non-empty text), not {sorted(map(repr, words))}")
    return frozenset(words)


@_takes(type="string", examples=["SNr", "SNru", "SNuru", "SNruU", "snr", "sr"])
def _show_letters(value):
    """Show letters, written in stage order"""
    from kilojoule._markers import canonical_show

    try:
        return canonical_show(value)
    except ValueError as error:
        raise ParameterError(str(error).partition(": ")[2]) from None


@_takes(type=["string", "array"], items={"enum": ["terms", "result", "details"]},
        examples=["hide", "result", "result,details", "terms,result,details"])
def _uncertainty_places(value):
    """Where uncertainties are shown: words separated by commas, or a list
    of them"""
    from kilojoule._markers import parse_uncertainty, uncertainty_text

    try:
        places, form, level = parse_uncertainty(value if isinstance(value, str) else ",".join(value))
    except (TypeError, ValueError):
        places = form = level = None
    if form or level:
        raise ParameterError(f"is where uncertainties are shown, not {value!r}: how they're written is "
                             "display.uncertainty_form, and whether they're calculated uncertainty.track")
    if places is None:
        raise ParameterError(f"must be 'hide', or any of 'terms', 'result' and 'details' separated by commas, "
                             f"not {value!r}")
    return uncertainty_text(places)


@_takes(type="string", examples=["s", "n", "r", "sn", "sr", "snr"])
def _rubric_letters(value):
    if value is None:
        return None
    from kilojoule._markers import normalize_display

    try:
        return normalize_display(value)
    except ValueError as error:
        raise ParameterError(str(error)) from None


@_takes(type="string", examples=["s", "n", "sn"])
def _equation_letters(value):
    letters = _rubric_letters(value)
    if letters is None or "r" in letters:
        raise ParameterError(
            f"{value!r}: a #= equation is shown with the letters s (symbolic) and n "
            "(known values substituted), e.g. 'sn'; it has no result (r)"
        )
    return letters


@_takes(type="object", additionalProperties={"type": "string"})
def _regex_rules(value):
    import re

    if not isinstance(value, dict):
        raise ParameterError(f"must be a dict of regular expression: replacement, not {value!r}")
    for pattern, replacement in value.items():
        if not isinstance(pattern, str) or not isinstance(replacement, str):
            raise ParameterError(f"each rule must be text: text, not {pattern!r}: {replacement!r}")
        try:
            re.compile(pattern)
        except re.error as error:
            raise ParameterError(f"the pattern {pattern!r} isn't a regular expression: {error}") from None
    return dict(value)


#: ``solver.variables``'s default: the names that are independent
#: variables where a cell uses them as one, and their units, when the cell
#: gives no point with units
DEFAULT_VARIABLE_UNITS = {"t": "s", "x": "m", "y": "m", "z": "m", "r": "m"}


@_takes(type="object", additionalProperties={"type": "string"})
def _variable_units(value):
    """``{name: units}``, each units text pint reads (``""`` for none)"""
    from kilojoule.units import ureg as registry

    if not isinstance(value, dict):
        raise ParameterError(f"must be a dict of variable name: units, e.g. {{'t': 'min'}}, not {value!r}")
    checked = {}
    for name, units in value.items():
        if not (isinstance(name, str) and name.isidentifier()):
            raise ParameterError(f"a variable's name must be a Python name, such as 't', not {name!r}")
        if units is None:
            continue
        if not isinstance(units, str):
            raise ParameterError(f"solver.variables.{name} must be units text, such as 'min', not {units!r}")
        try:
            registry.Unit(units)
        except Exception:
            raise ParameterError(f"solver.variables.{name}: pint doesn't know the units {units!r}") from None
        checked[name] = units
    return checked


@_takes(type="object", additionalProperties={"type": "string"})
def _shortcuts(value):
    from kilojoule import aliases

    if not isinstance(value, dict):
        raise ParameterError(f"must be a dict of shortcut: full property name, not {value!r}")
    try:
        checked = aliases._checked(value)
    except ValueError as error:
        raise ParameterError(str(error)) from None
    return {shortcut: name for shortcut, name in checked.items() if name is not None}


#: ``display.uncertainty_form``'s values
UNCERTAINTY_FORMS = ("absolute", "relative")


@_takes(type=["string", "integer"], enum=["auto", *range(1, 16)])
def _figures(value):
    if value == "auto":
        return value
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 15:
        raise ParameterError(f"must be 'auto' or a whole number from 1 to 15, not {value!r}")
    return value


def _figures_store():
    """``display.significant_figures``: a number, kept where the code that
    formats numbers reads it, and whether a value's own uncertainty says
    how many instead"""
    def read():
        from kilojoule import display

        return "auto" if display.auto_figures else display.significant_figures

    def write(value):
        from kilojoule import display

        display.auto_figures = value == "auto"
        display.significant_figures = display.EXACT_FIGURES if value == "auto" else value

    return read, write


def _no_color_store():
    """``display.no_color``: kept where the styles read it; plots and the
    figure style change with it"""
    def read():
        from kilojoule import styles

        return styles.no_color

    def write(value):
        from kilojoule import styles

        styles.no_color = value
        recolor = getattr(sys.modules.get("kilojoule.figures"), "_recolor", None)
        if recolor is not None:
            recolor(value)
        _apply_matplotlib()

    return read, write


def _style_parts():
    from kilojoule.styles import COLORS, DECORATIONS, HEX_PATTERN, MARK_POSITIONS, MARKS, SIZES

    color = {"anyOf": [{"enum": list(COLORS)}, {"type": "string", "pattern": HEX_PATTERN}]}
    return {"color": color, "decoration": {"enum": list(DECORATIONS)}, "mark": {"enum": list(MARKS)},
            "mark_color": color, "mark_position": {"enum": list(MARK_POSITIONS)}, "size": {"enum": list(SIZES)}}


@_takes(type="object", properties=_style_parts, additionalProperties=False)
def _style(value):
    from kilojoule.styles import Style

    try:
        return Style.of(value)
    except (TypeError, ValueError) as error:
        raise ParameterError(str(error)) from None


@_takes(type=["string", "object"], pattern="^auto$", properties=_style_parts, additionalProperties=False)
def _digit_role_style(value):
    """A style, or ``"auto"``: as ``display.digit_style`` has it"""
    return value if isinstance(value, str) and value == "auto" else _style(value)


@_takes(type="string", examples=["matched", "correlation", "plus-minus", "fade", "underline", "plain",
                                 "matched,gray,orange"])
def _digit_style(value):
    from kilojoule.styles import digit_style

    try:
        return digit_style(value)
    except ValueError as error:
        raise ParameterError(str(error)) from None


@_takes(type="string", examples=["current", "report", "publication", "black", "black,unboxed"])
def _export_style(value):
    from kilojoule.export._style import export_style

    try:
        return export_style(value)
    except ValueError as error:
        raise ParameterError(str(error)) from None


def _default_style(role):
    def default():
        from kilojoule.styles import DEFAULTS

        return DEFAULTS[role]
    return default


def _default_bar_style():
    from kilojoule import _error_bars

    return dict(_error_bars.BAR_STYLE)


@_takes(type="object", additionalProperties=False, properties={
    "color": {"type": "string"}, "linewidth": {"type": "number", "minimum": 0}, "linestyle": {"type": "string"},
    "alpha": {"type": "number", "minimum": 0, "maximum": 1}})
def _bar_style(value):
    from kilojoule import _error_bars

    try:
        return _error_bars.styled(value, _error_bars.BAR_STYLE)
    except (TypeError, ValueError) as error:
        raise ParameterError(str(error)) from None


def _choice(*choices):
    @_takes(enum=list(choices))
    def check(value):
        if value not in choices:
            raise ParameterError(_not_one_of(value, choices))
        return value
    return check


@_takes(enum=["K", "degC", "degF", "degR"])
def _temperature_unit(value):
    if value is None:
        return None
    from kilojoule.units import ureg

    if not isinstance(value, str):
        raise ParameterError(f"must be a temperature unit such as 'K' or 'degC', not {value!r}")
    try:
        unit = ureg.Unit(value)
    except Exception:
        raise ParameterError(_not_one_of(value, ("K", "degC", "degF", "degR"))) from None
    if unit.dimensionality != ureg.kelvin.dimensionality:
        raise ParameterError(f"{value!r} isn't a temperature unit; use 'K', 'degC', 'degF' or 'degR'")
    return value


@_takes(type="string", examples=["standard", "formation", "legacy"])
def _convention(value):
    from kilojoule import conventions

    if not isinstance(value, str):
        raise ParameterError(f"must be the name of a convention, such as 'standard', not {value!r}")
    try:
        conventions.get(value)
    except conventions.ConventionError as error:
        raise ParameterError(str(error)) from None
    return value


def _not_one_of(value, choices):
    choices = [str(c) for c in choices]
    close = difflib.get_close_matches(str(value), choices, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return f"{value!r} isn't one of {', '.join(repr(c) for c in choices)}.{hint}"


# ---------------------------------------------------- where values live


def _show_keys():
    """The settings that say in words what ``display.show`` says in
    letters, by the stage each is about"""
    from kilojoule._markers import SHOW_WORDS

    return {f"display.{stage}": stage for stage in (*SHOW_WORDS, "uncertainty")}


def _show_with(letters, words):
    """Show `letters` with what `words` (stage: word) say in place of what
    they say of it"""
    from kilojoule._markers import parse_show, parse_uncertainty, with_words, written_show

    if "uncertainty" in words:
        words = {**words, "uncertainty": parse_uncertainty(words["uncertainty"])[0]}
    shown = with_words(parse_show(letters), words)
    if not shown.stages:
        raise ParameterError("display.symbolic, display.numeric and display.result can't all be 'hide': a "
                             "calculation shows one of them at least (#[hide] on a line shows nothing of it)")
    return written_show(*shown)


def _show_word(stage):
    """read and write functions for one stage of ``display.show``, in
    words: the letters are where it's kept, so the two always agree"""
    def read():
        from kilojoule import display
        from kilojoule._markers import parse_show, show_words

        return show_words(parse_show(display.show_letters))[stage]

    def write(value):
        from kilojoule import display

        display.show_letters = _show_with(display.show_letters, {stage: value})

    return read, write


def _attribute(module, name, in_place=False):
    """read and write functions for a module-level setting

    :param in_place: change the existing set or dict rather than
        replacing it, for settings other code may hold a reference to
    """
    def read():
        value = getattr(importlib.import_module(module), name)
        return frozenset(value) if isinstance(value, (set, frozenset)) else copy.copy(value)

    def write(value):
        target = importlib.import_module(module)
        current = getattr(target, name)
        if in_place:
            current.clear()
            current.update(value)
        else:
            setattr(target, name, value)

    return read, write


def _aliases_store():
    def read():
        from kilojoule import aliases

        return aliases.current()

    def write(value):
        from kilojoule import aliases

        aliases._session.clear()
        aliases._session.update(value)

    return read, write


@dataclass(frozen=True)
class _Parameter:
    default: Any
    check: Callable[[Any], Any]
    doc: str
    store: Optional[tuple] = None  # (read, write); None: kept in Parameters
    mapping: bool = False  # a dict: update() merges into it


def _default_names():
    from kilojoule import display

    return dict(display.DEFAULT_NAME_LATEX)


def _default_aliases():
    from kilojoule import aliases

    return dict(aliases.DEFAULTS)


def _parameters():
    """kiloJoule's settings, by dotted key"""
    from kilojoule import display, organization, styles

    return {
        # -- properties
        "properties.aliases": _Parameter(
            _default_aliases, _shortcuts,
            "shortcuts for property names, shortcut: full name (kilojoule.aliases)",
            _aliases_store(), mapping=True),
        "properties.convention": _Parameter(
            "standard", _convention,
            "where h and s are zero: 'standard', 'formation', 'legacy', or a convention "
            "defined in a kilojoule.toml (kilojoule.conventions)"),
        "properties.warn_ambiguous": _Parameter(
            True, _boolean,
            "warn when a formula several substances share is taken as its default "
            "(kilojoule.substances)"),
        # -- units
        "units.system": _Parameter(
            None, lambda v: v if v is None else _choice("SI", "kSI", "USCS")(v),
            "unit system of setup()'s states table and property objects: 'SI', 'kSI' or 'USCS'"),
        "units.T": _Parameter(
            None, _temperature_unit,
            "temperature unit of setup()'s states table: 'K', 'degC', 'degF' or 'degR'"),
        # -- uncertainty
        "uncertainty.track": _Parameter(
            True, _boolean,
            "whether values carry an uncertainty through calculations; off, every value is exact; a cell's "
            "--uncertainty or --no-uncertainty and a line's #[uncertainty=on] or #[uncertainty=off] say otherwise",
            _attribute("kilojoule._uncertainty", "track")),
        "uncertainty.typed": _Parameter(
            "GUM", _choice("GUM", "last digit", "half digit", "exact"),
            "the uncertainty of a number typed with a decimal point in Quantity(...) and no uncertainty "
            "given: 'GUM' (2.5 is ±0.057: 1.96 times the standard uncertainty of a rounded number, a digit "
            "over √12), 'last digit' (±0.1), 'half digit' (±0.05) or 'exact' (none); a number typed "
            "without a decimal point is always exact",
            _attribute("kilojoule._uncertainty", "typed")),
        "uncertainty.properties": _Parameter(
            True, _boolean,
            "whether a property value has the uncertainty its source reports, or kiloJoule's estimate "
            "where the source gives none",
            _attribute("kilojoule._uncertainty", "properties")),
        "uncertainty.correlations": _Parameter(
            "separate", _choice("separate", "combined", "off"),
            "the uncertainty of a correlation of the formula library, how far its source says it is from "
            "measurements: 'separate' (a second ±, after that of the values put in it, which alone rounds the "
            "value), 'combined' (one ± for both) or 'off' (what a correlation gives is uncertain only as its "
            "inputs are); a cell's --correlations and a line's #[correlations=...] say otherwise",
            _attribute("kilojoule._uncertainty", "correlations")),
        "uncertainty.check": _Parameter(
            "warn", _choice("warn", "off"),
            "what's done where an uncertainty that's shown is a poor estimate, since the result curves or jumps "
            "over the uncertainties of what it's calculated from: 'warn' says so, once, and 'off' doesn't check; "
            "a cell's --check-uncertainty and a line's #[check_uncertainty=...] say otherwise",
            _attribute("kilojoule._uncertainty", "check")),
        "uncertainty.monte_carlo": _Parameter(
            False, _boolean,
            "whether uncertainties are found by Monte Carlo: everything calculated with each value drawn at random "
            "from its uncertainty, uncertainty.trials times, and not to first order; a cell's --uncertainty "
            "monte-carlo or --uncertainty first-order and a line's #[uncertainty=...] say otherwise",
            _attribute("kilojoule._uncertainty", "monte_carlo")),
        "uncertainty.trials": _Parameter(
            10000, _whole(100),
            "how many times uncertainty.monte_carlo draws each value: more give a steadier second digit, and take "
            "longer",
            _attribute("kilojoule._uncertainty", "trials")),
        "uncertainty.level": _Parameter(
            0.95, _level,
            "the part of its distribution that a ± holds: a standard uncertainty, a covariance and a typed "
            "number's digits are converted to this interval of a normal distribution, as are the figures of a "
            "property's source and a correlation's, which are for 95 %, and with uncertainty.monte_carlo a "
            "value's ± is drawn as this interval of one, and a result's is the same interval of its trials",
            _attribute("kilojoule._uncertainty", "level")),
        "uncertainty.slow": _Parameter(
            True, _boolean,
            "whether the uncertainties that take solving again are found: those of a differential "
            "equation's solution, and of a function a formula gives; off, those are exact; a cell's "
            "--uncertainty on or --uncertainty quick and a line's #[uncertainty=...] say otherwise",
            _attribute("kilojoule._uncertainty", "slow")),
        # -- display
        "display.significant_figures": _Parameter(
            "auto", _figures,
            "significant figures of values in %%kilojoule output and Summary: 'auto' rounds a value with "
            "an uncertainty where that is rounded, whether or not the uncertainty is shown, and shows an "
            "exact one with 5; a number, 1 to 15, shows every value with that many; a line's "
            "#[sigfigs=...] says otherwise",
            _figures_store()),
        "display.uncertainty_form": _Parameter(
            "absolute", _choice(*UNCERTAINTY_FORMS),
            "how an uncertainty is written: 'absolute', (2.50 ± 0.01) m, or 'relative', 2.50 m ± 0.4 %; "
            "a temperature in °C or °F and a value of zero are always absolute; a cell's --uncertainty relative "
            "and a line's #[uncertainty=relative] say otherwise",
            _attribute("kilojoule.display", "uncertainty_form")),
        "display.uncertainty_digits": _Parameter(
            2, _int_between(1, 2),
            "significant digits an uncertainty is rounded to, 1 or 2; the value is rounded to the same place "
            "(a number as it was typed keeps its digits)",
            _attribute("kilojoule.display", "uncertainty_digits")),
        "display.correlation_label": _Parameter(
            "corr", _label,
            "what's written under a correlation's uncertainty where it's a ± of its own "
            "(uncertainty.correlations = 'separate'): letters, digits, spaces and . , - ; '' for nothing",
            _attribute("kilojoule.display", "correlation_label")),
        "display.digit_style": _Parameter(
            "matched", _digit_style,
            "how a value's uncertain digits and its ± are styled: 'matched' (each ± and the digits it reaches in "
            "one color), 'correlation' (a correlation's alone), 'plus-minus' (each ±, not the digits), 'fade', "
            "'underline' or 'plain'; two colors after it, the inputs' then a correlation's, replace gray and "
            "orange, as in 'matched,blue,#CC5F14'; a cell's --digit-style and a line's #[digit_style=...] say "
            "otherwise"),
        "display.no_color": _Parameter(
            False, _boolean,
            "whether everything kiloJoule draws is in black and grays, for a reader who can't tell colors apart "
            "or a grayscale print: what a color alone told apart is underlined instead, and the lines of a plot "
            "differ by their dashes. A color your own code gives a plot stays",
            _no_color_store()),
        "display.table_significant_figures": _Parameter(
            4, _int_between(1, 15),
            "significant figures of the smallest value in each column of a states table",
            _attribute("kilojoule.organization", "table_sig_figs")),
        "display.table_max_decimals": _Parameter(
            6, _int_between(0, 15),
            "most decimal places in a table column before it switches to scientific notation",
            _attribute("kilojoule.organization", "table_max_decimals")),
        "display.table_uncertainty": _Parameter(
            False, _boolean,
            "whether each value in a table of states or processes has its ± after it, written as "
            "display.uncertainty_form says; a table's own display(uncertainty=...) says otherwise",
            _attribute("kilojoule.organization", "table_uncertainty")),
        "display.table_caption": _Parameter(
            organization.default_table_caption, _text,
            "caption above a displayed states table",
            _attribute("kilojoule.organization", "default_table_caption")),
        "display.loop_passes": _Parameter(
            5, _int_between(1, 10_000),
            "passes of a for loop %%kilojoule shows; a loop's #[passes=...] says otherwise",
            _attribute("kilojoule.display", "DEFAULT_PASSES")),
        "display.show": _Parameter(
            "SNru", _show_letters,
            "the stages a %%kilojoule calculation shows: s (symbolic), n (numbers substituted), r (result); "
            "a capital S shows the symbolic steps of a differential equation's solution or an integral, and "
            "a capital N unit conversions as factors equal to one, (1 kJ / 1 kPa*m^3); a u after n or r "
            "shows that stage's values with their uncertainty (nu: the values substituted, ru: the result, "
            "and a value printed or typed in), and U how the result's uncertainty is calculated from its "
            "inputs', as in 'SNruU'; a cell's --show or a line's #[show=...] says otherwise, and a line's "
            "#[factors=off] or #[factors=on] for its conversions",
            _attribute("kilojoule.display", "show_letters")),
        "display.symbolic": _Parameter(
            "steps", _choice("hide", "line", "steps"),
            "what a calculation shows of its symbolic stage, the s of display.show in words: 'hide', "
            "'line' (as written) or 'steps' (with the steps of a differential equation's solution or an "
            "integral); a cell's --symbolic and a line's #[symbolic=...] say otherwise", _show_word("symbolic")),
        "display.numeric": _Parameter(
            "factors", _choice("hide", "values", "factors"),
            "what a calculation shows of the numbers substituted, the n of display.show in words: 'hide', "
            "'values' or 'factors' (with unit conversions as factors); a cell's --numeric, --progression or "
            "--no-progression and a line's #[numeric=...] say otherwise", _show_word("numeric")),
        "display.result": _Parameter(
            "show", _choice("hide", "show"),
            "whether a calculation shows its result, the r of display.show in words: 'hide' or 'show'; a "
            "cell's --result and a line's #[result=...] say otherwise",
            _show_word("result")),
        "display.uncertainty": _Parameter(
            "result", _uncertainty_places,
            "where uncertainties are shown, the u and U of display.show in words: 'hide', or any of "
            "'terms' (the values substituted), 'result' (and a value printed or typed in) and 'details' "
            "(how the result's is calculated), as in 'result,details'; a cell's --uncertainty and a line's "
            "#[uncertainty=...] say otherwise", _show_word("uncertainty")),
        "display.error_bars": _Parameter(
            "leaning", _choice("leaning", "cross", "ellipse", "hide"),
            "how a plot shows the uncertainty of its points: 'leaning' bars, which lean where one value of a "
            "point follows the other (along the saturation line, for a saturated state), a 'cross' of a level "
            "and an upright bar, an 'ellipse', or 'hide', which leaves out a curve's band too; "
            "error_bars= says otherwise for one plot",
            _attribute("kilojoule._error_bars", "style")),
        "display.error_bar_style": _Parameter(
            _default_bar_style, _bar_style,
            "how a plot's error bars look, as Matplotlib keywords: color, linewidth, linestyle and alpha; the "
            "color 'match' is the points' own; error_bar_style= says otherwise for one plot",
            _attribute("kilojoule._error_bars", "bar_style"), mapping=True),
        "display.unknown_show": _Parameter(
            "s", _rubric_letters,
            "how a %%kilojoule line that uses an unknown is shown (s, n, r letters), unless its "
            "#[show=...] says otherwise; None shows it as the cell's other lines",
            _attribute("kilojoule.display", "unknown_stages")),
        "display.equation_show": _Parameter(
            "s", _equation_letters,
            "how a shown equation (a %%kilojoule #= line, or Equation(...)) is shown (s, n letters), "
            "unless its #[show=...] or show= says otherwise",
            _attribute("kilojoule.display", "equation_stages")),
        "display.differential": _Parameter(
            "upright", _choice("upright", "italic"),
            "how the d of a differential on a %%kilojoule #= line (d(T)) is set: 'upright' (ISO 80000-2) "
            "or 'italic'",
            _attribute("kilojoule.display", "differential")),
        "display.imaginary_unit": _Parameter(
            "i", _choice("i", "j"),
            "the letter of the imaginary unit, 1j in the code: 'i', or 'j' as in electrical engineering; it's "
            "upright (ISO 80000-2), unlike a variable of that name",
            _attribute("kilojoule.display", "imaginary_unit")),
        "display.inverse_functions": _Parameter(
            "power", _choice("power", "arc"),
            "how an inverse trigonometric or hyperbolic function is written, whatever the code calls it: 'power' "
            "(sin⁻¹, sinh⁻¹) or 'arc' (arcsin, arcsinh)",
            _attribute("kilojoule.display", "inverse_functions")),
        "display.equation_numbers": _Parameter(
            "calculation", _choice("calculation", "line", "labeled"),
            "what has an equation number, in VS Code and in a PDF: 'calculation' (one for each calculation, "
            "on its first line, however many lines it's shown on), 'line' (every line) or 'labeled' (only "
            "an equation with a label, #[eq:name])",
            _attribute("kilojoule.display", "equation_numbers")),
        "display.note_marks": _Parameter(
            "symbols", _choice("symbols", "letters", "numbers"),
            "the marks of footnotes, a line's (#[note=...]) and those in text: 'symbols' († ‡ § ¶ ‖ †† "
            "and on, then letters), 'letters' or 'numbers'",
            _attribute("kilojoule.display", "note_marks")),
        "display.export_style": _Parameter(
            "current", _export_style,
            "how export_html() and export_pdf() make the notebook look: 'current' (as it is), 'report' (in "
            "black, with each ± at its value's size) or 'publication' (a report with no boxes or double "
            "underlines around results); or any of 'black', 'full-size' and 'unboxed', separated by commas; "
            "their style= says otherwise"),
        "display.vectors": _Parameter(
            "bold", _choice("bold", "arrow", "plain"),
            "how the symbol of a vector or a matrix is written: 'bold', 'arrow' (an arrow over a vector, a matrix "
            "in bold) or 'plain'. An element's symbol is plain in any of them",
            _attribute("kilojoule.display", "vectors")),
        "display.vector_form": _Parameter(
            "column", _choice("column", "ijk"),
            "how the value of a vector of two or three elements is written: as a 'column', or along the "
            "unit vectors, 'ijk', {3 i + 4 j} kN, as statics and dynamics have it. A line with a matrix product "
            "keeps its columns; a cell's --unit-vectors or --no-unit-vectors says otherwise",
            _attribute("kilojoule.display", "vector_form")),
        "display.index_start": _Parameter(
            0, _choice(0, 1),
            "the first index shown for an element of an array: 0, as in the code (d[0]), or 1, as most "
            "textbooks have it. Only the display changes",
            _attribute("kilojoule.display", "index_start")),
        "display.check_tolerance": _Parameter(
            1e-6, _fraction,
            "how closely the sides of a %%kilojoule `lhs == rhs` statement must agree to be checked: "
            "the largest fraction of the largest term on any side they may differ by",
            _attribute("kilojoule.display", "check_tolerance")),
        "display.rubric": _Parameter(
            None, _rubric_letters,
            "how marked calculations appear in the rubric (s, n, r letters), or None to match each cell; a "
            "cell's --rubric and a line's own letters (#[3 sr]) say otherwise",
            _attribute("kilojoule._markers", "default_display")),
        "display.strict": _Parameter(
            False, _boolean,
            "whether a %%kilojoule cell stops at the first undefined name, as Python does; off, the name is an "
            "unknown: the lines that use it are shown with it marked, and the solver can find it; a cell's "
            "--strict or --no-strict says otherwise, and so does its --solve, which needs unknowns"),
        "display.traceback": _Parameter(
            False, _boolean,
            "whether an error in a %%kilojoule cell is shown with its full traceback, every call it came "
            "through in kiloJoule and the libraries it uses too; off, only the notebook's own lines are; a "
            "cell's --traceback or --no-traceback says otherwise"),
        "display.verbose": _Parameter(
            False, _boolean,
            "whether kiloJoule's debugging messages are shown under each %%kilojoule cell; a cell's --verbose "
            "or --no-verbose says otherwise"),
        "display.multiplication_symbol": _Parameter(
            display.multiplication_symbol, _text,
            "LaTeX between the factors of a product",
            _attribute("kilojoule.display", "multiplication_symbol")),
        "display.upright_multichar_names": _Parameter(
            True, _boolean,
            "set words in names upright (c_{p,\\mathrm{air}})",
            _attribute("kilojoule.display", "upright_multichar_names")),
        "display.italic_multichar_exceptions": _Parameter(
            frozenset(display.italic_multichar_exceptions), _words,
            "letter groups kept italic in names (fg, xy, ...)",
            _attribute("kilojoule.display", "italic_multichar_exceptions", in_place=True)),
        "display.dimensionless_group_names": _Parameter(
            frozenset(display.dimensionless_group_names), _words,
            "dimensionless groups set in italics outside subscripts (Re, Nu, ...)",
            _attribute("kilojoule.display", "dimensionless_group_names", in_place=True)),
        "display.latex_pre_rules": _Parameter(
            dict, _regex_rules,
            "regex rules applied to a name before it's written as a symbol (set_latex(..., pre=True))",
            _attribute("kilojoule.display", "pre_latex_substitutions", in_place=True), mapping=True),
        "display.latex_post_rules": _Parameter(
            dict, _regex_rules,
            "regex rules applied to a name's LaTeX (set_latex(..., post=True))",
            _attribute("kilojoule.display", "post_latex_substitutions", in_place=True), mapping=True),
        # -- solver
        # -- formulas (kilojoule.formulas)
        "formulas.out_of_range": _Parameter(
            "warn", _choice("warn", "error", "ignore"),
            "what a value outside a formula's stated range does: 'warn' (default), 'error' or "
            "'ignore' (kilojoule.formulas)"),
        "formulas.docs_url": _Parameter(
            "https://kilojoule.readthedocs.io/en/latest/", _text,
            "where kiloJoule's docs are, for the links from search results and formulas to "
            "the built-in formulas' pages (kilojoule.formulas)"),
        "formulas.textbooks": _Parameter(
            (), _textbooks,
            "the textbooks whose equation numbers formulas cite, by their subsets of the formula "
            "set textbooks, e.g. ['bergman7']; none by default (kj.setup(..., textbook=...))"),
        "formulas.thumbnails": _Parameter(
            True, _boolean,
            "show small copies of formulas' figures in a search result's table in a notebook "
            "(kilojoule.formulas)"),
        "solver.enabled": _Parameter(
            False, _boolean,
            "solve the equations of %%kilojoule cells for their unknowns, unless a cell's "
            "--solve or --no-solve says otherwise"),
        "solver.method": _Parameter(
            "auto", _choice(*SOLVER_METHODS),
            "how the solver works: 'auto' tries a symbolic solution first and solves numerically "
            "if there isn't one, 'symbolic' only symbolically, 'numeric' only numerically; "
            "%%kilojoule --solve METHOD says otherwise for one cell, a #[solve=METHOD] marker "
            "for the equations solved with its line"),
        "solver.fit": _Parameter(
            False, _boolean,
            "whether a solved cell fits its unknowns to each equation that holds a list of measured values, "
            "Nu_m == C*Re_m**n, without a #[fit] marker on it, and takes the others as exact; a cell's "
            "--fit or --no-fit says otherwise"),
        "solver.positive_lengths": _Parameter(
            True, _boolean,
            "whether an unknown length is taken as positive unless it's declared with bounds of its own. Off, "
            "a length may be negative, as a coordinate can be: the dynamics preset turns it off"),
        "solver.solved_lines": _Parameter(
            "in report", _choice(*SOLVED_LINES),
            "where the solution goes once the solver, or the optimizer, has given a line's unknowns "
            "values: 'in report' writes it out after the note of which lines were solved, and leaves "
            "the line in symbols where it is, its unknowns no longer marked; 'in place' draws the line "
            "again where it is, with the values, in an earlier cell's output too"),
        "solver.variables": _Parameter(
            lambda: dict(DEFAULT_VARIABLE_UNITS), _variable_units,
            "the names that are independent variables where a cell uses them as one (d(h)/d(t), "
            "Integral(f, (x, a, b)), of=t), without being declared, and their units; also the units of "
            "one a call form makes (T(t), q(r=R_o)) when the cell takes it at no value with units. "
            "name: units; t in s and x, y, z, r in m by default", mapping=True),
        "solver.time_limit": _Parameter(
            5.0, _seconds,
            "how long, in seconds, the solver tries for a symbolic solution of a group of "
            "equations before it solves them numerically ('auto') or gives up ('symbolic')",
            _attribute("kilojoule._showcalc.solver", "time_limit")),
        "solver.steps_time_limit": _Parameter(
            30.0, _seconds,
            "how long, in seconds, the symbolic steps of a differential equation's solution may "
            "take before the report leaves them out and says so",
            _attribute("kilojoule._showcalc.solver", "steps_time_limit")),
        "solver.intervals": _Parameter(
            100, _whole(10),
            "how many intervals the solver divides the range across into, x in T(t, x), or both in a "
            "steady T(x, y), for a partial differential equation with no exact solution: twice as many "
            "take about twice as long, or four times for a steady one, and leave a quarter of the error",
            _attribute("kilojoule._showcalc.pde", "intervals")),
        # -- the optimizer
        "optimize.grid_points": _Parameter(
            21, _whole(3),
            "how many points across a design variable's range the optimizer evaluates before it "
            "refines the best: this many for one variable, fewer each for more",
            _attribute("kilojoule._showcalc.optimizer", "grid_points")),
        "optimize.method": _Parameter(
            "auto", _choice("auto", "symbolic", "numeric"),
            "how the optimizer searches: 'auto' symbolically where the objective works out to a "
            "formula in the design variables (no property calls) over at most three ranges, and "
            "numerically otherwise; 'symbolic' only symbolically; 'numeric' only numerically; "
            "method= says otherwise for one call"),
        "optimize.max_combinations": _Parameter(
            1000, _whole(1),
            "the most combinations of listed design values (Design(..., values=[...])) the "
            "optimizer tries one by one, each with a search over the ranges; past it, maximize and "
            "minimize search by differential evolution, and target and tradeoff stop",
            _attribute("kilojoule._showcalc.optimizer", "max_combinations")),
        # -- the devices (kilojoule.devices)
        "devices.incompressible": _Parameter(
            False, _boolean,
            "whether a pump of kj.devices takes its liquid as incompressible, its isentropic work being the "
            "specific volume times the pressure rise; off, the isentropic outlet is looked up from the liquid's "
            "properties, at the outlet pressure and the inlet entropy; a pump's incompressible= and a cell's "
            "--incompressible or --no-incompressible say otherwise"),
        # -- styles
        **{
            f"styles.{role}": _Parameter(
                _default_style(role), _digit_role_style if role in styles.DIGIT_ROLES else _style,
                f"how {doc} is highlighted: "
                "a Style, or a dict with mark, mark_color, mark_position, color, decoration and size (kilojoule.styles)"
                + ("; 'auto', as display.digit_style has it" if role in styles.DIGIT_ROLES else ""))
            for role, doc in styles.ROLES.items()
        },
        "styles.mark_resolved": _Parameter(
            False, _boolean,
            "whether a value that was found is marked where styles.solved or styles.optimized gives it no "
            "style: a check under what the solver found, a filled diamond under what the optimizer picked"),
    }


# free sections: any key, each value checked on its own
def _check_name(key, value):
    if not isinstance(value, str):
        raise ParameterError(f"names.{key} must be LaTeX text, not {value!r}")
    return value


def _check_nomenclature(key, value):
    from kilojoule import nomenclature

    try:
        return nomenclature.check(key, value)
    except nomenclature.NomenclatureError as error:
        raise ParameterError(str(error)) from None


def _nomenclature_entries():
    from kilojoule import nomenclature

    return nomenclature._entries


def _default_nomenclature():
    from kilojoule import nomenclature

    return nomenclature.defaults()


def _check_matplotlib(key, value):
    import matplotlib

    try:
        trial = matplotlib.RcParams()
        trial[key] = value
    except KeyError:
        close = difflib.get_close_matches(key, list(matplotlib.rcParams), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ParameterError(f"matplotlib has no setting {key!r}.{hint}") from None
    except (ValueError, TypeError) as error:
        raise ParameterError(f"matplotlib.{key}: {error}") from None
    return value


def _names_entries():
    from kilojoule import display

    return display.name_latex


def _check_abbreviation(key, value):
    from kilojoule import substances

    try:
        substances.get(key, warn=False)
    except substances.UnknownSubstanceError as error:
        raise ParameterError(f"abbreviations.{key}: {error}") from None
    if not isinstance(value, str) or not value.strip():
        raise ParameterError(f"abbreviations.{key} must be text, such as 'w', not {value!r}")
    return value


def _abbreviation_entries():
    from kilojoule import units

    return units._ABBREVIATION_SETTINGS


@dataclass(frozen=True)
class _Section:
    check: Callable[[str, Any], Any]
    doc: str
    entries: Optional[Callable[[], dict]] = None  # the live dict; None: kept in Parameters
    defaults: Callable[[], dict] = dict


_SECTIONS = {
    "names": _Section(
        _check_name, "a variable name's LaTeX, name: LaTeX (set_latex)",
        _names_entries, _default_names),
    "nomenclature": _Section(
        _check_nomenclature,
        "the symbol a full name is shown and may be written as, full name: short name, a list (the "
        "symbol, then aliases), or a table with symbol, aliases and latex (kilojoule.nomenclature)",
        _nomenclature_entries, _default_nomenclature),
    "abbreviations": _Section(
        _check_abbreviation,
        "the subscript a substance's units show, substance: text (kg_w for water = 'w')",
        _abbreviation_entries),
    "matplotlib": _Section(
        _check_matplotlib, "matplotlib's rcParams, applied when matplotlib is loaded"),
}


# ------------------------------------------------------------ the store


class Parameters:
    """kiloJoule's settings, read and changed by name::

        kj.params["display.significant_figures"]        # 'auto'
        kj.params["display.significant_figures"] = 4    # until kj.setup() runs again
        print(kj.params.describe("solver.time_limit"))  # what a setting is for
        kj.params                                       # lists the settings that were changed

    ``kj.params`` is the one object of this class. A setting's name is
    its section, a dot and its key:
    ``kj.params["display.significant_figures"]`` reads one, and assigning
    to it changes it until ``kj.setup()`` runs again. :meth:`describe`
    lists every setting.
    """

    def __init__(self) -> None:
        self._spec = None
        self._values = {}  # for parameters without a store
        self._own_entries = {name: {} for name, section in _SECTIONS.items() if section.entries is None}
        self._sources = []  # files applied by the last reset, for setup()'s line

    def _entries(self, section):
        """the live dict of a free section"""
        spec = _SECTIONS[section]
        return spec.entries() if spec.entries else self._own_entries[section]

    def _set_entries(self, section, entries):
        live = self._entries(section)
        live.clear()
        live.update(entries)
        self._changed(section)

    # -- keys

    @property
    def _parameters(self):
        if self._spec is None:
            self._spec = _parameters()
        return self._spec

    def keys(self) -> list[str]:
        """The name of every setting, then of each section that takes
        entries of your own (``names``, ``nomenclature``, ``abbreviations``,
        ``matplotlib``)::

            kj.params.keys()   # ['properties.aliases', 'properties.convention', ...]
            [key for key in kj.params.keys() if key.startswith("optimize.")]
            # ['optimize.grid_points', 'optimize.method', 'optimize.max_combinations']

        :returns: the names, in the order :meth:`describe` lists them
        """
        return [*self._parameters, *_SECTIONS]

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def __contains__(self, key):
        try:
            self._locate(key)
        except ParameterError:
            return False
        return True

    def items(self) -> list[tuple[str, Any]]:
        return [(key, self[key]) for key in self.keys()]

    def _locate(self, key):
        """("fixed", key) | ("section", name) | ("entry", (name, item))"""
        if not isinstance(key, str):
            raise UnknownParameterError(f"setting names are text, not {key!r}")
        if key in self._parameters:
            return "fixed", key
        if key in _SECTIONS:
            return "section", key
        section, _, item = key.partition(".")
        if section in _SECTIONS and item:
            return "entry", (section, item)
        raise UnknownParameterError(self._unknown(key))

    def _unknown(self, key):
        known = self.keys()
        close = difflib.get_close_matches(key, known, n=3)
        if close:
            hint = " Did you mean " + " or ".join(repr(c) for c in close) + "?"
        else:
            section = key.partition(".")[0]
            in_section = [k for k in known if k.startswith(section + ".")]
            hint = (" Its section has " + ", ".join(in_section) + ".") if in_section else (
                " The sections are " + ", ".join(sorted({k.partition('.')[0] for k in known})) + ".")
        return f"kiloJoule has no setting {key!r}.{hint}"

    # -- reading and writing

    def __getitem__(self, key):
        kind, where = self._locate(key)
        if kind == "fixed":
            parameter = self._parameters[where]
            if parameter.store:
                return parameter.store[0]()
            return copy.copy(self._values.get(where, self._default(where)))
        if kind == "section":
            return dict(self._entries(where))
        section, item = where
        try:
            return self._entries(section)[item]
        except KeyError:
            raise UnknownParameterError(
                f"{key!r} isn't set; params[{section!r}] lists the {section} settings") from None

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except UnknownParameterError:
            return default

    def __setitem__(self, key, value):
        self._write(key, value, merge=False)

    def _write(self, key, value, merge):
        kind, where = self._locate(key)
        if kind == "fixed":
            parameter = self._parameters[where]
            if merge and parameter.mapping and isinstance(value, dict):
                merged = dict(self[where])
                for k, v in value.items():
                    if v is None:
                        merged.pop(k, None)
                    else:
                        merged[k] = v
                value = merged
            checked = self._checked(where, parameter.check, value)
            if parameter.store:
                parameter.store[1](checked)
            else:
                self._values[where] = checked
        elif kind == "section":
            if not isinstance(value, dict):
                raise ParameterError(f"params[{where!r}] takes a dict of setting: value, not {value!r}")
            check = _SECTIONS[where].check
            entries = {} if not merge else dict(self._entries(where))
            for item, v in value.items():
                if v is None:
                    entries.pop(item, None)
                else:
                    entries[item] = check(str(item), v)
            self._set_entries(where, entries)
            return
        else:
            section, item = where
            if value is None:
                self._entries(section).pop(item, None)
            else:
                self._entries(section)[item] = _SECTIONS[section].check(item, value)
        self._changed(key)

    def __delitem__(self, key):
        """Return a setting to its default, or remove a free entry"""
        kind, where = self._locate(key)
        if kind == "entry":
            self._entries(where[0]).pop(where[1], None)
        elif kind == "section":
            self._set_entries(where, _SECTIONS[where].defaults())
            return
        else:
            self._write(where, self._default(where), merge=False)
            return
        self._changed(key)

    def _checked(self, key, check, value):
        try:
            return check(value)
        except ParameterError as error:
            raise ParameterError(f"{key} {error}" if not str(error).startswith("'") else
                                 f"{key}: {error}") from None

    def _default(self, key):
        default = self._parameters[key].default
        return default() if callable(default) else copy.copy(default)

    def defaults(self) -> dict[str, Any]:
        """The value kiloJoule gives every setting before a notebook or a
        settings file changes it::

            defaults = kj.params.defaults()
            defaults["display.significant_figures"]   # 'auto'
            defaults["solver.time_limit"]             # 5.0, in seconds

        :returns: each setting's value, by name; a section that takes
            entries of your own is a dict
        """
        result = {key: self._default(key) for key in self._parameters}
        result.update({name: section.defaults() for name, section in _SECTIONS.items()})
        return result

    def changed(self) -> dict[str, Any]:
        """The settings that differ from kiloJoule's own values::

            kj.setup("thermo", T="degC", display={"significant_figures": 4})
            kj.params.changed()
            # {'units.system': 'kSI', 'units.T': 'degC', 'display.significant_figures': 4}

        :returns: each changed setting's value, by name, what calculations
            show as ``display.show`` only. The entries of a
            section that takes your own are listed one by one, and an
            entry removed from kiloJoule's own is ``None``
        """
        # (what display.show says in letters isn't listed in words too)
        result = {key: self[key] for key in self._parameters
                  if key not in _show_keys() and self[key] != self._default(key)}
        for name, section in _SECTIONS.items():
            entries, defaults = self._entries(name), section.defaults()
            result.update({f"{name}.{k}": v for k, v in entries.items() if defaults.get(k) != v})
            result.update({f"{name}.{k}": None for k in defaults if k not in entries})
        return result

    def update(self, settings: dict[str, Any] | None = None, /, **sections: dict[str, Any]) -> None:
        """Change several settings at once::

            kj.params.update(display={"significant_figures": 4}, solver={"time_limit": 10})
            kj.params.update({"display.significant_figures": 4, "solver.time_limit": 10})  # the same
            kj.params.update(names={"eff": r"\\varepsilon"})   # one more symbol, beside the others

        A setting that holds a dict (``names``, ``properties.aliases``)
        is merged: its entries are added or replaced, and an entry set to
        ``None`` is removed.

        :param settings: the settings to change, as a dict of name: value
        :param **sections: a section's settings as a dict:
            ``display={"significant_figures": 4}``
        :raises ParameterError: for a setting that doesn't exist, or a
            value it can't take
        """
        flat = _flatten(settings, sections)
        # check everything before changing anything
        for key in flat:
            self._locate(key)
        for key, value in self._with_show(flat).items():
            self._write(key, value, merge=True)

    def _with_show(self, flat):
        """`flat` settings with those that say in words what
        ``display.show`` says in letters put into its letters: together
        they're one setting, whichever comes first"""
        words = {stage: self._checked(key, self._parameters[key].check, flat[key])
                 for key, stage in _show_keys().items() if key in flat}
        if not words:
            return flat
        letters = flat.get("display.show", self["display.show"])
        letters = self._checked("display.show", self._parameters["display.show"].check, letters)
        rest = {key: value for key, value in flat.items() if key not in _show_keys()}
        return {**rest, "display.show": _show_with(letters, words)}

    def reset(self, user_file: bool = True) -> Path | None:
        """Put every setting back to kiloJoule's own value, then apply the
        display settings of your own ``kilojoule.toml``::

            kj.params["solver.time_limit"] = 30
            kj.params.reset()
            kj.params["solver.time_limit"]   # 5.0 again, kiloJoule's own value

        ``kj.setup()`` does this each time it runs.

        :param user_file: ``False`` leaves your own settings file out
        :returns: your settings file, if it was applied
        """
        for key in self._parameters:
            self._write(key, self._default(key), merge=False)
        for name, section in _SECTIONS.items():
            self._set_entries(name, section.defaults())
        self._sources = []
        path = user_config_file() if user_file else None
        if path is not None:
            self.update(user_display_settings(path))
            self._sources.append(path)
        return path

    @contextlib.contextmanager
    def context(self, settings: dict[str, Any] | None = None, /, **sections: dict[str, Any]) -> Iterator[Parameters]:
        """Change settings for one block of code, and put them back
        when it ends::

            with kj.params.context(display={"significant_figures": 3}):
                ...

        :param settings: the settings to change, as a dict of name: value
        :param **sections: a section's settings as a dict, as
            :meth:`update` takes them
        """
        saved = self._snapshot()
        try:
            self.update(settings, **sections)
            yield self
        finally:
            self._restore(saved)

    def _snapshot(self):
        return ({key: self[key] for key in self._parameters},
                {name: dict(self._entries(name)) for name in _SECTIONS})

    def _restore(self, saved):
        fixed, sections = saved
        for key, value in fixed.items():
            self._write(key, value, merge=False)
        for section, entries in sections.items():
            self._set_entries(section, entries)

    def _changed(self, key):
        section = key.partition(".")[0]
        if section == "matplotlib":
            _apply_matplotlib()
        elif section == "nomenclature":
            from kilojoule import nomenclature

            nomenclature.changed()

    def describe(self, key: str | None = None) -> str:
        """What a setting is for, with its value now and kiloJoule's own::

            print(kj.params.describe("solver.time_limit"))
            # solver.time_limit: how long, in seconds, the solver tries for a symbolic
            # solution of a group of equations before ... (now 5.0, default 5.0)
            print(kj.params.describe())   # every setting, one a line

        :param key: the setting's name, such as ``"solver.time_limit"``
            (default: every setting, one a line)
        :returns: the description, as text to print
        """
        if key is not None:
            kind, where = self._locate(key)
            if kind == "fixed":
                return f"{key}: {self._parameters[key].doc} (now {self[key]!r}, default {self._default(key)!r})"
            name = where if kind == "section" else where[0]
            return f"{name}: {_SECTIONS[name].doc}"
        lines = [f"{k}: {p.doc}" for k, p in self._parameters.items()]
        lines += [f"{name}.*: {section.doc}" for name, section in _SECTIONS.items()]
        return "\n".join(lines)

    def __repr__(self):
        changed = self.changed()
        if not changed:
            return "kiloJoule settings: all at their defaults (params.describe() lists them)"
        lines = ["kiloJoule settings that differ from the defaults:"]
        lines += [f"  {key} = {value!r}" for key, value in changed.items()]
        return "\n".join(lines)


def _flatten(settings, sections):
    flat = {}
    if settings is not None:
        if not isinstance(settings, dict):
            raise ParameterError(f"settings must be a dict of dotted key: value, not {settings!r}")
        flat.update(settings)
    for section, values in sections.items():
        if section in _SECTIONS or not isinstance(values, dict):
            flat[section] = values
            continue
        for key, value in values.items():
            flat[f"{section}.{key}"] = value
    return flat


# ------------------------------------------------------------ matplotlib

_mpl_baseline = {}  # rcParams values before params changed them
_mpl_applied = set()  # keys params has set


#: (gray, dashes) of a plot's lines in turn without color. The grays
#: repeat after four, with other dashes, so bars and fills, which have no
#: dashes, are told apart up to four
NO_COLOR_LINES = (("0.0", "-"), ("0.55", "--"), ("0.3", "-."), ("0.65", ":"),
                  ("0.0", "--"), ("0.55", "-"), ("0.3", ":"), ("0.65", "-."))


def _no_color_rc():
    """The rcParams of ``params["display.no_color"]``: none when it's off"""
    from kilojoule import styles

    if not styles.no_color:
        return {}
    from cycler import cycler

    grays, dashes = zip(*NO_COLOR_LINES)
    return {"axes.prop_cycle": cycler(color=grays, linestyle=dashes), "image.cmap": "gray"}


def _apply_matplotlib(matplotlib=None):
    """Set matplotlib's rcParams from params["matplotlib"], under them
    those of params["display.no_color"], if matplotlib is loaded (it's also called when matplotlib is first imported)"""
    if matplotlib is None:
        matplotlib = sys.modules.get("matplotlib")
        if matplotlib is None or not hasattr(matplotlib, "rcParams"):
            return
    rc = matplotlib.rcParams
    wanted = {**_no_color_rc(), **params._entries("matplotlib")}
    for key in _mpl_applied - set(wanted):
        if key in _mpl_baseline:
            rc[key] = _mpl_baseline.pop(key)
    _mpl_applied.intersection_update(wanted)
    for key, value in wanted.items():
        if key not in _mpl_applied:
            _mpl_baseline[key] = rc[key]
            _mpl_applied.add(key)
        rc[key] = value


# ----------------------------------------------------------------- files


def config_dir() -> Path:
    """The folder of the user's own settings file: ``$KILOJOULE_CONFIG_DIR``
    if set, else ``%APPDATA%\\kilojoule`` on Windows and
    ``~/.config/kilojoule`` (or ``$XDG_CONFIG_HOME/kilojoule``) elsewhere"""
    override = os.environ.get("KILOJOULE_CONFIG_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "kilojoule"
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "kilojoule"


def user_config_file() -> Path | None:
    """The user's own ``kilojoule.toml``, or ``None`` if there isn't one"""
    path = config_dir() / CONFIG_FILE
    return path if path.is_file() else None


def read_file(path: str | Path) -> dict[str, Any]:
    """A settings file's contents

    :raises ParameterError: if it can't be read or isn't valid TOML
    """
    path = Path(path)
    try:
        with open(path, "rb") as file:
            return tomllib.load(file)
    except FileNotFoundError:
        raise ParameterError(f"There's no settings file {str(path)!r}") from None
    except tomllib.TOMLDecodeError as error:
        raise ParameterError(f"{path} isn't valid TOML: {error}") from None


def user_display_settings(path: Path) -> dict[str, Any]:
    """The settings in the user's file that apply by themselves: its
    display sections, flattened to dotted keys

    :raises ParameterError: for a section that changes values
        (``[properties]``, ``[units]``), which belongs in a profile, or
        a section kiloJoule doesn't know
    """
    data = read_file(path)
    flat = {}
    for section, values in data.items():
        if section in DEFINITION_SECTIONS or section in TOOL_SECTIONS:
            continue
        if section in PROFILE_ONLY_SECTIONS:
            raise ParameterError(
                f"[{section}] in {path} would change the values of every notebook, so it "
                f"doesn't apply by itself. Put it in a profile, [profiles.<name>.{section}], "
                f"and name the profile in the notebook: setup(..., profile=\"<name>\").")
        if section not in AUTO_SECTIONS:
            raise ParameterError(
                f"{path} has a section [{section}] kiloJoule doesn't know. "
                f"Sections that apply to every notebook: {', '.join(AUTO_SECTIONS)}; "
                f"definitions: {', '.join(DEFINITION_SECTIONS)}; for kiloJoule's tools: "
                f"{', '.join(TOOL_SECTIONS)}.")
        if not isinstance(values, dict):
            raise ParameterError(f"{section} in {path} must be a table, [{section}]")
        if section in _SECTIONS:
            flat[section] = values
        else:
            flat.update({f"{section}.{k}": v for k, v in values.items()})
    for key in flat:
        try:
            params._locate(key)
        except ParameterError as error:
            raise ParameterError(f"{path}: {error}") from None
    return flat


def definition_files(start: str | Path | None = None, config: str | Path | None = None) -> list[Path]:
    """The files a profile can be defined in, in the order they're
    searched: ``kilojoule.toml`` in `start` (the working folder, which
    is the notebook's in Jupyter) and each folder above it, the user's
    own file, then `config`"""
    files = []
    folder = Path(start or Path.cwd()).resolve()
    for directory in (folder, *folder.parents):
        candidate = directory / CONFIG_FILE
        if candidate.is_file():
            files.append(candidate)
    user = user_config_file()
    if user is not None and user not in files:
        files.append(user)
    if config is not None:
        config = Path(config)
        if not config.is_file():
            raise ParameterError(f"There's no settings file {str(config)!r}")
        if config.resolve() not in [f.resolve() for f in files]:
            files.append(config)
    return files


def find_definition(kind: str, name: str, start: Path | None = None,
                    config: Path | None = None) -> tuple[dict[str, Any], Path]:
    """A profile or convention defined in a settings file

    :param kind: ``"profiles"`` or ``"conventions"``
    :param name: its name
    :returns: (the definition, the file it came from)
    :raises DefinitionNotFound: if no file defines it
    :raises ParameterError: if two files define it differently
    """
    files = definition_files(start, config)
    found = []
    for path in files:
        table = read_file(path).get(kind, {})
        if name in table:
            found.append((table[name], path))
    if not found:
        singular = kind.rstrip("s")
        where = ", ".join(str(p) for p in files) or "no kilojoule.toml was found"
        known = sorted({n for p in files for n in read_file(p).get(kind, {})})
        hint = ""
        if known:
            close = difflib.get_close_matches(name, known, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else f" Defined: {', '.join(known)}."
        raise DefinitionNotFound(
            f"No {singular} named {name!r}. kiloJoule looked in: {where} "
            f"(a kilojoule.toml in the notebook's folder or above it, your own "
            f"{config_dir() / CONFIG_FILE}, or setup(config=...)).{hint}")
    first, path = found[0]
    for other, other_path in found[1:]:
        if other != first:
            raise ParameterError(
                f"The {kind.rstrip('s')} {name!r} is defined differently in {path} and "
                f"{other_path}. Rename one of them.")
    return first, path


#: kiloJoule's settings
params = Parameters()
