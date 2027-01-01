"""
    nomenclature
    ~~~~~~~~~~~~
    The symbol each full name is shown as, and may be written as.

    kiloJoule's quantities have full names that say what they are
    (``temperature``, ``specific_enthalpy``, ``thermal_conductivity``).
    The nomenclature links each to a short name, the symbol a course
    writes for it::

        density = "rho"
        specific_enthalpy = "h"
        heat_capacity_ratio = "k"                              # a course's choice
        volume = { symbol = "Vol", latex = "\\\\mathcal{V}" }    # LaTeX of its own
        pressure = ["p", "P", "pres"]                          # a symbol, then aliases

    The first short name is the symbol, which is what's shown. The
    others are aliases: more names for the same column, property and
    keyword, each shown as the symbol.

    - A ``%%kilojoule`` cell shows the full name as its symbol:
      ``density[1]`` is :math:`\\rho_1`, ``specific_enthalpy_in`` is
      :math:`h_{in}`.
    - ``kj.setup()`` makes each short name another name for the same
      table column: ``kj.rho`` is ``kj.density``.
    - A property object answers to the short name: ``water.rho(...)`` is
      ``water.density(...)``, and ``T=`` is ``temperature=``.

    kiloJoule's defaults (:data:`DEFAULTS`, the file ``nomenclature.toml``
    beside this module) cover every full name it has. ``kj.setup()`` reads
    changes from ``[nomenclature]`` in your own ``kilojoule.toml``, in a
    course's (the notebook's folder or one above it), in the profile the
    notebook names, and from its ``nomenclature=`` argument, each one over
    the last. A name none of them mentions keeps its default.

    In a notebook, :func:`alias` adds an alias or moves one, after
    ``kj.setup()``::

        kj.nomenclature.alias(pres="pressure", lam="thermal_conductivity")

    The table is the settings section ``kj.params["nomenclature"]``, so
    ``params.context`` and ``params.reset()`` work on it as on any other.
"""

from __future__ import annotations

import difflib

import keyword
import tomllib
from pathlib import Path
from types import MappingProxyType
from typing import Any

__all__ = ["DEFAULTS", "alias", "current", "symbol", "aliases", "short_names", "latex", "full_names",
           "full_name", "table"]

_FILE = Path(__file__).with_name("nomenclature.toml")
SECTION = "nomenclature"


class NomenclatureError(ValueError):
    """A nomenclature entry kiloJoule can't use"""


def _is_name(text):
    return isinstance(text, str) and text.isidentifier() and not keyword.iskeyword(text) \
        and not text.startswith("_")


def check(name: str, value: str | int | dict[str, Any] | list[str]) -> str | dict[str, Any]:
    """One entry, checked: `value` as text (the short name), a list of
    short names (the symbol first, then aliases), or a dict with
    ``symbol``, ``aliases`` and ``latex``

    :returns: the short name as text where that's all there is, else a
        dict with ``symbol`` and whichever of ``aliases`` (a list) and
        ``latex`` it has
    :raises NomenclatureError: for a name or a short name that isn't a
        Python name, or a value in another form
    """
    if not _is_name(name):
        raise NomenclatureError(
            f"nomenclature: {name!r} can't be a full name: use a Python name that doesn't start "
            "with an underscore")
    if isinstance(value, str):
        value = {"symbol": value}
    elif isinstance(value, (list, tuple)) and value:
        value = {"symbol": value[0], "aliases": list(value[1:])}
    if not isinstance(value, dict) or set(value) - {"symbol", "aliases", "latex"} or not value:
        raise NomenclatureError(
            f"nomenclature.{name} takes a short name, {name} = \"rho\"; a list, the symbol then its "
            f"aliases, {name} = [\"rho\", \"d\"]; or a table with symbol, aliases and latex, "
            f"{name} = {{ symbol = \"rho\", aliases = [\"d\"], latex = \"\\\\varrho\" }}, not {value!r}")
    short = value.get("symbol") or symbol(name) or (
        _short(DEFAULTS[name]) if name in DEFAULTS else None)
    if short is None:
        raise NomenclatureError(
            f"nomenclature.{name} has no short name, and kiloJoule has no default for {name!r}, "
            f"so give one: {name} = {{ symbol = \"...\", ... }}")

    def checked(text, what):
        if not _is_name(text):
            raise NomenclatureError(
                f"nomenclature.{name}: the {what} {text!r} must be a Python name that doesn't "
                "start with an underscore, since it is written in code. For a symbol that isn't "
                f"one, add LaTeX: {name} = {{ symbol = \"name\", latex = \"...\" }}")
        if text == name:
            raise NomenclatureError(f"nomenclature.{name}: the {what} is the full name itself")
        return text

    short = checked(short, "short name")
    others = value.get("aliases", [])
    if isinstance(others, str):
        others = [others]
    if not isinstance(others, (list, tuple)):
        raise NomenclatureError(f"nomenclature.{name}: aliases must be a list of names, not {others!r}")
    others = list(dict.fromkeys(checked(other, "alias") for other in others if other != short))
    raw = value.get("latex")
    if raw is not None and (not isinstance(raw, str) or not raw.strip()):
        raise NomenclatureError(f"nomenclature.{name}: latex must be LaTeX text, not {raw!r}")
    if not others and not raw:
        return short
    entry = {"symbol": short}
    if others:
        entry["aliases"] = others
    if raw:
        entry["latex"] = raw
    return entry


def _read_defaults():
    with open(_FILE, "rb") as file:
        data = tomllib.load(file)[SECTION]
    return {name: value for name, value in data.items()}


_entries = {}  # the live table, kj.params["nomenclature"]: full name -> text or dict
DEFAULTS = MappingProxyType({})


def _short(value):
    return value if isinstance(value, str) else value["symbol"]


def _raw(value):
    return None if isinstance(value, str) else value.get("latex")


def _others(value):
    return () if isinstance(value, str) else tuple(value.get("aliases", ()))


# short name (a symbol or an alias) -> the full names it stands for, those
# it's the symbol of first, then in the table's order; alias -> the full
# name it's shown as; and symbol -> its LaTeX, for the ones that have their own
_by_symbol = {}
_alias_of = {}
_symbol_latex = {}
_listeners = []  # called after the table changes


def _reindex():
    _by_symbol.clear()
    _alias_of.clear()
    _symbol_latex.clear()
    for name, value in _entries.items():
        _by_symbol.setdefault(_short(value), []).append(name)
        if _raw(value) is not None:
            _symbol_latex.setdefault(_short(value), _raw(value))
    for name, value in _entries.items():
        for other in _others(value):
            _by_symbol.setdefault(other, []).append(name)
    for other, names in _by_symbol.items():
        if other not in _entries and not any(_short(_entries[n]) == other for n in names):
            _alias_of[other] = _first(names)


def changed() -> None:
    """The table was written (by ``kj.params``): rebuild what is worked
    out from it, and tell whoever follows it"""
    _reindex()
    for listener in list(_listeners):
        listener()


DEFAULTS = MappingProxyType(_read_defaults())
_entries.update(DEFAULTS)
_reindex()


def _first(names):
    """Of `names`, one whose entry differs from kiloJoule's default if
    there is one (a course's choice has the first claim), else the first"""
    changed = [name for name in names if DEFAULTS.get(name) != _entries[name]]
    return (changed or list(names))[0]


def defaults() -> dict[str, str]:
    """A copy of kiloJoule's default table"""
    return dict(DEFAULTS)


def current() -> dict[str, str]:
    """The nomenclature in effect::

        symbols = kj.nomenclature.current()
        symbols["density"]               # 'rho'
        symbols["heat_capacity_ratio"]   # 'gamma', unless the course writes another

    :returns: each full name with its symbol, such as
        ``{"temperature": "T", "density": "rho", ...}``
    """
    return {name: _short(value) for name, value in _entries.items()}


def symbol(name: str) -> str | None:
    """The symbol of a full name::

        kj.nomenclature.symbol("density")                # 'rho'
        kj.nomenclature.symbol("thermal_conductivity")   # 'k'
        kj.nomenclature.symbol("viscosity")   # None: the full name is dynamic_viscosity

    :param name: a full name, such as ``"density"``
    :returns: its symbol, such as ``"rho"``, or ``None`` if the
        nomenclature doesn't have the name
    """
    value = _entries.get(name)
    return None if value is None else _short(value)


def latex(name: str) -> str | None:
    """The LaTeX the nomenclature gives a name::

        kj.setup("thermo", nomenclature={"volume": {"symbol": "Vol", "latex": r"\\mathcal{V}"}})
        print(kj.nomenclature.latex("volume"))   # \\mathcal{V}
        print(kj.nomenclature.latex("Vol"))      # the same, by its symbol
        print(kj.nomenclature.latex("density"))  # None: rho is written by the usual rules

    :param name: a full name, a symbol or an alias
    :returns: the LaTeX its entry has, or ``None`` where the usual
        rules for names apply
    """
    value = _entries.get(name)
    if value is not None:
        return _raw(value)
    if name in _alias_of:
        return _raw(_entries[_alias_of[name]])
    return _symbol_latex.get(name)


def aliases(name: str) -> tuple[str, ...]:
    """The aliases of a full name: its short names other than its symbol::

        kj.setup("thermo", nomenclature={"pressure": ["p", "P", "pres"]})
        kj.nomenclature.aliases("pressure")   # ('P', 'pres')
        kj.nomenclature.aliases("density")    # (): it has its symbol only

    :param name: a full name, such as ``"pressure"``
    :returns: its aliases, such as ``("P", "pres")``
    """
    value = _entries.get(name)
    return () if value is None else _others(value)


def alias(**names: str | None) -> None:
    """Add aliases, or change what they stand for, from a notebook::

        kj.nomenclature.alias(pres="pressure")     # pres is one more name for pressure
        kj.nomenclature.alias(pres="power")        # now it's power's, and no longer pressure's
        kj.nomenclature.alias(pres=None)           # no alias pres
        kj.nomenclature.alias(lam="k", P="p")      # a full name by its symbol

    An alias is one more short name: a name for the full name's column
    (``pres[1]``, ``kj.pres``), its property (``water.pres``) and its
    keyword (``pres=``), shown as the full name's symbol. The notebook's
    own names are bound as ``kj.setup()`` binds them: a name the notebook
    gave a value keeps it, and a line says so.

    It lasts until the next ``kj.setup()``, which starts from the
    course's nomenclature again, so call it after ``kj.setup()``.
    Running it again changes nothing. A course's own aliases belong
    under ``[nomenclature]`` in its ``kilojoule.toml``.

    :param names: ``alias="full_name"`` (or the full name's symbol), or
        ``alias=None`` to remove it
    :raises NomenclatureError: for an alias that isn't a Python name or
        is a full name, a full name the nomenclature doesn't have, or
        removing a name that is a symbol
    """
    from ._params import ParameterError, params

    entries = {name: {"symbol": _short(value), "aliases": list(_others(value)), "latex": _raw(value)}
               for name, value in _entries.items()}
    touched = set()
    for new, target in names.items():
        if not _is_name(new):
            raise NomenclatureError(f"nomenclature.alias: {new!r} can't be an alias: use a Python name "
                                    "that doesn't start with an underscore")
        if new in entries:
            raise NomenclatureError(f"nomenclature.alias: {new!r} is a full name, so it can't be an alias")
        full = None
        if target is not None:
            full = target if target in entries else full_name(target) if isinstance(target, str) else None
            if full is None:
                close = difflib.get_close_matches(str(target), list(entries), n=3)
                hint = (" Did you mean " + " or ".join(repr(c) for c in close) + "?") if close else ""
                raise NomenclatureError(
                    f"nomenclature.alias: {target!r} isn't a full name or a symbol of the nomenclature."
                    f"{hint} kj.nomenclature.current() lists them.")
        elif not any(new in entry["aliases"] for entry in entries.values()):
            owners = [name for name, entry in entries.items() if entry["symbol"] == new]
            if owners:
                raise NomenclatureError(
                    f"nomenclature.alias: {new!r} is the symbol of {owners[0]}, not an alias. Give "
                    f"{owners[0]} another symbol with kj.setup(nomenclature={{{owners[0]!r}: ...}}).")
        for name, entry in entries.items():
            if new in entry["aliases"] and name != full:
                entry["aliases"].remove(new)  # an alias has one full name
                touched.add(name)
        if full is not None and new != entries[full]["symbol"] and new not in entries[full]["aliases"]:
            entries[full]["aliases"].append(new)
            touched.add(full)
    if touched:
        try:
            params.update({SECTION: {name: {k: v for k, v in entries[name].items() if v} for name in touched}})
        except ParameterError as error:
            raise NomenclatureError(str(error)) from None
    # the notebook's own names, as setup() binds them
    from . import _setup

    _, kept = _setup.bind_names(_setup._notebook_namespace())
    own = sorted(name for name in kept if name in names)
    if own:
        print(f"{', '.join(own)} in the notebook "
              f"{'keep their own values' if len(own) > 1 else 'keeps its own value'}.")


def short_names(name: str) -> tuple[str, ...]:
    """Every short name of a full name::

        kj.setup("thermo", nomenclature={"pressure": ["p", "P", "pres"]})
        kj.nomenclature.short_names("pressure")   # ('p', 'P', 'pres')
        kj.nomenclature.short_names("density")    # ('rho',)

    :param name: a full name, such as ``"pressure"``
    :returns: its symbol, then its aliases, such as ``("p", "P", "pres")``
    """
    value = _entries.get(name)
    return () if value is None else (_short(value), *_others(value))


def full_names(short: str) -> tuple[str, ...]:
    """The full names a short name stands for::

        kj.nomenclature.full_names("rho")    # ('density',)
        kj.nomenclature.full_names("phi")    # ('relative_humidity', 'specific_exergy')
        kj.nomenclature.full_names("zeta")   # (): no full name has it

    :param short: a symbol or an alias, such as ``"phi"``
    :returns: the full names: those it's the symbol of first, then the
        ones it's an alias of. ``"phi"`` gives the relative humidity and
        the specific exergy
    """
    return tuple(_by_symbol.get(short, ()))


def full_name(short: str, among: dict[str, str | tuple[str, tuple]] | frozenset[str] | None = None,
              changed_only: bool = False) -> str | None:
    """The full name `short` stands for, or ``None`` if it stands for
    none. Where it stands for several, an entry that differs from
    kiloJoule's default comes before one that doesn't (a course's choice
    has the first claim on a symbol), then the table's order.

    :param short: a short name, ``"rho"``
    :param among: the full names to choose from, e.g. the properties an
        object has (Default value = None)
    :param changed_only: only entries that differ from kiloJoule's
        defaults (Default value = False)
    """
    names = [name for name in _by_symbol.get(short, ()) if among is None or name in among]
    changed = [name for name in names if DEFAULTS.get(name) != _entries[name]]
    if changed or changed_only:
        return changed[0] if changed else None
    return names[0] if names else None


#: words that make a name after a quantity another quantity:
#: ``temperature_ratio`` isn't a temperature, nor ``quality_factor`` a
#: quality
OTHER_QUANTITIES = frozenset({"coefficient", "efficiency", "exponent", "factor", "fraction", "index", "number", "ratio"})


def other_quantity(rest: str) -> int | None:
    """Whether what follows a quantity in a name makes it another
    quantity, by a word of :data:`OTHER_QUANTITIES`: the length of `rest`
    through that word (6 for ``_ratio_1``, 11 for ``_drop_ratio``), or
    ``None``

    :param rest: the name's rest, with the ``_`` it starts with
    """
    end = 0
    while end < len(rest) and rest[end] == "_":
        word = rest[end + 1:].partition("_")[0]
        if not word.isalpha():
            return None  # a number, or a `__`: the subscripts have begun
        end += 1 + len(word)
        if word in OTHER_QUANTITIES:
            return end
    return None


def in_words(name: str) -> tuple[str, str] | None:
    """A name that starts with a full name and is another quantity
    (:func:`other_quantity`), which is shown in words

    :returns: ``(words, rest)``: ``("quality factor", "")`` for
        ``quality_factor``, ``("temperature ratio", "_1")`` for
        ``temperature_ratio_1``; or ``None``
    """
    end = len(name)
    while end > 0:
        if name[:end] in _entries:
            length = other_quantity(name[end:])
            return None if length is None else (name[:end + length].replace("_", " "), name[end + length:])
        end = name.rfind("_", 0, end)
    return None


def match(name: str) -> tuple[str, str, str | None] | None:
    """The start of the name `name` that the nomenclature writes another
    way: a full name, an alias, or a symbol with LaTeX of its own, alone
    or followed by ``_`` and more (``specific_enthalpy_in``). A name that
    only starts like a full name (``temperature_ratio``,
    :func:`in_words`) has none.

    :returns: ``(start, short name, LaTeX or None)``, the longest such
        start, or ``None``
    """
    if in_words(name) is not None:
        return None
    end = len(name)
    while end > 0:
        start = name[:end]
        value = _entries.get(start)
        if value is not None:
            return start, _short(value), _raw(value)
        if start in _symbol_latex:
            return start, start, _symbol_latex[start]
        if start in _alias_of:  # an alias is shown as the symbol it's another name for
            value = _entries[_alias_of[start]]
            return start, _short(value), _raw(value)
        end = name.rfind("_", 0, end)
        while end > 0 and name[end - 1] == "_":
            end -= 1  # a double underscore is one separator
    return None


def table() -> list[tuple]:
    """The nomenclature as rows, for a page or a printed list::

        kj.setup("thermo", nomenclature={"heat_capacity_ratio": "k", "thermal_conductivity": "kappa"})
        for name, symbol, aliases, latex, changed in kj.nomenclature.table():
            if changed:
                print(name, symbol)
        # heat_capacity_ratio k
        # thermal_conductivity kappa

    :returns: a row for each full name: ``(full name, symbol, aliases,
        LaTeX of its own or None, changed)``, where ``changed`` says
        whether the entry differs from kiloJoule's default
    """
    return [(name, _short(value), _others(value), _raw(value), DEFAULTS.get(name) != value)
            for name, value in _entries.items()]


def differences() -> dict[str, Any]:
    """What differs from kiloJoule's defaults: a dict of full name: the
    entry now, or ``None`` for a default that was removed"""
    result = {name: value for name, value in _entries.items() if DEFAULTS.get(name) != value}
    result.update({name: None for name in DEFAULTS if name not in _entries})
    return result


def from_files(start: str | Path | None = None, config: str | Path | None = None) -> list[tuple[dict, Path]]:
    """The ``[nomenclature]`` sections of the course's files, in the
    order ``kj.setup()`` applies them: each ``kilojoule.toml`` from the
    farthest folder above the notebook to the notebook's own, so the
    nearest has the last word, then a file the notebook names. (Your own
    file's section is applied before these, with its display settings.)

    :param start: the folder to look up from (Default value = None: the
        working folder, which is the notebook's in Jupyter)
    :param config: a settings file the notebook names, read last
    :returns: a list of (entries, path)
    """
    from ._params import ParameterError, definition_files, read_file, user_config_file

    user = user_config_file()
    files = [path for path in definition_files(start, config) if user is None or path != user]
    named = []
    if config is not None and files and Path(files[-1]).resolve() == Path(config).resolve():
        named = [files.pop()]
    found = []
    for path in files[::-1] + named:
        section = read_file(path).get(SECTION)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ParameterError(f"{SECTION} in {path} must be a table, [{SECTION}]")
        for name, value in section.items():
            try:
                check(name, value)
            except NomenclatureError as error:
                raise ParameterError(f"{path}: {error}") from None
        found.append((dict(section), path))
    return found
