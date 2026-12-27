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

    The table is the settings section ``kj.params["nomenclature"]``, so
    ``params.context`` and ``params.reset()`` work on it as on any other.
"""

import keyword
import tomllib
from pathlib import Path
from types import MappingProxyType

__all__ = ["DEFAULTS", "current", "symbol", "latex", "full_names", "full_name", "table"]

_FILE = Path(__file__).with_name("nomenclature.toml")
SECTION = "nomenclature"


class NomenclatureError(ValueError):
    """A nomenclature entry kiloJoule can't use"""


def _is_name(text):
    return isinstance(text, str) and text.isidentifier() and not keyword.iskeyword(text) \
        and not text.startswith("_")


def check(name, value):
    """One entry, checked: `value` as text (the short name) or a dict
    with ``symbol`` and ``latex``

    :raises NomenclatureError: for a name or a short name that isn't a
        Python name, or a value in another form
    """
    if not _is_name(name):
        raise NomenclatureError(
            f"nomenclature: {name!r} can't be a full name: use a Python name that doesn't start "
            "with an underscore")
    if isinstance(value, str):
        value = {"symbol": value}
    if not isinstance(value, dict) or set(value) - {"symbol", "latex"} or not value:
        raise NomenclatureError(
            f"nomenclature.{name} takes a short name, {name} = \"rho\", or a table with symbol "
            f"and latex, {name} = {{ symbol = \"rho\", latex = \"\\\\varrho\" }}, not {value!r}")
    short = value.get("symbol") or symbol(name) or (
        _short(DEFAULTS[name]) if name in DEFAULTS else None)
    if short is None:
        raise NomenclatureError(
            f"nomenclature.{name} has LaTeX but no short name; kiloJoule has no default for "
            f"{name!r}, so give one: {name} = {{ symbol = \"...\", latex = \"...\" }}")
    if not _is_name(short):
        raise NomenclatureError(
            f"nomenclature.{name}: the short name {short!r} must be a Python name that doesn't "
            "start with an underscore, since it is written in code. For a symbol that isn't "
            f"one, add LaTeX: {name} = {{ symbol = \"name\", latex = \"...\" }}")
    if short == name:
        raise NomenclatureError(f"nomenclature.{name}: the short name is the full name itself")
    raw = value.get("latex")
    if raw is not None and (not isinstance(raw, str) or not raw.strip()):
        raise NomenclatureError(f"nomenclature.{name}: latex must be LaTeX text, not {raw!r}")
    return {"symbol": short, "latex": raw} if raw else short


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


# short name -> the full names it stands for, in the table's order, and
# short name -> its LaTeX, for the ones that have their own
_by_symbol = {}
_symbol_latex = {}
_listeners = []  # called after the table changes


def _reindex():
    _by_symbol.clear()
    _symbol_latex.clear()
    for name, value in _entries.items():
        _by_symbol.setdefault(_short(value), []).append(name)
        if _raw(value) is not None:
            _symbol_latex.setdefault(_short(value), _raw(value))


def changed():
    """The table was written (by ``kj.params``): rebuild what is worked
    out from it, and tell whoever follows it"""
    _reindex()
    for listener in list(_listeners):
        listener()


DEFAULTS = MappingProxyType(_read_defaults())
_entries.update(DEFAULTS)
_reindex()


def defaults():
    """A copy of kiloJoule's default table"""
    return dict(DEFAULTS)


def current():
    """The nomenclature in effect: a dict of full name: short name"""
    return {name: _short(value) for name, value in _entries.items()}


def symbol(name):
    """The short name of the full name `name`, or ``None``

    :param name: a full name, ``"density"``
    :returns: ``"rho"``
    """
    value = _entries.get(name)
    return None if value is None else _short(value)


def latex(name):
    """The LaTeX the nomenclature gives the full or short name `name`
    itself, or ``None`` where the usual rules for names apply"""
    value = _entries.get(name)
    if value is not None:
        return _raw(value)
    return _symbol_latex.get(name)


def full_names(short):
    """The full names the short name `short` stands for, in the table's
    order (``"phi"`` is the specific exergy and the relative humidity)"""
    return tuple(_by_symbol.get(short, ()))


def full_name(short, among=None, changed_only=False):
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


def match(name):
    """The start of the name `name` that the nomenclature writes another
    way: a full name, or a short name with LaTeX of its own, alone or
    followed by ``_`` and more (``specific_enthalpy_in``)

    :returns: ``(start, short name, LaTeX or None)``, the longest such
        start, or ``None``
    """
    end = len(name)
    while end > 0:
        start = name[:end]
        value = _entries.get(start)
        if value is not None:
            return start, _short(value), _raw(value)
        if start in _symbol_latex:
            return start, start, _symbol_latex[start]
        end = name.rfind("_", 0, end)
        while end > 0 and name[end - 1] == "_":
            end -= 1  # a double underscore is one separator
    return None


def table():
    """The nomenclature as rows, for a page or a printed list:
    ``(full name, short name, LaTeX of its own or None, changed)``,
    `changed` being whether it differs from kiloJoule's default"""
    return [(name, _short(value), _raw(value), DEFAULTS.get(name) != value)
            for name, value in _entries.items()]


def differences():
    """What differs from kiloJoule's defaults: a dict of full name: the
    entry now, or ``None`` for a default that was removed"""
    result = {name: value for name, value in _entries.items() if DEFAULTS.get(name) != value}
    result.update({name: None for name in DEFAULTS if name not in _entries})
    return result


def from_files(start=None, config=None):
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
